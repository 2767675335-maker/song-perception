"""Multi-object tracker for lidar 3D detections.

Association is constant-velocity prediction plus bird's-eye-view rotated IoU
matching inside each class, solved per frame with the Hungarian algorithm.  The
tracker only consumes detector output, so it needs no new training data and no
network changes.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

BEV_CORNERS = np.array([[.5, .5], [-.5, .5], [-.5, -.5], [.5, -.5]], dtype=float)


def _corners(box):
    """Return the four BEV corners of a KITTI box as a counter-clockwise polygon."""
    x, y, _, length, width, _, yaw = box
    local = BEV_CORNERS * np.array([length, width], dtype=float)
    cos, sin = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[cos, -sin], [sin, cos]], dtype=float)
    return local @ rotation.T + np.array([x, y], dtype=float)


def _polygon_area(polygon):
    if len(polygon) < 3:
        return 0.0
    x, y = polygon[:, 0], polygon[:, 1]
    return abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))) / 2.0


def _clip(subject, a, b):
    """Keep the part of ``subject`` left of the directed edge a -> b."""
    if len(subject) == 0:
        return subject
    edge = b - a
    inside = []
    for index in range(len(subject)):
        current, following = subject[index], subject[(index + 1) % len(subject)]
        current_side = edge[0] * (current[1] - a[1]) - edge[1] * (current[0] - a[0])
        following_side = edge[0] * (following[1] - a[1]) - edge[1] * (following[0] - a[0])
        if current_side >= 0:
            inside.append(current)
        if (current_side >= 0) != (following_side >= 0):
            t = current_side / (current_side - following_side)
            inside.append(current + t * (following - current))
    return np.array(inside, dtype=float).reshape(-1, 2)


def bev_iou(first, second):
    """Intersection over union of two rotated KITTI boxes projected to the ground."""
    a, b = _corners(np.asarray(first, dtype=float)), _corners(np.asarray(second, dtype=float))
    area_a, area_b = _polygon_area(a), _polygon_area(b)
    if area_a <= 0 or area_b <= 0:
        return 0.0
    polygon = a
    for index in range(4):
        polygon = _clip(polygon, b[index], b[(index + 1) % 4])
        if len(polygon) == 0:
            return 0.0
    intersection = _polygon_area(polygon)
    union = area_a + area_b - intersection
    return float(intersection / union) if union > 0 else 0.0


def iou_matrix(boxes, others):
    """Pairwise BEV IoU matrix between two (N, 7) and (M, 7) box arrays."""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 7)
    others = np.asarray(others, dtype=float).reshape(-1, 7)
    matrix = np.zeros((len(boxes), len(others)), dtype=float)
    for i, first in enumerate(boxes):
        for j, second in enumerate(others):
            matrix[i, j] = bev_iou(first, second)
    return matrix


class Track:
    """One maintained object hypothesis."""

    def __init__(self, box, cls, score, track_id, frame_id):
        self.id = track_id
        self.cls = cls
        self.box = np.asarray(box, dtype=float).copy()
        self.score = float(score)
        self.velocity = np.zeros(2, dtype=float)
        self.hits = 1
        self.misses = 0
        self.age = 0
        self.last_frame = frame_id
        self.motion_measured = False
        self.history = [(int(frame_id), float(self.box[0]), float(self.box[1]))]

    def predicted_box(self, dt):
        box = self.box.copy()
        box[0] += self.velocity[0] * dt
        box[1] += self.velocity[1] * dt
        return box

    def update(self, box, score, frame_id, dt, alpha):
        box = np.asarray(box, dtype=float)
        if dt > 0:
            measured = np.array([(box[0] - self.box[0]) / dt, (box[1] - self.box[1]) / dt])
            if self.motion_measured:
                self.velocity = (1 - alpha) * self.velocity + alpha * measured
            else:
                self.velocity = measured
                self.motion_measured = True
        self.box = box.copy()
        self.score = float(score)
        self.hits += 1
        self.misses = 0
        self.last_frame = frame_id
        self.history.append((int(frame_id), float(box[0]), float(box[1])))


class Tracker:
    """Frame-to-frame tracker over per-frame detector output."""

    def __init__(self, scan_period=.1, min_iou=.1, max_age=2, min_hits=1, velocity_alpha=.5):
        self.scan_period = float(scan_period)
        self.min_iou = float(min_iou)
        self.max_age = int(max_age)
        self.min_hits = int(min_hits)
        self.velocity_alpha = float(velocity_alpha)
        self.tracks = []
        self.last_frame = None
        self._next_id = 1

    def reset(self):
        self.tracks = []
        self.last_frame = None
        self._next_id = 1

    def _spawn(self, box, cls, score, frame_id):
        track = Track(box, cls, score, self._next_id, frame_id)
        self._next_id += 1
        self.tracks.append(track)
        return track

    def step(self, boxes, classes, frame_id):
        """Consume one frame and return the confirmed tracks visible in it."""
        boxes = np.asarray(boxes, dtype=float).reshape(-1, 7)
        classes = list(classes)
        scores = np.ones(len(boxes), dtype=float)
        if len(boxes) != len(classes):
            raise ValueError('boxes and classes must have the same length')
        dt = 0.0 if self.last_frame is None else max(0.0, (frame_id - self.last_frame) * self.scan_period)

        live = [track for track in self.tracks if track.misses <= self.max_age]
        matched_tracks, matched_detections = set(), set()
        if live and len(boxes):
            predicted = np.stack([track.predicted_box(dt) for track in live])
            similarity = iou_matrix(boxes, predicted)
            for i, cls in enumerate(classes):
                for j, track in enumerate(live):
                    if track.cls != cls:
                        similarity[i, j] = -1.0
            rows, columns = linear_sum_assignment(-similarity)
            for row, column in zip(rows, columns):
                if similarity[row, column] < self.min_iou:
                    continue
                live[column].update(boxes[row], scores[row], frame_id, dt, self.velocity_alpha)
                matched_tracks.add(live[column].id)
                matched_detections.add(row)

        for track in live:
            if track.id not in matched_tracks:
                track.misses += 1
                track.age += 1

        visible = set(matched_tracks)
        for row in range(len(boxes)):
            if row not in matched_detections:
                visible.add(self._spawn(boxes[row], classes[row], scores[row], frame_id).id)

        self.tracks = [track for track in self.tracks if track.misses <= self.max_age]
        self.last_frame = frame_id
        return sorted(
            (track for track in self.tracks if track.id in visible and track.hits >= self.min_hits),
            key=lambda track: track.id,
        )
