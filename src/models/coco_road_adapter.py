"""COCO-to-Song 3-class road adapter with rider+bike association for Chinese driving scenes."""
from __future__ import annotations

# COCO 80-class IDs relevant to road perception
COCO_PERSON = 0
COCO_BICYCLE = 1
COCO_CAR = 2
COCO_MOTORCYCLE = 3
COCO_BUS = 5
COCO_TRUCK = 7

COCO_VEHICLE_KINDS = {
    COCO_CAR: 'car',
    COCO_BUS: 'bus',
    COCO_TRUCK: 'truck',
}
COCO_TWO_WHEELERS = {COCO_BICYCLE, COCO_MOTORCYCLE}
COCO_ROAD_IDS = (COCO_PERSON, COCO_BICYCLE, COCO_CAR, COCO_MOTORCYCLE, COCO_BUS, COCO_TRUCK)


def bbox_iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = (float(v) for v in a)
    bx1, by1, bx2, by2 = (float(v) for v in b)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return inter / denom if denom > 1e-6 else 0.0


def _rider_matches_bike(p_box, b_box, rider_iou_thr: float) -> tuple[bool, float]:
    px1, py1, px2, py2 = (float(v) for v in p_box)
    bx1, by1, bx2, by2 = (float(v) for v in b_box)
    iou = bbox_iou(p_box, b_box)
    if iou >= rider_iou_thr:
        return True, iou + 1.0
    pw, bw = max(1.0, px2 - px1), max(1.0, bx2 - bx1)
    bh = max(1.0, by2 - by1)
    horiz_ov = max(0.0, min(px2, bx2) - max(px1, bx1))
    p_cy = 0.5 * (py1 + py2)
    if horiz_ov >= 0.35 * min(pw, bw) and p_cy < by2 and (by1 - 0.30 * bh) <= py2 <= (by2 + 0.30 * bh):
        score = horiz_ov / min(pw, bw)
        return True, score
    return False, 0.0


def map_coco_to_song_classes(
    raw_dets: list[dict],
    *,
    rider_iou_thr: float = 0.06,
    min_conf: float = 0.15,
) -> list[dict]:
    """Map COCO detections into Song's 3 road classes (Car, Pedestrian, Cyclist).

    Merges overlapping person + bicycle/motorcycle pairs into a single Cyclist bbox
    so Chinese e-bikes, delivery scooters, bicycles, and motorcycles are all covered.
    Unmatched parked bikes/scooters are dropped to avoid false Cyclist alerts.
    """
    persons: list[dict] = []
    bikes: list[dict] = []
    out: list[dict] = []

    for det in raw_dets:
        conf = float(det.get('confidence', 0.0))
        if conf < min_conf:
            continue
        cid = int(det['coco_id'])
        box = [round(float(v), 2) for v in det['bbox_xyxy']]
        if cid in COCO_VEHICLE_KINDS:
            out.append({
                'class': 'Car',
                'vehicle_kind': COCO_VEHICLE_KINDS[cid],
                'confidence': conf,
                'bbox_xyxy': box,
            })
        elif cid == COCO_PERSON:
            persons.append({'confidence': conf, 'bbox_xyxy': box})
        elif cid in COCO_TWO_WHEELERS:
            bikes.append({'confidence': conf, 'bbox_xyxy': box})

    # Greedy best-pair matching between persons and two-wheelers
    pairs: list[tuple[float, int, int]] = []
    for pi, p in enumerate(persons):
        for bi, b in enumerate(bikes):
            ok, score = _rider_matches_bike(p['bbox_xyxy'], b['bbox_xyxy'], rider_iou_thr)
            if ok:
                pairs.append((score, pi, bi))
    pairs.sort(key=lambda item: item[0], reverse=True)

    used_p: set[int] = set()
    used_b: set[int] = set()
    for _, pi, bi in pairs:
        if pi in used_p or bi in used_b:
            continue
        used_p.add(pi)
        used_b.add(bi)
        p, b = persons[pi], bikes[bi]
        px1, py1, px2, py2 = p['bbox_xyxy']
        bx1, by1, bx2, by2 = b['bbox_xyxy']
        out.append({
            'class': 'Cyclist',
            'vehicle_kind': 'cyclist',
            'confidence': max(p['confidence'], b['confidence']),
            'bbox_xyxy': [
                round(min(px1, bx1), 2),
                round(min(py1, by1), 2),
                round(max(px2, bx2), 2),
                round(max(py2, by2), 2),
            ],
        })

    for pi, p in enumerate(persons):
        if pi not in used_p:
            out.append({
                'class': 'Pedestrian',
                'vehicle_kind': 'pedestrian',
                'confidence': p['confidence'],
                'bbox_xyxy': p['bbox_xyxy'],
            })
    return out
