"""Image-only lane-marking geometry baseline for a fixed front camera."""
from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class LaneGeometryConfig:
    # Camera-specific image bounds include the visible road above the hood.
    horizon_y: float = .52
    road_start_y: float = .56
    road_end_y: float = .86
    vanishing_x: float = .50
    vanishing_tolerance: float = .10
    minimum_support_fraction: float = .065
    minimum_vertical_span_fraction: float = .065
    minimum_segment_fraction: float = .024
    cluster_bottom_distance_fraction: float = .035
    minimum_marking_aspect_ratio: float = 3.0
    maximum_paint_width_per_depth: float = .085
    recover_dashed_fragments: bool = True
    maximum_dashed_paint_width_per_depth: float = .11
    maximum_dashed_width_fraction: float = .014
    check_marking_color: bool = True
    recover_white_dash_centres: bool = True
    reject_non_lane_geometry: bool = True
    refine_lane_candidates: bool = True
    refine_outer_lane_geometry: bool = True
    check_short_fragment_profile: bool = False


STANDARD_MAX_SLOPE = 2.3
STEEP_WHITE_ORIGIN = 'steep_white_segments'
PREVIOUS_LANE_CONFIG = LaneGeometryConfig()
SHORT_FRAGMENT_CONFIG = LaneGeometryConfig(
    minimum_support_fraction=.05,
    minimum_vertical_span_fraction=.05,
    minimum_segment_fraction=.018,
    check_short_fragment_profile=True,
)


def white_dash_tracks(mask, config):
    """Fit aligned white dashes by their centres, including short distant dashes."""
    height, width = mask.shape
    top_y, bottom_y = int(height * config.road_start_y), int(height * config.road_end_y)
    dash_top = max(int(height * config.horizon_y) + 1, top_y - round(height * 0.013))
    y_off = dash_top if not mask[:dash_top].any() else 0
    sub_mask = mask[y_off:bottom_y + 1] if (y_off > 0 or not mask[bottom_y + 1:].any()) else mask
    count, labels, stats, centres = cv2.connectedComponentsWithStats(sub_mask)
    fragments = []
    for label in range(1, count):
        left, top_rel, w, h, area = stats[label]
        top = top_rel + y_off
        if not 9 <= area <= width*height*.004 or not 3 <= h <= height*.12:
            continue
        y, x = np.where(labels[top_rel:top_rel+h, left:left+w] == label)
        points = np.column_stack((x, y)).astype(np.float32)
        _, sides, _ = cv2.minAreaRect(points)
        if max(sides) < 1.5*max(1., min(sides)):
            continue
        vx, vy, _, _ = cv2.fitLine(points, cv2.DIST_L2, 0, .01, .01).ravel()
        minimum_vertical_direction = .17 if config.refine_outer_lane_geometry else .24
        if abs(vy) < minimum_vertical_direction:
            continue
        cx, cy = centres[label]
        cy += y_off
        fragments.append((cx, cy, float(vx/vy), int(top), int(h), int(area), abs(vy) >= .24))
    tracks = []
    minimum_orientation_height = 7 if config.refine_lane_candidates else 9
    for near in fragments:
        nx, ny, ns, nt, nh, na, near_regular = near
        if na < width*height*.000075:
            continue
        for far in fragments:
            fx, fy, fs, ft, fh, fa, far_regular = far
            gap = nt-ft-fh
            if not height*.017 <= gap <= height*.10 or fa > na:
                continue
            slope = (nx-fx)/(ny-fy)
            outer = config.refine_outer_lane_geometry and 3.5 < abs(slope) <= 5.5
            if outer:
                # Both dashes must be shallow and follow the same projected angle.
                if not height*.012 <= min(nh, fh) <= max(nh, fh) <= height*.031:
                    continue
                if fa < width*height*.00011:
                    continue
                angle = np.arctan(slope)
                if max(abs(angle-np.arctan(ns)), abs(angle-np.arctan(fs))) > .05:
                    continue
            elif (nh < height*.022 or not (near_regular and far_regular)
                  or abs(slope) > 3.5 or abs(slope-ns) > .45
                  or (fh >= minimum_orientation_height and abs(slope-fs) > .65)):
                continue
            intercept = nx-slope*ny
            horizon_x = slope*height*config.horizon_y+intercept
            if abs(horizon_x-width*config.vanishing_x) > width*config.vanishing_tolerance:
                continue
            end = nt+nh-1
            if outer:
                edge = width-1 if slope > 0 else 0
                end = min(end, int(np.floor((edge-intercept)/slope)))
                if end < nt:
                    continue
            points = [[float(slope*y+intercept), y] for y in (ft, end)]
            ys = np.arange(ft, end+1)
            xs = np.rint(slope*ys+intercept).astype(int)
            offsets = np.arange(-3, 4)
            hit = mask[ys[:, None], np.clip(xs[:, None]+offsets, 0, width-1)].any(axis=1)
            support = int(hit.sum())
            if support < height*.034 or support/len(ys) < .33:
                continue
            evidence = marking_width_evidence(mask, points, height*config.horizon_y)
            if evidence['samples'] < 8 or evidence['median_width_per_depth'] > .16:
                continue
            tracks.append((near, far, {'points': points, 'vertical_span_pixels': float(end-ft),
                           'supported_rows': support, 'support_ratio': support/len(ys),
                           'paint_width': evidence,
                           'evidence_origin': 'outer_white_dashes' if outer else 'white_dash_centres',
                           'supporting_hough_segments': 0}))
    selected = []
    used = set()
    for near, far, track in sorted(tracks, key=lambda pair: pair[2]['supported_rows'], reverse=True):
        if near not in used and far not in used:
            selected.append(track)
            used.update((near, far))
    return selected


def wide_white_dash_tracks(mask, config):
    """Require three separate, similarly proportioned dashes for broader paint."""
    height, width = mask.shape
    top_y, bottom_y = int(height * config.road_start_y), int(height * config.road_end_y)
    dash_top = max(int(height * config.horizon_y) + 1, top_y - round(height * 0.013))
    y_off = dash_top if not mask[:dash_top].any() else 0
    sub_mask = mask[y_off:bottom_y + 1] if (y_off > 0 or not mask[bottom_y + 1:].any()) else mask
    count, labels, stats, centres = cv2.connectedComponentsWithStats(sub_mask)
    horizon = height*config.horizon_y
    fragments = []
    for label in range(1, count):
        x, y_rel, w, h, area = stats[label]
        y = y_rel + y_off
        if not 3 <= h <= height*.125 or not 12 <= area <= width*height*.0045:
            continue
        region = labels[y_rel:y_rel+h, x:x+w] == label
        cx, cy = centres[label]
        cy += y_off
        if cy <= horizon:
            continue
        relative_width = float(np.median(region.sum(axis=1)))/(cy-horizon)
        if area < .44*w*h or not .035 <= relative_width <= .46:
            continue
        fragments.append((float(cx), float(cy), int(y), int(y+h-1), relative_width))
    tracks = []
    for near in fragments:
        nx, ny, nt, nb, nw = near
        if nb-nt < height*.039:
            continue
        for far in fragments:
            fx, fy, ft, fb, fw = far
            if not height*.06 <= ny-fy <= height*.25 or fb >= nt:
                continue
            slope = (nx-fx)/(ny-fy)
            intercept = nx-slope*ny
            if abs(slope) > 1.15 or abs(slope*horizon+intercept-width*config.vanishing_x) > width*config.vanishing_tolerance:
                continue
            middle = [m for m in fragments if fb+2 < m[2] and m[3]+2 < nt
                      and abs(slope*m[1]+intercept-m[0]) <= min(width*.005, m[4]*(m[1]-horizon)*.3)
                      and max(nw, fw, m[4]) <= 2*min(nw, fw, m[4])]
            if not middle:
                continue
            points = [[float(slope*y+intercept), y] for y in (ft, nb)]
            support = nb-nt+1+fb-ft+1+sum(m[3]-m[2]+1 for m in middle)
            tracks.append({'points': points, 'vertical_span_pixels': float(nb-ft),
                           'supported_rows': support, 'support_ratio': min(1., support/(nb-ft+1)),
                           'paint_width': marking_width_evidence(mask, points, horizon),
                           'evidence_origin': 'wide_white_dash_chain', 'supporting_hough_segments': 0})
    return merge_duplicate_lines(tracks, width)


def dashed_fragment_groups(mask, image_width, image_height, config):
    """Join separated painted fragments that share a perspective trajectory."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    fragments = []
    for label in range(1, count):
        left, top, width, height, area = stats[label]
        if area < 12 or height < 4:
            continue
        y, x = np.where(labels[top:top+height, left:left+width] == label)
        points = np.column_stack((x+left, y+top)).astype(np.float32)
        vx, vy, cx, cy = map(float, cv2.fitLine(points, cv2.DIST_L2, 0, .01, .01).reshape(-1))
        if abs(vy) < .2:
            continue
        slope = vx/vy
        intercept = cx-slope*cy
        horizon_x = slope*image_height*config.horizon_y+intercept
        bottom_x = slope*image_height*config.road_end_y+intercept
        if (abs(slope) > 2.3 or abs(horizon_x-image_width*config.vanishing_x) > image_width*config.vanishing_tolerance
                or not -.15*image_width <= bottom_x <= 1.15*image_width):
            continue
        fragments.append({'slope': slope, 'bottom_x': bottom_x,
                          'intercept': intercept, 'length': float(np.hypot(width, height)),
                          'points': [[slope*top+intercept, top],
                                     [slope*(top+height-1)+intercept, top+height-1]],
                          'centre_y': cy})
    groups = []
    for fragment in sorted(fragments, key=lambda row: row['length'], reverse=True):
        eligible = [group for group in groups
                    if abs(fragment['bottom_x']-group['bottom_x']) <= image_width*.05
                    and abs(fragment['slope']-group['slope']) <= .35]
        if eligible:
            group = min(eligible, key=lambda row: abs(fragment['bottom_x']-row['bottom_x']))
            group['segments'].append(fragment)
        else:
            groups.append({'segments': [fragment], 'bottom_x': fragment['bottom_x'],
                           'slope': fragment['slope'], 'origin': 'separated_paint_fragments'})
    # Independent components and longitudinal separation avoid treating the
    # two edges of one painted shaft as a dashed lane sequence.
    return [group for group in groups if len(group['segments']) >= 2
            and np.ptp([row['centre_y'] for row in group['segments']]) >= image_height*.045]


def marking_width_evidence(paint_mask, points, horizon_y):
    """Measure complete paint width across a line, including its two edges.

    Local-contrast filtering can split a broad arrow shaft into thin edges.
    Width therefore comes from the full colour mask, before contrast filtering.
    """
    (x1, y1), (x2, y2) = points
    if y2 <= y1:
        raise ValueError('Expected a line ordered by increasing image y')
    slope = (x2-x1)/(y2-y1)
    normal = np.array([1., -slope])/np.hypot(1., slope)
    height, width = paint_mask.shape
    radius = max(20, round(width/24))
    offsets = np.arange(-radius, radius+1)
    widths, ratios = [], []
    # Near-horizon widths are dominated by a few pixels and compression.
    # Use the nearer half, where a stripe has measurable lateral extent.
    ys_sample = np.linspace(y1+(y2-y1)*.5, y2, 45)
    xs_sample = x1+(ys_sample-y1)*slope
    centers = np.column_stack((xs_sample, ys_sample))[:, None, :]
    delta = (offsets[:, None]*normal)[None, :, :]
    coords = np.rint(centers + delta).astype(int)
    valid = ((coords[..., 0] >= 0) & (coords[..., 0] < width)
             & (coords[..., 1] >= 0) & (coords[..., 1] < height))
    painted_mat = np.zeros((45, len(offsets)), dtype=bool)
    vy, vx = coords[..., 1][valid], coords[..., 0][valid]
    painted_mat[valid] = paint_mask[vy, vx] > 0
    near_mask = np.abs(offsets) <= 6
    abs_offsets = np.abs(offsets)
    for row_idx in range(45):
        painted = painted_mat[row_idx]
        nearby = np.where(painted & near_mask)[0]
        if not len(nearby):
            continue
        centre = nearby[np.argmin(abs_offsets[nearby])]
        left = right = int(centre)
        while left > 0 and painted[left-1]:
            left -= 1
        while right < len(offsets)-1 and painted[right+1]:
            right += 1
        painted_width = right-left+1
        widths.append(painted_width)
        ratios.append(painted_width/max(1., ys_sample[row_idx]-horizon_y))
    return {'samples': len(widths),
            'median_width_pixels': float(np.median(widths)) if widths else None,
            'median_width_per_depth': float(np.median(ratios)) if ratios else None}


def merge_duplicate_lines(lines, image_width):
    """Keep the better supported fit when nearly coincident ranges overlap."""
    kept = []
    for line in sorted(lines, key=lambda row: (row.get('evidence_origin', 'hough_segments') == 'hough_segments',
                                              row['supported_rows']), reverse=True):
        duplicate = False
        for other in kept:
            start = max(line['points'][0][1], other['points'][0][1])
            end = min(line['points'][1][1], other['points'][1][1])
            smaller_span = min(line['vertical_span_pixels'], other['vertical_span_pixels'])
            if end-start < smaller_span*.7:
                continue
            y = np.linspace(start, end, 8)
            distances = []
            for candidate in (line, other):
                (x1, y1), (x2, y2) = candidate['points']
                distances.append(x1+(y-y1)*(x2-x1)/(y2-y1))
            if float(np.max(np.abs(distances[0]-distances[1]))) <= image_width*.018:
                duplicate = True
                break
        if not duplicate:
            kept.append(line)
    return sorted(kept, key=lambda row: row['points'][-1][0])


def line_x(line, y):
    (x1, y1), (x2, y2) = line['points']
    return x1+(x2-x1)*(y-y1)/(y2-y1)


def has_widened_paint(line, labels, stats, core, ys, top, horizon, image_shape):
    height, width = image_shape
    (x1, y1), (x2, y2) = line['points']
    if y2-y1 > height*.18 or y2 < height*.70:
        return False
    band_rows = np.clip(ys-top, 0, labels.shape[0]-1)
    hits = np.bincount(labels[band_rows[:, None], core].ravel(), minlength=len(stats))
    hits[0] = 0
    label = int(hits.argmax())
    x, y, component_width, component_height, area = stats[label]
    if hits[label] < .28*core.size or area > width*height*.012:
        return False
    component = labels[y:y+component_height, x:x+component_width] == label
    rows = np.arange(y, y+component_height)+top
    slope = (x2-x1)/(y2-y1)
    relative_width = component.sum(axis=1)/((rows-horizon)*np.hypot(1., slope))
    nearby = (rows >= y1-height*.065) & (rows <= y2+height*.038)
    widths = relative_width[nearby]
    if len(widths) < 12:
        return False
    shaft = np.median(widths[len(widths)//2:])
    widened = np.count_nonzero(widths >= max(.125, 1.65*shaft))
    return np.median(widths) > .23 or widened >= max(5, round(height*.009))


def has_paint_ridge(line, lightness, horizon):
    # A real stripe has a brighter centre on both sides of its trajectory.
    (_, y1), (_, y2) = line['points']
    rows = np.linspace(y1+2, y2-2, 32)
    ys = np.rint(rows).astype(int)[:, None]
    offsets = np.array([-.25, -.19, -.14, -.03, 0., .03, .14, .19, .25])
    xs = line_x(line, rows)[:, None]+(rows-horizon)[:, None]*offsets
    xs = np.clip(np.rint(xs).astype(int), 0, lightness.shape[1]-1)
    profile = lightness[ys, xs]
    centre = profile[:, 3:6].max(axis=1).astype(float)
    flanks = np.maximum(np.median(profile[:, :3], axis=1), np.median(profile[:, 6:], axis=1))
    return (centre-flanks >= 6).mean() >= .29


def short_fragment_has_paint(points, evidence, lightness, horizon):
    """Require a finite-width stripe brighter than both sides of the fit."""
    if evidence['median_width_per_depth'] < .025:
        return False
    start, end = np.asarray(points)
    direction = end-start
    perpendicular = np.array([direction[1], -direction[0]])/np.linalg.norm(direction)
    centers = np.linspace(start, end, 32)
    depth = np.maximum(centers[:, 1]-horizon, 8.)
    offsets = np.array([-.16, -.11, -.07, -.025, 0., .025, .07, .11, .16])
    pixels = np.rint(centers[:, None, :] + (depth[:, None]*offsets)[..., None]*perpendicular).astype(int)
    xs = pixels[..., 0].clip(0, lightness.shape[1]-1)
    ys = pixels[..., 1].clip(0, lightness.shape[0]-1)
    profile = lightness[ys, xs]
    center = profile[:, 3:6].max(axis=1).astype(float)
    flank = np.maximum(np.median(profile[:, :3], axis=1), np.median(profile[:, 6:], axis=1))
    return float((center-flank >= 8.).mean()) >= .60


def suppress_non_lane_geometry(lines, lightness, saturation, yellow_paint, config):
    """Check complete paint shapes and reject edges outside a painted boundary."""
    if not lines:
        return [], []
    height, width = lightness.shape
    horizon = height*config.horizon_y
    top = max(int(horizon)+1, round(height*(config.road_start_y-.02)))
    bottom = min(height, round(height*(config.road_end_y+.035)))
    # A horizontal opening retains the whole directional symbol, including
    # paint that was lost when extracting thin, high-contrast edges.
    band = lightness[top:bottom]
    opening_width = max(9, round(width*.124)|1)
    response = cv2.morphologyEx(band, cv2.MORPH_TOPHAT, np.ones((1, opening_width), np.uint8))
    paint = ((band >= 128) & (saturation[top:bottom] <= 75) & (response >= 14)).astype(np.uint8)
    size = max(3, round(width*.003)|1)
    paint = cv2.morphologyEx(paint, cv2.MORPH_CLOSE, np.ones((size, size), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(paint)

    kept, rejected, boundaries, short_boundaries = [], [], [], []
    offsets = np.arange(-max(2, round(width*.003)), max(2, round(width*.003))+1)
    for line in lines:
        (_, y1), (_, y2) = line['points']
        ys = np.rint(np.linspace(y1, y2, 40)).astype(int).clip(0, height-1)
        xs = line_x(line, ys)
        core = np.clip(np.rint(xs[:, None]+offsets).astype(int), 0, width-1)
        yellow_support = float(yellow_paint[ys[:, None], core].any(axis=1).mean())
        if yellow_support >= .8 and y2-y1 >= height*.16:
            boundaries.append(line)
        elif config.refine_outer_lane_geometry and yellow_support >= .9 and y2-y1 >= height*.075:
            short_boundaries.append(line)

        origin = line['evidence_origin']
        reason = None
        if yellow_support < .5 and origin != 'wide_white_dash_chain':
            if has_widened_paint(line, labels, stats, core, ys, top, horizon, lightness.shape):
                reason = 'connected_paint_with_widened_shape'
            elif origin in ('white_dash_centres', 'outer_white_dashes') and not has_paint_ridge(line, lightness, horizon):
                reason = 'insufficient_paint_ridge'
        if reason:
            rejected.append({**line, 'reason': reason})
        else:
            kept.append(line)

    inside_road = []
    road_centre = width*config.vanishing_x
    for line in kept:
        (_, y1), (_, y2) = line['points']
        outside_boundary = False
        for boundary in boundaries:
            (_, b1), (xb, b2) = boundary['points']
            start, end = max(y1, b1), min(y2, b2)
            if line is boundary or end-start < max(height*.06, .43*(y2-y1)):
                continue
            side = np.sign(xb-road_centre)
            if abs(xb-road_centre) < .13*width:
                continue
            rows = np.linspace(start, end, 24)
            outward = side*(line_x(line, rows)-line_x(boundary, rows))
            if (outward > np.maximum(width*.006, (rows-horizon)*.075)).mean() >= .78:
                outside_boundary = True
                break
        # A partly visible boundary can identify a nearby outer curb. Limit
        # this check to ordinary white-dash fits and a narrow band of overlap.
        if not outside_boundary and line['evidence_origin'] == 'white_dash_centres':
            for boundary in short_boundaries:
                (_, b1), (xb, b2) = boundary['points']
                start, end = max(y1, b1), min(y2, b2)
                if line is boundary or abs(xb-road_centre) < width*.19 or end-start < height*.026:
                    continue
                rows = np.linspace(start, end, 24)
                outward = np.sign(xb-road_centre)*(line_x(line, rows)-line_x(boundary, rows))
                if ((outward >= width*.015) & (outward <= width*.082)).mean() >= .8:
                    outside_boundary = True
                    break
        if outside_boundary:
            rejected.append({**line, 'reason': 'outside_painted_road_boundary'})
        else:
            inside_road.append(line)
    return inside_road, rejected


def elongated_markings(mask, minimum_aspect_ratio):
    """Keep slender painted components and reject broad/branched markings."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    kept = np.zeros_like(mask)
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] < 12:
            continue
        left, top, width, height, _ = stats[label]
        region = labels[top:top+height, left:left+width] == label
        y, x = np.where(region)
        if len(x) < 5:
            continue
        _, (side_a, side_b), _ = cv2.minAreaRect(np.column_stack((x, y)).astype(np.float32))
        long_side, short_side = max(side_a, side_b), max(1., min(side_a, side_b))
        if long_side/short_side >= minimum_aspect_ratio:
            kept[top:top+height, left:left+width][region] = 255
    return kept


def segment_geometry(segment, width, height, config, maximum_slope=STANDARD_MAX_SLOPE):
    """Reject transverse edges and lines inconsistent with road perspective."""
    x1, y1, x2, y2 = map(float, segment)
    dx, dy = x2-x1, y2-y1
    length = float(np.hypot(dx, dy))
    if abs(dy) < max(7., height*.018) or length < height*config.minimum_segment_fraction:
        return None
    slope = dx/dy
    if abs(slope) > maximum_slope:
        return None
    intercept = x1-slope*y1
    horizon_x = slope*height*config.horizon_y+intercept
    if abs(horizon_x-width*config.vanishing_x) > width*config.vanishing_tolerance:
        return None
    bottom_x = slope*height*config.road_end_y+intercept
    if not -.15*width <= bottom_x <= 1.15*width:
        return None
    return {'slope': slope, 'intercept': intercept, 'length': length,
            'bottom_x': bottom_x, 'points': [[x1, y1], [x2, y2]]}


def detect_lane_geometry(image, config=None):
    """Return supported line fragments and a diagnostic marking mask.

    This classical baseline has no learned weights. The road-view bounds and
    vanishing-point tolerance are camera assumptions, reported with results.
    """
    if config is None:
        config = SHORT_FRAGMENT_CONFIG
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError('Expected uint8 BGR image with three channels')
    height, width = image.shape[:2]
    if min(height, width) < 64:
        raise ValueError('Image too small for lane geometry baseline')
    if not 0 <= config.horizon_y < config.road_start_y < config.road_end_y <= 1:
        raise ValueError('Invalid camera road-view bounds')
    top_y, bottom_y = int(height*config.road_start_y), int(height*config.road_end_y)
    dash_top = max(int(height*config.horizon_y)+1, top_y-round(height*.013))
    suppress_top = max(int(height*config.horizon_y)+1, round(height*(config.road_start_y-.02)))
    suppress_bottom = min(height, round(height*(config.road_end_y+.035)))
    radius = max(9, int(round(width*.025)) | 1)
    pad = radius + max(20, round(width/24), int(round(height*.08))) + 4
    band_top = max(0, min(top_y, dash_top, suppress_top) - pad)
    band_bottom = min(height, max(bottom_y+1, suppress_bottom) + pad)

    band = image[band_top:band_bottom]
    band_hls = cv2.cvtColor(band, cv2.COLOR_BGR2HLS)
    band_hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    band_lightness = band_hls[:, :, 1]
    th_pad = radius + 2
    th_top = max(band_top, min(top_y, dash_top) - th_pad)
    th_bottom = min(band_bottom, bottom_y + 1 + th_pad)
    th_rel0 = th_top - band_top
    th_rel1 = th_bottom - band_top
    th_local_bright = cv2.morphologyEx(
        band_lightness[th_rel0:th_rel1], cv2.MORPH_TOPHAT,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius, radius)),
    )
    band_local_bright = np.zeros_like(band_lightness)
    band_local_bright[th_rel0:th_rel1] = th_local_bright
    band_white = (band_lightness >= 145) & (band_hls[:, :, 2] <= 95) & (band_local_bright >= 18)
    band_yellow = ((band_hsv[:, :, 0] >= 13) & (band_hsv[:, :, 0] <= 40)
                   & (band_hsv[:, :, 1] >= 75) & (band_hsv[:, :, 2] >= 95))

    lightness = np.zeros((height, width), dtype=np.uint8)
    sat_hsv = np.zeros((height, width), dtype=np.uint8)
    local_bright = np.zeros((height, width), dtype=np.uint8)
    full_paint = np.zeros((height, width), dtype=bool)
    neutral_paint = np.zeros((height, width), dtype=bool)
    yellow_paint = np.zeros((height, width), dtype=bool)

    lightness[band_top:band_bottom] = band_lightness
    sat_hsv[band_top:band_bottom] = band_hsv[:, :, 1]
    local_bright[band_top:band_bottom] = band_local_bright
    full_paint[band_top:band_bottom] = ((band_lightness >= 130) & (band_hls[:, :, 2] <= 110)) | band_yellow
    neutral_paint[band_top:band_bottom] = (band_lightness >= 142) & (band_hsv[:, :, 1] <= 51)
    yellow_paint[band_top:band_bottom] = (
        (band_hsv[:, :, 0] >= 13) & (band_hsv[:, :, 0] <= 30)
        & (band_hsv[:, :, 1] >= 45) & (band_lightness >= 112)
    )

    polygon = np.array([[int(width*.23), top_y], [int(width*.77), top_y],
                        [width-1, bottom_y], [0, bottom_y]], dtype=np.int32)
    roi_sub = np.zeros((bottom_y + 1 - top_y, width), dtype=np.uint8)
    poly_sub = polygon.copy()
    poly_sub[:, 1] -= top_y
    cv2.fillPoly(roi_sub, [poly_sub], 255)

    rel_start = top_y - band_top
    rel_end = bottom_y + 1 - band_top
    sub_paint = np.where(band_white[rel_start:rel_end] | band_yellow[rel_start:rel_end], 255, 0).astype(np.uint8)
    sub_paint = cv2.bitwise_and(sub_paint, roi_sub)

    fragment_mask = None
    if config.recover_dashed_fragments:
        fragment_mask = np.zeros((height, width), dtype=np.uint8)
        fragment_mask[top_y:bottom_y+1] = elongated_markings(sub_paint, 2.5)
    sub_mask = elongated_markings(sub_paint, config.minimum_marking_aspect_ratio)
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[top_y:bottom_y+1] = sub_mask
    edges = cv2.Canny(mask, 50, 150)
    raw = cv2.HoughLinesP(edges, 1, np.pi/360, threshold=12,
                          minLineLength=max(12, int(height*config.minimum_segment_fraction)),
                          maxLineGap=max(5, int(height*.022)))
    candidates = []
    maximum_slope = 2.8 if config.refine_lane_candidates else STANDARD_MAX_SLOPE
    if raw is not None:
        for segment in np.asarray(raw).reshape(-1, 4):
            geometry = segment_geometry(segment, width, height, config, maximum_slope)
            if geometry is not None:
                candidates.append(geometry)
    clusters = []
    for candidate in sorted(candidates, key=lambda row: row['length'], reverse=True):
        # A steep outer stripe may pass close to a regular line at the horizon.
        # Fit each group separately so recovery cannot change the regular fit.
        origin = STEEP_WHITE_ORIGIN if abs(candidate['slope']) > STANDARD_MAX_SLOPE else 'hough_segments'
        compatible = [group for group in clusters
                      if origin == group['origin']
                      and abs(candidate['bottom_x']-group['bottom_x']) < width*config.cluster_bottom_distance_fraction
                      and abs(candidate['slope']-group['slope']) < .20]
        if compatible:
            group = min(compatible, key=lambda item: abs(item['bottom_x']-candidate['bottom_x']))
            group['segments'].append(candidate)
            weights = np.array([item['length'] for item in group['segments']])
            group['bottom_x'] = float(np.average([item['bottom_x'] for item in group['segments']], weights=weights))
            group['slope'] = float(np.average([item['slope'] for item in group['segments']], weights=weights))
        else:
            clusters.append({'segments': [candidate], 'bottom_x': candidate['bottom_x'],
                             'slope': candidate['slope'], 'origin': origin})
    if fragment_mask is not None:
        clusters.extend(dashed_fragment_groups(fragment_mask, width, height, config))
    lines, rejected_lines, rejected_color = [], [], []
    for group in clusters:
        points = np.array([point for segment in group['segments'] for point in segment['points']], dtype=np.float32)
        y = points[:, 1]
        span = float(y.max()-y.min())
        if span < height*config.minimum_vertical_span_fraction:
            continue
        fitted = cv2.fitLine(points, cv2.DIST_HUBER, 0, .01, .01).reshape(-1)
        vx, vy, cx, cy = map(float, fitted)
        if abs(vy) < .1:
            continue
        slope = vx/vy
        intercept = cx-slope*cy
        y_start, y_end = max(top_y, int(y.min())), min(bottom_y, int(y.max()))
        if y_end <= y_start:
            continue
        samples_y = np.arange(y_start, y_end+1)
        samples_x = np.rint(slope*samples_y+intercept).astype(int)
        eligible = (samples_x >= 0) & (samples_x < width)
        valid_y, valid_x = samples_y[eligible], samples_x[eligible]
        if not len(valid_y):
            continue
        # Verify image evidence along the fitted geometry, tolerating the two
        # painted edges and normal lane-dash gaps.
        hit = np.zeros(len(valid_y), dtype=bool)
        evidence_mask = fragment_mask if group['origin'] == 'separated_paint_fragments' else mask
        for offset in range(-5, 6):
            hit |= evidence_mask[valid_y, np.clip(valid_x+offset, 0, width-1)] > 0
        supported_rows = int(hit.sum())
        if group['origin'] == 'separated_paint_fragments':
            supported_positions = np.flatnonzero(hit)
            gaps = np.diff(supported_positions)-1
            if not len(gaps) or int(gaps.max()) < height*.025:
                continue
        minimum_support = .045 if group['origin'] == 'separated_paint_fragments' else config.minimum_support_fraction
        if supported_rows < height*minimum_support:
            continue
        points = [[float(slope*y_start+intercept), y_start],
                  [float(slope*y_end+intercept), y_end]]
        evidence = marking_width_evidence(full_paint, points, height*config.horizon_y)
        if (group['origin'] == 'separated_paint_fragments' and evidence['median_width_pixels'] is not None
                and evidence['median_width_pixels'] > width*config.maximum_dashed_width_fraction):
            rejected_lines.append({'points': points, 'paint_width': evidence, 'reason': 'recovered_fragment_paint_too_broad'})
            continue
        maximum_width = (config.maximum_dashed_paint_width_per_depth
                         if group['origin'] == 'separated_paint_fragments' else config.maximum_paint_width_per_depth)
        # Relax the width limit only for a long fit following continuous yellow paint.
        if config.refine_lane_candidates and group['origin'] == 'hough_segments' and span >= height*.16:
            lateral = np.clip(valid_x[:, None]+np.arange(-3, 4), 0, width-1)
            yellow_rows = yellow_paint[valid_y[:, None], lateral].any(axis=1)
            if yellow_rows.mean() >= .85:
                maximum_width = max(maximum_width, .105)
        if evidence['samples'] < 8 or evidence['median_width_per_depth'] > maximum_width:
            rejected_lines.append({'points': points, 'paint_width': evidence,
                                   'reason': 'insufficient_width_evidence' if evidence['samples'] < 8 else 'paint_too_broad_for_lane_stripe'})
            continue
        if (config.check_short_fragment_profile and group['origin'] != 'separated_paint_fragments'
                and (span < height*PREVIOUS_LANE_CONFIG.minimum_vertical_span_fraction
                     or supported_rows < height*PREVIOUS_LANE_CONFIG.minimum_support_fraction)
                and not short_fragment_has_paint(points, evidence, lightness, height*config.horizon_y)):
            rejected_lines.append({'points': points, 'paint_width': evidence,
                                   'reason': 'insufficient_short_fragment_paint_profile'})
            continue
        steep_white = group['origin'] == STEEP_WHITE_ORIGIN
        if config.check_marking_color or steep_white:
            lateral = np.clip(valid_x[:, None]+np.arange(-6, 7), 0, width-1)
            on_white = neutral_paint[valid_y[:, None], lateral].any(axis=1)
            on_yellow = yellow_paint[valid_y[:, None], lateral].any(axis=1)
            if steep_white and (on_white.mean() < .65 or on_yellow.mean() > .2):
                rejected_color.append(points)
                continue
            # Roadside vegetation may look yellow in isolated bright pixels.
            # A coloured stripe should have paint evidence throughout its fit.
            if config.check_marking_color and (float((on_white | on_yellow)[hit].mean()) < .62
                    or (on_white.mean() < .16 and on_yellow.mean() < .62)):
                rejected_color.append(points)
                continue
        lines.append({'points': points,
                      'vertical_span_pixels': span, 'supported_rows': supported_rows,
                      'support_ratio': supported_rows/len(valid_y),
                      'paint_width': evidence,
                      'evidence_origin': group['origin'],
                      'supporting_hough_segments': len(group['segments'])})
    if config.recover_dashed_fragments and config.recover_white_dash_centres:
        dash_mask = np.zeros((height, width), dtype=np.uint8)
        d_rel0, d_rel1 = dash_top - band_top, bottom_y + 1 - band_top
        dash_mask[dash_top:bottom_y+1] = (
            (band_lightness[d_rel0:d_rel1] >= 145)
            & (band_hsv[d_rel0:d_rel1, :, 1] <= 52)
            & (band_local_bright[d_rel0:d_rel1] >= 17)
        )
        lines.extend(white_dash_tracks(dash_mask, config))
        broad_mask = np.zeros_like(dash_mask)
        broad_mask[dash_top:bottom_y+1] = neutral_paint[dash_top:bottom_y+1]
        lines.extend(wide_white_dash_tracks(broad_mask, config))
    lines = merge_duplicate_lines(lines, width)
    rejected_non_lane = []
    if config.reject_non_lane_geometry:
        lines, rejected_non_lane = suppress_non_lane_geometry(lines, lightness, sat_hsv, yellow_paint, config)
    return {'lines': lines, 'marking_mask': mask, 'camera_roi': polygon.tolist(),
            'rejected_width_candidates': rejected_lines,
            'rejected_color_candidates': rejected_color,
            'rejected_non_lane_candidates': rejected_non_lane,
            'configuration': asdict(config), 'raw_hough_segments': 0 if raw is None else len(raw),
            'perspective_consistent_segments': len(candidates)}


def draw_lane_geometry(image, result):
    canvas = image.copy()
    for line in result['lines']:
        points = np.rint(line['points']).astype(np.int32)
        cv2.polylines(canvas, [points], False, (70, 220, 255), 4, cv2.LINE_AA)
    return canvas
