#!/usr/bin/env python3
"""Validate a manual-review export against the small local review seed."""
import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORDER = ['straight', 'left', 'right', 'u_turn']


def points_valid(points, size, minimum, polygon=False):
    if not isinstance(points, list) or len(points) < minimum:
        raise ValueError('Too few vertices')
    for point in points:
        if not isinstance(point, list) or len(point) != 2:
            raise ValueError('Invalid point')
        for v, limit in zip(point, size):
            if type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v < limit:
                raise ValueError('Nonfinite or out-of-image vertex')
    if len(set(tuple(p) for p in points)) < minimum:
        raise ValueError('Degenerate points')
    if polygon:
        area2 = sum(a[0]*b[1]-a[1]*b[0] for a,b in zip(points, points[1:]+points[:1]))
        if abs(area2) < 2:
            raise ValueError('Polygon area below one pixel')


def validate(review, seed, bundle):
    if review.get('schema') != 'song_company_lane_review_v1' or review.get('direction_order') != ORDER:
        raise ValueError('Wrong schema/direction order')
    if review.get('background_policy') != 'unreviewed_pixels_ignore':
        raise ValueError('Unreviewed pixels must remain ignored')
    seeds = {f['frame']:f for f in seed['frames']}
    rows = review.get('frames', [])
    if len(rows) != len(seeds) or {f['frame'] for f in rows} != set(seeds):
        raise ValueError('Frame list differs from seed')
    arrows = lanes = ignores = pending = 0
    directions = dict.fromkeys(ORDER, 0)
    for frame in rows:
        src = seeds[frame['frame']]
        for key in ('image','image_size','source_frame_sha256','camera_sha256'):
            if frame.get(key) != src[key]:
                raise ValueError('Changed provenance: '+key)
        path = (bundle/src['image']).resolve()
        if bundle.resolve() not in path.parents or hashlib.sha256(path.read_bytes()).hexdigest() != src['camera_sha256']:
            raise ValueError('Local image copy missing or changed')
        for key in ('pending_arrow_count','excluded_arrow_count'):
            if type(frame.get(key)) is not int or frame[key] < 0:
                raise ValueError('Invalid review counts')
        added = frame.get('manual_added_arrow_count', 0)
        if type(added) is not int or added < 0:
            raise ValueError('Invalid manual arrow count')
        if len(frame['arrows'])+frame['pending_arrow_count']+frame['excluded_arrow_count'] != len(src['arrows'])+added:
            raise ValueError('Review counts do not cover seed arrows')
        pending += frame['pending_arrow_count']
        originals = {a['element_id']:a for a in src['arrows']}
        seen = set()
        for item in frame['arrows']:
            key = item['element_id']
            if key in seen or item.get('review_status') != 'accepted':
                raise ValueError('Unaccepted, duplicate, or unknown arrow')
            seen.add(key)
            if key in originals:
                original = originals[key]
                for field in ('source_symbol_type','source_field','global_element_id'):
                    if item.get(field) != original.get(field):
                        raise ValueError('Source arrow provenance changed')
            elif not (isinstance(key, str) and key.startswith('manual_')
                      and item.get('source_field') == 'manual_image_review'
                      and item.get('source_symbol_type') is None
                      and item.get('global_element_id') is None):
                raise ValueError('Invalid manually added arrow provenance')
            ds = item.get('directions')
            if not isinstance(ds,list) or not ds or len(ds) != len(set(ds)) or any(d not in ORDER for d in ds):
                raise ValueError('Invalid directions')
            expected = [int(d in ds) for d in ORDER]
            if item.get('direction_targets') != expected:
                raise ValueError('Direction vector differs from directions')
            points_valid(item['polygon_uv'], src['image_size'], 3, polygon=True)
            arrows += 1
            for d in ds:
                directions[d] += 1
        if sum(a['element_id'] not in originals for a in frame['arrows']) > added:
            raise ValueError('Manual arrow count below exported additions')
        for item in frame['manual']:
            if item.get('kind') not in ('ignore','lane'):
                raise ValueError('Unknown manual object')
            is_ignore = item['kind'] == 'ignore'
            points_valid(item['points'],src['image_size'],3 if is_ignore else 2,polygon=is_ignore)
            ignores += int(is_ignore)
            lanes += int(not is_ignore)
    return {'format_validation':'passed','frames':len(rows),'accepted_arrows':arrows,
            'direction_counts':directions,'pending_arrows':pending,'manual_lane_polylines':lanes,
            'ignore_polygons':ignores,'training_ready':False,
            'limits':'Format/provenance validation only. Pixel alignment, polygon topology, annotation completeness and dataset split still require review.'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',required=True,type=Path)
    p.add_argument('--bundle',type=Path,default=ROOT/'outputs/company_lane_test/manual_review')
    a = p.parse_args()
    try:
        result = validate(json.loads(a.input.read_text()),json.loads((a.bundle/'seed.json').read_text()),a.bundle)
    except (ValueError, KeyError, TypeError, OSError) as error:
        raise SystemExit(f'[FAIL] {error}') from error
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
