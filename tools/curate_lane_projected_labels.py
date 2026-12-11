"""Remove out-of-scope and visibly incorrect positives from a frozen projection set."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluate_lane_holdout import ROOT, digest, dump, lane_overlaps, rasterize
from evaluate_lane_temporal_warp import SOURCE
from extract_lane_visible_projection import projected_dividers
from train_visible_lane_segments import read_road_group


# Company line-type IDs are recorded in docs/road_markings/dataset_candidates.md.
EXCLUDED_TYPES = (6, 100)
MIN_PROJECTED_COVERAGE = .60


def remove_excluded(rows, document, dimensions):
    before = rasterize(item['points'] for item in projected_dividers(document, dimensions))
    after = rasterize(item['points'] for item in projected_dividers(document, dimensions,
                                                                   excluded_types=EXCLUDED_TYPES))
    masks = rasterize(rows)
    if len(masks) != len(rows):
        raise ValueError('A candidate does not meet the minimum line length')
    original = lane_overlaps(masks, before).max(axis=1, initial=0.)
    allowed = lane_overlaps(masks, after).max(axis=1, initial=0.)
    return {index for index, (raw, cleaned) in enumerate(zip(original, allowed, strict=True), 1)
            if raw >= MIN_PROJECTED_COVERAGE and cleaned < MIN_PROJECTED_COVERAGE}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--review', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source, review, output = (path.resolve() for path in (args.input, args.review, args.output))
    data_root = ROOT/'data/processed'
    if source.parent != data_root or output.parent != data_root or output.exists() or not review.is_relative_to(ROOT):
        parser.error('Use review data in Song and a new output under data/processed')
    source_manifest = source/'manifest.json'
    source_labels = source/'annotations.json'
    manifest = json.loads(source_manifest.read_bytes())
    reviewed = json.loads(review.read_bytes())
    if reviewed['annotations_sha256'] != digest(source_labels):
        raise ValueError('Visual review refers to different labels')
    rows = {row['frame']: row for row in read_road_group(source)}
    if set(reviewed['frames']) - rows.keys():
        raise ValueError('Visual review refers to unknown frames')
    labels, records, totals = {}, {}, defaultdict(Counter)
    for entry in manifest['frames']:
        frame = entry['frame']
        if entry.get('supervision') != 'positive_only':
            raise ValueError(f'{frame}: expected positive-only labels')
        lines = rows[frame]['lines']
        capture = SOURCE/entry['collection']/entry['clip']
        path = capture/'result/bev/labeler_output/frame_labels'/entry['source_annotation']
        if digest(path) != entry['source_annotation_sha256']:
            raise ValueError(f'{frame}: source annotation has changed')
        document = json.loads(path.read_bytes())
        camera = next(camera for camera in document['visibility_meta']['cameras'] if camera['channel'] == 'CAM_FRONT')
        if Path(camera['data_path']).name != entry['source_file']:
            raise ValueError(f'{frame}: source camera entry differs')
        type_rejections = remove_excluded(lines, document, camera['camera_image_size'])
        flagged = reviewed['frames'].get(frame, {})
        visual = {int(index) for index in flagged.get('reject', {})}
        uncertain = {int(index) for index in flagged.get('uncertain', {})}
        if visual & uncertain or any(not 1 <= index <= len(lines) for index in visual | uncertain):
            raise ValueError(f'{frame}: invalid visual-review indices')
        rejected = type_rejections | visual | uncertain
        kept = [line for index, line in enumerate(lines, 1) if index not in rejected]
        labels[frame] = {'reviewed': True, 'lines': kept}
        records[frame] = {'input': len(lines), 'kept': len(kept), 'excluded_type': sorted(type_rejections), **flagged}
        totals[entry['lighting']].update(frames=1, input=len(lines), kept=len(kept), rejected=len(rejected),
                                        type_rejections=len(type_rejections), visual_rejections=len(visual),
                                        visual_uncertain=len(uncertain))
        entry['image'] = f'../{source.name}/{entry["image"]}'
    with TemporaryDirectory(dir=data_root) as temporary:
        stage = Path(temporary)/output.name
        stage.mkdir()
        curated_manifest = stage/'manifest.json'
        manifest.pop('clip_statistics', None)
        manifest.update(source_manifest_sha256=digest(source_manifest), audit='audit.json',
                        selection='Same ordered frames as source. Removed selected positives, other pixels are unknown.')
        curated_manifest.write_text(dump(manifest))
        (stage/'annotations.json').write_text(dump({'schema': 'song_lane_holdout_labels_v1',
                                                    'manifest_sha256': digest(curated_manifest), 'frames': labels}))
        (stage/'audit.json').write_text(dump({'source_annotations_sha256': digest(source_labels),
                                             'review_sha256': digest(review), 'excluded_types': EXCLUDED_TYPES,
                                             'min_projected_coverage': MIN_PROJECTED_COVERAGE,
                                             'groups': totals, 'frames': records}))
        stage.rename(output)
    print(dump(totals), end='')


if __name__ == '__main__':
    main()
