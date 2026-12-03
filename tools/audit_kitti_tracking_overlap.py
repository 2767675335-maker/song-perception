#!/usr/bin/env python3
"""Count labeled KITTI Tracking frames after excluding any Song Object drive."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re
from zipfile import ZipFile

from audit_sequence_split import ROOT


SPLITS = ('train', 'val', 'holdout')
CLASSES = ('Car', 'Pedestrian', 'Cyclist')


def song_drives():
    mapping = ROOT / 'outputs/sequence_audit/current_split/frame_mapping.csv'
    split_dir = ROOT / 'data/processed/kitti_three_class_seed666/ImageSets'
    with mapping.open(newline='') as stream:
        rows = {row['object_id']: row['drive'] for row in csv.DictReader(stream)}
    split_ids = {split: (split_dir / f'{split}.txt').read_text().split() for split in SPLITS}
    all_ids = [frame for ids in split_ids.values() for frame in ids]
    if len(all_ids) != 7481 or len(set(all_ids)) != 7481 or set(all_ids) != rows.keys():
        raise ValueError('Song sequence mapping must cover all 7,481 Object frames')
    result = {split: Counter(rows[frame] for frame in ids) for split, ids in split_ids.items()}
    if len(set().union(*result.values())) != sum(map(len, result.values())):
        raise ValueError('Expected the three current Song splits to have disjoint drives')
    return result


def read_crosswalk(path):
    sequences = {}
    with path.open(newline='', encoding='utf-8-sig') as stream:
        for row in csv.DictReader(stream):
            sequence = row['sequence'].strip()
            drive = row['drive'].strip()
            if (not re.fullmatch(r'\d{4}', sequence) or sequence in sequences
                    or not re.fullmatch(r'\d{4}_\d{2}_\d{2}_drive_\d{4}_sync', drive)):
                raise ValueError(f'Invalid or duplicate Tracking crosswalk row {row}')
            sequences[sequence] = drive
    return sequences


def read_frame_ranges(path):
    ranges = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        sequence, _, start, end = line.split()
        if sequence in ranges or not 0 <= int(start) <= int(end):
            raise ValueError(f'Invalid Tracking frame range {line}')
        ranges[sequence] = range(int(start), int(end) + 1)
    if not ranges:
        raise ValueError('The Tracking training seqmap is empty')
    return ranges


def count_labels(content, frames):
    counts = Counter()
    tracks = {category: set() for category in CLASSES}
    pedestrian_frames = set()
    clear_frames, clear_tracks = set(), set()
    for line in content.splitlines():
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 17:
            raise ValueError(f'Expected 17 fields in a KITTI Tracking ground-truth row: {line}')
        frame, track = map(int, fields[:2])
        if frame not in frames:
            raise ValueError(f'Label found outside its sequence range at frame {frame}')
        category = fields[2]
        if category not in CLASSES:
            continue
        if track < 0:
            raise ValueError(f'Invalid {category} track ID {track}')
        counts[category] += 1
        tracks[category].add(track)
        if category != 'Pedestrian':
            continue
        pedestrian_frames.add(frame)
        height = float(fields[9]) - float(fields[7])
        if height > 25 and float(fields[3]) == 0 and 0 <= int(fields[4]) <= 1:
            counts['pedestrian_25px_untruncated_visible'] += 1
            clear_frames.add(frame)
            clear_tracks.add(track)
    return {
        **{category: counts[category] for category in CLASSES},
        'car_tracks': len(tracks['Car']),
        'pedestrian_frames': len(pedestrian_frames),
        'pedestrian_tracks': len(tracks['Pedestrian']),
        'cyclist_tracks': len(tracks['Cyclist']),
        'pedestrian_25px_untruncated_visible': counts['pedestrian_25px_untruncated_visible'],
        'pedestrian_25px_untruncated_visible_frames': len(clear_frames),
        'pedestrian_25px_untruncated_visible_tracks': len(clear_tracks),
    }


def verify_calibration(path, sequences):
    with ZipFile(path) as archive:
        calibrations = {}
        for member in archive.namelist():
            match = re.search(r'(?:^|/)training/calib/(\d{4})\.txt$', member)
            if match:
                sequence = match[1]
                if sequence in calibrations:
                    raise ValueError(f'Duplicate training calibration file for {sequence}')
                calibrations[sequence] = member
        if calibrations.keys() != sequences:
            raise ValueError('The training calibration ZIP and seqmap must cover the same sequences')
        for member in calibrations.values():
            keys = {line.split(':', 1)[0].strip() for line in archive.read(member).decode().splitlines()}
            if ('P2' not in keys or not keys & {'R_rect', 'R0_rect'}
                    or not keys & {'Tr_velo_cam', 'Tr_velo_to_cam'}):
                raise ValueError(f'Missing camera or LiDAR calibration in {member}')


def audit(seqmap, crosswalk, labels, calibration=None):
    ranges = read_frame_ranges(seqmap)
    drives = read_crosswalk(crosswalk)
    if set(drives) - ranges.keys():
        raise ValueError('Crosswalk contains sequences outside the Tracking training seqmap')
    if calibration is not None:
        verify_calibration(calibration, ranges.keys())
    known = song_drives()
    results = []
    with ZipFile(labels) as archive:
        members = {}
        for member in archive.namelist():
            match = re.search(r'(?:^|/)label_02/(\d{4})\.txt$', member)
            if match:
                sequence = match[1]
                if sequence in members:
                    raise ValueError(f'Duplicate Tracking label file for {sequence}')
                members[sequence] = member
        if members.keys() != ranges.keys():
            raise ValueError('The Tracking label ZIP and training seqmap must cover the same sequences')
        for sequence, frames in sorted(ranges.items()):
            drive = drives.get(sequence)
            overlap = {split: known[split][drive] for split in SPLITS if drive in known[split]}
            status = 'unmapped' if drive is None else 'shared_drive' if overlap else 'different_drive'
            results.append({
                'sequence': sequence, 'raw_drive': drive, 'status': status,
                'song_frames_in_drive': overlap, 'frames': len(frames),
                **count_labels(archive.read(members[sequence]).decode(), frames),
            })
    count_fields = [key for key, value in results[0].items() if isinstance(value, int)]
    groups = {}
    for status in ('shared_drive', 'different_drive', 'unmapped'):
        group = [row for row in results if row['status'] == status]
        groups[status] = {
            'sequences': len(group),
            **{key: sum(row[key] for row in group) for key in count_fields},
        }
    return {
        'song_drive_counts': {split: len(known[split]) for split in SPLITS},
        'overlap_unit': 'raw capture drive; geographic route overlap is unverified',
        'crosswalk_source': str(crosswalk),
        'complete_crosswalk': len(drives) == len(ranges),
        'calibration_zip': str(calibration) if calibration is not None else None,
        'pedestrian_subset': 'conservative Moderate proxy: bbox height > 25 px, truncation code 0, occlusion 0 or 1',
        'totals': groups,
        'sequences': results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seqmap', type=Path, required=True, help='KITTI Tracking training seqmap')
    parser.add_argument('--crosswalk', type=Path, required=True, help='Verified CSV with sequence,drive columns')
    parser.add_argument('--labels', type=Path, required=True, help='KITTI data_tracking_label_2.zip')
    parser.add_argument('--calib', type=Path, help='KITTI data_tracking_calib.zip')
    args = parser.parse_args()
    print(json.dumps(audit(args.seqmap, args.crosswalk, args.labels, args.calib), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
