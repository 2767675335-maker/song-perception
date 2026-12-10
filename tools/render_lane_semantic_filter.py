"""Render the CLRerNet baseline and semantic-filter comparison."""
import json
from pathlib import Path

import cv2
import numpy as np

from evaluate_lane_holdout import OUTPUT, SIZE
from review_lane_bev_overlay import draw, panel
from run_clrernet_cpu import WEIGHTS
from tools.evaluate_lane_semantics_on_clrernet import RESULTS


def main():
    report = json.loads((RESULTS / 'report.json').read_bytes())
    predictions = json.loads((OUTPUT / 'predictions.json').read_bytes())['frames']
    annotations = json.loads((OUTPUT / 'annotations_assistant_audit_v2.json').read_bytes())['frames']
    manifest = json.loads((OUTPUT / 'blind/manifest.json').read_bytes())
    cards = []
    for entry in manifest['frames']:
        frame = entry['frame']
        image = cv2.imread(str(OUTPUT / 'blind' / entry['image']))
        references = annotations[frame]['lines']
        all_lines = predictions[frame]['clrernet']
        scores = next(row['candidate_semantic_scores'] for row in report['frames']
                      if row['frame'] == frame)
        selected = [line for line, score in zip(all_lines, scores, strict=True) if score >= .5]
        panels = [panel(draw(image, [{'points': line} for line in references], (215, 140, 235)),
                        f'{frame} | Reference'), panel(draw(image, [{'points': line} for line in all_lines], (60, 245, 245)),
                                                       'CLRerNet 0.41'), panel(
            draw(image, [{'points': line} for line in selected], (60, 245, 245)), 'Semantic score >= 0.50')]
        cards.append(np.hstack(panels))
    destination = RESULTS / 'comparison.jpg'
    if not cv2.imwrite(str(destination), np.vstack(cards), [cv2.IMWRITE_JPEG_QUALITY, 94]):
        raise OSError('Could not save comparison image')
    print(destination)


if __name__ == '__main__':
    main()
