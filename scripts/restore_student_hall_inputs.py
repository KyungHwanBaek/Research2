#!/usr/bin/env python3
"""Restore the historical RGB input layout from an official extracted sequence.

No LiDAR fields/files are read. Download original data separately; this script
does not redistribute photos. Existing output images are checked, not replaced.
"""
from pathlib import Path
import argparse
import hashlib
import json
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def pixels_sha(image):
    return hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, required=True, help='Extracted 01-26-15-41-24 directory containing calibration.npz and timestamp folders')
    p.add_argument('--output', type=Path, default=ROOT / 'experiments/student_hall_refinement_20261027/sfm_full/images')
    p.add_argument('--manifest', type=Path, default=ROOT / 'docs/student_hall_rgb_input_manifest.json')
    a = p.parse_args()
    manifest = json.loads(a.manifest.read_text(encoding='utf-8'))
    cal = np.load(a.dataset / 'calibration.npz')
    maps = {}
    for side in ['left', 'right']:
        K = cal['mtx_' + side]
        maps[side] = cv2.initUndistortRectifyMap(K, cal['dist_' + side], None, K, (1440, 1080), cv2.CV_32FC1)
    verified = 0
    for row in manifest['images']:
        output = a.output / row['name']
        if output.exists():
            image = cv2.imread(str(output))
            if image is None or pixels_sha(image) != row['BGR_pixels_sha256']:
                raise RuntimeError(f'Existing image differs; refusing to replace: {output}')
        else:
            src = a.dataset / row['timestamp'] / 'rgb' / (row['side'] + '_distorted.png')
            image = cv2.imread(str(src))
            if image is None:
                raise FileNotFoundError(src)
            image = cv2.remap(image, *maps[row['side']], cv2.INTER_LINEAR)
            if pixels_sha(image) != row['BGR_pixels_sha256']:
                raise RuntimeError(f'Restored pixels do not match historical input: {src}. Check data/calibration/OpenCV version.')
            output.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(output), image):
                raise OSError(output)
        verified += 1
    print('RESTORED_OR_VERIFIED', verified, 'RGB images; exact decoded pixel hashes match.')


if __name__ == '__main__':
    main()
