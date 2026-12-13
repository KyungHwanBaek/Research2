#!/usr/bin/env python3
"""Small numerical checks for coordinate, depth and anchor operations."""
import numpy as np
from scipy.spatial.transform import Rotation
from common import align_cameras, resize_K, zbuffer
from run import fit_rgb_depth


def main():
    # A known Sim(3) must be recovered without changing individual camera poses.
    rng = np.random.default_rng(32)
    pred = np.repeat(np.eye(4)[None], 9, axis=0)
    pred[:, :3, :3] = Rotation.from_rotvec(rng.normal(0, .1, (9, 3))).as_matrix()
    pred[:, :3, 3] = rng.normal(size=(9, 3))
    R = Rotation.from_rotvec([.1, -.2, .3]).as_matrix()
    target = pred.copy()
    target[:, :3, :3] = R @ pred[:, :3, :3]
    target[:, :3, 3] = 2.7 * (pred[:, :3, 3] @ R.T) + [3, 4, 5]
    s, rr, t, rmse = align_cameras(pred, target)
    assert abs(s - 2.7) < 1e-10 and np.max(abs(rr - R)) < 1e-10 and rmse < 1e-10
    degenerate = pred.copy(); degenerate[:, :3, 3] = 0
    try:
        align_cameras(degenerate, target)
    except ValueError:
        pass
    else:
        raise AssertionError('Degenerate translation must not silently set a scale')
    # Optical z is not Euclidean ray range; frontmost point wins per pixel.
    K = np.array([[2., 0, 2], [0, 2., 2], [0, 0, 1]])
    d = zbuffer(np.array([[0, 0, 5], [0, 0, 3], [2, 0, 4], [0, 0, -2]]), K, np.eye(4), (5, 5))
    assert d[2, 2] == 3 and d[2, 3] == 4 and np.count_nonzero(d) == 2
    kk = resize_K(K, (5, 5), (10, 10))
    assert kk[0, 2] == 4.5 and kk[0, 0] == 4
    # Known synthetic affine depth bias should be corrected on unused RGB anchors.
    yy, xx = np.indices((70, 90))
    truth = (4 + xx * .02 + yy * .01).astype('float32')
    prior = truth * 1.4
    y = rng.integers(2, 68, 700); x = rng.integers(2, 88, 700)
    uv = np.c_[x, y].astype(float); gt = truth[y, x]
    result, measured, report = fit_rgb_depth(prior, np.full((70, 90, 3), 110, 'uint8'), uv, gt, np.arange(len(x), dtype='uint64'))
    assert report['global_internal_relative_median'] < .001
    assert np.median(abs(result / truth - 1)) < .001
    assert measured.sum() > 100
    assert np.isfinite(result).all()
    print('PASS: Sim3 recovery; degenerate-scale rejection; z-buffer; optical z; pixel-center K; held-out-anchor bias correction.')


if __name__ == '__main__':
    main()
