#!/usr/bin/env python3
"""RGB -> COLMAP -> MapAnything -> RGB-guided correction -> weighted TSDF.

Scene-independent adaptation of the student-hall research code. Not a newly
trained model. Reference scripts and validation scope are documented in README.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import warnings

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from common import (align_cameras, classic_colmap, copy_file, require_new,
                    resize_K, save, scene, sha, zbuffer)


def invoke(args, log):
    args = list(map(str, args))
    log.parent.mkdir(parents=True, exist_ok=True)
    print('COMMAND', json.dumps(args), flush=True)
    with log.open('w', encoding='utf-8') as f:
        subprocess.run(args, stdout=f, stderr=subprocess.STDOUT, check=True)


def sfm(a):
    import pycolmap
    dest = require_new(a.output)
    invoke([a.colmap, 'automatic_reconstructor', '--workspace_path', dest,
            '--image_path', a.images.resolve(), '--data_type', a.data_type,
            '--quality', 'medium', '--sparse', '1', '--dense', '0',
            '--use_gpu', str(int(a.gpu)), '--num_threads', str(a.threads)], dest / 'sfm.log')
    models = [p for p in (dest / 'sparse').iterdir() if p.is_dir() and (p / 'cameras.bin').exists()]
    if not models:
        raise RuntimeError('COLMAP returned no registered component. See sfm.log.')
    counts = [(p, pycolmap.Reconstruction(p).num_reg_images()) for p in models]
    best, n = max(counts, key=lambda item: item[1])
    save(dest / 'selection.json', {'selected_model': str(best.resolve()), 'registered_images': n,
                                  'components': [{'path': str(p), 'registered_images': k} for p, k in counts],
                                  'metric_scale_established': False})
    print('Largest component:', best.resolve(), n, 'images. Other components are not automatically merged.')


def prepare(a):
    import pycolmap
    work = require_new(a.work)
    rec = pycolmap.Reconstruction(a.model)
    images = a.images.resolve()
    if any(c.model_name not in ('PINHOLE', 'SIMPLE_PINHOLE') for c in rec.cameras.values()):
        und = work / 'undistorted'
        invoke([a.colmap, 'image_undistorter', '--image_path', images,
                '--input_path', a.model.resolve(), '--output_path', und,
                '--output_type', 'COLMAP'], work / 'logs/undistort.log')
        rec = pycolmap.Reconstruction(und / 'sparse')
        images = und / 'images'
    if a.world_scale <= 0:
        raise ValueError('world-scale must be positive')
    if a.world_scale != 1:
        rec.transform(pycolmap.Sim3d(a.world_scale, pycolmap.Rotation3d(), np.zeros(3)))
    ims = sorted(rec.images.values(), key=lambda im: im.name)
    if len(ims) < 2:
        raise ValueError('At least two registered images are required')
    names, poses, intrinsics, mapping = [], [], [], []
    for j, im in enumerate(ims):
        # Unique flat names work with GS loaders that call os.path.basename().
        src = images / im.name
        name = f'{j:06d}' + src.suffix.lower()
        cam = rec.cameras[im.camera_id]
        with Image.open(src) as image:
            if image.size != (cam.width, cam.height):
                raise ValueError(f'Image/camera dimensions differ: {im.name}')
        copy_file(src, work / 'scene/images' / name)
        E = np.eye(4)
        E[:3] = im.cam_from_world().matrix()
        names.append(name)
        poses.append(np.linalg.inv(E))
        intrinsics.append(cam.calibration_matrix())
        mapping.append({'name': name, 'original_name': im.name, 'image_id': im.image_id,
                        'width': cam.width, 'height': cam.height})
        uv, depth, ids = [], [], []
        for obs in im.points2D:
            if not obs.has_point3D():
                continue
            p = rec.points3D[obs.point3D_id]
            q = E[:3, :3] @ p.xyz + E[:3, 3]
            if p.error <= a.anchor_error and len(p.track.elements) >= a.anchor_views and q[2] > 0:
                uv.append(obs.xy)
                depth.append(q[2])
                ids.append(obs.point3D_id)
        dest = work / 'anchors' / f'{j:06d}.npz'
        dest.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dest, uv=np.asarray(uv).reshape(-1, 2), depth=depth, point_id=np.asarray(ids, dtype='uint64'))
    np.savez_compressed(work / 'scene/cameras.npz', names=names, poses=poses, K=intrinsics)
    name_map = {im.name: name for im, name in zip(ims, names)}
    classic_colmap(rec, work / 'scene/sparse/0', name_map)
    check = pycolmap.Reconstruction(work / 'scene/sparse/0')
    assert check.num_reg_images() == len(ims)
    save(work / 'scene/metadata.json', {
        'images': len(ims), 'mapping': mapping, 'sparse_points': rec.num_points3D(),
        'metric': a.metric, 'world_scale_applied': a.world_scale,
        'units': 'meters (user-asserted RGB calibration)' if a.metric else 'COLMAP reconstruction units, not verified meters',
        'convention': 'OpenCV camera-to-world, +x right +y down +z forward',
        'RGB_anchor_filter': {'max_reprojection_px': a.anchor_error, 'min_track_observations': a.anchor_views},
        'LiDAR_input': False, 'camera_pose_source': 'Supplied RGB COLMAP model; user must verify source excludes LiDAR',
        'source_model': str(a.model.resolve()), 'image_pixels_after_undistortion_changed': False})
    save(work / 'prepare_args.json', {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items() if k != 'func'})
    print('PREPARED', len(ims), 'photos;', 'metric' if a.metric else 'arbitrary scale')


def anchors_for(a, j, K, shape):
    C, _ = scene(a.work)
    z = np.load(a.work / 'anchors' / f'{j:06d}.npz')
    uv = z['uv']
    A = K @ np.linalg.inv(C['K'][j])
    uv = np.c_[uv, np.ones(len(uv))] @ A.T
    uv = uv[:, :2] / uv[:, 2:]
    h, w = shape
    good = (uv[:, 0] >= 1) & (uv[:, 0] < w - 2) & (uv[:, 1] >= 1) & (uv[:, 1] < h - 2)
    return uv[good], z['depth'][good], z['point_id'][good]


def infer(a):
    os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
    if a.map_repo:
        sys.path.insert(0, str(a.map_repo.resolve()))
    import torch
    from mapanything.models import MapAnything
    from mapanything.utils.image import preprocess_inputs
    C, meta = scene(a.work)
    if a.device == 'auto':
        # The fp32 research model plus activations can exceed a small 4GB GPU.
        cuda_room = torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory >= 10 * 1024 ** 3
        a.device = 'cuda' if cuda_room else ('mps' if torch.backends.mps.is_available() else 'cpu')
        print('AUTO_DEVICE', a.device, '(conservative fp32 memory choice; override with --device if needed)', flush=True)
    torch.set_num_threads(a.threads)
    torch.manual_seed(20261213)
    model = MapAnything.from_pretrained(a.weights).to(a.device).eval()
    N = len(C['names'])
    size = min(a.window, N)
    if size < 2 or a.stride < 1 or a.stride > size:
        raise ValueError('window >=2 and 1 <= stride <= window are required')
    starts = sorted(set(list(range(0, N - size + 1, a.stride)) + [N - size]))
    cache = require_new(a.work / 'map_cache')
    rows = []
    for b, start in enumerate(starts):
        ids = list(range(start, start + size))
        raw = [{'img': Image.open(a.work / 'scene/images' / C['names'][j]).convert('RGB'),
                'intrinsics': C['K'][j].astype('float32'), 'camera_poses': C['poses'][j].astype('float32'),
                'is_metric_scale': bool(meta['metric'])} for j in ids]
        views = preprocess_inputs(raw, resize_mode='longest_side', size=a.size, verbose=False)
        for j, v in zip(ids, views):
            if a.condition == 'sparse':
                K = v['intrinsics'][0].cpu().numpy()
                h, w = v['img'].shape[-2:]
                uv, dep, pid = anchors_for(a, j, K, (h, w))
                keep = pid % 5 != 0
                xy = np.rint(uv[keep]).astype(int)
                d = np.full(h * w, np.inf, dtype='float32')
                np.minimum.at(d, xy[:, 1] * w + xy[:, 0], dep[keep])
                d[~np.isfinite(d)] = 0
                v['depth_z'] = torch.from_numpy(d.reshape(h, w))[None]
        with torch.inference_mode():
            pred = model.infer(views, memory_efficient_inference=True, minibatch_size=1,
                               use_amp=False, apply_mask=True, mask_edges=False, apply_confidence_mask=False)
        pp = np.array([p['camera_poses'][0].float().cpu().numpy() for p in pred])
        s, R, t, rmse = align_cameras(pp, C['poses'][ids])
        for k, (j, p, v) in enumerate(zip(ids, pred, views)):
            q = p['pts3d_cam'][0].float().cpu().numpy()
            d = p['depth_z'][0, :, :, 0].float().cpu().numpy()
            valid = np.isfinite(q).all(-1) & np.isfinite(d) & (d > 0)
            world = q[valid] @ pp[k, :3, :3].T + pp[k, :3, 3]
            world = s * (world @ R.T) + t
            K = v['intrinsics'][0].cpu().numpy()
            raster = zbuffer(world, K, C['poses'][j], d.shape)
            rgb = np.uint8(np.clip(p['img_no_norm'][0].float().cpu().numpy(), 0, 1) * 255)
            if rgb.shape[:2] != d.shape:
                raise ValueError('Unexpected MapAnything output RGB shape')
            np.savez_compressed(cache / f'{b:06d}_{j:06d}.npz', depth=raster, K=K, pose=C['poses'][j], rgb=rgb, view=j)
        rows.append({'window': b, 'views': ids, 'sim3_scale': s, 'camera_center_RMSE_scene_units': rmse})
        print('MAP_WINDOW', b + 1, '/', len(starts), 'camera RMSE', rmse, flush=True)
        del pred
        if a.device == 'cuda':
            torch.cuda.empty_cache()
        elif a.device == 'mps':
            torch.mps.empty_cache()
    save(cache / 'inference.json', {'weights': a.weights, 'device': a.device, 'conditioning': a.condition,
                                   'network_fine_tuned': False, 'LiDAR_input': False, 'rows': rows})
    merge(a.work)


def merge(work):
    C, _ = scene(work)
    folder = require_new(work / 'depths/raw')
    for j in range(len(C['names'])):
        paths = sorted((work / 'map_cache').glob(f'*_{j:06d}.npz'))
        if not paths:
            raise ValueError(f'Missing prediction for image {j}')
        rows = [dict(np.load(p)) for p in paths]
        assert all(np.allclose(r['K'], rows[0]['K']) and r['depth'].shape == rows[0]['depth'].shape for r in rows)
        ds = np.stack([r['depth'] for r in rows])
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            med = np.nanmedian(np.where(ds > 0, ds, np.nan), axis=0)
        med = np.nan_to_num(med).astype('float32')
        np.savez_compressed(folder / f'{j:06d}.npz', **{**rows[0], 'depth': med})
    print('MERGED', len(C['names']), 'depth maps')


def fit_rgb_depth(depth, rgb, uv, gt, pid):
    """Robust inverse-depth affine + color/spatial log-residual correction."""
    h, w = depth.shape
    pd = cv2.remap(depth, uv[:, 0].astype('float32')[:, None], uv[:, 1].astype('float32')[:, None], cv2.INTER_LINEAR).ravel()
    ok = np.isfinite(pd) & (pd > 0) & np.isfinite(gt) & (gt > 0)
    uv, pd, gt, pid = uv[ok], pd[ok], gt[ok], pid[ok]
    train, test = pid % 5 != 0, pid % 5 == 0
    if train.sum() < 30 or test.sum() < 5:
        return depth.copy(), np.zeros_like(depth, bool), {'status': 'Insufficient RGB anchors; prior retained', 'anchors': len(gt)}
    # Dimensionless parameterization avoids assumptions about meters or scene size.
    mid = float(np.median(gt[train]))
    opt = least_squares(lambda ab: (ab[0] / pd[train] + ab[1] / mid) * gt[train] - 1,
                        [1., 0.], bounds=([.01, -2.], [100., 2.]), loss='soft_l1', f_scale=.03)
    aa, bb = opt.x[0], opt.x[1] / mid
    inv = aa / np.maximum(depth, 1e-8) + bb
    corrected = np.where((depth > 0) & (inv > 0), 1 / np.maximum(inv, 1e-8), 0).astype('float32')
    # Guard the local field using the RGB point-ID holdout, before overriding known pixels.
    xy = np.rint(uv[train]).astype(int)
    anchor_pred = corrected[xy[:, 1], xy[:, 0]]
    usable = anchor_pred > 0
    measured = np.zeros_like(depth, bool)
    row = {'status': 'corrected', 'train_anchors': int(train.sum()), 'internal_check_anchors': int(test.sum()),
           'inverse_depth_a': float(aa), 'inverse_depth_b': float(bb),
           'raw_internal_relative_median': float(np.median(np.abs(pd[test] / gt[test] - 1))),
           'global_internal_relative_median': float(np.median(np.abs(1 / np.maximum(aa / pd[test] + bb, 1e-8) / gt[test] - 1)))}
    if usable.sum() >= 8:
        uu, ii = uv[train][usable], xy[usable]
        residual = np.clip(np.log(gt[train][usable] / anchor_pred[usable]), -.5, .5)
        tree = cKDTree(uu)
        yy, xx = np.indices(depth.shape)
        grid = np.c_[xx.ravel(), yy.ravel()]
        dist, idx = tree.query(grid, k=8, workers=2)
        colors = rgb.astype('float32') / 255
        delta = np.linalg.norm(colors.reshape(-1, 3)[:, None] - colors[ii[:, 1], ii[:, 0]][idx], axis=2)
        radius = max(h, w) * 80 / 518
        weights = np.exp(-dist / (radius * 30 / 80) - (delta / .15) ** 2)
        weights[dist > radius] = 0
        field = (weights * residual[idx]).sum(1) / np.maximum(weights.sum(1), 1e-8)
        local = corrected * np.exp(np.clip(field.reshape(h, w), -.4, .4))
        local_pd = cv2.remap(local.astype('float32'), uv[test, 0].astype('float32')[:, None], uv[test, 1].astype('float32')[:, None], cv2.INTER_LINEAR).ravel()
        local_err = float(np.median(np.abs(local_pd / gt[test] - 1)))
        row['local_internal_relative_median'] = local_err
        row['local_field_used'] = local_err <= row['global_internal_relative_median']
        if row['local_field_used']:
            corrected = local.astype('float32')
    # Trusted SfM observations are used as geometry at their actual observed pixels.
    xy = np.rint(uv).astype(int)
    point_depth = np.full(h * w, np.inf, dtype='float32')
    np.minimum.at(point_depth, xy[:, 1] * w + xy[:, 0], gt)
    point_depth = point_depth.reshape(h, w)
    measured = np.isfinite(point_depth)
    corrected[measured] = point_depth[measured]
    corrected[~np.isfinite(corrected) | (depth <= 0)] = 0
    # Preserve measured pixels even if no model depth was available at that pixel.
    corrected[measured] = point_depth[measured]
    return corrected, measured, row


def correct(a):
    C, _ = scene(a.work)
    dest = require_new(a.work / 'depths/corrected')
    reports = []
    for j in range(len(C['names'])):
        z = dict(np.load(a.work / 'depths/raw' / f'{j:06d}.npz'))
        uv, dep, pid = anchors_for(a, j, z['K'], z['depth'].shape)
        d, measured, row = fit_rgb_depth(z['depth'], z['rgb'], uv, dep, pid)
        np.savez_compressed(dest / f'{j:06d}.npz', **{**z, 'depth': d, 'measured': measured})
        reports.append({'view': j, **row})
        print('RGB_CORRECTION', j, row['status'], flush=True)
    save(dest / 'correction.json', {'RGB_only': True, 'LiDAR_input': False, 'rows': reports,
                                   'internal_checks_are_not_independent_scene_accuracy': True,
                                   'dense_RoMa_points_available': False})


def fuse(a):
    import open3d as o
    if not o.__version__.startswith('0.19.'):
        raise RuntimeError('Use the verified Open3D 0.19.x build (Python 3.12 recommended). Other TSDF builds are not validated by this package.')
    C, meta = scene(a.work)
    if not (0 < a.voxel < a.trunc and 0 < a.near < a.far < a.max_depth):
        raise ValueError('Require 0 < voxel < trunc and 0 < near < far < max-depth in scene units')
    dest = require_new(a.output)
    volume = o.pipelines.integration.ScalableTSDFVolume(a.voxel, a.trunc, o.pipelines.integration.TSDFVolumeColorType.RGB8)
    counts = []
    for j in range(len(C['names'])):
        z = np.load(a.work / 'depths' / a.depth_source / f'{j:06d}.npz')
        d = z['depth'].astype('float32')
        d[~np.isfinite(d) | (d <= 0) | (d > a.max_depth)] = 0
        h, w = d.shape
        K = z['K']
        color = o.geometry.Image(np.ascontiguousarray(z['rgb']))
        measured = z['measured'] if 'measured' in z else np.zeros_like(d, bool)
        masks = [d > 0]
        if a.weighted:
            masks += [(d > 0) & (d < a.far), (d > 0) & (d < a.near), (d > 0) & (d < a.near),
                      measured & (d > 0), measured & (d > 0) & (d < a.far), measured & (d > 0) & (d < a.near)]
        intrinsic = o.camera.PinholeCameraIntrinsic(w, h, K[0, 0], K[1, 1], K[0, 2], K[1, 2])
        for mask in masks:
            dd = o.geometry.Image(np.ascontiguousarray(np.where(mask, d, 0).astype('float32')))
            rgbd = o.geometry.RGBDImage.create_from_color_and_depth(color, dd, depth_scale=1., depth_trunc=a.max_depth, convert_rgb_to_intensity=False)
            volume.integrate(rgbd, intrinsic, np.linalg.inv(z['pose']))
        counts.append(int((d > 0).sum()))
        print('FUSION', j + 1, '/', len(C['names']), flush=True)
    mesh = volume.extract_triangle_mesh()
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    if not len(mesh.triangles):
        raise RuntimeError('No mesh. Inspect depth scale, cameras, voxel/trunc/max-depth.')
    o.io.write_triangle_mesh(str(dest / 'surface.ply'), mesh)
    save(dest / 'reconstruction.json', {'triangles': len(mesh.triangles), 'vertices': len(mesh.vertices),
        'weighted': a.weighted, 'voxel': a.voxel, 'truncation': a.trunc, 'near': a.near, 'far': a.far,
        'max_depth': a.max_depth, 'units': meta['units'], 'source': a.depth_source,
        'weighting': 'all1; far extra1; near extra2; RGB measured extra1 + far extra1 + near extra1' if a.weighted else 'uniform integration',
        'LiDAR_input': False, 'depth_pixels': counts, 'camera_file': str((a.work / 'scene/cameras.npz').resolve()),
        'mesh_sha256': sha(dest / 'surface.ply'), 'generalization_accuracy_not_established': True})
    print('MESH', dest / 'surface.ply', len(mesh.triangles), 'triangles')


def export_gs(a):
    import open3d as o
    dest = require_new(a.output)
    for p in (a.work / 'scene/images').iterdir():
        copy_file(p, dest / 'images' / p.name)
    for p in (a.work / 'scene/sparse/0').glob('*.bin'):
        copy_file(p, dest / 'sparse/0' / p.name)
    if a.mesh:
        mesh = o.io.read_triangle_mesh(str(a.mesh))
        if not len(mesh.triangles) or not mesh.has_vertex_colors():
            raise ValueError('Mesh must contain triangles and RGB vertex colors, in the same world frame as the scene')
        o.utility.random.seed(20261213)
        mesh.compute_triangle_normals()
        pc = mesh.sample_points_uniformly(number_of_points=a.points, use_triangle_normal=True)
        o.io.write_point_cloud(str(dest / 'sparse/0/points3D.ply'), pc)
    save(dest / 'initialization.json', {'mesh': str(a.mesh) if a.mesh else None, 'mesh_seed_points': a.points if a.mesh else None,
                                      'training_run': False, 'geometry_constrained_training': False,
                                      'note': 'Mesh initialization alone does not enforce geometry during 2DGS training'})
    print('2DGS_INPUT', dest)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    q = sub.add_parser('sfm', help='Optional: estimate COLMAP cameras from a new photo folder')
    q.add_argument('--images', type=Path, required=True); q.add_argument('--output', type=Path, required=True)
    q.add_argument('--colmap', default='colmap'); q.add_argument('--data-type', choices=['individual', 'video', 'internet'], default='individual')
    q.add_argument('--gpu', action='store_true'); q.add_argument('--threads', type=int, default=4); q.set_defaults(func=sfm)
    q = sub.add_parser('prepare', help='Import an RGB COLMAP model and matching images')
    q.add_argument('--model', type=Path, required=True); q.add_argument('--images', type=Path, required=True); q.add_argument('--work', type=Path, required=True)
    q.add_argument('--colmap', default='colmap'); q.add_argument('--metric', action='store_true', help='Only if RGB calibration already establishes meters')
    q.add_argument('--world-scale', type=float, default=1., help='Known scale of COLMAP coordinates; never fit this to evaluation LiDAR')
    q.add_argument('--anchor-error', type=float, default=1.5); q.add_argument('--anchor-views', type=int, default=4); q.set_defaults(func=prepare)
    q = sub.add_parser('map', help='Run MapAnything; weights are external, not included')
    q.add_argument('--work', type=Path, required=True); q.add_argument('--map-repo', type=Path); q.add_argument('--weights', required=True)
    q.add_argument('--device', choices=['auto', 'cuda', 'mps', 'cpu'], default='auto'); q.add_argument('--window', type=int, default=8)
    q.add_argument('--stride', type=int, default=4); q.add_argument('--size', type=int, default=518); q.add_argument('--threads', type=int, default=3)
    q.add_argument('--condition', choices=['none', 'sparse'], default='none'); q.set_defaults(func=infer)
    q = sub.add_parser('merge', help='Merge already completed overlapping inference windows')
    q.add_argument('--work', type=Path, required=True); q.set_defaults(func=lambda a: merge(a.work))
    q = sub.add_parser('correct', help='Calibrate model depths with RGB SfM anchors and local RGB guidance')
    q.add_argument('--work', type=Path, required=True); q.set_defaults(func=correct)
    q = sub.add_parser('fuse', help='Create colored mesh from depths using uniform/weighted TSDF')
    q.add_argument('--work', type=Path, required=True); q.add_argument('--output', type=Path, required=True)
    q.add_argument('--depth-source', choices=['raw', 'corrected'], default='corrected'); q.add_argument('--weighted', action='store_true')
    q.add_argument('--voxel', type=float, required=True); q.add_argument('--trunc', type=float, required=True)
    q.add_argument('--near', type=float, required=True); q.add_argument('--far', type=float, required=True); q.add_argument('--max-depth', type=float, required=True); q.set_defaults(func=fuse)
    q = sub.add_parser('export-2dgs', help='Create a GS COLMAP scene with sparse or colored mesh initialization')
    q.add_argument('--work', type=Path, required=True); q.add_argument('--output', type=Path, required=True)
    q.add_argument('--mesh', type=Path); q.add_argument('--points', type=int, default=200000); q.set_defaults(func=export_gs)
    return p


if __name__ == '__main__':
    args = parser().parse_args()
    args.func(args)
