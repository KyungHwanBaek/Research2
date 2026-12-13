#!/usr/bin/env python3
"""Withheld-sensor evaluation, deliberately separate from RGB reconstruction.

No alignment, ICP, scale fitting, model correction, or parameter search against
LiDAR takes place here. Geometry hashes must be frozen before sensor access.
"""
from pathlib import Path
import argparse
import hashlib
import json
import time

import numpy as np
import open3d as o3d

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/student_hall_rgb_20261124'
RAW = ROOT / 'data/extracted/01-26-15-41-24'
STAIR_BOXES={26:[.03,.40,.40,.70],34:[.03,.43,.42,.76],42:[.40,.78,.70,.98]}


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def freeze():
    pending=OUT/'pending_rgb_jobs.json'
    assert not pending.exists() or not any(json.loads(pending.read_text()).values()), 'RGB jobs remain; LiDAR must stay withheld'
    records = []
    for path in sorted((OUT/'models').glob('*/surface.ply')):
        method = path.parent.name
        filename='cameras_learned_rig.npz' if 'learned_rig' in method else ('cameras_learned.npz' if 'learned_sfm' in method else ('cameras_rig.npz' if method == 'da3_rig' else 'cameras.npz'))
        camera = OUT / filename
        records.append({'method': method, 'mesh': str(path.relative_to(ROOT)),
                        'sha256': sha256(path), 'camera': str(camera.relative_to(ROOT)),
                        'camera_sha256': sha256(camera)})
    protocol = json.loads((OUT/'protocol.json').read_text())
    common_frames=None
    for record in records:
        frames={int(Path(n).stem) for n in np.load(ROOT/record['camera'])['names'].tolist() if n.startswith('left/')}
        common_frames=frames if common_frames is None else common_frames&frames
    protocol['evaluation_common_frames']=sorted(common_frames)
    protocol['comparison_candidates'] = [r['method'] for r in records]
    protocol['evaluation_protocol'] = {
        'reference': 'Raw per-capture LiDAR returns, never fused LiDAR maps',
        'range_m': [3, 35], 'camera': 'Calibrated left-camera RGB field of view',
        'sampling': 'All finite returns; closest return per projected RGB pixel',
        'alignment': 'Factory camera-to-LiDAR transform and each RGB pipeline camera poses; no fitted LiDAR alignment',
        'distance': 'First mesh intersection along the actual emitted LiDAR ray',
        'missing_penalty_m': 1, 'error_clip_m': 1,
        'metrics': ['clipped MAE including misses', 'hit coverage', 'within 10 cm of all returns', 'within 20 cm of all returns'],
        'subsets': ['all 44 registered stereo timestamps', 'student hall timestamps 20..45', 'RGB-central region in timestamps 26,34,42'],
        'central_region_normalized_xy': [.25, .2, .75, .95],
        'stair_ROI_boxes_RGB_normalized_xy': STAIR_BOXES,
        'stair_ROI_definition': 'Manual bounding boxes from RGB photos only, fixed before first LiDAR access; includes visible step faces, not a surveyed step-height ground truth.',
        'independence_limits': 'RGB cameras are estimated from all reconstruction RGB views. Withheld sensor observations, not an independent scene; uncertainty includes extrinsic calibration and RGB trajectory.'}
    (OUT/'protocol.json').write_text(json.dumps(protocol, ensure_ascii=False, indent=2))
    frozen = {'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
              'protocol_sha256': sha256(OUT/'protocol.json'), 'models': records}
    target = OUT/'frozen_models.json'
    assert not target.exists(), 'Refusing to overwrite the pre-evaluation freeze record'
    target.write_text(json.dumps(frozen, indent=2))
    print('FROZEN', len(records), flush=True)


def reference(cameras):
    import h5py
    names = cameras['names'].tolist()
    common_frames=set(json.loads((OUT/'protocol.json').read_text())['evaluation_common_frames'])
    frames = sorted(p for p in RAW.iterdir() if (p/'rgb/left_distorted.png').is_file())
    cam_to_lidar = np.load(RAW/'cam2lidar.npy').copy()
    cam_to_lidar[:3, 3] /= 1000
    cam_to_lidar[3] = [0, 0, 0, 1]
    lidar_to_camera = np.linalg.inv(cam_to_lidar)
    rows = []
    with h5py.File(RAW/'storage.hdf5', 'r') as file:
        for j, name in enumerate(names):
            if not name.startswith('left/'):
                continue
            frame = int(Path(name).stem)
            if frame not in common_frames:
                continue
            raw = file['frame'][frames[frame].name]['lidar/points'][:].reshape(-1, 3)
            distance = np.linalg.norm(raw, axis=1)
            valid = np.isfinite(raw).all(1) & (distance >= 3) & (distance <= 35)
            raw, distance = raw[valid], distance[valid]
            camera = raw @ lidar_to_camera[:3, :3].T + lidar_to_camera[:3, 3]
            K = cameras['K'][j]
            uv = camera[:, :2] / np.maximum(camera[:, 2:], 1e-6)
            uv = uv * [K[0, 0], K[1, 1]] + K[:2, 2]
            good = (camera[:, 2] > 1) & (uv[:, 0] >= 0) & (uv[:, 0] < 1440) & (uv[:, 1] >= 0) & (uv[:, 1] < 1080)
            raw, distance, camera, uv = raw[good], distance[good], camera[good], uv[good]
            pix = np.floor(uv).astype(int)
            order = np.argsort(camera[:, 2])
            _, indices = np.unique(pix[order, 1]*1440 + pix[order, 0], return_index=True)
            indices = order[indices]
            raw, distance, uv = raw[indices], distance[indices], uv[indices]
            P = cameras['poses'][j]
            lidar_pose = P @ lidar_to_camera
            directions = (raw / distance[:, None]) @ lidar_pose[:3, :3].T
            rays = np.column_stack((np.broadcast_to(lidar_pose[:3, 3], directions.shape), directions)).astype('float32')
            center = (uv[:, 0] >= 360) & (uv[:, 0] <= 1080) & (uv[:, 1] >= 216) & (uv[:, 1] <= 1026)
            stair=np.zeros(len(uv),bool)
            if frame in STAIR_BOXES:
                x0,y0,x1,y1=STAIR_BOXES[frame]
                stair=(uv[:,0]>=x0*1440)&(uv[:,0]<=x1*1440)&(uv[:,1]>=y0*1080)&(uv[:,1]<=y1*1080)
            rows.append({'frame': frame, 'view': j, 'rays': rays, 'distance': distance,
                         'uv': uv, 'central': center & (frame in [26, 34, 42]),'stair':stair})
    return rows


def metrics(errors, hits):
    return {'returns': len(errors), 'clipped_MAE_m': float(np.mean(np.minimum(errors, 1))),
            'hit_coverage_percent': float(100*np.mean(hits)),
            'within_10cm_percent': float(100*np.mean(errors <= .10)),
            'within_20cm_percent': float(100*np.mean(errors <= .20)),
            'hit_only_median_error_m': float(np.median(errors[hits])) if hits.any() else None}


def evaluate():
    frozen = json.loads((OUT/'frozen_models.json').read_text())
    assert frozen['protocol_sha256'] == sha256(OUT/'protocol.json'), 'Evaluation protocol changed after freeze'
    dest = OUT/'evaluation'; dest.mkdir(exist_ok=True)
    refs = {}; summary = []
    for record in frozen['models']:
        start = time.time(); method = record['method']
        model_path = ROOT/record['mesh']; camera_path = ROOT/record['camera']
        assert sha256(model_path) == record['sha256'], f'Changed mesh: {method}'
        assert sha256(camera_path) == record['camera_sha256'], f'Changed cameras: {method}'
        if record['camera'] not in refs:
            refs[record['camera']] = reference(np.load(camera_path))
        observations = refs[record['camera']]
        mesh = o3d.io.read_triangle_mesh(str(model_path))
        scene = o3d.t.geometry.RaycastingScene(nthreads=4)
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        errors = []; hits = []; frames = []; centers = []; stairs=[]; per_frame = []
        for row in observations:
            predicted = scene.cast_rays(o3d.core.Tensor(row['rays']), nthreads=4)['t_hit'].numpy()
            hit = np.isfinite(predicted)
            error = np.where(hit, np.abs(predicted-row['distance']), np.inf)
            errors.append(error); hits.append(hit)
            frames.append(np.full(len(error), row['frame'], np.int16)); centers.append(row['central'])
            stairs.append(row['stair'])
            per_frame.append({'frame': row['frame'], **metrics(error, hit)})
            if row['frame'] in [26, 34, 42]:
                np.savez_compressed(dest/f'{method}_frame{row["frame"]}.npz',
                                    uv=row['uv'], error=error, hit=hit, reference_range=row['distance'])
        e, h, f, c = np.concatenate(errors), np.concatenate(hits), np.concatenate(frames), np.concatenate(centers)
        s=np.concatenate(stairs)
        report = {'method': method, 'all_views': metrics(e, h),
                  'student_hall': metrics(e[f >= 20], h[f >= 20]),
                  'RGB_central_region': metrics(e[c], h[c]), 'per_frame': per_frame,
                  'stair_ROI':metrics(e[s],h[s]),
                  'seconds': time.time()-start, 'mesh_sha256': record['sha256']}
        (dest/f'{method}.json').write_text(json.dumps(report, indent=2))
        summary.append(report)
        (dest/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
        print(json.dumps({k: report[k] for k in ['method', 'student_hall', 'seconds']}), flush=True)
        del scene, mesh


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('stage', choices=['freeze', 'evaluate'])
    args = parser.parse_args(); globals()[args.stage]()
