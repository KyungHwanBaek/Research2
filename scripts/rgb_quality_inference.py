#!/usr/bin/env python3
"""RGB-only depth experiments. Target-scene LiDAR is handled by a separate evaluator."""
from pathlib import Path
from types import SimpleNamespace
import argparse
import hashlib
import json
import os
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/student_hall_rgb_20261124'
OLD = ROOT / 'experiments/student_hall_imageonly_20261106'
IMAGES = ROOT / 'experiments/student_hall_refinement_20261027/sfm_full/images'
RAW = ROOT / 'data/extracted/01-26-15-41-24'


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2))


def prepare():
    OUT.mkdir(exist_ok=True)
    ref = np.load(OLD / 'rgb_sfm_reference.npz')
    names = ref['names'].tolist()
    order = sorted(range(len(names)), key=lambda j: (int(Path(names[j]).stem), names[j]))
    names = [names[j] for j in order]
    np.savez(OUT / 'cameras.npz', names=names, poses=ref['poses'][order],
             K=ref['K'][order], scale=ref['scale'])
    manifest = []
    for name in names:
        path = IMAGES / name
        manifest.append({'name': name, 'file': str(path.relative_to(ROOT)),
                         'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    save_json(OUT / 'input_manifest.json', manifest)
    save_json(OUT / 'protocol.json', {
        'date_kst': '2026-11-24', 'images': len(names),
        'reconstruction_inputs': 'RGB photos, RGB-only SfM poses, camera calibration and physical stereo baseline',
        'scale_source': 'Known stereo camera baseline, 0.1321332142413074 metres',
        'reference': 'Existing independent RGB SfM, same 88 registered views for learned multi-view methods',
        'reconstruction_exclusions': ['NIR', 'target LiDAR points/depth', 'LiDAR-derived poses', 'previous LiDAR surfaces'],
        'comparison_candidates': ['prior_OpenMVS88', 'DA3_all88', 'MapAnything_all88',
                                  'RAFT_stereo44_pairs', 'MVS_contrast88', 'RGB_confidence_fusion'],
        'fusion_parameters': {'voxel_m': .06, 'truncation_m': .24,
                              'depth_range_m': [1, 45], 'relative_consistency': .025,
                              'absolute_consistency_m': .08},
        'evaluation': 'Freeze all candidate geometry before comparing against target LiDAR. Evaluate the same registered camera views and camera FOV. No post-evaluation parameter selection.',
        'evaluation_limits': 'LiDAR consistency includes RGB pose and sensor calibration uncertainty; this is not surveyed ground truth.'})
    print('PREPARED', len(names), flush=True)


def cameras():
    filename={'rig':'cameras_rig.npz','learned':'cameras_learned.npz','learned_rig':'cameras_learned_rig.npz'}.get(os.environ.get('RGB_CAMERA_SET'),'cameras.npz')
    z = np.load(OUT / filename)
    assert np.isfinite(z['poses']).all() and np.isfinite(z['K']).all(), 'Invalid RGB camera estimation'
    assert np.max(np.linalg.norm(z['poses'][:,:3,3]-z['poses'][0,:3,3],axis=1))<1000, 'RGB camera trajectory is numerically unstable'
    return z['names'].tolist(), z['poses'], z['K']


def windows(count, size=8, stride=4):
    starts = list(range(0, max(count-size, 0)+1, stride))
    starts.append(max(0, count-size))
    return [list(range(s, min(s+size, count))) for s in sorted(set(starts))]


def scaled_intrinsics(K, width, height):
    k = K.copy()
    k[0] *= width/1440
    k[1] *= height/1080
    return k


def run_da3():
    import torch
    from omegaconf import OmegaConf
    from safetensors.torch import load_file
    sys.path.insert(0, str(ROOT/'third_party/depth_anything_3/src'))
    from depth_anything_3.cfg import create_object
    from depth_anything_3.utils.pose_align import align_poses_umeyama
    assert torch.backends.mps.is_available(), 'Metal GPU access required for this run'
    torch.set_num_threads(4)
    method_name = os.environ.get('RGB_DA3_METHOD', 'da3_rig' if os.environ.get('RGB_CAMERA_SET')=='rig' else 'da3')
    folder = OUT / method_name; folder.mkdir(exist_ok=True)
    names, poses, intrinsic = cameras()
    weights = ROOT/'third_party/depth_anything_3/weights/DA3-LARGE'
    config = json.loads((weights/'config.json').read_text())
    model = create_object(OmegaConf.create(config['config']))
    state = {k.removeprefix('model.'): v for k,v in load_file(weights/'model.safetensors').items()}
    loaded = model.load_state_dict(state, strict=False)
    assert not loaded.unexpected_keys
    assert all('output_conv2_aux' in k for k in loaded.missing_keys)
    model.eval().to('mps')
    rows = []
    width, height = int(os.environ.get('RGB_DA3_WIDTH', '504')), int(os.environ.get('RGB_DA3_HEIGHT', '378'))
    window_size = int(os.environ.get('RGB_DA3_WINDOW', '8'))
    all_K = np.array([scaled_intrinsics(k, width, height) for k in intrinsic])
    means = torch.tensor([.485,.456,.406])[None,:,None,None]
    stds = torch.tensor([.229,.224,.225])[None,:,None,None]
    for batch_number, ids in enumerate(windows(len(names), size=window_size, stride=window_size//2)):
        dest = folder/f'batch_{batch_number:03d}.npz'
        if dest.exists():
            continue
        start = time.time()
        rgb = np.array([cv2.resize(cv2.imread(str(IMAGES/names[j]))[:,:,::-1],
                                  (width,height), interpolation=cv2.INTER_AREA) for j in ids])
        tensor = torch.from_numpy(rgb.copy()).permute(0,3,1,2).float()/255
        tensor = (tensor-means)/stds
        ext_abs = np.linalg.inv(poses[ids]).astype('float32')
        ext = ext_abs @ poses[ids[0]].astype('float32')
        normalization = max(float(np.median(np.linalg.norm(np.linalg.inv(ext)[:,:3,3],axis=1))), .1)
        ext[:,:3,3] /= normalization
        with torch.inference_mode():
            pred = model(tensor[None].to('mps'), torch.from_numpy(ext[None]).to('mps'),
                         torch.from_numpy(all_K[ids][None].astype('float32')).to('mps'),
                         use_ray_pose=False, ref_view_strategy='first')
        pred_ext = pred.extrinsics[0].float().cpu().numpy()
        _, _, scale = align_poses_umeyama(ext_abs, pred_ext, ransac=False)
        depth = pred.depth[0].float().cpu().numpy()*scale
        conf = pred.depth_conf[0].float().cpu().numpy()
        np.savez_compressed(dest, ids=ids, depth=depth, confidence=conf, rgb=rgb,
                            K=all_K[ids], poses=poses[ids])
        rows.append({'batch': batch_number, 'views': [names[j] for j in ids],
                     'seconds': time.time()-start, 'depth_scale_from_RGB_poses': float(scale)})
        print('DA3', batch_number, len(ids), round(time.time()-start,2), flush=True)
        del pred
        torch.mps.empty_cache()
    save_json(folder/'run.json', {'model': 'DA3-LARGE', 'input_views': len(names),
                                 'resolution': [width,height], 'batches': rows,
                                 'pose_source': 'RGB-only '+{'rig':'cameras_rig.npz','learned':'cameras_learned.npz','learned_rig':'cameras_learned_rig.npz'}.get(os.environ.get('RGB_CAMERA_SET'),'cameras.npz'),
                                 'window_size': window_size,
                                 'missing_weights': list(loaded.missing_keys)})


def run_map(research=False):
    os.environ['HF_HOME'] = str(OLD/'hf_cache')
    os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
    os.environ['HF_HUB_OFFLINE'] = '1'
    sys.path[:0] = [str(OLD/'deps'),str(ROOT/'third_party/map_anything')]
    import torch
    from PIL import Image
    from mapanything.models import MapAnything
    from mapanything.utils.image import preprocess_inputs
    assert torch.backends.mps.is_available()
    torch.set_num_threads(4)
    folder = OUT/('map_research' if research else 'map'); folder.mkdir(exist_ok=True)
    names, poses, intrinsic = cameras()
    weight_source=str(OUT/'map_research_weights') if research else 'facebook/map-anything-apache'
    model = MapAnything.from_pretrained(weight_source, local_files_only=True).to('mps').eval()
    rows = []
    for number, ids in enumerate(windows(len(names))):
        dest = folder/f'batch_{number:03d}.npz'
        if dest.exists():
            continue
        start = time.time()
        raw = [{'img': Image.open(IMAGES/names[j]).convert('RGB'),
                'intrinsics': intrinsic[j].astype('float32'),
                'camera_poses': poses[j].astype('float32'), 'is_metric_scale': True} for j in ids]
        views = preprocess_inputs(raw, resize_mode='longest_side', size=504, verbose=False)
        with torch.inference_mode():
            pred = model.infer(views, memory_efficient_inference=True, minibatch_size=1,
                               use_amp=False, apply_mask=True, mask_edges=True,
                               apply_confidence_mask=False)
        depths=[]; confs=[]; masks=[]; rgbs=[]; ks=[]; ps=[]
        for p in pred:
            depths.append(p['depth_z'][0,:,:,0].float().cpu().numpy())
            confs.append(p['conf'][0].float().cpu().numpy())
            masks.append(p['mask'][0,:,:,0].cpu().numpy())
            rgbs.append(np.uint8(np.clip(p['img_no_norm'][0].float().cpu().numpy(),0,1)*255))
            ks.append(p['intrinsics'][0].float().cpu().numpy())
            ps.append(p['camera_poses'][0].float().cpu().numpy())
        # Model output uses a different world gauge. This raw offset is only a
        # diagnostic; the geometry stage aligns the output gauge to RGB cameras.
        pose_error=float(np.median(np.linalg.norm(np.asarray(ps)[:,:3,3]-poses[ids,:3,3],axis=1)))
        np.savez_compressed(dest, ids=ids, depth=depths, confidence=confs, mask=masks,
                            rgb=rgbs, K=ks, poses=ps, target_poses=poses[ids])
        rows.append({'batch':number, 'seconds':time.time()-start,
                     'raw_camera_gauge_offset_m':pose_error})
        print('MAP', number, len(ids), round(time.time()-start,2), 'pose_error',pose_error, flush=True)
        del pred
        torch.mps.empty_cache()
    save_json(folder/'run.json', {'model':'facebook/map-anything' if research else 'facebook/map-anything-apache', 'input_views':len(names),
                                  'batches':rows, 'resolution':504,
                                  'conditioning':'Only RGB-derived poses and camera intrinsics'})


def run_raft(calibrated=False):
    import torch
    import torch.nn.functional as F
    sys.path.insert(0,str(ROOT/'third_party/raft_stereo'))
    from core.raft_stereo import RAFTStereo
    assert torch.backends.mps.is_available()
    torch.set_num_threads(4)
    folder=OUT/('raft_calibrated' if calibrated else 'raft');folder.mkdir(exist_ok=True)
    args=SimpleNamespace(hidden_dims=[128]*3,corr_levels=4,corr_radius=4,n_downsample=2,
                         context_norm='batch',n_gru_layers=3,shared_backbone=False,
                         mixed_precision=False,corr_implementation='reg',slow_fast_gru=False)
    model=RAFTStereo(args)
    weights=ROOT/'third_party/raft_stereo/raftstereo-middlebury.pth'
    state={k.removeprefix('module.'):v for k,v in torch.load(weights,map_location='cpu',weights_only=True).items()}
    model.load_state_dict(state,strict=True);model.eval().to('mps')
    names,poses,intrinsic=cameras()
    frames=sorted(p for p in RAW.iterdir() if (p/'rgb/left_distorted.png').is_file())
    c=np.load(RAW/'calibration.npz')
    width,height=960,720
    rig=np.load(OUT/'rgb_stereo_calibration.npz') if calibrated else c
    baseline=rig['T'].reshape(3,1).copy()
    if np.linalg.norm(baseline)>1:
        baseline/=1000
    r1,r2,p1,p2,_,_,_=cv2.stereoRectify(c['mtx_left'],c['dist_left'],c['mtx_right'],c['dist_right'],
                                      (1440,1080),rig['R'],baseline,newImageSize=(width,height),
                                      alpha=0,flags=cv2.CALIB_ZERO_DISPARITY)
    maps=[cv2.initUndistortRectifyMap(c['mtx_'+side],c['dist_'+side],r,p[:3,:3],
                                    (width,height),cv2.CV_32FC1)
          for side,r,p in [('left',r1,p1),('right',r2,p2)]]
    rows=[]
    for j,name in enumerate(names):
        if not name.startswith('left/'):
            continue
        dest=folder/f'view_{j:03d}.npz'
        if dest.exists():
            continue
        frame=int(Path(name).stem);start=time.time()
        rgb=[cv2.remap(cv2.imread(str(frames[frame]/'rgb'/f'{side}_distorted.png')),
                       *mapping,cv2.INTER_LINEAR)[:,:,::-1].copy()
             for side,mapping in zip(['left','right'],maps)]
        tensors=[torch.from_numpy(im).permute(2,0,1)[None].float().to('mps') for im in rgb]
        padding=(-height)%32
        tensors=[F.pad(x,(0,0,0,padding),mode='replicate') for x in tensors]
        with torch.inference_mode():
            dl=-model(*tensors,iters=20,test_mode=True)[1][0,0,:height,:width].cpu().numpy()
            # Mirroring after swapping gives the same disparity sign convention.
            dr=-model(tensors[1].flip(-1),tensors[0].flip(-1),iters=20,test_mode=True)[1][0,0,:height,:width].cpu().numpy()[:,::-1].copy()
        yy,xx=np.indices(dl.shape);sample=cv2.remap(dr,(xx-dl).astype('float32'),yy.astype('float32'),cv2.INTER_LINEAR,borderValue=-999)
        depth=abs(p2[0,3])/np.maximum(dl,.001)
        valid=(dl>1)&(xx-dl>=0)&(np.abs(dl-sample)<1.5)&(depth>1)&(depth<45)
        pose=poses[j].copy();pose[:3,:3]=pose[:3,:3]@r1.T
        np.savez_compressed(dest,ids=[j],depth=np.where(valid,depth,0).astype('float32')[None],
                            confidence=np.exp(-np.abs(dl-sample))[None].astype('float32'),
                            rgb=np.array(rgb[:1]),K=p1[None,:3,:3],poses=pose[None])
        rows.append({'name':name,'seconds':time.time()-start,'valid_fraction':float(valid.mean())})
        print('RAFT',frame,round(time.time()-start,2),float(valid.mean()),flush=True)
        torch.mps.empty_cache()
    save_json(folder/'run.json',{'model':'RAFT-Stereo Middlebury', 'RGB_stereo_pairs':44,
                                 'resolution':[width,height], 'rows':rows,
                                 'scale':'Physical camera baseline only'})


def run_map_research():
    run_map(research=True)

def run_raft_calibrated():
    run_raft(calibrated=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['prepare','da3','map','raft','map_research','raft_calibrated'])
    stage=parser.parse_args().stage
    globals()['run_'+stage]() if stage!='prepare' else prepare()
