"""Freeze the whole new batch before opening target LiDAR for comparison."""
import sys,shutil,time
from rgb_prior_common import *
def freeze():
 import subprocess
 while not (BASE/'EARLY_GRAPH_COMPLETE.json').exists():time.sleep(10)
 for source in ['dp2_l_960_w8_anchor_strict','dp2_l_960_w8_anchor_loose']:
  if not (BASE/source/'depth').exists():continue
  for joint in ['no','yes']:
   with (BASE/'logs'/('depth_graph_'+source+'_'+joint+'.log')).open('w') as log:
    r=subprocess.run([str(ROOT/'.venv-mesh312/bin/python'),str(ROOT/'scripts/rgb_prior_depth_graph.py'),source,joint],stdout=log,stderr=subprocess.STDOUT,cwd=ROOT)
   if r.returncode:save(BASE/('depth_graph_failure_'+source+joint+'.json'),{'exit':r.returncode})
 for source in ['dp2_b_960_w8_anchor_loose_graft','dp2_l_960_w8_anchor_loose_graft','dp2_h_960_w4_anchor_loose_graft']:
  if not (BASE/'models'/source/'reconstruction.json').exists():continue
  with (BASE/'logs'/('free_space_'+source+'.log')).open('w') as log:
   r=subprocess.run([str(ROOT/'.venv-mesh312/bin/python'),str(ROOT/'scripts/rgb_prior_free_space.py'),source],stdout=log,stderr=subprocess.STDOUT,cwd=ROOT)
  if r.returncode:save(BASE/('free_space_failure_'+source+'.json'),{'exit':r.returncode})
 assert (BASE/'CONSTRUCTION_COMPLETE.json').exists() and (BASE/'CONTRAST_COMPLETE.json').exists()
 assert not (BASE/'FROZEN_BATCH.json').exists()
 records=[]
 for info in sorted((BASE/'models').glob('*/reconstruction.json')):
  r=json.loads(info.read_text());assert r['LiDAR_used'] is False
  mesh=info.parent/'surface.ply';records.append({'method':info.parent.name,'mesh':str(mesh),'sha256':sha(mesh),'camera':r['camera'],'camera_sha256':sha(r['camera'])})
 assert records
 save(BASE/'FROZEN_BATCH.json',{'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'models':records,'design_sha256':sha(BASE/'design.json'),'scripts':{p.name:sha(p) for p in (ROOT/'scripts').glob('rgb_prior*.py')},'evaluation_has_not_started':True,'selection_limit':'Already-exposed development scene, all models frozen together before any new LiDAR score.'})
 print('BATCH_FROZEN',len(records),flush=True)
def evaluate():
 import rgb_major_evaluate as ev
 import rgb_global_void_check as vv
 OUTPUT.mkdir(exist_ok=True);(OUTPUT/'assets').mkdir(exist_ok=True)
 frozen=json.loads((BASE/'FROZEN_BATCH.json').read_text());assert frozen['design_sha256']==sha(BASE/'design.json')
 # Only evaluator stages can read/copy sensor references.
 if not (BASE/'omni_reference.npz').exists():shutil.copyfile(PREVIOUS/'omni_reference.npz',BASE/'omni_reference.npz')
 vd=BASE/'global_void_check';vd.mkdir(exist_ok=True)
 for n in ['RGB_masks.npz','design.json','sensor_reference.npz','reference_counts.json']:
  if not (vd/n).exists():shutil.copyfile(PREVIOUS/'global_void_check'/n,vd/n)
 ev.OUT=BASE;ev.DEL=OUTPUT;vv.BASE=BASE;vv.OUT=vd
 for r in frozen['models']:
  assert sha(r['mesh'])==r['sha256'] and sha(r['camera'])==r['camera_sha256'];name=r['method'];print('EVALUATING',name,flush=True);ev.run(name);vv.evaluate(name)
 save(BASE/'EVALUATION_COMPLETE.json',{'models':[r['method'] for r in frozen['models']],'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())})
if __name__=='__main__':globals()[sys.argv[1]]()
