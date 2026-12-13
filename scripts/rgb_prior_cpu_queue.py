"""Complete all predeclared construction before starting any LiDAR evaluation."""
import subprocess,sys,time,traceback
from rgb_prior_common import *
MESH=str(ROOT/'.venv-mesh312/bin/python');done=[];failed=[]
def call(label,script,*args):
 save(BASE/'cpu_state.json',{'active':label,'completed':done,'failed':failed})
 with (BASE/'logs'/f'cpu_{label}.log').open('w') as log:r=subprocess.run([MESH,str(ROOT/'scripts'/script),*map(str,args)],stdout=log,stderr=subprocess.STDOUT,cwd=ROOT)
 if r.returncode:failed.append({'label':label,'exit':r.returncode})
 else:done.append(label)
 save(BASE/'cpu_results.json',{'completed':done,'failed':failed});return r.returncode==0
def main():
 sources=['dp2_b_960_w8','dp2_l_960_w8','dp2_b_960_w1','dp2_h_960_w4','dp2_b_1440_w4'];handled=set();nir=False
 while True:
  gpu_done=(BASE/'GPU_COMPLETE.json').exists()
  for source in sources:
   if source in handled:continue
   if not (BASE/source/'run.json').exists():
    if gpu_done:handled.add(source)
    continue
   if call(source+'_prepare','rgb_prior_fuse.py','prepare',source):
    for mode,setting in [('raw','strict'),('anchor','strict'),('anchor','loose')]:call(source+'_'+mode+'_'+setting,'rgb_prior_fuse.py','fuse',source,mode,setting)
    if source in ['dp2_b_960_w8','dp2_l_960_w8','dp2_h_960_w4']:call(source+'_graft','rgb_prior_fuse.py','graft',source+'_anchor_loose')
   handled.add(source)
  if (BASE/'nir/match_complete.json').exists() and not nir:
   if call('nir_triangulate','rgb_prior_nir.py','triangulate'):
    for kind in ['nir','rgbnir']:
     if call(kind+'_prepare','rgb_prior_nir_geometry.py','prepare',kind):
      for support in [1,2]:call(kind+str(support),'rgb_prior_nir_geometry.py','run',kind,support)
   nir=True
  if gpu_done and len(handled)==len(sources):break
  time.sleep(15)
 source='dp2_l_960_w8_anchor_loose'
 call('poisson_rgb_supported','rgb_prior_poisson.py','rgb','supported')
 if (BASE/source/'dense.ply').exists():
  for trim in ['supported','permissive']:call('poisson_'+trim,'rgb_prior_poisson.py',source,trim)
 save(BASE/'CONSTRUCTION_COMPLETE.json',{'completed':done,'failed':failed,'successful_models':sorted(p.parent.name for p in (BASE/'models').glob('*/reconstruction.json')),'LiDAR_evaluation_started':False})
if __name__=='__main__':
 try:main()
 except Exception:(BASE/'cpu_error.txt').write_text(traceback.format_exc());raise
