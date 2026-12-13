"""Sequential GPU queue, preserve failed logs and every successful raw prediction."""
import subprocess,sys,time
from rgb_prior_common import *
CASES=[('b',960,8),('l',960,8),('b',960,1),('h',960,4),('b',1440,4)]
def main():
 save(BASE/'gpu_design.json',{'models':CASES,'same88photos':True,'scale':'Known C26 RGB camera focal, no fitted LiDAR scale','NIR_after_depth':True})
 statuses=[]
 for size,width,win in CASES:
  name=f'dp2_{size}_{width}_w{win}';log=BASE/'logs'/f'{name}.log'
  if (BASE/name/'run.json').exists():continue
  save(BASE/'gpu_state.json',{'active':name});t=time.time()
  with log.open('w') as f:r=subprocess.run([str(ROOT/'.venv-prior/bin/python'),str(ROOT/'scripts/rgb_prior_depthpro.py'),'--size',size,'--width',str(width),'--window',str(win)],stdout=f,stderr=subprocess.STDOUT,cwd=ROOT)
  statuses.append({'case':name,'exit':r.returncode,'seconds':time.time()-t,'log':str(log)});save(BASE/'gpu_results.json',statuses)
 save(BASE/'gpu_state.json',{'active':'NIR_RoMa'})
 with (BASE/'logs/nir_matches.log').open('w') as f:r=subprocess.run([str(ROOT/'.venv-gs-refine/bin/python'),str(ROOT/'scripts/rgb_prior_nir.py'),'infer'],stdout=f,stderr=subprocess.STDOUT,cwd=ROOT)
 statuses.append({'case':'nir_matches','exit':r.returncode});save(BASE/'gpu_results.json',statuses);save(BASE/'GPU_COMPLETE.json',{'statuses':statuses})
if __name__=='__main__':main()
