"""NIR exposure control declared before any new sensor evaluation."""
import os,time,subprocess
from rgb_prior_common import *
def main():
 env=os.environ.copy();env['NIR_VARIANT']='nir_clahe'
 while not (BASE/'GPU_COMPLETE.json').exists():time.sleep(15)
 stages=[('clahe_matches',ROOT/'.venv-gs-refine/bin/python','rgb_prior_nir.py',['infer']),('clahe_triangulate',ROOT/'.venv-mesh312/bin/python','rgb_prior_nir.py',['triangulate'])]
 for kind in ['nir_clahe','rgbnir_clahe']:
  stages.append((kind+'_prepare',ROOT/'.venv-mesh312/bin/python','rgb_prior_nir_geometry.py',['prepare',kind]))
  for support in [1,2]:stages.append((kind+str(support),ROOT/'.venv-mesh312/bin/python','rgb_prior_nir_geometry.py',['run',kind,str(support)]))
 results=[]
 for name,python,script,args in stages:
  save(BASE/'contrast_state.json',{'active':name})
  with (BASE/'logs'/f'{name}.log').open('w') as f:r=subprocess.run([str(python),str(ROOT/'scripts'/script),*args],stdout=f,stderr=subprocess.STDOUT,cwd=ROOT,env=env)
  results.append({'stage':name,'exit':r.returncode});save(BASE/'contrast_results.json',results)
  if r.returncode and name in ['clahe_matches','clahe_triangulate']:break
 save(BASE/'CONTRAST_COMPLETE.json',results)
if __name__=='__main__':main()
