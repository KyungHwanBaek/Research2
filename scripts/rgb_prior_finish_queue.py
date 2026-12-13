"""Wait for both construction queues, freeze entire batch, then evaluate."""
import time,subprocess,sys
from rgb_prior_common import *
def main():
 while not all((BASE/n).exists() for n in ['CONSTRUCTION_COMPLETE.json','CONTRAST_COMPLETE.json']):
  if (BASE/'cpu_error.txt').exists():raise RuntimeError((BASE/'cpu_error.txt').read_text())
  time.sleep(15)
 for stage in ['freeze','evaluate']:
  if stage=='freeze' and (BASE/'FROZEN_BATCH.json').exists():continue
  with (BASE/'logs'/('batch_'+stage+'.log')).open('w') as f:subprocess.run([str(ROOT/'.venv-mesh312/bin/python'),str(ROOT/'scripts/rgb_prior_evaluate.py'),stage],stdout=f,stderr=subprocess.STDOUT,cwd=ROOT,check=True)
 print('ALL_PRIOR_EVALUATIONS_FINISHED',flush=True)
if __name__=='__main__':main()
