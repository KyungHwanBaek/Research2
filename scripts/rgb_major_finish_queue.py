"""Finish launched experiments in this session, evaluating one model at a time."""
from pathlib import Path
import subprocess,json,time,sys,traceback,struct
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'experiments/rgb_major_recovery_20261124';DEL=ROOT/'outputs/rgb_complete_research_20261124'
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2))
def glb_complete(case):
 p=DEL/f'{case}.glb'
 if not p.exists() or p.stat().st_size<12:return False
 with p.open('rb') as f:h=f.read(12)
 return struct.unpack('<4sII',h)==(b'glTF',2,p.stat().st_size)
def call(label,args):
 save(BASE/'processing_state.json',{'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'active':label});print('QUEUE_START',label,flush=True)
 with (BASE/'logs'/('queue_'+label+'.log')).open('w') as log:r=subprocess.run([sys.executable,*map(str,args)],stdout=log,stderr=subprocess.STDOUT,cwd=ROOT)
 assert r.returncode==0,(label,r.returncode);print('QUEUE_DONE',label,flush=True)
def run():
 construction={};completed=[]
 while True:
  # A fresh native MVS source can complete while the evaluator is busy.
  source='dense_native'
  if (BASE/'models'/source/'reconstruction.json').exists():
   for mode in ['joint','graft']:
    case=source+'_'+mode
    if not (BASE/'models'/case/'reconstruction.json').exists() and case not in construction:
     log=(BASE/'logs'/('queue_build_'+case+'.log')).open('w');p=subprocess.Popen([sys.executable,str(ROOT/'scripts/rgb_mvs_complement.py'),source,mode],stdout=log,stderr=subprocess.STDOUT,cwd=ROOT);construction[case]=(p,log);print('QUEUE_BUILD',case,p.pid,flush=True)
  for case,(p,log) in list(construction.items()):
   if p.poll() is not None:
    log.close();assert p.returncode==0,('Construction failed',case,p.returncode)
  expected=json.loads((BASE/'expected_cases.json').read_text());pending=[]
  for case in expected:
   if case in completed:continue
   metadata=BASE/'models'/case/'reconstruction.json'
   if not metadata.exists():pending.append(case);continue
   try:json.loads(metadata.read_text())
   except json.JSONDecodeError:pending.append(case);continue
   if not (BASE/'evaluation'/f'{case}.json').exists() or not glb_complete(case):call('evaluate_'+case,[ROOT/'scripts/rgb_major_evaluate.py',case])
   if not (BASE/'global_void_check/results'/f'{case}.json').exists():call('void_'+case,[ROOT/'scripts/rgb_global_void_check.py',case])
   completed.append(case)
  state={'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'completed':completed,'pending':pending,'expected':len(expected)};save(BASE/'processing_state.json',state)
  if len(completed)==len(expected):save(BASE/'all_expected_complete.json',state);print('QUEUE_ALL_DONE',len(completed),flush=True);return
  time.sleep(25)
if __name__=='__main__':
 try:run()
 except Exception:
  (BASE/'processing_error.txt').write_text(traceback.format_exc());raise
