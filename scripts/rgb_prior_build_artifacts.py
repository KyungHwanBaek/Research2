"""Build final artifacts only after the complete new evaluation batch."""
import time,subprocess,os
from rgb_prior_common import *
def main():
 while not (BASE/'EVALUATION_COMPLETE.json').exists():
  time.sleep(15)
 bundle='/Users/baekkyunghwan/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3';mesh=str(ROOT/'.venv-mesh312/bin/python');skill='/Users/baekkyunghwan/.codex/plugins/cache/openai-primary-runtime/documents/26.1119.11507/skills/documents';env=os.environ.copy();env['FONTCONFIG_FILE']=str(ROOT/'outputs/rgb_work_report_20261124/font_test/fonts.conf');OUTPUT.mkdir(exist_ok=True)
 steps=[('evidence',[mesh,'scripts/rgb_prior_evidence.py']),('assets',[mesh,'scripts/rgb_prior_assets.py']),('word',[bundle,'scripts/build_rgb_prior_report.py']),('viewer',[mesh,'scripts/build_rgb_prior_viewer.py']),('render',[bundle,skill+'/render_docx.py',str(OUTPUT/'3D복원_전체실험_최종통합보고서.docx'),'--output_dir',str(OUTPUT/'qa_final'),'--emit_pdf']),('a11y',[bundle,skill+'/scripts/a11y_audit.py',str(OUTPUT/'3D복원_전체실험_최종통합보고서.docx'),'--out_json',str(OUTPUT/'a11y.json')])]
 for name,args in steps:
  save(OUTPUT/'build_state.json',{'active':name})
  with (OUTPUT/('build_'+name+'.log')).open('w') as f:subprocess.run(args,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
 save(OUTPUT/'BUILD_COMPLETE.json',{'visual_QA_required':True,'stages':[n for n,_ in steps]})
if __name__=='__main__':main()
