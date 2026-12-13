"""Reuse the verified offline viewer for the final prior and NIR batch."""
import sys,shutil,json
from rgb_prior_common import *
from rgb_prior_catalog import CASES
from rgb_prior_assets import models

def run():
 import build_rgb_complete_viewer as legacy
 # Local source adaptation, preserving the earlier viewer and builder unchanged.
 source=(ROOT/'scripts/build_rgb_complete_viewer.py').read_text();source=source.replace("baseline='supported_global';order=[baseline,best,'baseline']", "baseline='C26';order=[baseline,best,'W02']").replace('이전 최선 W02','이전 RGB 최선 C26')
 source=source.replace('RGB로 형상을 만들고','RGB와 NIR 및 공개 사전학습 모델로 형상을 만들고').replace('학생회관 RGB 3D 복원 결과','학생회관 3D 복원 결과').replace('C07 C08은 면이 추가되지 않은 동일 형상으로 Word에 기록했습니다.','모든 실험 조건과 실패는 Word에 기록했습니다.').replace('RGB_3D_복원결과_비교.html','3D_복원결과_최종비교.html')
 namespace={'__name__':'rgb_prior_viewer_impl','__file__':str(ROOT/'scripts/build_rgb_complete_viewer.py')};exec(compile(source,'rgb_prior_viewer_impl','exec'),namespace)
 def records():
  data,ids,titles=models();return CASES,ids,titles,data
 for label,old in [('C26','isotropic_rgb_graphcut'),('W02','supported_global')]:
  f=PREVIOUS/'frozen_cases'/f'{old}.json';save(BASE/'frozen_cases'/f'{label}.json',json.loads(f.read_text()));shutil.copyfile(ROOT/'outputs/rgb_complete_research_20261124'/f'{old}.glb',OUTPUT/f'{label}.glb')
 namespace.update(BASE=BASE,OUT=OUTPUT,ROOT=ROOT,records=records);namespace['run']()
 print('PRIOR_VIEWER_READY',flush=True)
if __name__=='__main__':run()
