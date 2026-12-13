"""Supplementary batch assessment only after its predeclared geometry is done."""
import argparse
from final_rgb_common import OUT, save, sha
from final_rgb_evaluate import images
def run(cases,batch):
    import mentor_metric_eval as e
    plans=[p for p in [OUT/'selector_plan.json',OUT/'highres_plan.json'] if p.exists()]
    save(OUT/'evaluation'/batch/'supplementary_plans.json',{'plans':{str(p):sha(p) for p in plans},'same_scene_development':True,'LiDAR_fitting':False})
    e.OUT=OUT;e.images=images;e.evaluate(cases,batch)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cases',nargs='+',required=True);p.add_argument('--batch',required=True);a=p.parse_args();run(a.cases,a.batch)
