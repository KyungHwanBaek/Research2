"""Refresh official archive inventory; no geometry or sensor download."""
import json,urllib.request,collections
from pathlib import Path
from rgb_hole_revisit_common import ROOT,OUT,save
def run():
    url='https://huggingface.co/api/datasets/DivisonOfficer/Pixel-aligned_RGB-NIR_stereo_dataset/tree/main?recursive=true&limit=1000'
    with urllib.request.urlopen(url,timeout=45) as f:data=json.load(f)
    save(OUT/'official_dataset_tree.json',data)
    old=json.loads((ROOT/'experiments/rgb_major_recovery_20261124/public_dataset_tree.json').read_text());oldpaths={x['path'] for x in old}
    archives=[{'path':x['path'],'size':x.get('size')} for x in data if x['path'].endswith('.tar.gz')]
    save(OUT/'dataset_refresh.json',{'source':url,'archives':archives,'added_since_previous_catalog':[x for x in archives if x['path'] not in oldpaths]})
    print('OFFICIAL_ARCHIVES',len(archives),'NEW',[x for x in archives if x['path'] not in oldpaths],flush=True)
if __name__=='__main__':run()
