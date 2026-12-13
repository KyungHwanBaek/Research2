"""CPU RGB geometric retrieval for the newly downloaded photographs."""
import json,cv2,numpy as np
from pathlib import Path
from rgb_hole_revisit_common import OUT,C,NAMES,IMAGES,save
def features(path):
    im=cv2.imread(str(path),0);im=cv2.resize(im,(720,540));k,d=cv2.SIFT_create(nfeatures=2200,contrastThreshold=.025).detectAndCompute(im,None)
    return np.array([a.pt for a in k],dtype='float32'),d
def run():
    cv2.setNumThreads(3);refs=[]
    for j,n in enumerate(NAMES):
        if not n.startswith('left/'):continue
        uv,d=features(IMAGES/n);refs.append({'j':j,'name':n,'uv':uv,'d':d})
    desc=np.concatenate([a['d'] for a in refs]);owner=np.concatenate([np.full(len(a['d']),i) for i,a in enumerate(refs)]);index=cv2.FlannBasedMatcher({'algorithm':1,'trees':4},{'checks':40});index.add([desc]);index.train();bf=cv2.BFMatcher();manifest=json.loads((OUT/'additional_RGB_sample_manifest.json').read_text());rows=[]
    for sequence in manifest:
        for item in sequence['images']:
            uv,d=features(item['path']);row={'sequence':sequence['sequence'],'path':item['path'],'RGB_member':item['member'],'pairs':[]}
            if d is None:rows.append(row);continue
            neighbors=index.knnMatch(d,k=1);votes=np.bincount([owner[m[0].trainIdx] for m in neighbors if m],minlength=len(refs));choices=np.argsort(votes)[-5:][::-1]
            for i in choices:
                ref=refs[i];matches=bf.knnMatch(d,ref['d'],k=2);matches=[m for m,n in matches if m.distance<.75*n.distance];count=0;covered=0
                if len(matches)>=12:
                    q=np.array([uv[m.queryIdx] for m in matches]);r=np.array([ref['uv'][m.trainIdx] for m in matches]);F,inliers=cv2.findFundamentalMat(q,r,cv2.USAC_MAGSAC,1.5,.999,10000)
                    if F is not None and inliers is not None:
                        good=inliers.ravel().astype(bool);count=int(good.sum())
                        if count>=3:covered=float(cv2.contourArea(cv2.convexHull(q[good]))/(720*540))
                row['pairs'].append({'reference':ref['name'],'ratio_matches':len(matches),'fundamental_inliers':count,'query_hull_fraction':covered})
            row['geometric_candidate']=any(v['fundamental_inliers']>=40 and v['query_hull_fraction']>=.05 for v in row['pairs']);rows.append(row);print('EXTRA_GEOMETRY',Path(item['path']).name,max(x['fundamental_inliers'] for x in row['pairs']),row['geometric_candidate'],flush=True)
    save(OUT/'additional_RGB_registration_screen.json',{'RGB_queries':len(rows),'reference_RGB_photos':len(refs),'criterion':'Global SIFT-neighbor retrieval, top5 references; Lowe ratio0.75, fundamental MAGSAC1.5px, at least40 inliers spanning>=5% of image. This is screening only; even a passing pair still needs metric pose verification before insertion.','candidate_queries':sum(r.get('geometric_candidate',False) for r in rows),'registered_photos':0,'rows':rows,'LiDAR_used':False})
if __name__=='__main__':run()
