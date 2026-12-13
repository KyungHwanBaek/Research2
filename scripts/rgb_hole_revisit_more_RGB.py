"""Fetch a bounded RGB sample from potentially overlapping unseen sequences."""
import urllib.request,tarfile,io,json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from rgb_hole_revisit_preview import Capped
from rgb_hole_revisit_common import OUT,save
def run():
    dest=OUT/'additional_RGB_samples';dest.mkdir(exist_ok=True);records=[]
    for seq in ['09-08-17-27-33','10-01-16-20-28']:
        url='https://huggingface.co/datasets/DivisonOfficer/Pixel-aligned_RGB-NIR_stereo_dataset/resolve/main/sampled_540p/'+seq+'.tar.gz';count=0;row={'sequence':seq,'images':[],'source':url}
        try:
            with urllib.request.urlopen(url,timeout=45) as response:
                capped=Capped(response,256*1024*1024)
                with tarfile.open(fileobj=capped,mode='r|gz') as tar:
                    for member in tar:
                        s=member.name.lower()
                        if member.isfile() and '/rgb/' in s and ('left.png' in s or 'left_distorted.png' in s):
                            im=Image.open(io.BytesIO(tar.extractfile(member).read())).convert('RGB');im.thumbnail((720,540));target=dest/(seq+'_'+Path(member.name).parent.parent.name+'.jpg');im.save(target,quality=95);row['images'].append({'member':member.name,'path':str(target)});count+=1
                            if count>=40:break
                row['transport_bytes']=capped.n
        except Exception as e:row['error']=type(e).__name__+': '+str(e)
        records.append(row);save(OUT/'additional_RGB_sample_manifest.json',records);print('EXTRA_RGB_SAMPLES',seq,count,row.get('error'),flush=True)
    font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',14)
    for row in records:
        ims=row['images'];can=Image.new('RGB',(1200,190*((len(ims)+4)//5)),'white');dr=ImageDraw.Draw(can)
        for k,item in enumerate(ims):
            im=Image.open(item['path']);im.thumbnail((235,170));x=k%5*240;y=k//5*190;can.paste(im,(x,y+20));dr.text((x+2,y+2),Path(item['member']).parent.parent.name,font=font,fill='black')
        if ims:can.save(OUT/(row['sequence']+'_additional_contact.jpg'),quality=95)
if __name__=='__main__':run()
