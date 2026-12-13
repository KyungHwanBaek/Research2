"""Stream small RGB-only previews from additional public sequences.

Never save an entire mixed-sensor archive. The transport cap applies even
when the requested RGB member is late in the tar stream.
"""
import json,urllib.request,tarfile,io
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from rgb_hole_revisit_common import OUT,save
class Capped:
    def __init__(self,f,limit):self.f=f;self.limit=limit;self.n=0
    def read(self,n=-1):
        if self.n>=self.limit:raise RuntimeError('preview transport cap reached')
        n=min(n if n>=0 else 65536,self.limit-self.n);b=self.f.read(n);self.n+=len(b);return b
def run():
    catalog=json.loads((OUT/'official_dataset_tree.json').read_text())
    names=[x['path'] for x in catalog if x['path'].startswith('sampled_540p/') and x['path'].endswith('.tar.gz') and '09-05-17-34-36' not in x['path']]
    names=['01-26-15-50-11.tar.gz']+names
    dest=OUT/'additional_RGB';dest.mkdir(exist_ok=True);records=[]
    for name in names:
        url='https://huggingface.co/datasets/DivisonOfficer/Pixel-aligned_RGB-NIR_stereo_dataset/resolve/main/'+name
        target=dest/(Path(name).name.removesuffix('.tar.gz')+'.jpg');row={'archive':name,'source':url,'RGB_member':None}
        try:
            with urllib.request.urlopen(url,timeout=45) as resp:
                capped=Capped(resp,32*1024*1024)
                with tarfile.open(fileobj=capped,mode='r|gz') as tar:
                    for member in tar:
                        s=member.name.lower()
                        if member.isfile() and '/rgb/' in s and ('left.png' in s or 'left_distorted.png' in s):
                            b=tar.extractfile(member).read();im=Image.open(io.BytesIO(b)).convert('RGB');im.thumbnail((720,540));im.save(target,quality=93);row.update(RGB_member=member.name,path=str(target));break
                row['transport_bytes']=capped.n
        except Exception as e:row['error']=type(e).__name__+': '+str(e)
        records.append(row);save(OUT/'additional_RGB_previews.json',records);print('PREVIEW',name,row.get('RGB_member'),row.get('error'),flush=True)
    valid=[r for r in records if r.get('path')];font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',17);sheet=Image.new('RGB',(1080,310*((len(valid)+2)//3)),'white');draw=ImageDraw.Draw(sheet)
    for i,row in enumerate(valid):
        im=Image.open(row['path']);im.thumbnail((350,270));x=i%3*360;y=i//3*310;sheet.paste(im,(x,y+28));draw.text((x+3,y+4),Path(row['archive']).name,font=font,fill='black')
    sheet.save(OUT/'additional_RGB_contact.jpg',quality=94)
if __name__=='__main__':run()
