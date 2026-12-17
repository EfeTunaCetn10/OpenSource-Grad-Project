from pathlib import Path
import numpy as np,json,hashlib
from PIL import Image,ImageOps,ImageDraw
d=Path(__file__).parent
read=lambda p:json.loads(p.read_text())
e=Path('outputs/v4a_v2_e0')
dev=[r for p in sorted((e/'folds').glob('F*/outer.json')) for r in read(p)]
assert len(dev)==9071 and all(r['path'].startswith(('train/','val/')) for r in dev)
old=read(d.parent/'v4a_v2/screened.json')
base=read(e/'scan.json')['phash']+[r['phash'] for r in old]
assert len(base)==9071+len(old)
sha={r['sha256'] for r in dev+old}
D=np.cos(np.pi/32*np.outer(np.arange(8),np.arange(32)+.5))
rows=[]
paths=sorted(d.glob('[0-9]*.json'))
sheet=Image.new('RGB',(900,175*((len(paths)+4)//5+1)))
def paste(im,i,label):
    im.thumbnail((179,155))
    x=i%5*180;y=i//5*175
    sheet.paste(im,(x,y))
    ImageDraw.Draw(sheet).text((x,y+155),label)
for i,p in enumerate(paths):
    r=read(p);jpg=p.with_suffix('.jpg')
    assert hashlib.sha256(jpg.read_bytes()).hexdigest()==r['sha256']
    im=ImageOps.exif_transpose(Image.open(jpg)).convert('RGB')
    z=(D@np.asarray(im.convert('L').resize((32,32),Image.Resampling.LANCZOS))@D.T).ravel()
    h=int.from_bytes(np.packbits(z>np.median(z[1:])).tobytes(),'big')
    r.update(phash=h,size=im.size,exact=r['sha256'] in sha)
    rows.append(r);sha.add(r['sha256'])
    paste(im,i,str(i)+' '+r['match']['canonicalName'])
for i,r in enumerate(rows):
    r['nearest']=min((r['phash']^h).bit_count() for h in base+[a['phash'] for a in rows if a!=r])
    print(i,r['countryCode'],r['eventDate'][:10],r['nearest'],r['exact'],r['media']['license'],r['media']['creator'])
for j,r in enumerate([r for r in dev if r['label']==3][::73]):
    im=Image.open(Path('data/insects')/r['path'])
    paste(im.resize((150,150)),len(paths)+j,r['path'].split('/')[1])
sheet.save(d/'review.jpg',quality=93)
(d/'review.json').write_text(json.dumps(rows,indent=2))
