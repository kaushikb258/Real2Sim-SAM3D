"""Package existing Gaussian renders into labeled review images."""
from pathlib import Path
import json,math
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1];out=ROOT/'novel_views';out.mkdir(exist_ok=True)
cat=json.loads((ROOT/'assets/catalog.json').read_text());entries=cat['assets']+cat['scene_assets']
font_path='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
def font(size):return ImageFont.truetype(font_path,size)
cards=[]
for n,e in enumerate(entries,1):
 meta=json.loads((ROOT/'assets'/e['manifest']).read_text());title=meta.get('name',e['id'])
 raw=Image.open(ROOT/'assets'/e['id']/'reconstruction/splat_views.jpg').convert('RGB')
 card=Image.new('RGB',(1024,1120),'#eeeeee');card.paste(raw,(0,96));draw=ImageDraw.Draw(card)
 size=26
 while draw.textlength(f'{n:02d}  {title}',font=font(size))>980:size-=1
 draw.text((22,18),f'{n:02d}  {title}',font=font(size),fill='#18222c')
 draw.text((22,57),'SAM 3D Gaussian reconstruction  |  Four novel viewpoints',font=font(20),fill='#4c5965')
 for i,angle in enumerate([0,90,180,270]):
  x=(i%2)*512+18;y=96+(i//2)*512+15
  draw.text((x,y),f'Azimuth {angle}°',font=font(18),fill='#52606b')
 card.save(out/f'{n:02d}_{e["id"]}_novel_views.png');cards.append(card)
w=768;h=840;overview=Image.new('RGB',(w*4,h*4+110),'#dce2e7');d=ImageDraw.Draw(overview)
d.text((28,18),'SAM 3D — 13 reconstructed assets',font=font(38),fill='#162332')
d.text((28,68),'10 tools + workbench + blue tote + gray tote | Four views per asset | Individually framed, not a common scale',font=font(24),fill='#435363')
for i,card in enumerate(cards):overview.paste(card.resize((w,h),Image.Resampling.LANCZOS),((i%4)*w,110+(i//4)*h))
overview.save(out/'00_ALL_13_ITEMS_OVERVIEW.jpg',quality=95)
(out/'README.txt').write_text('13 per-item PNG images, each containing four novel views rendered from the generated SAM 3D Gaussian splats.\n00_ALL_13_ITEMS_OVERVIEW.jpg combines all 13 items.\nViews use azimuths 0, 90, 180 and 270 degrees around each raw reconstruction. Items are framed separately, not shown at a common physical scale.\nThese are generated reconstructions; unseen surfaces and thin parts still require visual inspection.\n')
print(out)
print('Exported',len(cards),'individual images and one combined overview.')
