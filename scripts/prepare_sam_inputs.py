"""Prepare reviewable masks for product images; originals remain unchanged."""
from pathlib import Path
import json
import cv2
import numpy as np
from PIL import Image, ImageDraw
ROOT=Path(__file__).resolve().parents[1]
cat=json.loads((ROOT/'assets/catalog.json').read_text())
thumbs=[]
for entry in cat['assets']+cat['scene_assets']:
    directory=ROOT/'assets'/entry['id']
    meta=json.loads((directory/'asset.json').read_text())
    source=directory/meta['reference_image']
    im=Image.open(source).convert('RGB')
    # Split the two photographed wrenches and exclude advertising text.
    if entry['id'].startswith('milwaukee_48_22_74'):
        w,h=im.size
        box=(.035,.285,.97,.555) if entry['id'].endswith('7410') else (.37,.525,.96,.712)
        im=im.crop(tuple(int(v*s) for v,s in zip(box,(w,h,w,h))))
    im.thumbnail((1600,1600))
    a=np.asarray(im)
    fg=(a.min(axis=2)<242).astype(np.uint8)
    n,lab,stats,centroids=cv2.connectedComponentsWithStats(fg,8)
    mask=(lab==(1+np.argmax(stats[1:,cv2.CC_STAT_AREA]))).astype(np.uint8)*255
    # Close single-pixel compression gaps without filling handle holes.
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    out=directory/'sam_input'; out.mkdir(exist_ok=True)
    im.save(out/'rgb.png'); Image.fromarray(mask).save(out/'mask.png')
    rgba=np.dstack((a,mask)); Image.fromarray(rgba).save(out/'rgba.png')
    bg=np.zeros_like(a)+np.array([190,220,190],dtype=np.uint8)
    overlay=np.where(mask[:,:,None]>0,a,bg)
    preview=Image.fromarray(overlay); preview.thumbnail((300,220))
    tile=Image.new('RGB',(320,255),'white'); tile.paste(preview,((320-preview.width)//2,5)); ImageDraw.Draw(tile).text((5,235),entry['id'],fill='black'); thumbs.append(tile)
    meta['sam_input']={'rgb':'sam_input/rgb.png','mask':'sam_input/mask.png','mask_method':'white-background connected component with manually specified wrench crops','mask_status':'draft_pending_review'}
    (directory/'asset.json').write_text(json.dumps(meta,indent=2)+'\n')
sheet=Image.new('RGB',(320*4,255*4),'#dddddd')
for i,tile in enumerate(thumbs): sheet.paste(tile,((i%4)*320,(i//4)*255))
(ROOT/'outputs').mkdir(exist_ok=True)
sheet.save(ROOT/'outputs/mask_review.jpg')
print('Prepared',len(thumbs),'inputs')
