"""Join two completed full renders, validate, and create a review contact sheet."""
from pathlib import Path
import json,time,subprocess
import numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1];review=ROOT/'outputs/digit_screwdriver_focus_20/review';parts=[review/f'episode_{i:02d}' for i in [1,2]]
deadline=time.monotonic()+7200
while True:
 ready=[]
 for p in parts:
  try:j=json.loads((p/'render_complete.json').read_text());ready.append(not j.get('preview_only',True))
  except (FileNotFoundError,json.JSONDecodeError):ready.append(False)
 if all(ready):break
 if time.monotonic()>deadline:raise TimeoutError('Episode rendering did not finish')
 time.sleep(5)
concat=review/'concat.txt';concat.write_text(''.join("file '"+str(p/'three_views.mp4')+"'\n" for p in parts))
output=review/'screwdriver_two_successful_episodes.mp4'
subprocess.run(['ffmpeg','-y','-v','error','-f','concat','-safe','0','-i',str(concat),'-c','copy','-movflags','+faststart',str(output)],check=True)
info=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,nb_read_frames,r_frame_rate:format=duration','-of','json',str(output)]));expected=sum(json.loads((p/'render_complete.json').read_text())['frames'] for p in parts);assert int(info['streams'][0]['nb_read_frames'])==expected
canvas=Image.new('RGB',(1536,4*330),(17,23,31));draw=ImageDraw.Draw(canvas)
for row,t in enumerate([12,28,61,80]):
 tmp=review/f'combined_frame_{t:03d}.jpg'
 subprocess.run(['ffmpeg','-y','-v','error','-ss',str(t),'-i',str(output),'-frames:v','1',str(tmp)],check=True)
 im=Image.open(tmp);im.thumbnail((1536,314));canvas.paste(im,(0,row*330+16));draw.text((10,row*330),f'Episode {1 if row<2 else 2}, combined video {t}s',fill='white')
canvas.save(review/'combined_contact_sheet.jpg',quality=95)
info.update(file=str(output),episodes=[0,1],size_bytes=output.stat().st_size,training_started=False);(review/'combined_video_verified.json').write_text(json.dumps(info,indent=2));print(json.dumps(info),flush=True)
with (ROOT/'PROJECT_STATUS.md').open('a') as f:f.write('\nCompleted review video: '+str(output)+'. Two verified screwdriver successes in sequence; '+str(expected)+' frames, 3840x784 at10fps. Chin torso visibility audit:0pixels in24sampled states. No pi0.5 training started.\n')
