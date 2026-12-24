"""Fetch missing checkpoint byte ranges concurrently; final verification is separate."""
from pathlib import Path
import json,urllib.request,urllib.parse,concurrent.futures,time,shutil
root=Path(__file__).resolve().parents[1]/'models/pi05_base'
manifest=json.loads((root/'download_manifest.json').read_text());jobs=[];files=[]
chunk=128*1024*1024
for item in manifest['items']:
 rel=item['name'].removeprefix('checkpoints/pi05_base/');dest=root/rel
 if not rel or rel.endswith('/') or int(item['size'])==0:continue
 size=int(item['size'])
 if dest.exists() and dest.stat().st_size==size:continue
 part=dest.with_name(dest.name+'.part');offset=part.stat().st_size if part.exists() else 0
 ranges=[]
 for start in range(offset,size,chunk):
  end=min(start+chunk,size)-1;path=root/'range_chunks'/f'{dest.name}_{start}_{end}'
  job=(item['name'],start,end,path);jobs.append(job);ranges.append(job)
 files.append((part,size,ranges))
def fetch(job):
 name,start,end,path=job;path.parent.mkdir(parents=True,exist_ok=True);size=end-start+1
 if path.exists() and path.stat().st_size==size:return
 url='https://storage.googleapis.com/openpi-assets/'+urllib.parse.quote(name,safe='/')
 for attempt in range(6):
  try:
   req=urllib.request.Request(url,headers={'Range':f'bytes={start}-{end}'})
   with urllib.request.urlopen(req,timeout=60) as response:
    assert response.status==206 and response.headers['Content-Range'].startswith(f'bytes {start}-{end}/')
    with path.open('wb') as out:shutil.copyfileobj(response,out,4*1024*1024)
   assert path.stat().st_size==size
   print('RANGE_DONE',path.name,flush=True);return
  except Exception:
   if attempt==5:raise
   time.sleep(1+attempt)
print('RANGES',len(jobs),'BYTES',sum(j[2]-j[1]+1 for j in jobs),flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:list(pool.map(fetch,jobs))
for part,size,ranges in files:
 part.parent.mkdir(parents=True,exist_ok=True)
 with part.open('ab') as out:
  for _,start,end,path in ranges:
   assert out.tell()==start
   with path.open('rb') as source:shutil.copyfileobj(source,out,8*1024*1024)
 assert part.stat().st_size==size
print('RANGE_ASSEMBLY_COMPLETE: run download_pi05.py for full MD5 verification.',flush=True)
