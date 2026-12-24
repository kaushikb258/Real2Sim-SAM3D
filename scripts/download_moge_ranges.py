from pathlib import Path
import urllib.request,concurrent.futures,hashlib,shutil,time
root=Path('models/moge-vitl');size=1256823446
prefix=next((root/'.cache/huggingface/download').glob('*.incomplete'),None)
start=prefix.stat().st_size if prefix else 0
parts=root/'parts';parts.mkdir(exist_ok=True)
print('Preserving prefix',start,flush=True)
ranges=[(x,min(x+64*1024*1024,size)-1) for x in range(start,size,64*1024*1024)]
def fetch(bounds):
 a,b=bounds;p=parts/str(a)
 if p.exists() and p.stat().st_size==b-a+1:return p
 req=urllib.request.Request(f'https://huggingface.co/Ruicheng/moge-vitl/resolve/main/model.pt?download=true&part={a}',headers={'Range':f'bytes={a}-{b}'})
 for retry in range(4):
  try:
   with urllib.request.urlopen(req,timeout=90) as src,p.open('wb') as dst:
    assert src.status==206 and src.headers.get('Content-Range')==f'bytes {a}-{b}/{size}'
    shutil.copyfileobj(src,dst,1024*1024)
   assert p.stat().st_size==b-a+1
   print('Range complete',a,b,flush=True);return p
  except Exception:
   if retry==3:raise
   time.sleep(2)
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool: paths=list(pool.map(fetch,ranges))
output=root/'model.pt'
with output.open('wb') as dst:
 for p in ([prefix] if prefix else [])+paths:
  with p.open('rb') as src:shutil.copyfileobj(src,dst,8*1024*1024)
assert output.stat().st_size==size
h=hashlib.file_digest(output.open('rb'),'sha256').hexdigest()
assert h=='da96b09a0485a3c45a5aa455e67743c8b4efc4dd8437c1f2aa93c2b4303d957f',h
print('MOGE_DOWNLOAD_VERIFIED',flush=True)
