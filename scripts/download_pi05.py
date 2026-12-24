"""Download official GCS checkpoint; resume partial files and verify MD5."""
from pathlib import Path
import urllib.request, urllib.parse, json, hashlib, base64, concurrent.futures, time
root=Path(__file__).resolve().parents[1]/'models/pi05_base'
manifest=json.loads((root/'download_manifest.json').read_text())
assert not manifest.get('nextPageToken')
def download(item):
    rel=item['name'].removeprefix('checkpoints/pi05_base/')
    dest=root/rel
    if not rel or rel.endswith('/'): return
    dest.parent.mkdir(parents=True,exist_ok=True)
    part=dest.with_name(dest.name+'.part')
    size=int(item['size'])
    if size==0: part.touch(exist_ok=True)
    if dest.exists() and dest.stat().st_size==size: part=dest
    else:
        for attempt in range(5):
            offset=part.stat().st_size if part.exists() else 0
            if offset==size: break
            req=urllib.request.Request('https://storage.googleapis.com/openpi-assets/'+urllib.parse.quote(item['name'],safe='/'),headers={'Range':f'bytes={offset}-'})
            try:
                with urllib.request.urlopen(req,timeout=120) as src:
                    mode='ab' if src.status==206 else 'wb'
                    with part.open(mode) as dst:
                        while chunk:=src.read(4*1024*1024): dst.write(chunk)
                break
            except Exception:
                if attempt==4: raise
                time.sleep(2)
    assert part.stat().st_size==size,rel
    if item.get('md5Hash'):
        h=hashlib.md5()
        with part.open('rb') as f:
            while chunk:=f.read(8*1024*1024): h.update(chunk)
        assert base64.b64encode(h.digest()).decode()==item['md5Hash'],rel
    if part!=dest: part.rename(dest)
    print('Verified',rel,flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool: list(pool.map(download,manifest['items']))
(root/'DOWNLOAD_COMPLETE.json').write_text(json.dumps({'source':'gs://openpi-assets/checkpoints/pi05_base','files':len(manifest['items']),'verified':True},indent=2))
print('PI05_DOWNLOAD_COMPLETE',flush=True)
