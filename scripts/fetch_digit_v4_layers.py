from pathlib import Path
from urllib.request import urlopen
from urllib.parse import urljoin
from pxr import UsdUtils
import json,hashlib
root=Path(__file__).resolve().parents[1]/'vendor/digit_v4'
base='https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/Isaac/Robots/Agility/Digit/'
queue=['digit_v4.usd'];seen=set();records=[];skipped=[]
while queue:
 rel=queue.pop(0)
 if rel in seen:continue
 seen.add(rel);path=(root/rel).resolve()
 if not path.is_relative_to(root.resolve()):raise ValueError(rel)
 url=urljoin(base,rel);path.parent.mkdir(parents=True,exist_ok=True)
 if not path.exists():
  with urlopen(url,timeout=60) as r:path.write_bytes(r.read())
 records.append({'path':rel,'url':url,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'bytes':path.stat().st_size})
 print(rel,path.stat().st_size,flush=True)
 layers,assets,payloads=UsdUtils.ExtractExternalReferences(str(path))
 for ref in layers+payloads:
  local=(path.parent/ref).resolve()
  if not local.is_relative_to(root.resolve()):raise ValueError(ref)
  queue.append(str(local.relative_to(root.resolve())))
 skipped.extend(assets)
 (root/'source_manifest.json').write_text(json.dumps({'files':records,'shader_or_other_assets_not_downloaded':sorted(set(skipped))},indent=2))
