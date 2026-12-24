"""Wait for this study only, then audit and generate its saved artifacts."""
from pathlib import Path
import time,subprocess,json,traceback
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/digit_xy_yaw_24000'
try:
 while not (OUT/'complete.json').exists():time.sleep(20)
 with (OUT/'postprocessing.log').open('w') as log:
  for env,script in [('.sim-env','audit_xy_yaw_24000.py'),('.sam3d-env','plot_xy_yaw_24000.py')]:
   subprocess.run([str(ROOT/env/'bin/python'),str(ROOT/'scripts'/script)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
 (OUT/'READY.json').write_text(json.dumps({'status':'complete_and_audited','audit':json.loads((OUT/'audit.json').read_text())['summary'],'analysis':json.loads((OUT/'analysis.json').read_text()),'artifacts':['xy_angle_success_maps.png','xy_angle_success_maps.pdf','xy_yaw_success_3d.html','per_location_results.json','report.md']},indent=2));print('READY',OUT,flush=True)
except Exception:
 (OUT/'POSTPROCESSING_FAILED.txt').write_text(traceback.format_exc());raise
