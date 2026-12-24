"""Two CPU physics workers plus one GPU RGB renderer; never starts training."""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import fcntl,gc,json,subprocess,time
from pathlib import Path
from collect_green_zone_data import ROOT,OUT,ITEMS,dump
from render_green_zone_data import Renderer

def run():
    lock=(OUT/'pipeline.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    start=time.time();totals={}
    for item,(aid,_,_) in ITEMS.items():
        ready_dir=OUT/item/'episodes'
        completed={int(p.parent.name.split('_')[1]) for p in ready_dir.glob('episode_*/READY.json')}
        log=(OUT/item/'physics.log').open('a')
        process=subprocess.Popen([str(ROOT/'.sim-env/bin/python'),'-u',str(ROOT/'scripts/collect_green_zone_data.py'),'--item',item],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        renderer=None
        try:
            renderer=Renderer(item)
            while True:
                results=[]
                for path in sorted((OUT/item/aid).glob('attempt_*/collection_result.json')):
                    index=int(path.parent.name.split('_')[1])
                    if index in completed:continue
                    record=json.loads(path.read_text())
                    if record['success']:results.append(record)
                for record in results:
                    renderer.render(record);completed.add(record['attempt'])
                    dump(OUT/item/'rgb_summary.json',dict(ready_episodes=len(completed),target=2000,views=['chin_rgb','wrist_fisheye','side_rgb'],depth_saved=False))
                    dump(OUT/'pipeline_status.json',dict(status='collecting',current_item=item,current_item_complete=len(completed),completed_items=totals,target_total=6000,training_started=False,elapsed_s=round(time.time()-start,1)))
                code=process.poll()
                if code is not None:
                    if code:raise RuntimeError(f'{item} physics exited {code}; see {log.name}')
                    # Re-scan after process exit so a just-written result is never omitted.
                    pending=[json.loads(p.read_text()) for p in (OUT/item/aid).glob('attempt_*/collection_result.json')]
                    if any(r['success'] and r['attempt'] not in completed for r in pending):continue
                    assert len(completed)==2000,(item,len(completed))
                    break
                if not results:time.sleep(5)
        finally:
            if process.poll() is None:
                process.terminate()
                try:process.wait(timeout=30)
                except subprocess.TimeoutExpired:process.kill();process.wait()
            log.close()
            if renderer is not None:renderer.close()
            del renderer;gc.collect()
            import torch
            torch.cuda.empty_cache()
        totals[item]=len(completed)
    assert sum(totals.values())==6000
    dump(OUT/'complete.json',dict(successful_three_view_episodes=totals,total=6000,training_started=False,next_step='Choose GitHub repository with user and publish simulator code; training only afterward'))
    dump(OUT/'READY.json',dict(raw_collection_complete=True,total=6000,policy_views=['chin_rgb','wrist_fisheye'],review_view='side_rgb',depth_saved=False,note='Native state/actions and 10 Hz images retained; model-specific adapter and training smoke test remain later steps'))
    dump(OUT/'pipeline_status.json',dict(status='complete',completed_items=totals,total=6000,training_started=False))

if __name__=='__main__':
    try:run()
    except BaseException as error:
        dump(OUT/'pipeline_error.json',dict(type=type(error).__name__,message=str(error),time=time.time()))
        raise
