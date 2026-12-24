"""Initialize a fresh collection from published support labels, without episodes."""
import argparse, json, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL_ROOT = '/home/kb/Real2Sim'

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--initialize-collection', action='store_true')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    manifest = json.loads((ROOT / 'configs/runtime_scene_assets.json').read_text())
    missing = [entry['path'] for entry in manifest['files'] if not (ROOT / entry['path']).is_file()]
    for item in ['screwdriver', 'pliers', 'wrench']:
        config = json.loads((ROOT/'configs/collection_inputs'/item/'collection_protocol.json').read_text())
        aid = config['asset_id']
        for name in ['gaussians_metric.ply', 'mesh_metric.glb']:
            path = ROOT/'assets'/aid/'reconstruction'/name
            if not path.is_file(): missing.append(str(path.relative_to(ROOT)))
    if missing:
        raise SystemExit('Missing runtime assets. Download and extract runtime_scene_assets.tar.gz at the repository root first:\n'+'\n'.join(missing))
    if args.initialize_collection:
        output = ROOT/'outputs/green_zone_6000_v1'
        if output.exists():
            raise SystemExit(f'Refusing to overwrite existing collection: {output}')
        output.parent.mkdir(exist_ok=True)
        shutil.copytree(ROOT/'configs/collection_inputs', output)
        for path in output.rglob('*'):
            if path.suffix in {'.xml', '.json'}:
                text = path.read_text()
                path.write_text(text.replace(ORIGINAL_ROOT, str(ROOT)))
        print(f'Initialized fresh collection inputs: {output}')
    print(f'Runtime files present: {len(manifest["files"])}. No collection or training was started.')

if __name__ == '__main__':
    main()
