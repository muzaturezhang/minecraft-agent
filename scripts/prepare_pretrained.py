#!/usr/bin/env python3
"""Check and optionally cache pinned baseline models on the remote server."""
import argparse
import fnmatch
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from rl.core import create_run, require_remote


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/pretrained_baselines.json')
    parser.add_argument('--download', action='store_true')
    args = parser.parse_args()
    require_remote()
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download, constants
    from huggingface_hub.errors import LocalEntryNotFoundError
    cfg = json.loads(Path(args.config).read_text())
    run = create_run({'output_root': 'outputs/pretrained_preparation'})
    (run / 'config.json').write_text(json.dumps(cfg, indent=2))
    state = {'status': 'running', 'download': args.download, 'models': {}}
    print(f'RUN_DIR={run}', flush=True)
    patterns = ['*.json', '*.safetensors', '*.txt', '*.model', '*.jinja', '*.tiktoken']
    try:
        for name, model in cfg['models'].items():
            repo, revision = model['model_name'], model['model_revision']
            info = HfApi().model_info(repo, revision=revision, files_metadata=True, timeout=30)
            if info.sha != revision:
                raise ValueError(f'Revision mismatch for {repo}')
            files = [s for s in info.siblings if any(fnmatch.fnmatch(s.rfilename, p) for p in patterns)]
            missing_bytes = 0
            for item in files:
                try:
                    hf_hub_download(repo, item.rfilename, revision=revision, local_files_only=True)
                except LocalEntryNotFoundError:
                    if item.size is None:
                        raise ValueError(f'Cannot estimate download size: {item.rfilename}')
                    missing_bytes += item.size
            cache = Path(constants.HF_HUB_CACHE).expanduser()
            parent = cache
            while not parent.exists():
                parent = parent.parent
            free = shutil.disk_usage(parent).free
            record = {'repo': repo, 'revision': revision, 'missing_bytes': missing_bytes, 'free_bytes': free}
            state['models'][name] = record
            (run / 'state.json').write_text(json.dumps(state, indent=2))
            print(json.dumps({'candidate': name, **record}), flush=True)
            if args.download:
                if free < missing_bytes + 4 * 1024 ** 3:
                    raise RuntimeError('Model download would leave less than 4 GiB free')
                path = snapshot_download(repo, revision=revision, allow_patterns=patterns, max_workers=2)
                record['snapshot_path'] = path
                record['files'] = []
                for item in files:
                    p = Path(path) / item.rfilename
                    if not p.is_file() or p.stat().st_size != item.size:
                        raise ValueError(f'Incomplete cached file: {item.rfilename}')
                    record['files'].append({'name': item.rfilename, 'bytes': p.stat().st_size})
                for item in ('config.json', 'tokenizer_config.json', 'chat_template.jinja'):
                    p = Path(path) / item
                    if p.is_file():
                        record[item + '_sha256'] = hashlib.sha256(p.read_bytes()).hexdigest()
            record['status'] = 'cached' if args.download else 'metadata_checked'
            (run / 'state.json').write_text(json.dumps(state, indent=2))
        state['status'] = 'completed'
        (run / 'state.json').write_text(json.dumps(state, indent=2))
    except Exception as exc:
        state.update(status='failed', error=str(exc))
        (run / 'state.json').write_text(json.dumps(state, indent=2))
        raise


if __name__ == '__main__':
    main()
