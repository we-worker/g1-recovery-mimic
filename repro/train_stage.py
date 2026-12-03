"""Run an archived training stage from the experiment root."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def main():
    recipes = json.loads((ROOT / 'repro/training.json').read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=recipes)
    parser.add_argument('--source', type=Path, default=ROOT, help='checkout at the stage source listed in training.json')
    parser.add_argument('--dry-run', action='store_true', help='print the command and exit')
    args = parser.parse_args()
    recipe = recipes[args.stage]
    source_dir = args.source.resolve()
    command = [sys.executable, '-u', '-m', 'partymimic.train', *recipe['args']]
    print(f"Source: {recipe['source']} ({source_dir})", flush=True)
    print(json.dumps(command), flush=True)
    if args.dry_run:
        return 0
    env = {**os.environ, 'PYTHONPATH': str(source_dir / 'src'), 'OMP_NUM_THREADS': '2'}
    return subprocess.call(command, cwd=ROOT, env=env)


if __name__ == '__main__':
    raise SystemExit(main())
