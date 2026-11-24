"""Run full-condition SPMRL constituency experiments with seed 1111."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / 'configs/paired-lexical.json').read_text())
LANGUAGES = tuple(CONFIG['spmrl']['languages'])


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--systems', nargs='+', choices=('td', 'bu'), default=CONFIG['default_systems'])
    parser.add_argument('--datasets', nargs='+', choices=('spmrl', *LANGUAGES), default=('spmrl',))
    parser.add_argument('--oracle', choices=CONFIG['oracles'], default='static')
    parser.add_argument('--seed', type=int, choices=(1111,), default=1111)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--data', type=Path, default=ROOT / 'data')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/paired')
    parser.add_argument('--pos-model-root', type=Path, default=ROOT / 'outputs/pos',
                        help='Shared tagger checkpoints at LANGUAGE/1111/pos.pt')
    parser.add_argument('--scorers', type=Path, default=ROOT / 'scorers')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--resume', action='store_true')
    mode.add_argument('--evaluate-only', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    datasets = list(dict.fromkeys(language for value in args.datasets
                                  for language in (LANGUAGES if value == 'spmrl' else (value,))))
    oracle = CONFIG['oracles'][args.oracle]
    if oracle['status'] != 'implemented' and not args.dry_run:
        parser.error(f"{args.oracle} {oracle['name']} implementation is pending")
    data, output, scorers = [getattr(args, name).expanduser().resolve() for name in ('data', 'output', 'scorers')]
    if not args.dry_run and not (scorers / 'EVALB/evalb').is_file():
        parser.error('Build the pinned EVALB under scorers/EVALB')
    for language in datasets:
        for split in ('train', 'dev', 'test'):
            if not (data / f'spmrl/{language}/{split}.mrg').is_file():
                parser.error(f'Missing {language} {split} input')
    for system in dict.fromkeys(args.systems):
        for language in datasets:
            target = output / args.oracle / system / language / 'seed_1111'
            if oracle['status'] != 'implemented':
                print(json.dumps(dict(system=system, dataset=language, regime='full', seed=1111,
                                      oracle=args.oracle, status='planned', output=str(target))))
                continue
            command = [sys.executable, str(ROOT / 'scripts/spmrl_paired.py'), '--system', system,
                       '--language', language, '--data', str(data / 'spmrl' / language),
                       '--output', str(target), '--device', args.device,
                       '--pos-model', str(args.pos_model_root.expanduser().resolve() / language / '1111/pos.pt')]
            for name in ('resume', 'evaluate_only', 'dry_run'):
                if getattr(args, name):
                    command.append('--' + name.replace('_', '-'))
            if args.dry_run:
                subprocess.run(command, cwd=ROOT, check=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with (target.parent / 'seed_1111.console.log').open('a' if args.resume or args.evaluate_only else 'w') as log:
                with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      text=True, encoding='utf-8', errors='replace') as process:
                    try:
                        for line in process.stdout:
                            print(line, end='', flush=True)
                            log.write(line)
                        status = process.wait()
                    except BaseException:
                        process.terminate()
                        process.wait()
                        raise
            if status:
                raise subprocess.CalledProcessError(status, command)
            if not args.dry_run:
                subprocess.run([sys.executable, str(ROOT / 'scripts/score_runs.py'), '--runs', str(output),
                                '--scorers', str(scorers), '--systems', system, '--datasets', language],
                               cwd=ROOT, check=True)
    if not args.dry_run:
        subprocess.run([sys.executable, str(ROOT / 'scripts/aggregate_paired.py'), '--runs', str(output), '--output', str(ROOT/'results/paired')],
                       cwd=ROOT, check=True)


if __name__ == '__main__':
    try:
        main()
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
