"""Reproduce shared pretrained POS and ten-pass canonical TD/BU training."""
import argparse
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / 'scripts'))
from pretrained_common import CONFIG, LANGUAGES, ROOT, read, validate_pos_cache


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--systems', nargs='+', choices=('bu', 'td'), default=('bu', 'td'))
    parser.add_argument('--datasets', nargs='+', choices=('spmrl', *LANGUAGES), default=('spmrl',))
    parser.add_argument('--oracle', choices=CONFIG['oracles'], default='static')
    parser.add_argument('--seed', type=int, choices=(1111,), default=1111)
    parser.add_argument('--stage', choices=('resources', 'pos', 'parse', 'all'), default='all')
    parser.add_argument('--data', type=Path, default=ROOT / 'data/spmrl')
    parser.add_argument('--resources', type=Path, default=ROOT / 'outputs/pretrained/resources')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/pretrained')
    parser.add_argument('--scorers', type=Path, default=ROOT / 'scorers')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--evaluate-only', action='store_true')
    parser.add_argument('--auxiliary-scoring', action='store_true', help='Also run optional EVALB/JP-EVALB after primary scoring')
    args = parser.parse_args()
    languages = list(dict.fromkeys(l for item in args.datasets for l in (LANGUAGES if item == 'spmrl' else (item,))))
    if CONFIG['oracles'][args.oracle]['status'] != 'implemented':
        if args.dry_run:
            print(dict(oracle=args.oracle, name=CONFIG['oracles'][args.oracle]['name'], status='planned'))
            return
        parser.error('This dynamic oracle is not implemented yet')
    def run(script, arguments):
        command = [sys.executable, str(ROOT / 'scripts' / script), *map(str, arguments)]
        if args.dry_run:
            print(' '.join(command), flush=True)
        else:
            subprocess.run(command, check=True)
    print('Seed 1111; parser budget 10 full passes; POS cap 50000 updates with dev-XPOS stopping.', flush=True)
    if args.stage in ('resources', 'all'):
        run('prepare_pretrained.py', ['--resources', args.resources, '--languages', *languages])
    for language in languages:
        pos = args.output / 'shared_pos' / language / '1111'
        common = ['--language', language, '--data', args.data / language, '--resources', args.resources]
        if args.stage in ('pos', 'all'):
            if not args.dry_run and (pos / 'ready.json').exists():
                assets = read(args.resources / (language + '.json'))
                validate_pos_cache(pos, args.data / language, assets, language)
                print('Reusing frozen shared POS: ' + language, flush=True)
            else:
                run('train_pretrained_pos.py', [*common, '--output', pos, '--device', args.device])
        if args.stage in ('parse', 'all'):
            for system in dict.fromkeys(args.systems):
                output = args.output / args.oracle / system / language / 'seed_1111'
                command = [*common, '--system', system, '--oracle', args.oracle, '--pos', pos, '--output', output, '--device', args.device]
                if args.evaluate_only:
                    command.append('--evaluate-only')
                run('train_pretrained_parser.py', command)
                run('score_spmrl.py', ['--runs', args.output, '--systems', system, '--datasets', language,
                                      '--scorers', args.scorers, '--oracle', args.oracle])
                if args.auxiliary_scoring:
                    run('score_runs.py', ['--runs', args.output, '--systems', system, '--datasets', language,
                                          '--scorers', args.scorers, '--oracle', args.oracle])


if __name__ == '__main__':
    main()
