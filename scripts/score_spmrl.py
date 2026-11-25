"""Primary SPMRL test scoring with the pinned EVALB_SPMRL and spmrl.prm."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from score_runs import CONFIG, LANGUAGES, ROOT, digest, read_score, reference_test_hash


def build(directory):
    source = ROOT / 'support/spmrl/evaluation/EVALB_SPMRL'
    metadata = json.loads((source / 'UPSTREAM.json').read_text())
    for name, expected in metadata['files'].items():
        if digest(source / name) != expected:
            raise ValueError('Bundled EVALB_SPMRL source or parameters changed')
    directory.mkdir(parents=True, exist_ok=True)
    binary = directory / 'evalb_spmrl'
    record = directory / 'build-info.json'
    if binary.exists() and record.exists():
        saved = json.loads(record.read_text())
        if saved['source'] == metadata and saved['binary_sha256'] == digest(binary):
            return binary, source / 'spmrl.prm', saved
    with TemporaryDirectory(prefix='spmrl-build-', dir=directory) as temporary:
        target = Path(temporary) / 'evalb_spmrl'
        subprocess.run([os.environ.get('CC', 'cc'), '-std=gnu89', '-O2', '-w',
                        str(source / 'evalb.c'), '-o', str(target), '-lm'], check=True)
        target.replace(binary)
    saved = dict(source=metadata, binary_sha256=digest(binary))
    temporary_record = record.with_name(record.name + '.' + str(os.getpid()) + '.tmp')
    temporary_record.write_text(json.dumps(saved, indent=2) + '\n')
    temporary_record.replace(record)
    return binary, source / 'spmrl.prm', saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=ROOT / 'outputs/pretrained')
    parser.add_argument('--scorers', type=Path, default=ROOT / 'scorers')
    parser.add_argument('--oracle', choices=CONFIG['oracles'], default='static')
    parser.add_argument('--systems', nargs='+', choices=('bu', 'td'), default=('bu', 'td'))
    parser.add_argument('--datasets', nargs='+', choices=('spmrl', *LANGUAGES), default=('spmrl',))
    args = parser.parse_args()
    binary, params, metadata = build(args.scorers / 'EVALB_SPMRL')
    datasets = list(dict.fromkeys(x for item in args.datasets for x in (LANGUAGES if item == 'spmrl' else (item,))))
    for system in dict.fromkeys(args.systems):
        for dataset in datasets:
            folder = args.runs / args.oracle / system / dataset / 'seed_1111'
            manifest = folder / 'run.json'
            if not manifest.exists():
                print(f'Pending {args.oracle}/{system}/{dataset}', flush=True)
                continue
            run = json.loads(manifest.read_text())
            if run['status'] != 'complete':
                raise ValueError('Primary scoring requires a complete run')
            settings = run['settings']
            if (settings['seed'] != 1111 or settings['smoke'] or settings['system'] != system
                    or settings.get('oracle', 'static') != args.oracle):
                raise ValueError('Incompatible run identity or validation subset')
            gold, prediction = [folder / f'predictions/test.{name}.mrg' for name in ('orig', 'pred')]
            if digest(gold) != reference_test_hash(settings, args.runs, dataset):
                raise ValueError('Reference trees differ from frozen corpus')
            gold_lines, pred_lines = [p.read_text().splitlines() for p in (gold, prediction)]
            if len(gold_lines) != len(pred_lines):
                raise ValueError('Incomplete predicted treebank')
            output = folder / 'scores'
            output.mkdir(exist_ok=True)
            result = subprocess.run([str(binary.resolve()), '-p', str(params.resolve()),
                                     str(gold.resolve()), str(prediction.resolve())], capture_output=True, text=True)
            (output / 'evalb_spmrl.stdout').write_text(result.stdout)
            (output / 'evalb_spmrl.stderr').write_text(result.stderr)
            result.check_returncode()
            score = read_score(result.stdout, len(gold_lines))
            value = dict(oracle=args.oracle, system=system, dataset=dataset, seed=1111,
                         scorer='EVALB_SPMRL', parameters='spmrl.prm', build=metadata,
                         gold_sha256=digest(gold), prediction_sha256=digest(prediction), score=score)
            temporary = output / 'evalb_spmrl.json.tmp'
            temporary.write_text(json.dumps(value, indent=2) + '\n')
            temporary.replace(output / 'evalb_spmrl.json')
            print(f"{args.oracle}/{system}/{dataset}: EVALB_SPMRL {score['f1_percent']:.2f}", flush=True)


if __name__ == '__main__':
    main()
