"""Score completed Penn/SPMRL parser runs using both pinned test scorers."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / 'configs/experiment.json').read_text())
LANGUAGES = tuple(CONFIG['spmrl']['languages'])
REVISIONS = {'EVALB': '00c15be0abea14f2bff03ef2007f2e0cf6f2f5a3'}


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def reference_test_hash(settings, runs, dataset):
    """Resolve references from legacy runs or the verified shared-POS record."""
    if 'data' in settings:
        return settings['data']['test']
    if settings.get('protocol') != 'pretrained-paired-v1':
        raise ValueError('Run does not identify its reference data')
    ready_path = Path(runs) / 'shared_pos' / dataset / '1111/ready.json'
    if digest(ready_path) != settings['pos_ready_sha256']:
        raise ValueError('Shared POS record changed after parser training')
    ready = json.loads(ready_path.read_text())
    upstream = ready['settings']
    if (ready['status'] != 'complete' or upstream.get('smoke') or
            upstream['language'] != dataset or upstream['seed'] != 1111 or
            settings['language'] != dataset):
        raise ValueError('Parser references an incompatible shared POS run')
    return upstream['data']['test']


def read_score(text, sentences):
    rows = [line.split() for line in text.splitlines()
            if re.match(r'^\s*\d+\s+\d+\s+\d+\s+[-\d.]', line)]
    rows = [row for row in rows if len(row) == 12]
    if len(rows) != sentences or any(int(row[0]) != i or int(row[2]) != 0
                                     for i, row in enumerate(rows, 1)):
        raise ValueError('Scorer skipped, rejected, or reordered a test sentence')
    matched, gold, predicted = (sum(int(row[i]) for row in rows) for i in (5, 6, 7))
    if not (0 <= matched <= min(gold, predicted)) or gold + predicted == 0:
        raise ValueError('Invalid corpus bracket totals')
    f1 = 200 * matched / (gold + predicted)
    displayed = re.search(r'Bracketing FMeasure\s*=\s*([^\s]+)', text)
    if not displayed:
        raise ValueError('Missing displayed corpus F1')
    reported = float(displayed.group(1))
    # The C scorer prints NaN when recall and precision are both zero.
    if matched == 0 and math.isnan(reported):
        return dict(f1_percent=f1, matched_brackets=matched, gold_brackets=gold,
                    predicted_brackets=predicted, sentences=sentences)
    if not math.isfinite(reported) or abs(f1 - reported) >= .00500001:
        raise ValueError('Corpus F1 disagrees with the displayed scorer result')
    return dict(f1_percent=f1, matched_brackets=matched, gold_brackets=gold,
                predicted_brackets=predicted, sentences=sentences)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=ROOT / 'outputs')
    parser.add_argument('--scorers', type=Path, default=ROOT / 'scorers')
    parser.add_argument('--oracle', choices=CONFIG['oracles'], default='static')
    parser.add_argument('--systems', nargs='+', choices=('td', 'bu'), default=('td', 'bu'))
    parser.add_argument('--datasets', nargs='+', choices=('spmrl', *LANGUAGES), default=('spmrl',))
    args = parser.parse_args()
    args.runs = args.runs.expanduser().resolve()
    from nltk import Tree
    tools = args.scorers.expanduser().resolve()
    for name, revision in REVISIONS.items():
        observed = subprocess.check_output(['git', '-C', str(tools / name), 'rev-parse', 'HEAD'], text=True).strip()
        if observed != revision:
            parser.error(f'Unexpected scorer revision in {tools / name}')
    params = ROOT / 'support/spmrl/evaluation/COLLINS.prm'
    jp = ROOT / 'support/spmrl/evaluation/jp_evalb.py'
    commands = {'evalb': [str(tools / 'EVALB/evalb'), '-p', str(params)],
                'jp_evalb': [sys.executable, str(jp)]}
    datasets = []
    for name in args.datasets:
        datasets.extend(LANGUAGES if name == 'spmrl' else (name,))
    scored = 0
    for system in dict.fromkeys(args.systems):
        for dataset in dict.fromkeys(datasets):
            directory = args.runs / args.oracle / system / dataset / 'seed_1111'
            manifest = directory / 'run.json'
            if not manifest.exists():
                print(f'Pending {system}/{dataset}', flush=True)
                continue
            run = json.loads(manifest.read_text())
            if run['status'] != 'complete':
                raise ValueError(f'Run is incomplete in {directory}')
            settings = run.get('settings', run.get('config'))
            if settings['seed'] != 1111 or settings['system'] != system:
                raise ValueError(f'Run identity differs in {directory}')
            if settings.get('oracle', 'static') != args.oracle:
                raise ValueError(f'Oracle identity differs in {directory}')
            gold, prediction = [directory / f'predictions/test.{suffix}.mrg' for suffix in ('orig', 'pred')]
            reference_hash = reference_test_hash(settings, args.runs, dataset)
            if digest(gold) != reference_hash:
                raise ValueError(f'Exported references differ from the recorded test input in {directory}')
            gold_lines, predicted_lines = [file.read_text(encoding='utf-8').splitlines() for file in (gold, prediction)]
            if not gold_lines or len(gold_lines) != len(predicted_lines):
                raise ValueError(f'Gold and predicted sentence counts differ in {directory}')
            if any(Tree.fromstring(g).leaves() != Tree.fromstring(p).leaves()
                   for g, p in zip(gold_lines, predicted_lines)):
                raise ValueError(f'Gold and predicted terminal sequences differ in {directory}')
            output = directory / 'scores'
            output.mkdir(exist_ok=True)
            scores = {}
            for name, command in commands.items():
                result = subprocess.run([*command, str(gold), str(prediction)], capture_output=True,
                                        text=True, cwd=output)
                (output / f'{name}.stdout').write_text(result.stdout)
                (output / f'{name}.stderr').write_text(result.stderr)
                result.check_returncode()
                scores[name] = read_score(result.stdout, len(gold_lines))
            record = dict(seed=1111, system=system, dataset=dataset, oracle=args.oracle,
                          gold_sha256=digest(gold), prediction_sha256=digest(prediction),
                          scorer_revisions=REVISIONS, parameter_sha256=digest(params),
                          jp_evalb_sha256=digest(jp), jp_evalb_protocol='jp-shared-v2 multiset matching',
                          jp_evalb_provenance=json.loads((jp.parent / 'UPSTREAM.json').read_text()), scores=scores)
            build_info = tools / 'EVALB/build-info.json'
            if build_info.is_file():
                record['evalb_build'] = json.loads(build_info.read_text())
            raw = directory / 'predictions/test.raw.pred.mrg'
            if raw.exists():
                raw_trees = [Tree.fromstring(line) for line in raw.read_text(encoding='utf-8').splitlines()]
                gold_trees = [Tree.fromstring(line) for line in gold_lines]
                if len(raw_trees) != len(gold_trees) or any(g.leaves() != p.leaves()
                                                          for g, p in zip(gold_trees, raw_trees)):
                    raise ValueError(f'Raw POS predictions are incomplete or misaligned in {directory}')
                gold_tags = [tag for tree in gold_trees for _, tag in tree.pos()]
                predicted_tags = [tag for tree in raw_trees for _, tag in tree.pos()]
                matched = sum(g == p for g, p in zip(gold_tags, predicted_tags))
                record['pos'] = dict(gold=len(gold_tags), predicted=len(predicted_tags), matched=matched,
                                     f1_percent=200 * matched / (len(gold_tags) + len(predicted_tags)))
                record['raw_prediction_sha256'] = digest(raw)
            temporary = output / 'test.json.tmp'
            temporary.write_text(json.dumps(record, indent=2) + '\n')
            temporary.replace(output / 'test.json')
            print(f"{system}/{dataset} EVALB {scores['evalb']['f1_percent']:.2f} "
                  f"JP-EVALB {scores['jp_evalb']['f1_percent']:.2f}", flush=True)
            scored += 1
    if not scored:
        parser.error('No completed runs found for the requested selection')


if __name__ == '__main__':
    main()
