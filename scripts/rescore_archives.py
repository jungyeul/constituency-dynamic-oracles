"""Rescore the preserved Penn and prior SPMRL predictions with both test metrics."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from score_runs import ROOT, REVISIONS, digest, read_score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scorers', type=Path, default=ROOT / 'scorers')
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / 'vendor/stanza'))
    from stanza.models.constituency import tree_reader
    tools = args.scorers.expanduser().resolve()
    observed = subprocess.check_output(['git', '-C', str(tools / 'EVALB'), 'rev-parse', 'HEAD'], text=True).strip()
    if observed != REVISIONS['EVALB']:
        parser.error('Unexpected EVALB revision')
    params = ROOT / 'support/spmrl/evaluation/COLLINS.prm'
    jp = ROOT / 'support/spmrl/evaluation/jp_evalb.py'
    metadata = dict(seed=1111, scorer_revisions=REVISIONS, jp_evalb_sha256=digest(jp),
                    jp_evalb_protocol='jp-shared-v2 multiset matching', parameter_sha256=digest(params),
                    phrase_scoring='Reference POS restored after decoding',
                    jp_evalb_provenance=json.loads((jp.parent / 'UPSTREAM.json').read_text()))
    jobs = []
    for system in ('td', 'bu'):
        for corpus in ('ptb', 'ctb'):
            run = ROOT / f'artifacts/penn-static/{system}/{corpus}/seed_1111'
            original = json.loads((run / 'run.json').read_text())
            if original['config']['seed'] != 1111 or original['status'] != 'complete':
                raise ValueError(f'Unexpected Penn run in {run}')
            jobs.append(('penn', system, corpus, run / 'predictions/test.orig.mrg',
                         run / 'predictions/test.pred.mrg', None))
    for language in ('basque', 'french', 'german', 'hebrew', 'hungarian', 'korean', 'polish', 'swedish'):
        run = ROOT / f'artifacts/prior-spmrl-bu/{language}/seed_1111'
        original = json.loads((run / 'training.json').read_text())
        if original['seed'] != 1111:
            raise ValueError(f'Unexpected SPMRL seed in {run}')
        gold = ROOT / f'data/spmrl/{language}/test.mrg'
        raw = run / 'test.reference.mrg'
        gold_trees = tree_reader.read_tree_file(str(gold))
        raw_trees = tree_reader.read_tree_file(str(raw))
        if len(gold_trees) != len(raw_trees) or any(g.leaf_labels() != p.leaf_labels()
                                                  for g, p in zip(gold_trees, raw_trees)):
            raise ValueError(f'Incomplete or misaligned SPMRL reference predictions in {run}')
        prediction = run / 'test.scoring.mrg'
        prediction.write_text(''.join(str(p.replace_tags(g)) + '\n' for g, p in zip(gold_trees, raw_trees)),
                              encoding='utf-8')
        jobs.append(('spmrl', 'bu', language, gold, prediction, raw))
    output = ROOT / 'outputs/archive-scoring'
    records = {'penn': [], 'spmrl': []}
    for family, system, dataset, gold, prediction, raw in jobs:
        gold_trees = tree_reader.read_tree_file(str(gold))
        predicted = tree_reader.read_tree_file(str(prediction))
        if len(gold_trees) != len(predicted) or any(g.leaf_labels() != p.leaf_labels()
                                                  for g, p in zip(gold_trees, predicted)):
            raise ValueError(f'Incomplete or misaligned predictions for {system}/{dataset}')
        directory = output / family / system / dataset
        directory.mkdir(parents=True, exist_ok=True)
        scores = {}
        for scorer, command in (
                ('evalb', [str(tools / 'EVALB/evalb'), '-p', str(params)]),
                ('jp_evalb', [sys.executable, str(jp)])):
            result = subprocess.run([*command, str(gold), str(prediction)], capture_output=True,
                                    text=True, cwd=directory)
            (directory / f'{scorer}.stdout').write_text(result.stdout)
            (directory / f'{scorer}.stderr').write_text(result.stderr)
            result.check_returncode()
            scores[scorer] = read_score(result.stdout, len(gold_trees))
        record = dict(system=system, dataset=dataset, seed=1111,
                      protocol='canonical-penn' if family == 'penn' else 'prior-supplied-pos-bu',
                      gold_sha256=digest(gold), prediction_sha256=digest(prediction), scores=scores)
        if raw is not None:
            record['raw_prediction_sha256'] = digest(raw)
        records[family].append(record)
        print(f"{system}/{dataset}: EVALB {scores['evalb']['f1_percent']:.2f}, "
              f"JP-EVALB {scores['jp_evalb']['f1_percent']:.2f}", flush=True)
    for family, runs in records.items():
        target = ROOT / f'results/sources/{family}-rescored.json'
        target.write_text(json.dumps(dict(metadata=metadata, runs=runs), indent=2) + '\n')


if __name__ == '__main__':
    main()
