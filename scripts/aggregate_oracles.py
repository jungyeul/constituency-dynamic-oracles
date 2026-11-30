"""Collect completed full-SPMRL oracle comparisons without operational records."""
import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORACLES = ('static', 'R1', 'R2', 'R3')
SYSTEMS = ('bu', 'td')
LANGUAGES = ('basque', 'french', 'german', 'hebrew', 'hungarian', 'korean', 'polish', 'swedish')


def read(path):
    return json.loads(path.read_text())


def collect(runs):
    rows, shared, references, pos_scores = [], {}, {}, {}
    for oracle in ORACLES:
        for system in SYSTEMS:
            for language in LANGUAGES:
                folder = runs / oracle / system / language / 'seed_1111'
                row = dict(oracle=oracle, system=system, language=language, status='pending', test=None)
                manifest, primary = folder / 'run.json', folder / 'scores/evalb_spmrl.json'
                if manifest.exists() and primary.exists():
                    run = read(manifest)
                    if run['status'] == 'complete':
                        settings, training, scored = run['settings'], run['training'], read(primary)
                        if (settings.get('smoke') or settings['protocol'] != 'pretrained-paired-v1'
                                or settings['seed'] != 1111 or training['epochs'] != 10
                                or settings['system'] != system or settings['language'] != language):
                            raise ValueError('Not a completed matched ten-pass run')
                        if scored['scorer'] != 'EVALB_SPMRL' or scored['parameters'] != 'spmrl.prm':
                            raise ValueError('Wrong primary scorer')
                        signature = settings['pos_ready_sha256']
                        if language in shared and shared[language] != signature:
                            raise ValueError('Oracle conditions used different shared POS inputs')
                        shared[language] = signature
                        reference = scored['gold_sha256']
                        if language in references and references[language] != reference:
                            raise ValueError('Oracle conditions used different test references')
                        references[language] = reference
                        score = scored['score']
                        expected = 200 * score['matched_brackets'] / (score['gold_brackets'] + score['predicted_brackets'])
                        if not math.isclose(score['f1_percent'], expected, abs_tol=1e-8):
                            raise ValueError('Primary F1 disagrees with bracket totals')
                        test = {'evalb_spmrl': score}
                        auxiliary = folder / 'scores/test.json'
                        if auxiliary.exists():
                            aux = read(auxiliary)
                            test.update({k: aux['scores'][k] for k in ('evalb', 'jp_evalb')})
                            pos = aux['pos']
                            if language in pos_scores and pos_scores[language] != pos:
                                raise ValueError('Oracle conditions have different POS test scores')
                            pos_scores[language] = pos
                        row.update(status='complete', parser_passes=10, best_epoch=training['best_epoch'],
                                   best_dev_f1=training['best_dev_f1'], test=test)
                rows.append(row)
    return dict(seed=1111, parser_passes=10,
                input='supplied sentences and tokens, shared Stanza-predicted XPOS',
                checkpoint_selection='highest overall development JP-EVALB phrase F1, earliest tie',
                primary_scorer='EVALB_SPMRL', parameters='spmrl.prm',
                oracle_order=list(ORACLES), languages=list(LANGUAGES),
                pos=pos_scores, results=rows)


def table(data):
    rows = {(r['oracle'], r['system'], r['language']): r for r in data['results']}
    lines = ['# SPMRL full-data oracle comparison', '',
             'Labeled test F1 from EVALB_SPMRL with spmrl.prm. Seed 1111; ten full parser passes; supplied sentences and tokens; shared predicted XPOS and pretrained representations. Checkpoints are selected by development phrase F1. Dashes indicate unavailable completed test scores.', '',
             '| Oracle | Parser | ' + ' | '.join(l.capitalize() for l in LANGUAGES) + ' |',
             '| --- | --- | ' + ' | '.join('---:' for _ in LANGUAGES) + ' |']
    names = {'static': 'Static', 'R1': 'R1 Reachability', 'R2': 'R2 Rollout', 'R3': 'R3 Repair'}
    for oracle in ORACLES:
        for system in SYSTEMS:
            values = []
            for language in LANGUAGES:
                record = rows[oracle, system, language]
                values.append(f"{record['test']['evalb_spmrl']['f1_percent']:.2f}" if record['status'] == 'complete' else '—')
            lines.append('| ' + ' | '.join([names[oracle], system.upper(), *values]) + ' |')
    lines += ['', 'Auxiliary EVALB and JP-EVALB scores and unrounded bracket totals are retained in [oracle-results.json](oracle-results.json). Pending cells are never filled from an interrupted or development-only run.']
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=ROOT / 'outputs/pretrained')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/pretrained/oracle-results.json')
    args = parser.parse_args()
    data = collect(args.runs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2) + '\n')
    args.output.with_name('oracle-comparison.md').write_text(table(data))


if __name__ == '__main__':
    main()
