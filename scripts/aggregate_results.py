"""Build full-condition SPMRL tables and retain the archived Penn table."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LANGUAGES = ('basque', 'french', 'german', 'hebrew', 'hungarian', 'korean', 'polish', 'swedish')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=ROOT / 'outputs')
    parser.add_argument('--output', type=Path, default=ROOT / 'results')
    args = parser.parse_args()
    config = json.loads((ROOT / 'configs/experiment.json').read_text())
    manifest = json.loads((ROOT / 'data/manifest.json').read_text())
    expected = {(row['dataset'], row['split']): row for row in manifest['files'] if row['file'].startswith('spmrl/')}
    historical = json.loads((ROOT / 'results/sources/spmrl-rescored.json').read_text())['runs']
    prior = {row['dataset']: row for row in historical}
    records, scores = [], {}
    for language, run in prior.items():
        for scorer, value in run['scores'].items():
            records.append(dict(dataset=language, system='bu', oracle='static', seed=1111, regime='full',
                                protocol='prior-supplied-pos-bu', scorer=scorer,
                                f1_percent=value['f1_percent'], status='historical-baseline'))
    for system in ('td', 'bu'):
        for language in LANGUAGES:
            directory = args.runs / f'static/{system}/{language}/seed_1111'
            file = directory / 'run.json'
            if not file.exists():
                continue
            run = json.loads(file.read_text())
            if run['status'] != 'complete':
                continue
            settings = run['settings']
            if (settings['seed'], settings['system'], settings['language'], settings['protocol']) != (
                    1111, system, language, 'spmrl2027-full-v1'):
                raise ValueError(f'Unexpected current-run identity in {file}')
            if settings['epochs'] != 10 or settings['epoch_size'] != 0 or settings['training'] != config['training']:
                raise ValueError(f'Training configuration differs from SPMRL 2027 in {file}')
            if settings['representations'] != config['representations']:
                raise ValueError(f'Representation configuration differs in {file}')
            for split in ('train', 'dev', 'test'):
                if settings['data'][split] != expected[language, split]['sha256']:
                    raise ValueError(f'Full-data files differ in {file}')
            scored_file = directory / 'scores/test.json'
            if not scored_file.exists():
                continue
            scored = json.loads(scored_file.read_text())
            if (scored['seed'], scored['system'], scored['dataset']) != (1111, system, language):
                raise ValueError(f'Score identity differs in {scored_file}')
            if scored['prediction_sha256'] != run['results']['test']['prediction_sha256']:
                raise ValueError(f'Stale prediction scores in {scored_file}')
            if set(scored['scores']) != {'evalb', 'jp_evalb'}:
                raise ValueError(f'Both test scorers are required in {scored_file}')
            for scorer, value in scored['scores'].items():
                calculated = 200 * value['matched_brackets'] / (value['gold_brackets'] + value['predicted_brackets'])
                if abs(calculated - value['f1_percent']) > 1e-10:
                    raise ValueError(f'Bracket totals disagree in {scored_file}')
                records.append(dict(dataset=language, system=system, oracle='static', seed=1111, regime='full',
                                    protocol='spmrl2027-full-v1', scorer=scorer,
                                    f1_percent=value['f1_percent'], status='complete'))
            scores[system, language] = scored['scores']
    matrix = [dict(dataset=language, system=system, oracle=oracle, seed=1111, regime='full',
                   status='complete' if oracle == 'static' and (system, language) in scores else 'pending')
              for language in LANGUAGES for system in ('td', 'bu') for oracle in ('static', 'R1', 'R2', 'R3')]
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'results.json').write_text(json.dumps(dict(seed=1111, active_family='spmrl',
        experiment_regimes=['full'], standard_deviation=None, records=records, experiment_matrix=matrix), indent=2) + '\n')
    with (args.output / 'static-results.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)
    rows = []
    for language in LANGUAGES:
        values = []
        for system in ('td', 'bu'):
            for scorer in ('evalb', 'jp_evalb'):
                value = scores.get((system, language), {}).get(scorer)
                values.append(f"{value['f1_percent']:.2f}" if value is not None else '---')
        old = [f"{prior[language]['scores'][scorer]['f1_percent']:.2f}" for scorer in ('evalb', 'jp_evalb')]
        rows.append([language.title(), f"{expected[language, 'train']['trees']:,}", *values, *old])
    header = ['Language', 'Train trees', 'TD EVALB', 'TD JP-EVALB', 'BU EVALB', 'BU JP-EVALB',
              'Prior BU EVALB', 'Prior BU JP-EVALB']
    caption = ('Full-condition SPMRL test F1 with seed 1111 and supplied sentence/token boundaries. '
               'Current TD/BU match the SPMRL 2027 bare-word configuration and predict POS and phrase nodes. '
               'Prior BU shifts completed POS preterminals. Dashes indicate pending scores. '
               'Hebrew and Swedish use their largest available release splits in the single full-data condition.')
    markdown = caption + '\n\n| ' + ' | '.join(header) + ' |\n| ' + ' | '.join(['---'] * 8) + ' |\n'
    markdown += ''.join('| ' + ' | '.join(row) + ' |\n' for row in rows)
    (args.output / 'spmrl-table.md').write_text(markdown)
    latex = ('\\begin{table*}[t]\n\\centering\n\\footnotesize\n\\begin{tabular}{lrrrrrrr}\n\\toprule\n'
             ' & & \\multicolumn{2}{c}{Canonical TD} & \\multicolumn{2}{c}{Canonical BU} & '
             '\\multicolumn{2}{c}{Prior supplied-POS BU} \\\\\n'
             '\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\n'
             'Language & Train trees & EVALB & JP-EVALB & EVALB & JP-EVALB & EVALB & JP-EVALB \\\\\n\\midrule\n')
    latex += ''.join(' & '.join(row) + ' \\\\\n' for row in rows)
    latex += '\\bottomrule\n\\end{tabular}\n\\caption{' + caption + '}\n\\label{tab:spmrl-static}\n\\end{table*}\n'
    (args.output / 'spmrl-table.tex').write_text(latex)
    penn = json.loads((ROOT / 'results/sources/penn-rescored.json').read_text())['runs']
    lookup = {(r['system'], r['dataset']): r for r in penn}
    penn_rows = [[label, *[f"{lookup[system, corpus]['scores'][scorer]['f1_percent']:.2f}"
                           for corpus in ('ptb', 'ctb') for scorer in ('evalb', 'jp_evalb')]]
                 for system, label in (('td', 'Top-down'), ('bu', 'Bottom-up'))]
    caption = 'Archived Penn test F1 with seed 1111. These runs used 200 iterations of 5,000 trees. The current experiment queue covers SPMRL only.'
    text = caption + '\n\n| System | PTB EVALB | PTB JP-EVALB | CTB EVALB | CTB JP-EVALB |\n| --- | --- | --- | --- | --- |\n'
    text += ''.join('| ' + ' | '.join(row) + ' |\n' for row in penn_rows)
    (args.output / 'penn-table.md').write_text(text)
    latex = '\\begin{table*}[t]\n\\centering\n\\begin{tabular}{lrrrr}\n\\toprule\nSystem & PTB EVALB & PTB JP-EVALB & CTB EVALB & CTB JP-EVALB \\\\\n\\midrule\n'
    latex += ''.join(' & '.join(row) + ' \\\\\n' for row in penn_rows)
    latex += '\\bottomrule\n\\end{tabular}\n\\caption{' + caption + '}\n\\label{tab:penn-static}\n\\end{table*}\n'
    (args.output / 'penn-table.tex').write_text(latex)
    print(f'Built full-only SPMRL results with {len(scores)} completed parser/language conditions.')


if __name__ == '__main__':
    main()
