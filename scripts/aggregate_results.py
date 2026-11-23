"""Rebuild the seed-1111 Penn and full-SPMRL static result tables."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
LANGUAGES = ('basque', 'french', 'german', 'hebrew', 'hungarian', 'korean', 'polish', 'swedish')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=ROOT / 'outputs')
    parser.add_argument('--representations', type=Path, default=ROOT / 'configs/representations.json')
    args = parser.parse_args()
    config = json.loads((ROOT / 'configs/experiment.json').read_text())
    profiles = json.loads(args.representations.read_text())
    data_manifest = json.loads((ROOT / 'data/manifest.json').read_text())
    expected_spmrl = {(row['dataset'], row['split']): row for row in data_manifest['files']
                      if row['file'].startswith('spmrl/')}
    penn_source = json.loads((RESULTS / 'sources/penn-static.json').read_text())
    spmrl_source = json.loads((RESULTS / 'sources/spmrl-static-full.json').read_text())
    penn = {(row['system'], row['dataset']): row for row in penn_source['runs']}
    if len(penn) != 4 or any(row['seed'] != 1111 for row in penn.values()):
        raise ValueError('Expected four canonical Penn runs with seed 1111')
    rescored_penn = RESULTS / 'sources/penn-rescored.json'
    if rescored_penn.exists():
        updates = json.loads(rescored_penn.read_text())
        for row in updates['runs']:
            identity = (row['system'], row['dataset'])
            if identity not in penn or row['seed'] != 1111:
                raise ValueError('Unexpected Penn rescoring identity')
            penn[identity] = row
    prior_penn, penn = penn, {}
    spmrl = spmrl_source['data']['full']
    if tuple(sorted(spmrl)) != LANGUAGES or spmrl_source['seed'] != 1111:
        raise ValueError('Expected eight full-regime SPMRL runs with seed 1111')
    rescored_spmrl = RESULTS / 'sources/spmrl-rescored.json'
    prior_spmrl = {}
    if rescored_spmrl.exists():
        updates = json.loads(rescored_spmrl.read_text())
        for row in updates['runs']:
            if row['seed'] != 1111 or row['system'] != 'bu' or row['protocol'] != 'prior-supplied-pos-bu':
                raise ValueError('Unexpected prior SPMRL rescoring identity')
            prior_spmrl[row['dataset']] = row['scores']
    rows = []
    for (system, corpus), run in prior_penn.items():
        for scorer, score in run['scores'].items():
            calculated = 200 * score['matched_brackets'] / (score['gold_brackets'] + score['predicted_brackets'])
            if abs(calculated - score['f1_percent']) > 1e-10:
                raise ValueError('Penn bracket totals disagree with corpus F1')
            rows.append(dict(dataset=corpus, system=system, oracle='static', seed=1111,
                             protocol='prior-penn-200x5000', scorer=scorer, f1_percent=calculated,
                             status='historical-baseline'))
    for language in LANGUAGES:
        run = spmrl[language]
        for split in ('dev', 'test'):
            for condition in ('raw', 'reference', 'goldpos'):
                score = run['scores'][split][condition]['constituency']
                calculated = 2 * score['matched'] / (score['gold'] + score['system'])
                if abs(calculated - score['f1']) > 1e-12:
                    raise ValueError(f'SPMRL bracket counts disagree for {language}/{split}/{condition}')
        old_scores = prior_spmrl.get(language, {'jp_evalb': {
            'f1_percent': 100 * run['scores']['test']['reference']['constituency']['f1']}})
        for scorer, value in old_scores.items():
            rows.append(dict(dataset=language, system='bu', oracle='static', seed=1111,
                             protocol='prior-supplied-pos-bu', scorer=scorer, f1_percent=value['f1_percent'],
                             status='historical-baseline'))
    canonical_spmrl = {}
    for system in ('td', 'bu'):
        for corpus in ('ptb', 'ctb'):
            score_file = args.runs / 'static' / system / corpus / 'seed_1111/scores/test.json'
            if score_file.exists():
                manifest = score_file.parent.parent / 'run.json'
                run = json.loads(manifest.read_text())
                settings = run['config']
                if run['status'] != 'complete' or settings['epochs'] != config['training']['epochs'] or settings['epoch_size'] != 0:
                    raise ValueError(f'Penn run does not use the current full-data schedule in {manifest}')
                if settings['bert_model'] != profiles[corpus]['bert_model']:
                    raise ValueError(f'Penn run uses a different transformer in {manifest}')
                scored = json.loads(score_file.read_text())
                if (scored['seed'], scored['system'], scored['dataset']) != (1111, system, corpus):
                    raise ValueError(f'Mismatched score identity in {score_file}')
                if scored['gold_sha256'] != prior_penn[system, corpus]['gold_sha256']:
                    raise ValueError(f'Penn evaluation data differ from the archived comparison in {score_file}')
                penn[system, corpus] = scored
                for scorer, value in scored['scores'].items():
                    rows.append(dict(dataset=corpus, system=system, oracle='static', seed=1111,
                                     protocol='canonical-penn-full10', scorer=scorer,
                                     f1_percent=value['f1_percent'], status='complete'))
        for language in LANGUAGES:
            manifest = args.runs / 'static' / system / language / 'seed_1111/run.json'
            if not manifest.exists():
                continue
            record = json.loads(manifest.read_text())
            if record['status'] != 'complete':
                continue
            settings = record['settings']
            if (settings['seed'], settings['system'], settings['language'], settings['protocol']) != (
                    1111, system, language, 'canonical-pretrained-full-spmrl'):
                raise ValueError(f'Mismatched canonical run in {manifest}')
            if settings['epochs'] != config['training']['epochs'] or settings['epoch_size'] != 0:
                raise ValueError(f'SPMRL run uses a different training schedule in {manifest}')
            if settings['training'] != config['training']:
                raise ValueError(f'SPMRL run uses different training settings in {manifest}')
            if settings['representations'] != profiles[language]:
                raise ValueError(f'SPMRL run uses different pretrained representations in {manifest}')
            for split in ('train', 'dev', 'test'):
                if settings['data'][split] != expected_spmrl[language, split]['sha256']:
                    raise ValueError(f'SPMRL data differ from the full-data comparison in {manifest}')
            score_file = manifest.parent / 'scores/test.json'
            values = {}
            if score_file.exists():
                scored = json.loads(score_file.read_text())
                if (scored['seed'], scored['system'], scored['dataset']) != (1111, system, language):
                    raise ValueError(f'Mismatched score identity in {score_file}')
                if scored['prediction_sha256'] != record['results']['test']['prediction_sha256']:
                    raise ValueError(f'Stale test scores in {score_file}')
                values = {name: value['f1_percent'] for name, value in scored['scores'].items()}
            canonical_spmrl[system, language] = values
            for scorer, value in values.items():
                rows.append(dict(dataset=language, system=system, oracle='static', seed=1111,
                                 protocol='canonical-pretrained-full-spmrl', scorer=scorer, f1_percent=value,
                                 status='complete'))
    matrix = []
    for corpus in ('ptb', 'ctb', *LANGUAGES):
        for system in ('td', 'bu'):
            for oracle in ('static', 'R1', 'R2', 'R3'):
                complete = oracle == 'static' and ((system, corpus) in penn or
                           set(canonical_spmrl.get((system, corpus), {})) == {'evalb', 'jp_evalb'})
                matrix.append(dict(dataset=corpus, system=system, oracle=oracle, seed=1111,
                                   status='complete' if complete else 'pending'))
    (RESULTS / 'results.json').write_text(json.dumps(dict(
        seed=1111, standard_deviation=None,
        note='Single-seed scores. Prior Penn schedules and supplied-POS SPMRL baselines are separate from current ten-pass pretrained runs.',
        records=rows, experiment_matrix=matrix), indent=2) + '\n')
    with (RESULTS / 'static-results.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    penn_rows = []
    for system, label in (('td', 'Top-down'), ('bu', 'Bottom-up')):
        values = []
        for corpus in ('ptb', 'ctb'):
            for scorer in ('evalb', 'jp_evalb'):
                score = penn.get((system, corpus), {}).get('scores', {}).get(scorer)
                values.append(f"{score['f1_percent']:.2f}" if score is not None else '---')
        penn_rows.append([label, *values])
    for system, label in (('td', 'Top-down (prior)'), ('bu', 'Bottom-up (prior)')):
        values = [prior_penn[system, corpus]['scores'][scorer]['f1_percent']
                  for corpus in ('ptb', 'ctb') for scorer in ('evalb', 'jp_evalb')]
        penn_rows.append([label, *[f'{value:.2f}' for value in values]])
    spmrl_rows = []
    for language in LANGUAGES:
        values = []
        for system in ('td', 'bu'):
            for scorer in ('evalb', 'jp_evalb'):
                value = canonical_spmrl.get((system, language), {}).get(scorer)
                values.append(f'{value:.2f}' if value is not None else '---')
        prior = prior_spmrl.get(language, {'jp_evalb': {
            'f1_percent': 100 * spmrl[language]['scores']['test']['reference']['constituency']['f1']}})
        old_values = [f"{prior[scorer]['f1_percent']:.2f}" if scorer in prior else '---'
                      for scorer in ('evalb', 'jp_evalb')]
        spmrl_rows.append([language.title(), f"{spmrl[language]['training_trees']:,}", *values, *old_values])
    headings = [
        ('penn', ['System', 'PTB EVALB', 'PTB JP-EVALB', 'CTB EVALB', 'CTB JP-EVALB'], penn_rows,
         'Canonical static-oracle test F1 with seed 1111. Current runs use ten full-data passes and pretrained BERT plus available character LMs. Prior runs used 200 iterations of 5,000 trees. Dashes indicate pending runs. JP-EVALB uses multiset bracket matching.'),
        ('spmrl', ['Language', 'Train trees', 'TD EVALB', 'TD JP-EVALB', 'BU EVALB', 'BU JP-EVALB',
                   'Prior BU EVALB', 'Prior BU JP-EVALB'], spmrl_rows,
         'SPMRL test F1 with seed 1111, the largest available training splits, and supplied sentence/token boundaries. Current canonical runs use ten full-data passes, pretrained BERT, and character LMs where available. The prior BU parser shifts predicted POS preterminals and learns its lexical representations locally. Dashes indicate pending runs or scores. JP-EVALB uses multiset bracket matching. Hebrew and Swedish reuse their largest available splits.')]
    for name, header, values, caption in headings:
        markdown = caption + '\n\n' + '| ' + ' | '.join(header) + ' |\n'
        markdown += '| ' + ' | '.join('---' for _ in header) + ' |\n'
        markdown += ''.join('| ' + ' | '.join(row) + ' |\n' for row in values)
        (RESULTS / f'{name}-table.md').write_text(markdown)
        latex_header = (' & '.join(header) + ' \\\\\n') if name == 'penn' else (
            ' & & \\multicolumn{2}{c}{Canonical TD} & \\multicolumn{2}{c}{Canonical BU} & '
            '\\multicolumn{2}{c}{Prior supplied-POS BU} \\\\\n'
            '\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\n'
            'Language & Train trees & EVALB & JP-EVALB & EVALB & JP-EVALB & EVALB & JP-EVALB \\\\\n')
        latex = ('\\begin{table*}[t]\n\\centering\n\\footnotesize\n\\begin{tabular}{l' +
                 'r' * (len(header) - 1) + '}\n\\toprule\n' + latex_header +
                 '\\midrule\n' + ''.join(' & '.join(row) + ' \\\\\n' for row in values) +
                 '\\bottomrule\n\\end{tabular}\n\\caption{' + caption + '}\n\\label{tab:' +
                 name + '-static}\n\\end{table*}\n')
        (RESULTS / f'{name}-table.tex').write_text(latex)
    print('Aggregated four canonical Penn runs and eight historical full-SPMRL BU runs.')


if __name__ == '__main__':
    main()
