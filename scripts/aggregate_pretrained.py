"""Report only completed, matched pretrained TD/BU runs, without legacy scores."""
import argparse
from pathlib import Path
from pretrained_common import LANGUAGES, ROOT, read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=ROOT / 'outputs/pretrained')
    parser.add_argument('--oracle', choices=('static', 'R1', 'R2', 'R3'), default='static')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.output is None:
        args.output = ROOT / 'results/pretrained' / ('spmrl-table.md' if args.oracle == 'static' else args.oracle + '-spmrl-table.md')
    names = {'static': 'static baselines', 'R1': 'R1 Reachability', 'R2': 'R2 Rollout', 'R3': 'R3 Repair'}
    rows = ['# Pretrained SPMRL full-data ' + names[args.oracle], '',
        'Seed 1111; ten full parser passes; supplied sentence/token boundaries. POS is shared XPOS micro F1 from raw predicted tags, equal to token accuracy here. Constituency scores are labeled test F1. Dashes indicate pending results; no legacy results are substituted.', '',
        '| Language | POS F1 | BU EVALB | BU JP-EVALB | TD EVALB | TD JP-EVALB |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for language in LANGUAGES:
        scores, signatures, pos_counts = [], [], []
        for system in ('bu', 'td'):
            folder = args.runs / args.oracle / system / language / 'seed_1111'
            if (folder / 'run.json').exists() and read(folder / 'run.json')['status'] == 'complete' and (folder / 'scores/test.json').exists():
                run, metrics = read(folder / 'run.json'), read(folder / 'scores/test.json')
                if run['settings']['smoke'] or run['settings']['protocol'] != 'pretrained-paired-v1':
                    raise ValueError('Not a full pretrained run')
                signatures.append(run['settings']['pos_ready_sha256'])
                pos = metrics['pos']
                if pos['gold'] != pos['predicted']:
                    raise ValueError('Shared POS scores require aligned supplied tokens')
                pos_counts.append((pos['gold'], pos['predicted'], pos['matched'], pos['f1_percent']))
                scores += [f"{metrics['scores'][key]['f1_percent']:.2f}" for key in ('evalb', 'jp_evalb')]
            else:
                scores += ['—', '—']
        if len(set(signatures)) > 1:
            raise ValueError('TD and BU used different POS inputs')
        if len(set(pos_counts)) > 1:
            raise ValueError('TD and BU have different predicted POS scores')
        pos = f'{pos_counts[0][3]:.2f}' if pos_counts else '—'
        rows.append('| ' + ' | '.join([language.capitalize(), pos, *scores]) + ' |')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text('\n'.join(rows) + '\n')


if __name__ == '__main__':
    main()
