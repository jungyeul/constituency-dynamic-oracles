"""Collect the predicted-POS TD results with the existing matched main BU scores."""
import argparse
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
LANGUAGES=('basque','french','german','hebrew','hungarian','korean','polish','swedish')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,default=ROOT/'outputs/paired')
    parser.add_argument('--output',type=Path,default=ROOT/'results/paired')
    args=parser.parse_args()
    main_bu=json.loads((ROOT/'results/sources/spmrl-rescored.json').read_text())['runs']
    scores={('bu',row['dataset']):row['scores'] for row in main_bu}
    for system in ['td','bu']:
        for language in LANGUAGES:
            run=args.runs/f'static/{system}/{language}/seed_1111';file=run/'run.json';scored=run/'scores/test.json'
            if not(file.is_file() and scored.is_file()):continue
            record=json.loads(file.read_text());value=json.loads(scored.read_text())
            if record['status']!='complete':continue
            settings=record['settings']
            if (settings['protocol'],settings['seed'],settings['epochs'],settings['epoch_size'])!=('spmrl2027-paired-v1',1111,10,0):
                raise ValueError('Unexpected paired-input training protocol')
            if record['results']['test']['prediction_sha256']!=value['prediction_sha256']:raise ValueError('Stale paired scores')
            scores[system,language]=value['scores']
    rows=[]
    for language in LANGUAGES:
        cells=[]
        for system in ['td','bu']:
            for scorer in ['evalb','jp_evalb']:
                value=scores.get((system,language),{}).get(scorer)
                cells.append(f"{value['f1_percent']:.2f}" if value else '---')
        rows.append([language.title(),*cells])
    args.output.mkdir(parents=True,exist_ok=True)
    table='Full-SPMRL test F1, seed 1111, ten complete passes, and the shared Stanza-predicted POS pipeline. BU uses the existing main SPMRL 2027 results; TD uses the custom phrase-only transition system. Dashes indicate pending scores.\n\n'
    table+='| Language | TD EVALB | TD JP-EVALB | BU EVALB | BU JP-EVALB |\n| --- | --- | --- | --- | --- |\n'
    table+=''.join('| '+' | '.join(row)+' |\n' for row in rows)
    (args.output/'spmrl-table.md').write_text(table)
    print('Collected paired-input TD results and the matched main BU baseline.')


if __name__=='__main__':main()
