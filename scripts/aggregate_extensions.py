"""Collect extension test scores separately from the preserved ten-pass results."""
import argparse
import csv
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    rows=[]
    for file in sorted(args.runs.glob('static/*/*/seed_1111/run.json')):
        run=json.loads(file.read_text());scored=file.parent/'scores/test.json'
        if run['status']!='complete' or not scored.exists():
            continue
        record=json.loads(scored.read_text())
        if record['prediction_sha256']!=run['results']['test']['prediction_sha256']:
            raise ValueError('Stale extension prediction scores')
        for scorer,metrics in record['scores'].items():
            rows.append(dict(system=run['settings']['system'],language=run['settings']['language'],seed=1111,
                completed_passes=run['completed_passes'],best_epoch=run['best_epoch'],best_dev_f1=run['best_dev_f1'],
                stop_reason=run['stop_reason'],scorer=scorer,test_f1=metrics['f1_percent']))
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'results.json').write_text(json.dumps(dict(seed=1111,total_pass_cap=200,patience=20,records=rows),indent=2)+'\n')
    if rows:
        with (args.output/'results.csv').open('w',newline='') as file:
            writer=csv.DictWriter(file,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(f'Collected {len(rows)//2} completed extension configurations.')


if __name__=='__main__':
    main()
