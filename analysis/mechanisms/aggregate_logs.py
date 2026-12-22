"""Read-only aggregation of original completed oracle training records."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

LANGUAGES=('basque','french','german','hebrew','hungarian','korean','polish','swedish')


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()


def aggregate(root,out):
    results=[]
    for oracle in ('R1','R2','R3'):
        for system in ('bu','td'):
            for language in LANGUAGES:
                folder=root/'outputs/pretrained'/oracle/system/language/'seed_1111'
                run=json.loads((folder/'run.json').read_text())
                assert run['status']=='complete' and run['training']['epochs']==10
                path=folder/'oracle-queries.jsonl'
                records={};duplicate=0;bad=[];lines=0
                with path.open() as f:
                    for line_no,line in enumerate(f,1):
                        lines+=1
                        try: a=json.loads(line)
                        except json.JSONDecodeError:
                            bad.append(line_no);continue
                        key=(a['epoch'],a['batch'])
                        duplicate+=key in records
                        records[key]=a
                n=sum(1 for _ in (root/'data/spmrl'/language/'train.mrg').open())
                totals=Counter();epochs=[]
                for epoch in range(1,11):
                    rows=[a for (e,b),a in sorted(records.items()) if e==epoch]
                    count=sum(a['examples'] for a in rows)
                    # Dynamic logs can contain failed numerical attempts. The
                    # last successful record for a batch is the committed replay.
                    if count!=n:
                        raise ValueError(f'{oracle}/{system}/{language}: epoch {epoch} has {count}, expected {n}')
                    assert all(a['completed']==a['examples'] for a in rows)
                    assert [a['batch'] for a in rows]==list(range(len(rows)))
                    epochs.append(dict(epoch=epoch,batches=len(rows),examples=count))
                    for a in rows:
                        for k,v in a.items():
                            if k not in ('epoch','batch','loss','oracle','teacher_forcing') and isinstance(v,(int,float)):
                                totals[k]+=v
                if oracle=='R3':
                    assert totals['repair_deviations']==totals['repair_local_successes']+totals['repair_fallback_completions']
                    assert sum(v for k,v in totals.items() if k.startswith('repair_rule_'))==totals['repair_deviations']
                row=dict(oracle=oracle,parser=system.upper(),language=language,training_sentences=n,
                         epochs=epochs,raw_records=lines,duplicate_batch_records=duplicate,
                         malformed_lines=bad,totals=dict(totals),log_sha256=sha(path))
                if oracle=='R3':
                    den=totals['repair_deviations']
                    row.update(local_coverage=totals['repair_local_successes']/den,
                               fallback_rate=totals['repair_fallback_completions']/den)
                results.append(row)
                print('LOG',oracle,system,language,'duplicates',duplicate,
                      'fallback',totals.get('repair_fallback_completions','n/a'),flush=True)
    out.mkdir(parents=True,exist_ok=True)
    (out/'training-log-aggregation.json').write_text(json.dumps(dict(
        status='complete',runs=results,aggregation='last record per completed epoch/batch; verify full train cardinality for every epoch',
        historical_timings='descriptive only; original hardware/concurrency varied'),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();aggregate(a.root,a.output)
