from pathlib import Path
import json,gzip,collections

import argparse,csv
p=argparse.ArgumentParser(description='Aggregate the fixed common Berkeley classification subset.')
p.add_argument('--output',type=Path,required=True)
OUT=p.parse_args().output.resolve()
LANGS=('basque','french','german','hebrew','hungarian','korean','polish','swedish')
ORACLES=('static','R1','R2','R3')
summaries=[json.loads(p.read_text()) for p in (OUT/'bpa').glob('*.summary.json')]
assert len(summaries)==64,len(summaries)
excluded={l:sorted({x['id'] for s in summaries if s['language']==l for x in s['failures']}) for l in LANGS}
pooled={};details=[];consensus=[]
for lang in LANGS:
 records={}
 for oracle in ORACLES:
  for system in ['bu','td']:
   key=f'{oracle}.{system}.{lang}'
   with gzip.open(OUT/'sentences'/f'{key}.jsonl.gz','rt',encoding='utf8') as stream:rows=[json.loads(x) for x in stream]
   records[oracle,system]=rows
   common=[x for x in rows if x['id'] not in excluded[lang]]
   counts=collections.Counter();categories=collections.defaultdict(collections.Counter)
   for x in common:
    counts['sentences']+=1;counts['gold_brackets']+=x['g'];counts['initial_errors']+=x['e']
   with gzip.open(OUT/'bpa'/f'{key}.events.jsonl.gz','rt',encoding='utf8') as stream:
    for line in stream:
     x=json.loads(line)
     if x['id'] in excluded[lang]:continue
     assert 'failure' not in x
     for event in x['events']:
      c=event['structural_category']
      categories[c]['events']+=1;categories[c]['bracket_errors']+=event['bracket_errors']
      counts['events']+=1;counts['attributed_errors']+=event['bracket_errors']
   assert counts['initial_errors']==counts['attributed_errors']
   details.append(dict(language=lang,oracle=oracle,system=system,counts=dict(counts),categories={k:dict(v) for k,v in categories.items()}))
   pool=pooled.setdefault(f'{oracle}.{system}',{'counts':collections.Counter(),'categories':collections.defaultdict(collections.Counter)})
   pool['counts'].update(counts)
   for c,v in categories.items():pool['categories'][c].update(v)
 for system in ['bu','td']:
  c=collections.Counter();labels=collections.Counter();losses=collections.Counter();exactall=0;exactlost=0
  for i,s in enumerate(records['static',system]):
   ds=[records[o,system][i] for o in ORACLES[1:]]
   sm=collections.Counter(map(tuple,s['missing']));dms=[collections.Counter(map(tuple,d['missing'])) for d in ds]
   recovered=sm-(dms[0]|dms[1]|dms[2])
   lost=(dms[0]-sm)&(dms[1]-sm)&(dms[2]-sm)
   c['unanimously_recovered_gold_brackets']+=sum(recovered.values())
   c['unanimously_lost_gold_brackets']+=sum(lost.values())
   for (label,l,r),n in recovered.items():labels[label]+=n
   for (label,l,r),n in lost.items():losses[label]+=n
   exactall+=int(s['e']>0 and all(d['e']==0 for d in ds))
   exactlost+=int(s['e']==0 and all(d['e']>0 for d in ds))
  consensus.append(dict(language=lang,system=system,**dict(c),unanimously_corrected_sentences=exactall,
    unanimously_lost_exact_sentences=exactlost,recovered_labels=dict(labels),lost_labels=dict(losses)))
result={'normalization':'EVALB_SPMRL spmrl.prm, punctuation retained, POS preterminals and deleted labels unscored',
 'berkeley_revision':'1a67d5c1555ab89fa2dc94090cda8402b329e67b',
 'language_specific_classifier':'Stock English heuristic output retained as auxiliary only; primary categories are structural edit types',
 'excluded_from_common_classification':excluded,
 'pooled':{k:{'counts':dict(v['counts']),'categories':{c:dict(n) for c,n in v['categories'].items()}} for k,v in pooled.items()},
 'by_language':details,'unanimous_dynamic_recoveries':consensus,'full_run_summaries':summaries}
(OUT/'bpa-common-results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'excluded':excluded,'pooled':result['pooled']},indent=2))

rows=[]
for oracle in ORACLES:
 for system in ('bu','td'):
  item=result['pooled'][oracle+'.'+system];cats=item['categories']
  get=lambda prefix:sum(v['bracket_errors'] for k,v in cats.items() if k.startswith(prefix))
  full=sum(x['counts']['initial_bracket_errors'] for x in summaries if x['oracle']==oracle and x['system']==system)
  rows.append(dict(oracle=oracle,parser=system.upper(),events=item['counts']['events'],move=get('Reattachment'),
     relabel=get('Different label'),insert=get('Missing'),delete=get('Extra'),
     excluded_sentence_errors=full-item['counts']['initial_errors'],full_corpus_errors=full))
with (OUT/'berkeley-comparison.csv').open('w',newline='') as f:
 writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
