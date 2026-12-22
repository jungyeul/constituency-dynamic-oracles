"""Paired SPMRL error audit and Berkeley transformation search, without models."""
from pathlib import Path
import argparse
import collections
import concurrent.futures
import gzip
import hashlib
import json
import os
import re
import signal
import sys
import time

LANGS = ('basque','french','german','hebrew','hungarian','korean','polish','swedish')
ORACLES = ('static','R1','R2','R3')
DELETED = {'TOP','ROOT','S1','VROOT',''}
PST = None
PE = None
TS = None
ENGLISH = None


def setup(bpa):
    global PST, PE, TS, ENGLISH
    sys.setrecursionlimit(20000)
    sys.path[:0] = [str(bpa), str(bpa/'berkeley_parse_analyser')]
    from nlp_util import pstree, parse_errors
    from berkeley_parse_analyser import transform_search, classify_english
    PST, PE, TS, ENGLISH = pstree, parse_errors, transform_search, classify_english


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    temporary.replace(path)


def base_label(label):
    # EVALB_SPMRL's modify_label trims at the first -, = or #.
    return re.split('[-=#]',label,maxsplit=1)[0]


def normalize(original):
    def visit(node):
        if node.is_terminal():
            return [PST.PSTree(node.word,node.label)]
        children=[x for child in node.subtrees for x in visit(child)]
        label=base_label(node.label)
        if label in DELETED:
            return children
        return [PST.PSTree(None,label,subtrees=children)]
    tree=PST.PSTree(None,'ROOT',subtrees=visit(original))
    tree.calculate_spans()
    return tree


def terms(tree):
    return [(n.word,n.label) for n in tree if n.is_terminal()]


def brackets(tree):
    return collections.Counter((n.label,*n.span) for n in tree if not n.is_terminal() and n.parent is not None)


def length_bin(n):
    return '1-10' if n<=10 else '11-20' if n<=20 else '21-30' if n<=30 else '31-40' if n<=40 else '41-60' if n<=60 else '61+'


def span_bin(n):
    return '1' if n==1 else '2-5' if n<=5 else '6-10' if n<=10 else '11-20' if n<=20 else '21+'


def scorer_rows(path):
    rows=[]
    for line in path.read_text().splitlines():
        cells=line.split()
        if len(cells)==12 and cells[0].isdigit():
            rows.append(tuple(int(cells[k]) for k in (0,1,2,5,6,7)))
    return rows


def basic_job(job):
    root,out,bpa,oracle,system,language,limit=job
    setup(bpa)
    key=f'{oracle}.{system}.{language}'
    folder=root/'outputs/pretrained'/oracle/system/language/'seed_1111'
    refs=(folder/'predictions/test.orig.mrg').read_text().splitlines()
    preds=(folder/'predictions/test.pred.mrg').read_text().splitlines()
    raws=(folder/'predictions/test.raw.pred.mrg').read_text().splitlines()
    data=(root/'data/spmrl'/language/'test.mrg').read_text().splitlines()
    expected=scorer_rows(folder/'scores/evalb_spmrl.stdout')
    assert len(refs)==len(preds)==len(raws)==len(data)==len(expected),(key,len(refs),len(expected))
    if limit:
        refs,preds,raws,data,expected=[x[:limit] for x in (refs,preds,raws,data,expected)]
    total=collections.Counter(); bins=collections.defaultdict(collections.Counter)
    labels=collections.defaultdict(collections.Counter)
    pos=hashlib.sha256(); words_digest=hashlib.sha256(); gold_digest=hashlib.sha256()
    dest=out/'sentences'/f'{key}.jsonl.gz';dest.parent.mkdir(parents=True,exist_ok=True)
    started=time.time()
    with gzip.open(dest,'wt',encoding='utf8',compresslevel=1) as stream:
        for sid,(gtext,ptext,rtext,dtext,scored) in enumerate(zip(refs,preds,raws,data,expected,strict=True),1):
            goldraw=PST.tree_from_text(gtext);predraw=PST.tree_from_text(ptext);raw=PST.tree_from_text(rtext)
            datum=PST.tree_from_text(dtext)
            gt,pt,rt,dt=terms(goldraw),terms(predraw),terms(raw),terms(datum)
            words=[x[0] for x in gt]
            assert gt==pt and [x[0] for x in rt]==words==[x[0] for x in dt],(key,sid,'tokens/POS')
            pos.update((json.dumps(rt,ensure_ascii=False)+'\n').encode())
            words_digest.update((json.dumps(words,ensure_ascii=False)+'\n').encode())
            gold=normalize(goldraw);pred=normalize(predraw)
            g,p=brackets(gold),brackets(pred);m=g&p
            counts=dict(m=sum(m.values()),g=sum(g.values()),p=sum(p.values()))
            missing,extra=g-p,p-g
            counts['e']=sum(missing.values())+sum(extra.values())
            counts['exact']=int(counts['e']==0)
            counts['sentences']=1
            assert scored[0]==sid and scored[2]==0 and scored[3:]==(counts['m'],counts['g'],counts['p']),(key,sid,scored,counts)
            assert len(PE.get_errors(pred,gold))==counts['e'],(key,sid,'BPA span mismatch')
            for (label,left,right),number in g.items():labels[label]['gold']+=number
            for (label,left,right),number in p.items():labels[label]['predicted']+=number
            for (label,left,right),number in m.items():labels[label]['matched']+=number
            total.update(counts);bins[length_bin(len(words))].update(counts)
            gold_digest.update((str(gold)+'\n').encode())
            row=dict(id=sid,length=len(words),words=words,**counts,
                missing=list(missing.elements()),extra=list(extra.elements()),gold=str(gold),pred=str(pred))
            stream.write(json.dumps(row,ensure_ascii=False)+'\n')
    if not limit:
        saved=json.loads((folder/'scores/evalb_spmrl.json').read_text())['score']
        assert (total['m'],total['g'],total['p'],total['sentences'])==(saved['matched_brackets'],saved['gold_brackets'],saved['predicted_brackets'],saved['sentences'])
    summary=dict(oracle=oracle,system=system,language=language,key=key,counts=dict(total),
        length_bins={k:dict(v) for k,v in bins.items()},labels={k:dict(v) for k,v in labels.items()},
        raw_pos_sha256=pos.hexdigest(),words_sha256=words_digest.hexdigest(),gold_sha256=gold_digest.hexdigest(),
        seconds=time.time()-started)
    save(out/'basic'/f'{key}.json',summary)
    return {'key':key,'sentences':total['sentences'],'seconds':round(time.time()-started,2)}


def classify(info,gold,test):
    ENGLISH.classify(info,gold,test)
    info['english_heuristic_category']=info['classified_type']
    op=info['type']
    if op=='init': category='Initial state'
    elif op=='move': category='Reattachment'
    elif op=='relabel': category='Different label'
    elif op in ('add','remove'):
        direction='Missing' if op=='add' else 'Extra'
        if info.get('over_word'):category=direction+' single-word phrase'
        elif len(info.get('subtrees',[]))==1:category=direction+' unary constituent'
        else:category=direction+' branching constituent'
    else:raise ValueError(op)
    info['structural_category']=category


class SearchTimeout(Exception):pass


def timeout_handler(*_):raise SearchTimeout('60-second per-sentence search limit')


def bpa_job(job):
    root,out,bpa,oracle,system,language,limit=job
    setup(bpa);signal.signal(signal.SIGALRM,timeout_handler)
    key=f'{oracle}.{system}.{language}'
    cat=collections.defaultdict(collections.Counter)
    english=collections.defaultdict(collections.Counter)
    total=collections.Counter();started=time.time();failures=[]
    target=out/'bpa';target.mkdir(exist_ok=True)
    with gzip.open(out/'sentences'/f'{key}.jsonl.gz','rt',encoding='utf8') as incoming, gzip.open(target/f'{key}.events.jsonl.gz','wt',encoding='utf8',compresslevel=1) as stream:
        for line in incoming:
            row=json.loads(line);total['sentences']+=1;total['initial_bracket_errors']+=row['e']
            if not row['e']:
                total['classified_sentences']+=1
                continue
            gold=PST.tree_from_text(row['gold']);pred=PST.tree_from_text(row['pred'])
            failure=None;path=None
            try:
                signal.alarm(60)
                _,path=TS.greedy_search(gold,pred,classify)
                if path is None:failure='native_100_step_limit'
            except Exception as error:
                failure=type(error).__name__+': '+str(error)[:250]
            finally:signal.alarm(0)
            if failure:
                failures.append(dict(id=row['id'],length=row['length'],errors=row['e'],failure=failure))
                total['failed_sentences']+=1;total['unattributed_errors']+=row['e']
                stream.write(json.dumps(dict(id=row['id'],failure=failure,initial_errors=row['e']))+'\n')
                continue
            assert sum(step[2] for step in path[1:])==row['e'],(key,row['id'])
            assert not PE.get_errors(path[-1][0],gold),(key,row['id'],'incomplete')
            events=[]
            for _,info,attribution in path[1:]:
                category=info['structural_category'];heuristic=info['english_heuristic_category']
                cat[category]['events']+=1;cat[category]['bracket_errors']+=attribution
                english[heuristic]['events']+=1;english[heuristic]['bracket_errors']+=attribution
                total['events']+=1;total['attributed_bracket_errors']+=attribution
                event={k:info[k] for k in ('type','structural_category','english_heuristic_category','span','change','label','old_parent','new_parent','movers','mover info','over_word','subtrees') if k in info}
                event['bracket_errors']=attribution;events.append(event)
            total['classified_sentences']+=1
            stream.write(json.dumps(dict(id=row['id'],initial_errors=row['e'],events=events),ensure_ascii=False,default=str)+'\n')
            if total['sentences']%100==0:
                save(target/f'{key}.progress.json',dict(sentences=total['sentences'],elapsed=time.time()-started))
    assert total['initial_bracket_errors']==total['attributed_bracket_errors']+total['unattributed_errors']
    summary=dict(oracle=oracle,system=system,language=language,key=key,counts=dict(total),
        categories={k:dict(v) for k,v in cat.items()},english_heuristic_categories={k:dict(v) for k,v in english.items()},
        failures=failures,seconds=time.time()-started)
    save(target/f'{key}.summary.json',summary)
    return dict(key=key,**dict(total),seconds=round(time.time()-started,2))


def merge(out):
    summaries=[json.loads(p.read_text()) for p in sorted((out/'basic').glob('*.json'))]
    assert len(summaries)==64
    for lang in LANGS:
        these=[x for x in summaries if x['language']==lang]
        assert len(these)==8
        for key in ['raw_pos_sha256','words_sha256','gold_sha256']:
            assert len({x[key] for x in these})==1,(lang,key)
    paired=[];examples=[]
    for lang in LANGS:
        records={}
        for oracle in ORACLES:
            for system in ('bu','td'):
                with gzip.open(out/'sentences'/f'{oracle}.{system}.{lang}.jsonl.gz','rt',encoding='utf8') as stream:
                    records[oracle,system]=[json.loads(x) for x in stream]
        for system in ('bu','td'):
            static=records['static',system]
            for oracle in ORACLES[1:]:
                stats=collections.Counter();features=collections.defaultdict(collections.Counter)
                for s,d in zip(static,records[oracle,system],strict=True):
                    assert (s['id'],s['gold'],s['words'])==(d['id'],d['gold'],d['words'])
                    stats['sentences']+=1
                    stats['improved' if d['e']<s['e'] else 'worsened' if d['e']>s['e'] else 'tied']+=1
                    stats['static_errors']+=s['e'];stats['dynamic_errors']+=d['e']
                    stats['fixed_exact']+=int(s['e']>0 and d['e']==0)
                    stats['lost_exact']+=int(s['e']==0 and d['e']>0)
                    sm=collections.Counter(map(tuple,s['missing']));dm=collections.Counter(map(tuple,d['missing']))
                    for direction,diff in [('recovered',sm-dm),('lost',dm-sm)]:
                        stats[direction+'_gold_brackets']+=sum(diff.values())
                        for (label,l,r),number in diff.items():
                            features['label:'+label][direction]+=number
                            features['width:'+span_bin(r-l)][direction]+=number
                    stats['static_extra']+=len(s['extra']);stats['dynamic_extra']+=len(d['extra'])
                paired.append(dict(language=lang,system=system,oracle=oracle,**dict(stats),features={k:dict(v) for k,v in features.items()}))
        for i,(bu,td) in enumerate(zip(records['static','bu'],records['static','td'],strict=True)):
            if not(6<=bu['length']<=35) or not (bu['e'] and td['e']):continue
            solved=[f'{o}.{s}' for o in ORACLES[1:] for s in ['bu','td'] if records[o,s][i]['e']==0]
            if not solved:continue
            values={f'{o}.{s}':{k:records[o,s][i][k] for k in ['e','m','g','p','missing','extra','pred']} for o in ORACLES for s in ['bu','td']}
            examples.append(dict(language=lang,id=bu['id'],length=bu['length'],words=bu['words'],gold=bu['gold'],solved_by=solved,systems=values))
    examples.sort(key=lambda x:(-len(x['solved_by']),-min(x['systems']['static.bu']['e'],x['systems']['static.td']['e']),x['length']))
    save(out/'paired-results.json',paired)
    save(out/'basic-results.json',summaries)
    save(out/'candidate-examples.json',examples)
    totals={}
    for system in ['bu','td']:
        for oracle in ORACLES[1:]:
            rows=[x for x in paired if x['system']==system and x['oracle']==oracle]
            totals[f'{oracle}.{system}']={key:sum(x.get(key,0) for x in rows) for key in ['sentences','improved','worsened','tied','static_errors','dynamic_errors','fixed_exact','lost_exact','recovered_gold_brackets','lost_gold_brackets','static_extra','dynamic_extra']}
    save(out/'paired-totals.json',totals)
    bpa=[json.loads(p.read_text()) for p in (out/'bpa').glob('*.summary.json')]
    if bpa:save(out/'bpa-results.json',bpa)
    print(json.dumps({'paired':totals,'example_candidates':len(examples),'bpa_runs_complete':len(bpa)},indent=2))


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--bpa',type=Path,default=Path(__file__).resolve().parents[2]/'support/berkeley');p.add_argument('--stage',choices=['basic','bpa','merge'],required=True)
    p.add_argument('--workers',type=int,default=8);p.add_argument('--limit',type=int,default=0)
    p.add_argument('--only',default=None);args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    if args.stage=='merge':merge(args.output);return
    jobs=[(args.root,args.output,args.bpa,o,s,l,args.limit) for o in ORACLES for s in ['bu','td'] for l in LANGS
          if not args.only or args.only==f'{o}.{s}.{l}']
    worker=basic_job if args.stage=='basic' else bpa_job
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures=[executor.submit(worker,job) for job in jobs]
        for i,future in enumerate(concurrent.futures.as_completed(futures),1):
            result=future.result();print(json.dumps(result),flush=True)
            save(args.output/(args.stage+'-status.json'),dict(completed=i,total=len(jobs),last=result))


if __name__=='__main__':main()
