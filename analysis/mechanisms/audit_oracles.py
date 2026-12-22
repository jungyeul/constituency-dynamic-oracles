"""Frozen-model mechanism audit. No optimizer, backward pass, or training."""
from __future__ import annotations
import argparse
from collections import Counter
import gc
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import platform
import random
import sys
import time

SOURCE=Path(__file__).resolve().parents[2]
DEVICE='cuda:0'
RESOURCES=None

LANGUAGES=('basque','french','german','hebrew','hungarian','korean','polish','swedish')


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()


def write(path,a):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(a,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def setup(root):
    sys.path[:0]=[str(SOURCE),str(SOURCE/'scripts'),str(SOURCE/'vendor/stanza')]
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    random.seed(1111);torch.manual_seed(1111)
    logging.disable(logging.CRITICAL)


def simple_model(path):
    import torch
    from stanza.models.constituency.base_model import SimpleModel
    from stanza.models.constituency.parse_transitions import Transition,TransitionScheme
    saved=torch.load(path,map_location='cpu',weights_only=True,mmap=True)['params']
    m=SimpleModel(TransitionScheme[saved['config']['transition_scheme']],saved['unary_limit'],
                  reverse_sentence=False,root_labels=saved['root_labels'])
    m.transitions=[Transition.from_repr(a) for a in saved['transitions']]
    m.args,m.tags=saved['config'],saved['tags']
    return m


def input_trees(root,language):
    from stanza.models.constituency.tree_reader import read_trees
    paths=[root/'data/spmrl'/language/'dev.mrg',root/'outputs/pretrained/shared_pos'/language/'1111/dev.predicted.mrg']
    a,b=[read_trees(p.read_text()) for p in paths]
    assert len(a)==len(b)
    assert all(x.leaf_labels()==y.leaf_labels() for x,y in zip(a,b))
    return a,b,paths


def structural_prefixes(model,gold,inp):
    from stanza.models.constituency.transition_sequence import build_sequence
    from oracles.repair import RepairOracle
    seq=tuple(build_sequence(gold,model.transition_scheme))
    ids={a:i for i,a in enumerate(model.transitions)}
    if any(a not in ids for a in seq):raise ValueError('gold action absent from inventory')
    initial=model.initial_state_from_preterminals([list(inp.yield_preterminals())],[gold],[seq])[0]
    rep=RepairOracle(model,gold);rep.query(initial)
    states=[initial]
    for action in seq:
        if not action.is_legal(states[-1],model):raise ValueError('gold sequence violates structural guard')
        states.append(model.bulk_apply([states[-1]],[action],fail=True)[0])
    assert states[-1].finished(model)
    used=set();selected=[]
    for fraction in (1/3,2/3):
        target=fraction*(len(seq)-1)
        for p in sorted(range(len(seq)),key=lambda p:(abs(p-target),p)):
            if p in used:continue
            choices=[]
            for i,a in enumerate(model.transitions):
                if a==seq[p] or not a.is_legal(states[p],model) or not rep.guard.allows(states[p],i):continue
                child=model.bulk_apply([states[p]],[a],fail=True)[0]
                if not child.finished(model):choices.append(i)
            if choices:
                used.add(p);selected.append(dict(prefix_actions=p,alternative_ids=choices));break
        else:raise ValueError('fewer than two nonterminal viable-deviation positions')
    return selected


def plan(root,out):
    specification=dict(schema=1,seed=1111,additional_training=False,
        models='existing development-selected static checkpoint, frozen; same neural model for R2 and shared states',
        sample='50 development sentences per language/parser; 17/17/16 from length-ranked thirds',
        states='one highest-scoring legal completable nonreference action at each of two gold-prefix positions nearest one-third and two-thirds',
        states_per_language_parser=100,expected_states=1600,
        eligibility='gold action sequence must be fully inventory-representable and legal; two distinct viable nonterminal deviation positions',
        r3_history='replay every gold-prefix action through observe, then observe the actual injected deviation',
        action_regret='R1(successor of recommended action) minus R1(current configuration)',
        continuation_gap='completed witness loss minus R1(successor of recommended action)',
        timing='six sentences per language/parser (two per length third), both positions; one warm-up and five repetitions; batch one; one CPU thread',
        timing_scope='frozen forward-only prefixes; common encoding/scoring/execution plus full oracle setup/query and R3 prefix-maintenance/repair; no backward or optimizer',
        confidence_intervals='10000 sentence-cluster bootstrap draws; paired states kept together; pooled summaries stratified by language',
        device=DEVICE,
        rollout=dict(root_candidates=4,rollouts_per_root=1,neural_horizon=64,max_live_states=64,beam_width=1),
        exhaustive='up to eight smallest audited states per parser; original inventory; cap 200000 states; capped searches are not exact',
        files={},checkpoint_stats={},selections={})
    import torch
    for oracle in ('static','R1','R2','R3'):
        for system in ('bu','td'):
            for language in LANGUAGES:
                folder=root/'outputs/pretrained'/oracle/system/language/'seed_1111'
                a=json.loads((folder/'run.json').read_text());assert a['status']=='complete' and a['training']['epochs']==10
                specification['files'][str(folder/'run.json')]=sha(folder/'run.json')
                for f in (folder/'models').glob('*.pt'):
                    s=f.stat();specification['checkpoint_stats'][str(f)]=[s.st_size,s.st_mtime_ns,s.st_ino]
    for li,language in enumerate(LANGUAGES):
        gold,inputs,paths=input_trees(root,language)
        for p in paths:specification['files'][str(p)]=sha(p)
        ordered=sorted(range(len(gold)),key=lambda i:(len(gold[i].leaf_labels()),i))
        thirds=[ordered[(j*len(ordered))//3:((j+1)*len(ordered))//3] for j in range(3)]
        for system in ('bu','td'):
            model=simple_model(root/'outputs/pretrained/static'/system/language/'seed_1111/models/best.pt')
            rng=random.Random(1111+li*10)
            chosen=[];rejected=[]
            for stratum,(bucket,quota) in enumerate(zip(thirds,(17,17,16))):
                candidates=list(bucket);rng.shuffle(candidates);successes=0
                for sid in candidates:
                    try:positions=structural_prefixes(model,gold[sid],inputs[sid])
                    except (ValueError,RuntimeError) as e:
                        rejected.append(dict(sentence=sid+1,stratum=stratum,reason=str(e)));continue
                    chosen.append(dict(sentence=sid+1,tokens=len(gold[sid].leaf_labels()),stratum=stratum,
                                       positions=positions,timing=successes<2))
                    successes+=1
                    if successes==quota:break
                if successes!=quota:raise ValueError('Insufficient eligible development sentences')
            specification['selections'][language+'/'+system]=dict(sentences=chosen,rejected=rejected)
            print('PLAN',language,system,'sentences',len(chosen),'rejected',len(rejected),flush=True)
    for directory in ('oracles','scripts'):
        for p in (SOURCE/directory).glob('*.py'):
            if directory=='oracles' or p.name=='pretrained_common.py':specification['files'][str(p)]=sha(p)
    spec=out/'analysis-plan.json'
    if spec.exists() and json.loads(spec.read_text())!=specification:raise ValueError('Frozen audit plan differs')
    write(spec,specification)


def load_model(root,language,system):
    import torch
    from stanza.models.constituency.trainer import Trainer
    from scripts.pretrained_common import parser_runtime
    p=root/'outputs/pretrained/static'/system/language/'seed_1111/models/best.pt'
    saved=torch.load(p,map_location='cpu',weights_only=True,mmap=True)
    params=dict(saved['params']);config=dict(params['config'])
    assets=json.loads(((RESOURCES or root/'outputs/pretrained/resources')/(language+'.json')).read_text())
    config.update(wordvec_pretrain_file=assets['pretrain']['path'],bert_model=assets['parser_transformer']['path'])
    for k,a in (('charlm_forward_file','forward_charlm'),('charlm_backward_file','backward_charlm')):
        if a in assets:config[k]=assets[a]['path']
    params['config']=config
    with parser_runtime():model=Trainer.model_from_params(params,saved.get('bert_lora'),args={'device':DEVICE})
    model.eval().requires_grad_(False)
    assert all(not p.requires_grad for p in model.parameters())
    return model


def sync():
    import torch
    if DEVICE.startswith('cuda'):
        torch.cuda.synchronize(torch.device(DEVICE))


def neural_prefix(model,gold,inp,prefix,alternative_ids=None,executed_index=None,full_scores=False):
    from stanza.models.constituency.transition_sequence import build_sequence
    seq=tuple(build_sequence(gold,model.transition_scheme))
    initial=model.initial_state_from_preterminals([list(inp.yield_preterminals())],[gold],[seq])[0]
    states=[initial]
    for i in range(prefix):
        if full_scores:model.forward([states[-1]])
        states.append(model.bulk_apply([states[-1]],[seq[i]],fail=True)[0])
    logits=model.forward([states[-1]])
    if not bool(logits.isfinite().all()):raise RuntimeError('Non-finite diagnostic logits')
    if executed_index is None:
        allowed=set(alternative_ids)
        executed_index=next(i for i in logits[0].argsort(descending=True,stable=True).tolist() if i in allowed)
    after=model.bulk_apply([states[-1]],[model.transitions[executed_index]],fail=True)[0]
    roots=model.forward([after]);sync()
    return dict(seq=seq,states=states,after=after,roots=roots,executed=executed_index)


def context_and_query(model,gold,path,oracle,settings):
    from oracles.reachability import ReachabilityOracle
    from oracles.repair import RepairOracle
    from oracles.rollout import RolloutOracle
    start=time.perf_counter()
    klass={'R1':ReachabilityOracle,'R2':RolloutOracle,'R3':RepairOracle}[oracle]
    context=klass(model,gold)
    construction=time.perf_counter()-start
    maintenance=0.;repair=None
    if oracle=='R3':
        t=time.perf_counter()
        for i in range(len(path['states'])-1):
            context.observe(path['states'][i],path['seq'][i],path['states'][i+1])
        repair=context.observe(path['states'][-1],model.transitions[path['executed']],path['after'])
        maintenance=time.perf_counter()-t
    t=time.perf_counter();stats={}
    if oracle=='R2':
        answer,stats=RolloutOracle.query_many([context],[path['after']],path['roots'],settings)
        loss,target=answer[0]['loss'],model.transitions[answer[0]['action']]
        metadata=dict(search=stats,costs={str(k):v for k,v in answer[0]['costs'].items() if math.isfinite(v)})
        sync()
    else:
        loss,target=context.query(path['after'])
        metadata={}
        if oracle=='R3':
            assert repair is not None
            metadata=dict(rule=repair.rule,fallback=repair.fallback,rejected_candidates=len(repair.rejected),suffix_actions=len(context.plan))
    query=time.perf_counter()-t
    return context,float(loss),target,dict(setup_seconds=construction,maintenance_seconds=maintenance,
        query_seconds=query,oracle_seconds=construction+maintenance+query),metadata


def audit_one(root,out,spec,language,system,smoke=False):
    import torch
    from oracles.reachability import ReachabilityOracle
    model=load_model(root,language,system)
    gold,inputs,_=input_trees(root,language)
    selected=spec['selections'][language+'/'+system]['sentences']
    if smoke:selected=selected[:1]
    settings=spec['rollout']
    rows=[];timing=[];prefix_records=[]
    for number,s in enumerate(selected):
        sid=s['sentence']-1;tree=gold[sid];inp=inputs[sid]
        for position,p in enumerate(s['positions']):
            path=neural_prefix(model,tree,inp,p['prefix_actions'],p['alternative_ids'])
            rid=f'{language}/{system}/{s["sentence"]}/{position}'
            reference=ReachabilityOracle(model,tree)
            optimal,_=reference.query(path['after'])
            assert math.isfinite(optimal)
            for oracle in ('R1','R2','R3'):
                context,loss,target,times,metadata=context_and_query(model,tree,path,oracle,settings)
                assert target is not None and target.is_legal(path['after'],model)
                successor=model.bulk_apply([path['after']],[target],fail=True)[0]
                after_loss,_=reference.query(successor)
                regret=after_loss-optimal;gap=loss-after_loss
                assert regret>=0 and gap>=0 and math.isfinite(after_loss)
                if oracle=='R1':assert regret==0 and gap==0
                if oracle=='R2':
                    searched=[]
                    for i in map(int,metadata['costs']):
                        child=model.bulk_apply([path['after']],[model.transitions[i]],fail=True)[0]
                        value,_=reference.query(child);searched.append(value)
                    metadata['all_optimal_roots_pruned']=min(searched)>optimal
                rows.append(dict(state_id=rid,language=language,parser=system.upper(),sentence=s['sentence'],
                    tokens=s['tokens'],stratum=s['stratum'],position=position,prefix_actions=p['prefix_actions'],
                    injected_action=repr(model.transitions[path['executed']]),oracle=oracle,
                    recommended_action=repr(target),minimum_loss=optimal,recommended_successor_loss=after_loss,
                    action_regret=regret,positive_regret=regret>0,completed_loss=loss,continuation_gap=gap,
                    **metadata,**times))
            prefix_records.append(dict(state_id=rid,sentence=s['sentence'],position=position,
                                       prefix_actions=p['prefix_actions'],executed=path['executed'],timing=s['timing']))
            del path,context,reference,successor
        write(out/'runs'/(language+'-'+system+'.json'),dict(status='auditing',rows=rows,timing=timing))
        print('AUDIT',language,system,number+1,'/',len(selected),flush=True)
    if not smoke:
        # A first complete timing replay warms the encoder and all three
        # oracle paths. It is explicitly excluded from the five measured runs.
        for repeat in range(-1,5):
            for info in (x for x in prefix_records if x['timing']):
                sid=info['sentence']-1
                sync();t=time.perf_counter()
                path=neural_prefix(model,gold[sid],inputs[sid],info['prefix_actions'],
                                   executed_index=info['executed'],full_scores=True)
                common=time.perf_counter()-t
                order=['R1','R2','R3'];random.Random(1111+repeat+sid).shuffle(order)
                for oracle in order:
                    context,loss,target,times,metadata=context_and_query(model,gold[sid],path,oracle,settings)
                    if repeat>=0:
                        decisions=info['prefix_actions']+2
                        timing.append(dict(state_id=info['state_id'],language=language,parser=system.upper(),
                            oracle=oracle,repeat=repeat,tokens=len(gold[sid].leaf_labels()),decisions=decisions,
                            common_seconds=common,total_forward_seconds=common+times['oracle_seconds'],**times))
                    del context
                del path
            write(out/'runs'/(language+'-'+system+'.json'),dict(status='timing',rows=rows,timing=timing))
            print('TIMING',language,system,'warmup' if repeat<0 else repeat+1,flush=True)
    assert all(p.grad is None for p in model.parameters())
    write(out/'runs'/(language+'-'+system+'.json'),dict(status='complete',rows=rows,timing=timing,
          no_gradients=True,additional_training=False,device=DEVICE,smoke=smoke))
    del model;gc.collect();torch.cuda.empty_cache()


def verify(spec):
    for name,value in spec['files'].items():
        if sha(name)!=value:raise ValueError('Original input/source changed: '+name)
    for name,value in spec['checkpoint_stats'].items():
        s=Path(name).stat()
        if [s.st_size,s.st_mtime_ns,s.st_ino]!=value:raise ValueError('Original checkpoint changed: '+name)


def main():
    global DEVICE,RESOURCES
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cuda:0');p.add_argument('--resources',type=Path)
    p.add_argument('--phase',choices=('plan','run','smoke'),required=True)
    p.add_argument('--language',choices=LANGUAGES);p.add_argument('--system',choices=('bu','td'))
    a=p.parse_args();a.root=a.root.resolve();a.output=a.output.resolve();a.output.mkdir(parents=True,exist_ok=True)
    DEVICE=a.device;RESOURCES=a.resources.resolve() if a.resources else None
    setup(a.root)
    if a.phase=='plan':plan(a.root,a.output);return
    import torch
    spec=json.loads((a.output/'analysis-plan.json').read_text());verify(spec)
    with torch.inference_mode():
        for language in ((a.language,) if a.language else LANGUAGES):
            for system in ((a.system,) if a.system else ('bu','td')):
                path=a.output/'runs'/(language+'-'+system+'.json')
                if a.phase=='run' and path.exists():
                    old=json.loads(path.read_text())
                    if old['status']=='complete' and not old.get('smoke'):continue
                audit_one(a.root,a.output,spec,language,system,smoke=a.phase=='smoke')
    verify(spec)
    if a.phase=='run':
        complete=list((a.output/'runs').glob('*.json'))
        if len(complete)==16 and all(json.loads(f.read_text())['status']=='complete' for f in complete):
            write(a.output/'AUDIT_COMPLETE.json',dict(status='complete',configurations=1600,languages=8,parsers=2,
                 original_inputs_unchanged=True,checkpoint_stats_unchanged=len(spec['checkpoint_stats']),
                 additional_training=False,device=DEVICE,torch=torch.__version__,python=sys.version,platform=platform.platform(),
                 script_sha256=sha(__file__),plan_sha256=sha(a.output/'analysis-plan.json')))


if __name__=='__main__':main()
