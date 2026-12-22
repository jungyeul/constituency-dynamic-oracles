"""Independent capped completion searches on the smallest audit states."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import signal
import sys
import time

from audit_oracles import setup,simple_model,input_trees,write


class WallLimit(RuntimeError):
    pass


def expire(signum,frame):
    raise WallLimit('30-second per-probe wall limit exceeded')


def initializer(root):
    setup(Path(root))


def probe(job):
    root,r=job;root=Path(root);parser=r['parser']
    from stanza.models.constituency.transition_sequence import build_sequence
    from oracles.reachability import ReachabilityOracle
    from oracles.rollout import RolloutOracle,SearchLimitExceeded
    model=simple_model(root/'outputs/pretrained/static'/parser.lower()/r['language']/'seed_1111/models/best.pt')
    gold,inputs,_=input_trees(root,r['language']);tree=gold[r['sentence']-1];inp=inputs[r['sentence']-1]
    seq=build_sequence(tree,model.transition_scheme)
    state=model.initial_state_from_preterminals([list(inp.yield_preterminals())],[tree],[seq])[0]
    for action in seq[:r['prefix_actions']]:state=model.bulk_apply([state],[action],fail=True)[0]
    executed=next(x for x in model.transitions if repr(x)==r['injected_action'])
    state=model.bulk_apply([state],[executed],fail=True)[0]
    chart,_=ReachabilityOracle(model,tree).query(state)
    row=dict(state_id=r['state_id'],parser=parser,tokens=r['tokens'],chart_loss=chart,state_cap=200000,wall_cap_seconds=30)
    start=time.perf_counter()
    previous=signal.signal(signal.SIGALRM,expire);signal.setitimer(signal.ITIMER_REAL,30)
    try:
        result=RolloutOracle(model,tree).query_exhaustive(state,max_states=200000)
        assert result['loss']==chart
        row.update(exact=True,exhaustive_loss=result['loss'],expanded=result['states'],agreement=True)
    except (SearchLimitExceeded,WallLimit) as e:
        row.update(exact=False,reason=str(e))
    finally:
        signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,previous)
    row['seconds']=time.perf_counter()-start
    return row


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.root=a.root.resolve();a.output=a.output.resolve()
    results=[];jobs=[]
    for parser in ('BU','TD'):
        candidates=[]
        for f in (a.output/'runs').glob('*.json'):
            run=json.loads(f.read_text())
            assert run['status']=='complete' and not run['smoke']
            candidates += [r for r in run['rows'] if r['oracle']=='R1' and r['parser']==parser]
        candidates=sorted(candidates,key=lambda r:(r['tokens'],r['language'],r['sentence'],r['position']))[:8]
        for r in candidates:
            jobs.append((str(a.root),r))
    write(a.output/'exhaustive-resource-policy.json',dict(
          original_state_cap=200000,per_probe_wall_cap_seconds=30,cpu_workers=2,
          reason='independent diagnostic enumeration exceeded the modest time budget; primary audit and configuration sample unchanged',
          primary_configurations_excluded=0,additional_training=False))
    with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn'),
                             initializer=initializer,initargs=(str(a.root),)) as pool:
        for row in pool.map(probe,jobs):
            results.append(row)
            write(a.output/'exhaustive-checks.json',dict(status='running',checks=results))
            print('EXHAUSTIVE',row,flush=True)
    write(a.output/'exhaustive-checks.json',dict(status='complete',checks=results,
          interpretation='only completed searches are exact; state/time-capped configurations remain in the regret audit'))


if __name__=='__main__':main()
