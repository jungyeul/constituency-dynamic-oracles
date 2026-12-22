"""Read-only reconstruction and structural oracle queries for observed examples."""
from pathlib import Path
import json
import os
import sys
import gc

import argparse
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
a=p.parse_args();ROOT=a.root.resolve();OUT=a.output.resolve();OUT.mkdir(parents=True,exist_ok=True)
SOURCE=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(SOURCE),str(SOURCE/'vendor/stanza')]
os.environ['STANZA_ORACLE_BUILD']=str(OUT/'chart-cache')
import torch
torch.set_num_threads(1)
from stanza.models.constituency import tree_reader
from stanza.models.constituency.base_model import SimpleModel
from stanza.models.constituency.parse_transitions import Transition,TransitionScheme
from stanza.models.constituency.transition_sequence import build_sequence
from oracles.reachability import ReachabilityOracle
from oracles.repair import RepairOracle
from oracles.structure import tree_loss

rows=[]
for language,sid in [('french',2136),('german',409),('swedish',204),('polish',217)]:
 for system in ('bu','td'):
  directory=ROOT/'outputs/pretrained/static'/system/language/'seed_1111'
  def tree(suffix):return tree_reader.read_trees((directory/f'predictions/test.{suffix}.mrg').read_text().splitlines()[sid-1])[0]
  gold,pred,raw=tree('orig'),tree('pred'),tree('raw.pred')
  tags=[p.label for p in raw.yield_preterminals()]
  gold,pred=gold.replace_tags(tags),pred.replace_tags(tags)
  checkpoint=torch.load(directory/'models/best.pt',map_location='cpu',weights_only=True)
  params=checkpoint['params']
  scheme=TransitionScheme[params['config']['transition_scheme']]
  model=SimpleModel(scheme,params['unary_limit'],False,params['root_labels'])
  model.args=params['config'];model.tags=params['tags']
  model.transitions=[Transition.from_repr(s) for s in params['transitions']]
  del checkpoint,params;gc.collect()
  gold_actions=build_sequence(gold,scheme);static_actions=build_sequence(pred,scheme)
  assert all(a in model.transitions for a in gold_actions),(language,system,'unseen gold action')
  common=next(i for i,(a,b) in enumerate(zip(gold_actions,static_actions)) if a!=b)
  state=model.initial_state_from_words([list(zip(gold.leaf_labels(),tags))])[0]
  repair=RepairOracle(model,gold)
  for action in gold_actions[:common]:
   assert action.is_legal(state,model)
   after=model.bulk_apply([state],[action],fail=True)[0]
   repair.observe(state,action,after);state=after
  wrong=static_actions[common]
  assert wrong.is_legal(state,model)
  proposal=repair.preview(state,wrong)
  child=model.bulk_apply([state],[wrong],fail=True)[0]
  chart=ReachabilityOracle(model,gold)
  before_loss,before_target=chart.query(state)
  after_loss,after_target=chart.query(child)
  row=dict(language=language,id=sid,system=system,tokens=gold.leaf_labels(),
   gold_tree=str(gold),static_tree=str(pred),
   common_prefix_actions=common,consumed_words=state.word_position,
   preceding_actions=[repr(a) for a in gold_actions[max(0,common-4):common]],
   static_action=repr(wrong),reference_action=repr(gold_actions[common]),
   reachability_before_loss=before_loss,reachability_after_wrong_loss=after_loss,
   reachability_after_wrong_target=repr(after_target),
   repair_rule=proposal.rule,repair_fallback=proposal.fallback,repair_loss=proposal.loss,
   repair_next_actions=[repr(a) for a in proposal.continuation[:8]],repair_edits=proposal.edits,
   repair_tree=str(proposal.tree),static_raw_bracket_loss=tree_loss(pred,repair.raw_gold,model.root_labels))
  rows.append(row)
  (OUT/'mechanisms.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
  print(json.dumps({k:v for k,v in row.items() if k not in ['tokens','gold_tree','static_tree','repair_tree']},ensure_ascii=False),flush=True)
