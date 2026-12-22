"""Custom phrase-only TD with externally predicted POS and shared BU settings."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),str(ROOT/'vendor/stanza'),str(ROOT/'support/spmrl')]
from stanza.models.constituency.base_model import SimpleModel
from stanza.models.constituency.parse_transitions import TransitionScheme,Transition
from stanza.models.constituency.canonical_top_down import CanonicalNT,CanonicalShift,CanonicalReduce,CanonicalFinish,max_open_nodes
from stanza.models.constituency.transition_sequence import build_sequence
from stanza.models.constituency.tree_reader import read_trees
from stanza.models.constituency_parser import parse_args
from scripts.train_pretrained_parser import commands


class PairedTDTests(unittest.TestCase):
    def replay(self,text,words=None):
        tree=read_trees(text)[0];model=SimpleModel(TransitionScheme.CANONICAL_PAIRED_TOP_DOWN,10,False,('TOP',))
        model.args={'phrase_labels':list(tree.get_unique_constituent_labels([tree]))}
        model.tags=list(tree.get_unique_tags([tree]))
        if words is None:words=[(p.children[0].label,p.label) for p in tree.yield_preterminals()]
        state=model.initial_state_from_words([words])[0];sequence=build_sequence(tree,model.transition_scheme)
        for action in sequence:
            self.assertTrue(action.is_legal(state,model),(repr(action),state.to_string(model)))
            state=model.bulk_apply([state],[action])[0]
        self.assertTrue(state.finished(model))
        return tree,state.get_tree(model),sequence,model

    def test_reconstructs_unary_and_nonbinary_phrases(self):
        for text in ['(TOP (NN word))','(TOP (S (A (A (NN one))) (VB two) (NP (JJ three) (NN four))))','(TOP (NN one) (VB two))']:
            tree,parsed,sequence,model=self.replay(text)
            self.assertEqual(tree,parsed)
            self.assertFalse(model.predicts_pos)
            self.assertEqual(sum(isinstance(a,CanonicalShift) for a in sequence),len(tree.leaf_labels()))

    def test_shift_preserves_supplied_pos_including_unseen_tags(self):
        tree,parsed,sequence,_=self.replay('(TOP (S (NN one) (VB two)))',[('one','UNSEEN_A'),('two','UNSEEN_B')])
        self.assertEqual([p.label for p in parsed.yield_preterminals()],['UNSEEN_A','UNSEEN_B'])
        self.assertEqual([a.label[0] for a in sequence if isinstance(a,CanonicalNT)],['TOP','S'])
        self.assertEqual(tree.replace_tags(['UNSEEN_A','UNSEEN_B']),parsed)

    def test_finish_is_explicit_and_shift_requires_a_phrase_marker(self):
        model=SimpleModel(TransitionScheme.CANONICAL_PAIRED_TOP_DOWN,2,False,('TOP',))
        state=model.initial_state_from_words([[('word','NN')]])[0]
        self.assertFalse(CanonicalShift().is_legal(state,model))
        for action in [CanonicalNT('TOP'),CanonicalShift(),CanonicalReduce()]:state=model.bulk_apply([state],[action])[0]
        self.assertFalse(state.finished(model));self.assertTrue(CanonicalFinish().is_legal(state,model))
        state=model.bulk_apply([state],[CanonicalFinish()])[0];self.assertTrue(state.finished(model))

    def test_open_guard_remains_completable_with_tagged_shift(self):
        model=SimpleModel(TransitionScheme.CANONICAL_PAIRED_TOP_DOWN,2,False,('TOP',));model.args={'phrase_labels':['TOP','S']}
        state=model.initial_state_from_words([[('word','NN')]])[0]
        for i in range(max_open_nodes(1,2)):
            action=CanonicalNT('TOP' if i==0 else 'S');self.assertTrue(action.is_legal(state,model));state=model.bulk_apply([state],[action])[0]
        self.assertFalse(CanonicalNT('S').is_legal(state,model));self.assertTrue(CanonicalShift().is_legal(state,model))
        state=model.bulk_apply([state],[CanonicalShift()])[0]
        while state.num_opens:state=model.bulk_apply([state],[CanonicalReduce()])[0]
        state=model.bulk_apply([state],[CanonicalFinish()])[0];self.assertTrue(state.finished(model))

    def test_action_serialization(self):
        for action in [CanonicalNT('NP'),CanonicalShift(),CanonicalReduce(),CanonicalFinish()]:
            self.assertEqual(Transition.from_repr(repr(action)),action)

    def test_shared_main_bu_arguments_and_ten_complete_passes(self):
        args=SimpleNamespace(system='td',pos=Path('/shared'),output=Path('/output'),device='cpu',smoke=False)
        assets=dict(code='eu',pretrain=dict(path='vectors.pt'),parser_transformer=dict(path='transformer'))
        train,_=commands(args,assets);config=parse_args(train)
        expected=dict(seed=1111,epochs=10,epoch_size=0,tag_embedding_dim=20,hidden_size=512,train_batch_size=16,
            eval_batch_size=16,optim='adamw',learning_rate=.001,multistage=False)
        for key,value in expected.items():self.assertEqual(config[key],value,key)
        self.assertEqual(config['transition_scheme'],TransitionScheme.CANONICAL_PAIRED_TOP_DOWN)
        self.assertIsNone(config['retag_package'])



if __name__=='__main__':unittest.main()
