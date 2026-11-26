"""Finite fast path, exact RNG replay, decoder precision and optimizer identity."""
from collections import namedtuple
import json
import os
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'vendor/stanza')]
import torch
from parser_numerics import (NumericalFailure, clip_grad_norm_checked,
                             float64_decoder, run_with_decoder_recovery)
from stanza.models.constituency.lstm_model import (
    LSTMModel, ConstituencyComposition, Constituent)
from stanza.models.constituency.parse_tree import Tree

Word = namedtuple('Word', ['value', 'hx'])
DEVICE = 'cuda' if os.environ.get('NUMERICS_TEST_CUDA') == '1' else 'cpu'


def capture():
    return (random.getstate(), torch.get_rng_state(),
            torch.cuda.get_rng_state() if DEVICE == 'cuda' else None)


def restore(value):
    random.setstate(value[0]); torch.set_rng_state(value[1])
    if value[2] is not None:
        torch.cuda.set_rng_state(value[2])


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.Linear(4, 4)
        self.bert_model = torch.nn.Module()
        self.bert_model.base = torch.nn.Linear(4, 4).to(dtype=torch.bfloat16)
        self.bert_model.base.requires_grad_(False)
        self.bert_model.adapter = torch.nn.Linear(4, 4)
        self.reduce_linear = torch.nn.Linear(4, 4)
        self.output_layers = torch.nn.ModuleList([torch.nn.Linear(4, 2)])
        self.register_buffer('word_zeros', torch.zeros(4))
        self.register_buffer('constituent_zeros', torch.zeros(4))
        self.to(DEVICE)
        with torch.no_grad():
            self.reduce_linear.weight.copy_(torch.eye(4, device=DEVICE) * 10.)
            self.reduce_linear.bias.zero_()

    def initial_word_queues(self, tagged):
        base = self.bert_model.base(tagged.to(torch.bfloat16)).float()
        features = self.encoder(base + self.bert_model.adapter(tagged))
        return [[Word(None, features[0])]]


class ParserNumericsTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1111);random.seed(1111)

    def test_finite_fast_path_does_not_change_rng_parameters_or_gradients(self):
        model=Toy();snapshot={k:v.detach().clone() for k,v in model.state_dict().items()}
        state=capture()
        def work():
            random.random()
            x=model.initial_word_queues(torch.ones(1,4,device=DEVICE))[0][0].hx
            loss=x.square().mean();loss.backward();clip_grad_norm_checked(model.parameters(),5.)
            return float(loss.detach())
        expected=work();rng_after=capture();gradients={n:p.grad.clone() for n,p in model.named_parameters() if p.grad is not None}
        model.zero_grad(set_to_none=True);restore(state)
        actual=run_with_decoder_recovery(model,work,capture,restore)
        self.assertEqual(expected,actual)
        self.assertEqual(random.getstate(),rng_after[0])
        self.assertTrue(torch.equal(torch.get_rng_state(),rng_after[1]))
        for name,parameter in model.named_parameters():
            if name in gradients:self.assertTrue(torch.equal(parameter.grad,gradients[name]))
        for key,tensor in model.state_dict().items():self.assertTrue(torch.equal(tensor,snapshot[key]))

    def test_overflow_replays_batch_and_retains_frozen_encoder_and_optimizer_ids(self):
        model=Toy();optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.001)
        identities=[id(p) for g in optimizer.param_groups for p in g['params']]
        before={n:p.detach().clone() for n,p in model.named_parameters()}
        calls=[]
        def work():
            calls.append((random.random(),torch.rand(3,device=DEVICE).detach().cpu(),model.reduce_linear.weight.dtype))
            self.assertEqual(model.encoder.weight.dtype,torch.float32)
            self.assertEqual(model.bert_model.base.weight.dtype,torch.bfloat16)
            self.assertEqual(model.bert_model.adapter.weight.dtype,torch.float32)
            x=model.initial_word_queues(torch.ones(1,4,device=DEVICE))[0][0].hx
            h=x.abs()+1.
            for _ in range(45):h=torch.relu(model.reduce_linear(h))
            if not bool(torch.isfinite(h).all()):raise NumericalFailure('Non-finite dynamic-oracle loss')
            logits=model.output_layers[0](torch.tanh(h))
            loss=torch.nn.functional.cross_entropy(logits.unsqueeze(0),torch.tensor([0],device=DEVICE))+x.square().mean()
            loss.backward();clip_grad_norm_checked(model.parameters(),5.)
            return float(loss.detach())
        with TemporaryDirectory() as folder:
            path=Path(folder)/'events.jsonl'
            value=run_with_decoder_recovery(model,work,capture,restore,record=path,epoch=2,batch=5)
            events=[json.loads(s) for s in path.read_text().splitlines()]
        self.assertTrue(torch.isfinite(torch.tensor(value)))
        self.assertEqual(len(calls),2);self.assertEqual(calls[0][0],calls[1][0])
        self.assertTrue(torch.equal(calls[0][1],calls[1][1]))
        self.assertEqual([c[2] for c in calls],[torch.float32,torch.float64])
        self.assertEqual([e['status'] for e in events],['started','complete'])
        self.assertEqual(identities,[id(p) for g in optimizer.param_groups for p in g['params']])
        for name,parameter in model.named_parameters():
            self.assertTrue(torch.equal(parameter,before[name]))
            if parameter.grad is not None:self.assertTrue(torch.isfinite(parameter.grad).all())
        self.assertEqual(model.reduce_linear.weight.dtype,torch.float32)
        self.assertEqual(model.output_layers[0].weight.dtype,torch.float32)
        self.assertGreater(float(model.bert_model.adapter.weight.grad.abs().sum()),0.)
        optimizer.step()
        self.assertFalse(torch.equal(model.bert_model.adapter.weight,before['bert_model.adapter.weight']))
        self.assertTrue(torch.equal(model.bert_model.base.weight,before['bert_model.base.weight']))

    def test_actual_max_composition_accepts_float64(self):
        layer=torch.nn.Linear(4,4).to(device=DEVICE,dtype=torch.float64)
        model=SimpleNamespace(hidden_size=4,constituency_composition=ConstituencyComposition.MAX,
                              lstm_input_dropout=torch.nn.Dropout(0.),reduce_linear=layer,nonlinearity=torch.nn.ReLU())
        child=SimpleNamespace(value=Constituent(Tree('NN',[Tree('x')]),torch.ones(1,4,device=DEVICE,dtype=torch.float64),None))
        result=LSTMModel.build_constituents(model,['NP'],[[child]])[0]
        self.assertEqual(result.tree_hx.dtype,torch.float64)
        result.tree_hx.sum().backward();self.assertTrue(torch.isfinite(layer.weight.grad).all())

    def test_finite_gradient_norm_overflow_is_clipped_without_discarding_gradients(self):
        p=torch.nn.Parameter(torch.zeros(10,device=DEVICE));p.grad=torch.full_like(p,1e30)
        value=clip_grad_norm_checked([p],5.)
        self.assertTrue(torch.isfinite(value));self.assertTrue(torch.isfinite(p.grad).all())
        self.assertAlmostEqual(float(torch.linalg.vector_norm(p.grad)),5.,places=4)

    def test_semantic_error_does_not_trigger_precision_retry(self):
        model=Toy();calls=[]
        def work():calls.append(1);raise RuntimeError('No complete rollout')
        with self.assertRaisesRegex(RuntimeError,'No complete rollout'):
            run_with_decoder_recovery(model,work,capture,restore)
        self.assertEqual(len(calls),1);self.assertEqual(model.reduce_linear.weight.dtype,torch.float32)

    def test_failed_retry_restores_precision_and_clears_gradients(self):
        model=Toy();calls=[]
        def work():
            calls.append(1);model.reduce_linear.weight.grad=torch.ones_like(model.reduce_linear.weight)
            raise NumericalFailure('Non-finite parser loss')
        with self.assertRaises(NumericalFailure):run_with_decoder_recovery(model,work,capture,restore)
        self.assertEqual(len(calls),2);self.assertEqual(model.reduce_linear.weight.dtype,torch.float32)
        self.assertTrue(all(p.grad is None for p in model.parameters()))


if __name__=='__main__':unittest.main()
