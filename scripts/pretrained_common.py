"""Shared, corpus-independent pretrained Stanza experiment protocol."""
from contextlib import ExitStack, contextmanager
import hashlib
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import random
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
sys.path[:0] = [str(ROOT / 'vendor/stanza'), str(ROOT / 'support/spmrl')]
sys.setrecursionlimit(max(sys.getrecursionlimit(), 10000))
CONFIG = json.loads((ROOT / 'configs/experiment.json').read_text())
LANGUAGES = tuple(CONFIG['spmrl']['languages'])
SPLITS = ('train', 'dev', 'test')


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    os.replace(temporary, path)


def source_signature():
    files = [ROOT / 'configs/experiment.json', ROOT / 'run.py',
             *sorted((ROOT / 'scripts').glob('*pretrained*.py')),
             ROOT / 'scripts/parser_numerics.py',
             *sorted((ROOT / 'vendor/stanza/stanza').rglob('*.py')),
             *sorted((ROOT / 'support/spmrl').rglob('*.py')),
             *sorted((ROOT / 'oracles').glob('*.py')),
             *sorted((ROOT / 'oracles').glob('*.cpp'))]
    return {str(p.relative_to(ROOT)): digest(p) for p in files}


def runtime_versions():
    return {name: importlib.metadata.version(name) for name in
            ('torch', 'transformers', 'peft', 'accelerate', 'numpy')}


def validate_pos_cache(pos, data, assets, language, allow_smoke=False):
    """Reuse a frozen upstream model across parser/oracle source versions."""
    ready = read(Path(pos) / 'ready.json')
    settings = ready['settings']
    if (ready['status'] != 'complete' or (settings['smoke'] and not allow_smoke)
            or settings['protocol'] != 'shared-pretrained-xpos-v1'
            or settings['language'] != language or settings['seed'] != 1111
            or settings['training'] != CONFIG['pos_training'] or settings['assets'] != assets):
        raise ValueError('Incompatible frozen shared POS model')
    for name, checksum in ready['artifacts'].items():
        if digest(Path(pos) / name) != checksum:
            raise ValueError('Frozen POS cache changed')
    for split in SPLITS:
        if settings['data'][split] != digest(Path(data) / (split + '.mrg')):
            raise ValueError('POS model trained on a different corpus split')
    return ready


def seed_everything(device):
    import torch
    from stanza.models.common import utils
    utils.set_random_seed(1111)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def rng_state():
    import numpy as np
    import torch
    state = np.random.get_state()
    return dict(python=random.getstate(), numpy=[state[0], state[1].tolist(), *state[2:]],
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all())


def restore_rng(value):
    import numpy as np
    import torch
    random.setstate(value['python'])
    state = value['numpy']
    np.random.set_state((state[0], np.asarray(state[1], dtype=np.uint32), *state[2:]))
    torch.set_rng_state(value['torch'].cpu())
    if value['cuda']:
        torch.cuda.set_rng_state_all([x.cpu() for x in value['cuda']])


def save_torch(path, value):
    import torch
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, temporary)
    os.replace(temporary, path)


def load_corpus(data):
    from stanza.models.constituency import tree_reader
    return {split: tree_reader.read_tree_file(str(Path(data) / f'{split}.mrg'))
            for split in SPLITS}


def sentences(trees):
    return [[(pt.children[0].label, pt.label) for pt in tree.yield_preterminals()]
            for tree in trees]


def pos_document(rows, labeled=False):
    from stanza.models.common.doc import Document
    return Document([[dict(id=i, text=word, **({'xpos': tag} if labeled else {}))
                      for i, (word, tag) in enumerate(row, 1)] for row in rows])


def predict_pos(trainer, rows, pretrain, strict=True):
    import torch
    from stanza.models.pos.data import Dataset
    from stanza.models.common import utils
    dataset = Dataset(pos_document(rows), trainer.args, pretrain, vocab=trainer.vocab,
                      evaluation=True, sort_during_eval=True)
    predictions, indices = [], []
    with torch.no_grad():
        for batch in dataset.to_length_limited_loader(64, 5000):
            if any(batch[i] is not None for i in (4, 5, 6)):
                raise ValueError('Gold labels leaked into POS inference')
            predictions.extend(trainer.predict(batch))
            indices.extend(batch[-1])
    predictions = utils.unsort(predictions, indices)
    if len(predictions) != len(rows):
        raise ValueError('POS sentence count changed')
    tags = []
    for row, predicted in zip(rows, predictions, strict=True):
        if len(row) != len(predicted):
            raise ValueError('POS token count changed')
        current = [x[1] for x in predicted]
        if strict and any(not x or x in ('_', '<PAD>', '<UNK>', '<EMPTY>', '<ROOT>') for x in current):
            raise ValueError('POS model produced an invalid XPOS')
        tags.append(current)
    return tags


def pos_accuracy(rows, tags):
    total = sum(map(len, rows))
    matched = sum(gold == predicted for row, tagged in zip(rows, tags, strict=True)
                  for (_, gold), predicted in zip(row, tagged, strict=True))
    return dict(tokens=total, matched=matched, accuracy=100 * matched / total)


class ConstantSchedule:
    """Keep the discontinuous study's constant parser/adapter learning rates."""
    def step(self, *args):
        pass

    def state_dict(self):
        return {}

    def load_state_dict(self, state):
        if state:
            raise ValueError('Unexpected constant scheduler state')


@contextmanager
def parser_runtime(validation=None, batch_step=None):
    """Apply the shared encoder, loss, optimizer, clipping and RNG protocol."""
    import torch
    from stanza.models.constituency import parser_training, trainer, utils
    from stanza.models.constituency.lstm_model import LSTMModel
    initialize = LSTMModel.__init__
    batch = parser_training.train_model_one_batch
    original_save, original_load = trainer.Trainer.save, trainer.Trainer.load
    checks = dict(nonzero_adapter_gradient=False, adapter_updated=False,
                  frozen_base_has_gradient=False)

    def initialize_encoder(self, *args, **kwargs):
        initialize(self, *args, **kwargs)
        if self.bert_model is None or not self.args['use_peft']:
            raise ValueError('Pretrained parsing requires transformer PEFT')
        for parameter in self.bert_model.parameters():
            if not parameter.requires_grad:
                parameter.data = parameter.data.to(dtype=torch.bfloat16)
            elif parameter.dtype != torch.float32:
                parameter.data = parameter.data.float()
        self.bert_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={'use_reentrant': False})
        self.bert_model.enable_input_require_grads()

    def optimizer(args, model, build_simple_adadelta=False):
        if build_simple_adadelta:
            raise ValueError('The shared protocol has no multistage warmup')
        groups = {'base': [], 'bert': []}
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                groups['bert' if name.startswith('bert_model.') else 'base'].append(parameter)
        if not all(groups.values()):
            raise ValueError('Parser and transformer adapters must both train')
        opt = torch.optim.AdamW([
            dict(params=groups['base'], lr=.001, param_group_name='base'),
            dict(params=groups['bert'], lr=.00002, param_group_name='bert')], weight_decay=0.)
        original_step = opt.step
        def step(*args, **kwargs):
            probe = next((p for p in groups['bert'] if p.grad is not None and bool(p.grad.abs().sum())), None)
            before = probe.detach().clone() if probe is not None and not checks['adapter_updated'] else None
            result = original_step(*args, **kwargs)
            if before is not None:
                checks['adapter_updated'] = not torch.equal(probe, before)
            if validation and checks['adapter_updated']:
                write(validation, checks)
            return result
        opt.step = step
        return opt

    def train_batch(epoch, batch_idx, model, rows, tensors, process_outputs,
                    model_loss_function, oracle, args):
        mean_loss = lambda logits, targets: torch.nn.functional.cross_entropy(logits, targets, reduction='mean')
        from parser_numerics import (NumericalFailure, clip_grad_norm_checked,
                                     run_with_decoder_recovery)
        def compute():
            stats = (batch_step or batch)(epoch, batch_idx, model, rows, tensors, process_outputs, mean_loss, oracle, args)
            if stats.nans or not torch.isfinite(torch.tensor(stats.epoch_loss)):
                raise NumericalFailure('Non-finite parser loss')
            clip_grad_norm_checked(model.parameters(), 5.)
            return stats
        record = validation.with_name('numerical-recovery.jsonl') if validation else None
        stats = run_with_decoder_recovery(model, compute, rng_state, restore_rng,
                                         record=record, epoch=epoch, batch=batch_idx)
        for name, parameter in model.named_parameters():
            if name.startswith('bert_model.'):
                if parameter.requires_grad and parameter.grad is not None and bool(parameter.grad.abs().sum()):
                    checks['nonzero_adapter_gradient'] = True
                if not parameter.requires_grad and parameter.grad is not None:
                    checks['frozen_base_has_gradient'] = True
                    raise ValueError('Frozen transformer base received a gradient')
        return stats

    def save(self, filename, save_optimizer=True):
        path = Path(filename)
        temporary = path.with_suffix(path.suffix + '.tmp')
        original_save(self, str(temporary), save_optimizer)
        checkpoint = torch.load(temporary, map_location='cpu', weights_only=True)
        checkpoint['protocol_rng'] = rng_state()
        torch.save(checkpoint, temporary)
        os.replace(temporary, path)

    def load(filename, args=None, load_optimizer=False, foundation_cache=None, peft_name=None):
        result = original_load(filename, args, load_optimizer, foundation_cache, peft_name)
        if load_optimizer:
            checkpoint = torch.load(filename, map_location='cpu', weights_only=True)
            restore_rng(checkpoint['protocol_rng'])
        return result

    with ExitStack() as stack:
        stack.enter_context(patch.object(LSTMModel, '__init__', initialize_encoder))
        for module in (utils, trainer, parser_training):
            stack.enter_context(patch.object(module, 'build_optimizer', optimizer))
            stack.enter_context(patch.object(module, 'build_scheduler', lambda *a, **kw: ConstantSchedule()))
        stack.enter_context(patch.object(parser_training, 'train_model_one_batch', train_batch))
        stack.enter_context(patch.object(trainer.Trainer, 'save', save))
        stack.enter_context(patch.object(trainer.Trainer, 'load', staticmethod(load)))
        yield checks
