"""Exceptional FP64 decoder replay; ordinary finite training is unchanged."""
from contextlib import contextmanager
import gc
import json
import time
from unittest.mock import patch


class NumericalFailure(FloatingPointError):
    pass


def numerical_error(error):
    message = str(error).lower()
    return isinstance(error, FloatingPointError) or any(text in message for text in (
        'non-finite dynamic-oracle loss', 'non-finite parser loss',
        'non-finite gradients', 'total norm of order 2.0 for gradients'))


def clip_grad_norm_checked(parameters, maximum):
    """Keep the existing FP32 clip, widening only a finite-gradient norm overflow."""
    import torch
    parameters = list(parameters)
    try:
        return torch.nn.utils.clip_grad_norm_(parameters, maximum, error_if_nonfinite=True)
    except RuntimeError as error:
        if not numerical_error(error):
            raise
    gradients = [p.grad for p in parameters if p.grad is not None]
    if any(not bool(torch.isfinite(g).all()) for g in gradients):
        raise NumericalFailure('Non-finite gradients')
    if not gradients:
        return torch.tensor(0., dtype=torch.float64)
    norms = [torch.linalg.vector_norm(g.detach(), dtype=torch.float64) for g in gradients]
    norm = torch.linalg.vector_norm(torch.stack(norms))
    if not bool(torch.isfinite(norm)):
        raise NumericalFailure('Non-finite FP64 gradient norm')
    coefficient = (maximum / (norm + 1e-6)).clamp(max=1.)
    for gradient in gradients:
        gradient.mul_(coefficient.to(device=gradient.device, dtype=gradient.dtype))
    return norm


@contextmanager
def float64_decoder(model):
    """Widen recursive decoding, retaining the encoder and optimizer parameter IDs.

    The encoder, frozen transformer and FP32 LoRA remain in their original
    precisions. Decoder gradients are clipped before restoration to FP32.
    """
    import torch
    names = ('transition_embedding', 'transition_stack', 'constituent_stack',
             'constituent_open_embedding', 'dummy_embedding', 'reduce_linear',
             'output_layers')
    modules = []
    for name in names:
        module = getattr(model, name, None)
        if module is not None:
            modules.extend(module.modules())
    modules = list({id(module): module for module in modules}.values())
    parameters = {}
    buffers = []
    for module in modules:
        for parameter in module.parameters(recurse=False):
            if parameter.is_floating_point():
                parameters.setdefault(id(parameter), (parameter, parameter.dtype))
        for name, buffer in module._buffers.items():
            if buffer is not None and buffer.is_floating_point():
                buffers.append((module, name, buffer.dtype))
    for name in ('word_zeros', 'constituent_zeros'):
        buffer = model._buffers.get(name)
        if buffer is not None and buffer.is_floating_point():
            buffers.append((model, name, buffer.dtype))
    if not parameters:
        raise TypeError('FP64 replay requires a neural parser decoder')
    word_queues = model.initial_word_queues

    def queues(tagged):
        return [[node._replace(hx=node.hx.to(dtype=torch.float64)) for node in row]
                for row in word_queues(tagged)]

    def flatten():
        for module in modules:
            if isinstance(module, torch.nn.RNNBase):
                module.flatten_parameters()

    try:
        for parameter, _ in parameters.values():
            parameter.data = parameter.data.to(dtype=torch.float64)
            if parameter.grad is not None:
                parameter.grad = parameter.grad.to(dtype=torch.float64)
        for module, name, _ in buffers:
            module._buffers[name] = module._buffers[name].to(dtype=torch.float64)
        flatten()
        with patch.object(model, 'initial_word_queues', queues):
            yield
    finally:
        for parameter, dtype in parameters.values():
            parameter.data = parameter.data.to(dtype=dtype)
            if parameter.grad is not None:
                parameter.grad = parameter.grad.to(dtype=dtype)
        for module, name, dtype in buffers:
            module._buffers[name] = module._buffers[name].to(dtype=dtype)
        flatten()


def run_with_decoder_recovery(model, compute, capture_rng, restore_rng, record=None,
                              epoch=None, batch=None):
    """Retry the same minibatch once, before any optimizer update or data advance."""
    started = time.perf_counter()
    state = capture_rng()
    reason = None
    try:
        return compute()
    except (RuntimeError, FloatingPointError, ValueError) as error:
        if not numerical_error(error):
            raise
        reason = str(error)
        # Release the failed autograd graph before allocating the replay graph.
        error.__traceback__ = None
    model.zero_grad(set_to_none=True)
    gc.collect()
    restore_rng(state)
    event = dict(epoch=epoch, batch=batch, event='numerical_replay',
                 reason=reason, decoder_dtype='float64',
                 encoder_unchanged=True, optimizer_updates_before_replay=0,
                 failed_attempt_seconds=time.perf_counter() - started)

    def log(value):
        if record is not None:
            with record.open('a') as stream:
                stream.write(json.dumps(value) + '\n')

    log(dict(event, status='started'))
    replay_started = time.perf_counter()
    try:
        with float64_decoder(model):
            answer = compute()
    except BaseException:
        model.zero_grad(set_to_none=True)
        log(dict(event, status='failed', replay_seconds=time.perf_counter() - replay_started))
        raise
    log(dict(event, status='complete', replay_seconds=time.perf_counter() - replay_started))
    return answer
