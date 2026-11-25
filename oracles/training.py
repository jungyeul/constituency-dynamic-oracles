"""Shared off-gold training policy; R1 supplies the supervision callback."""
from collections import Counter
import json
import math
import random
import time

from .reachability import ReachabilityOracle


def make_batch_step(policy, records=None):
    """Keep the native trainer/optimizer, changing only targets and exploration."""
    from stanza.models.constituency.parser_training import train_model_one_batch as static_batch
    def train(epoch, batch_idx, model, rows, tensors, process_outputs,
              model_loss_function, unused_oracle, args):
        import torch
        from stanza.models.constituency.parser_training import EpochStats
        if epoch <= policy['teacher_forcing_passes']:
            # Use the identical native loop, including RNG consumption, for
            # the shared teacher-forcing warmup.
            stats = static_batch(epoch, batch_idx, model, rows, tensors, process_outputs,
                                 model_loss_function, None, args)
            if records:
                with records.open('a') as stream:
                    stream.write(json.dumps(dict(epoch=epoch, batch=batch_idx, oracle='R1',
                        examples=len(rows), completed=len(rows), chart_queries=0, explored=0,
                        loss=stats.epoch_loss, teacher_forcing=True)) + '\n')
            return stats
        states = model.initial_state_from_preterminals(
            [x.preterminals for x in rows], [x.tree for x in rows], [x.gold_sequence for x in rows])
        contexts = [ReachabilityOracle(model, row.tree) for row in rows]
        on_reference = [True] * len(rows)
        correct, incorrect = Counter(), Counter()
        outputs_all, answers = [], []
        report = dict(epoch=epoch, batch=batch_idx, examples=len(rows), actions=0,
                      chart_queries=0, query_seconds=0., explored=0, off_reference=0,
                      dead_end_rejections=0, completed=0, oracle='R1')
        # BU viability depends only on frontier count and available arities.
        actions = contexts[0].problem.actions
        nmax = max(x.sentence_length for x in states)
        nonroot = sorted({a.arity - 1 for a in actions if a.kind == 1 and not a.root and a.arity > 1})
        roots = {a.arity for a in actions if a.kind == 1 and a.root}
        reachable = [i in roots for i in range(nmax + 1)]
        for count in range(1, nmax + 1):
            reachable[count] |= any(count >= step + 1 and reachable[count - step] for step in nonroot)

        def completable(state, action):
            if contexts[0].system != 'bu':
                return True
            count = state.num_constituents() + state.sentence_length - state.word_position
            arity = getattr(action, 'arity', 0)
            return not arity or action.label[0] in model.root_labels or reachable[count - arity + 1]

        while states:
            logits, predictions, _ = model.predict(states, is_legal=False)
            targets, executed = [], []
            for index, (state, context, reference, predicted) in enumerate(zip(states, contexts, on_reference, predictions)):
                if reference:
                    target = state.gold_sequence[state.num_transitions]
                else:
                    before = time.perf_counter()
                    loss, target = context.query(state)
                    report['query_seconds'] += time.perf_counter() - before
                    report['chart_queries'] += 1
                    report['off_reference'] += 1
                    if target is None or not math.isfinite(loss):
                        raise RuntimeError('R1 has no complete continuation; no example may be dropped')
                if not target.is_legal(state, model):
                    raise RuntimeError('Illegal dynamic-oracle target')
                targets.append(target)
                if predicted == target:
                    correct[target.short_name()] += 1
                else:
                    incorrect[target.short_name(), predicted.short_name()] += 1
                action = target
                if epoch > policy['teacher_forcing_passes'] and random.random() < policy['model_action_probability']:
                    # Same legal/completable policy is used for every DO family.
                    for candidate in logits[index].detach().argsort(descending=True, stable=True).tolist():
                        transition = model.transitions[candidate]
                        if not transition.is_legal(state, model):
                            continue
                        if not completable(state, transition):
                            report['dead_end_rejections'] += 1
                            continue
                        action = transition
                        break
                    if action != target:
                        report['explored'] += 1
                executed.append(action)
                if reference and action != state.gold_sequence[state.num_transitions]:
                    on_reference[index] = False
            outputs_all.append(logits)
            answers.extend(tensors[target] for target in targets)
            report['actions'] += len(states)
            next_states = model.bulk_apply(states, executed, fail=True)
            keep = [i for i, state in enumerate(next_states) if not state.finished(model)]
            report['completed'] += len(next_states) - len(keep)
            states = [next_states[i] for i in keep]
            contexts = [contexts[i] for i in keep]
            on_reference = [on_reference[i] for i in keep]
        if report['completed'] != len(rows):
            raise RuntimeError('Dynamic training did not complete every input tree')
        loss = model_loss_function(process_outputs(torch.cat(outputs_all)), torch.cat(answers))
        if not torch.isfinite(loss):
            raise RuntimeError('Non-finite dynamic-oracle loss')
        loss.backward()
        report['loss'] = float(loss.detach())
        if records:
            with records.open('a') as stream:
                stream.write(json.dumps(report) + '\n')
        return EpochStats(report['loss'], correct, incorrect, Counter(), report['explored'], 0)
    return train
