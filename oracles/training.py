"""Shared off-gold training policy; only the oracle callback changes."""
from collections import Counter
import json
import math
import random
import time

from .reachability import ReachabilityOracle
from .structure import CompletionGuard


def make_batch_step(policy, records=None, oracle_name='R1', rollout_settings=None):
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
                    stream.write(json.dumps(dict(epoch=epoch, batch=batch_idx, oracle=oracle_name,
                        examples=len(rows), completed=len(rows), chart_queries=0, oracle_queries=0, explored=0,
                        loss=stats.epoch_loss, teacher_forcing=True)) + '\n')
            return stats
        states = model.initial_state_from_preterminals(
            [x.preterminals for x in rows], [x.tree for x in rows], [x.gold_sequence for x in rows])
        before_setup = time.perf_counter()
        if oracle_name == 'R1':
            oracle_class = ReachabilityOracle
        elif oracle_name == 'R2':
            from .rollout import RolloutOracle
            oracle_class = RolloutOracle
        elif oracle_name == 'R3':
            from .repair import RepairOracle
            oracle_class = RepairOracle
        else:
            raise ValueError('Unsupported dynamic oracle')
        contexts = [oracle_class(model, row.tree) for row in rows]
        setup_seconds = time.perf_counter() - before_setup
        on_reference = [True] * len(rows)
        correct, incorrect = Counter(), Counter()
        outputs_all, answers = [], []
        report = dict(epoch=epoch, batch=batch_idx, examples=len(rows), actions=0,
                      chart_queries=0, oracle_queries=0, query_seconds=0., explored=0, off_reference=0,
                      dead_end_rejections=0, completed=0, oracle=oracle_name,
                      oracle_setup_seconds=setup_seconds)
        if oracle_name == 'R3':
            report.update(repair_seconds=0., repair_observed_actions=0,
                          repair_deviations=0, repair_local_successes=0,
                          repair_fallback_completions=0, repair_rejected_candidates=0)
        guard = CompletionGuard(contexts[0].actions, max(x.sentence_length for x in states))
        transition_indices = {action: i for i, action in enumerate(model.transitions)}
        def completable(state, action):
            return guard.allows(state, transition_indices[action])

        while states:
            logits, predictions, _ = model.predict(states, is_legal=False)
            targets, executed = [], []
            rollout_answers = {}
            if oracle_name == 'R2':
                off = [i for i, reference in enumerate(on_reference) if not reference]
                if off:
                    before = time.perf_counter()
                    answers_r2, search_stats = oracle_class.query_many(
                        [contexts[i] for i in off], [states[i] for i in off], logits.detach()[off], rollout_settings)
                    report['query_seconds'] += time.perf_counter() - before
                    rollout_answers = dict(zip(off, answers_r2, strict=True))
                    for key, value in search_stats.items():
                        report['rollout_' + key] = report.get('rollout_' + key, 0) + value

            for index, (state, context, reference, predicted) in enumerate(zip(states, contexts, on_reference, predictions)):
                if reference:
                    target = state.gold_sequence[state.num_transitions]
                else:
                    if oracle_name == 'R2':
                        answer = rollout_answers[index]
                        loss, target = answer['loss'], model.transitions[answer['action']]
                    else:
                        before = time.perf_counter()
                        loss, target = context.query(state)
                        report['query_seconds'] += time.perf_counter() - before
                    report['oracle_queries'] += 1
                    report['chart_queries'] += int(oracle_name == 'R1')
                    report['off_reference'] += 1
                    if target is None or not math.isfinite(loss):
                        raise RuntimeError(oracle_name + ' has no complete continuation; no example may be dropped')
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
            if oracle_name == 'R3':
                before_repair = time.perf_counter()
                for context, previous, action, successor in zip(contexts, states, executed, next_states, strict=True):
                    repair = context.observe(previous, action, successor)
                    report['repair_observed_actions'] += 1
                    if repair is not None:
                        report['repair_deviations'] += 1
                        report['repair_local_successes'] += int(not repair.fallback)
                        report['repair_fallback_completions'] += int(repair.fallback)
                        report['repair_rejected_candidates'] += len(repair.rejected)
                        key = 'repair_rule_' + repair.rule
                        report[key] = report.get(key, 0) + 1
                report['repair_seconds'] += time.perf_counter() - before_repair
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
