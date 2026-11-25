"""CPU-only examples for the R3 review notebook; no training or queue actions."""
from collections import Counter
from pathlib import Path
import gc
import json
import logging
import random

from stanza.models.constituency.base_model import SimpleModel
from stanza.models.constituency.parse_transitions import TransitionScheme, Shift, Reduce
from stanza.models.constituency.canonical_top_down import CanonicalNT as NT, CanonicalShift as TDShift, CanonicalReduce as Close
from stanza.models.constituency.transition_sequence import build_sequence
from stanza.models.constituency.tree_reader import read_trees
from oracles.repair import RepairOracle, InvalidRepair

TD_TREE = '(TOP (S (NP (NN a) (NN b)) (VP (VB c))))'


def make_example(system, text, extras=(), unary=4):
    tree = read_trees(text)[0]
    scheme = TransitionScheme.BOTTOM_UP if system == 'bu' else TransitionScheme.CANONICAL_PAIRED_TOP_DOWN
    model = SimpleModel(scheme, unary_limit=unary, root_labels=('TOP',))
    model.transitions = list(dict.fromkeys([*build_sequence(tree, scheme), *extras]))
    model.args = {'phrase_labels': sorted({a.label[0] for a in model.transitions if hasattr(a, 'label')})}
    supplied = [(word, f'PRED_{i}') for i, word in enumerate(tree.leaf_labels())]
    state = model.initial_state_from_words([supplied])[0]
    return model, tree, state, RepairOracle(model, tree)


def follow_reference(model, state, oracle, steps):
    for _ in range(steps):
        _, action = oracle.query(state)
        successor = model.bulk_apply([state], [action], fail=True)[0]
        oracle.observe(state, action, successor)
        state = successor
    return state


def repair_example(system, text, prefix_steps, executed, extras=(), unary=4):
    model, gold, state, oracle = make_example(system, text, [*extras, executed], unary)
    state = follow_reference(model, state, oracle, prefix_steps)
    old_plan = oracle.plan
    prefix = tuple(state.all_transitions(model))
    result = oracle.preview(state, executed)
    assert tuple(state.all_transitions(model)) == prefix and oracle.plan == old_plan
    successor = model.bulk_apply([state], [executed], fail=True)[0]
    oracle.observe(state, executed, successor)
    current = successor
    while not current.finished(model):
        _, action = oracle.query(current)
        after = model.bulk_apply([current], [action], fail=True)[0]
        oracle.observe(current, action, after)
        current = after
    assert current.get_tree(model) == result.tree
    assert [t.label for t in result.tree.yield_preterminals()] == [f'PRED_{i}' for i in range(oracle.n)]
    print('Parser:', system.upper())
    print('Executed prefix:', ' → '.join(map(repr, prefix)) or '(empty)')
    print('Reference next:', repr(old_plan[0]))
    print('Model action under inspection:', repr(executed))
    print('Rule:', result.rule, '| structural fallback:', result.fallback)
    print('Old continuation:', ' → '.join(map(repr, old_plan)))
    print('Repaired continuation:', ' → '.join(map(repr, result.continuation)) or '(empty)')
    print('Validated final tree:', result.tree)
    print('Raw bracket loss:', result.loss, '| edits:', result.edits)
    if result.rejected:
        print('Rejected local candidates:', result.rejected)
    return result


def synthetic_coverage(seed=1111, paths=12):
    rng = random.Random(seed)
    rows = []
    for system in ('bu', 'td'):
        counts = Counter()
        extras = [Reduce('X', 1), Reduce('X', 2), Reduce('S', 3)] if system == 'bu' else [NT('X')]
        for _ in range(paths):
            model, _, state, oracle = make_example(system, TD_TREE, extras)
            for _ in range(300):
                if state.finished(model):
                    break
                _, target = oracle.query(state)
                viable = []
                for i, action in enumerate(model.transitions):
                    if not action.is_legal(state, model):
                        continue
                    counts['locally_legal_probes'] += 1
                    if not oracle.guard.allows(state, i):
                        counts['uncompletable_probes'] += 1
                        continue
                    viable.append(action)
                    if action == target:
                        counts['follow_continuation'] += 1
                        continue
                    counts['viable_deviation_probes'] += 1
                    result = oracle.preview(state, action)
                    counts['fallback' if result.fallback else 'local_repair'] += 1
                    counts['rule:' + result.rule] += 1
                action = rng.choice(viable) if rng.random() < .4 else target
                after = model.bulk_apply([state], [action], fail=True)[0]
                oracle.observe(state, action, after)
                state = after
            assert state.finished(model)
        denominator = counts['viable_deviation_probes']
        assert counts['local_repair'] + counts['fallback'] == denominator
        complete_counts = dict(counts)
        complete_counts.setdefault('local_repair', 0)
        complete_counts.setdefault('fallback', 0)
        rows.append(dict(parser=system.upper(), **complete_counts,
                         local_coverage=counts['local_repair'] / denominator,
                         completion_coverage=(counts['local_repair'] + counts['fallback']) / denominator))
    return rows


def saved_model_examples(run_root, language='basque', max_sentences=12, max_tokens=25):
    """Read-only next-operator traces from existing static BU and TD models.

    Uses cached predicted POS and development examples. It returns only short
    operator diagnostics: no sentence text, checkpoint paths, or full treebank
    annotations are embedded in the notebook output.
    """
    import torch
    from stanza.models.constituency.trainer import Trainer
    from scripts.pretrained_common import parser_runtime
    run_root = Path(run_root)
    path = run_root / 'shared_pos' / language / '1111/dev.predicted.mrg'
    with path.open() as stream:
        trees = [read_trees(line)[0] for _, line in zip(range(max_sentences), stream)]
    torch.set_num_threads(4)
    rows = []
    disabled = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        for system in ('bu', 'td'):
            checkpoint = run_root / 'static' / system / language / 'seed_1111/models/best.pt'
            before_stat = checkpoint.stat()
            with parser_runtime():
                trainer = Trainer.load(str(checkpoint), args={'device': 'cpu'}, load_optimizer=False)
                model = trainer.model
                model.eval()
                skipped = 0
                found = False
                with torch.no_grad():
                    for sentence, tree in enumerate(trees):
                        if len(tree.leaf_labels()) > max_tokens:
                            continue
                        oracle = RepairOracle(model, tree)
                        gold_sequence = list(oracle.reference)
                        state = model.initial_state_from_preterminals(
                            [list(tree.yield_preterminals())], [tree], [gold_sequence])[0]
                        try:
                            oracle.query(state)
                        except InvalidRepair:
                            skipped += 1
                            continue
                        for _ in range(len(gold_sequence) + 1):
                            if state.finished(model):
                                break
                            _, target = oracle.query(state)
                            logits, _, _ = model.predict([state], is_legal=False)
                            order = logits[0].argsort(descending=True, stable=True).tolist()
                            index = next(i for i in order if model.transitions[i].is_legal(state, model)
                                         and oracle.guard.allows(state, i))
                            predicted = model.transitions[index]
                            if predicted != target:
                                result = oracle.preview(state, predicted)
                                after = model.bulk_apply([state], [predicted], fail=True)[0]
                                accepted = oracle.observe(state, predicted, after)
                                assert result.continuation == accepted.continuation
                                rows.append(dict(parser=system.upper(), checkpoint='existing static dev-selected model',
                                    language=language, dev_sentence_index=sentence, token_count=oracle.n,
                                    executed_prefix_actions=state.num_transitions,
                                    reference_operator=repr(target), predicted_operator=repr(predicted),
                                    rule=result.rule, fallback=result.fallback,
                                    next_repaired_target=repr(result.continuation[0]) if result.continuation else '(terminal)',
                                    repaired_suffix_actions=len(result.continuation), repaired_raw_loss=result.loss,
                                    skipped_unrepresentable_examples=skipped, checkpoint_modified=False))
                                found = True
                                break
                            after = model.bulk_apply([state], [predicted], fail=True)[0]
                            oracle.observe(state, predicted, after)
                            state = after
                        if found:
                            break
                if not found:
                    rows.append(dict(parser=system.upper(), found_deviation=False,
                                     searched_first_dev_sentences=max_sentences, checkpoint_modified=False))
                del trainer, model
                gc.collect()
            after_stat = checkpoint.stat()
            assert (before_stat.st_size, before_stat.st_mtime_ns) == (after_stat.st_size, after_stat.st_mtime_ns)
    finally:
        logging.disable(disabled)
    return rows


def saved_inventory_audit(run_root, languages, samples=3, max_contexts=8, candidates=3):
    """Bounded CPU probes using real inventories/guards and cached train POS."""
    import torch
    from stanza.models.constituency.parse_transitions import Transition
    run_root, rng, rows = Path(run_root), random.Random(1111), []
    for language in languages:
        with (run_root / 'shared_pos' / language / '1111/train.predicted.mrg').open() as stream:
            trees = [read_trees(line)[0] for _, line in zip(range(samples), stream)]
        for system in ('bu', 'td'):
            checkpoint = run_root / 'static' / system / language / 'seed_1111/models/checkpoint.pt'
            saved = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
            params = saved['params']
            model = SimpleModel(TransitionScheme[params['config']['transition_scheme']],
                                unary_limit=params['unary_limit'], root_labels=params['root_labels'])
            model.transitions = [Transition.from_repr(a) for a in params['transitions']]
            model.args, model.tags = params['config'], params['tags']
            del params, saved
            counts = Counter()
            for tree in trees:
                sequence = build_sequence(tree, model.transition_scheme)
                state = model.initial_state_from_preterminals([list(tree.yield_preterminals())], [None], [None])[0]
                oracle = RepairOracle(model, tree)
                inspected = 0
                for step, target in enumerate(sequence):
                    oracle.query(state)
                    if step % 3 == 0 and inspected < max_contexts:
                        inspected += 1
                        choices = [a for i, a in enumerate(model.transitions)
                                   if a != target and a.is_legal(state, model) and oracle.guard.allows(state, i)]
                        for action in rng.sample(choices, min(len(choices), candidates)):
                            result = oracle.preview(state, action)
                            counts['probes'] += 1
                            counts['fallback' if result.fallback else 'local'] += 1
                    after = model.bulk_apply([state], [target], fail=True)[0]
                    oracle.observe(state, target, after)
                    state = after
                assert state.finished(model)
            assert counts['probes'] == counts['local'] + counts['fallback']
            rows.append(dict(language=language, parser=system.upper(), sampled_viable_probes=counts['probes'],
                             local_repairs=counts['local'], fallback_completions=counts['fallback'], invalid=0))
    return rows
