"""R3 reference-continuation repair for paired canonical TD and non-binary BU.

The TD cases are inspired by Stanza top_down_oracle.py's ordered rewrites.
This implementation has its own action types, whole-preterminal SHIFT,
inventory/unary checks, BU arity recounting and explicit suffix validation.
It calls neither a reachable-loss oracle nor a completion-search oracle.
"""
from collections import Counter
from dataclasses import dataclass, field

from .structure import (ConstituentContext, CompletionGuard, simple_copy,
                        structural_completion, transition_budget, tree_loss)


class InvalidRepair(ValueError):
    pass


@dataclass
class RepairResult:
    rule: str
    continuation: tuple
    tree: object
    loss: int
    fallback: bool = False
    edits: dict = field(default_factory=dict)
    rejected: tuple = ()


def td_pairs(sequence):
    """Pair future NT/REDUCE events, allowing closes of already-open frames."""
    from stanza.models.constituency.canonical_top_down import CanonicalNT, CanonicalReduce
    stack, pairs = [], {}
    for i, action in enumerate(sequence):
        if isinstance(action, CanonicalNT):
            stack.append(i)
        elif isinstance(action, CanonicalReduce) and stack:
            pairs[stack.pop()] = i
    if stack:
        raise InvalidRepair('Unmatched future reference opens')
    return pairs


class RepairOracle(ConstituentContext):
    """Stateful repaired reference, with arbitrary-prefix reconstruction for audits."""
    def __init__(self, model, gold):
        super().__init__(model, gold)
        from stanza.models.constituency.transition_sequence import build_sequence
        self.reference = tuple(build_sequence(gold, model.transition_scheme))
        self.plan = self.reference
        self.guard = CompletionGuard(self.actions, self.n)
        self.indices = {a: i for i, a in enumerate(model.transitions)}
        self.reduce_actions = {(a.label[0], a.arity): a for a in model.transitions if hasattr(a, 'arity')}
        self.key = self.state_ref = self.planned_tree = None
        self.plan_loss = None
        self.last_repair = None
        self.counters = Counter()

    @staticmethod
    def _key(state):
        return id(state.word_queue), id(state.transitions), state.num_transitions

    def _validate(self, state, sequence, model):
        simple, current = simple_copy(state, model)
        inputs = [(simple.get_word(current.get_word(i)).children[0].label,
                   simple.get_word(current.get_word(i)).label) for i in range(current.sentence_length)]
        limit = transition_budget(current, simple)
        for i, action in enumerate(sequence):
            if current.finished(simple) or current.num_transitions >= limit:
                raise InvalidRepair(f'Continuation continues past terminal/budget at {i}')
            if action not in self.indices or not action.is_legal(current, simple):
                raise InvalidRepair(f'Illegal continuation action at {i}: {action}')
            current = simple.bulk_apply([current], [action], fail=True)[0]
        if not current.finished(simple):
            raise InvalidRepair('Continuation is not complete')
        tree = current.get_tree(simple)
        actual = [(pt.children[0].label, pt.label) for pt in tree.yield_preterminals()]
        if actual != inputs:
            raise InvalidRepair('Continuation changed supplied tokens/POS')
        return tree, tree_loss(tree, self.raw_gold, simple.root_labels)

    def _initial_simple(self, state):
        simple, _ = simple_copy(state, self.model)
        words = [self.model.get_word(state.get_word(i)) for i in range(state.sentence_length)]
        current = simple.initial_state_from_preterminals([words], [None], [None])[0]
        return simple, current

    def _sync(self, state):
        if self.key == self._key(state):
            return
        simple, current = self._initial_simple(state)
        sequence = self.reference
        tree, loss = self._validate(current, sequence, simple)
        last = None
        # Reconstruct only when a context is first queried on an external prefix.
        # Normal training observes every step and uses the constant-time cache.
        for action in state.all_transitions(self.model):
            if not action.is_legal(current, simple):
                raise InvalidRepair('Executed prefix is illegal')
            index = self.indices.get(action)
            if index is None or not self.guard.allows(current, index):
                raise InvalidRepair('Executed prefix has no complete continuation')
            after = simple.bulk_apply([current], [action], fail=True)[0]
            if sequence and action == sequence[0]:
                sequence = sequence[1:]
            else:
                last = self._repair(current, action, after, sequence, simple)
                sequence, tree, loss = last.continuation, last.tree, last.loss
            current = after
        if (current.word_position != state.word_position or current.num_opens != state.num_opens
                or [str(t) for t in current.all_constituents(simple)]
                != [str(t) for t in state.all_constituents(self.model)]):
            raise InvalidRepair('Executed history does not reconstruct the supplied configuration')
        self.plan, self.planned_tree, self.plan_loss = sequence, tree, loss
        self.key, self.state_ref, self.last_repair = self._key(state), state, last

    def query(self, state):
        self._sync(state)
        if state.finished(self.model):
            return tree_loss(state.get_tree(self.model), self.raw_gold, self.model.root_labels), None
        if not self.plan:
            raise InvalidRepair('No validated continuation')
        action = self.plan[0]
        if not action.is_legal(state, self.model):
            raise InvalidRepair('Cached repaired target is illegal')
        return self.plan_loss, action

    def repair(self, state, executed, continuation=None):
        """R(c,a,pi): inspect a rewritten suffix without advancing the prefix."""
        if continuation is None:
            self._sync(state)
            sequence = self.plan
        else:
            sequence = tuple(continuation)
            self._validate(state, sequence, self.model)
        if not executed.is_legal(state, self.model):
            raise InvalidRepair('Proposed model action is illegal')
        index = self.indices.get(executed)
        if index is None or not self.guard.allows(state, index):
            raise InvalidRepair('Legal action has no complete continuation')
        simple, before = simple_copy(state, self.model)
        after = simple.bulk_apply([before], [executed], fail=True)[0]
        if sequence and executed == sequence[0]:
            remaining = sequence[1:]
            tree, loss = self._validate(after, remaining, simple)
            return RepairResult('FOLLOW_REFERENCE', remaining, tree, loss)
        return self._repair(before, executed, after, sequence, simple)

    def preview(self, state, executed):
        """Inspect a proposal against the current reference without advancing it."""
        return self.repair(state, executed)

    def observe(self, before, executed, after):
        """Advance the reference only after the shared learner executes an action."""
        self._sync(before)
        if not executed.is_legal(before, self.model):
            raise InvalidRepair('Executed action is illegal')
        index = self.indices.get(executed)
        if index is None or not self.guard.allows(before, index):
            raise InvalidRepair('Executed action has no complete continuation')
        self.counters['observed_actions'] += 1
        if self.plan and executed == self.plan[0]:
            self.plan = self.plan[1:]
            result = None
        else:
            simple, copy = simple_copy(before, self.model)
            successor = simple.bulk_apply([copy], [executed], fail=True)[0]
            if (successor.word_position != after.word_position or successor.num_opens != after.num_opens
                    or [str(t) for t in successor.all_constituents(simple)]
                    != [str(t) for t in after.all_constituents(self.model)]):
                raise InvalidRepair('Actual model successor differs from the executed structural action')
            result = self._repair(copy, executed, successor, self.plan, simple)
            self.plan, self.planned_tree, self.plan_loss = result.continuation, result.tree, result.loss
            self.counters['deviations'] += 1
            self.counters['fallback_completions' if result.fallback else 'local_repairs'] += 1
            self.counters['rule:' + result.rule] += 1
            self.counters['rejected_candidates'] += len(result.rejected)
        self.key, self.state_ref, self.last_repair = self._key(after), after, result
        return result

    def _repair(self, before, executed, after, sequence, model):
        if after.finished(model):
            tree = after.get_tree(model)
            return RepairResult('TERMINAL_TRUNCATION', (), tree,
                                tree_loss(tree, self.raw_gold, model.root_labels),
                                edits={'deleted_remaining_actions': len(sequence)})
        if self.system == 'bu':
            return self._repair_bu(before, executed, after, sequence, model)
        rejected = []
        for rule, candidate, edits in self._td_candidates(before, executed, sequence):
            try:
                tree, loss = self._validate(after, candidate, model)
            except InvalidRepair as error:
                rejected.append((rule, str(error)))
                continue
            return RepairResult(rule, tuple(candidate), tree, loss, edits=edits, rejected=tuple(rejected))
        plan, _ = structural_completion(after, model, self.actions, self.guard)
        tree, loss = self._validate(after, plan, model)
        return RepairResult('TD_STRUCTURAL_FALLBACK', plan, tree, loss, fallback=True,
                            edits={'replaced_remaining_actions': len(sequence)}, rejected=tuple(rejected))

    def _td_candidates(self, before, executed, sequence):
        from stanza.models.constituency.canonical_top_down import CanonicalNT as NT, CanonicalShift as Shift, CanonicalReduce as Close
        if not sequence:
            return
        expected, pairs = sequence[0], td_pairs(sequence)
        def remove(indices):
            return tuple(a for i, a in enumerate(sequence) if i not in indices)
        def first_block(start):
            if start >= len(sequence):
                return None
            if isinstance(sequence[start], Shift):
                return start
            if isinstance(sequence[start], NT):
                return pairs[start]
            return None
        if isinstance(executed, NT) and isinstance(expected, NT):
            cursor = before.word_position
            ends = {}
            for i, action in enumerate(sequence):
                if isinstance(action, Shift):
                    cursor += 1
                ends[i] = cursor
            j = 1
            while j < len(sequence) and isinstance(sequence[j], NT):
                if sequence[j] == executed:
                    if all(ends[pairs[i]] == ends[pairs[j]] for i in range(j)):
                        removed = {j, pairs[j]}
                        candidate = []
                        for i, action in enumerate(sequence):
                            if i not in removed:
                                candidate.append(action)
                            if i == pairs[0]:
                                candidate.append(Close())
                        yield 'TD_ROTATE_EQUAL_SPAN_UNARY', tuple(candidate), {'rotated_open': j}
                    removed = set(range(j + 1)) | {pairs[i] for i in range(j)}
                    yield 'TD_SKIP_NESTED_OPENS', remove(removed), {'missed_opens': j}
                    break
                j += 1
            end = pairs[0]
            yield 'TD_RETAIN_GOLD_UNDER_EXTRA_OPEN', sequence[:end + 1] + (Close(),) + sequence[end + 1:], {'inserted_close': 1}
            yield 'TD_REPLACE_OPEN_LABEL', sequence[1:], {'substituted_open': 1}
        elif isinstance(executed, Shift) and isinstance(expected, NT):
            j = 0
            while j < len(sequence) and isinstance(sequence[j], NT):
                j += 1
            if j < len(sequence) and isinstance(sequence[j], Shift):
                removed = set(range(j + 1)) | {pairs[i] for i in range(j)}
                yield 'TD_SHIFT_PAST_MISSED_OPENS', remove(removed), {'missed_opens': j, 'consumed_shift': 1}
        elif isinstance(executed, Close) and isinstance(expected, (Shift, NT)):
            depth, close = 0, None
            for i, action in enumerate(sequence):
                if isinstance(action, NT):
                    depth += 1
                elif isinstance(action, Close):
                    depth -= 1
                    if depth == -1:
                        close = i
                        break
            if close is not None:
                yield 'TD_CLOSE_EARLY', remove({close}), {'deleted_future_close': 1}
        elif isinstance(executed, NT) and isinstance(expected, Shift):
            yield 'TD_EXTRA_OPEN_ONE_CHILD', (sequence[0], Close()) + sequence[1:], {'inserted_close': 1}
        elif isinstance(executed, Shift) and isinstance(expected, Close):
            shift = next((i for i, a in enumerate(sequence) if isinstance(a, Shift)), None)
            if shift is not None:
                opens = [i for i in range(shift) if isinstance(sequence[i], NT)]
                removed = {shift, *opens, *(pairs[i] for i in opens)}
                yield 'TD_CLOSE_AFTER_LATE_SHIFT', remove(removed), {'missed_opens': len(opens), 'consumed_shift': 1}
        elif isinstance(executed, NT) and isinstance(expected, Close):
            j = 0
            while j < len(sequence) and isinstance(sequence[j], Close):
                j += 1
            end = first_block(j)
            if end is not None:
                if sequence[j] == executed:
                    candidate = sequence[j + 1:end + 1] + sequence[:j] + sequence[end + 1:]
                    yield 'TD_DELAY_CLOSE_MATCH_NEXT_OPEN', candidate, {'delayed_closes': j, 'consumed_open': 1}
                candidate = sequence[j:end + 1] + (Close(),) + sequence[:j] + sequence[end + 1:]
                yield 'TD_DELAY_CLOSE_AROUND_NEXT_CHILD', candidate, {'delayed_closes': j, 'inserted_close': 1}

    def _bu_events(self, state, sequence, model):
        """Annotate the current reference, not the unattainable original tree."""
        simple, current = simple_copy(state, model)
        events = []
        for action in sequence:
            if action not in self.indices or not action.is_legal(current, simple):
                raise InvalidRepair('Current BU reference is not executable')
            if hasattr(action, 'arity'):
                children = current.all_constituents(simple)[-action.arity:]
                start = current.word_position - sum(len(t.leaf_labels()) for t in children)
                events.append(('reduce', action, start, current.word_position))
            else:
                events.append(('shift', action, current.word_position, current.word_position + 1))
            current = simple.bulk_apply([current], [action], fail=True)[0]
        return events

    def _repair_bu(self, before, executed, after, sequence, model):
        from stanza.models.constituency.parse_transitions import Shift
        expected = sequence[0] if sequence else None
        if isinstance(executed, Shift):
            rule = 'BU_SHIFT_PAST_PENDING_REDUCTIONS'
        elif isinstance(expected, Shift):
            rule = 'BU_EXTRA_UNARY' if executed.arity == 1 else 'BU_EARLY_REDUCE'
        elif expected is not None and executed.label == expected.label:
            rule = 'BU_RECOUNT_ARITY'
        elif expected is not None and executed.arity == expected.arity:
            rule = 'BU_REPAIR_LABEL'
        else:
            rule = 'BU_REPAIR_LABEL_AND_ARITY'
        events = self._bu_events(before, sequence, model)
        consumed = None
        if hasattr(executed, 'arity'):
            tree = model.get_top_constituent(after.constituents)
            key = tree.label, after.word_position - len(tree.leaf_labels()), after.word_position
            consumed = next((i for i, (kind, a, l, r) in enumerate(events)
                             if kind == 'reduce' and (a.label[0], l, r) == key), None)
        simple, current = simple_copy(after, model)
        candidate, edits = [], Counter()
        for i, (kind, action, left, right) in enumerate(events):
            if current.finished(simple):
                edits['deleted_after_terminal'] += len(events) - i
                break
            if i == consumed:
                edits['consumed_matching_reduction'] += 1
                continue
            if kind == 'shift':
                if left < current.word_position:
                    edits['consumed_shift'] += 1
                    continue
                if left != current.word_position or not action.is_legal(current, simple):
                    raise InvalidRepair('BU repair cannot reorder supplied words')
                selected = action
            else:
                if right != current.word_position:
                    edits['deleted_expired_reduction'] += 1
                    continue
                cursor, count = current.word_position, 0
                for tree in reversed(current.all_constituents(simple)):
                    cursor -= len(tree.leaf_labels())
                    count += 1
                    if cursor <= left:
                        break
                if cursor != left or not count:
                    edits['deleted_swallowed_boundary'] += 1
                    continue
                selected = self.reduce_actions.get((action.label[0], count))
                if selected is None:
                    edits['deleted_unavailable_arity'] += 1
                    continue
                if not selected.is_legal(current, simple) or not self.guard.allows(current, self.indices[selected]):
                    edits['deleted_guarded_reduction'] += 1
                    continue
                if selected.arity != action.arity:
                    edits['recounted_reduction_arity'] += 1
            candidate.append(selected)
            current = simple.bulk_apply([current], [selected], fail=True)[0]
        fallback = not current.finished(simple)
        if fallback:
            tail, _ = structural_completion(current, simple, self.actions, self.guard)
            candidate.extend(tail)
            edits['structural_completion_actions'] += len(tail)
        tree, loss = self._validate(after, candidate, model)
        return RepairResult(rule, tuple(candidate), tree, loss, fallback=fallback, edits=dict(edits))
