"""R2 bounded model rollouts, shared by paired TD and arity-specific BU.

Costs come only from completed trees. Root pruning and the neural horizon make
this an approximate oracle; it never calls R1's reachable-loss chart.
"""
from contextlib import contextmanager
import math
import random

from .structure import (ConstituentContext, CompletionGuard, simple_copy,
                        structural_key, transition_budget, tree_loss)


class SearchLimitExceeded(RuntimeError):
    pass


def bounded_rollout(adapter, states, rankings, settings):
    """Transition-independent search over a bounded set of complete rollouts.

    All locally legal root actions appear in the cost dictionaries. Unsearched
    or incompletable actions have infinite estimates, not fabricated losses.
    """
    width = settings['root_candidates']
    horizon = settings['neural_horizon']
    if width < 1 or horizon < 0:
        raise ValueError('Invalid rollout budget')
    if settings.get('beam_width', 1) != 1 or settings.get('rollouts_per_root', 1) != 1:
        raise ValueError('This implementation uses one greedy rollout per root')
    costs, roots, initial, first_actions = [], [], [], []
    stats = dict(queries=len(states), legal_roots=0, viable_roots=0, searched_roots=0,
                 pruned_roots=0, dead_end_roots=0, terminal_rollouts=0,
                 neural_steps=0, tail_rollouts=0, tail_steps=0, tail_cache_hits=0)
    for owner, (state, order) in enumerate(zip(states, rankings, strict=True)):
        legal = adapter.legal_ids(state)
        viable = {a for a in legal if adapter.completable(state, a)}
        selected = [a for a in order if a in viable][:width]
        if set(order) != set(adapter.action_ids):
            raise ValueError('Root ranking must cover the complete action inventory')
        if not selected:
            raise RuntimeError('No viable rollout root; no example may be dropped')
        costs.append({a: math.inf for a in legal})
        stats['legal_roots'] += len(legal)
        stats['viable_roots'] += len(viable)
        stats['searched_roots'] += len(selected)
        stats['pruned_roots'] += len(viable) - len(selected)
        stats['dead_end_roots'] += len(legal) - len(viable)
        for action in selected:
            roots.append(owner)
            initial.append(state)
            first_actions.append(action)
    current = adapter.apply_many(initial, first_actions)
    metadata = list(zip(roots, first_actions))
    for depth in range(horizon + 1):
        active, keep = [], []
        for state, (owner, first) in zip(current, metadata, strict=True):
            if adapter.finished(state):
                costs[owner][first] = adapter.loss(state, owner)
                stats['terminal_rollouts'] += 1
            else:
                active.append(state)
                keep.append((owner, first))
        current, metadata = active, keep
        if not current or depth == horizon:
            break
        orders = adapter.rank_many(current)
        actions = []
        for state, order in zip(current, orders, strict=True):
            legal = set(adapter.legal_ids(state))
            action = next((a for a in order if a in legal and adapter.completable(state, a)), None)
            if action is None:
                raise RuntimeError('Greedy rollout stranded a viable state')
            actions.append(action)
        stats['neural_steps'] += len(actions)
        current = adapter.apply_many(current, actions)
    for state, (owner, first) in zip(current, metadata, strict=True):
        tree, steps, cached = adapter.complete_tail(state)
        costs[owner][first] = adapter.loss_tree(tree, owner)
        stats['tail_rollouts'] += 1
        stats['tail_steps'] += steps
        stats['tail_cache_hits'] += int(cached)
        stats['terminal_rollouts'] += 1
    answer = []
    for values in costs:
        minimum = min(values.values())
        if not math.isfinite(minimum):
            raise RuntimeError('No complete rollout; no example may be dropped')
        optimal = tuple(sorted(a for a, value in values.items() if value == minimum))
        answer.append(dict(loss=minimum, action=optimal[0], actions=optimal, costs=values))
    return answer, stats


@contextmanager
def isolated_inference(model):
    """Hypothetical search must not change gradients, dropout modes or RNG."""
    if not hasattr(model, 'parameters'):
        yield
        return
    import torch
    modules = [(module, module.training) for module in model.modules()]
    python_rng = random.getstate()
    devices = sorted({p.device.index for p in model.parameters() if p.device.type == 'cuda'})
    try:
        with torch.random.fork_rng(devices=devices), torch.no_grad():
            model.eval()
            yield
    finally:
        for module, mode in modules:
            module.training = mode
        random.setstate(python_rng)


class StanzaRolloutAdapter:
    """Neural prefix and structural completion through unchanged transitions."""
    def __init__(self, contexts, settings, ranker=None, states=None):
        self.contexts, self.model, self.settings = contexts, contexts[0].model, settings
        self.action_ids = tuple(range(len(self.model.transitions)))
        self.guard = CompletionGuard(contexts[0].actions, max(c.n for c in contexts))
        self.ranker = ranker
        self.tail_cache = {}
        self.model_forwards = 0
        self.inputs = None if states is None else [
            [(self.model.get_word(state.get_word(i)).children[0].label,
              self.model.get_word(state.get_word(i)).label) for i in range(state.sentence_length)]
            for state in states]
        from stanza.models.constituency.canonical_top_down import CanonicalNT
        from stanza.models.constituency.parse_transitions import TransitionScheme, Reduce
        self.legal_groups = None
        if self.model.transition_scheme == TransitionScheme.CANONICAL_PAIRED_TOP_DOWN:
            groups = {}
            for i, transition in enumerate(self.model.transitions):
                # Paired TD's exact CanonicalNT class tests the proposed label
                # only for root membership; other actions stay separate.
                key = ('nt', contexts[0].actions[i].root) if type(transition) is CanonicalNT else ('action', i)
                groups.setdefault(key, []).append(i)
            self.legal_groups = tuple(tuple(group) for group in groups.values())
        if self.model.transition_scheme == TransitionScheme.BOTTOM_UP:
            groups = {}
            for i, transition in enumerate(self.model.transitions):
                # Exact Reduce legality is independent of the non-root label.
                key = ('reduce', transition.arity, contexts[0].actions[i].root) if type(transition) is Reduce else ('action', i)
                groups.setdefault(key, []).append(i)
            self.legal_groups = tuple(tuple(group) for group in groups.values())
        actions = contexts[0].actions
        self.shift_ids = tuple(i for i, action in enumerate(actions) if action.kind == 0)
        self.root_ids = tuple(i for i, action in enumerate(actions) if action.kind == 1 and action.root)
        self.branch_ids = tuple(i for i, action in enumerate(actions) if action.kind == 1 and not action.root and action.arity > 1)
        self.td_tail_ids = tuple(sorted((i for i, action in enumerate(actions) if action.kind != 0),
                                       key=lambda i: ({4: 0, 3: 1, 2: 2}.get(actions[i].kind, 3), i)))

    def legal_ids(self, state):
        if self.legal_groups is not None:
            transitions = self.model.transitions
            return sorted(i for group in self.legal_groups
                          if transitions[group[0]].is_legal(state, self.model) for i in group)
        return [i for i, a in enumerate(self.model.transitions) if a.is_legal(state, self.model)]

    def completable(self, state, action):
        return self.guard.allows(state, action)

    def apply_many(self, states, actions):
        result, cap = [], self.settings['max_live_states']
        for start in range(0, len(states), cap):
            result.extend(self.model.bulk_apply(states[start:start + cap],
                [self.model.transitions[a] for a in actions[start:start + cap]], fail=True))
        return result

    def rank_many(self, states):
        if self.ranker:
            return self.ranker(states)
        if not hasattr(self.model, 'parameters'):
            return [list(self.action_ids) for _ in states]
        from stanza.models.constituency.lstm_model import LSTMModel
        direct_forward = getattr(self.model.predict, '__func__', None) is LSTMModel.predict
        result, cap = [], self.settings['max_live_states']
        for start in range(0, len(states), cap):
            # Identical logits; omit predict's unused argmax/score outputs and
            # their extra host transfer. Custom predictors keep their API.
            if direct_forward:
                logits = self.model.forward(states[start:start + cap])
            else:
                logits, _, _ = self.model.predict(states[start:start + cap], is_legal=False)
            result.extend(logits.argsort(descending=True, stable=True).tolist())
            self.model_forwards += 1
        return result

    def finished(self, state):
        return state.finished(self.model)

    def loss(self, state, owner):
        return self.loss_tree(state.get_tree(self.model), owner)

    def loss_tree(self, tree, owner):
        if self.inputs is not None:
            actual = [(pt.children[0].label, pt.label) for pt in tree.yield_preterminals()]
            if actual != self.inputs[owner]:
                raise RuntimeError('Rollout changed supplied tokens or predicted POS')
        return tree_loss(tree, self.contexts[owner].raw_gold, self.model.root_labels)

    def complete_tail(self, state):
        """Drain unread words, then take a shortest structural completion.

        This policy is gold-independent. It runs real transitions, never scores
        a partial output and never substitutes an analytical reachable loss.
        """
        # Different sentences may share their entire consumed prefix.
        key = (id(state.word_queue), structural_key(state, self.model))
        if key in self.tail_cache:
            tree, count = self.tail_cache[key]
            return tree, count, True
        simple, current = simple_copy(state, self.model)
        initial_steps = current.num_transitions
        limit = transition_budget(current, simple)
        actions = self.contexts[0].actions
        while not current.finished(simple):
            if current.num_transitions >= limit:
                raise RuntimeError('Structural tail exceeded the unchanged transition guard')
            def legal(i):
                return simple.transitions[i].is_legal(current, simple) and self.guard.allows(current, i)
            # Evaluate the unchanged policy in its exact priority order.
            chosen = next((i for i in self.shift_ids if legal(i)), None)
            if chosen is None and self.guard.bu:
                chosen = next((i for i in self.root_ids if legal(i)), None)
                if chosen is None:
                    count = current.num_constituents()
                    chosen = next((i for i in self.branch_ids if legal(i)
                                   and self.guard.distance[count - actions[i].arity + 1] + 1 == self.guard.distance[count]), None)
            elif chosen is None:
                chosen = next((i for i in self.td_tail_ids if legal(i)), None)
            if chosen is None:
                raise RuntimeError('No legal structural completion')
            current = simple.bulk_apply([current], [simple.transitions[chosen]], fail=True)[0]
        tree, count = current.get_tree(simple), current.num_transitions - initial_steps
        self.tail_cache[key] = (tree, count)
        return tree, count, False


class RolloutOracle(ConstituentContext):
    def query(self, state, settings):
        if state.finished(self.model):
            return tree_loss(state.get_tree(self.model), self.raw_gold, self.model.root_labels), None
        results, _ = self.query_many([self], [state], None, settings)
        return results[0]['loss'], self.model.transitions[results[0]['action']]

    @staticmethod
    def query_many(contexts, states, logits, settings, ranker=None):
        model = contexts[0].model
        adapter = StanzaRolloutAdapter(contexts, settings, ranker, states)
        with isolated_inference(model):
            rankings = (logits.detach().argsort(descending=True, stable=True).tolist()
                        if logits is not None else adapter.rank_many(states))
            answers, stats = bounded_rollout(adapter, states, rankings, settings)
        stats['model_forwards'] = adapter.model_forwards
        for state, answer in zip(states, answers, strict=True):
            action = model.transitions[answer['action']]
            if not action.is_legal(state, model):
                raise RuntimeError('R2 returned an illegal target')
        return answers, stats

    def query_exhaustive(self, state, max_states=200000):
        """Exact audit only. Exceeding the cap raises, never claims exactness."""
        simple, start = simple_copy(state, self.model)
        memo, expanded = {}, 0
        def visit(current):
            nonlocal expanded
            key = structural_key(current, simple)
            if key in memo:
                return memo[key]
            expanded += 1
            if expanded > max_states:
                raise SearchLimitExceeded('Exhaustive rollout state budget exceeded')
            if current.finished(simple):
                result = tree_loss(current.get_tree(simple), self.raw_gold, simple.root_labels)
            else:
                values = []
                for action in simple.transitions:
                    if action.is_legal(current, simple):
                        child = simple.bulk_apply([current], [action], fail=True)[0]
                        values.append(visit(child))
                result = min(values, default=math.inf)
            memo[key] = result
            return result
        if start.finished(simple):
            return dict(loss=visit(start), actions=(), costs={}, states=expanded, exact=True)
        costs = {}
        for index, action in enumerate(simple.transitions):
            if action.is_legal(start, simple):
                child = simple.bulk_apply([start], [action], fail=True)[0]
                costs[index] = visit(child)
        minimum = min(costs.values(), default=math.inf)
        return dict(loss=minimum, actions=tuple(i for i, v in costs.items() if v == minimum and math.isfinite(v)),
                    costs=costs, states=expanded, exact=True)
