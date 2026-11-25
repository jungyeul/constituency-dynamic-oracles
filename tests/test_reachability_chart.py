"""Independent exhaustive completion checks of the integer R1 charts."""
from collections import Counter
from functools import lru_cache
import math
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oracles.reachability import Action, Problem


def leaf(i):
    return (-1, i, i + 1, ())


def node(label, children):
    return (label, children[0][1], children[-1][2], tuple(children))


def spans(tree):
    answer = Counter()
    if tree[0] >= 0:
        answer[tree[:3]] += 1
    for child in tree[3]:
        answer.update(spans(child))
    return answer


def height(tree):
    if tree[0] < 0:
        return 1
    return 1 + height(tree[3][0]) if len(tree[3]) == 1 else 0


class Exhaustive:
    """Enumerate complete trees through transitions, without chart recurrences."""
    def __init__(self, system, n, actions, gold, u=0):
        self.system, self.n, self.actions, self.gold, self.u = system, n, actions, gold, u
        self.problem = Problem(system, n, actions, gold, u)
        self.states = set()

    def successors(self, state):
        q, stack, done = state
        if done:
            return
        for index, action in enumerate(self.actions):
            if self.system == 'bu':
                if action.kind == 0 and q < self.n:
                    yield index, (q + 1, stack + (leaf(q),), False)
                if action.kind != 1 or len(stack) < action.arity:
                    continue
                if action.root:
                    if q == self.n and len(stack) == action.arity:
                        yield index, (q, (node(-2, stack),), True)
                elif action.arity != 1 or height(stack[-1]) <= self.u:
                    children = stack[-action.arity:]
                    yield index, (q, stack[:-action.arity] + (node(action.label, children),), False)
            else:
                # Open markers use (label,left) pairs; completed trees have4 fields.
                opens = sum(len(x) == 2 for x in stack)
                if action.kind == 2 and q < self.n:
                    if action.root and q == 0 and not stack:
                        yield index, (q, ((-2, 0),), False)
                    elif not action.root and opens and opens < (self.n + 1) * (self.u + 2) + 1:
                        yield index, (q, stack + ((action.label, q),), False)
                elif action.kind == 0 and q < self.n and opens:
                    yield index, (q + 1, stack + (leaf(q),), False)
                elif action.kind == 3 and opens and len(stack[-1]) == 4 and (opens > 1 or q == self.n):
                    mark = len(stack) - 1
                    while len(stack[mark]) == 4:
                        mark -= 1
                    yield index, (q, stack[:mark] + (node(stack[mark][0], stack[mark + 1:]),), False)
                elif action.kind == 4 and q == self.n and not opens and len(stack) == 1:
                    yield index, (q, stack, True)

    @lru_cache(None)
    def exact(self, state):
        self.states.add(state)
        if state[2]:
            predicted = spans(state[1][0])
            return sum((self.gold - predicted).values()) + sum((predicted - self.gold).values())
        return min((self.exact(child) for _, child in self.successors(state)), default=math.inf)

    def chart(self, state):
        q, stack, done = state
        built, atoms, frames = Counter(), [], []
        for tree in stack:
            if len(tree) == 2:
                frames.append([tree[0], tree[1], 0])
            else:
                built.update(spans(tree))
                atoms.append((tree[1], tree[2], height(tree)))
                if frames:
                    frames[-1][2] += 1
        size = len(atoms)
        atoms.extend((i, i + 1, 1) for i in range(q, self.n))
        return self.problem.query(q, built, atoms if self.system == 'bu' else (), size, frames, done)

    def check(self, initial=(0, (), False), limit=None):
        self.exact(initial)
        states = list(self.states)
        if limit and len(states) > limit:
            states = random.Random(1111).sample(states, limit)
        for state in states:
            expected = self.exact(state)
            actual, action = self.chart(state)
            if expected != actual:
                raise AssertionError((self.system, state, expected, actual))
            if not state[2] and math.isfinite(expected):
                children = dict(self.successors(state))
                if action not in children or self.exact(children[action]) != expected:
                    raise AssertionError(('witness', self.system, state, actual, action))
        return len(self.states)


class ReachabilityChartTests(unittest.TestCase):
    def test_bu_inventory_unary_duplicates(self):
        actions = [Action(0), Action(1, 99, 1, True), Action(1, 0, 1),
                   Action(1, 0, 2), Action(1, 1, 2)]
        gold = Counter({(0, 0, 2): 2, (1, 0, 2): 1, (0, 1, 2): 1})
        search = Exhaustive('bu', 2, actions, gold, 1)
        self.assertGreater(search.check(), 40)

    def test_bu_restricted_arity_dead_ends(self):
        actions = [Action(0), Action(1, 99, 1, True), Action(1, 0, 3)]
        search = Exhaustive('bu', 3, actions, Counter({(0, 0, 2): 1, (0, 0, 3): 1}))
        search.check()
        self.assertEqual(search.chart((2, (node(0, (leaf(0), leaf(1))),), False))[0], math.inf)

    def test_td_same_span_label_permutation_and_multiplicity(self):
        actions = [Action(2, 99, root=True), Action(2, 0), Action(2, 1),
                   Action(0), Action(3), Action(4)]
        gold = Counter({(0, 0, 1): 2, (1, 0, 1): 1})
        search = Exhaustive('td', 1, actions, gold)
        self.assertGreater(search.check(), 100)

    def test_td_crossed_open_obligations(self):
        actions = [Action(2, 99, root=True), Action(2, 0), Action(2, 1),
                   Action(0), Action(3), Action(4)]
        gold = Counter({(0, 0, 2): 1, (1, 0, 1): 1})
        search = Exhaustive('td', 2, actions, gold)
        # Gold A[0,2], B[0,1]; erroneous B then A opens cannot realize both.
        state = (1, ((-2, 0), (1, 0), (0, 0), leaf(0)), False)
        self.assertEqual(search.exact(state), 2)
        search.check(state, limit=1000)

    def test_td_depth_limit_and_unavailable_labels(self):
        actions = [Action(2, 99, root=True), Action(2, 0), Action(0), Action(3), Action(4)]
        gold = Counter({(0, 0, 1): 8, (1, 0, 2): 1, (0, 1, 2): 2})
        search = Exhaustive('td', 2, actions, gold)
        search.check(limit=3000)


if __name__ == '__main__':
    unittest.main()
