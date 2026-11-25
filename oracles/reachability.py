"""R1 minimum reachable labeled-span multiset loss.

The chart operates on the actual action inventory and unary/open limits.  It
does not run the neural parser or sample completions.  Labels are the original
phrase labels (including function tags); POS and the outer root are excluded.
The external test scorers retain their existing normalization conventions.
"""
from collections import Counter
import ctypes
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import subprocess
import tempfile

INF = 1_000_000_000
_LIBRARY = None


def library():
    global _LIBRARY
    if _LIBRARY is None:
        source = Path(__file__).with_name('reachability.cpp')
        key = hashlib.sha256(source.read_bytes()).hexdigest()[:20]
        folder = Path(os.environ.get('STANZA_ORACLE_BUILD',
                                     str(Path(tempfile.gettempdir()) / 'stanza-r1')))
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / ('reachability-' + key + '.so')
        if not target.exists():
            temporary = target.with_name(target.name + '.' + str(os.getpid()))
            subprocess.run([os.environ.get('CXX', 'c++'), '-O3', '-std=c++17',
                            '-shared', '-fPIC', str(source), '-o', str(temporary)], check=True)
            os.replace(temporary, target)
        _LIBRARY = ctypes.CDLL(str(target))
        _LIBRARY.r1_query.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int,
                                     ctypes.POINTER(ctypes.c_int)]
        _LIBRARY.r1_query.restype = ctypes.c_int
    return _LIBRARY


@dataclass(frozen=True)
class Action:
    """kind: 0 shift, 1 BU reduce, 2 TD open, 3 TD reduce, 4 finish."""
    kind: int
    label: int = -1
    arity: int = 0
    root: bool = False


class Problem:
    """Integer-only interface used by both Stanza and exhaustive validation.

    Gold and built counters have keys (label_id, start, exclusive_end).
    BU atoms are (start, end, consecutive_unary_links); all consumed stack
    trees precede unread preterminals. TD frames are (label_id, left, children).
    """
    def __init__(self, system, n, actions, gold, unary_limit=4):
        self.system, self.n, self.actions = system, n, tuple(actions)
        self.gold, self.unary_limit = Counter(gold), unary_limit

    def query(self, q, built=None, atoms=(), stack_size=0, frames=(), finished=False):
        built = Counter() if built is None else built
        baseline = sum(self.gold.values()) + sum(built.values()) - 2 * sum((self.gold & built).values())
        if finished:
            return baseline, None
        remaining = self.gold - built
        data = [0 if self.system == 'bu' else 1, self.n, q, self.unary_limit,
                baseline, len(self.actions), len(remaining), stack_size,
                len(atoms), len(frames)]
        for action in self.actions:
            data.extend((action.kind, action.label, action.arity, int(action.root)))
        for (label, start, end), count in remaining.items():
            data.extend((label, start, end, count))
        for atom in atoms:
            data.extend(atom)
        for frame in frames:
            data.extend(frame)
        array = (ctypes.c_int * len(data))(*data)
        result = (ctypes.c_int * 2)()
        error = library().r1_query(array, len(data), result)
        if error:
            raise RuntimeError(f'R1 chart error {error}')
        loss, action = result
        if loss >= INF:
            return math.inf, None
        return loss, action if action >= 0 else None


class ReachabilityOracle:
    """Stanza adapter. A best completion supplies one optimal target action.

    ``optimal_actions`` can enumerate the entire minimum-cost set for audits;
    training uses a deterministic witness to preserve single-target CE.
    """
    def __init__(self, model, gold):
        from stanza.models.constituency.parse_transitions import Shift, Reduce
        from stanza.models.constituency.canonical_top_down import (
            CanonicalNT, CanonicalShift, CanonicalReduce, CanonicalFinish)
        self.model = model
        self.labels = {}
        self.cache = {}
        def label(value):
            return self.labels.setdefault(value, len(self.labels))
        self.label = label
        actions = []
        for transition in model.transitions:
            if isinstance(transition, (Shift, CanonicalShift)):
                actions.append(Action(0))
            elif isinstance(transition, Reduce):
                value = transition.label[0]
                actions.append(Action(1, label(value), transition.arity, value in model.root_labels))
            elif isinstance(transition, CanonicalNT):
                value = transition.label[0]
                actions.append(Action(2, label(value), root=value in model.root_labels))
            elif isinstance(transition, CanonicalReduce):
                actions.append(Action(3))
            elif isinstance(transition, CanonicalFinish):
                actions.append(Action(4))
            else:
                raise ValueError(f'Unsupported R1 transition {transition}')
        self.system = 'bu' if any(a.kind == 1 for a in actions) else 'td'
        size, _, spans = self.tree_info(gold)
        self.problem = Problem(self.system, size, actions, Counter(spans), model.unary_limit)

    def tree_info(self, tree):
        """Cache immutable subtree summaries, using relative token offsets."""
        key = id(tree)
        if key in self.cache:
            return self.cache[key]
        if tree.is_preterminal():
            result = (1, 1, ())
        elif tree.is_leaf():
            raise ValueError('R1 paired inputs must contain preterminals')
        else:
            size, spans = 0, []
            height = 0
            for child in tree.children:
                length, child_height, child_spans = self.tree_info(child)
                spans.extend((lab, start + size, end + size) for lab, start, end in child_spans)
                size += length
                height = child_height + 1 if len(tree.children) == 1 else 0
            if tree.label not in self.model.root_labels:
                spans.append((self.label(tree.label), 0, size))
            result = (size, height, tuple(spans))
        # Retain the tree too: object ids must not be recycled within a query batch.
        self.cache[key] = result
        self.cache[('tree', key)] = tree
        return result

    def structural(self, state):
        from stanza.models.constituency.parse_transitions import Dummy
        q, cursor, built, atoms, frames = state.word_position, 0, Counter(), [], []
        for item in state.all_constituents(self.model):
            if isinstance(item, Dummy):
                frames.append([self.label(item.label[0]), cursor, 0])
                continue
            size, height, spans = self.tree_info(item)
            built.update((lab, start + cursor, end + cursor) for lab, start, end in spans)
            atoms.append((cursor, cursor + size, height))
            cursor += size
            if frames:
                frames[-1][2] += 1
        if cursor != q:
            raise ValueError('R1 frontier does not match consumed token count')
        stack_size = len(atoms)
        atoms.extend((i, i + 1, 1) for i in range(q, state.sentence_length))
        return dict(q=q, built=built, atoms=atoms if self.system == 'bu' else (),
                    stack_size=stack_size, frames=frames,
                    finished=state.finished(self.model))

    def query(self, state):
        loss, index = self.problem.query(**self.structural(state))
        action = None if index is None else self.model.transitions[index]
        if action is not None and not action.is_legal(state, self.model):
            raise RuntimeError(f'R1 chart returned an illegal action: {action}')
        return loss, action

    def optimal_actions(self, state, structural_model):
        """Audit interface, using a non-neural model with identical guards."""
        loss, _ = self.query(state)
        if not math.isfinite(loss):
            return []
        answer = []
        for action in self.model.transitions:
            if action.is_legal(state, structural_model):
                child = structural_model.bulk_apply([state], [action], fail=True)[0]
                if self.query(child)[0] == loss:
                    answer.append(action)
        return answer
