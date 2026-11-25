"""R1 minimum reachable labeled-span multiset loss.

The chart operates on the actual action inventory and unary/open limits.  It
does not run the neural parser or sample completions.  Labels are the original
phrase labels (including function tags); POS and the outer root are excluded.
The external test scorers retain their existing normalization conventions.
"""
from collections import Counter
from .structure import Action, ConstituentContext
import ctypes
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


class ReachabilityOracle(ConstituentContext):
    """Stanza adapter. A best completion supplies one optimal target action.

    ``optimal_actions`` can enumerate the entire minimum-cost set for audits;
    training uses a deterministic witness to preserve single-target CE.
    """
    def __init__(self, model, gold):
        super().__init__(model, gold)
        self.problem = Problem(self.system, self.n, self.actions, self.gold, model.unary_limit)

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
