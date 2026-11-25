"""Shared paired-parser structure and completion guards; no oracle values."""
from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class Action:
    """kind: 0 shift, 1 BU reduce, 2 TD open, 3 TD reduce, 4 finish."""
    kind: int
    label: int = -1
    arity: int = 0
    root: bool = False


def phrase_counts(tree, root_labels):
    counts = Counter()
    def visit(node, left):
        if node.is_preterminal():
            return left + 1
        if node.is_leaf():
            raise ValueError('Expected complete POS-tagged preterminals')
        right = left
        for child in node.children:
            right = visit(child, right)
        if node.label not in root_labels:
            counts[node.label, left, right] += 1
        return right
    visit(tree, 0)
    return counts


def tree_loss(tree, gold_counts, root_labels):
    predicted = phrase_counts(tree, root_labels)
    return sum((gold_counts - predicted).values()) + sum((predicted - gold_counts).values())


class ConstituentContext:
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
                raise ValueError(f'Unsupported paired-parser transition {transition}')
        self.system = 'bu' if any(a.kind == 1 for a in actions) else 'td'
        size, _, spans = self.tree_info(gold)
        self.n, self.actions, self.gold = size, tuple(actions), Counter(spans)
        self.raw_gold = phrase_counts(gold, model.root_labels)

    def tree_info(self, tree):
        """Cache immutable subtree summaries, using relative token offsets."""
        key = id(tree)
        if key in self.cache:
            return self.cache[key]
        if tree.is_preterminal():
            result = (1, 1, ())
        elif tree.is_leaf():
            raise ValueError('Paired inputs must contain preterminals')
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
            raise ValueError('Parser frontier does not match consumed token count')
        stack_size = len(atoms)
        atoms.extend((i, i + 1, 1) for i in range(q, state.sentence_length))
        return dict(q=q, built=built, atoms=atoms if self.system == 'bu' else (),
                    stack_size=stack_size, frames=frames,
                    finished=state.finished(self.model))


class CompletionGuard:
    """Inventory viability shared by exploration and rollout, not gold loss."""
    def __init__(self, actions, nmax):
        self.actions = actions
        self.bu = any(a.kind == 1 for a in actions)
        steps = sorted({a.arity - 1 for a in actions if a.kind == 1 and not a.root and a.arity > 1})
        roots = {a.arity for a in actions if a.kind == 1 and a.root}
        self.distance = [1 if i in roots else float('inf') for i in range(nmax + 1)]
        for count in range(1, nmax + 1):
            for step in steps:
                if count >= step + 1:
                    self.distance[count] = min(self.distance[count], 1 + self.distance[count - step])

    def allows(self, state, action_index):
        if not self.bu:
            return True
        action = self.actions[action_index]
        count = state.num_constituents() + state.sentence_length - state.word_position
        return (action.kind != 1 or action.root
                or self.distance[count - action.arity + 1] < float('inf'))


def transition_budget(state, model):
    """The unchanged BaseModel.bulk_apply inference guard."""
    from stanza.models.constituency.canonical_top_down import transition_limit
    from stanza.models.constituency.parse_transitions import TransitionScheme
    if model.transition_scheme == TransitionScheme.CANONICAL_PAIRED_TOP_DOWN:
        extra = transition_limit(state.sentence_length, model.unary_limit)
    elif model.transition_scheme == TransitionScheme.BOTTOM_UP:
        extra = (2 * state.sentence_length + 1) * (model.unary_limit + 3)
    else:
        raise ValueError('Only paired canonical TD and BU are supported')
    return max(len(state.word_queue) * 20, extra)


def simple_copy(state, model):
    """Copy structure/history into the actual non-neural transition engine."""
    from stanza.models.constituency.base_model import SimpleModel
    from stanza.models.constituency.tree_stack import TreeStack
    simple = SimpleModel(model.transition_scheme, model.unary_limit,
                         reverse_sentence=False, root_labels=model.root_labels)
    simple.args = getattr(model, 'args', {})
    if hasattr(model, 'tags'):
        simple.tags = model.tags
    simple.transitions = model.transitions
    words = [model.get_word(state.get_word(i)) for i in range(state.sentence_length)]
    copy = simple.initial_state_from_preterminals([words], [None], [None])[0]
    constituents = TreeStack(value=None, parent=None, length=1)
    for item in state.all_constituents(model):
        constituents = constituents.push(item)
    history = TreeStack(value=None, parent=None, length=1)
    for action in state.all_transitions(model):
        history = history.push(action)
    return simple, copy._replace(word_position=state.word_position, num_opens=state.num_opens,
                                constituents=constituents, transitions=history)


def structural_key(state, model):
    return (state.word_position, state.num_opens, state.num_transitions,
            tuple(str(x) for x in state.all_constituents(model)),
            repr(model.get_top_transition(state.transitions)) if not state.empty_transitions() else None)


def structural_completion(state, model, actions, guard):
    """A gold-independent explicit completion, returning its actions and tree."""
    simple, current = simple_copy(state, model)
    limit = transition_budget(current, simple)
    sequence = []
    while not current.finished(simple):
        if current.num_transitions >= limit:
            raise RuntimeError('Structural completion exceeded the unchanged transition guard')
        legal = [i for i, action in enumerate(simple.transitions)
                 if action.is_legal(current, simple) and guard.allows(current, i)]
        if not legal:
            raise RuntimeError('No legal structural completion')
        shifts = [i for i in legal if actions[i].kind == 0]
        if shifts:
            chosen = shifts[0]
        elif guard.bu:
            count = current.num_constituents()
            chosen = next((i for i in legal if actions[i].kind == 1 and actions[i].root), None)
            if chosen is None:
                chosen = next((i for i in legal if actions[i].kind == 1 and actions[i].arity > 1
                               and guard.distance[count - actions[i].arity + 1] + 1
                               == guard.distance[count]), None)
            if chosen is None:
                raise RuntimeError('BU shortest completion is unavailable')
        else:
            chosen = min(legal, key=lambda i: ({4: 0, 3: 1, 2: 2}.get(actions[i].kind, 3), i))
        action = simple.transitions[chosen]
        sequence.append(action)
        current = simple.bulk_apply([current], [action], fail=True)[0]
    return tuple(sequence), current.get_tree(simple)

