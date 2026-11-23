"""Read and write the joint SPMRL constituency format."""
from dataclasses import dataclass
from itertools import groupby

from stanza.models.constituency.parse_tree import Tree

LANGUAGES = dict(basque="eu", french="fr", german="de", hebrew="he",
                 hungarian="hu", korean="ko", polish="pl", swedish="sv")
TRAIN_SPLITS = ("train5k", "train")
EVAL_SPLITS = ("dev", "test")
COLUMNS = "ID FORM LEMMA UPOS XPOS FEATS HEAD DEPREL DEPS MISC CONST:OPEN CONST:CLOSE"
HEADER = f"# global.columns = {COLUMNS}"
PTB_ROOTS = {"TOP", "ROOT", "VROOT"}


@dataclass
class Sentence:
    document: str
    ident: str
    text: str
    rows: list

    @property
    def words(self):
        return [row[1] for row in self.rows]

    @property
    def spans(self):
        return [tuple(int(misc(row)[key]) for key in ("StartChar", "EndChar"))
                for row in self.rows]

    @property
    def tags(self):
        return [row[10].split()[-1][1:] for row in self.rows]

    def tree(self):
        stack = []
        complete = None
        for row in self.rows:
            labels = row[10].split()
            if not labels or any(not part.startswith("(") or len(part) < 2 for part in labels):
                raise ValueError(f"Invalid opening brackets in {self.ident}")
            if not row[11] or set(row[11]) != {")"}:
                raise ValueError(f"Invalid closing brackets in {self.ident}")
            if complete is not None:
                raise ValueError(f"Unattached terminal in {self.ident}")
            stack.extend((part[1:], []) for part in labels)
            stack[-1][1].append(Tree(row[1]))
            for _ in row[11]:
                if not stack or complete is not None:
                    raise ValueError(f"Unbalanced brackets in {self.ident}")
                label, children = stack.pop()
                node = Tree(label, children)
                if stack:
                    stack[-1][1].append(node)
                else:
                    complete = node
        if stack or complete is None or not complete.all_leaves_are_preterminals():
            raise ValueError(f"Invalid constituency tree in {self.ident}")
        return complete


def misc(row):
    return dict(field.split("=", 1) for field in row[9].split("|") if "=" in field)


def read_sentences(path):
    """Yield sentence records, retaining each original passage ID."""
    document = ""
    sent_id = None
    text = None
    rows = []
    with path.open(encoding="utf-8") as source:
        if source.readline().rstrip("\n\r") != HEADER:
            raise ValueError(f"Unexpected CoNLL-U Plus schema in {path}")
        for line in source:
            line = line.rstrip("\n\r")
            if line.startswith("# newdoc id = "):
                document = line.split(" = ", 1)[1]
            elif line.startswith("# sent_id = "):
                sent_id = line.split(" = ", 1)[1]
            elif line.startswith("# text = "):
                text = line.split(" = ", 1)[1]
            elif line and not line.startswith("#"):
                row = line.split("\t")
                if len(row) != 12 or row[0] != str(len(rows) + 1):
                    raise ValueError(f"Expected 12 fields and sequential integer IDs in {path}, {sent_id}")
                rows.append(row)
            elif not line and rows:
                if not document or not sent_id or text is None:
                    raise ValueError(f"Missing passage or sentence metadata in {path}")
                yield Sentence(document, sent_id, text, rows)
                sent_id, text, rows = None, None, []
    if rows:
        if not document or not sent_id or text is None:
            raise ValueError(f"Missing passage or sentence metadata in {path}")
        yield Sentence(document, sent_id, text, rows)


def read_passages(path):
    for document, records in groupby(read_sentences(path), key=lambda sent: sent.document):
        yield document, list(records)


def passage_input(sentences):
    text = " ".join(sentence.text for sentence in sentences)
    labels = ["0"] * len(text)
    last_end = 0
    for sentence in sentences:
        for token, ((start, end), word) in enumerate(zip(sentence.spans, sentence.words, strict=True), 1):
            if not (last_end <= start < end <= len(text)) or text[start:end] != word:
                raise ValueError(f"Invalid token offsets in {sentence.ident}, token {token}")
            if text[last_end:start].strip():
                raise ValueError(f"Uncovered text in {sentence.ident}, token {token}")
            labels[end - 1] = "2" if token == len(sentence.rows) else "1"
            last_end = end
    if text[last_end:].strip():
        raise ValueError(f"Uncovered passage text in {sentences[-1].ident}")
    return text, "".join(labels)


def normalize_root(tree):
    root = tree
    if root.label == "SPMRLROOT" and len(root.children) == 1 and root.children[0].label in PTB_ROOTS:
        root = root.children[0]
    return Tree("TOP", root.children)


def tree_brackets(tree):
    """List the opening labels and closing bracket counts by terminal."""
    rows = []
    pending = []

    def visit(node):
        pending.append("(" + node.label)
        if node.is_preterminal():
            rows.append([" ".join(pending), 0])
            pending.clear()
        else:
            if node.is_leaf():
                raise ValueError("Bare terminal in constituency tree")
            for child in node.children:
                visit(child)
        rows[-1][1] += 1

    visit(tree)
    return [(opens, ")" * closes) for opens, closes in rows]


def write_predictions(output, document_id, text, sentences, first_id, mrg):
    output.write(f"# newdoc id = {document_id}\n")
    for index, (sentence, spans) in enumerate(sentences, first_id):
        tree = sentence.constituency
        if tree is None or tree.leaf_labels() != [word.text for word in sentence.words]:
            raise ValueError(f"Missing or unaligned parse in passage {document_id}, sentence {index}")
        if len(tree) != len(spans) or any(
                start is None or end is None or not 0 <= start < end <= len(text) for start, end in spans):
            raise ValueError(f"Invalid terminal offsets in passage {document_id}, sentence {index}")
        start, end = spans[0][0], spans[-1][1]
        output.write(f"# sent_id = {document_id}-{index:05d}\n# text = {text[start:end]}\n")
        words = [text[start:end] for start, end in spans]
        if any(not word or "\t" in word for word in words):
            raise ValueError(f"Empty token or tab in token in {document_id}, sentence {index}")
        evaluation_tree = tree.replace_words(words)
        for token_id, (word, (start, end), (opens, closes), pt) in enumerate(
                zip(words, spans, tree_brackets(evaluation_tree), evaluation_tree.yield_preterminals(), strict=True), 1):
            tag = pt.label
            if not tag or tag == "_":
                raise ValueError(f"Missing predicted POS tag in passage {document_id}, sentence {index}")
            fields = [str(token_id), word, "_", "_", tag, "_", "_", "_", "_",
                      f"StartChar={start}|EndChar={end}", opens, closes]
            if token_id < len(spans) and end == spans[token_id][0]:
                fields[9] += "|SpaceAfter=No"
            output.write("\t".join(fields) + "\n")
        output.write("\n")
        mrg.write(str(evaluation_tree) + "\n")
