"""Evaluate with jp-preprocessing and jp-evalb using one shared alignment."""
from collections import Counter
from contextlib import nullcontext
from itertools import zip_longest
import hashlib
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from nltk.tree import Tree as NltkTree

from evaluation import jp_evalb, jp_preprocessing
from spmrl_data import normalize_root, passage_input, read_passages

METRICS = ("sentence", "token", "pos", "constituency")
EVALUATOR_VERSION = "jp-shared-v2"
EVALUATORS = {"sentence": "jp-preprocessing", "token": "jp-preprocessing",
              "pos": "jp-evalb (aligned POS F1)", "constituency": "jp-evalb"}
jp_evalb.PARAMS = jp_evalb.PRMDict()
logger = logging.getLogger("stanza")


def evaluation_metadata():
    root = Path(__file__).resolve().parent / "evaluation"
    sources = json.loads((root / "UPSTREAM.json").read_text(encoding="utf-8"))
    for filename, source in sources.items():
        source["bundled_sha256"] = hashlib.sha256((root / filename).read_bytes()).hexdigest()
    return {"protocol": EVALUATOR_VERSION, "sources": sources}


def metric(gold, system, matched, evaluator):
    return {
        "gold": gold, "system": system, "matched": matched,
        "precision": matched / system if system else 0.0,
        "recall": matched / gold if gold else 0.0,
        "f1": 2 * matched / (gold + system) if gold + system else 0.0,
        "evaluator": evaluator,
    }


def representation(sentences):
    """Construct the jp-preprocessing representation, retaining atomic terminals."""
    result = SimpleNamespace(characters=[], sentences=[], tokens=[])
    for words in sentences:
        if not words:
            raise ValueError("An evaluation sentence must contain terminals")
        start = len(result.characters)
        for word in words:
            characters = "".join(word.split())
            if not characters:
                raise ValueError("An evaluation terminal must contain non-whitespace text")
            token_start = len(result.characters)
            result.characters.extend(characters)
            result.tokens.append(SimpleNamespace(start=token_start, end=len(result.characters)))
        result.sentences.append(SimpleNamespace(start=start, end=len(result.characters)))
    return result


def aligned_ranges(gold, system):
    gold_index = system_index = 0
    ranges = []
    for gold_span, system_span in zip(gold, system, strict=True):
        if (gold_span.start, gold_span.end) != (system_span.start, system_span.end):
            raise ValueError("JP alignment returned inconsistent character spans")
        gold_end = gold_index + getattr(gold_span, "align_count", 1)
        system_end = system_index + getattr(system_span, "align_count", 1)
        ranges.append({"gold": [gold_index, gold_end], "system": [system_index, system_end],
                       "characters": [gold_span.start, gold_span.end]})
        gold_index, system_index = gold_end, system_end
    return ranges


def preprocess(gold_words, system_words):
    gold, system = representation(gold_words), representation(system_words)
    # The native JP API replaces the spans with the aligned sentence/token groups.
    scores = jp_preprocessing.evaluate(gold, system)
    alignment = {
        "coordinate_system": "non-whitespace character offsets",
        "sentences": aligned_ranges(gold.sentences, system.sentences),
        "tokens": aligned_ranges(gold.tokens, system.tokens),
    }
    results = {}
    for name, native in (("sentence", scores["Sentences"]), ("token", scores["Tokens"])):
        results[name] = metric(native.gold_total, native.system_total, native.correct, "jp-preprocessing")
    return results, alignment


def nltk_tree(tree):
    """Convert Stanza trees directly so literal bracket tokens stay literal."""
    if tree.is_leaf():
        return tree.label
    return NltkTree(tree.label, [nltk_tree(child) for child in tree.children])


def tag_metric(gold_tags, system_tags, alignment):
    matched = 0
    for group in alignment["tokens"]:
        gi, ge = group["gold"]
        si, se = group["system"]
        if ge - gi == se - si == 1 and gold_tags[gi] == system_tags[si]:
            matched += 1
    return metric(len(gold_tags), len(system_tags), matched, "jp-evalb (aligned POS F1)")


def tree_metrics(gold_trees, system_trees, alignment):
    gold = [nltk_tree(normalize_root(tree)) for tree in gold_trees]
    system = [nltk_tree(normalize_root(tree)) for tree in system_trees]
    gold_tags = [tag for tree in gold for tag, _ in jp_evalb.traverse_tree(tree)]
    system_tags = [tag for tree in system for tag, _ in jp_evalb.traverse_tree(tree)]
    gold_words = [word for tree in gold for word in tree.leaves()]
    system_words = [word for tree in system for word in tree.leaves()]
    matched = gold_total = system_total = token_index = 0
    group_f1 = []
    for sentences in alignment["sentences"]:
        gi, ge = sentences["gold"]
        si, se = sentences["system"]
        gold_merged = jp_evalb.merging_trees([gold[gi:ge]])[0]
        system_merged = jp_evalb.merging_trees([system[si:se]])[0]
        gold_aligned, system_aligned = [], []
        while token_index < len(alignment["tokens"]):
            group = alignment["tokens"][token_index]
            if group["characters"][0] >= sentences["characters"][1]:
                break
            g_start, g_end = group["gold"]
            s_start, s_end = group["system"]
            g_words, s_words = gold_words[g_start:g_end], system_words[s_start:s_end]
            gold_aligned.append(g_words[0] if len(g_words) == 1 else g_words)
            system_aligned.append(s_words[0] if len(s_words) == 1 else s_words)
            token_index += 1
        _, _, system_constituents, gold_constituents = jp_evalb.get_constituents_by_reindexing(
            [system_merged], [gold_merged], [system_aligned], [gold_aligned])
        gold_brackets, system_brackets = gold_constituents[0], system_constituents[0]
        count, _ = jp_evalb.cal_bracket(system_brackets, gold_brackets)
        group = metric(len(gold_brackets), len(system_brackets), count, "jp-evalb")
        group_f1.append(group["f1"])
        matched += count
        gold_total += len(gold_brackets)
        system_total += len(system_brackets)
    return {"pos": tag_metric(gold_tags, system_tags, alignment),
            "constituency": metric(gold_total, system_total, matched, "jp-evalb")}, group_f1


def score_trees(gold_trees, system_trees):
    scores, alignment = preprocess([tree.leaf_labels() for tree in gold_trees],
                                  [tree.leaf_labels() for tree in system_trees])
    tree_scores, group_f1 = tree_metrics(gold_trees, system_trees, alignment)
    scores.update(tree_scores)
    return scores, alignment, group_f1


def score_files(gold_path, system_path, alignment_path=None):
    totals = {name: Counter(gold=0, system=0, matched=0) for name in METRICS}
    if alignment_path is not None:
        alignment_path = Path(alignment_path)
        alignment_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="jp-alignment-", dir=alignment_path.parent if alignment_path is not None else None) as directory:
        trace_path = Path(directory) / "alignment.jsonl"
        trace_context = trace_path.open("w", encoding="utf-8") if alignment_path is not None else nullcontext()
        with trace_context as trace:
            for gold_record, system_record in zip_longest(read_passages(gold_path), read_passages(system_path)):
                if gold_record is None or system_record is None or gold_record[0] != system_record[0]:
                    raise ValueError("Gold and predicted passage IDs differ")
                document, gold = gold_record
                system = system_record[1]
                gold_text, _ = passage_input(gold)
                last_end = 0
                for sentence in system:
                    spans = sentence.spans
                    if gold_text[spans[0][0]:spans[-1][1]] != sentence.text:
                        raise ValueError(f"Prediction sentence text differs in passage {document}")
                    for (start, end), word in zip(spans, sentence.words, strict=True):
                        if not last_end <= start < end <= len(gold_text) or gold_text[start:end] != word:
                            raise ValueError(f"Invalid prediction offsets in passage {document}")
                        if gold_text[last_end:start].strip():
                            raise ValueError(f"Prediction omitted text in passage {document}")
                        last_end = end
                if gold_text[last_end:].strip():
                    raise ValueError(f"Prediction omitted the end of passage {document}")
                scores, alignment, _ = score_trees([sentence.tree() for sentence in gold],
                                                   [sentence.tree() for sentence in system])
                if trace is not None:
                    trace.write(json.dumps({"document": document, **alignment}, ensure_ascii=False) + "\n")
                for name in METRICS:
                    totals[name].update({key: scores[name][key] for key in ("gold", "system", "matched")})
        if alignment_path is not None:
            trace_path.replace(alignment_path)
    return {name: metric(**counts, evaluator=EVALUATORS[name]) for name, counts in totals.items()}


def tokenizer_score(args, trainer, batches, vocab, mwt_dict):
    from stanza.models.tokenization.utils import output_predictions

    _, _, _, predictions = output_predictions(args["conll_file"], trainer, batches, vocab,
                                              mwt_dict, args["max_seqlen"])
    gold_sentences = []
    for paragraph in batches.data:
        words, token = [], []
        for character, label in paragraph:
            token.append(character)
            if label:
                word = vocab.normalize_token("".join(token))
                if word:
                    words.append(word)
                token = []
                if label in (2, 4) and words:
                    gold_sentences.append(words)
                    words = []
        if "".join(token).strip():
            raise ValueError("Gold tokenizer labels omit a terminal boundary")
        if words:
            gold_sentences.append(words)
    system_sentences = [[word["text"] for word in sentence] for sentence in predictions]
    scores, _ = preprocess(gold_sentences, system_sentences)
    sentence_f1, token_f1 = scores["sentence"]["f1"], scores["token"]["f1"]
    logger.info("JP development sentence F1 = %.2f, token F1 = %.2f", sentence_f1 * 100, token_f1 * 100)
    return 2 * sentence_f1 * token_f1 / (sentence_f1 + token_f1) if sentence_f1 + token_f1 else 0.0


def pos_score(system_file, gold_file, verbose=True, eval_type="XPOS"):
    def read_columns(source):
        text = source.read() if hasattr(source, "read") else Path(source).read_text(encoding="utf-8")
        sentences, rows = [], []
        for line in text.splitlines():
            if not line.strip():
                if rows:
                    sentences.append(rows)
                    rows = []
            elif not line.startswith("#"):
                fields = line.split("\t")
                if fields[0].isdigit():
                    if len(fields) != 10:
                        raise ValueError("POS evaluation expects ten-column CoNLL-U")
                    rows.append(fields)
        if rows:
            sentences.append(rows)
        return sentences

    columns = {"XPOS": (4,), "UPOS": (3,), "UFeats": (5,), "AllTags": (3, 4, 5)}
    if eval_type not in columns:
        raise ValueError(f"Unknown POS score {eval_type!r}")
    gold, system = read_columns(gold_file), read_columns(system_file)
    _, alignment = preprocess([[word[1] for word in sent] for sent in gold],
                              [[word[1] for word in sent] for sent in system])
    gold_tags = [tuple(word[index] for index in columns[eval_type])
                 for sentence in gold for word in sentence]
    system_tags = [tuple(word[index] for index in columns[eval_type])
                   for sentence in system for word in sentence]
    result = tag_metric(gold_tags, system_tags, alignment)
    if verbose:
        logger.info("JP development %s F1 = %.2f", eval_type, result["f1"] * 100)
    return result["precision"], result["recall"], result["f1"]


class DevEvaluator:
    """jp-evalb interface for Stanza checkpoint selection, implemented in Python."""

    def __init__(self, kbest=None):
        if kbest is not None:
            raise ValueError("The SPMRL baseline uses greedy decoding")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def process(self, results):
        gold = [result.gold for result in results]
        system = [result.predictions[0].tree for result in results]
        if any(g.leaf_labels() != s.leaf_labels() for g, s in zip(gold, system, strict=True)):
            raise ValueError("Dev checkpoint selection requires the gold terminal sequence")
        scores, _, per_tree = score_trees(gold, system)
        logger.info("JP development constituency F1 = %.2f", scores["constituency"]["f1"] * 100)
        return SimpleNamespace(f1=100 * scores["constituency"]["f1"],
                               treeF1=[100 * value for value in per_tree], HasField=lambda name: False)
