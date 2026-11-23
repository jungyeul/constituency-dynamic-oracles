# Shared JP evaluation

The pipeline bundles the scoring source from these two upstream repositories.

| File | Upstream revision |
| --- | --- |
| [jp_preprocessing.py](jp_preprocessing.py) | [jungyeul/jp-preprocessing at 3ea1542](https://github.com/jungyeul/jp-preprocessing/tree/3ea15424787c5e174958fd4a858408b3212ebe9d) |
| [jp_evalb.py](jp_evalb.py) | [jungyeul/alignment-based-PARSEVAL at f82c4fc](https://github.com/jungyeul/alignment-based-PARSEVAL/tree/f82c4fc0e08fc5f597f379aeedcaee377b57495e) |

UPSTREAM.json records the source file paths, upstream SHA-256 hashes, and local changes. Evaluation reports also record the hashes of the bundled sources.

## Shared alignment

score.py builds the jp-preprocessing character, sentence, and token representations from the actual terminal sequences. It calls jp-preprocessing.evaluate once per passage. That API exposes its sentence and token groups by replacing the representation's spans. The adapter exports those same groups and passes them to jp-evalb.get_constituents_by_reindexing. Each group can cover one or several sentences or terminals on either side.

The upstream accumulation loops use lookahead to seek the next matching boundary. At sentence and token endings this can overrun the input, and it can include a subsequent correct item in a mismatch group. The bundled jp-preprocessing stops accumulation at the first shared end boundary. This retains its one-to-one match counts, original item totals, and precision/recall/F1 formulas. The regression tests cover final-token splits, sentence splits and merges, and correct items following a mismatch.

The underlying token characters must agree after whitespace removal, as required by jp-preprocessing. CoNLL-U Plus evaluation first validates predicted offsets, sentence text, token order, and coverage against the gold passage text. An insertion, omission, or changed character raises an evaluation error with the passage context. Literal bracket tokens and non-ASCII forms are passed directly to the evaluators.

## Metrics

jp-preprocessing supplies sentence and token precision, recall, and F1. Only a group containing one gold and one system item counts as a true positive for those measures.

jp-evalb supplies constituent extraction, span reindexing, and labeled bracket matching. It discards TOP and POS preterminals and removes function suffixes after hyphens. The upstream matcher used a set intersection for matched brackets while retaining duplicate entries in both denominators. That made identical gold/system trees score below 100% when labels and spans repeated. The bundled matcher uses multiset intersection, matching each constituent to at most one counterpart. Extra gold or system constituents still lower recall or precision, respectively. This correction is recorded as jp-shared-v2.

The upstream jp-evalb reports POS accuracy. The adapter extracts the terminals and tags with jp-evalb.traverse_tree, then computes aligned POS F1 on one-to-one terminal groups. A tag match contributes once, precision divides by the number of system terminals, and recall divides by the number of gold terminals. Punctuation is included.

## Training integration

The tokenizer's development evaluation uses jp-preprocessing and selects by the harmonic mean of sentence and token F1. The POS tagger's development scorer uses aligned POS F1. The constituency trainer's EvaluateParser interface uses jp-evalb labeled F1. This interface is implemented in Python. The original CoreNLP evaluator class is never instantiated by these training paths.

## Verify

From the repository root, run:

    python -m unittest discover -s tests -v
