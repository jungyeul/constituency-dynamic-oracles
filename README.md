# Reachability, Rollout, or Repair? Dynamic Oracles for Constituency Parsing

Reproduce Static, Reachability (R1), Rollout (R2), and Repair (R3), in that order, with **canonical paired-input top-down (TD)** and **arity-specific bottom-up (BU)** parsing on eight full-data SPMRL treebanks. No licensed trees, fitted models, predictions, result tables, or machine schedules are distributed.

## Protocol

Use **seed 1111 and exactly ten complete parser passes**, with supplied sentence/token boundaries. One separately trained Stanza XPOS tagger per language supplies frozen train/dev/test predictions shared across both parsers and every oracle. Training tags are in-sample predictions of the final full-training tagger, with gold POS masked at inference. POS uses its independent 50,000-update stopping schedule.

Both parsers shift complete `(word, predicted POS)` preterminals and predict phrases only. BU uses observed label--arity reductions and completes at its root reduction. TD uses phrase openings, SHIFT, marker-based REDUCE, and explicit FINISH. The executable notebooks use these same implementations. The [notebook guide](notebooks/README.md) walks through static BU/TD, R1 reachability, R2 rollout, and R3 repair with dataset-free examples for both traversals.

Static teacher-forces throughout. R1--R3 share one teacher-forcing pass followed by nine passes with probability 0.5 of executing the best legal, completable model action. All conditions learn one deterministic target using mean action cross-entropy, and share resources, architecture, AdamW settings, batches, guards, seed, and greedy test decoder. Each condition learns its own parser and LoRA adapters. The transformer base is frozen BF16; trainable parameters are FP32. Numerical recovery retries non-finite decoder computations without dropping examples or changing one oracle's settings.

Development selection uses the earliest best **JP-EVALB phrase F1**. Primary test evaluation uses **EVALB_SPMRL with spmrl.prm**. Reference POS is restored only in a separate post-decoding phrase-scoring copy; raw outputs retain predicted POS. Optional auxiliary EVALB/JP-EVALB scores do not reselect checkpoints.

Exact resource identifiers/revisions, dimensions, LoRA settings, schedules, and oracle budgets are in [configs/experiment.json](configs/experiment.json). See [oracle definitions](oracles/README.md), [R2 details](oracles/R2.md), and [R3 details](oracles/R3.md).

## Prepare and run

The recorded environment uses Python 3.12 and PyTorch 2.6.0 with CUDA 12.4. Install the appropriate PyTorch build, then:

```bash
python -m pip install -r requirements.txt
python scripts/import_data.py --source /path/to/licensed/SPMRL --output data/spmrl
python run.py --stage resources
python run.py --stage pos --device cuda:0
for oracle in static R1 R2 R3; do
  python run.py --oracle "$oracle" --stage parse --systems bu td --device cuda:0
done
```

The importer accepts the released `LANGUAGE_SPMRL/gold/ptb/SPLIT/*.ptb` layout or `LANGUAGE/{train,dev,test}.mrg`, selects full training (largest available Train5k for Hebrew/Swedish), normalizes the outer wrapper to TOP, and verifies all 24 prepared files against `data/manifest.json`. No treebank text is tracked. See [data preparation](data/README.md).

The primary scorer compiles automatically from the bundled pinned C source. `--dry-run` prints commands without downloading or training. `--datasets basque` selects one language; the default is all eight. `--data`, `--resources`, and `--output` relocate inputs/assets/runs. Completed tags are reused; compatible parser checkpoints retain optimizer/RNG state. These are sequential reproduction commands with no prescribed machine schedule.

Outputs are `outputs/pretrained/shared_pos/LANGUAGE/1111/` and `outputs/pretrained/ORACLE/SYSTEM/LANGUAGE/seed_1111/`. Each parser directory contains models, raw/scoring predictions, training records, and `scores/evalb_spmrl.json`. Re-score or generate a local summary with:

```bash
python scripts/score_spmrl.py --oracle R1 --runs outputs/pretrained
python scripts/aggregate_oracles.py --runs outputs/pretrained
```

Optional auxiliary scoring requires the separately pinned EVALB source:

```bash
git clone https://github.com/shlomihod/Evalb.git scorers/EVALB
git -C scorers/EVALB checkout 00c15be0abea14f2bff03ef2007f2e0cf6f2f5a3
python scripts/build_evalb.py
python scripts/score_runs.py --oracle R1 --runs outputs/pretrained
```

## Validate and analyze

```bash
python -m unittest discover -s tests -v
python -m pip install -r analysis/requirements.txt
```

Tests cover paired transitions/POS preservation, chart/exhaustive agreement, rollout equivalence and inference isolation, repair validity, numerical recovery, and statistical aggregation. The licensed-corpus replay test skips explicitly when data are absent. Notebooks contain no saved execution outputs.

[Analysis commands](analysis/README.md) reproduce bootstrap tests, matched regret/continuation-gap audits, full-training repair coverage, forward-only timing, and Berkeley structural analysis/figures. All generated outputs remain ignored. Analyses start no training.

The vendored Stanza runtime preserves the parser/evaluator modifications used by the experiments. Required third-party licenses and immutable resource identifiers remain intact.
