# Reachability, Rollout, or Repair? Dynamic Oracles for Constituency Parsing

Private experiment repository for canonical non-binary top-down (TD) and arity-specific bottom-up (BU) constituency parsing on PTB, CTB 5.1, and eight SPMRL treebanks. This paper uses **one seed, 1111**.

| Condition | Identifier | Implementation |
| --- | --- | --- |
| Static oracle | `static` | Runnable for TD and BU |
| Reachability | `R1` | Planned |
| Rollout | `R2` | Planned |
| Repair | `R3` | Planned |

The dynamic-oracle identifiers reserve the experiment conditions. Their algorithms and training integration remain to be implemented. An actual R1/R2/R3 launch fails before training. Dry runs display their planned configurations.

## Results

The [Penn table](results/penn-table.md) and [SPMRL table](results/spmrl-table.md) separate current ten-pass canonical experiments from earlier baselines. The earlier Penn runs used 200 iterations of 5,000 trees. The earlier SPMRL BU parser shifted completed POS preterminals and learned its lexical representations locally. Current canonical TD/BU results are pending for every corpus. Both tables have accompanying LaTeX files for copying into the manuscript. All scores are single-seed values.

Every new run receives sentence and token boundaries and predicts POS tags and constituency trees. The archived SPMRL results use these boundaries with predicted POS tags. They are kept as a prior baseline because their BU parser shifts a complete POS preterminal. The new canonical SPMRL systems use the same bare-word actions as Penn. SHIFT pushes a word. TD opens a label and then closes its children, and BU uses REDUCE(label, arity). Both parsers explicitly construct POS nodes and have a FINISH action. The local POS tagger supplies a separate stream of input features. The two [notebooks](notebooks) demonstrate these canonical algorithms.

```bash
python scripts/aggregate_results.py
```

This rebuilds the two Markdown and LaTeX tables, the score CSV, and the 80-condition experiment matrix from the archived records under `results/sources/` and completed runs under `outputs/`. The source records retain full-precision counts and the alternate archived SPMRL evaluation conditions. Pending cells have no assigned score.

## Environment

Use Python 3.10 or later, Java for the Penn CoreNLP evaluator, and a compatible CUDA-enabled PyTorch installation on the training server. Python 3.12 is suitable for the combined pipeline.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Before launching training, build EVALB using the commands in the test-scoring section. Each parser run then evaluates both test metrics automatically and the launcher updates the tables after the requested batch finishes. Use `--scorers /path/to/scorers` for an existing installation.

`vendor/stanza` contains the Stanza 1.14.0 implementation with our canonical TD and BU integration and the original Stanza license. The current launchers use ten full-data passes. SPMRL uses the bundled Python JP evaluation adapter from the earlier SPMRL pipeline.

## Data

All 30 `.mrg` files are included for private work.

```text
data/penn/PTB_3/en_ptb_{train,dev,test}.mrg
data/penn/CTB_5.1/zh_ctb_{train,dev,test}.mrg
data/spmrl/<language>/{train,dev,test}.mrg
```

SPMRL languages are Basque, French, German, Hebrew, Hungarian, Korean, Polish, and Swedish. Each uses its largest available training split. Hebrew and Swedish have only the release's Train5k split, retained under `train.mrg` for this protocol. SPMRL roots are normalized to TOP using the archived preparation rule. The [data manifest](data/manifest.json) records sources, hashes, tree counts, and actual source split names. Every source sentence retained by the existing preparation pipeline is preserved, including duplicates and short trees. Penn normalization remains in its original runner.

To regenerate the private data directory from the original local exports, choose a fresh destination.

```bash
python scripts/import_data.py --penn /path/to/penn \
  --spmrl-full /path/to/spmrl-full --spmrl-pilot /path/to/spmrl-pilot \
  --output /path/to/new-data
```

The corpora remain subject to their distribution licenses. Before making this repository public, remove the licensed data from Git history or publish a clean code-only repository.

## Static experiments

Run from the repository root. The default schedules both parsers over Penn followed by all SPMRL languages, using seed 1111. Each run completes training and development/test evaluation before the next run starts.

```bash
python run.py --device cuda:0 --install-corenlp --dry-run
python run.py --device cuda:0 --install-corenlp
```

To run the missing canonical SPMRL baselines, select SPMRL.

```bash
python run.py --datasets spmrl --systems td bu --device cuda:0 --dry-run
python run.py --datasets spmrl --systems td bu --device cuda:0
```

Select one language with `--datasets french`, or one Penn treebank with `--datasets ptb`. Use `--corenlp-home /path/to/stanford-corenlp` for an existing Penn evaluator installation. Use `--resume` for an interrupted parser run with its optimizer checkpoint, or `--evaluate-only` to regenerate exports from the development-selected model. Console logs are saved beside the seed directories.

```text
outputs/static/<td-or-bu>/<dataset>/seed_1111/
outputs/preprocessing/<spmrl-language>/seed_1111/
```

Each parser run records configuration, source and data hashes, model paths, exported trees, and scores. All new parser runs use ten full-data passes (`--epochs 10 --epoch_size 0`), hidden size 256, batch size 16, AdamW with learning rate 0.001, frozen pretrained BERT features from four layers, and pretrained word vectors. Character LMs are added where Stanza provides them. The shared settings are in [configs/experiment.json](configs/experiment.json).

The fixed language profiles are in [configs/representations.json](configs/representations.json). Penn uses `google-bert/bert-large-cased` for English and `google-bert/bert-base-chinese` for Chinese. SPMRL uses `google-bert/bert-base-multilingual-cased` for all eight languages. The same profile is used for TD, BU, and all oracle conditions within a corpus.

| Corpus or language | Character LM package |
| --- | --- |
| PTB | `1billion` |
| CTB | `gigaword` |
| Basque | Unavailable |
| French | `newswiki` |
| German | `newswiki` |
| Hebrew | `oscar` |
| Hungarian | Unavailable |
| Korean | Unavailable |
| Polish | `oscar` |
| Swedish | `conll17` |

Stanza's [1.14.0 model catalogue](https://raw.githubusercontent.com/stanfordnlp/stanza-resources/main/resources_1.14.0.json) provides no forward/backward character LMs for Basque, Hungarian, or Korean. Their profiles use BERT and pretrained word vectors. Available character and word-vector resources are downloaded on demand. Use `--resources-dir /path/to/stanza_resources` to select the cache. The representation JSON also accepts `pretrain_file`, `charlm_forward_file`, and `charlm_backward_file` for existing local files. Supply both character directions together. Use `--representations /path/to/profiles.json` to select another profile file.

SPMRL TD and BU share one seed-specific POS tagger per language, trained on the full retained training split with 5,000 updates. Its vocabulary and selected checkpoint use only training and development data. SPMRL parser checkpoints are selected by development JP-EVALB F1. Penn retains its pretrained POS retagging protocol and selects parser checkpoints by development CoreNLP F1. These POS-tagging and development-scoring choices are fixed across oracle conditions within each corpus. Both test scorers run for every corpus.

The earlier Penn checkpoints and earlier supplied-POS SPMRL checkpoints belong to prior protocols. Fresh static baselines are needed under the current configuration. The planned R1/R2/R3 conditions are documented in [oracles/README.md](oracles/README.md).

```bash
python run.py --oracle R1 --dry-run
python run.py --oracle R2 --dry-run
python run.py --oracle R3 --dry-run
```

## Test scoring

The original Penn scores, revisions, bracket counts, and file fingerprints are saved in `results/sources/penn-static.json`. The table uses rescored records under `results/sources/penn-rescored.json` when present. Those experiments used predicted POS features and canonical POS actions, then restored reference POS tags in the exported phrase-scoring trees. The saved historical exports therefore cannot measure predicted POS accuracy. The bundled Penn exporter now additionally retains the unmodified decoded tree in `predictions/test.raw.pred.mrg`. Its `test.pred.mrg` keeps the historical reference-tag convention for phrase scoring. Gold tags are restored after decoding.

SPMRL uses the same two exports. `predictions/test.raw.pred.mrg` retains the model's POS tags and constituency structure. `test.pred.mrg` restores reference tags for phrase scoring, following the Penn convention. New SPMRL manifests include POS metrics calculated from the raw predictions. Preterminal accuracy is separate from phrase-structure F1. Sentence and token boundaries are supplied throughout.

Install the pinned scorers and evaluate completed runs on every corpus.

```bash
mkdir -p scorers
git clone https://github.com/shlomihod/Evalb.git scorers/EVALB
git -C scorers/EVALB checkout 00c15be0abea14f2bff03ef2007f2e0cf6f2f5a3
make -B -C scorers/EVALB
python scripts/score_runs.py --scorers scorers
python scripts/aggregate_results.py
```

The same bundled `COLLINS.prm` distributed with JP-EVALB is used for EVALB in Penn and SPMRL. JP-EVALB runs in default alignment mode using the updated multiset matcher from the supplied SPMRL repository. It matches each repeated constituent to at most one counterpart. Its upstream revision and local changes are recorded under `support/spmrl/evaluation/UPSTREAM.json`. Both scorers must successfully evaluate every test tree. The scorer records corpus bracket totals, full-precision F1, revisions, and file fingerprints under each run's `scores/test.json`. It also reports POS F1 when raw predicted tags are available. `--datasets` and `--systems` select the same subsets as the training launcher. The table builder fills new canonical results after this scoring step.

The original full-SPMRL prediction files and training records are preserved under `artifacts/prior-spmrl-bu/`. The original Penn exports are under `artifacts/penn-static/`. To regenerate both tables with the same scorers, run the archive rescoring command, followed by aggregation.

```bash
python scripts/rescore_archives.py --scorers scorers
python scripts/aggregate_results.py
```

The archive rescorer preserves the prior SPMRL trees with their predicted POS and writes separate reference-tag scoring copies. Both historical and new table values use the same phrase-scoring convention and updated JP matcher. The earlier score records remain available for comparison.

The evaluation adapter retains its upstream provenance under `support/spmrl/evaluation/`. Raw predictions and checkpoints are stored under `outputs/` and excluded from Git. The two generated table files can be copied into the manuscript.
