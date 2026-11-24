# Reachability, Rollout, or Repair? Dynamic Oracles for Constituency Parsing

Canonical top-down (TD) and bottom-up (BU) constituency parsers share a Stanza implementation, architecture, data preparation, and optimization protocol. Experiments use the full SPMRL training condition for eight languages and seed **1111**. Sentence and token boundaries are supplied; POS and phrase labels are predicted by parser actions.

| Oracle | Identifier | Status |
| --- | --- | --- |
| Static | `static` | Implemented for TD and BU |
| Reachability | `R1` | Planned |
| Rollout | `R2` | Planned |
| Repair | `R3` | Planned |

## Data

```text
data/spmrl/<language>/{train,dev,test}.mrg
```

Languages are Basque, French, German, Hebrew, Hungarian, Korean, Polish, and Swedish. Each uses its largest available training split. Hebrew and Swedish have no larger split than the supplied Train5k release; that split is used once in the full-data condition. Dataset sizes and preparation are recorded in [data/manifest.json](data/manifest.json).

Licensed data are included for private work and must be removed before public release. Penn data and earlier Penn results are retained as archival material; the current experiments use SPMRL.

## Installation

Install a device-compatible PyTorch build, then:

```bash
python -m pip install -r requirements.txt
mkdir -p scorers
git clone https://github.com/shlomihod/Evalb.git scorers/EVALB
git -C scorers/EVALB checkout 00c15be0abea14f2bff03ef2007f2e0cf6f2f5a3
python scripts/build_evalb.py
```

The vendored Stanza source retains its original license. [Notebooks](notebooks) define the canonical TD and BU transitions. SHIFT pushes a bare word. BU predicts label and arity jointly; TD uses labeled markers and label-free reductions. Both construct POS and phrase nodes and end with FINISH.

## Training

[configs/experiment.json](configs/experiment.json) specifies the shared settings: ten complete training-data passes, hidden size 512, training batch size 30, evaluation batch size 50, AdaDelta with initial learning rate 1.0, and cross-entropy loss. The model learns lexical representations locally, with no BERT, pretrained character LM, external POS tagger, or input POS embeddings. A frozen zero lookup satisfies Stanza's embedding interface. Overall development JP-EVALB labeled F1 selects the model.

Train both parsers on all eight languages:

```bash
python run.py --systems td bu --device cuda:0 --dry-run
python run.py --systems td bu --device cuda:0
```

Select one configuration with `--systems td --datasets basque`. Use `--resume` for interrupted training and `--evaluate-only` to regenerate predictions from the selected model. Outputs are written under `outputs/static/<system>/<language>/seed_1111/`.

## Bottom-up extension to 200 total passes

Only BU is extended beyond the ten-pass baseline. The requested extension continues seed 1111 from its latest ten-pass optimizer checkpoint, up to **200 total complete passes**, including the initial ten. Training stops after **20 consecutive complete passes without a strict improvement in overall development labeled constituency F1**. Saved development history and the previous best epoch count toward patience. Optimizer and learning-rate scheduler states are retained. The original ten-pass results are preserved.

Complete all ten-pass baselines before the extension phase. These commands illustrate BU for Basque:

```bash
mkdir -p outputs/logs
python run.py --systems bu --datasets basque --device cuda:0 \
  2>&1 | tee outputs/logs/bu.basque.log
python scripts/extend_spmrl.py --system bu --language basque \
  --data data/spmrl/basque \
  --baseline outputs/static/bu/basque/seed_1111 \
  --baseline-log outputs/logs/bu.basque.log \
  --output outputs/extensions200/static/bu/basque/seed_1111
```

Repeat for each language using BU. Run the same extension command to resume an interrupted extension. [configs/extensions.json](configs/extensions.json) records the extension policy. Each extension writes its development history, optimizer checkpoint, selected model, and predictions to its output directory.

## Evaluation and results

Both EVALB and JP-EVALB score every test tree. Build EVALB with `scripts/build_evalb.py`; it increases fixed buffer capacities as specified in `configs/scoring.json`, preserving the scoring rules. The upstream bracket limit can overflow on non-binary predictions. JP-EVALB uses the bundled `jp-shared-v2` multiset matcher; EVALB uses the bundled `COLLINS.prm`. Raw predictions retain predicted POS. Separate phrase-scoring exports restore reference POS after decoding.

```bash
python scripts/score_runs.py --datasets spmrl
python scripts/aggregate_results.py
python scripts/score_runs.py --runs outputs/extensions200 --systems bu --datasets spmrl
python scripts/aggregate_extensions.py --runs outputs/extensions200 --output results/extensions200
```

The [SPMRL table](results/spmrl-table.md) distinguishes the matched TD/BU experiments from the prior supplied-POS BU baseline. The [Penn table](results/penn-table.md) is archival. Extension results are kept separately.

Dynamic-oracle implementations remain pending. Their plans can be inspected with `python run.py --oracle R1 --dry-run`, substituting `R2` or `R3` as appropriate. Run the reproduction checks with `python -m unittest discover -s tests -v`.
