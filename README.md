# Reachability, Rollout, or Repair? Dynamic Oracles for Constituency Parsing

The basic configuration uses **seed 1111**, **ten complete training-data passes**, and a shared Stanza POS pipeline. Sentence and token boundaries are supplied. A separately trained Stanza tagger provides `(word, predicted POS)` pairs; the constituency parser builds phrase structure. Upstream preprocessing and POS models are shared across approaches. Only the parsing component is trained separately.

## Systems and data

The custom top-down (TD) system opens phrase labels, shifts complete POS preterminals, reduces phrases, and ends with FINISH. It uses our transition implementation rather than Stanza's native TD. The matched bottom-up (BU) system is the existing arity-specific word/POS-pair baseline from the main SPMRL 2027 experiments.

Full-data SPMRL covers Basque, French, German, Hebrew, Hungarian, Korean, Polish, and Swedish:

```text
data/spmrl/<language>/{train,dev,test}.mrg
```

Hebrew and Swedish use their largest available release split, Train5k, once as the full-data condition. [data/manifest.json](data/manifest.json) records preparation and counts. Licensed data are included for private work and must be removed before public release. Penn data and results remain archival.

| Oracle | Identifier | Status |
| --- | --- | --- |
| Static | `static` | Implemented |
| Reachability | `R1` | Planned |
| Rollout | `R2` | Planned |
| Repair | `R3` | Planned |

## Installation

Install a compatible PyTorch build, then:

```bash
python -m pip install -r requirements.txt
mkdir -p scorers
git clone https://github.com/shlomihod/Evalb.git scorers/EVALB
git -C scorers/EVALB checkout 00c15be0abea14f2bff03ef2007f2e0cf6f2f5a3
python scripts/build_evalb.py
```

The EVALB build increases fixed buffer capacities as specified in [configs/scoring.json](configs/scoring.json), preserving scoring rules. The vendored Stanza source retains its original license.

## Shared POS and parser training

Reuse the main BU tagger checkpoints, organized as `LANGUAGE/1111/pos.pt` below a shared model directory. POS taggers are not retrained for TD. The same frozen XPOS model retags training, development, and test input, matching the main BU training policy.

[configs/experiment.json](configs/experiment.json) records the shared parser settings: hidden size 512, training batch size 30, evaluation batch size 50, AdaDelta with initial learning rate 1.0, cross-entropy, 20-dimensional POS embeddings, and locally learned word representations. No BERT or pretrained character LM is used. Overall development JP-EVALB labeled constituency F1 selects the parser checkpoint.

```bash
python run.py --systems td --pos-model-root /path/to/shared-pos-models --dry-run
python run.py --systems td --pos-model-root /path/to/shared-pos-models --device cuda:0
```

These commands cover all eight languages. Select one with `--datasets basque`. Use `--resume` for an interrupted parser and `--evaluate-only` to regenerate predictions. Outputs are written under `outputs/paired/static/td/LANGUAGE/seed_1111/`. To reproduce BU training with the same POS inputs, select `--systems bu`; the reported BU scores already exist.

The [notebooks](notebooks) define the traversal orders. The paired TD static oracle opens phrases only and preserves each supplied POS node at SHIFT. It exactly reconstructs all 136,640 SPMRL train/dev/test trees. The earlier bare-word experiments, which predict POS through parsing actions, are a separate archive described by `configs/bare-word.json` and `scripts/spmrl_static.py`. They are not the basic configuration. All earlier 200-pass extensions are paused.

## Evaluation and results

Both EVALB and JP-EVALB evaluate every test tree. EVALB uses the bundled `COLLINS.prm`; JP-EVALB uses the shared multiset matcher. Raw exports retain Stanza-predicted POS. Separate phrase-scoring exports restore reference POS after parsing.

```bash
python scripts/score_runs.py --runs outputs/paired --systems td --datasets spmrl
python scripts/aggregate_paired.py --runs outputs/paired --output results/paired
```

The [paired-input SPMRL table](results/paired/spmrl-table.md) combines new TD scores with the existing main BU results. Dashes indicate pending TD scores. Earlier [bare-word SPMRL](results/spmrl-table.md) and [Penn](results/penn-table.md) results remain separate. Run checks with `python -m unittest discover -s tests -v`. Dynamic-oracle training remains pending; inspect the planned R1/R2/R3 conditions with `python run.py --oracle R1 --dry-run` and the corresponding identifier.
