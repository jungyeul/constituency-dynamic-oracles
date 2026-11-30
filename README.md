# Reachability, Rollout, or Repair? Dynamic Oracles for Constituency Parsing

The main SPMRL protocol matches the pretrained/predicted-POS training conditions of our discontinuous constituency study. Use **seed 1111 only**. Train one corpus-specific Stanza XPOS model and share its frozen checkpoint and cached train/dev/test predictions across custom canonical TD and arity-specific BU. Train only the parsing component separately for each system and oracle.

## Data and input

Use the full (largest available) SPMRL training split for Basque, French, German, Hebrew, Hungarian, Korean, Polish and Swedish. Hebrew and Swedish use Train5k as their largest available split. Prepared trees are `data/spmrl/LANGUAGE/{train,dev,test}.mrg`; preparation is recorded in `data/manifest.json`. Licensed data remain private and must be removed before public release. Penn data/results are archival.

Sentence and token boundaries are supplied. A separate tagger predicts XPOS; parsing actions construct phrase structure and SHIFT copies a complete supplied POS preterminal. Training-set tags are in-sample predictions of the final full-training-split tagger. POS inference masks all gold labels. Both parsers use identical cached tags. Gold phrase structure provides supervised oracle targets; gold POS is restored only in a separate scoring copy after decoding.

## Pretrained representations

Both components use frozen Stanza `conll17` word vectors and available forward/backward character LMs. POS uses frozen transformer embeddings. Each parser learns its own transformer LoRA adapters and a mixture of the final four transformer layers. The base transformer is frozen BF16; trainable parser/adapter parameters are FP32. Transformer revisions are pinned in the configuration; resource checksums and runtime versions are recorded with the local assets and runs.

| Language | POS transformer | Parser transformer | Character LM |
| --- | --- | --- | --- |
| Basque | Multilingual BERT | Multilingual BERT | Not released by Stanza |
| French | CamemBERT-large | CamemBERT-large | newswiki |
| German | German ELECTRA-base | XLM-RoBERTa-large | newswiki |
| Hebrew | AlephBERTGimmel | AlephBERTGimmel | oscar |
| Hungarian | Multilingual BERT | Multilingual BERT | Not released by Stanza |
| Korean | Multilingual BERT | Multilingual BERT | Not released by Stanza |
| Polish | HerBERT-base | HerBERT-base | oscar |
| Swedish | Swedish BERT | Swedish BERT | conll17 |

Model IDs are in [configs/experiment.json](configs/experiment.json). Language/task choices follow [Stanza's comparisons](https://github.com/stanfordnlp/stanza/blob/main/stanza/resources/default_packages.py); multilingual BERT is our explicit fallback for languages without a listed Stanza transformer. This is a strong documented starting protocol, not an established optimum for SPMRL or ten-pass training. No pretrained supervised taggers or parsers are downloaded; each POS model is trained on its declared corpus training split.

## Training protocol

POS uses seed 1111, batch 64, Adam at 0.003 (beta2 0.95, epsilon 1e-6), gradient clipping at 1, and a 50,000-update cap. Evaluate development XPOS accuracy every 100 updates, keeping the earliest best checkpoint. After 3,000 updates without improvement, switch to AMSGrad at the same learning rate; stop after another 3,000 updates without improvement. POS is not restricted to ten passes. Other POS dimensions/dropout settings follow the vendored Stanza defaults, with punctuation augmentation disabled.

Each parser trains for **exactly ten complete passes**, with a two-layer width-512 BiLSTM, 100-dimensional learned word embeddings, 20-dimensional POS embeddings, batch 16, mean action cross-entropy, AdamW at 0.001 for parser parameters and 0.00002 for transformer adapters, zero weight decay, and gradient-norm clipping at 5. Learning rates are constant, without multistage warmup. LoRA rank is 64, alpha 128, dropout 0.1, targets `query,value,output.dense,intermediate.dense`, with no additional saved modules or layer restriction. Select the earliest highest overall development labeled phrase F1 checkpoint. Checkpoints retain trained weights, optimizer and RNG state. Compatible interrupted runs resume automatically. All earlier 200-pass extensions remain stopped.

## Reproduction

The shared parser runtime retries a non-finite minibatch once with FP64 recursive decoder computation. It clears the rejected gradients and restores the pre-batch random state before replay. The pretrained encoder, frozen transformer, FP32 LoRA adapters, action inventories, oracle budgets, exploration and learning rates are unchanged. Decoder weights and clipped gradients return to FP32 before the single optimizer update. Finite batches use the original computation unchanged. Recovery events and both attempts' time are recorded in ignored run outputs; examples are never skipped. This safeguard is shared by static, R1, R2 and R3. When deriving coverage from batch records, retain the successful last attempt for a recovered epoch/batch pair; include rejected-attempt time in computational cost.

Install a compatible CUDA PyTorch build (at least 2.6; the current runs use 2.6.0 with CUDA 12.4), then:

```bash
python -m pip install -r requirements.txt
mkdir -p scorers
git clone https://github.com/shlomihod/Evalb.git scorers/EVALB
git -C scorers/EVALB checkout 00c15be0abea14f2bff03ef2007f2e0cf6f2f5a3
python scripts/build_evalb.py
python run.py --dry-run
python run.py --device cuda:0
```

The default command prepares unsupervised language assets, trains each shared POS model once, caches its predictions, and trains both BU and TD. To run the stages separately:

```bash
python run.py --stage resources
python run.py --stage pos --datasets german --device cuda:0
python run.py --stage parse --datasets german --systems bu td --device cuda:0
python scripts/aggregate_pretrained.py
```

Pass `--resources /path/to/assets` and `--output /path/to/runs` to relocate assets/results. These commands do not encode a machine-specific GPU schedule. Outputs are `outputs/pretrained/shared_pos/LANGUAGE/1111/` and `outputs/pretrained/static/SYSTEM/LANGUAGE/seed_1111/`. Both EVALB and JP-EVALB score all test sentences. Raw predictions preserve predicted POS; phrase-scoring exports restore reference POS after decoding. EVALB uses the bundled `COLLINS.prm` and expanded buffers from `configs/scoring.json` without changing scoring rules.

## Oracle comparisons and results

Oracle order is **R1 Reachability, R2 Rollout, R3 Repair**. Static, R1, R2 and R3 training are implemented for both parsers. R1 computes exact minimum reachable raw labeled-span multiset loss under the existing inventory and guards. It shares the POS inputs and every parser setting with the static baselines. The dynamic conditions share one teacher-forcing pass followed by nine passes with 0.5 model exploration and mean single-target action cross-entropy. See [oracle details and validation](oracles/README.md).

```bash
python run.py --oracle R1 --stage parse --systems bu td --datasets spmrl --dry-run
python run.py --oracle R1 --stage parse --systems bu td --datasets spmrl
```

R1 outputs are `outputs/pretrained/R1/SYSTEM/LANGUAGE/seed_1111/`; shared POS stays in the existing cache. Each model starts from the same seeded initialization, without loading a trained static parser. Report both EVALB and JP-EVALB only after training and scoring complete. The notebooks define the canonical traversals; paired TD reconstructs all prepared training/development/test trees exactly.

[Pretrained results](results/pretrained/spmrl-table.md) show only the new matched runs, with placeholders until completed. Earlier [paired lexical results](results/paired/spmrl-table.md), [bare-word results](results/spmrl-table.md), and [Penn results](results/penn-table.md) remain separate. The former paired pipeline is reproduced by `scripts/run_lexical_paired.py` and `configs/paired-lexical.json`; those old scores are not substituted for retraining.

The [oracle comparison](results/pretrained/oracle-comparison.md) reports Static,
R1, R2 and R3 for both BU and TD using EVALB_SPMRL only. Its
[result records](results/pretrained/oracle-results.json) retain unrounded bracket
totals and auxiliary EVALB/JP-EVALB scores. Unavailable completed scores remain
placeholders. Refresh the portable result snapshot with:

```bash
python scripts/aggregate_oracles.py --runs outputs/pretrained
```

After preparing the shared POS inputs, reproduce all four oracle conditions
with the same parser settings:

```bash
for oracle in static R1 R2 R3; do
  python run.py --oracle "$oracle" --stage parse --systems bu td --datasets spmrl --device cuda:0
done
```

Run checks with `python -m unittest discover -s tests -v`. Keep scheduling, host paths, process records and monitoring outside Git. This repository contains reproduction code, configurations, preparation, notebooks and reported results only.

### R2 rollout training

R2 shares every POS, representation, model, optimization, exploration, loss,
pass-budget and development-selection setting with R1. It evaluates completed
model rollouts with a documented bounded search, without calling R1. See
[the rollout protocol](oracles/R2.md) for pruning, horizons, terminal completion,
upper-bound interpretation, and exact short-instance audits.

R2 includes the verified execution optimizations used in the completed-pass
continuations: grouped equivalent TD legality checks, unchanged-priority tail
execution, and omission of unused hypothetical prediction outputs. Oracle
costs, targets, search budgets and shared training conditions are preserved.

```bash
python run.py --oracle R2 --stage parse --systems bu td --datasets spmrl --dry-run
python run.py --oracle R2 --stage parse --systems bu td --datasets spmrl
python scripts/score_spmrl.py --oracle R2 --runs outputs/pretrained
```

Primary test scores use the bundled, pinned EVALB_SPMRL source and `spmrl.prm`.
The scorer compiles into the ignored `scorers/` directory. The reproduction
runner applies the same scorer to static, R1, R2 and R3 outputs; main scores are
saved as `scores/evalb_spmrl.json`. Auxiliary EVALB/JP-EVALB scores are retained.
This does not change the shared development-selection criterion.

### R3 reference-continuation repairs

R3 consumes or rewrites the current reference continuation after an executed
model decision. TD uses ordered open/shift/close repairs with explicit FINISH;
BU also recounts future label–arity actions on the changed frontier. Full suffix
validation preserves the actual prefix, tokens, supplied POS and structural
guards. A separately counted structural fallback handles remaining cases. The
method is heuristic and makes no global minimum-loss or minimum-edit claim.

The [executable review notebook](notebooks/repair_dynamic_oracles.ipynb) shows
the operators, repairs, fallback, coverage and read-only next-action predictions
from existing static BU/TD models. It starts no training jobs. See
[R3 method details](oracles/R3.md) for validity, preference and cost accounting.

```bash
python -m unittest discover -s tests -p 'test_repair*.py' -v
python run.py --oracle R3 --stage parse --systems bu td --datasets spmrl --dry-run
```

R3 retains the same frozen POS, pretrained assets, optimizer, exploration, loss,
seed 1111, ten full passes and development selection as R1/R2.
