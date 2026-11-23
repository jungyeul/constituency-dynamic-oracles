# Reachability, Rollout, or Repair? Dynamic Oracles for Constituency Parsing

The active experiments use SPMRL constituency data under one **full-data condition**, with seed **1111**, supplied sentence/token boundaries, and POS/phrase labels predicted by our canonical top-down and bottom-up parsers.

The configuration matches the running SPMRL 2027 bare-word BU experiment recorded in [configs/spmrl2027-reference.json](configs/spmrl2027-reference.json). The active model uses ten complete training-data passes, hidden size 512, batch size 30, evaluation batch size 50, AdaDelta at learning rate 1.0, cross-entropy, and locally learned word representations. A frozen zero vector satisfies Stanza's embedding interface. Input POS embeddings have dimension zero. POS and phrase labels are predicted by transitions. Development JP-EVALB F1 selects the checkpoint.

| Condition | Identifier | Status |
| --- | --- | --- |
| Static | `static` | Executable TD and BU |
| Reachability | `R1` | Planned |
| Rollout | `R2` | Planned |
| Repair | `R3` | Planned |

The oracle identifiers preserve the paper's order. Actual dynamic-oracle training remains pending. The launcher prints planned R1/R2/R3 configurations with `--dry-run` and rejects an actual launch until the oracle is implemented.

## Full-data inputs

```text
data/spmrl/<language>/{train,dev,test}.mrg
```

Languages are Basque, French, German, Hebrew, Hungarian, Korean, Polish, and Swedish. All 24 files match the active BU experiment by SHA-256. Hebrew and Swedish use their largest available release split in this single condition. They have no larger training split. The dynamic-oracle project has one condition per language. The SPMRL 2027 project's separate Train5k experiments are handled by its own queue.

[data/manifest.json](data/manifest.json) records the files, counts, and provenance. Licensed corpora are included for private work. Before public release, remove licensed data from Git history or publish a clean code-only repository. Penn files and archived Penn scores are retained for future work. The current launcher selects SPMRL.

## Environment

Use the same Python environment as the reference BU run when executing on devbox. The queue records its interpreter and uses an isolated frozen source snapshot for its workers. For a new environment, install a device-compatible PyTorch build and the repository requirements.

```bash
python -m pip install -r requirements.txt
```

`vendor/stanza` retains the original Stanza license. Its neural model, trainer, BU actions, and parser argument defaults match the frozen SPMRL 2027 source. The canonical TD integration shares the input representation, neural composition, optimization, and scoring code.

## Static TD and BU

The notebooks under [notebooks](notebooks) define the traversal-specific canonical actions. SHIFT pushes a bare word. BU reduces POS and phrase nodes with `REDUCE(label, arity)`. TD uses label markers and label-free reductions, including markers for POS nodes. Both finish with an explicit FINISH action. Training inventories identify POS and phrase label roles.

The default launches the eight full-data TD runs. The matching BU reruns are imported from SPMRL 2027.

```bash
python run.py --device cuda:0 --dry-run
python run.py --device cuda:0
```

Use `--datasets french` to select a language and `--systems bu` to reproduce BU explicitly. `--resume` continues an interrupted parser from its optimizer checkpoint. A failure before the first checkpoint can restart with the same seed. `--evaluate-only` regenerates development/test exports from the selected checkpoint. Models, logs, manifests, and predictions belong under `outputs/static/<system>/<language>/seed_1111/`.

## Memory-aware devbox queue

The queue schedules as many full-data TD jobs as fit on GPUs 0, 1, and 2, alongside the running SPMRL BU jobs. Both supervisors use one scheduling lock and account for each other's workers' remaining reserved growth, leaving 1,536 MiB headroom per GPU. The BU supervisor is resumed through a scheduling adapter that adopts its existing workers and preserves its frozen training source and manifest. New TD workers start with a 6 GiB reservation, based on the first workers' observed peaks below 1.5 GiB. Memory failures increase the reservation and retry using the saved checkpoint when available. Other failures are recorded per job.

The source is frozen at queue creation. Workers continue after the SSH session ends. Each completed full-condition BU language is imported independently; its predictions and selected checkpoints are copied or linked into this project's output layout. This import does not retrain BU. Both test scorers run for TD and imported BU. BU imports require the test export and record development predictions as unavailable when the reference pipeline did not export them. CPU scoring runs separately from GPU training so it can overlap other jobs.

```bash
python scripts/queue_spmrl_td.py \
  --reference /home/wjoh/working-dir/stanza-main-spmrl/saved_models/bare-word-v1-20261123 \
  --output outputs/td-full-devbox-20261123 --gpus 0 1 2
```

The default prints the plan. Add `--execute` to start the persistent queue. Its `status.json`, `events.jsonl`, `supervisor.log`, and per-job logs are stored in the queue directory. The shared BU adapter records its TD peer in the BU status file. To resume the TD queue after a supervisor interruption, run its copied `runtime/queue_td.py` with `--manifest /path/to/manifest.json --resume`.

## Evaluation and results

Both EVALB and JP-EVALB evaluate every test tree. JP-EVALB uses the multiset matcher bundled with the reference SPMRL source. EVALB uses the bundled `COLLINS.prm`. Raw predicted POS tags are retained in `test.raw.pred.mrg`. A separate `test.pred.mrg` restores reference POS tags after decoding for phrase scoring. POS F1 is computed from raw predictions.

Build the pinned C scorer before running the experiments.

```bash
mkdir -p scorers
git clone https://github.com/shlomihod/Evalb.git scorers/EVALB
git -C scorers/EVALB checkout 00c15be0abea14f2bff03ef2007f2e0cf6f2f5a3
make -B -C scorers/EVALB
python scripts/score_runs.py --datasets spmrl
python scripts/aggregate_results.py
```

The [SPMRL table](results/spmrl-table.md) separates the current matched TD/BU results from earlier supplied-POS BU scores. The [Penn table](results/penn-table.md) is archival. Tables have LaTeX versions. Current experiments cover 64 parser/oracle/language conditions, using one seed and one full-data regime. Training and test scoring are currently executable for the static condition.

```bash
python run.py --oracle R1 --dry-run
python run.py --oracle R2 --dry-run
python run.py --oracle R3 --dry-run
python -m unittest discover -s tests -v
```
