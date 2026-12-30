# Notebook guide

These notebooks explain and execute the same transitions and oracle code used by the paper. All five run from a fresh kernel after installing `requirements.txt`; the default cells use only synthetic trees, require no licensed dataset or pretrained weights, and start no training. R1 requires a C++17 compiler and builds its chart in a temporary cache outside Git.

| Read in order | What it explains and checks |
| --- | --- |
| [canonical_BU.ipynb](canonical_BU.ipynb) | Static arity-specific BU derivation, whole-preterminal SHIFT, and supplied-POS preservation |
| [canonical_TD.ipynb](canonical_TD.ipynb) | Static marker-based TD derivation with explicit FINISH and the same input policy |
| [reachability_dynamic_oracles.ipynb](reachability_dynamic_oracles.ipynb) | R1 values and optimal continuations after forced BU/TD errors, with inventory constraints |
| [rollout_dynamic_oracles.ipynb](rollout_dynamic_oracles.ipynb) | R2 candidate search, terminal estimates, horizon tails, pruning interpretation, and independent bound checks for BU/TD |
| [repair_dynamic_oracles.ipynb](repair_dynamic_oracles.ipynb) | R3's ordered TD rules, BU arity recounting, replay validation, coverage, fallback, and a suboptimal repair |

From the repository root, an optional notebook interface is:

```bash
python -m pip install -r requirements.txt
python -m pip install jupyterlab
jupyter lab notebooks
```

Open a notebook and run its cells from top to bottom. Start a fresh kernel for each notebook. R2's fixed synthetic action ranking isolates search mechanics; the actual experiment uses the current neural parser's logits with the pinned four-candidate/64-action budget. Its zero-horizon cell is explicitly a correctness diagnostic, not a reported condition. Toy inventories and forced errors are demonstrations, not fitted models or experimental scores.

The R3 notebook has two optional read-only checks of already reproduced checkpoints. They are skipped unless `STANZA_REPAIR_DEMO_RUNS` points to a locally generated `outputs/pretrained` directory containing `static/` and `shared_pos/`. No models or data are distributed here. Its helper module is not a second implementation of R3.

The [main README](../README.md) gives the complete licensed-data import, shared POS, training, and scoring commands. [Analysis instructions](../analysis/README.md) cover bootstrap, structural analysis, regret, repair coverage, and controlled timing. Notebook examples do not replace those corpus experiments. All conditions use seed 1111 and ten complete parser passes, frozen shared predicted XPOS, and the declared pretrained configuration; only the POS stage has its separate update-based stopping schedule. Clear notebook outputs before redistribution.
