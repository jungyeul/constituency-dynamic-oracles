# Reproduce the analyses

All commands read completed predictions, checkpoints, and records, with no training or updates. `--root` points to a directory containing `data/spmrl/` and `outputs/pretrained/`; the source checkout may be elsewhere. Results are generated locally and ignored by Git.

## Paired sentence bootstrap

```bash
python analysis/bootstrap_spmrl.py --root . --output results/bootstrap
```

This verifies word/POS pairing and fresh EVALB_SPMRL sentence counts, performs 100,000 paired sentence resamples with seed 1111, recomputes corpus F1, uses two-sided null-centered inclusive tails with a plus-one correction, and applies Holm across all 96 within-parser comparisons. No test sentence is excluded. `--scorer` and `--params` relocate the binary/parameters.

## Mechanisms, coverage, and timing

```bash
python analysis/mechanisms/audit_oracles.py --root . --output results/mechanisms --phase plan
python analysis/mechanisms/audit_oracles.py --root . --output results/mechanisms --phase run --device cuda:0
python analysis/mechanisms/check_exhaustive.py --root . --output results/mechanisms
python analysis/mechanisms/aggregate_logs.py --root . --output results/mechanisms
python analysis/mechanisms/summarize_audit.py --output results/mechanisms
```

Use frozen static checkpoints as common proposal models, 50 development sentences per language/parser sampled by length third, and two independent single-deviation prefixes per sentence. Preserve R2's four-candidate/64-step policy; R1 supplies exact regret/gap baselines; R3 observes the entire executed prefix. Coverage separately aggregates original full-training deviations/fallbacks. Confidence intervals use 10,000 sentence-cluster draws.

Timing uses six sentences per language/parser, both prefixes, one warm-up, five repetitions, batch one, and one CPU thread. It includes setup/R3 updates and measures forward-only computation, not full training throughput. Published timings used a shared A100 80GB PCIe and AMD EPYC 7352; other hardware will differ. `--device cpu` permits functional inspection. `--resources` relocates resource records. Independent enumeration has 200,000-state/30-second per-probe limits; capped searches are not exact and remain in the main audit.

## Structural analysis and figures

```bash
python analysis/errors/analyze.py --root . --output results/errors --stage basic
python analysis/errors/analyze.py --root . --output results/errors --stage bpa
python analysis/errors/analyze.py --root . --output results/errors --stage merge
python analysis/errors/summarize_bpa.py --output results/errors
python analysis/errors/plot_errors.py --input results/errors --output results/error-figures
python analysis/errors/replay.py --root . --output results/replay
```

The pinned Berkeley analyser and license are under `support/berkeley/`. Comparisons reproduce scorer normalization and multiset counts. A uniform 60-second transformation limit defines a common exclusion union across every condition. Full scores/bootstrap retain all sentences. The summary derives exclusions from actual outcomes; different hardware can change wall-limit outcomes, so record the common subset with the results.

Replay reconstructs the specified matched examples, forces the static divergence, and queries R1/R3 under raw labels. It starts no new decoding and makes no causal attribution to training events. Plots regenerate category totals, static-relative changes, and full error accounting from the records. Generated tables and measurements are not versioned.
