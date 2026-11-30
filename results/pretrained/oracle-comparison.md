# SPMRL full-data oracle comparison

Labeled test F1 from EVALB_SPMRL with spmrl.prm. Seed 1111; ten full parser passes; supplied sentences and tokens; shared predicted XPOS and pretrained representations. Checkpoints are selected by development phrase F1. Dashes indicate unavailable completed test scores.

| Oracle | Parser | Basque | French | German | Hebrew | Hungarian | Korean | Polish | Swedish |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Static | BU | 89.55 | 87.54 | 90.93 | 93.39 | 93.17 | 87.14 | 96.38 | 89.40 |
| Static | TD | 89.09 | 87.83 | 91.96 | 93.65 | 93.62 | 85.82 | 96.47 | 89.42 |
| R1 Reachability | BU | 90.02 | 87.03 | 91.36 | 93.35 | 93.58 | 87.12 | 96.49 | 89.49 |
| R1 Reachability | TD | 90.11 | 88.34 | 91.86 | 93.65 | 93.76 | 86.65 | 96.61 | 90.27 |
| R2 Rollout | BU | 89.81 | — | 91.50 | 92.87 | 93.56 | 87.02 | 96.41 | 87.93 |
| R2 Rollout | TD | 89.79 | 87.75 | 91.63 | 90.61 | 93.66 | 86.79 | 96.61 | 89.65 |
| R3 Repair | BU | 90.00 | 86.73 | 91.45 | 93.62 | 93.81 | 87.41 | 96.62 | 89.38 |
| R3 Repair | TD | 89.81 | 87.57 | 91.70 | 93.84 | 93.76 | 86.95 | 96.50 | 89.49 |

Auxiliary EVALB and JP-EVALB scores and unrounded bracket totals are retained in [oracle-results.json](oracle-results.json). Pending cells are never filled from an interrupted or development-only run.
