# Reproduction scope

This repository reproduces the full-data SPMRL comparison of Static, Reachability (R1), Rollout (R2), and Repair (R3), in that order, for canonical paired-input TD and arity-specific BU.

Use the protocol in `configs/experiment.json`: seed 1111, ten complete parser passes, supplied sentence/token boundaries, and a separate frozen corpus-trained Stanza XPOS tagger shared across every parser/oracle condition. POS uses its independent update-based stopping schedule. Preserve the observed action inventories, guards, greedy decoder, raw multiset oracle loss, and common numerical recovery.

Use EVALB_SPMRL with spmrl.prm for primary test scores and JP-EVALB phrase F1 for development checkpoint selection. R1--R3 share one teacher-forcing pass followed by nine passes with 0.5 model exploration.

Keep only reproduction source, configuration, preparation/evaluation/analysis commands, notebooks, and meaningful validation tests. Exclude licensed data, fitted models, predictions, result tables, executed notebook outputs, machine schedules, personal paths, author identities, and monitoring records. Preserve required third-party licenses and resource identifiers. Do not start training unless explicitly requested.
