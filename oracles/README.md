# Dynamic oracles

The experiment identifiers and their order are fixed.

| Identifier | Oracle | Status |
| --- | --- | --- |
| R1 | Reachability | Planned |
| R2 | Rollout | Planned |
| R3 | Repair | Planned |

All three will supervise the same canonical TD/BU implementations, using seed 1111 and the corresponding corpus protocol. The static training paths are executable now. The launcher reports planned configurations in dry runs and rejects actual dynamic-oracle training until its implementation is available. Stanza's native repair oracle is not a substitute for these identifiers.

Implementation work must supply legal off-gold supervision, terminal/dead-end handling, a fixed exploration schedule and learning objective, and per-query cost and coverage records. The constituent loss must preserve repeated labeled-span occurrences. Reachability and repair need separate TD and BU rules. Rollout can share a completion-search interface.
