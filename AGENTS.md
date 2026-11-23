# Dynamic-oracle experiment policy

This paper uses **one seed, 1111**, as explicitly requested on 2026-11-23.
Use the canonical top-down and bottom-up implementations supplied in this repository.
Use PTB, CTB 5.1, and the largest available training split for each of the eight SPMRL treebanks.
Train each new parser for ten full-data passes with bare-word SHIFT.
Use pretrained BERT for all languages and pretrained forward/backward character LMs where Stanza provides them.
Select checkpoints with development data and keep non-oracle settings fixed within each parser and corpus.
Keep the oracle order **R1 Reachability, R2 Rollout, R3 Repair**.
Mark pending implementations and results explicitly.
The data directory currently contains licensed corpora for private work.
