# Evaluation implementations

`EVALB_SPMRL/` contains the pinned primary C scorer and `spmrl.prm`; its provenance and checksums are in that directory. It compiles locally through `scripts/score_spmrl.py`.

`jp_evalb.py` and `jp_preprocessing.py` are the frozen JP evaluation implementations used by the shared development evaluator. Their revisions and checksums are recorded in `UPSTREAM.json`. `COLLINS.prm` is used only by the optional auxiliary EVALB scoring path. Primary paper scores use EVALB_SPMRL, and auxiliary scores do not reselect checkpoints.
