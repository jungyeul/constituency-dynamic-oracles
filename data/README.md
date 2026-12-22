# Licensed data

Obtain the eight SPMRL treebanks under their distribution terms. Treebank text is excluded from Git.

`manifest.json` identifies the 24 final train/dev/test files by sentence count and checksum, without personal paths. `scripts/import_data.py` accepts the released PTB directory layout or eight folders of constituency `.mrg` files, chooses full training (largest available Train5k for Hebrew/Swedish), normalizes the outer wrapper with the same preparation routine, and verifies every final file.

Words, tags, non-binary/unary nodes, boundaries, and split order must remain as declared. The separately trained tagger replaces parser-input POS after these reference splits have been verified. No Penn, reduced-data, bare-word, gold-POS-input, or extended-training experiment is part of this release.
