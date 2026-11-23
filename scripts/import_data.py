"""Import the licensed Penn splits and the largest available SPMRL splits."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
LANGUAGES = ('basque', 'french', 'german', 'hebrew', 'hungarian', 'korean', 'polish', 'swedish')


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--penn', type=Path, required=True)
    parser.add_argument('--spmrl-full', type=Path, required=True)
    parser.add_argument('--spmrl-pilot', type=Path, required=True,
                        help='Shared dev/test files and largest Hebrew/Swedish splits')
    parser.add_argument('--output', type=Path, default=ROOT / 'data')
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Choose an empty output directory')
    sys.path.insert(0, str(ROOT / 'vendor/stanza'))
    sys.path.insert(0, str(ROOT / 'support/spmrl'))
    from stanza.models.constituency import tree_reader
    from spmrl_data import normalize_root

    args.output.parent.mkdir(parents=True, exist_ok=True)
    records = []
    with TemporaryDirectory(prefix='.import-data-', dir=args.output.parent) as temp:
        staged = Path(temp) / 'data'
        staged.mkdir()
        for corpus, directory, prefix in (('ptb', 'PTB_3', 'en_ptb'), ('ctb', 'CTB_5.1', 'zh_ctb')):
            target = staged / 'penn' / directory
            target.mkdir(parents=True)
            for split in ('train', 'dev', 'test'):
                source = args.penn / directory / f'{prefix}_{split}.mrg'
                output = target / source.name
                trees = tree_reader.read_tree_file(str(source))
                if not trees:
                    raise ValueError(f'Empty treebank {source}')
                shutil.copyfile(source, output)
                records.append(dict(dataset=corpus, split=split, trees=len(trees),
                                    file=str(output.relative_to(staged)), sha256=digest(output),
                                    source=str(source.resolve()), source_sha256=digest(source),
                                    normalization='Original prepared Penn files. The Penn runner applies its archived normalization.'))
        for language in LANGUAGES:
            target = staged / 'spmrl' / language
            target.mkdir(parents=True)
            for split in ('train', 'dev', 'test'):
                if split == 'train' and language not in ('hebrew', 'swedish'):
                    source = args.spmrl_full / language / 'train.mrg'
                    source_split = 'train'
                else:
                    source_split = 'train5k' if split == 'train' else split
                    source = args.spmrl_pilot / language / f'{source_split}.mrg'
                trees = [normalize_root(tree) for tree in tree_reader.read_tree_file(str(source))]
                if not trees or any(not tree.all_leaves_are_preterminals() for tree in trees):
                    raise ValueError(f'Invalid treebank {source}')
                output = target / f'{split}.mrg'
                output.write_text(''.join(str(tree) + '\n' for tree in trees), encoding='utf-8')
                records.append(dict(dataset=language, split=split, source_split=source_split,
                                    trees=len(trees), file=str(output.relative_to(staged)),
                                    sha256=digest(output), source=str(source.resolve()),
                                    source_sha256=digest(source), normalization='Archived SPMRL normalize_root to TOP',
                                    training_regime='largest available'))
        metadata = dict(seed=1111, files=records,
                        note='Hebrew and Swedish have no larger full training split in this release.')
        (staged / 'manifest.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + '\n')
        if args.output.exists():
            args.output.rmdir()
        staged.rename(args.output)
    print(f'Imported {len(records)} verified tree files into {args.output}')


if __name__ == '__main__':
    main()
