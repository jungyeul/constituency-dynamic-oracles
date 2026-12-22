"""Prepare and verify the largest SPMRL splits; no licensed text in Git."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'vendor/stanza'),str(ROOT/'support/spmrl')]


def source_file(root,language,split):
    direct=root/language/(split+'.mrg')
    if direct.is_file():return direct
    name='train5k' if split=='train' and language in ('hebrew','swedish') else split
    prepared=root/language/(name+'.mrg')
    if prepared.is_file():return prepared
    candidates=[]
    for folder in (root/(language.upper()+'_SPMRL')/'gold/ptb'/name,root/language/'gold/ptb'/name):
        if folder.is_dir():candidates.extend(sorted(folder.glob('*.ptb')))
    if len(candidates)!=1:
        raise ValueError(f'Expected one {language}/{name} file, found {len(candidates)}')
    return candidates[0]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,default=ROOT/'data/spmrl')
    a=p.parse_args();a.source=a.source.expanduser().resolve();a.output=a.output.expanduser().resolve()
    if a.output.exists() and any(a.output.iterdir()):p.error('Choose an empty output directory')
    from stanza.models.constituency.tree_reader import read_tree_file
    from spmrl_data import normalize_root
    manifest=json.loads((ROOT/'data/manifest.json').read_text())
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix='.prepare-spmrl-',dir=a.output.parent) as temp:
        staged=Path(temp)/'spmrl';staged.mkdir()
        for item in manifest['files']:
            language,split=item['dataset'],item['split']
            trees=[normalize_root(t) for t in read_tree_file(str(source_file(a.source,language,split)))]
            if len(trees)!=item['trees'] or any(not t.all_leaves_are_preterminals() for t in trees):
                raise ValueError(f'Unexpected tree count/structure in {language}/{split}')
            text=''.join(str(t)+'\n' for t in trees)
            if hashlib.sha256(text.encode('utf-8')).hexdigest()!=item['sha256']:
                raise ValueError(f'{language}/{split} differs from the paper split; check release, order, and preparation')
            path=staged/language/(split+'.mrg');path.parent.mkdir(exist_ok=True);path.write_text(text,encoding='utf-8')
        if a.output.exists():a.output.rmdir()
        staged.rename(a.output)
    print('Prepared and verified 24 SPMRL files; no filtering, resplitting, or binarization.')


if __name__=='__main__':main()
