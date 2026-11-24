"""Build pinned EVALB with buffers that cover the non-binary parser outputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

ROOT=Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,default=ROOT/'scorers/EVALB')
    parser.add_argument('--cc',default=os.environ.get('CC','cc'))
    args=parser.parse_args()
    directory=args.directory.expanduser().resolve()
    config=json.loads((ROOT/'configs/scoring.json').read_text())
    revision=subprocess.check_output(['git','-C',str(directory),'rev-parse','HEAD'],text=True).strip()
    if revision!=config['evalb_revision']:
        parser.error('Check out the EVALB revision specified in configs/scoring.json')
    source=directory/'evalb.c';expanded=source.read_text()
    for name,value in config['evalb_buffer_limits'].items():
        expanded,count=re.subn(r'^#define\s+'+name+r'\s+\d+\s*$',f'#define {name} {value}',expanded,flags=re.MULTILINE)
        if count!=1:
            raise ValueError(f'Expected one EVALB buffer definition for {name}')
    with TemporaryDirectory(prefix='evalb-build-',dir=directory) as temporary:
        file=Path(temporary)/'evalb.c';file.write_text(expanded)
        binary=Path(temporary)/'evalb'
        subprocess.run([args.cc,'-O2','-w',str(file),'-o',str(binary),'-lm'],check=True)
        binary.replace(directory/'evalb')
    metadata=dict(revision=revision,buffer_limits=config['evalb_buffer_limits'],source_sha256=digest(source),
        expanded_source_sha256=hashlib.sha256(expanded.encode()).hexdigest(),binary_sha256=digest(directory/'evalb'))
    (directory/'build-info.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print('Built EVALB with the buffer capacities recorded in configs/scoring.json.')


if __name__=='__main__':
    main()
