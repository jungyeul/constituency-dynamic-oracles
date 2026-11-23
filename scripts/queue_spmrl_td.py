"""Freeze and queue full-condition TD runs beside an existing SPMRL 2027 BU batch."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--scorers', type=Path, default=ROOT / 'scorers')
    parser.add_argument('--gpus', nargs='+', type=int, default=[0, 1, 2])
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    args.reference, args.output, args.scorers = [p.expanduser().resolve()
                                               for p in (args.reference, args.output, args.scorers)]
    config = json.loads((ROOT / 'configs/experiment.json').read_text())
    approved = json.loads((ROOT / 'configs/spmrl2027-reference.json').read_text())
    reference_file = args.reference / 'manifest.json'
    reference = json.loads(reference_file.read_text())
    if digest(reference_file) != approved['manifest_sha256']:
        parser.error('Reference BU manifest differs from the inspected active experiment')
    if len(set(args.gpus)) != len(args.gpus) or any(gpu < 0 for gpu in args.gpus):
        parser.error('GPU indices must be distinct and nonnegative')
    jobs, data_hashes = [], {}
    for language in config['spmrl']['languages']:
        size = '5k' if language in reference['reuse_train5k_as_full'] else 'full'
        original = next(job for job in reference['jobs'] if job['language'] == language and job['size'] == size)
        data = ROOT / 'data/spmrl' / language
        for split in ('train', 'dev', 'test'):
            source_split = original['train_split'] if split == 'train' else split
            expected = reference['data_sha256'][str(Path(original['work']) / language / f'{source_split}.mrg')]
            file = data / f'{split}.mrg'
            if digest(file) != expected:
                parser.error(f'Full-data input differs from BU for {language}/{split}')
            data_hashes[str(file)] = expected
        # Initial TD workers peak below 1.5 GiB. Keep a 6 GiB starting budget; OOM retries grow it.
        reservation = 6144
        for system in ('td', 'bu'):
            jobs.append(dict(id=f'{system}.full.{language}', system=system, language=language,
                             regime='full', seed=1111, data=str(data), training_trees=original['training_trees'],
                             reservation_mib=reservation if system == 'td' else 0,
                             reference_run=original['run'], reference_job=original['id']))
    if not args.execute:
        print(json.dumps(dict(regimes=['full'], jobs=jobs, dependency=str(args.reference / 'status.json')),
                         indent=2))
        return
    if args.output.exists():
        parser.error('Choose a fresh queue directory. Resume existing queues with runtime/queue_td.py --resume.')
    if not (args.scorers / 'EVALB/evalb').is_file():
        parser.error('Build the pinned EVALB before queuing')
    args.output.mkdir(parents=True)
    (args.output / 'logs').mkdir()
    source = args.output / 'source'
    source.mkdir()
    ignore = shutil.ignore_patterns('__pycache__', '*.pyc', '.DS_Store', '.git')
    for name in ('vendor', 'support', 'scripts', 'runtime', 'configs', 'tests'):
        shutil.copytree(ROOT / name, source / name, ignore=ignore)
    for name in ('run.py', 'AGENTS.md', 'README.md', 'requirements.txt'):
        shutil.copyfile(ROOT / name, source / name)
    (source / 'data').mkdir()
    shutil.copyfile(ROOT / 'data/manifest.json', source / 'data/manifest.json')
    shutil.copytree(ROOT / 'results/sources', source / 'results/sources', ignore=ignore)
    hashes = {str(file.relative_to(source)): digest(file) for file in source.rglob('*') if file.is_file()}
    manifest = dict(queue=str(args.output), source=str(source), python=args.python, gpus=args.gpus,
                    coordinated_bu_required=True, headroom_mib=1536, cpu_slots=2, poll_seconds=10, regimes=['full'], seed=1111,
                    bu_status=str(args.reference / 'status.json'),
                    scheduling_lock=str(args.output.parent / 'spmrl-gpu-scheduling.lock'), bu_manifest_sha256=digest(reference_file),
                    runs=str(ROOT / 'outputs'), results=str(ROOT / 'results'), scorers=str(args.scorers),
                    source_sha256=hashes, data_sha256=data_hashes, jobs=jobs)
    file = args.output / 'manifest.json'
    file.write_text(json.dumps(manifest, indent=2) + '\n')
    with (args.output / 'supervisor.log').open('w') as log:
        process = subprocess.Popen([args.python, '-u', '-B', str(source / 'runtime/queue_td.py'),
                                    '--manifest', str(file)], cwd=source, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    (args.output / 'supervisor.pid').write_text(str(process.pid) + '\n')
    subprocess.run([args.python, '-B', str(source / 'runtime/queue_bu_shared.py'),
                    '--manifest', str(reference_file), '--td-status', str(args.output / 'status.json'),
                    '--scheduling-lock', manifest['scheduling_lock'], '--attach'], check=True)
    print(json.dumps(dict(supervisor_pid=process.pid, queue=str(args.output),
                         td_jobs=8, bu_import_jobs=8, regimes=['full'], seed=1111)))


if __name__ == '__main__':
    main()
