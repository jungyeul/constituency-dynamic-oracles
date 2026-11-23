"""Run canonical TD/BU experiments for the dynamic-oracle comparison."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from scripts.representations import DEFAULT_PROFILES, load_profile

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / 'configs/experiment.json').read_text())
LANGUAGES = tuple(CONFIG['spmrl']['languages'])


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--systems', nargs='+', choices=('td', 'bu'), default=('td', 'bu'))
    parser.add_argument('--datasets', nargs='+', choices=('penn', 'spmrl', 'ptb', 'ctb', *LANGUAGES),
                        default=('penn', 'spmrl'))
    parser.add_argument('--oracle', choices=CONFIG['oracles'], default='static')
    parser.add_argument('--seed', type=int, choices=(1111,), default=1111)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--data', type=Path, default=ROOT / 'data')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs')
    parser.add_argument('--scorers', type=Path, default=ROOT / 'scorers')
    parser.add_argument('--resources-dir', type=Path)
    parser.add_argument('--representations', type=Path, default=DEFAULT_PROFILES)
    core = parser.add_mutually_exclusive_group()
    core.add_argument('--corenlp-home', type=Path)
    core.add_argument('--install-corenlp', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--resume', action='store_true')
    mode.add_argument('--evaluate-only', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    datasets = []
    for name in args.datasets:
        datasets.extend(('ptb', 'ctb') if name == 'penn' else LANGUAGES if name == 'spmrl' else (name,))
    datasets = list(dict.fromkeys(datasets))
    oracle = CONFIG['oracles'][args.oracle]
    if oracle['status'] != 'implemented' and not args.dry_run:
        parser.error(f"{args.oracle} {oracle['name']} is planned. Its training implementation is pending.")
    data = args.data.expanduser().resolve()
    output = args.output.expanduser().resolve()
    scorers = args.scorers.expanduser().resolve()
    representations = args.representations.expanduser().resolve()
    if not args.dry_run and not (scorers / 'EVALB/evalb').is_file():
        parser.error('Build the pinned EVALB binary under scorers/EVALB, as described in README.md')
    for dataset in datasets:
        directory = data / ('penn/PTB_3' if dataset == 'ptb' else
                            'penn/CTB_5.1' if dataset == 'ctb' else f'spmrl/{dataset}')
        prefix = 'en_ptb_' if dataset == 'ptb' else 'zh_ctb_' if dataset == 'ctb' else ''
        for split in ('train', 'dev', 'test'):
            if not (directory / f'{prefix}{split}.mrg').is_file():
                parser.error(f'Missing {dataset} {split} data in {directory}')
    env = dict(os.environ)
    env['PYTHONPATH'] = str(ROOT / 'vendor/stanza') + os.pathsep + env.get('PYTHONPATH', '')
    for system in dict.fromkeys(args.systems):
        for dataset in datasets:
            target = output / args.oracle / system / dataset / 'seed_1111'
            if oracle['status'] != 'implemented':
                print(json.dumps(dict(system=system, dataset=dataset, seed=1111, oracle=args.oracle,
                                      name=oracle['name'], status=oracle['status'], output=str(target))))
                continue
            if dataset in ('ptb', 'ctb'):
                profile = load_profile(representations, dataset)
                training = CONFIG['training']
                directory, prefix = ('PTB_3', 'en_ptb') if dataset == 'ptb' else ('CTB_5.1', 'zh_ctb')
                command = [sys.executable, str(ROOT / f'vendor/stanza/scripts/run_canonical_{system}_{dataset}.py'),
                           '--seed', '1111', '--output-dir', str(target), '--device', args.device,
                           '--epochs', str(training['epochs']), '--epoch-size', str(training['epoch_size']),
                           '--batch-size', str(training['batch_size']), '--hidden-size', str(training['hidden_size']),
                           '--learning-rate', str(training['learning_rate']), '--bert-model', profile['bert_model'],
                           '--bert-hidden-layers', str(training['bert_hidden_layers'])]
                for split in ('train', 'dev', 'test'):
                    command += ['--' + split, str(data / 'penn' / directory / f'{prefix}_{split}.mrg')]
                for name in ('resources_dir', 'corenlp_home'):
                    value = getattr(args, name)
                    if value is not None:
                        command += ['--' + name.replace('_', '-'), str(value.expanduser().resolve())]
                if args.install_corenlp:
                    command.append('--install-corenlp')
                for option in ('pretrain_file', 'charlm_forward_file', 'charlm_backward_file'):
                    if profile.get(option):
                        flag = {'pretrain_file': '--pretrain', 'charlm_forward_file': '--charlm-forward',
                                'charlm_backward_file': '--charlm-backward'}[option]
                        command += [flag, str(Path(profile[option]).expanduser().resolve())]
                if not profile.get('charlm') and not profile.get('charlm_forward_file'):
                    command += ['--charlm', 'none']
            else:
                command = [sys.executable, str(ROOT / 'scripts/spmrl_static.py'), '--system', system,
                           '--language', dataset, '--data', str(data / 'spmrl' / dataset),
                           '--output', str(target), '--shared', str(output / 'preprocessing' / dataset / 'seed_1111'),
                           '--device', args.device, '--representations', str(representations)]
                if args.resources_dir is not None:
                    command += ['--resources-dir', str(args.resources_dir.expanduser().resolve())]
            for name in ('resume', 'evaluate_only', 'dry_run'):
                if getattr(args, name):
                    command.append('--' + name.replace('_', '-'))
            print(shlex.join(command), flush=True)
            scoring = [sys.executable, str(ROOT / 'scripts/score_runs.py'), '--runs', str(output),
                       '--scorers', str(scorers), '--oracle', args.oracle, '--systems', system,
                       '--datasets', dataset]
            if args.dry_run:
                subprocess.run(command, cwd=ROOT, env=env, check=True)
                print(shlex.join(scoring), flush=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            log_file = target.parent / 'seed_1111.console.log'
            with log_file.open('a' if args.resume or args.evaluate_only else 'w') as log:
                with subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, text=True, encoding='utf-8',
                                      errors='replace') as process:
                    try:
                        for line in process.stdout:
                            print(line, end='', flush=True)
                            log.write(line)
                        status = process.wait()
                    except BaseException:
                        process.terminate()
                        process.wait()
                        raise
            if status:
                raise subprocess.CalledProcessError(status, command)
            subprocess.run(scoring, cwd=ROOT, env=env, check=True)
    if not args.dry_run:
        subprocess.run([sys.executable, str(ROOT / 'scripts/aggregate_results.py'), '--runs', str(output),
                        '--representations', str(representations)],
                       cwd=ROOT, env=env, check=True)


if __name__ == '__main__':
    try:
        main()
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
