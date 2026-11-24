"""Archived bare-word TD/BU protocol; current paired-input parsing uses spmrl_paired.py."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'vendor/stanza'))
sys.path.insert(0, str(ROOT / 'support/spmrl'))
CONFIG = json.loads((ROOT / 'configs/bare-word.json').read_text())
CODES = dict(basque='eu', french='fr', german='de', hebrew='he', hungarian='hu',
             korean='ko', polish='pl', swedish='sv')


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def save_json(file, value):
    temporary = file.with_suffix(file.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(file)


def commands(args):
    code = CODES[args.language]
    models = args.output / 'models'
    common = ['--lang', code, '--shorthand', code + '_spmrl', '--seed', '1111',
              '--device', args.device, '--save_dir', str(models), '--save_name', 'best.pt',
              '--transition_scheme', CONFIG['systems'][args.system], '--no_retag',
              '--tag_embedding_dim', '0', '--wordvec_pretrain_file', str(models / 'parser-vectors.pt'),
              '--oracle_level', '0', '--oracle_frequency', '0', '--oracle_forced_errors', '0']
    training = CONFIG['training']
    train = common + ['--mode', 'train', '--train_file', str(args.data / 'train.mrg'),
                      '--eval_file', str(args.data / 'dev.mrg'), '--epochs', str(args.epochs),
                      '--epoch_size', '0', '--no_multistage', '--no_train_remove_duplicates',
                      '--no_check_valid_states', '--hidden_size', str(training['hidden_size']),
                      '--train_batch_size', str(training['batch_size']), '--eval_batch_size', str(training['eval_batch_size']),
                      '--optim', training['optimizer'], '--learning_rate', str(training['learning_rate']),
                      '--checkpoint_save_name', str(models / 'checkpoint.pt')]
    predictions = {split: common + ['--mode', 'predict', '--load_name', str(models / 'best.pt'),
                                  '--eval_batch_size', str(training['eval_batch_size']),
                                  '--eval_file', str(args.data / f'{split}.mrg'),
                                  '--predict_dir', str(args.output / 'predictions'),
                                  '--predict_file', split, '--predict_output_gold_tags']
                   for split in ('dev', 'test')}
    return train, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--system', choices=('td', 'bu'), required=True)
    parser.add_argument('--language', choices=CODES, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--epochs', type=int, default=CONFIG['training']['epochs'])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--resume', action='store_true')
    mode.add_argument('--evaluate-only', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('Epochs must be positive')
    for name in ('data', 'output'):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    signature = {split: digest(args.data / f'{split}.mrg') for split in ('train', 'dev', 'test')}
    source_files = [Path(__file__), ROOT / 'configs/bare-word.json', ROOT / 'configs/spmrl2027-reference.json',
                    *sorted((ROOT / 'vendor/stanza/stanza').rglob('*.py')),
                    *sorted((ROOT / 'support/spmrl').glob('*.py')),
                    *sorted((ROOT / 'support/spmrl/evaluation').glob('*.py'))]
    settings = dict(system=args.system, language=args.language, seed=1111, epochs=args.epochs,
                    epoch_size=0, scheme=CONFIG['systems'][args.system], protocol='spmrl2027-full-v1',
                    training=CONFIG['training'], representations=CONFIG['representations'],
                    source={str(file.relative_to(ROOT)): digest(file) for file in source_files}, data=signature)
    train, predictions = commands(args)
    if args.dry_run:
        print(json.dumps(dict(settings=settings, train=train, predictions=predictions), indent=2))
        return
    manifest = args.output / 'run.json'
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        if previous['settings'] != settings:
            raise ValueError('Run sources, data, or settings changed. Choose a new output directory.')
        if previous['status'] == 'complete' and not args.evaluate_only:
            for file in [args.output / 'models/best.pt', *[args.output / f'predictions/{split}.raw.pred.mrg'
                                                          for split in ('dev', 'test')]]:
                if not file.is_file():
                    raise FileNotFoundError(file)
            return
        if not (args.resume or args.evaluate_only):
            raise ValueError('Existing run requires --resume or --evaluate-only')
    elif args.output.exists() and any(args.output.iterdir()):
        raise ValueError('Output has files without a manifest. Choose a fresh directory.')
    elif args.resume or args.evaluate_only:
        raise FileNotFoundError('Resume/evaluation requires an existing manifest')
    if args.evaluate_only and not (args.output / 'models/best.pt').is_file():
        raise FileNotFoundError('Selected checkpoint is missing')
    if args.resume and not (args.output / 'models/checkpoint.pt').is_file() and (args.output / 'models/best.pt').exists():
        raise FileNotFoundError('A selected model exists without its resumable optimizer checkpoint')

    from stanza.models import constituency_parser
    from stanza.models.common.pretrain import Pretrain
    from stanza.models.constituency import tree_reader
    from score import evaluation_metadata, score_trees
    for name in ('models', 'predictions'):
        (args.output / name).mkdir(parents=True, exist_ok=True)
    vectors = args.output / 'models/parser-vectors.pt'
    if not vectors.exists():
        with TemporaryDirectory() as temporary:
            text = Path(temporary) / 'neutral.vec'
            text.write_text('1 1\nunused 0.0\n')
            Pretrain(str(vectors), str(text)).load()
    record = dict(status='running', settings=settings, commands=dict(train=train, predictions=predictions),
                  evaluation=evaluation_metadata())
    save_json(manifest, record)
    try:
        if not args.evaluate_only:
            constituency_parser.main(train)
        results = {}
        for split, command in predictions.items():
            for suffix in ('pred', 'orig', 'raw.pred'):
                (args.output / f'predictions/{split}.{suffix}.mrg').unlink(missing_ok=True)
            constituency_parser.main(command)
            gold_file = args.data / f'{split}.mrg'
            raw_file = args.output / f'predictions/{split}.raw.pred.mrg'
            phrase_file = args.output / f'predictions/{split}.pred.mrg'
            gold = tree_reader.read_tree_file(str(gold_file))
            raw = tree_reader.read_tree_file(str(raw_file))
            if len(gold) != len(raw) or any(g.leaf_labels() != p.leaf_labels() for g, p in zip(gold, raw)):
                raise ValueError(f'Incomplete or misaligned {split} predictions')
            metrics, _, _ = score_trees(gold, raw)
            results[split] = dict(sentences=len(gold), metrics=metrics, gold_sha256=digest(gold_file),
                                  prediction_sha256=digest(phrase_file), raw_prediction_sha256=digest(raw_file))
        record.update(status='complete', results=results)
        save_json(manifest, record)
    except BaseException:
        record['status'] = 'failed'
        save_json(manifest, record)
        raise


if __name__ == '__main__':
    main()
