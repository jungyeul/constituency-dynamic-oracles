"""Train canonical TD/BU on full SPMRL with pretrained representations."""
import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

from representations import DEFAULT_PROFILES, load_profile, resource_arguments, resource_files

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'vendor/stanza'))
sys.path.insert(0, str(ROOT / 'support/spmrl'))
CONFIG = json.loads((ROOT / 'configs/experiment.json').read_text())
CODES = dict(basque='eu', french='fr', german='de', hebrew='he', hungarian='hu',
             korean='ko', polish='pl', swedish='sv')


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def save_json(file, value):
    temporary = file.with_suffix(file.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(file)


def commands(args, profile, files):
    code = CODES[args.language]
    shared = args.shared
    default = ['--lang', code, '--shorthand', f'{code}_spmrl', '--seed', '1111', '--device', args.device]
    pos = default + ['--save_dir', str(shared), '--save_name', 'pos.pt', '--no_pretrain',
                     '--train_file', str(shared / 'train.pos.conllu'),
                     '--eval_file', str(shared / 'dev.pos.conllu'),
                     '--max_steps', str(args.pos_steps), '--fix_eval_interval',
                     '--eval_interval', str(min(100, args.pos_steps))]
    common = default + ['--save_dir', str(args.output / 'models'), '--save_name', 'best.pt',
                        '--transition_scheme', CONFIG['systems'][args.system], '--retag_method', 'xpos',
                        '--oracle_level', '0', '--oracle_frequency', '0', '--oracle_forced_errors', '0',
                        *resource_arguments(files)]
    training = CONFIG['training']
    train = common + ['--mode', 'train', '--train_file', str(args.data / 'train.mrg'),
                      '--eval_file', str(args.data / 'dev.mrg'), '--epochs', str(args.epochs),
                      '--epoch_size', '0', '--no_multistage', '--no_train_remove_duplicates',
                      '--no_check_valid_states', '--checkpoint_save_name', str(args.output / 'models/checkpoint.pt'),
                      '--bert_model', profile['bert_model'], '--bert_hidden_layers', str(training['bert_hidden_layers']),
                      '--no_bert_finetune', '--optim', training['optimizer'],
                      '--learning_rate', str(training['learning_rate']),
                      '--hidden_size', str(training['hidden_size']), '--train_batch_size', str(training['batch_size'])]
    predictions = {split: common + ['--mode', 'predict', '--load_name', str(args.output / 'models/best.pt'),
                                  '--eval_file', str(args.data / f'{split}.mrg'),
                                  '--predict_dir', str(args.output / 'predictions'), '--predict_file', split,
                                  '--predict_output_gold_tags']
                   for split in ('dev', 'test')}
    return pos, train, predictions


def local_tagger(args):
    import stanza
    return stanza.Pipeline(lang=CODES[args.language], dir=str(args.shared),
                           resources_filepath=str(ROOT / 'support/spmrl/resources.json'),
                           processors='tokenize,pos', package=None, device=args.device,
                           download_method=None, allow_unknown_language=True, logging_level='ERROR',
                           tokenize_pretokenized=True, pos_model_path=str(args.shared / 'pos.pt'))


def prepare_pos(args, signature, pos_command):
    from stanza.models import tagger
    from stanza.models.constituency import tree_reader
    from stanza.models.pos import scorer
    from score import pos_score

    args.shared.mkdir(parents=True, exist_ok=True)
    with (args.shared / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        marker = args.shared / 'preprocessing.json'
        pos_sources = [ROOT / 'vendor/stanza/stanza/models/tagger.py',
                       *sorted((ROOT / 'vendor/stanza/stanza/models/pos').glob('*.py')),
                       ROOT / 'support/spmrl/score.py']
        expected = dict(seed=1111, language=args.language, pos_steps=args.pos_steps, data=signature,
                        sources={str(file.relative_to(ROOT)): digest(file) for file in pos_sources})
        if marker.exists():
            if json.loads(marker.read_text()) != expected:
                raise ValueError('Shared POS settings or data changed. Choose a new output root.')
            if not (args.shared / 'pos.pt').is_file():
                raise FileNotFoundError('Shared POS checkpoint is missing')
            return
        if (args.shared / 'pos.pt').exists():
            raise ValueError('Shared POS training was interrupted. Inspect its directory before retrying.')
        for split in ('train', 'dev'):
            trees = tree_reader.read_tree_file(str(args.data / f'{split}.mrg'))
            with (args.shared / f'{split}.pos.conllu').open('w', encoding='utf-8') as file:
                for index, tree in enumerate(trees):
                    file.write(f'# sent_id = {split}-{index + 1}\n')
                    for i, pt in enumerate(tree.yield_preterminals(), 1):
                        word = pt.children[0].label
                        head, relation = ('0', 'root') if i == 1 else ('1', 'dep')
                        file.write('\t'.join([str(i), word, '_', '_', pt.label, '_', head, relation, '_', '_']) + '\n')
                    file.write('\n')
        with patch.object(scorer, 'score', pos_score):
            tagger.main(pos_command)
        save_json(marker, expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--system', choices=('td', 'bu'), required=True)
    parser.add_argument('--language', choices=CODES, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--shared', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--epochs', type=int, default=CONFIG['training']['epochs'])
    parser.add_argument('--resources-dir', type=Path,
                        default=Path(os.environ.get('STANZA_RESOURCES_DIR', Path.home() / 'stanza_resources')))
    parser.add_argument('--representations', type=Path, default=DEFAULT_PROFILES)
    parser.add_argument('--pos-steps', type=int, default=CONFIG['spmrl']['pos_steps'])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--resume', action='store_true')
    mode.add_argument('--evaluate-only', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.epochs < 1 or args.pos_steps < 1:
        parser.error('Epochs and POS steps must be positive')
    for name in ('data', 'output', 'shared', 'resources_dir', 'representations'):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    profile = load_profile(args.representations, args.language)
    if profile['lang'] != CODES[args.language]:
        raise ValueError('Representation profile language differs from the selected treebank')
    files = resource_files(profile, args.resources_dir)
    signature = {split: digest(args.data / f'{split}.mrg') for split in ('train', 'dev', 'test')}
    source = {str(file.relative_to(ROOT)): digest(file) for file in
              [Path(__file__), ROOT / 'scripts/representations.py', ROOT / 'configs/experiment.json',
               *sorted((ROOT / 'vendor/stanza/stanza').rglob('*.py')),
               *sorted((ROOT / 'support/spmrl').glob('*.py')),
               *sorted((ROOT / 'support/spmrl/evaluation').glob('*.py'))]}
    settings = dict(system=args.system, language=args.language, seed=1111, epochs=args.epochs,
                    pos_steps=args.pos_steps, scheme=CONFIG['systems'][args.system],
                    protocol='canonical-pretrained-full-spmrl', source=source, data=signature,
                    representations=profile, representation_config_sha256=digest(args.representations),
                    epoch_size=0, training=CONFIG['training'])
    pos_command, train_command, predictions = commands(args, profile, files)
    if args.dry_run:
        print(json.dumps(dict(settings=settings, pos=pos_command, train=train_command,
                              predictions=predictions), indent=2))
        return
    files = resource_files(profile, args.resources_dir, download=True)
    settings['resource_sha256'] = {name: digest(file) for name, file in files.items()}
    pos_command, train_command, predictions = commands(args, profile, files)
    manifest = args.output / 'run.json'
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        if previous['settings'] != settings:
            raise ValueError('Run settings, sources, or data changed. Choose a new output directory.')
        if previous['status'] == 'complete' and not args.evaluate_only:
            required = [args.output / 'models/best.pt',
                        *[args.output / f'predictions/{split}.pred.mrg' for split in ('dev', 'test')]]
            for file in required:
                if not file.is_file():
                    raise FileNotFoundError(file)
            print(f'Completed run already exists in {args.output}')
            return
        if not (args.resume or args.evaluate_only):
            raise ValueError('Existing run requires --resume or --evaluate-only')
    elif args.output.exists() and any(args.output.iterdir()):
        raise ValueError('Output contains files without a manifest. Choose a new directory.')
    elif args.resume or args.evaluate_only:
        raise FileNotFoundError('Resume/evaluation requires an existing run manifest')
    if args.resume and not (args.output / 'models/checkpoint.pt').is_file():
        raise FileNotFoundError('Cannot resume without the optimizer checkpoint')
    if args.evaluate_only and not (args.output / 'models/best.pt').is_file():
        raise FileNotFoundError('Cannot evaluate without the selected checkpoint')

    from stanza.models import constituency_parser
    from stanza.models.constituency import parser_training, tree_reader
    from score import DevEvaluator, evaluation_metadata, score_trees
    if args.evaluate_only and not (args.shared / 'preprocessing.json').is_file():
        raise FileNotFoundError('Evaluation requires the original shared POS checkpoint and manifest')
    prepare_pos(args, signature, pos_command)
    tagger_pipeline = local_tagger(args)
    for directory in ('models', 'predictions'):
        (args.output / directory).mkdir(parents=True, exist_ok=True)
    record = dict(status='running', settings=settings, commands=dict(train=train_command, predictions=predictions),
                  evaluation=evaluation_metadata(), shared=str(args.shared))
    save_json(manifest, record)
    try:
        with ExitStack() as patches:
            patches.enter_context(patch.object(constituency_parser.retagging, 'build_retag_pipeline',
                                                return_value=[tagger_pipeline]))
            patches.enter_context(patch.object(parser_training, 'EvaluateParser', DevEvaluator))
            patches.enter_context(patch.object(tree_reader, 'read_treebank', tree_reader.read_tree_file))
            patches.enter_context(patch.object(parser_training, 'remove_duplicate_trees',
                                                side_effect=lambda trees, *unused: trees))
            patches.enter_context(patch.object(parser_training, 'remove_singleton_trees',
                                                side_effect=lambda trees: trees))
            if not args.evaluate_only:
                constituency_parser.main(train_command)
            results = {}
            for split, command in predictions.items():
                gold_file = args.data / f'{split}.mrg'
                pred_file = args.output / f'predictions/{split}.pred.mrg'
                # Stanza preserves existing exports. Regenerate them when resuming or rescoring.
                for suffix in ('pred', 'orig', 'raw.pred'):
                    (args.output / f'predictions/{split}.{suffix}.mrg').unlink(missing_ok=True)
                constituency_parser.main(command)
                gold = tree_reader.read_tree_file(str(gold_file))
                predicted = tree_reader.read_tree_file(str(pred_file))
                if len(gold) != len(predicted) or any(g.leaf_labels() != p.leaf_labels()
                                                     for g, p in zip(gold, predicted)):
                    raise ValueError(f'Incomplete or misaligned {split} predictions')
                raw_file = args.output / f'predictions/{split}.raw.pred.mrg'
                raw_trees = tree_reader.read_tree_file(str(raw_file))
                if len(gold) != len(raw_trees) or any(g.leaf_labels() != p.leaf_labels()
                                                     for g, p in zip(gold, raw_trees)):
                    raise ValueError(f'Incomplete or misaligned {split} raw predictions')
                metrics, _, _ = score_trees(gold, raw_trees)
                results[split] = dict(sentences=len(gold), metrics=metrics,
                                      gold_sha256=digest(gold_file), prediction_sha256=digest(pred_file),
                                      raw_prediction_sha256=digest(raw_file))
            record.update(status='complete', results=results)
            save_json(manifest, record)
    except BaseException:
        record['status'] = 'failed'
        save_json(manifest, record)
        raise


if __name__ == '__main__':
    main()
