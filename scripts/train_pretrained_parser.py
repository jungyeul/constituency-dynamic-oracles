"""Train canonical paired-input TD/BU with the shared pretrained protocol."""
import argparse
from pathlib import Path
import shutil

from pretrained_common import (CONFIG, LANGUAGES, SPLITS, digest, parser_runtime,
    read, seed_everything, source_signature, runtime_versions, write)


def commands(args, assets):
    code = assets['code']
    models = args.output / 'models'
    common = ['--lang', code, '--shorthand', code + '_spmrl', '--seed', '1111',
        '--device', args.device, '--save_dir', str(models), '--save_name', 'best.pt',
        '--transition_scheme', CONFIG['systems'][args.system], '--no_retag',
        '--tag_embedding_dim', '20', '--wordvec_pretrain_file', assets['pretrain']['path'],
        '--bert_model', assets['parser_transformer']['path'], '--bert_hidden_layers', '4',
        '--bert_finetune', '--use_peft', '--lora_rank', '64', '--lora_alpha', '128',
        '--lora_dropout', '0.1', '--lora_target_modules', 'query,value,output.dense,intermediate.dense',
        '--oracle_level', '0', '--oracle_frequency', '0', '--oracle_forced_errors', '0']
    if 'forward_charlm' in assets:
        common += ['--charlm_forward_file', assets['forward_charlm']['path'],
                   '--charlm_backward_file', assets['backward_charlm']['path']]
    train = common + ['--mode', 'train', '--train_file', str(args.pos / 'train.predicted.mrg'),
        '--eval_file', str(args.pos / 'dev.predicted.mrg'), '--epochs', str(1 if args.smoke else 10),
        '--epoch_size', '0', '--no_multistage', '--no_train_remove_duplicates', '--no_check_valid_states',
        '--hidden_size', '512', '--num_lstm_layers', '2', '--num_tree_lstm_layers', '1',
        '--delta_embedding_dim', '100', '--pattn_num_layers', '0', '--lattn_d_proj', '0',
        '--train_batch_size', '16', '--eval_batch_size', '16', '--loss', 'cross', '--optim', 'adamw',
        '--learning_rate', '.001', '--learning_weight_decay', '0', '--bert_learning_rate', '.02',
        '--checkpoint_save_name', str(models / 'checkpoint.pt')]
    predict = {split: common + ['--mode', 'predict', '--load_name', str(models / 'best.pt'),
        '--eval_batch_size', '16', '--eval_file', str(args.pos / (split + '.predicted.mrg')),
        '--predict_dir', str(args.output / 'predictions'), '--predict_file', split]
        for split in ('dev', 'test')}
    return train, predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--system', choices=('bu', 'td'), required=True)
    parser.add_argument('--language', choices=LANGUAGES, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--resources', type=Path, required=True)
    parser.add_argument('--pos', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--evaluate-only', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    for name in ('data', 'resources', 'pos', 'output'):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    if args.dry_run:
        print(dict(system=args.system, language=args.language, training=CONFIG['training'],
                   representations=CONFIG['representations'], shared_pos=str(args.pos)))
        return
    import torch
    from stanza.models import constituency_parser
    from stanza.models.constituency import tree_reader
    from stanza.models.constituency.trainer import Trainer
    from score import score_trees
    seed_everything(args.device)
    assets = read(args.resources / (args.language + '.json'))
    ready = read(args.pos / 'ready.json')
    if ready['status'] != 'complete' or ready['settings']['smoke'] != args.smoke:
        raise ValueError('Parser requires a compatible completed POS model')
    for name, checksum in ready['artifacts'].items():
        if digest(args.pos / name) != checksum:
            raise ValueError('Frozen POS cache changed')
    for split in SPLITS:
        if ready['settings']['data'][split] != digest(args.data / (split + '.mrg')):
            raise ValueError('POS model trained on a different corpus split')
    settings = dict(system=args.system, language=args.language, seed=1111,
        protocol='pretrained-paired-v1', epochs=1 if args.smoke else 10,
        pos_ready_sha256=digest(args.pos / 'ready.json'), assets=assets,
        training=CONFIG['training'], representations=CONFIG['representations'],
        source=source_signature(), runtime=runtime_versions(), smoke=args.smoke)
    path = args.output / 'run.json'
    if path.exists():
        old = read(path)
        if old['settings'] != settings:
            raise ValueError('Parser source, settings or shared POS inputs changed')
        if old['status'] == 'complete' and not args.evaluate_only:
            return
    elif args.evaluate_only:
        raise FileNotFoundError('No parser run to evaluate')
    for name in ('models', 'predictions'):
        (args.output / name).mkdir(parents=True, exist_ok=True)
    train, predictions = commands(args, assets)
    write(path, dict(status='running', settings=settings, commands=dict(train=train, predictions=predictions)))
    try:
        with parser_runtime(args.output / 'adapter-validation.json'):
            if not args.evaluate_only:
                constituency_parser.main(train)
            saved = torch.load(args.output / 'models/checkpoint.pt', map_location='cpu', weights_only=True)
            if saved['epochs_trained'] != (1 if args.smoke else 10):
                raise ValueError('Parser did not finish the full pass budget')
            report = dict(epochs=saved['epochs_trained'], best_epoch=saved['best_epoch'], best_dev_f1=saved['best_f1'])
            del saved
            results = {}
            for split, command in predictions.items():
                for suffix in ('pred', 'orig', 'raw.pred'):
                    (args.output / f'predictions/{split}.{suffix}.mrg').unlink(missing_ok=True)
                constituency_parser.main(command)
                raw_path = args.output / f'predictions/{split}.pred.mrg'
                raw_trees = tree_reader.read_tree_file(str(raw_path))
                gold = tree_reader.read_tree_file(str(args.data / (split + '.mrg')))
                tagged = tree_reader.read_tree_file(str(args.pos / (split + '.predicted.mrg')))
                if args.smoke:
                    gold = gold[:12]
                if len(raw_trees) != len(gold):
                    raise ValueError('Incomplete parser evaluation')
                scored = []
                for original, prediction, supplied in zip(gold, raw_trees, tagged, strict=True):
                    if original.leaf_labels() != prediction.leaf_labels():
                        raise ValueError('Parser changed supplied tokens')
                    tags = [pt.label for pt in prediction.yield_preterminals()]
                    if tags != [pt.label for pt in supplied.yield_preterminals()]:
                        raise ValueError('Parser changed supplied predicted POS')
                    scored.append(prediction.replace_tags([pt.label for pt in original.yield_preterminals()]))
                shutil.copyfile(raw_path, args.output / f'predictions/{split}.raw.pred.mrg')
                raw_path.write_text(''.join(str(tree) + '\n' for tree in scored))
                original_path = args.output / f'predictions/{split}.orig.mrg'
                if args.smoke:
                    original_path.write_text(''.join(str(tree) + '\n' for tree in gold))
                else:
                    shutil.copyfile(args.data / (split + '.mrg'), original_path)
                metrics, _, _ = score_trees(gold, raw_trees)
                results[split] = dict(sentences=len(gold), metrics=metrics)
            selected = Trainer.load(str(args.output / 'models/best.pt'), args={'device': args.device})
            model = selected.model
            model.eval()
            supplied = [list(t.yield_preterminals()) for t in tagged[:2]]
            with torch.no_grad():
                states = model.initial_state_from_preterminals(supplied, [None] * len(supplied), [None] * len(supplied))
                logits, _, _ = model.predict(states, is_legal=False)
            if not torch.isfinite(logits).all():
                raise ValueError('Restored pretrained parser has non-finite logits')
            report['checkpoint_restore'] = True
        write(path, dict(status='complete', settings=settings, training=report, results=results))
        print(dict(event='parser_complete', system=args.system, language=args.language, training=report, results=results), flush=True)
    except BaseException:
        write(path, dict(status='failed', settings=settings))
        raise


if __name__ == '__main__':
    main()
