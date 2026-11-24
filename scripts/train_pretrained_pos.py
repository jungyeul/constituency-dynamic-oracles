"""Train one corpus-specific Stanza XPOS model and cache predicted inputs."""
import argparse
import math
import os
from pathlib import Path
import time

from pretrained_common import (CONFIG, LANGUAGES, SPLITS, digest, load_corpus,
    pos_accuracy, predict_pos, read, restore_rng, rng_state, save_torch,
    seed_everything, sentences, source_signature, runtime_versions, write)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--language', choices=LANGUAGES, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--resources', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    for name in ('data', 'resources', 'output'):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    if args.dry_run:
        print(dict(language=args.language, pos=CONFIG['pos_training'], resources=CONFIG['language_resources'][args.language]))
        return
    import torch
    from stanza.models import tagger
    from stanza.models.common import utils
    from stanza.models.pos.trainer import Trainer
    seed_everything(args.device)
    assets = read(args.resources / (args.language + '.json'))
    trees = load_corpus(args.data)
    if args.smoke:
        trees = {split: rows[:12] for split, rows in trees.items()}
    rows = {split: sentences(value) for split, value in trees.items()}
    folder = args.output
    folder.mkdir(parents=True, exist_ok=True)
    settings = dict(language=args.language, seed=1111, protocol='shared-pretrained-xpos-v1',
        training=CONFIG['pos_training'], assets=assets, source=source_signature(), runtime=runtime_versions(),
        data={split: digest(args.data / (split + '.mrg')) for split in SPLITS}, smoke=args.smoke)
    if (folder / 'ready.json').exists():
        if read(folder / 'ready.json')['settings'] != settings:
            raise ValueError('Completed POS model has incompatible settings')
        return
    if (folder / 'run.json').exists() and read(folder / 'run.json')['settings'] != settings:
        raise ValueError('POS training settings changed')
    write(folder / 'run.json', dict(status='running', settings=settings))
    for split in SPLITS:
        with (folder / (split + '.gold.conllu')).open('w') as out:
            for index, row in enumerate(rows[split], 1):
                out.write(f'# sent_id = {split}-{index}\n')
                for i, (word, tag) in enumerate(row, 1):
                    if any(c.isspace() for c in word):
                        raise ValueError('Whitespace inside a prepared token')
                    out.write('\t'.join([str(i), word, '_', '_', tag, '_', '_', '_', '_', '_']) + '\n')
                out.write('\n')
    command = ['--lang', assets['code'], '--shorthand', assets['code'] + '_spmrl',
        '--seed', '1111', '--device', args.device, '--augment_nopunct', '0',
        '--wordvec_pretrain_file', assets['pretrain']['path'],
        '--bert_model', assets['pos_transformer']['path'], '--max_steps', '50000',
        '--max_steps_before_stop', '3000', '--fix_eval_interval', '--eval_interval', '100',
        '--batch_size', '64', '--save_dir', str(folder), '--save_name', 'best.pt',
        '--train_file', str(folder / 'train.gold.conllu'), '--eval_file', str(folder / 'dev.gold.conllu')]
    if 'forward_charlm' in assets:
        command += ['--charlm', '--charlm_forward_file', assets['forward_charlm']['path'],
                    '--charlm_backward_file', assets['backward_charlm']['path']]
    config = tagger.parse_args(command)
    pretrain = tagger.load_pretrain(config)
    config['word_cutoff'] = utils.update_word_cutoff(pretrain, config['word_cutoff'])
    vocab, datasets, batches = tagger.load_training_data(config, pretrain)
    trainer = Trainer(args=config, vocab=vocab, pretrain=pretrain, device=args.device)
    first, step, best_score, best_step, anchor, second = 1, 0, -1., 0, 0, False
    last = folder / 'last.pt'

    def switch_optimizer():
        trainer.optimizers = utils.get_split_optimizer('amsgrad', trainer.model, lr=config['lr'],
            betas=(.9, config['beta2']), eps=1e-6, weight_decay=config['second_weight_decay'])

    if last.exists():
        saved = torch.load(last, map_location='cpu', weights_only=True)
        if saved['settings'] != settings:
            raise ValueError('POS checkpoint settings changed')
        restored = trainer.model.load_state_dict(saved['model'], strict=False)
        if restored.unexpected_keys or any(k.split('.')[0] not in trainer.model.unsaved_modules
                                          for k in restored.missing_keys):
            raise ValueError('POS checkpoint lost trainable weights')
        second = saved['second']
        if second:
            switch_optimizer()
        for name, optimizer in trainer.optimizers.items():
            optimizer.load_state_dict(saved['optimizers'][name])
        first, step, best_score, best_step, anchor = (saved['epoch'] + 1, saved['step'],
            saved['best_score'], saved['best_step'], saved['anchor'])
        restore_rng(saved['rng'])
        del saved
    cap, interval = (2, 1) if args.smoke else (50000, 100)
    stopped = None
    epoch = first - 1
    while step < cap and stopped is None:
        epoch += 1
        started, seen = time.monotonic(), 0
        for batch_index, batch in enumerate(batches):
            step += 1
            loss = trainer.update(batch)
            if not math.isfinite(loss):
                raise ValueError('Non-finite POS loss')
            seen += len(batch[-1])
            if batch_index % 100 == 0:
                print(dict(event='pos_train', epoch=epoch, step=step, loss=loss), flush=True)
            if step % interval == 0 or step == cap:
                dev = pos_accuracy(rows['dev'], predict_pos(trainer, rows['dev'], pretrain, strict=False))
                if dev['accuracy'] > best_score:
                    best_score, best_step, anchor = dev['accuracy'], step, step
                    temporary = folder / 'best.pt.tmp'
                    trainer.save(str(temporary))
                    if not temporary.is_file():
                        raise ValueError('POS checkpoint was not saved')
                    os.replace(temporary, folder / 'best.pt')
                write(folder / 'updates' / f'{step:06d}.json', dict(step=step, epoch=epoch,
                    dev=dev, best_step=best_step, second_optimizer=second))
                print(dict(event='pos_dev', step=step, dev=dev, best_step=best_step), flush=True)
            if step - anchor >= 3000:
                if not second:
                    switch_optimizer()
                    second, anchor = True, step
                else:
                    stopped = '3000_updates_without_improvement_after_optimizer_switch'
            if step >= cap:
                stopped = 'maximum_updates'
            if stopped:
                break
        if seen != len(rows['train']) and stopped is None:
            raise ValueError('Incomplete POS training pass')
        # Frozen encoders are reconstructed from the pinned assets on resume.
        state = trainer.model.state_dict()
        state = {k: v for k, v in state.items() if k.split('.')[0] not in trainer.model.unsaved_modules}
        save_torch(last, dict(settings=settings, epoch=epoch, step=step, best_score=best_score,
            best_step=best_step, anchor=anchor, second=second, model=state,
            optimizers={name: opt.state_dict() for name, opt in trainer.optimizers.items()}, rng=rng_state()))
        print(dict(event='pos_epoch', epoch=epoch, step=step, seen=seen,
                   seconds=time.monotonic() - started), flush=True)
    del trainer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    trainer = Trainer(model_file=str(folder / 'best.pt'), pretrain=pretrain, device=args.device)
    reports, artifacts = {}, {'best.pt': digest(folder / 'best.pt')}
    for split in SPLITS:
        tags = predict_pos(trainer, rows[split], pretrain, strict=not args.smoke)
        reports[split] = dict(sentences=len(rows[split]), **pos_accuracy(rows[split], tags))
        tagged = [tree.replace_tags(predicted) for tree, predicted in zip(trees[split], tags, strict=True)]
        path = folder / (split + '.predicted.mrg')
        path.write_text(''.join(str(tree) + '\n' for tree in tagged))
        path_json = folder / (split + '.predicted.jsonl')
        with path_json.open('w') as out:
            for i, (row, predicted) in enumerate(zip(rows[split], tags, strict=True), 1):
                out.write(__import__('json').dumps(dict(id=f'{split}-{i}',
                    tokens=[[word, tag] for (word, _), tag in zip(row, predicted, strict=True)]), ensure_ascii=False) + '\n')
        artifacts[path.name] = digest(path)
        artifacts[path_json.name] = digest(path_json)
    write(folder / 'ready.json', dict(status='complete', settings=settings, steps=step,
        best_step=best_step, best_dev_accuracy=best_score, stopping=stopped,
        splits=reports, artifacts=artifacts))
    write(folder / 'run.json', dict(status='complete', settings=settings, steps=step))
    print(dict(event='pos_ready', language=args.language, steps=step, reports=reports), flush=True)


if __name__ == '__main__':
    main()
