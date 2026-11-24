"""Extend a full-SPMRL TD/BU parser from its existing optimizer checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'vendor/stanza'), str(ROOT/'support/spmrl'), str(ROOT/'scripts')]
sys.setrecursionlimit(max(sys.getrecursionlimit(), 10000))
from runtime.extension_training import DevelopmentMonitor, read_history, save_json
from scripts.spmrl_static import commands, CONFIG


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--system', choices=('td','bu'))
    parser.add_argument('--language', choices=CONFIG['spmrl']['languages'])
    parser.add_argument('--data', type=Path)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--baseline-log', type=Path, nargs='+')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.spec:
        job = json.loads(args.spec.read_text())
    else:
        if not all([args.system,args.language,args.data,args.baseline,args.baseline_log,args.output]):
            parser.error('Provide --system, --language, --data, --baseline, --baseline-log, and --output')
        policy=json.loads((ROOT/'configs/extensions.json').read_text())
        job=dict(system=args.system,language=args.language,seed=policy['seed'],
            data=str(args.data.resolve()),output=str(args.output.resolve()),
            checkpoint=str((args.baseline/'models/checkpoint.pt').resolve()),
            best=str((args.baseline/'models/best.pt').resolve()),
            vectors=str((args.baseline/'models/parser-vectors.pt').resolve()),
            baseline_logs=[str(p.resolve()) for p in args.baseline_log],device=args.device,
            training_trees=sum(bool(line.strip()) for line in (args.data/'train.mrg').open()),
            total_pass_cap=policy['total_pass_cap'],patience=policy['patience'])
    output, data = Path(job['output']), Path(job['data'])
    cap, patience = job['total_pass_cap'], job['patience']
    if job['seed'] != 1111 or cap > 200 or cap < 10 or patience != 20:
        raise ValueError('Extension differs from the explicitly authorized seed or pass budget')
    if args.dry_run:
        options=SimpleNamespace(system=job['system'],language=job['language'],data=data,output=output,
            device=job.get('device','cuda:0'),epochs=cap)
        train,predictions=commands(options)
        print(json.dumps(dict(seed=1111,total_pass_cap=cap,patience=patience,
            resume_checkpoint=job['checkpoint'],train=train,predictions=predictions),indent=2))
        return
    import torch
    from stanza.models import constituency_parser
    from stanza.models.constituency import tree_reader
    from score import score_trees
    for name in ('models', 'predictions'):
        (output/name).mkdir(parents=True, exist_ok=True)
    manifest = output/'run.json'
    checkpoint_file, best_file = output/'models/checkpoint.pt', output/'models/best.pt'
    source_files = [Path(__file__), ROOT/'runtime/extension_training.py', ROOT/'scripts/spmrl_static.py',
                    ROOT/'configs/experiment.json', ROOT/'configs/extensions.json',
                    *sorted((ROOT/'vendor/stanza/stanza').rglob('*.py')),
                    *sorted((ROOT/'support/spmrl').rglob('*.py'))]
    settings = dict(system=job['system'], language=job['language'], seed=1111, epochs=cap,
        epoch_size=0, scheme=CONFIG['systems'][job['system']], protocol='spmrl2027-full-extension-v1',
        training=dict(CONFIG['training'],epochs=cap,early_stopping_patience=patience), representations=CONFIG['representations'],
        total_pass_cap=cap, early_stopping_patience=patience,
        source={str(p.relative_to(ROOT)):digest(p) for p in source_files},
        data={split:digest(data/f'{split}.mrg') for split in ('train','dev','test')})
    previous = json.loads(manifest.read_text()) if manifest.exists() else None
    if previous and previous['settings'] != settings:
        raise ValueError('Extension configuration, data, or training source changed')
    if previous and previous['status'] == 'complete':
        return
    if previous:
        if not checkpoint_file.is_file():
            raise FileNotFoundError('An interrupted extension has no resumable optimizer checkpoint')
        provenance = previous['baseline']
        history = previous['baseline_history']
    else:
        baseline_checkpoint = Path(job['checkpoint'])
        checkpoint = torch.load(baseline_checkpoint, map_location='cpu', weights_only=True)
        expected = CONFIG['systems'][job['system']]
        config = checkpoint['params']['config']
        if (checkpoint['epochs_trained'] != 10 or config['seed'] != 1111
            or config['transition_scheme'] != expected or config['tag_embedding_dim'] != 0
            or config['epoch_size'] != job['training_trees']):
            raise ValueError('Baseline is not the matching completed ten-full-pass configuration')
        if not checkpoint.get('optimizer_state_dict') or not checkpoint.get('scheduler_state_dict'):
            raise ValueError('Baseline has no resumable optimizer/scheduler state')
        history = read_history(job['baseline_logs'], 10)
        provenance = dict(checkpoint=str(baseline_checkpoint), checkpoint_sha256=digest(baseline_checkpoint),
            selected_model=job['best'], selected_model_sha256=digest(Path(job['best'])),
            resumed_passes=10, best_epoch=checkpoint['best_epoch'], best_dev_f1=checkpoint['best_f1'],
            logs={name:digest(Path(name)) for name in job['baseline_logs']})
        for source, target in [(baseline_checkpoint,checkpoint_file),(Path(job['best']),best_file),
                                (Path(job['vectors']),output/'models/parser-vectors.pt')]:
            temporary = target.with_suffix(target.suffix+'.copying')
            shutil.copyfile(source,temporary); temporary.replace(target)
        del checkpoint
    record = dict(status='running', settings=settings, baseline=provenance, baseline_history=history)
    save_json(manifest,record)
    checkpoint = torch.load(checkpoint_file,map_location='cpu',weights_only=True)
    monitor = DevelopmentMonitor(checkpoint,history,checkpoint_file,output/'development-history.json',cap,patience)
    del checkpoint
    options = SimpleNamespace(system=job['system'],language=job['language'],data=data,output=output,device=job.get('device','cuda:0'),epochs=cap)
    train, predictions = commands(options)
    record['commands'] = dict(train=train,predictions=predictions)
    save_json(manifest,record)
    try:
        monitor.install()
        try:
            constituency_parser.main(train)
        finally:
            monitor.uninstall()
        results = {}
        for split, command in predictions.items():
            for suffix in ('pred','orig','raw.pred'):
                (output/f'predictions/{split}.{suffix}.mrg').unlink(missing_ok=True)
            constituency_parser.main(command)
            gold_file, raw_file, phrase_file = [data/f'{split}.mrg',output/f'predictions/{split}.raw.pred.mrg',output/f'predictions/{split}.pred.mrg']
            gold, raw = tree_reader.read_tree_file(str(gold_file)),tree_reader.read_tree_file(str(raw_file))
            if len(gold)!=len(raw) or any(g.leaf_labels()!=p.leaf_labels() for g,p in zip(gold,raw)):
                raise ValueError('Incomplete or misaligned extension predictions')
            metrics,_,_ = score_trees(gold,raw)
            results[split]=dict(sentences=len(gold),metrics=metrics,gold_sha256=digest(gold_file),
                prediction_sha256=digest(phrase_file),raw_prediction_sha256=digest(raw_file))
        record.update(status='complete',results=results,completed_passes=monitor.completed,
            best_epoch=monitor.best_epoch,best_dev_f1=monitor.best_f1,stop_reason=monitor.reason)
        save_json(manifest,record)
    except BaseException:
        record['status']='failed';save_json(manifest,record)
        raise


if __name__=='__main__':
    main()
