"""Import one completed full-condition BU reference without training it again."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'vendor/stanza'))
sys.path.insert(0, str(ROOT / 'support/spmrl'))


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def available_splits(reference):
    """Test exports are required; the reference pipeline may not export dev trees."""
    if not (reference / 'test.reference.mrg').is_file():
        raise FileNotFoundError(reference / 'test.reference.mrg')
    return tuple(split for split in ('dev', 'test')
                 if (reference / f'{split}.reference.mrg').is_file())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--language', required=True)
    parser.add_argument('--reference-run', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    from stanza.models.constituency import tree_reader
    from score import score_trees
    config = json.loads((ROOT / 'configs/experiment.json').read_text())
    training_file = args.reference_run / 'training.json'
    training = json.loads(training_file.read_text())
    if training['parser_design'] != 'canonical-bu-bare-word-v1' or training['seed'] != 1111 or training['parser_epochs'] != 10:
        raise ValueError('Reference BU settings differ from the approved configuration')
    stage_file = args.reference_run / 'constituency.pt.training.json'
    stage = json.loads(stage_file.read_text())['arguments']
    if ('--no_retag' not in stage or 'CANONICAL_BOTTOM_UP' not in stage
            or stage[stage.index('--tag_embedding_dim') + 1] != '0'):
        raise ValueError('Reference BU uses an unexpected input/POS condition')
    for name in ('predictions', 'models'):
        (args.output / name).mkdir(parents=True, exist_ok=True)
    results = {}
    exported_splits = available_splits(args.reference_run)
    for split in exported_splits:
        gold_file = args.data / f'{split}.mrg'
        raw_file = args.reference_run / f'{split}.reference.mrg'
        gold = tree_reader.read_tree_file(str(gold_file))
        raw = tree_reader.read_tree_file(str(raw_file))
        if len(gold) != len(raw) or any(g.leaf_labels() != p.leaf_labels() for g, p in zip(gold, raw)):
            raise ValueError(f'Reference BU {split} predictions are incomplete or misaligned')
        destination = args.output / 'predictions'
        shutil.copyfile(gold_file, destination / f'{split}.orig.mrg')
        shutil.copyfile(raw_file, destination / f'{split}.raw.pred.mrg')
        phrase_file = destination / f'{split}.pred.mrg'
        phrase_file.write_text(''.join(str(p.replace_tags(g)) + '\n' for g, p in zip(gold, raw)))
        metrics, _, _ = score_trees(gold, raw)
        results[split] = dict(sentences=len(gold), metrics=metrics, gold_sha256=digest(gold_file),
                              prediction_sha256=digest(phrase_file), raw_prediction_sha256=digest(raw_file))
    for name, reference in [('best.pt', 'constituency.pt'), ('parser-vectors.pt', 'parser-vectors.pt')]:
        target = args.output / 'models' / name
        source = args.reference_run / reference
        if not source.is_file():
            raise FileNotFoundError(source)
        if target.exists() or target.is_symlink():
            if not target.is_symlink() or target.resolve() != source.resolve():
                raise ValueError(f'Unexpected existing model path {target}')
        else:
            target.symlink_to(source.resolve())
    record = dict(status='complete', settings=dict(system='bu', language=args.language, seed=1111,
                  epochs=10, epoch_size=0, protocol='spmrl2027-full-v1', training=config['training'],
                  representations=config['representations'],
                  data={split: digest(args.data / f'{split}.mrg') for split in ('train', 'dev', 'test')}),
                  results=results, reference_run=str(args.reference_run),
                  unavailable_exports={split: 'Reference BU pipeline did not export development predictions'
                                       for split in ('dev',) if split not in exported_splits},
                  reference_training_sha256=digest(training_file), reference_stage_sha256=digest(stage_file))
    temporary = args.output / 'run.json.tmp'
    temporary.write_text(json.dumps(record, indent=2) + '\n')
    temporary.replace(args.output / 'run.json')


if __name__ == '__main__':
    main()
