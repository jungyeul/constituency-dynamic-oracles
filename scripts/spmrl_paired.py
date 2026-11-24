"""Train constituency structure from the shared Stanza-predicted POS inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'vendor/stanza'),str(ROOT/'support/spmrl')]
sys.setrecursionlimit(max(sys.getrecursionlimit(),10000))
CONFIG=json.loads((ROOT/'configs/paired-lexical.json').read_text())
CODES=dict(basque='eu',french='fr',german='de',hebrew='he',hungarian='hu',korean='ko',polish='pl',swedish='sv')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path,value):
    temporary=path.with_suffix(path.suffix+'.tmp');temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


def tagger(language,model,device):
    import stanza
    return stanza.Pipeline(lang=CODES[language],dir=str(ROOT/'support/spmrl'),
        resources_filepath=str(ROOT/'support/spmrl/resources.json'),processors='tokenize,pos',package=None,
        tokenize_pretokenized=True,pos_model_path=str(model),device=device,download_method=None,
        allow_unknown_language=True,logging_level='ERROR')


def commands(args):
    code=CODES[args.language];models=args.output/'models'
    common=['--lang',code,'--shorthand',code+'_spmrl','--seed','1111','--device',args.device,
        '--save_dir',str(models),'--save_name','best.pt','--transition_scheme',CONFIG['systems'][args.system],
        '--retag_method','xpos','--tag_embedding_dim','20','--wordvec_pretrain_file',str(models/'parser-vectors.pt'),
        '--oracle_level','0','--oracle_frequency','0','--oracle_forced_errors','0']
    train=common+['--mode','train','--train_file',str(args.data/'train.mrg'),'--eval_file',str(args.data/'dev.mrg'),
        '--epochs',str(args.epochs),'--epoch_size','0','--no_multistage','--no_train_remove_duplicates',
        '--no_check_valid_states','--hidden_size','512','--train_batch_size','30','--eval_batch_size','50',
        '--optim','adadelta','--learning_rate','1.0','--checkpoint_save_name',str(models/'checkpoint.pt')]
    predict={split:common+['--mode','predict','--load_name',str(models/'best.pt'),'--eval_batch_size','50',
        '--eval_file',str(args.data/f'{split}.mrg'),'--predict_dir',str(args.output/'predictions'),
        '--predict_file',split,'--predict_output_gold_tags'] for split in ['dev','test']}
    return train,predict


def main():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--system',choices=['td','bu'],required=True)
    parser.add_argument('--language',choices=CODES,required=True)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--pos-model',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--epochs',type=int,default=10)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--evaluate-only',action='store_true')
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    for key in ['data','pos_model','output']:setattr(args,key,getattr(args,key).expanduser().resolve())
    train,predict=commands(args)
    if args.dry_run:
        print(json.dumps(dict(seed=1111,epochs=args.epochs,system=args.system,pos_model=str(args.pos_model),
            pos_policy='same frozen Stanza XPOS model for train/dev/test',train=train,predictions=predict),indent=2));return
    if not args.pos_model.is_file():raise FileNotFoundError(args.pos_model)
    source_files=[Path(__file__),ROOT/'configs/paired-lexical.json',
        *sorted((ROOT/'vendor/stanza/stanza').rglob('*.py')),*sorted((ROOT/'support/spmrl').rglob('*.py'))]
    settings=dict(system=args.system,language=args.language,seed=1111,epochs=args.epochs,epoch_size=0,
        protocol='spmrl2027-paired-v1',scheme=CONFIG['systems'][args.system],training=CONFIG['training'],
        representations=CONFIG['representations'],pos_model_sha256=digest(args.pos_model),
        source={str(p.relative_to(ROOT)):digest(p) for p in source_files},
        data={split:digest(args.data/f'{split}.mrg') for split in ['train','dev','test']})
    file=args.output/'run.json';previous=json.loads(file.read_text()) if file.exists() else None
    if previous:
        if previous['settings']!=settings:raise ValueError('Paired parser settings, POS model, or source changed')
        if previous['status']=='complete' and not args.evaluate_only:return
        if not(args.resume or args.evaluate_only):raise ValueError('Existing run requires --resume or --evaluate-only')
        if args.resume and not(args.output/'models/checkpoint.pt').is_file():raise FileNotFoundError('Missing optimizer checkpoint')
    elif args.output.exists() and any(args.output.iterdir()):raise ValueError('Output directory has files without a run record')
    elif args.resume or args.evaluate_only:raise FileNotFoundError('No paired run to resume or evaluate')
    from stanza.models import constituency_parser
    from stanza.models.common.pretrain import Pretrain
    from stanza.models.constituency import tree_reader
    from score import score_trees
    for name in ['models','predictions']:(args.output/name).mkdir(parents=True,exist_ok=True)
    vectors=args.output/'models/parser-vectors.pt'
    if not vectors.exists():
        with TemporaryDirectory() as temporary:
            text=Path(temporary)/'neutral.vec';text.write_text('1 1\nunused 0.0\n');Pretrain(str(vectors),str(text)).load()
    local_tagger=tagger(args.language,args.pos_model,args.device)
    record=dict(status='running',settings=settings,commands=dict(train=train,predictions=predict),
        pos_policy='Retag train, dev, and test using the same frozen Stanza XPOS checkpoint')
    save(file,record)
    try:
        with patch.object(constituency_parser.retagging,'build_retag_pipeline',return_value=[local_tagger]):
            if not args.evaluate_only:constituency_parser.main(train)
            results={}
            for split,command in predict.items():
                for suffix in ['pred','orig','raw.pred']:(args.output/f'predictions/{split}.{suffix}.mrg').unlink(missing_ok=True)
                constituency_parser.main(command)
                gold_file=args.data/f'{split}.mrg';raw_file=args.output/f'predictions/{split}.raw.pred.mrg';phrase_file=args.output/f'predictions/{split}.pred.mrg'
                gold=tree_reader.read_tree_file(str(gold_file));raw=tree_reader.read_tree_file(str(raw_file))
                if len(gold)!=len(raw) or any(g.leaf_labels()!=p.leaf_labels() for g,p in zip(gold,raw)):
                    raise ValueError('Incomplete or misaligned paired predictions')
                metrics,_,_=score_trees(gold,raw)
                results[split]=dict(sentences=len(gold),metrics=metrics,gold_sha256=digest(gold_file),
                    prediction_sha256=digest(phrase_file),raw_prediction_sha256=digest(raw_file))
        record.update(status='complete',results=results);save(file,record)
    except BaseException:
        record['status']='failed';save(file,record);raise


if __name__=='__main__':main()
