"""Train and run Stanza's static bottom-up parser for the eight SPMRL treebanks."""
import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
import logging
from pathlib import Path
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import stanza
from stanza.models import constituency_parser, tagger, tokenizer
from stanza.models.common.pretrain import Pretrain
from stanza.models.constituency.parse_transitions import Reduce, TransitionScheme
from stanza.models.constituency.transition_sequence import build_sequence
from stanza.models.constituency.utils import verify_transitions

from score import EVALUATOR_VERSION, METRICS, evaluation_metadata, score_files
from spmrl_data import (EVAL_SPLITS, HEADER, LANGUAGES, TRAIN_SPLITS,
                        normalize_root, passage_input, read_passages, write_predictions)

HERE = Path(__file__).resolve().parent
DEFAULT_SEED = 1111
DEFAULT_TRAIN_SPLIT = "train5k"
DEFAULT_PARSER_EPOCHS = 10
BOTTOM_UP = TransitionScheme.BOTTOM_UP


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def prepare_language(source, output, language, train_split):
    output.mkdir()
    profile = {}
    for split in (train_split, *EVAL_SPLITS):
        trees = []
        reductions = Counter()
        with ExitStack() as files:
            def open_file(suffix):
                return files.enter_context((output / f"{split}.{suffix}").open("w", encoding="utf-8"))

            raw, labels = open_file("raw.txt"), open_file("toklabels")
            pos, mrg = open_file("pos.conllu"), open_file("mrg")
            for _, sentences in read_passages(source / language / f"{split}.conllup"):
                text, boundaries = passage_input(sentences)
                raw.write(text + "\n\n")
                labels.write(boundaries + "\n\n")
                for sentence in sentences:
                    tree = normalize_root(sentence.tree())
                    trees.append(tree)
                    mrg.write(str(tree) + "\n")
                    pos.write(f"# sent_id = {sentence.ident}\n")
                    for i, (word, tag) in enumerate(zip(sentence.words, sentence.tags, strict=True), 1):
                        # Standalone Stanza POS training input. Supply a valid dummy dependency tree.
                        head, relation = ("0", "root") if i == 1 else ("1", "dep")
                        pos.write("\t".join([str(i), word, "_", "_", tag, "_",
                                             head, relation, "_", "_"]) + "\n")
                    pos.write("\n")
        if not trees:
            raise ValueError(f"Empty split {language}/{split}")
        sequences = [build_sequence(tree, BOTTOM_UP) for tree in trees]
        unary_limit = max(tree.count_unary_depth() for tree in trees) + 1
        verify_transitions(trees, sequences, BOTTOM_UP, unary_limit, False, f"{language}/{split}", ("TOP",))
        for sequence in sequences:
            reductions.update((action.label[0], action.arity) for action in sequence if isinstance(action, Reduce))
        if split == train_split:
            train_actions = set(reductions)
            if not any(label != "TOP" and arity == 2 for label, arity in train_actions):
                raise ValueError(f"No nonroot binary reduction in {language} training")
            if ("TOP", 1) not in train_actions:
                raise ValueError(f"No unary root reduction in {language} training")
        unseen = set(reductions) - train_actions
        profile[split] = {
            "trees_verified": len(trees),
            "max_arity": max(arity for _, arity in reductions),
            "max_nonroot_arity": max((arity for label, arity in reductions if label != "TOP"), default=None),
            "arities": sorted({arity for _, arity in reductions}),
            "reduce_types": len(reductions),
            "unseen_types": len(unseen),
            "unseen_reductions": sum(reductions[action] for action in unseen),
            "total_reductions": reductions.total(),
            "inventory": [[label, arity, count] for (label, arity), count in sorted(reductions.items())],
            "unseen_inventory": [[label, arity, reductions[label, arity]] for label, arity in sorted(unseen)],
        }
    return profile


def prepare(args):
    languages = args.languages or list(LANGUAGES)
    if args.work.exists():
        raise ValueError(f"Choose a new preparation directory, since this exists: {args.work}")
    splits = (args.train_split, *EVAL_SPLITS)
    inputs = [args.data / language / f"{split}.conllup" for language in languages for split in splits]
    missing = [str(path) for path in inputs if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing CoNLL-U Plus inputs:\n" + "\n".join(missing))
    args.work.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".spmrl-prepare-", dir=args.work.parent) as temp:
        output = Path(temp) / "work"
        output.mkdir()
        results = {}
        for language in languages:
            results[language] = prepare_language(args.data, output / language, language, args.train_split)
            print(language, [results[language][split]["max_arity"] for split in splits], flush=True)
        save_json(output / "arity.json", results)
        save_json(output / "data.json", {"source": str(args.data.resolve()),
                                        "languages": languages,
                                        "train_split": args.train_split})
        output.rename(args.work)


def local_pipeline(code, run, device, raw, constituency=True, gold_pos=False):
    if gold_pos and (raw or not constituency):
        raise ValueError("Gold POS evaluation requires reference boundaries and constituency parsing")
    if gold_pos:
        processors = []
        options = {"constituency_pretagged": True}
    else:
        processors = ["tokenize", "pos"]
        options = {"pos_model_path": str(run / "pos.pt")}
        if raw:
            options["tokenize_model_path"] = str(run / "tokenizer.pt")
        else:
            options["tokenize_pretokenized"] = True
    if constituency:
        processors.append("constituency")
        options["constituency_model_path"] = str(run / "constituency.pt")
        options["constituency_pretrain_path"] = str(run / "parser-vectors.pt")
    return stanza.Pipeline(lang=code, dir=str(HERE), resources_filepath=str(HERE / "resources.json"),
                           processors=",".join(processors), package=None, device=device,
                           download_method=None, allow_unknown_language=True,
                           logging_level="ERROR", **options)


def train_stage(train_function, arguments, run, model_name, resume):
    model = run / model_name
    marker = run / (model_name + ".training.json")
    if resume and marker.is_file():
        previous = json.loads(marker.read_text(encoding="utf-8"))
        digest = hashlib.sha256(model.read_bytes()).hexdigest() if model.is_file() else None
        if previous.get("arguments") != arguments or previous.get("model_sha256") != digest:
            raise ValueError(f"Completed training stage differs from {marker}")
        print(f"Reusing completed {model_name} training", flush=True)
        return
    train_function(arguments)
    if not model.is_file():
        raise FileNotFoundError(model)
    save_json(marker, {"arguments": arguments,
                       "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest()})


def train_one(args):
    work = args.work / args.language
    run = args.run
    run.mkdir(parents=True, exist_ok=args.resume)
    code = LANGUAGES[args.language]
    shorthand = f"{code}_spmrl"
    default = ["--lang", code, "--shorthand", shorthand, "--save_dir", str(run),
               "--seed", str(args.seed), "--device", args.device]
    training = work / args.train_split
    dev = work / "dev"
    with training.with_suffix(".toklabels").open(encoding="utf-8") as labels:
        longest_sentence = max(len(segment) + 1 for line in labels for segment in line.strip().split("2"))
    train_stage(tokenizer.main, default + [
        "--save_name", "tokenizer.pt", "--no_use_mwt",
        "--txt_file", str(training.with_suffix(".raw.txt")),
        "--label_file", str(training.with_suffix(".toklabels")),
        "--dev_txt_file", str(dev.with_suffix(".raw.txt")),
        "--dev_label_file", str(dev.with_suffix(".toklabels")),
        "--steps", str(args.tokenizer_steps),
        "--eval_steps", str(min(200, args.tokenizer_steps)),
        "--max_seqlen", str(max(100, longest_sentence + 1)),
    ], run, "tokenizer.pt", args.resume)
    train_stage(tagger.main, default + [
        "--save_name", "pos.pt", "--no_pretrain",
        "--train_file", str(training.with_suffix(".pos.conllu")),
        "--eval_file", str(dev.with_suffix(".pos.conllu")),
        "--max_steps", str(args.pos_steps),
        "--fix_eval_interval", "--eval_interval", str(min(100, args.pos_steps)),
    ], run, "pos.pt", args.resume)
    # Stanza's LSTM constructor requires a frozen embedding lookup. The neutral
    # vector leaves lexical learning to the trainable word and tag embeddings.
    vectors = run / "parser-vectors.pt"
    with TemporaryDirectory() as directory:
        vector_text = Path(directory) / "neutral.vec"
        vector_text.write_text("1 1\nunused 0.0\n", encoding="utf-8")
        Pretrain(str(vectors), str(vector_text)).load()

    local_tagger = local_pipeline(code, run, args.device, raw=False, constituency=False)
    parser_args = default + [
        "--save_name", "constituency.pt",
        "--transition_scheme", "BOTTOM_UP", "--retag_method", "xpos",
        "--train_file", str(training.with_suffix(".mrg")),
        "--eval_file", str(dev.with_suffix(".mrg")),
        "--wordvec_pretrain_file", str(vectors),
        "--epochs", str(args.parser_epochs), "--epoch_size", "0", "--no_multistage",
        "--no_train_remove_duplicates", "--no_check_valid_states",
        "--oracle_level", "0", "--oracle_frequency", "0", "--oracle_forced_errors", "0",
    ]
    with patch.object(constituency_parser.retagging, "build_retag_pipeline", return_value=[local_tagger]):
        constituency_parser.main(parser_args)
    for model in ("tokenizer.pt", "pos.pt", "constituency.pt", "parser-vectors.pt"):
        if not (run / model).is_file():
            raise FileNotFoundError(run / model)
    save_json(run / "training.json", vars(args) | {"work": str(args.work), "run": str(run), "command": "train",
                                                 "evaluation": EVALUATOR_VERSION,
                                                 "evaluation_sources": evaluation_metadata()})


def train(args):
    data_path = args.work / "data.json"
    data = json.loads(data_path.read_text(encoding="utf-8")) if data_path.is_file() else {}
    train_split = data.get("train_split", DEFAULT_TRAIN_SPLIT)
    if train_split not in TRAIN_SPLITS:
        raise ValueError(f"Unrecognized training split {train_split!r} in {data_path}")
    for language in args.languages or data.get("languages", list(LANGUAGES)):
        if not (args.work / language / f"{train_split}.mrg").is_file():
            raise FileNotFoundError(f"Run prepare for {language} ({train_split}) first")
        for seed in args.seeds:
            target = args.runs / language / str(seed)
            target.parent.mkdir(parents=True, exist_ok=True)
            marker = target / "training.json"
            expected = {"work": str(args.work.resolve()), "device": args.device,
                        "tokenizer_steps": args.tokenizer_steps, "pos_steps": args.pos_steps,
                        "parser_epochs": args.parser_epochs, "language": language, "seed": seed,
                        "train_split": train_split, "evaluation": EVALUATOR_VERSION}
            if marker.is_file():
                previous = json.loads(marker.read_text(encoding="utf-8"))
                previous.setdefault("train_split", DEFAULT_TRAIN_SPLIT)
                if any(previous.get(key) != value for key, value in expected.items()):
                    raise ValueError(f"Training settings differ from {marker}. Choose a new --runs directory.")
                print(f"Completed training already exists in {target}", flush=True)
                continue
            if target.exists() and not args.resume:
                raise ValueError(f"Incomplete run in {target}. Use --resume to reuse completed stages or choose a fresh --runs directory.")
            print(f"Training {language}, seed {seed} in {target}", flush=True)
            command = [sys.executable, "-B", str(__file__), "_train-one", "--work", str(args.work.resolve()),
                       "--run", str(target.resolve()), "--language", language, "--seed", str(seed),
                       "--device", args.device, "--tokenizer-steps", str(args.tokenizer_steps),
                       "--pos-steps", str(args.pos_steps), "--parser-epochs", str(args.parser_epochs),
                       "--train-split", train_split]
            if args.resume:
                command.append("--resume")
            log_path = target.with_suffix(".log")
            with log_path.open("a" if args.resume else "w", encoding="utf-8") as log:
                completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
            if completed.returncode:
                raise RuntimeError(f"Training failed for {language}, seed {seed}. See {log_path}")


def gold_document(references, text):
    """Supply constituency preterminal tags directly, bypassing the POS tagger."""
    sentences = [[{"id": index, "text": word, "xpos": tag}
                  for index, (word, tag) in enumerate(zip(sentence.words, sentence.tags, strict=True), 1)]
                 for sentence in references]
    return stanza.Document(sentences, text=text)


def predict(code, run, device, passages, output, mrg_path, raw, gold_pos=False):
    pipeline = local_pipeline(code, run, device, raw, gold_pos=gold_pos)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".spmrl-parse-", dir=output.parent) as directory:
        joint_temp = Path(directory) / "output.conllup"
        mrg_temp = Path(directory) / "output.mrg"
        with joint_temp.open("w", encoding="utf-8") as joint, mrg_temp.open("w", encoding="utf-8") as mrg:
            joint.write(HEADER + "\n")
            for document_id, text, references in passages:
                if raw:
                    doc = pipeline(text)
                    sentences = [(sentence, [(w.start_char, w.end_char) for w in sentence.words])
                                 for sentence in doc.sentences]
                else:
                    doc = pipeline(gold_document(references, text) if gold_pos else [ref.words for ref in references])
                    sentences = [(sentence, ref.spans) for sentence, ref in zip(doc.sentences, references, strict=True)]
                if not sentences:
                    raise ValueError(f"Tokenizer produced no sentences for {document_id}")
                write_predictions(joint, document_id, text, sentences, 1, mrg)
        joint_temp.replace(output)
        mrg_temp.replace(mrg_path)


def parse(args):
    def passages():
        with args.input.open(encoding="utf-8") as source:
            for i, line in enumerate(source, 1):
                text = line.rstrip("\r\n")
                if text.strip():
                    yield f"passage-{i:05d}", text, None

    predict(LANGUAGES[args.language], args.model, args.device, passages(), args.output,
            args.output.with_suffix(".mrg"), raw=True)


def evaluate(args):
    all_scores = {}
    for language in args.languages or list(LANGUAGES):
        print(f"Evaluating {language} on {args.split}", flush=True)
        gold = args.data / language / f"{args.split}.conllup"
        for condition in args.conditions:
            scores = {}
            for seed in args.seeds:
                run = args.runs / language / str(seed)
                output = run / f"{args.split}.{condition}.conllup"
                def passages():
                    for document_id, sentences in read_passages(gold):
                        yield document_id, passage_input(sentences)[0], sentences
                predict(LANGUAGES[language], run, args.device, passages(), output,
                        output.with_suffix(".mrg"), raw=condition == "raw", gold_pos=condition == "goldpos")
                scores[str(seed)] = score_files(gold, output, output.with_suffix(".alignment.jsonl"))
                save_json(output.with_suffix(".scores.json"), scores[str(seed)])
            summary = {}
            for metric in METRICS:
                values = [score[metric]["f1"] for score in scores.values()]
                summary[metric] = {"mean": statistics.mean(values),
                                   "sample_sd": statistics.stdev(values) if len(values) > 1 else None}
            all_scores[f"{language}/{condition}"] = {
                "seeds": scores, "aggregate": summary, "evaluation": evaluation_metadata(),
                "input": {"sentence_boundaries": "predicted" if condition == "raw" else "gold",
                          "token_boundaries": "predicted" if condition == "raw" else "gold",
                          "pos_tags": "gold" if condition == "goldpos" else "predicted"},
            }
    destination = args.runs / f"{args.split}.scores.json"
    previous = json.loads(destination.read_text(encoding="utf-8")) if destination.is_file() else {}
    save_json(destination, previous | all_scores)


def score(args):
    results = score_files(args.gold, args.system, args.output.with_suffix(".alignment.jsonl"))
    save_json(args.output, {"scores": results, "evaluation": evaluation_metadata()})


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="Validate all splits, prepare training inputs and measure arity")
    training = commands.add_parser("train", help="Train tokenizer, POS tagger and static bottom-up parser")
    worker = commands.add_parser("_train-one")
    raw = commands.add_parser("parse", help="Parse one raw-text passage per line")
    evaluation = commands.add_parser("evaluate", help="Run both segmentation conditions and report JP F1 scores")
    scoring = commands.add_parser("score", help="Score existing CoNLL-U Plus predictions with the JP tools")
    scoring.add_argument("--gold", type=Path, required=True)
    scoring.add_argument("--system", type=Path, required=True)
    scoring.add_argument("--output", type=Path, required=True, help="Output JSON score file")
    for command in (prep, evaluation):
        command.add_argument("--data", type=Path, required=True, help="Directory containing the eight treebanks")
    for command in (prep, training, evaluation):
        command.add_argument("--languages", nargs="+", choices=LANGUAGES)
    for command in (prep, worker):
        command.add_argument("--train-split", choices=TRAIN_SPLITS, default=DEFAULT_TRAIN_SPLIT,
                             help="Training input split (default: train5k)")
    for command in (training, evaluation):
        command.add_argument("--runs", type=Path, required=True)
        seed_options = command.add_mutually_exclusive_group()
        seed_options.add_argument("--seed", dest="seeds", nargs=1, type=int, metavar="SEED",
                                  default=(DEFAULT_SEED,), help=f"Run one seed (default: {DEFAULT_SEED})")
        seed_options.add_argument("--seeds", nargs="+", type=int, metavar="SEED",
                                  help="Run an explicit list of seeds")
    for command in (prep, training, worker):
        command.add_argument("--work", type=Path, required=True)
    for command in (training, worker, raw, evaluation):
        command.add_argument("--device", default="cpu")
    for command in (training, worker):
        command.add_argument("--resume", action="store_true", help="Reuse verified completed tokenizer/POS stages after an interrupted run")
        command.add_argument("--tokenizer-steps", type=positive, default=5000)
        command.add_argument("--pos-steps", type=positive, default=5000)
        command.add_argument("--parser-epochs", type=positive, default=DEFAULT_PARSER_EPOCHS,
                             help=f"Complete passes through the training split (default: {DEFAULT_PARSER_EPOCHS})")
    for command in (worker, raw):
        command.add_argument("--language", choices=LANGUAGES, required=True)
    worker.add_argument("--run", type=Path, required=True)
    worker.add_argument("--seed", type=int, required=True)
    raw.add_argument("--model", type=Path, required=True, help="Directory for a trained language and seed")
    raw.add_argument("--input", type=Path, required=True)
    raw.add_argument("--output", type=Path, required=True, help="Prediction filename ending in .conllup")
    evaluation.add_argument("--split", choices=EVAL_SPLITS, default="test")
    evaluation.add_argument("--conditions", nargs="+", choices=("raw", "reference", "goldpos"),
                            default=("raw", "reference"),
                            help="Input conditions; goldpos supplies both gold boundaries and constituency POS tags")
    args = parser.parse_args()
    if args.command == "score":
        destinations = (args.output.resolve(), args.output.with_suffix(".alignment.jsonl").resolve())
        if args.output.suffix != ".json" or any(path in destinations for path in (args.gold.resolve(), args.system.resolve())):
            parser.error("Use a separate score output path ending in .json")
        args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.command == "parse":
        outputs = (args.output.resolve(), args.output.with_suffix(".mrg").resolve())
        if args.output.suffix != ".conllup" or args.input.resolve() in outputs:
            parser.error("Use a separate output path ending in .conllup")
    logging.getLogger("stanza.constituency.trainer").setLevel(logging.WARNING if args.command == "prepare" else logging.INFO)
    if args.command == "_train-one":
        train_one(args)
    else:
        {"prepare": prepare, "train": train, "parse": parse, "evaluate": evaluate, "score": score}[args.command](args)


if __name__ == "__main__":
    main()
