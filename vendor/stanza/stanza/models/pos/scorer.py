"""Score Stanza POS predictions with the shared JP alignment."""
from score import pos_score


def score(system_conllu_file, gold_conllu_file, verbose=True, eval_type="AllTags"):
    return pos_score(system_conllu_file, gold_conllu_file, verbose=verbose, eval_type=eval_type)
