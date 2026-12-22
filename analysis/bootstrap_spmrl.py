"""CPU-only paired sentence bootstrap for frozen SPMRL parser predictions.

No parser, tagger, torch, optimizer, or GPU API is imported. Input files are
read-only. Exact corpus F1 is recomputed from EVALB_SPMRL bracket totals.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import re
import resource
import subprocess
import sys
import time

import numpy as np

LANGUAGES = ('basque', 'french', 'german', 'hebrew', 'hungarian', 'korean', 'polish', 'swedish')
SYSTEMS = ('bu', 'td')
ORACLES = ('static', 'R1', 'R2', 'R3')
MODELS = tuple((s, o) for s in SYSTEMS for o in ORACLES)
EXPECTED_N = dict(zip(LANGUAGES, (946, 2541, 5000, 716, 1009, 2287, 822, 666)))
LEAVES = re.compile(r'\(([^()\s]+)\s+([^()]*)\)')


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def corpus_f1(matched, gold, predicted):
    denominator = np.asarray(gold) + np.asarray(predicted)
    if np.any(denominator <= 0):
        raise ValueError('Undefined corpus F1: zero bracket denominator')
    return 200.0 * np.asarray(matched) / denominator


def parse_evalb(text, sentences):
    """Return ID, length, matched, gold, predicted for every scored sentence."""
    rows = []
    for line in text.splitlines():
        if not re.match(r'^\s*\d+\s+\d+\s+\d+\s+', line):
            continue
        fields = line.split()
        if len(fields) != 12:
            raise ValueError('Malformed per-sentence scorer row: ' + line)
        sid, length, status = map(int, fields[:3])
        matched, gold, predicted = map(int, fields[5:8])
        if status != 0 or not 0 <= matched <= min(gold, predicted):
            raise ValueError('Skipped/invalid sentence or bracket counts: ' + line)
        rows.append((sid, length, matched, gold, predicted))
    counts = np.asarray(rows, dtype=np.int64)
    if counts.shape != (sentences, 5) or not np.array_equal(counts[:, 0], np.arange(1, sentences + 1)):
        raise ValueError('Scorer skipped, duplicated, or reordered sentences')
    total = counts[:, 2:].sum(axis=0)
    displayed = re.search(r'Bracketing FMeasure\s*=\s*([^\s]+)', text)
    if displayed is None:
        raise ValueError('Missing corpus F1 in scorer output')
    if abs(float(corpus_f1(total[0], total[1], total[2])) - float(displayed.group(1))) >= .00500001:
        raise ValueError('Per-sentence totals disagree with displayed corpus F1')
    return counts


def terminal_pairs(line):
    pairs = [(m.group(2).strip(), m.group(1)) for m in LEAVES.finditer(line)]
    if not pairs:
        raise ValueError('No preterminals in saved tree')
    return pairs


def holm_adjust(p_values):
    p = np.asarray(p_values, dtype=np.float64)
    if np.any(~np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError('Invalid p-value')
    order = np.argsort(p, kind='stable')
    ordered = np.minimum(1.0, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    result = np.empty_like(p)
    result[order] = ordered
    return result


def centered_test(observed, bootstrap_differences):
    """Two-sided, null-centered paired bootstrap, with inclusive tails and +1."""
    values = np.asarray(bootstrap_differences, dtype=np.float64)
    if values.ndim != 1 or len(values) == 0 or np.any(~np.isfinite(values)):
        raise ValueError('Invalid bootstrap difference distribution')
    if observed == 0:
        exceedances = len(values)
    else:
        # The tolerance only protects exact floating-point boundary ties.
        exceedances = int(np.count_nonzero(np.abs(values - observed) >= abs(observed) - 1e-12))
    p = (exceedances + 1) / (len(values) + 1)
    return dict(p_bootstrap=p, exceedances=exceedances,
                monte_carlo_se=math.sqrt(p * (1 - p) / (len(values) + 1)))


def f1_for_indices(matched, gold, predicted, indices):
    """The identical sentence indices are used for every model in a language."""
    m = matched[indices].sum(axis=1, dtype=np.int64)
    p = predicted[indices].sum(axis=1, dtype=np.int64)
    g = gold[indices].sum(axis=1, dtype=np.int64)
    return corpus_f1(m, g[:, None], p)


def bootstrap_f1(matched, gold, predicted, *, replicates, seed, language_index, batch_size, progress=None):
    if matched.shape != predicted.shape or matched.shape[0] != len(gold):
        raise ValueError('Unpaired count arrays')
    n = len(gold)
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(language_index,)))
    answer = np.empty((replicates, matched.shape[1]), dtype=np.float64)
    next_report = 10_000
    for start in range(0, replicates, batch_size):
        size = min(batch_size, replicates - start)
        indices = rng.integers(0, n, size=(size, n), dtype=np.int64)
        answer[start:start + size] = f1_for_indices(matched, gold, predicted, indices)
        if progress and (start + size >= next_report or start + size == replicates):
            progress(start + size)
            next_report += 10_000
    return answer


def analysis_spec(args):
    comparisons = [dict(language=l, parser=s.upper(), baseline=a, comparison=b)
                   for l in LANGUAGES for s in SYSTEMS for a, b in itertools.combinations(ORACLES, 2)]
    return dict(schema_version=1, endpoint='EVALB_SPMRL corpus labeled F1, percentage points',
                parser_seed=1111, training_passes=10, additional_training=False,
                resampling_unit='sentence', resampling='N independent draws with replacement from N matched test sentences',
                replicates=args.replicates, resampling_seed=args.seed, generator='NumPy PCG64',
                language_streams='SeedSequence(seed, spawn_key=(fixed_language_index,))',
                paired_draws='identical indices for all eight models within each language',
                languages=list(LANGUAGES), models=[dict(parser=s.upper(), oracle=o) for s, o in MODELS],
                difference='F1(comparison) - F1(baseline)', interval='pointwise 95% percentile interval; NumPy linear quantiles',
                hypothesis='two-sided zero corpus-F1 difference, conditional on these frozen trained models',
                p_value='(1 + count(abs(delta_bootstrap - delta_observed) >= abs(delta_observed))) / (B + 1)',
                multiplicity='Holm step-down, one family of all 96 predeclared within-parser comparisons',
                family_size=len(comparisons), alpha=.05, comparisons=comparisons,
                inclusion='all test sentences, including the 14 Berkeley-classification exclusions and the Hebrew outliers',
                interpretation='sentence-sampling uncertainty only; not training-seed uncertainty',
                references=['https://aclanthology.org/D12-1091/', 'https://aclanthology.org/P18-1128/'])


def audit(args):
    root = args.root.resolve()
    binary = args.scorer or root / 'scorers/EVALB_SPMRL/evalb_spmrl'
    params = args.params or Path(__file__).resolve().parents[1] / 'support/spmrl/evaluation/EVALB_SPMRL/spmrl.prm'
    assert binary.is_file() and params.is_file()
    binary_hash, parameter_hash = sha256(binary), sha256(params)
    provenance = dict(root=str(root), binary=dict(path=str(binary), sha256=binary_hash),
                      parameters=dict(path=str(params), sha256=parameter_hash), files={}, runs=[], checkpoints={})
    for language in LANGUAGES:
        prepared = root / 'data/spmrl' / language / 'test.mrg'
        cache = root / 'outputs/pretrained/shared_pos' / language / '1111/test.predicted.mrg'
        gold_lines, input_lines = [p.read_text().splitlines() for p in (prepared, cache)]
        if len(gold_lines) != EXPECTED_N[language] or len(input_lines) != len(gold_lines):
            raise ValueError('Unexpected final test split: ' + language)
        n = len(gold_lines)
        final_pairs = [terminal_pairs(line) for line in gold_lines]
        input_pairs = [terminal_pairs(line) for line in input_lines]
        for a, b in zip(final_pairs, input_pairs, strict=True):
            if [x[0] for x in a] != [x[0] for x in b]:
                raise ValueError('Shared POS cache token mismatch')
        provenance['files'][str(prepared)] = sha256(prepared)
        provenance['files'][str(cache)] = sha256(cache)
        matrices = []
        for system, oracle in MODELS:
            folder = root / 'outputs/pretrained' / oracle / system / language / 'seed_1111'
            record = folder / 'run.json'
            run = json.loads(record.read_text())
            if run['status'] != 'complete' or run['settings']['seed'] != 1111 or run['training']['epochs'] != 10:
                raise ValueError('Incomplete/incompatible parser run: ' + str(folder))
            score_path = folder / 'scores/evalb_spmrl.json'
            old_output = folder / 'scores/evalb_spmrl.stdout'
            saved = json.loads(score_path.read_text())
            if saved['scorer'] != 'EVALB_SPMRL' or saved['parameters'] != 'spmrl.prm':
                raise ValueError('Wrong scorer')
            if saved['build']['binary_sha256'] != binary_hash or saved['build']['source']['files']['spmrl.prm'] != parameter_hash:
                raise ValueError('Scorer binary/parameters differ from the original production scorer')
            gold, prediction, raw = [folder / ('predictions/test.' + part + '.mrg') for part in ('orig', 'pred', 'raw.pred')]
            gold_hash, pred_hash = sha256(gold), sha256(prediction)
            if gold_hash != saved['gold_sha256'] or pred_hash != saved['prediction_sha256']:
                raise ValueError('Saved predictions/references changed')
            if gold_hash != provenance['files'][str(prepared)]:
                raise ValueError('Reference is not the final prepared test split')
            gl, pl, rl = [p.read_text().splitlines() for p in (gold, prediction, raw)]
            if not len(gl) == len(pl) == len(rl) == n:
                raise ValueError('Missing or extra test sentences')
            for sid, (g, p, q) in enumerate(zip(gl, pl, rl, strict=True)):
                if terminal_pairs(g) != final_pairs[sid] or terminal_pairs(p) != final_pairs[sid]:
                    raise ValueError(f'Scoring export terminal/POS mismatch at {language}/{sid+1}')
                if terminal_pairs(q) != input_pairs[sid]:
                    raise ValueError(f'Raw prediction differs from frozen word/predicted-POS input at {language}/{sid+1}')
            result = subprocess.run([str(binary), '-p', str(params), str(gold), str(prediction)],
                                    capture_output=True, text=True, check=True)
            fresh = parse_evalb(result.stdout, n)
            previous = parse_evalb(old_output.read_text(), n)
            if not np.array_equal(fresh, previous):
                raise ValueError('Fresh scoring does not reproduce every saved sentence count')
            totals = fresh[:, 2:].sum(axis=0)
            observed = float(corpus_f1(*totals))
            expected = saved['score']
            if tuple(totals) != (expected['matched_brackets'], expected['gold_brackets'], expected['predicted_brackets']):
                raise ValueError('Bracket totals differ from saved scores')
            if abs(observed - expected['f1_percent']) > 1e-10:
                raise ValueError('Full precision F1 differs')
            matrices.append(fresh)
            for path in (record, score_path, old_output, gold, prediction, raw):
                provenance['files'][str(path)] = sha256(path)
            for path in (folder / 'models').glob('*.pt'):
                st = path.stat()
                provenance['checkpoints'][str(path)] = dict(size=st.st_size, mtime_ns=st.st_mtime_ns, inode=st.st_ino)
            provenance['runs'].append(dict(language=language, parser=system.upper(), oracle=oracle, seed=1111,
                                          sentences=n, matched=int(totals[0]), gold=int(totals[1]), predicted=int(totals[2]),
                                          f1=observed, best_epoch=run['training']['best_epoch'],
                                          fresh_stdout_sha256=hashlib.sha256(result.stdout.encode()).hexdigest(),
                                          counts_equal_for_every_sentence=True))
        first = matrices[0]
        for data in matrices[1:]:
            if not np.array_equal(data[:, [0, 1, 3]], first[:, [0, 1, 3]]):
                raise ValueError('Models have unpaired sentence IDs, lengths, or gold counts')
        count_file = args.output / 'counts' / (language + '.npz')
        count_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(count_file, sentence_id=first[:, 0], length=first[:, 1], gold=first[:, 3],
                            matched=np.stack([m[:, 2] for m in matrices], axis=1),
                            predicted=np.stack([m[:, 4] for m in matrices], axis=1))
        provenance['files'][str(count_file.resolve())] = sha256(count_file)
        print(f'AUDIT {language}: {n} sentences; all eight models match fresh production scoring', flush=True)
    assert len(provenance['runs']) == 64
    assert sum(EXPECTED_N.values()) == 13987
    save(args.output / 'audit.json', provenance)
    print('AUDIT COMPLETE: 64 runs; 13,987 sentence pairs per condition; model inputs verified', flush=True)


def verify_inputs(provenance):
    for name, expected in provenance['files'].items():
        if sha256(Path(name)) != expected:
            raise ValueError('Input changed during analysis: ' + name)
    for name, expected in provenance['checkpoints'].items():
        st = Path(name).stat()
        if dict(size=st.st_size, mtime_ns=st.st_mtime_ns, inode=st.st_ino) != expected:
            raise ValueError('Checkpoint changed during analysis: ' + name)


def csv_output(path, rows):
    if not rows:
        return
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def latex_reports(output, rows, models, spec):
    for parser in ('BU', 'TD'):
        lines = ['\\begin{table*}[t]', '\\centering', '\\footnotesize',
                 '\\begin{tabular}{llrrrrrr}', '\\toprule',
                 'Language & Oracle & Static & Dynamic & $\\Delta F_1$ & 95\\% CI & Bootstrap $p$ & Holm $p$ \\\\', '\\midrule']
        for language in LANGUAGES:
            for row in rows:
                if row['parser'] != parser or row['language'] != language or row['baseline'] != 'static':
                    continue
                mark = ('^{\\dagger}' if row['delta_f1_pp'] > 0 else '^{\\ddagger}') if row['significant_holm_005'] else ''
                lines.append(f"{language.title()} & {row['comparison']} & {row['baseline_f1']:.2f} & {row['comparison_f1']:.2f} & "
                             f"${row['delta_f1_pp']:+.2f}{mark}$ & $[{row['ci95_low_pp']:+.2f}, {row['ci95_high_pp']:+.2f}]$ & "
                             f"{row['p_bootstrap']:.6f} & {row['p_holm_global96']:.6f} \\\\")
            lines.append('\\addlinespace')
        lines += ['\\bottomrule', '\\end{tabular}',
                  '\\caption{'+parser+' comparisons against static training using '+f"{spec['replicates']:,}"+
                  ' paired sentence bootstrap resamples. Differences and pointwise percentile confidence intervals are in $F_1$ percentage points. '
                  'Holm correction uses all 96 within-parser comparisons across eight languages and both parsers. '
                  '$\\dagger$/$\\ddagger$ denote significant gains/losses at adjusted $p\\leq0.05$. All models use seed 1111.}',
                  '\\label{tab:bootstrap-'+parser.lower()+'}', '\\end{table*}']
        (output / ('vs-static-' + parser.lower() + '.tex')).write_text('\n'.join(lines) + '\n')
    model_index = {(x['language'], x['parser'], x['oracle']): x['f1'] for x in models}
    test_index = {(x['language'], x['parser'], x['comparison']): x for x in rows if x['baseline'] == 'static'}
    lines = ['\\begin{table*}[t]', '\\centering', '\\footnotesize',
             '\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}llrrrrrrrr@{}}', '\\toprule',
             'Approach & Parser & Basque & French & German & Hebrew & Hungarian & Korean & Polish & Swedish \\\\', '\\midrule']
    for oracle in ORACLES:
        for parser in ('BU', 'TD'):
            fields = []
            for language in LANGUAGES:
                value = model_index[language, parser, oracle]
                best = max(v for (l, _, _), v in model_index.items() if l == language)
                label = f'{value:.2f}'
                if value == best:
                    label = '\\textbf{' + label + '}'
                if oracle != 'static':
                    comparison = test_index[language, parser, oracle]
                    if comparison['significant_holm_005']:
                        label += '$^{\\dagger}$' if comparison['delta_f1_pp'] > 0 else '$^{\\ddagger}$'
                fields.append(label)
            lines.append(' & '.join([oracle, parser, *fields]) + ' \\\\')
        lines.append('\\addlinespace')
    lines += ['\\bottomrule', '\\end{tabular*}',
              '\\caption{Labeled test $F_1$ (\\%) using \\texttt{EVALB\\_SPMRL} and \\texttt{spmrl.prm}. '
              'All models use seed 1111 and ten complete parser passes. Bold marks the highest point estimate per language. '
              '$\\dagger$/$\\ddagger$: significantly higher/lower than the matched static parser, '
              'using two-sided centered paired bootstrap tests with '+f"{spec['replicates']:,}"+
              ' resamples and Holm correction over all 96 within-parser comparisons.}',
              '\\label{tab:spmrl-oracle-results-bootstrap}', '\\end{table*}']
    (output / 'annotated-main-table.tex').write_text('\n'.join(lines) + '\n')


def compute(args, spec):
    provenance = json.loads((args.output / 'audit.json').read_text())
    verify_inputs(provenance)
    rows, timings = [], {}
    started = time.perf_counter()
    for language_index, language in enumerate(LANGUAGES):
        data = np.load(args.output / 'counts' / (language + '.npz'))
        matched, gold, predicted = [data[k] for k in ('matched', 'gold', 'predicted')]
        observed = corpus_f1(matched.sum(axis=0), gold.sum(), predicted.sum(axis=0))
        before = time.perf_counter()
        draws = bootstrap_f1(matched, gold, predicted, replicates=args.replicates, seed=args.seed,
                             language_index=language_index, batch_size=args.batch_size,
                             progress=lambda done: print(f'BOOTSTRAP {language}: {done:,}/{args.replicates:,}', flush=True))
        timings[language] = time.perf_counter() - before
        for system in SYSTEMS:
            for first, second in itertools.combinations(ORACLES, 2):
                a, b = MODELS.index((system, first)), MODELS.index((system, second))
                delta = float(observed[b] - observed[a])
                distribution = draws[:, b] - draws[:, a]
                lower, upper = np.quantile(distribution, (.025, .975), method='linear')
                row = dict(language=language, parser=system.upper(), baseline=first, comparison=second,
                           sentences=int(len(gold)), baseline_f1=float(observed[a]), comparison_f1=float(observed[b]),
                           delta_f1_pp=delta, ci95_low_pp=float(lower), ci95_high_pp=float(upper),
                           **centered_test(delta, distribution), replicates=args.replicates)
                rows.append(row)
        print(f'COMPLETE {language}: {timings[language]:.1f} CPU-wall seconds', flush=True)
    assert len(rows) == spec['family_size'] == 96
    adjusted = holm_adjust([r['p_bootstrap'] for r in rows])
    for row, value in zip(rows, adjusted, strict=True):
        row['p_holm_global96'] = float(value)
        row['significant_holm_005'] = bool(value <= .05)
        row['direction'] = 'gain' if row['delta_f1_pp'] > 0 else 'loss' if row['delta_f1_pp'] < 0 else 'tie'
    versus = [r for r in rows if r['baseline'] == 'static']
    significant = [r for r in rows if r['significant_holm_005']]
    csv_output(args.output / 'all-comparisons.csv', rows)
    csv_output(args.output / 'vs-static.csv', versus)
    csv_output(args.output / 'significant-comparisons.csv', significant)
    csv_output(args.output / 'model-scores.csv', provenance['runs'])
    summary = []
    for parser in ('BU', 'TD'):
        for oracle in ('R1', 'R2', 'R3'):
            values = [r for r in versus if r['parser'] == parser and r['comparison'] == oracle]
            summary.append(dict(parser=parser, oracle=oracle, comparisons=8,
                                observed_gains=sum(r['delta_f1_pp'] > 0 for r in values),
                                observed_losses=sum(r['delta_f1_pp'] < 0 for r in values),
                                significant_gains=sum(r['significant_holm_005'] and r['delta_f1_pp'] > 0 for r in values),
                                significant_losses=sum(r['significant_holm_005'] and r['delta_f1_pp'] < 0 for r in values)))
    result = dict(specification=spec, comparisons=rows, vs_static_summary=summary,
                  significant_vs_static=[r for r in versus if r['significant_holm_005']],
                  significant_all_pairs=len(significant), bootstrap_seconds=time.perf_counter()-started,
                  per_language_seconds=timings)
    save(args.output / 'results.json', result)
    latex_reports(args.output, rows, provenance['runs'], spec)
    verify_inputs(provenance)
    completion = dict(status='complete', runs_verified=64, languages=8, parser_systems=2,
                      unique_test_sentences=sum(EXPECTED_N.values()), comparisons=96,
                      static_comparisons=48, replicates_per_language=args.replicates,
                      resampling_seed=args.seed, p_value_family='Holm across all 96 tests',
                      significant_comparisons=len(significant), significant_vs_static=len(result['significant_vs_static']),
                      original_input_hashes_unchanged=True, checkpoints_unchanged=len(provenance['checkpoints']),
                      additional_training=False, gpu_used=False, python=sys.version, numpy=np.__version__,
                      platform=platform.platform(), max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      specification_sha256=sha256(args.output/'analysis-spec.json'),
                      analysis_script_sha256=sha256(Path(__file__)), per_language_seconds=timings)
    save(args.output / 'COMPLETED.json', completion)
    print(json.dumps(completion, indent=2), flush=True)
    print('VS STATIC SUMMARY\n'+json.dumps(summary, indent=2), flush=True)
    print('SIGNIFICANT VS STATIC\n'+json.dumps(result['significant_vs_static'], indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--scorer', type=Path)
    parser.add_argument('--params', type=Path)
    parser.add_argument('--replicates', type=int, default=100_000)
    parser.add_argument('--seed', type=int, default=1111)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--stage', choices=('audit', 'bootstrap', 'all'), default='all')
    args = parser.parse_args()
    args.root, args.output = args.root.resolve(), args.output.resolve()
    if args.replicates < 1 or args.batch_size < 1 or args.output.is_relative_to(args.root / 'outputs/pretrained'):
        parser.error('Invalid analysis budget or output inside saved training runs')
    args.output.mkdir(parents=True, exist_ok=True)
    spec = analysis_spec(args)
    path = args.output / 'analysis-spec.json'
    if path.exists() and json.loads(path.read_text()) != spec:
        raise ValueError('Analysis specification differs; use a separate output directory')
    if not path.exists():
        save(path, spec)
    if (args.output / 'COMPLETED.json').exists():
        raise ValueError('This analysis is already complete; outputs are preserved')
    if args.stage in ('audit','all'):
        audit(args)
    if args.stage in ('bootstrap','all'):
        compute(args, spec)


if __name__ == '__main__':
    main()
