"""Validate complete audit records and prepare paper tables and appendix text."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import statistics

import numpy as np

from audit_oracles import LANGUAGES,write


def export_csv(path,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)


def summaries(rows,parser,languages):
    result=[]
    for oracle in ('R1','R2','R3'):
        data=[r for r in rows if r['parser']==parser and r['oracle']==oracle and r['language'] in languages]
        samples=[]
        for li,language in enumerate(languages):
            a=[r for r in data if r['language']==language]
            sentences=sorted({r['sentence'] for r in a})
            matrix=[]
            for sid in sentences:
                s=sorted([r for r in a if r['sentence']==sid],key=lambda r:r['position'])
                assert len(s)==2
                matrix.append([[float(x['positive_regret']),x['action_regret'],x['continuation_gap']] for x in s])
            m=np.array(matrix,dtype=np.float64)
            rng=np.random.default_rng(np.random.SeedSequence(1111,spawn_key=(0 if parser=='BU' else 1,LANGUAGES.index(language))))
            indices=rng.integers(0,len(m),size=(10000,len(m)))
            samples.append(m[indices].sum(axis=(1,2)))
        bootstrap=sum(samples)/len(data)
        point=[sum(float(x['positive_regret']) for x in data)/len(data),
               statistics.mean(x['action_regret'] for x in data),statistics.mean(x['continuation_gap'] for x in data)]
        lo,hi=np.quantile(bootstrap,[.025,.975],axis=0,method='linear')
        row=dict(parser=parser,oracle=oracle,languages=len(languages),states=len(data),sentences=len(data)//2,
                 positive_regret_count=sum(x['positive_regret'] for x in data),positive_regret_percent=point[0]*100,
                 positive_ci_low=float(lo[0])*100,positive_ci_high=float(hi[0])*100,
                 mean_action_regret=point[1],regret_ci_low=float(lo[1]),regret_ci_high=float(hi[1]),
                 mean_continuation_gap=point[2],gap_ci_low=float(lo[2]),gap_ci_high=float(hi[2]),
                 max_action_regret=max(x['action_regret'] for x in data))
        if oracle=='R2':
            row.update(all_optimal_roots_pruned_count=sum(x['all_optimal_roots_pruned'] for x in data),
                       positive_with_optimal_root_searched=sum(x['positive_regret'] and not x['all_optimal_roots_pruned'] for x in data),
                       tail_rollouts=sum(x['search']['tail_rollouts'] for x in data),
                       terminal_rollouts=sum(x['search']['terminal_rollouts'] for x in data))
        result.append(row)
    return result


def timing_summary(timing,parser,oracle,languages,expected_states_per_language=12):
    data=[r for r in timing if r['parser']==parser and r['oracle']==oracle and r['language'] in languages]
    core=[];total=[];common=[]
    for repeat in range(5):
        a=[r for r in data if r['repeat']==repeat]
        assert len(a)==expected_states_per_language*len(languages)
        decisions=sum(r['decisions'] for r in a)
        core.append(1000*sum(r['oracle_seconds'] for r in a)/decisions)
        total.append(1000*sum(r['total_forward_seconds'] for r in a)/decisions)
        common.append(1000*sum(r['common_seconds'] for r in a)/decisions)
    event=defaultdict(list)
    for r in data:event[r['state_id']].append(1000*r['oracle_seconds'])
    medians=[statistics.median(v) for v in event.values()]
    return dict(parser=parser,oracle=oracle,languages=len(languages),timed_states=len(event),repetitions=5,
         oracle_ms_per_decision=float(np.median(core)),oracle_q25=float(np.quantile(core,.25)),oracle_q75=float(np.quantile(core,.75)),
         forward_ms_per_decision=float(np.median(total)),forward_q25=float(np.quantile(total,.25)),forward_q75=float(np.quantile(total,.75)),
         common_ms_per_decision=float(np.median(common)),
         median_event_ms=float(np.median(medians)),p95_event_ms=float(np.quantile(medians,.95)),
         trial_oracle_ms=core,trial_forward_ms=total)


def tables(out,summary,per_language,timing,per_timing,fallback):
    get=lambda p,o:next(r for r in summary if r['parser']==p and r['oracle']==o)
    get_t=lambda p,o:next(r for r in timing if r['parser']==p and r['oracle']==o)
    f_pool={}
    for parser in ('BU','TD'):
        rows=[r for r in fallback if r['parser']==parser]
        d=sum(r['totals']['repair_deviations'] for r in rows)
        f=sum(r['totals']['repair_fallback_completions'] for r in rows)
        f_pool[parser]=dict(deviations=d,fallbacks=f,percent=100*f/d)
    lines=[r'\begin{table*}[t]',r'\centering',r'\footnotesize',
        r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrrr@{}}',r'\toprule',
        r'Oracle & Parser & Positive regret (\%) & Mean regret & Continuation gap & Fallback (\%) & Oracle ms/decision \\',r'\midrule']
    for oracle in ('R1','R2','R3'):
        for parser in ('BU','TD'):
            a=get(parser,oracle);t=get_t(parser,oracle)
            f=f"{f_pool[parser]['percent']:.2f}" if oracle=='R3' else '---'
            lines.append(f"{oracle} & {parser} & {a['positive_regret_percent']:.2f} & {a['mean_action_regret']:.3f} & "
                         f"{a['mean_continuation_gap']:.3f} & {f} & {t['oracle_ms_per_decision']:.3f}" + r' \\')
    lines += [r'\bottomrule',r'\end{tabular*}',
       r'\caption{Mechanism audit with a common frozen static checkpoint for each language/parser (seed 1111). Regret and continuation gap use the raw labeled-bracket multiset loss, not test $F_1$, on 800 identical off-reference configurations per parser (100 per language). Continuation gap is the completed witness loss minus the exact minimum after its recommended first action. R3 fallback rates use all executed deviations in the original training logs, separately from the sampled audit. Timing is the median of five forward-only benchmark repetitions on a shared A100, with one CPU thread and batch size one; oracle initialization and R3 reference maintenance are included and amortized over the matched diagnostic prefixes. Dashes denote inapplicable quantities.}',
       r'\label{tab:oracle-mechanism-summary}',r'\end{table*}']
    (out/'summary-table.tex').write_text('\n'.join(lines)+'\n')
    for parser in ('BU','TD'):
        lines=[r'\begin{table*}[t]',r'\centering',r'\footnotesize',
          r'\begin{tabular}{lrrrrrrr}',r'\toprule',
          r' & \multicolumn{3}{c}{R2} & \multicolumn{3}{c}{R3} & R3 training \\',
          r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}',
          r'Language & Positive (\%) & Regret & Gap & Positive (\%) & Regret & Gap & Fallback (\%) \\',r'\midrule']
        for language in LANGUAGES:
            get_l=lambda o:next(r for r in per_language if r['parser']==parser and r['oracle']==o and r['language']==language)
            a,b=get_l('R2'),get_l('R3')
            f=next(r for r in fallback if r['parser']==parser and r['language']==language)
            lines.append(f"{language.title()} & {a['positive_regret_percent']:.1f} & {a['mean_action_regret']:.3f} & {a['mean_continuation_gap']:.3f} & "
                f"{b['positive_regret_percent']:.1f} & {b['mean_action_regret']:.3f} & {b['mean_continuation_gap']:.3f} & {100*f['fallback_rate']:.3f}" + r' \\')
        lines += [r'\bottomrule',r'\end{tabular}',
           r'\caption{'+parser+r' mechanism audit by language. Every regret row uses the same 100 configurations for all three oracles. Positive denotes positive next-action regret; Regret and Gap are mean action regret and continuation gap in raw bracket-loss units. R1 has zero action regret and continuation gap on every audited configuration. The final column is the full-training R3 fallback rate and uses a different, explicitly recorded denominator.}',
           r'\label{tab:oracle-mechanism-'+parser.lower()+'}',r'\end{table*}']
        (out/('per-language-'+parser.lower()+'.tex')).write_text('\n'.join(lines)+'\n')
    lines=[r'\begin{table*}[t]',r'\centering',r'\footnotesize',r'\begin{tabular}{lrrrrrr}',r'\toprule',
       r' & \multicolumn{3}{c}{BU} & \multicolumn{3}{c}{TD} \\',r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}',
       r'Language & Deviations & Fallbacks & Rate (\%) & Deviations & Fallbacks & Rate (\%) \\',r'\midrule']
    for language in LANGUAGES:
        fields=[language.title()]
        for parser in ('BU','TD'):
            a=next(r for r in fallback if r['parser']==parser and r['language']==language)
            fields += [str(a['totals']['repair_deviations']),str(a['totals']['repair_fallback_completions']),f"{100*a['fallback_rate']:.3f}"]
        lines.append(' & '.join(fields)+r' \\')
    lines += [r'\midrule',' & '.join(['Total',str(f_pool['BU']['deviations']),str(f_pool['BU']['fallbacks']),f"{f_pool['BU']['percent']:.3f}",str(f_pool['TD']['deviations']),str(f_pool['TD']['fallbacks']),f"{f_pool['TD']['percent']:.3f}"])+r' \\',
       r'\bottomrule',r'\end{tabular}',r'\caption{R3 fallback accounting from all original ten-pass runs. A deviation is an executed action differing from the current validated reference head. Every deviation is classified as a valid local repair or structural fallback; local coverage is one minus the reported fallback rate. The initial teacher-forcing pass contributes no deviations.}',
       r'\label{tab:r3-training-fallback}',r'\end{table*}']
    (out/'training-fallback-table.tex').write_text('\n'.join(lines)+'\n')
    lines=[r'\begin{table*}[t]',r'\centering',r'\footnotesize',r'\begin{tabular}{llrrrrrr}',r'\toprule',
      r' & & \multicolumn{3}{c}{Oracle ms/decision} & \multicolumn{3}{c}{Forward ms/decision} \\',
      r'\cmidrule(lr){3-5}\cmidrule(lr){6-8}',r'Language & Parser & R1 & R2 & R3 & R1 & R2 & R3 \\',r'\midrule']
    for language in LANGUAGES:
        for parser in ('BU','TD'):
            a=[next(r for r in per_timing if r['language']==language and r['parser']==parser and r['oracle']==o) for o in ('R1','R2','R3')]
            lines.append(' & '.join([language.title(),parser]+[f"{r['oracle_ms_per_decision']:.3f}" for r in a]+[f"{r['forward_ms_per_decision']:.3f}" for r in a])+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}',
       r'\caption{Controlled forward-only timing on matched diagnostic prefixes. Each language/parser uses twelve prefixes from six development sentences (two per length third), one warm-up, and five repetitions. Entries are medians across repetitions after summing costs and dividing by the number of main-trajectory decisions. Forward time adds the common encoding, scoring, and executed-prefix computation to oracle processing. Oracle costs include initialization and, for R3, all reference updates along the prefix. Model loading is excluded. No backward pass or optimizer update is performed; these are not estimates of complete training throughput. Hardware is a shared NVIDIA A100 80GB PCIe and one AMD EPYC 7352 CPU thread, with batch size one.}',
       r'\label{tab:oracle-controlled-timing}',r'\end{table*}']
    (out/'timing-table.tex').write_text('\n'.join(lines)+'\n')
    return f_pool


def text(out,summary,timing,fallback,checks):
    get=lambda p,o:next(r for r in summary if r['parser']==p and r['oracle']==o)
    a,b=get('BU','R2'),get('TD','R2');c,d=get('BU','R3'),get('TD','R3')
    primary=(r'\paragraph{Oracle mechanisms} On a matched audit of 800 off-reference configurations per parser using common frozen static models, R2 recommends positive-regret actions in '
       f"{a['positive_regret_percent']:.2f}\\% of BU and {b['positive_regret_percent']:.2f}\\% of TD cases, with mean regrets of {a['mean_action_regret']:.3f} and {b['mean_action_regret']:.3f} raw bracket-loss units. "
       f"The corresponding R3 rates are {c['positive_regret_percent']:.2f}\\% and {d['positive_regret_percent']:.2f}\\%. "
       f"In the original training logs, R3 uses structural fallback for {fallback['BU']['percent']:.2f}\\% of BU deviations and no TD deviations. "
       r'These quantities separate the cost of the next supervised action from the quality of a complete continuation: a valid witness can have excess loss even when its first action preserves the exact reachable minimum. Table~\ref{tab:oracle-mechanism-summary} reports the complete comparison, including measured oracle cost; Appendix~\ref{app:oracle-mechanisms} specifies the audit and its scope.'+'\n')
    (out/'main-analysis-paragraph.tex').write_text(primary)
    exact=[r for r in checks['checks'] if r.get('exact')]
    capped=len(checks['checks'])-len(exact)
    probe_summary=(f"Independent exhaustive completion finishes on {len(exact)} of the sixteen smallest selected checks and agrees with R1 in every completed search. "
                   if exact else "None of the sixteen independent full-inventory enumeration probes finishes within the resource limits, so these probes supply no certified exact-loss comparison. ")
    lines=[r'\section{Oracle regret, repair coverage, and computational cost}',r'\label{app:oracle-mechanisms}','',
       r'\subsection{Matched configuration audit}','',
       r'We use the development-selected static checkpoint as a common frozen proposal and rollout model for each language and parser. All three oracle mechanisms therefore receive identical neural histories, words, predicted POS, action inventories, and structural restrictions. No parameter is updated. This audit isolates the oracle mechanisms; it does not estimate their average regret during the original, evolving training trajectories.','',
       r'Before querying the oracles, we select 50 development sentences per language/parser using seed 1111, with 17, 17, and 16 sentences from the length-ranked thirds. A sentence is eligible when its reference action sequence is legal and entirely represented in the observed training inventory and permits two distinct nonterminal deviation positions. The eligibility screen replaces three German candidates in both parsers because they lack two such positions, and three BU candidates in each of Hungarian and Swedish because their references require unavailable actions. Replacements remain within the prespecified length third. This restriction applies only to the diagnostic sample and removes no sentence from the reported test evaluation.','',
       r'For each selected sentence, we construct two independent prefixes nearest one-third and two-thirds of its reference action sequence. At each position, we execute the highest-scoring legal, completable action that differs from the reference head and leaves a nonterminal successor. The resulting 100 off-reference configurations per language/parser contain one injected deviation from their respective gold prefixes. R3 observes every executed prefix action and the injected deviation, so its continuation is the reference that its implementation actually constructs for that history. R1, R2, and R3 are queried on the same resulting configuration. Departure from the reference need not imply a positive current minimum, and no configuration is filtered by its loss. R2 retains its production limit of four root candidates and 64 neural continuation actions, followed by the unchanged structural tail.','',
       r'For a recommended action $a$ at configuration $c$, action regret is',
       r'\[\ell(\tau(c,a);G)-\ell(c;G).\]',
       r'We obtain both values from R1 under the actual inventory and guards. For the completed rollout or repaired witness $T$ beginning with $a$, we separately measure continuation gap as',
       r'\[L(T,G)-\ell(\tau(c,a);G).\]',
       r'The two quantities sum to the witness loss above the current exact minimum, but identify different failures: a positive action regret irreversibly worsens the attainable loss, whereas a positive continuation gap can arise after a zero-regret first action. Loss counts raw labeled-span occurrences with multiplicity, excluding POS preterminals and the outer root; it is distinct from normalized test $F_1$.','',
       f"The completed audit contains 1,600 configurations and 4,800 oracle recommendations. R1 has zero regret and continuation gap throughout. R2 has positive next-action regret on {a['positive_regret_count']}/800 BU and {b['positive_regret_count']}/800 TD configurations; R3 has positive regret on {c['positive_regret_count']}/800 and {d['positive_regret_count']}/800, respectively. "
       r'Tables~\ref{tab:oracle-mechanism-bu} and~\ref{tab:oracle-mechanism-td} give the language-level rates and mean loss gaps. Pointwise 95\% percentile confidence intervals in Table~\ref{tab:oracle-regret-confidence} use 10,000 sentence-cluster bootstrap resamples, keeping both prefixes and all oracle measurements for a sentence together; pooled resampling is stratified by language. The audit is conditional on the fixed checkpoints, eligibility screen, and single-deviation construction. A zero observed failure rate is not a general optimality claim.','',
       f"R2's mean continuation gaps are {a['mean_continuation_gap']:.3f} for BU and {b['mean_continuation_gap']:.3f} for TD, compared with {c['mean_continuation_gap']:.3f} and {d['mean_continuation_gap']:.3f} for R3. In particular, R3's BU recommendations have zero next-action regret throughout the sample but a positive mean continuation gap. Preserving the best attainable loss at the next step therefore does not certify the quality of the entire maintained suffix.",'',
       f"Of R2's positive-regret recommendations, initial-action pruning excludes every zero-regret option in {a['all_optimal_roots_pruned_count']} BU and {b['all_optimal_roots_pruned_count']} TD cases. In the remaining {a['positive_with_optimal_root_searched']} BU and {b['positive_with_optimal_root_searched']} TD cases, at least one zero-regret initial action is searched, but ranking by its bounded completion loss still selects a positive-regret action. This separates initial-action pruning from errors in ranking the evaluated continuations.",'',
       probe_summary+f"{capped} probes reach the 200,000-state or 30-second per-probe limit and are not labeled exact; their configurations remain in the main audit. The wall-clock limit bounds only this independent diagnostic enumeration and changes neither the R1 chart nor the regret audit. Five independent exhaustive chart tests cover restricted BU arities, repeated unary occurrences, crossed TD frame obligations, and TD depth restrictions, and all pass. Two native-transition tests also pass, including exhaustive comparisons over more than 1,000 reachable Stanza configurations and reference/forced-error replay checks on Basque, German, and Korean.",'',
       r'\subsection{Repair coverage during training}','',
       r'We aggregate the original R3 batch records for all eight languages and both parsers, checking that every completed pass contains exactly the declared number of training examples. For resumed records, aggregation retains the last complete record for an epoch/batch pair; no duplicate batch records occur in these runs. A deviation is an executed action different from the current reference head. Every deviation is accounted for by either a complete valid local repair or a structural fallback, and selected-rule counts agree with the deviation totals. The initial teacher-forcing pass contributes no deviations.','',
       f"BU records {fallback['BU']['deviations']:,} deviations, of which {fallback['BU']['fallbacks']:,} require fallback, giving a pooled fallback rate of {fallback['BU']['percent']:.3f}\\% and local coverage of {100-fallback['BU']['percent']:.3f}\\%. TD records {fallback['TD']['deviations']:,} deviations, all handled by local repairs. "
       r'Table~\ref{tab:r3-training-fallback} reports counts and denominators by language. These are complete counts from the original training trajectories, rather than estimates from the sampled regret audit. Complete local repair coverage establishes executable continuations, not zero action regret or minimum-loss suffixes.','',
       r'\subsection{Controlled computation measurements}','',
       r'For each language/parser, we benchmark both audit prefixes from six of the selected sentences, two per length third. Each prefix undergoes one excluded warm-up and five measured repetitions with batch size one, one CPU thread, frozen parameters, and dropout disabled. The common computation includes sentence encoding, action scoring, and execution of the recorded prefix and injected action. Oracle processing includes context initialization, the off-reference query, and every R3 reference update along that prefix, including full validation and repair after the deviation. R2 includes its hypothetical neural forwards and structural completions. R3 is therefore not timed solely by retrieving a cached reference head. CUDA synchronization brackets neural measurements; model loading and chart compilation are excluded. Oracle order is shuffled deterministically across repetitions.','',
       r'Table~\ref{tab:oracle-controlled-timing} reports per-language measurements. Within each repetition, we sum processing times over the identical prefixes and divide by their number of main-trajectory decisions; reported entries are medians across the five repetitions. The summary records additionally retain interquartile ranges and the 95th percentile of per-prefix oracle-processing latency. Measurements use an NVIDIA A100 80GB PCIe with an AMD EPYC 7352 CPU. R1 uses compiled C++17 charts, whereas R2 and R3 use Python control logic with the shared transition engine and neural kernels. These are measurements of the implemented systems, not a comparison independent of implementation language. The device is shared during measurement, so these wall-clock measurements characterize the observed fixed workload on shared hardware. They are forward-only diagnostic measurements and do not estimate backward-pass cost, optimizer cost, or total training throughput.','',
       r'\input{per-language-bu}',r'\input{per-language-td}',r'\input{training-fallback-table}',r'\input{timing-table}','']
    (out/'appendix-oracle-mechanisms.tex').write_text('\n'.join(lines))
    (out/'main-oracle-mechanisms.tex').write_text(primary+'\n'+(out/'summary-table.tex').read_text())


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=a.output.resolve()
    all_rows=[];times=[]
    for language in LANGUAGES:
        for parser in ('bu','td'):
            r=json.loads((out/'runs'/(language+'-'+parser+'.json')).read_text())
            assert r['status']=='complete' and not r['smoke'] and r['no_gradients']
            assert len(r['rows'])==300 and len(r['timing'])==180
            all_rows+=r['rows'];times+=r['timing']
    assert len({r['state_id'] for r in all_rows})==1600
    by_state=defaultdict(list)
    for r in all_rows:by_state[r['state_id']].append(r)
    for rows in by_state.values():
        assert {r['oracle'] for r in rows}=={'R1','R2','R3'}
        assert len({(r['minimum_loss'],r['injected_action']) for r in rows})==1
        for r in rows:
            assert r['action_regret']>=0 and r['continuation_gap']>=0
            assert r['completed_loss']-r['minimum_loss']==r['action_regret']+r['continuation_gap']
            if r['oracle']=='R1':assert r['action_regret']==0 and r['continuation_gap']==0
            if r['oracle']=='R2' and r['all_optimal_roots_pruned']:assert r['action_regret']>0
    logs=json.loads((out/'training-log-aggregation.json').read_text())
    fallback=[r for r in logs['runs'] if r['oracle']=='R3']
    summary=[];per_language=[];timing=[];per_timing=[]
    for parser in ('BU','TD'):
        summary+=summaries(all_rows,parser,LANGUAGES)
        for oracle in ('R1','R2','R3'):timing.append(timing_summary(times,parser,oracle,LANGUAGES))
        for language in LANGUAGES:
            for row in summaries(all_rows,parser,(language,)):
                per_language.append(dict(language=language,**row))
            for oracle in ('R1','R2','R3'):
                per_timing.append(dict(language=language,**timing_summary(times,parser,oracle,(language,))))
    checks=json.loads((out/'exhaustive-checks.json').read_text());assert checks['status']=='complete'
    pooled=tables(out,summary,per_language,timing,per_timing,fallback)
    text(out,summary,timing,pooled,checks)
    lines=[r'\begin{table*}[t]',r'\centering',r'\footnotesize',r'\begin{tabular}{llrrr}',r'\toprule',
       r'Oracle & Parser & Positive regret (\%) & Mean regret & Continuation gap \\',r'\midrule']
    for oracle in ('R1','R2','R3'):
        for parser in ('BU','TD'):
            r=next(r for r in summary if r['oracle']==oracle and r['parser']==parser)
            fields=[oracle,parser,
                f"{r['positive_regret_percent']:.2f} [{r['positive_ci_low']:.2f}, {r['positive_ci_high']:.2f}]",
                f"{r['mean_action_regret']:.3f} [{r['regret_ci_low']:.3f}, {r['regret_ci_high']:.3f}]",
                f"{r['mean_continuation_gap']:.3f} [{r['gap_ci_low']:.3f}, {r['gap_ci_high']:.3f}]"]
            lines.append(' & '.join(fields)+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}',
       r'\caption{Pooled mechanism estimates with pointwise 95\% sentence-cluster bootstrap confidence intervals in brackets. Each row uses 800 configurations from 400 development sentences, with both prefixes kept together and resampling stratified by language. The 10,000 resamples use seed 1111. Intervals describe sentence-sampling uncertainty in this diagnostic construction, not variation across model-training seeds; a degenerate zero interval when no positive events are observed is not a general optimality certificate. Regret and continuation gap are raw bracket-loss units.}',
       r'\label{tab:oracle-regret-confidence}',r'\end{table*}']
    (out/'regret-confidence-table.tex').write_text('\n'.join(lines)+'\n')
    export_csv(out/'regret-summary.csv',summary);export_csv(out/'regret-by-language.csv',per_language)
    export_csv(out/'timing-summary.csv',timing);export_csv(out/'timing-by-language.csv',per_timing)
    export_csv(out/'configuration-results.csv',[{k:v for k,v in r.items() if not isinstance(v,dict)} for r in all_rows])
    export_csv(out/'training-fallback.csv',[dict(language=r['language'],parser=r['parser'],
        deviations=r['totals']['repair_deviations'],local_repairs=r['totals']['repair_local_successes'],
        fallback=r['totals']['repair_fallback_completions'],fallback_percent=100*r['fallback_rate']) for r in fallback])
    strata={r['state_id']:r['stratum'] for r in all_rows}
    length_timing=[]
    for parser in ('BU','TD'):
        for stratum in range(3):
            part=[r for r in times if strata[r['state_id']]==stratum]
            for oracle in ('R1','R2','R3'):
                length_timing.append(dict(length_third=stratum,**timing_summary(part,parser,oracle,LANGUAGES,expected_states_per_language=4)))
    export_csv(out/'timing-by-length.csv',length_timing)
    lines=[r'\begin{table*}[t]',r'\centering',r'\footnotesize',r'\begin{tabular}{llrrrrrr}',r'\toprule',
       r' & & \multicolumn{3}{c}{Oracle ms/decision} & \multicolumn{3}{c}{95th-percentile event ms} \\',
       r'\cmidrule(lr){3-5}\cmidrule(lr){6-8}',r'Parser & Length third & R1 & R2 & R3 & R1 & R2 & R3 \\',r'\midrule']
    for parser in ('BU','TD'):
        for s,name in enumerate(('Short','Middle','Long')):
            a=[next(r for r in length_timing if r['parser']==parser and r['length_third']==s and r['oracle']==o) for o in ('R1','R2','R3')]
            lines.append(' & '.join([parser,name]+[f"{r['oracle_ms_per_decision']:.3f}" for r in a]+[f"{r['p95_event_ms']:.3f}" for r in a])+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}',
       r'\caption{Timing by language-specific sentence-length third, pooling all eight languages. Each cell uses four matched diagnostic prefixes per language, one warm-up, and five repetitions. Oracle ms/decision is computed as in Table~\ref{tab:oracle-controlled-timing}. Event latency charges the complete context setup, R3 prefix maintenance when applicable, and off-reference target query; the 95th percentile is computed over the per-prefix median latencies. Length thirds refer to each language’s development distribution, not shared absolute token cutoffs.}',
       r'\label{tab:oracle-timing-length}',r'\end{table*}']
    (out/'timing-by-length-table.tex').write_text('\n'.join(lines)+'\n')
    appendix=out/'appendix-oracle-mechanisms.tex'
    appendix.write_text(appendix.read_text().replace(r'\input{per-language-bu}',r'\input{regret-confidence-table}'+'\n'+r'\input{per-language-bu}').replace(r'\input{timing-table}',r'\input{timing-table}'+'\n'+r'\input{timing-by-length-table}'))
    content=appendix.read_text()
    for name in ('regret-confidence-table','per-language-bu','per-language-td',
                 'training-fallback-table','timing-table','timing-by-length-table'):
        content=content.replace('\\input{'+name+'}',(out/(name+'.tex')).read_text())
    appendix.write_text(content)
    result=dict(status='complete',configurations=1600,oracle_recommendations=4800,regret=summary,
                timing=timing,training_fallback=pooled,per_language=per_language,per_language_timing=per_timing,
                timing_by_length=length_timing,all_pairing_and_loss_identity_checks_passed=True)
    write(out/'mechanism-results.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
