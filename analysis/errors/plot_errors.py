"""Regenerate the three structural plots from locally computed analysis records."""
import argparse
import csv
import json
from pathlib import Path
import os

ORACLES=('static','R1','R2','R3')
NAMES={'static':'Static','R1':'Reachability (R1)','R2':'Rollout (R2)','R3':'Repair (R3)'}
COLORS={'static':'#707070','R1':'#0072B2','R2':'#D55E00','R3':'#009E73'}
CATEGORIES=('Reattachment','Different label','Missing branching constituent','Extra branching constituent',
            'Missing unary constituent','Extra unary constituent','Missing single-word phrase','Extra single-word phrase')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR',str(a.output/'.matplotlib'))
    os.environ.setdefault('XDG_CACHE_HOME',str(a.output/'.cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Patch
    data=json.loads((a.input/'bpa-common-results.json').read_text())
    with (a.input/'berkeley-comparison.csv').open() as f:rows=list(csv.DictReader(f))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,
                        'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
    y=np.arange(len(CATEGORIES))
    def save(fig,name):
        for extension in ('pdf','svg'):fig.savefig(a.output/(name+'.'+extension),bbox_inches='tight')
        plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12.8,9.3),sharey=True)
    for r,system in enumerate(('bu','td')):
        for c,field in enumerate(('events','bracket_errors')):
            ax=axes[r,c]
            for i,oracle in enumerate(ORACLES):
                categories=data['pooled'][oracle+'.'+system]['categories']
                values=[categories.get(k,{}).get(field,0) for k in CATEGORIES]
                ax.barh(y+(i-1.5)*.19,values,height=.17,color=COLORS[oracle],label=NAMES[oracle])
            ax.set_title(system.upper()+(' transformation events' if c==0 else ' attributed bracket errors'),loc='left')
            ax.set_yticks(y,CATEGORIES);ax.set_ylim(len(CATEGORIES)-.5,-.5);ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
    fig.legend([Patch(facecolor=COLORS[o]) for o in ORACLES],[NAMES[o] for o in ORACLES],ncol=4,loc='upper center')
    fig.tight_layout(rect=(0,0,1,.95));save(fig,'berkeley_error_categories')
    fig,axes=plt.subplots(1,2,figsize=(12.4,5.7),sharey=True)
    for ax,system in zip(axes,('bu','td')):
        base=data['pooled']['static.'+system]['categories']
        for i,oracle in enumerate(ORACLES[1:]):
            current=data['pooled'][oracle+'.'+system]['categories']
            values=[current.get(k,{}).get('bracket_errors',0)-base.get(k,{}).get('bracket_errors',0) for k in CATEGORIES]
            ax.barh(y+(i-1)*.23,values,height=.21,color=COLORS[oracle])
        ax.axvline(0,color='black',lw=.6);ax.set_title(system.upper(),loc='left')
        ax.set_yticks(y,CATEGORIES);ax.set_ylim(len(CATEGORIES)-.5,-.5);ax.set_xlabel('Change from static in attributed bracket errors')
    fig.legend([Patch(facecolor=COLORS[o]) for o in ORACLES[1:]],[NAMES[o] for o in ORACLES[1:]],ncol=3,loc='upper center')
    fig.tight_layout(rect=(0,0,1,.94));save(fig,'berkeley_error_changes')
    fig,axes=plt.subplots(1,2,figsize=(12.3,6),gridspec_kw={'width_ratios':[2.2,1]})
    fields=('move','relabel','insert','delete','excluded_sentence_errors')
    colors=('#48789F','#9274A8','#E7A44D','#62A78E','#E5E5E5')
    for i,row in enumerate(rows):
        left=0
        for field,color in zip(fields,colors):
            value=int(row[field]);axes[0].barh(i,value,left=left,color=color,hatch='////' if field==fields[-1] else None)
            left+=value
        if left!=int(row['full_corpus_errors']):raise ValueError('Full error accounting does not balance')
        axes[1].barh(i,int(row['excluded_sentence_errors']),color='#BBBBBB',hatch='////')
    labels=[NAMES[r['oracle']]+' '+r['parser'] for r in rows]
    for ax in axes:ax.set_yticks(range(len(rows)),labels);ax.invert_yaxis()
    axes[0].set_title('All test sentences',loc='left');axes[1].set_title('Common excluded sentences',loc='left')
    fig.legend([Patch(facecolor=c) for c in colors],['Reattachment','Relabeling','Insertion','Deletion','Excluded'],ncol=5,loc='upper center')
    fig.tight_layout(rect=(0,0,1,.93));save(fig,'berkeley_full_error_accounting')


if __name__=='__main__':main()
