"""Paired cluster bootstrap of predeclared model/correction/context contrasts."""
import argparse
import csv
import functools
import json
from pathlib import Path

import numpy as np

from full_data import read_jsonl
from sarcasm_data import atomic_json, normalized


def macro_from_counts(counts):
    tn, fp, fn, tp = (counts[...,i] for i in range(4))
    pos=np.divide(2*tp,2*tp+fp+fn,out=np.zeros_like(tp,dtype=float),where=(2*tp+fp+fn)!=0)
    neg=np.divide(2*tn,2*tn+fp+fn,out=np.zeros_like(tn,dtype=float),where=(2*tn+fp+fn)!=0)
    return (pos+neg)/2


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--draws',type=int,default=2000)
    args=p.parse_args();root=args.root
    rng=np.random.default_rng(20261208)
    datasets={d:read_jsonl(root/'data'/d/'test/clean.jsonl') for d in ('isarc','csc')}
    grouping={}
    for dataset,rows in datasets.items():
        keys=[normalized(r['context'] if dataset=='csc' else r['text']) for r in rows]
        groups,inverse=np.unique(keys,return_inverse=True)
        # Same resamples for every contrast in a dataset retain pairing.
        weights=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=args.draws).astype(np.float64)
        grouping[dataset]=(inverse,weights)
    @functools.lru_cache(maxsize=None)
    def predictions(dataset,context,model,seed,condition,correction):
        path=root/'runs'/f'{dataset}_{context}_{model}_seed{seed}'/'predictions'/f'test_{condition}_{correction}.csv'
        with path.open(newline='') as handle:return np.array([int(r['prediction']) for r in csv.DictReader(handle)])
    def system(dataset,context,model,correction,conditions):
        return np.stack([predictions(dataset,context,model,seed,condition,correction)
                         for seed in (42,43,44) for condition in conditions])
    def contrast(dataset,a,b):
        inverse,weights=grouping[dataset]
        labels=np.array([r['label'] for r in datasets[dataset]])
        both=np.stack([a,b])
        counts=np.zeros((weights.shape[1],2,both.shape[1],4),dtype=np.float64)
        for system_index in range(2):
            for variant in range(both.shape[1]):
                np.add.at(counts[:,system_index,variant,:],(inverse,2*labels+both[system_index,variant]),1)
        point=macro_from_counts(counts.sum(0)).mean(-1)
        boot=(weights @ counts.reshape(weights.shape[1],-1)).reshape(args.draws,2,both.shape[1],4)
        scores=macro_from_counts(boot).mean(-1)
        delta=scores[:,0]-scores[:,1]
        low,high=np.quantile(delta,[.025,.975])
        return {'macro_f1_difference':float(point[0]-point[1]),'ci95_low':float(low),'ci95_high':float(high),
                'clusters':weights.shape[1],'draws':args.draws,'variants_averaged':both.shape[1]}
    rows=[]
    noisy=[f'{kind}_20' for kind in ('insertion','deletion','substitution','transposition')]
    for dataset,context in [('isarc','response'),('csc','response'),('csc','context')]:
        for model in ('bertweet','qwen17','qwen4'):
            for correction in ('symspell','qwen'):
                result=contrast(dataset,system(dataset,context,model,correction,noisy),system(dataset,context,model,'none',noisy))
                rows.append({'dataset':dataset,'context':context,'contrast':correction+'_minus_none_at_20','model':model}|result)
        for other in ('qwen17','bertweet'):
            result=contrast(dataset,system(dataset,context,'qwen4','none',['clean']),system(dataset,context,other,'none',['clean']))
            rows.append({'dataset':dataset,'context':context,'contrast':'qwen4_minus_'+other+'_clean','model':'qwen4'}|result)
    for model in ('bertweet','qwen17','qwen4'):
        for correction in ('none','symspell','qwen'):
            result=contrast('csc',system('csc','context',model,correction,noisy),system('csc','response',model,correction,noisy))
            rows.append({'dataset':'csc','context':'context-minus-response','contrast':correction+'_context_gain_at_20','model':model}|result)
        result=contrast('csc',system('csc','context',model,'none',['clean']),system('csc','response',model,'none',['clean']))
        rows.append({'dataset':'csc','context':'context-minus-response','contrast':'none_context_gain_clean','model':model}|result)
    with (root/'analysis/paired_bootstrap.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    atomic_json(root/'analysis/bootstrap_protocol.json',{
        'seed':20261208,'draws':args.draws,'interval':'unadjusted 95% percentile; exploratory, no multiple-comparison correction',
        'isarc_unit':'normalized clean text; duplicate text rows resampled together',
        'csc_unit':'normalized context text; all responses and repeated annotations-derived groups in context resampled together',
        'pairing':'same resampled units for both systems, all 3 training seeds, and all compared conditions',
        'uncertainty':'held-out sampling conditional on these fitted models and this fixed noise realization; not a confidence interval over all possible training seeds',
        'contrasts':len(rows)})
    print('PAIRED_BOOTSTRAP_COMPLETE',len(rows),flush=True)


if __name__=='__main__':main()
