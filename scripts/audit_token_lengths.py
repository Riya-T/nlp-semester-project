"""Measure input truncation independently of predictions and checkpoint selection."""
import argparse
import csv
import json
import statistics
from pathlib import Path

from transformers import AutoTokenizer

from full_data import read_jsonl
from full_worker import make_plan
from train_full import input_text


def main():
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);p.add_argument('--root',type=Path,required=True)
    args=p.parse_args()
    paths={r['model']:r['model_path'] for r in make_plan(args.project)}
    output=[]
    for model,path in paths.items():
        options={'normalization':False,'use_fast':False} if model=='bertweet' else {}
        tokenizer=AutoTokenizer.from_pretrained(path,**options)
        for dataset,context in [('isarc','response'),('csc','response'),('csc','context')]:
            for split in ('train','validation','test'):
                rows=read_jsonl(args.root/'data'/dataset/split/'clean.jsonl')
                texts=[input_text(r,r['text'],dataset,context) for r in rows]
                encoded=tokenizer(texts,truncation=False,padding=False)['input_ids']
                lengths=[len(ids) for ids in encoded]
                output.append({'model':model,'dataset':dataset,'context':context,'split':split,'n':len(rows),
                               'token_limit':128,'mean_tokens_before_truncation':statistics.mean(lengths),
                               'max_tokens_before_truncation':max(lengths),'truncated_examples':sum(n>128 for n in lengths),
                               'truncated_fraction':sum(n>128 for n in lengths)/len(lengths)})
    with (args.root/'analysis/token_lengths.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(output[0]),lineterminator='\n');writer.writeheader();writer.writerows(output)
    print(json.dumps([r for r in output if r['split']=='test'],indent=2),flush=True)


if __name__=='__main__':main()
