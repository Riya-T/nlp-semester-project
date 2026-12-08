"""Audit any best-checkpoint score difference caused by batched BF16 inference."""
import argparse
import csv
import json
from pathlib import Path

from full_data import read_jsonl
from sarcasm_data import atomic_json, binary_metrics, fingerprint
from train_full import input_text


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);args=p.parse_args()
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from peft import PeftModel
    torch.set_num_threads(2)
    for run in sorted((args.root/'runs').iterdir()):
        if not (run/'results.json').exists() or run.name.endswith('_unadapted'):continue
        selected=json.loads((run/'trained.json').read_text())['best_validation_macro_f1']
        result=json.loads((run/'results.json').read_text())
        saved=next(r for r in result['conditions'] if r['split']=='validation' and r['condition']=='clean' and r['correction']=='none')
        if abs(saved['macro_f1']-selected)<1e-12:continue
        if (run/'reload_audit.json').exists():
            prior=json.loads((run/'reload_audit.json').read_text())
            if prior['selected_validation_macro_f1']==selected and prior['deduplicated_order_macro_f1']==saved['macro_f1']:
                continue
        config=json.loads((run/'config.json').read_text())
        qwen=config['model'].startswith('qwen')
        options={} if qwen else {'normalization':False,'use_fast':False}
        tokenizer=AutoTokenizer.from_pretrained(config['model_path'],**options)
        if tokenizer.pad_token_id is None:tokenizer.pad_token=tokenizer.eos_token
        tokenizer.padding_side='right'
        source=config['model_path'] if qwen else run/'best_model'
        model=AutoModelForSequenceClassification.from_pretrained(source,num_labels=2,
                torch_dtype=torch.bfloat16 if qwen else torch.float32,attn_implementation='sdpa')
        model.config.pad_token_id=tokenizer.pad_token_id;model.config.use_cache=False
        if qwen:model=PeftModel.from_pretrained(model,run/'best_model')
        model.to('cuda').eval()
        rows=read_jsonl(args.root/'data'/config['dataset']/'validation/clean.jsonl')
        texts=[input_text(r,r['text'],config['dataset'],config['context']) for r in rows]
        probabilities=[];predicted=[]
        with torch.inference_mode():
            for offset in range(0,len(texts),128):
                batch=tokenizer(texts[offset:offset+128],truncation=True,max_length=128,padding=True,pad_to_multiple_of=8,return_tensors='pt').to('cuda')
                with torch.autocast('cuda',dtype=torch.bfloat16):logits=model(**batch).logits.float()
                probabilities.extend(logits.softmax(-1)[:,1].cpu().tolist())
                predicted.extend(logits.argmax(-1).cpu().tolist())
        actual=binary_metrics([r['label'] for r in rows],predicted)
        if abs(actual['macro_f1']-selected)>1e-12:
            raise ValueError(f'Natural-order checkpoint reload does not reproduce selection: {run.name}: {actual["macro_f1"]} vs {selected}')
        with (run/'predictions/validation_clean_none.csv').open(newline='') as handle:cached=list(csv.DictReader(handle))
        changed=[{'id':row['id'],'label':row['label'],'natural_batch_probability':probability,
                  'deduplicated_batch_probability':float(before['p_sarcastic']),
                  'natural_batch_prediction':prediction,'deduplicated_batch_prediction':int(before['prediction'])}
                 for row,probability,prediction,before in zip(rows,probabilities,predicted,cached)
                 if prediction!=int(before['prediction'])]
        audit={'status':'natural_order_reproduces_selected_checkpoint','selected_validation_macro_f1':selected,
               'natural_order_macro_f1':actual['macro_f1'],'deduplicated_order_macro_f1':saved['macro_f1'],
               'natural_batch_size':128,'precision':'bfloat16','different_predictions':changed,
               'max_absolute_probability_difference':max(abs(a-float(b['p_sarcastic'])) for a,b in zip(probabilities,cached)),
               'checkpoint_sha256':{p.name:fingerprint(p) for p in (run/'best_model').glob('*.safetensors')},
               'interpretation':'BF16 batch-shape sensitivity near decision boundary; best checkpoint reproduced under original validation order'}
        atomic_json(run/'reload_audit.json',audit)
        print('RELOAD_AUDITED',run.name,json.dumps(audit),flush=True)
        del model
        torch.cuda.empty_cache()


if __name__=='__main__':main()
