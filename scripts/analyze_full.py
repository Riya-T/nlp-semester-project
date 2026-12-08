"""Verify every saved prediction and aggregate the completed experiment matrix."""
import argparse
import csv
import functools
import gzip
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

from full_data import read_jsonl
from sarcasm_data import CONDITIONS, atomic_json, binary_metrics, fingerprint

METRICS = ['accuracy','macro_f1','positive_precision','positive_recall','positive_f1',
           'delta_from_uncorrected_clean','delta_from_same_correction_clean','prediction_flip_rate',
           'fraction_noisy_texts_changed']
KEYS = ['dataset','context','model','unadapted','split','condition','correction','nominal_rate']


def write_csv(path, rows):
    if not rows: return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)


def assert_close(a,b,context):
    if not math.isclose(a,b,rel_tol=1e-11,abs_tol=1e-11):
        raise ValueError(f'{context}: {a} != {b}')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    args=p.parse_args()
    root=args.root
    out=root/'analysis';out.mkdir(exist_ok=True)
    plan=json.loads((root/'experiment_plan.json').read_text())
    missing=[t['name'] for t in plan if not (root/'runs'/t['name']/'results.json').exists()]
    if missing:raise RuntimeError('Incomplete experiments: '+', '.join(missing))
    @functools.lru_cache(maxsize=None)
    def data_rows(dataset,split,condition):
        return read_jsonl(root/'data'/dataset/split/f'{condition}.jsonl')
    flat=[];intensity=[];category=[];secondary=[];runs=[];flip_audit=[];error_examples=[]
    prediction_files=prediction_rows=0
    expected_conditions={(s,c,m) for s in ('validation','test') for c,_,_ in CONDITIONS for m in ('none','symspell','qwen')}
    correction_hashes={m:fingerprint(root/'corrections'/f'{m}.jsonl') for m in ('symspell','qwen')}
    for task in plan:
        run=root/'runs'/task['name']
        result=json.loads((run/'results.json').read_text())
        if result['correction_sha256']!=correction_hashes:raise ValueError('Corrections differ from those used for inference')
        config=json.loads((run/'config.json').read_text())
        if {(s['split'],s['condition'],s['correction']) for s in result['conditions']} != expected_conditions:
            raise ValueError('Missing or duplicated conditions: '+task['name'])
        if len(result['conditions'])!=78:raise ValueError('Unexpected result count')
        clean_predictions={};clean_macro={};uncorrected={}
        for scores in result['conditions']:
            split,condition,correction=(scores[k] for k in ('split','condition','correction'))
            rows=data_rows(task['dataset'],split,condition)
            path=run/'predictions'/f'{split}_{condition}_{correction}.csv'
            with path.open(newline='') as handle:pred=list(csv.DictReader(handle))
            if len(pred)!=len(rows):raise ValueError('Prediction count mismatch')
            labels=[];predicted=[]
            for saved,row in zip(pred,rows):
                if saved['id']!=row['id'] or int(saved['row_id'])!=row['row_id'] or int(saved['label'])!=row['label']:
                    raise ValueError('Prediction ID/label alignment mismatch: '+str(path))
                probability=float(saved['p_sarcastic'])
                if not math.isfinite(probability) or not 0<=probability<=1 or int(saved['prediction'])!=int(probability>.5):
                    raise ValueError('Invalid probability/prediction')
                if saved['changed']!=str(row['changed']):raise ValueError('Noise changed flag mismatch')
                labels.append(row['label']);predicted.append(int(saved['prediction']))
            actual=binary_metrics(labels,predicted)
            for k in ['n','accuracy','macro_f1','positive_precision','positive_recall','positive_f1']:
                assert_close(actual[k],scores[k],str(path)+':'+k)
            if actual['confusion_matrix_true_rows_predicted_columns']!=scores['confusion_matrix_true_rows_predicted_columns']:
                raise ValueError('Confusion mismatch')
            if condition=='clean':
                clean_predictions[split,correction]=predicted
                clean_macro[split,correction]=actual['macro_f1']
                if correction=='none':
                    baseline=binary_metrics(labels,[result['majority_label']]*len(rows))
                    if baseline!=result['majority_baseline'][split]:raise ValueError('Majority baseline mismatch')
            assert_close(scores['delta_from_uncorrected_clean'],actual['macro_f1']-clean_macro[split,'none'],'clean delta')
            assert_close(scores['delta_from_same_correction_clean'],actual['macro_f1']-clean_macro[split,correction],'corrected clean delta')
            assert_close(scores['prediction_flip_rate'],sum(a!=b for a,b in zip(predicted,clean_predictions[split,'none']))/len(rows),'flip rate')
            assert_close(scores['fraction_noisy_texts_changed'],sum(r['changed'] for r in rows)/len(rows),'noise fraction')
            for k in ('dataset','context','model','seed','unadapted'):
                if scores[k]!=task[k]:raise ValueError('Task metadata mismatch')
            if correction=='none':
                uncorrected[split,condition]=pred
            else:
                before=uncorrected[split,condition]
                improved=[i for i,(b,a) in enumerate(zip(before,predicted)) if int(b['prediction'])!=labels[i] and a==labels[i]]
                harmed=[i for i,(b,a) in enumerate(zip(before,predicted)) if int(b['prediction'])==labels[i] and a!=labels[i]]
                flip_audit.append({k:scores[k] for k in KEYS+['seed']}|
                                  {'n':len(rows),'wrong_to_correct':len(improved),'correct_to_wrong':len(harmed)})
                if split=='test' and task['seed']==42 and not task['unadapted'] and (condition=='clean' or condition.endswith('_20')):
                    clean_rows=data_rows(task['dataset'],split,'clean')
                    for direction,indices in [('wrong_to_correct',improved),('correct_to_wrong',harmed)]:
                        if not indices:continue
                        i=random.Random(42).choice(indices);row=rows[i]
                        error_examples.append({k:scores[k] for k in ['dataset','context','model','seed','condition','correction']}|
                            {'direction':direction,'id':row['id'],'label':row['label'],'context_text':row['context'],
                             'original_clean':clean_rows[i]['text'],'noisy':row['text'],'text_key':row['text_key'],
                             'p_before':before[i]['p_sarcastic'],'p_after':pred[i]['p_sarcastic']})
            flat.append({k:scores[k] for k in KEYS+['seed','n']+METRICS})
            for rating,values in scores.get('intensity',{}).items():
                idx=[i for i,r in enumerate(rows) if r['intensity']==int(rating)]
                if values['n']!=len(idx):raise ValueError('Intensity support mismatch')
                if idx:assert_close(values['accuracy'],sum(labels[i]==predicted[i] for i in idx)/len(idx),'intensity accuracy')
                intensity.append({k:scores[k] for k in KEYS+['seed']}|{'intensity':int(rating)}|values)
            for name,values in scores.get('category_recall',{}).items():
                idx=[i for i,r in enumerate(rows) if r['categories'].get(name)==1]
                if values['n']!=len(idx):raise ValueError('Category support mismatch')
                if idx:assert_close(values['recall'],sum(predicted[i] for i in idx)/len(idx),'category recall')
                category.append({k:scores[k] for k in KEYS+['seed']}|{'category':name}|values)
            if task['dataset']=='csc':
                perceived=binary_metrics([int(r['perceived_mean']>=3.5) for r in rows],predicted)
                if perceived!=scores['secondary_perceived_label_metrics']:raise ValueError('Perceived-label metric mismatch')
                secondary.append({k:scores[k] for k in KEYS+['seed']}|
                                 {k:perceived[k] for k in ['n','accuracy','macro_f1','positive_precision','positive_recall','positive_f1']})
            prediction_files+=1;prediction_rows+=len(rows)
        trained=json.loads((run/'trained.json').read_text())
        selected_score=trained.get('best_validation_macro_f1')
        eval_score=clean_macro['validation','none']
        batching_changes=0
        if selected_score is not None and abs(selected_score-eval_score)>1e-12:
            audit_path=run/'reload_audit.json'
            if not audit_path.exists():
                raise ValueError(f'Checkpoint batching audit required: {task["name"]}: {selected_score} vs {eval_score}')
            audit=json.loads(audit_path.read_text())
            if audit['status']!='natural_order_reproduces_selected_checkpoint':raise ValueError('Invalid reload audit status')
            assert_close(audit['natural_order_macro_f1'],selected_score,'natural-order checkpoint score')
            assert_close(audit['deduplicated_order_macro_f1'],eval_score,'deduplicated checkpoint score')
            rows=data_rows(task['dataset'],'validation','clean')
            positions={r['id']:i for i,r in enumerate(rows)}
            reconstructed=list(clean_predictions['validation','none'])
            for changed in audit['different_predictions']:
                i=positions[changed['id']]
                if reconstructed[i]!=changed['deduplicated_batch_prediction'] or rows[i]['label']!=changed['label']:
                    raise ValueError('Reload audit row mismatch')
                reconstructed[i]=changed['natural_batch_prediction']
            assert_close(binary_metrics([r['label'] for r in rows],reconstructed)['macro_f1'],selected_score,'reconstructed selection score')
            batching_changes=len(audit['different_predictions'])
        runs.append({k:task[k] for k in ['name','dataset','context','model','seed','unadapted']}|
                    {'train_seconds':trained.get('training_metrics',{}).get('train_runtime',0),
                     'best_validation_macro_f1':selected_score,'reloaded_validation_macro_f1':eval_score,
                     'audited_bf16_batching_prediction_changes':batching_changes,
                     'unique_inference_inputs':result['unique_inputs']})
    write_csv(out/'all_conditions.csv',flat)
    write_csv(out/'run_summary.csv',runs)
    write_csv(out/'intensity_by_seed.csv',intensity)
    write_csv(out/'category_validation_by_seed.csv',category)
    write_csv(out/'perceived_label_metrics_by_seed.csv',secondary)
    write_csv(out/'correction_flip_counts.csv',flip_audit)
    grouped=defaultdict(list)
    for row in flat:grouped[tuple(row[k] for k in KEYS)].append(row)
    summary=[]
    for key,rows in sorted(grouped.items()):
        expected=1 if key[KEYS.index('unadapted')] else 3
        if len(rows)!=expected or len({r['seed'] for r in rows})!=expected:raise ValueError('Missing training seeds')
        aggregate=dict(zip(KEYS,key))|{'n':rows[0]['n'],'training_seeds':len(rows)}
        for metric in METRICS:
            values=[r[metric] for r in rows]
            aggregate[metric+'_mean']=statistics.mean(values)
            aggregate[metric+'_std']=statistics.stdev(values) if len(values)>1 else 0.0
        summary.append(aggregate)
    write_csv(out/'summary_by_condition.csv',summary)
    # Average the four operations within each seed, then calculate variation
    # across seeds; noise conditions are not counted as independent seeds.
    ratekeys=['dataset','context','model','unadapted','split','correction','nominal_rate']
    rate_seed=defaultdict(list)
    for row in flat:rate_seed[tuple(row[k] for k in ratekeys)+ (row['seed'],)].append(row['macro_f1'])
    rate_groups=defaultdict(list)
    for key,values in rate_seed.items():rate_groups[key[:-1]].append(statistics.mean(values))
    rates=[dict(zip(ratekeys,key))|{'macro_f1_mean':statistics.mean(values),
           'macro_f1_std':statistics.stdev(values) if len(values)>1 else 0.0,'training_seeds':len(values)}
           for key,values in sorted(rate_groups.items())]
    write_csv(out/'summary_by_rate.csv',rates)
    # Store the correction benefit against the same model/seed/condition.
    raw_lookup={(r['dataset'],r['context'],r['model'],r['unadapted'],r['split'],r['condition'],r['seed']):r['macro_f1']
                for r in flat if r['correction']=='none'}
    benefits=[]
    for row in flat:
        if row['correction']=='none':continue
        key=tuple(row[k] for k in ['dataset','context','model','unadapted','split','condition','seed'])
        benefits.append({k:row[k] for k in KEYS+['seed']}|{'macro_f1_gain':row['macro_f1']-raw_lookup[key]})
    write_csv(out/'correction_benefit_by_seed.csv',benefits)
    # Inspect corrections independently of classifier performance and labels.
    corrections={m:{r['key']:r for r in read_jsonl(root/'corrections'/f'{m}.jsonl')} for m in ('symspell','qwen')}
    pool={r['key']:r['text'] for r in read_jsonl(root/'data/correction_inputs.jsonl')}
    for method,lookup in corrections.items():
        if lookup.keys()!=pool.keys():raise ValueError('Incomplete or unexpected correction keys: '+method)
        for key,record in lookup.items():
            if record['text']!=pool[key] or not isinstance(record['corrected_text'],str):
                raise ValueError('Correction input/content mismatch: '+method)
    for row in error_examples:
        row['corrected']=corrections[row['correction']][row.pop('text_key')]['corrected_text']
    write_csv(out/'classification_error_examples.csv',error_examples)
    correction_audit=[];example_rows=[]
    for dataset in ('isarc','csc'):
        for split in ('validation','test'):
            clean=data_rows(dataset,split,'clean')
            for condition,_,_ in CONDITIONS:
                rows=data_rows(dataset,split,condition)
                for method,lookup in corrections.items():
                    records=[lookup[r['text_key']] for r in rows]
                    correction_audit.append({'dataset':dataset,'split':split,'condition':condition,'correction':method,
                        'n':len(rows),'changed_by_corrector':sum(r['text']!=p['corrected_text'] for r,p in zip(rows,records)),
                        'matches_original_clean':sum(c['text']==p['corrected_text'] for c,p in zip(clean,records)),
                        'generation_failures':sum(p['error'] is not None for p in records)})
                if split=='test' and (condition=='clean' or condition.endswith('_20')):
                    rng=random.Random(42)
                    for label in (0,1):
                        indices=[i for i,r in enumerate(rows) if r['label']==label]
                        for i in rng.sample(indices,min(2,len(indices))):
                            r=rows[i]
                            example_rows.append({'dataset':dataset,'id':r['id'],'condition':condition,'label':r['label'],'context':r['context'],
                                'original_clean':clean[i]['text'],'noisy':r['text'],
                                'symspell':corrections['symspell'][r['text_key']]['corrected_text'],
                                'qwen':corrections['qwen'][r['text_key']]['corrected_text']})
    write_csv(out/'correction_audit.csv',correction_audit)
    write_csv(out/'correction_examples.csv',example_rows)
    audit={'status':'all_saved_predictions_verified','configurations':len(plan),'trained_configurations':27,
           'unadapted_baselines':3,'prediction_files':prediction_files,'prediction_rows':prediction_rows,
           'evaluation_conditions_per_configuration':78,
           'correction_failures':{m:sum(r['error'] is not None for r in lookup.values()) for m,lookup in corrections.items()},
           'data_manifest_sha256':{d:fingerprint(root/'data'/f'{d}_manifest.json') for d in ('isarc','csc')}}
    atomic_json(out/'verification.json',audit)
    print(json.dumps(audit,indent=2),flush=True)


if __name__=='__main__':main()
