"""Claim independent experiment tasks using filesystem locks; safe to resume."""
import argparse
import fcntl
import json
import subprocess
import sys
import time
from pathlib import Path

from sarcasm_data import atomic_json


def make_plan(project):
    paths = {
        'bertweet': (project / 'bertweet_snapshot.txt').read_text().strip(),
        'qwen17': '/fs/cml-projects/opsd_analysis/OPSD_JX/hf_cache/hub/models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e',
        'qwen4': '/fs/cml-projects/opsd_analysis/OPSD_JX/hf_cache/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c',
    }
    plan = []
    for seed in (42,43,44):
        for dataset, context in [('isarc','response'),('csc','response'),('csc','context')]:
            for model in ['qwen17','qwen4','bertweet']:
                plan.append({'name':f'{dataset}_{context}_{model}_seed{seed}', 'dataset':dataset,
                             'context':context,'model':model,'model_path':paths[model], 'seed':seed,'unadapted':False})
    for dataset, context in [('isarc','response'),('csc','response'),('csc','context')]:
        plan.append({'name':f'{dataset}_{context}_bertweet_seed42_unadapted','dataset':dataset,
                     'context':context,'model':'bertweet','model_path':paths['bertweet'],'seed':42,'unadapted':True})
    return plan


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--project',type=Path,required=True)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--initialize-only',action='store_true')
    args=p.parse_args()
    root=args.root
    plan=make_plan(args.project)
    plan_path=root/'experiment_plan.json'
    if plan_path.exists() and json.loads(plan_path.read_text())!=plan: raise ValueError('Experiment plan changed')
    if not plan_path.exists(): atomic_json(plan_path,plan)
    if args.initialize_only:
        print('PLAN',len(plan),'configurations; 27 trained and 3 unadapted',flush=True)
        return
    locks=root/'locks';locks.mkdir(exist_ok=True)
    while True:
        if all((root/'runs'/task['name']/'results.json').exists() for task in plan):
            print('ALL_EXPERIMENTS_COMPLETE',flush=True);return
        correction_ready=all((root/'corrections'/f'{m}.complete.json').exists() for m in ('qwen','symspell'))
        ran=False
        pending_count=failed_count=0
        for stage, marker in [('train','trained.json'),('evaluate','results.json')]:
            if stage=='evaluate' and not correction_ready: continue
            for task in plan:
                run=root/'runs'/task['name']
                if (run/marker).exists():continue
                if stage=='evaluate' and not (run/'trained.json').exists():continue
                pending_count+=1
                failed=run/f'{stage}.failed.json'
                if failed.exists():failed_count+=1;continue
                with (locks/f"{task['name']}.lock").open('a') as lock:
                    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:continue
                    if (run/marker).exists():continue
                    command=[sys.executable,'-u',str(Path(__file__).with_name('train_full.py')),
                             '--root',str(root),'--model',task['model'],'--model-path',task['model_path'],
                             '--dataset',task['dataset'],'--context',task['context'],
                             '--seed',str(task['seed']),'--stage',stage]
                    if task['unadapted']:command.append('--unadapted')
                    log=root/'logs'/f"{task['name']}_{stage}.log"
                    print('START',stage,task['name'],flush=True)
                    with log.open('a') as handle:
                        process=subprocess.run(command,stdout=handle,stderr=subprocess.STDOUT)
                    if process.returncode:
                        atomic_json(failed,{'exit_code':process.returncode,'stage':stage,'log':str(log)})
                        print('FAILED',stage,task['name'],process.returncode,flush=True)
                    else:print('DONE',stage,task['name'],flush=True)
                    ran=True
                break
            if ran:break
        if not ran:
            if pending_count and failed_count==pending_count:
                raise RuntimeError('All runnable tasks failed; inspect recorded logs')
            time.sleep(10)


if __name__=='__main__':main()
