"""Publish lightweight full-experiment evidence, excluding model/checkpoint binaries."""
import argparse
import gzip
import io
import json
import shutil
import tarfile
from pathlib import Path

from sarcasm_data import atomic_json, fingerprint


def gzip_copy(source,target):
    with source.open('rb') as src,target.open('wb') as raw:
        with gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as dst:
            shutil.copyfileobj(src,dst)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();root=args.root;out=args.output
    verification=json.loads((root/'analysis/verification.json').read_text())
    if verification['configurations']!=30 or verification['prediction_files']!=2340:
        raise ValueError('Refusing to package an incomplete experiment')
    out.mkdir(parents=True,exist_ok=True)
    for name in ['experiment_plan.json','run_record.json']:
        shutil.copy2(root/name,out/name)
    for directory,patterns in [('data',['*_manifest.json','data_summary.json']),
                               ('corrections',['*.config.json','*.complete.json']),
                               ('analysis',['*.csv','*.png','*.svg','verification.json','bootstrap_protocol.json','loss_regression.json'])]:
        (out/directory).mkdir(exist_ok=True)
        for pattern in patterns:
            for source in sorted((root/directory).glob(pattern)):
                shutil.copy2(source,out/directory/source.name)
    for method in ('symspell','qwen'):
        gzip_copy(root/'corrections'/f'{method}.jsonl',out/'corrections'/f'{method}.jsonl.gz')
    plan=json.loads((root/'experiment_plan.json').read_text())
    for task in plan:
        source=root/'runs'/task['name'];target=out/'runs'/task['name'];target.mkdir(parents=True,exist_ok=True)
        for name in ['config.json','environment.json','trained.json','trainer_state.json','results.json','reload_audit.json']:
            if (source/name).exists():shutil.copy2(source/name,target/name)
        with (target/'predictions.tar.gz').open('wb') as raw:
            with gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as gz:
                with tarfile.open(fileobj=gz,mode='w') as tar:
                    for csv_path in sorted((source/'predictions').glob('*.csv')):
                        info=tar.gettarinfo(str(csv_path),arcname=csv_path.name)
                        info.uid=info.gid=0;info.uname=info.gname='';info.mtime=0;info.mode=0o644
                        with csv_path.open('rb') as handle:tar.addfile(info,handle)
    files=sorted(p for p in out.rglob('*') if p.is_file() and p.name not in ('README.md','artifact_manifest.json'))
    atomic_json(out/'artifact_manifest.json',{'protocol':'full_v1_corrected_loss','source_data':'existing repository CSVs',
        'configurations':30,'trained_configurations':27,'unadapted_baselines':3,'prediction_files':2340,
        'model_weights_included':False,'sha256':{str(p.relative_to(out)):fingerprint(p) for p in files}})
    print(json.dumps({'archived_files':len(files),'bytes':sum(p.stat().st_size for p in files)},indent=2),flush=True)


if __name__=='__main__':main()
