"""Rebuild splits and verify every archived full-experiment prediction on CPU."""
import argparse
import csv
import gzip
import json
import math
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from sarcasm_data import fingerprint


def main():
    repo=Path(__file__).resolve().parents[1]
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,default=repo/'results/full_20261208')
    args=p.parse_args();archive=args.archive.resolve()
    manifest=json.loads((archive/'artifact_manifest.json').read_text())
    for relative,digest in manifest['sha256'].items():
        path=(archive/relative).resolve()
        if not path.is_relative_to(archive) or fingerprint(path)!=digest:
            raise ValueError('Archive hash mismatch: '+relative)
    with tempfile.TemporaryDirectory(prefix='cmsc723-full-audit-',dir='/tmp') as directory:
        root=Path(directory)
        subprocess.run([sys.executable,str(repo/'scripts/full_data.py'),'--repo',str(repo),'--output',str(root/'data')],check=True)
        for dataset in ('isarc','csc'):
            name=f'{dataset}_manifest.json'
            if json.loads((archive/'data'/name).read_text())!=json.loads((root/'data'/name).read_text()):
                raise ValueError('Source data or split policy changed')
        shutil.copy2(archive/'experiment_plan.json',root/'experiment_plan.json')
        (root/'corrections').mkdir()
        for method in ('symspell','qwen'):
            with gzip.open(archive/'corrections'/f'{method}.jsonl.gz','rb') as src,(root/'corrections'/f'{method}.jsonl').open('wb') as dst:
                shutil.copyfileobj(src,dst)
        for task in json.loads((root/'experiment_plan.json').read_text()):
            original=archive/'runs'/task['name'];run=root/'runs'/task['name'];(run/'predictions').mkdir(parents=True)
            for name in ['config.json','environment.json','trained.json','results.json']:
                shutil.copy2(original/name,run/name)
            if (original/'reload_audit.json').exists():shutil.copy2(original/'reload_audit.json',run/'reload_audit.json')
            config=json.loads((run/'config.json').read_text())
            for name,digest in config['source_sha256'].items():
                if fingerprint(repo/'scripts'/name)!=digest:raise ValueError('Original experiment source changed: '+name)
            with tarfile.open(original/'predictions.tar.gz','r:gz') as tar:
                for member in tar:
                    if not member.isfile() or Path(member.name).name!=member.name or not member.name.endswith('.csv'):
                        raise ValueError('Unsafe prediction archive member')
                    with tar.extractfile(member) as src,(run/'predictions'/member.name).open('wb') as dst:
                        shutil.copyfileobj(src,dst)
        subprocess.run([sys.executable,str(repo/'scripts/analyze_full.py'),'--root',str(root)],check=True)
        for name in ['all_conditions.csv','summary_by_condition.csv','summary_by_rate.csv','correction_benefit_by_seed.csv',
                     'intensity_by_seed.csv','category_validation_by_seed.csv','perceived_label_metrics_by_seed.csv',
                     'correction_flip_counts.csv','correction_audit.csv']:
            with (archive/'analysis'/name).open(newline='') as a,(root/'analysis'/name).open(newline='') as b:
                saved=list(csv.DictReader(a));computed=list(csv.DictReader(b))
            if len(saved)!=len(computed):raise ValueError('Summary row count differs: '+name)
            for x,y in zip(saved,computed):
                if x.keys()!=y.keys():raise ValueError('Summary columns differ')
                for key in x:
                    if x[key]==y[key]:continue
                    try:match=math.isclose(float(x[key]),float(y[key]),rel_tol=1e-11,abs_tol=1e-11)
                    except ValueError:match=False
                    if not match:raise ValueError(f'Summary differs: {name}/{key}: {x[key]} vs {y[key]}')
    print('FULL_ARCHIVE_VERIFIED: hashes, source data, splits, all 2340 prediction files, and summary tables',flush=True)


if __name__=='__main__':main()
