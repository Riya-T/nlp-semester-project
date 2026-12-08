"""Wait for every configuration, then verify and produce the full report."""
import argparse
import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from sarcasm_data import atomic_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);p.add_argument('--root',type=Path,required=True)
    args=p.parse_args();root=args.root;scripts=Path(__file__).parent
    plan=json.loads((root/'experiment_plan.json').read_text())
    previous=-1
    while True:
        complete=sum((root/'runs'/t['name']/'results.json').exists() for t in plan)
        if complete!=previous:print('WAITING_FOR_EVALUATION',complete,'/',len(plan),flush=True);previous=complete
        if complete==len(plan):break
        failures=list((root/'runs').glob('*/*.failed.json'))
        if failures:raise RuntimeError('Failed tasks need review: '+str(failures))
        time.sleep(15)
    for name in ['analyze_full.py','bootstrap_full.py','plot_full.py','report_full.py']:
        command=[sys.executable,str(scripts/name),'--root',str(root)]
        if name=='report_full.py':command+=['--output',str(args.project/'repo/reports/full_20261208.md')]
        env=os.environ.copy()
        if name=='plot_full.py':
            env['PYTHONPATH']=str(root/'plot_deps')+os.pathsep+env.get('PYTHONPATH','')
            env['MPLCONFIGDIR']='/tmp/cmsc723-matplotlib'
        print('FINALIZING',name,flush=True)
        subprocess.run(command,check=True,env=env)
    atomic_json(root/'analysis/finished.json',{'status':'verified_and_analyzed',
                'finished_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
                'configurations':len(plan)})
    print('FULL_ANALYSIS_COMPLETE',flush=True)


if __name__=='__main__':main()
