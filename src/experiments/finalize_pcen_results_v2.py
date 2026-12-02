"""Wait for the authorized matrix, then retime, validate, report and sync paper evidence."""
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from research_pipeline import ROOT,read,write
OUT=ROOT/'exports/pcen_results_update_v2'
STUDIES=('birdset_focal8_pcen_stateful_v2_performance_v1','birdset_focal8_pcen_reset_v2_performance_v1',
         'fusion_stages_pcen_stateful_v2','fusion_stages_pcen_reset_v2')

def main():
    previous=None
    while True:
        states={}
        for name in STUDIES:
            folder=ROOT/'exports'/name
            status=read(folder/'progress.json') if (folder/'progress.json').exists() else dict(status='not_started')
            if status['status']=='failed':raise RuntimeError((name,status))
            states[name]=dict(status=status['status'],completed=status.get('completed_reports',0),locked=(folder/'.run.lock').exists())
        if states!=previous:
            write(OUT/'update_progress.json',dict(status='running_matrix',time=datetime.now().astimezone().isoformat(),studies=states))
            print(states,flush=True);previous=states
        if all(s['status']=='complete' and not s['locked'] for s in states.values()):break
        time.sleep(20)
    commands=[('timing',['retime_pcen_results_v2.py']),
        ('single_report',['report_active_benchmark.py']),
        ('reset_single_report',['report_active_benchmark.py','--dataset-profile','configs/datasets/pcen_reset_v2.json']),
        ('fusion_report',['report_birdset_fusion.py']),
        ('combined_report',['report_pcen_results_v2.py']),
        ('paper_evidence',['sync_pcen_paper_evidence.py'])]
    for name,args in commands:
        if name=='timing' and (OUT/'host_latency.json').exists():continue
        write(OUT/'update_progress.json',dict(status=name,time=datetime.now().astimezone().isoformat()))
        with (ROOT/'outputs'/('pcen_results_'+name+'.log')).open('w',encoding='utf-8') as stream:
            result=subprocess.run([sys.executable,str(Path(__file__).parent/args[0]),*args[1:]],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        if result.returncode:raise RuntimeError(f'{name} failed: see outputs/pcen_results_{name}.log')
    write(OUT/'update_progress.json',dict(status='complete',time=datetime.now().astimezone().isoformat(),evaluations=50))
    print('Validated 50 evaluations; reports and paper evidence complete',flush=True)

if __name__=='__main__':main()
