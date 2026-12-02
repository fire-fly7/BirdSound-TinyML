"""Look up a separately measured latency only when model and evaluation protocol match."""
from research_pipeline import ROOT,read

def timing_for(report):
    path=ROOT/'exports/pcen_results_update_v2/host_latency.json'
    if not path.exists():return None
    data=read(path)
    if data.get('status')!='complete':return None
    matches=[r for r in data['rows'] if r['model_sha256']==report['model_sha256']
        and r['protocol_sha256']==report['protocol_sha256']
        and r['precision']==report['summary']['precision']]
    if not matches:return None
    if len(matches)!=1:raise ValueError('Ambiguous model/protocol latency identity')
    return matches[0]
