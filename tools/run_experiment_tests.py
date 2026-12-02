"""Run experiment test modules separately because TensorFlow thread settings are process-global."""
import json
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
logs=ROOT/'outputs/pcen_chain_test_modules';logs.mkdir(parents=True,exist_ok=True)
results=[]
for path in sorted((ROOT/'src/experiments').glob('test_*.py')):
    result=subprocess.run([sys.executable,'-m','unittest','discover','-s','src/experiments','-p',path.name],
        cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    (logs/(path.stem+'.log')).write_bytes(result.stdout)
    results.append(dict(module=path.name,returncode=result.returncode))
    print(path.name,result.returncode,flush=True)
(logs/'summary.json').write_text(json.dumps(dict(status='passed' if all(r['returncode']==0 for r in results) else 'failed',modules=results),indent=2),encoding='utf-8')
sys.exit(any(r['returncode'] for r in results))
