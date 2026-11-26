"""Sequential CPU runner. Do not silently overwrite incomplete or failed runs."""
import argparse,subprocess,sys,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True);p.add_argument('--private',required=True);a=p.parse_args()
script=Path(__file__).with_name('forecast_v2.py');common=['--data',a.data,'--out',a.out,'--private',a.private]
for part in ['temporal']+list(map(str,range(1,11))):
    f=Path(a.out)/f'partition_{part}.json'
    if f.exists():
        r=json.loads(f.read_text())
        if r.get('complete'):continue
        raise RuntimeError(f'Preserved failed/partial result {f}; inspect before any rerun')
    subprocess.run([sys.executable,str(script),*common,'--partition',part],check=True)
subprocess.run([sys.executable,str(script),*common,'--aggregate'],check=True)
