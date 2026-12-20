"""Run identical fixed split across the five ablations and multiple random seeds."""
import argparse, subprocess,sys,json
from pathlib import Path
from run import save_json
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44])
    p.add_argument('--epochs',type=int,default=60)
    p.add_argument('--external',type=Path)
    p.add_argument('--device',default='cpu')
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--amp',type=float)
    p.add_argument('--noise-cov',type=Path)
    a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=False)
    results=[]
    for seed in a.seeds:
        for v in ['v1','v2a','v2b','v2c','v2d']:
            out=a.out/f'{v}_seed{seed}'
            cmd=[sys.executable,str(Path(__file__).with_name('run.py')),'--data',str(a.data),'--out',str(out),'--variant',v,'--epochs',str(a.epochs),'--seed',str(seed),'--device',a.device,'--threads',str(a.threads)]
            if a.amp is not None: cmd+=['--amp',str(a.amp)]
            if a.external: cmd+=['--external',str(a.external)]
            if a.noise_cov: cmd+=['--noise-cov',str(a.noise_cov)]
            subprocess.run(cmd,check=True); results.append(dict(seed=seed,**json.loads((out/'results.json').read_text(encoding='utf-8'))))
            save_json(a.out/'all_results.json',results)
if __name__=='__main__': main()
