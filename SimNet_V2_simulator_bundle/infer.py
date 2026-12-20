"""Research-only inference: input Tesla, (events,64,100), exact BEM channel order."""
import argparse
from pathlib import Path
import numpy as np
import torch
from run import readout,save_json
from model import build,baseline

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--input',type=Path,required=True,help='NPY, float magnetic field in Tesla')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--confirm-alignment',action='store_true',help='confirm subject, orientation, channel order, 200 Hz and [-.2,.3) s window')
    p.add_argument('--threads',type=int,default=4)
    a=p.parse_args()
    if not a.confirm_alignment: p.error('must confirm exact correspondence with training BEM, channel ordering and timing')
    torch.set_num_threads(a.threads)
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    m=build(ck['variant'],ck['G'],ck['xyz'],ck['share'],ck['Q'],ck['width'])
    m.load_state_dict(ck['state']); m.eval()
    x=np.load(a.input,allow_pickle=False)
    if x.ndim!=3 or x.shape[1:]!=(64,100) or not len(x) or not np.isfinite(x).all(): raise ValueError('expected finite (events,64,100) Tesla')
    a.out.mkdir(parents=True,exist_ok=False)
    scores=[]; waves=[]; dists=[]
    with torch.no_grad():
        for z in np.array_split(x,max(1,int(np.ceil(len(x)/16)))):
            o=m(baseline(torch.tensor(z,dtype=torch.float32)/2e-13))
            d=o['dist']; mag=d.abs().sum(-1)
            scores.append(o.get('p',mag/mag.amax(1,keepdim=True).clamp_min(1e-10)).numpy())
            waves.append(o.get('w',d.abs().sum(1)).numpy()); dists.append(d.numpy())
    scores=np.concatenate(scores); waves=np.concatenate(waves)
    mask,cen,area,lat,empty=readout(scores,waves,ck['xyz'].numpy(),ck['share'].numpy(),ck['threshold'])
    np.savez_compressed(a.out/'source_estimates.npz',score=scores,waveform=waves,source=np.concatenate(dists),mask=mask,centroid_mm=cen,area_cm2=area,latency_s=lat,xyz_mm=ck['xyz'].numpy())
    save_json(a.out/'summary.json',dict(variant=ck['variant'],centroid_mm=cen.tolist(),area_cm2=area.tolist(),latency_ms=(lat*1000).tolist(),fallback_to_peak=empty.tolist(),calibration_radius_mm_90_simulation_only=ck.get('calibration_radius_mm_90'),warning='Research only. Simulation-domain radius does not guarantee coverage on real OPM-MEG. Single common waveform assumption.'))
if __name__=='__main__': main()
