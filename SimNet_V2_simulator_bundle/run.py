"""Train/evaluate with explicit disjoint train/validation/calibration/test indices."""
import argparse, json, hashlib, math
from pathlib import Path
import numpy as np
import torch
from model import build,loss,baseline
ROOT=Path(__file__).resolve().parent

def save_json(p,obj): p.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
def fingerprint(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for c in iter(lambda:f.read(1048576),b''): h.update(c)
    return h.hexdigest()
def load(p):
    with np.load(p,allow_pickle=False) as z:
        a={k:z[k].astype(np.float32) for k in ('X','P','W','centroid','area_cm2','latency_s','snr_db')}
    n=len(a['X'])
    expected={'X':(n,64,100),'P':(n,2398),'W':(n,100),'centroid':(n,3),'area_cm2':(n,),'latency_s':(n,),'snr_db':(n,)}
    for k,shape in expected.items():
        if a[k].shape!=shape or not np.isfinite(a[k]).all(): raise ValueError(f'Bad array {k}: {a[k].shape}')
    if not np.isin(a['P'],[0,1]).all() or not (a['P'].sum(1)>0).all(): raise ValueError('Requires nonempty binary single-source masks')
    if not (a['area_cm2']>0).all(): raise ValueError('Nonpositive area')
    return a

def split(n,seed):
    if n<40: raise ValueError('Need at least 40 samples')
    idx=np.random.default_rng(seed).permutation(n)
    a,b,c=int(.7*n),int(.8*n),int(.9*n)
    return dict(train=idx[:a],val=idx[a:b],cal=idx[b:c],test=idx[c:])

def get_assets(amp,device):
    with np.load(ROOT/'ai/assets.npz') as z:
        G=z['L']*amp/2e-13; xyz=z['xyz_mm']; share=z['share_cm2']; labels=z['parcel_label']
    names=json.loads((ROOT/'ai/parcels.json').read_text(encoding='utf-8'))['labels']
    agg=np.stack([labels==i for i in names]).astype('float32')
    assert (agg.sum(0)==1).all()
    C=np.load(ROOT/'ai/parcel_dist_mm.npy')/60
    return tuple(torch.tensor(v,dtype=torch.float32,device=device) for v in (G,xyz,share,agg,C))

def whitening(z,tr,device,noise_cov=None):
    # train-only baseline covariance, shrinkage; surrogate not independent measured Cn
    b=z['X'][tr,:,:20].astype('float64')/2e-13
    b-=b.mean(-1,keepdims=True)
    b=b.transpose(1,0,2).reshape(64,-1)
    cov=b@b.T/max(1,b.shape[1]-1)
    if noise_cov is not None:
        cov=np.load(noise_cov,allow_pickle=False).astype('float64')/(2e-13)**2
        if cov.shape!=(64,64) or not np.isfinite(cov).all() or not np.allclose(cov,cov.T,rtol=1e-5,atol=1e-8):
            raise ValueError('noise covariance must be symmetric finite (64,64), Tesla squared')
        if np.linalg.eigvalsh(cov).min() < -1e-6*max(1,np.trace(cov)/64) or np.trace(cov)<=0:
            raise ValueError('invalid covariance')
    cov=.9*cov+.1*np.trace(cov)/64*np.eye(64)
    v,u=np.linalg.eigh(cov)
    Q=(u*(1/np.sqrt(np.maximum(v,1e-8))))@u.T
    return torch.tensor(Q,dtype=torch.float32,device=device)

def batch(z,i,device):
    t=lambda x:torch.as_tensor(x,device=device)
    x=baseline(t(z['X'][i])/2e-13)
    return x,dict(p=t(z['P'][i]),w=t(z['W'][i]),centroid=t(z['centroid'][i]),area=t(z['area_cm2'][i]),latency=t(z['latency_s'][i]))

@torch.no_grad()
def predict(model,z,idx,device,bs):
    model.eval(); probs=[]; waves=[]
    for j in range(0,len(idx),bs):
        x,_=batch(z,idx[j:j+bs],device); o=model(x)
        m=o['dist'].abs().sum(-1)
        score=o.get('p',m/m.amax(1,keepdim=True).clamp_min(1e-10))
        # amplitude-weighted temporal activity for original model; signed wave for V2
        w=o.get('w',o['dist'].abs().sum(1))
        probs.append(score.cpu().numpy()); waves.append(w.cpu().numpy())
    return np.concatenate(probs),np.concatenate(waves)

def readout(score,w,xyz,share,thr):
    pred=score>=thr
    empty=~pred.any(1)
    pred[np.flatnonzero(empty),score[empty].argmax(1)]=True
    mass=pred*share
    cen=mass@xyz/mass.sum(1,keepdims=True)
    return pred,cen,mass.sum(1),w.__abs__().argmax(1)/200-.2,empty

def metrics(score,w,z,idx,xyz,share,thr):
    mask,cen,area,lat,empty=readout(score,w,xyz,share,thr)
    truth=z['P'][idx].astype(bool); weights=share
    overlap=((mask&truth)*weights).sum(1)
    dice=2*overlap/((mask*weights).sum(1)+(truth*weights).sum(1))
    errs=np.linalg.norm(cen-z['centroid'][idx],axis=1)
    peak=xyz[score.argmax(1)]
    peakerr=np.array([np.linalg.norm(xyz[t]-p,axis=1).min() for p,t in zip(peak,truth)])
    # mean per-sample average precision, ranking all points (ties handled by grouped thresholds)
    aps=[]
    for s,t in zip(score,truth):
        order=np.argsort(-s,kind='stable'); y=t[order]
        end=np.r_[np.flatnonzero(s[order][:-1]!=s[order][1:]),len(s)-1]
        tp=np.cumsum(y)[end]; aps.append(np.sum(np.diff(np.r_[0,tp])/y.sum()*tp/(end+1)))
    return dict(n=len(idx),centroid_mm_median=float(np.median(errs)),centroid_mm_p90=float(np.quantile(errs,.9)),
        peak_to_patch_mm_median=float(np.median(peakerr)),dice_area_mean=float(dice.mean()),
        average_precision_mean=float(np.mean(aps)),area_cm2_mae=float(np.abs(area-z['area_cm2'][idx]).mean()),
        latency_ms_mae=float(1000*np.abs(lat-z['latency_s'][idx]).mean()),fallback_count=int(empty.sum())),errs

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=ROOT/'ai/sim_v5_dev.npz')
    p.add_argument('--external',type=Path)
    p.add_argument('--variant',choices=['v1','v2a','v2b','v2c','v2d'],default='v2d')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--amp',type=float,default=None,help='default: read generated NPZ metadata; legacy data use 1.0957e-7')
    p.add_argument('--noise-cov',type=Path,help='optional 64x64 NPY measured covariance in Tesla squared, matched channel order')
    p.add_argument('--epochs',type=int,default=60); p.add_argument('--patience',type=int,default=12)
    p.add_argument('--batch',type=int,default=16); p.add_argument('--threads',type=int,default=4)
    p.add_argument('--width',type=int,default=128); p.add_argument('--lr',type=float,default=.001)
    p.add_argument('--seed',type=int,default=42); p.add_argument('--split-seed',type=int,default=20261220)
    p.add_argument('--device',default='cpu')
    a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=False)
    # Don't load legacy pickled metadata; generated data stores safe scalar JSON.
    with np.load(a.data,allow_pickle=False) as f:
        try: meta=json.loads(str(f['meta'].item()))
        except (KeyError,ValueError,TypeError): meta={}
    if not isinstance(meta,dict): meta={}
    if meta.get('schema')=='simnet-v2-single-patch-v1':
        if meta.get('assets_sha256')!=fingerprint(ROOT/'ai/assets.npz'):
            raise ValueError('Generated data BEM assets do not match training assets')
        if a.amp is None: a.amp=float(meta['amp'])
        elif not np.isclose(a.amp,float(meta['amp']),rtol=1e-6,atol=0):
            raise ValueError('Specified AMP differs from generator metadata')
    if a.amp is None:a.amp=1.0957e-7
    if a.amp<=0 or a.epochs<1 or a.width%8: raise ValueError('Invalid configuration')
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed); rng=np.random.default_rng(a.seed)
    device=torch.device(a.device); z=load(a.data); idx=split(len(z['X']),a.split_seed)
    np.savez(a.out/'split_indices.npz',**idx)
    sha=fingerprint(a.data)
    G,xyz,share,agg,C=get_assets(a.amp,device); Q=whitening(z,idx['train'],device,a.noise_cov)
    xx=xyz.cpu().numpy(); ss=share.cpu().numpy()
    m=build(a.variant,G,xyz,share,Q,a.width).to(device)
    opt=torch.optim.AdamW(m.parameters(),lr=a.lr,weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=a.epochs)
    best=float('inf'); stale=0; history=[]
    for ep in range(1,a.epochs+1):
        m.train(); tr=[]; order=rng.permutation(idx['train'])
        for j in range(0,len(order),a.batch):
            x,y=batch(z,order[j:j+a.batch],device)
            opt.zero_grad(); l=loss(m(x),y,G,Q,agg,C,share,a.variant)
            if not torch.isfinite(l): raise RuntimeError('Nonfinite loss')
            l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),5); opt.step(); tr.append(l.item())
        sched.step(); m.eval(); vl=[]
        with torch.no_grad():
            for j in range(0,len(idx['val']),a.batch):
                x,y=batch(z,idx['val'][j:j+a.batch],device); vl.append(loss(m(x),y,G,Q,agg,C,share,a.variant).item())
        v=float(np.mean(vl)); history.append(dict(epoch=ep,train_loss=float(np.mean(tr)),val_loss=v))
        print(a.variant,ep,history[-1],flush=True)
        if v<best:
            best=v; stale=0
            torch.save(dict(state=m.state_dict(),G=G.cpu(),xyz=xyz.cpu(),share=share.cpu(),Q=Q.cpu(),variant=a.variant,width=a.width,amp=a.amp,epoch=ep,data_sha256=sha),a.out/'best.pt')
        else:
            stale+=1
            if stale>=a.patience: break
    ck=torch.load(a.out/'best.pt',map_location=device,weights_only=True)
    m.load_state_dict(ck['state'])
    sv,wv=predict(m,z,idx['val'],device,a.batch)
    # threshold selected only on validation set, max area-weighted mean Dice
    candidates=np.unique(np.r_[.01,.02,.03,.05,.075,np.linspace(.1,.9,17)])
    threshold=float(max(candidates,key=lambda t:metrics(sv,wv,z,idx['val'],xx,ss,t)[0]['dice_area_mean']))
    sc,wc=predict(m,z,idx['cal'],device,a.batch)
    _,ec=metrics(sc,wc,z,idx['cal'],xx,ss,threshold)
    k=math.ceil((len(ec)+1)*.9); q=float(np.sort(ec)[k-1]) if k<=len(ec) else None
    st,wt=predict(m,z,idx['test'],device,a.batch)
    mt,et=metrics(st,wt,z,idx['test'],xx,ss,threshold)
    result=dict(variant=a.variant,params=sum(p.numel() for p in m.parameters()),best_epoch=ck['epoch'],
        split_counts={k:len(v) for k,v in idx.items()},data_sha256=sha,threshold=threshold,noise_covariance='measured_npy' if a.noise_cov else 'train_baseline_surrogate',
        calibration_radius_mm_90=q,test=mt,test_coverage_90=None if q is None else float((et<=q).mean()))
    if a.external:
        if fingerprint(a.external)==sha: raise ValueError('external identical to train file')
        external=load(a.external); ix=np.arange(len(external['X']))
        se,we=predict(m,external,ix,device,a.batch); me,ee=metrics(se,we,external,ix,xx,ss,threshold)
        result['domain_shift']=me; result['domain_shift_coverage_descriptive']=None if q is None else float((ee<=q).mean())
    ck['threshold']=threshold; ck['calibration_radius_mm_90']=q
    torch.save(ck,a.out/'best.pt')
    save_json(a.out/'history.json',history); save_json(a.out/'results.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
