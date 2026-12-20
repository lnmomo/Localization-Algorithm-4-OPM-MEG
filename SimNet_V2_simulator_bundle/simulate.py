"""Generate single-patch 64-channel OPM-MEG pairs using cached individual BEM assets."""
import os
# Prevent excessive BLAS threads for small batched matrices; explicit shell settings win.
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('OMP_NUM_THREADS','2')
import argparse, hashlib, json, tempfile, time
from pathlib import Path
import numpy as np
import nmm
ROOT=Path(__file__).resolve().parent
AI=ROOT/'ai'
SF=200.; T=100; TA=np.arange(T)/SF-.2
AMP_DEFAULT=1.0957e-7

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for x in iter(lambda:f.read(1<<20),b''):h.update(x)
    return h.hexdigest()

def assets(path):
    with np.load(path,allow_pickle=False) as z:
        L=z['L'].astype(np.float64); xyz=z['xyz_mm'].astype(np.float64); share=z['share_cm2'].astype(np.float64)
    if L.shape!=(64,2398) or xyz.shape!=(2398,3) or share.shape!=(2398,) or not all(np.isfinite(a).all() for a in (L,xyz,share)) or np.any(share<=0):
        raise ValueError('Expected valid matched BEM L (64,2398), xyz (2398,3), positive share (2398,)')
    return L,xyz,share

def noise_factor(cov_path, dev_path, shrink):
    if cov_path:
        c=np.load(cov_path,allow_pickle=False).astype(np.float64)
        source='provided_covariance_T2'; fingerprint=sha(cov_path)
        if c.shape!=(64,64) or not np.isfinite(c).all(): raise ValueError('Expected finite 64x64 covariance in T²')
        sc=max(np.max(np.abs(c)),1e-300)
        if np.max(np.abs(c-c.T))/sc>1e-5: raise ValueError('Covariance is not symmetric')
        c=(c+c.T)/2; tr=np.trace(c)/64
        if tr<=0: raise ValueError('Nonpositive covariance trace')
        c/=tr
        if np.linalg.eigvalsh(c).min() < -1e-6: raise ValueError('Covariance not positive semidefinite')
    else:
        with np.load(dev_path,allow_pickle=False) as z: x=z['X'][:,:,:20].astype(np.float64)
        if x.ndim!=3 or x.shape[1:]!=(64,20) or not np.isfinite(x).all(): raise ValueError('Bad development baseline')
        x-=x.mean(-1,keepdims=True)
        # Equal contribution per event; only spatial correlation/relative scales retained.
        rms=np.sqrt(np.mean(x*x,axis=(1,2),keepdims=True))
        valid=rms[:,0,0]>0
        if not valid.any(): raise ValueError('Degenerate development baseline')
        x=x[valid]/rms[valid]
        x=x.transpose(1,0,2).reshape(64,-1)
        c=x@x.T/x.shape[1]; source='synthetic_dev_baseline_surrogate'; fingerprint=sha(dev_path)
    c=(1-shrink)*c+shrink*np.trace(c)/64*np.eye(64)
    c/=np.trace(c)/64
    v,u=np.linalg.eigh(c)
    return (u*np.sqrt(np.maximum(v,1e-10)))@u.T,source,fingerprint,c

def spectrum(path):
    with np.load(path,allow_pickle=False) as z: f=z['freqs']; p=z['psd']
    keep=np.isfinite(f)&np.isfinite(p)&(f>0)&(p>0)
    f=f[keep];p=p[keep]
    if len(f)<2 or not np.all(np.diff(f)>0): raise ValueError('Invalid PSD frequency grid')
    fnew=np.fft.rfftfreq(T,1/SF)
    h=np.exp(.5*np.interp(np.log(np.maximum(fnew,f[0])),np.log(f),np.log(p)))
    h/=np.linalg.norm(h); h[0]=0
    return h

def gaussian(rng):
    t0=rng.uniform(-.05,.10); sigma=rng.uniform(.008,.030)
    freq=rng.uniform(4,20); phase=rng.uniform(0,2*np.pi)
    w=np.exp(-.5*((TA-t0)/sigma)**2)*(.6+.8*np.sin(2*np.pi*freq*(TA-t0)+phase))
    w-=w[0]
    return w/np.abs(w).max()

def patch(rng,xyz,share,lo,hi,eligible):
    target=float(rng.uniform(lo,hi))
    # Euclidean local growth, consistent with cached volume samples; not cortical mesh adjacency.
    for _ in range(30):
        seed=int(rng.choice(eligible))
        order=np.argsort(np.sum((xyz-xyz[seed])**2,axis=1),kind='stable')
        cum=np.cumsum(share[order])
        n=int(np.searchsorted(cum,target,side='left'))+1
        n=min(n,len(order))
        if cum[n-1]>hi: n-=1
        if n>0 and lo<=cum[n-1]<=hi:
            pts=order[:n];return seed,pts,target
    raise ValueError('Requested area range cannot be met locally; widen --area')

def new_arrays(folder,n):
    shapes={'X':(n,64,T),'P':(n,2398),'W':(n,T),'centroid':(n,3),'area_cm2':(n,),
            'latency_s':(n,),'snr_db':(n,),'target_area_cm2':(n,),'source_seed':(n,),
            'wave_type':(n,),'noise_type':(n,)}
    dtypes={'source_seed':'int32','wave_type':'uint8','noise_type':'uint8'}
    return {k:np.lib.format.open_memmap(folder/(k+'.npy'),mode='w+',dtype=dtypes.get(k,'float32'),shape=s) for k,s in shapes.items()}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--n',type=int,default=1000)
    p.add_argument('--out',type=Path,default=AI/'sim_v2_generated.npz')
    p.add_argument('--seed',type=int,default=20261220)
    p.add_argument('--assets',type=Path,default=AI/'assets.npz')
    p.add_argument('--dev',type=Path,default=AI/'sim_v5_dev.npz')
    p.add_argument('--psd',type=Path,default=AI/'bg_psd.npz')
    p.add_argument('--noise-cov',type=Path,help='optional matching 64x64 covariance NPY in T²')
    p.add_argument('--amp',type=float,default=AMP_DEFAULT)
    p.add_argument('--area',type=float,nargs=2,default=[1,25])
    p.add_argument('--snr',type=float,nargs=2,default=[-20,10])
    p.add_argument('--wave',choices=['gauss','nmm','mixed'],default='mixed')
    p.add_argument('--nmm-fraction',type=float,default=.3)
    p.add_argument('--noise',choices=['white','colored','mixed'],default='mixed')
    p.add_argument('--colored-fraction',type=float,default=.6)
    p.add_argument('--shrink',type=float,default=.1)
    p.add_argument('--chunk',type=int,default=128)
    p.add_argument('--strict-nmm',action='store_true',help='fail rather than fall back to Gaussian when NMM sampling fails')
    a=p.parse_args()
    if a.n<1 or a.chunk<1 or a.seed<0 or not np.isfinite(a.amp) or a.amp<=0 or not (0<a.area[0]<a.area[1]) or not (a.snr[0]<a.snr[1]) or not np.isfinite(a.area+a.snr).all() or not all(0<=v<=1 for v in [a.nmm_fraction,a.colored_fraction,a.shrink]): p.error('invalid numeric configuration')
    if a.out.suffix.lower()!='.npz':p.error('--out must end .npz')
    a.out.parent.mkdir(parents=True,exist_ok=True)
    rp=a.out.with_suffix('.qc.json')
    if a.out.exists() or rp.exists():p.error('output or QC path already exists; select a new filename')
    L,xyz,share=assets(a.assets)
    eligible=np.flatnonzero(share<=a.area[1])
    if not len(eligible):p.error('no source points fit area range')
    factor,cov_source,cov_sha,cov=noise_factor(a.noise_cov,a.dev,a.shrink)
    h=spectrum(a.psd) if a.noise!='white' else None
    rng=np.random.default_rng(a.seed)
    counts={'gauss':0,'nmm':0,'nmm_fallback':0,'white':0,'colored':0}
    t0=time.monotonic(); maxerr=0.; zero=0; areaerr=0.; cenerr=0.
    with tempfile.TemporaryDirectory(prefix='.simnet_',dir=a.out.parent) as tmp:
        folder=Path(tmp); arr=new_arrays(folder,a.n)
        for start in range(0,a.n,a.chunk):
            end=min(a.n,start+a.chunk); m=end-start
            s=np.empty((m,64,T)); colored=np.zeros(m,dtype=bool)
            for j,i in enumerate(range(start,end)):
                seed,pts,target=patch(rng,xyz,share,*a.area,eligible)
                mode=a.wave=='nmm' or (a.wave=='mixed' and rng.random()<a.nmm_fraction)
                w=None
                if mode:
                    try: w,_=nmm.sample_waveform(rng)
                    except (OverflowError,FloatingPointError):w=None
                    if w is None or not np.isfinite(w).all():
                        if a.strict_nmm:raise RuntimeError(f'NMM failed at sample {i}')
                        counts['nmm_fallback']+=1;w=None
                if w is None:w=gaussian(rng); kind=0;counts['gauss']+=1
                else:kind=1;counts['nmm']+=1
                # Quantize before constructing forward field, to match exactly the stored label.
                w=np.asarray(w,dtype=np.float32)
                arr['P'][i]=0;arr['P'][i,pts]=1
                arr['W'][i]=w;arr['source_seed'][i]=seed;arr['target_area_cm2'][i]=target;arr['wave_type'][i]=kind
                area=share[pts].sum();arr['area_cm2'][i]=area
                arr['centroid'][i]=(share[pts]@xyz[pts])/area
                arr['latency_s'][i]=TA[np.abs(w).argmax()]
                s[j]=(a.amp*L[:,pts].sum(1))[:,None]*w[None,:]
                colored[j]=a.noise=='colored' or (a.noise=='mixed' and rng.random()<a.colored_fraction)
            e=rng.standard_normal((m,64,T))
            if colored.any():
                e[colored]=np.fft.irfft(np.fft.rfft(e[colored],axis=-1)*h, n=T, axis=-1)
            e=factor@e
            snr=rng.uniform(*a.snr,size=m)
            sn=np.linalg.norm(s,axis=(1,2)); en=np.linalg.norm(e,axis=(1,2))
            if np.any(sn<=0) or np.any(en<=0):raise RuntimeError('Degenerate forward or noise signal')
            e*= (sn/en/10**(snr/20))[:,None,None]
            x=(s+e).astype(np.float32)
            arr['X'][start:end]=x;arr['snr_db'][start:end]=snr;arr['noise_type'][start:end]=colored
            observed=20*np.log10(sn/np.linalg.norm(x.astype(np.float64)-s,axis=(1,2)))
            maxerr=max(maxerr,float(np.max(np.abs(observed-snr))))
            counts['colored']+=int(colored.sum());counts['white']+=int((~colored).sum())
            if not np.isfinite(x).all() or maxerr>1e-3:raise RuntimeError('Numerical QC failed')
            if start==0 or end==a.n or end//1000>start//1000:print(f'{end}/{a.n} | {time.monotonic()-t0:.1f}s',flush=True)
        meta=dict(schema='simnet-v2-single-patch-v1',seed=a.seed,n=a.n,amp=a.amp,sfreq=SF,t_start=-.2,t_end=.3,noise_covariance=cov_source,covariance_sha256=cov_sha,assets_sha256=sha(a.assets),psd_sha256=sha(a.psd) if h is not None else None,wave=a.wave,noise=a.noise,nmm_fraction=a.nmm_fraction,colored_fraction=a.colored_fraction,shrink=a.shrink,area_range=a.area,snr_range=a.snr,counts=counts,wave_codes={'0':'gauss','1':'nmm'},noise_codes={'0':'white_temporal','1':'empirical_colored'},patch_geometry='euclidean proximity on cached volumetric grid',note='Nominal BEM single patch; no actual clinical validation or independent multi-source labels.')
        stats=lambda x:dict(min=float(x.min()),max=float(x.max()),median=float(np.median(x)))
        report=dict(status='pass',n=a.n,shape=list(arr['X'].shape),mask_shape=list(arr['P'].shape),wave_shape=list(arr['W'].shape),
                    max_raw_snr_error_db=maxerr,area_cm2=stats(arr['area_cm2']),snr_db=stats(arr['snr_db']),
                    latency_s=stats(arr['latency_s']),unique_seed_points=int(np.unique(arr['source_seed']).size),
                    covariance_condition_number=float(np.linalg.cond(cov)),metadata=meta)
        # Save with a temporary name in the same directory, then publish atomically.
        temp=folder/'dataset.npz';np.savez_compressed(temp,**arr,meta=np.array(json.dumps(meta,ensure_ascii=False)))
        if a.out.exists() or rp.exists():raise FileExistsError('Output appeared during generation')
        os.replace(temp,a.out)
        report['file_size_bytes']=a.out.stat().st_size;report['dataset_sha256']=sha(a.out)
        rp.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps(report,ensure_ascii=False,indent=2))
        # Close memmaps before deleting the temporary directory (Windows compatible).
        for mm in arr.values(): mm.flush(); mm._mmap.close()
        arr.clear()
if __name__=='__main__':main()
