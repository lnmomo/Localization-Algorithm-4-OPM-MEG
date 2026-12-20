"""Independent QC for generated data: verify all labels and reconstruct raw SNR."""
import argparse,json,os
from pathlib import Path
import numpy as np
from simulate import assets,sha,AI,TA
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path);p.add_argument('--assets',type=Path,default=AI/'assets.npz')
    p.add_argument('--report',type=Path)
    p.add_argument('--batch',type=int,default=128);a=p.parse_args()
    if a.batch<1:p.error('positive batch required')
    L,xyz,share=assets(a.assets)
    with np.load(a.data,allow_pickle=False) as z:
        meta=json.loads(str(z['meta'].item()))
        if meta['schema']!='simnet-v2-single-patch-v1' or meta['assets_sha256']!=sha(a.assets):raise ValueError('Schema or BEM fingerprint mismatch')
        n=int(meta['n']); x=z['X']; mask=z['P']; w=z['W']; cen=z['centroid']; area=z['area_cm2'];lat=z['latency_s'];snr=z['snr_db']
        if [v.shape for v in (x,mask,w,cen,area,lat,snr)]!=[(n,64,100),(n,2398),(n,100),(n,3),(n,),(n,),(n,)]:raise ValueError('Shape mismatch')
        errs={k:0. for k in ('area_cm2','centroid_mm','latency_s','snr_db','wave_peak')}
        for i in range(0,n,a.batch):
            sl=slice(i,min(n,i+a.batch)); P=mask[sl].astype(np.float64);W=w[sl].astype(np.float64)
            if not all(np.isfinite(v).all() for v in (P,W,x[sl],cen[sl],area[sl],lat[sl],snr[sl])) or not np.isin(P,[0,1]).all() or np.any(P.sum(1)==0):raise ValueError('Invalid sample')
            mass=P*share; ar=mass.sum(1); c=mass@xyz/ar[:,None]
            clean=(P@L.T*meta['amp'])[:,:,None]*W[:,None,:]
            noise=x[sl].astype(np.float64)-clean
            actual_snr=20*np.log10(np.linalg.norm(clean,axis=(1,2))/np.linalg.norm(noise,axis=(1,2)))
            diff=[np.abs(ar-area[sl]),np.linalg.norm(c-cen[sl],axis=1),np.abs(TA[np.abs(W).argmax(1)]-lat[sl]),np.abs(actual_snr-snr[sl]),np.abs(np.abs(W).max(1)-1)]
            for k,v in zip(errs,diff):
                if not np.isfinite(v).all():raise ValueError(f'Nonfinite {k}')
                errs[k]=max(errs[k],float(v.max()))
            if np.any(ar<meta['area_range'][0]-1e-5) or np.any(ar>meta['area_range'][1]+1e-5):raise ValueError('Area outside range')
            if np.any(snr[sl]<meta['snr_range'][0]-1e-5) or np.any(snr[sl]>meta['snr_range'][1]+1e-5):raise ValueError('SNR outside range')
        tol=dict(area_cm2=1e-4,centroid_mm=1e-4,latency_s=1e-6,snr_db=1e-3,wave_peak=1e-6)
        if any(errs[k]>tol[k] for k in errs):raise ValueError(f'Label QC failed: {errs}')
        assert np.all(mask[np.arange(n),z['source_seed']]==1)
        wave=z['wave_type'];noise=z['noise_type']
        if not np.isin(wave,[0,1]).all() or not np.isin(noise,[0,1]).all():raise ValueError('Invalid type codes')
        if int(wave.sum())!=meta['counts']['nmm'] or int(noise.sum())!=meta['counts']['colored']:raise ValueError('Count mismatch')
        report=dict(status='pass',n=n,maximum_label_error=errs,tolerance=tol,sha256=sha(a.data),note='numerical consistency only, not physiological or clinical ground truth')
    if a.report:
        with a.report.open('x',encoding='utf-8') as f:json.dump(report,f,ensure_ascii=False,indent=2)
    print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
