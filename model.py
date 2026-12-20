"""Single-patch PI-ST-SimNet; signed waveform, explicit occupancy, nominal BEM."""
import torch
from torch import nn
import torch.nn.functional as F
from legacy_model import SimNet, log_sinkhorn

def baseline(x):
    return x-x[..., :max(1,x.shape[-1]//5)].mean(-1,keepdim=True)

class Block(nn.Module):
    def __init__(self,c,d,drop):
        super().__init__()
        self.seq=nn.Sequential(nn.Conv1d(c,c,5,padding=2*d,dilation=d),
          nn.GroupNorm(8,c),nn.GELU(),nn.Dropout(drop),
          nn.Conv1d(c,c,5,padding=2*d,dilation=d),nn.GroupNorm(8,c))
    def forward(self,x): return F.gelu(x+self.seq(x))

class STNet(nn.Module):
    def __init__(self, G, xyz, share, Q, variant='v2d', width=128, dropout=.1):
        super().__init__()
        self.factorized=variant in ('v2b','v2c','v2d')
        self.physics=variant in ('v2c','v2d')
        self.register_buffer('G',G) # normalized nominal field including AMP / X_SCALE
        self.register_buffer('Q',Q) # whitening matrix
        self.register_buffer('xyz',xyz)
        self.register_buffer('share',share)
        self.enc=nn.Sequential(nn.Conv1d(G.shape[0],width,1),nn.GELU(),nn.Conv1d(width,width,1))
        if self.physics:
            gw=Q@G
            gram=gw@gw.T
            reg=.1*gram.diag().mean().clamp(min=1e-10)
            inv=torch.linalg.solve(gram+reg*torch.eye(gram.shape[0]),gw).T
            norm=inv.square().sum(1,keepdim=True).sqrt().clamp(min=1e-8)
            self.register_buffer('inv',inv/norm) # standardized regularized inverse filter
            self.phys_enc=nn.Sequential(nn.Conv1d(G.shape[1],width//2,1),nn.GELU())
            self.fuse=nn.Conv1d(width+width//2,width,1)
        self.temporal=nn.Sequential(*(Block(width,d,dropout) for d in (1,2,4,8)))
        self.att=nn.Conv1d(width,1,1)
        self.dropout=nn.Dropout(dropout)
        if self.factorized:
            self.mask=nn.Linear(width*2,G.shape[1])
            nn.init.constant_(self.mask.bias,-4.0)
            self.wave=nn.Conv1d(width,1,1)
        else:
            self.dist=nn.Conv1d(width,G.shape[1],1)
            self.centroid=nn.Linear(width*2,3)
            self.area=nn.Linear(width*2,1)
            self.latency=nn.Linear(width*2,1)

    def forward(self,x):
        h=self.enc(x)
        if self.physics:
            h=self.fuse(torch.cat((h,self.phys_enc(self.inv@(self.Q@x))),dim=1))
        h=self.dropout(self.temporal(h))
        pooled=torch.cat((h.mean(-1),(h*self.att(h).softmax(-1)).sum(-1)),1)
        if not self.factorized:
            return dict(dist=self.dist(h),centroid=self.centroid(pooled),area=self.area(pooled),latency=self.latency(pooled))
        logits=self.mask(pooled)
        p=logits.sigmoid()
        w=self.wave(h).squeeze(1).tanh()
        mass=p*self.share
        area=mass.sum(-1).clamp_min(1e-6)
        cen=mass@self.xyz/area[:,None]
        t=torch.arange(w.shape[-1],device=w.device,dtype=w.dtype)/200-.2
        # soft peak for training only; hard peak for evaluation
        wt=(w.abs()*15).softmax(-1)
        lat=(wt*t).sum(-1)
        return dict(dist=p[:,:,None]*w[:,None,:],logits=logits,p=p,w=w,
            centroid=cen/50,area=area.log()[:,None],latency=(lat*10)[:,None])

def build(variant,G,xyz,share,Q,width=128,dropout=.1):
    if variant=='v1':
        return SimNet(n_ch=G.shape[0],n_src=G.shape[1],n_feat=96,n_conv=2,dropout=0)
    return STNet(G,xyz,share,Q,variant,width,dropout)

def loss(out, y, G, Q, agg, C, share, variant):
    p,w=y['p'],y['w']; s=p[:,:,None]*w[:,None,:]
    d=out['dist']
    ce=F.mse_loss(out['centroid'],y['centroid']/50)
    ae=F.smooth_l1_loss(out['area'].reshape(-1),y['area'].clamp_min(1e-6).log())
    le=F.smooth_l1_loss(out['latency'].reshape(-1),y['latency']*10)
    a=d.abs().sum(-1)*share
    b=p*share
    a=a@agg.T; b=b@agg.T
    a=(a+1e-9)/(a.sum(-1,keepdim=True)+a.shape[-1]*1e-9)
    b=(b+1e-9)/(b.sum(-1,keepdim=True)+b.shape[-1]*1e-9)
    emd=log_sinkhorn(a,b,C,eps=.05,n_iter=20).mean()
    if 'p' not in out:
        # original-style objective (common area-weighted EMD, same V1/V2-A)
        return F.mse_loss(d,s)+.1*emd+ce+F.mse_loss(out['area'].reshape(-1),y['area'].log())+.5*F.mse_loss(out['latency'].reshape(-1),y['latency']*10)
    # balance region/background per sample; prevent zero-map solution
    err=(d-s).square().mean(-1)
    src=(.5*(err*p).sum(-1)/p.sum(-1).clamp_min(1)+
        .5*(err*(1-p)).sum(-1)/(1-p).sum(-1).clamp_min(1)).mean()
    pred=out['p']
    bce=F.binary_cross_entropy_with_logits(out['logits'],p,reduction='none')
    bce=(.5*(bce*p).sum(-1)/p.sum(-1).clamp_min(1)+
        .5*(bce*(1-p)).sum(-1)/(1-p).sum(-1).clamp_min(1)).mean()
    dice=1-((2*(pred*p*share).sum(-1)+1e-6)/((pred+p).mul(share).sum(-1)+1e-6)).mean()
    wave=F.mse_loss(out['w'],w)
    total=src+bce+dice+.1*emd+.5*wave+.5*ce+.1*ae+.1*le
    if variant=='v2d':
        # target CLEAN nominal forward field, not noisy or perturbed measurement.
        ref=Q@baseline(G@s); residual=Q@baseline(G@(d-s))
        phys=(residual.square().mean((1,2))/ref.square().mean((1,2)).clamp_min(1e-6)).mean()
        total=total+.1*phys
    return total
