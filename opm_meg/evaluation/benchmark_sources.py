"""Run the fixed-orientation source benchmark defined in BENCHMARK.md."""
import argparse
import csv
import hashlib
import json
from datetime import datetime
from opm_meg.paths import ASSET_DIR, RUNS
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial import cKDTree

from opm_meg.localization.champagne_nl import two_stage
from opm_meg.models.step23_model import SimNet, X_SCALE

ROOT = Path(__file__).resolve().parent
ASSETS = ASSET_DIR / "assets.npz"
PAIRS = ("152633-232867", "152647-213150", "152701-180992")


def generate(xyz, share, lead, n, seed, noise_factor=None):
    rng = np.random.default_rng(seed)
    tree = cKDTree(xyz)
    time = np.arange(100) / 200 - .2
    for _ in range(n):
        aim = rng.uniform(1, 25)
        _, order = tree.query(xyz[rng.integers(len(xyz))], k=len(xyz))
        end = np.searchsorted(np.cumsum(share[order]), aim) + 1
        mask = np.zeros(len(xyz), dtype=bool)
        mask[order[:end]] = True
        t0, sig, freq, phase = (rng.uniform(*bounds) for bounds in
                                ((-.05, .10), (.008, .030), (4, 20), (0, 2*np.pi)))
        wave = np.exp(-.5*((time-t0)/sig)**2) * (.6+.8*np.sin(2*np.pi*freq*(time-t0)+phase))
        wave -= wave[0]
        wave /= np.abs(wave).max()
        clean = 1.0957e-7 * np.outer(lead[:, mask].sum(axis=1), wave)
        snr = rng.uniform(-20, 10)
        noise = rng.standard_normal(clean.shape)
        if noise_factor is not None:
            noise = noise_factor @ noise
        sigma = np.linalg.norm(clean) / (np.linalg.norm(noise) * 10**(snr/20))
        yield (clean + sigma*noise).astype(np.float32), mask, snr, sigma, wave


def baseline_noise(epochs_path):
    """Estimate a regularized sensor correlation for the simulation generator."""
    import mne

    epochs = mne.read_epochs(epochs_path, verbose="ERROR")
    if len(epochs.ch_names) != 64 or epochs.info["bads"]:
        raise ValueError("Noise template requires 64 channels without bad channels")
    epochs.crop(tmin=-.5, tmax=-.205)
    epochs.resample(200, verbose="ERROR")
    baseline = epochs.get_data()
    if baseline.shape[-1] < 50:
        raise ValueError("Noise template requires the early -500 to -205 ms interval")
    baseline -= baseline.mean(axis=-1, keepdims=True)
    samples = baseline.transpose(1, 0, 2).reshape(64, -1)
    correlation = np.corrcoef(samples)
    if not np.isfinite(correlation).all():
        raise ValueError("Cannot estimate channel correlations from this baseline")
    shrunk = .8 * correlation + .2 * np.eye(64)
    return shrunk, len(epochs), samples.shape[1]


def solve(a, y):
    return cho_solve(cho_factor(a), y)


def scores(x):
    return np.abs(x).sum(axis=1)


def min_norm(g, *, historical_eloreta=False):
    eye = np.eye(len(g))
    reg = np.sum(g*g) / (len(g)*9)
    k = solve(g@g.T + reg*eye, g).T
    weights = np.ones(g.shape[1])
    for _ in range(30 if historical_eloreta else 20):
        inverse_g = solve((g*weights)@g.T + reg*eye, g)
        updated = 1 / np.sqrt(np.maximum(np.sum(g*inverse_g, axis=0), 1e-15))
        if historical_eloreta:
            if np.max(np.abs(updated-weights)/weights) < 1e-5:
                weights = updated
                break
            weights = updated
            continue
        # Keep the mean modeled sensor variance fixed after updating source weights.
        updated *= np.sum(g*g) / (np.sum(g*g, axis=0) @ updated)
        change = np.linalg.norm(updated - weights) / np.linalg.norm(weights)
        weights = updated
        if change < 1e-6:
            break
    return {
        "MNE": k,
        "dSPM": k / np.linalg.norm(k, axis=1, keepdims=True),
        "sLORETA": k / np.sqrt(np.sum(k*g.T, axis=1, keepdims=True)),
        "eLORETA": weights[:, None]*solve((g*weights)@g.T + reg*eye, g).T,
    }


def sbl(g, y, ycov, noise_var):
    # Normalize lead columns for conditioning, then convert back to source units.
    norm = np.linalg.norm(g, axis=0)
    a = g / norm
    gamma = np.full(a.shape[1], np.trace(ycov) / a.shape[1])
    noise = noise_var*np.eye(len(a))
    for _ in range(30):
        z = solve((a*gamma)@a.T + noise, a)
        variance = gamma * (1-gamma*np.sum(a*z, axis=0))
        mean_square = gamma**2*np.sum(z*(ycov@z), axis=0)
        gamma = np.maximum(variance + mean_square, 1e-14)
    return scores((gamma/norm)[:,None]*(solve((a*gamma)@a.T + noise, a).T@y))


def flex_setup(g, xyz, smoothing=None):
    from opm_meg.localization.spatial_basis import build_laplacian, smoothing_operator, champagne_stage1
    k = smoothing if smoothing is not None else smoothing_operator(build_laplacian(xyz), .35)
    levels = (0,1,2,3,4,5,6,8)
    lead = g
    dictionary = []
    for level in range(max(levels)+1):
        if level in levels:
            dictionary.append(lead / np.linalg.norm(lead, axis=0))
        lead = (k.T@lead.T).T
    tree = cKDTree(xyz)
    neighbors = []
    for i, point in enumerate(xyz):
        near = tree.query_ball_point(point,12)
        neighbors.append(np.array(sorted(near,key=lambda j:np.linalg.norm(point-xyz[j]))[:7]))
    return k, levels, np.concatenate(dictionary,axis=1), neighbors,champagne_stage1


def load_models(weights_dir):
    models = {}
    checkpoints = {}
    settings = {}
    for seed, suffix in enumerate(PAIRS):
        for mode in ("off","on"):
            name = f"SimNet-{mode}-s{seed}"
            checkpoint = (weights_dir / f"{mode}-s{seed}" / "best.pt" if weights_dir
                          else RUNS/f"emd-20261208-{suffix}-{mode}"/"best.pt")
            cfg = torch.load(checkpoint,map_location="cpu",weights_only=True)
            a = cfg["args"]
            if a["seed"] != seed or bool(a["emd"]) != (mode=="on"):
                raise ValueError(f"Unexpected checkpoint configuration: {checkpoint}")
            model = SimNet(n_ch=64,n_src=cfg["n_src"],n_feat=a["n_feat"],
                           n_conv=a["n_conv"],n_parcel=cfg["n_parcel"],dropout=a["dropout"])
            model.load_state_dict(cfg["model"])
            models[name] = model.eval()
            checkpoints[name] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            settings[name] = a
    return models, checkpoints, settings


def measure(m, mask, xyz, share, point_only=False):
    if not np.isfinite(m).all() or m.max() <= 0:
        raise ValueError("Invalid source map")
    center = np.average(xyz[mask], axis=0, weights=share[mask])
    peak = xyz[m.argmax()]
    row = dict(peak_mm=np.linalg.norm(peak-center),
               peak_to_patch_mm=np.min(np.linalg.norm(xyz[mask]-peak,axis=1)))
    if not point_only:
        pred = m >= .5*m.max()
        area = share[pred].sum()
        truth = share[mask].sum()
        row.update(centroid_mm=np.linalg.norm(np.average(xyz,axis=0,weights=m)-center),
                   dice=2*share[pred&mask].sum()/(area+truth),
                   area_cm2=area, true_area_cm2=truth, area_error_cm2=abs(area-truth))
    return row


def figures(out, rows, maps, xyz, mask, selected, *, sample_labels=False):
    methods = list(maps)
    errors = {method: [r["peak_mm"] for r in rows if r["method"] == method]
              for method in methods}
    ordered = sorted(methods, key=lambda method: np.median(errors[method]))
    fig, ax = plt.subplots(figsize=(10, max(4, .37*len(methods) + 1.5)), layout="constrained")
    boxes = ax.boxplot([errors[method] for method in ordered], tick_labels=ordered,
                      orientation="horizontal", patch_artist=True,
                      medianprops={"color": "#203243"}, flierprops={"markersize": 2.5})
    for method, box in zip(ordered, boxes["boxes"]):
        color = "#278475" if method.startswith("SimNet-on") else "#dca668" if method.startswith("SimNet-off") else "#a9becd"
        box.set_facecolor(color)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.22)
    ax.set(xlabel="Peak to simulated patch center (mm)",
           title=f"Peak localization on {len(errors[ordered[0]])} common simulated samples")
    fig.savefig(out/"peak_error.png",dpi=145)
    plt.close(fig)
    n_cols = 4
    n_rows = (len(maps) + n_cols) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 3.25*n_rows),
                             layout="constrained", squeeze=False)
    xlim = xyz[:, 0].min() - 5, xyz[:, 0].max() + 5
    zlim = xyz[:, 2].min() - 5, xyz[:, 2].max() + 5
    selected_scores = ({row["method"]: row for row in rows if row["sample"] == selected}
                       if sample_labels else {})
    for ax,(name,m) in zip(axes.flat,[("Simulated truth",mask.astype(float)),*maps.items()]):
        ax.scatter(xyz[:,0],xyz[:,2],s=1,c="#ccd0d2",alpha=.6)
        keep = m >= .5*m.max()
        ax.scatter(xyz[keep,0],xyz[keep,2],s=5,c=m[keep]/m.max(),vmin=.5,vmax=1,cmap="viridis")
        ax.scatter(xyz[mask, 0], xyz[mask, 2], s=18, facecolors="none",
                   edgecolors="#c14832", linewidths=.7)
        score = selected_scores.get(name)
        title = name if score is None else (
            f"{name}\nPeak error {score['peak_mm']:.1f} mm · Dice {score['dice']:.2f}")
        ax.set(title=title, aspect="equal", xlabel="X (mm)", ylabel="Z (mm)",
               xlim=xlim, ylim=zlim)
    for ax in axes.flat[len(maps)+1:]:
        ax.set_axis_off()
    fig.suptitle(f"Sample {selected} · 50% of each map peak · outlined points mark ground truth")
    fig.savefig(out/"source_maps.png",dpi=145)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n",type=int,default=200)
    parser.add_argument("--weights-dir",type=Path,
                        help="Read six checkpoints named off-s0/best.pt through on-s2/best.pt")
    parser.add_argument("--make-train",type=Path,
                        help="Create a separate simulation NPZ with seed 20261212 and exit")
    parser.add_argument("--gain-stress",action="store_true",
                        help="Apply fixed ±10%% gains to the clean signal only")
    parser.add_argument("--noise-template-epochs", type=Path,
                        help="Color simulation noise with early-epoch sensor correlations")
    parser.add_argument("--whiten-classical", action="store_true",
                        help="Whiten classical inverse inputs using the noise generator's correlation")
    parser.add_argument("--historical-eloreta", action="store_true",
                        help="Reproduce historical eLORETA matrix results without normalization")
    args=parser.parse_args()
    if args.n < 1:
        parser.error("--n must be positive")
    if args.make_train and (args.gain_stress or args.noise_template_epochs):
        parser.error("Stress options apply to benchmark tests only")
    if args.whiten_classical and args.noise_template_epochs is None:
        parser.error("--whiten-classical requires --noise-template-epochs")
    started=perf_counter()
    torch.set_num_threads(4)
    with np.load(ASSETS) as a:
        xyz,share,lead=(a[k].astype(float) for k in ("xyz_mm","share_cm2","L"))
    if lead.shape != (64,2398):
        raise ValueError("Expected the project 64-channel fixed-orientation asset")
    if args.make_train:
        x, p, snr, _, w = map(np.asarray,zip(*generate(xyz,share,lead,args.n,20261212)))
        centers = (p * share) @ xyz / (p @ share)[:, None]
        with args.make_train.open("xb") as file:
            np.savez_compressed(file,X=x,P=p.astype(np.float32),W=w.astype(np.float32),
                               centroid=centers.astype(np.float32),area_cm2=(p@share).astype(np.float32),
                               latency_s=(np.abs(w).argmax(axis=1)/200-.2).astype(np.float32),
                               snr_db=snr.astype(np.float32))
        return
    # Common scalar converts SI sensor readings to well-conditioned numerical units.
    scale=1e-12
    g=lead / np.median(np.linalg.norm(lead,axis=0))
    models,digests,settings=load_models(args.weights_dir)
    noise_meta = None
    noise_factor = None
    if args.noise_template_epochs:
        correlation, n_epochs, n_samples = baseline_noise(args.noise_template_epochs)
        noise_factor = np.linalg.cholesky(correlation)
        noise_meta = dict(input=str(args.noise_template_epochs.resolve()),
                          sha256=hashlib.sha256(args.noise_template_epochs.read_bytes()).hexdigest(),
                          window_ms=[-500, -205], samples_per_channel=n_samples,
                          epochs=n_epochs, identity_shrinkage=.2,
                          correlation=correlation.tolist())
    whitener = None
    if args.whiten_classical:
        eigenvalues, vectors = np.linalg.eigh(correlation)
        whitener = (vectors / np.sqrt(eigenvalues)) @ vectors.T
        g = whitener @ g
    kernels=min_norm(g, historical_eloreta=args.historical_eloreta)
    k,levels,dictionary,neighbors,stage1=flex_setup(g,xyz)
    data,truth,snrs,sigmas,_=map(np.asarray,zip(*generate(
        xyz,share,lead,args.n,20261213,noise_factor=noise_factor)))
    gains = np.ones(64)
    if args.gain_stress:
        gains = np.random.default_rng(20261214).permutation(np.repeat([.9, 1.1], 32))
        # Rebuild the clean term only; keep the baseline noise and its covariance.
        clean = np.stack([1.0957e-7 * np.outer(lead[:, mask].sum(axis=1), wave)
                          for _, mask, _, _, wave in generate(xyz,share,lead,args.n,20261213)])
        data = (data + clean * (gains[None,:,None] - 1)).astype(np.float32)
    corrected=data-data[:,:,:20].mean(axis=2,keepdims=True)
    predictions={name:[] for name in models}
    with torch.inference_mode():
        for batch in torch.from_numpy(corrected/X_SCALE).split(16):
            for name,model in models.items():
                predictions[name].extend(model(batch)["dist"].abs().sum(-1).numpy())
    rows=[]
    out=RUNS/datetime.now().strftime("source-benchmark-%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    selected=0
    example={}
    all_maps={}
    modes={}
    for i,(signal,mask,snr,sigma) in enumerate(zip(corrected,truth,snrs,sigmas)):
        y=signal.astype(float)/scale
        if whitener is not None:
            y = whitener @ y
        var=(sigma/scale)**2
        c=y@y.T/y.shape[1]
        eye=np.eye(len(g))
        # Inverse-side scalar noise model is held fixed in structure across conditions.
        # One global factor accounts for centering on 20 of the 100 samples.
        noise=var*1.03
        maps={name:scores(w@y) for name,w in kernels.items()}
        w=solve(c+.05*np.trace(c)/len(c)*eye,g)
        maps["LCMV"]=scores((w/np.linalg.norm(w,axis=0)).T@y)
        maps["SBL"]=sbl(g,y,c,noise)
        power=np.sum((dictionary.T@y)**2,axis=1)
        # Level zero is the single fixed-direction dipole dictionary.
        pos0=int(np.argmax(power[:g.shape[1]]))
        maps["ECD-grid"]=np.eye(1,g.shape[1],pos0).ravel()
        level,pos=divmod(int(np.argmax(power)),g.shape[1])
        v=maps["ECD-grid"].copy() if pos==pos0 else np.eye(1,g.shape[1],pos).ravel()
        for _ in range(levels[level]):
            v=k@v
        maps["FLEX-AP approx"]=v
        q,_=stage1(y,g,eye*noise,n_iter=30)
        alive=np.flatnonzero(q > .01*q.max())
        if not len(alive):
            raise ValueError(f"TS-Champagne approximate stage 1 empty on sample {i}")
        subset=np.unique(np.concatenate([neighbors[j] for j in alive]))
        f=g[:,subset]
        lam=.001*np.sum(f*f)/len(subset)
        ts=np.zeros(g.shape[1])
        ts[subset]=scores(f.T@solve(f@f.T+lam*eye,y))
        maps["TS-Champagne approx"]=ts
        maps["Champagne-NL"], maps["TS-Champagne-NL adaptation"] = two_stage(g, y, neighbors)
        maps.update({name:p[i] for name,p in predictions.items()})
        for name,m in maps.items():
            rows.append(dict(sample=i,method=name,snr_db=snr,
                             **measure(m,mask,xyz,share,name=="ECD-grid")))
            all_maps.setdefault(name,[]).append(m.astype(np.float32))
        if i==selected:
            example=maps
        if (i+1)%25==0:
            print(f"{i+1}/{args.n}",flush=True)
    np.savez_compressed(out/"test_data.npz",X=data,P=truth,snr_db=snrs,noise_sigma=sigmas,
                        grid_mm=xyz,share_cm2=share)
    np.savez_compressed(out/"predictions.npz",**all_maps)
    fields=list(dict.fromkeys(key for row in rows for key in row))
    with (out/"per_sample.csv").open("w",newline="",encoding="utf-8") as file:
        writer=csv.DictWriter(file,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summary={}
    for name in example:
        group=[r for r in rows if r["method"]==name]
        summary[name]={"n":len(group),**{key:float(np.median([r[key] for r in group]))
                       for key in fields[3:] if key in group[0]}}
    figures(out,rows,example,xyz,truth[selected],selected)
    metadata=dict(seed=20261213, seconds=perf_counter()-started,
                  gain_stress=args.gain_stress, signal_channel_gains=gains.tolist(),
                  noise_template=noise_meta,
                  whiten_classical=args.whiten_classical,
                  historical_eloreta=args.historical_eloreta,
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  champagne_nl_sha256=hashlib.sha256((ROOT.parent/"localization"/"champagne_nl.py").read_bytes()).hexdigest(),
                  assets_sha256=hashlib.sha256(ASSETS.read_bytes()).hexdigest(),
                  checkpoints_sha256=digests, checkpoint_args=settings, medians=summary)
    metadata["paired_emd_on_minus_off_median"] = {
        str(seed): {
            key: float(np.median(np.array([r[key] for r in rows if r["method"] == f"SimNet-on-s{seed}"])
                                 - np.array([r[key] for r in rows if r["method"] == f"SimNet-off-s{seed}"])))
            for key in ("peak_mm", "centroid_mm", "dice", "area_error_cm2")
        } for seed in range(3)
    }
    (out/"summary.json").write_text(json.dumps(metadata,indent=2,allow_nan=False),encoding="utf-8")
    print(out,flush=True)


if __name__=="__main__":
    main()
