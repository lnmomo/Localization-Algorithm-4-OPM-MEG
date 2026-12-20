# -*- coding: utf-8 -*-
"""
p6_noisecov.py —— 由清洗后的连续 raw 估计噪声协方差（院内版）
================================================================
与 legacy step8 的区别：不再从只有 3 个 epoch、16 个基线样本的 epochs 里估，
而是从整段 clean_raw 里剔除事件窗后估计（几百秒 → 数万样本），
再用 Ledoit-Wolf 收缩，条件数接近项目基线（~20）。

产出（CFG.path('noise_cov')）：
    noise_cov-baseline-shrunk.fif
    p6_<被试>.json

用法：
    python -m opm_meg.data.site.p6_noisecov --subject example
"""
import os
import sys
import json
import argparse

os.environ.setdefault("MNE_LOGGING_LEVEL", "ERROR")

import numpy as np

from .subject_config import get_config
from .p2_epochs import find_events

SPIKE_WIN = (0.0, 0.1)
BASE_WIN = (-0.1, -0.02)
EXCLUDE = (-0.5, 0.3)


def clean_raw_path(cfg):
    for k in ("clean_raw", "clean"):
        try:
            p = cfg.path(k)
            if os.path.exists(p):
                return p
        except KeyError:
            pass
    p = os.path.join(cfg.dir, "%s_clean_raw.fif" % cfg.stem)
    if os.path.exists(p):
        return p
    raise SystemExit("找不到清洗后的 raw：%s" % p)



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = get_config()
    out = cfg.path("noise_cov")
    if os.path.exists(out) and not args.force:
        print("[跳过] 已存在 %s（--force 覆盖）" % out)
        return 0
    os.makedirs(os.path.dirname(out), exist_ok=True)

    import mne
    mne.set_log_level("ERROR")
    raw = mne.io.read_raw_fif(clean_raw_path(cfg), preload=True, verbose="ERROR")
    sf = raw.info["sfreq"]
    picks = mne.pick_types(raw.info, meg=True, eeg=False, ref_meg=False)
    X = raw.get_data(picks=picks)
    names = [raw.info["ch_names"][i] for i in picks]

    ev, _ = find_events(raw)
    if not ev:
        raise ValueError("没有可用于排除棘波窗口的事件标注")
    mask = np.ones(X.shape[1], dtype=bool)
    for _, onset in ev:
        a = int(round((onset + EXCLUDE[0]) * sf))
        b = int(round((onset + EXCLUDE[1]) * sf))
        a, b = max(a, 0), min(b, X.shape[1])
        if a < b:
            mask[a:b] = False
    # 额外剔除幅度异常段：2 s 窗 RMS > 4×中位
    win = int(2 * sf)
    rms = np.sqrt(np.mean(X[:, : (X.shape[1] // win) * win].reshape(X.shape[0], -1, win) ** 2, axis=2))
    med = np.median(rms, axis=1, keepdims=True) + 1e-30
    bad_win = np.where((rms > 4 * med).any(axis=0))[0]
    for w in bad_win:
        mask[w * win:(w + 1) * win] = False

    Xn = X[:, mask]
    if Xn.shape[1] < 2:
        raise ValueError("剔除事件和异常段后，剩余噪声样本不足")
    # 去均值（协方差本身会减，但显式更稳）
    Xn = Xn - Xn.mean(axis=1, keepdims=True)

    from sklearn.covariance import LedoitWolf
    lw = LedoitWolf(assume_centered=True).fit(Xn.T)
    C = lw.covariance_

    cov = mne.Covariance(data=C, names=names,
                         bads=[], projs=[], nfree=int(Xn.shape[1]),
                         method="shrunk", loglik=None)
    cov.save(out, overwrite=True)

    d = np.sqrt(np.diag(C)) * 1e15
    ev_snr = []
    for name, onset in ev:
        a = int(round((onset + BASE_WIN[0]) * sf))
        b = int(round((onset + BASE_WIN[1]) * sf))
        c = int(round((onset + SPIKE_WIN[0]) * sf))
        d2 = int(round((onset + SPIKE_WIN[1]) * sf))
        if not (0 <= a < b <= c < d2 <= raw.n_times):
            continue
        base = raw.get_data(picks=picks, start=a, stop=b)
        spk = raw.get_data(picks=picks, start=c, stop=d2)
        base_rms = np.median(np.sqrt(np.mean(base ** 2, axis=1))) + 1e-30
        sig = np.median(np.sqrt(np.mean(spk ** 2, axis=1)))
        ev_snr.append({"name": name, "onset_s": onset,
                       "rms_ratio_db": round(float(20 * np.log10(max(sig, 1e-30) / base_rms)), 2),
                       "base_rms_fT": round(float(base_rms * 1e15), 1),
                       "spike_rms_fT": round(float(sig * 1e15), 1)})

    rep = {"subject": cfg.stem, "raw": clean_raw_path(cfg),
           "sfreq": sf, "n_channels": int(X.shape[0]),
           "n_samples_used": int(Xn.shape[1]), "n_samples_total": int(X.shape[1]),
           "used_fraction": round(float(Xn.shape[1]) / X.shape[1], 3),
           "noise_median_fT": round(float(np.median(d)), 1),
           "noise_min_fT": round(float(d.min()), 1),
           "noise_max_fT": round(float(d.max()), 1),
           "cond": round(float(np.linalg.cond(C)), 2),
           "shrinkage": round(float(lw.shrinkage_), 4),
           "events": ev_snr, "cov": out,
           "seconds": None}
    jp = os.path.join(cfg.out("prep"), "p6_%s.json" % cfg.stem)
    json.dump(rep, open(jp, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("[完成] 噪声中位 %.1f fT  条件数 %.1f  收缩 %.3f  样本 %d/%d (%.1f%%)"
          % (rep["noise_median_fT"], rep["cond"], rep["shrinkage"],
             rep["n_samples_used"], rep["n_samples_total"], 100 * rep["used_fraction"]))
    print("       事件 棘波窗/基线 RMS 比: " + ", ".join("%s %+.1f dB" % (e["name"], e["rms_ratio_db"]) for e in ev_snr))
    print("       → %s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
