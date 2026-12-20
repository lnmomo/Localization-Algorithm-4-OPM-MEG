# -*- coding: utf-8 -*-
"""
p1_clean.py —— 清洗（P1 阶段，.fif 版）
==========================================
原始 raw → 干净 raw：
  1) 陷波 50/100/150/200/250 Hz（可配置）
  2) 带通 1–80 Hz（零相位 FIR）
  3) 坏道检测（通道标准差稳健 z 的绝对值大于 4，或平直道）
  4) （可选）ECG 伪迹 ICA：仅当存在 ECG 通道时执行
  5) 降采样到 200 Hz（AI/分段统一采样率）
输出：<被试>_clean_raw.fif + prep/clean_<被试>.json

用法：python -m opm_meg.data.site.p1_clean --subject example
"""
import os
import sys
import json
import time
import argparse

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
import mne

mne.set_log_level("ERROR")
from .subject_config import get_config

CFG = get_config()
BASE = CFG.dir
STEM = CFG.stem

NOTCH = CFG.opt("notch_hz", [50, 100, 150, 200, 250])
BAND = tuple(CFG.opt("bandpass_hz", [1.0, 80.0]))
TARGET_SFREQ = float(CFG.opt("sfreq_out", 200.0))


def detect_bad(raw):
    """稳健 z 分数检测坏道；返回 (bads, z)。"""
    picks = mne.pick_types(raw.info, meg=True, ref_meg=False, exclude=[])
    if not len(picks):
        raise ValueError("FIF 中没有 MEG 通道")
    std = raw.get_data(picks=picks).std(axis=1)
    med = np.median(std)
    mad = np.median(np.abs(std - med)) + 1e-30
    z = 0.6745 * (std - med) / mad
    names = [raw.ch_names[i] for i in picks]
    bads = [ch for ch, zi, sd in zip(names, z, std) if abs(zi) > 4.0 or sd < 1e-16]
    warn = [ch for ch, zi in zip(names, z) if 3.0 < abs(zi) <= 4.0]
    return bads, warn, z


def ecg_ica(raw):
    """若有 ECG 通道，做一次 ICA 去心电；否则跳过。"""
    ecg_idx = [i for i, ch in enumerate(raw.info["ch_names"])
               if ch.upper().startswith("ECG") or "EKG" in ch.upper()]
    if not ecg_idx:
        return False, "无 ECG 通道，跳过 ICA"
    from mne.preprocessing import ICA
    ica = ICA(n_components=min(20, len(raw.ch_names) - 1), random_state=97, max_iter="auto")
    ica.fit(raw.copy().filter(1.0, 40.0, verbose="ERROR"))
    target = raw.get_data(ecg_idx[:1])[0]
    scores = ica.score_sources(raw, target=target, score_func="pearsonr")
    bad = [int(np.argmax(np.abs(scores)))]
    ica.apply(raw, exclude=bad)
    return True, "ICA 排除成分 %s" % bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--mark-bads", action="store_true",
                    help="把坏道写入 info['bads']（默认只记录不标记）")
    args = ap.parse_args()

    raw_path = CFG.path("raw") if os.path.exists(CFG.path("raw")) else CFG.path("preprocessed")
    out_raw = os.path.join(BASE, "%s_clean_raw.fif" % STEM)
    out_dir = os.path.join(BASE, "prep")
    os.makedirs(out_dir, exist_ok=True)
    out_json = os.path.join(out_dir, "clean_%s.json" % STEM)
    if os.path.exists(out_raw) and not args.force:
        print("[跳过] 已存在 %s（--force 覆盖）" % out_raw)
        return 0

    t0 = time.time()
    print("[1/5] 读取 %s" % raw_path)
    raw = mne.io.read_raw_fif(raw_path, preload=True, verbose="ERROR")
    sf0 = raw.info["sfreq"]
    print("      %.0f Hz，%d 通道，%.1f s" % (sf0, len(raw.ch_names), raw.n_times / sf0))

    print("[2/5] 陷波 %s Hz + 带通 %.0f–%.0f Hz" % (NOTCH, BAND[0], BAND[1]))
    if NOTCH:
        raw.notch_filter(freqs=NOTCH, fir_design="firwin", verbose="ERROR")
    raw.filter(l_freq=BAND[0], h_freq=BAND[1], fir_design="firwin", verbose="ERROR")

    print("[3/5] 坏道检测")
    bads, warn, z = detect_bad(raw)
    if args.mark_bads:
        raw.info["bads"] = sorted(set(raw.info["bads"]) | set(bads))
    print("      坏道 %s；可疑 %s" % (bads or "无", warn or "无"))

    print("[4/5] ECG ICA")
    did_ica, msg = ecg_ica(raw)
    print("      %s" % msg)

    if sf0 > TARGET_SFREQ + 1:
        print("[5/5] 降采样 %.0f → %.0f Hz" % (sf0, TARGET_SFREQ))
        raw.resample(TARGET_SFREQ, npad="auto", verbose="ERROR")
    else:
        print("[5/5] 采样率 %.0f Hz，无需降采样" % sf0)

    raw.save(out_raw, overwrite=True, verbose="ERROR")
    meta = {
        "subject": STEM, "input": raw_path, "output": out_raw,
        "sfreq_in": sf0, "sfreq_out": raw.info["sfreq"],
        "notch_hz": NOTCH, "bandpass_hz": list(BAND),
        "bad_channels": bads, "warn_channels": warn,
        "bad_z": [round(float(v), 2) for v in z],
        "ica": msg, "duration_s": round(raw.n_times / raw.info["sfreq"], 1),
        "seconds": round(time.time() - t0, 1),
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print("[完成] %.1f s → %s" % (time.time() - t0, out_raw))
    return 0


if __name__ == "__main__":
    sys.exit(main())
