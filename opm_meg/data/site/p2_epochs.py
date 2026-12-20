# -*- coding: utf-8 -*-
"""
p2_epochs.py —— 事件 → 分段（P2 阶段，.fif 版）
==================================================
事件来源（按优先级自动探测）：
  1) <dir>/events_<被试>.csv 或 <dir>/events.csv
     列：name,onset_s（相对记录起点的秒；也可给 t0_utc）
  2) 清洗后 raw 的 annotations（description 命中事件名）
  3) 既有 epochs 文件（仅用于复测/彩排）
输出：spike_epochs/<被试>_spikes-epo.fif + prep/epochs_<被试>.json

用法：python -m opm_meg.data.site.p2_epochs --subject example
"""
import os
import sys
import csv
import json
import time
import argparse
import datetime as dt

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
import mne

mne.set_log_level("ERROR")
from .subject_config import get_config

CFG = get_config()
BASE = CFG.dir
STEM = CFG.stem
TMIN = float(CFG.opt("epoch_tmin", -0.5))
TMAX = float(CFG.opt("epoch_tmax", 0.3))
BASELINE = tuple(CFG.opt("baseline", [-0.1, -0.02]))


def read_events_csv(path):
    rows = []
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            name = (r.get("name") or r.get("event") or "").strip()
            if not name:
                continue
            if r.get("onset_s"):
                onset = float(r["onset_s"])
            elif r.get("t0_utc"):
                t = dt.datetime.fromisoformat(r["t0_utc"].replace("Z", "+00:00"))
                rec = CFG.opt("rec_start_utc")
                if not rec:
                    raise ValueError("CSV 使用 t0_utc 时必须配置 rec_start_utc")
                rec = dt.datetime.fromisoformat(rec)
                onset = (t - rec).total_seconds()
            else:
                continue
            rows.append((name, onset))
    rows.sort(key=lambda x: x[1])
    return rows


def events_from_annotations(raw):
    names = CFG.events()
    out = []
    for a in raw.annotations:
        if not names or a["description"] in names:
            out.append((a["description"], float(a["onset"] - raw.first_time)))
    out.sort(key=lambda x: x[1])
    return out


def events_from_existing_epochs(raw):
    p = CFG.path("epochs")
    if not os.path.exists(p):
        return []
    ep = mne.read_epochs(p, preload=False, verbose="ERROR")
    sf = ep.info["sfreq"]
    if sf != raw.info["sfreq"]:
        raise ValueError("既有分段与当前波形采样率不同，请提供原始事件表")
    rows = []
    for name, code in ep.event_id.items():
        sel = ep.events[ep.events[:, 2] == code]
        for e in sel:
            rows.append((name, (e[0] - raw.first_samp) / sf))
    rows.sort(key=lambda x: x[1])
    return rows


def find_events(raw):
    for p in (os.path.join(BASE, "events_%s.csv" % STEM),
              os.path.join(BASE, "events.csv"),
              os.path.join(BASE, "spike_epochs", "events_%s.csv" % STEM)):
        if os.path.exists(p):
            rows = read_events_csv(p)
            if rows:
                return rows, "csv:%s" % p
    rows = events_from_annotations(raw)
    if rows:
        return rows, "annotations"
    rows = events_from_existing_epochs(raw)
    if rows:
        return rows, "existing_epochs"
    return [], "none"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    clean = os.path.join(BASE, "%s_clean_raw.fif" % STEM)
    src = clean if os.path.exists(clean) else (CFG.path("preprocessed") if os.path.exists(CFG.path("preprocessed")) else CFG.path("raw"))
    out_dir = os.path.join(BASE, "spike_epochs")
    os.makedirs(out_dir, exist_ok=True)
    out_ep = os.path.join(out_dir, "%s_spikes-epo.fif" % STEM)
    out_json = os.path.join(BASE, "prep", "epochs_%s.json" % STEM)
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    if os.path.exists(out_ep) and not args.force:
        print("[跳过] 已存在 %s（--force 覆盖）" % out_ep)
        return 0

    t0 = time.time()
    print("[1/4] 读取 %s" % src)
    raw = mne.io.read_raw_fif(src, preload=True, verbose="ERROR")
    sf = raw.info["sfreq"]
    print("      %.0f Hz，%.1f s" % (sf, raw.n_times / sf))

    print("[2/4] 事件来源探测")
    rows, how = find_events(raw)
    if any(not np.isfinite(onset) for _, onset in rows):
        raise ValueError("事件时间必须为有限值")
    if not rows:
        print("      [失败] 找不到事件：请提供 events.csv（列 name,onset_s）或 raw annotations")
        return 2
    print("      %d 个事件（来源 %s）" % (len(rows), how))
    print("      " + ", ".join("%s@%.2fs" % r for r in rows))

    ids = {name: i for i, name in enumerate(dict.fromkeys(name for name, _ in rows), 1)}
    events = np.array([[raw.first_samp + int(round(onset * sf)), 0, ids[name]]
                       for name, onset in rows], dtype=int)
    if len(np.unique(events[:, 0])) != len(events):
        raise ValueError("多个事件落在同一采样点，请核对事件标注")
    epochs = mne.Epochs(raw, events, event_id=ids, tmin=TMIN, tmax=TMAX,
                        baseline=BASELINE, preload=True, reject=None, verbose="ERROR")
    if not len(epochs):
        raise ValueError("没有完整的事件分段，请检查事件时间和窗口")
    X = epochs.get_data()
    ptp = np.ptp(X, axis=2).max(axis=1)
    print("[3/4] epoch %s，峰峰值中位 %.1f fT" % (X.shape, np.median(ptp) * 1e15))

    # 稳健剔除：峰峰值 > 中位 + 4×MAD 的坏段
    thr = np.median(ptp) + 4 * 1.4826 * np.median(np.abs(ptp - np.median(ptp)))
    keep = ptp <= max(thr, np.median(ptp) * 3)
    if not keep.all():
        print("      剔除 %d 个异常段（阈值 %.1f fT）" % ((~keep).sum(), thr * 1e15))
        epochs = epochs[keep]

    epochs.save(out_ep, overwrite=True, verbose="ERROR")
    meta = {
        "subject": STEM, "input": src, "output": out_ep, "event_source": how,
        "n_events": int(len(rows)), "n_kept": int(len(epochs)),
        "tmin": TMIN, "tmax": TMAX, "baseline": list(BASELINE),
        "events": [{"name": n, "onset_s": round(o, 3)} for n, o in rows],
        "ptp_fT": [round(float(v) * 1e15, 1) for v in ptp],
        "seconds": round(time.time() - t0, 1),
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print("[4/4] 完成 %.1f s → %s" % (time.time() - t0, out_ep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
