# -*- coding: utf-8 -*-
"""
p7_qc.py —— 每例预处理 QC 汇总（p7 阶段）
==========================================
只读现有产物，输出 prep/qc_<stem>.json 与终端摘要：
  数据：时长/采样率/通道数/坏道
  事件：棘波个数
  配准：残差（读 coreg_params.json）
  前向：导联场源点数
  分级：ready / warn / fail
"""
import os
import sys
import json

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import mne

mne.set_log_level("ERROR")
import numpy as np

from .subject_config import get_config

cfg = get_config()
BASE = cfg.dir
stem = cfg.stem
out_dir = os.path.join(BASE, "prep")
os.makedirs(out_dir, exist_ok=True)
qc = {"subject": stem, "dir": BASE, "checks": {}, "flags": []}


def flag(level, msg):
    qc["flags"].append({"level": level, "msg": msg})
    print("  [%s] %s" % (level.upper(), msg))


def raw_path():
    for k in ("preprocessed", "raw"):
        try:
            p = cfg.path(k)
            if os.path.exists(p):
                return p, k
        except Exception:
            pass
    return None, None


def check_raw():
    p, k = raw_path()
    if not p:
        flag("fail", "找不到 raw/preprocessed 文件")
        return
    raw = mne.io.read_raw_fif(p, preload=False, verbose="ERROR")
    info = raw.info
    dur = raw.n_times / info["sfreq"]
    bad = list(info["bads"])
    qc["checks"]["data"] = {"file": p, "sfreq": info["sfreq"], "n_ch": len(info["ch_names"]),
                            "duration_s": round(dur, 1), "bad_channels": bad}
    print("  数据：%s，%.0f s，%d 通道，坏道 %s" % (os.path.basename(p), dur, len(info["ch_names"]), bad or "无"))
    if dur < 60:
        flag("warn", "数据时长 <60 s，噪声协方差可能不稳")
    if len(bad) > 6:
        flag("warn", "坏道 %d 个（>6），检查电极接触" % len(bad))


def check_events():
    path = os.path.join(BASE, "spike_epochs", "%s_spikes-epo.fif" % stem)
    if not os.path.exists(path):
        flag("warn", "缺事件分段（p2 未完成）")
        return
    epochs = mne.read_epochs(path, preload=False, verbose="ERROR")
    n = len(epochs.events)
    qc["checks"]["events"] = {"n": n, "file": path}
    print("  事件：%d 个" % n)
    if n == 0:
        flag("warn", "未保留任何事件分段")


def check_coreg():
    p = os.path.join(BASE, "coreg", "coreg_params.json")
    if not os.path.exists(p):
        flag("warn", "缺 coreg_params.json（p3 未完成）")
        return
    with open(p, encoding="utf-8") as f:
        cp = json.load(f)
    qc["checks"]["coreg"] = cp
    rms = cp.get("E_reg_mm", {}).get("rms")
    print("  配准：RMS %s mm" % rms)
    if isinstance(rms, (int, float)) and rms > 4:
        flag("warn", "配准残差 %.2f mm >4 mm，定位误差会放大" % rms)


def check_forward():
    p = os.path.join(BASE, "forward", "%s_fwd_mne.fif" % stem)
    if not os.path.exists(p):
        flag("warn", "缺 MNE 导联场（p5 未完成）")
        return
    fwd = mne.read_forward_solution(p, verbose="ERROR")
    qc["checks"]["forward"] = {"file": p, "n_source": int(fwd["nsource"]),
                               "n_ch": len(fwd["sol"]["row_names"])}
    print("  导联场：%d 源 × %d 通道" % (fwd["nsource"], len(fwd["sol"]["row_names"])))
    if fwd["nsource"] < 2000:
        flag("warn", "源点数 %d 偏少，检查 mindist" % fwd["nsource"])


def check_noisecov():
    try:
        p = cfg.path("noise_cov")
    except Exception:
        p = None
    if not p or not os.path.exists(p):
        flag("warn", "缺噪声协方差（p6 未完成）")
        return
    cov = mne.read_cov(p, verbose="ERROR")
    d = cov["data"].diagonal()
    qc["checks"]["noise_cov"] = {"file": p, "median_std_fT": float(np.median(np.sqrt(d)) * 1e15)}
    print("  噪声：中位通道标准差 %.0f fT" % (np.median(np.sqrt(d)) * 1e15))


def main():
    print("=" * 60)
    print("QC · %s" % stem)
    print("=" * 60)
    check_raw()
    check_events()
    check_coreg()
    check_forward()
    check_noisecov()
    levels = {f["level"] for f in qc["flags"]}
    qc["verdict"] = "fail" if "fail" in levels else ("warn" if "warn" in levels else "ready")
    print("\n  结论：%s" % qc["verdict"])
    with open(os.path.join(out_dir, "qc_%s.json" % stem), "w", encoding="utf-8") as f:
        json.dump(qc, f, ensure_ascii=False, indent=2)
    print("  写入：%s" % os.path.join(out_dir, "qc_%s.json" % stem))
    return int(qc["verdict"] == "fail")


if __name__ == "__main__":
    sys.exit(main())
