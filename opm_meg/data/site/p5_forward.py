# -*- coding: utf-8 -*-
"""
p5_forward.py —— 从个体三层 BEM 直接算导联场（不依赖 Brainstorm）
====================================================================
用途：院内/新被试的 P5 阶段。输入 = BEM 解 + 配准 trans + raw 的通道信息，
输出 = forward/<stem>_fwd_mne.fif（64 × N 源，3 朝向）+ <stem>_fwd_mne.npz。

为什么需要它：step9 是从 Brainstorm 导出的 MAT 导入导联场；院内没有 Brainstorm，
必须用 MNE 自己在 BEM 上算。源空间沿用 8 mm 体网格（与 AI 输出空间 9667 点同源）。

用法：
    python -m opm_meg.data.site.p5_forward --subject example
    python -m opm_meg.data.site.p5_forward --subject example --pos 8 --mindist 5 --jobs 8
"""
import os
import sys
import json
import time
import argparse

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
import mne

mne.set_log_level("WARNING")

from .subject_config import get_config

CFG = get_config()
BASE = CFG.dir


def build_src(bem, pos_mm, mindist_mm, mri_subject, subjects_dir):
    """在 BEM 内颅骨内构造 8 mm 体网格源空间。"""
    os.environ.setdefault("SUBJECTS_DIR", subjects_dir)
    src = mne.setup_volume_source_space(
        subject=mri_subject, subjects_dir=subjects_dir, pos=float(pos_mm), bem=bem,
        mindist=float(mindist_mm), exclude=0.0, add_interpolator=False, verbose="ERROR")
    return src


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", default=None)
    ap.add_argument("--pos", type=float, default=8.0, help="网格间距 mm")
    ap.add_argument("--mindist", type=float, default=5.0, help="源到内颅骨最小距离 mm")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    bem_path = CFG.path("bem_sol")
    trans_path = CFG.path("trans")
    clean = os.path.join(CFG.dir, "%s_clean_raw.fif" % CFG.stem)
    raw_path = clean if os.path.exists(clean) else CFG.path("raw")
    if not os.path.exists(raw_path):
        raw_path = CFG.path("preprocessed")
    out_dir = CFG.out("forward")
    stem = CFG.stem
    fwd_path = os.path.join(out_dir, "%s_fwd_mne.fif" % stem)
    npz_path = os.path.join(out_dir, "%s_fwd_mne.npz" % stem)
    meta_path = os.path.join(out_dir, "%s_fwd_mne.json" % stem)

    if os.path.exists(fwd_path) and not args.force:
        print("[跳过] 已存在 %s（--force 覆盖）" % fwd_path)
        return 0

    t0 = time.time()
    print("[1/5] 读 BEM：%s" % bem_path)
    bem = mne.read_bem_solution(bem_path)
    print("      BEM 层数 %d，最大三角形 %d" % (len(bem["surfs"]), max(len(s["tris"]) for s in bem["surfs"])))

    print("[2/5] 构造 8 mm 源空间（pos=%.1f mm, mindist=%.1f mm）" % (args.pos, args.mindist))
    t = time.time()
    subjects_dir = CFG.subjects_dir
    src = build_src(bem, args.pos, args.mindist, CFG.opt("mri_subject"), subjects_dir)
    n_src = sum(len(s["vertno"]) for s in src)
    print("      %d 个源点，用时 %.1f s" % (n_src, time.time() - t))
    if n_src == 0:
        raise SystemExit("源空间为空：检查 BEM 与 trans 是否同一坐标框架")

    print("[3/5] 读 raw 通道信息：%s" % raw_path)
    raw = mne.io.read_raw_fif(raw_path, preload=False, verbose="ERROR")
    info = raw.info
    if info["dev_head_t"] is None:
        raise ValueError("FIF 缺少设备到头部的坐标变换 dev_head_t，请核对采集几何")
    print("      %d 通道，sfreq=%.1f Hz" % (len(info["ch_names"]), info["sfreq"]))

    print("[4/5] 算导联场（n_jobs=%d）" % args.jobs)
    t = time.time()
    fwd = mne.make_forward_solution(
        info, trans=str(trans_path), src=src, bem=bem,
        meg=True, eeg=False, mindist=args.mindist, n_jobs=args.jobs,
        on_inside="warn", verbose="ERROR")
    dt = time.time() - t
    print("      %d 源，用时 %.1f s（%.2f min）" % (fwd["nsource"], dt, dt / 60))

    print("[5/5] 保存")
    mne.write_forward_solution(fwd_path, fwd, overwrite=True, verbose="ERROR")
    L = fwd["sol"]["data"].astype(np.float32)
    src_rr = fwd["source_rr"]
    np.savez_compressed(npz_path, L=L, src_rr_m=src_rr, ch_names=np.array(fwd["sol"]["row_names"]))
    meta = {
        "subject": stem, "bem": bem_path, "trans": trans_path, "raw": raw_path,
        "pos_mm": args.pos, "mindist_mm": args.mindist,
        "n_source": int(fwd["nsource"]), "n_ch": int(L.shape[0]),
        "forward_seconds": round(dt, 1), "total_seconds": round(time.time() - t0, 1),
        "note": "MNE BEM forward, no Brainstorm; source space = %.0f mm volume grid" % args.pos,
        "warning": "模板形变头皮在部分传感器处内移 1-3 mm，on_inside=warn",
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("[完成] %.1f s" % (time.time() - t0))
    print("       %s" % fwd_path)
    print("       %s" % npz_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
