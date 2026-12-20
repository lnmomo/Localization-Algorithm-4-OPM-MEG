# -*- coding: utf-8 -*-
"""
step21 —— 构建输出空间：把 9667 个体网格点映射到皮层分区
输出：
  src_parcel_map.csv   每个网格点 → 分区标签
  parcels.json         分区清单：标签、名称、半球、格点数、皮层面积
  parcel_dist_mm.npy   分区两两之间的距离（EMD 代价矩阵用）

分区面积取自 FreeSurfer 的 aparc.stats（真实皮层表面积），
这样"延展面积 cm²"才是物理量，而不是数格点。
"""
import json

from subject_config import get_config
CFG = get_config()
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import nibabel as nib
import mne

BASE = CFG.dir
SUBJ = os.path.join(BASE, "example-subject")
OUT = os.path.join(BASE, "ai")
GRID = os.path.join(BASE, "forward", "src_grid_in_brain.csv")
TRANS = os.path.join(BASE, "coreg", "lichenchen-trans.fif")
APARC = os.path.join(SUBJ, "mri", "aparc+aseg.mgz")

CORTEX_L = set(range(1000, 1036))
CORTEX_R = set(range(2000, 2036))

lines = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    lines.append(s)


def read_aparc_stats():
    """从 FreeSurfer stats 读每个分区的表面积 (mm^2)。"""
    areas = {}
    for hemi in ("lh", "rh"):
        path = os.path.join(SUBJ, "stats", "%s.aparc.stats" % hemi)
        if not os.path.exists(path):
            log("    !! 缺少", path)
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.startswith("#") or not line.strip():
                    continue
                parts = [x.strip() for x in line.split()]
                if len(parts) < 4:
                    continue
                name = parts[0]
                try:
                    area = float(parts[2])          # WhiteSurfArea 列
                except ValueError:
                    continue
                if name in ("unknown", "corpuscallosum"):
                    continue
                tag = 1000 + int(parts[0][0] == "x") if False else None
                areas[(hemi, name)] = area
    return areas


def main():
    os.makedirs(OUT, exist_ok=True)
    log("=" * 78)
    log("step21 构建输出空间：网格点 → 皮层分区")
    log("=" * 78)

    # ---------- 1. 读网格点（头坐标，米）----------
    d = np.genfromtxt(GRID, delimiter=",", names=True, encoding="utf-8-sig")
    head_m = np.c_[d["x_head_m"], d["y_head_m"], d["z_head_m"]]
    log("\n[1] 网格点: %d 个（头坐标，米）" % len(head_m))

    # ---------- 2. 头坐标 → MRI 坐标 ----------
    trans = mne.read_trans(TRANS)
    mri_m = mne.transforms.apply_trans(trans, head_m)          # 米
    log("[2] 配准变换:", os.path.basename(TRANS), "→ MRI 坐标（米）")

    # ---------- 3. MRI 坐标 → 体素 ----------
    img = nib.load(APARC)
    affine = img.affine
    mri_mm = mri_m * 1000.0
    homo = np.c_[mri_mm, np.ones(len(mri_mm))]
    vox = (np.linalg.inv(affine) @ homo.T).T[:, :3]
    vox_idx = np.rint(vox).astype(int)
    log("[3] 图谱:", os.path.basename(APARC), " 形状", img.shape)

    shape = img.shape
    inside = np.all((vox_idx >= 0) & (vox_idx < np.array(shape)), axis=1)
    log("    落入图谱体积内的格点: %d / %d" % (inside.sum(), len(vox_idx)))

    # ---------- 4. 查标签 ----------
    data = np.asanyarray(img.dataobj)
    labels = np.full(len(vox_idx), -1, dtype=int)
    labels[inside] = data[vox_idx[inside, 0], vox_idx[inside, 1], vox_idx[inside, 2]].astype(int)

    uniq, cnt = np.unique(labels, return_counts=True)
    log("\n[4] 标签分布（前 12）:")
    for u, c in sorted(zip(uniq, cnt), key=lambda x: -x[1])[:12]:
        kind = "皮层L" if u in CORTEX_L else ("皮层R" if u in CORTEX_R else "非皮层/背景")
        log("    标签 %6d : %5d 点   %s" % (u, c, kind))

    n_cort = int(np.isin(labels, list(CORTEX_L | CORTEX_R)).sum())
    log("    皮层分区内的格点: %d / %d (%.1f%%)" % (n_cort, len(labels), 100 * n_cort / len(labels)))

    # ---------- 5. 分区清单 ----------
    # FreeSurfer aparc+aseg 标签 → 名称
    lut_path = os.path.join(SUBJ, "label", "aparc.annot.ctab")
    names = {}
    if os.path.exists(lut_path):
        with open(lut_path, encoding="utf-8") as f:
            for line in f:
                p = [x.strip() for x in line.split()]
                if len(p) >= 5:
                    try:
                        names[int(p[0])] = p[1]
                    except ValueError:
                        pass
    log("\n[5] 分区名称表:", len(names), "条", "(来自 %s)" % os.path.basename(lut_path)
        if names else "(未找到 ctab，用标签号)")

    # 皮层表面积（mm^2 → cm^2）
    stats = read_aparc_stats()
    log("    FreeSurfer stats 分区数:", len(stats))

    parcels = []
    for lab in sorted(set(labels.tolist())):
        if lab not in CORTEX_L and lab not in CORTEX_R:
            continue
        hemi = "lh" if lab in CORTEX_L else "rh"
        nm = names.get(lab, names.get(lab - 1000 if hemi == "lh" else lab - 2000, "label_%d" % lab))
        area_mm2 = stats.get((hemi, nm))
        parcels.append(dict(
            label=int(lab), name=nm, hemi=hemi,
            n_grid=int((labels == lab).sum()),
            area_cm2=round(area_mm2 / 100.0, 3) if area_mm2 else None,
        ))
    log("    皮层分区数: %d" % len(parcels))
    with_area = [p for p in parcels if p["area_cm2"]]
    if with_area:
        log("    有表面积的: %d 个，面积中位 %.2f cm²，合计 %.1f cm²"
            % (len(with_area), np.median([p["area_cm2"] for p in with_area]),
               sum(p["area_cm2"] for p in with_area)))

    # ---------- 6. 分区间距离（EMD 代价矩阵用）----------
    lab_list = [p["label"] for p in parcels]
    centers = np.zeros((len(lab_list), 3))
    for i, lab in enumerate(lab_list):
        centers[i] = mri_mm[labels == lab].mean(axis=0)
    D = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=-1)
    log("\n[6] 分区中心两两距离: 中位 %.1f mm  最大 %.1f mm"
        % (np.median(D[D > 0]), D.max()))

    # ---------- 7. 保存 ----------
    np.savetxt(os.path.join(OUT, "src_parcel_map.csv"),
               np.c_[np.arange(len(labels)), labels], delimiter=",",
               header="grid_index,parcel_label", comments="", fmt="%d")
    np.save(os.path.join(OUT, "parcel_dist_mm.npy"), D)
    np.save(os.path.join(OUT, "parcel_centers_mm.npy"), centers)
    with open(os.path.join(OUT, "parcels.json"), "w", encoding="utf-8") as f:
        json.dump(dict(parcels=parcels, labels=lab_list), f, ensure_ascii=False, indent=1)
    log("\n[7] 已保存到 ai/: src_parcel_map.csv, parcels.json, parcel_dist_mm.npy, parcel_centers_mm.npy")

    with open(os.path.join(OUT, "step21_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()
