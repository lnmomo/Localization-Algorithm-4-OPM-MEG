# -*- coding: utf-8 -*-
"""
step31 —— 不依赖 FreeSurfer 的个体化三层 BEM（模板变形法）
============================================================
思路：
  1. 取 MNE 自带的 fsaverage 模板（已含三层头模型表面）
  2. 用个体和模板的 Talairach 变换建立模板到个体的仿射变换
  3. 把该变换作用到模板的三层表面上 → 得到病人空间的个体化三层表面
  4. 写出 inner_skull.surf / outer_skull.surf / outer_skin.surf
  5. 用 mne.bem.make_bem_solution 生成 BEM 解

★ 诚实声明：颅骨几何来自"模板变形"而非本人分割，属近似。
  它与 FreeSurfer 的 mri_watershed 结果可能差几毫米，必须在论文里写明。
  本步的目的正是：先解开卡点，等真 BEM 出来后再做一致性对比。
"""
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import nibabel as nib
import mne

mne.set_log_level("WARNING")

from .subject_config import get_config
CFG = get_config()
BASE = CFG.dir
_SD = CFG.opt("subjects_dir", ".")
_SD = _SD if os.path.isabs(_SD) else os.path.normpath(os.path.join(BASE, _SD))
SUBJ = os.path.join(_SD, CFG.opt("mri_subject", "subject-mri"))
FSDIR = CFG.path("fsaverage_dir")
BEMDIR = os.path.join(SUBJ, "bem")
BEM_OUTPUT = CFG.path("bem_sol")


def log(*a):
    print(*a, flush=True)


def main():
    os.makedirs(BEMDIR, exist_ok=True)
    t0 = time.time()
    log("=" * 78)
    log("step31 个体化三层 BEM（模板变形法，不依赖 FreeSurfer）")
    log("=" * 78)

    subs_img = nib.load(os.path.join(SUBJ, "mri", "brainmask.mgz"))
    fs_img = nib.load(os.path.join(FSDIR, "mri", "brainmask.mgz"))
    log("[输入] 病人 brainmask %s  体素 %.1f mm" %
        (subs_img.shape, subs_img.header.get_zooms()[0]))
    log("[输入] 模板 brainmask %s  体素 %.1f mm" %
        (fs_img.shape, fs_img.header.get_zooms()[0]))

    # ---------- 1. 建立"模板 → 病人"的变换 ----------
    # 不走非线性体配准（那需要 dipy）。改用两边 recon-all 各自生成的 talairach.xfm：
    #   病人 talairach.xfm    : 病人表面RAS   → Talairach
    #   模板 talairach.xfm    : 模板表面RAS   → Talairach
    # 目标空间相同，取逆复合即得 模板→病人 的仿射变换。
    log("\n[1/4] 建立模板→病人的仿射变换（用两边的 talairach.xfm，不依赖 dipy）…")
    subj_sd = os.path.dirname(SUBJ)
    tal_sub = mne.read_talxfm(CFG.opt("mri_subject", "subject-mri"), subj_sd, verbose="WARNING")
    tal_fs = mne.read_talxfm("fsaverage", os.path.dirname(FSDIR), verbose="WARNING")
    T = np.linalg.inv(tal_sub["trans"]) @ tal_fs["trans"]
    T[:3, 3] *= 1000  # MNE transforms use meters; FreeSurfer surface vertices use mm.
    np.savetxt(os.path.join(BEMDIR, "template_warp_affine.txt"), T, fmt="%.8f")
    log("      两边 talairach.xfm 已读取；变换矩阵已保存")
    sc = np.linalg.norm(T[:3, :3], axis=0)
    vol_scale = float(np.cbrt(abs(np.linalg.det(T[:3, :3]))))
    log("      三轴尺度 %.4f / %.4f / %.4f   体积尺度 %.4f"
        % (sc[0], sc[1], sc[2], vol_scale))
    if not (0.7 < vol_scale < 1.4):
        log("      ⚠ 尺度异常（应接近 1.0），变换可能不对，后续结果不可信")

    # ---------- 2. 变换三层表面 ----------
    log("\n[2/4] 把变换作用到模板三层表面…")
    # ★ 单位：实测 mne.read_surface 对本项目的 .surf 文件返回的是**毫米**
    #   （fsaverage inner_skull 跨度 201.6，符合人头尺寸）。
    #   因此全程按毫米运算，写出时也写毫米，与 FreeSurfer 原文件一致。
    out_surfs = {}
    for name in ("inner_skull", "outer_skull", "outer_skin"):
        src = os.path.join(FSDIR, "bem", "%s.surf" % name)
        rr, tri = mne.read_surface(src, verbose="ERROR")
        sp = rr.max(0) - rr.min(0)
        log("      %-12s 读入 %5d 顶点，模板空间跨度 %5.0f×%5.0f×%5.0f mm"
            % (name, len(rr), sp[0], sp[1], sp[2]))
        hom = np.c_[rr, np.ones(len(rr))]
        rr_new = (T @ hom.T).T[:, :3]                    # 模板RAS(mm) → 病人RAS(mm)
        out_surfs[name] = (rr_new, tri)
        dst = os.path.join(BEMDIR, "%s.surf" % name)
        mne.write_surface(dst, rr_new, tri, overwrite=True, verbose="ERROR")
        s = rr_new.max(0) - rr_new.min(0)
        log("      → 写出 %-20s 病人空间跨度 %5.0f×%5.0f×%5.0f mm"
            % (os.path.basename(dst), s[0], s[1], s[2]))

    # ---------- 3. 合理性检查 ----------
    log("\n[3/4] 三层表面合理性检查（应逐层包住，且不相交）")
    from scipy.spatial import cKDTree
    order = ["inner_skull", "outer_skull", "outer_skin"]
    for i, a in enumerate(order):
        for b in order[i + 1:]:
            d, _ = cKDTree(out_surfs[b][0]).query(out_surfs[a][0])
            log("      %-12s → %-12s  最小间距 %5.2f mm  中位 %5.2f mm"
                % (a, b, d.min(), np.median(d)))
            if d.min() <= 0:
                log("      ⚠ 出现自交，BEM 会失败")

    # ---------- 4. BEM 解 ----------
    log("\n[4/4] 生成 BEM 解…")
    conductivity = (0.3, 0.006, 0.3)      # 脑/颅骨/头皮，与 MNE 默认一致
    try:
        bem_surfs = mne.bem.make_bem_model(
            subject=CFG.opt("mri_subject", "subject-mri"), ico=4, conductivity=conductivity,
            subjects_dir=os.path.dirname(SUBJ), verbose="WARNING")
        bem = mne.bem.make_bem_solution(bem_surfs, verbose="WARNING")
        out = BEM_OUTPUT
        os.makedirs(os.path.dirname(out), exist_ok=True)
        mne.write_bem_solution(out, bem, overwrite=True, verbose="ERROR")
        log("      BEM 解已保存: %s" % out)
        log("      表面数 %d，各层三角面 %s" %
            (len(bem["surfs"]), [len(s["tris"]) for s in bem["surfs"]]))
    except Exception as e:
        raise RuntimeError(f"BEM 解失败: {BEM_OUTPUT}") from e

    log("\n总用时 %.1f 分钟" % ((time.time() - t0) / 60))


if __name__ == "__main__":
    main()
