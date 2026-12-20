# -*- coding: utf-8 -*-
"""
step7_coreg.py —— 个体 MRI 与 OPM 传感器坐标配准，并输出实测配准误差 E_reg。

背景
----
* 本机没有 FreeSurfer 二进制（recon-all / mri_watershed / mkheadsurf 均不可用），
  MNE 的 make_watershed_bem / make_scalp_surfaces 都跑不了。
* subject-mri 的 recon-all 只做到表面重建，没有 bem/ 目录，因此 MNE 的
  Coregistration 找不到头表面，会直接报 "No standard head model was found"。
* 解决：配准只需要"头皮表面"，而头皮表面可以直接从个体 mri/T1.mgz 阈值分割得到
  （阈值 + 最大连通域 + 填洞 + Marching Cubes + 平滑/简化）。这个表面对配准足够，
  且不参与导联场计算，所以不会把分割误差写进前向模型。

产出（本地被试目录 coreg/）
--------------------------
  outer_skin.surf        自建头皮表面（同时写入 subject-mri/bem/ 供 MNE 使用）
  <stem>-trans.fif       head → MRI(surface RAS) 刚体变换
  dig_distances.csv      每个数字化头点到 MRI 头皮表面的距离
  qc_coreg.png           距离分布 + 配准示意
  coreg_report.txt       文字报告（含实测 E_reg）
  coreg_params.json      参数与结果

运行：python -m opm_meg.data.site.step7_coreg
"""
import os

from .subject_config import get_config
CFG = get_config()
import csv
import json
import sys
import datetime as dt

import numpy as np
import nibabel as nib
from scipy import ndimage

os.environ.setdefault("MNE_LOGGING_LEVEL", "ERROR")

import mne
from mne.coreg import Coregistration

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

try:
    sys.stdout.reconfigure(errors="replace")
except Exception:
    pass

# ============================== 配置区 ==============================
_sd = CFG.opt("subjects_dir", ".")
SUBJECTS_DIR = _sd if os.path.isabs(_sd) else os.path.normpath(os.path.join(CFG.dir, _sd))
SUBJECT = CFG.opt('mri_subject','subject-mri')
OUT_DIR = CFG.out('coreg')
BEM_DIR = os.path.join(SUBJECTS_DIR, SUBJECT, 'bem')

RAW_FIF = CFG.path('raw')

SCALP_THRESHOLD = 20        # T1 强度阈值（FreeSurfer mkheadsurf 默认也是 20）
SCALP_SMOOTH_ITER = 20      # 表面平滑迭代次数
SCALP_N_TRIANGLES = 20480   # 简化目标面数
N_ICP_ITER = 30
NASION_WEIGHT = 2.0
# ====================================================================


def log(fh, *a):
    line = " ".join(str(x) for x in a)
    try:
        print(line)
    except Exception:
        pass
    fh.write(line + "\n")
    fh.flush()


def build_scalp_surface(t1_path, threshold, smooth_iter, n_tri):
    """从个体 T1 阈值分割出头皮表面，返回 surface-RAS 坐标下的 (顶点, 三角面)。"""
    import vtk
    from vtk.util import numpy_support as vtknp

    img = nib.load(t1_path)
    data = np.asarray(img.dataobj).astype(np.float32)
    vox2ras_tkr = img.header.get_vox2ras_tkr()      # 与 FreeSurfer surf 同空间

    mask = data > threshold
    # 最大连通域（去掉颈部以下/背景碎块）
    lab, n = ndimage.label(mask)
    if n > 1:
        sizes = ndimage.sum(mask, lab, range(1, n + 1))
        mask = lab == (int(np.argmax(sizes)) + 1)
    mask = ndimage.binary_closing(mask, iterations=2)
    mask = ndimage.binary_fill_holes(mask)

    # Marching Cubes（vtk），等值面取 0.5
    vol = vtknp.numpy_to_vtk(mask.astype(np.uint8).ravel(order="F"), deep=True,
                             array_type=vtk.VTK_UNSIGNED_CHAR)
    vimg = vtk.vtkImageData()
    vimg.SetDimensions(*mask.shape)
    vimg.SetOrigin(0, 0, 0)
    vimg.SetSpacing(1, 1, 1)
    vimg.GetPointData().SetScalars(vol)
    mc = vtk.vtkFlyingEdges3D()
    mc.SetInputData(vimg)
    mc.SetValue(0, 0.5)
    mc.ComputeNormalsOff()
    mc.Update()
    surf = mc.GetOutput()

    # 平滑（Windowed Sinc）
    sm = vtk.vtkWindowedSincPolyDataFilter()
    sm.SetInputData(surf)
    sm.SetNumberOfIterations(smooth_iter)
    sm.SetPassBand(0.1)
    sm.BoundarySmoothingOff()
    sm.FeatureEdgeSmoothingOff()
    sm.NonManifoldSmoothingOn()
    sm.NormalizeCoordinatesOn()
    sm.Update()

    # 简化
    dec = vtk.vtkQuadricDecimation()
    dec.SetInputData(sm.GetOutput())
    dec.SetTargetReduction(max(0.0, 1.0 - n_tri / max(sm.GetOutput().GetNumberOfPolys(), 1)))
    dec.Update()
    out = dec.GetOutput()

    pts = vtknp.vtk_to_numpy(out.GetPoints().GetData()).astype(np.float64)   # 体素坐标
    conn = vtknp.vtk_to_numpy(out.GetPolys().GetConnectivityArray())
    faces = conn.reshape(-1, 3).astype(np.int32)                             # 全三角面

    # 体素坐标 → surface RAS（与 lh.pial 同一坐标系）
    pts_h = np.c_[pts, np.ones(len(pts))]
    pts_ras = (vox2ras_tkr @ pts_h.T).T[:, :3]
    return pts_ras, faces, len(pts_ras)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(BEM_DIR, exist_ok=True)
    fh = open(os.path.join(OUT_DIR, "coreg_report.txt"), "w", encoding="utf-8")

    log(fh, "=" * 78)
    log(fh, "step7 个体 MRI ←→ OPM 传感器坐标配准")
    log(fh, "生成时间:", dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    log(fh, "=" * 78)

    # ---------- 1. 自建头皮表面 ----------
    t1 = os.path.join(SUBJECTS_DIR, SUBJECT, "mri", "T1.mgz")
    log(fh, "\n[1] 从个体 T1 构建头皮表面（本机无 FreeSurfer 二进制，无法用 mkheadsurf）")
    log(fh, "    T1:", t1)
    own_surf = os.path.join(OUT_DIR, "outer_skin.surf")
    bem_surf = os.path.join(BEM_DIR, "outer_skin.surf")
    if CFG.opt("scalp_surface"):
        import shutil
        supplied = CFG.path("scalp_surface")
        if os.path.normcase(os.path.realpath(supplied)) != os.path.normcase(os.path.realpath(bem_surf)):
            shutil.copyfile(supplied, bem_surf)
        scalp_details = {"source": supplied, "method": "local surface in MRI surface RAS"}
    else:
        pts, faces, nv = build_scalp_surface(t1, SCALP_THRESHOLD, SCALP_SMOOTH_ITER, SCALP_N_TRIANGLES)
        log(fh, "    头皮表面 %d 顶点 / %d 面" % (nv, len(faces)))
        mne.write_surface(bem_surf, pts, faces, overwrite=True, verbose="ERROR")
        scalp_details = {
            "source": "mri/T1.mgz",
            "threshold": SCALP_THRESHOLD,
            "smooth_iter": SCALP_SMOOTH_ITER,
            "method": "threshold, Marching Cubes, smoothing and decimation",
        }
    rr, tri = mne.read_surface(bem_surf)          # 回读校验格式可被 MNE 识别
    mne.write_surface(own_surf, rr, tri, overwrite=True, verbose="ERROR")
    scalp_details["n_triangles"] = len(tri)
    log(fh, "    已写入:", own_surf)
    log(fh, "    已写入:", bem_surf, "（回读校验 %d 顶点 / %d 面）" % (len(rr), len(tri)))

    # ---------- 2. 配准 ----------
    raw = mne.io.read_raw_fif(RAW_FIF, preload=False, verbose="ERROR")
    info = raw.info
    if not info["dig"]:
        raise ValueError("Raw FIF 缺少配准所需的数字化头点")
    n_dig = len(info["dig"])
    log(fh, "\n[2] 配准（解剖标志点初始化 + 头皮点云 ICP）")
    log(fh, "    数字化点: %d 个（cardinal 3 + extra %d）"
        % (n_dig, sum(1 for d in info["dig"] if d["kind"] == 4)))

    fiducials = CFG.path("mri_fiducials") if CFG.opt("mri_fiducials") else "estimated"
    points = fiducials
    if fiducials != "estimated":
        from mne._fiff.meas_info import read_fiducials
        from mne.io.constants import FIFF

        points, frame = read_fiducials(fiducials, verbose="ERROR")
        if frame != FIFF.FIFFV_COORD_MRI:
            raise ValueError("mri_fiducials 必须使用 MRI 表面 RAS 坐标系")
    coreg = Coregistration(info, SUBJECT, SUBJECTS_DIR, fiducials=points)
    log(fh, "    初始（标志点）拟合…")
    coreg.fit_fiducials(verbose="ERROR")
    d_fid = coreg.compute_dig_mri_distances()
    log(fh, "      标志点拟合后 RMS = %.2f mm" % (1000 * np.sqrt(np.mean(d_fid ** 2))))
    log(fh, "    ICP 精配准（%d 次迭代，nasion_weight=%.1f）…" % (N_ICP_ITER, NASION_WEIGHT))
    coreg.fit_icp(n_iterations=N_ICP_ITER, nasion_weight=NASION_WEIGHT, verbose="ERROR")
    dists = np.asarray(coreg.compute_dig_mri_distances())
    e_rms = float(np.sqrt(np.mean(dists ** 2)))
    log(fh, "      实测配准误差 E_reg (RMS) = %.2f mm" % (1000 * e_rms))
    log(fh, "      中位数 %.2f mm  90 分位 %.2f mm  最大 %.2f mm"
        % (1000 * np.median(dists), 1000 * np.percentile(dists, 90), 1000 * dists.max()))
    log(fh, "    工程目标 E_reg < 4 mm →", "达标" if e_rms * 1000 < 4 else "未达标")

    try:
        trans_fif = CFG.path("trans")
    except Exception:
        trans_fif = os.path.join(OUT_DIR, "%s-trans.fif" % CFG.stem)
    os.makedirs(os.path.dirname(trans_fif), exist_ok=True)
    mne.write_trans(trans_fif, coreg.trans, overwrite=True)
    log(fh, "    变换已保存:", trans_fif)
    log(fh, "    旋转(度) %s   平移(mm) %s"
        % (np.round(np.rad2deg(_rot_from_trans(coreg.trans)), 2),
           np.round(coreg.trans["trans"][:3, 3] * 1000, 2)))

    # ---------- 3. 距离明细 ----------
    csv_path = os.path.join(OUT_DIR, "dig_distances.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["fit_row", "distance_mm"])
        for i, d in enumerate(dists):
            w.writerow([i, round(float(d) * 1000, 3)])
    log(fh, "\n[3] 逐点距离明细已保存:", csv_path)

    # ---------- 4. QC 图 ----------
    fig = plt.figure(figsize=(13, 4.6))
    ax = fig.add_subplot(1, 2, 1)
    ax.hist(dists * 1000, bins=60, color="#3b7dd8")
    ax.axvline(e_rms * 1000, color="crimson", ls="--",
               label="E_reg (RMS) = %.2f mm" % (e_rms * 1000))
    ax.axvline(4.0, color="green", ls=":", label="工程目标 4 mm")
    ax.set_xlabel("数字化头点到 MRI 头皮表面的距离 (mm)")
    ax.set_ylabel("点数")
    ax.set_title("配准误差分布")
    ax.legend()
    ax.grid(alpha=0.25)

    ax2 = fig.add_subplot(1, 2, 2)
    ok = dists * 1000 <= 4
    ax2.scatter(np.arange(len(dists))[ok], dists[ok] * 1000, s=6, color="#3b7dd8", label="≤4 mm")
    ax2.scatter(np.arange(len(dists))[~ok], dists[~ok] * 1000, s=8, color="crimson",
                label=">4 mm (%d 点)" % int((~ok).sum()))
    ax2.set_xlabel("数字化点序号")
    ax2.set_ylabel("距离 (mm)")
    ax2.set_title("逐点距离（>10 mm 多为耳廓/颈部等非头皮点）")
    ax2.legend()
    ax2.grid(alpha=0.25)
    plt.tight_layout()
    png = os.path.join(OUT_DIR, "qc_coreg.png")
    fig.savefig(png, dpi=140)
    plt.close(fig)
    log(fh, "[4] QC 图已保存:", png)

    # 3D 对齐截图（无 OpenGL 时跳过，不影响结果）
    try:
        fig3d = mne.viz.plot_alignment(
            info, trans=coreg.trans, subject=SUBJECT, subjects_dir=SUBJECTS_DIR,
            surfaces="head", meg="sensors", dig=True, show_axes=True,
            verbose="ERROR")
        mne.viz.set_3d_view(fig3d, azimuth=90, elevation=90, distance=0.5)
        png3d = os.path.join(OUT_DIR, "qc_coreg_3d.png")
        fig3d.plotter.screenshot(png3d)
        log(fh, "    3D 对齐截图:", png3d)
    except Exception as e:
        log(fh, "    3D 对齐截图跳过（无可用 OpenGL 渲染）:", str(e)[:110])

    # ---------- 5. 参数 ----------
    params = {
        "subject": SUBJECT, "subjects_dir": SUBJECTS_DIR,
        "scalp_surface": scalp_details,
        "coreg": {"method": "fiducials 初始化 + ICP", "fiducials": fiducials,
                  "n_icp_iter": N_ICP_ITER, "nasion_weight": NASION_WEIGHT,
                  "trans_file": trans_fif},
        "E_reg_mm": {"rms": round(e_rms * 1000, 3),
                     "median": round(float(np.median(dists)) * 1000, 3),
                     "p90": round(float(np.percentile(dists, 90)) * 1000, 3),
                     "max": round(float(dists.max()) * 1000, 3),
                     "n_points": int(len(dists))},
        "engineering_target_mm": 4.0,
    }
    with open(os.path.join(OUT_DIR, "coreg_params.json"), "w", encoding="utf-8") as f:
        json.dump(params, f, ensure_ascii=False, indent=2)

    log(fh, "\n[5] 参数已保存: coreg_params.json")
    log(fh, "\n下一步可使用已有 BEM 或运行模板 BEM 阶段。")
    log(fh, "\n完成。")
    fh.close()


def _rot_from_trans(trans):
    """从 4×4 变换提取旋转向量（度）。"""
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(trans["trans"][:3, :3]).as_rotvec()


if __name__ == "__main__":
    main()
