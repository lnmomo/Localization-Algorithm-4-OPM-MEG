# -*- coding: utf-8 -*-
"""
step22 —— 仿真数据生成器
============================================================
生成训练网络用的 (信号, 真值) 配对样本。真值在生成时免费得到。

设计决定
--------
1. 源空间：9667 个体网格点中落在皮层分区内的 2398 个
   （体积网格采样皮层，每个点代表约 0.68 cm² 皮层面积）
2. 每个点带一个"面积份额" = 所在分区皮层面积 / 该分区格点数
   → 这样"延展面积"是物理量（cm²），不是数格点数
3. 存储压缩：所有源点共用同一条时间过程（延展源的物理模型），
   因此目标存成 空间图 P(n_src,) × 时间过程 T(T,)，
   而不是 n_src×T 的大矩阵 —— 体积小 100 倍
4. 噪声：从实测协方差 Cn 采样（不是白噪声）
5. 朝向：每个点取导联场中奇异值最大的方向

自检：对每个样本做匹配滤波，检查无噪情况下能否找回已知源
"""
import json

from subject_config import get_config, pop_subject
CFG = get_config()
import math
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

import nmm
from scipy.spatial import cKDTree

BASE = CFG.dir
AI = os.path.join(BASE, "ai")
GRID = os.path.join(BASE, "forward", "src_grid_in_brain.csv")
FWD_NPY = os.path.join(BASE, "_probe", "gain_matrix.npy")
CN_FIF = os.path.join(BASE, "spike_epochs", "noise", "noise_cov-baseline-shrunk.fif")

# ---- 仿真配置 ----
SFREQ = 200.0                 # 采样率 Hz
T_START, T_END = -0.2, 0.3    # 时间窗 s
T_LEN = int(round((T_END - T_START) * SFREQ))     # 100 点
AREA_RANGE = (1.0, 25.0)      # 真实延展面积范围 cm²
# 信噪比范围 dB。
# ★ 2026-10-15 修正：实测真实棘波 SNR = −6.5 / −13.5 / −3.9 dB（信号弱于背景噪声），
#   而原设定 (0, 20) 中位 +10 dB，比真实乐观 15–20 dB，
#   导致模型在仿真上很好、到真实数据就失效。
#   现改为 (−20, +10)，中位约 −5 dB，与实测一致，并保留一部分高信噪比样本。
SNR_DB_RANGE = (-20.0, 10.0)


def log(msg):
    print(msg, flush=True)


# ============================================================
def load_assets():
    """载入并整理仿真所需的全部资产。"""
    d = np.genfromtxt(GRID, delimiter=",", names=True, encoding="utf-8-sig")
    xyz_mm = np.c_[d["x_head_m"], d["y_head_m"], d["z_head_m"]] * 1000.0
    G = np.load(FWD_NPY)                       # (64, 9667*3)

    with open(os.path.join(AI, "parcels.json"), encoding="utf-8") as f:
        pj = json.load(f)
    lab2area = {p["label"]: p["area_cm2"] for p in pj["parcels"] if p["area_cm2"]}
    labels = np.loadtxt(os.path.join(AI, "src_parcel_map.csv"),
                        delimiter=",", skiprows=1)[:, 1].astype(int)

    # 只保留皮层内的格点
    keep = np.array([lab in lab2area for lab in labels])
    idx = np.where(keep)[0]
    xyz = xyz_mm[idx]
    n_src = len(idx)

    # 每个格点的面积份额
    share = np.zeros(n_src)
    for i, gi in enumerate(idx):
        lab = labels[gi]
        n_pts = int((labels[idx] == lab).sum())
        share[i] = lab2area[lab] / n_pts

    # 每个格点的主导朝向（导联场 3 列的最大奇异向量）
    G3 = np.stack([G[:, gi * 3:gi * 3 + 3] for gi in idx], axis=0)      # (n_src, 64, 3)
    orient = np.zeros((n_src, 3))
    for i in range(n_src):
        A = G3[i]                                             # (64, 3)
        u, s, vt = np.linalg.svd(A, full_matrices=False)
        orient[i] = vt[0]

    # ---- 朝向符号传播 ----
    # 各点的主导朝向是独立算出来的，相邻点可能反向，导致源斑内部信号相消。
    # 真实皮层朝向空间连续，因此用 BFS 把相邻点的符号统一。
    tree0 = cKDTree(xyz)
    radius = 8.0                     # mm
    visited = np.zeros(n_src, dtype=bool)
    flips = 0
    for start in range(n_src):
        if visited[start]:
            continue
        visited[start] = True
        queue = [start]
        while queue:
            j = queue.pop()
            for k in tree0.query_ball_point(xyz[j], radius):
                if visited[k]:
                    continue
                if orient[j] @ orient[k] < 0:
                    orient[k] = -orient[k]
                    flips += 1
                visited[k] = True
                queue.append(k)
    log("[资产] 朝向符号传播完成：翻转 %d / %d 个点" % (flips, n_src))

    # 等价导联场：把朝向合并进去 → (64, n_src)
    L = np.stack([G3[i] @ orient[i] for i in range(n_src)], axis=1)

    log("[资产] 皮层格点 %d 个；面积份额 中位 %.3f cm² 合计 %.1f cm²"
        % (n_src, np.median(share), share.sum()))
    log("[资产] 导联场 L: %s  每点灵敏度 中位 %.3e" % (L.shape, np.median(np.linalg.norm(L, axis=0))))

    # 缓存资产，供训练脚本快速载入
    np.savez_compressed(os.path.join(AI, "assets.npz"),
                        xyz_mm=xyz.astype(np.float32),
                        share_cm2=share.astype(np.float32),
                        L=L.astype(np.float32),
                        orient=orient.astype(np.float32),
                        grid_index=idx.astype(np.int32),
                        parcel_label=labels[idx].astype(np.int32))
    log("[资产] 已缓存 ai/assets.npz")
    return xyz, share, L, idx


def estimate_amplitude_scale(L, xyz, share, tree, rng, n_pilot=60):
    """
    估计源振幅缩放因子。

    导联场单位是 T/(A·m)，而仿真里空间图是 L2 归一化的无量纲向量，
    直接用会得到 1e-5 T 量级的信号（真实 MEG 是 1e-13 T），差 8 个数量级。
    因此先用若干试点样本算出 |L @ (p w)| 的中位数，再把它缩放到与
    实测棘波同量级 —— 这样既修正了绝对尺度，又保留了"深源信号弱"的物理规律。
    """
    import mne
    ep = mne.read_epochs(CFG.path("epochs"),
                         verbose="ERROR")
    Xr = ep.get_data()
    # 取 0–100 ms 段（棘波主体）的能量，减去基线估计信号能量
    i0 = int(round(0.5 * ep.info["sfreq"]))
    seg = Xr[:, :, i0:i0 + int(0.1 * ep.info["sfreq"])]
    seg = seg - seg[:, :, :10].mean(-1, keepdims=True)
    norm_real = float(np.median(np.linalg.norm(seg.reshape(len(seg), -1), axis=1)))
    log("[尺度] 实测棘波 0–100 ms 段信号范数（中位）: %.3e" % norm_real)

    t_axis = np.arange(T_LEN) / SFREQ + T_START
    raw_norms = []
    for _ in range(n_pilot):
        seed_pt = int(rng.integers(len(xyz)))
        pts, _ = grow_patch(xyz, share, tree, seed_pt, rng.uniform(*AREA_RANGE), rng)
        # 用二值图（每点等偶极矩），与生成时的物理模型保持一致
        p = np.zeros(len(xyz)); p[pts] = 1.0
        w, _ = make_timecourse(rng, t_axis)
        raw_norms.append(np.linalg.norm(L @ np.outer(p, w)))
    med_raw = float(np.median(raw_norms))
    amp = norm_real / med_raw
    log("[尺度] 试点样本 |L@p w| 中位: %.3e  →  每格点偶极矩 %.3e" % (med_raw, amp))
    log("[尺度] 缩放后信号范数约 %.3e（与实测同量级）" % (med_raw * amp))
    return amp
def load_noise_cov():
    import mne
    cov = mne.read_cov(CN_FIF, verbose="ERROR")
    C = cov["data"]
    # 用 Cholesky 生成相关噪声
    try:
        Lc = np.linalg.cholesky(C)
    except np.linalg.LinAlgError:
        w, V = np.linalg.eigh(C)
        w = np.clip(w, 0, None)
        Lc = V @ np.diag(np.sqrt(w))
    return C, Lc


# ============================================================
def grow_patch(xyz, share, tree, seed, target_area, rng):
    """从种子点区域生长，直到累计面积达到 target_area。"""
    n = len(xyz)
    selected = [seed]
    sel = np.zeros(n, dtype=bool)
    sel[seed] = True
    area = share[seed]
    # 候选集：用 KDTree 增量扩展
    k = min(n, 64)
    _, nbr = tree.query(xyz[seed], k=k)
    cand = [j for j in np.atleast_1d(nbr) if not sel[j]]
    while area < target_area and cand:
        # 取离当前种子最近的候选（区域生长：优先邻近）
        dd = np.linalg.norm(xyz[cand] - xyz[seed], axis=1)
        j = cand[int(np.argmin(dd))]
        sel[j] = True
        selected.append(j)
        area += share[j]
        cand.remove(j)
        _, nbr = tree.query(xyz[j], k=k)
        for m in np.atleast_1d(nbr):
            if not sel[m] and m not in cand:
                cand.append(int(m))
        if len(selected) > 4000:
            break
    return np.array(selected), float(area)


def make_timecourse(rng, t_axis):
    """生成棘波样时间过程：高斯包络调制的振荡。返回 (波形, 峰值时刻)。"""
    t0 = rng.uniform(-0.05, 0.10)          # 包络中心 s
    sigma = rng.uniform(0.008, 0.030)      # 包络宽度 s
    freq = rng.uniform(4.0, 20.0)          # 振荡频率 Hz
    phase = rng.uniform(0, 2 * np.pi)
    env = np.exp(-((t_axis - t0) ** 2) / (2 * sigma ** 2))
    osc = np.sin(2 * np.pi * freq * (t_axis - t0) + phase)
    w = env * (0.6 + 0.8 * osc)
    w = w - w[0]                            # 去直流
    nrm = np.abs(w).max()
    if nrm > 0:
        w = w / nrm
    return w, float(t_axis[int(np.argmax(np.abs(w)))])


# ============================================================
def generate(n_samples, out_path, seed=20261015, selfcheck=5, waveform="gauss"):
    rng = np.random.default_rng(seed)
    xyz, share, L, idx = load_assets()
    n_src = len(xyz)
    tree = cKDTree(xyz)
    C, Lc = load_noise_cov()
    log("[噪声] Cn %s  通道标准差 中位 %.1f fT" % (C.shape, np.median(np.sqrt(np.diag(C))) * 1e15))

    t_axis = np.arange(T_LEN) / SFREQ + T_START
    Lnorm = np.linalg.norm(L, axis=0)          # 每点导联场范数（自检归一化用）
    amp = estimate_amplitude_scale(L, xyz, share, tree, rng)

    X = np.zeros((n_samples, 64, T_LEN), dtype=np.float32)
    P = np.zeros((n_samples, n_src), dtype=np.float32)      # 空间图（峰值归一化）
    W = np.zeros((n_samples, T_LEN), dtype=np.float32)      # 时间过程
    cen = np.zeros((n_samples, 3), dtype=np.float32)
    area = np.zeros(n_samples, dtype=np.float32)
    lat = np.zeros(n_samples, dtype=np.float32)
    snr = np.zeros(n_samples, dtype=np.float32)

    t0 = time.time()
    for s in range(n_samples):
        # 1. 目标面积与种子点
        target = rng.uniform(*AREA_RANGE)
        seed_pt = int(rng.integers(n_src))
        pts, area_true = grow_patch(xyz, share, tree, seed_pt, target, rng)

        # 2. 空间图：物理上是"每个激活格点等偶极矩"，因此目标幅值为 1
        #    （不能用 L2 归一化：那样源斑上每点只有 1/sqrt(N)，
        #     预测全零的 MSE 最小，网络会坍缩到零输出）
        p_bin = np.zeros(n_src)
        p_bin[pts] = 1.0

        # 3. 时间过程（gauss：参数化；nmm：Jansen-Rit 动力学）
        if waveform == "nmm":
            w, lat_s = nmm.sample_waveform(rng, n_out=T_LEN, sfreq_out=SFREQ)
            if w is None:
                w, lat_s = make_timecourse(rng, t_axis)
        else:
            w, lat_s = make_timecourse(rng, t_axis)
        if lat_s is None:
            lat_s = t_axis[int(np.argmax(np.abs(w)))]

        # 4. 无噪传感信号（每格点等偶极矩，整体量级已对齐实测）
        ideal = (L @ np.outer(p_bin, w)) * amp

        # 5. 噪声：目标 SNR
        snr_db = rng.uniform(*SNR_DB_RANGE)
        sig_norm = np.linalg.norm(ideal)
        z = rng.standard_normal((64, T_LEN))
        e_raw = Lc @ z
        e_norm = np.linalg.norm(e_raw)
        scale = sig_norm / (e_norm * (10 ** (snr_db / 20.0)))
        y = ideal + scale * e_raw

        # 6. 标签
        pos = xyz[pts]
        wgt = share[pts]
        cen[s] = (pos * wgt[:, None]).sum(0) / wgt.sum()

        X[s] = y.astype(np.float32)
        P[s] = p_bin.astype(np.float32)          # 目标：二值图，幅值为 1
        W[s] = w.astype(np.float32)
        area[s] = area_true
        lat[s] = lat_s
        snr[s] = snr_db

        # 7. 自检：归一化匹配滤波能否找回已知源
        #    注意必须除以该点的导联场范数，否则会偏向浅层灵敏度大的点
        if s < selfcheck:
            yn = ideal / np.linalg.norm(ideal)
            proj = L.T @ yn                                   # (n_src, T)
            score = np.linalg.norm(proj, axis=1) / np.maximum(Lnorm, 1e-30)
            peak = int(np.argmax(score))
            d_cen = np.linalg.norm(xyz[peak] - cen[s])
            d_patch = float(np.min(np.linalg.norm(xyz[pts] - xyz[peak], axis=1)))
            log("  自检 %d: 峰值到质心 %.1f mm | 峰值到源斑最近点 %.1f mm "
                "（源 %d 点 %.1f cm²，SNR %.1f dB）"
                % (s, d_cen, d_patch, len(pts), area_true, snr_db))

        if (s + 1) % 200 == 0:
            el = time.time() - t0
            log("  已生成 %d/%d  用时 %.1fs（%.1f ms/样本）"
                % (s + 1, n_samples, el, el / (s + 1) * 1000))

    np.savez_compressed(
        out_path, X=X, P=P, W=W, centroid=cen, area_cm2=area,
        latency_s=lat, snr_db=snr,
        meta=np.array([dict(n_src=n_src, T=T_LEN, sfreq=SFREQ,
                            t_start=T_START, t_end=T_END,
                            waveform=waveform)], dtype=object))
    sz = os.path.getsize(out_path) / 1e6
    log("[保存] %s  (%.1f MB, %.1f KB/样本)" % (out_path, sz, sz * 1000 / n_samples))
    log("[统计] 面积 %.1f–%.1f cm² (中位 %.1f) | SNR %.1f–%.1f dB (中位 %.1f)"
        % (area.min(), area.max(), np.median(area), snr.min(), snr.max(), np.median(snr)))
    return out_path


if __name__ == "__main__":
    _, argv = pop_subject(sys.argv)
    n = int(argv[1]) if len(argv) > 1 else 100
    name = argv[2] if len(argv) > 2 else "sim_dev.npz"
    wave = argv[3] if len(argv) > 3 else "gauss"
    os.makedirs(AI, exist_ok=True)
    generate(n, os.path.join(AI, name), waveform=wave)
