# -*- coding: utf-8 -*-
"""
step20 —— AI 路线环境与资产探查
目的：确认仿真器需要的三样东西是否齐备、格式如何
  L  导联场（forward/EPNC-003_fwd_bst_individual.fif）
  Cn 噪声协方差（spike_epochs/noise/noise_cov-baseline-shrunk.fif）
  Y  真实棘波分段（spike_epochs/EPNC-003_spikes-epo.fif）—— 只用于测试，不参与训练
输出：_probe/ai_assets_report.txt
"""
import json

from subject_config import get_config
CFG = get_config()
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

BASE = CFG.dir
OUT = os.path.join(BASE, "_probe")
FWD = CFG.path("forward")
GRID = os.path.join(BASE, "forward", "src_grid_in_brain.csv")
CN = os.path.join(BASE, "spike_epochs", "noise", "noise_cov-baseline-shrunk.fif")
EPO = CFG.path("epochs")

lines = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    lines.append(s)


def main():
    os.makedirs(OUT, exist_ok=True)
    log("=" * 78)
    log("AI 路线资产探查")
    log("=" * 78)

    # ---------- 1. 导联场 ----------
    log("\n[1] 导联场 L")
    import mne
    fwd = mne.read_forward_solution(FWD, verbose="ERROR")
    log("    文件:", os.path.basename(FWD))
    log("    类型:", fwd["source_ori"], "  source space:", fwd["src"][0]["type"])
    G = fwd["sol"]["data"]                      # (n_ch, n_src)
    log("    gain 形状:", G.shape, " = 通道 × (格点×3)")
    log("    通道数:", len(fwd["info"]["ch_names"]))
    log("    格点数:", G.shape[1] // 3)
    log("    gain 量级: |G| 中位 %.3e  最大 %.3e" % (np.median(np.abs(G)), np.abs(G).max()))
    # 每个格点的三正交方向范数（等效灵敏度）
    Gn = np.linalg.norm(G.reshape(G.shape[0], -1, 3), axis=(0, 2))
    log("    每格点灵敏度(范数): 中位 %.3e  最小 %.3e  最大 %.3e  最大/最小 = %.1f"
        % (np.median(Gn), Gn.min(), Gn.max(), Gn.max() / Gn.min()))

    # ---------- 2. 源网格坐标 ----------
    log("\n[2] 源网格坐标")
    coords = np.loadtxt(GRID, delimiter=",", skiprows=1)
    log("    文件:", os.path.basename(GRID), " 形状:", coords.shape)
    which = coords[:, 0] if coords.shape[1] > 3 else None
    xyz = coords[:, -3:]
    log("    x 范围 [%.1f, %.1f]  y [%.1f, %.1f]  z [%.1f, %.1f] (mm)"
        % (xyz[:, 0].min(), xyz[:, 0].max(), xyz[:, 1].min(), xyz[:, 1].max(),
           xyz[:, 2].min(), xyz[:, 2].max()))
    # 最近邻间距
    from scipy.spatial import cKDTree
    tree = cKDTree(xyz)
    d, _ = tree.query(xyz, k=2)
    log("    最近邻间距: 中位 %.2f mm  最小 %.2f  最大 %.2f" % (np.median(d[:, 1]), d[:, 1].min(), d[:, 1].max()))

    # ---------- 3. 噪声协方差 ----------
    log("\n[3] 噪声协方差 Cn")
    cov = mne.read_cov(CN, verbose="ERROR")
    C = cov["data"]
    log("    文件:", os.path.basename(CN), " 形状:", C.shape)
    sd = np.sqrt(np.diag(C))
    log("    通道标准差: 中位 %.1f fT  最小 %.1f  最大 %.1f"
        % (np.median(sd) * 1e15, sd.min() * 1e15, sd.max() * 1e15))
    ev = np.linalg.eigvalsh(C)
    log("    条件数: %.1f" % (ev.max() / ev.min()))
    off = C - np.diag(np.diag(C))
    log("    通道间相关(去对角): 中位 |r| = %.3f  最大 = %.3f"
        % (np.median(np.abs(off / np.outer(sd, sd))), np.abs(off / np.outer(sd, sd)).max()))

    # ---------- 4. 真实棘波 ----------
    log("\n[4] 真实棘波分段 Y（仅测试用）")
    ep = mne.read_epochs(EPO, verbose="ERROR")
    X = ep.get_data()
    log("    文件:", os.path.basename(EPO))
    log("    形状:", X.shape, " = 事件 × 通道 × 时间")
    log("    采样率: %.0f Hz   时间窗: %.0f ~ %.0f ms"
        % (ep.info["sfreq"], ep.times[0] * 1000, ep.times[-1] * 1000))
    log("    事件:", list(ep.event_id.keys()))
    log("    信号量级: 中位 |x| = %.1f fT  最大 = %.1f fT"
        % (np.median(np.abs(X)) * 1e15, np.abs(X).max() * 1e15))

    # ---------- 5. 结论 ----------
    log("\n[5] 仿真器要素确认")
    log("    L  : 就绪   形状 %s" % (G.shape,))
    log("    Cn : 就绪   形状 %s" % (C.shape,))
    log("    真值标签: 由仿真生成时自动得到（质心 / 面积 / 峰值时刻）")
    log("    Y  : 就绪（4 个事件，仅用于最终测试）")

    with open(os.path.join(OUT, "ai_assets_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n报告已保存:", os.path.join(OUT, "ai_assets_report.txt"))

    np.save(os.path.join(OUT, "gain_matrix.npy"), G)
    print("gain 矩阵已缓存:", os.path.join(OUT, "gain_matrix.npy"))


if __name__ == "__main__":
    main()
