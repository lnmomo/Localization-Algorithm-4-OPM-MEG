# -*- coding: utf-8 -*-
"""
step23 —— 模型与损失函数
============================================================
本项目对 DeepSIF 类方法的三个改动，全部落在这里：

  改动 1（3.1 换训练目标）：分布损失从逐点 MSE 改为 MSE + λ·EMD
  改动 2（3.2 换输出内容）：单输出头 → 四头（分布 + 质心 + 面积 cm² + 潜伏期）
  改动 3（3.3 不确定性）  ：见 step25，推理时 MC dropout + 校准

架构说明
--------
原版 DeepSIF 用 5 层全连接 + 3 层 LSTM。本项目无 GPU（CPU 14 线程），
LSTM 在 CPU 上按时间步串行、很慢，因此改用等价功能的卷积实现：
   空间编码（逐时刻 64→128）× 时间卷积（Conv1d）→ 分布头
这是 proposal §4.3.6 里写明的降级方案，论文中如实报告。
关键点：**改动落在训练目标与输出定义上，与骨架选择无关**。
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---- 数值尺度 ----
# 仿真信号与实测棘波同量级：|y| 中位约 1.7e-13 T（实测 4.7e-13 T）
X_SCALE = 2e-13          # 输入归一化：磁场除以 0.2 pT，使网络输入为 O(1)
CENTROID_SCALE = 50.0    # 质心坐标（mm）除以 50
AREA_SCALE = 10.0        # 面积（cm²）除以 10
LATENCY_SCALE = 10.0     # 潜伏期（s）乘 10


# ============================================================
#  模型
# ============================================================
class SimNet(nn.Module):
    """空间编码 + 时间卷积 + 四输出头。"""

    def __init__(self, n_ch=64, n_src=2398, n_feat=128, n_conv=3, k=5,
                 n_parcel=63, dropout=0.0):
        super().__init__()
        self.n_ch, self.n_src, self.n_feat = n_ch, n_src, n_feat
        self.dropout_p = dropout

        # 空间编码：kernel=1 的卷积 = 逐时刻的全连接
        self.spatial = nn.Sequential(
            nn.Conv1d(n_ch, n_feat, 1), nn.ReLU(),
            nn.Conv1d(n_feat, n_feat, 1), nn.ReLU(),
        )
        # 时间模块：膨胀卷积扩大感受野
        layers = []
        for i in range(n_conv):
            d = 2 ** i
            layers += [nn.Conv1d(n_feat, n_feat, k, padding=d * (k // 2), dilation=d),
                       nn.ReLU()]
        self.temporal = nn.Sequential(*layers)

        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # --- 输出头 1：源分布 ---
        self.dist_head = nn.Conv1d(n_feat, n_src, 1)

        # --- 输出头 2/3/4：质心、面积、潜伏期（改动 3.2）---
        pd = 2 * n_feat
        self.centroid_head = nn.Sequential(nn.Linear(pd, 128), nn.ReLU(), nn.Linear(128, 3))
        self.area_head = nn.Sequential(nn.Linear(pd, 128), nn.ReLU(), nn.Linear(128, 1))
        self.latency_head = nn.Sequential(nn.Linear(pd, 128), nn.ReLU(), nn.Linear(128, 1))

    def forward(self, x):
        """x: (B, n_ch, T) 已按 X_SCALE 归一化"""
        h = self.spatial(x)
        h = self.temporal(h)
        h = self.drop(h)
        s = self.dist_head(h)                       # (B, n_src, T)
        pooled = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=1)   # (B, 2*n_feat)
        return dict(
            dist=s,
            centroid=self.centroid_head(pooled),    # (B, 3)  归一化坐标
            area=self.area_head(pooled),            # (B, 1)  归一化面积
            latency=self.latency_head(pooled),      # (B, 1)  归一化潜伏期
        )


# ============================================================
#  改动 3.1：EMD 训练损失
# ============================================================
def log_sinkhorn(a, b, C, eps=0.05, n_iter=30):
    """
    对数域 Sinkhorn，返回**真实传输代价** <P, C>（不是含熵项的对偶值）。

    注意：熵正则化后的对偶目标 = <f,a> + <g,b>，它包含 -eps·H(P) 这一项，
    在 C=0 时也等于 -2·eps·log(n) 而非 0。要得到物理意义上的 EMD，
    必须把收敛后的传输计划 P 与代价矩阵直接相乘。

    a: (B, n) 行分布（和为 1）   b: (B, m) 列分布（和为 1）
    C: (n, m) 代价矩阵（批内共用）
    返回: (B,) 传输代价，非负
    """
    log_a = torch.log(a + 1e-30)
    log_b = torch.log(b + 1e-30)
    f = torch.zeros_like(a)
    g = torch.zeros_like(b)
    Cb = C.unsqueeze(0)
    for _ in range(n_iter):
        f = eps * log_a - eps * torch.logsumexp(
            (g.unsqueeze(1) - Cb) / eps, dim=2)
        g = eps * log_b - eps * torch.logsumexp(
            (f.unsqueeze(2) - Cb) / eps, dim=1)
    P = torch.exp((f.unsqueeze(1) + g.unsqueeze(2) - Cb) / eps)      # (B, n, m)
    return (P * Cb).sum(dim=(1, 2))


def spatial_marginal(s, agg=None, share=None):
    """
    把 (B, n_src, T) 的源分布压成空间分布（时间上取绝对值求和）。
    agg:   (n_parcel, n_src) 分区聚合矩阵；share: (n_src,) 面积份额
    返回 (B, n_out)，各行归一化为概率
    """
    m = s.abs().sum(dim=-1)                         # (B, n_src)
    if share is not None:
        m = m * share.unsqueeze(0)
    if agg is not None:
        m = torch.einsum("ps,bs->bp", agg, m)       # 聚合到分区
    return m / (m.sum(dim=1, keepdim=True) + 1e-30)


def emd_loss(s_pred, s_true, agg=None, share=None, C=None, eps=0.05, n_iter=30):
    """预测分布与真实分布之间的推土机距离。"""
    p = spatial_marginal(s_pred, agg, share)
    q = spatial_marginal(s_true, agg, share)
    return log_sinkhorn(p, q, C, eps=eps, n_iter=n_iter)


# ============================================================
#  总损失
# ============================================================
class MultiTaskLoss(nn.Module):
    def __init__(self, lam_emd=0.0, w_centroid=1.0, w_area=1.0, w_latency=0.5,
                 w_area_map=0.0, agg=None, share=None, C=None, eps=0.05, n_iter=30,
                 emd_on_parcels=True, xyz=None):
        super().__init__()
        self.lam_emd = lam_emd
        self.w = dict(centroid=w_centroid, area=w_area, latency=w_latency)
        self.w_area_map = w_area_map
        self.agg, self.share, self.C, self.xyz = agg, share, C, xyz
        self.eps, self.n_iter = eps, n_iter
        self.use_emd = lam_emd > 0 and C is not None

    def forward(self, pred, truth):
        """pred/truth 均为 dict：dist (B,n_src,T), centroid (B,3), area (B,1), latency (B,1)"""
        parts = {}
        parts["dist"] = F.mse_loss(pred["dist"], truth["dist"])
        if self.use_emd:
            if self.agg is not None:
                p = spatial_marginal(pred["dist"], self.agg, None)
                q = spatial_marginal(truth["dist"], self.agg, None)
            else:
                p = spatial_marginal(pred["dist"], None, self.share)
                q = spatial_marginal(truth["dist"], None, self.share)
            parts["emd"] = log_sinkhorn(p, q, self.C, self.eps, self.n_iter).mean()
        parts["centroid"] = F.mse_loss(pred["centroid"], truth["centroid"])
        parts["area"] = F.mse_loss(pred["area"], truth["area"])
        parts["latency"] = F.mse_loss(pred["latency"], truth["latency"])

        total = parts["dist"]
        if "emd" in parts:
            total = total + self.lam_emd * parts["emd"]
        total = (total + self.w["centroid"] * parts["centroid"]
                 + self.w["area"] * parts["area"]
                 + self.w["latency"] * parts["latency"])

        # 从图直接监督延展（抑制 EMD 带来的扩散倾向）
        if self.w_area_map > 0 and self.share is not None:
            m = pred["dist"].abs().sum(dim=-1)
            a_map = soft_area_from_map(m, self.share)
            # 面积在 log 空间比较（与面积头一致）
            # ★ 必须 squeeze 成 (B,)，否则与 (B,1) 的真值广播成 (B,B) 交叉矩阵
            a_pred_log = torch.log(a_map.clamp(min=1.0))
            parts["area_map"] = F.mse_loss(a_pred_log, truth["area"].reshape(-1))
            total = total + self.w_area_map * parts["area_map"]

        parts["total"] = total
        return total, parts


# ============================================================
#  评估指标
# ============================================================
def soft_area_from_map(m, share, frac=0.5, temp=0.25):
    """
    从分布图**可微地**算面积（cm²）。

    ★ 关键：必须先把地图归一化成分布 q，再算面积。
      若直接对原始幅值做软阈值，这一项就变成在控制"地图整体大小"而不是"形状"；
      为把面积压到目标值，网络会把地图拉成均匀场 —— 输出与输入无关，训练冻结。
      （2026-10-15 实测：arm_impt2 / arm_snr2 均因此冻结，峰值误差卡在 68.19 mm）

    m: (B, n_src) 非负的空间分布；share: (n_src,) 每点面积份额
    """
    q = m / (m.sum(dim=1, keepdim=True) + 1e-30)        # 归一化成分布
    thr = q.amax(dim=1, keepdim=True) * frac
    mask = torch.sigmoid((q - thr) / (temp * thr + 1e-30))
    return (mask * share.unsqueeze(0)).sum(dim=1)


def peak_centroid_mm(s, xyz):
    """从分布 (B, n_src, T) 取时间积分峰值点与加权质心，返回坐标 (mm)。"""
    m = s.abs().sum(dim=-1)                          # (B, n_src)
    idx = m.argmax(dim=1)
    peak = xyz[idx]                                  # (B, 3)
    w = m / (m.sum(dim=1, keepdim=True) + 1e-30)
    cen = torch.einsum("bs,sc->bc", w, xyz)
    return peak, cen, m


def soft_area_cm2(m, share, frac=0.5):
    """阈值化面积：超过峰值 frac 的点，其面积份额之和（物理面积 cm²）。"""
    thr = m.amax(dim=1, keepdim=True) * frac
    mask = (m >= thr).float()
    return (mask * share.unsqueeze(0)).sum(dim=1)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # 自测：形状与前向
    torch.manual_seed(0)
    B, n_ch, T, n_src = 4, 64, 100, 2398
    m = SimNet(n_ch=n_ch, n_src=n_src)
    x = torch.randn(B, n_ch, T)
    out = m(x)
    print("参数总量: %.2f M" % (count_params(m) / 1e6))
    for k, v in out.items():
        print("  %-10s %s" % (k, tuple(v.shape)))
    # EMD 自测：用真正的距离矩阵（对角线为 0），否则"自己到自己"也不为 0
    P = torch.randn(63, 3) * 30.0
    C = torch.cdist(P, P)                       # 欧氏距离，对角线恒为 0
    a = torch.softmax(torch.randn(B, 63) * 6.0, dim=1)      # 尖锐分布，便于判读
    b = torch.softmax(torch.randn(B, 63) * 6.0, dim=1)
    d = log_sinkhorn(a, b, C, eps=0.05, n_iter=50)
    print("EMD 自测 距离矩阵对角线: 最大 %.2e（应为 0）" % float(C.diag().abs().max()))
    print("EMD 自测 不同分布 ->", [round(float(v), 3) for v in d[:3]], "（应 > 0）")
    print("EMD 自测 同一分布 -> %.6f （应 = 0）"
          % float(log_sinkhorn(a, a, C, eps=0.05, n_iter=50).mean()))
    c = 0.5 * a + 0.5 * b
    print("EMD 自测 中点分布 -> %.3f （应介于 0 与不同分布之间）"
          % float(log_sinkhorn(a, c, C, eps=0.05, n_iter=50).mean()))
    # 平移检验：分布整体平移，EMD 应约等于平移距离
    n = 63
    aa = torch.zeros(1, n); aa[0, 10] = 1.0
    bb = torch.zeros(1, n); bb[0, 40] = 1.0
    true_d = float(torch.linalg.norm(P[10] - P[40]))
    print("EMD 自测 点源平移: 计算 %.2f mm，真实距离 %.2f mm"
          % (float(log_sinkhorn(aa, bb, C, eps=0.02, n_iter=200)[0]), true_d))
