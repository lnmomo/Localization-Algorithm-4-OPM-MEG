"""Spatial basis helpers used by the matrix benchmarks."""

import numpy as np
from scipy.sparse import csr_matrix, identity, diags
from scipy.spatial import cKDTree

def log(*a):
    print(*a, flush=True)

def build_laplacian(xyz, k=8, radius_mm=15.0):
    """在皮层格点上建 k 近邻图，返回归一化拉普拉斯与平滑算子 K = I − αL。"""
    tree = cKDTree(xyz)
    n = len(xyz)
    rows, cols, vals = [], [], []
    for i in range(n):
        d, idx = tree.query(xyz[i], k=k + 1)
        for dd, j in zip(d[1:], idx[1:]):
            if dd <= radius_mm:
                w = np.exp(-dd ** 2 / (2 * (radius_mm / 2.0) ** 2))
                rows.append(i); cols.append(int(j)); vals.append(w)
    A = csr_matrix((vals, (rows, cols)), shape=(n, n))
    A = (A + A.T) / 2                                   # 对称化
    deg = np.asarray(A.sum(1)).ravel()
    D = diags(deg)
    Lsym = identity(n) - diags(1.0 / np.sqrt(np.maximum(deg, 1e-12))) @ A @ \
        diags(1.0 / np.sqrt(np.maximum(deg, 1e-12)))
    log("[图] %d 点，%d 条边，平均度 %.1f" % (n, A.nnz, deg.mean()))
    return Lsym.tocsr()

def smoothing_operator(Lsym, alpha):
    """K = I − αL（L 为归一化拉普拉斯，特征值在 [0,2]，故 α ≤ 0.5 保证稳定）。"""
    n = Lsym.shape[0]
    return (identity(n) - alpha * Lsym).tocsr()

def champagne_stage1(Y, A, Cn, n_iter=60, tol=1e-4):
    """
    稀疏贝叶斯（Champagne 型）迭代，返回逐源功率 Q̂。
    Y: (n_ch, T)，A: (n_ch, n_src)，Cn: (n_ch, n_ch) 噪声协方差（对角线使用）

    ★ 用 Woodbury 恒等式把 2398×2398 的求逆降到 64×64（数学上完全等价）。

      原始更新：Σ = (I + GᵀG)⁻¹，μ = Σ GᵀY      ← G 是 (64, 2398)
      令 K = (I + GGᵀ)⁻¹（仅 64×64），则
          (I + GᵀG)⁻¹ = I − Gᵀ K G
          μ = (I − GᵀKG) GᵀY
            = GᵀY − Gᵀ K (GGᵀ) Y
            = Gᵀ [I − K GGᵀ] Y
        而 K GGᵀ = (I+GGᵀ)⁻¹GGᵀ = I − (I+GGᵀ)⁻¹ = I − K，故 I − K GGᵀ = K，于是
          **μ = Gᵀ K Y**

      原来的写法每个迭代要对 2398×2398 求逆（约 3–8 秒），
      60 次迭代就是 3–8 分钟一次调用；改后每次迭代只有 64×64 求逆，
      整个 TS-Champagne 从分钟级降到毫秒级。
      这正是之前"策略二参数扫描要跑 1–3 小时、还饿死并行训练任务"的根因。
    """
    n_ch, n_src = A.shape
    T = Y.shape[1]
    # 噪声白化
    w = 1.0 / np.sqrt(np.diag(Cn))
    Yw = Y * w[:, None]
    Aw = A * w[:, None]
    gamma = np.ones(n_src)
    Q = np.zeros(n_src)
    mu = None
    for it in range(n_iter):
        G = Aw / np.sqrt(gamma)[None, :]                # A Γ^{-1/2}，(64, n_src)
        K = np.linalg.inv(np.eye(n_ch) + G @ G.T)       # 仅 (64, 64)
        mu = G.T @ (K @ Yw)                             # (n_src, T)  ← Woodbury 等价形式
        new_Q = (mu ** 2).sum(1) / T
        gamma = np.maximum(new_Q, 1e-12)
        if np.max(np.abs(new_Q - Q)) / (np.max(Q) + 1e-30) < tol:
            Q = new_Q
            break
        Q = new_Q
    return Q, mu
