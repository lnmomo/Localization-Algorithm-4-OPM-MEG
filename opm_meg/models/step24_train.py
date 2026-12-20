# -*- coding: utf-8 -*-
"""
step24 —— 训练脚本
============================================================
支持两种实验臂，用于验证三个创新点：

  基线臂  --emd 0 --multitask 0   只做逐点 MSE（对应 DeepSIF 原版训练目标）
  改进臂  --emd 1 --multitask 1   MSE + λ·EMD，四输出头

用法示例
  python step24_train.py --name base --emd 0 --multitask 0 --epochs 30
  python step24_train.py --name impt --emd 1 --multitask 1 --epochs 30
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from opm_meg.models.step23_model import (AREA_SCALE, CENTROID_SCALE, LATENCY_SCALE, X_SCALE,
                          MultiTaskLoss, SimNet, count_params, log_sinkhorn,
                          peak_centroid_mm, soft_area_cm2, spatial_marginal)

from opm_meg.paths import ASSET_DIR, PROJECT_ROOT as BASE


# ============================================================
def load_data(path, n_train, n_val, n_test, seed):
    """
    把 npz 一次性读进内存。

    注意：np.load 返回的 NpzFile 是惰性的，每次 z["X"] 都会重新解压整个成员
    （X 有 768 MB），若在 batch 循环里反复访问会让每个 batch 耗时十几秒。
    必须先 materialize 成普通数组。
    """
    with np.load(path, allow_pickle=False) as f:
        z = {k: f[k] for k in f.files if k != "meta"}
    N = len(z["X"])
    if min(n_train, n_val, n_test) < 1 or n_train + n_val + n_test > N:
        raise ValueError(f"训练、验证和测试均需非空，总数不能超过 {N}")
    rng = np.random.default_rng(seed)
    idx = rng.permutation(N)
    tr, va = idx[:n_train], idx[n_train:n_train + n_val]
    te = idx[n_train + n_val:n_train + n_val + n_test]
    mem = sum(v.nbytes for v in z.values() if isinstance(v, np.ndarray)) / 1e9
    print("[数据] %s  总 %d → 训练 %d / 验证 %d / 测试 %d（已载入内存 %.2f GB）"
          % (path.name, N, len(tr), len(va), len(te), mem))
    return z, tr, va, te


def make_batch(z, idx, device):
    """把索引批变成模型输入与真值字典。

    与真实棘波推理（step25 load_real_spikes）保持同一基线口径：
    用时间窗前 20% 的均值做基线校正。仿真源波形本身已去直流，
    这里再逐样本去均值，保证训练/仿真测试/真实推理三处一致。
    """
    X = torch.from_numpy(z["X"][idx]).float() / X_SCALE          # (B, 64, T)
    nb = max(1, X.shape[-1] // 5)
    X = X - X[:, :, :nb].mean(dim=-1, keepdim=True)
    P = torch.from_numpy(z["P"][idx]).float()                    # (B, n_src)
    W = torch.from_numpy(z["W"][idx]).float()                    # (B, T)
    dist = P.unsqueeze(2) * W.unsqueeze(1)                       # (B, n_src, T)
    cen = torch.from_numpy(z["centroid"][idx]).float() / CENTROID_SCALE
    area = torch.from_numpy(z["area_cm2"][idx]).float()
    area_log = torch.log(area.clamp(min=1e-3))
    lat = torch.from_numpy(z["latency_s"][idx]).float() * LATENCY_SCALE
    return (X, dict(dist=dist, centroid=cen,
                    area=area_log.unsqueeze(1), latency=lat.unsqueeze(1)))


# ============================================================
@torch.no_grad()
def evaluate(model, lossfn, z, idx, xyz, share, agg, C, device, bs=32):
    model.eval()
    tot = {k: 0.0 for k in ("total", "dist", "centroid", "area", "latency", "emd")}
    nb = 0
    peak_err, cen_err, area_err, cen_peakerr = [], [], [], []
    map_areas, true_areas, label_cen_err = [], [], []
    for s in range(0, len(idx), bs):
        bi = idx[s:s + bs]
        X, truth = make_batch(z, bi, device)
        out = model(X)
        _, parts = lossfn(out, truth)
        for k in tot:
            if k in parts:
                tot[k] += float(parts[k])
        nb += 1
        # 物理量误差
        xyz_t = torch.from_numpy(xyz).float()
        share_t = torch.from_numpy(share).float()
        peak, cen, m = peak_centroid_mm(out["dist"], xyz_t)
        pk_true, cen_true, m_true = peak_centroid_mm(truth["dist"], xyz_t)
        peak_err.append(torch.linalg.norm(peak - pk_true, dim=1))
        cen_err.append(torch.linalg.norm(cen - cen_true, dim=1))
        a_pred = soft_area_cm2(m, share_t)
        a_true = torch.from_numpy(z["area_cm2"][bi]).float()
        map_areas.append(a_pred)
        true_areas.append(a_true)
        label_cen = torch.from_numpy(z["centroid"][bi]).float()
        label_cen_err.append(torch.linalg.norm(cen - label_cen, dim=1))
        area_err.append((a_pred - a_true).abs())
        cen_peakerr.append(torch.linalg.norm(cen - pk_true, dim=1))
    cat = lambda L: torch.cat(L).numpy()
    return (dict((k, v / max(nb, 1)) for k, v in tot.items()),
            dict(peak_err_mm=float(np.median(cat(peak_err))),
                 centroid_err_mm=float(np.median(cat(cen_err))),
                 map_centroid_to_label_mm=float(np.median(cat(label_cen_err))),
                 predicted_map_area_median_cm2=float(np.median(cat(map_areas))),
                 true_area_median_cm2=float(np.median(cat(true_areas))),
                 area_err_cm2=float(np.median(cat(area_err))),
                 centroid_to_truepeak_mm=float(np.median(cat(cen_peakerr)))))


# ============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default=None)
    ap.add_argument("--assets-dir", type=Path, default=ASSET_DIR)
    ap.add_argument("--data", default="sim_v5_dev.npz")
    ap.add_argument("--n_train", type=int, default=140)
    ap.add_argument("--n_val", type=int, default=30)
    ap.add_argument("--n_test", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split-seed", type=int, default=None,
                    help="Use a fixed data split while varying model initialization and batch order")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--emd", type=int, choices=(0, 1), default=0)
    ap.add_argument("--lam_emd", type=float, default=0.05)
    ap.add_argument("--selection", choices=("training-loss", "shared-loss"), default="training-loss",
                    help="shared-loss omits EMD from checkpoint selection only")
    ap.add_argument("--multitask", type=int, choices=(0, 1), default=1)
    ap.add_argument("--w_area_map", type=float, default=0.0,
                    help="从分布图直接监督延展的权重（抑制 EMD 的扩散倾向）")
    ap.add_argument("--emd_iter", type=int, default=20, help="Sinkhorn 迭代次数")
    ap.add_argument("--n_feat", type=int, default=96)
    ap.add_argument("--n_conv", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    if min(args.epochs, args.bs, args.threads) < 1:
        ap.error("epochs、bs 和 threads 必须为正整数")
    if args.name and (Path(args.name).name != args.name or args.name in {".", ".."}):
        ap.error("name 必须是单个目录名")
    if args.name is None:
        from datetime import datetime
        args.name = datetime.now().strftime("demo-%Y%m%d-%H%M%S-%f")
    asset_dir = args.assets_dir.resolve()
    args.assets_dir = str(asset_dir)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    run_dir = Path(BASE) / "runs" / args.name
    run_dir.mkdir(parents=True, exist_ok=False)
    logf = open(os.path.join(run_dir, "log.txt"), "w", encoding="utf-8")

    def log(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    log("=" * 78)
    log("训练:", args.name, "| EMD:", args.emd, "| 多任务:", args.multitask)
    log("=" * 78)

    # ---- 资产 ----
    with np.load(asset_dir / "assets.npz") as A:
        xyz, share, parcel_labels = A["xyz_mm"], A["share_cm2"], A["parcel_label"]
    n_src = len(xyz)
    with (asset_dir / "parcels.json").open(encoding="utf-8") as f:
        pj = json.load(f)
    n_parcel = len(pj["labels"])
    D_parcel = np.load(asset_dir / "parcel_dist_mm.npy").astype(np.float32)
    # EMD 代价矩阵归一化：除以参考距离，使 EMD 成为无量纲量，便于与 MSE 配平
    D_REF_MM = 60.0
    D_parcel = D_parcel / D_REF_MM
    # 分区聚合矩阵
    lab2i = {l: i for i, l in enumerate(pj["labels"])}
    agg = np.zeros((n_parcel, n_src), dtype=np.float32)
    for i, l in enumerate(parcel_labels):
        agg[lab2i[l], i] = 1.0
    agg_t = torch.from_numpy(agg)
    C_t = torch.from_numpy(D_parcel)
    log("[资产] n_src=%d  n_parcel=%d  平均每分区 %.1f 个点；EMD 代价已除以 %.0f mm 归一化"
        % (n_src, n_parcel, agg.sum(1).mean(), D_REF_MM))

    # ---- 数据 ----
    data_path = asset_dir / args.data
    split_seed = args.seed if args.split_seed is None else args.split_seed
    z, tr, va, test = load_data(data_path, args.n_train, args.n_val, args.n_test, split_seed)
    if z["X"].shape[1:] != (64, 100) or z["P"].shape[1:] != (n_src,):
        raise ValueError("样本必须是 64×100 的波形，源标签数量须与资产一致")
    split = {key: value.tolist() for key, value in
             (("train", tr), ("validation", va), ("test", test))}
    (run_dir / "split.json").write_text(
        json.dumps(split, indent=2), encoding="utf-8")
    log("[数据] 输入尺度 X/%g ；面积用 log 空间回归" % X_SCALE)

    # ---- 模型 ----
    model = SimNet(n_ch=64, n_src=n_src, n_feat=args.n_feat,
                   n_conv=args.n_conv, n_parcel=n_parcel, dropout=args.dropout)
    log("[模型] 可训练参数 %.3f M" % (count_params(model) / 1e6))

    lossfn = MultiTaskLoss(
        lam_emd=args.lam_emd if args.emd else 0.0,
        w_centroid=1.0 if args.multitask else 0.0,
        w_area=1.0 if args.multitask else 0.0,
        w_latency=0.5 if args.multitask else 0.0,
        w_area_map=args.w_area_map,
        agg=agg_t, share=torch.from_numpy(share), C=C_t,
        eps=0.05, n_iter=args.emd_iter)
    log("[损失] λ_emd=%.3f  w_area_map=%.3f  四头权重=%s  EMD 迭代=%d"
        % (args.lam_emd if args.emd else 0.0, args.w_area_map,
           "1.0/1.0/0.5" if args.multitask else "0/0/0", args.emd_iter))
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    log("\n%-6s %-10s %-9s %-9s %-9s | %-9s %-9s %-9s" %
        ("epoch", "train", "val", "peak_mm", "cen_mm", "area_cm2", "emd_val", "用时s"))
    hist = []
    best = None
    best_epoch = None
    t0 = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        model.train()
        te = time.time()
        rng = np.random.default_rng([args.seed, ep])
        order = rng.permutation(tr)
        run, nb, step_parts = 0.0, 0, {}
        for s in range(0, len(order), args.bs):
            bi = order[s:s + args.bs]
            X, truth = make_batch(z, bi, "cpu")
            out = model(X)
            loss, parts = lossfn(out, truth)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            run += loss.detach().item()
            for k, v in parts.items():
                step_parts[k] = step_parts.get(k, 0.0) + float(v.detach())
            nb += 1
        sched.step()
        tr_loss = run / max(nb, 1)

        vl, vm = evaluate(model, lossfn, z, va, xyz, share, agg, C_t, "cpu", args.bs * 2)
        log("%-6d %-10.4f %-9.4f %-9.2f %-9.2f | %-9.2f %-9.4f %-9.1f"
            % (ep, tr_loss, vl["total"], vm["peak_err_mm"], vm["centroid_err_mm"],
               vm["area_err_cm2"], vl.get("emd", 0.0), time.time() - te))
        log("       分量: dist=%.5f emd=%.5f centroid=%.5f area=%.5f latency=%.5f"
            % (step_parts.get("dist", 0) / max(nb, 1), step_parts.get("emd", 0) / max(nb, 1),
               step_parts.get("centroid", 0) / max(nb, 1), step_parts.get("area", 0) / max(nb, 1),
               step_parts.get("latency", 0) / max(nb, 1)))
        selection_score = vl["total"]
        if args.selection == "shared-loss" and args.emd:
            selection_score -= args.lam_emd * vl["emd"]
        hist.append(dict(epoch=ep, train=tr_loss, selection_score=selection_score, **vl, **vm))
        if best is None or selection_score < best:
            best = selection_score
            best_epoch = ep
            torch.save(dict(model=model.state_dict(), args=vars(args),
                            n_src=n_src, n_parcel=n_parcel, best_epoch=best_epoch),
                       os.path.join(run_dir, "best.pt"))

    train_val_seconds = time.perf_counter() - t0
    log("\n训练和验证用时 %.3f 秒；选模规则 %s，第 %d 轮，评分 %.4f"
        % (train_val_seconds, args.selection, best_epoch, best))
    with open(os.path.join(run_dir, "history.json"), "w", encoding="utf-8") as f:
        json.dump(dict(args=vars(args), hist=hist, best=best, best_epoch=best_epoch),
                  f, ensure_ascii=False, indent=1)
    checkpoint = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    test_loss, test_metrics = evaluate(
        model, lossfn, z, test, xyz, share, agg, C_t, "cpu", args.bs)
    result = dict(n_test=len(test), loss=test_loss["total"],
                  emd_loss=test_loss["emd"], train_val_seconds=train_val_seconds,
                  **test_metrics)
    if not all(np.isfinite(value) for value in result.values()):
        raise RuntimeError("留出测试产生非有限数值")
    (run_dir / "test_result.json").write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    log("[测试] 已重载 best.pt；留出样本数", len(test), "损失", "%.4f" % result["loss"])
    log("结果已保存:", run_dir)
    logf.close()


if __name__ == "__main__":
    main()
