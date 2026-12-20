# -*- coding: utf-8 -*-
"""
prep_site.py —— 院内预处理编排器（单被试）
============================================
把预处理拆成可断点续跑的阶段，每阶段一个子进程、独立日志、独立状态：

    p3 配准      -> coreg/<stem>-trans.fif
    p4 BEM       -> <mri_subject>/bem/<stem>-bem-sol.fif
    p5 导联场    -> forward/<stem>_fwd_mne.fif
    p6 噪声协方差 -> spike_epochs/noise/noise_cov-baseline-shrunk.fif
    p7 QC        -> prep/qc_<stem>.json
    p1 清洗      -> <stem>_clean_raw.fif
    p2 分段      -> spike_epochs/<stem>_spikes-epo.fif

用法：
    python -m opm_meg.data.site.prep_site --subject example --list
    python -m opm_meg.data.site.prep_site --subject example                 # 跑全部就绪阶段，自动跳过已完成
    python -m opm_meg.data.site.prep_site --subject example --only p5 --force
    python -m opm_meg.data.site.prep_site --subject example --from p4
"""
import os
import sys
import json
import time
import argparse
import subprocess

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

os.environ.setdefault("PYTHONIOENCODING", "utf-8")

from .subject_config import get_config

PY = sys.executable

# 顺序即默认执行顺序；require 表示依赖的前置阶段
STAGES = [
    ("p1", "清洗（滤波/坏道/降采样）", "p1_clean", "clean_raw", []),
    ("p2", "分段（事件→epoch）", "p2_epochs", "epochs", ["p1"]),
    ("p3", "配准 trans", "step7_coreg", "trans", []),
    ("p4", "三层 BEM（模板形变）", "step31_template_bem", "bem_sol", []),
    ("p5", "导联场（MNE，BEM 直算）", "p5_forward", "fwd_mne", ["p3", "p4"]),
    ("p6", "噪声协方差", "p6_noisecov", "noise_cov", ["p1"]),
    ("p7", "QC 汇总", "p7_qc", "qc", []),
]


def done_path(cfg, key):
    stem = cfg.stem
    if key == "fwd_mne":
        return os.path.join(cfg.dir, "forward", "%s_fwd_mne.fif" % stem)
    if key == "qc":
        return os.path.join(cfg.dir, "prep", "qc_%s.json" % stem)
    if key == "clean_raw":
        return os.path.join(cfg.dir, "%s_clean_raw.fif" % stem)
    if key == "epochs":
        return os.path.join(cfg.dir, "spike_epochs", "%s_spikes-epo.fif" % stem)
    try:
        return cfg.path(key)
    except Exception:
        return None


def load_state(cfg):
    p = os.path.join(cfg.dir, "prep", "state_%s.json" % cfg.stem)
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_state(cfg, state):
    d = os.path.join(cfg.dir, "prep")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "state_%s.json" % cfg.stem), "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def stage_status(cfg, sid, *, force=False):
    """返回 (ready, done, reason)"""
    stage = [s for s in STAGES if s[0] == sid][0]
    _, _, _, key, reqs = stage
    p = done_path(cfg, key)
    done = bool(p and os.path.isfile(p))
    if done and not force:
        return True, True, ""
    for r in reqs:
        rd = done_path(cfg, [s for s in STAGES if s[0] == r][0][3])
        if not rd or not os.path.isfile(rd):
            return False, False, "前置 %s 未完成" % r
    return True, done, ""


def run_stage(cfg, sid, force=False):
    stage = [s for s in STAGES if s[0] == sid][0]
    _, name, module, key, _ = stage
    ready, done, reason = stage_status(cfg, sid, force=force)
    if not ready:
        print("  [跳过] %s %s：%s" % (sid, name, reason))
        return 2
    if done and not force:
        print("  [已完成] %s %s" % (sid, name))
        return 0
    log_dir = os.path.join(cfg.dir, "prep", "logs")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, "%s_%s.log" % (cfg.stem, sid))
    cmd = [PY, "-u", "-m", f"{__package__}.{module}", "--subject", cfg.stem]
    if sid == "p5":
        cmd += ["--jobs", "1"]
    if force and sid in {"p1", "p2", "p5", "p6"}:
        cmd += ["--force"]
    print("  [运行] %s %s …（日志 %s）" % (sid, name, log_path))
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8", errors="replace") as lf:
        proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT,
                              env=dict(os.environ, SUBJECT_ID=cfg.stem))
    rc = proc.returncode
    expected = done_path(cfg, key)
    if rc == 0 and (not expected or not os.path.isfile(expected)):
        print(f"  [失败] {sid} 未生成预期产物 {expected}")
        rc = 1
    dt = time.time() - t0
    tail = ""
    with open(log_path, encoding="utf-8", errors="replace") as lf:
        lines = lf.readlines()
        tail = "".join(lines[-6:]).strip()
    st = load_state(cfg)
    st[sid] = {"status": "ok" if rc == 0 else "fail",
               "seconds": round(dt, 1), "returncode": rc,
               "when": time.strftime("%Y-%m-%dT%H:%M:%S")}
    save_state(cfg, st)
    if rc != 0:
        print("  [失败] %s 返回 %d，%.1f s" % (sid, rc, dt))
        if tail:
            print("         " + tail.replace("\n", "\n         "))
        return rc
    print("  [完成] %s %.1f s" % (sid, dt))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", default=None)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--only", default=None, help="逗号分隔，如 p4,p5")
    ap.add_argument("--from", dest="from_stage", default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.subject:
        os.environ["SUBJECT_ID"] = args.subject
    cfg = get_config()

    if args.list:
        st = load_state(cfg)
        print("被试 %s（%s）" % (cfg.stem, cfg.dir))
        print("%-4s %-28s %-8s %-8s %s" % ("阶段", "名称", "就绪", "完成", "上次"))
        for s in STAGES:
            ready, done, _ = stage_status(cfg, s[0])
            rec = st.get(s[0], {})
            print("%-4s %-28s %-8s %-8s %s" % (
                s[0], s[1], "是" if ready else "否", "是" if done else "否",
                rec.get("when", "-") + (" %ss" % rec["seconds"] if rec else "")))
        return 0

    ids = [s[0] for s in STAGES]
    if args.only:
        ids = [x.strip() for x in args.only.split(",") if x.strip()]
    elif args.from_stage:
        if args.from_stage not in ids:
            ap.error(f"未知阶段 {args.from_stage}")
        ids = ids[ids.index(args.from_stage):]
    unknown = set(ids) - {stage[0] for stage in STAGES}
    if unknown:
        ap.error(f"未知阶段 {', '.join(sorted(unknown))}")

    print("=" * 60)
    print("预处理 · %s（%s）" % (cfg.stem, cfg.dir))
    print("=" * 60)
    rc = 0
    for sid in ids:
        r = run_stage(cfg, sid, force=args.force)
        if r != 0:
            rc = r
            print("\n[中断] 阶段 %s 失败；修复后可用 --from %s 继续" % (sid, sid))
            break
    print("\n状态文件：%s" % os.path.join(cfg.dir, "prep", "state_%s.json" % cfg.stem))
    return rc


if __name__ == "__main__":
    sys.exit(main())
