# -*- coding: utf-8 -*-
"""
prep_all.py —— 批量预处理（多被试）
====================================
读 subjects.yaml 的全部被试，逐个调用 prep_site.py；单个失败不影响其余。
支持 --subjects 指定被试、--stages 指定阶段，按配置顺序执行。

用法：
    python -m opm_meg.data.site.prep_all --list
    python -m opm_meg.data.site.prep_all                       # 跑所有人所有就绪阶段
    python -m opm_meg.data.site.prep_all --subjects A,B --stages p4,p5
"""
import os
import sys
import json
import time
import argparse
import subprocess

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

from opm_meg.paths import RUNS
from .subject_config import load_subjects
PY = sys.executable


def subjects():
    return list(load_subjects())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--subjects", default=None, help="逗号分隔")
    ap.add_argument("--stages", default=None, help="逗号分隔，如 p3,p4,p5")
    ap.add_argument("--summary", type=str, default=str(RUNS / "site-preprocessing" / "batch_summary.json"))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    known = subjects()
    subs = [s.strip() for s in args.subjects.split(",") if s.strip()] if args.subjects else known
    if not subs or set(subs) - set(known):
        ap.error("请提供配置中存在的被试")

    if args.list:
        for s in subs:
            print(s)
        return 0

    print("=" * 60)
    print("批量预处理：%d 个被试" % len(subs))
    print("=" * 60)
    t0 = time.time()
    summary = []
    for i, subj in enumerate(subs, 1):
        print("\n[%d/%d] %s" % (i, len(subs), subj))
        cmd = [PY, "-u", "-m", f"{__package__}.prep_site", "--subject", subj]
        if args.stages:
            cmd += ["--only", args.stages]
        if args.force:
            cmd += ["--force"]
        t = time.time()
        r = subprocess.run(cmd)
        summary.append((subj, r.returncode, round(time.time() - t, 1)))
        print("  -> %s（%.1f s）" % ("成功" if r.returncode == 0 else "失败 rc=%d" % r.returncode,
                                     time.time() - t))

    print("\n" + "=" * 60)
    print("汇总")
    print("=" * 60)
    for subj, rc, sec in summary:
        print("  %-16s %-6s %8.1f s" % (subj, "OK" if rc == 0 else "FAIL", sec))
    ok = sum(1 for _, rc, _ in summary if rc == 0)
    print("\n成功 %d / %d，总耗时 %.1f min" % (ok, len(summary), (time.time() - t0) / 60))
    summary_path = os.path.abspath(args.summary)
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump([{"subject": s, "rc": rc, "seconds": sec} for s, rc, sec in summary],
                  f, ensure_ascii=False, indent=2)
    return 0 if ok == len(summary) else 1


if __name__ == "__main__":
    sys.exit(main())
