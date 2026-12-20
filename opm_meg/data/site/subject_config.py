# -*- coding: utf-8 -*-
"""
subject_config.py —— 被试配置读取（所有 step*.py 共用）
============================================================
subjects.yaml 是唯一入口；本模块把「被试名 → 路径」解析出来，并提供：
    CFG = get_config()                 # 自动识别 --subject / 环境变量 SUBJECT_ID
    CFG.path("raw")                    # 绝对路径
    CFG.out("spike_epochs")            # 被试目录下子目录（自动创建）
    CFG.stem                           # 被试名（用于输出文件命名）

命令行单独检查：
    python -m opm_meg.data.site.subject_config --subject example
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
def config_path():
    return os.path.abspath(os.environ.get("OPM_SITE_CONFIG", os.path.join(HERE, "subjects.yaml")))
DEFAULT_SUBJECT = "example"


def load_subjects():
    try:
        import yaml
    except Exception as e:  # pragma: no cover
        raise RuntimeError("需要 pyyaml: %s" % e)
    path = config_path()
    if not os.path.isfile(path):
        raise SystemExit(f"Missing site config: {path}. Copy examples/site_subjects.example.yaml and set OPM_SITE_CONFIG.")
    with open(path, encoding="utf-8") as f:
        return (yaml.safe_load(f) or {}).get("subjects") or {}


def pop_subject(argv):
    """从 argv 中摘掉 --subject X / --subject=X，返回 (subject, 新 argv)。"""
    out, subj, i = [], None, 0
    while i < len(argv):
        a = argv[i]
        if a == "--subject":
            if i + 1 >= len(argv):
                raise SystemExit("--subject 需要参数")
            subj = argv[i + 1]
            i += 2
            continue
        if a.startswith("--subject="):
            subj = a.split("=", 1)[1]
            i += 1
            continue
        out.append(a)
        i += 1
    return subj, out


DEFAULTS = {
    "preprocessed": "%(stem)s_preprocessed_raw.fif",
    "trans": "coreg/%(stem)s-trans.fif",
    "forward": "forward/%(stem)s_fwd_mne.fif",
    "epochs": "spike_epochs/%(stem)s_spikes-epo.fif",
    "noise_cov": "spike_epochs/noise/noise_cov-baseline-shrunk.fif",
    "reference": "spike_epochs/%(stem)s-reference.csv",
}


class Config:
    def __init__(self, name, data, root):
        self.name = name
        self.data = data or {}
        self.root = root
        self.dir = os.path.normpath(os.path.join(root, self.data.get("dir", ".")))
        _sd = self.data.get("subjects_dir", ".")
        self.subjects_dir = _sd if os.path.isabs(_sd) else os.path.normpath(os.path.join(self.dir, _sd))

    @property
    def stem(self):
        return self.name

    def path(self, key, default=None):
        rel = self.data.get(key, default)
        if rel is None and key in DEFAULTS:
            rel = DEFAULTS[key] % {"stem": self.name}
        if rel is None and key == "bem_sol":
            return os.path.join(self.subjects_dir, self.data.get("mri_subject", "subject-mri"),
                                "bem", "%s-bem-sol.fif" % self.name)
        if rel is None and key == "raw":
            rel = "%s.fif" % self.name
        if rel is None:
            raise KeyError("subjects.yaml[%s] 缺少字段 %s" % (self.name, key))
        if os.path.isabs(rel):
            return rel
        # dir 已含被试目录；若路径本身带子目录则拼在 dir 下
        return os.path.normpath(os.path.join(self.dir, rel))

    def out(self, *parts):
        p = os.path.join(self.dir, *parts)
        os.makedirs(p, exist_ok=True)
        return p

    def opt(self, key, default=None):
        return self.data.get(key, default)

    def events(self):
        return list(self.data.get("events") or [])


def get_config(argv=None):
    argv = list(sys.argv if argv is None else argv)
    subj, _ = pop_subject(argv)
    name = subj or os.environ.get("SUBJECT_ID") or DEFAULT_SUBJECT
    subs = load_subjects()
    if name not in subs:
        raise SystemExit("subjects.yaml 中没有被试 %s（可用：%s）" % (name, ",".join(subs)))
    return Config(name, subs[name], os.path.dirname(config_path()))


def main():
    cfg = get_config()
    print("被试:", cfg.name)
    print("目录:", cfg.dir)
    print("事件:", ",".join(cfg.events()) or "—")
    for k in ("raw", "preprocessed", "trans", "forward", "epochs", "noise_cov",
              "ecd", "assets", "reference"):
        try:
            p = cfg.path(k)
        except KeyError:
            print("  %-12s <未配置>" % k)
            continue
        print("  %-12s %s  %s" % (k, "OK " if os.path.exists(p) else "缺失", p))


if __name__ == "__main__":
    main()
