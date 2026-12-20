# 安装与复现

以下命令从仓库根目录运行。项目原环境为 Windows、Python 3.11 和 CPU 版 PyTorch。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m examples.synthetic_smoke
```

自检构造一个已知位置的虚拟源，经过前向投影、最小范数逆解和评分，并验证 SimNet 的推理输出尺寸。自检用于确认代码入口与依赖可用。

## 固定方向仿真基准

在 `data/assets/` 准备项目对应的资产 `assets.npz`、`parcels.json` 和 `parcel_dist_mm.npy`。前者至少包含 `xyz_mm`、`share_cm2`、`L` 和训练用的 `parcel_label`，此基准的 `L` 为 64 × 2398。

```powershell
.\scripts\run_source_benchmark.ps1
```

脚本生成独立训练池，按三个随机种子训练 EMD 开关两臂，跑共同的测试集并写入 `runs/`。已有六份匹配权重时，可使用 `python -m opm_meg.evaluation.benchmark_sources --weights-dir <目录>`。权重目录内采用 `off-s0/best.pt` 至 `on-s2/best.pt` 的命名。

## 三病例主实验

`run_patient_benchmark.ps1` 的输入是一份完成事件分段和候选配准的本地交接运行目录。使用 `-InputRun` 指定。交接目录内需要下列内容。

| 路径 | 内容 |
| --- | --- |
| `opm-input/<case>/` | `opm-spike-epo.fif` 与 `noise-qc/opm-baseline-cov.fif` |
| `coreg-python-batch/<case>/` | 各设备的候选变换、配准统计及本机 MRI 路径 |
| `reproduced/squid_dipoles.csv` | SQUID 拟合点、坐标空间及拟合信息 |

```powershell
.\scripts\run_patient_benchmark.ps1 -InputRun 'D:\path\to\prepared-run' -RunName patient-replay
```

主实验重建 OPM 导联场和仿真训练／测试资产，训练六份病例级权重，运行经典定位和 SimNet，生成 `runs/patient-replay/delivery/` 内的表与图。逐步日志在 `logs/`。归档复核模式 `-UseArchivedWeights` 还要求原始指纹清单及本机六份归档权重，文件布局见 `opm_meg/evaluation/verify_patient_checkpoint_inputs.py`。

从原始授权资料准备交接时，可以用下列模块的 `--help` 查看参数。按病例核对文件、坐标系和事件时轴，再执行。

| 阶段 | Python 模块 |
| --- | --- |
| 核对 FIF、SQUID EVL、BDIP 导出与 OPM 文本标记 | `opm_meg.data.audit_squid_handoff` |
| OPM 事件分段和噪声协方差 | `opm_meg.data.prepare_opm_handoff`、`opm_meg.data.estimate_opm_noise` |
| 每例各设备到共享 MRI 的候选配准 | `opm_meg.data.run_handoff_coreg`、`opm_meg.data.estimate_opm_coreg` |
| 可选的 SQUID 偶极子重新拟合 | `opm_meg.localization.refit_squid_dipoles` |

病例批处理及部分补充实验沿用项目的病例编号和归档结构。迁移到新队列时需根据新的交接文件调整脚本中的病例列表与解析规则。

## 早期大样本仿真

`legacy/step20_ai_assets.py` 和 `legacy/step21_build_parcels.py` 生成早期仿真资产。将 `legacy/subjects.example.yaml` 复制为 `legacy/subjects.yaml`，按本地授权资料填写路径。在准备好前向、皮层分区及噪声数据后，可运行 `python legacy/step22_simulator.py --subject example 30000 sim_30k.npz` 生成 30,000 条仿真样本。文件写在该配置所指的 `ai/` 目录。此入口和三病例主实验的仿真池各自独立。
