# 新病例预处理

仓库有两个预处理入口。选用哪一个取决于要复现哪套实验。

| 场景 | 入口 |
| --- | --- |
| 重建现有三病例 OPM/SQUID 实验 | 按[三病例复现说明](reproduction.md#三病例主实验)准备交接 |
| 处理一份新的 OPM FIF，生成独立的 BEM 工作流产物 | `python -m opm_meg.data.site.prep_site` |
| 按相同规则批量处理多个新病例 | `python -m opm_meg.data.site.prep_all` |

新病例流程使用连续波形清洗、模板三层 BEM 和体网格。三病例主实验有固定的事件分段、球形前向和皮层源空间约定。两套流程的产物格式和参数不同。

## 新病例怎么跑

在仓库根目录使用已建立的 Python 3.11 虚拟环境。以下命令创建本地配置，编辑配置后再运行。

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-site.txt
New-Item -ItemType Directory -Path data -Force | Out-Null
Copy-Item examples/site_subjects.example.yaml data/site-subjects.yaml
$env:OPM_SITE_CONFIG = (Resolve-Path data/site-subjects.yaml).Path
.\.venv\Scripts\python.exe -m opm_meg.data.site.prep_site --subject example --list
.\.venv\Scripts\python.exe -m opm_meg.data.site.prep_site --subject example
```

`dir` 相对于配置文件的位置。其余相对路径以该受试者目录为基准。FIF 需包含本批记录的通道几何，配准还需数字化头点。事件表放在病例目录，命名为 `events_<case>.csv` 或 `events.csv`，列为 `name,onset_s`。时间以记录起点为零，单位为秒。也支持读取 FIF 已有事件注解，可在配置中用 `events` 选定注解名称。

| 阶段 | 输入 | 主要输出 |
| --- | --- | --- |
| p1 清洗 | 原始 FIF | 带通、陷波、坏道检测、可选心电 ICA、降采样后的连续 FIF |
| p2 分段 | 清洗波形、事件时间 | 基线校正后的棘波 epochs FIF |
| p3 配准 | FIF 头点、本地 FreeSurfer 受试者目录 | 刚体 head → MRI 变换、配准残差 |
| p4 头模型 | 受试者和 fsaverage 的 MRI、Talairach 变换，及模板三层表面 | 模板仿射变形得到的三层 BEM 解 |
| p5 前向 | FIF 通道、配准变换和 BEM | 体网格导联场 FIF 和 NPZ |
| p6 噪声 | 连续清洗波形、事件时间 | 排除棘波窗口后估计的收缩协方差 |
| p7 质控 | 已生成的阶段产物 | 数据、事件、配准、导联场和噪声质控 JSON |

p3、p4 会在工作用 FreeSurfer 目录中写表面文件。为该流程提供可写的本地副本。p4 需要 `fsaverage` 目录内的 `mri/brainmask.mgz`、Talairach 变换和 `bem/{inner_skull,outer_skull,outer_skin}.surf`。已有核验过的配准和 BEM 解时，可以配置 `trans` 和 `bem_sol`，运行时会复用已有文件。已有 MRI 表面 RAS 坐标系下的头皮表面时可配置 `scalp_surface`，否则从 T1 生成。已有 MRI 解剖标志点文件时可配置 `mri_fiducials`，否则使用模板估计点。配准残差可帮助检查贴合程度，需结合传感器位置、解剖标志点和变换方向核对。

用 `--only p1,p2,p6,p7` 可先跑信号和质控阶段，几何材料待补时质控会提示。用 `--from p4` 可从指定阶段继续。默认使用已生成的文件，改过输入或参数后，使用新工作目录或对需要更新的阶段加 `--force`。日志在病例的 `prep/logs/`；批处理汇总默认在 `runs/site-preprocessing/`。

## 合成验证

```powershell
.\.venv\Scripts\python.exe -m examples.synthetic_site_smoke
```

验证在临时目录生成 64 通道信号和事件标签，检查 50 Hz 陷波、分段时间、协方差通道顺序、质控和批跑入口。配准、BEM 和导联场阶段使用带几何信息的输入另行核验。
