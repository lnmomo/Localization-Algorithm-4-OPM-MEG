# SimNet V2 + OPM-MEG 虚拟数据生成器（完整可运行版）

## 快速开始
解压，进入本目录，Python 3.11/3.12 环境：

```bash
python -m pip install -r requirements.txt
python simulate.py --n 30000 --seed 20261221 --out ai/sim_v2_train_30000.npz
python qc_dataset.py ai/sim_v2_train_30000.npz --report formal_data_qc.json
python run.py --data ai/sim_v2_train_30000.npz --variant v2d --epochs 60 --patience 12 --batch 16 --threads 8 --out formal_v2d
```

有 CUDA 版本 PyTorch 和合适 GPU 时训练命令可加 --device cuda。生成器使用 NumPy，CPU 即可。
不要覆盖已有文件，输出目录需不存在。1000个实际生成的样本已随包提供，可先直接训练或检查。

## 文件
- simulate.py：无需重新构建 BEM，直接读取 ai/assets.npz；混合波形、空间相关噪声、经验谱有色噪声；输出 NPZ、JSON 质控。
- nmm.py：原项目的 Jansen-Rit NMM 波形采样器，仅增加 sigmoid 数值稳定保护。
- qc_dataset.py：重新载入数据，核验形状、全部二值掩膜、面积、面积加权质心、峰值时间、归一化波形及按 BEM 重建的原始 SNR。
- model.py、legacy_model.py：V2-A/B/C/D 与 V1；run.py、run_all.py、infer.py 分别训练、消融和推理。
- ai/assets.npz、parcels.json、parcel_dist_mm.npy、bg_psd.npz、sim_v5_dev.npz、sim_nmm_test.npz：原材料包资产和小样本。无原始 FIF、实测独立协方差、完整导联场原始建模文件。
- ai/sim_v2_generated_1000.npz：本次真实生成的1000例虚拟样本，24.3MB；对应自动 QC JSON 及 independent_qc.json。
- generated_smoke_v2d/、generation_log.txt、training_log.txt：本次实际生成数据的2 epoch训练验证、模型权重、互斥划分等。
- 运行验证报告.md：此次实测结果与研究边界。

## 默认生成参数
64传感器，2398皮层格点，200 Hz，-0.2至0.3秒（右端不含），100时间点；
单个延展激活斑，所有斑内点共享同一带符号时间波形。
点的面积份额来自原 BEM 资产，按局部体积坐标欧氏距离选点，受离散网格限制，目标面积不保证精确命中；实际面积保持在 1–25 cm²，真值由实际点面积计算。
波形：70%高斯包络振荡/30% NMM（随机采样期望比例，实际比例见QC）；NMM 失败默认回退且计数，可用 --strict-nmm 禁止回退。
噪声：40%时序白噪声/60%经验谱有色噪声；二者都用空间相关协方差，白噪声仅指时间方向。颜色谱取原项目 bg_psd.npz 的形状；噪声能量按 -20~10 dB SNR 缩放。当前默认空间协方差由200个原项目仿真开发样本前20时间点估计，并做收缩；**不是直接测量真实磁场的 Cn**。属于基于已有个体导联场的仿真近似。
默认 AMP=1.0957e-7 A·m，取交接文档的历史幅值标定；没有重新使用真实棘波标定。
每次数据使用独立的随机抽样，不使用重复波形库。

## 其他命令
小规模调试：
```bash
python simulate.py --n 1000 --seed 20261222 --out ai/sim_debug.npz
python simulate.py --n 10000 --seed 20261223 --out ai/sim_medium.npz
```
调整波形及噪声：
```bash
python simulate.py --n 30000 --seed 20261224 --wave mixed --nmm-fraction 0.5 --noise mixed --colored-fraction 0.7 --area 1 25 --snr -20 10 --out ai/sim_v2_mixed.npz
```
--wave gauss/nmm/mixed；--noise white/colored/mixed；--amp、--chunk、--shrink、--assets、--dev、--psd 可选参数。
若有已匹配64通道顺序、以 T² 为单位的实测噪声协方差矩阵 NPY（需自行核对通道对应关系），生成和训练都使用：
```bash
python simulate.py --n 30000 --seed 20261225 --noise-cov ai/real_cov.npy --out ai/sim_measured_cov.npz
python run.py --data ai/sim_measured_cov.npz --noise-cov ai/real_cov.npy --variant v2d --epochs 60 --out measured_cov_v2d
```
独立域偏移（与正式训练数据种子不同）：
```bash
python simulate.py --n 2000 --seed 20261226 --wave nmm --strict-nmm --noise colored --out ai/sim_domain_nmm.npz
python run_all.py --data ai/sim_v2_train_30000.npz --external ai/sim_domain_nmm.npz --epochs 60 --seeds 42 43 44 --threads 8 --out formal_ablation
```
重复同样参数、资产、软件版本、随机种子及chunk，应产生相同数组。相同种子不同 n 可能产生共同前缀，**训练集和外部文件务必使用不同生成种子**；不要把1000例调试文件拼入正式30000例。文件不同不等于真实独立受试者；域偏移数据仍是同一被试的仿真。
100000例也可指定 --n 100000。临时磁盘及压缩文件需要数GB；训练加载整份数组，内存需额外预留。30000例预计约730MB压缩文件，实际大小随噪声而变；100000例约2.4GB。正式训练耗时取决于计算资源。

## 数据与标签
X：(N,64,100)，Tesla；P：(N,2398) 二值；W：(N,100) 归一化带符号；centroid：(N,3) mm；area_cm2、latency_s、snr_db：(N,)。
额外 target_area_cm2、source_seed、wave_type、noise_type、meta 安全JSON标注，应保留以追溯。meta 含资产哈希和 AMP。run.py 对新格式自动核对导联场哈希与 AMP；旧格式继续使用交接默认AMP，可手工指定。
原始 SNR 按整段未去训练基线信号算，训练时去前20%均值，二者定义不同。质控验证数值一致性，不证明生理真实性。

## 模型与论文评价
V1（415267参数），V2-A（994020）、V2-B（1299808）、V2-C/D（1478048）。V2-D 为候选，非已证明最佳。4个残差 TCN、物理投影、空间区域与波形解耦，名义无噪正向重建约束。
V2-B 同时调整输出和监督损失，属于联合消融。正式实验使用同一数据、同一划分、多个初始化种子，避免以测试结果反复选择模型。
默认数据划分70/10/10/10：30000例对应21000训练/3000验证/3000保形校准/3000独立测试。每个划分索引保存，阈值仅在验证集确定。若数据按来源或事件重复增强，必须另做分组划分。
本版本仅支持单源共享波形、无传感器真实姿态扰动、无皮层网格 GNN；不生成多源独立时间过程，不能宣称真实临床验证。
真实数据推理要求与个体 BEM 坐标、方向、通道顺序完全匹配：

```bash
python infer.py --checkpoint formal_v2d/best.pt --input real_aligned_tesla.npy --out inference_result --confirm-alignment
```

推理输入 NPY (events,64,100)，Tesla，200 Hz，[-0.2,0.3)。不自动读取 FIF/重采样/对齐；保形半径不保证真实域覆盖。研究用途，不能用于临床决策。
