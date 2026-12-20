# 复跑所需的本地文件

| 目标 | 需要准备的文件 | 放置位置 |
| --- | --- | --- |
| 代码自检 | 无外部数据 | 运行 `examples.synthetic_smoke` 或 `examples.synthetic_site_smoke` |
| 固定方向仿真基准 | `assets.npz`、`parcels.json`、`parcel_dist_mm.npy` | 仓库本地的 `data/assets/`。团队旧材料包的 `code/ai/` 中有该组资产 |
| 从原始资料重建三病例交接 | OPM FIF 和各自事件标记、SQUID FIF／EVL／BDIP、每名受试者共享的一份 FreeSurfer MRI | 团队授权存储。SQUID 部分记录可能需要先解包 |
| 从已备好的交接复跑三病例 | OPM 分段、基线噪声协方差、两个设备的候选配准、SQUID 拟合点表及配准报告所引用的 MRI | 使用 `-InputRun` 指向本地交接目录。团队旧实验归档在 `simnet-prototype/runs/` |
| 用固定权重复核三病例 | 以上交接输入、对应的仿真资产及摘要、六份 `best.pt` | 按[复现说明](reproduction.md#三病例主实验)配置 |
| 早期 30,000 样本实验 | 固定方向仿真资产和连续噪声协方差；已有大样本文件也可作为训练输入 | 旧生成器将 `sim_v4.npz` 写入所选病例的 `ai/`。当前材料包需要重新生成或从团队授权存储获取 |

公开仓库包含代码、格式模板和现场生成的合成数据示例。受试者文件、拟合坐标、私有配置、模型权重和运行输出由团队本地管理。
