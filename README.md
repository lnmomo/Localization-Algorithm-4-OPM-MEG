# OPM-MEG 棘波脑源定位

毕业设计研究代码。输入为 64 通道 OPM-MEG 棘波片段，输出为估计的脑源位置或源分布。项目在有真值的仿真数据上比较定位误差，并在三名受试者的数据上比较 OPM 与 SQUID 的病例级空间分布。

- [项目介绍与目录](docs/project.md)
- [安装与复现](docs/reproduction.md)
- [新病例预处理](docs/preprocessing.md)
- [复跑所需的本地文件](docs/local-inputs.md)
- [基线算法和评价标准](docs/evaluation.md)
- [协作准则](docs/collaboration.md)

无需采集数据即可运行自检。安装依赖后，在仓库根目录执行 `python -m examples.synthetic_smoke`。
