# NeuraLab · 本机神经网络实验室

用于逐层观察、干预和复验小型分类网络的 Windows 桌面应用。PySide6 负责交互和绘图，独立的 PyTorch 进程负责实际计算。实验记录、训练状态、数据切分和数值结果落在本机。应用无须浏览器、账户或监听端口。

在 Windows 上准备 Python 3.11 或更高版本，进入项目目录执行 `.\setup.ps1 -Isolated`。完成后双击 [Start-NeuraLab.cmd](Start-NeuraLab.cmd)。首次启动时自动在本地生成双月数据并训练基准模型。按 F1 打开使用说明。以下示例在生成对应实验后可复查。

![工作台中同一快照的干预对照](docs/figures/workbench.png)

## 先做一个可以核对结果的实验

1. 选「双月 · 降秩与改判」第 260 步，保持验证集，选择 `L3` 的 64 × 64 权重。按 Ctrl+R 清空临时干预。
2. 在「降秩」中将 k 调到 3。等底部显示 240 个样本的完整评估。这个快照的准确率保持 100%，每个样本取 8 个半径为 0.12 的随机方向时，预测翻转事件由 15 次变为 20 次。
3. 将 k 调到 2。31 个验证样本在未加噪声时就改变了预测。切换到改判样本，用「追踪样本」查看分数差、逐层激活和梯度。按 Ctrl+S 保存这次对照，Ctrl+K 查逐样本数组。想进一步看半径的影响，打开[实验档案](docs/figures/archive.png)中的[秩 × 扰动半径](docs/figures/response.png)，选择 k = 3、ε = 0.12，点「追踪配对事件」。
4. 打开「实验档案 → 批量实验 → 降秩与恢复 · 五次独立训练」，比较原模型、截断后自由训练和双因子训练。这里的基准训练预算是 150 步，三组再更新 40 步，与第 260 步的单次探索分开记录。
5. 切到[双月 · 32 组新数据复验](docs/figures/replication.png)，选择「续训结束」「翻转率」，勾选「95% 区间」。这里每次重复同时换数据与初始化。原始记录可按种子查到样本和预测，对应[预先确定的方案](docs/replication_protocol.json)与[独立复算结果](docs/replication.json)。

接下来可切到「已知平面 · 2D → 64D」的 `L2`。从相同原权重出发，分别试秩 2 截断与「按已知数据平面投影」。两次处理后验证准确率相同，分类分数和对垂直扰动的响应有差别。每次切换处理方式先按 Ctrl+R，避免串联操作。实测数值和方法限制见[验收记录](docs/验收记录.md)。

## 研究入口

| 入口 | 能做的工作 |
| --- | --- |
| [工作台](docs/figures/workbench.png) | 可视化搭建和训练，点选或拖动样本，降秩、编辑权重、加噪、模拟量化，预览与建分支 |
| [网络解剖](docs/figures/tensors.png) | 查看张量、激活和梯度，逐条核对[输入连接的贡献](docs/figures/pathways.png)，回填激活，屏蔽或结构删除，扫描[单元交互](docs/figures/interactions.png) |
| [几何分析](docs/figures/representation.png) | 表示与轨迹 PCA、模型插值、[损失景观](docs/figures/landscape.png)、秩扫描、局部 GGN 有效维度 |
| [实验档案](docs/figures/study.png) | 保存猜想，重开观测，重放训练历史，管理分支，批量验证、失败重试、随机子空间训练和导出 |

- [工作台指南](docs/工作台指南.md)涵盖交互、数学定义和控制变量。
- [架构与扩展](docs/架构与扩展.md)涵盖数据契约、自定义 PyTorch 适配、运行环境和备份。
- [验收记录](docs/验收记录.md)连同[数值核验](docs/verification.json)和[窗口测时](docs/figures/timing.json)区分实测、理论对照与适用范围。
- [原条件复验](docs/reproduction.json)核对 192 条训练轨迹。[长历史](docs/long_replay.json)演示恢复第 3,742 步。[单个研究迁移](docs/portability.json)及[完整库还原](docs/library_check.json)分别验证两种保存粒度。

## 本地启动与维护

在本目录的 PowerShell 中执行以下命令，可以绕开窗口启动器查看控制台消息。下面三条命令分别用于启动、自检、使用独立实验库。

```powershell
.\.venv\Scripts\python.exe -X utf8 -m neuralab
.\setup.ps1 -TestOnly
.\.venv\Scripts\python.exe -X utf8 -m neuralab --home D:\NeuraLab-study2
```

- 默认库位于 `labdata`。同一目录仅打开一个桌面实例。使用右上设置的「备份当前实验库」，或先退出工作台再复制整个目录。请另存自定义 Python 文件和依赖。
- 本机首版基线在 `backups/NeuraLab-1.0.0-library.zip`。要在副本上复核，请用「还原实验库到新目录」，再选「打开其他实验库」。源码归档在 `reports/NeuraLab-1.0.0-source.zip`，其中包含代码、测试、导入样例和文档，实验库和虚拟环境单独保管。
- 首版工作站依赖见 [requirements-local.txt](requirements-local.txt)。迁移时在新目录运行 `.\setup.ps1 -Isolated -Dev` 重建环境，避免直接复制虚拟环境。安装依赖和首次获取 MNIST 可能需要联网，已准备的数据和内置模型均可离线使用。
- 新库可用 `.\.venv\Scripts\python.exe -X utf8 -m neuralab.demo --mnist --studies` 生成示例。该命令使用环境变量 `NEURALAB_HOME` 或默认目录，运行前关闭对应工作台。省略 `--mnist` 与 `--studies` 只生成合成数据示例。
- 仅读取并运行自己信任的模型与数据文件。本地 `.py` 适配器拥有当前用户的 Python 执行权限。导出可能包含原始样本、文件路径和标签，分享前请检查内容。

## 当前范围

首版聚焦可放进本机内存的分类数据与小型前馈网络，提供表格、图像、残差、参数共享和可信 Python 模型接口。整数位宽用于模拟量化误差，双因子分支实际改变参数存储。Transformer 的词元、注意力头和自回归生成分析留作后续扩展。项目仅针对桌面操作设计。
