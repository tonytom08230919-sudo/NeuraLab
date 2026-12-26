# NeuraLab · 本机神经网络实验室

[![Windows CPU tests](https://github.com/tonytom08230919-sudo/NeuraLab/actions/workflows/ci.yml/badge.svg)](https://github.com/tonytom08230919-sudo/NeuraLab/actions/workflows/ci.yml)
[工作台指南](docs/工作台指南.md) · [架构与扩展](docs/架构与扩展.md) · [性能与复验](docs/性能与复验.md) · [版本记录](CHANGELOG.md)

**把隐藏层的权重矩阵从 64 个奇异分量压到 3 个，验证准确率没变。模型对输入扰动的反应也一样吗？**

NeuraLab 是一个在 Windows 本机运行的神经网络研究工作台。用滑块改变模型，在同一批样本、同一组方向上比较预测，再选中一次翻转，追到具体神经元、权重和梯度。PySide6 负责桌面交互与绘图，独立的 PyTorch 进程运行实验。支持 CPU 和 CUDA，无需登录或启动 Web 服务。

![NeuraLab 工作台中的决策边界、训练时间线与奇异值谱](docs/figures/workbench.png)

## 在本机启动

准备 Python 3.11 或更高版本，在 PowerShell 中执行以下命令。

```powershell
git clone https://github.com/tonytom08230919-sudo/NeuraLab.git
Set-Location NeuraLab
.\setup.ps1 -Isolated
.\Start-NeuraLab.cmd
```

首次启动会生成双月数据并训练一个小型分类器。以后双击 `Start-NeuraLab.cmd`，按 **F1** 打开离线指南。安装脚本在仓库内创建 `.venv`。如果系统找不到合适的解释器，可在首次安装时用 `-Python` 指定 `python.exe` 的完整路径。

- **CPU**　若只需要 CPU，可在首次安装时执行 `.\setup.ps1 -Isolated -TorchIndexUrl https://download.pytorch.org/whl/cpu`。
- **CUDA**　首次安装时可用 `-TorchIndexUrl` 指定与硬件和驱动匹配的 PyTorch 软件源。执行 `.\setup.ps1 -TestOnly` 检查自检报告的 `device`、`gpu` 和 `cuda`。工作站的[实测依赖](requirements-local.txt)仅供复验时对照。
- **实验库**　源码运行默认使用 `labdata`，也可通过 `--home` 指定独立目录。请先备份实验库，再切换代码或依赖版本。Git 仅保存项目代码、文档、合成测试样本和筛选过的测量报告。

## 复做一次实验

关闭示例库对应的窗口，运行以下两条命令。它们在独立目录生成可重开的双月和 64 维嵌入实验，完成后打开该库。安装好依赖后，这两个示例可离线运行。

```powershell
.\.venv\Scripts\python.exe -X utf8 -m neuralab.demo --home .\scratch\tutorial
.\.venv\Scripts\python.exe -X utf8 -m neuralab --home .\scratch\tutorial
```

1. 打开「双月 · 降秩与改判」第 260 步，选择验证集和 `L3`。按 **Ctrl+R** 清空临时干预，在「降秩」把 k 调至 3，等底栏显示 240 个样本的完整评估。
2. 在「实验档案」中打开[秩 × 扰动半径](docs/figures/response.png)，点选 k = 3、ε = 0.12。参考实验中，两侧干净准确率均为 100%。每个样本取 8 个方向，翻转从 15 次增至 20 次，其中新增 6 次、消失 1 次。点「追踪配对事件」检查分数和激活。
3. 改选 k = 2、ε = 0.4，打开「方向轨迹」，筛选「所选模型曾翻转后恢复」。参考实验有 3 条匹配轨迹，来自 2 个样本。勾选「仅起始预测相同」后剩余 0 条。可以选择任一实测半径回到工作台，核对实际扰动长度和预测。
4. 按 **Ctrl+S** 保存观测，按 **Ctrl+K** 查看原始数组。若要继续训练，选择「创建分支」，分别比较自由训练和双因子训练。原快照可随时重开。

![同一样本在不同半径下的配对预测，累计翻转率与当前翻转率出现分离](docs/figures/directions.png)

这些数字来自特定快照与验证集。相同样本上的方向共享输入，不能当作独立训练重复。扫描只检查给定的半径和方向，无法证明整个邻域稳定。

## 研究工具

| 入口 | 适合研究的问题 |
| --- | --- |
| [可视化建模](docs/figures/builder.png) | 构造前馈、卷积、残差与共享参数网络，加载权重或受信任的自定义 PyTorch 模型 |
| [网络解剖](docs/figures/tensors.png) | 逐层观察激活、反向梯度、[连接贡献](docs/figures/pathways.png)和[单元交互](docs/figures/interactions.png)，尝试屏蔽、回填或结构删除 |
| [模型压缩](docs/figures/ranks.png) | 区分谱能量、参数估算、实际双因子存储和批推理耗时，比较权重噪声、位宽模拟和降秩 |
| [几何分析](docs/figures/representation.png) | 研究隐藏表示、[局部邻居](docs/figures/neighbors.png)、参数轨迹、插值、[损失景观](docs/figures/landscape.png)及 GGN 有效维度 |
| [实验档案](docs/figures/study.png) | 控制种子和训练预算，恢复任意已记录步，按原条件重训、检查配对差异和导出分析包 |

内置二维合成数据和已知平面的高维嵌入，支持 MNIST、CSV、NumPy 与图像目录。`neuralab.demo` 可选 `--studies` 生成批量实验，`--mnist --download` 会联网获取 MNIST。真实数据、训练状态和模型文件由使用者保管。自定义 Python 文件以本机用户权限运行，请确认来源。导出可能含样本、路径和标签，分享前请检查。

## 性能和复现

在一台 RTX 5090 上，1.1 版的双月 72 格扫描中位耗时从 **418.46 ms 降至 27.20 ms**。四组对照均逐字节核对了原有的 15 组数组。详见[测量方法、峰值显存和限制](docs/性能与复验.md)、[首版验收记录](docs/验收记录.md)及[贡献与版本管理](CONTRIBUTING.md)。

当前版本侧重能装入本机内存的分类任务。Transformer 的词元、注意力头和自回归生成分析仍在后续规划中。
