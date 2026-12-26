# 维护与复验

## 工作分支

`main` 保存可运行版本。建议从当前主分支新建 `feat/…`、`fix/…` 或 `docs/…` 分支，一次提交只处理同一个问题。提交说明可用 `fix(engine): preserve factorized references` 这类短句。涉及计算结果的改动请写明样本、设备、控制条件、分母与允许的误差，并补回归测试。

在独立克隆目录准备开发环境。新环境使用 `.\setup.ps1 -Isolated -Dev`。已有安装可直接执行以下检查。

```powershell
$py = ".\.venv\Scripts\python.exe"
.\setup.ps1 -TestOnly
.\.venv\Scripts\ruff.exe check neuralab examples tests
.\.venv\Scripts\ruff.exe format --check neuralab examples tests
& $py -X utf8 -m pytest -q
```

测试使用临时实验库，包含离屏 Qt 桌面和独立计算进程。Windows 持续集成验证 CPU 路径。GPU 专用用例需要带 CUDA 的本机环境。修改几何、模型干预或敏感度计算时，请按照[性能与复验](docs/性能与复验.md)在同一组快照上核对数值。

## 提交前

1. 用 `git status --short` 查看当前变化。用 `git add -- 文件名` 明确列出需要提交的文件，避免混入其他项目或实验材料。
2. 运行 `git diff --cached --check` 和 `git diff --cached` 检查实际提交内容。
3. 运行 `.\.venv\Scripts\python.exe -m examples.check_release --staged`。检查直接读取暂存区，核对路径、文件模式、合成样例摘要及常见敏感文本。若要增加新的资源类型，同时审阅 `examples/check_release.py` 和对应测试。
4. 人工检查新截图、报告及所有二进制资源是否含私人信息。检查脚本无法识别任意敏感内容，也不会检查图片中的文字。请勿提交真实实验库、原始用户数据、私有模型、个人路径或访问凭据。

## 发布

- 在 `neuralab/__init__.py` 更新版本，`pyproject.toml` 会读取同一处声明。同步维护 [CHANGELOG](CHANGELOG.md)、F1 指南及适用的验证记录。
- 用 `git diff --check`、`git fsck --full` 和 `python -m examples.check_release --history` 核查版本。首次公开时请使用含完整历史的克隆。
- 主分支检查通过后，给准确的发布提交创建带注释的 `vX.Y.Z` 标签。发布后如有修复，请追加提交并使用新版本号，保留已发布标签的原始指向。
- 推送时只指定目标分支或对应标签。使用 `git ls-remote origin refs/heads/main 'refs/tags/v*'` 核对远端主分支及已解引用的标签，再从新目录克隆并自检。

## 兼容性

实验库与 Git 分开管理。读取已有数据时，保留创建时的环境、观测和哈希。改变序列化格式时应提供版本识别、迁移路径和旧文件测试。自定义 PyTorch 源码仅在明确授权后加载，未知文件不应作为测试夹具执行。
