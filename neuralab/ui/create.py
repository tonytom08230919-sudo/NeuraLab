"""Experiment builder with explicit topology and reference-output checks."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QLineEdit,
    QListWidget,
    QPlainTextEdit,
    QSpinBox,
    QStackedWidget,
    QTabWidget,
    QWidget,
)
from shiboken6 import isValid

from neuralab.config import ACTIVATIONS, DATASETS, NODE_TYPES, cnn, default_config, mlp

from .controls import form, put_field
from .dialogs import RawDialog, message
from .theme import (
    ORANGE,
    QUIET,
    SUB,
    TEAL,
    TEXT,
    box,
    btn,
    card,
    combo,
    font,
    hint,
    label,
    populate,
    row,
    scroller,
    separator,
    spin,
    table,
    title,
)
from .workbench import TYPE_NAMES, Topology, shape


class PathField(QWidget):
    def __init__(self, pattern="", value=""):
        super().__init__()
        self.pattern = pattern
        self.field = QLineEdit(str(value))
        self.field.setPlaceholderText("选择本机文件" if pattern else "选择本机目录")
        choose = btn("", "folder", tip="浏览")
        choose.clicked.connect(self.browse)
        self.setLayout(row(self.field, choose, gap=4))

    def browse(self):
        if self.pattern:
            path, _ = QFileDialog.getOpenFileName(self, "加载本地文件", "", self.pattern)
        else:
            path = QFileDialog.getExistingDirectory(self, "选择图像根目录")
        if path:
            self.field.setText(path)

    def value(self):
        return self.field.text().strip().strip('"')


class DataPage(QWidget):
    def __init__(self, cfg):
        super().__init__()
        l = box(True, (5, 16, 12, 8), 11, self)
        self.kind = combo(list(DATASETS.items()), cfg["kind"])
        self.seed = spin(0, 2**31 - 1, cfg.get("seed", 42))
        self.n = spin(30, 1_000_000, cfg.get("n", 1600), 100)
        self.noise = spin(0, 10, cfg.get("noise", 0.13), 0.01, 4)
        self.dim = spin(3, 4096, cfg.get("dim", 64))
        self.extra = spin(0, 10, cfg.get("off_noise", 0), 0.01, 4)
        self.source = combo(
            [(k, DATASETS[k]) for k in ("moons", "spirals", "rings")], cfg.get("source", "moons")
        )
        self.limit = spin(0, 60000, cfg.get("mnist_limit", 0), 1000)
        self.limit.setSpecialValueText("全部 60,000 张开发样本")
        self.download = QCheckBox("缺少文件时从公开数据源下载")
        self.path = PathField("文件 (*.*)", cfg.get("path", ""))
        self.labels = PathField("标签 (*.npy)", cfg.get("labels_path", ""))
        self.fields = {}
        for key, ph in [
            ("label", "默认最后一列"),
            ("id", "可选 · 默认使用行号"),
            ("group", "可选 · 如患者或原图编号"),
            ("split_col", "可选 · train / val / test"),
        ]:
            self.fields[key] = QLineEdit(cfg.get(key) or "")
            self.fields[key].setPlaceholderText(ph)
        self.standard = QCheckBox("按训练集统计量标准化特征")
        self.standard.setChecked(bool(cfg.get("standardize")))
        self.rgb = QCheckBox("彩色 RGB")
        self.rgb.setChecked(bool(cfg.get("rgb")))
        self.channels = QCheckBox("图像通道在最后一维（NHWC）")
        self.channels.setChecked(bool(cfg.get("channels_last")))
        self.side = spin(8, 512, cfg.get("size", 32), 4)
        self.form = f = form()
        for name, field in [
            ("数据来源", self.kind),
            ("划分种子", self.seed),
            ("总样本数", self.n),
            ("平面内噪声 σ", self.noise),
            ("基础形状", self.source),
            ("嵌入维数", self.dim),
            ("正交噪声 σ", self.extra),
            ("开发集上限", self.limit),
            ("本机缓存", self.download),
            ("文件或目录", self.path),
            ("标签文件", self.labels),
            ("标签列", self.fields["label"]),
            ("编号列", self.fields["id"]),
            ("分组列", self.fields["group"]),
            ("划分列", self.fields["split_col"]),
            ("标准化", self.standard),
            ("通道顺序", self.channels),
            ("图像长宽", self.side),
            ("图像模式", self.rgb),
        ]:
            put_field(f, name, field)
        self.help = hint("")
        l.addLayout(f)
        l.addWidget(separator())
        l.addWidget(self.help)
        l.addStretch(1)
        self.kind.currentIndexChanged.connect(self.changed)
        self.changed()

    def changed(self):
        k = self.kind.currentData()
        synthetic = k in ("plane", "moons", "spirals", "rings")
        visible = [
            True,
            True,
            synthetic,
            synthetic,
            *([k == "plane"] * 3),
            k == "mnist",
            k == "mnist",
            not synthetic and k != "mnist",
            k == "numpy",
            *([k == "csv"] * 4),
            k in ("csv", "numpy"),
            k == "numpy",
            k == "images",
            k == "images",
        ]
        for i, v in enumerate(visible):
            self.form.setRowVisible(i, v)
        self.path.pattern = {"images": "", "csv": "CSV 表格 (*.csv)", "numpy": "NumPy (*.npz *.npy)"}.get(
            k, ""
        )
        self.help.setText(
            {
                "images": "目录结构为 根目录 / 类名 / 图像。按文件夹名编码类别，缩放为指定大小，像素映射至 [0, 1]。",
                "csv": "UTF-8 CSV，第一行是列名。标签可用类别名称，其余特征必须为数值。分组和划分列不会参与训练。",
                "numpy": "NPZ 中应有 x 或 X 以及 y，可附 ids、label_ids、groups、split、bounds。单独的 NPY 特征需要标签文件。禁用对象反序列化。",
                "plane": "用正交矩阵 Q 将二维样本映射到高维。正交噪声为 0 时，可核验第一层投影对平面内输出的保持性。",
                "mnist": "由原始训练集分出 10% 作为验证集，官方测试集独立保留。输入为 1 × 28 × 28，像素除以 255。",
            }.get(k, "按类别分层划分训练、验证及测试集，比例约为 70% / 15% / 15%。相同种子可复用样本。")
        )

    def values(self):
        k = self.kind.currentData()
        result = {"kind": k, "seed": self.seed.value()}
        if k == "mnist":
            result.update(mnist_limit=self.limit.value(), download=self.download.isChecked())
        elif k in ("csv", "numpy", "images"):
            result["path"] = self.path.value()
            if not result["path"]:
                raise ValueError("请先选择数据文件或目录。")
            if k == "csv":
                result.update({key: v.text().strip() for key, v in self.fields.items()})
            if k == "images":
                result.update(size=self.side.value(), rgb=self.rgb.isChecked())
            if k == "numpy":
                result.update(labels_path=self.labels.value(), channels_last=self.channels.isChecked())
            result["standardize"] = self.standard.isChecked()
        else:
            result.update(
                n=self.n.value(),
                noise=self.noise.value(),
                source=self.source.currentData(),
                dim=self.dim.value(),
                off_noise=self.extra.value(),
            )
            if result["n"] * (result["dim"] if k == "plane" else 2) > 50_000_000:
                raise ValueError("生成数据超过 5000 万个特征值，请降低维度或样本数。")
        return result


class GraphEditor(QWidget):
    def __init__(self, spec):
        super().__init__()
        self.nodes = []
        self.lock = False
        l = box(True, 0, 8, self)
        self.template = combo(
            [
                ("mlp", "MLP · 全连接"),
                ("cnn", "CNN · 小型卷积"),
                ("resnet", "CNN · 残差块"),
                ("empty", "空白图"),
            ]
        )
        replace = btn("载入模板", "layer")
        self.widths = QLineEdit("64, 64")
        self.widths.setToolTip("以逗号分隔的隐藏层宽度")
        self.act = combo(ACTIVATIONS, "tanh")
        self.drop = spin(0, 0.95, 0.0, 0.05, 2)
        l.addLayout(row(self.template, replace))
        self.mlp_options = QWidget()
        self.mlp_options.setLayout(
            row(label("隐藏层", SUB, 12), self.widths, self.act, label("丢弃率", SUB, 12), self.drop)
        )
        l.addWidget(self.mlp_options)
        self.template.currentIndexChanged.connect(
            lambda: self.mlp_options.setVisible(self.template.currentData() == "mlp")
        )
        self.list = QListWidget()
        self.list.setMinimumWidth(200)
        self.list.setAlternatingRowColors(True)
        self.list.setStyleSheet("QListWidget::item {padding:8px 5px;}")
        self.list.currentRowChanged.connect(self.select)
        c, cl = card(10, 7, name="inner")
        c.setMinimumWidth(225)
        self.node_title = label("节点", TEAL, 13, True)
        cl.addWidget(self.node_title)
        self.form = f = form()
        self.kind = combo([(k, TYPE_NAMES[k]) for k in NODE_TYPES])
        self.units = spin(0, 8192, 64, 8)
        self.units.setSpecialValueText("类别数")
        self.kernel = spin(1, 31, 3)
        self.stride = spin(1, 16, 1)
        self.pad = spin(0, 32, 1)
        self.activation = combo(ACTIVATIONS, "identity")
        self.prob = spin(0, 0.95, 0.2, 0.05, 2)
        self.source = spin(0, 256, 0)
        self.share = spin(0, 256, 0)
        self.share.setSpecialValueText("独立参数")
        self.share.setToolTip("要复用的层编号。保持两个节点的矩阵、偏置和卷积配置一致。")
        self.factor = spin(0, 8192, 0)
        self.factor.setSpecialValueText("稠密")
        self.bias = QCheckBox("启用")
        self.bias.setChecked(True)
        for k, w in [
            ("操作", self.kind),
            ("宽度", self.units),
            ("核大小", self.kernel),
            ("步幅", self.stride),
            ("填充", self.pad),
            ("激活", self.activation),
            ("丢弃率", self.prob),
            ("连接层", self.source),
            ("偏置", self.bias),
            ("共享层号", self.share),
            ("双因子内维", self.factor),
        ]:
            put_field(f, k, w)
        cl.addLayout(f)
        for w in (self.kind, self.activation):
            w.currentIndexChanged.connect(self.edit)
        for w in (
            self.units,
            self.kernel,
            self.stride,
            self.pad,
            self.prob,
            self.source,
            self.share,
            self.factor,
        ):
            w.valueChanged.connect(self.edit)
        self.bias.toggled.connect(self.edit)
        cl.addStretch()
        cl.addWidget(hint("相加或拼接时 0 表示输入。共享层号大于 0 时复用该层权重与偏置。"))
        properties = scroller(c)
        properties.setMinimumWidth(239)
        middle = row(self.list, properties)
        middle.setStretch(0, 1)
        l.addLayout(middle, 1)
        plus = btn("插入", "plus")
        duplicate = btn("复制", "copy")
        remove = btn("移除", "minus")
        up = btn("", "up", tip="向前移动")
        down = btn("", "down", tip="向后移动")
        l.addLayout(row(plus, duplicate, remove, None, up, down, gap=5))
        plus.clicked.connect(lambda: self.insert(False))
        duplicate.clicked.connect(lambda: self.insert(True))
        remove.clicked.connect(self.delete_node)
        up.clicked.connect(lambda: self.move_node(-1))
        down.clicked.connect(lambda: self.move_node(1))
        replace.clicked.connect(self.load_template)
        self.pending_template = False
        self.template.currentIndexChanged.connect(self.mark_template)
        self.act.currentIndexChanged.connect(self.mark_template)
        self.widths.textEdited.connect(self.mark_template)
        self.drop.valueChanged.connect(self.mark_template)
        self.replace = replace
        self.load(spec["layers"])

    def mark_template(self, *_):
        self.pending_template = True
        self.replace.setText("应用模板修改")

    def load_template(self):
        k = self.template.currentData()
        try:
            if k == "empty":
                nodes = []
            elif k == "mlp":
                widths = [
                    int(i.strip()) for i in self.widths.text().replace("，", ",").split(",") if i.strip()
                ]
                if not all(1 <= x <= 8192 for x in widths):
                    raise ValueError()
                nodes = mlp(widths, self.act.currentData(), self.drop.value())["layers"]
            else:
                nodes = cnn(k == "resnet")["layers"]
            self.load(nodes)
        except ValueError:
            message(self, "层宽无效", "以逗号分隔 1 至 8192 的整数。", error=True)

    def describe(self, i):
        node = self.nodes[i]
        t = node["type"]
        suffix = ""
        if t in ("dense", "conv"):
            suffix = str(node.get("units") or "类别数")
        if t in ("add", "concat"):
            suffix = f"+ L{node['source']}"
        if t == "dropout":
            suffix = str(node.get("p"))
        act = node.get("activation", "identity")
        if act != "identity":
            suffix += " · " + act
        if node.get("share"):
            suffix += f" · 共享 L{node['share']}"
        if node.get("rank"):
            suffix += f" · k={node['rank']}"
        if node.get("mask"):
            suffix += f" · 屏蔽 {len(node['mask'])}"
        return f"L{i + 1}    {TYPE_NAMES[t]}   {suffix}"

    def load(self, nodes, at=0):
        self.pending_template = False
        self.replace.setText("载入模板")
        self.lock = True
        self.nodes = deepcopy(nodes)
        self.list.clear()
        self.list.addItems([self.describe(i) for i in range(len(self.nodes))])
        self.lock = False
        idx = min(max(at, 0), len(self.nodes) - 1)
        self.list.setCurrentRow(idx)
        self.select(idx)

    def show_fields(self):
        k = self.kind.currentData()
        dense = k in ("dense", "conv")
        for i, yes in enumerate(
            [
                True,
                dense,
                k in ("conv", "maxpool", "avgpool"),
                k == "conv",
                k == "conv",
                k in ("dense", "conv", "activation", "add", "concat", "batchnorm"),
                k == "dropout",
                k in ("add", "concat"),
                dense,
                dense and self.list.currentRow() > 0,
                dense,
            ]
        ):
            self.form.setRowVisible(i, yes)

    def select(self, i):
        if self.lock:
            return
        self.kind.parentWidget().setEnabled(i >= 0)
        if i < 0:
            return
        self.lock = True
        node = self.nodes[i]
        self.node_title.setText(f"L{i + 1}   ·   节点属性")
        self.kind.setCurrentIndex(self.kind.findData(node["type"]))
        self.units.setValue(int(node.get("units", 64)))
        self.kernel.setValue(node.get("kernel", 3))
        self.stride.setValue(node.get("stride", 1))
        self.pad.setValue(node.get("padding", self.kernel.value() // 2))
        self.activation.setCurrentText(node.get("activation", "identity"))
        self.prob.setValue(node.get("p", 0.2))
        self.source.setMaximum(i)
        self.source.setValue(node.get("source", 0))
        self.share.setMaximum(i)
        self.share.setValue(node.get("share", 0))
        self.factor.setValue(node.get("rank", 0))
        self.bias.setChecked(node.get("bias", True))
        self.show_fields()
        self.lock = False

    def edit(self, *_):
        i = self.list.currentRow()
        if self.lock or i < 0:
            return
        k = self.kind.currentData()
        node = {"type": k}
        if k in ("dense", "conv"):
            node.update(units=self.units.value(), bias=self.bias.isChecked())
            if self.share.value():
                node["share"] = self.share.value()
            if self.factor.value():
                node["rank"] = self.factor.value()
        previous = self.nodes[i]
        if previous.get("mask") and previous["type"] == k:
            node["mask"] = previous["mask"]
        if k in ("conv", "maxpool", "avgpool"):
            node.update(kernel=self.kernel.value())
        if k == "conv":
            node.update(stride=self.stride.value(), padding=self.pad.value())
        if k in ("dense", "conv", "activation", "add", "concat", "batchnorm"):
            node.update(activation=self.activation.currentData())
        if k == "dropout":
            node.update(p=self.prob.value())
        if k in ("add", "concat"):
            node.update(source=self.source.value())
        self.nodes[i] = node
        self.list.item(i).setText(self.describe(i))
        self.show_fields()

    def insert(self, duplicate):
        i = self.list.currentRow()
        node = (
            deepcopy(self.nodes[i])
            if duplicate and i >= 0
            else {"type": "dense", "units": 64, "activation": "relu"}
        )
        nodes = deepcopy(self.nodes)
        nodes.insert(i + 1, node)
        for n in nodes[i + 2 :]:
            for key in ("source", "share"):
                if n.get(key, 0) > i + 1:
                    n[key] += 1
        self.load(nodes, i + 1)

    def delete_node(self):
        i = self.list.currentRow()
        if i < 0:
            return
        if any(n.get(key) == i + 1 for n in self.nodes for key in ("source", "share")):
            message(self, "节点仍有引用", "请先修改引用此节点的共享、相加或拼接操作。")
            return
        self.nodes.pop(i)
        for n in self.nodes:
            for key in ("source", "share"):
                if n.get(key, 0) > i + 1:
                    n[key] -= 1
        self.load(self.nodes, i)

    def move_node(self, offset):
        i = self.list.currentRow()
        j = i + offset
        if i < 0 or not 0 <= j < len(self.nodes):
            return
        nodes = deepcopy(self.nodes)
        nodes[i], nodes[j] = nodes[j], nodes[i]
        for pos, n in enumerate(nodes):
            for key in ("source", "share"):
                if key not in n:
                    continue
                n[key] = {i + 1: j + 1, j + 1: i + 1}.get(n[key], n[key])
                if n[key] > pos:
                    message(self, "连接无效", "移动后会产生前向引用。")
                    return
        self.load(nodes, j)


class CreateDialog(QDialog):
    def __init__(self, parent, bridge, config=None):
        super().__init__(parent)
        self.setWindowTitle("建立实验  ·  数据与模型")
        self.resize(1120, 725)
        self.bridge = bridge
        self.preview = None
        self.config = deepcopy(config or default_config())
        cfg = self.config
        external = cfg["model"]["kind"] == "python"
        self.experiment = QLineEdit(cfg["name"] if config is None else cfg["name"] + " · 副本")
        self.experiment.setMaxLength(100)
        l = box(True, 18, 12, self)
        l.addLayout(row(title("新建实验"), self.experiment))
        graph_box, body = card(12, 8)
        self.tabs = QTabWidget()
        body.addWidget(self.tabs)
        self.data_page = DataPage(cfg["data"])
        self.tabs.addTab(scroller(self.data_page), "数据集")
        model = QWidget()
        m = box(True, (4, 9, 4, 1), 8, model)
        self.model_kind = combo(
            [("graph", "可视化网络"), ("python", "本地 PyTorch 适配器")], cfg["model"]["kind"]
        )
        self.graph = GraphEditor(mlp() if external else cfg["model"])
        load = btn("读取结构", "folder")
        load.clicked.connect(self._load_graph)
        m.addLayout(row(self.model_kind, load))
        self.model_stack = QStackedWidget()
        self.model_stack.addWidget(self.graph)
        py = QWidget()
        pybox = box(True, (0, 8, 0, 0), 8, py)
        self.python_file = PathField("可信 Python 源码 (*.py)", cfg["model"].get("path", ""))
        pybox.addWidget(label("本地模型源码", TEXT, 13, True))
        pybox.addWidget(self.python_file)
        pybox.addWidget(hint("请仅加载你已审查的文件。运行时以普通本机用户权限执行，支持导入同目录模块。"))
        instructions = QPlainTextEdit()
        instructions.setReadOnly(True)
        instructions.setFont(font(13, False, True))
        instructions.setPlainText(
            "from torch import nn\n\n"
            "def build_model(input_shape, num_classes):\n"
            "    import math\n"
            "    return nn.Sequential(\n"
            "        nn.Flatten(),\n"
            "        nn.Linear(math.prod(input_shape), 32),\n"
            "        nn.Tanh(),\n"
            "        nn.Linear(32, num_classes))\n\n"
            "TAPS = ['1', '2', '3']\n"
        )
        pybox.addWidget(instructions, 1)
        pybox.addWidget(
            hint(
                "返回可训练的 nn.Module，输出为分类 logits。可选 TAPS 指定要观察的子模块名称。默认采集叶子模块，每次调用分别编号。"
            )
        )
        self.model_stack.addWidget(py)
        self.model_kind.currentIndexChanged.connect(self.model_stack.setCurrentIndex)
        self.model_stack.setCurrentIndex(int(external))
        m.addWidget(self.model_stack, 1)
        self.tabs.addTab(model, "网络结构")
        inputs = QWidget()
        il = box(True, (5, 17, 10, 5), 9, inputs)
        self.weights = PathField("模型权重 (*.pt *.pth *.safetensors)", cfg.get("weights", ""))
        self.reference = PathField("参考样本 (*.npz)", cfg.get("reference", ""))
        il.addWidget(title("载入已有权重"))
        il.addWidget(self.weights)
        il.addWidget(
            hint("可选。支持 safetensors 或纯 state_dict。必须与当前网络结构严格匹配，留空将按种子初始化。")
        )
        il.addWidget(separator())
        il.addWidget(title("核对参考结果"))
        il.addWidget(self.reference)
        il.addWidget(
            hint(
                "可选。以 NPZ 提供已预处理的 x 和原程序的 logits。追加 tap.L2 等数组可检查中间激活。核对使用 eval 模式，容差 atol 2e−5、rtol 1e−4。"
            )
        )
        il.addStretch()
        self.tabs.addTab(inputs, "权重与参考")
        train = QWidget()
        tr = box(True, (5, 15, 10, 5), 10, train)
        f = form()
        t = cfg["train"]
        self.device = combo(
            [("auto", "自动 · 优先 CUDA"), ("cuda", "CUDA · GPU"), ("cpu", "CPU")], t["device"]
        )
        self.optimizer = combo(
            [("adam", "Adam"), ("adamw", "AdamW"), ("sgd", "SGD · 动量 0.9")], t["optimizer"]
        )
        self.lr = spin(0.00000001, 10.0, t["lr"], 0.001, 8)
        self.decay = spin(0, 10.0, t.get("decay", 0.0), 0.0001, 6)
        self.steps = spin(1, 10**7, int(t["steps"]), 50)
        self.batch = spin(1, 65536, t["batch"], 16)
        self.seed = spin(0, 2**31 - 1, t["seed"])
        self.interval = spin(0, 100000, t.get("interval", 0))
        self.interval.setSpecialValueText("自动 · 按参数量与训练预算")
        self.val = spin(1, 100000, t.get("validate_every", 10))
        self.strict = QCheckBox("启用确定性算法并核对重放")
        self.strict.setChecked(t["deterministic"])
        self.tf32 = QCheckBox("允许 cuDNN 卷积使用 TF32（会改变数值精度）")
        self.tf32.setChecked(t.get("cudnn_tf32", False))
        for name, field in [
            ("计算设备", self.device),
            ("优化器", self.optimizer),
            ("学习率", self.lr),
            ("权重衰减", self.decay),
            ("训练步数", self.steps),
            ("批量大小", self.batch),
            ("初始化种子", self.seed),
            ("快照间隔", self.interval),
            ("验证间隔", self.val),
        ]:
            put_field(f, name, field)
        tr.addLayout(f)
        tr.addWidget(self.strict)
        tr.addWidget(self.tf32)
        tr.addWidget(
            hint(
                "1 步代表一次参数更新。训练指标在本批更新前计算，验证指标在更新后计算。每次重放都与原始记录核对。"
            )
        )
        tr.addStretch()
        self.tabs.addTab(scroller(train), "训练参数")
        check, cl = card(15, 10)
        check.setMinimumWidth(310)
        check.setMaximumWidth(435)
        self.check = btn("检查配置", "search", "soft")
        cl.addLayout(row(title("接入校验"), None, self.check))
        self.preview_info = label("选择数据和网络后可检查各层输出形状。", SUB, 12, wrap=True)
        cl.addWidget(self.preview_info)
        self.layers = table(["层", "操作", "输出", "参数"])
        self.output_tabs = QTabWidget()
        self.output_tabs.addTab(self.layers, "形状与参数")
        self.structure = Topology()
        self.structure.placeholder = "检查配置后显示模型结构"
        self.output_tabs.addTab(scroller(self.structure), "连接图")
        cl.addWidget(self.output_tabs, 1)
        self.structure.chosen.connect(self._pick_layer)
        self.graph.list.currentRowChanged.connect(self._highlight)
        self.feedback = label("可用原始张量复查首批样本和预测。", QUIET, 12, wrap=True)
        self.inspect = btn("查看原始样本与输出", "grid")
        self.inspect.setEnabled(False)
        cl.addWidget(self.feedback)
        cl.addWidget(self.inspect)
        self.check.clicked.connect(self.check_config)
        self.inspect.clicked.connect(lambda: RawDialog(self, self.preview, "接入校验", "x").exec())
        inside = row(graph_box, check, gap=12)
        inside.setStretch(0, 3)
        inside.setStretch(1, 2)
        l.addLayout(inside, 1)
        self.auto = QCheckBox("创建后开始训练")
        self.auto.setChecked(True)
        self.confirm_btn = btn("创建实验", "plus", "primary")
        self.confirm_btn.setAutoDefault(False)
        self.cancel = btn("取消")
        self.cancel.clicked.connect(self.reject)
        self.confirm_btn.clicked.connect(self.accept)
        l.addLayout(row(self.auto, None, self.cancel, self.confirm_btn))
        for button in self.findChildren(type(self.cancel)):
            button.setAutoDefault(False)
        self.data_page.kind.activated.connect(self._preset)
        self.checked_config = None
        self.validation_timer = QTimer(self)
        self.validation_timer.setSingleShot(True)
        self.validation_timer.timeout.connect(self.invalidate_preview)
        for kind, signal in [
            (QComboBox, "currentIndexChanged"),
            (QCheckBox, "toggled"),
            (QLineEdit, "textChanged"),
            (QSpinBox, "valueChanged"),
            (QDoubleSpinBox, "valueChanged"),
        ]:
            for control in self.findChildren(kind):
                getattr(control, signal).connect(self.queue_check)
        model = self.graph.list.model()
        for event in (model.modelReset, model.rowsInserted, model.rowsRemoved, model.dataChanged):
            event.connect(self.queue_check)

    def queue_check(self, *_):
        if self.preview is not None:
            self.validation_timer.start(0)

    def _pick_layer(self, name):
        if self.preview and self.preview["model"]["graph"] and name.startswith("L") and name[1:].isdigit():
            self.tabs.setCurrentIndex(1)
            self.graph.list.setCurrentRow(int(name[1:]) - 1)

    def _highlight(self, index):
        if self.preview and self.preview["model"]["graph"]:
            self.structure.selected = f"L{index + 1}"
            self.structure.update()

    def _clear_preview(self):
        self.preview = None
        self.inspect.setEnabled(False)
        self.layers.setRowCount(0)
        self.structure.clear_layers()

    def invalidate_preview(self):
        if self.preview is None:
            return
        try:
            if self.values() == self.checked_config:
                return
        except (OSError, ValueError, KeyError, TypeError):
            pass
        self._clear_preview()
        self.preview_info.setText("当前配置与已检查的设置不同。")
        self.feedback.setText("重新检查后可查看当前形状与预测。")
        self.feedback.setStyleSheet(f"color:{QUIET};")

    def _preset(self):
        k = self.data_page.kind.currentData()
        self.experiment.setText(DATASETS[k] + " · 新实验")
        if k in ("mnist", "images"):
            self.graph.template.setCurrentIndex(1)
            self.graph.load_template()
            self.lr.setValue(0.001)
            self.val.setValue(50)
        elif k in ("moons", "spirals", "rings", "plane") and self.graph.template.currentIndex() != 0:
            self.graph.template.setCurrentIndex(0)
            self.graph.load_template()
            self.lr.setValue(0.008)
            self.val.setValue(10)
        self.preview_info.setText("数据来源已更改，请重新检查配置。")
        self._clear_preview()

    def _load_graph(self):
        import json

        path, _ = QFileDialog.getOpenFileName(self, "读取可视化结构", "", "NeuraLab (*.json)")
        if not path:
            return
        try:
            graph = json.loads(Path(path).read_text(encoding="utf8"))
            graph = graph.get("config", graph)
            graph = graph.get("model", graph)
            if graph["kind"] != "graph" or not all(r["type"] in NODE_TYPES for r in graph["layers"]):
                raise ValueError("请选择图模型的 graph.json。")
            self.graph.load(graph["layers"])
            self.model_kind.setCurrentIndex(0)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError) as ex:
            message(self, "读取失败", str(ex), error=True)

    def values(self):
        cfg = default_config()
        cfg["name"] = self.experiment.text().strip()
        if not cfg["name"]:
            raise ValueError("请输入实验名称。")
        cfg["data"] = self.data_page.values()
        if self.model_kind.currentIndex() == 0:
            if self.graph.pending_template:
                raise ValueError("模板有未应用的修改。请在网络结构页点击“应用模板修改”确认当前层列表。")
            if not self.graph.nodes:
                raise ValueError("请至少添加一个网络层。")
            cfg["model"] = {"kind": "graph", "layers": deepcopy(self.graph.nodes)}
        else:
            if not self.python_file.value():
                raise ValueError("请指定模型源文件。")
            cfg["model"] = {"kind": "python", "path": self.python_file.value()}
        if self.weights.value():
            cfg["weights"] = self.weights.value()
        if self.reference.value():
            cfg["reference"] = self.reference.value()
        cfg["train"] = {
            "device": self.device.currentData(),
            "optimizer": self.optimizer.currentData(),
            "lr": self.lr.value(),
            "decay": self.decay.value(),
            "batch": self.batch.value(),
            "seed": self.seed.value(),
            "steps": self.steps.value(),
            "interval": self.interval.value(),
            "deterministic": self.strict.isChecked(),
            "cudnn_tf32": self.tf32.isChecked(),
            "validate_every": self.val.value(),
        }
        return cfg

    def check_config(self):
        try:
            cfg = self.values()
        except (OSError, ValueError, KeyError, TypeError) as ex:
            self.failed(str(ex))
            return
        self.checked_config = deepcopy(cfg)
        self._clear_preview()
        self.feedback.clear()
        self.preview_info.setText("正在检查数据与模型…")
        self.check.setEnabled(False)
        self.confirm_btn.setEnabled(False)
        self.inspect.setEnabled(False)
        self.bridge.send("preview_config", {"config": cfg}, self.checked, on_error=self.failed)

    def failed(self, err):
        if not isValid(self):
            return
        self._clear_preview()
        self.preview_info.setText("未通过检查")
        self.feedback.setText(err[:380])
        self.feedback.setStyleSheet(f"color:{ORANGE};")
        self.check.setEnabled(True)
        self.confirm_btn.setEnabled(True)

    def checked(self, data):
        if not isValid(self):
            return
        self.preview = data
        self.structure.set_state(data, "")
        self._highlight(self.graph.list.currentRow())
        self.output_tabs.setTabText(1, "连接图" if data["model"]["graph"] else "调用顺序")
        d = data["data"]
        self.preview_info.setText(
            f"{d['n']:,} 个样本   ·   {len(d['classes'])} 类    ·    {shape(d['shape'])}\n"
            + f"训练 {d['splits']['train']:,}    验证 {d['splits']['val']:,}    测试 {d['splits']['test']:,}"
        )
        populate(
            self.layers,
            [
                (
                    r["name"],
                    TYPE_NAMES.get(r["type"], r["type"]),
                    shape(r["shape"]),
                    ("共享 " + r["shared_with"] if r.get("shared_with") else f"{r['count']:,}"),
                )
                for r in data["model"]["layers"]
            ],
            {0: TEAL},
        )
        ref = data["reference"]
        self.feedback.setText(
            f"前向检查通过    ·    {data['model']['parameters']:,} 个参数"
            + (f"\n最大参考偏差 {max(ref.values()):.3g}" if ref else "\n未指定外部参考输出")
        )
        self.feedback.setStyleSheet(f"color:{TEAL};")
        self.inspect.setEnabled(True)
        self.check.setEnabled(True)
        self.confirm_btn.setEnabled(True)
        self.invalidate_preview()

    def accept(self):
        try:
            self.config = self.values()
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.failed(str(exc))
            return
        super().accept()
