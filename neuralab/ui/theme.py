"""Shared desktop palette, typography, vector symbols and small widget factories."""

from __future__ import annotations

from PySide6.QtCore import QByteArray, QSize, Qt
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPalette, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

BG = "#0c1119"
SURFACE = "#121a25"
INNER = "#101722"
LIFT = "#192331"
BORDER = "#263343"
GRID = "#273448"
TEXT = "#edf4ff"
SUB = "#afbed2"
QUIET = "#8497b1"
TEAL = "#59e1c2"
BLUE = "#79abff"
ORANGE = "#ffad73"
PINK = "#f1879f"
PURPLE = "#bb9bff"
GOLD = "#f4ca74"
COLORS = [BLUE, ORANGE, TEAL, PURPLE, PINK, GOLD, "#62d4f2", "#abc969", "#fe89cf", "#a8afb9"]

PATHS = {
    "logo": "M12 2 21 7 21 17 12 22 3 17 3 7Z M3 7 12 12 21 7 M12 12V22 M3 17 12 2 21 17Z",
    "scope": "M2 4H22V20H2Z M2 9H22 M7 9V20 M17 9V20 M10 16 12 12 14 16",
    "nodes": "M5 6 12 12 19 5 M5 18 12 12 19 19 M7 6a2 2 0 1 1-4 0 2 2 0 1 1 4 0M7 18a2 2 0 1 1-4 0 2 2 0 1 1 4 0M14 12a2 2 0 1 1-4 0 2 2 0 1 1 4 0M21 5a2 2 0 1 1-4 0 2 2 0 1 1 4 0M21 19a2 2 0 1 1-4 0 2 2 0 1 1 4 0",
    "cube": "M12 2 21 7 21 17 12 22 3 17 3 7Z M3 7 12 12 21 7 M12 12V22",
    "layer": "M12 3 22 8 12 13 2 8Z M2 12 12 17 22 12 M2 16 12 21 22 16",
    "flask": "M8 3H16 M10 3V10L4 19Q3 21 6 21H18Q21 21 20 19L14 10V3 M7 15H17",
    "gpu": "M5 5H19V19H5Z M9 9H15V15H9Z M9 2V5M15 2V5M9 19V22M15 19V22M2 9H5M2 15H5M19 9H22M19 15H22",
    "plus": "M5 12H19 M12 5V19",
    "minus": "M5 12H19",
    "export": "M12 3V15M7 10 12 15 17 10M4 14V20H20V14",
    "save": "M4 3H16L21 8V21H3V3Z M8 3V10H16V3 M8 21V15H16V21",
    "branch": "M6 3V15C6 18 9 19 12 19H16 M6 10C6 7 9 6 12 6H16 M13 3 16 6 13 9 M13 16 16 19 13 22",
    "reset": "M3 10A9 9 0 1 1 5 18 M3 4V10H9",
    "back": "M13 6 6 12 13 18 M6 12H21",
    "undo": "M4 11H15A5 5 0 0 1 15 21H9 M9 6 4 11 9 16",
    "chart": "M3 4V20H21 M6 15 11 10 15 13 21 6",
    "settings": "M3 6H7M11 6H21M3 12H14M18 12H21M3 18H5M9 18H21M7 4H11V8H7ZM14 10H18V14H14ZM5 16H9V20H5Z",
    "rank": "M4 4V20 M8 7V20 M12 11V20 M16 15V20 M20 17V20",
    "play": "M7 4 20 12 7 20Z",
    "pause": "M8 5V19 M16 5V19",
    "step": "M5 5 15 12 5 19Z M19 5V19",
    "end": "M6 5 14 12 6 19 M18 5V19",
    "clock": "M21 12A9 9 0 1 1 3 12 9 9 0 1 1 21 12 M12 6V12L16 14",
    "snap": "M4 6H8L10 3H14L16 6H21V20H3V6Z M16 13A4 4 0 1 1 8 13 4 4 0 1 1 16 13",
    "grid": "M3 3H21V21H3Z M9 3V21 M15 3V21 M3 9H21 M3 15H21",
    "data": "M3 5Q12-1 21 5V19Q12 25 3 19Z M3 5Q12 11 21 5 M3 12Q12 18 21 12",
    "cross": "M7 7 17 17 M7 17 17 7",
    "target": "M20 12A8 8 0 1 1 4 12 8 8 0 1 1 20 12 M12 2V7 M12 17V22 M2 12H7M17 12H22M13 12A1 1 0 1 1 11 12 1 1 0 1 1 13 12",
    "folder": "M3 5H10L12 8H21L20 19H4Z",
    "info": "M21 12A9 9 0 1 1 3 12 9 9 0 1 1 21 12 M12 11V17 M12 7V7.5",
    "search": "M17 10A7 7 0 1 1 3 10 7 7 0 1 1 17 10 M15 15L21 21",
    "fit": "M3 9V3H9 M15 3H21V9 M3 15V21H9 M15 21H21V15",
    "arrow": "M5 12H19 M13 6 19 12 13 18",
    "up": "M5 15 12 8 19 15",
    "down": "M5 9 12 16 19 9",
    "file": "M5 3H14L19 8V21H5Z M14 3V8H19 M8 12H16 M8 16H15",
    "copy": "M8 8H21V21H8Z M15 5V3H3V15H5",
}


def icon(name, color=SUB, px=18, stroke=1.7):
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="24" height="24"><path d="{PATHS[name]}" stroke="{color}" stroke-width="{stroke}" stroke-linecap="round" stroke-linejoin="round" fill="none"/></svg>'
    img = QPixmap(px * 2, px * 2)
    img.fill(Qt.GlobalColor.transparent)
    renderer = QSvgRenderer(QByteArray(svg.encode()))
    p = QPainter(img)
    renderer.render(p)
    p.end()
    img.setDevicePixelRatio(2)
    return QIcon(img)


def font(size=13, bold=False, mono=False):
    f = QFont("Consolas" if mono else "Microsoft YaHei UI")
    f.setPixelSize(size)
    if bold:
        f.setWeight(QFont.Weight.DemiBold)
    return f


def apply_theme(app):
    import os
    from pathlib import Path

    from PySide6.QtCore import QDir
    from PySide6.QtGui import QFontDatabase

    if os.name == "nt" and not QFontDatabase.families():
        for path in ("msyh.ttc", "msyhbd.ttc", "consola.ttf", "consolab.ttf", "segoeui.ttf"):
            QFontDatabase.addApplicationFont(str(Path(os.environ["SystemRoot"]) / "Fonts" / path))
    app.setStyle("Fusion")
    QDir.setSearchPaths("neuricons", [str(Path(__file__).parent / "icons")])
    app.setFont(font())
    palette = QPalette()
    for role, color in [
        ("Window", BG),
        ("Base", INNER),
        ("AlternateBase", SURFACE),
        ("WindowText", TEXT),
        ("Text", TEXT),
        ("Button", LIFT),
        ("ButtonText", TEXT),
        ("Highlight", "#235b60"),
        ("HighlightedText", TEXT),
        ("ToolTipBase", LIFT),
        ("ToolTipText", TEXT),
        ("PlaceholderText", QUIET),
        ("Light", BORDER),
        ("Mid", GRID),
        ("Dark", INNER),
        ("Link", TEAL),
    ]:
        palette.setColor(getattr(QPalette.ColorRole, role), QColor(color))
    app.setPalette(palette)
    app.setStyleSheet(STYLE)


def box(vertical=True, margins=(0, 0, 0, 0), gap=8, parent=None):
    layout = QVBoxLayout(parent) if vertical else QHBoxLayout(parent)
    layout.setContentsMargins(*(margins if isinstance(margins, tuple) else [margins] * 4))
    layout.setSpacing(gap)
    return layout


def row(*items, gap=8, margins=0):
    layout = box(False, margins, gap)
    for x in items:
        if x is None:
            layout.addStretch(1)
        elif isinstance(x, int):
            layout.addSpacing(x)
        elif isinstance(x, (QHBoxLayout, QVBoxLayout)):
            layout.addLayout(x)
        else:
            layout.addWidget(x)
    return layout


def label(text="", color=TEXT, size=13, bold=False, mono=False, wrap=False):
    x = QLabel(text)
    x.setFont(font(size, bold, mono))
    x.setStyleSheet(f"color:{color};background:transparent;border:none;")
    x.setWordWrap(wrap)
    x.setTextFormat(Qt.TextFormat.PlainText)
    return x


def hint(text):
    return label(text, QUIET, 12, wrap=True)


def title(text):
    return label(text, TEXT, 15, True)


def btn(text="", symbol=None, kind="", tip=None):
    b = QPushButton(text)
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    if kind:
        b.setObjectName(kind)
    if symbol:
        b.setIcon(icon(symbol, "#072922" if kind == "primary" else TEAL if kind == "soft" else SUB, 17))
        b.setIconSize(QSize(17, 17))
    if tip:
        b.setToolTip(tip)
    if not text:
        b.setFixedSize(30, 30)
        b.setProperty("square", True)
        b.setAccessibleName(tip or symbol or "button")
    return b


def combo(items, key=None):
    q = QComboBox()
    q.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    for item in items:
        if isinstance(item, tuple):
            data, name = item
        else:
            data = name = item
        q.addItem(str(name), data)
    if key is not None:
        q.setCurrentIndex(max(0, q.findData(key)))
    return q


def spin(lo, hi, value, step=1, decimals=0):
    if decimals:
        x = QDoubleSpinBox()
        x.setDecimals(decimals)
    else:
        x = QSpinBox()
    x.setRange(lo, hi)
    x.setSingleStep(step)
    x.setValue(value)
    x.setKeyboardTracking(False)
    return x


def card(margins=14, gap=9, vertical=True, name="card"):
    widget = QFrame()
    widget.setObjectName(name)
    layout = box(vertical, margins, gap, widget)
    return widget, layout


def separator(vertical=False):
    s = QFrame()
    s.setObjectName("line")
    if vertical:
        s.setFixedWidth(1)
    else:
        s.setFixedHeight(1)
    return s


def scroller(child):
    s = QScrollArea()
    s.setFrameShape(QFrame.Shape.NoFrame)
    s.setWidgetResizable(True)
    s.setWidget(child)
    s.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    return s


def table(headers, *, rows=True):
    w = QTableWidget(0, len(headers))
    w.setHorizontalHeaderLabels(headers)
    w.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    w.horizontalHeader().setStretchLastSection(True)
    w.horizontalHeader().setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
    w.verticalHeader().setVisible(False)
    w.verticalHeader().setDefaultSectionSize(31)
    w.setShowGrid(False)
    w.setAlternatingRowColors(True)
    w.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    if rows:
        w.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        w.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    return w


def populate(w, rows, colors=None):
    w.setUpdatesEnabled(False)
    w.setRowCount(0)
    w.setRowCount(len(rows))
    for i, r in enumerate(rows):
        for j, value in enumerate(r):
            item = QTableWidgetItem(str(value))
            if colors and j in colors:
                item.setForeground(QColor(colors[j]))
            w.setItem(i, j, item)
    w.setUpdatesEnabled(True)


def num(value, digits=4):
    if value is None:
        return "—"
    return f"{value:.{digits}g}"


def pct(value, digits=2):
    return f"{100 * value:.{digits}f}%" if value is not None else "—"


def number_list(text, *, unique=False):
    values = []
    for chunk in text.replace("，", ",").replace(" ", ",").split(","):
        if not chunk:
            continue
        if "-" in chunk:
            a, b = map(int, chunk.split("-"))
            if not 0 <= a <= b <= 1_000_000:
                raise ValueError("编号范围不正确。")
            values.extend(range(a, b + 1))
        else:
            values.append(int(chunk))
    if unique and len(values) != len(set(values)):
        raise ValueError("种子编号不能重复。")
    return list(dict.fromkeys(values))


STYLE = """
QMainWindow, QDialog, QMessageBox { background: #0c1119; }
QWidget { color:#edf4ff; outline:none; }
QWidget:disabled { color:#65758b; }
QFrame#card, QFrame#rail, QFrame#top, QFrame#inner, QFrame#chip {
    background:#121a25; border:1px solid #263343; border-radius:9px;
}
QFrame#rail { border-radius:0; border:0; }
QFrame#top { border:0; border-bottom:1px solid #263343; border-radius:0; }
QFrame#inner { background:#101722; border-radius:6px; }
QFrame#chip { background:#182432; border:0; border-radius:6px; }
QFrame#line { border:0; background:#263343; }
QPushButton { padding:5px 11px; min-height:20px; border-radius:6px; border:1px solid #324258;
 background:#1b2635; color:#e3ebf6; }
QPushButton:hover { background:#25354a; border-color:#46607b; }
QPushButton:pressed { background:#132235; }
QPushButton:disabled { background:#17202d; color:#66768b; border-color:#263343; }
QPushButton:checked {color:#5de1c6; border-color:#307c73; background:#193a3d; }
QPushButton#primary { background:#60e2c3; color:#09261f; border-color:#60e2c3; font-weight:600; }
QPushButton#primary:hover { background:#8debd2; }
QPushButton#primary:pressed { background:#40bfa2; }
QPushButton#primary:disabled { color:#64a699; background:#183f3b; border-color:#284b46; }
QPushButton#soft { color:#63e1c6; background:#163432; border:1px solid #285b56; }
QPushButton#soft:hover { background:#204641; }
QPushButton#soft:disabled { color:#62928a; background:#162927; border-color:#253d3d; }
QPushButton#ghost { background:transparent; color:#acbcd1; border-color:transparent; padding:4px 7px; }
QPushButton#ghost:hover { background:#202e41; color:white; }
QPushButton#nav {background:transparent; color:#abbcd1; border:0; border-radius:0px;
 padding:0px 14px; border-bottom:2px solid transparent; font-size:14px; }
QPushButton#nav:hover { background:#1a2533; color:#edf4ff; }
QPushButton#nav:checked { color:#63e1c5; border-bottom:2px solid #60e2c3; background:#13252b; font-weight:600; }
QPushButton[square=true] { padding:0; min-height:0; }
QComboBox, QLineEdit, QAbstractSpinBox, QTextEdit, QPlainTextEdit {
  border-radius:5px; border:1px solid #2e3e52; padding:4px 7px; background:#0e1621;
  color:#e4edf8; selection-background-color:#246861; min-height:21px;
}
QComboBox:focus, QLineEdit:focus, QAbstractSpinBox:focus, QTextEdit:focus, QPlainTextEdit:focus {border-color:#49b9a1;}
QComboBox, QAbstractSpinBox {padding-right:4px;}
QComboBox:hover, QLineEdit:hover, QAbstractSpinBox:hover {border-color:#44637b;}
QComboBox::drop-down {border:none; width:20px; padding-right:2px;}
QComboBox::down-arrow {image:url(neuricons:down.svg); width:13px; height:13px;}
QSpinBox::up-button,QDoubleSpinBox::up-button,QSpinBox::down-button,QDoubleSpinBox::down-button {
 border:none; background:#152030; width:18px; margin-right:1px;
}
QSpinBox::up-button,QDoubleSpinBox::up-button {margin-top:1px;border-top-right-radius:4px;}
QSpinBox::down-button,QDoubleSpinBox::down-button {margin-bottom:1px;border-bottom-right-radius:4px;}
QSpinBox::up-arrow,QDoubleSpinBox::up-arrow {image:url(neuricons:up.svg);width:12px;height:12px;}
QSpinBox::down-arrow,QDoubleSpinBox::down-arrow {image:url(neuricons:down.svg);width:12px;height:12px;}
QSpinBox::up-button:hover,QDoubleSpinBox::up-button:hover,QSpinBox::down-button:hover,QDoubleSpinBox::down-button:hover {
 background:#294258;
}
QComboBox QAbstractItemView { background:#172231; color:#e4edf8; padding:4px;
 border:1px solid #37475e; selection-background-color:#1d514e; }
QComboBox QAbstractItemView::item { min-height:26px; }
QMenu, QToolTip {background:#1a2636; color:#e3edf8; padding:6px; border:1px solid #38516a; border-radius:5px;}
QMenu::item {padding:7px 28px 7px 14px;}
QMenu::item:selected {background:#235048;}
QMenu::separator {height:1px; background:#304157; margin:4px;}
QMenu::item:disabled {color:#74859a;}
QTabWidget::pane {border:0; background:transparent;}
QTabBar::tab {padding:7px 10px; margin:0 1px 2px 0; background:transparent; color:#a6b6cd; border:0;
 border-bottom:2px solid #263343; }
QTabBar::tab:selected {color:#60e2c3; border-bottom-color:#60e2c3; }
QTabBar::tab:hover {color:#fff; background:#172432; }
QSlider::groove:horizontal { background:#304054; height:5px; border-radius:2px; }
QSlider::sub-page:horizontal {background:#51cfb3; border-radius:2px; }
QSlider::handle:horizontal {background:#80f4d6; width:13px; margin:-5px 0; border-radius:7px; border:1px solid #172c33;}
QSlider::handle:horizontal:hover {background:white;}
QSlider::handle:horizontal:disabled {background:#516074;}
QSlider::sub-page:horizontal:disabled {background:#415268;}
QProgressBar {border:none; background:#2d3a4e; border-radius:2px; }
QProgressBar::chunk { background:#4bd4b7; border-radius:2px; }
QScrollArea, QScrollArea > QWidget > QWidget { border:none; background:transparent; }
QScrollBar {background:transparent; border:0;}
QScrollBar:vertical { width:9px; margin:1px; }
QScrollBar:horizontal {height:9px; margin:1px;}
QScrollBar::handle {background:#34445b; border-radius:3px; min-height:22px; min-width:22px;}
QScrollBar::handle:hover {background:#52718b;}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {height:0; width:0; background:transparent;}
QHeaderView::section {background:#1b2636; color:#9fb1ca; padding:6px 9px; border:0; border-right:1px solid #273546;}
QTableView,QTreeView,QListWidget {background:#0f1723; alternate-background-color:#131e2c;
 color:#dfebfb; border:1px solid #28374a; border-radius:5px; gridline-color:#233245; }
QTableView::item,QTreeView::item {padding:3px 6px;}
QTableView::item:selected,QTreeView::item:selected,QListWidget::item:selected {background:#214745; color:#9bf1dd;}
QCheckBox {color:#b6c7d9; spacing:7px; min-height:21px;}
QCheckBox::indicator {width:13px;height:13px;border-radius:3px;border:1px solid #456079;background:#0e1621;}
QCheckBox::indicator:checked {image:url(neuricons:check.svg); background:#17413c;border-color:#3c9886;}
QCheckBox::indicator:hover {border-color:#59e1c2;}
QSplitter::handle {background:transparent;}
QSplitter::handle:hover {background:#2b5c5d;}
QDockWidget {titlebar-close-icon:none; color:#9fb1ca; background:#121a25;}
QDockWidget::title {background:#192333; padding:6px;}
QDialogButtonBox QPushButton {min-width:70px;}
"""
