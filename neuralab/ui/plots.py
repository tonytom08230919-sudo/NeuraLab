"""Small native Qt charts. Every coordinate is derived from a numerical array."""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFontMetrics,
    QImage,
    QLinearGradient,
    QPainter,
    QPen,
    QPolygonF,
)
from PySide6.QtSvg import QSvgGenerator
from PySide6.QtWidgets import QFileDialog, QMenu, QSizePolicy, QToolTip, QWidget

from .theme import (
    BG,
    BORDER,
    GRID,
    INNER,
    QUIET,
    SUB,
    SURFACE,
    TEAL,
    TEXT,
    font,
    num,
    pct,
)

AC = Qt.AlignmentFlag.AlignCenter
AL = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
AR = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
NONE = Qt.PenStyle.NoPen
EMPTY = Qt.BrushStyle.NoBrush
LEFT = Qt.MouseButton.LeftButton


def color(name, alpha=255):
    c = QColor(name)
    c.setAlpha(int(alpha))
    return c


def pen(name, width=1, alpha=255, dashed=False):
    p = QPen(color(name, alpha))
    p.setWidthF(width)
    p.setCapStyle(Qt.PenCapStyle.RoundCap)
    if dashed:
        p.setDashPattern([4.0, 3.0])
    return p


def text(p, rect, message, ink=QUIET, size=12, align=AC, mono=False, bold=False):
    p.setPen(QColor(ink))
    p.setFont(font(size, bold, mono))
    p.drawText(rect, align, str(message))


def line(p, x1, y1, x2, y2):
    p.drawLine(QPointF(float(x1), float(y1)), QPointF(float(x2), float(y2)))


def rounded(p, r, fill, edge=None, radius=6):
    p.setPen(pen(edge) if edge else NONE)
    p.setBrush(QColor(fill) if isinstance(fill, str) else fill)
    p.drawRoundedRect(r, radius, radius)


def image_rgb(rgb):
    a = np.ascontiguousarray(np.clip(rgb, 0, 255), dtype=np.uint8)
    h, w = a.shape[:2]
    return QImage(a.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()


def nice(x):
    if abs(x) < 1e-11:
        return "0"
    return f"{x:.3g}"


def ticks(lo, hi, steps=5):
    raw = max(hi - lo, 1.0e-12) / max(steps, 1)
    order = 10 ** math.floor(math.log10(raw))
    step = next(v * order for v in (1, 2, 2.5, 5, 10, 20) if v * order >= raw)
    return np.arange(math.ceil((lo - 1.0e-10 * step) / step) * step, hi + step * 1.0e-8, step)


class Canvas(QWidget):
    def __init__(self):
        super().__init__()
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(100, 70)
        self.placeholder = "等待计算"
        self.mouse = None
        self.export_title = "图表"

    def paintEvent(self, event):
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
            self.draw(p, QRectF(self.rect()))
        finally:
            p.end()

    def draw(self, p, r):
        text(p, r, self.placeholder)

    def contextMenuEvent(self, event):
        menu = QMenu(self)
        menu.addAction("导出 SVG 图表", lambda: self.export())
        menu.addAction("导出 PNG 图像", lambda: self.export(kind="png"))
        menu.exec(event.globalPos())
        menu.deleteLater()

    def export(self, path=None, kind="svg"):
        if not path:
            path, _ = QFileDialog.getSaveFileName(
                self, "导出当前视图", self.export_title + "." + kind, f"{kind.upper()} (*.{kind})"
            )
        if not path:
            return
        if kind == "png":
            self.grab().save(str(path))
            return
        gen = QSvgGenerator()
        gen.setFileName(str(path))
        gen.setTitle(self.export_title)
        gen.setSize(self.size())
        gen.setViewBox(self.rect())
        p = QPainter(gen)
        try:
            p.fillRect(self.rect(), QColor(SURFACE))
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            self.draw(p, QRectF(self.rect()))
        finally:
            p.end()

    def leaveEvent(self, event):
        self.mouse = None
        self.update()

    def mouseMoveEvent(self, event):
        self.mouse = event.position()
        self.update()


class Curve(Canvas):
    selected = Signal(float)

    def __init__(self, compact=False):
        super().__init__()
        self.compact = compact
        self.series = []
        self.playhead = None
        self.marks = []
        self.xrange = self.yrange = None
        self.labels = ("", "")
        self.percentage = False
        self.rect_ = QRectF()
        self.legend = True
        self.axis_y = 0
        self.discrete = False

    def set(self, series, xlabel="", ylabel="", xr=None, yr=None, percent=False, cursor=None, marks=()):
        self.series = []
        for name, x, y, col in series:
            xx = np.asarray(x, dtype=float)
            yy = np.asarray(y, dtype=float)
            keep = np.isfinite(xx) & np.isfinite(yy)
            if keep.any():
                if not self.discrete:
                    self.series.append((name, xx[keep], yy[keep], col))
                    continue
                pieces = np.flatnonzero(np.diff(keep.astype(int)) != 0) + 1
                for chunk in np.split(np.arange(len(xx)), pieces):
                    if len(chunk) and keep[chunk[0]]:
                        self.series.append((name, xx[chunk], yy[chunk], col))
        self.xrange, self.yrange = xr, yr
        self.playhead = cursor
        self.marks = marks
        self.labels = xlabel, ylabel
        self.percentage = percent
        self.export_title = ylabel or xlabel or "曲线"
        self.update()

    def _xy(self, v):
        return self.rect_.left() + (v - self.lo) * self.rect_.width() / (self.hi - self.lo)

    def _value(self, x):
        return self.lo + (x - self.rect_.left()) * (self.hi - self.lo) / self.rect_.width()

    def draw(self, p, r):
        if not self.series:
            return super().draw(p, r)
        s = self.series
        lo, hi = self.xrange or (min(x.min() for _, x, _, _ in s), max(x.max() for _, x, _, _ in s))
        if hi <= lo:
            hi = lo + 1
        if self.yrange:
            lower, upper = self.yrange
        else:
            lower = min(y.min() for _, _, y, _ in s)
            upper = max(y.max() for _, _, y, _ in s)
            pad = max((upper - lower) * 0.08, abs(upper) * 0.015, 1e-6)
            lower = lower - pad if lower < 0 else max(lower - pad, 0.0)
            upper += pad
        self.lo, self.hi = lo, hi
        rec = r.adjusted(
            46 if self.compact else 59, 8 if self.compact else 33, -13, -19 if self.compact else -38
        )
        self.rect_ = rec
        if rec.width() < 10 or rec.height() < 10:
            return
        X = self._xy
        Y = lambda val: rec.bottom() - (val - lower) * rec.height() / (upper - lower)
        for v in ticks(lower, upper, 2 if self.compact else min(8, max(3, int(rec.height() / 45)))):
            p.setPen(pen(GRID, 0.8, 170))
            line(p, rec.left(), Y(v), rec.right(), Y(v))
            text(
                p,
                QRectF(0, Y(v) - 10, rec.left() - 8, 20),
                nice(100 * v) + "%" if self.percentage else nice(v),
                QUIET,
                11 if self.compact else 12,
                AR,
                True,
            )
        xticks = ticks(lo, hi, max(2, int(rec.width() / 92)))
        if self.discrete:
            measured = np.unique(np.concatenate([x for _, x, _, _ in s]))
            if len(measured) <= max(2, int(rec.width() / 50)) and (
                len(measured) == 1 or np.diff(X(measured)).min() >= 38
            ):
                xticks = measured
            elif np.all(measured == np.floor(measured)):
                xticks = xticks[xticks == np.floor(xticks)]
        for v in xticks:
            p.setPen(pen(GRID, 0.7, 125))
            line(p, X(v), rec.top(), X(v), rec.bottom())
            text(
                p,
                QRectF(min(X(v) - 30, r.width() - 60), rec.bottom() + 1, 60, 16),
                str(int(v)) if v == int(v) else nice(v),
                QUIET,
                11 if self.compact else 12,
                AC,
                True,
            )
        if not self.compact:
            text(p, QRectF(rec.left(), r.bottom() - 21, rec.width(), 20), self.labels[0], SUB)
            text(p, QRectF(6, 1, r.width() - 12, 23), self.labels[1], SUB, 12, AL)
            right = rec.right()
            if self.legend:
                shown = set()
                for name, _, _, col in reversed(s):
                    if not name or name in shown:
                        continue
                    shown.add(name)
                    width = QFontMetrics(font(12)).horizontalAdvance(name) + 14
                    text(p, QRectF(right - width, 0, width, 23), name, col, 12, AR)
                    right -= width + 6
        p.save()
        p.setClipRect(rec.adjusted(-2, -4, 2, 4))
        for i, (name, x, y, col) in enumerate(s):
            pts = QPolygonF([QPointF(float(u), float(v)) for u, v in zip(X(x), Y(y))])
            if len(pts) > 1:
                if len(s) == 1 and not self.discrete:
                    grad = QLinearGradient(0, rec.top(), 0, rec.bottom())
                    grad.setColorAt(0, color(col, 60))
                    grad.setColorAt(1, color(col, 0))
                    fill = QPolygonF(pts)
                    fill.append(QPointF(pts[-1].x(), rec.bottom()))
                    fill.append(QPointF(pts[0].x(), rec.bottom()))
                    p.setBrush(grad)
                    p.setPen(NONE)
                    p.drawPolygon(fill)
                p.setPen(
                    pen(
                        col,
                        1.0 if not name else 1.5 if self.compact else 2,
                        62 if not name else 215 if len(s) > 1 else 250,
                    )
                )
                p.setBrush(EMPTY)
                p.drawPolyline(pts)
            if name and (len(s[i][1]) < 32 or (self.discrete and len(pts) < rec.width() / 11)):
                p.setPen(pen(col, 1.5))
                p.setBrush(QColor(SURFACE))
                for pt in pts:
                    p.drawEllipse(pt, 2.7, 2.7)
            elif len(pts) == 1:
                p.setPen(NONE)
                p.setBrush(color(col, 105))
                p.drawEllipse(pts[0], 2.3, 2.3)
        for step in self.marks:
            p.setPen(pen(QUIET, 1.4))
            line(p, X(step), rec.bottom() - 4, X(step), rec.bottom() + 2)
        if self.playhead is not None:
            p.setPen(pen(TEAL, 1.2, 220, True))
            line(p, X(self.playhead), rec.top(), X(self.playhead), rec.bottom())
            for _, x, y, col in s:
                if self.playhead in x:
                    p.setPen(pen(SURFACE, 1.2))
                    p.setBrush(QColor(col))
                    p.drawEllipse(QPointF(X(self.playhead), Y(y[np.argmin(abs(x - self.playhead))])), 4, 4)
        p.restore()
        if self.mouse and rec.contains(self.mouse):
            at = self._value(self.mouse.x())
            ix = min((x[np.argmin(abs(x - at))] for _, x, _, _ in s), key=lambda z: abs(z - at))
            if self.xrange and self.compact:
                ix = round(at)
            p.setPen(pen(SUB, 1, 160, True))
            line(p, X(ix), rec.top(), X(ix), rec.bottom())
            desc = [(f"{ix:.6g}", TEXT)]
            for name, x, y, col in s:
                if not name:
                    continue
                idx = int(np.argmin(abs(x - ix)))
                val = pct(y[idx]) if self.percentage else num(y[idx], 5)
                if abs(x[idx] - ix) < 1.0e-6:
                    desc.append((f"{name}  {val}", col))
            if self.compact:
                desc = [("   ".join(v for v, c in desc), TEXT)]
            w = max(QFontMetrics(font(12)).horizontalAdvance(n) for n, _ in desc) + 20
            x0 = min(X(ix) + 10, rec.right() - w)
            rounded(p, QRectF(x0, rec.top(), w, 20 * len(desc) + 8), BG, BORDER)
            for i, (name, c) in enumerate(desc):
                text(p, QRectF(x0 + 10, rec.top() + 4 + i * 20, w - 12, 20), name, c, 12, AL)

    def mousePressEvent(self, event):
        if event.button() == LEFT and self.series and self.rect_.contains(event.position()):
            self.selected.emit(float(self._value(event.position().x())))


class Bars(Canvas):
    selected = Signal(int)

    def __init__(self):
        super().__init__()
        self.base = self.edit = None
        self.k = 0
        self.log = False
        self.setMinimumHeight(95)
        self.export_title = "奇异值谱"

    def set(self, base, edit, k):
        self.base, self.edit, self.k = base, edit, k
        self.update()

    def index(self, x):
        return int(np.clip((x - 4) / (self.width() - 8) * len(self.base), 0, len(self.base) - 1))

    def draw(self, p, r):
        vals = self.base
        if vals is None or not len(vals):
            return super().draw(p, r)
        rec = r.adjusted(4, 14, -4, -18)
        hi = max(float(vals[0]), float(self.edit[0]), 1.0e-12)

        def scaled(y):
            if self.log:
                return max(0.0, 1 + math.log10(max(float(y) / hi, 1.0e-6)) / 6)
            return float(y) / hi

        n = len(vals)
        for t in [0, 0.5, 1]:
            p.setPen(pen(BORDER, 0.8, 175))
            line(
                p, rec.left(), rec.bottom() - rec.height() * t, rec.right(), rec.bottom() - rec.height() * t
            )
        stride = rec.width() / n
        for values, col in ((vals, QUIET), (self.edit, TEAL)):
            p.setPen(NONE)
            for i, y in enumerate(values[:n]):
                h = rec.height() * scaled(y)
                x = rec.left() + i * stride
                p.fillRect(
                    QRectF(x, rec.bottom() - h, max(0.6, stride - min(1.8, stride * 0.25)), h),
                    color(col, 235 if col == TEAL else 100),
                )
        at = rec.left() + self.k * stride
        p.setPen(pen(TEAL, 1, 190, True))
        line(p, at, rec.top() - 7, at, rec.bottom() + 1)
        for i in sorted(set([1, n] + ([n // 2] if n > 5 else []))):
            align = AL if i == 1 else AR if i == n else AC
            x = (
                rec.left()
                if i == 1
                else rec.right() - 40
                if i == n
                else rec.left() + (i - 0.5) * stride - 20
            )
            text(p, QRectF(x, rec.bottom() + 2, 40, 16), i, QUIET, 11, align, True)
        if self.mouse:
            i = self.index(self.mouse.x())
            p.fillRect(
                QRectF(rec.left() + i * stride, rec.top(), max(2, stride), rec.height()), color(TEXT, 55)
            )
            msg = (
                f"σ{i + 1}    {vals[i]:.4g} → {self.edit[i]:.4g}"
                if i < len(self.edit)
                else f"σ{i + 1}    {vals[i]:.4g}"
            )
            text(p, QRectF(0, -3, r.width(), 17), msg, TEXT, 12, AR, True)

    def mousePressEvent(self, event):
        if self.base is not None and event.button() == LEFT:
            self.selected.emit(self.index(event.position().x()) + 1)


class Heatmap(Canvas):
    selected = Signal(int, int)
    hovered = Signal(int, int)

    def __init__(self):
        super().__init__()
        self.array = self.img = None
        self.key = "数值"
        self.mode = "signed"
        self.lim = 1.0
        self.coord = QRectF()
        self.focus = None
        self.square = False
        self.axis = True
        self.names = None
        self.setMinimumSize(90, 78)

    def set(self, arr, mode="signed", name="数值", limit=None, names=None):
        self.mode, self.key, self.names = mode, name, names
        self.export_title = name
        self.focus = None
        self.img = self.array = None
        if arr is None or not np.asarray(arr).size:
            self.update()
            return
        a = np.asarray(arr)
        if mode == "image" and a.ndim == 3 and a.shape[0] == 1:
            a = a[0]
        if a.ndim == 1:
            a = a[None, :]
        if mode == "rgb" and a.ndim == 3 and a.shape[0] == 3:
            self.array = a.mean(0)
            self.img = image_rgb(a.transpose(1, 2, 0) * 255)
            self.lim = 1.0
        else:
            if a.ndim > 2:
                a = a.reshape(a.shape[0], -1)
            self.array = a
            safe = np.nan_to_num(a.astype(float))
            self.lim = float(limit or np.max(abs(safe)) or 1.0)
            z = np.clip(safe / self.lim, -1, 1)
            if mode == "image":
                rgb = np.repeat((np.clip(safe, 0.0, 1.0) * 255)[..., None], 3, axis=-1)
            elif mode == "positive":
                rgb = np.array([19.0, 31.0, 48.0]) + np.sqrt(np.maximum(0, z[..., None])) * [
                    68.0,
                    190.0,
                    148.0,
                ]
            else:
                gain = np.sqrt(np.abs(z))[..., None]
                rgb = (
                    np.array([24.0, 35.0, 50.0])
                    + np.where(z[..., None] >= 0, [226.0, 133.0, 55.0], [65.0, 140.0, 200.0]) * gain
                )
            rgb[~np.isfinite(a)] = [9, 15, 22]
            self.img = image_rgb(rgb)
        self.update()

    def point(self, pos):
        if self.array is None or not self.coord.contains(pos) or not self.coord.width():
            return None
        h, w = self.array.shape
        return (
            min(h - 1, int(h * (pos.y() - self.coord.top()) / self.coord.height())),
            min(w - 1, int(w * (pos.x() - self.coord.left()) / self.coord.width())),
        )

    def draw(self, p, r):
        if self.img is None:
            return super().draw(p, r)
        h, w = self.array.shape
        rec = r.adjusted(25, 3, -3, -22) if self.axis else r.adjusted(2, 2, -2, -2)
        if self.square:
            side = max(1, min(rec.width(), rec.height()))
            rec = QRectF(rec.center().x() - side / 2, rec.center().y() - side / 2, side, side)
        self.coord = rec
        p.drawImage(rec, self.img)
        p.setBrush(EMPTY)
        p.setPen(pen(BORDER, 0.9))
        p.drawRect(rec)
        cw, ch = rec.width() / w, rec.height() / h
        if self.axis:
            for i in np.unique(np.linspace(0, h - 1, max(2, min(6, int(rec.height() / 35))), dtype=int)):
                y = np.clip(rec.top() + (i + 0.5) * ch, rec.top() + 5, rec.bottom() - 5)
                text(
                    p,
                    QRectF(rec.left() - 34, y - 9, 29, 18),
                    self.names[i] if self.names is not None else i,
                    QUIET,
                    11,
                    AR,
                    True,
                )
            for j in np.unique(np.linspace(0, w - 1, max(2, min(6, int(rec.width() / 42))), dtype=int)):
                x = np.clip(rec.left() + (j + 0.5) * cw, rec.left() + 3, rec.right() - 9)
                text(
                    p,
                    QRectF(x - 19, rec.bottom() + 3, 38, 17),
                    self.names[j] if self.names is not None else j,
                    QUIET,
                    11,
                    AC,
                    True,
                )
        if min(cw, ch) > 11:
            p.setPen(pen(INNER, 0.8, 90))
            for i in range(1, h):
                line(p, rec.left(), rec.top() + i * ch, rec.right(), rec.top() + i * ch)
            for j in range(1, w):
                line(p, rec.left() + j * cw, rec.top(), rec.left() + j * cw, rec.bottom())
        if min(cw, ch) > 3 and not np.isfinite(self.array).all():
            p.setPen(pen(QUIET, 0.8, 85))
            for i, j in np.argwhere(~np.isfinite(self.array))[:15000]:
                line(
                    p,
                    rec.left() + j * cw,
                    rec.top() + (i + 1) * ch,
                    rec.left() + (j + 1) * cw,
                    rec.top() + i * ch,
                )
        for pos, ink in ((self.focus, TEAL), (self.point(self.mouse) if self.mouse else None, TEXT)):
            if pos is None:
                continue
            i, j = pos
            x, y = rec.left() + j * cw, rec.top() + i * ch
            p.setPen(pen(ink, 1, 100))
            line(p, x + cw / 2, rec.top(), x + cw / 2, rec.bottom())
            line(p, rec.left(), y + ch / 2, rec.right(), y + ch / 2)
            p.setPen(pen(ink, 1.4))
            p.setBrush(EMPTY)
            p.drawRect(QRectF(x, y, max(3.0, cw), max(3.0, ch)))

    def mouseMoveEvent(self, event):
        super().mouseMoveEvent(event)
        pt = self.point(event.position())
        if pt:
            i, j = pt
            self.hovered.emit(i, j)
            a, b = (self.names[i], self.names[j]) if self.names is not None else pt
            v = self.array[pt]
            detail = num(v, 7) if np.isfinite(v) else "未测"
            QToolTip.showText(event.globalPosition().toPoint(), f"{self.key} [{a}, {b}]   {detail}", self)

    def mousePressEvent(self, event):
        pt = self.point(event.position())
        if pt and event.button() == LEFT:
            self.focus = pt
            self.update()
            self.selected.emit(*pt)
