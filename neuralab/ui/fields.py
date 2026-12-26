"""Interactive decision planes and orthographic views of sampled 3-D data."""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPolygonF

from .plots import (
    AC,
    AL,
    AR,
    EMPTY,
    LEFT,
    Canvas,
    color,
    image_rgb,
    line,
    nice,
    pen,
    rounded,
    text,
    ticks,
)
from .theme import (
    BG,
    BLUE,
    BORDER,
    COLORS,
    INNER,
    ORANGE,
    PINK,
    PURPLE,
    QUIET,
    SUB,
    TEAL,
    TEXT,
    num,
    pct,
)


def contours(field):
    """Marching squares, with sub-cell zero interpolation in a unit-square frame."""
    a = np.asarray(field)
    v = [a[:-1, :-1], a[:-1, 1:], a[1:, 1:], a[1:, :-1]]
    positive = [z >= 0 for z in v]
    cross = [positive[j] != positive[(j + 1) % 4] for j in range(4)]
    offsets = ((0, 0), (1, 0), (1, 1), (0, 1))
    h, w = a.shape
    edges = []
    for y, x in zip(*np.nonzero(np.any(cross, axis=0))):
        pts = []
        for i in range(4):
            if not cross[i][y, x]:
                continue
            j = (i + 1) % 4
            u = float(v[i][y, x])
            t = u / (u - float(v[j][y, x]))
            px = (x + offsets[i][0] * (1 - t) + offsets[j][0] * t) / (w - 1)
            py = (y + offsets[i][1] * (1 - t) + offsets[j][1] * t) / (h - 1)
            pts.append((px, 1 - py))
        if len(pts) == 4 and (a[y : y + 2, x : x + 2].mean() >= 0) != positive[0][y, x]:
            pts = pts[1:] + pts[:1]
        edges.extend(zip(pts[::2], pts[1::2]))
    return edges


def contour_path(segments, area):
    # Link adjacent pieces for a continuous dashed stroke.
    graph = {}

    def key(pt):
        return tuple(round(float(v), 8) for v in pt)

    for u, v in segments:
        a, b = key(u), key(v)
        graph.setdefault(a, []).append(b)
        graph.setdefault(b, []).append(a)
    path = QPainterPath()
    for start in sorted(graph, key=lambda k: len(graph[k])):
        current = start
        while graph[current]:
            path.moveTo(area.left() + area.width() * current[0], area.top() + area.height() * current[1])
            while graph[current]:
                nxt = graph[current].pop()
                graph[nxt].remove(current)
                current = nxt
                path.lineTo(
                    area.left() + area.width() * current[0], area.top() + area.height() * current[1]
                )
    return path


class Boundary(Canvas):
    chosen = Signal(int)
    dragged = Signal(int, float, float)
    hovered = Signal(str)

    def __init__(self):
        super().__init__()
        self.export_title = "分类边界"
        self.placeholder = "正在准备模型与样本"
        self.data = None
        self.rect_ = QRectF()
        self.zoom = 1.0
        self.pan = np.zeros(2)
        self.drag = None
        self.panning = None
        self.mode = 0
        self.positions = np.empty((0, 2))
        self.delta = None
        self.setMinimumSize(250, 175)
        self.setCursor(Qt.CursorShape.CrossCursor)

    def set(self, result):
        field = result["section"]
        if field is None:
            self.data = None
            self.update()
            return
        if self.data is None or result["data_hash"] != self.data["data_hash"]:
            self.zoom = 1.0
            self.pan[:] = 0
        self.data = result
        self.selected = result["trace"]["row"]
        self.delta = result["request"].get("sample", {}).get("plane_delta")
        if result["trace"]["input_delta"] > 0:
            original = result["trace"]["base"]["features"]["input"]["value"]
            perturbed = result["trace"]["perturbed"]["features"]["input"]["value"]
            self.delta = ((perturbed - original).reshape(-1) @ field["q"]).tolist()
        self.before = contours(field["base"])
        self.after = contours(field["edit"])
        self._recolor()
        self.update()

    def _recolor(self):
        if self.data is None:
            return
        section = self.data["section"]
        score = section["base" if self.mode == 1 else "edit"]
        val = np.tanh(score[::-1].astype(float) * 0.48)
        intensity = np.abs(val)[..., None]
        rgb = [15.0, 25.0, 37.0] + np.where(
            val[..., None] >= 0, [54.0, 19.0, 5.0], [7.0, 27.0, 64.0]
        ) * intensity
        if self.mode == 2:
            diff = ((section["base"] >= 0) != (section["edit"] >= 0))[::-1]
            rgb = rgb * 0.76 + diff[..., None] * [46.0, 73.0, 45.0]
        self.img = image_rgb(rgb)

    def change_mode(self, index):
        self.mode = index
        self._recolor()
        self.update()

    def reset(self):
        self.zoom = 1.0
        self.pan[:] = 0
        self.update()

    def _nearest(self, pt, cutoff=14.0):
        if self.data is None or not len(self.positions):
            return None
        d = np.linalg.norm(self.positions - [pt.x(), pt.y()], axis=1)
        i = int(d.argmin())
        return i if d[i] < cutoff else None

    def draw(self, p, r):
        if self.data is None:
            return super().draw(p, r)
        rec = r.adjusted(36, 9, -14, -27)
        if rec.width() < 20 or rec.height() < 30:
            return
        self.rect_ = rec
        data = self.data
        sec = data["section"]
        lo, hi = sec["low"], sec["high"]
        span = hi - lo
        X = lambda a: rec.left() + ((a - lo[0]) / span[0] * self.zoom + self.pan[0]) * rec.width()
        Y = lambda a: rec.bottom() - ((a - lo[1]) / span[1] * self.zoom + self.pan[1]) * rec.height()
        full = QRectF(X(lo[0]), Y(hi[1]), rec.width() * self.zoom, rec.height() * self.zoom)
        p.save()
        clip = QPainterPath()
        clip.addRoundedRect(rec, 5, 5)
        p.setClipPath(clip)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.drawImage(full, self.img)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        xt = ticks(
            lo[0] - self.pan[0] * span[0] / self.zoom,
            lo[0] + (1 - self.pan[0]) * span[0] / self.zoom,
            int(rec.width() / 69),
        )
        yt = ticks(
            lo[1] - self.pan[1] * span[1] / self.zoom,
            lo[1] + (1 - self.pan[1]) * span[1] / self.zoom,
            int(rec.height() / 48),
        )
        for val in xt:
            p.setPen(pen("#a0bddc", 1 if abs(val) < 1.0e-5 else 0.8, 60 if abs(val) < 1.0e-5 else 29))
            line(p, X(val), rec.top(), X(val), rec.bottom())
        for val in yt:
            p.setPen(pen("#a0bddc", 1 if abs(val) < 1.0e-5 else 0.8, 60 if abs(val) < 1.0e-5 else 29))
            line(p, rec.left(), Y(val), rec.right(), Y(val))
        p.setBrush(EMPTY)
        if self.mode != 1:
            path = contour_path(self.after, full)
            p.setPen(pen(TEAL, 6, 26))
            p.drawPath(path)
            p.setPen(pen(TEAL, 2.15))
            p.drawPath(path)
        if self.mode == 1 or data["operations"]:
            p.setPen(pen("#f0f4ff", 1.6, 215, True))
            p.drawPath(contour_path(self.before, full))
        coords = sec["coords"]
        self.positions = np.column_stack((X(coords[:, 0].astype(float)), Y(coords[:, 1].astype(float))))
        m = data["metrics"]
        labels = m["clean"]["label"]
        pred = m["clean" if self.mode == 1 else "modified"]["pred"]
        changed = m["clean"]["pred"] != m["modified"]["pred"]
        rad = max(1.4, min(5.0, 6.1 - math.log10(max(1, len(labels))) * 0.85))
        hover = self._nearest(self.mouse) if self.mouse else None
        for idx, (x, y) in enumerate(self.positions):
            if x < rec.left() - 6 or x > rec.right() + 6 or y < rec.top() - 6 or y > rec.bottom() + 6:
                continue
            pt = QPointF(x, y)
            positive = labels[idx] == sec["target"]
            tint = COLORS[int(labels[idx]) % len(COLORS)]
            if changed[idx] and self.mode != 1:
                p.setPen(pen(TEAL, 1.2))
                p.setBrush(EMPTY)
                p.drawEllipse(pt, rad + 2.5, rad + 2.5)
            if pred[idx] != labels[idx]:
                p.setPen(pen(PINK, 1.25))
                p.setBrush(EMPTY)
                p.drawEllipse(pt, rad + 1.4, rad + 1.4)
            p.setBrush(color(tint, 226))
            p.setPen(pen("#0c1826", 0.8, 220))
            if positive:
                z = rad * 1.26
                p.drawPolygon(
                    QPolygonF([QPointF(x - z, y), QPointF(x, y - z), QPointF(x + z, y), QPointF(x, y + z)])
                )
            else:
                p.drawEllipse(pt, rad, rad)
            if idx == hover or self.selected == int(m["rows"][idx]):
                p.setBrush(EMPTY)
                p.setPen(pen(TEXT, 1.5))
                p.drawEllipse(pt, rad + 4, rad + 4)
                p.setPen(pen(TEXT, 1, 110))
                p.drawEllipse(pt, rad + 7, rad + 7)
                if self.selected == int(m["rows"][idx]):
                    end = None
                    if self.delta is not None:
                        end = QPointF(X(coords[idx, 0] + self.delta[0]), Y(coords[idx, 1] + self.delta[1]))
                    if self.drag is not None and self.mouse:
                        end = self.mouse
                    if end:
                        p.setPen(pen(TEXT, 1.8, 210, True))
                        p.drawLine(pt, end)
                        p.setPen(pen(TEXT, 1.4))
                        p.setBrush(QColor(TEAL))
                        p.drawEllipse(end, 5, 5)
        if hover is not None and not self.drag:
            x, y = self.positions[hover]
            anchor = m["modified"]["pred"][hover]
            title = f"样本 {str(m['ids'][hover])[:18]}   ·   类别 {labels[hover]}"
            details = f"预测 {m['clean']['pred'][hover]} → {anchor}    {pct(m['modified']['prob'][hover, anchor], 1)}"
            x = min(max(rec.left() + 4, x + 12), rec.right() - 185)
            y = y + 15 if y < rec.top() + 65 else y - 62
            rounded(p, QRectF(x, y, 180, 53), color(BG, 240), BORDER)
            text(p, QRectF(x + 10, y + 4, 162, 21), title, TEXT, 12, AL)
            text(p, QRectF(x + 10, y + 25, 162, 21), details, TEAL, 12, AL)
        p.restore()
        p.setBrush(EMPTY)
        p.setPen(pen("#33465c", 1))
        p.drawRoundedRect(rec, 5, 5)
        for val in xt:
            text(p, QRectF(X(val) - 24, rec.bottom() + 3, 48, 20), nice(val), QUIET, 12, AC, True)
        for val in yt:
            text(p, QRectF(0, Y(val) - 9, rec.left() - 7, 18), nice(val), QUIET, 12, AR, True)
        text(p, QRectF(rec.right() - 55, rec.bottom() - 24, 48, 21), sec["axes"][0], SUB, 12, AR, True)
        text(p, QRectF(rec.left() + 9, rec.top() + 4, 55, 21), sec["axes"][1], SUB, 12, AL, True)

    def mousePressEvent(self, event):
        if self.data is None:
            return
        i = self._nearest(event.position())
        if event.button() == LEFT and i is not None:
            self.selected = int(self.data["metrics"]["rows"][i])
            self.drag = (i, event.position())
            self.delta = None
            self.update()
        elif event.button() in (LEFT, Qt.MouseButton.MiddleButton):
            self.panning = (event.position(), self.pan.copy())

    def mouseMoveEvent(self, event):
        super().mouseMoveEvent(event)
        if self.panning and self.rect_.width() > 0:
            start, old = self.panning
            d = event.position() - start
            self.pan = np.clip(
                old + [d.x() / self.rect_.width(), -d.y() / self.rect_.height()], 1 - self.zoom, 0.0
            )

    def mouseReleaseEvent(self, event):
        self.panning = None
        if self.drag is None:
            return
        _, start = self.drag
        self.drag = None
        d = event.position() - start
        if d.manhattanLength() < 4 or not self.data["section"]["exact"]:
            self.chosen.emit(self.selected)
        else:
            sec = self.data["section"]
            dv = (
                (sec["high"] - sec["low"])
                * [d.x() / self.rect_.width(), -d.y() / self.rect_.height()]
                / self.zoom
            )
            self.delta = dv.tolist()
            self.dragged.emit(self.selected, *self.delta)
        self.update()

    def wheelEvent(self, event):
        if not self.data or not self.rect_.contains(event.position()):
            return
        old = self.zoom
        self.zoom = max(1.0, min(20.0, self.zoom * 1.18 ** (event.angleDelta().y() / 120)))
        u = np.array(
            [
                (event.position().x() - self.rect_.left()) / self.rect_.width(),
                (self.rect_.bottom() - event.position().y()) / self.rect_.height(),
            ]
        )
        self.pan = np.clip(u - (u - self.pan) * self.zoom / old, 1 - self.zoom, 0.0)
        self.update()
        event.accept()

    def mouseDoubleClickEvent(self, event):
        self.reset()


class SpaceView(Canvas):
    """Orthogonal rotation of real PCA coordinates or triangulated loss samples."""

    selected = Signal(int)

    def __init__(self):
        super().__init__()
        self.data = None
        self.projected_xy = None
        self.start = None
        self.yaw = -0.48
        self.pitch = 0.41
        self.zoom = 1.0
        self.flat = False
        self.annotation = ""
        self.hovered = -1
        self.setMinimumSize(220, 190)
        self.setCursor(Qt.CursorShape.OpenHandCursor)

    def reset(self):
        self.zoom = 1.0
        self.yaw = -0.48
        self.pitch = 0.41
        self.update()

    def set(self, data):
        self.data = data
        self.projected_xy = None
        self.hovered = -1
        if data is None:
            self.update()
            return
        self.surface = data["kind"] == "surface"
        self.export_title = {"surface": "损失景观", "pca": "表示投影", "trajectory": "参数轨迹"}[
            data["kind"]
        ]
        if self.surface:
            axis = data["axis"]
            x, y = np.meshgrid(axis, axis)
            z = data["loss"]
            self.coords = np.stack([x, y, z], axis=-1).reshape(-1, 3)
            spread = np.maximum(np.ptp(self.coords, axis=0), 1.0e-12)
            self.values = (self.coords - (self.coords.min(0) + 0.5 * spread)) * [1.5, 1.5, 0.92] / spread
        else:
            self.coords = np.asarray(data["xyz"])
            spread = max(1.0e-10, np.ptp(self.coords, axis=0).max())
            self.values = (self.coords - (self.coords.min(0) + self.coords.max(0)) / 2) * 1.85 / spread
        self.reset()

    def _rotate(self, x):
        theta, phi = (0.0, 0.0) if self.flat else (self.yaw, self.pitch)
        a, b = math.cos(theta), math.sin(theta)
        h, k = math.cos(phi), math.sin(phi)
        u = x[:, 0] * a + x[:, 1] * b
        v = x[:, 1] * a - x[:, 0] * b
        if self.flat:
            return x.copy()
        return np.column_stack([u, h * x[:, 2] + k * v, h * v - k * x[:, 2]])

    def draw(self, p, r):
        if self.data is None:
            return super().draw(p, r)
        data = self.data
        rec = r.adjusted(2, 1, -2, -1)
        rounded(p, rec, INNER, BORDER)
        p.save()
        p.setClipRect(rec)
        scale = min(rec.width() * 0.38, rec.height() * (0.46 if self.flat else 0.52)) * self.zoom

        def project(a):
            b = self._rotate(np.asarray(a, dtype=float))
            b[:, 0] = rec.center().x() + scale * b[:, 0]
            b[:, 1] = rec.center().y() - scale * b[:, 1]
            return b

        ground = -0.55 if self.surface else -0.65
        for x in np.linspace(-1, 1, 9):
            for a, b in [([x, -1, ground], [x, 1, ground]), ([-1, x, ground], [1, x, ground])]:
                q = project([a, b])
                p.setPen(pen("#465c76", 0.85, 95 if x else 150))
                line(p, *q[0, :2], *q[1, :2])
        xyz = project(self.values)
        self.projected_xy = xyz[:, :2]
        if self.surface:
            n = len(data["axis"])
            faces = []
            for j in range(n - 1):
                for i in range(n - 1):
                    ix = j * n + i
                    ids = [ix, ix + 1, ix + n + 1, ix + n]
                    zz = xyz[ids]
                    t = float(np.clip(self.values[ids, 2].mean() / 0.92 + 0.5, 0, 1))
                    rgb = (
                        np.array([42, 78, 154]) * (1 - 2 * t) + np.array([62, 204, 184]) * 2 * t
                        if t < 0.5
                        else (
                            np.array([62, 204, 184]) * (2 - 2 * t) + np.array([255, 171, 100]) * (2 * t - 1)
                        )
                    )
                    faces.append((zz[:, 2].mean(), zz, rgb))
            for _, arr, rgb in sorted(faces, key=lambda f: f[0], reverse=True):
                p.setBrush(QColor(*map(int, rgb), 218))
                p.setPen(pen("#14263d", 0.85, 160))
                p.drawPolygon(QPolygonF([QPointF(x, y) for x, y, z in arr]))
            p.setBrush(QColor(TEXT))
            p.drawEllipse(QPointF(*xyz[len(xyz) // 2, :2]), 4, 4)
        elif data["kind"] == "trajectory":
            groups = {}
            for i, record in enumerate(data["points"]):
                groups.setdefault(record["run"], []).append(i)
            for j, ids in enumerate(groups.values()):
                c = [TEAL, BLUE, ORANGE, PURPLE][j % 4]
                p.setPen(pen(c, 1.9, 190))
                p.setBrush(EMPTY)
                p.drawPolyline(QPolygonF([QPointF(*xyz[i, :2]) for i in ids]))
                for k, i in enumerate(ids):
                    pt = QPointF(*xyz[i, :2])
                    p.setBrush(color(c, 100 + int(150 * (k + 1) / len(ids))))
                    p.setPen(pen(INNER, 1.1))
                    p.drawEllipse(pt, 4.5, 4.5)
                    if i in (ids[0], ids[-1]):
                        text(
                            p,
                            QRectF(pt.x() - 45, pt.y() - 29, 90, 20),
                            f"{data['points'][i]['step']} 步",
                            c,
                        )
        else:
            n = len(data["rows"])
            if len(xyz) == 2 * n:
                p.setPen(pen(TEAL, 0.75, 60))
                for i in range(0, n, max(1, n // 500)):
                    line(p, *xyz[i, :2], *xyz[i + n, :2])
            for i in np.argsort(xyz[:, 2])[::-1]:
                c = COLORS[int(data["labels"][i % n]) % len(COLORS)]
                s = 3.65 if i >= n else 3.15
                p.setPen(pen(c, 1.0, 190) if i >= n else pen(INNER, 0.5, 120))
                p.setBrush(EMPTY if i >= n else color(c, 175))
                p.drawEllipse(QPointF(*xyz[i, :2]), s, s)
        center = QPointF(55, rec.height() - 51)
        names = ("α", "β", "损失") if self.surface else ("PC1", "PC2", "PC3")
        for i, v in enumerate(self._rotate(np.eye(3))):
            if i == 2 and self.flat:
                continue
            color_ = [BLUE, TEAL, ORANGE][i]
            p.setPen(pen(color_, 1.6, 230))
            end = QPointF(center.x() + v[0] * 26, center.y() - v[1] * 26)
            p.drawLine(center, end)
            text(
                p,
                QRectF(center.x() + v[0] * 42 - 17, center.y() - v[1] * 42 - 10, 34, 20),
                names[i],
                color_,
                11,
            )
        self.hovered = -1
        if self.mouse and not self.start:
            dist = np.linalg.norm(self.projected_xy - [self.mouse.x(), self.mouse.y()], axis=1)
            i = int(dist.argmin())
            if dist[i] < 18:
                self.hovered = i
                x, y = self.projected_xy[i]
                p.setPen(pen(TEXT, 1.4))
                p.setBrush(EMPTY)
                p.drawEllipse(QPointF(x, y), 7, 7)
                if self.surface:
                    msg = f"α {num(self.coords[i, 0])}   β {num(self.coords[i, 1])}   损失 {num(self.coords[i, 2], 5)}"
                elif data["kind"] == "trajectory":
                    rec0 = data["points"][i]
                    msg = f"{rec0['name'][:14]}   ·   第 {rec0['step']} 步"
                else:
                    n = len(data["rows"])
                    msg = f"#{data['ids'][i % n]}    类别 {data['labels'][i % n]}    " + (
                        ("比较快照" if data.get("target") else "干预后") if i >= n else "基准"
                    )
                at = max(8, min(rec.width() - 267, x - 125))
                top = y - 42 if y > 47 else y + 15
                rounded(p, QRectF(at, top, 260, 30), BG, BORDER)
                text(p, QRectF(at, top, 260, 30), msg, TEXT)
        p.restore()

    def mousePressEvent(self, event):
        if event.button() == LEFT:
            self.start = (event.position(), self.yaw, self.pitch, self.hovered)
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, event):
        super().mouseMoveEvent(event)
        if self.start:
            offset = event.position() - self.start[0]
            self.yaw = self.start[1] + offset.x() * 0.009
            self.pitch = np.clip(self.start[2] + offset.y() * 0.009, -1.5, 1.5)

    def mouseReleaseEvent(self, event):
        if self.start and (event.position() - self.start[0]).manhattanLength() < 5 and self.start[3] >= 0:
            self.selected.emit(self.start[3])
        self.start = None
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.update()

    def wheelEvent(self, event):
        self.zoom = float(np.clip(self.zoom * 1.12 ** (event.angleDelta().y() / 120), 0.18, 6))
        self.update()

    def mouseDoubleClickEvent(self, event):
        self.reset()
