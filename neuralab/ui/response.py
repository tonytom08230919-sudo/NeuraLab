"""Interactive measured rank × perturbation-radius cells."""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QLinearGradient
from PySide6.QtWidgets import QToolTip

from .plots import AC, AL, AR, EMPTY, LEFT, Canvas, pen, rounded, text
from .theme import SUB, TEAL, TEXT, num

MODES = {
    "delta_flip": "翻转率变化",
    "flip": "翻转率",
    "ever_flip": "累计翻转率",
    "delta_ever_flip": "累计翻转率变化",
    "first_flip": "首次测得翻转",
    "returned": "翻转后已恢复",
    "gained": "新增翻转",
    "lost": "消失翻转",
    "delta_acc": "扰动准确率变化",
    "noisy_acc": "扰动准确率",
    "prob_change": "概率 L₂ 变化",
}


def event_at(result, i, j, mode):
    """Pick an actual paired event, never synthesize a representative sample."""
    pred = result["noisy_pred"][i]
    flipped = pred != result["clean_pred"][:, :, None]
    gained = flipped[j] & ~flipped[-1]
    lost = ~flipped[j] & flipped[-1]
    effect = result["summary"][mode][i, j]
    if mode == "gained":
        mask = gained
    elif mode == "lost":
        mask = lost
    elif mode == "delta_flip":
        mask = gained if effect >= 0 else lost
        if not mask.any():
            mask = gained | lost
    elif mode == "flip":
        mask = flipped[j]
    elif mode in ("first_flip", "ever_flip", "delta_ever_flip", "returned"):
        first = result["first_flip_index"]
        seen = (first[j] >= 0) & (first[j] <= i)
        if mode == "first_flip":
            mask = first[j] == i
        elif mode == "returned":
            mask = seen & ~flipped[j]
        elif mode == "delta_ever_flip":
            base = first[result["base_index"]]
            other = (base >= 0) & (base <= i)
            mask = (seen & ~other) if effect >= 0 else (other & ~seen)
        else:
            mask = seen
    elif mode == "delta_acc":
        correct = pred == result["labels"][None, :, None]
        mask = (correct[j] & ~correct[-1]) if effect >= 0 else (correct[-1] & ~correct[j])
    elif mode == "noisy_acc":
        mask = pred[j] != result["labels"][:, None]
    else:
        # Probability shift is averaged over directions for each sample.
        return int(result["prob_change"][i, j].argmax()), None
    if mask.any():
        return divmod(int(mask.argmax()), mask.shape[1])
    return 0, None


class ResponseMap(Canvas):
    selected = Signal(int, int)

    def __init__(self):
        super().__init__()
        self.placeholder = "指定保留秩和扰动半径后点击计算"
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.cell = None
        self.bounds = QRectF()
        self.result = None
        self.hover = None
        self.mode = "delta_flip"
        self.export_title = "秩与扰动半径"

    def set(self, result, mode="delta_flip"):
        if self.result is not result:
            self.cell = None
            self.hover = None
        self.result = result
        self.mode = mode
        if result and self.cell is None:
            values = result["summary"]["delta_flip"]
            self.cell = tuple(map(int, np.unravel_index(np.abs(values).argmax(), values.shape)))
        self.update()

    def _value(self, val, unit=False):
        if self.mode == "prob_change":
            return num(val, 3)
        if self.mode.startswith("delta_"):
            return (f"{val * 100:+.2f}" if val else "0.00") + (" pp" if unit else "")
        return f"{val * 100:.2f}%"

    def paint_color(self, signed):
        base = np.array([28, 40, 55])
        if self.mode.startswith("delta_"):
            high = [38, 121, 191] if signed < 0 else [181, 82, 36]
        else:
            high = [11, 148, 128]
        return QColor(*map(int, base + (np.array(high) - base) * min(1, abs(signed))))

    def draw(self, p, r):
        if not self.result:
            return super().draw(p, r)
        grid = self.result["summary"][self.mode]
        nr, nk = grid.shape
        magnitude = float(np.abs(grid).max())
        span = magnitude or 1
        lo = -magnitude if self.mode.startswith("delta_") else 0.0
        b = self.bounds = r.adjusted(65, 38, -8, -38)
        if b.height() <= 0 or b.width() <= 0:
            return
        dw, dh = b.width() / nk, b.height() / nr
        text(p, QRectF(0, 3, 63, 25), "ε  /  k", SUB, 12, AC, True)
        for j, k in enumerate(self.result["ranks"]):
            key = "基准" if j == nk - 1 else str(k)
            text(
                p,
                QRectF(b.left() + j * dw, 3, dw, 25),
                key,
                TEAL if j == nk - 1 else SUB,
                12 if dw > 27 else 10,
            )
        for i, eps in enumerate(self.result["radii"]):
            text(p, QRectF(0, b.top() + i * dh, 55, dh), f"{eps:.4g}", SUB, 12 if dh > 16 else 10, AR, True)
            for j in range(nk):
                value = float(grid[i, j])
                c = QRectF(b.left() + j * dw, b.top() + i * dh, dw, dh).adjusted(1.2, 1.2, -1.2, -1.2)
                rounded(p, c, self.paint_color(value / span), None, 4)
                if dw > 49 and dh > 18:
                    formatted = self._value(value)
                    text(
                        p,
                        c,
                        formatted,
                        TEXT if abs(value / span) > 0.2 or self.cell == (i, j) else SUB,
                        12 if dw > 66 else 10,
                        AC,
                        True,
                        self.cell == (i, j),
                    )
                if (i, j) in (self.cell, self.hover):
                    p.setPen(pen(TEAL if (i, j) == self.cell else TEXT, 2 if (i, j) == self.cell else 1))
                    p.setBrush(EMPTY)
                    p.drawRoundedRect(c, 4, 4)
        caption = MODES[self.mode] + ("  /  pp" if self.mode.startswith("delta_") else "")
        text(p, QRectF(4, r.bottom() - 28, r.width() - 335, 22), caption, SUB, 12, AL)
        right = r.right() - 8
        grad = QLinearGradient(right - 210, 0, right - 72, 0)
        grad.setColorAt(0, self.paint_color(lo / span))
        if lo < 0:
            grad.setColorAt(0.5, self.paint_color(0))
        grad.setColorAt(1, self.paint_color(magnitude / span))
        rounded(p, QRectF(right - 210, r.bottom() - 20, 138, 7), grad, None, 3)
        text(p, QRectF(right - 288, r.bottom() - 28, 72, 22), self._value(lo), SUB, 11, AR, True)
        text(p, QRectF(right - 66, r.bottom() - 28, 66, 22), self._value(magnitude), SUB, 11, AL, True)

    def at(self, point):
        if not self.result or not self.bounds.contains(point) or self.bounds.isEmpty():
            return None
        nr, nk = self.result["summary"][self.mode].shape
        return min(nr - 1, math.floor((point.y() - self.bounds.top()) * nr / self.bounds.height())), min(
            nk - 1, math.floor((point.x() - self.bounds.left()) * nk / self.bounds.width())
        )

    def mouseMoveEvent(self, event):
        self.hover = hit = self.at(event.position())
        self.update()
        if hit:
            i, j = hit
            v = self.result["summary"][self.mode][i, j]
            name = "基准" if j == self.result["base_index"] else f"k = {self.result['ranks'][j]}"
            QToolTip.showText(
                event.globalPosition().toPoint(),
                f"{name}    ε = {self.result['radii'][i]:g}\n{MODES[self.mode]}    {self._value(v, True)}",
                self,
            )
        else:
            QToolTip.hideText()

    def leaveEvent(self, event):
        self.hover = None
        self.update()

    def mousePressEvent(self, event):
        hit = self.at(event.position())
        if hit and event.button() == LEFT:
            self.cell = hit
            self.selected.emit(*hit)
            self.update()

    def keyPressEvent(self, event):
        moves = {
            Qt.Key.Key_Left: (0, -1),
            Qt.Key.Key_Right: (0, 1),
            Qt.Key.Key_Up: (-1, 0),
            Qt.Key.Key_Down: (1, 0),
        }
        if self.result and self.cell and event.key() in moves:
            nr, nk = self.result["summary"][self.mode].shape
            i, j = self.cell
            a, b = moves[event.key()]
            self.cell = (min(nr - 1, max(0, i + a)), min(nk - 1, max(0, j + b)))
            self.selected.emit(*self.cell)
            self.update()
        else:
            super().keyPressEvent(event)
