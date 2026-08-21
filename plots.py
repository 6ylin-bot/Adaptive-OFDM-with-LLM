"""Reusable Qt plotting widget (no matplotlib dependency).

Draws line / scatter / stem plots with a grid, title and axis labels using
QPainter -- fast enough for real-time updates (200-4096 points per frame).
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QWidget

MARGIN_LEFT = 46
MARGIN_RIGHT = 12
MARGIN_TOP = 24
MARGIN_BOTTOM = 26


class PlotWidget(QWidget):
    """A small line/scatter/stem plot widget."""

    def __init__(self, title: str = "", xlabel: str = "", ylabel: str = "",
                 parent=None):
        super().__init__(parent)
        self.title = title
        self.xlabel = xlabel
        self.ylabel = ylabel
        self._line_x: np.ndarray | None = None
        self._line_y: np.ndarray | None = None
        self._line_color = QColor(0, 100, 200)
        self._scatter_x: np.ndarray | None = None
        self._scatter_y: np.ndarray | None = None
        self._scatter_color = QColor(0, 102, 179)
        self._stem_x: np.ndarray | None = None
        self._stem_y: np.ndarray | None = None
        self._stem_color = QColor(204, 102, 0)
        self._hline_y: float | None = None
        self._hline_color = QColor(200, 30, 30)
        self._xlim: tuple | None = None
        self._ylim: tuple | None = None
        self.setMinimumHeight(140)
        self.setMinimumWidth(200)

    # ------------------------------------------------------------------
    # public data API (call from the GUI thread only)
    # ------------------------------------------------------------------
    def set_title(self, text: str) -> None:
        self.title = text
        self.update()

    def set_data(self, x=None, y=None, color=None) -> None:
        if y is None:
            y = x
            x = None
        self._line_y = np.asarray(y, dtype=float) if y is not None else None
        if x is not None:
            self._line_x = np.asarray(x, dtype=float)
        if color is not None:
            self._line_color = QColor(color)
        self._scatter_x = self._scatter_y = None
        self._stem_x = self._stem_y = None
        self.update()

    def set_scatter(self, x, y, color=None) -> None:
        self._scatter_x = np.asarray(x, dtype=float)
        self._scatter_y = np.asarray(y, dtype=float)
        if color is not None:
            self._scatter_color = QColor(color)
        self._line_x = self._line_y = None
        self._stem_x = self._stem_y = None
        self.update()

    def set_stem(self, x, y, color=None) -> None:
        self._stem_x = np.asarray(x, dtype=float)
        self._stem_y = np.asarray(y, dtype=float)
        if color is not None:
            self._stem_color = QColor(color)
        self._line_x = self._line_y = None
        self._scatter_x = self._scatter_y = None
        self.update()

    def set_hline(self, y: float | None) -> None:
        self._hline_y = None if y is None else float(y)
        self.update()

    def set_xlim(self, lo, hi) -> None:
        self._xlim = (float(lo), float(hi))
        self.update()

    def set_ylim(self, lo, hi) -> None:
        self._ylim = (float(lo), float(hi))
        self.update()

    def clear(self) -> None:
        self._line_x = self._line_y = None
        self._scatter_x = self._scatter_y = None
        self._stem_x = self._stem_y = None
        self.update()

    # ------------------------------------------------------------------
    def _data_bounds(self):
        xs, ys = [], []
        if self._line_y is not None and self._line_y.size:
            xs.append(self._line_x.min() if self._line_x is not None else 0.0)
            xs.append(self._line_x.max() if self._line_x is not None else max(1, self._line_y.size))
            ys.extend([np.nanmin(self._line_y), np.nanmax(self._line_y)])
        if self._scatter_x is not None and self._scatter_x.size:
            xs.extend([self._scatter_x.min(), self._scatter_x.max()])
            ys.extend([np.nanmin(self._scatter_y), np.nanmax(self._scatter_y)])
        if self._stem_x is not None and self._stem_x.size:
            xs.extend([self._stem_x.min(), self._stem_x.max()])
            ys.extend([np.nanmin(self._stem_y), np.nanmax(self._stem_y), 0.0])
        if self._hline_y is not None:
            ys.append(self._hline_y)
        return xs, ys

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        rect = QRectF(MARGIN_LEFT, MARGIN_TOP,
                      max(10, self.width() - MARGIN_LEFT - MARGIN_RIGHT),
                      max(10, self.height() - MARGIN_TOP - MARGIN_BOTTOM))

        xs, ys = self._data_bounds()
        if not ys:
            ys = [0.0, 1.0]
        if self._xlim:
            x0, x1 = self._xlim
        elif xs:
            x0, x1 = float(min(xs)), float(max(xs))
            if x1 - x0 < 1e-12:
                x1 = x0 + 1.0
        else:
            x0, x1 = 0.0, 1.0
        if self._ylim:
            y0, y1 = self._ylim
        else:
            y0, y1 = float(min(ys)), float(max(ys))
            if not np.isfinite(y0):
                y0, y1 = 0.0, 1.0
            if y1 - y0 < 1e-12:
                y1 = y0 + 1.0
            pad = (y1 - y0) * 0.08
            y0, y1 = y0 - pad, y1 + pad

        def map_x(v):
            return rect.left() + (float(v) - x0) / (x1 - x0) * rect.width()

        def map_y(v):
            return rect.bottom() - (float(v) - y0) / (y1 - y0) * rect.height()

        # background + grid
        painter.fillRect(rect, QColor(252, 252, 252))
        pen = QPen(QColor(220, 220, 220), 1)
        painter.setPen(pen)
        for g in range(5):
            gx = rect.left() + rect.width() * g / 4
            gy = rect.top() + rect.height() * g / 4
            painter.drawLine(QPointF(gx, rect.top()), QPointF(gx, rect.bottom()))
            painter.drawLine(QPointF(rect.left(), gy), QPointF(rect.right(), gy))
        painter.setPen(QPen(QColor(120, 120, 120), 1))
        painter.drawRect(rect)

        # axis labels
        painter.setPen(QPen(QColor(30, 30, 30), 1))
        font = painter.font()
        font.setPointSize(8)
        painter.setFont(font)
        if self.title:
            painter.drawText(QRectF(rect.left(), 2, rect.width(), 18),
                             Qt.AlignHCenter | Qt.AlignVCenter, self.title)
        if self.xlabel:
            painter.drawText(QRectF(rect.left(), self.height() - 18, rect.width(), 16),
                             Qt.AlignHCenter | Qt.AlignVCenter, self.xlabel)
        if self.ylabel:
            painter.drawText(QRectF(2, rect.top(), 40, rect.height()),
                             Qt.AlignVCenter | Qt.AlignHCenter, self.ylabel)
        # tick labels (4 divisions)
        for g in range(5):
            val = x0 + (x1 - x0) * g / 4
            painter.drawText(QRectF(rect.left() + rect.width() * g / 4 - 25,
                                    rect.bottom() + 2, 50, 14),
                             Qt.AlignHCenter | Qt.AlignTop,
                             f"{val:.3g}")
        # hline
        if self._hline_y is not None and np.isfinite(self._hline_y):
            dash = QPen(self._hline_color, 1, Qt.DashLine)
            painter.setPen(dash)
            hy = map_y(self._hline_y)
            painter.drawLine(QPointF(rect.left(), hy), QPointF(rect.right(), hy))

        # stem
        if self._stem_x is not None and self._stem_x.size:
            painter.setPen(QPen(self._stem_color, 1.2))
            base_y = map_y(0.0)
            for xv, yv in zip(self._stem_x, self._stem_y):
                painter.drawLine(QPointF(map_x(xv), map_y(yv)),
                                 QPointF(map_x(xv), base_y))

        # line
        if self._line_y is not None and self._line_y.size:
            painter.setPen(QPen(self._line_color, 1.4))
            pts = []
            n = self._line_y.size
            xs_arr = self._line_x if self._line_x is not None else np.arange(n)
            for xv, yv in zip(xs_arr, self._line_y):
                if np.isfinite(yv):
                    pts.append(QPointF(map_x(xv), map_y(yv)))
            if len(pts) > 1:
                painter.drawPolyline(pts)

        # scatter
        if self._scatter_x is not None and self._scatter_x.size:
            painter.setPen(QPen(self._scatter_color, 1))
            painter.setBrush(self._scatter_color)
            for xv, yv in zip(self._scatter_x, self._scatter_y):
                painter.drawEllipse(QPointF(map_x(xv), map_y(yv)), 1.6, 1.6)
        painter.end()
