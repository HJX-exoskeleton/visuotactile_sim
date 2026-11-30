"""Qt 原生触觉阈值曲线；显示检测器原始分数，不改变控制信号。"""
from collections import deque
import math
from functools import lru_cache
import numpy as np
from PyQt5.QtCore import Qt, QRectF
from PyQt5.QtGui import QColor, QPainter, QPen, QPainterPath
from PyQt5.QtWidgets import QWidget, QLabel, QVBoxLayout, QPushButton


class ThresholdPlot(QWidget):
    titles = ('压力增量归一分数', '光流增量归一分数', '接触分数（取压力/光流最大值）', '接触连通区域（像素）')
    rows = 2
    integer_axes = (3,)
    legend = '右侧仿真 · 蓝线     阈值 · 红色虚线     最近 30 秒'

    color = '#1e88e5'

    def series(self):
        return [(self.history, self.color)]

    def threshold_values(self, index):
        return (self.area_threshold if index == 3 else self.score_threshold,)

    def axis_range(self, index, values, thresholds):
        return 0., max(1., max(thresholds, default=0.)*1.3, max(values, default=0.)*1.15)

    def format_tick(self, index, value):
        return f'{value:.0f}' if index in self.integer_axes else f'{value:.2f}'

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(400, 350)
        self.history = deque(maxlen=600)
        self.score_threshold = 2.5
        self.area_threshold = 1000
        self.window_seconds = 30.
        self.setToolTip('压力、光流与综合分数均为归一化分数，共用接触分数阈值（默认 2.5）；面积图使用最小接触面积。光流增量阈值影响分数归一化，不改变分数虚线。')

    def append(self, t, values):
        self.history.append((t, values))
        self.update()

    def set_limits(self, limits):
        self.score_threshold = limits.score
        self.area_threshold = limits.min_area
        self.history.clear()
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor('#ffffff'))
        painter.setPen(QColor('#263238'))
        painter.drawText(16, 24, self.legend)
        end = max(self.window_seconds, self.history[-1][0] if self.history else 0.)
        start = end-self.window_seconds
        width, height = (self.width()-34)/2, (self.height()-50)/self.rows
        for index, title in enumerate(self.titles):
            box = QRectF(12+index%2*width, 38+index//2*height, width-10, height-10)
            painter.setPen(QColor('#263238'))
            painter.drawText(box.adjusted(5, 0, 0, 0), Qt.AlignTop, title)
            thresholds = self.threshold_values(index)
            values = [side[index] for history, _ in self.series() for t, side in history
                      if t >= start and index < len(side) and math.isfinite(side[index])]
            ymin, ymax = self.axis_range(index, values, thresholds)
            span = ymax-ymin
            tick_labels = [self.format_tick(index, ymin+span*tick/4) for tick in range(5)]
            # 根据当前字体和最大数字宽度留边，像素数增大或缩放时不会截断。
            metrics = painter.fontMetrics()
            label_width = max(48, max(metrics.horizontalAdvance(text) for text in tick_labels)+8)
            label_height = max(28, metrics.height()+6)
            plot = box.adjusted(label_width+8, 30, -12, -35)
            if plot.width() < 10 or plot.height() < 10:
                continue
            for tick, text in enumerate(tick_labels):
                y = plot.bottom()-tick/4*plot.height()
                painter.setPen(QColor('#e3e8ed'))
                painter.drawLine(int(plot.left()), int(y), int(plot.right()), int(y))
                painter.setPen(QColor('#607d8b'))
                painter.drawText(QRectF(box.left(), y-label_height/2, label_width, label_height), Qt.AlignRight | Qt.AlignVCenter, text)
            painter.setPen(QPen(QColor('#d32f2f'), 1.5, Qt.DashLine))
            for threshold in thresholds:
                y = plot.bottom()-(threshold-ymin)/span*plot.height()
                painter.drawLine(int(plot.left()), int(y), int(plot.right()), int(y))
                painter.drawText(int(plot.left()+4), int(y-5), f'限值 {threshold:g}')
            painter.save()
            painter.setClipRect(plot)
            for history, color in self.series():
                path = QPainterPath()
                connected = False
                for t, side in history:
                    if index >= len(side):
                        break
                    value = side[index]
                    if t < start or not math.isfinite(value):
                        connected = False
                        continue
                    x = plot.left()+(t-start)/self.window_seconds*plot.width()
                    y = plot.bottom()-(value-ymin)/span*plot.height()
                    if connected:
                        path.lineTo(x, y)
                    else:
                        path.moveTo(x, y)
                    connected = True
                painter.setPen(QPen(QColor(color), 2))
                painter.drawPath(path)
            painter.restore()
            painter.setPen(QColor('#607d8b'))
            for tick in range(4):
                x = plot.left()+tick/3*plot.width()
                painter.drawText(QRectF(x-25, plot.bottom()+6, 50, 26), Qt.AlignCenter, f'{start+tick/3*self.window_seconds:.0f}s')
        painter.end()


class CameraThresholdPlot(ThresholdPlot):
    color = '#00855c'
    legend = '右侧真机 · 绿线     阈值 · 红色虚线     最近 30 秒'


class ComparisonPlot(ThresholdPlot):
    def __init__(self):
        super().__init__()
        self.camera_history = deque(maxlen=600)
        self.setToolTip('光学信号可对比右侧真机与仿真。Fx、Fy 和 Tz 来自 MuJoCo 接触求解器。')

    def series(self):
        return [*super().series(), (self.camera_history, CameraThresholdPlot.color)]

    titles = ('X 光流 / 位移（px，图像向右为正）', 'Y 光流 / 位移（px，图像向下为正）',
              '压力代理值（SDK 均值）', '光学扭转（mrad，图像顺时针为正）',
              '切向 Fx（N）', '切向 Fy（N）', '扭矩 Tz（N·m）')
    rows = 4
    integer_axes = ()
    legend = '蓝线 · 仿真　绿线 · 真机　｜　力与扭矩来自 MuJoCo　｜　最近 30 秒'

    def threshold_values(self, index):
        return ()

    def format_tick(self, index, value):
        return '0' if abs(value) < 1e-12 else f'{value:.3g}'

    def axis_range(self, index, values, thresholds):
        lo, hi = min([0., *values]), max([0., *values])
        pad = max(.001, (hi-lo)*.15)
        return lo-pad, hi+pad


class PlotWindow(QWidget):
    def __init__(self, panel):
        super().__init__(panel.window(), Qt.Window)
        self.panel = panel
        self.setWindowTitle(panel.title)
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.resize(1000, 800)
        layout = QVBoxLayout(self)
        button = QPushButton('返回主窗口标签页')
        button.clicked.connect(panel.restore)
        layout.addWidget(button)
        if panel.controls is not None:
            layout.addWidget(panel.controls)
        layout.addWidget(panel.plot, 1)

    def closeEvent(self, event):
        self.panel.restore(close_window=False)
        event.accept()


class PlotPanel(QWidget):
    """Move one live plot between its tab and a modeless window; keep its history."""
    def __init__(self, title, plot, on_detach, controls=None):
        super().__init__()
        self.title, self.plot, self.on_detach = title, plot, on_detach
        self.controls = controls
        self.detached_window = None
        self.body = QVBoxLayout(self)
        self.toggle_button = QPushButton('独立窗口显示')
        self.toggle_button.clicked.connect(self.toggle)
        self.body.addWidget(self.toggle_button)
        self.hint = QLabel('曲线正在独立窗口实时显示，关闭独立窗口可返回此标签页。')
        self.hint.setWordWrap(True)
        self.hint.hide()
        self.body.addWidget(self.hint)
        if self.controls is not None:
            self.body.addWidget(self.controls)
        self.body.addWidget(plot, 1)

    def toggle(self):
        if self.detached_window is not None:
            self.restore()
            return
        self.detached_window = PlotWindow(self)
        self.toggle_button.setText('收回曲线到标签页')
        self.hint.show()
        self.detached_window.show()
        self.on_detach()

    def restore(self, checked=False, *, close_window=True):
        window = self.detached_window
        if window is None:
            return
        self.detached_window = None
        if self.controls is not None:
            self.body.addWidget(self.controls)
            self.controls.show()
        self.body.addWidget(self.plot, 1)
        self.plot.show()
        self.hint.hide()
        self.toggle_button.setText('独立窗口显示')
        if close_window:
            window.close()


@lru_cache(maxsize=8)
def rotation_grid(height, width):
    y, x = np.indices((height, width), dtype=np.float64)
    rx, ry = x-x.mean(), y-y.mean()
    return rx, ry, float(np.sum(rx*rx + ry*ry))


def tactile_signals(flow):
    """光流相对位移；图像 Y 向下，扭转正为顺时针，单位相对 mrad。"""
    flow = np.nan_to_num(np.asarray(flow, dtype=np.float64))
    h, w = flow.shape[:2]
    my, mx = int(h*.03), int(w*.03)
    field = flow[my:h-my if my else h, mx:w-mx if mx else w]
    if not field.size:
        return 0., 0., 0., 0.
    fx, fy = np.mean(field, axis=(0, 1))
    rx, ry, denom = rotation_grid(*field.shape[:2])
    twist = float(np.sum(rx*(field[..., 1]-fy)-ry*(field[..., 0]-fx))) / denom if denom > 0 else 0.
    return float(fx), float(fy), float(np.hypot(fx, fy)), twist*1000
