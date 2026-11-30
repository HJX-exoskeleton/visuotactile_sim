"""InTac 右指尖刚体按压上位机。"""
import math
import os
import sys
from ctypes.util import find_library
from time import monotonic

if sys.platform.startswith('linux'):
    os.environ.setdefault('MUJOCO_GL', 'osmesa' if find_library('OSMesa') else 'egl')

import cv2
import mujoco
from PyQt5.QtCore import Qt, QLibraryInfo, QTimer
from PyQt5.QtGui import QFont, QFontDatabase, QImage, QPixmap
from PyQt5.QtWidgets import (QApplication, QComboBox, QDoubleSpinBox, QFormLayout, QGridLayout,
                             QGroupBox, QHBoxLayout, QLabel, QMainWindow, QPushButton,
                             QScrollArea, QSizePolicy, QSpinBox, QTabWidget, QVBoxLayout, QWidget)

from contact_view import StableOpticalDisplay, press_highlight
from optics import tactile_views
from real_camera import MAX_AGE, RightCamera, camera_devices
from objects import OBJECTS
from plots import CameraThresholdPlot, ComparisonPlot, ThresholdPlot, PlotPanel, tactile_signals
from tactile import CLEARANCE_MM, MAX_DEPTH_MM, FRAME_PERIOD, ContactThresholds, RightFingertip


MAX_SWING_DEG = 15.


class ThresholdControls(QWidget):
    def __init__(self, limits, max_area, on_change):
        super().__init__()
        self.inputs = {}
        grid = QGridLayout(self)
        for i, (key, title, maximum, step) in enumerate((
                ('pressure', '压力增量阈值', 1000., 1.), ('flow', '光流增量阈值（px）', 100., .1),
                ('score', '接触分数阈值', 100., .1), ('min_area', '最小接触面积（像素）', max_area, 100))):
            if key == 'min_area':
                spin = QSpinBox()
                spin.setRange(1, maximum)
            else:
                spin = QDoubleSpinBox()
                spin.setDecimals(3)
                spin.setRange(.001, maximum)
            spin.setSingleStep(step)
            spin.setKeyboardTracking(False)
            spin.setValue(getattr(limits, key))
            label = QLabel(title)
            label.setBuddy(spin)
            grid.addWidget(label, i//2, 2*(i%2))
            grid.addWidget(spin, i//2, 2*(i%2)+1)
            self.inputs[key] = spin

        def apply():
            on_change(ContactThresholds(**{key: spin.value() for key, spin in self.inputs.items()}))

        for spin in self.inputs.values():
            spin.valueChanged.connect(apply)


class ImageLabel(QLabel):
    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(160, 100)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.setStyleSheet('background:#131d2a;color:#dce5ef;')
        self.source = QPixmap()

    def display(self, image, fmt):
        height, width = image.shape[:2]
        self.source = QPixmap.fromImage(QImage(image.data, width, height, image.strides[0], fmt))
        self.fit_image()

    def placeholder(self, text):
        self.source = QPixmap()
        self.setText(text)

    def fit_image(self):
        if not self.source.isNull():
            self.setPixmap(self.source.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.fit_image()


class SceneLabel(ImageLabel):
    def __init__(self, move, zoom):
        super().__init__()
        self.move_camera = move
        self.zoom_camera = zoom
        self.drag = None
        self.setToolTip('左键拖动旋转，右键拖动平移，滚轮缩放')

    def mousePressEvent(self, event):
        if event.button() in (Qt.LeftButton, Qt.RightButton):
            self.drag = (event.button(), event.pos())
            event.accept()

    def mouseMoveEvent(self, event):
        if self.drag is None:
            return
        button, start = self.drag
        delta = event.pos() - start
        self.drag = (button, event.pos())
        height = max(1, self.pixmap().height() if self.pixmap() else self.height())
        action = (mujoco.mjtMouse.mjMOUSE_ROTATE_V if button == Qt.LeftButton
                  else mujoco.mjtMouse.mjMOUSE_MOVE_V)
        self.move_camera(action, delta.x() / height, delta.y() / height)

    def mouseReleaseEvent(self, event):
        self.drag = None

    def wheelEvent(self, event):
        self.zoom_camera(.9 ** (event.angleDelta().y() / 120))
        event.accept()


class Console(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('InTac · 右指尖真机与仿真')
        self.resize(1160, 800)
        self.sim = RightFingertip()
        self.renderer = mujoco.Renderer(self.sim.model, height=320, width=640)
        self.camera = mujoco.MjvCamera()
        self.camera.lookat[:] = (0, -0.011, -0.009)
        self.camera.distance = 0.105
        self.camera.azimuth = 170
        self.camera.elevation = -18

        root = QWidget()
        self.setCentralWidget(root)
        layout = QHBoxLayout(root)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        side = QWidget()
        sidebar = QVBoxLayout(side)
        scroll.setWidget(side)
        layout.addWidget(scroll)
        camera_box = QGroupBox('右指尖 · 真机相机')
        camera_form = QGridLayout(camera_box)
        self.camera_source = QComboBox()
        self.camera_source.setEditable(True)
        self.camera_source.setToolTip('选择或输入右指尖相机设备，如 /dev/video14')
        self.camera_refresh = QPushButton('刷新')
        self.camera_connect = QPushButton('连接相机')
        self.camera_zero = QPushButton('空载重标定')
        self.camera_zero.setEnabled(False)
        self.camera_status = QLabel('未连接')
        self.camera_status.setWordWrap(True)
        camera_form.addWidget(self.camera_source, 0, 0)
        camera_form.addWidget(self.camera_refresh, 0, 1)
        camera_form.addWidget(self.camera_connect, 1, 0)
        camera_form.addWidget(self.camera_zero, 1, 1)
        camera_form.addWidget(self.camera_status, 2, 0, 1, 2)
        sidebar.addWidget(camera_box)
        self.real_camera = None
        self.real_frame = None
        self.real_draw_key = None
        self.real_detail = StableOpticalDisplay()
        self.camera_refresh.clicked.connect(self.refresh_devices)
        self.camera_connect.clicked.connect(self.toggle_camera)
        self.camera_zero.clicked.connect(self.zero_camera)
        self.refresh_devices()
        controls = QGroupBox('右指尖 · 物体运动')
        sidebar.addWidget(controls)
        form = QFormLayout(controls)
        self.object_choice = QComboBox()
        for key, title in OBJECTS.items():
            self.object_choice.addItem(title, key)
        form.addRow('测试物体', self.object_choice)
        self.motion = QComboBox()
        for label, key in [('法向往复按压', 'press'), ('X 往复平移 · 胶面宽度', 'x'),
                           ('Y 往复平移 · 指尖长度', 'y'), ('绕 Z 正反往复扭转', 'twist_swing')]:
            self.motion.addItem(label, key)
        self.motion.setToolTip('平移和扭转在设定压深下进行。从 +Z 侧看向胶面，正转为逆时针。')
        form.addRow('运动模式', self.motion)
        self.amplitude_label = QLabel('单侧幅度')
        self.amplitude = QDoubleSpinBox()
        form.addRow(self.amplitude_label, self.amplitude)
        self.amplitude_label.hide()
        self.amplitude.hide()
        self.slide_mm, self.swing_deg = 0.5, MAX_SWING_DEG
        self.depth = QDoubleSpinBox()
        self.depth.setRange(0.05, MAX_DEPTH_MM)
        self.depth.setSingleStep(0.05)
        self.depth.setValue(0.8)
        self.depth.setSuffix(' mm')
        self.period = QDoubleSpinBox()
        self.period.setRange(1, 15)
        self.period.setSingleStep(0.5)
        self.period.setValue(3)
        self.period.setSuffix(' s')
        self.depth_label = QLabel('峰值压入量')
        form.addRow(self.depth_label, self.depth)
        self.period_label = QLabel('往复周期')
        form.addRow(self.period_label, self.period)
        self.start_motion = QPushButton('开始往复')
        for button, action in [(QPushButton('保持按压'), self.hold), (self.start_motion, self.cycle),
                               (QPushButton('卸载'), self.release)]:
            button.clicked.connect(action)
            form.addRow(button)
        self.status = QLabel()
        sidebar.addWidget(self.status)

        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, 1)
        live = QWidget()
        grid = QGridLayout(live)
        self.tabs.addTab(live, '同步画面')
        self.raw, self.heat = ImageLabel(), ImageLabel()
        self.scene = SceneLabel(self.move_camera, self.zoom_camera)
        self.view = QComboBox()
        for title, mode in [('热图 + 白色矢量', 'heatmap_white'), ('深蓝底 + 浅色矢量', 'vectors_white'),
                            ('深蓝底 + 彩色矢量', 'vectors_color'), ('热图 + 彩色矢量', 'heatmap_color'),
                            ('局部接触斑轮廓（细节）', 'contact_detail')]:
            self.view.addItem(title, mode)
        self.view.setCurrentIndex(self.view.findData('vectors_white'))
        visual = QGroupBox('触觉可视化 · 右侧')
        settings = QVBoxLayout(visual)
        settings.addWidget(self.view)
        self.framing = QComboBox()
        self.framing.addItem('真机取景 · 指尖向右', 'real_camera')
        self.framing.addItem('完整模块 · 全景', 'full_module')
        settings.addWidget(QLabel('仿真取景与成像'))
        settings.addWidget(self.framing)
        self.imaging = QComboBox()
        self.imaging.addItem('表面光学近似（原图）', 'surface')
        self.imaging.addItem('旧版相机渲染', 'legacy')
        self.imaging.addItem('旧版相机 · 胶体细节增强', 'enhanced')
        settings.addWidget(self.imaging)
        sidebar.addWidget(visual)
        sidebar.addStretch()
        scroll.setFixedWidth(side.sizeHint().width()+scroll.verticalScrollBar().sizeHint().width()+4)
        grid.addWidget(QLabel('右侧 · 仿真原图'), 0, 0)
        self.field_title = QLabel(self.view.currentText())
        grid.addWidget(self.field_title, 0, 1)
        grid.addWidget(self.raw, 1, 0)
        grid.addWidget(self.heat, 1, 1)
        self.real_raw, self.real_heat = ImageLabel(), ImageLabel()
        self.real_title = QLabel()
        grid.addWidget(QLabel('右侧 · 真机原图'), 2, 0)
        grid.addWidget(self.real_title, 2, 1)
        grid.addWidget(self.real_raw, 3, 0)
        grid.addWidget(self.real_heat, 3, 1)
        grid.addWidget(QLabel('MuJoCo 场景 · 左键旋转 / 右键平移 / 滚轮缩放'), 4, 0, 1, 2)
        grid.addWidget(self.scene, 5, 0, 1, 2)
        for row in (1, 3, 5):
            grid.setRowStretch(row, 1)
        press = QWidget()
        comparison = QGridLayout(press)
        self.press_raw, self.press_highlight = ImageLabel(), ImageLabel()
        comparison.addWidget(QLabel('右侧仿真原图'), 0, 0)
        comparison.addWidget(self.press_raw, 1, 0)
        comparison.addWidget(QLabel('按压高亮 · 局部相对空载变化（0–24 灰度级）'), 2, 0)
        comparison.addWidget(self.press_highlight, 3, 0)
        self.real_press_raw, self.real_highlight = ImageLabel(), ImageLabel()
        comparison.addWidget(QLabel('右侧真机原图'), 0, 1)
        comparison.addWidget(self.real_press_raw, 1, 1)
        comparison.addWidget(QLabel('真机按压高亮 · 相对空载（0–24 灰度级）'), 2, 1)
        comparison.addWidget(self.real_highlight, 3, 1)
        comparison.setRowStretch(1, 2)
        comparison.setRowStretch(3, 1)
        self.tabs.addTab(press, '按压原图对比')
        self.plot = ComparisonPlot()
        self.thresholds = ThresholdPlot()
        self.real_thresholds = CameraThresholdPlot()
        self.sim_limits = ContactThresholds()
        self.camera_limits = ContactThresholds()
        sim_controls = ThresholdControls(self.sim_limits, self.sim.zero_pressure.size, self.set_sim_limits)
        camera_controls = ThresholdControls(self.camera_limits, 320*240, self.set_camera_limits)
        for title, plot, controls in [('标定曲线', self.plot, None), ('仿真阈值判断曲线', self.thresholds, sim_controls),
                                      ('真机阈值判断曲线', self.real_thresholds, camera_controls)]:
            self.tabs.addTab(PlotPanel(title, plot, lambda: self.tabs.setCurrentIndex(0), controls), title)
        self.plot_start = monotonic()
        self.last_plot = -1.
        self.last_camera_plot = None
        self.timer = QTimer(self)
        self.timer.setInterval(33)
        self.timer.timeout.connect(self.update_frame)
        self.depth.valueChanged.connect(self.depth_changed)
        self.view.currentIndexChanged.connect(self.draw_field)
        self.imaging.currentIndexChanged.connect(self.draw_field)
        self.framing.currentIndexChanged.connect(self.change_framing)
        self.tabs.currentChanged.connect(self.draw_field)
        self.object_choice.currentIndexChanged.connect(self.switch_object)
        self.motion.currentIndexChanged.connect(self.change_motion)
        self.amplitude.valueChanged.connect(self.change_amplitude)
        self.last_sample = monotonic() - FRAME_PERIOD
        self.release()
        self.timer.start()

    def refresh_devices(self):
        previous = self.camera_source.currentText().strip()
        devices = camera_devices()
        self.camera_source.clear()
        self.camera_source.addItems(devices)
        default = '/dev/video14'
        self.camera_source.setEditText(previous or (default if default in devices or not devices else devices[0]))

    def toggle_camera(self):
        if self.real_camera is not None:
            self.real_camera.stop_event.set()
            self.camera_connect.setEnabled(False)
            self.camera_zero.setEnabled(False)
            self.poll_camera()
        else:
            source = self.camera_source.currentText().strip()
            if not source:
                self.camera_status.setText('请选择或输入右相机设备')
                return
            self.clear_camera_plots()
            self.real_camera = RightCamera(source, self.camera_limits)
            self.camera_source.setEnabled(False)
            self.camera_refresh.setEnabled(False)
            self.camera_connect.setText('断开相机')
            self.camera_zero.setEnabled(True)
            self.real_camera.start()
            self.poll_camera()
        self.draw_field()

    def zero_camera(self):
        self.real_camera.recalibrate()
        self.clear_camera_plots()
        self.poll_camera()
        self.draw_field()

    def poll_camera(self):
        camera = self.real_camera
        if camera is None:
            return
        frame, message = camera.snapshot()
        if not camera.is_alive():
            _, message = camera.snapshot()
            frame = None
            if camera.stop_event.is_set():
                message = '未连接'
            self.real_camera = None
            self.camera_source.setEnabled(True)
            self.camera_refresh.setEnabled(True)
            self.camera_connect.setEnabled(True)
            self.camera_connect.setText('连接相机')
            self.camera_zero.setEnabled(False)
        elif camera.stop_event.is_set():
            frame, message = None, '正在断开相机'
        elif frame is not None and monotonic()-frame.timestamp > MAX_AGE:
            frame, message = None, '等待右相机新帧'
        if frame is None or not frame.signals:
            self.real_detail.reset()
        self.real_frame = frame
        self.camera_status.setText(message)

    def draw_camera(self):
        tab = self.tabs.currentIndex()
        if tab not in (0, 1):
            return
        mode = self.view.currentData()
        frame = self.real_frame
        status = self.camera_status.text()
        key = (tab, mode, frame.timestamp if frame else None, status)
        if self.real_draw_key == key:
            return
        self.real_draw_key = key
        raw, field = (self.real_raw, self.real_heat) if tab == 0 else (self.real_press_raw, self.real_highlight)
        if frame is None:
            raw.placeholder(status)
            field.placeholder(status)
            return
        raw.display(frame.raw, QImage.Format_BGR888)
        if not frame.signals:
            field.placeholder(status)
            return
        if tab == 1:
            image = press_highlight(frame.raw, frame.reference)
        elif mode == 'contact_detail':
            image = self.real_detail.render(frame.raw, frame.reference, mode, frame_id=frame.number,
                                            noise_profile=frame.optical_noise)
        else:
            self.real_detail.reset_tracking()
            _, image = tactile_views(dict(frame=frame.raw, flow=frame.flow, pressure=frame.pressure,
                                          display_noise_std=frame.noise), heatmap_gain=3., noise_floor=2.,
                                     min_area=100, show_all_vectors=True, heatmap_gamma=2.5,
                                     vectors_only=mode.startswith('vectors'), colored_vectors=mode.endswith('color'))
        field.display(image, QImage.Format_BGR888)

    def clear_camera_plots(self):
        self.plot.camera_history.clear()
        self.real_thresholds.history.clear()
        self.last_camera_plot = None
        self.plot.update()
        self.real_thresholds.update()

    def set_sim_limits(self, limits):
        self.sim_limits = limits
        self.thresholds.set_limits(limits)
        self.last_plot = -1.

    def set_camera_limits(self, limits):
        self.camera_limits = limits
        self.real_thresholds.set_limits(limits)
        if self.real_camera is not None:
            self.real_camera.set_thresholds(limits)

    def switch_object(self):
        sim = RightFingertip(self.object_choice.currentData())
        # MuJoCo 3.x frees GL objects in the current context. Close the old
        # renderer before constructing the new one, which makes its context current.
        self.renderer.close()
        self.renderer = mujoco.Renderer(sim.model, height=320, width=640)
        self.sim = sim
        self.clear_plots()
        self.release()

    def clear_plots(self):
        self.clear_camera_plots()
        self.plot.history.clear()
        self.thresholds.history.clear()
        self.plot_start = monotonic()
        self.last_plot = -1.

    def change_framing(self):
        self.clear_plots()
        self.update_frame()

    def draw_field(self):
        self.field_title.setText('仿真 · '+self.view.currentText())
        self.real_title.setText('真机 · '+self.view.currentText())
        self.draw_camera()
        if self.tabs.currentIndex() == 0:
            raw, heat = self.sim.views(self.frame, self.view.currentData(),
                                       self.framing.currentData(), self.imaging.currentData())
            self.raw.display(raw, QImage.Format_BGR888)
            self.heat.display(heat, QImage.Format_BGR888)
        elif self.tabs.currentIndex() == 1:
            self.press_raw.display(self.frame.raw, QImage.Format_BGR888)
            self.press_highlight.display(self.frame.highlight[120:360, 60:524].copy(), QImage.Format_BGR888)

    def draw_scene(self):
        self.renderer.update_scene(self.sim.data, camera=self.camera)
        self.sim.skin.display(self.renderer.scene, self.sim.indent, self.sim.displacement)
        self.scene.display(self.renderer.render(), QImage.Format_RGB888)

    def move_camera(self, action, dx, dy):
        mujoco.mjv_moveCamera(self.sim.model, action, dx, dy, self.camera)
        self.draw_scene()

    def zoom_camera(self, factor):
        self.camera.distance = max(.018, min(.5, self.camera.distance * factor))
        self.draw_scene()

    def depth_changed(self):
        if self.mode == '保持':
            self.update_frame()

    def change_motion(self):
        key = self.motion.currentData()
        self.amplitude_label.setVisible(key != 'press')
        self.amplitude.setVisible(key != 'press')
        self.depth_label.setText('峰值压入量' if key == 'press' else '保持压入量')
        label, low, high, step, unit, value = '单侧行程', .01, 5., .1, ' mm', self.slide_mm
        if key == 'twist_swing':
            label, low, high, step, unit, value = '单侧摆角', .1, MAX_SWING_DEG, 1., ' °', self.swing_deg
        self.amplitude_label.setText(label)
        self.amplitude.blockSignals(True)
        self.amplitude.setRange(low, high)
        self.amplitude.setSingleStep(step)
        self.amplitude.setSuffix(unit)
        self.amplitude.setValue(value)
        self.amplitude.blockSignals(False)
        self.release()

    def change_amplitude(self, value):
        key = self.motion.currentData()
        if key == 'twist_swing':
            self.swing_deg = value
        else:
            self.slide_mm = value
        if self.mode == '保持':
            self.update_frame()

    def release(self):
        self.mode = '已卸载'
        self.phase = 0.
        self.period.setEnabled(True)
        self.amplitude.setEnabled(True)
        self.update_frame()

    def hold(self):
        self.mode = '保持'
        self.period.setEnabled(True)
        self.amplitude.setEnabled(True)
        self.update_frame()

    def cycle(self):
        if self.mode == '往复':
            return
        self.mode = '往复'
        self.motion_period = self.period.value()
        if self.motion.currentData() == 'press':
            self.phase = 0.
        self.started = monotonic() - self.phase * self.motion_period
        self.period.setEnabled(False)
        self.amplitude.setEnabled(False)
        self.update_frame()

    def update_frame(self):
        now = monotonic()
        key = self.motion.currentData()
        travel = -CLEARANCE_MM
        x = y = twist = 0.
        if self.mode == '往复':
            self.phase = ((now - self.started) / self.motion_period) % 1.
        if self.mode != '已卸载':
            travel = self.depth.value()
            angle = 2 * math.pi * self.phase
            if key == 'press' and self.mode == '往复':
                travel = -CLEARANCE_MM + (travel + CLEARANCE_MM) * (1 - math.cos(angle)) / 2
            elif key == 'x':
                x = self.slide_mm * math.sin(angle)
            elif key == 'y':
                y = self.slide_mm * math.sin(angle)
            elif key == 'twist_swing':
                twist = self.swing_deg * math.sin(angle)
        self.sim.model.site('twist_indicator').rgba[3] = float(key.startswith('twist'))
        self.frame = self.sim.sample(travel, max(now - self.last_sample, 1e-6), self.framing.currentData(),
                                     x_mm=x, y_mm=y, twist_deg=twist, thresholds=self.sim_limits)
        self.last_sample = now
        self.poll_camera()
        if now - self.last_plot >= .1:
            fx, fy, _, rotation = tactile_signals(self.frame.flow)
            self.plot.append(now-self.plot_start, (fx, fy, self.frame.pressure.mean(), rotation, *self.sim.wrench()))
            self.thresholds.append(now-self.plot_start, self.frame.scores)
            camera_frame = self.real_frame
            if camera_frame is not None and camera_frame.signals:
                if camera_frame.timestamp != self.last_camera_plot:
                    t = max(0., camera_frame.timestamp - self.plot_start)
                    self.plot.camera_history.append((t, camera_frame.signals))
                    self.real_thresholds.append(t, camera_frame.scores)
                    self.last_camera_plot = camera_frame.timestamp
            elif self.real_thresholds.history:
                gap = (math.nan,) * 4
                self.plot.camera_history.append((now-self.plot_start, gap))
                self.real_thresholds.append(now-self.plot_start, gap)
            self.last_plot = now
        self.draw_field()
        if self.tabs.currentIndex() == 0:
            self.draw_scene()
        state = '接触' if self.frame.depth_mm > 0 else '空载'
        position = ''
        if key in ('x', 'y'):
            position = f'\n{key.upper()} 位移  {x if key == "x" else y:+.2f} mm'
        elif key.startswith('twist'):
            position = f'\nZ 转角  {twist:+.1f}°'
        detected = '接触' if self.sim_limits.in_contact(self.frame.scores) else '未触发'
        self.status.setText(f'{self.mode}  ·  几何{state}\n触觉判定  {detected}\n几何压入  {self.frame.depth_mm:.2f} mm\n'
                            f'胶面压痕  {self.sim.indent.max()*1000:.2f} mm{position}')

    def closeEvent(self, event):
        self.timer.stop()
        if self.real_camera is not None:
            self.real_camera.stop_event.set()
            self.real_camera.join(timeout=.5)
        self.renderer.close()
        super().closeEvent(event)


def main():
    cv2.setNumThreads(2)
    os.environ['QT_QPA_PLATFORM_PLUGIN_PATH'] = QLibraryInfo.location(QLibraryInfo.PluginsPath)
    app = QApplication(sys.argv)
    if 'Noto Sans CJK SC' in QFontDatabase().families():
        app.setFont(QFont('Noto Sans CJK SC', 11))
    window = Console()
    window.show()
    return app.exec_()


if __name__ == '__main__':
    sys.exit(main())
