"""Exercise the desktop entry points with Qt offscreen and a real MuJoCo renderer."""
import os
import sys
import unittest
from unittest.mock import MagicMock, patch
from time import monotonic, sleep
from pathlib import Path

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
from PyQt5.QtCore import QEvent, QPoint, QPointF, Qt, QLibraryInfo
from PyQt5.QtGui import QImage, QMouseEvent, QWheelEvent
from PyQt5.QtWidgets import QApplication

from app import Console


class ConsoleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(2)
        os.environ['QT_QPA_PLATFORM_PLUGIN_PATH'] = QLibraryInfo.location(QLibraryInfo.PluginsPath)
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.window = Console()
        self.window.show()
        self.app.processEvents()
        self.window.timer.stop()
        self.addCleanup(self.window.close)

    def drag(self, button):
        scene = self.window.scene
        for kind, xy in [(QEvent.MouseButtonPress, (100, 60)), (QEvent.MouseMove, (150, 90)),
                         (QEvent.MouseButtonRelease, (150, 90))]:
            event = QMouseEvent(kind, QPointF(*xy), Qt.NoButton if kind == QEvent.MouseMove else button,
                                Qt.NoButton if kind == QEvent.MouseButtonRelease else button, Qt.NoModifier)
            QApplication.sendEvent(scene, event)

    def test_camera_gestures_redraw_without_advancing_gel(self):
        w = self.window
        w.hold()
        before = w.sim.indent.copy()
        before_image = w.scene.source.toImage().copy()
        azimuth, elevation = w.camera.azimuth, w.camera.elevation
        self.drag(Qt.LeftButton)
        self.assertNotEqual(w.camera.azimuth, azimuth)
        self.assertNotEqual(w.camera.elevation, elevation)
        self.assertNotEqual(w.scene.source.toImage(), before_image)
        lookat = w.camera.lookat.copy()
        self.drag(Qt.RightButton)
        self.assertFalse(np.allclose(lookat, w.camera.lookat))
        distance = w.camera.distance
        event = QWheelEvent(QPointF(150, 90), QPointF(150, 90), QPoint(), QPoint(0, 120),
                            Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False)
        QApplication.sendEvent(w.scene, event)
        self.assertLess(w.camera.distance, distance)
        np.testing.assert_array_equal(w.sim.indent, before)

    def test_object_views_and_live_curves(self):
        w = self.window
        self.assertEqual(w.view.currentData(), 'vectors_white')
        self.assertEqual(w.heat.source.toImage().pixelColor(0, 0).getRgb()[:3], (19, 29, 42))
        w.cycle()
        w.object_choice.setCurrentIndex(w.object_choice.findData('square_ring'))
        self.assertEqual(w.mode, '已卸载')
        self.assertFalse(w.sim.indent.any())
        w.hold()
        self.assertEqual([w.view.itemData(i) for i in range(w.view.count())],
                         ['heatmap_white', 'vectors_white', 'vectors_color', 'heatmap_color', 'contact_detail'])
        self.assertFalse(any('（无矢量）' in w.view.itemText(i) for i in range(w.view.count())))
        self.assertEqual(w.view.itemText(w.view.findData('contact_detail')), '局部接触斑轮廓（细节）')
        for i in range(w.view.count()):
            w.view.setCurrentIndex(i)
            w.last_sample -= .1
            w.update_frame()
            self.assertFalse(w.heat.source.isNull())
        w.tabs.setCurrentIndex(1)
        self.assertFalse(w.press_highlight.source.isNull())
        for tab in (2, 3):
            w.tabs.setCurrentIndex(tab)
            panel = w.tabs.widget(tab)
            panel.toggle_button.click()
            self.assertTrue(panel.detached_window.isVisible())
            count = len(panel.plot.history)
            w.last_plot -= .2
            w.update_frame()
            self.assertGreater(len(panel.plot.history), count)
            self.assertTrue(np.isfinite(panel.plot.history[-1][1]).all())
            panel.detached_window.close()
            self.assertIs(panel.plot.parentWidget(), panel)

    def test_right_camera_calibration_views_curves_and_reconnect(self):
        w = self.window
        image = cv2.resize(cv2.rotate(w.sim.reference, cv2.ROTATE_90_CLOCKWISE), (640, 480))
        active = image.copy()
        capture = MagicMock()
        def read():
            sleep(.015)
            return active is not None, active

        def wait_for(check):
            deadline = monotonic()+6
            while monotonic() < deadline:
                w.poll_camera()
                if check():
                    return
                sleep(.01)
            self.fail(f'等待相机超时 · {w.camera_status.text()}')

        capture.read.side_effect = read
        with patch('real_camera.cv2.VideoCapture', return_value=capture):
            w.camera_connect.click()
            wait_for(lambda: w.real_frame is not None)
            w.draw_field()
            self.assertFalse(w.real_raw.source.isNull())
            self.assertTrue(w.real_heat.source.isNull())
            wait_for(lambda: w.real_frame is not None and w.real_frame.signals)
            np.testing.assert_array_equal(w.real_frame.reference, cv2.flip(image, 1))
            self.assertLess(abs(w.real_frame.signals[0]), .01)
            active = np.roll(image, 5, axis=1)
            wait_for(lambda: w.real_frame is not None and w.real_frame.signals[0] < -2)
            for mode in range(w.view.count()):
                w.view.setCurrentIndex(mode)
                w.draw_field()
                self.assertFalse(w.real_heat.source.isNull())
            w.tabs.setCurrentIndex(1)
            self.assertFalse(w.real_highlight.source.isNull())
            w.last_plot -= 1
            w.update_frame()
            self.assertLess(w.plot.camera_history[-1][1][0], -2)
            self.assertTrue(np.isfinite(w.real_thresholds.history[-1][1]).all())
            w.tabs.setCurrentIndex(4)
            w.tabs.widget(4).toggle_button.click()
            self.assertTrue(w.tabs.widget(4).detached_window.isVisible())
            controls = w.tabs.widget(4).controls
            self.assertTrue(controls.isVisible())
            reference = w.real_frame.reference
            controls.inputs['flow'].setValue(.1)
            controls.inputs['score'].setValue(1.)
            wait_for(lambda: w.real_frame is not None and w.real_frame.contact)
            controls.inputs['flow'].setValue(100.)
            controls.inputs['pressure'].setValue(1000.)
            controls.inputs['score'].setValue(99.)
            wait_for(lambda: w.real_frame is not None and not w.real_frame.contact)
            self.assertIs(w.real_frame.reference, reference)
            self.assertEqual(w.real_thresholds.threshold_values(2), (99.,))
            w.tabs.widget(4).restore()
            self.assertIs(controls.parentWidget(), w.tabs.widget(4))
            w.camera_zero.click()
            self.assertFalse(w.plot.camera_history)
            self.assertFalse(w.real_thresholds.history)
            wait_for(lambda: w.real_frame is not None and w.real_frame.signals)
            self.assertLess(abs(w.real_frame.signals[0]), .01)
            np.testing.assert_array_equal(w.real_frame.reference, cv2.flip(active, 1))
            active = None
            wait_for(lambda: w.real_camera is None)
            w.draw_field()
            self.assertIn('读取中断', w.camera_status.text())
            self.assertTrue(w.real_raw.source.isNull())
            capture.release.assert_called_once()
            active = image
            w.camera_connect.click()
            wait_for(lambda: w.real_frame is not None)
            w.camera_connect.click()
            wait_for(lambda: w.real_camera is None)
            self.assertEqual(w.camera_status.text(), '未连接')
            self.assertTrue(w.camera_source.isEnabled())

    def test_sim_thresholds_apply_to_detection_and_survive_object_switch(self):
        w = self.window
        panel = w.tabs.widget(3)
        w.tabs.setCurrentWidget(panel)
        controls = panel.controls.inputs
        controls['score'].setValue(.5)
        controls['min_area'].setValue(30)
        w.last_sample -= 1.
        w.hold()
        self.assertIn('触觉判定  接触', w.status.text())
        self.assertEqual(w.thresholds.threshold_values(3), (30,))
        self.assertEqual(w.real_thresholds.threshold_values(3), (1000,))
        controls['pressure'].setValue(1000.)
        controls['flow'].setValue(100.)
        controls['score'].setValue(99.)
        self.assertFalse(w.thresholds.history)
        w.update_frame()
        self.assertIn('触觉判定  未触发', w.status.text())
        self.assertGreater(w.frame.depth_mm, .7)
        self.assertEqual(w.thresholds.history[-1][1], w.frame.scores)
        w.object_choice.setCurrentIndex(1)
        w.hold()
        self.assertEqual(w.sim_limits.score, 99.)
        self.assertEqual(w.frame.scores[3], 0)

    def test_scene_renders_each_object_after_switch(self):
        w = self.window
        sphere = w.scene.source.toImage().copy()
        for index in [*range(1, w.object_choice.count()), 0]:
            w.object_choice.setCurrentIndex(index)
            with self.subTest(object=w.object_choice.currentData()):
                image = w.scene.source.toImage().convertToFormat(QImage.Format_RGB888)
                bits = image.bits()
                bits.setsize(image.byteCount())
                rows = np.frombuffer(bits, np.uint8).reshape(image.height(), image.bytesPerLine())
                rgb = rows[:, :image.width()*3].reshape(-1, 3).astype(np.int16)
                # At the initial camera pose, the gold probe occupies part of
                # the frame. A non-null pixmap alone can contain invalid GL pixels.
                gold = (rgb[:, 0] > 110) & (rgb[:, 0] - rgb[:, 2] > 50)
                self.assertGreater(gold.mean(), .002)
                self.assertLess(gold.mean(), .20)
                if index:
                    self.assertNotEqual(w.scene.source.toImage(), sphere)
        self.assertEqual(w.scene.source.toImage(), sphere)

    def test_selected_motion_drives_correct_axis_and_pauses(self):
        w = self.window
        self.assertEqual([w.motion.itemData(i) for i in range(w.motion.count())],
                         ['press', 'x', 'y', 'twist_swing'])
        for mode, joint, scale in [('x', 'slide_x', .0005), ('y', 'slide_y', .0005),
                                   ('twist_swing', 'twist', np.deg2rad(12))]:
            with self.subTest(mode=mode):
                w.motion.setCurrentIndex(w.motion.findData(mode))
                self.assertEqual(w.mode, '已卸载')
                self.assertTrue(w.period.isVisible())
                if mode == 'twist_swing':
                    self.assertEqual(w.amplitude.value(), 15.)
                    self.assertEqual(w.amplitude.maximum(), 15.)
                    w.amplitude.setValue(12.)
                    w.period.setValue(4.)
                w.start_motion.click()
                start = w.started
                for cycles, expected in ((.25, 1), (.75, -1), (100., 0), (100.25, 1)):
                    offset = cycles*w.period.value()
                    with patch('app.monotonic', return_value=start + offset):
                        w.update_frame()
                    self.assertAlmostEqual(w.sim.data.joint(joint).qpos[0], expected * scale)
                    self.assertGreater(w.frame.depth_mm, .75)
                before = w.sim.data.qpos.copy()
                w.hold()
                np.testing.assert_allclose(w.sim.data.qpos, before)
                w.release()
                self.assertEqual(w.sim.data.joint(joint).qpos[0], 0.)
                self.assertEqual(w.frame.depth_mm, 0.)
