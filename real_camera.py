"""Right-hand InTac camera acquisition and empty-reference calibration."""
from dataclasses import dataclass
from pathlib import Path
import threading
from time import monotonic

import cv2
import numpy as np

from contact_view import EmptyImageReference
from plots import tactile_signals
from sdk import FlowProcessor
from tactile import ContactThresholds


BASELINE_FRAMES = 30
MAX_AGE = .35


def camera_devices():
    devices = []
    for node in sorted(Path('/dev').glob('video[0-9]*')):
        index = Path('/sys/class/video4linux') / node.name / 'index'
        try:
            if index.read_text().strip() != '0':
                continue  # V4L2 metadata node
        except OSError:
            pass
        devices.append(str(node))
    return devices


@dataclass
class CameraFrame:
    timestamp: float
    number: int
    raw: np.ndarray
    reference: np.ndarray | None
    optical_noise: np.ndarray | None
    flow: np.ndarray | None = None
    pressure: np.ndarray | None = None
    noise: np.ndarray | None = None
    signals: tuple = ()
    scores: tuple = ()
    contact: bool = False


class CameraCalibration:
    def __init__(self):
        self.reference = EmptyImageReference(BASELINE_FRAMES)
        self.processor = None
        self.samples = []
        self.flow_sum = None
        self.contact = False
        self.off_frames = 0
        self.number = 0

    def process(self, image, timestamp, thresholds=ContactThresholds()):
        if image.shape[:2] != (480, 640):
            image = cv2.resize(image, (640, 480), interpolation=cv2.INTER_AREA)
        if self.processor is None:
            self.processor = FlowProcessor(image, np.ones(image.shape[:2], bool), temporal_filter=False)
        self.number += 1
        raw = cv2.flip(image, 1)
        flow, pressure = self.processor.measure(image)
        magnitude = np.linalg.norm(flow, axis=2)
        if self.reference.image is None:
            self.samples.append(np.stack((pressure, magnitude)))
            self.flow_sum = flow.copy() if self.flow_sum is None else self.flow_sum + flow
            self.reference.update(raw, self.number)
            if self.reference.image is not None:
                baseline = np.stack(self.samples)
                self.mean = baseline.mean(axis=0)
                self.std = baseline.std(axis=0)
                self.noise_floors = 6*self.std
                self.flow_mean = self.flow_sum / len(self.samples)
                self.samples.clear()
                self.flow_sum = None
        frame = CameraFrame(timestamp, self.number, raw, self.reference.image, self.reference.noise_profile)
        if self.reference.image is not None:
            frame.flow = flow - self.flow_mean
            frame.pressure = np.maximum(0., pressure - self.mean[0])
            frame.noise = self.std[0]
            frame.scores = thresholds.scores(frame.pressure, magnitude-self.mean[1], self.noise_floors)
            above = thresholds.in_contact(frame.scores)
            self.off_frames = 0 if above else self.off_frames + 1
            self.contact = above or (self.contact and self.off_frames < 3)
            frame.contact = self.contact
            x, y, _, twist = tactile_signals(frame.flow)
            frame.signals = (x, y, float(frame.pressure.mean()), twist)
        return frame


class RightCamera(threading.Thread):
    """Only the capture thread opens, reads and releases the device."""
    def __init__(self, source, thresholds=ContactThresholds()):
        super().__init__(daemon=True)
        self.source = int(source) if source.isdigit() else source
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.revision = 0
        self.thresholds = thresholds
        self.latest = None
        self.message = '正在打开右相机'

    def snapshot(self):
        with self.lock:
            return self.latest, self.message

    def set_thresholds(self, thresholds):
        with self.lock:
            self.thresholds = thresholds
            if self.latest is not None:
                self.latest = None
                self.message = '等待新阈值采样'

    def recalibrate(self):
        with self.lock:
            self.revision += 1
            self.latest = None
            self.message = '请保持空载，正在重新标定'

    def run(self):
        cap = None
        try:
            cap = cv2.VideoCapture(self.source, cv2.CAP_V4L2)
            if not cap.isOpened():
                raise OSError(f'无法打开 {self.source}，请检查设备和占用情况')
            for prop, value in [(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG')),
                                (cv2.CAP_PROP_FRAME_WIDTH, 640), (cv2.CAP_PROP_FRAME_HEIGHT, 480),
                                (cv2.CAP_PROP_FPS, 30), (cv2.CAP_PROP_BUFFERSIZE, 1)]:
                cap.set(prop, value)
            with self.lock:
                self.message = '等待相机稳定，请保持空载'
            if self.stop_event.wait(1.):
                return
            active_revision = None
            while not self.stop_event.is_set():
                with self.lock:
                    revision = self.revision
                    thresholds = self.thresholds
                if revision != active_revision:
                    calibration = CameraCalibration()
                    active_revision = revision
                ok, image = cap.read()
                if not ok or image is None:
                    raise OSError('右相机读取中断，请检查连接后重连')
                frame = calibration.process(image, monotonic(), thresholds)
                msg = ('接触' if frame.contact else '空载') if frame.signals else f'请保持空载 · 标定 {frame.number}/{BASELINE_FRAMES}'
                with self.lock:
                    if revision == self.revision and thresholds is self.thresholds and not self.stop_event.is_set():
                        self.latest, self.message = frame, msg
        except Exception as exc:
            with self.lock:
                self.latest, self.message = None, str(exc)
        finally:
            if cap is not None:
                cap.release()
