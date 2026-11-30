"""Single right pad using the InTac rigid baseline and camera observation."""
from dataclasses import dataclass
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import mujoco
import numpy as np

from gel_skin import GelSkin
from contact_view import OPTICAL_MODES, StableOpticalDisplay, press_highlight
from objects import TestObject
from optics import render_raw, surface_features, tactile_views
from sdk import FlowProcessor, SimFlowNoise


ROOT = Path(__file__).resolve().parent
CLEARANCE_MM = 2.0
MAX_DEPTH_MM = 1.2
FRAME_PERIOD = 1 / 30
SHEAR_SPREAD_M = .004
NORMAL_SPREAD_M = .002
NORMAL_GAIN = 7.
NORMAL_RESPONSE = .45  # InTac's preset response strength, applied to the normal optical source.


@dataclass(frozen=True)
class ContactThresholds:
    pressure: float = 15.
    flow: float = 2.5
    score: float = 2.5
    min_area: int = 1000

    def scores(self, pressure_delta, magnitude_delta, noise_floors):
        return threshold_scores(pressure_delta, magnitude_delta,
                                np.maximum(self.pressure, noise_floors[0]),
                                np.maximum(self.flow, noise_floors[1]),
                                score_threshold=self.score, min_area=self.min_area)

    def in_contact(self, scores):
        return scores[2] >= self.score and scores[3] >= self.min_area


def camera_view(native, framing='real_camera'):
    horizontal = cv2.rotate(native, cv2.ROTATE_90_CLOCKWISE)
    if framing == 'full_module':
        size = (640, round(640 * horizontal.shape[0] / horizontal.shape[1]))
        strip = cv2.resize(horizontal, size, interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros((480, 640, *strip.shape[2:]), strip.dtype)
        top = (480 - size[1]) // 2
        canvas[top:top+size[1]] = strip
        return canvas
    visible = round(horizontal.shape[1] / 1.15)
    return cv2.resize(horizontal[:, -visible:], (640, 480), interpolation=cv2.INTER_CUBIC)


def display_field(sdk_field, framing):
    # Undo the SDK mirror, then apply the same right mount and crop as the image.
    return cv2.resize(camera_view(cv2.flip(sdk_field, 1), framing), (320, 240))


@dataclass
class Frame:
    depth_mm: float
    raw: np.ndarray
    highlight: np.ndarray
    flow: np.ndarray
    pressure: np.ndarray
    native_raw: np.ndarray
    tracking: np.ndarray
    scores: tuple
    pressure_noise_std: np.ndarray | None = None

    def heatmap(self, mode='heatmap_white'):
        _, heat = tactile_views(dict(frame=self.raw, pressure=self.pressure, flow=self.flow,
                                     display_noise_std=self.pressure_noise_std),
                                heatmap_gain=3, noise_floor=2, min_area=100,
                                center_enhancement=.4, show_all_vectors=True, subpixel_vectors=True,
                                vectors_only=mode.startswith('vectors'),
                                colored_vectors=mode.endswith('color'))
        return heat


def spread_shear(shear, mask, pitch_x, pitch_y):
    """InTac masked screened-Poisson solve, with a fixed gel perimeter."""
    ax, ay = (SHEAR_SPREAD_M / pitch_x)**2, (SHEAR_SPREAD_M / pitch_y)**2
    diagonal = 1 + 2*(ax + ay)
    residual = np.where(mask[..., None], shear, 0.).astype(np.float64)
    result = np.zeros_like(residual)
    direction = residual.copy()
    squared = np.sum(residual**2)
    tolerance = max(squared*1e-12, 1e-30)
    for _ in range(100):
        if squared <= tolerance:
            break
        applied = diagonal*direction
        applied[:, 1:] -= ax*direction[:, :-1]
        applied[:, :-1] -= ax*direction[:, 1:]
        applied[1:] -= ay*direction[:-1]
        applied[:-1] -= ay*direction[1:]
        applied[~mask] = 0.
        step = squared / np.sum(direction*applied)
        result += step*direction
        residual -= step*applied
        updated = np.sum(residual**2)
        direction = residual + (updated/squared)*direction
        squared = updated
    return result.astype(shear.dtype)


class RightFingertip:
    def __init__(self, object_name='sphere'):
        grip = object_name == 'grip_studs'
        self.object = (TestObject(object_name, fixture_offset_mm=-.13, fixture_axial_mm=.68, tilt_x_deg=.1)
                       if grip else TestObject(object_name))
        root = ET.parse(ROOT / 'scene.xml').getroot()
        self.object.install(root)
        # Local +X indicator above the object makes twisting a symmetric probe visible.
        height = self.object.half_depth + .001
        ET.SubElement(root.find(".//body[@name='indenter']"), 'site', name='twist_indicator',
                      type='capsule', fromto=f'0 0 {height} .005 0 {height}',
                      size='.00035', rgba='.85 .18 .12 0')
        # The reference press fixture resolves 2.5 mm stud spacing on a finer plate.
        n = 73 if grip else 37
        self.skin = GelSkin(root, n)
        root.find('compiler').set('meshdir', str(ROOT / 'assets'))
        self.model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
        self.data = mujoco.MjData(self.model)
        self.gel = self.model.geom('right_gel').id
        self.body = self.model.body('grip_mount' if grip else 'indenter').id

        # Cell centres of the original transposed builtin plate.
        axis = (np.arange(n) + .5) / n - .5
        x, y = np.meshgrid(.018 * axis, -.030 * axis)
        self.grid = np.stack((x, y, np.zeros_like(x)), axis=-1)
        self.compliance = 1.
        self.indent_strength = NORMAL_RESPONSE if grip else 1.
        if grip:
            # Right-pad compliance of the calibrated rigid grip press fixture.
            length_fraction = (y + .015) / .030
            self.compliance = 1. - .8 * length_fraction**2 * (3.-length_fraction) / 2.
        self.mask = (y <= .006) | (x*x + (y - .006)**2 <= .009**2 + 1e-12)
        self.indent = np.zeros((n, n), np.float32)
        # Reference gel_elasticity.normal_potential: reflected padding and the
        # discrete screened-Poisson kernel at the actual X/Y taxel pitches.
        self.reflect_pad = n - 1
        frequency = np.fft.fftfreq(n + 2 * self.reflect_pad)
        laplacian = 4 * np.sin(np.pi * frequency)**2
        self.normal_kernel = 1 / (1 + (NORMAL_SPREAD_M / (.018/n))**2 * laplacian[None, :]
                                  + (NORMAL_SPREAD_M / (.030/n))**2 * laplacian[:, None])
        self.displacement = np.zeros((n, n, 2), np.float32)
        self.shear = np.zeros_like(self.displacement)
        self.shear_target = np.zeros_like(self.displacement)
        self.previous_contact = np.zeros_like(self.mask)
        self.reference = cv2.imread(str(ROOT / 'assets/right_empty.png'))
        if self.reference is None or self.reference.shape != (640, 320, 3):
            raise ValueError('右侧空载纹理应为 320 × 640 的彩色图像')
        self.size = (320, 640)
        self.camera_mask = cv2.resize(self.mask.astype(np.uint8), self.size,
                                      interpolation=cv2.INTER_NEAREST).astype(bool)
        # The console blends the continuous rounded rim over the fixed camera housing.
        u = x[0, 0] + (np.arange(640) + .5) / 640 * np.ptp(x)
        v = y[0, 0] - (np.arange(1280)[:, None] + .5) / 1280 * np.ptp(y)
        outline = (v <= .006) | (u*u + (v - .006)**2 <= .009**2)
        self.outline = cv2.resize(outline.astype(np.float32), self.size, interpolation=cv2.INTER_AREA)
        self.coverage = self.outline * self.camera_mask
        _, labels = cv2.distanceTransformWithLabels((~self.camera_mask).astype(np.uint8),
                        cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        self.nearest = np.flatnonzero(self.camera_mask)[labels[~self.camera_mask] - 1]
        self.display_reference = self.reference.copy()
        self.display_reference[~self.camera_mask] = self.reference.reshape(-1, 3)[self.nearest]
        self.tracking_reference = self.reference.copy()
        self.tracking_reference[~self.camera_mask] = 20
        self.empty_view = camera_view(self.reference)
        self.row, self.col = np.indices(self.reference.shape[:2], dtype=np.float32)
        self.processor = FlowProcessor(self.tracking_reference, self.camera_mask,
                                       temporal_filter=False, measurement_noise=SimFlowNoise())
        self.optical_display = StableOpticalDisplay()
        self.frame_number = 0
        self.rng = np.random.default_rng(8)
        profiles = json.loads((ROOT / 'assets/rigid_optics.json').read_text())
        profile = profiles.get(object_name, profiles['default'])
        self.coefficients = np.array(profile['coefficients'], dtype=np.float32)
        self.projection = profile['projection']
        self.data.joint('press').qpos[0] = -CLEARANCE_MM / 1000
        mujoco.mj_forward(self.model, self.data)
        # The reference console calibrates 30 unloaded samples before showing signals.
        flow_sum = np.zeros((320, 160, 2), np.float32)
        samples = []
        for _ in range(30):
            flow, pressure = self.processor.measure(self.tracking_reference)
            flow_sum += flow
            samples.append(np.stack((pressure, np.linalg.norm(flow, axis=-1))))
        self.zero_flow = flow_sum / 30
        baseline = np.stack(samples)
        self.zero_pressure, self.zero_magnitude = baseline.mean(axis=0)
        std = baseline.std(axis=0)
        self.noise_floors = 6*std
        self.display_noise = {framing: np.maximum(0., display_field(std[0], framing))
                              for framing in ('real_camera', 'full_module')}

    def warp(self, reference, flow):
        map_x, map_y = self.col, self.row
        for _ in range(4):
            inv = cv2.remap(flow, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            map_x, map_y = self.col - inv[..., 0], self.row - inv[..., 1]
        return cv2.remap(reference, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    def camera_images(self):
        dense = cv2.resize(self.displacement * 4., self.size, interpolation=cv2.INTER_CUBIC)
        flow = (dense * np.array([320 / .018, 640 / .030])).astype(np.float32)
        tracking = self.warp(self.tracking_reference, flow)
        height = cv2.resize(self.indent, self.size)
        gy, gx = np.gradient(height / .0014)
        shade = np.clip(1 + 4 * (gx - gy), .8, 1.2)
        tracking = tracking.astype(np.float32) * shade[..., None]
        tracking += self.rng.normal(0, .05, tracking.shape)
        tracking = np.rint(np.clip(tracking, 0, 255)).astype(np.uint8)
        tracking[~self.camera_mask] = 20

        proj = self.projection
        if proj:
            flow = flow * proj['flow_gain']
            depth_mm = height * 1000
            flow[..., 0] += depth_mm * (320 * proj['shift_u_per_mm'] +
                                        proj['radial_per_mm'] * (self.col - 159.5))
            flow[..., 1] += depth_mm * (640 * proj['shift_v_per_mm'] +
                                        proj['radial_per_mm'] * (self.row - 319.5))
        features = surface_features(self.indent * 1000, self.mask, (18, 30),
                                    proj.get('transverse_scale', 1.), proj.get('ridge_exponent_u', 0.),
                                    proj.get('compression_surround_mm', 0.))
        native = render_raw(self.warp(self.reference, flow), features, self.coefficients, self.camera_mask)
        native = np.rint(self.reference + self.coverage[..., None] *
                         (native.astype(np.float32) - self.reference)).astype(np.uint8)
        return native, tracking

    def legacy_view(self, tracking, enhanced):
        if enhanced:
            height = cv2.resize(self.indent, self.size, interpolation=cv2.INTER_CUBIC)
            height[~self.camera_mask] = height.ravel()[self.nearest]
            height = cv2.GaussianBlur(np.maximum(height, 0), (0, 0), 1.)
            gy, gx = np.gradient(height, .030 / 640, .018 / 320)
            normal = np.stack((1.5*gx, 1.5*gy, np.ones_like(gx)), axis=-1)
            normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
            motion = cv2.resize(self.displacement, self.size, interpolation=cv2.INTER_CUBIC)
            image = cv2.remap(self.display_reference, self.col-motion[..., 0]*(4*320/.018),
                              self.row-motion[..., 1]*(4*640/.030), cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REFLECT_101).astype(np.float32)
            image -= np.clip(height/.0014, 0, 1)[..., None] * [8, 12, 16]
            for direction, color in (((-.65,-.45,.65), (30,22,12)), ((.65,.35,.70), (12,25,34))):
                light = np.array(direction, dtype=np.float32)
                light /= np.linalg.norm(light)
                diffuse = np.maximum(normal @ light, 0) - light[2]
                half = light + np.array([0, 0, 1], dtype=np.float32)
                half /= np.linalg.norm(half)
                specular = np.maximum(normal @ half, 0)**45 - half[2]**45
                image += diffuse[..., None] * np.float32(color) * 2.5 + 65 * specular[..., None]
            image = np.clip(image, 0, 255).astype(np.uint8)
        else:
            image = tracking.copy()
        image[~self.camera_mask] = image.reshape(-1, 3)[self.nearest]
        return np.rint(image*self.outline[..., None] + 20*(1-self.outline[..., None])).astype(np.uint8)

    def views(self, frame, mode, framing, imaging):
        surface = imaging == 'surface'
        native = frame.native_raw if surface else self.legacy_view(frame.tracking, imaging == 'enhanced')
        raw = camera_view(native, framing)
        if mode in OPTICAL_MODES:
            # The original optical detector always uses the unenhanced camera image.
            source = raw if surface else camera_view(frame.tracking, framing)
            empty = self.reference if surface else self.tracking_reference
            heat = self.optical_display.render(source, camera_view(empty, framing), mode,
                     frame_id=self.frame_number, reference_key=(framing, surface),
                     gamma=2.5 if self.object.name == 'grip_studs' and mode == 'contact_detail' else 1.,
                     mask=camera_view(np.uint8(self.outline > .5)*255, framing) > 127)
        else:
            self.optical_display.reset_tracking()
            heat = frame.heatmap(mode)
        return raw, heat

    def sample(self, travel_mm, dt=FRAME_PERIOD, framing='real_camera', *, x_mm=0., y_mm=0., twist_deg=0.,
               thresholds=ContactThresholds()):
        if not -CLEARANCE_MM <= travel_mm <= MAX_DEPTH_MM:
            raise ValueError(f'压头行程范围为 {-CLEARANCE_MM} 至 {MAX_DEPTH_MM} mm')
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError('采样间隔必须为有限正数')
        if not np.isfinite([x_mm, y_mm, twist_deg]).all():
            raise ValueError('平移位置和扭转角度必须为有限数值')
        previous_rotation = self.data.xmat[self.body].reshape(3, 3).copy()
        previous_center = self.data.xpos[self.body].copy()
        for name, value in [('slide_x', x_mm / 1000), ('slide_y', y_mm / 1000), ('twist', np.deg2rad(twist_deg))]:
            joint = self.data.joint(name)
            joint.qvel[0] = (value - joint.qpos[0]) / dt
            joint.qpos[0] = value
        self.data.joint('press').qpos[0] = travel_mm / 1000
        mujoco.mj_forward(self.model, self.data)
        touching = any(self.gel in (c.geom1, c.geom2) and c.dist < 0 for c in self.data.contact)
        depth = np.zeros_like(self.indent)
        if touching:
            points = (self.grid - self.data.xpos[self.body]) @ self.data.xmat[self.body].reshape(3, 3)
            depth = np.where(self.mask, self.object.indentation(points), 0)
            # Track the same object point at two poses, as in kinematic_gel.update.
            delta = self.grid - (points @ previous_rotation.T + previous_center)
            self.shear_target[..., 0] += delta[..., 0]
            self.shear_target[..., 1] -= delta[..., 1]  # native camera rows point toward -Y
        contact = depth > 1e-7
        self.shear_target[~(self.previous_contact & contact)] = 0
        self.previous_contact = contact
        magnitude = np.linalg.norm(self.shear_target, axis=-1, keepdims=True)
        self.shear_target *= np.minimum(1., .0002 / np.maximum(magnitude, 1e-12))
        target = self.indent_strength * cv2.GaussianBlur(np.clip(depth*self.compliance, 0, .0014), (0, 0), 1.2)
        alpha = 1 - np.exp(-dt / np.where(contact, .08, .20))
        self.indent += alpha * (target - self.indent)
        self.shear += alpha[..., None] * (cv2.GaussianBlur(self.shear_target, (0, 0), 1.2) - self.shear)
        self.shear[~self.mask] = 0
        self.indent[~self.mask] = 0
        pad = self.reflect_pad
        padded = np.pad(self.indent, pad, mode='reflect')
        potential = np.fft.ifft2(np.fft.fft2(padded) * self.normal_kernel).real
        dv, du = np.gradient(potential[pad:-pad, pad:-pad])
        shear = spread_shear(self.shear, self.mask, .018/self.mask.shape[1], .030/self.mask.shape[0])
        # Grip indentation already includes the calibrated material response.
        normal_gain = .7 * NORMAL_GAIN * NORMAL_RESPONSE / self.indent_strength
        self.displacement[:] = shear - normal_gain * np.stack((du, dv), axis=-1)
        self.displacement[~self.mask] = 0
        native_raw, tracking = self.camera_images()
        raw = camera_view(native_raw)
        noise_weight = np.exp(-float(self.indent.max())*1000/.02)
        sdk_flow, sdk_pressure = self.processor.measure(tracking, noise_weight=noise_weight)
        native = display_field(sdk_flow - self.zero_flow, framing)
        # SDK mirror reverses X; the final clockwise turn maps (u,v) to (-v,u).
        scale = (640 / round(640 / 1.15), 480 / 320) if framing == 'real_camera' else (1, 1)
        flow = -native[..., ::-1] * np.array(scale, np.float32)
        pressure_delta = np.maximum(sdk_pressure - self.zero_pressure, 0)
        pressure = display_field(pressure_delta, framing)
        scores = thresholds.scores(pressure_delta, np.linalg.norm(sdk_flow, axis=-1) -
                                   self.zero_magnitude, self.noise_floors)
        highlight = press_highlight(raw, self.empty_view, full_frame=True)
        self.frame_number += 1
        return Frame(float(depth.max()) * 1000, raw, highlight,
                     flow, pressure, native_raw, tracking, scores, self.display_noise[framing])

    def wrench(self):
        total = np.zeros(6)
        for index, contact in enumerate(self.data.contact):
            if self.gel not in (contact.geom1, contact.geom2):
                continue
            local = np.zeros(6)
            mujoco.mj_contactForce(self.model, self.data, index, local)
            rotation = contact.frame.reshape(3, 3).T
            sign = -1 if contact.geom1 == self.gel else 1
            force = sign * (rotation @ local[:3])
            total[:3] += force
            total[3:] += sign * (rotation @ local[3:]) + np.cross(
                contact.pos - self.data.body('right_fingertip').xpos, force)
        return total[[0, 1, 5]]


def threshold_scores(pressure, magnitude, pressure_floor=15., flow_floor=2.5, *, score_threshold=2.5, min_area=1000):
    # ContactDetector defaults, using the native SDK grid and its empty baseline.
    ratios = np.stack((pressure / pressure_floor, np.maximum(magnitude, 0.) / flow_floor))
    h, w = pressure.shape
    my, mx = int(h*.03), int(w*.03)
    if my:
        ratios[:, :my] = ratios[:, -my:] = 0
    if mx:
        ratios[:, :, :mx] = ratios[:, :, -mx:] = 0
    peak = np.max(ratios, axis=0)
    rank = min(min_area, peak.size)
    scores = [np.partition(field.ravel(), -rank)[-rank] for field in (*ratios, peak)]
    _, _, stats, _ = cv2.connectedComponentsWithStats((peak >= score_threshold).astype(np.uint8), connectivity=8)
    return (*scores, stats[1:, cv2.CC_STAT_AREA].max(initial=0))
