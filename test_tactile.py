import unittest

import cv2
import numpy as np

from objects import OBJECTS
from tactile import CLEARANCE_MM, MAX_DEPTH_MM, ContactThresholds, RightFingertip, camera_view


class RightFingertipTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(2)

    def test_contact_thresholds_use_normalized_scores_and_connected_area(self):
        pressure = np.zeros((40, 40), np.float32)
        flow = np.zeros_like(pressure)
        noise = np.zeros((2, 40, 40), np.float32)
        pressure[10:13, 10:14] = 30.
        flow[20:22, 20:22] = 10.
        for limits, expected, contact in [
                (ContactThresholds(15., 5., 2., 4), (2., 2., 2., 12), True),
                (ContactThresholds(30., 2., 2., 4), (1., 5., 5., 4), True),
                (ContactThresholds(30., 2., 2., 5), (1., 0., 1., 4), False),
                (ContactThresholds(15., 5., 3., 4), (2., 2., 2., 0), False)]:
            with self.subTest(limits=limits):
                scores = limits.scores(pressure, flow, noise)
                np.testing.assert_allclose(scores, expected)
                self.assertEqual(limits.in_contact(scores), contact)

    def test_clearance_and_tangency_show_empty_sensor_noise(self):
        sim = RightFingertip()
        frames = []
        for travel in (-CLEARANCE_MM, 0):
            with self.subTest(travel=travel):
                frame = sim.sample(travel)
                frames.append(frame)
                self.assertEqual(frame.depth_mm, 0)
                self.assertEqual(frame.raw.shape, (480, 640, 3))
                np.testing.assert_array_equal(frame.raw, sim.empty_view)
                arrows = frame.flow[5::15, 5::15]
                rms = np.sqrt(np.mean(np.sum(arrows**2, axis=-1)))
                self.assertGreater(rms, .2)
                self.assertLess(rms, .65)
                self.assertLess(frame.scores[2], 2.5)
                self.assertLess(frame.scores[3], 1000)
        for mode in ('heatmap_white', 'vectors_white', 'vectors_color', 'heatmap_color'):
            with self.subTest(mode=mode):
                self.assertFalse(np.array_equal(frames[0].heatmap(mode), frames[1].heatmap(mode)))

    def test_deeper_press_grows_local_response(self):
        sim = RightFingertip()
        previous_area = 0
        for depth in (0.05, 0.4, 0.8, MAX_DEPTH_MM):
            with self.subTest(depth=depth):
                frame = sim.sample(depth, .3)
                self.assertGreater(sim.data.ncon, 0)
                self.assertAlmostEqual(frame.depth_mm, depth, places=3)
                changed = np.any(frame.raw != sim.empty_view, axis=2)
                self.assertGreater(changed.sum(), previous_area)
                previous_area = changed.sum()
                # Texture on the camera housing stays fixed while the gel can
                # now move outside the geometric contact patch.
                housing = ~sim.camera_mask
                np.testing.assert_array_equal(frame.native_raw[housing], sim.reference[housing])
        self.assertGreater(np.max(frame.pressure), 2)
        self.assertGreater(np.max(np.abs(frame.flow)), 2)
        self.assertFalse(np.array_equal(frame.heatmap(), frame.heatmap('vectors_white')))

    def test_surface_press_preserves_texture_color_with_default_optics(self):
        for shape in ('sphere', 'square', 'square_ring'):
            with self.subTest(shape=shape):
                sim = RightFingertip(shape)
                frame = sim.sample(.8, 1.)
                patch = camera_view(cv2.resize(sim.indent, sim.size)) > .00018
                delta = frame.raw.astype(np.float32) - sim.empty_view
                # Average across moved texture grains before measuring the colour cast.
                blue, green, red = cv2.GaussianBlur(delta, (0, 0), 5)[patch].T
                self.assertLess(abs(np.median(red - (blue + green)/2)), 4.)
                luminance = .114*blue + .587*green + .299*red
                self.assertGreater(np.percentile(abs(luminance), 90), 4.)

    def test_vectors_spread_outward_beyond_an_offset_contact(self):
        sim = RightFingertip()
        depth, offset_x, offset_y = .8, .6, -1.5
        for _ in range(18):
            frame = sim.sample(depth, x_mm=offset_x, y_mm=offset_y)

        # Use the same 15-pixel arrow lattice and right-camera crop as the console.
        v, u = np.mgrid[5:240:15, 5:320:15]
        visible = round(320 / 1.15)
        dx = ((v + .5) / 240 - .5) * 18 - offset_x
        dy = (((u + .5) / 320 * visible + 320-visible) / 320 - .5) * 30 - offset_y
        radial = np.stack((dy * 320**2 / (30 * visible), dx * 240 / 18), axis=-1)
        radial /= np.maximum(np.linalg.norm(radial, axis=-1, keepdims=True), 1e-12)
        outward = (frame.flow[v, u] * radial).sum(axis=-1)
        radius = 1000 * sim.object.radius
        distance_from_edge = np.hypot(dx, dy) - np.sqrt(2*radius*depth - depth**2)
        ring = (distance_from_edge > 2) & (distance_from_edge < 3)
        self.assertGreater(np.mean(outward[ring] > 1.), .8)
        far = (distance_from_edge > 6) & (distance_from_edge < 8)
        self.assertLess(np.median(np.abs(outward[far])), .5)

    def test_ring_motion_reaches_arrow_samples_inside_hole(self):
        # Sample the actual display lattice within 2 mm of the fixture centre.
        v, u = np.mgrid[5:240:15, 5:320:15]
        visible = round(320/1.15)
        x = ((v+.5)/240-.5)*18
        y = (((u+.5)/320*visible+320-visible)/320-.5)*30
        inside = (abs(x) < 2) & (abs(y) < 2)
        for key in ('x_mm', 'y_mm', 'twist_deg'):
            fields = []
            for sign in (-1, 1):
                sim = RightFingertip('square_ring')
                sim.sample(.8, .5)
                for step in range(1, 9):
                    value = sign*step*(1. if key == 'twist_deg' else .035)
                    frame = sim.sample(.8, .06, **{key: value})
                self.assertFalse(sim.previous_contact[18, 18])
                fields.append(frame.flow[v[inside], u[inside]])
            # Opposite trajectories cancel the normal-load component.
            delta = (fields[1]-fields[0])/2
            with self.subTest(key=key):
                if key == 'twist_deg':
                    tangent = (x[inside]*delta[:, 0]-y[inside]*delta[:, 1])/np.hypot(x[inside], y[inside])
                    self.assertGreater(np.median(tangent), .25)
                else:
                    self.assertGreater(np.median(delta[:, int(key == 'x_mm')]), 1.)

    def test_loading_and_recovery(self):
        sim = RightFingertip()
        sim.sample(.8)
        rising = sim.indent.copy()
        sim.sample(.8)
        held = sim.indent.copy()
        self.assertGreater(held.max(), rising.max())
        sim.sample(-CLEARANCE_MM, .2)
        self.assertEqual(sim.data.ncon, 0)
        np.testing.assert_allclose(sim.indent, held * np.exp(-1), atol=1e-9)
        recovered = sim.sample(-CLEARANCE_MM, 5.)
        np.testing.assert_array_equal(recovered.raw, sim.empty_view)

    def test_catalog_contact_and_footprints(self):
        prints = {}
        for name in OBJECTS:
            with self.subTest(name=name):
                sim = RightFingertip(name)
                self.assertEqual(sim.sample(-CLEARANCE_MM).depth_mm, 0)
                frame = sim.sample(.8, .3)
                self.assertGreater(sim.data.ncon, 0)
                self.assertGreater(frame.depth_mm, .7)
                self.assertGreater(np.max(frame.pressure), 2)
                prints[name] = sim.indent.copy()
        self.assertGreater(prints['square'][18, 18], .0007)
        self.assertLess(prints['square_ring'][18, 18], .00001)
        for key, axis in [('cylinder_side', 0), ('cylinder_side_horizontal', 1)]:
            extent = np.ptp(np.array(np.where(prints[key] > .0003)), axis=1)
            self.assertGreater(extent[axis], extent[1-axis])
        self.assertGreater(prints['grip_studs'].max(), 0)
        grip = cv2.resize(prints['grip_studs'], prints['sphere'].shape[::-1], interpolation=cv2.INTER_AREA)
        self.assertFalse(np.allclose(grip, prints['sphere']))

    def test_grip_raw_and_detail_resolve_the_staggered_stud_rows(self):
        sim = RightFingertip('grip_studs')
        for _ in range(2):
            frame = sim.sample(.8, 1.2)
            raw, detail = sim.views(frame, 'contact_detail', 'real_camera', 'surface')
        np.testing.assert_array_equal(raw, frame.raw)
        # Same counting convention as the archived right-hand grip comparison.
        size = (400, 300)
        mask = cv2.resize(detail, size, interpolation=cv2.INTER_AREA)[..., 1] > 48
        _, _, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        centers = centers[1:][stats[1:, cv2.CC_STAT_AREA] >= 40]
        self.assertGreaterEqual(len(centers), 30)
        self.assertLessEqual(len(centers), 37)
        for row in (70, 112, 154, 196, 238):
            self.assertGreaterEqual(sum(abs(centers[:, 1]-row) < 14), 4)
        # Released texture and detail recover together, including after a pose change.
        for _ in range(2):
            frame = sim.sample(-CLEARANCE_MM, 5., x_mm=1., twist_deg=15.)
            raw, detail = sim.views(frame, 'contact_detail', 'real_camera', 'surface')
        np.testing.assert_array_equal(raw, sim.empty_view)
        self.assertFalse(detail.any())

    def test_tangential_motion_moves_texture_with_contact(self):
        from plots import tactile_signals

        for key in ('x_mm', 'y_mm', 'twist_deg'):
            for sign in (-1, 1):
                with self.subTest(key=key, sign=sign):
                    sim = RightFingertip()
                    sim.sample(.8, .5)
                    for step in range(1, 9):
                        value = sign * step * (1. if key == 'twist_deg' else .035)
                        frame = sim.sample(.8, .06, **{key: value})
                    self.assertGreater(frame.depth_mm, .75)
                    # Camera is mounted a quarter turn. World +X maps down and +Y right.
                    u, v, _, clockwise = tactile_signals(frame.flow)
                    signal = {'x_mm': v, 'y_mm': u, 'twist_deg': -clockwise}[key]
                    self.assertGreater(sign * signal, .25)
                    before = sim.shear.copy()
                    sim.sample(-CLEARANCE_MM, .2)
                    self.assertFalse(sim.shear_target.any())
                    np.testing.assert_allclose(sim.shear, before*np.exp(-1), atol=1e-9)


if __name__ == '__main__':
    unittest.main()
