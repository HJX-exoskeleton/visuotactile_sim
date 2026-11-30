"""A display-only MuJoCo skin over the fixed right collision mesh."""
import xml.etree.ElementTree as ET

import cv2
import numpy as np


class GelSkin:
    def __init__(self, root, n=37):
        # Each column ends on the original semicircular rim.
        root.find(".//geom[@name='right_gel']").set("rgba", ".42 .55 .61 0")
        x = np.linspace(-.009, .009, n)
        tip = .006 + np.sqrt(np.maximum(.009**2 - x*x, 0))
        y = np.linspace(-.015, tip, n, axis=0)
        self.top = np.column_stack((np.broadcast_to(x, y.shape).ravel(), y.ravel(),
                                    np.zeros(n*n))).astype(np.float32)
        self.xy = np.column_stack(((self.top[:, 0] / .018 + .5) * n - .5,
                                   (.5 - self.top[:, 1] / .030) * n - .5)).astype(np.float32)
        ids = np.arange(n*n).reshape(n, n)
        rim = np.r_[ids[0], ids[1:, -1], ids[-1, -2::-1], ids[-2:0:-1, 0]]
        lower = self.top[rim].copy()
        lower[:, 2] = -.0014
        vertices = np.vstack((self.top, lower))
        a, b, c, d = (part.ravel() for part in
                       (ids[:-1, :-1], ids[:-1, 1:], ids[1:, 1:], ids[1:, :-1]))
        bottom = len(self.top) + np.arange(len(rim))
        next_top, next_bottom = np.roll(rim, -1), np.roll(bottom, -1)
        faces = np.vstack([np.column_stack(face) for face in
                           ((a, b, c), (a, c, d), (rim, bottom, next_bottom),
                            (rim, next_bottom, next_top))])
        self.faces = faces
        deformable = ET.SubElement(root, 'deformable')
        skin = ET.SubElement(deformable, 'skin', name='gel_surface', group='0',
                             rgba='.42 .55 .61 1', vertex=' '.join(map(str, vertices.ravel())),
                             face=' '.join(map(str, faces.ravel())))
        ET.SubElement(skin, 'bone', body='right_fingertip', bindpos='0 0 0', bindquat='1 0 0 0',
                      vertid=' '.join(map(str, range(len(vertices)))),
                      vertweight=' '.join(['1'] * len(vertices)))

    def display(self, scene, indent, displacement):
        # mjv_updateScene restores the flat rest skin before each render.
        vertices = scene.skinvert.reshape(-1, 3)
        relief = np.dstack((displacement[..., 0], -displacement[..., 1], -indent))
        shift = cv2.remap(relief.astype(np.float32), self.xy[:, None, :], None,
                          cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        vertices[:len(self.top)] = self.top + shift[:, 0]
        a, b, c = self.faces.T
        area_normals = np.cross(vertices[b] - vertices[a], vertices[c] - vertices[a])
        normals = scene.skinnormal.reshape(-1, 3)
        for i in range(3):
            normals[:, i] = sum(np.bincount(index, weights=area_normals[:, i],
                                            minlength=len(vertices)) for index in (a, b, c))
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
