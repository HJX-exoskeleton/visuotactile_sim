"""Symmetric test objects, with matching collision solids and signed distances.

Profiles lie in the sensor plane, extruded across the jaw gap. 'Symmetric'
includes reflection symmetry (e.g. triangle and T), not just central symmetry.
Concave solids are convex-decomposed; rings retain actual through holes.
"""
from dataclasses import dataclass
import xml.etree.ElementTree as ET
import numpy as np
def cylinder_sdf(points, radius, half_length):
    """Exact capped-cylinder distance and outward gradient in cylinder coordinates."""
    points = np.asarray(points, dtype=float)
    rho = np.linalg.norm(points[..., :2], axis=-1)
    radial = np.zeros_like(points)
    radial[..., 0] = 1.
    np.divide(points[..., :2], rho[..., None], out=radial[..., :2], where=rho[..., None]>1e-12)
    cap = np.zeros_like(points)
    cap[..., 2] = np.where(points[..., 2]>=0, 1., -1.)
    q = np.stack((rho-radius, np.abs(points[..., 2])-half_length), axis=-1)
    outside = np.maximum(q, 0.)
    length = np.linalg.norm(outside, axis=-1)
    sdf = length + np.minimum(np.max(q, axis=-1), 0.)
    weights = outside / np.maximum(length[..., None], 1e-12)
    normal = weights[..., :1]*radial + weights[..., 1:]*cap
    inside = length <= 1e-12
    nearest = np.where((q[..., 0]>=q[..., 1])[..., None], radial, cap)
    normal = np.where(inside[..., None], nearest, normal)
    return sdf, normal


def sphere_sdf(points, radius):
    """Exact sphere signed distance and unit outward gradient."""
    points = np.asarray(points,dtype=float)
    length = np.linalg.norm(points,axis=-1)
    normal = np.zeros_like(points)
    normal[...,0] = 1.
    np.divide(points,length[...,None],out=normal,where=length[...,None]>1e-12)
    return length-radius,normal

TEST_OBJECT_MASS_KG = 0.003

OBJECTS = {
    'sphere': '球体', 'square': '方形', 'trapezoid': '等腰梯形', 'diamond': '菱形',
    'triangle': '等边三角形', 'ellipse': '椭圆形', 't_shape': 'T 字形',
    'square_ring': '方环形', 'cylinder_end': '圆柱端面',
    'cylinder_side': '圆柱侧面线接触',
    'cylinder_side_horizontal': '圆柱侧面水平摆放',
    'grip_studs': '螺丝刀握把 · 防滑球头阵列',
}


def polygon_sdf(points, vertices):
    """Exact 2-D polygon distance/gradient, including concave profiles."""
    p=np.asarray(points);best=np.full(p.shape[:-1],np.inf)
    vector=np.zeros_like(p);inside=np.zeros(p.shape[:-1],bool)
    for a,b in zip(vertices,np.roll(vertices,-1,axis=0)):
        edge=b-a
        t=np.clip(np.sum((p-a)*edge,axis=-1)/np.dot(edge,edge),0,1)
        delta=p-a-t[...,None]*edge
        dist=np.sum(delta*delta,axis=-1)
        choose=dist<best
        vector=np.where(choose[...,None],delta,vector);best=np.minimum(best,dist)
        if abs(edge[1])>1e-15:
            crossing=((a[1]>p[...,1])!=(b[1]>p[...,1])) & (p[...,0]<(b[0]-a[0])*(p[...,1]-a[1])/edge[1]+a[0])
            inside^=crossing
    sign=np.where(inside,-1.,1.);length=np.sqrt(best)
    normal=vector/np.maximum(length[...,None],1e-12)*sign[...,None]
    return length*sign,normal


def extruded_distance(p, planar, normal, half_depth):
    q=np.stack((planar,np.abs(p[...,2])-half_depth),axis=-1)
    outside=np.maximum(q,0);length=np.linalg.norm(outside,axis=-1)
    weights=outside/np.maximum(length[...,None],1e-12)
    lateral=np.concatenate((normal,np.zeros_like(planar)[...,None]),axis=-1)
    cap=np.zeros_like(p);cap[...,2]=np.where(p[...,2]>=0,1.,-1.)
    n=weights[...,:1]*lateral+weights[...,1:]*cap
    n=np.where((length<=1e-12)[...,None],np.where((q[...,0]>=q[...,1])[...,None],lateral,cap),n)
    return length+np.minimum(np.max(q,axis=-1),0),n


def polygon_area(v):
    return abs(float(np.sum(v[:,0]*np.roll(v[:,1],-1)-v[:,1]*np.roll(v[:,0],-1))))/2


def regular(n,r,offset=np.pi/2):
    angle=offset+np.arange(n)*2*np.pi/n
    return r*np.column_stack((np.cos(angle),np.sin(angle)))


@dataclass
class TestObject:
    name: str = 'sphere'
    size_mm: float = 16.
    thickness_mm: float = 16.
    wall_mm: float = 2.
    angle_deg: float = 0.
    mass_kg: float = TEST_OBJECT_MASS_KG
    tilt_x_deg: float = 0.
    tilt_y_deg: float = 0.
    fixture_offset_mm: float = 0.
    cylinder_length_mm: float | None = None
    grip_radius_mm: float = 250.
    fixture_axial_mm: float = 0.
    __test__ = False

    def __post_init__(self):
        if self.name not in OBJECTS:raise ValueError(f'unknown object: {self.name}')
        if not np.isfinite(self.size_mm) or not 8<=self.size_mm<=24:raise ValueError('size-mm must be in [8,24]')
        if not np.isfinite(self.thickness_mm) or not 8<=self.thickness_mm<=24:raise ValueError('thickness-mm must be in [8,24]')
        if not np.isfinite(self.angle_deg):raise ValueError('angle-deg must be finite')
        if any(not np.isfinite(value) or abs(value)>5 for value in (self.tilt_x_deg,self.tilt_y_deg)):
            raise ValueError('object tilt must be finite and within +/-5 degrees')
        if not np.isfinite(self.wall_mm) or self.wall_mm<=0:raise ValueError('wall-mm must be positive')
        if not np.isfinite(self.mass_kg) or self.mass_kg<=0:raise ValueError('mass must be positive and finite')
        self.radius=self.size_mm/2000
        self.half_depth=(self.radius if self.name in ('sphere','cylinder_side','cylinder_side_horizontal') else self.thickness_mm/2000)
        if self.cylinder_length_mm is not None:
            if self.name != 'cylinder_side' or not 8. <= self.cylinder_length_mm <= 28.:
                raise ValueError('side-cylinder length must be within 8–28 mm')
        r=self.radius
        self.outer=None;self.inner=None
        if self.name == 'grip_studs':
            # Effective local segment of the grip, scaled with the nominal 16 mm object.
            scale = self.size_mm / 16.
            self.stud_radius = .00110 * scale
            pitch = .00250 * scale
            if not np.isfinite(self.grip_radius_mm) or not 10. <= self.grip_radius_mm <= 500.:
                raise ValueError('grip surface radius must be within 10–500 mm')
            self.grip_radius = self.grip_radius_mm / 1000
            # Equal exposed heights along local surface normals. The sphere centres
            # lie just inside the barrel so each cap is attached to the same solid.
            self.stud_height = .85 * self.stud_radius
            center_radius = self.grip_radius + self.stud_height - self.stud_radius
            # A shallow crown is a local surface radius, independent of jaw opening.
            self.grip_core_apex = min(self.grip_radius, .018)
            self.grip_origin_offset = self.grip_radius - self.grip_core_apex
            self.half_depth = self.grip_core_apex + self.stud_height
            self.grip_section = None
            if self.grip_origin_offset > 0:
                angle = np.arcsin(self.grip_core_apex / self.grip_radius)
                theta = np.linspace(-angle, angle, 65)
                y = self.grip_radius * np.sin(theta)
                z = self.grip_radius * np.cos(theta) - self.grip_origin_offset
                self.grip_section = np.column_stack((np.r_[y, y[::-1]], np.r_[z, -z[::-1]]))
            centers = []
            for row in range(-2, 3):
                count = 8 if row % 2 else 7
                for column in range(count):
                    y = (column - (count - 1) / 2) * pitch
                    fraction = y / (3.5 * pitch)
                    # Keep the five staggered rows. The barrel axis runs across
                    # them (local X), and each individual row wraps around it.
                    x = row * pitch * (1. + .10*fraction) + .0004*scale
                    arc_length = y * (1. + .10*fraction) + .0009*scale
                    theta = arc_length / self.grip_radius
                    y = center_radius * np.sin(theta)
                    z = center_radius * np.cos(theta) - self.grip_origin_offset
                    centers.extend(((x, y, z), (x, y, -z)))
            self.stud_centers = np.asarray(centers)
            self.grip_half_length = 3.5*pitch*1.10 + .0009*scale + self.stud_radius
        polygons={'triangle':3}
        base=self.name.removesuffix('_ring')
        if base=='square':self.outer=np.array([[-r,-r],[r,-r],[r,r],[-r,r]])
        elif base in polygons:self.outer=regular(polygons[base],r)
        elif base=='trapezoid':self.outer=r*np.array([[-1,-1],[1,-1],[.5,1],[-.5,1]])
        elif base=='ellipse':
            # One shared inscribed profile for collision, pressure and optical
            # geometry; 128 segments give <0.041% ellipse area deficit.
            self.outer=regular(128,r)*np.array([.65,1.])
        elif base=='diamond':self.outer=np.array([[0,-r],[.65*r,0],[0,r],[-.65*r,0]])
        elif base=='t_shape':self.outer=r*np.array([[-.3,-1],[.3,-1],[.3,.35],[1,.35],[1,1],[-1,1],[-1,.35],[-.3,.35]])
        if self.name.endswith('_ring'):
            # Homothetic regular polygons: scale by the apothem to set wall thickness.
            edge=self.outer[1]-self.outer[0]
            apothem=abs(self.outer[0,0]*edge[1]-self.outer[0,1]*edge[0])/np.linalg.norm(edge)
            if self.wall_mm/1000>=apothem*.8:raise ValueError('ring wall too thick for size; must leave a clear hole')
            self.inner=self.outer*(1-self.wall_mm/1000/apothem)

    @property
    def cylinder_half_length(self):
        return self.radius if self.cylinder_length_mm is None else self.cylinder_length_mm / 2000.

    def grip_indent(self, points):
        """Depth below the visible envelope along a radial line on the grip.

        A gel point that passes a sphere centre during loading still sees the
        outward crown. Distance to the nearest individual solid boundary would
        instead decrease inside overlapping cap and barrel solids.
        """
        p = np.asarray(points)
        radius = np.hypot(p[..., 1], np.abs(p[..., 2]) + self.grip_origin_offset)
        valid = (radius < self.grip_radius + self.stud_height) & (np.abs(p[..., 0]) <= self.grip_half_length)
        depth = np.zeros_like(radius)
        if not np.any(valid):
            return depth
        r = radius[valid]
        active = p[valid]
        divisor = np.maximum(r, 1e-12)
        uy, uz = active[:, 1] / divisor, (np.abs(active[:, 2]) + self.grip_origin_offset) / divisor
        axial = active[:, 0]
        envelope = np.full_like(r, self.grip_radius)
        for cx, cy, cz in self.stud_centers[::2]:
            # Mirrored faces share this calculation; take the outward ray intersection.
            cz += self.grip_origin_offset
            miss_sq = (axial - cx)**2 + (uy*cz - uz*cy)**2
            inside = miss_sq <= self.stud_radius**2
            crown = uy[inside]*cy + uz[inside]*cz + np.sqrt(self.stud_radius**2 - miss_sq[inside])
            envelope[inside] = np.maximum(envelope[inside], crown)
        if self.grip_section is not None:
            envelope = np.minimum(envelope, self.grip_core_apex / np.maximum(np.abs(uy), 1e-12))
        depth[valid] = np.maximum(envelope - r, 0.)
        return depth

    def indentation(self, points):
        if self.name == "grip_studs":
            return self.grip_indent(points)
        return np.maximum(-self._solid_sdf(points)[0], 0.)

    def _solid_sdf(self, points):
        p=np.asarray(points,dtype=float)
        if self.name=='sphere':return sphere_sdf(p,self.radius)
        if self.name=='cylinder_end':return cylinder_sdf(p,self.radius,self.half_depth)
        if self.name=='cylinder_side':
            q=p[..., [0,2,1]].copy();q[...,1]*=-1
            d,n=cylinder_sdf(q,self.radius,self.cylinder_half_length)
            return d,np.stack((n[...,0],n[...,2],-n[...,1]),axis=-1)
        if self.name=='cylinder_side_horizontal':
            # Cylinder axis along object-local x (pad width): horizontal in
            # the upright gripper scene, perpendicular to the closing normal.
            q=p[..., [2,1,0]].copy();q[...,0]*=-1
            d,n=cylinder_sdf(q,self.radius,self.radius)
            return d,np.stack((n[...,2],n[...,1],-n[...,0]),axis=-1)
        planar,normal=polygon_sdf(p[...,:2],self.outer)
        if self.inner is not None:
            inner,ni=polygon_sdf(p[...,:2],self.inner)
            mask=-inner>planar
            normal=np.where(mask[...,None],-ni,normal);planar=np.maximum(planar,-inner)
        return extruded_distance(p, planar, normal, self.half_depth)

    def parts(self):
        if self.outer is None:return []
        if self.inner is not None:
            return [np.array([self.outer[i],self.outer[(i+1)%len(self.outer)],
                              self.inner[(i+1)%len(self.inner)],self.inner[i]]) for i in range(len(self.outer))]
        if self.name=='t_shape':
            # Two non-overlapping rectangles exactly cover the T. Avoid
            # artificial diagonal contact edges from six triangular prisms.
            stem=self.outer[[0,1,2,7]]
            bar=self.outer[[6,3,4,5]]
            return [stem,bar]
        return [self.outer]

    def install(self, root):
        body=root.find(".//body[@name='indenter']")
        body.set('pos', f'0 0 {self.half_depth}')
        old=body.find("geom[@name='probe']")
        attrs=dict(old.attrib)
        for key in ('type','size','mesh','mass'):attrs.pop(key,None)
        for child in list(body):
            if child.tag in ('geom','site','inertial'):body.remove(child)
        # Group 3 is hidden by MuJoCo's default viewer. These solids are both
        # the visible object and its collision geometry, so use visible group 0.
        attrs['group']='0'
        if self.name == 'grip_studs':
            # The core and caps share one free body. Its collision and optical shapes
            # use the same sphere centres, including the stagger between rows.
            body.set('pos', f'{self.fixture_offset_mm/1000} {-self.fixture_axial_mm/1000} {self.half_depth}')
            # Present the right face of the grip; the carrier joints retain pad axes.
            body = ET.SubElement(body, 'body', name='grip_mount', euler=f'{180+self.tilt_x_deg} 0 0')
            if self.grip_section is None:
                core = dict(type='cylinder', size=f'{self.grip_radius} {self.grip_half_length}',
                            quat='.7071067811865476 0 .7071067811865476 0')
            else:
                section = self.grip_section
                vertices = np.vstack([np.column_stack((np.full(len(section), x), section))
                                      for x in (-self.grip_half_length, self.grip_half_length)])
                ET.SubElement(root.find('asset'), 'mesh', name='grip_crowned_core',
                              vertex=' '.join(f'{value:.12g}' for value in vertices.ravel()))
                core = dict(type='mesh', mesh='grip_crowned_core')
            ET.SubElement(body, 'geom', **(attrs | core | dict(mass=str(.9*self.mass_kg))))
            cap_mass = .1 * self.mass_kg / len(self.stud_centers)
            for index, center in enumerate(self.stud_centers, 1):
                ET.SubElement(body, 'geom', **(attrs | dict(name=f'geom_obj_piece_{index:03d}',
                              type='sphere', size=str(self.stud_radius), pos=' '.join(map(str, center)),
                              priority='3', solref='.035 1', solimp='.75 .9 .001 .5 2',
                              mass=str(cap_mass))))
        elif self.outer is None:
            attrs['mass']=str(self.mass_kg)
            if self.name=='sphere':attrs.update(type='sphere',size=str(self.radius))
            elif self.name=='cylinder_end':attrs.update(type='cylinder',size=f'{self.radius} {self.half_depth}')
            elif self.name=='cylinder_side_horizontal':
                attrs.update(type='cylinder',size=f'{self.radius} {self.radius}',
                             quat='.7071067811865476 0 .7071067811865476 0')
            else:
                attrs.update(type='cylinder',
                             size=f'{self.radius} {self.cylinder_half_length}',
                             quat='.7071067811865476 -.7071067811865476 0 0')
            ET.SubElement(body,'geom',**attrs)
        else:
            parts=self.parts();areas=np.array([polygon_area(v) for v in parts]);areas/=areas.sum()
            asset=root.find('asset')
            for i,(v,fraction) in enumerate(zip(parts,areas)):
                name='probe' if i==0 else f'geom_obj_piece_{i:03d}'
                if self.name=='t_shape':
                    # Native boxes supply planar contact manifolds; using a
                    # mesh even for these rectangles changes grasp stability.
                    low,high=v.min(axis=0),v.max(axis=0)
                    half_size=np.r_[(high-low)/2,self.half_depth]
                    center=np.r_[(high+low)/2,0.]
                    ET.SubElement(body,'geom',**(attrs|dict(name=name,type='box',
                                  size=' '.join(f'{x:.12g}' for x in half_size),
                                  pos=' '.join(f'{x:.12g}' for x in center),
                                  mass=str(self.mass_kg*fraction))))
                    continue
                vertices=np.vstack((np.column_stack((v,np.full(len(v),-self.half_depth))),
                                    np.column_stack((v,np.full(len(v),self.half_depth)))))
                mesh=f'test_object_piece_{i:03d}'
                ET.SubElement(asset,'mesh',name=mesh,vertex=' '.join(f'{x:.12g}' for x in vertices.ravel()))
                piece=attrs|dict(name=name,
                                type='mesh',mesh=mesh,mass=str(self.mass_kg*fraction))
                ET.SubElement(body,'geom',**piece)
