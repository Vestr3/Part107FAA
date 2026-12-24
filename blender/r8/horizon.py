"""Revision 8, row 7: the horizon ring (field/horizon.webp) seen from the airport, two layers: a near ring at about 6 km
(5.4 to 6.8 km) and a far ring at about 12 km (9 to 14.5 km) with low hills. Tree lines along section line roads,
woodlots, farmsteads with barns, sheds, grain bins and silos, a small town with a water tower, a grain elevator, a
power line of lattice towers. Earth curvature with standard refraction (effective radius 8,495 km) is built in.

Rendered neutral: a uniform white sky (strength 1), no sun, transparent film, so each page tints it with its own light
and fog colour (day, night, visibility). Two products, both RGBA, straight alpha in PNG, premultiplied in EXR:
  horizon.png         equirect strip, camera at the field origin, CAM_H above the ground, elevation EL0..EL1.
                      u = atan2(y, x) / 2 pi + 0.5 (Blender axes: x east, y north; u = 0.5 looks east, 0.75 north),
                      v = (el - EL0) / (EL1 - EL0), row 0 at the top. For a page camera at height h the near ring sits
                      lower by atan((h - CAM_H) / 6000): shift v by that, or use the layered strip.
  horizon_layers.png  the same ring as two cylinder strips stacked: top half = far ring on a cylinder of radius
                      12,000 m, bottom half = near ring on radius 6,000 m, each drawn from the cylinder's centre at
                      ground height, so the web can place each as a cylinder (exact parallax for any camera height,
                      2 to 120 m and up) and fog each by its own distance. Cylinder height of a row:
                      z = R * tan(el), el linear from LAY[layer].el0 (bottom row of that half) to .el1 (top row).
All numbers go to horizon.json. Usage: python horizon.py -- --out DIR --stage proof|final [--gpu] [--threads N]
"""
import bpy, sys, os, math, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import common as C
import util_ths as U
from nodes_ths import G, new_mat

A = C.args(lambda ap: ap.add_argument("--fp-only", action="store_true"))
FINAL = A.stage == "final"
W = int(round(4096 * A.scale)); H = int(round(384 * A.scale))
WL, HL = W // 2, H // 2
SAMPLES = A.samples or (256 if FINAL else 48)
PROOF = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(A.out))), "proofs", os.path.basename(os.path.abspath(A.out)))
os.makedirs(PROOF, exist_ok=True)
T0 = time.time()
RE = 8.495e6                       # effective earth radius with standard refraction
CAM_H = 2.0                        # eye height of most opening shots (apron, hold line); see the docstring for others
EL0, EL1 = -0.80, 0.80             # degrees, equirect band
LAY = {"far": {"R": 12000.0, "el0": -0.06, "el1": 0.50}, "near": {"R": 6000.0, "el0": -0.04, "el1": 0.56}}
NEAR = (5400.0, 6800.0); FAR = (9000.0, 14500.0)
SECTION = 1609.34                  # one mile: the section line grid of the farm country
rng = np.random.default_rng(10707)


def drop(r): return r * r / (2 * RE)


# ---------------- deterministic value noise (numpy) ----------------
class Noise2:
    def __init__(self, seed, n=512):
        r = np.random.default_rng(seed); self.t = r.random((n, n)); self.n = n

    def __call__(self, x, y):
        n = self.n; xi = np.floor(x).astype(np.int64); yi = np.floor(y).astype(np.int64); fx = x - xi; fy = y - yi
        fx = fx * fx * (3 - 2 * fx); fy = fy * fy * (3 - 2 * fy)
        a = self.t[xi % n, yi % n]; b = self.t[(xi + 1) % n, yi % n]; c = self.t[xi % n, (yi + 1) % n]; d = self.t[(xi + 1) % n, (yi + 1) % n]
        return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy

    def fbm(self, x, y, octaves=5, gain=0.5):
        s = 0; a = 1; t = 0
        for o in range(octaves):
            s = s + a * self(x * 2 ** o + o * 17.3, y * 2 ** o - o * 9.1); t += a; a *= gain
        return s / t


NZ = Noise2(4242); NZ2 = Noise2(777)


def hills(x, y):
    """terrain height in metres: rolling low hills in the far ring, flat farm land nearer"""
    r = np.hypot(x, y)
    ramp = np.clip((r - 9300.0) / 1800.0, 0, 1) ** 1.5
    h = NZ.fbm(x / 2600.0, y / 2600.0, 5, 0.5)
    h = np.clip(h - 0.32, 0, None) ** 1.25 * 220.0
    h += (NZ2.fbm(x / 700.0, y / 700.0, 3) - 0.5) * 8.0
    return h * ramp


# ---------------- mesh building in bulk ----------------
def mesh_from(name, V, F, mat, attrs=None):
    """V (n,3) float, F (m,3) int triangles. attrs: {name: (n,4) float colours per point}"""
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(V)); me.vertices.foreach_set("co", V.astype(np.float32).ravel())
    me.loops.add(F.size); me.loops.foreach_set("vertex_index", F.astype(np.int32).ravel())
    me.polygons.add(len(F)); me.polygons.foreach_set("loop_start", (np.arange(len(F)) * 3).astype(np.int32))
    me.update(); me.validate(clean_customdata=False)
    if attrs:
        for k, a in attrs.items():
            at = me.attributes.new(k, "FLOAT_COLOR", "POINT"); at.data.foreach_set("color", a.astype(np.float32).ravel())
    me.materials.append(mat)
    o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o)
    return o


def icosphere(sub=1):
    t = (1 + 5 ** 0.5) / 2
    V = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
         (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    V = [np.array(v, float) / np.linalg.norm(v) for v in V]
    for _ in range(sub):
        cache = {}; F2 = []
        def mid(a, b):
            k = (min(a, b), max(a, b))
            if k not in cache:
                m = V[a] + V[b]; V.append(m / np.linalg.norm(m)); cache[k] = len(V) - 1
            return cache[k]
        for a, b, c in F:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a); F2 += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        F = F2
    return np.array(V), np.array(F)


def cone(n=8):
    V = [(0, 0, 1)] + [(math.cos(2 * math.pi * i / n), math.sin(2 * math.pi * i / n), 0) for i in range(n)]
    F = [(0, 1 + i, 1 + (i + 1) % n) for i in range(n)]
    return np.array(V, float), np.array(F)


def cylinder(n=8, cap=True):
    V = [(math.cos(2 * math.pi * i / n), math.sin(2 * math.pi * i / n), z) for z in (0, 1) for i in range(n)]
    F = []
    for i in range(n):
        j = (i + 1) % n; F += [(i, j, n + j), (i, n + j, n + i)]
    if cap:
        V.append((0, 0, 1)); c = len(V) - 1; F += [(n + i, n + (i + 1) % n, c) for i in range(n)]
    return np.array(V, float), np.array(F)


class Batch:
    """collects instances of small template meshes into one big mesh"""
    def __init__(self): self.V = []; self.F = []; self.C = []; self.n = 0

    def add(self, Vt, Ft, col):
        self.V.append(Vt); self.F.append(Ft + self.n); self.C.append(np.tile(col, (len(Vt), 1))); self.n += len(Vt)

    def build(self, name, mat):
        if not self.V: return None
        V = np.concatenate(self.V); F = np.concatenate(self.F); Cc = np.concatenate(self.C)
        Cc = np.concatenate([Cc[:, :3], np.ones((len(Cc), 1))], 1)
        return mesh_from(name, V, F, mat, {"tcol": Cc})


ICO_V, ICO_F = icosphere(1)
ICO0_V, ICO0_F = icosphere(0)      # far ring trees: about half a pixel each at 12 km, 20 triangles is plenty
FAR_TREE = [False]
CONE_V, CONE_F = cone(8)
CYL_V, CYL_F = cylinder(6)
BOX_V = np.array([(x, y, z) for z in (0, 1) for y in (-0.5, 0.5) for x in (-0.5, 0.5)], float)
BOX_F = np.array([(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)])


def ground_z(x, y):
    return hills(np.asarray(x), np.asarray(y)) - drop(np.hypot(x, y))


def tree(b, x, y, kind, hgt, r=None):
    """one tree on the ground at x, y: crown (lumpy sphere, cone for cedars, tall ellipsoid for poplars) and trunk"""
    z0 = float(ground_z(x, y))
    if kind == "cedar":
        w = hgt * rng.uniform(0.22, 0.30); V = CONE_V * [w, w, hgt * 0.92]; V[:, 2] += hgt * 0.08
        b.add(V + [x, y, z0], CONE_F, rng.uniform([0.025, 0.040, 0.022], [0.040, 0.060, 0.032]))
        return
    if kind == "poplar":
        rx = hgt * rng.uniform(0.12, 0.16); rz = hgt * 0.42; zc = hgt * 0.55
    else:
        rx = hgt * rng.uniform(0.28, 0.42) if r is None else r; rz = hgt * rng.uniform(0.30, 0.40); zc = hgt - rz
    IV, IF = (ICO0_V, ICO0_F) if FAR_TREE[0] else (ICO_V, ICO_F)
    j = 1 + (rng.random((len(IV), 1)) - 0.5) * 0.38
    V = IV * j * [rx * rng.uniform(0.85, 1.15), rx * rng.uniform(0.85, 1.15), rz]
    V[:, 2] += zc
    col = rng.uniform([0.035, 0.055, 0.022], [0.075, 0.095, 0.040])
    if rng.random() < 0.08: col = rng.uniform([0.08, 0.085, 0.035], [0.11, 0.10, 0.05])    # a few paler or turning trees
    b.add(V + [x, y, z0], IF, col)
    if FAR_TREE[0]: return
    tw = max(0.25, hgt * 0.025); Vt = CYL_V * [tw, tw, zc - rz * 0.6]
    b.add(Vt + [x, y, z0], CYL_F, np.array([0.06, 0.05, 0.04]))


def hedgerow(b, p0, p1, gap=0.35, h=(10, 20)):
    d = np.subtract(p1, p0); L = float(np.hypot(*d))
    if L < 30: return
    t = 0.0; u = d / L; nrm = np.array([-u[1], u[0]])
    while t < L:
        step = rng.uniform(5.5, 9.0); t += step
        if rng.random() < gap * 0.25: t += rng.uniform(10, 60); continue
        p = np.array(p0) + u * t + nrm * rng.normal(0, 2.0)
        k = rng.random(); kind = "cedar" if k < 0.10 else ("poplar" if k < 0.14 else "oak")
        tree(b, p[0], p[1], kind, rng.uniform(*h))


def woodlot(b, cx, cy, rad, dens=1 / 70.0, h=(12, 22)):
    n = int(math.pi * rad * rad * dens)
    for i in range(n):
        a = rng.uniform(0, 2 * math.pi); rr = rad * math.sqrt(rng.random()) * (1 + 0.25 * math.sin(3 * a + cx))
        tree(b, cx + rr * math.cos(a), cy + rr * math.sin(a), "cedar" if rng.random() < 0.06 else "oak", rng.uniform(*h))


def box(b, x, y, w, l, h, rot, col, z0=None):
    c, s = math.cos(rot), math.sin(rot); V = BOX_V * [w, l, h]
    V = np.stack([V[:, 0] * c - V[:, 1] * s, V[:, 0] * s + V[:, 1] * c, V[:, 2]], 1)
    z = float(ground_z(x, y)) if z0 is None else z0
    b.add(V + [x, y, z], BOX_F, col)


def gable(b, x, y, w, l, h, roof_h, rot, wall, roof):
    """a barn or house: walls box and a gable roof prism along its length (l)"""
    z0 = float(ground_z(x, y)); box(b, x, y, w, l, h, rot, wall, z0)
    c, s = math.cos(rot), math.sin(rot); ov = 0.4
    P = np.array([(-w / 2 - ov, -l / 2 - ov, 0), (w / 2 + ov, -l / 2 - ov, 0), (0, -l / 2 - ov, roof_h), (-w / 2 - ov, l / 2 + ov, 0), (w / 2 + ov, l / 2 + ov, 0), (0, l / 2 + ov, roof_h)])
    F = np.array([(0, 1, 2), (3, 5, 4), (0, 2, 5), (0, 5, 3), (1, 4, 5), (1, 5, 2), (0, 3, 4), (0, 4, 1)])
    P = np.stack([P[:, 0] * c - P[:, 1] * s, P[:, 0] * s + P[:, 1] * c, P[:, 2] + h], 1)
    b.add(P + [x, y, z0], F, roof)


def bin_(b, x, y, r, h, col):
    z0 = float(ground_z(x, y)); n = 14
    Vc, Fc = cylinder(n, cap=False); b.add(Vc * [r, r, h] + [x, y, z0], Fc, col)
    Vr, Fr = cone(n); b.add(Vr * [r * 1.04, r * 1.04, r * 0.55] + [x, y, z0 + h], Fr, col * 0.97)


def silo(b, x, y, r, h, col):
    z0 = float(ground_z(x, y)); Vc, Fc = cylinder(12, cap=False); b.add(Vc * [r, r, h] + [x, y, z0], Fc, col)
    Vs = ICO_V.copy(); Vs = Vs[Vs[:, 2] > -0.05] if False else Vs
    b.add(ICO_V * [r, r, r * 0.6] + [x, y, z0 + h], ICO_F, col * 0.95)


def farmstead(bt, bb, cx, cy, rot, big=False):
    red = rng.random() < 0.55
    wall = np.array([0.30, 0.055, 0.040]) if red else np.array([0.36, 0.35, 0.33])
    roofc = np.array([0.22, 0.22, 0.23]) if red else np.array([0.30, 0.30, 0.31])
    off = lambda dx, dy: (cx + dx * math.cos(rot) - dy * math.sin(rot), cy + dx * math.sin(rot) + dy * math.cos(rot))
    x, y = off(0, 0); gable(bb, x, y, 14, 26, 7.5, 5.5, rot, wall, roofc)
    x, y = off(32, 6); gable(bb, x, y, 18, 36, 5.5, 3.2, rot, np.array([0.42, 0.43, 0.44]), np.array([0.46, 0.47, 0.48]))
    x, y = off(-30, 34); gable(bb, x, y, 9, 13, 5.0, 3.2, rot + 0.02, np.array([0.62, 0.61, 0.58]), np.array([0.18, 0.18, 0.19]))
    nb = rng.integers(2, 5)
    for i in range(nb):
        x, y = off(10 + 13 * i, -34); bin_(bb, x, y, rng.uniform(4.0, 6.2), rng.uniform(7.0, 10.5), np.array([0.52, 0.53, 0.54]))
    if big or rng.random() < 0.45:
        for i in range(rng.integers(1, 3)):
            x, y = off(-16 - 8 * i, -22); silo(bb, x, y, 3.0, rng.uniform(18, 24), np.array([0.56, 0.55, 0.52]))
    # shelterbelt: a row of cedars on the north west and trees round the house
    for i in range(16):
        x, y = off(-60 + i * 7.5, 62); tree(bt, x, y, "cedar" if i % 3 else "oak", rng.uniform(9, 15))
    for i in range(9):
        x, y = off(-48 + rng.uniform(-14, 14), 30 + rng.uniform(-18, 22)); tree(bt, x, y, "oak", rng.uniform(13, 22))


def water_tower(bb, x, y, H=38.0):
    """multi leg elevated tank: 4 legs with bracing, riser, ellipsoidal tank with a cone roof and a balcony"""
    z0 = float(ground_z(x, y)); col = np.array([0.62, 0.64, 0.66]); r = 7.5
    for k in range(4):
        a = math.pi / 4 + k * math.pi / 2
        for t in range(10):
            f0, f1 = t / 10, (t + 1) / 10; rb, rt = 6.5, 5.2
            p0 = np.array([math.cos(a) * (rb + (rt - rb) * f0), math.sin(a) * (rb + (rt - rb) * f0), H * f0])
            p1 = np.array([math.cos(a) * (rb + (rt - rb) * f1), math.sin(a) * (rb + (rt - rb) * f1), H * f1])
            seg(bb, p0 + [x, y, z0], p1 + [x, y, z0], 0.45, col)
    for t in range(1, 4):   # tie rods and struts between legs
        zz = H * t / 4
        for k in range(4):
            a0, a1 = math.pi / 4 + k * math.pi / 2, math.pi / 4 + (k + 1) * math.pi / 2; rr = 6.5 + (5.2 - 6.5) * t / 4
            p0 = np.array([math.cos(a0) * rr, math.sin(a0) * rr, zz]); p1 = np.array([math.cos(a1) * rr, math.sin(a1) * rr, zz])
            seg(bb, p0 + [x, y, z0], p1 + [x, y, z0], 0.22, col)
            q1 = np.array([math.cos(a1) * rr, math.sin(a1) * rr, zz - H / 4])
            seg(bb, p0 + [x, y, z0], q1 + [x, y, z0], 0.12, col)
    Vc, Fc = cylinder(10); bb.add(Vc * [1.2, 1.2, H] + [x, y, z0], Fc, col)
    bb.add(ICO_V * [r, r, 4.6] + [x, y, z0 + H + 3.2], ICO_F, col)
    bb.add(CONE_V * [r * 0.92, r * 0.92, 2.6] + [x, y, z0 + H + 5.6], CONE_F, col * 0.96)
    Vb, Fb = cylinder(16, cap=False); bb.add(Vb * [r * 1.06, r * 1.06, 1.1] + [x, y, z0 + H + 2.4], Fb, col * 0.9)


def seg(b, p0, p1, w, col):
    d = np.subtract(p1, p0); L = float(np.linalg.norm(d))
    if L < 1e-6: return
    z = d / L; a = np.array([1, 0, 0]) if abs(z[0]) < 0.9 else np.array([0, 1, 0]); xax = np.cross(z, a); xax /= np.linalg.norm(xax); yax = np.cross(z, xax)
    Vb = BOX_V * [w, w, L]; Vb = Vb[:, :1] * xax + Vb[:, 1:2] * yax + Vb[:, 2:3] * z
    b.add(Vb + p0, BOX_F, col)


def pylon(bb, x, y, rot, H=32.0):
    """a lattice transmission tower: 4 tapered legs, X bracing, a waist and two cross arms"""
    z0 = float(ground_z(x, y)); col = np.array([0.40, 0.41, 0.42])
    c, s = math.cos(rot), math.sin(rot); R = lambda p: np.array([p[0] * c - p[1] * s, p[0] * s + p[1] * c, p[2]]) + [x, y, z0]
    legs = [(-1, -1), (1, -1), (1, 1), (-1, 1)]; wb, wt = 3.4, 0.9
    for (sx, sy) in legs:
        seg(bb, R((sx * wb, sy * wb, 0)), R((sx * wt, sy * wt, H)), 0.28, col)
    for k in range(6):
        z1, z2 = H * k / 6, H * (k + 1) / 6; w1 = wb + (wt - wb) * k / 6; w2 = wb + (wt - wb) * (k + 1) / 6
        for i in range(4):
            (ax, ay), (bx, by) = legs[i], legs[(i + 1) % 4]
            seg(bb, R((ax * w1, ay * w1, z1)), R((bx * w2, by * w2, z2)), 0.10, col)
            seg(bb, R((bx * w1, by * w1, z1)), R((ax * w2, ay * w2, z2)), 0.10, col)
    for za, half in ((H * 0.80, 7.5), (H * 0.97, 5.0)):
        seg(bb, R((-half, 0, za)), R((half, 0, za)), 0.35, col)
        seg(bb, R((-half, 0, za)), R((-wt, 0, za + 2.0)), 0.15, col); seg(bb, R((half, 0, za)), R((wt, 0, za + 2.0)), 0.15, col)
    return [R((sx, 0, H * 0.80 - 2.4)) for sx in (-7.0, 7.0)] + [R((0, 0, H * 0.97 - 2.0))]


def wires(bb, A_pts, B_pts):
    col = np.array([0.30, 0.30, 0.31])
    for p0, p1 in zip(A_pts, B_pts):
        n = 12; prev = None
        for i in range(n + 1):
            t = i / n; p = np.array(p0) * (1 - t) + np.array(p1) * t; p[2] -= 4 * 9.0 * t * (1 - t)
            if prev is not None: seg(bb, prev, p, 0.06, col)   # conductor bundle drawn 6 cm thick (real 3 cm)
            prev = p


def build_scene():
    bt = {"near": Batch(), "far": Batch()}; bb = {"near": Batch(), "far": Batch()}
    # hedgerows on the section lines, kept where they fall in each ring
    for ring, (r0, r1), keep in (("near", NEAR, 0.55), ("far", FAR, 0.38)):
        FAR_TREE[0] = ring == "far"
        K = int(r1 / SECTION) + 1
        for axis in (0, 1):
            for k in range(-K, K + 1):
                c = k * SECTION + rng.normal(0, 8)
                for j in range(-K, K):
                    a, bnd = j * SECTION, (j + 1) * SECTION
                    if rng.random() > keep: continue
                    p0 = (c, a) if axis == 0 else (a, c); p1 = (c, bnd) if axis == 0 else (bnd, c)
                    m0, m1 = np.hypot(*p0), np.hypot(*p1); mid = np.hypot((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2)
                    if max(m0, m1, mid) < r0 or min(m0, m1, mid) > r1: continue
                    # clip the run to the ring by sampling: keep the stretch inside
                    ts = np.linspace(0, 1, 60); pts = np.array(p0)[None] * (1 - ts[:, None]) + np.array(p1)[None] * ts[:, None]
                    ins = (np.hypot(pts[:, 0], pts[:, 1]) > r0) & (np.hypot(pts[:, 0], pts[:, 1]) < r1)
                    if ins.sum() < 2: continue
                    idx = np.where(ins)[0]; hedgerow(bt[ring], pts[idx[0]], pts[idx[-1]], h=(10, 19) if ring == "near" else (11, 20))
    # woodlots, denser on the far hills
    for ring, (r0, r1), n in (("near", NEAR, 26), ("far", FAR, 120)):
        FAR_TREE[0] = ring == "far"
        for i in range(n):
            a = rng.uniform(-math.pi, math.pi); rr = rng.uniform(r0 + 100, r1 - 100); x, y = rr * math.cos(a), rr * math.sin(a)
            if ring == "far" and hills(np.array([x]), np.array([y]))[0] < 8 and rng.random() < 0.5: continue
            woodlot(bt[ring], x, y, rng.uniform(60, 220) if ring == "near" else rng.uniform(120, 420), 1 / 75.0 if ring == "near" else 1 / 170.0)
    # farmsteads on the section grid, about one a mile in the near ring
    for ring, (r0, r1), n in (("near", NEAR, 11), ("far", FAR, 26)):
        FAR_TREE[0] = ring == "far"
        for i in range(n):
            a = (i + rng.uniform(0.1, 0.9)) / n * 2 * math.pi - math.pi; rr = rng.uniform(r0 + 150, r1 - 150)
            farmstead(bt[ring], bb[ring], rr * math.cos(a), rr * math.sin(a), rng.normal(0, 0.03) + (math.pi / 2 if rng.random() < 0.5 else 0), big=(i % 4 == 0))
    FAR_TREE[0] = False
    # the town to the south south west: houses in streets, trees, the water tower
    tx, ty = 6150 * math.cos(math.radians(-104)), 6150 * math.sin(math.radians(-104))
    for i in range(-5, 6):
        for j in range(-4, 5):
            if rng.random() < 0.25: continue
            x, y = tx + i * 55 + rng.normal(0, 4), ty + j * 48 + rng.normal(0, 4)
            if abs(i) < 1 and abs(j) < 1: continue
            gable(bb["near"], x, y, rng.uniform(9, 13), rng.uniform(11, 16), rng.uniform(3.2, 6.0), rng.uniform(2.2, 3.4), rng.choice([0, math.pi / 2]),
                  rng.uniform([0.40, 0.38, 0.34], [0.66, 0.64, 0.60]), rng.uniform([0.12, 0.12, 0.12], [0.30, 0.26, 0.24]))
            if rng.random() < 0.6: tree(bt["near"], x + rng.uniform(-18, 18), y + rng.uniform(-18, 18), "oak", rng.uniform(12, 21))
    water_tower(bb["near"], tx + 20, ty + 10, 38.0)
    # a grain elevator by a rail line in the far ring, to the west north west
    ex, ey = 11800 * math.cos(math.radians(160)), 11800 * math.sin(math.radians(160))
    for i in range(6): silo(bb["far"], ex + i * 7.2, ey, 3.5, 34.0, np.array([0.58, 0.57, 0.54]))
    box(bb["far"], ex + 18, ey + 9, 14, 10, 44, 0.0, np.array([0.55, 0.54, 0.51]))
    for i in range(5): bin_(bb["far"], ex - 30 - i * 16, ey + 12, 7.0, 12.0, np.array([0.52, 0.53, 0.54]))
    # a second, farther water tower to the east north east
    water_tower(bb["far"], 12300 * math.cos(math.radians(32)), 12300 * math.sin(math.radians(32)), 40.0)
    # the power line: lattice towers every 350 m on y = 5,750 m (crosses the near ring in the north)
    prev = None
    for k in range(-9, 10):
        x = k * 350.0; y = 5750.0 + x * 0.06
        pts = pylon(bb["near"], x, y, math.atan2(0.06, 1.0) + math.pi / 2)
        if prev: wires(bb["near"], prev, pts)
        prev = pts
    return bt, bb


def ground_mesh(r0, r1, nr, na, with_hills):
    rs = np.geomspace(r0, r1, nr); az = np.linspace(-math.pi, math.pi, na, endpoint=False)
    R, Az = np.meshgrid(rs, az, indexing="ij"); X = R * np.cos(Az); Y = R * np.sin(Az)
    Z = (hills(X, Y) if with_hills else 0.0) - drop(R)
    V = np.stack([X, Y, Z], -1).reshape(-1, 3)
    i = np.arange(nr - 1)[:, None] * na; j = np.arange(na)[None]; j2 = (j + 1) % na
    a = i + j; b = i + j2; c = i + na + j2; d = i + na + j
    F = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])
    return V, F


def materials():
    mt, gt = new_mat("foliage_horizon_trees"); b = mt.node_tree.nodes["Principled BSDF"]
    at = gt.node("ShaderNodeAttribute"); at.attribute_name = "tcol"; gt.nt.links.new(at.outputs["Color"], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.85
    mb, gb = new_mat("plain_horizon_buildings"); b2 = mb.node_tree.nodes["Principled BSDF"]
    at2 = gb.node("ShaderNodeAttribute"); at2.attribute_name = "tcol"; gb.nt.links.new(at2.outputs["Color"], b2.inputs["Base Color"])
    b2.inputs["Roughness"].default_value = 0.6
    # ground: quarter section fields (805 m) in crop colours, darker in the woods on the hills
    mg, gg = new_mat("grass_horizon_ground"); b3 = mg.node_tree.nodes["Principled BSDF"]
    P = gg.objco(); x, y, z = gg.sep(P)
    fid = gg.comb(gg.floor(gg.div(x, 804.67)), gg.floor(gg.div(y, 804.67)), 0.0)
    r = gg.white(fid)
    n = gg.noise3(P, 1 / 300.0, 4.0, 0.6)
    c_green = gg.comb(0.075, 0.105, 0.040); c_stub = gg.comb(0.200, 0.170, 0.105); c_plow = gg.comb(0.110, 0.085, 0.060); c_pas = gg.comb(0.105, 0.115, 0.055)
    c = gg.mixc(gg.math("GREATER_THAN", r, 0.35), c_green, c_stub)
    c = gg.mixc(gg.math("GREATER_THAN", r, 0.62), c, c_plow)
    c = gg.mixc(gg.math("GREATER_THAN", r, 0.82), c, c_pas)
    c = gg.mixc(gg.mul(gg.sub(n, 0.5), 0.6), c, gg.comb(0.06, 0.07, 0.035))
    gg.nt.links.new(c, b3.inputs["Base Color"]); b3.inputs["Roughness"].default_value = 0.95
    return mt, mb, mg


def pano_cam(name, h, el0, el1):
    cd = bpy.data.cameras.new(name); cd.type = "PANO"; cd.panorama_type = "EQUIRECTANGULAR"
    cd.latitude_min, cd.latitude_max = math.radians(el0), math.radians(el1)
    cd.longitude_min, cd.longitude_max = -math.pi, math.pi
    cd.clip_start, cd.clip_end = 1.0, 40000.0
    co = bpy.data.objects.new(name, cd); bpy.context.scene.collection.objects.link(co)
    co.location = (0, 0, h); co.rotation_euler = (math.radians(90), 0, math.radians(-90))
    return co


def straight(a):
    """premultiplied RGBA -> straight alpha"""
    al = a[..., 3:4]; rgb = np.where(al > 1e-4, a[..., :3] / np.maximum(al, 1e-4), 0.0)
    return np.concatenate([rgb, al], -1)


def main():
    sc = C.reset(); C.device(A, SAMPLES); sc.cycles.samples = SAMPLES
    sc.cycles.max_bounces = 4; sc.cycles.diffuse_bounces = 2
    sc.render.filter_size = 1.2
    C.world_uniform(1.0)
    mt, mb, mg = materials()
    t1 = time.time()
    bt, bb = build_scene()
    objs = {}
    for ring in ("near", "far"):
        objs["trees_" + ring] = bt[ring].build("trees_" + ring, mt)
        objs["bld_" + ring] = bb[ring].build("bld_" + ring, mb)
    Vn, Fn = ground_mesh(5000.0, 9000.0, 60, 2048, False); objs["ground_near"] = mesh_from("ground_near", Vn, Fn, mg)
    Vf, Ff = ground_mesh(9000.0, 14500.0, 90, 8192, True); objs["ground_far"] = mesh_from("ground_far", Vf, Ff, mg)
    t_build = time.time() - t1
    tris = {k: len(o.data.polygons) for k, o in objs.items() if o}
    print("SCENE", json.dumps(tris), "build s", round(t_build, 1))
    fp = C.fingerprint([o for o in objs.values() if o])
    if A.fp_only:
        print("FP", A.stage, json.dumps(fp)); json.dump({"stage": A.stage, "fp": fp}, open(os.path.join(A.out, f"fp_{A.stage}.json"), "w")); return
    out = {}
    # 1) equirect strip from the eye height
    cam = pano_cam("pano", CAM_H + float(-drop(0.0)), EL0, EL1)
    # Blender's equirect runs its longitude clockwise seen from above; mirror it so u grows with atan2(y, x)
    # (checked with markers: +x at u = 0.5, +y at u = 0.75 after the flip)
    eq = U.render_exr(os.path.join(A.out, "exr", "horizon_raw.exr"), cam, W, H, True)[:, ::-1]
    U.write_exr(os.path.join(A.out, "exr", "horizon.exr"), eq); os.remove(os.path.join(A.out, "exr", "horizon_raw.exr"))
    out["horizon"] = straight(eq)
    # 2) layered strips: each ring alone, from the centre at ground height, on its own band
    halves = {}
    for ring in ("far", "near"):
        for k, o in objs.items():
            if o is None: continue
            mine = k.endswith(ring) and not (ring == "near" and k == "ground_near")
            o.hide_render = not mine
        L = LAY[ring]; cam_l = pano_cam("pano_" + ring, 0.0, L["el0"], L["el1"])
        halves[ring] = straight(U.render_exr(os.path.join(A.out, "exr", f"horizon_{ring}.exr"), cam_l, W, H // 2, True)[:, ::-1])
        os.remove(os.path.join(A.out, "exr", f"horizon_{ring}.exr"))
    for o in objs.values():
        if o: o.hide_render = False
    out["horizon_layers"] = np.concatenate([halves["far"], halves["near"]], 0)
    U.write_exr(os.path.join(A.out, "exr", "horizon_layers.exr"),
                np.concatenate([out["horizon_layers"][..., :3] * out["horizon_layers"][..., 3:], out["horizon_layers"][..., 3:]], -1))
    st = {}
    for name, a in out.items():
        srgb = np.concatenate([U.lin2srgb(np.clip(a[..., :3], 0, 1)), a[..., 3:]], -1)
        U.write_img(os.path.join(A.out, name + ".png"), srgb, depth="16", mode="RGBA", colorspace="sRGB")
        lite = U.box_down(np.concatenate([a[..., :3] * a[..., 3:], a[..., 3:]], -1), 2)
        lite = straight(lite); lsrgb = np.concatenate([U.lin2srgb(np.clip(lite[..., :3], 0, 1)), lite[..., 3:]], -1)
        U.write_img(os.path.join(A.out, name + "-lite.png"), lsrgb, depth="16", mode="RGBA", colorspace="sRGB")
        al = a[..., 3]; cov = al > 0.5
        st[name] = {"shape": list(a.shape), "nan": int(np.isnan(a).sum()), "alpha_cover": round(float(al.mean()), 4),
                    "rgb_mean_opaque": [round(float(x), 4) for x in a[..., :3][cov].mean(0)] if cov.any() else None,
                    "srgb_p1_p99_opaque": [round(float(np.percentile(srgb[..., :3][cov], 1)) * 255), round(float(np.percentile(srgb[..., :3][cov], 99)) * 255)] if cov.any() else None}
    # tallest thing per column in the equirect: the skyline, as a number for the report
    a = out["horizon"]; rows = np.arange(a.shape[0])
    sky = a[..., 3] > 0.5; top_row = np.where(sky.any(0), sky.argmax(0), a.shape[0])
    el_top = EL1 - (EL1 - EL0) * (top_row + 0.5) / a.shape[0]
    st["horizon"]["skyline_el_deg_p5_p50_p95"] = [round(float(np.percentile(el_top, p)), 3) for p in (5, 50, 95)]
    # proofs: strips tinted as the pages will (day haze, mist, night), crops of the hero sectors, the layers
    fogs = {"day": (np.array([0.70, 0.71, 0.72]), np.array([0.55, 0.66, 0.95]) * 0.5 + np.array([1.0, 0.88, 0.72]) * 0.25, 0.14),
            "mist": (np.array([0.68, 0.70, 0.72]), np.array([0.5, 0.52, 0.55]), 0.55),
            "night": (np.array([0.006, 0.008, 0.013]), np.array([0.02, 0.025, 0.04]), 0.15)}
    def tint(a, fog, light, f):
        sky_band = np.linspace(1, 0, a.shape[0])[:, None, None] * 0.25
        skyc = fog * (1.05 - sky_band) + np.array([0.10, 0.24, 0.62]) * sky_band * (fog.mean() > 0.1)
        obj = a[..., :3] * light / 0.5 * 0.5; obj = obj * (1 - f) + fog * f
        return U.lin2srgb(obj * a[..., 3:] + skyc * (1 - a[..., 3:]))
    pics = []
    for k, (fog, light, f) in fogs.items(): pics.append(tint(out["horizon"], fog, light, f))
    eqp = out["horizon"]; Wp = eqp.shape[1]
    def crop(a, az_deg, span=40):
        u = (az_deg / 360.0 + 0.5) % 1.0; c0 = int((u - span / 720.0) * Wp); c1 = int((u + span / 720.0) * Wp)
        idx = np.arange(c0, c1) % Wp; return a[:, idx]
    for az in (-104, 90, 160, 32):
        pics.append(tint(crop(eqp, az), *fogs["day"]))
    lay = out["horizon_layers"]; pics.append(tint(lay, *fogs["day"]))
    sheet_rows = []
    for p in pics:
        sheet_rows.append(U.fit(p, 1800, max(60, int(1800 * p.shape[0] / p.shape[1]))))
    gapr = np.full((8, 1800, 3), 0.06, np.float32); sheet = np.concatenate(sum([[r, gapr] for r in sheet_rows], []), 0)
    U.write_img(os.path.join(PROOF, "horizon_sheet.png"), sheet, depth="8", colorspace="sRGB")
    # a perspective look from the apron toward the town (36 deg like the airport page)
    sc.cycles.samples = 48 if not FINAL else 256
    cam_p = U.camera("look", (0, 0, CAM_H), (6150 * math.cos(math.radians(-104)), 6150 * math.sin(math.radians(-104)), 25.0), lens=50, clip=(1, 40000))
    look = U.render_exr(os.path.join(PROOF, "horizon_look.exr"), cam_p, 960, 300, True)
    lk = tint(straight(look), *fogs["day"]); U.write_img(os.path.join(PROOF, "horizon_look_town.png"), lk, depth="8", colorspace="sRGB")
    cam_q = U.camera("look2", (0, 0, 120.0), (0, 6000, 20.0), lens=50, clip=(1, 40000))
    look2 = U.render_exr(os.path.join(PROOF, "horizon_look2.exr"), cam_q, 960, 300, True)
    U.write_img(os.path.join(PROOF, "horizon_look_north_120m.png"), tint(straight(look2), *fogs["day"]), depth="8", colorspace="sRGB")
    meta = {"equirect": {"file": "horizon", "cam_h_m": CAM_H, "el0_deg": EL0, "el1_deg": EL1, "u": "atan2(y, x) / 2pi + 0.5, Blender x east y north (web: x east, z = -north)",
                         "v": "(el - el0) / (el1 - el0), row 0 at the top", "parallax": "for a camera at height h shift el by -atan((h - cam_h) / 6000) for the near ring"},
            "layers": {"file": "horizon_layers", "top_half": dict(LAY["far"], ring="far"), "bottom_half": dict(LAY["near"], ring="near"),
                       "row_height": "z = R * tan(el), el linear el0 (bottom row of the half) .. el1 (top row)", "centre": [0, 0], "base_z": 0.0},
            "alpha": "PNG straight alpha, EXR premultiplied", "colour": "rendered under a uniform white sky, strength 1, no sun: albedo times sky visibility; web multiplies by its light and mixes its fog by distance (6 km near, 12 km far)",
            "earth": {"effective_radius_m": RE, "drop_6km_m": round(drop(6000), 2), "drop_12km_m": round(drop(12000), 2)}}
    json.dump(meta, open(os.path.join(A.out, "horizon.json"), "w"), indent=1)
    rep = {"item": "horizon", "stage": A.stage, "fingerprint": fp, "size": [W, H], "lite": [WL, HL], "samples": SAMPLES, "scene_triangles": tris,
           "features": {"near_ring_m": NEAR, "far_ring_m": FAR, "town_water_tower_az_deg": -104, "far_water_tower_az_deg": 32,
                        "grain_elevator_az_deg": 160, "power_line": "lattice towers every 350 m along y = 5,750 m, about az 58 to 122 deg",
                        "farmsteads": "11 near, 26 far: barn, machine shed, house, 2 to 4 grain bins, stave silos, shelterbelt"},
           "stats": st, "meta": meta, "build_s": round(t_build, 1),
           "proofs": [os.path.join(PROOF, x) for x in ("horizon_sheet.png", "horizon_look_town.png", "horizon_look_north_120m.png")],
           "sheet_rows": "equirect tinted day, mist, night; crops (80 deg) town az -104, power line az 90, elevator az 160, far tower az 32; layers tinted day",
           "job": {"command": "blender -b --factory-startup -P r8/horizon.py -- --out out/horizon --stage final --gpu",
                   "est_rtx5090_s": 150, "cloud_seconds": round(time.time() - T0, 1)},
           "script_sha": U.script_sha(os.path.abspath(__file__))}
    C.report(A, "horizon", rep)


main()
