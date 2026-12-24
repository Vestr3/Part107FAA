"""Revision 8 row 6: the trainer. One Blender model of a generic high wing four seat trainer at true size.

Span 11.00 m, length 8.22 m (spinner tip y +3.90 to rudder y -4.32), height 2.72 m, wheels on z = 0.
Blender frame: x right (starboard), y forward (nose +y), z up; exported y up, so in three.js the nose points to -z,
exactly as the old public/airport/trainer.glb (bounds checked in the report).
Nodes: "prop" (spinner and blades, origin on the hub, identity rotation: it spins about its own three.js z axis),
"nav_l" (left tip, red), "nav_r" (right tip, green), "tail" (white, tail cone stinger): empties, as before.
Low models: full (about 55,000 triangles) and lite (about 13,000), built by the same code at two resolutions.
High model: the skins at twice the resolution plus panel lap joints and rivet rows as real geometry. Bakes from high
to low (Selected to Active): base colour, roughness, metallic, tangent space normal; sky visibility with one bounce
(R of the ORM) on the low model. Atlas 2048 (full) and 1024 (lite) on TEXCOORD_0 (unique, no overlap; a copy named
UV1 on TEXCOORD_1 for the web's aoMap convention).

Run: python trainer.py -- --out OUT --stage proof|final [--gpu] [--threads N] [--proofs DIR] [--no-proofs]
"""
import bpy, bmesh, sys, os, json, math, time
import numpy as np
from mathutils import Vector, Matrix

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import common as C

def log(*a): print("[trainer]", *a, flush=True)

FULL = dict(name="full", fus_nt=104, fus_ny=118, wing_ns=22, wing_nc=30, tail_ns=9, tail_nc=20, lathe=32, tube=10, interior=True, res=2048, tri_budget=60000)
LITE = dict(name="lite", fus_nt=48, fus_ny=60, wing_ns=10, wing_nc=15, tail_ns=5, tail_nc=10, lathe=16, tube=6, interior=False, res=1024, tri_budget=14000)
HIGH = dict(name="high", fus_nt=208, fus_ny=236, wing_ns=44, wing_nc=60, tail_ns=18, tail_nc=40, lathe=48, tube=12, interior=True, res=0, tri_budget=0)

# ------------------------------------------------------------------------------------------------ geometry helpers
def pchip(xk, yk, x):
    """monotone cubic interpolation (Fritsch Carlson); xk ascending"""
    xk = np.asarray(xk, float); yk = np.asarray(yk, float); x = np.asarray(x, float)
    h = np.diff(xk); d = np.diff(yk) / h; m = np.zeros_like(yk)
    for i in range(1, len(xk) - 1):
        if d[i - 1] * d[i] > 0:
            w1 = 2 * h[i] + h[i - 1]; w2 = h[i] + 2 * h[i - 1]; m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])
    m[0] = d[0]; m[-1] = d[-1]
    i = np.clip(np.searchsorted(xk, x) - 1, 0, len(xk) - 2); t = (x - xk[i]) / h[i]
    h00 = 2 * t ** 3 - 3 * t ** 2 + 1; h10 = t ** 3 - 2 * t ** 2 + t; h01 = -2 * t ** 3 + 3 * t ** 2; h11 = t ** 3 - t ** 2
    return h00 * yk[i] + h10 * h[i] * m[i] + h01 * yk[i + 1] + h11 * h[i] * m[i + 1]

def smooth(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)

def new_obj(name, me, mats=(), coll=None, loc=(0, 0, 0)):
    o = bpy.data.objects.new(name, me); (coll or bpy.context.scene.collection).objects.link(o); o.location = loc
    for m in mats: o.data.materials.append(m)
    return o

class MB:
    """mesh builder: vertices, faces with material slot index, optional per vertex attribute 'seam'"""
    def __init__(s): s.V = []; s.F = []; s.M = []; s.S = []
    def v(s, p, seam=1.0): s.V.append(tuple(float(c) for c in p)); s.S.append(seam); return len(s.V) - 1
    def f(s, idx, m=0):
        idx = list(idx)
        if len(set(idx)) < 3: return
        s.F.append(idx); s.M.append(m)
    def grid(s, P, m=0, wrap_u=False, wrap_v=False, flip=False, seam=None, skip=None):
        """P: (nu, nv, 3) surface grid; quads between rows"""
        nu, nv = P.shape[:2]; base = len(s.V)
        for i in range(nu):
            for j in range(nv): s.v(P[i, j], 1.0 if seam is None else seam[i, j])
        iu = nu if wrap_u else nu - 1; jv = nv if wrap_v else nv - 1
        for i in range(iu):
            for j in range(jv):
                if skip is not None and skip(i, j): continue
                a = base + i * nv + j; b = base + ((i + 1) % nu) * nv + j; c = base + ((i + 1) % nu) * nv + (j + 1) % nv; d = base + i * nv + (j + 1) % nv
                s.f((a, d, c, b) if flip else (a, b, c, d), m)
        return base
    def add(s, other, m_map=None):
        o = len(s.V); s.V += other.V; s.S += other.S
        for f, m in zip(other.F, other.M): s.F.append([i + o for i in f]); s.M.append(m_map[m] if m_map else m)
    def mesh(s, name, smooth_shade=True, auto_angle=None):
        me = bpy.data.meshes.new(name); me.from_pydata(s.V, [], s.F); me.update()
        if s.M: me.polygons.foreach_set("material_index", np.asarray(s.M, np.int32))
        me.polygons.foreach_set("use_smooth", np.full(len(me.polygons), smooth_shade, bool))
        a = me.attributes.new("seam", "FLOAT", "POINT"); a.data.foreach_set("value", np.asarray(s.S, np.float32))
        return me
    def tris(s): return sum(len(f) - 2 for f in s.F)

def weld(o, dist=1e-5):
    bm = bmesh.new(); bm.from_mesh(o.data); bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=dist)
    bmesh.ops.dissolve_degenerate(bm, dist=1e-7, edges=bm.edges)
    seen = {}; dup = []
    for f in bm.faces:
        k = tuple(sorted(v.index for v in f.verts))
        if k in seen: dup.append(f)
        else: seen[k] = f
    if dup: bmesh.ops.delete(bm, geom=dup, context="FACES")
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(o.data); bm.free()

def sharp_edges(o, angle_deg=40):
    """mark edges sharper than angle as sharp so smooth shading keeps creases (trailing edges, caps, boxes)"""
    me = o.data; bm = bmesh.new(); bm.from_mesh(me); thr = math.radians(angle_deg)
    for e in bm.edges:
        if len(e.link_faces) == 2 and e.calc_face_angle(0) > thr: e.smooth = False
        elif len(e.link_faces) != 2: e.smooth = True
    bm.to_mesh(me); bm.free()

def lathe(profile, n, axis="y", center=(0, 0, 0), m=0, mb=None, close_ends=True):
    """profile: list of (r, a) with a along the axis; returns an MB"""
    mb = mb or MB(); cx, cy, cz = center; P = np.zeros((len(profile), n, 3))
    for i, (r, a) in enumerate(profile):
        for j in range(n):
            t = 2 * math.pi * j / n; c, s = math.cos(t) * r, math.sin(t) * r
            if axis == "y": P[i, j] = (cx + c, cy + a, cz + s)
            elif axis == "x": P[i, j] = (cx + a, cy + c, cz + s)
            else: P[i, j] = (cx + c, cy + s, cz + a)
    base = mb.grid(P, m, wrap_v=True, flip=(axis == "y"))
    if close_ends:
        for i in (0, len(profile) - 1):
            if profile[i][0] > 1e-4:
                c = mb.v((cx + (profile[i][1] if axis == "x" else 0), cy + (profile[i][1] if axis == "y" else 0), cz + (profile[i][1] if axis == "z" else 0)))
                for j in range(n):
                    a, b = base + i * n + j, base + i * n + (j + 1) % n
                    mb.f((c, b, a) if (i == 0) != (axis == "y") else (c, a, b), m)
    return mb

def sweep_tube(path, radii, n, m=0, mb=None, caps=True, prof=None):
    """tube along a polyline; prof(k, n) -> (u, v) cross section scale for non round sections"""
    mb = mb or MB(); P = np.asarray(path, float); T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True)
    a = np.array([0, 0, 1.0]) if abs(T[0][2]) < 0.9 else np.array([1.0, 0, 0])
    N0 = np.cross(T[0], a); N0 /= np.linalg.norm(N0); Ns = [N0]
    for i in range(1, len(P)):
        nn = Ns[-1] - T[i] * np.dot(Ns[-1], T[i]); Ns.append(nn / np.linalg.norm(nn))
    G = np.zeros((len(P), n, 3))
    for i in range(len(P)):
        B = np.cross(T[i], Ns[i])
        for k in range(n):
            t = 2 * math.pi * k / n; u, v = (math.cos(t), math.sin(t)) if prof is None else prof(k, n)
            r = radii[i] if np.ndim(radii[i]) == 0 else None
            if r is None: G[i, k] = P[i] + radii[i][0] * u * Ns[i] + radii[i][1] * v * B
            else: G[i, k] = P[i] + r * (u * Ns[i] + v * B)
    base = mb.grid(G, m, wrap_v=True)
    if caps:
        for i in (0, len(P) - 1):
            c = mb.v(P[i])
            for k in range(n):
                a_, b_ = base + i * n + k, base + i * n + (k + 1) % n
                mb.f((c, b_, a_) if i == 0 else (c, a_, b_), m)
    return mb

def rbox(mb, c, size, r, m=0, n=3):
    """a rounded box (seat cushions, panels): a cube grid pushed toward a superellipsoid"""
    c = np.array(c, float); hs = np.array(size, float) / 2; k = n * 2 + 1
    faces = []
    for ax in range(3):
        for sg in (-1, 1):
            G = np.zeros((k, k, 3))
            for i in range(k):
                for j in range(k):
                    u, v = -1 + 2 * i / (k - 1), -1 + 2 * j / (k - 1); p = np.zeros(3); p[ax] = sg
                    o = [a for a in range(3) if a != ax]; p[o[0]] = u; p[o[1]] = v
                    q = np.sign(p) * np.abs(p) ** 1.0
                    # round the edges: map the cube point toward a rounded box with radius r
                    inner = hs - r; d = q * hs; cl = np.clip(d, -inner, inner); off = d - cl
                    ln = np.linalg.norm(off); d = cl + (off / ln * r if ln > 1e-9 else off)
                    G[i, j] = c + d
            flip = (sg < 0) != (ax == 1)
            mb.grid(G, m, flip=flip)
    return mb

# ------------------------------------------------------------------------------------------------ fuselage
FY  = [-4.20, -3.80, -3.00, -2.00, -1.20, -0.50, 0.00, 0.35, 0.60, 1.50, 2.00, 2.10, 2.30, 2.55, 2.80, 3.10, 3.35, 3.52, 3.62]
FHW = [0.055, 0.10, 0.18, 0.30, 0.40, 0.49, 0.54, 0.56, 0.565, 0.565, 0.56, 0.555, 0.545, 0.53, 0.51, 0.47, 0.41, 0.31, 0.17]
FZB = [1.55, 1.47, 1.32, 1.15, 1.02, 0.92, 0.86, 0.83, 0.81, 0.80, 0.80, 0.80, 0.80, 0.80, 0.80, 0.81, 0.84, 0.90, 1.03]
FZT = [1.60, 1.62, 1.65, 1.70, 1.76, 1.84, 1.93, 1.99, 2.00, 2.00, 1.985, 1.88, 1.70, 1.51, 1.50, 1.49, 1.48, 1.45, 1.37]
FE  = [2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 2.8, 2.8, 2.8, 2.8, 2.8, 2.8, 2.7, 2.55, 2.4, 2.2, 2.0]
Y_NOSE, Y_TAIL = 3.62, -4.20

def fsec(y):
    return pchip(FY, FHW, y), pchip(FY, FZB, y), pchip(FY, FZT, y), pchip(FY, FE, y)

def fpt(y, th):
    """fuselage skin point: th in [-pi, pi), 0 at the top, +pi/2 on the right side (+x)"""
    hw, zb, zt, e = fsec(y); cz = (zb + zt) / 2; hh = (zt - zb) / 2
    s, c = np.sin(th), np.cos(th)
    x = np.sign(s) * np.abs(s) ** (2 / e) * hw; z = cz + np.sign(c) * np.abs(c) ** (2 / e) * hh
    return np.stack(np.broadcast_arrays(x, y, z), -1)

def fnormal(y, th, d=1e-4):
    a = fpt(y + d, th) - fpt(y - d, th); b = fpt(y, th + d) - fpt(y, th - d); n = np.cross(b, a)
    return n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12)

def th_at(y, z, side):
    """skin angle on one side where the skin reaches height z (z falls as |th| grows)"""
    a, b = 0.0, math.pi
    for _ in range(40):
        m = (a + b) / 2
        if fpt(y, m)[2] > z: a = m
        else: b = m
    return side * (a + b) / 2

def rounded_poly(pts, r, n=5):
    """a closed polygon (list of (a, b)) with corners rounded by radius r (same units), n points per corner"""
    P = np.array(pts, float); out = []
    for i in range(len(P)):
        p0, p1, p2 = P[i - 1], P[i], P[(i + 1) % len(P)]
        d0 = (p0 - p1) / np.linalg.norm(p0 - p1); d2 = (p2 - p1) / np.linalg.norm(p2 - p1)
        ang = math.acos(np.clip(np.dot(d0, d2), -1, 1)); t = min(r / math.tan(ang / 2), 0.45 * min(np.linalg.norm(p0 - p1), np.linalg.norm(p2 - p1)))
        a, b = p1 + d0 * t, p1 + d2 * t
        bis = (d0 + d2) / np.linalg.norm(d0 + d2); rr = t * math.tan(ang / 2); cc = p1 + bis * rr / math.sin(ang / 2)
        a0 = math.atan2(*(a - cc)[::-1]); a1 = math.atan2(*(b - cc)[::-1]); da = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
        for k in range(n + 1): aa = a0 + da * k / n; out.append(cc + rr * np.array([math.cos(aa), math.sin(aa)]))
    return np.array(out)

def resample(poly, n):
    P = np.vstack([poly, poly[:1]]); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    t = np.linspace(0, L[-1], n, endpoint=False); return np.stack([np.interp(t, L, P[:, k]) for k in range(2)], 1)

def side_window(pts_yz, side, r=0.07):
    """window outline given in side view (y, z) -> chart (y, th) on that side"""
    P = resample(rounded_poly(pts_yz, r), 160)
    return np.array([(y, th_at(y, z, side)) for y, z in P])

def top_window(pts_yx, r=0.06):
    """outline given in plan view (y, x) on the upper surface -> chart (y, th)"""
    P = resample(rounded_poly(pts_yx, r), 160); out = []
    for y, x in P:
        a, b = -math.pi / 2, math.pi / 2
        for _ in range(40):
            m = (a + b) / 2
            if fpt(y, m)[0] < x: a = m
            else: b = m
        out.append((y, (a + b) / 2))
    return np.array(out)

def windscreen_outline():
    """the windscreen: from the cowl joint up to the wing, wrapping round to the A pillars at z 1.50"""
    pts = []
    ys = np.linspace(2.53, 2.06, 14)
    for y in ys: pts.append((y, th_at(y, 1.515, 1)))
    for y in ys[::-1]: pts.append((y, th_at(y, 1.515, -1)))
    return resample(np.array(pts), 200)

def windows():
    W = {}
    for s, nm in ((1, "r"), (-1, "l")):
        W[f"door_win_{nm}"] = side_window([(1.97, 1.44), (1.06, 1.44), (1.04, 1.955), (1.92, 1.955)], s, 0.08)
        W[f"rear_win_{nm}"] = side_window([(0.95, 1.44), (0.28, 1.47), (0.44, 1.93), (0.93, 1.955)], s, 0.08)
    W["rear_top"] = top_window([(0.31, -0.36), (0.31, 0.36), (-0.36, 0.26), (-0.36, -0.26)], 0.07)
    W["windscreen"] = windscreen_outline()
    return W

def inlets():
    """two cooling inlets in the cowl nose either side of the spinner (chart space on the front face)"""
    out = {}
    for s, nm in ((1, "r"), (-1, "l")):
        c = s * (math.pi / 2 - 0.12)
        poly = [(3.592, c - 0.42), (3.592, c + 0.42), (3.515, c + 0.46), (3.515, c - 0.46)]
        out[f"inlet_{nm}"] = resample(rounded_poly(np.array(poly), 0.02, 3), 64)
    return out

def in_poly(pts, poly):
    """ray casting point in polygon, vectorized over pts (N, 2)"""
    x, y = pts[:, 0], pts[:, 1]; ins = np.zeros(len(pts), bool); px, py = poly[:, 0], poly[:, 1]; n = len(poly)
    for i in range(n):
        j = i - 1; xi, yi, xj, yj = px[i], py[i], px[j], py[j]
        c = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi)
        ins ^= c
    return ins

def fuselage(D, mats, high=False):
    """skin with real openings; returns MB of the skin, MB of glass, MB of the cabin liner with window returns, recesses"""
    nt, ny = D["fus_nt"], D["fus_ny"]
    # stations: denser at the nose, the windscreen and the cabin
    u = np.linspace(0, 1, ny)
    w = 1 + 1.6 * np.exp(-((u - 0.96) / 0.05) ** 2) + 0.8 * np.exp(-((u - 0.78) / 0.07) ** 2) + 0.6 * np.exp(-((u - 0.62) / 0.12) ** 2)
    cw = np.concatenate([[0], np.cumsum((w[1:] + w[:-1]) / 2)]); cw /= cw[-1]
    ys = Y_TAIL + (Y_NOSE - Y_TAIL) * cw
    ths = -math.pi + 2 * math.pi * np.arange(nt) / nt
    Ych, Tch = np.meshgrid(ys, ths, indexing="ij")
    chart = np.stack([Ych, Tch], -1).reshape(-1, 2).copy()
    holes = windows()
    # faces (quads) of the grid, wrap in theta
    F = []
    for i in range(ny - 1):
        for j in range(nt):
            F.append((i * nt + j, (i + 1) * nt + j, (i + 1) * nt + (j + 1) % nt, i * nt + (j + 1) % nt))
    F = np.array(F)
    cen = chart[F].mean(1); cen[:, 1] = np.where(np.abs(chart[F][:, :, 1].max(1) - chart[F][:, :, 1].min(1)) > math.pi, math.pi, cen[:, 1])
    owner = np.full(len(F), -1); names = list(holes)
    for k, nm in enumerate(names):
        ins = in_poly(cen, holes[nm]); owner[ins & (owner < 0)] = k
    # snap boundary vertices of each hole to its outline (by angle about the hole centre, in metric chart space)
    def metric(c): hw, zb, zt, e = fsec(c[..., 0]); return np.stack([c[..., 0], c[..., 1] * (hw + (zt - zb) / 2) / 2], -1)
    newc = chart.copy()
    for k, nm in enumerate(names):
        hf = F[owner == k]; kf = F[owner != k]
        bverts = np.intersect1d(np.unique(hf), np.unique(kf))
        poly = holes[nm]; pm = metric(poly); ctr = pm.mean(0)
        ang_p = np.arctan2(pm[:, 1] - ctr[1], pm[:, 0] - ctr[0]); order = np.argsort(ang_p)
        vm = metric(chart[bverts]); ang_v = np.arctan2(vm[:, 1] - ctr[1], vm[:, 0] - ctr[0])
        # interpolate the outline at each vertex angle
        ap = ang_p[order]; P_ = poly[order]
        ap2 = np.concatenate([ap - 2 * math.pi, ap, ap + 2 * math.pi]); P2 = np.concatenate([P_, P_, P_])
        for idx, a in zip(bverts, ang_v):
            newc[idx] = [np.interp(a, ap2, P2[:, 0]), np.interp(a, ap2, P2[:, 1])]
    V = fpt(newc[:, 0], newc[:, 1]); N = fnormal(newc[:, 0], newc[:, 1])
    skin = MB()
    for p in V: skin.v(p)
    for f, o in zip(F, owner):
        if o < 0: skin.f(f[::-1], 0)
    # tail cap: a short cone to the stinger
    tip = skin.v((0, Y_TAIL - 0.05, 1.575))
    for j in range(nt): skin.f((tip, (j + 1) % nt, j), 0)
    glass = MB(); recess = MB(); liner = MB()
    glass_names = [n for n in names if not n.startswith("inlet")]
    # glass: the faces of each window, 6 mm inside the skin
    gmap = {}
    for k, nm in enumerate(names):
        hf = F[owner == k]
        if nm.startswith("inlet"):
            # a dark recess 6 cm deep with walls back to the skin opening
            vm = {}
            for f in hf:
                for i in f:
                    if i not in vm: vm[i] = recess.v(V[i] - N[i] * 0.06)
                recess.f([vm[i] for i in f[::-1]], 0)
            bound(hf, F[owner != k], V, lambda i: skin_idx(i), vm, recess, inward=True)
            continue
        vm = {}
        for f in hf:
            for i in f:
                if i not in vm: vm[i] = glass.v(V[i] - N[i] * 0.006)
            glass.f([vm[i] for i in f[::-1]], 0)
    # cabin liner: skin faces of the cabin 25 mm inside, facing in; window returns join skin and liner
    if D["interior"]:
        lv = {}
        cab = (cen[:, 0] > -0.55) & (cen[:, 0] < 2.54)
        for f, o, c in zip(F, owner, cab):
            if o >= 0 or not c: continue
            for i in f:
                if i not in lv: lv[i] = liner.v(V[i] - N[i] * 0.025)
            liner.f([lv[i] for i in f], 1)
        for k, nm in enumerate(names):
            if nm.startswith("inlet"): continue
            hf = F[owner == k]; kf = F[(owner != k)]
            ring_bridge(hf, kf, V, N, liner, lv, 0.025)
        # firewall and rear bulkhead walls closing the liner
        for yy, flip in ((2.54, False), (-0.55, True)):
            i = int(np.argmin(np.abs(ys - yy))); ring = [i * nt + j for j in range(nt)]
            c = liner.v((0, ys[i], float(fpt(ys[i], 0.0)[2] + fpt(ys[i], math.pi)[2]) / 2))
            for j in range(nt):
                a, b = ring[j], ring[(j + 1) % nt]
                if a in lv and b in lv: liner.f((c, lv[b], lv[a]) if not flip else (c, lv[a], lv[b]), 1)
    return skin, glass, liner, recess, dict(chart=newc, F=F, owner=owner, names=names, ys=ys, ths=ths, V=V, N=N)

def skin_idx(i): return i

def bound(hf, kf, V, sidx, vm, mb, inward=True):
    """walls from the skin opening to the recess copy: boundary edges of the hole faces shared with kept faces"""
    edges = {}
    for f in hf:
        for a, b in zip(f, np.roll(f, -1)): edges[(a, b)] = edges.get((a, b), 0) + 1
    kset = set()
    for f in kf:
        for a, b in zip(f, np.roll(f, -1)): kset.add((b, a))
    for (a, b) in edges:
        if (a, b) in kset:
            ia = mb.v(V[a]); ib = mb.v(V[b]); mb.f((ia, ib, vm[b], vm[a]), 0)

def ring_bridge(hf, kf, V, N, mb, lv, depth):
    """window returns: from each opening edge of the skin to the same edge of the liner (painted frame)"""
    kset = set()
    for f in kf:
        for a, b in zip(f, np.roll(f, -1)): kset.add((a, b))
    for f in hf:
        for a, b in zip(f, np.roll(f, -1)):
            if (b, a) in kset and a in lv and b in lv:
                ia = mb.v(V[a]); ib = mb.v(V[b]); mb.f((ib, ia, lv[a], lv[b]), 2)

# ------------------------------------------------------------------------------------------------ wings and tail
def naca4(m, p, t, n):
    """upper and lower surfaces at the same cosine spaced x (0 leading edge .. 1 trailing edge), closed trailing edge"""
    x = (1 - np.cos(np.linspace(0, math.pi, n))) / 2
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.126 * x - 0.3516 * x ** 2 + 0.2843 * x ** 3 - 0.1036 * x ** 4)
    if m == 0: yc = np.zeros_like(x); dy = np.zeros_like(x)
    else:
        yc = np.where(x < p, m / p ** 2 * (2 * p * x - x * x), m / (1 - p) ** 2 * (1 - 2 * p + 2 * p * x - x * x))
        dy = np.where(x < p, 2 * m / p ** 2 * (p - x), 2 * m / (1 - p) ** 2 * (p - x))
    th = np.arctan(dy)
    up = np.stack([x - yt * np.sin(th), yc + yt * np.cos(th)], 1); lo = np.stack([x + yt * np.sin(th), yc - yt * np.cos(th)], 1)
    return up, lo

def foil_ring(up, lo, u0, u1, nfront=3):
    """closed section of the chord part u0..u1 (chord fractions): upper TE->LE then lower LE->TE; open ends closed
    with a rounded nose (control surface) or a flat spar face"""
    def cut(s):
        xs = s[:, 0]; keep = (xs >= u0 - 1e-9) & (xs <= u1 + 1e-9); pts = s[keep]
        if u0 > 0: pts = np.vstack([[u0, np.interp(u0, xs, s[:, 1])], pts]) if pts[0, 0] > u0 + 1e-6 else pts
        if u1 < 1: pts = np.vstack([pts, [u1, np.interp(u1, xs, s[:, 1])]]) if pts[-1, 0] < u1 - 1e-6 else pts
        return pts
    U, L = cut(up), cut(lo)
    ring = list(U[::-1])   # TE (or u1) to front
    if u0 > 0:
        # a rounded nose for a control surface: half circle between the upper and lower front points
        a, b = U[0], L[0]; cc = (a + b) / 2; rr = abs(a[1] - b[1]) / 2
        for k in range(1, nfront + 1):
            ang = math.pi / 2 + math.pi * k / (nfront + 1); ring.append(cc + np.array([math.cos(ang) * rr * 0.9, math.sin(ang) * rr]))
    ring += list(L[0 if u0 > 0 else 1:])
    if u1 < 1:
        # spar face: back up to the upper u1 point, slightly concave
        a, b = L[-1], U[-1]
        for k in range(1, 3): t = k / 3; ring.append(a + (b - a) * t + np.array([-0.004, 0]))
    return np.array(ring)

def wing_geo(x):
    """chord, leading edge y, leading edge z, incidence (rad) at |x| (span station)"""
    ax = np.abs(x)
    c = np.where(ax <= 2.55, 1.63, 1.63 + (1.12 - 1.63) * (ax - 2.55) / (5.40 - 2.55))
    le_y = 2.00 + 0 * ax
    le_z = 2.03 + np.maximum(ax - 0.62, 0) * math.tan(math.radians(1.73))
    inc = np.radians(np.where(ax <= 2.55, 1.5, 1.5 - 3.0 * (ax - 2.55) / (5.40 - 2.55)))
    return c, le_y, le_z, inc

def wing_pt(x, u, yf):
    """3D point on the wing: span x, chord fraction u, airfoil height yf (in chords)"""
    c, ly, lz, inc = wing_geo(x)
    return np.stack(np.broadcast_arrays(x, ly - c * (u * np.cos(inc) - yf * np.sin(inc)) * 1.0, lz + c * (yf * np.cos(inc) - u * np.sin(inc))), -1)

def section_loft(xs, ring_fn, pt_fn, m, mb, caps=(True, True), flip=False):
    rings = [ring_fn(x) for x in xs]; n = len(rings[0])
    P = np.array([[pt_fn(x, p[0], p[1]) for p in r] for x, r in zip(xs, rings)])
    base = mb.grid(P, m, wrap_v=True, flip=flip)
    for ci, i in ((0, 0), (1, len(xs) - 1)):
        if not caps[ci]: continue
        c = mb.v(P[i].mean(0))
        for j in range(n):
            a, b = base + i * n + j, base + i * n + (j + 1) % n
            mb.f(((c, a, b) if ci == 0 else (c, b, a)) if not flip else ((c, b, a) if ci == 0 else (c, a, b)), m)
    return P

def wings(D, high=False):
    """one wing from tip to tip: centre section over the cabin, panels with dihedral and washout, flaps and ailerons
    as separate surfaces with a gap, rounded tips. Returns MB (paint) and the tip nav positions."""
    mb = MB(); nc = D["wing_nc"]; ns = D["wing_ns"]
    up, lo = naca4(0.02, 0.4, 0.12, nc)
    full = lambda x: foil_ring(up, lo, 0, 1); front = lambda x: foil_ring(up, lo, 0, 0.70); cs = lambda x: foil_ring(up, lo, 0.715, 1, 0)
    for s in (1, -1):
        def pt(x, u, yf, s=s): return wing_pt(s * x, u, yf)
        fl = s < 0
        n_in = max(2, ns // 6); n_mid = ns; n_out = max(2, ns // 5)
        section_loft(np.linspace(0.0, 0.62, n_in), full, pt, 0, mb, caps=(False, False), flip=fl)
        section_loft(np.linspace(0.62, 4.85, n_mid), front, pt, 0, mb, caps=(True, True), flip=fl)
        section_loft(np.linspace(0.64, 2.56, max(2, ns // 2)), cs, pt, 0, mb, caps=(True, True), flip=fl)
        section_loft(np.linspace(2.62, 4.83, max(2, ns // 2)), cs, pt, 0, mb, caps=(True, True), flip=fl)
        section_loft(np.linspace(4.85, 5.40, n_out), full, pt, 0, mb, caps=(True, False), flip=fl)
        # tip: sections shrink in thickness and chord over 0.10 m, a slight droop
        nt_ = 5 if D["name"] != "lite" else 2; xs = 5.40 + 0.10 * np.sin(np.linspace(0, 1, nt_ + 1) * math.pi / 2)
        rings = []
        for k, x in enumerate(xs):
            t = k / nt_; f = math.sqrt(max(0.0, 1 - t ** 2.2)) * 0.97 + 0.03
            ring = foil_ring(up, lo, 0, 1); ring = ring.copy(); ring[:, 1] = ring[:, 1] * f
            ring[:, 0] = 0.06 * t ** 2 + ring[:, 0] * (1 - 0.12 * t ** 2)
            rings.append((x, ring, -0.02 * t ** 2))
        P = np.array([[wing_pt(s * x, p[0], p[1]) + np.array([0, 0, dz * 1.12]) for p in r] for x, r, dz in rings])
        base = mb.grid(P, 0, wrap_v=True, flip=fl)
        c = mb.v(P[-1].mean(0)); n = P.shape[1]; i = len(xs) - 1
        for j in range(n):
            a, b = base + i * n + j, base + i * n + (j + 1) % n
            mb.f((c, b, a) if not fl else (c, a, b), 0)
    tip = wing_pt(5.50, 0.03, 0.02)
    return mb, tip

def tail(D):
    mb_h = MB(); mb_f = MB(); nc = D["tail_nc"]; ns = D["tail_ns"]
    up, lo = naca4(0, 0, 0.09, nc)
    def hgeo(x):
        ax = abs(x); c = 1.23 + (0.86 - 1.23) * ax / 1.725; ly = -3.12 - 0.28 * ax / 1.725; return c, ly, 1.50
    def hpt(x, u, yf):
        c, ly, lz = hgeo(x); return np.array([x, ly - c * u, lz + c * yf])
    for s in (1, -1):
        fl = s < 0
        pt = lambda x, u, yf, s=s: hpt(s * x, u, yf)
        section_loft(np.linspace(0.0, 1.60, ns), lambda x: foil_ring(up, lo, 0, 0.60), pt, 0, mb_h, caps=(False, True), flip=fl)
        section_loft(np.linspace(0.05, 1.60, ns), lambda x: foil_ring(up, lo, 0.62, 1, 0), pt, 0, mb_h, caps=(True, True), flip=fl)
        # rounded tip
        nt_ = 4 if D["name"] != "lite" else 2; xs = 1.60 + 0.125 * np.sin(np.linspace(0, 1, nt_ + 1) * math.pi / 2)
        P = []
        for k, x in enumerate(xs):
            t = k / nt_; f = math.sqrt(max(0.0, 1 - t ** 2)) * 0.95 + 0.05; ring = foil_ring(up, lo, 0, 1).copy()
            ring[:, 1] *= f; ring[:, 0] = 0.15 * t ** 1.5 + ring[:, 0] * (1 - 0.3 * t ** 1.5)
            P.append([hpt(s * x, p[0], p[1]) for p in ring])
        P = np.array(P); base = mb_h.grid(P, 0, wrap_v=True, flip=fl); c = mb_h.v(P[-1].mean(0)); n = P.shape[1]; i = len(xs) - 1
        for j in range(n):
            a, b = base + i * n + j, base + i * n + (j + 1) % n; mb_h.f((c, b, a) if not fl else (c, a, b), 0)
    # fin and rudder: span along z
    def fgeo(z):
        t = (z - 1.58) / (2.72 - 1.58); ly = -3.00 - 0.70 * t; te = -4.30 + 0.02 * t; return ly - te, ly
    def fpt_(z, u, yf):
        c, ly = fgeo(z); return np.array([c * yf, ly - c * u, z])
    zs = np.linspace(1.58, 2.66, ns)
    section_loft(zs, lambda z: foil_ring(up, lo, 0, 0.58), fpt_, 0, mb_f, caps=(False, True))
    section_loft(zs, lambda z: foil_ring(up, lo, 0.60, 1, 0), fpt_, 1, mb_f, caps=(True, False))
    # rounded fin cap
    nt_ = 3 if D["name"] != "lite" else 1; zc = 2.66 + 0.06 * np.sin(np.linspace(0, 1, nt_ + 1) * math.pi / 2)
    P = []
    for k, z in enumerate(zc):
        t = k / nt_; f = math.sqrt(max(0.0, 1 - t ** 2)) * 0.9 + 0.1; ring = foil_ring(up, lo, 0, 1).copy(); ring[:, 1] *= f
        ring[:, 0] = 0.08 * t + ring[:, 0] * (1 - 0.12 * t)
        P.append([fpt_(z, p[0], p[1]) for p in ring])
    P = np.array(P); base = mb_f.grid(P, 0, wrap_v=True); c = mb_f.v(P[-1].mean(0)); n = P.shape[1]; i = len(zc) - 1
    for j in range(n):
        a, b = base + i * n + j, base + i * n + (j + 1) % n; mb_f.f((c, b, a), 0)
    # dorsal fin: a thin fillet from the tail cone top to the fin leading edge
    nd = 8
    for k in range(1):
        y0, y1 = -1.85, -3.42; zle = 1.58 + (2.72 - 1.58) * ((-3.00 - y1) / 0.70); ys_ = np.linspace(y0, y1, nd); pts = []
        z1 = float(fpt(y1, 0.0)[2])
        for y in ys_:
            ztop = float(fpt(y, 0.0)[2]); t = (y - y0) / (y1 - y0); zt = ztop + (zle - z1) * t ** 2.2   # a concave fillet into the fin leading edge
            w = 0.045 * (0.6 + 0.4 * t)
            pts.append([(w, y, ztop - 0.03), (w * 0.9, y, ztop + (zt - ztop) * 0.5), (w * 0.55, y, zt - 0.012), (0.0, y, zt), (-w * 0.55, y, zt - 0.012), (-w * 0.9, y, ztop + (zt - ztop) * 0.5), (-w, y, ztop - 0.03)])
        P = np.array(pts); base = mb_f.grid(P, 0, wrap_v=True)   # closed section, so its normals are unambiguous
        npf = P.shape[1]
        for i in (0, nd - 1):
            c = mb_f.v(P[i].mean(0))
            for j in range(npf):
                a, b = base + i * npf + j, base + i * npf + (j + 1) % npf; mb_f.f((c, b, a) if i == 0 else (c, a, b), 0)
    return mb_h, mb_f

# ------------------------------------------------------------------------------------------------ gear, prop, struts, interior, small parts
def wheel(mb, c, r, w, n, m_tire, m_hub, inboard):
    """tire (rounded profile), hub, brake disc on the inboard side; axis along x"""
    prof = []
    k = max(6, n // 3)
    for i in range(k + 1):
        a = -math.pi / 2 + math.pi * i / k   # round the tread shoulder
        prof.append((r * 0.80 + r * 0.20 * math.cos(a), w / 2 * math.sin(a) * 0.98))
    prof = [(r * 0.56, -w * 0.40)] + prof + [(r * 0.56, w * 0.40)]
    lathe([(rr, a) for rr, a in prof], n, "x", c, m_tire, mb, close_ends=False)
    lathe([(r * 0.56, -w * 0.40), (r * 0.52, -w * 0.43), (r * 0.18, -w * 0.45), (r * 0.12, -w * 0.30), (0.0001, -w * 0.30)], n // 2 + 4, "x", c, m_hub, mb, close_ends=False)
    lathe([(0.0001, w * 0.30), (r * 0.12, w * 0.30), (r * 0.18, w * 0.45), (r * 0.52, w * 0.43), (r * 0.56, w * 0.40)], n // 2 + 4, "x", c, m_hub, mb, close_ends=False)
    # brake disc and caliper
    cx = c[0] + inboard * w * 0.55
    lathe([(r * 0.15, -0.004), (r * 0.48, -0.004), (r * 0.48, 0.004), (r * 0.15, 0.004)], n // 2 + 4, "x", (cx, c[1], c[2]), m_hub, mb, close_ends=False)
    rbox(mb, (cx, c[1] - r * 0.34, c[2] + r * 0.10), (0.03, 0.07, 0.05), 0.008, m_hub, 1)

def fairing(mb, c, L, H, W, n_around, n_len, m, slot_w):
    """wheel pant: a teardrop shell around the wheel along y, open at the bottom for the tire"""
    ys = np.linspace(-0.55, 0.45, n_len) * L
    G = np.zeros((n_len, n_around, 3)); skipmask = np.zeros((n_len, n_around), bool)
    for i, yy in enumerate(ys):
        t = (yy - ys[0]) / (ys[-1] - ys[0]); prof = math.sin(math.pi * min(1.0, t ** 1.55)) ** 0.55 + 0.03   # pointed tail, blunt nose
        for j in range(n_around):
            th = 2 * math.pi * j / n_around; s_, c_ = math.sin(th), math.cos(th)
            x = W / 2 * prof * np.sign(s_) * abs(s_) ** (2 / 2.4); z = H / 2 * prof * np.sign(c_) * abs(c_) ** (2 / 2.4)
            G[i, j] = (c[0] + x, c[1] + yy, c[2] + z + H * 0.08 * (1 - t))
    def skip(i, j):
        yy = (ys[i] + ys[i + 1]) / 2; th = 2 * math.pi * (j + 0.5) / n_around
        return abs(yy) < slot_w and abs(math.cos(th)) > 0.5 and math.cos(th) < 0 and abs(math.sin(th)) < 0.62
    mb.grid(G, m, wrap_v=True, flip=True, skip=skip)
    return G

def gear(D, mats_idx):
    mb = MB(); n = D["lathe"]; P, T, H, Ch = mats_idx["paint"], mats_idx["tire"], mats_idx["hub"], mats_idx["chrome"]
    for s in (1, -1):
        # spring steel leg: a flat tapered bar bowing out and down from the belly to the axle
        a = np.array([s * 0.40, 0.42, 0.84]); b = np.array([s * 1.14, 0.42, 0.21]); mid = (a + b) / 2 + np.array([s * 0.06, 0, 0.10])
        path = [a * (1 - t) ** 2 + 2 * mid * t * (1 - t) + b * t * t for t in np.linspace(0, 1, 12 if D["name"] != "lite" else 5)]
        rad = [(0.026 - 0.007 * t, 0.021 - 0.005 * t) for t in np.linspace(0, 1, len(path))]
        sweep_tube(path, rad, 8 if D["name"] != "lite" else 4, P, mb, caps=True)
        c = (s * 1.25, 0.42, 0.19)
        wheel(mb, c, 0.19, 0.14, n, T, H, -s)
        fairing(mb, (s * 1.25, 0.36, 0.22), 0.98, 0.40, 0.25, n, max(8, n // 2), P, 0.30)
        # step on the leg
        if D["name"] != "lite": rbox(mb, (s * 0.72, 0.42, 0.60), (0.12, 0.09, 0.012), 0.004, H, 1)
    # nose gear: oleo strut, torque links, fork, wheel and pant
    nn = 12 if D["name"] != "lite" else 6
    lathe([(0.048, 0.92), (0.048, 0.55), (0.040, 0.53), (0.034, 0.53)], nn, "z", (0, 2.95, 0), P, mb)
    lathe([(0.032, 0.53), (0.032, 0.36)], nn, "z", (0, 2.95, 0), Ch, mb)
    if D["name"] != "lite":
        for z0, z1 in ((0.56, 0.47), (0.47, 0.38)):
            sweep_tube([(0, 2.99, z0), (0, 3.03, (z0 + z1) / 2), (0, 2.99, z1)], [(0.006, 0.016)] * 3, 4, H, mb)
    for sx in (1, -1):
        sweep_tube([(sx * 0.075, 2.95, 0.37), (sx * 0.075, 2.95, 0.16)], [(0.010, 0.022)] * 2, 4, P, mb)
    rbox(mb, (0, 2.95, 0.38), (0.17, 0.06, 0.03), 0.01, P, 1)
    wheel(mb, (0, 2.95, 0.165), 0.165, 0.12, n, T, H, 1)
    fairing(mb, (0, 2.90, 0.20), 0.78, 0.34, 0.19, n, max(8, n // 2), P, 0.25)
    return mb

def propeller(D):
    """two blades (radius 0.95 m, twisted, tapered, rounded tips) and the spinner, in the prop's own frame (hub at 0)"""
    mb = MB(); nc = 12 if D["name"] != "lite" else 5; ns = 14 if D["name"] != "lite" else 6
    up, lo = naca4(0.04, 0.4, 0.10, nc)
    ring = foil_ring(up, lo, 0, 1)
    for blade in (1, -1):
        rs = np.linspace(0.12, 0.95, ns); P = []
        for r in rs:
            t = (r - 0.12) / 0.83; ch = 0.15 * (1 - 0.45 * t ** 1.5) * (0.65 + 0.35 * math.sqrt(min(1, (r - 0.10) / 0.12)))
            tipr = math.sqrt(max(0.0, 1 - ((r - 0.88) / 0.07) ** 2)) if r > 0.88 else 1.0; ch *= max(0.25, tipr)
            beta = math.atan(1.45 / (2 * math.pi * max(r, 0.15)))
            thick = 1.0 if r > 0.25 else 1.0 + 1.5 * (0.25 - r) / 0.13
            row = []
            for u, yf in ring:
                cu = (u - 0.35) * ch; cy = yf * ch * thick
                # chord from leading edge (moving +z for the blade on +x) to trailing edge, pitched forward (+y)
                dz = -cu * math.cos(beta) - cy * math.sin(beta); dy = -cu * math.sin(beta) + cy * math.cos(beta)
                row.append((blade * r, dy, dz * blade))
            P.append(row)
        P = np.array(P); base = mb.grid(P, 0, wrap_v=True, flip=(blade < 0))
        c = mb.v(P[-1].mean(0)); n = P.shape[1]; i = len(rs) - 1
        for j in range(n):
            a, b = base + i * n + j, base + i * n + (j + 1) % n; mb.f((c, b, a) if blade > 0 else (c, a, b), 0)
    # spinner (ogive) and backplate
    k = 10 if D["name"] != "lite" else 5; prof = []
    for i in range(k + 1):
        t = i / k; prof.append((0.165 * math.sqrt(max(0.0, 1 - t ** 2)) + 0.0005, -0.08 + 0.28 * t))
    lathe([(0.165, -0.10)] + prof, D["lathe"], "y", (0, 0, 0), 1, mb, close_ends=False)
    return mb

def strut(D, s):
    """lift strut: a streamlined tube from the lower fuselage to the wing, with end cuffs"""
    a = np.array([s * 0.55, 1.28, 0.95]); b = np.array([s * 2.65, 1.56, 0]); b[2] = float(wing_pt(s * 2.65, 0.27, -0.03)[2]) - 0.01
    n = 10 if D["name"] != "lite" else 4; path = [a + (b - a) * t for t in np.linspace(0, 1, n)]
    def prof(k, nn):
        t = 2 * math.pi * k / nn; return (math.cos(t), math.sin(t) * (0.42 if math.sin(t) > 0 else 0.32))
    mb = MB(); d = (b - a) / np.linalg.norm(b - a)
    # section: long axis along the flight direction (y)
    P = np.asarray(path); G = np.zeros((n, 12 if D["name"] != "lite" else 6, 3)); m = G.shape[1]
    side = np.cross(d, [0, 1, 0]); side /= np.linalg.norm(side); fwd = np.cross(side, d)
    for i, p in enumerate(P):
        t = i / (n - 1); sc = 1 - 0.25 * (2 * t - 1) ** 6
        for k in range(m):
            th = 2 * math.pi * k / m; c_, s_ = math.cos(th), math.sin(th)
            G[i, k] = p + fwd * 0.055 * sc * c_ + side * 0.020 * sc * s_ * (1.0 if c_ > 0 else 0.8)
    mb.grid(G, 0, wrap_v=True)
    return mb

def interior(D, mi):
    """two front seats, a rear bench, the instrument panel with gauges and radios, two yokes"""
    mb = MB(); F, Dk, Gu, P = mi["fabric"], mi["dark"], mi["gauge"], mi["paint"]
    lite = D["name"] == "lite"; n = 1 if lite else 3
    for sx in (-0.22, 0.22):
        rbox(mb, (sx, 1.18, 0.98), (0.38, 0.48, 0.12), 0.05, F, n)                    # cushion
        back = MB(); rbox(back, (0, 0, 0.30), (0.38, 0.10, 0.62), 0.045, F, n)
        R = Matrix.Rotation(math.radians(-14), 4, "X")
        for i, v in enumerate(back.V): back.V[i] = tuple(Matrix.Translation((sx, 0.90, 0.98)) @ R @ Vector(v))
        mb.add(back)
        if not lite:
            hr = MB(); rbox(hr, (0, -0.04, 0.70), (0.24, 0.08, 0.16), 0.035, F, 2)
            for i, v in enumerate(hr.V): hr.V[i] = tuple(Matrix.Translation((sx, 0.90, 0.98)) @ R @ Vector(v))
            mb.add(hr)
            rbox(mb, (sx, 1.18, 0.895), (0.30, 0.40, 0.05), 0.01, Dk, 1)                # seat frame
    rbox(mb, (0, 0.30, 0.97), (0.80, 0.46, 0.12), 0.05, F, n)
    back = MB(); rbox(back, (0, 0, 0.28), (0.82, 0.10, 0.58), 0.045, F, n); R = Matrix.Rotation(math.radians(-12), 4, "X")
    for i, v in enumerate(back.V): back.V[i] = tuple(Matrix.Translation((0, 0.03, 0.97)) @ R @ Vector(v))
    mb.add(back)
    # instrument panel: a curved face across the cabin with a glareshield
    rbox(mb, (0, 2.24, 1.33), (0.96, 0.10, 0.36), 0.03, Dk, n)
    rbox(mb, (0, 2.20, 1.52), (0.98, 0.22, 0.04), 0.02, Dk, n)
    if not lite:
        for gx in (-0.40, -0.30, -0.20):
            for gz in (1.40, 1.28):
                lathe([(0.042, 0.0), (0.042, -0.012), (0.036, -0.012), (0.036, -0.004), (0.0001, -0.004)], 16, "y", (gx, 2.186, gz), Gu, mb, close_ends=False)
        rbox(mb, (0.02, 2.19, 1.33), (0.18, 0.02, 0.30), 0.005, Gu, 1)                 # radio stack
        rbox(mb, (0.30, 2.19, 1.30), (0.26, 0.015, 0.12), 0.01, Dk, 1)                # glove box
    # yokes: a shaft from the panel and a ram horn grip
    for sx in (-0.27, 0.27):
        sweep_tube([(sx, 2.19, 1.27), (sx, 1.86, 1.27)], [0.012, 0.012], 8 if not lite else 4, Dk, mb)
        horn = [(sx - 0.13, 1.86, 1.36), (sx - 0.12, 1.86, 1.27), (sx - 0.05, 1.86, 1.24), (sx + 0.05, 1.86, 1.24), (sx + 0.12, 1.86, 1.27), (sx + 0.13, 1.86, 1.36)]
        sweep_tube(horn, [0.014] * len(horn), 8 if not lite else 4, Dk, mb)
    return mb

def details(D, mi):
    """exhaust, antennas, beacon, lenses, pitot, tie downs, fuel caps, door handles"""
    mb = MB(); lite = D["name"] == "lite"; nn = 10 if not lite else 5
    # exhaust stack out of the lower right cowl, angled down and aft, open end
    lathe([(0.030, 0.0), (0.030, 0.22), (0.026, 0.22), (0.026, 0.10)], nn, "z", (0, 0, 0), mi["metal"], mb, close_ends=False)
    k = len(mb.V); R = Matrix.Translation((0.27, 2.66, 0.84)) @ Matrix.Rotation(math.radians(155), 4, "X")
    for i in range(k): mb.V[i] = tuple(R @ Vector(mb.V[i]))
    # cooling inlets either side of the spinner: a rounded lip and a dark duct, laid on the cowl nose surface
    def cowl_y(x, z):
        ys = np.linspace(3.62, 3.25, 80); best = 3.62
        for y in ys:
            hw, zb, zt, e = fsec(y); cz = (zb + zt) / 2; th = math.atan2(x, z - cz); p = fpt(y, th)
            if math.hypot(p[0], p[2] - cz) >= math.hypot(x, z - cz): best = y; break
        return best
    for sx in (1, -1):
        cx, cz = sx * 0.255, 1.215; a_, b_ = 0.095, 0.055; nseg = 20 if not lite else 8
        G = np.zeros((4, nseg, 3))
        for k in range(nseg):
            ca, sa = math.cos(2 * math.pi * k / nseg), math.sin(2 * math.pi * k / nseg)
            for i, (sc_, dy) in enumerate(((1.30, 0.0), (1.08, 0.014), (0.94, 0.004), (0.90, -0.06))):
                x, z = cx + a_ * sc_ * ca, cz + b_ * sc_ * sa; G[i, k] = (x, cowl_y(x, z) + dy, z)
        mb.grid(G[:3], mi["paint"], wrap_v=True); mb.grid(G[2:], mi["dark"], wrap_v=True)
        last = len(mb.V) - nseg; c = mb.v(G[3].mean(0))
        for k in range(nseg): mb.f((c, last + k, last + (k + 1) % nseg), mi["dark"])
    # antennas: com whip on the centre section, ELT on the tail cone, marker blade on the belly
    sweep_tube([(0, 1.25, wing_pt(0.0, 0.45, 0.07)[2]), (0, 1.05, wing_pt(0.0, 0.45, 0.07)[2] + 0.42)], [0.006, 0.003], 4, mi["dark"], mb)
    sweep_tube([(0, -1.60, float(fpt(-1.6, 0.0)[2])), (0, -1.75, float(fpt(-1.6, 0.0)[2]) + 0.30)], [0.004, 0.002], 4, mi["dark"], mb)
    if not lite:
        rbox(mb, (0, 0.0, float(fpt(0.0, math.pi)[2]) - 0.02), (0.012, 0.16, 0.05), 0.004, mi["dark"], 1)
    # beacon on the fin top (red lens on a base)
    lathe([(0.045, 0.0), (0.042, 0.03), (0.036, 0.03)], nn, "z", (0, -3.73, 2.718), mi["paint"], mb, close_ends=False)
    lathe([(0.034, 0.03), (0.032, 0.08), (0.02, 0.10), (0.0001, 0.105)], nn, "z", (0, -3.73, 2.718), mi["lens_red"], mb, close_ends=False)
    # pitot under the left wing
    pz = float(wing_pt(-3.2, 0.25, -0.04)[2])
    sweep_tube([(-3.2, 1.70, pz), (-3.2, 1.70, pz - 0.10), (-3.2, 1.95, pz - 0.12), (-3.2, 2.12, pz - 0.12)], [0.008, 0.008, 0.007, 0.006], 6, mi["metal"], mb)
    if not lite:
        # tie down rings under the wings at the strut and under the tail
        for (x, y, z) in ((2.65, 1.62, float(wing_pt(2.65, 0.25, -0.04)[2]) - 0.035), (-2.65, 1.62, float(wing_pt(-2.65, 0.25, -0.04)[2]) - 0.035), (0, -4.00, 1.47)):
            lathe([(0.016, -0.006), (0.024, -0.006), (0.024, 0.006), (0.016, 0.006)], 12, "x", (x, y, z), mi["metal"], mb, close_ends=False)
        # fuel caps on the wing tops
        for s in (1, -1):
            c = wing_pt(s * 1.05, 0.30, 0.0); zt = float(np.interp(0.30, *naca4(0.02, 0.4, 0.12, 60)[0].T[::1]))
            p = wing_pt(s * 1.05, 0.30, zt)
            lathe([(0.0001, 0.006), (0.032, 0.006), (0.036, 0.0), (0.036, -0.004)], 16, "z", tuple(p), mi["metal"], mb, close_ends=False)
        # door handles
        for s in (1, -1):
            y0 = 1.25; z0 = 1.30; th = th_at(y0, z0, s); p = fpt(y0, th); nrm = fnormal(y0, th)
            sweep_tube([p + nrm * 0.012 + np.array([0, 0.06, 0]), p + nrm * 0.022 + np.array([0, 0.0, 0]), p + nrm * 0.012 + np.array([0, -0.06, 0])], [0.008, 0.009, 0.008], 6, mi["metal"], mb)
    # nav light lenses (tips) and the tail light
    lens = {}
    for s, key in ((-1, "lens_red"), (1, "lens_green")):
        p = wing_pt(s * 5.47, 0.06, 0.0)
        lathe([(0.0001, -0.035), (0.020, -0.03), (0.024, 0.0), (0.020, 0.03), (0.0001, 0.035)], 10, "y", tuple(p + np.array([s * 0.012, 0.02, 0.0])), mi[key], mb, close_ends=False)
        lens[key] = p + np.array([s * 0.03, 0.02, 0.0])
    lathe([(0.0001, -0.035), (0.016, -0.02), (0.016, 0.02), (0.0001, 0.03)], 10, "y", (0, Y_TAIL - 0.055, 1.575), mi["lens_white"], mb, close_ends=False)
    return mb, lens

# ------------------------------------------------------------------------------------------------ panel lines and rivets (high model)
def ribbon_fus(mb, pts_chart, m, width=0.014, h=0.0008, side=1, rivets=True, pitch=0.032, closed=False):
    """a lap joint along a chart polyline on the fuselage: a raised strip with a bevelled edge, a rivet row on it"""
    C = np.asarray(pts_chart, float)
    # resample to 10 mm steps
    P = fpt(C[:, 0], C[:, 1]); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    n = max(2, int(L[-1] / 0.010)); t = np.linspace(0, L[-1], n)
    Cy = np.interp(t, L, C[:, 0]); Ct = np.interp(t, L, C[:, 1]); P = fpt(Cy, Ct); N = fnormal(Cy, Ct)
    T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12; B = np.cross(N, T) * side
    prof = [(-0.0015, -0.0006), (0.0008, h), (width, h), (width + 0.004, -0.0006)]
    G = np.array([[P[i] + B[i] * u + N[i] * v for (u, v) in prof] for i in range(n)])
    seam = np.ones(G.shape[:2]); seam[:, 0] = 0.55; seam[:, 1] = 0.75
    mb.grid(G, m, seam=seam, flip=(side < 0))
    if rivets: rivet_row(mb, P + B * (width * 0.5) + N * h, N, T, pitch, m)

def rivet_row(mb, P, N, T, pitch, m, r=0.0024, hgt=0.0009):
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    for s in np.arange(pitch / 2, L[-1], pitch):
        i = int(np.searchsorted(L, s)); i = min(max(i, 1), len(P) - 1); f = (s - L[i - 1]) / max(1e-9, L[i] - L[i - 1])
        p = P[i - 1] * (1 - f) + P[i] * f; nrm = N[i]; tt = T[i]; bb = np.cross(nrm, tt)
        c = mb.v(p + nrm * hgt, 1.0); ring = []
        for k in range(6):
            a = 2 * math.pi * k / 6; ring.append(mb.v(p + (math.cos(a) * tt + math.sin(a) * bb) * r - nrm * 0.0004, 0.9))
        for k in range(6): mb.f((c, ring[k], ring[(k + 1) % 6]), m)

def ribbon_surf(mb, P, N, m, width=0.014, h=0.0008, rivets=True, pitch=0.032, side=1):
    P = np.asarray(P); N = np.asarray(N); T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
    B = np.cross(N, T) * side
    prof = [(-0.0015, -0.0006), (0.0008, h), (width, h), (width + 0.004, -0.0006)]
    G = np.array([[P[i] + B[i] * u + N[i] * v for (u, v) in prof] for i in range(len(P))])
    seam = np.ones(G.shape[:2]); seam[:, 0] = 0.55; seam[:, 1] = 0.75
    mb.grid(G, m, seam=seam, flip=(side < 0))
    if rivets: rivet_row(mb, P + B * (width * 0.5) + N * h, N, T, pitch, m)

def wing_surface_line(xs, u, upper, s):
    up, lo = naca4(0.02, 0.4, 0.12, 200); sfc = up if upper else lo
    yf = np.interp(u, sfc[:, 0], sfc[:, 1]); P = np.array([wing_pt(s * x, u, yf) for x in xs])
    du = 1e-3; yf2 = np.interp(u + du, sfc[:, 0], sfc[:, 1])
    A = np.array([wing_pt(s * x, u + du, yf2) for x in xs]) - P; Bx = np.array([wing_pt(s * (x + 1e-3), u, yf) for x in xs]) - P
    N = np.cross(Bx, A); N /= np.linalg.norm(N, axis=1, keepdims=True); N *= np.where((N[:, 2] > 0) == upper, 1, -1)[:, None]; return P, N

def wing_chord_line(x, u0, u1, upper, s, n=60):
    up, lo = naca4(0.02, 0.4, 0.12, 200); sfc = up if upper else lo
    us = np.linspace(u0, u1, n); yf = np.interp(us, sfc[:, 0], sfc[:, 1]); P = np.array([wing_pt(s * x, u, y) for u, y in zip(us, yf)])
    Bx = np.array([wing_pt(s * (x + 1e-3), u, y) for u, y in zip(us, yf)]) - P; A = np.gradient(P, axis=0)
    N = np.cross(Bx, A); N /= np.linalg.norm(N, axis=1, keepdims=True); N *= np.where((N[:, 2] > 0) == upper, 1, -1)[:, None]; return P, N

def high_details(m_fus, m_wing):
    """panel lap joints and rivet rows: fuselage rings, cowl split, oil door, doors, baggage door, belly and tail
    cone seams; wing skin seams and rib rivet rows, outer panel joint"""
    mb = MB()
    th_all = np.linspace(-math.pi, math.pi, 400)
    for y in (2.575, -0.55, -1.55, -2.55, -3.45):
        ribbon_fus(mb, np.stack([np.full_like(th_all, y), th_all], 1), 0)
    for s in (1, -1):
        ys = np.linspace(3.50, 2.56, 80); ribbon_fus(mb, np.array([(y, th_at(y, 1.20, s)) for y in ys]), 0, rivets=False)
        door = rounded_poly([(2.02, 0.96), (0.99, 0.96), (0.99, 1.975), (2.02, 1.975)], 0.06)
        dp = np.array([(y, th_at(y, z, s)) for y, z in resample(door, 260)]); ribbon_fus(mb, np.vstack([dp, dp[:1]]), 0, width=0.010, rivets=False, side=-1)
        # hinge line rivets at the front of the door and the window frames
        ys = np.linspace(-0.55, -3.45, 120); ribbon_fus(mb, np.array([(y, th_at(y, float(fpt(y, 0)[2] * 0.5 + fpt(y, math.pi)[2] * 0.5), s)) for y in ys]), 0)
        if s < 0:
            bag = rounded_poly([(-0.22, 1.08), (-0.82, 1.10), (-0.82, 1.46), (-0.22, 1.48)], 0.04)
            ribbon_fus(mb, np.array([(y, th_at(y, z, s)) for y, z in resample(bag, 140)]), 0, width=0.009, rivets=False, side=-1)
    ys = np.linspace(2.55, -3.80, 300); ribbon_fus(mb, np.stack([ys, np.full_like(ys, math.pi - 1e-3)], 1), 0)
    oil = rounded_poly([(3.05, -0.14), (3.05, 0.14), (2.80, 0.14), (2.80, -0.14)], 0.03)
    pts = []
    for y, x in resample(oil, 120):
        a, b = -math.pi / 2, math.pi / 2
        for _ in range(30):
            mm = (a + b) / 2
            if fpt(y, mm)[0] < x: a = mm
            else: b = mm
        pts.append((y, (a + b) / 2))
    ribbon_fus(mb, np.array(pts), 0, width=0.008, rivets=False)
    # wings
    for s in (1, -1):
        for upper in (True, False):
            for u in (0.14, 0.46):
                xs = np.linspace(0.64, 5.38, 420); P, N = wing_surface_line(xs, u, upper, s); ribbon_surf(mb, P, N, 1, side=s if upper else -s)
            for x in (0.95, 1.55, 2.15, 2.75, 3.35, 3.95, 4.55, 5.10):
                P, N = wing_chord_line(x, 0.03, 0.69 if x < 4.85 else 0.98, upper, s)
                T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True)
                rivet_row(mb, P + N * 0.0002, N, T, 0.034, 1)
            P, N = wing_chord_line(4.85, 0.0, 1.0, upper, s, 120); ribbon_surf(mb, P, N, 1, side=1)
    return mb

# ------------------------------------------------------------------------------------------------ materials
def mat_principled(name, base=(0.8, 0.8, 0.8), rough=0.5, metal=0.0, coat=0.0):
    m = bpy.data.materials.new(name); nt = m.node_tree; b = nt.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*base, 1); b.inputs["Roughness"].default_value = rough; b.inputs["Metallic"].default_value = metal
    if coat: b.inputs["Coat Weight"].default_value = coat; b.inputs["Coat Roughness"].default_value = 0.04
    return m, nt, b

PAINT_W = (0.78, 0.78, 0.76); BLUE = (0.016, 0.045, 0.15); RED = (0.42, 0.032, 0.026)

def nmath(nt, op, a, b=None, v=None):
    n = nt.nodes.new("ShaderNodeMath"); n.operation = op
    for k, x in enumerate((a, b)):
        if x is None: continue
        if isinstance(x, (int, float)): n.inputs[k].default_value = x
        else: nt.links.new(x, n.inputs[k])
    return n.outputs[0]

def band(nt, z, lo, hi, soft=0.0015):
    """1 inside lo < z < hi with soft edges"""
    a = nmath(nt, "SUBTRACT", z, lo); b = nmath(nt, "SUBTRACT", hi, z)
    a = nmath(nt, "MULTIPLY", a, 1 / soft); b = nmath(nt, "MULTIPLY", b, 1 / soft)
    a = nmath(nt, "MINIMUM", a, b); a = nmath(nt, "ADD", a, 0.5); return nmath(nt, "MINIMUM", nmath(nt, "MAXIMUM", a, 0.0), 1.0)

def mix_rgb(nt, f, a, b):
    m = nt.nodes.new("ShaderNodeMix"); m.data_type = "RGBA"; m.blend_type = "MIX"
    nt.links.new(f, m.inputs["Factor"])
    for k, x in (("A", a), ("B", b)):
        if isinstance(x, tuple): m.inputs[k].default_value = (*x, 1)
        else: nt.links.new(x, m.inputs[k])
    return m.outputs[2]

def high_material(name, kind):
    """high model material: nodes 'BC' (base colour), 'RG' (roughness), 'MT' (metallic) for the transfer bakes"""
    m = bpy.data.materials.new(name); nt = m.node_tree; b = nt.nodes["Principled BSDF"]
    geo = nt.nodes.new("ShaderNodeNewGeometry"); sep = nt.nodes.new("ShaderNodeSeparateXYZ"); nt.links.new(geo.outputs["Position"], sep.inputs[0])
    x, y, z = sep.outputs[0], sep.outputs[1], sep.outputs[2]
    seam = nt.nodes.new("ShaderNodeAttribute"); seam.attribute_name = "seam"
    nz = nt.nodes.new("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value = 3.0; nz.inputs["Detail"].default_value = 6; nt.links.new(geo.outputs["Position"], nz.inputs["Vector"])
    rough = 0.32; metal = 0.0
    if kind in ("fus", "wing", "fin", "plain"):
        col = mix_rgb(nt, nmath(nt, "MULTIPLY", nz.outputs[0], 0.0), PAINT_W, PAINT_W)
        if kind == "fus":
            # cheat line: a blue band and a red pin stripe, level along the cabin, sweeping up the tail cone, ending at the cowl nose
            rise = nmath(nt, "MULTIPLY", nmath(nt, "MAXIMUM", nmath(nt, "SUBTRACT", 0.2, y), 0.0), 0.105)
            zz = nmath(nt, "SUBTRACT", z, rise)
            taper = nmath(nt, "MULTIPLY", nmath(nt, "SUBTRACT", 3.42, y), 0.06)   # narrows toward the nose
            taper = nmath(nt, "MINIMUM", nmath(nt, "MAXIMUM", taper, 0.0), 0.06)
            blue = band(nt, zz, nmath(nt, "SUBTRACT", 1.13, taper), nmath(nt, "ADD", 1.01, nmath(nt, "MULTIPLY", taper, 0.0)))
            blue = band(nt, zz, 1.03, nmath(nt, "ADD", 1.03, nmath(nt, "MULTIPLY", taper, 2.0)))
            red = band(nt, zz, nmath(nt, "ADD", 1.03, nmath(nt, "ADD", nmath(nt, "MULTIPLY", taper, 2.0), 0.022)), nmath(nt, "ADD", 1.03, nmath(nt, "ADD", nmath(nt, "MULTIPLY", taper, 2.0), 0.042)))
            ends = nmath(nt, "MULTIPLY", band(nt, y, -4.25, 3.40, 0.004), 1.0)
            col = mix_rgb(nt, nmath(nt, "MULTIPLY", blue, ends), col, BLUE); col = mix_rgb(nt, nmath(nt, "MULTIPLY", red, ends), col, RED)
            # soot from the exhaust along the right belly, and a faint oil mist behind the cowl
            sx = nmath(nt, "SUBTRACT", x, 0.25); sxx = nmath(nt, "MULTIPLY", sx, sx)
            spread = nmath(nt, "ADD", 0.004, nmath(nt, "MULTIPLY", nmath(nt, "MAXIMUM", nmath(nt, "SUBTRACT", 2.6, y), 0.0), 0.012))
            soot = nmath(nt, "EXPONENT", nmath(nt, "MULTIPLY", nmath(nt, "DIVIDE", sxx, spread), -1.0))
            soot = nmath(nt, "MULTIPLY", soot, band(nt, y, -0.6, 2.58, 0.4)); soot = nmath(nt, "MULTIPLY", soot, band(nt, z, 0.0, 1.0, 0.12))
            soot = nmath(nt, "MULTIPLY", soot, nmath(nt, "MULTIPLY", nmath(nt, "ADD", y, 0.6), 0.22))
            col = mix_rgb(nt, nmath(nt, "MINIMUM", soot, 0.55), col, (0.06, 0.05, 0.04))
        if kind == "fin":
            col = mix_rgb(nt, band(nt, nmath(nt, "ADD", z, nmath(nt, "MULTIPLY", y, 0.25)), 1.40, 1.55), col, BLUE)
            col = mix_rgb(nt, band(nt, nmath(nt, "ADD", z, nmath(nt, "MULTIPLY", y, 0.25)), 1.575, 1.60), col, RED)
        rough = 0.30
    elif kind == "tire": col = mix_rgb(nt, nmath(nt, "MULTIPLY", nz.outputs[0], 0.4), (0.030, 0.030, 0.030), (0.045, 0.043, 0.040)); rough = 0.86
    elif kind == "hub": col = mix_rgb(nt, nz.outputs[0], (0.55, 0.56, 0.57), (0.62, 0.62, 0.62)); rough = 0.32; metal = 1.0
    elif kind == "chrome": col = mix_rgb(nt, nz.outputs[0], (0.80, 0.80, 0.80), (0.82, 0.82, 0.82)); rough = 0.12; metal = 1.0
    elif kind == "metal": col = mix_rgb(nt, nz.outputs[0], (0.42, 0.38, 0.33), (0.30, 0.26, 0.22)); rough = 0.45; metal = 1.0
    elif kind == "fabric": col = mix_rgb(nt, nz.outputs[0], (0.085, 0.075, 0.065), (0.11, 0.10, 0.085)); rough = 0.92
    elif kind == "dark": col = mix_rgb(nt, nz.outputs[0], (0.028, 0.028, 0.030), (0.035, 0.035, 0.037)); rough = 0.55
    elif kind == "gauge": col = mix_rgb(nt, nz.outputs[0], (0.020, 0.020, 0.022), (0.03, 0.03, 0.03)); rough = 0.25
    elif kind == "liner": col = mix_rgb(nt, nz.outputs[0], (0.16, 0.15, 0.14), (0.19, 0.18, 0.165)); rough = 0.85
    elif kind == "recess": col = (0.03, 0.03, 0.03); col = mix_rgb(nt, nz.outputs[0], col, col); rough = 0.8
    elif kind == "prop":
        # front face polished, back face matte black, tips red white red
        front = nmath(nt, "GREATER_THAN", nt.nodes.new("ShaderNodeSeparateXYZ").outputs[1], 0.0)
        s2 = nt.nodes[-2] if False else None
        sepn = nt.nodes.new("ShaderNodeSeparateXYZ"); nt.links.new(geo.outputs["Normal"], sepn.inputs[0])
        front = nmath(nt, "GREATER_THAN", sepn.outputs[1], 0.05)
        rr = nmath(nt, "SQRT", nmath(nt, "ADD", nmath(nt, "MULTIPLY", x, x), nmath(nt, "MULTIPLY", nmath(nt, "SUBTRACT", z, 1.20), nmath(nt, "SUBTRACT", z, 1.20))))
        col = mix_rgb(nt, front, (0.035, 0.035, 0.035), (0.66, 0.66, 0.66))
        tipr = band(nt, rr, 0.895, 0.96, 0.002); tipw = band(nt, rr, 0.86, 0.895, 0.002); tipr2 = band(nt, rr, 0.825, 0.86, 0.002)
        col = mix_rgb(nt, nmath(nt, "MAXIMUM", tipr, tipr2), col, RED); col = mix_rgb(nt, tipw, col, PAINT_W)
        metal = None
        mt = nmath(nt, "MULTIPLY", front, nmath(nt, "SUBTRACT", 1.0, nmath(nt, "MAXIMUM", nmath(nt, "MAXIMUM", tipr, tipr2), tipw)))
        rg = nmath(nt, "ADD", 0.55, nmath(nt, "MULTIPLY", mt, -0.25))
    elif kind == "spinner": col = mix_rgb(nt, nz.outputs[0], PAINT_W, PAINT_W); rough = 0.30
    else: col = mix_rgb(nt, nz.outputs[0], (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    # seam darkening on the lap edges (attribute 1 on the plain skin)
    sm = nmath(nt, "ADD", nmath(nt, "MULTIPLY", seam.outputs["Fac"], 1.0), 0.0)
    cm = nt.nodes.new("ShaderNodeMix"); cm.data_type = "RGBA"; cm.blend_type = "MULTIPLY"; cm.inputs["Factor"].default_value = 1.0
    nt.links.new(col, cm.inputs["A"]); cc = nt.nodes.new("ShaderNodeCombineColor"); [nt.links.new(sm, cc.inputs[i]) for i in range(3)]
    nt.links.new(cc.outputs[0], cm.inputs["B"])
    bc = nt.nodes.new("ShaderNodeMix"); bc.data_type = "RGBA"; bc.name = "BC"; bc.inputs["Factor"].default_value = 0.0
    nt.links.new(cm.outputs[2], bc.inputs["A"]); nt.links.new(bc.outputs[2], b.inputs["Base Color"])
    rgn = nt.nodes.new("ShaderNodeMath"); rgn.name = "RG"; rgn.operation = "ADD"; rgn.inputs[1].default_value = 0.0
    mtn = nt.nodes.new("ShaderNodeMath"); mtn.name = "MT"; mtn.operation = "ADD"; mtn.inputs[1].default_value = 0.0
    hit = nt.nodes.new("ShaderNodeMath"); hit.name = "HIT"; hit.operation = "ADD"; hit.inputs[0].default_value = 1.0; hit.inputs[1].default_value = 0.0
    if kind == "prop": nt.links.new(rg, rgn.inputs[0]); nt.links.new(mt, mtn.inputs[0])
    else:
        rgn.inputs[0].default_value = rough; mtn.inputs[0].default_value = metal
    nt.links.new(rgn.outputs[0], b.inputs["Roughness"]); nt.links.new(mtn.outputs[0], b.inputs["Metallic"])
    return m

# ------------------------------------------------------------------------------------------------ assembly
PARTS = ["fus", "wing", "fin", "plain", "tire", "hub", "chrome", "metal", "fabric", "dark", "gauge", "liner", "recess", "prop", "spinner"]
COATED = {"fus", "wing", "fin", "plain", "spinner"}

def build(D, coll, mats):
    """build one model at detail D; mats: part name -> material. Returns dict of objects and the light positions."""
    mi = {p: i for i, p in enumerate(PARTS)}; mi.update(paint=mi["plain"], lens_red=len(PARTS), lens_green=len(PARTS) + 1, lens_white=len(PARTS) + 2)
    all_mats = [mats[p] for p in PARTS] + [mats["lens_red"], mats["lens_green"], mats["lens_white"]]
    body = MB()
    skin, glass, liner, recess, info = fuselage(D, mats)
    body.add(skin, [mi["fus"]])
    if D["interior"]: body.add(liner, [mi["liner"], mi["liner"], mi["fus"]])
    body.add(recess, [mi["recess"]])
    w, tip = wings(D); body.add(w, [mi["wing"]])
    h, f = tail(D); body.add(h, [mi["plain"]]); body.add(f, [mi["fin"], mi["fin"]])
    for s in (1, -1): body.add(strut(D, s), [mi["plain"]])
    g = gear(D, {"paint": 0, "tire": 1, "hub": 2, "chrome": 3}); body.add(g, [mi["plain"], mi["tire"], mi["hub"], mi["chrome"]])
    it = interior(D, {"fabric": 0, "dark": 1, "gauge": 2, "paint": 3}); body.add(it, [mi["fabric"], mi["dark"], mi["gauge"], mi["plain"]])
    dmb, lens = details(D, {"metal": 0, "dark": 1, "paint": 2, "lens_red": 3, "lens_green": 4, "lens_white": 5})
    body.add(dmb, [mi["metal"], mi["dark"], mi["plain"], mi["lens_red"], mi["lens_green"], mi["lens_white"]])
    ob = new_obj("body_" + D["name"], body.mesh("body_" + D["name"]), all_mats, coll); weld(ob, 1e-6); sharp_edges(ob, 42)
    pr = propeller(D); po = new_obj("prop_" + D["name"], pr.mesh("prop_" + D["name"]), (mats["prop"], mats["spinner"]), coll, loc=(0, 3.70, 1.20))
    weld(po, 1e-6); sharp_edges(po, 50)
    gl = new_obj("glass_" + D["name"], glass.mesh("glass_" + D["name"]), (mats["glass"],), coll); weld(gl, 1e-6)
    return dict(body=ob, prop=po, glass=gl, lens=lens, tip=tip, info=info)

def dedupe_slots(o):
    """faces of slots that share one material move to the first such slot; empty slots are removed (fewer draw calls)"""
    me = o.data; first = {}; remap = []
    for i, m in enumerate(me.materials): remap.append(first.setdefault(m.name if m else None, i))
    mi = np.zeros(len(me.polygons), np.int32); me.polygons.foreach_get("material_index", mi); mi = np.array(remap)[mi]
    used = sorted(set(mi.tolist())); new = {u: k for k, u in enumerate(used)}; mats = [me.materials[u] for u in used]
    me.materials.clear()
    for m in mats: me.materials.append(m)
    me.polygons.foreach_set("material_index", np.array([new[x] for x in mi], np.int32))

def light_nodes(coll, lens, suffix=""):
    out = []
    for nm, p in (("nav_l", lens["lens_red"]), ("nav_r", lens["lens_green"]), ("tail", (0, Y_TAIL - 0.09, 1.575))):
        e = bpy.data.objects.new(nm + suffix, None); e.location = tuple(float(c) for c in p); coll.objects.link(e); out.append(e)
    return out

def tri_count(o): return sum(len(p.vertices) - 2 for p in o.data.polygons)


# ------------------------------------------------------------------------------------------------ UV atlas and its checks
INTERIOR_PARTS = ("liner", "fabric", "dark", "gauge", "recess")

def remove_hidden(o, skip_parts=(), n=24, n_inside=160):
    """delete exterior faces that no ray can leave (roof under the wing, roots inside the fuselage): a fixed set of
    directions from both sides of each face against the model itself. Deterministic, so proof and final agree."""
    from mathutils.bvhtree import BVHTree
    skip = {PARTS.index(k) for k in skip_parts}; inside = {PARTS.index(k) for k in INTERIOR_PARTS}
    bm = bmesh.new(); bm.from_mesh(o.data); bm.faces.ensure_lookup_table(); tree = BVHTree.FromBMesh(bm)
    def dirs(n):
        i = np.arange(n) + 0.5; u = i / n; ph = i * math.pi * (3 - math.sqrt(5)); r = np.sqrt(u); z = np.sqrt(1 - u)
        return np.stack([r * np.cos(ph), r * np.sin(ph), z], 1)
    D0, D1 = dirs(n), dirs(n_inside); kill = []
    for f in bm.faces:
        nrm = f.normal
        if nrm.length < 0.5 or f.material_index in skip or f.material_index >= len(PARTS): continue
        c = f.calc_center_median(); tg = nrm.orthogonal().normalized(); bt = nrm.cross(tg); esc = False
        # cabin parts are seen through the windows (glass is not in this tree): more rays so a window is not missed
        for d in (D1 if f.material_index in inside else D0):
            for sg in (1, -1):
                if tree.ray_cast(c + nrm * sg * 0.002, tg * d[0] + bt * d[1] + nrm * d[2] * sg, 60.0)[0] is None: esc = True; break
            if esc: break
        if not esc: kill.append(f)
    area = sum(f.calc_area() for f in kill); nk = len(kill)
    bmesh.ops.delete(bm, geom=kill, context="FACES"); bm.to_mesh(o.data); bm.free(); return nk, area

def weld_uv_safe(o):
    """re-merge the vertices split for the UV cut (loop UVs stay as they are, so the cut stays a UV seam)"""
    bm = bmesh.new(); bm.from_mesh(o.data); bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6); bm.to_mesh(o.data); bm.free()

def unwrap(objs, res, margin_px=4.0, name="UV1"):
    """smart project, equal texel density, pack. Blender's packer leaves a gap of about 2 x margin + 1 px between
    islands, so margin 4 px gives the 8 px gap the gate asks for (measured in the report)."""
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        me = o.data
        if "UV0" not in me.uv_layers: me.uv_layers.new(name="UV0")
        if name not in me.uv_layers: me.uv_layers.new(name=name)
        me.uv_layers.active = me.uv_layers[name]; o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(60), island_margin=0.0, area_weight=0.0, scale_to_bounds=False)
    def pack_best():
        """Blender's packer result depends on the rotation mode: try three, keep the fullest (deterministic)"""
        best = None
        for rm in ("ANY", "CARDINAL", "AXIS_ALIGNED"):
            bpy.ops.mesh.select_all(action="SELECT"); bpy.ops.uv.average_islands_scale()
            bpy.ops.uv.pack_islands(margin=margin_px / res, rotate=True, rotate_method=rm, shape_method="AABB", margin_method="FRACTION")
            bpy.ops.object.mode_set(mode="OBJECT")
            cov = C.uv1_stats(objs, res, name)["texel_per_m_median"]   # same packing gaps, so more texels per metre = fuller atlas
            snap = {o.name: np.array([d.uv[:] for d in o.data.uv_layers[name].data]) for o in objs}
            log("pack", rm, round(cov, 2))
            if best is None or cov > best[0]: best = (cov, snap, rm)
            bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.object.mode_set(mode="OBJECT")
        for o in objs: o.data.uv_layers[name].data.foreach_set("uv", best[1][o.name].astype(np.float32).ravel())
        return best[2]
    pack_best()
    # faces that fold over their own island (liner corners, fan walls): cut them free, project them alone, pack again
    for it in range(4):
        bad = overlap_faces_all(objs, res, name)
        n = sum(len(v) for v in bad.values()); log("uv overlap faces", it, n)
        if n == 0: break
        for o in objs:
            if not bad[o.name]: continue
            bm = bmesh.new(); bm.from_mesh(o.data); bm.faces.ensure_lookup_table()
            es = {e for i in bad[o.name] for e in bm.faces[i].edges}; bmesh.ops.split_edges(bm, edges=list(es)); bm.to_mesh(o.data); bm.free()
        for o in objs:
            me = o.data
            me.vertices.foreach_set("select", np.zeros(len(me.vertices), bool)); me.edges.foreach_set("select", np.zeros(len(me.edges), bool))
            sel = np.array([p.index in bad[o.name] for p in me.polygons], bool); me.polygons.foreach_set("select", sel)
            for p in me.polygons:
                if sel[p.index]:
                    for v in p.vertices: me.vertices[v].select = True
        bpy.context.tool_settings.mesh_select_mode = (False, False, True)
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.uv.smart_project(angle_limit=math.radians(60), island_margin=0.0, area_weight=0.0, scale_to_bounds=False)
        pack_best()
        for o in objs: weld_uv_safe(o)
    for o in objs:
        u0 = o.data.uv_layers["UV0"]; u1 = o.data.uv_layers[name]; buf = np.zeros(len(u1.data) * 2, np.float32)
        u1.data.foreach_get("uv", buf); u0.data.foreach_set("uv", buf); o.data.uv_layers.active = u0; u0.active_render = True
def islands(o, uvname="UV1"):
    bm = bmesh.new(); bm.from_mesh(o.data); lay = bm.loops.layers.uv[uvname]; bm.faces.ensure_lookup_table()
    parent = list(range(len(bm.faces)))
    def find(a):
        while parent[a] != a: parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for e in bm.edges:
        lf = e.link_faces
        if len(lf) != 2: continue
        f0, f1 = lf
        def uvs(f):
            d = {}
            for l in f.loops: d[l.vert.index] = tuple(round(x, 6) for x in l[lay].uv)
            return d
        a, b = uvs(f0), uvs(f1)
        if all(a[v.index] == b[v.index] for v in e.verts):
            ra, rb = find(f0.index), find(f1.index)
            if ra != rb: parent[ra] = rb
    ids = np.array([find(i) for i in range(len(bm.faces))]); mat = np.array([f.material_index for f in bm.faces])
    area = np.array([f.calc_area() for f in bm.faces])
    bm.free(); return ids, mat, area

def raster_ids(objs, res, uvname="UV1"):
    M = np.zeros((res, res), np.int32); nid = 1
    for o in objs:
        ids, _, _ = islands(o, uvname); remap = {v: i + nid for i, v in enumerate(np.unique(ids))}; nid += len(remap)
        me = o.data; uv = me.uv_layers[uvname].data; co = np.zeros(len(uv) * 2, np.float32); uv.foreach_get("uv", co); co = co.reshape(-1, 2) * res
        for p in me.polygons:
            li = list(p.loop_indices); pts = co[li]; iid = remap[ids[p.index]]
            for i in range(1, len(pts) - 1):
                tri = np.array([pts[0], pts[i], pts[i + 1]]); x0, y0 = np.floor(tri.min(0)).astype(int); x1, y1 = np.ceil(tri.max(0)).astype(int)
                x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, res - 1), min(y1, res - 1)
                if x1 < x0 or y1 < y0: continue
                gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
                (ax, ay), (bx, by), (cx, cy) = tri; d = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
                if abs(d) < 1e-12: continue
                l0 = ((by - cy) * (gx - cx) + (cx - bx) * (gy - cy)) / d; l1 = ((cy - ay) * (gx - cx) + (ax - cx) * (gy - cy)) / d
                ins = (l0 >= 0) & (l1 >= 0) & (l0 + l1 <= 1); sub = M[y0:y1 + 1, x0:x1 + 1]; sub[ins] = iid
    return M

def min_gap(M, R=12):
    best = 99.0; cnt = {}
    for dy in range(0, R + 1):
        for dx in range(-R, R + 1):
            if dy == 0 and dx <= 0: continue
            d = math.hypot(dx, dy)
            if d > R or d >= best: continue
            a = M[max(0, -dy):M.shape[0] - max(0, dy), max(0, -dx):M.shape[1] - max(0, dx)]
            b = M[max(0, dy):, max(0, dx):][:a.shape[0], :a.shape[1]] if True else None
            b = M[dy:dy + a.shape[0], max(0, dx):max(0, dx) + a.shape[1]]
            a2 = M[0:a.shape[0], max(0, -dx):max(0, -dx) + a.shape[1]]
            bad = (a2 > 0) & (b > 0) & (a2 != b)
            if bad.any(): best = min(best, d)
    return best


def overlap_faces_all(objs, res, uvname="UV1"):
    """per object: indices of faces whose texels (strict inside) are also covered by another face of any object"""
    Fm = np.full((res, res), -1, np.int64); bad = {o.name: set() for o in objs}; base = {}; off = 0
    for o in objs: base[o.name] = off; off += len(o.data.polygons)
    def owner(g):
        for o in objs:
            if base[o.name] <= g < base[o.name] + len(o.data.polygons): return o.name, g - base[o.name]
    for o in objs:
        me = o.data; uv = me.uv_layers[uvname].data; co = np.zeros(len(uv) * 2, np.float32); uv.foreach_get("uv", co); co = co.reshape(-1, 2) * res
        b0 = base[o.name]
        for p in me.polygons:
            pts = co[list(p.loop_indices)]; gid = b0 + p.index
            for i in range(1, len(pts) - 1):
                tri = np.array([pts[0], pts[i], pts[i + 1]]); x0, y0 = np.floor(tri.min(0)).astype(int); x1, y1 = np.ceil(tri.max(0)).astype(int)
                x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, res - 1), min(y1, res - 1)
                if x1 < x0 or y1 < y0: continue
                gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
                (ax, ay), (bx, by), (cx, cy) = tri; d = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
                if abs(d) < 1e-12: continue
                l0 = ((by - cy) * (gx - cx) + (cx - bx) * (gy - cy)) / d; l1 = ((cy - ay) * (gx - cx) + (ax - cx) * (gy - cy)) / d
                e = 1e-4; ins = (l0 > e) & (l1 > e) & (l0 + l1 < 1 - e); sub = Fm[y0:y1 + 1, x0:x1 + 1]; prev = sub[ins]
                q = np.unique(prev[(prev >= 0) & (prev != gid)])
                if len(q):
                    bad[o.name].add(p.index)
                    for x in q: n_, i_ = owner(int(x)); bad[n_].add(i_)
                sub[ins] = gid
    return bad

def overlap_faces(o, res, uvname="UV1"):
    """indices of faces whose texels (strict inside) are also covered by another face"""
    Fm = np.full((res, res), -1, np.int32); bad = set()
    me = o.data; uv = me.uv_layers[uvname].data; co = np.zeros(len(uv) * 2, np.float32); uv.foreach_get("uv", co); co = co.reshape(-1, 2) * res
    for p in me.polygons:
        pts = co[list(p.loop_indices)]
        for i in range(1, len(pts) - 1):
            tri = np.array([pts[0], pts[i], pts[i + 1]]); x0, y0 = np.floor(tri.min(0)).astype(int); x1, y1 = np.ceil(tri.max(0)).astype(int)
            x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, res - 1), min(y1, res - 1)
            if x1 < x0 or y1 < y0: continue
            gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
            (ax, ay), (bx, by), (cx, cy) = tri; d = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
            if abs(d) < 1e-12: continue
            l0 = ((by - cy) * (gx - cx) + (cx - bx) * (gy - cy)) / d; l1 = ((cy - ay) * (gx - cx) + (ax - cx) * (gy - cy)) / d
            e = 1e-4; ins = (l0 > e) & (l1 > e) & (l0 + l1 < 1 - e); sub = Fm[y0:y1 + 1, x0:x1 + 1]; prev = sub[ins]
            q = np.unique(prev[(prev >= 0) & (prev != p.index)])
            if len(q): bad.add(p.index); bad.update(int(x) for x in q)
            sub[ins] = p.index
    return bad

def overlap_frac(objs, res, uvname="UV1"):
    """texels covered by more than one triangle, strict inside test (shared edges are not counted twice)"""
    Cn = np.zeros((res, res), np.uint8)
    for o in objs:
        me = o.data; uv = me.uv_layers[uvname].data; co = np.zeros(len(uv) * 2, np.float32); uv.foreach_get("uv", co); co = co.reshape(-1, 2) * res
        for p in me.polygons:
            li = list(p.loop_indices); pts = co[li]
            for i in range(1, len(pts) - 1):
                tri = np.array([pts[0], pts[i], pts[i + 1]]); x0, y0 = np.floor(tri.min(0)).astype(int); x1, y1 = np.ceil(tri.max(0)).astype(int)
                x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, res - 1), min(y1, res - 1)
                if x1 < x0 or y1 < y0: continue
                gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
                (ax, ay), (bx, by), (cx, cy) = tri; d = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
                if abs(d) < 1e-12: continue
                l0 = ((by - cy) * (gx - cx) + (cx - bx) * (gy - cy)) / d; l1 = ((cy - ay) * (gx - cx) + (ax - cx) * (gy - cy)) / d
                e = 1e-4; ins = (l0 > e) & (l1 > e) & (l0 + l1 < 1 - e); sub = Cn[y0:y1 + 1, x0:x1 + 1]; sub[ins] += 1
    cov = Cn > 0; return float((Cn > 1).sum() / max(1, cov.sum())), float(cov.mean())

# ------------------------------------------------------------------------------------------------ baking
def bake_image(name, res, float_buf=True):
    if name in bpy.data.images: bpy.data.images.remove(bpy.data.images[name])
    return bpy.data.images.new(name, res, res, float_buffer=float_buf, alpha=False)

def set_target(obj, img, uv="UV1"):
    obj.data.uv_layers.active = obj.data.uv_layers[uv]
    for s in obj.material_slots:
        nt = s.material.node_tree; n = nt.nodes.get("_bake") or nt.nodes.new("ShaderNodeTexImage"); n.name = "_bake"; n.image = img
        nt.nodes.active = n

def clear_target(obj):
    for s in obj.material_slots:
        nt = s.material.node_tree
        if "_bake" in nt.nodes: nt.nodes.remove(nt.nodes["_bake"])

def s2a_bake(target, highs, img, kind, margin, extrusion, maxdist, socket=None):
    """Selected to Active from the high objects onto target. kind: NORMAL or EMIT (socket: BC, RG or MT of every high material)"""
    sc = bpy.context.scene; bk = sc.render.bake
    bk.use_selected_to_active = True; bk.cage_extrusion = extrusion; bk.max_ray_distance = maxdist
    bk.margin = margin; bk.margin_type = "EXTEND"; bk.target = "IMAGE_TEXTURES"; bk.normal_space = "TANGENT"
    saved = []
    if kind == "EMIT":
        done = set()
        for h in highs:
            for s in h.material_slots:
                m = s.material
                if m is None or m.name in done: continue
                done.add(m.name); nt = m.node_tree; out = nt.nodes["Material Output"]
                old = out.inputs["Surface"].links[0].from_socket
                em = nt.nodes.new("ShaderNodeEmission"); em.name = "_em"; src = nt.nodes[socket]
                nt.links.new(src.outputs[2] if socket == "BC" else src.outputs[0], em.inputs[0]); nt.links.new(em.outputs[0], out.inputs["Surface"])
                saved.append((m, old))
    set_target(target, img)
    bpy.ops.object.select_all(action="DESELECT")
    for h in highs: h.select_set(True)
    target.select_set(True); bpy.context.view_layer.objects.active = target
    t = time.time()
    bpy.ops.object.bake(type=kind, use_selected_to_active=True, cage_extrusion=extrusion, max_ray_distance=maxdist, margin=margin, normal_space="TANGENT")
    log("bake", kind, socket, f"{time.time() - t:.0f}s")
    for m, old in saved:
        nt = m.node_tree; nt.nodes.remove(nt.nodes["_em"]); nt.links.new(old, nt.nodes["Material Output"].inputs["Surface"])
    clear_target(target); bk.use_selected_to_active = False
    a = np.array(img.pixels[:], np.float32).reshape(img.size[1], img.size[0], 4)
    return np.flipud(a)   # row 0 = top

def fill_from_neighbours(arrs, miss, mask, iters=40):
    """replace missed texels by the mean of their already valid neighbours inside the islands (grows inward)"""
    good = mask & ~miss; out = [a.copy() for a in arrs]
    for _ in range(iters):
        todo = miss & ~good
        if not todo.any(): break
        acc = [np.zeros_like(a) for a in out]; w = np.zeros(miss.shape, np.float32)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            g = np.roll(np.roll(good, dy, 0), dx, 1)
            for k, a in enumerate(out): acc[k] += np.roll(np.roll(a, dy, 0), dx, 1) * g[..., None]
            w += g
        new = todo & (w > 0)
        for k, a in enumerate(out): a[new] = acc[k][new] / w[new][:, None]
        good = good | new
    return out

def coverage_mask(target, res):
    """texels inside UV1 islands (rasterized), row 0 = top"""
    me = target.data; uv = me.uv_layers["UV1"].data; M = np.zeros((res, res), bool)
    co = np.zeros(len(uv) * 2, np.float32); uv.foreach_get("uv", co); co = co.reshape(-1, 2)
    for p in me.polygons:
        idx = list(p.loop_indices); pts = co[idx] * res
        for i in range(1, len(pts) - 1):
            tri = np.array([pts[0], pts[i], pts[i + 1]]); x0, y0 = np.floor(tri.min(0)).astype(int); x1, y1 = np.ceil(tri.max(0)).astype(int)
            x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, res - 1), min(y1, res - 1)
            if x1 < x0 or y1 < y0: continue
            gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
            (ax, ay), (bx, by), (cx, cy) = tri; d = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
            if abs(d) < 1e-12: continue
            l0 = ((by - cy) * (gx - cx) + (cx - bx) * (gy - cy)) / d; l1 = ((cy - ay) * (gx - cx) + (ax - cx) * (gy - cy)) / d
            ins = (l0 >= -1e-6) & (l1 >= -1e-6) & (l0 + l1 <= 1 + 1e-6); M[y0:y1 + 1, x0:x1 + 1] |= ins
    return np.flipud(M)

def save_png(path, a, srgb=False, mode="RGB"):
    a = np.clip(np.asarray(a, np.float32), 0, 1)
    if a.ndim == 2: a = np.stack([a] * 3, -1)
    if srgb: a = np.where(a <= 0.0031308, 12.92 * a, 1.055 * np.power(a, 1 / 2.4) - 0.055)
    h, w = a.shape[:2]; rgba = np.ones((h, w, 4), np.float32); rgba[..., :3] = a[..., :3]
    img = bpy.data.images.new("_s", w, h, alpha=True, float_buffer=False); img.colorspace_settings.name = "Non-Color"
    img.pixels.foreach_set(np.flipud(rgba).ravel()); img.filepath_raw = path; img.file_format = "PNG"; img.save(); bpy.data.images.remove(img)

def save_exr(path, a):
    a = np.asarray(a, np.float32)
    if a.ndim == 2: a = np.stack([a] * 3, -1)
    h, w = a.shape[:2]; rgba = np.ones((h, w, 4), np.float32); rgba[..., :3] = a[..., :3]
    img = bpy.data.images.new("_e", w, h, alpha=True, float_buffer=True); img.pixels.foreach_set(np.flipud(rgba).ravel())
    img.filepath_raw = path; img.file_format = "OPEN_EXR"; img.save(); bpy.data.images.remove(img)

def seam_step(a, mask, target, res, uvname="UV1"):
    """step across UV seams: for edges split in UV, compare the texel 1.5 px inside each side (toward each face's UV
    centre). a: HxW (row 0 = top). Returns median and p90 of |difference| in 1/255."""
    me = target.data; uv = me.uv_layers[uvname].data; co = np.zeros(len(uv) * 2, np.float32); uv.foreach_get("uv", co); co = co.reshape(-1, 2)
    E = {}
    for p in me.polygons:
        li = list(p.loop_indices); vs = [me.loops[i].vertex_index for i in li]; cen = co[li].mean(0)
        for k in range(len(li)):
            va, vb = vs[k], vs[(k + 1) % len(li)]; ua, ub = co[li[k]], co[li[(k + 1) % len(li)]]
            key = (min(va, vb), max(va, vb))
            if va > vb: ua, ub = ub, ua
            E.setdefault(key, []).append((ua, ub, cen))
    H = a.shape[0]
    def at(pt):
        x = int(np.clip(pt[0] * H, 0, H - 1)); y = int(np.clip((1 - pt[1]) * H, 0, H - 1)); return float(np.mean(a[y, x])), bool(mask[y, x])
    d = []
    for v in E.values():
        if len(v) != 2: continue
        (a0, b0, c0), (a1, b1, c1) = v
        if np.abs(a0 - a1).max() < 1e-6 and np.abs(b0 - b1).max() < 1e-6: continue   # not a seam
        if min(np.linalg.norm(b0 - a0), np.linalg.norm(b1 - a1)) * H < 3: continue     # too short to sample
        for t in (0.3, 0.5, 0.7):
            m0 = a0 + (b0 - a0) * t; m1 = a1 + (b1 - a1) * t
            s0 = m0 + (c0 - m0) / (np.linalg.norm(c0 - m0) + 1e-9) * 1.5 / H; s1 = m1 + (c1 - m1) / (np.linalg.norm(c1 - m1) + 1e-9) * 1.5 / H
            (x0, k0), (x1, k1) = at(s0), at(s1)
            if k0 and k1: d.append(abs(x0 - x1))
    d = np.array(d) if d else np.zeros(1)
    return {"median_255": float(np.median(d) * 255), "p90_255": float(np.percentile(d, 90) * 255), "n": int(len(d)), "note": "includes real colour edges that fall on a seam (stripe ends, part boundaries)"}

# ------------------------------------------------------------------------------------------------ export materials
def gltf_output_group():
    g = bpy.data.node_groups.get("glTF Material Output")
    if g: return g
    g = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
    g.interface.new_socket("Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
    g.interface.new_socket("Thickness", in_out="INPUT", socket_type="NodeSocketFloat")
    return g

def export_material(name, imgs, coat=False, rough=None):
    m = bpy.data.materials.new(name); nt = m.node_tree; b = nt.nodes["Principled BSDF"]
    uv = nt.nodes.new("ShaderNodeUVMap"); uv.uv_map = "UV0"
    tc = nt.nodes.new("ShaderNodeTexImage"); tc.image = imgs["color"]; nt.links.new(uv.outputs[0], tc.inputs[0]); nt.links.new(tc.outputs[0], b.inputs["Base Color"])
    to = nt.nodes.new("ShaderNodeTexImage"); to.image = imgs["orm"]; nt.links.new(uv.outputs[0], to.inputs[0])
    sp = nt.nodes.new("ShaderNodeSeparateColor"); nt.links.new(to.outputs[0], sp.inputs[0])
    nt.links.new(sp.outputs[1], b.inputs["Roughness"]); nt.links.new(sp.outputs[2], b.inputs["Metallic"])
    gg = nt.nodes.new("ShaderNodeGroup"); gg.node_tree = gltf_output_group(); nt.links.new(sp.outputs[0], gg.inputs["Occlusion"])
    tn = nt.nodes.new("ShaderNodeTexImage"); tn.image = imgs["normal"]; nt.links.new(uv.outputs[0], tn.inputs[0])
    nm = nt.nodes.new("ShaderNodeNormalMap"); nm.uv_map = "UV0"; nt.links.new(tn.outputs[0], nm.inputs["Color"]); nt.links.new(nm.outputs[0], b.inputs["Normal"])
    if coat: b.inputs["Coat Weight"].default_value = 1.0; b.inputs["Coat Roughness"].default_value = 0.05
    m.use_backface_culling = False   # double sided: safe for the open shells (struts, liner, glass edges)
    return m

def plain_material(name, base, rough, metal=0.0, emit=None, transmission=0.0, ior=1.5, alpha=1.0):
    m, nt, b = mat_principled(name, base, rough, metal)
    if emit: b.inputs["Emission Color"].default_value = (*emit, 1); b.inputs["Emission Strength"].default_value = 1.0
    if transmission: b.inputs["Transmission Weight"].default_value = transmission; b.inputs["IOR"].default_value = ior
    return m

# ------------------------------------------------------------------------------------------------ proofs
def world_sky(strength=0.045, elev=35.0, rot=140.0):
    w = bpy.context.scene.world; nt = w.node_tree; nt.nodes.clear()
    sky = nt.nodes.new("ShaderNodeTexSky"); sky.sky_type = "MULTIPLE_SCATTERING"; sky.sun_elevation = math.radians(elev); sky.sun_rotation = math.radians(rot)
    bg = nt.nodes.new("ShaderNodeBackground"); out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(sky.outputs[0], bg.inputs[0]); nt.links.new(bg.outputs[0], out.inputs[0]); bg.inputs[1].default_value = strength

def cam_at(loc, tgt, fov=36):
    cd = bpy.data.cameras.new("_c"); cd.sensor_fit = "VERTICAL"; cd.angle_y = math.radians(fov); cd.clip_start = 0.05; cd.clip_end = 3000
    c = bpy.data.objects.new("_c", cd); bpy.context.scene.collection.objects.link(c); c.location = loc
    c.rotation_euler = (Vector(tgt) - Vector(loc)).to_track_quat("-Z", "Y").to_euler(); return c

def render(path, w, h):
    sc = bpy.context.scene; sc.render.resolution_x = w; sc.render.resolution_y = h; sc.render.resolution_percentage = 100
    s = sc.render.image_settings; s.file_format = "PNG"; s.color_depth = "8"; s.color_mode = "RGB"; sc.render.film_transparent = False
    sc.render.filepath = path; t = time.time(); bpy.ops.render.render(write_still=True); return time.time() - t

def load_px(path):
    im = bpy.data.images.load(path); a = np.array(im.pixels[:], np.float32).reshape(im.size[1], im.size[0], im.channels)
    bpy.data.images.remove(im); return np.flipud(a)

def compose(paths, out, cols=2):
    ims = [load_px(p)[..., :3] for p in paths]; h, w = ims[0].shape[:2]; rows = int(math.ceil(len(ims) / cols))
    sheet = np.ones((rows * h + (rows - 1) * 6, cols * w + (cols - 1) * 6, 3), np.float32)
    for i, im in enumerate(ims):
        r, c = divmod(i, cols); sheet[r * (h + 6):r * (h + 6) + h, c * (w + 6):c * (w + 6) + w] = im[:h, :w]
    save_png(out, sheet)

# ------------------------------------------------------------------------------------------------ main
def glb_json(path):
    import struct
    b = open(path, "rb").read(); n = struct.unpack("<I", b[12:16])[0]; return json.loads(b[20:20 + n])

def export(objs, path, meshopt=False, images=True):
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs: o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    kw = dict(filepath=path, export_format="GLB", use_selection=True, export_apply=True, export_yup=True, export_texcoords=True,
              export_normals=True, export_tangents=True, export_materials="EXPORT", export_image_format="WEBP" if images else "NONE",
              export_image_quality=90, export_vertex_color="NONE", export_extras=True, export_animations=False, export_cameras=False, export_lights=False)
    if meshopt: kw["export_meshopt_compression_enable"] = True
    bpy.ops.export_scene.gltf(**kw); return os.path.getsize(path)

def main():
    def extra(ap):
        ap.add_argument("--proofs", default=""); ap.add_argument("--no-proofs", action="store_true")
    A = C.args(extra); out = A.out
    proofs = A.proofs or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(out))), "proofs", "trainer")
    os.makedirs(proofs, exist_ok=True); t0 = time.time()
    final = A.stage == "final"
    sc = C.reset(); C.device(A, 48)
    try: sc.view_settings.view_transform = "Khronos PBR Neutral"
    except Exception: pass
    coll = bpy.data.collections.new("trainer"); sc.collection.children.link(coll)
    hcoll = bpy.data.collections.new("high"); sc.collection.children.link(hcoll)
    rep = {"item": "trainer", "stage": A.stage, "blender": bpy.app.version_string, "gates": {}}
    # high model: materials with the bake sockets
    hm = {p: high_material("hp_" + p, p) for p in PARTS}
    for k, col in (("lens_red", (0.5, 0.02, 0.02)), ("lens_green", (0.02, 0.4, 0.06)), ("lens_white", (0.8, 0.8, 0.8))):
        hm[k] = high_material("hp_" + k, "plain")
        hm[k].node_tree.nodes["BC"].inputs["Factor"].default_value = 1.0; hm[k].node_tree.nodes["BC"].inputs["B"].default_value = (*col, 1)
        hm[k].node_tree.nodes["RG"].inputs[0].default_value = 0.1
    hm["glass"] = high_material("hp_glass", "dark")
    H = build(HIGH, hcoll, hm)
    hd = high_details(0, 1); hob = new_obj("high_details", hd.mesh("high_details"), (hm["fus"], hm["wing"]), hcoll)
    highs = [H["body"], H["prop"], hob]
    rep["high_tris"] = {o.name: tri_count(o) for o in highs}
    log("high", rep["high_tris"])
    H["glass"].hide_render = True
    results = {}
    for D in (FULL, LITE):
        res_final = D["res"]; res = int(round(res_final * A.scale)); margin = max(2, int(round(16 * A.scale)))
        # placeholder export materials (images filled after baking)
        imgs = {k: bake_image(f"{D['name']}_{k}", res) for k in ("color", "orm", "normal")}
        for k in ("orm", "normal"): imgs[k].colorspace_settings.name = "Non-Color"
        em = {}; m_paint = export_material("plain_paint_" + D["name"], imgs, coat=True); m_part = export_material("plain_part_" + D["name"], imgs, coat=False)
        for p in PARTS: em[p] = m_paint if p in COATED else m_part
        em["glass"] = plain_material("glass_windows_" + D["name"], (0.86, 0.90, 0.90), 0.02, transmission=1.0)
        em["lens_red"] = plain_material("plain_lens_red_" + D["name"], (0.50, 0.02, 0.02), 0.1, emit=(1.0, 0.05, 0.03))
        em["lens_green"] = plain_material("plain_lens_green_" + D["name"], (0.02, 0.40, 0.06), 0.1, emit=(0.05, 1.0, 0.2))
        em["lens_white"] = plain_material("plain_lens_white_" + D["name"], (0.80, 0.80, 0.80), 0.1, emit=(1.0, 1.0, 1.0))
        L = build(D, coll, em)
        body, prop = L["body"], L["prop"]
        hid = remove_hidden(body); dedupe_slots(body); dedupe_slots(prop)
        for o in (body, prop):   # triangles: a bent quad can fold its two halves over each other in UV
            bm = bmesh.new(); bm.from_mesh(o.data); bmesh.ops.triangulate(bm, faces=bm.faces, quad_method="BEAUTY", ngon_method="BEAUTY"); bm.to_mesh(o.data); bm.free()
        # UV atlas over body and prop together, then UV0 = UV1
        unwrap([body, prop], res_final, 4.0, "UV1")
        uvst = C.uv1_stats([body, prop], res_final, "UV1")
        ov, cv = overlap_frac([body, prop], res_final); M_ = raster_ids([body, prop], res_final)
        uvst.update(overlap_strict=ov, coverage_raster_final=cv, min_island_gap_px=min_gap(M_, 14), hidden_faces_removed=hid[0], hidden_area_m2=round(hid[1], 2))
        del M_
        # bake target: a joined copy with transforms applied
        tgt_me = body.data.copy(); tgt = new_obj("bake_target_" + D["name"], tgt_me, (), coll)
        for s in body.material_slots: pass
        tmp = prop.copy(); tmp.data = prop.data.copy(); coll.objects.link(tmp)
        bpy.ops.object.select_all(action="DESELECT"); tgt.select_set(True); tmp.select_set(True); bpy.context.view_layer.objects.active = tgt
        bpy.ops.object.join()
        # target materials: simple diffuse placeholders (one per slot) so the bake node has somewhere to live
        for i, s in enumerate(tgt.material_slots):
            mm = bpy.data.materials.new(f"_tgt_{D['name']}_{i}"); tgt.material_slots[i].material = mm
        for o in (body, prop, L["glass"]): o.hide_render = True
        for o in highs: o.hide_render = False
        ext = 0.012 if D is FULL else 0.035; md = 0.04 if D is FULL else 0.09
        sc.cycles.samples = 1 if not final else 16
        bc = s2a_bake(tgt, highs, bake_image("_b", res), "EMIT", margin, ext, md, "BC")[..., :3]
        rg = s2a_bake(tgt, highs, bake_image("_b", res), "EMIT", margin, ext, md, "RG")[..., 0]
        mt = s2a_bake(tgt, highs, bake_image("_b", res), "EMIT", margin, ext, md, "MT")[..., 0]
        sc.cycles.samples = 4 if not final else 16
        nmap = s2a_bake(tgt, highs, bake_image("_b", res), "NORMAL", margin, ext, md)[..., :3]
        sc.cycles.samples = 1 if not final else 4
        hit = s2a_bake(tgt, highs, bake_image("_b", res), "EMIT", 0, ext, md, "HIT")[..., 0]
        # sky visibility on the low model alone (glass stays: it lets light into the cabin)
        for o in highs: o.hide_render = True
        gl_t = L["glass"]; gl_t.hide_render = False
        sv = C.bake_skyvis([tgt], res, 48 if not final else 512, margin); sv = np.flipud(sv)
        gl_t.hide_render = True
        mask = coverage_mask(tgt, res)
        # texels where no ray found the high model (thin junctions): fill them from their neighbours in the island
        miss = mask & (hit < 0.5); miss_frac = float(miss.sum() / max(1, mask.sum()))
        if miss.any():
            # a second pass with a deeper cage for the texels the first one missed
            for o in highs: o.hide_render = False
            sc.cycles.samples = 1 if not final else 4
            ext2, md2 = ext * 4, md * 4
            h2 = s2a_bake(tgt, highs, bake_image("_b", res), "EMIT", 0, ext2, md2, "HIT")[..., 0] > 0.5
            fix = miss & h2
            if fix.any():
                bc2 = s2a_bake(tgt, highs, bake_image("_b", res), "EMIT", 0, ext2, md2, "BC")[..., :3]
                rg2 = s2a_bake(tgt, highs, bake_image("_b", res), "EMIT", 0, ext2, md2, "RG")[..., 0]
                mt2 = s2a_bake(tgt, highs, bake_image("_b", res), "EMIT", 0, ext2, md2, "MT")[..., 0]
                nm2 = s2a_bake(tgt, highs, bake_image("_b", res), "NORMAL", 0, ext2, md2)[..., :3]
                bc[fix] = bc2[fix]; rg[fix] = rg2[fix]; mt[fix] = mt2[fix]; nmap[fix] = nm2[fix]
            for o in highs: o.hide_render = True
            miss = miss & ~h2
        miss_frac2 = float(miss.sum() / max(1, mask.sum()))
        if miss.any():
            nmap[miss] = (0.5, 0.5, 1.0)
            bc, rg, mt = fill_from_neighbours([bc, rg[..., None], mt[..., None]], miss, mask); rg = rg[..., 0]; mt = mt[..., 0]
        # save masters and delivery PNGs
        nm_ = "trainer" if D is FULL else "trainer-lite"
        orm = np.stack([np.clip(sv, 0, 1), np.clip(rg, 0, 1), np.clip(mt, 0, 1)], -1)
        save_exr(os.path.join(out, "exr", f"{nm_}_color.exr"), bc); save_exr(os.path.join(out, "exr", f"{nm_}_orm.exr"), orm)
        save_exr(os.path.join(out, "exr", f"{nm_}_normal.exr"), nmap); save_exr(os.path.join(out, "exr", f"{nm_}_ao.exr"), sv)
        save_png(os.path.join(out, f"{nm_}_color.png"), bc, srgb=True); save_png(os.path.join(out, f"{nm_}_orm.png"), orm)
        save_png(os.path.join(out, f"{nm_}_normal.png"), nmap)
        # load into the export materials
        for k, arr, srgb in (("color", bc, True), ("orm", orm, False), ("normal", nmap, False)):
            img = imgs[k]; a = np.clip(arr, 0, 1)
            if srgb: a = np.where(a <= 0.0031308, 12.92 * a, 1.055 * np.power(a, 1 / 2.4) - 0.055)
            rgba = np.ones((res, res, 4), np.float32); rgba[..., :3] = a
            p = os.path.join(out, "exr", f"_{nm_}_{k}_embed.png"); save_png(p, a)
            img.filepath = p; img.source = "FILE"; img.reload(); img.colorspace_settings.name = "sRGB" if srgb else "Non-Color"
        for o in (body, prop): o.hide_render = False
        L["glass"].hide_render = False
        # bake stats
        sv_in = sv[mask]; bc_in = bc[mask]
        bst = dict(color_black_frac=float((bc[mask].max(1) <= 1e-6).mean()), transfer_miss_frac=miss_frac, transfer_miss_after_second_pass=miss_frac2, skyvis_mean=float(sv_in.mean()), skyvis_zero_frac=float((sv_in <= 1e-3).mean()), nan=int(np.isnan(orm).sum() + np.isnan(bc).sum() + np.isnan(nmap).sum()),
                   coverage_raster=float(mask.mean()), color_srgb_min=float((np.where(bc_in <= 0.0031308, 12.92 * bc_in, 1.055 * np.power(np.maximum(bc_in, 0), 1 / 2.4) - 0.055) * 255).min()),
                   color_srgb_p1=float(np.percentile((np.where(bc_in <= 0.0031308, 12.92 * bc_in, 1.055 * np.power(np.maximum(bc_in, 0), 1 / 2.4) - 0.055) * 255).mean(1), 1)),
                   color_srgb_max=float((np.where(bc_in <= 0.0031308, 12.92 * bc_in, 1.055 * np.power(np.maximum(bc_in, 0), 1 / 2.4) - 0.055) * 255).max()),
                   normal_mean=[float(x) for x in nmap[mask].mean(0)], seam_skyvis=seam_step(sv, mask, tgt, res), seam_color=seam_step(bc.mean(2), mask, tgt, res))
        # preview pictures of each bake and the UV1 layout
        uvp = np.zeros((res, res, 3), np.float32) + 0.1; uvp[mask] = (0.85, 0.85, 0.85)
        save_png(os.path.join(proofs, f"{nm_}_uv1.png"), uvp)
        save_png(os.path.join(proofs, f"{nm_}_bakes.png"), np.concatenate([np.where(bc <= 0.0031308, 12.92 * bc, 1.055 * np.power(np.clip(bc, 0, 1), 1 / 2.4) - 0.055), np.ones((res, 4, 3)),
                                                                       np.stack([sv] * 3, -1), np.ones((res, 4, 3)), np.stack([rg] * 3, -1), np.ones((res, 4, 3)), nmap], 1))
        bpy.data.objects.remove(tgt)
        # nodes and export: body (one mesh), prop, glass, three empties
        lights = light_nodes(coll, L["lens"], "" if D is FULL else "_lite_tmp")
        for e in lights:
            if D is not FULL: pass
        body.name = "trainer_body"; prop.name = "prop"; L["glass"].name = "trainer_glass"
        for e, nmx in zip(lights, ("nav_l", "nav_r", "tail")): e.name = nmx
        fp = C.fingerprint([body, prop, L["glass"]])
        exp_objs = [body, prop, L["glass"]] + lights
        path = os.path.join(out, f"{nm_}.glb"); raw = export(exp_objs, path)
        mo = None; geo_only = export(exp_objs, os.path.join(out, "exr", f"_{nm_}.geometry-only.glb"), images=False)   # meshopt measured outside Blender
        J = glb_json(path)
        tris = tri_count(body) + tri_count(prop) + tri_count(L["glass"])
        bb_lo = np.min([np.array(fp["min"])], 0); bb_hi = np.max([np.array(fp["max"])], 0)
        results[D["name"]] = dict(tris=tris, tris_parts={"body": tri_count(body), "prop": tri_count(prop), "glass": tri_count(L["glass"])}, budget=D["tri_budget"],
                                  glb_raw_bytes=raw, geometry_only_raw_bytes=geo_only, atlas_res_final=res_final, atlas_res_this_stage=res,
                                  uv1=uvst, bakes=bst, fingerprint=fp,
                                  nodes={n["name"]: n.get("translation", [0, 0, 0]) for n in J["nodes"]},
                                  materials=[(m["name"], sorted(k for k in m if k.endswith("Texture") or k == "pbrMetallicRoughness"), sorted(m.get("extensions", {}).keys())) for m in J["materials"]],
                                  attributes=sorted({k for mm in J["meshes"] for p in mm["primitives"] for k in p["attributes"]}),
                                  span=float(fp["max"][0] - fp["min"][0]), length=float(fp["max"][1] - fp["min"][1]), height=float(fp["max"][2] - fp["min"][2]))
        log(D["name"], json.dumps({k: results[D["name"]][k] for k in ("tris", "glb_raw_bytes", "span", "length", "height")}))
        log(D["name"], "uv", uvst, "bakes", {k: v for k, v in bst.items() if not k.startswith("seam")})
        # proofs for this level
        if not A.no_proofs:
            for o in coll.objects: o.hide_render = o not in (body, prop, L["glass"])
            for o in hcoll.objects: o.hide_render = True
            world_sky(0.045); sc.cycles.samples = 48 if not final else 512
            sc.cycles.max_bounces = 8; sc.cycles.transmission_bounces = 6; sc.cycles.glossy_bounces = 4
            bpy.ops.mesh.primitive_plane_add(size=80); gnd = bpy.context.object; gm, _, _ = mat_principled("_grey", (0.30, 0.30, 0.30), 0.95); gnd.data.materials.append(gm)
            W, Hh = (960, 600) if not final else (1920, 1200)
            views = [((-6.5, 9.5, 2.0), (0.6, 0.6, 1.25), 36), ((7.5, -10.0, 3.2), (0, -0.5, 1.3), 36), ((0.01, 0.0, 26.0), (0, 0, 1.0), 36),
                     ((-5.5 * 1.0 + 1.2, 8.5 + 0.4, 1.7), (1.2, 0.4, 1.25), 36)]
            if D is LITE: views = views[:2]
            # the web's opening camera: 5.5 m left, 8.5 m ahead of the parked trainer at eye height, looking back at it
            views[-1 if D is FULL else 0] = ((-5.5, 8.5, 1.7), (1.2, -0.4, 1.25), 36) if D is FULL else views[0]
            ps = []
            for vi, (loc, tgt_, fov) in enumerate(views):
                cam = cam_at(loc, tgt_, fov); sc.camera = cam; p = os.path.join(proofs, f"{nm_}_view{vi}.png")
                t = render(p, W, Hh); log(nm_, "view", vi, f"{t:.0f}s"); bpy.data.objects.remove(cam); ps.append(p)
            compose(ps, os.path.join(proofs, f"sheet_{nm_}.png"))
            bpy.data.objects.remove(gnd)
            for o in coll.objects: o.hide_render = False
        # keep the full model hidden while the lite one is baked
        for o in (body, prop, L["glass"]): o.hide_render = True; o.name = o.name + "_" + D["name"] + "_done"
        for e in lights: e.name = e.name + "_" + D["name"] + "_done"
    rep["levels"] = results
    # gates
    g = rep["gates"]; F_, Lt = results["full"], results["lite"]
    g["G1_tris"] = {"full": F_["tris"], "full_budget": 60000, "lite": Lt["tris"], "lite_budget": 14000, "pass": F_["tris"] <= 60000 and Lt["tris"] <= 14000}
    g["G1_span_m"] = {"value": F_["span"], "pass": abs(F_["span"] - 11.0) <= 0.05}
    g["G1_length_m"] = F_["length"]; g["G1_height_m"] = F_["height"]
    g["G1_nodes"] = {k: sorted(n for n in results[k]["nodes"] if n in ("prop", "nav_l", "nav_r", "tail")) for k in results}
    g["G1_frame_vs_old_glb"] = {"old_blender_bounds": [[-5.35, -4.75, 0.0], [5.35, 3.95, 2.95]], "new_full": [F_["fingerprint"]["min"], F_["fingerprint"]["max"]],
                                 "new_lite": [Lt["fingerprint"]["min"], Lt["fingerprint"]["max"]], "nose": "+y in Blender = -z in three.js, wheels on z = 0, same as the old glb",
                                 "old_nodes": {"nav_l": [-5.38, 1.4, 2.16], "nav_r": [5.38, 1.4, 2.16], "tail": [0, -4.78, 2.9], "prop": [0, 3.72, 1.2]}}
    g["G2_uv1"] = {k: dict(results[k]["uv1"], pass_coverage=results[k]["uv1"]["coverage_raster_final"] >= 0.60, pass_overlap=results[k]["uv1"]["overlap_strict"] == 0,
                           pass_gap_8px=results[k]["uv1"]["min_island_gap_px"] >= 8,
                           spread_p90_p10=results[k]["uv1"]["texel_p90"] / max(1e-6, results[k]["uv1"]["texel_p10"])) for k in results}
    px_m = 10.3 * 0.000722   # nearest web camera: 10.3 m from the parked trainer, fov 36, 900 px tall
    g["G3_texel_per_screen_px_at_10m"] = {k: results[k]["uv1"]["texel_per_m_median"] * px_m for k in results}
    g["G4_bakes"] = {k: results[k]["bakes"] for k in results}
    g["geometry_bytes"] = {k: {"raw_geometry_only": results[k]["geometry_only_raw_bytes"], "budget_meshopt": 450 * 1024 if k == "full" else None,
                               "meshopt": "filled in by the cloud measure step"} for k in results}
    rep["job"] = {"command": "blender -b --factory-startup --python blender/r8/trainer.py -- --out r8/out/trainer --stage final --gpu",
                  "estimate_rtx5090_min": 15, "final": "atlas 2048 and 1024, transfer bakes 16 samples, sky visibility 512 samples, 4 stills 1920x1200 at 512 samples"}
    rep["lights_used"] = "none baked: nav, tail and beacon are live lights at the empties (web)"
    rep["seconds"] = round(time.time() - t0, 1)
    C.report(A, "trainer", rep); log("done", rep["seconds"])

if __name__ == "__main__":
    main()
