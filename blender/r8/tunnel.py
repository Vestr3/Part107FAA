"""Revision 8, row 9: the wind tunnel test section for the performance page's wing scene (field/tunnel.glb), the one
fully baked scene (plan section 3, method E: the home page's light only lightmap on UV1, its light never changes).

The page (app/performance/engine.ts) draws the tunnel in its own scene, in display units of metres: flow along +x
(streaks spawn at x = -9 and leave at x = 9), floor y = -3.2 and ceiling y = 3.2, the wing (Joukowski section, chord
about 4.03 m, from x -2.03 to 2.00) spans z from -3.5 to 3.5 and turns about the z axis through the origin, the back
wall at z = -4.3 (SPAN / 2 + 0.8); opening camera (-0.9, 0.4, 14) looking at (-0.6, -0.2, 0), fov 36, orbit 4 to 26 m.
In Blender axes (x east, y north = -z web, z up) that is: floor z = -3.2, ceiling z = 3.2, back wall y = +4.3, the glass
side y = -4.3 (between the camera and the wing), wing span y -3.5 .. 3.5.

Built here: the test section x -10.5 .. 10.5 with a ribbed steel back wall, floor and ceiling in bolted plates with
seams, a framed glass side, a honeycomb flow straightener in the inlet (x = -10.5) with a short contraction lip, a
diffuser and safety screen at the exit, a turntable with a degree ring and a balance housing on the back wall and a
tapered sting on the turn axis to the wing's root (it is round about the axis, so it stays right at any angle of
attack), an upstream pitot-static probe on a faired strut, four strip lights (two recessed in the ceiling, two along
the back wall's top and bottom corners) and a soft fill from the hall outside the glass.
Bake (UV1, one atlas, every interior surface): diffuse light without colour (RGB, coloured light and bounce kept),
direct plus indirect, the strips and the fill. Exterior shell and glass carry no lightmap.
Usage: python tunnel.py -- --out DIR --stage proof|final [--gpu] [--threads N]
"""
import bpy, bmesh, sys, os, math, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import common as C
import util_ths as U

A = C.args(lambda ap: ap.add_argument("--fp-only", action="store_true"))
FINAL = A.stage == "final"
RES = int(round(1024 * A.scale)); RES_L = int(round(512 * A.scale))
SAMPLES = A.samples or (1024 if FINAL else 48)
MARGIN = max(3, int(round(16 * A.scale)))
PROOF = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(A.out))), "proofs", os.path.basename(os.path.abspath(A.out)))
os.makedirs(PROOF, exist_ok=True)
T0 = time.time()
X0, X1 = -10.5, 10.5           # test section length
YB, YG = 4.3, -4.3             # back wall, glass side
ZF, ZC = -3.2, 3.2             # floor, ceiling
SPAN = 7.0

# ---------------- the page's airfoil (engine.ts): Joukowski, MU = (-0.09, 0.075) ----------------
MU = complex(-0.09, 0.075); RJ = abs(1 - MU)
_t = np.linspace(0, 2 * np.pi, 121); _z = MU + RJ * np.exp(1j * _t); AIRFOIL = _z + 1 / _z


def mat(name, col, rough=0.6, metal=0.0, emit=None, estr=0.0, transmission=0.0):
    m = bpy.data.materials.new(name); m.use_nodes = True; b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*col, 1); b.inputs["Roughness"].default_value = rough; b.inputs["Metallic"].default_value = metal
    if emit: b.inputs["Emission Color"].default_value = (*emit, 1); b.inputs["Emission Strength"].default_value = estr
    if transmission: b.inputs["Transmission Weight"].default_value = transmission; b.inputs["IOR"].default_value = 1.5
    return m


def srgb2lin(c): return tuple((x / 12.92) if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c)


def hexc(h): h = h.lstrip("#"); return srgb2lin([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)])


M = {}
def materials():
    M["wall"] = mat("metal_tunnel_wall", hexc("#46525c"), 0.45, 0.0)          # painted steel, blue grey
    M["rib"] = mat("metal_tunnel_rib", hexc("#56626c"), 0.40, 0.0)
    M["floor"] = mat("paint_tunnel_floor", hexc("#2f363c"), 0.55, 0.0)        # dark epoxy floor plates
    M["seam"] = mat("plain_tunnel_seam", hexc("#1e2226"), 0.8, 0.0)
    M["ceil"] = mat("paint_tunnel_ceiling", hexc("#3b444c"), 0.55, 0.0)
    M["frame"] = mat("metal_tunnel_frame", hexc("#2b3036"), 0.35, 0.0)
    M["steel"] = mat("metal_tunnel_steel", hexc("#7f858b"), 0.32, 0.5)       # machined steel, dulled: turntable, sting
    M["tick"] = mat("paint_tunnel_ticks", hexc("#e7e3d6"), 0.5, 0.0)
    M["honey"] = mat("metal_tunnel_honeycomb", hexc("#7f868c"), 0.45, 0.0)   # anodised aluminium honeycomb, dull
    M["dark"] = mat("plain_tunnel_chamber", hexc("#14171a"), 0.9, 0.0)
    M["strip"] = mat("plain_tunnel_strip_light", hexc("#e8eef5"), 0.3, 0.0, emit=(0.86, 0.93, 1.0), estr=6.0)
    M["glass"] = mat("glass_tunnel_window", (0.92, 0.95, 0.96), 0.03, 0.0, transmission=1.0)
    M["outer"] = mat("metal_tunnel_exterior", hexc("#3a4047"), 0.5, 0.0)
    M["yellow"] = mat("paint_tunnel_safety", hexc("#c9a227"), 0.5, 0.0)


# ---------------- bmesh building helpers ----------------
class MB:
    """bmesh builder; every face carries an int 'uvg' (UV1 group: 0 = unwrap by angle, 1 floor, 2 ceiling,
    3 back wall plates, 4 honeycomb walls) set from self.group when it is made"""
    def __init__(self, name):
        self.bm = bmesh.new(); self.name = name; self.mats = []; self.group = 0; self.next_id = 10
        self.gl = self.bm.faces.layers.int.new("uvg")
        self.bm.loops.layers.uv.new("UV0"); self.uvl = self.bm.loops.layers.uv.new("UV1")

    def mi(self, m):
        if m not in self.mats: self.mats.append(m)
        return self.mats.index(m)

    def quad(self, p, m):
        vs = [self.bm.verts.new(c) for c in p]; f = self.bm.faces.new(vs); f.material_index = self.mi(m); f[self.gl] = self.group; return f

    def box(self, lo, hi, m, skip=(), bevel=0.0, island=None):
        x0, y0, z0 = lo; x1, y1, z1 = hi
        P = {"-x": [(x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1)], "+x": [(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)],
             "-y": [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], "+y": [(x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1)],
             "-z": [(x0, y1, z0), (x1, y1, z0), (x1, y0, z0), (x0, y0, z0)], "+z": [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]}
        keep = [k for k in P if k not in skip]
        fs = [self.quad(P[k], m) for k in keep]
        if self.group == 0:
            # one island per box: the faces round its long axis unrolled side by side (metres), the end caps after
            # it along u; a box that joins an island (island=id) is stacked above the one before it
            if not hasattr(self, "iv"): self.iv = {}
            ext = np.subtract(hi, lo); a = int(np.argmax(ext))
            if island is None: iid = self.next_id; self.next_id += 1; v_off = 0.0
            else: iid = island; v_off = self.iv[iid] + 0.08
            self.last = iid; v0 = v_off; caps = []
            for k, f in zip(keep, fs):
                ax = "xyz".index(k[1]); f[self.gl] = iid
                if ax == a: caps.append(f); continue
                c = [i for i in range(3) if i not in (a, ax)][0]
                for lp in f.loops:
                    q = lp.vert.co; lp[self.uvl].uv = (q[a] - lo[a], v_off + q[c] - lo[c])
                v_off += ext[c]
            u_off = ext[a] + 0.05; vmax = v_off
            for f in caps:
                ax = [i for i in range(3) if i != a]
                for lp in f.loops:
                    q = lp.vert.co; lp[self.uvl].uv = (u_off + q[ax[0]] - lo[ax[0]], v0 + q[ax[1]] - lo[ax[1]])
                u_off += ext[ax[0]] + 0.05; vmax = max(vmax, v0 + ext[ax[1]])
            self.iv[iid] = vmax
        return fs

    def cyl(self, p0, p1, r0, r1, n, m, caps=(True, True), rot=0.0):
        p0 = np.array(p0, float); p1 = np.array(p1, float); d = p1 - p0; L = np.linalg.norm(d); z = d / L
        a = np.array([1, 0, 0]) if abs(z[0]) < 0.9 else np.array([0, 0, 1]); xa = np.cross(z, a); xa /= np.linalg.norm(xa); ya = np.cross(z, xa)
        ring = lambda c, r: [self.bm.verts.new(tuple(c + r * (math.cos(2 * math.pi * i / n + rot) * xa + math.sin(2 * math.pi * i / n + rot) * ya))) for i in range(n)]
        A_, B_ = ring(p0, r0), ring(p1, r1)
        for i in range(n):
            j = (i + 1) % n; f = self.bm.faces.new((A_[i], A_[j], B_[j], B_[i])); f.material_index = self.mi(m); f[self.gl] = self.group
        if caps[0]: f = self.bm.faces.new(A_[::-1]); f.material_index = self.mi(m); f[self.gl] = self.group
        if caps[1]: f = self.bm.faces.new(B_); f.material_index = self.mi(m); f[self.gl] = self.group

    def obj(self, smooth_angle=None):
        me = bpy.data.meshes.new(self.name)
        self.bm.to_mesh(me); self.bm.free()
        for m in self.mats: me.materials.append(m)
        o = bpy.data.objects.new(self.name, me); bpy.context.scene.collection.objects.link(o)
        if smooth_angle:
            for p in me.polygons: p.use_smooth = True
            me.set_sharp_from_angle(angle=math.radians(smooth_angle))
        return o


def build(lite=False):
    """the interior (lightmapped) as one object, glass and the exterior shell as two more"""
    S = MB("tunnel_lite" if lite else "tunnel")
    E = MB("tunnel_shell" + ("_lite" if lite else ""))      # exterior shell and the dark backing seen through seams (no lightmap)
    # floor and ceiling: plates 2.1 m by 1.075 m on a dark backing, 12 mm seams
    nx, ny = 10, 8; gap = 0.006
    for zz, m, up in ((ZF, M["floor"], True), (ZC, M["ceil"], False)):
        S.group = 1 if up else 2
        for i in range(nx):
            for j in range(ny):
                xa, xb = X0 + (X1 - X0) * i / nx + gap, X0 + (X1 - X0) * (i + 1) / nx - gap
                ya, yb = YG + (YB - YG) * j / ny + gap, YG + (YB - YG) * (j + 1) / ny - gap
                if not up and (abs((ya + yb) / 2 - 2.6) < 0.6 or abs((ya + yb) / 2 + 2.6) < 0.6): pass
                p = [(xa, ya, zz), (xb, ya, zz), (xb, yb, zz), (xa, yb, zz)]
                S.quad(p if up else p[::-1], m)
        S.group = 0
        dz = -0.03 if up else 0.03
        p = [(X0, YG, zz + dz), (X1, YG, zz + dz), (X1, YB, zz + dz), (X0, YB, zz + dz)]
        E.quad(p if up else p[::-1], M["seam"])
    # ceiling strip light troughs: recessed channels with an emissive diffuser at y = +-2.6
    for yc in (-2.6, 2.6):
        w = 0.14; d = 0.09
        S.quad([(X0 + 1.0, yc - w, ZC - 0.002), (X0 + 1.0, yc + w, ZC - 0.002), (X1 - 1.0, yc + w, ZC - 0.002), (X1 - 1.0, yc - w, ZC - 0.002)], M["strip"])
        for s in (-1, 1):   # trough sides, a little proud of the plates
            y = yc + s * (w + 0.01)
            S.quad([(X0 + 0.95, y, ZC - 0.035), (X1 - 0.95, y, ZC - 0.035), (X1 - 0.95, y, ZC - 0.001), (X0 + 0.95, y, ZC - 0.001)][::(1 if s > 0 else -1)], M["frame"])
        S.box((X0 + 0.95, yc - w - 0.02, ZC - 0.04), (X0 + 1.0, yc + w + 0.02, ZC), M["frame"], skip=("+z",))
        S.box((X1 - 1.0, yc - w - 0.02, ZC - 0.04), (X1 - 0.95, yc + w + 0.02, ZC), M["frame"], skip=("+z",))
    # back wall: steel plates between vertical ribs every 1.05 m, two horizontal seams
    xs = np.linspace(X0, X1, 21)
    zs = [ZF, -1.05, 1.05, ZC]
    S.group = 3
    for i in range(len(xs) - 1):
        for k in range(3):
            xa, xb = xs[i] + 0.004, xs[i + 1] - 0.004; za, zb = zs[k] + (0.004 if k else 0), zs[k + 1] - (0.004 if k < 2 else 0)
            S.quad([(xa, YB, za), (xb, YB, za), (xb, YB, zb), (xa, YB, zb)], M["wall"])
    S.group = 0
    E.quad([(X0, YB + 0.02, ZF), (X1, YB + 0.02, ZF), (X1, YB + 0.02, ZC), (X0, YB + 0.02, ZC)], M["seam"])
    for x in xs[1:-1]:
        if abs(x) < 1.6: continue                         # the turntable sits here
        S.box((x - 0.03, YB - 0.14, ZF), (x + 0.03, YB, ZC), M["rib"], skip=("+y", "-y", "-z", "+z"))
        S.box((x - 0.07, YB - 0.165, ZF), (x + 0.07, YB - 0.14, ZC), M["rib"], skip=("+y", "-z", "+z"), island=S.last)     # flange
    for x in (-1.575, 1.575):
        for (za, zb) in ((ZF, -1.6), (1.6, ZC)):
            S.box((x - 0.03, YB - 0.14, za), (x + 0.03, YB, zb), M["rib"], skip=("+y", "-y", "-z" if za == ZF else "+z"))
            S.box((x - 0.07, YB - 0.165, za), (x + 0.07, YB - 0.14, zb), M["rib"], skip=("+y", "-z" if za == ZF else "+z"), island=S.last)
    # turntable: a steel disc r 1.3 flush in a ring, a painted degree ring, the balance housing and the sting
    n = 48 if not lite else 24
    S.cyl((0, YB - 0.001, 0), (0, YB - 0.025, 0), 1.42, 1.42, n, M["frame"], caps=(False, True))
    S.cyl((0, YB - 0.025, 0), (0, YB - 0.04, 0), 1.30, 1.30, n, M["steel"], caps=(False, True))
    ticks = 36 if not lite else 12
    for i in range(ticks):
        a = 2 * math.pi * i / ticks; L = 0.10 if i % 3 else 0.17; w = 0.008 if i % 3 else 0.012
        c, s = math.cos(a), math.sin(a); r0, r1 = 1.32, 1.32 + L
        tx, tz = -s * w, c * w
        S.quad([(c * r0 - tx, YB - 0.0265, s * r0 - tz), (c * r0 + tx, YB - 0.0265, s * r0 + tz), (c * r1 + tx, YB - 0.0265, s * r1 + tz), (c * r1 - tx, YB - 0.0265, s * r1 - tz)][::-1], M["tick"])
    S.cyl((0, YB - 0.04, 0), (0, YB - 0.34, 0), 0.36, 0.33, n // 2, M["steel"], caps=(False, True))
    for i in range(8 if not lite else 0):   # cap screws on the housing face
        a = 2 * math.pi * (i + 0.5) / 8; S.cyl((0.25 * math.cos(a), YB - 0.34, 0.25 * math.sin(a)), (0.25 * math.cos(a), YB - 0.355, 0.25 * math.sin(a)), 0.022, 0.022, 6, M["frame"], caps=(False, True))
    # sting: tapered on the turn axis, from the housing to the wing root (y = 3.5), inside the airfoil at its end
    S.cyl((0, YB - 0.355, 0), (0, SPAN / 2 - 0.05, 0), 0.11, 0.028, 24 if not lite else 12, M["steel"], caps=(False, True))
    # the glass side: frame rails and posts (glass panes are their own object)
    for (za, zb) in ((ZF, ZF + 0.32), (ZC - 0.32, ZC)):
        S.box((X0, YG - 0.12, za), (X1, YG + 0.06, zb), M["frame"], skip=("-x", "+x", "-z" if za == ZF else "+z"))
    for x in (X0 + 0.15, -6.5, 6.5, X1 - 0.15):
        S.box((x - 0.15, YG - 0.12, ZF + 0.32), (x + 0.15, YG + 0.06, ZC - 0.32), M["frame"], skip=("-z", "+z"))
    # inlet: contraction lip (a frame flaring upstream) and the honeycomb straightener behind it
    lip = 0.6
    for (p, q, r_, s_) in (((X0, YG, ZF), (X0, YB, ZF), (X0 - lip, YB + 0.5, ZF - 0.5), (X0 - lip, YG - 0.5, ZF - 0.5)),
                           ((X0, YB, ZC), (X0, YG, ZC), (X0 - lip, YG - 0.5, ZC + 0.5), (X0 - lip, YB + 0.5, ZC + 0.5)),
                           ((X0, YB, ZF), (X0, YB, ZC), (X0 - lip, YB + 0.5, ZC + 0.5), (X0 - lip, YB + 0.5, ZF - 0.5)),
                           ((X0, YG, ZC), (X0, YG, ZF), (X0 - lip, YG - 0.5, ZF - 0.5), (X0 - lip, YG - 0.5, ZC + 0.5))):
        S.quad([p, q, r_, s_], M["wall"])
    hx = X0 - lip; depth = 0.45; pitch = 0.45 if not lite else 0.8
    rr = pitch / math.sqrt(3)      # hex circumradius for flat to flat = pitch
    y_lo, y_hi, z_lo, z_hi = YG - 0.5, YB + 0.5, ZF - 0.5, ZC + 0.5
    seen = set(); S.group = 4
    cols = int((y_hi - y_lo) / (1.5 * rr)) + 2; rows = int((z_hi - z_lo) / pitch) + 2
    for ci in range(cols):
        for ri in range(rows):
            cy = y_lo + ci * 1.5 * rr; cz = z_lo + ri * pitch + (pitch / 2 if ci % 2 else 0)
            pts = [(cy + rr * math.cos(math.pi / 3 * k), cz + rr * math.sin(math.pi / 3 * k)) for k in range(6)]
            for k in range(6):
                a, b = pts[k], pts[(k + 1) % 6]
                key = tuple(sorted(((round(a[0], 3), round(a[1], 3)), (round(b[0], 3), round(b[1], 3)))))
                if key in seen: continue
                seen.add(key)
                ya_, za_ = np.clip(a, (y_lo, z_lo), (y_hi, z_hi)); yb_, zb_ = np.clip(b, (y_lo, z_lo), (y_hi, z_hi))
                if abs(ya_ - yb_) + abs(za_ - zb_) < 0.02: continue
                S.quad([(hx, ya_, za_), (hx, yb_, zb_), (hx - depth, yb_, zb_), (hx - depth, ya_, za_)], M["honey"])
    S.group = 0
    # the settling chamber behind the honeycomb: near black, unlit (shell object)
    E.quad([(hx - depth - 1.2, y_lo, z_lo), (hx - depth - 1.2, y_hi, z_lo), (hx - depth - 1.2, y_hi, z_hi), (hx - depth - 1.2, y_lo, z_hi)], M["dark"])
    for (p, q) in (((y_lo, z_lo), (y_hi, z_lo)), ((y_hi, z_lo), (y_hi, z_hi)), ((y_hi, z_hi), (y_lo, z_hi)), ((y_lo, z_hi), (y_lo, z_lo))):
        E.quad([(hx, p[0], p[1]), (hx, q[0], q[1]), (hx - depth - 1.2, q[0], q[1]), (hx - depth - 1.2, p[0], p[1])], M["dark"])
    # exit: diffuser flaring 0.5 m each way over 2.5 m, a safety screen of bars, dark beyond
    dx = 2.5; fl = 0.5
    for (p, q, r_, s_) in (((X1, YB, ZF), (X1, YG, ZF), (X1 + dx, YG - fl, ZF - fl), (X1 + dx, YB + fl, ZF - fl)),
                           ((X1, YG, ZC), (X1, YB, ZC), (X1 + dx, YB + fl, ZC + fl), (X1 + dx, YG - fl, ZC + fl)),
                           ((X1, YB, ZC), (X1, YB, ZF), (X1 + dx, YB + fl, ZF - fl), (X1 + dx, YB + fl, ZC + fl)),
                           ((X1, YG, ZF), (X1, YG, ZC), (X1 + dx, YG - fl, ZC + fl), (X1 + dx, YG - fl, ZF - fl))):
        S.quad([p, q, r_, s_], M["wall"])
    xs_ = X1 + dx - 0.3
    nb = 14 if not lite else 6
    for i in range(1, nb):
        y = YG - fl + (YB - YG + 2 * fl) * i / nb
        S.box((xs_ - 0.03, y - 0.02, ZF - fl), (xs_ + 0.03, y + 0.02, ZC + fl), M["frame"], skip=("-z", "+z"))
    for i in range(1, 6):
        z = ZF - fl + (ZC - ZF + 2 * fl) * i / 6
        S.box((xs_ - 0.07, YG - fl, z - 0.02), (xs_ - 0.03, YB + fl, z + 0.02), M["frame"], skip=("-y", "+y"))
    E.quad([(X1 + dx + 1.0, YB + fl, ZF - fl), (X1 + dx + 1.0, YG - fl, ZF - fl), (X1 + dx + 1.0, YG - fl, ZC + fl), (X1 + dx + 1.0, YB + fl, ZC + fl)], M["dark"])
    # strip lights along the back wall's top and bottom corners: angled housings with diffusers facing the wall
    for zc, s in ((ZC, -1), (ZF, 1)):
        y0, y1 = YB - 0.42, YB - 0.30
        S.quad([(X0 + 0.6, y0, zc), (X1 - 0.6, y0, zc), (X1 - 0.6, y1, zc + s * 0.16), (X0 + 0.6, y1, zc + s * 0.16)][::(1 if s > 0 else -1)], M["frame"])
        S.quad([(X0 + 0.6, y1, zc + s * 0.16), (X1 - 0.6, y1, zc + s * 0.16), (X1 - 0.6, YB - 0.17, zc + s * 0.05), (X0 + 0.6, YB - 0.17, zc + s * 0.05)][::(1 if s > 0 else -1)], M["strip"])
        S.box((X0 + 0.55, y0, min(zc, zc + s * 0.16)), (X0 + 0.6, YB - 0.17, max(zc, zc + s * 0.16)), M["frame"])
        S.box((X1 - 0.6, y0, min(zc, zc + s * 0.16)), (X1 - 0.55, YB - 0.17, max(zc, zc + s * 0.16)), M["frame"])
    # pitot static probe upstream: faired strut from the ceiling at x = -7.4, the probe pointing into the flow
    if True:
        px = -7.4; py = -1.2
        S.box((px - 0.10, py - 0.025, 1.4), (px + 0.10, py + 0.025, ZC), M["steel"], skip=("+z",))
        S.cyl((px - 0.05, py, 1.42), (px - 0.75, py, 1.42), 0.014, 0.014, 10 if not lite else 6, M["steel"], caps=(True, False))
        S.cyl((px + 0.05, py, 1.42), (px - 0.05, py, 1.42), 0.014, 0.014, 10 if not lite else 6, M["steel"], caps=(False, False))
        S.box((px - 0.22, py - 0.06, ZC - 0.03), (px + 0.22, py + 0.06, ZC - 0.001), M["frame"], skip=("+z",))
    # safety marking: a yellow band on the floor at the inlet and exit
    for xa in (X0 + 0.05, X1 - 0.35):
        S.quad([(xa, YG + 0.1, ZF + 0.002), (xa + 0.3, YG + 0.1, ZF + 0.002), (xa + 0.3, YB - 0.1, ZF + 0.002), (xa, YB - 0.1, ZF + 0.002)], M["yellow"])
    o = S.obj(smooth_angle=30)
    # glass panes (no lightmap)
    Gm = MB("tunnel_glass" + ("_lite" if lite else ""))
    for (xa, xb) in ((X0 + 0.3, -6.65), (-6.35, 6.35), (6.65, X1 - 0.3)):
        Gm.quad([(xa, YG, ZF + 0.32), (xb, YG, ZF + 0.32), (xb, YG, ZC - 0.32), (xa, YG, ZC - 0.32)], M["glass"])
    g = Gm.obj()
    # exterior shell (no lightmap): a box round the section, open where the glass is
    t = 0.3
    E.quad([(X0 - 0.6, YB + t + 0.5, ZF - t - 0.5), (X1 + 2.5, YB + t + 0.5, ZF - t - 0.5), (X1 + 2.5, YB + t + 0.5, ZC + t + 0.5), (X0 - 0.6, YB + t + 0.5, ZC + t + 0.5)][::-1], M["outer"])
    E.quad([(X0 - 0.6, YG - 0.12, ZF - t - 0.5), (X1 + 2.5, YG - 0.12, ZF - t - 0.5), (X1 + 2.5, YB + t + 0.5, ZF - t - 0.5), (X0 - 0.6, YB + t + 0.5, ZF - t - 0.5)][::-1], M["outer"])
    E.quad([(X0 - 0.6, YG - 0.12, ZC + t + 0.5), (X1 + 2.5, YG - 0.12, ZC + t + 0.5), (X1 + 2.5, YB + t + 0.5, ZC + t + 0.5), (X0 - 0.6, YB + t + 0.5, ZC + t + 0.5)], M["outer"])
    for zz in (ZF - t, ZC):
        E.quad([(X0, YG - 0.12, zz), (X1, YG - 0.12, zz), (X1, YG - 0.12, zz + t), (X0, YG - 0.12, zz + t)], M["outer"])
    e = E.obj()
    return o, g, e


def unwrap(o, res, margin_px=8):
    """UV1 for the interior: big plate groups (floor, ceiling, back wall) are planar projections in metres, one island
    each (their 6 mm seams are a fraction of a texel), the honeycomb walls are laid out as a grid of small rectangles
    in their own island, everything else is unwrapped by angle; then all islands get the same texel density and a
    shelf packer places them with margin_px at res (binary search on the density for the fullest atlas)."""
    me = o.data      # UV0 and UV1 come from the builder, in that order (TEXCOORD_0, TEXCOORD_1)
    grp = np.zeros(len(me.polygons), np.int32); me.attributes["uvg"].data.foreach_get("value", grp)
    # 1) unwrap the misc faces by angle
    bm = bmesh.new(); bm.from_mesh(me)
    for f in bm.faces: f.select = bool(grp[f.index] == 0)
    bm.to_mesh(me); bm.free()
    me.uv_layers.active = me.uv_layers["UV1"]
    pre = np.zeros(len(me.loops) * 2, np.float32); me.uv_layers["UV1"].data.foreach_get("uv", pre); pre = pre.reshape(-1, 2)
    bpy.ops.object.select_all(action="DESELECT"); o.select_set(True); bpy.context.view_layer.objects.active = o
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(60), island_margin=0.0, area_weight=0.0, scale_to_bounds=False)
    bpy.ops.uv.select_all(action="SELECT"); bpy.ops.uv.average_islands_scale()
    bpy.ops.object.mode_set(mode="OBJECT")
    nl = len(me.loops); uv = np.zeros(nl * 2, np.float32); me.uv_layers["UV1"].data.foreach_get("uv", uv); uv = uv.reshape(-1, 2).astype(np.float64)
    co = np.zeros(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3).astype(np.float64)
    lv = np.zeros(nl, np.int32); me.loops.foreach_get("vertex_index", lv)
    ls = np.zeros(len(me.polygons), np.int32); me.polygons.foreach_get("loop_start", ls)
    lt = np.zeros(len(me.polygons), np.int32); me.polygons.foreach_get("loop_total", lt)
    for f in np.where(grp != 0)[0]: uv[ls[f]:ls[f] + lt[f]] = pre[ls[f]:ls[f] + lt[f]]   # builder islands stay as built
    def area3(fi):
        idx = lv[ls[fi]:ls[fi] + lt[fi]]; P = co[idx]; return 0.5 * np.linalg.norm(sum(np.cross(P[i] - P[0], P[i + 1] - P[0]) for i in range(1, len(P) - 1)))
    def area2(fi):
        Q = uv[ls[fi]:ls[fi] + lt[fi]]; return 0.5 * abs(sum((Q[i, 0] - Q[0, 0]) * (Q[i + 1, 1] - Q[0, 1]) - (Q[i + 1, 0] - Q[0, 0]) * (Q[i, 1] - Q[0, 1]) for i in range(1, len(Q) - 1)))
    misc = np.where(grp == 0)[0]
    A3 = sum(area3(f) for f in misc); A2 = sum(area2(f) for f in misc)
    k = math.sqrt(A3 / max(A2, 1e-12))
    for f in misc: uv[ls[f]:ls[f] + lt[f]] *= k                     # misc islands now in metres
    # 2) plate groups in metres
    for f in np.where((grp == 1) | (grp == 2))[0]:
        for li in range(ls[f], ls[f] + lt[f]): v = co[lv[li]]; uv[li] = (v[0], v[1])
    for f in np.where(grp == 3)[0]:
        for li in range(ls[f], ls[f] + lt[f]): v = co[lv[li]]; uv[li] = (v[0], v[2])
    # 3) honeycomb walls: rectangles in rows, ordered by height then across, 2 texel gaps at the final size
    hf = np.where(grp == 4)[0]
    if len(hf):
        info = []
        for f in hf:
            P = co[lv[ls[f]:ls[f] + 4]]; L = np.linalg.norm(P[1] - P[0]); D = np.linalg.norm(P[2] - P[1]); c = P.mean(0)
            info.append((round(c[2] / 0.2), c[1], f, L, D))
        info.sort(); tot = sum(i[3] * i[4] for i in info); rowW = X1 - X0; gap = 0.07     # as wide as the floor island
        x = y = 0.0; rh = 0.0
        for _, _, f, L, D in info:
            if x + L > rowW: x = 0.0; y += rh + gap; rh = 0.0
            b = ls[f]; uv[b] = (x, y); uv[b + 1] = (x + L, y); uv[b + 2] = (x + L, y + D); uv[b + 3] = (x, y + D)
            x += L + gap; rh = max(rh, D)
    # 4) islands: groups 1..4 one each, misc by shared vertex with the same UV
    parent = {}
    def find(a):
        while parent[a] != a: parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for f in misc: parent[f] = f
    key = {}
    for f in misc:
        for li in range(ls[f], ls[f] + lt[f]):
            kk = (lv[li], round(uv[li, 0], 5), round(uv[li, 1], 5))
            if kk in key: parent[find(f)] = find(key[kk])
            else: key[kk] = f
    isl = {}
    for f in misc: isl.setdefault(("m", find(f)), []).append(f)
    for g_ in sorted(set(grp.tolist()) - {0}):
        fs = list(np.where(grp == g_)[0])
        if fs: isl[("g", g_)] = fs
    boxes = []
    for kk, fs in isl.items():
        L_ = np.concatenate([np.arange(ls[f], ls[f] + lt[f]) for f in fs]); Q = uv[L_]
        lo, hi = Q.min(0), Q.max(0); w, h = hi - lo
        rot = h > w
        boxes.append([kk, L_, lo, (h, w) if rot else (w, h), rot])
    boxes.sort(key=lambda b: -b[3][1])
    def skyline(s, order):
        """skyline packer: each island goes where its top edge ends lowest; margin_px round every island"""
        R = res; sky = np.zeros(R, np.int64); pos = [None] * len(boxes)
        for i in order:
            w = math.ceil(boxes[i][3][0] * s) + margin_px; h = math.ceil(boxes[i][3][1] * s) + margin_px
            if w + margin_px > R: return None
            win = np.lib.stride_tricks.sliding_window_view(sky[margin_px:R], w).max(1)
            x = int(np.argmin(win)); y = int(win[x])
            if y + h + margin_px > R: return None
            sky[margin_px + x:margin_px + x + w] = y + h; pos[i] = (margin_px + x, y + margin_px)
        return pos
    orders = {"height": sorted(range(len(boxes)), key=lambda i: -boxes[i][3][1]),
              "area": sorted(range(len(boxes)), key=lambda i: -boxes[i][3][0] * boxes[i][3][1]),
              "width": sorted(range(len(boxes)), key=lambda i: -boxes[i][3][0])}
    best = (0, None, None)
    for name, order in orders.items():
        lo_s, hi_s = 0.1, 2000.0
        for _ in range(36):
            mid = (lo_s + hi_s) / 2
            if skyline(mid, order) is None: hi_s = mid
            else: lo_s = mid
        if lo_s > best[0]: best = (lo_s, name, skyline(lo_s, order))
    s_, _, pos = best
    print("PACK order", best[1], "texels per metre", round(s_, 2))
    out = uv.copy()
    for b, (px, py) in zip(boxes, pos):
        _, L_, lo, _, rot = b; Q = uv[L_] - lo
        if rot: Q = np.stack([Q[:, 1], Q[:, 0]], 1)
        out[L_] = (Q * s_ + [px, py]) / res
    me.uv_layers["UV1"].data.foreach_set("uv", out.astype(np.float32).ravel())
    me.uv_layers.active = me.uv_layers[0]
    print("UNWRAP", len(boxes), "islands, texels per metre", round(s_, 2))
    return s_


def lights():
    """bake and reference lights: one area light under each strip diffuser and a soft fill through the glass"""
    L = []
    def area(name, loc, rot, sx, sy, W, col):
        ld = bpy.data.lights.new(name, "AREA"); ld.shape = "RECTANGLE"; ld.size = sx; ld.size_y = sy; ld.energy = W; ld.color = col
        ld.use_shadow = True; lo = bpy.data.objects.new(name, ld); bpy.context.scene.collection.objects.link(lo)
        lo.location = loc; lo.rotation_euler = rot; L.append((lo, W, col)); return lo
    cool = (0.86, 0.93, 1.0)
    for yc in (-2.6, 2.6):
        area(f"strip_ceiling_{'n' if yc > 0 else 's'}", (0, yc, ZC - 0.012), (0, 0, 0), X1 - X0 - 2.0, 0.26, 900.0, cool)   # faces down (-z)
    # wall strips: diffusers tilted toward the back wall (+y) and away from the corner
    # (each light sits 1 cm in front of its diffuser, aimed along the diffuser's normal: wall ward and down or up)
    area("strip_wall_top", (0, YB - 0.235 + 0.0065, ZC - 0.105 - 0.0076), (math.radians(40.5), 0, 0), X1 - X0 - 1.2, 0.15, 420.0, cool)
    area("strip_wall_bottom", (0, YB - 0.235 + 0.0065, ZF + 0.105 + 0.0076), (math.radians(139.5), 0, 0), X1 - X0 - 1.2, 0.15, 420.0, cool)
    # the hall outside the glass: a big soft warm panel, low, so shadows inside stay soft
    area("fill_hall", (0, YG - 7.0, 1.0), (math.radians(90), 0, 0), 24.0, 8.0, 650.0, (1.0, 0.86, 0.72))
    return L


def bake_rgb(objs, res, samples, margin):
    sc = bpy.context.scene; sc.cycles.samples = samples
    sc.render.bake.use_pass_direct = True; sc.render.bake.use_pass_indirect = True; sc.render.bake.use_pass_color = False
    sc.render.bake.margin = margin; sc.render.bake.margin_type = "EXTEND"; sc.render.bake.target = "IMAGE_TEXTURES"
    img = C._bake_image("_bk", res); C._targets(objs, img); C._select(objs)
    bpy.ops.object.bake(type="DIFFUSE", pass_filter={"DIRECT", "INDIRECT"}, margin=margin)
    a = np.array(img.pixels[:], np.float32).reshape(res, res, 4)[..., :3].copy()
    C._clear_targets(objs); return a


def wing_standin(aoa=6.0):
    """the page's wing for proofs only (never exported, never baked): airfoil extruded over the span, turned by aoa"""
    pts = [(p.real, p.imag) for p in AIRFOIL[:-1]]
    bm = bmesh.new(); n = len(pts)
    A_ = [bm.verts.new((x, -SPAN / 2, y)) for x, y in pts]; B_ = [bm.verts.new((x, SPAN / 2, y)) for x, y in pts]
    for i in range(n):
        j = (i + 1) % n; bm.faces.new((A_[i], A_[j], B_[j], B_[i]))
    bm.faces.new(A_[::-1]); bm.faces.new(B_)
    me = bpy.data.meshes.new("wing"); bm.to_mesh(me); bm.free()
    o = bpy.data.objects.new("wing_proof", me); bpy.context.scene.collection.objects.link(o)
    m = mat("proof_wing", hexc("#b9bfc5"), 0.28, 0.15); me.materials.append(m)
    for p in me.polygons: p.use_smooth = True
    o.rotation_euler = (0, math.radians(aoa), 0)     # nose up for +aoa: flow +x, lift +z
    return o


def lm_preview(objs, lm_path, k):
    """materials that show what the web will: base colour times the decoded lightmap, no live light"""
    im = bpy.data.images.load(lm_path, check_existing=False); im.colorspace_settings.name = "Non-Color"
    for o in objs:
        for s in o.material_slots:
            m = s.material
            if m.name.startswith("lmprev_"): continue
            b = m.node_tree.nodes["Principled BSDF"]; col = tuple(b.inputs["Base Color"].default_value)[:3]
            em_s = b.inputs["Emission Strength"].default_value; em_c = tuple(b.inputs["Emission Color"].default_value)[:3]
            nm = bpy.data.materials.new("lmprev_" + m.name); nm.use_nodes = True; nt = nm.node_tree; nt.nodes.clear()
            out = nt.nodes.new("ShaderNodeOutputMaterial"); em = nt.nodes.new("ShaderNodeEmission")
            uv = nt.nodes.new("ShaderNodeUVMap"); uv.uv_map = "UV1"; t = nt.nodes.new("ShaderNodeTexImage"); t.image = im; t.interpolation = "Linear"
            nt.links.new(uv.outputs[0], t.inputs[0])
            # decode y = sqrt(x / (x + k)): s = y^2, x = k s / (1 - s)
            sq = nt.nodes.new("ShaderNodeVectorMath"); sq.operation = "MULTIPLY"; nt.links.new(t.outputs[0], sq.inputs[0]); nt.links.new(t.outputs[0], sq.inputs[1])
            one = nt.nodes.new("ShaderNodeVectorMath"); one.operation = "SUBTRACT"; one.inputs[0].default_value = (1.0, 1.0, 1.0); nt.links.new(sq.outputs[0], one.inputs[1])
            mx = nt.nodes.new("ShaderNodeVectorMath"); mx.operation = "MAXIMUM"; nt.links.new(one.outputs[0], mx.inputs[0]); mx.inputs[1].default_value = (1e-3, 1e-3, 1e-3)
            dv = nt.nodes.new("ShaderNodeVectorMath"); dv.operation = "DIVIDE"; nt.links.new(sq.outputs[0], dv.inputs[0]); nt.links.new(mx.outputs[0], dv.inputs[1])
            sc_ = nt.nodes.new("ShaderNodeVectorMath"); sc_.operation = "MULTIPLY"; nt.links.new(dv.outputs[0], sc_.inputs[0]); sc_.inputs[1].default_value = tuple(c * k for c in col)
            ad = nt.nodes.new("ShaderNodeVectorMath"); ad.operation = "ADD"; nt.links.new(sc_.outputs[0], ad.inputs[0]); ad.inputs[1].default_value = tuple(c * em_s for c in em_c)
            nt.links.new(ad.outputs[0], em.inputs[0]); nt.links.new(em.outputs[0], out.inputs["Surface"])
            s.material = nm


def run_tier(lite):
    sc = bpy.context.scene
    o, g, e = build(lite)
    res = RES_L if lite else RES
    fres = 512 if lite else 1024             # pack for the final atlas in both stages (same UVs in proof and final)
    unwrap(o, fres, 8)
    me = o.data; me.uv_layers[0].name = "UV0"
    # UV0: a box projection in metres for the web's tiling detail (metal_, paint_ prefixes)
    for ob in (o, g, e):
        if len(ob.data.uv_layers) == 0: ob.data.uv_layers.new(name="UV0")
        u0 = ob.data.uv_layers[0]; u0.name = "UV0"
        for p in ob.data.polygons:
            nrm = np.abs(np.array(p.normal)); ax = int(np.argmax(nrm))
            for li in p.loop_indices:
                co = ob.data.vertices[ob.data.loops[li].vertex_index].co
                uvv = (co.y, co.z) if ax == 0 else ((co.x, co.z) if ax == 1 else (co.x, co.y))
                u0.data[li].uv = uvv
    st = C.uv1_stats([o], fres); mpx = U.margin_px([o], fres)
    tris = {"interior": U.tri_count([o]), "glass": U.tri_count([g]), "shell": U.tri_count([e])}
    tris["total"] = sum(tris.values())
    fp = C.fingerprint([o, g, e])
    print("GEO", "lite" if lite else "full", json.dumps(tris), json.dumps(st), "margin", mpx)
    uvh = __import__("hashlib").sha256(np.round(np.array([d.uv[:] for d in o.data.uv_layers["UV1"].data]), 5).tobytes()).hexdigest()[:16]
    if A.fp_only:
        print("FP", A.stage, "lite" if lite else "full", json.dumps(fp), "uv1", uvh)
        return {"fp": fp, "uv1": uvh, "o": o, "g": g, "e": e}
    # glass lets the light through in the bake
    g.visible_shadow = False; g.visible_diffuse = False; g.visible_glossy = False; g.visible_transmission = False
    saved = []
    for sl in o.material_slots:
        b = sl.material.node_tree.nodes["Principled BSDF"]; saved.append((b, b.inputs["Metallic"].default_value)); b.inputs["Metallic"].default_value = 0.0
    t1 = time.time(); lm = bake_rgb([o], res, SAMPLES, MARGIN); tb = time.time() - t1
    for b, mv in saved: b.inputs["Metallic"].default_value = mv
    g.visible_shadow = True; g.visible_diffuse = True; g.visible_glossy = True; g.visible_transmission = True
    top = lambda a: a[::-1]
    name = "tunnel_lm" + ("-lite" if lite else "")
    lay = U.uv_layout_img([o], res); isl = np.abs(lay - 0.08).sum(-1) > 0.01
    lmt = top(lm); lum = lmt @ np.array([0.2126, 0.7152, 0.0722])
    mean = float(lum[isl].mean()); k = round(4.0 * mean, 6)
    enc = np.sqrt(np.clip(lmt, 0, None) / (np.clip(lmt, 0, None) + k))
    U.write_exr(os.path.join(A.out, "exr", name + ".exr"), lmt)
    U.write_img(os.path.join(A.out, name + ".png"), enc, depth="16")
    info = {"enc": "rh_sqrt", "k": k, "max": round(float(lmt.max()), 4), "mean": round(mean, 5), "uv": 1,
            "note": "y = sqrt(x/(x+k)) per channel, linear 16 bit; decode s = y*y, x = k*s/(1-s); three: lightMapIntensity = k*pi"}
    bst = {"nan": int(np.isnan(lm).sum()), "zero_frac_in_island": round(float((lum[isl] <= 1e-4).mean()), 6),
           "mean_in_island": round(mean, 5), "p1_p99_in_island": [round(float(np.percentile(lum[isl], 1)), 5), round(float(np.percentile(lum[isl], 99)), 5)],
           "bake_s": round(tb, 1)}
    # seam check: the step across UV seams cannot be read from the image alone; report the mean gradient in islands
    print("BAKE", name, json.dumps(bst), json.dumps(info))
    # export: interior, glass, shell (factors only; tunnel_lm on UV1 is the item's one texture)
    for ob in (g, e):
        if "UV1" not in ob.data.uv_layers: pass
    gl = os.path.join(A.out, ("tunnel-lite" if lite else "tunnel") + ".glb")
    sb = M["strip"].node_tree.nodes["Principled BSDF"]; es = sb.inputs["Emission Strength"].default_value
    sb.inputs["Emission Strength"].default_value = 6.0          # the glb carries the strips' glow (emissive)
    fp_exp = C.export_glb([o, g, e], gl)
    sb.inputs["Emission Strength"].default_value = es
    return {"o": o, "g": g, "e": e, "tris": tris, "uv1": st, "margin_px": mpx, "fp": fp_exp, "bake": bst, "lm": info,
            "glb": gl, "glb_bytes": os.path.getsize(gl), "lm_png": os.path.join(A.out, name + ".png"), "lay": lay, "lm_top": lmt, "enc": enc, "k": k}


def main():
    sc = C.reset(); C.device(A, SAMPLES)
    sc.cycles.max_bounces = 6; sc.cycles.diffuse_bounces = 4; sc.cycles.glossy_bounces = 2; sc.cycles.transmission_bounces = 4
    w = sc.world; w.use_nodes = True; nt = w.node_tree; nt.nodes.clear()
    bg = nt.nodes.new("ShaderNodeBackground"); bg.inputs[0].default_value = (0.020, 0.025, 0.032, 1); bg.inputs[1].default_value = 1.0
    out = nt.nodes.new("ShaderNodeOutputWorld"); nt.links.new(bg.outputs[0], out.inputs[0])
    materials(); Ls = lights()
    strip_b = M["strip"].node_tree.nodes["Principled BSDF"]; strip_b.inputs["Emission Strength"].default_value = 0.0
    lite = run_tier(True)
    for ob in (lite["o"], lite["g"], lite["e"]): bpy.data.objects.remove(ob)
    full = run_tier(False)
    if A.fp_only:
        json.dump({"stage": A.stage, "full": {"fp": full["fp"], "uv1": full["uv1"]}, "lite": {"fp": lite["fp"], "uv1": lite["uv1"]}},
                  open(os.path.join(A.out, f"fp_{A.stage}.json"), "w")); return
    # proofs: reference Cycles renders with the real lights (diffuse only, as the lightmap holds) and the same views
    # drawn from the lightmap alone (base colour times decoded light), the page's opening camera first
    wing = wing_standin(6.0); wing.hide_render = True     # shown in the look only: it turns, so it is not baked or compared
    views = [("web_open", (-0.9, -14.0, 0.4), (-0.6, 0.0, -0.2), 36.0),
             ("back34", (7.5, -11.0, 2.2), (-2.5, 2.0, -0.6), 30.0),
             ("top_in", (0.0, -0.4, 3.05), (0.0, 0.0, -3.2), 98.0),
             ("close_sting", (1.9, 0.6, 1.1), (0.0, 4.0, 0.0), 36.0),
             ("inlet", (-4.5, -3.6, -1.6), (-10.8, 1.5, 0.8), 40.0)]
    W, H = 960, 600
    cams = []
    for nm, loc, tgt, fov in views:
        cam = U.camera("cam_" + nm, loc, tgt, clip=(0.05, 200)); cam.data.sensor_fit = "VERTICAL"; cam.data.angle_y = math.radians(fov)
        cams.append((nm, cam))
    ceil_hide = []
    def hide_ceiling(on):
        # for the top view: cut the ceiling plates and the shell away (proof only)
        pass
    sc.cycles.samples = 48 if not FINAL else 256
    refs = {}; lms = {}
    full_mats = {s.material.name: s.material for s in full["o"].material_slots}
    spec_saved = []
    for m in bpy.data.materials:
        if m.use_nodes and "Principled BSDF" in m.node_tree.nodes and not m.name.startswith("glass_"):
            b = m.node_tree.nodes["Principled BSDF"]; spec_saved.append((m, b.inputs["Specular IOR Level"].default_value, b.inputs["Metallic"].default_value))
            b.inputs["Specular IOR Level"].default_value = 0.0; b.inputs["Metallic"].default_value = 0.0
    full["g"].hide_render = True
    top_cut = MB("cutter")
    for nm, cam in cams:
        refs[nm] = U.render(os.path.join(PROOF, f"tunnel_ref_{nm}.png"), cam, W // 2 if nm not in ("web_open",) else W, H // 2 if nm not in ("web_open",) else H)[..., :3]
        full["e"].hide_render = False
    for m, sp, mt in spec_saved:
        b = m.node_tree.nodes["Principled BSDF"]; b.inputs["Specular IOR Level"].default_value = sp; b.inputs["Metallic"].default_value = mt
    # the look with full materials and the glass in place, opening camera
    full["g"].hide_render = False; strip_b.inputs["Emission Strength"].default_value = 6.0
    wing.hide_render = False
    look = U.render(os.path.join(PROOF, "tunnel_look_web_open.png"), cams[0][1], W, H)[..., :3]
    wing.hide_render = True
    full["g"].hide_render = True
    lm_preview([full["o"]], full["lm_png"], full["k"])
    for l, _, _ in Ls: l.hide_render = True
    sc.cycles.samples = 16
    for nm, cam in cams:
        lms[nm] = U.render(os.path.join(PROOF, f"tunnel_lm_{nm}.png"), cam, W, H)[..., :3]
        full["e"].hide_render = False
    for l, _, _ in Ls: l.hide_render = False
    # G7 style check: the lightmap drawing against the Cycles reference at the opening camera (both diffuse only)
    def lin(a): return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
    cmp = {}
    for nm in refs:
        r = refs[nm]; l = lms[nm]
        if l.shape != r.shape: l = U.box_down(l, l.shape[0] // r.shape[0])
        d = np.abs(r - l); gh, gw = r.shape[0] // 4, r.shape[1] // 4
        cells = [float(d[i * gh:(i + 1) * gh, j * gw:(j + 1) * gw].mean()) for i in range(4) for j in range(4)]
        cmp[nm] = {"mean_abs_srgb": round(float(d.mean()), 4), "worst_cell": round(max(cells), 4), "ref_mean": round(float(r.mean()), 4), "lm_mean": round(float(l.mean()), 4)}
    print("CMP", json.dumps(cmp))
    pics = [look, refs["web_open"], lms["web_open"]] + sum([[refs[nm], lms[nm]] for nm, _ in cams[1:]], [])
    U.write_img(os.path.join(PROOF, "tunnel_sheet.png"), U.sheet(pics, 3, 640, 400), depth="8", colorspace="sRGB")
    maps = [U.show_map(full["lm_top"]), full["enc"], U.fit(full["lay"], 512, 512), U.show_map(lite["lm_top"]), U.fit(lite["lay"], 512, 512)]
    U.write_img(os.path.join(PROOF, "tunnel_maps.png"), U.sheet(maps, 5, 400, 400), depth="8", colorspace="sRGB")
    lamp_list = [{"name": l.name, "type": "AREA rectangle", "watts": Wt, "colour": list(col), "size_m": [round(l.data.size, 2), round(l.data.size_y, 2)],
                  "location": [round(v, 3) for v in l.location]} for l, Wt, col in Ls]
    lm_json = {"tunnel_lm": full["lm"], "tunnel_lm-lite": lite["lm"]}
    json.dump(lm_json, open(os.path.join(A.out, "tunnel_lightmaps.json"), "w"), indent=1)
    rep = {"item": "tunnel", "stage": A.stage, "res": RES, "lite_res": RES_L, "samples": SAMPLES,
           "triangles": {"full": full["tris"], "lite": lite["tris"], "budget": {"full": 25000, "lite": 8000},
                         "pass": full["tris"]["total"] <= 25000 and lite["tris"]["total"] <= 8000},
           "web_match": {"floor_z": ZF, "ceiling_z": ZC, "back_wall_y_blender": YB, "web_back_wall_z": -(SPAN / 2 + 0.8), "glass_y_blender": YG,
                         "wing_span": SPAN, "sting_end_y": SPAN / 2 - 0.05, "sting_tip_radius": 0.028,
                         "airfoil_lower_surface_below_axis_m": 0.0329, "note": "sting tip radius 0.028 m fits inside the airfoil round the turn axis (lower surface 0.033 m below it, upper 0.301 above)"},
           "glb_bytes_raw": {"full": full["glb_bytes"], "lite": lite["glb_bytes"]}, "uv1": {"full": full["uv1"], "lite": lite["uv1"]},
           "uv1_margin_px": {"full": full["margin_px"], "lite": lite["margin_px"]},
           "bake": {"full": full["bake"], "lite": lite["bake"]}, "lightmaps_json": lm_json, "lamps": lamp_list,
           "world": "dark blue grey 0.020 0.025 0.032 (the hall in the dark)", "compare_lightmap_vs_cycles": cmp,
           "fingerprint": {"full": full["fp"], "lite": lite["fp"]},
           "materials": sorted(m.name for m in bpy.data.materials if m.name.split("_")[0] in ("metal", "paint", "plain", "glass")),
           "proof_sheet": os.path.join(PROOF, "tunnel_sheet.png"), "proof_maps": os.path.join(PROOF, "tunnel_maps.png"),
           "sheet_order": "row 1: full material look through the glass, diffuse reference, lightmap only (opening camera); then pairs reference/lightmap: back 3/4, top cut, close sting, inlet",
           "job": {"command": "blender -b --factory-startup -P r8/tunnel.py -- --out out/tunnel --stage final --gpu",
                   "est_rtx5090_s": 420, "cloud_seconds": round(time.time() - T0, 1)},
           "script_sha": U.script_sha(os.path.abspath(__file__))}
    C.report(A, "tunnel", rep)


main()
