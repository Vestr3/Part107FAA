"""Mesh building helpers for the r8 airport items (buildings.py, ground.py). Every face is written with explicit UV0
(metres, for tiling detail: on walls u runs along the wall and v up; on roofs u runs along the ridge and v up the slope;
ribs always run along v) and, for baked parts, UV1 starting as the same planar charts (packed later into one atlas).
Faces that share a basis and touch become one UV island after welding, so a whole ribbed wall is one island."""
import bpy, bmesh, math
import numpy as np
from mathutils import Vector

Z = Vector((0, 0, 1))

def lin(c):
    """sRGB 0..255 to linear 0..1"""
    def f(x):
        x = x / 255.0
        return x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4
    return tuple(f(x) for x in c)

MATS = {}
RIB_IMG = None
def rib_normal_image():
    """Tangent space normal tile of one 12 inch rib period, taken from the exact RIB_PROFILE geometry (slopes of the
    trapezoid), 128 px across one period, 8 px along the rib. OpenGL convention (+Y up), as glTF expects."""
    global RIB_IMG
    try:
        if RIB_IMG is not None and RIB_IMG.name in bpy.data.images: return RIB_IMG
    except ReferenceError:
        pass
    W, H, ss = 128, 8, 16; depth = 0.028
    xs = (np.arange(W * ss) + 0.5) / (W * ss) * RIB_P
    prof = np.array(RIB_PROFILE); d = np.interp(xs, prof[:, 0], prof[:, 1] * depth)
    slope = np.gradient(d, xs); nx = -slope / np.sqrt(1 + slope ** 2); nz = 1 / np.sqrt(1 + slope ** 2)
    nx = nx.reshape(W, ss).mean(1); nz = nz.reshape(W, ss).mean(1); ln = np.sqrt(nx ** 2 + nz ** 2); nx, nz = nx / ln, nz / ln
    px = np.zeros((H, W, 4), np.float32); px[..., 0] = nx * 0.5 + 0.5; px[..., 1] = 0.5; px[..., 2] = nz * 0.5 + 0.5; px[..., 3] = 1
    img = bpy.data.images.new("t_rib_normal", W, H, alpha=False, float_buffer=False); img.colorspace_settings.name = "Non-Color"
    img.pixels.foreach_set(px.ravel()); img.pack(); RIB_IMG = img; return img

def mat(name, rgb, rough=0.6, metal=0.0, alpha=1.0, emit=None, spec=0.5, coat=0.0, rib=0.0, tex=None, clip=False, ribnormal=False):
    """Principled material. rgb in sRGB 0..255 (30..240). rib > 0 adds a proof only bump of 12 inch ribs along UV0 v
    (the web adds the ribbed detail tile instead; glTF export ignores procedural bump)."""
    if name in MATS: return MATS[name]
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; b = nt.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*lin(rgb), 1); b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    if "Specular IOR Level" in b.inputs: b.inputs["Specular IOR Level"].default_value = spec
    if coat: b.inputs["Coat Weight"].default_value = coat; b.inputs["Coat Roughness"].default_value = 0.08
    if alpha < 1.0: b.inputs["Alpha"].default_value = alpha
    if emit: b.inputs["Emission Color"].default_value = (*lin(emit), 1); b.inputs["Emission Strength"].default_value = 0.0
    if tex is not None:
        t = nt.nodes.new("ShaderNodeTexImage"); t.image = tex; t.interpolation = "Linear"
        uvn = nt.nodes.new("ShaderNodeUVMap"); uvn.uv_map = "UV0"; nt.links.new(uvn.outputs[0], t.inputs[0])
        nt.links.new(t.outputs["Color"], b.inputs["Base Color"])
        if clip:
            r = nt.nodes.new("ShaderNodeMath"); r.operation = "ROUND"
            nt.links.new(t.outputs["Alpha"], r.inputs[0]); nt.links.new(r.outputs[0], b.inputs["Alpha"])
    if ribnormal:   # ribs from the rib profile: normal tile repeats every 0.305 m along UV0 u (KHR_texture_transform)
        uvn = nt.nodes.new("ShaderNodeUVMap"); uvn.uv_map = "UV0"
        mp = nt.nodes.new("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (1.0 / RIB_P, 1.0, 1.0)
        nt.links.new(uvn.outputs[0], mp.inputs["Vector"])
        ti = nt.nodes.new("ShaderNodeTexImage"); ti.image = rib_normal_image(); ti.interpolation = "Linear"
        nt.links.new(mp.outputs[0], ti.inputs[0])
        nm = nt.nodes.new("ShaderNodeNormalMap"); nm.uv_map = "UV0"; nm.inputs["Strength"].default_value = 1.0
        nt.links.new(ti.outputs["Color"], nm.inputs["Color"]); nt.links.new(nm.outputs[0], b.inputs["Normal"])
    if rib > 0:
        uvn = nt.nodes.new("ShaderNodeUVMap"); uvn.uv_map = "UV0"
        sep = nt.nodes.new("ShaderNodeSeparateXYZ"); nt.links.new(uvn.outputs[0], sep.inputs[0])
        mm = nt.nodes.new("ShaderNodeMath"); mm.operation = "PINGPONG"; mm.inputs[1].default_value = 0.1525
        nt.links.new(sep.outputs[0], mm.inputs[0])
        rr = nt.nodes.new("ShaderNodeMapRange"); rr.inputs["From Min"].default_value = 0.11; rr.inputs["From Max"].default_value = 0.152
        nt.links.new(mm.outputs[0], rr.inputs["Value"])
        bp = nt.nodes.new("ShaderNodeBump"); bp.inputs["Strength"].default_value = 1.0; bp.inputs["Distance"].default_value = rib
        nt.links.new(rr.outputs[0], bp.inputs["Height"]); nt.links.new(bp.outputs[0], b.inputs["Normal"])
    m["albedo_srgb"] = list(rgb)
    MATS[name] = m; return m

def newell(pts):
    n = Vector((0, 0, 0))
    for i in range(len(pts)):
        a, b = pts[i], pts[(i + 1) % len(pts)]
        n.x += (a.y - b.y) * (a.z + b.z); n.y += (a.z - b.z) * (a.x + b.x); n.z += (a.x - b.x) * (a.y + b.y)
    return n.normalized() if n.length > 1e-12 else Vector((0, 0, 1))

def auto_basis(n):
    if abs(n.z) < 0.7:
        U = Vector((n.y, -n.x, 0)).normalized(); V = U.cross(n).normalized()
    else:
        U = (Vector((1, 0, 0)) - n * n.x).normalized(); V = n.cross(U).normalized()
    return U, V

class MB:
    """One output object. thin=True: no UV1 (not in the lightmap atlas)."""
    def __init__(s, name, thin=False):
        s.name = name; s.thin = thin; s.bm = bmesh.new()
        s.l0 = s.bm.loops.layers.uv.new("UV0"); s.l1 = None if thin else s.bm.loops.layers.uv.new("UV1")
        s.mats = []; s.props = {}

    def mi(s, m):
        if m not in s.mats: s.mats.append(m)
        return s.mats.index(m)

    def face(s, pts, m, hint=None, basis=None, uvs=None, smooth=False, origin=None):
        pts = [Vector(p) for p in pts]
        n = newell(pts)
        if hint is not None and n.dot(Vector(hint)) < 0:
            pts.reverse(); n = -n
            if uvs is not None: uvs = list(reversed(uvs))
        try:
            vs = [s.bm.verts.new(p) for p in pts]; f = s.bm.faces.new(vs)
        except ValueError:
            return None
        f.material_index = s.mi(m); f.smooth = smooth
        if uvs is None:
            U, V = basis if basis is not None else auto_basis(n)
            o = Vector(origin) if origin is not None else Vector((0, 0, 0))
            uvs = [((p - o).dot(U), (p - o).dot(V)) for p in pts]
        for l, uv in zip(f.loops, uvs):
            l[s.l0].uv = uv
            if s.l1 is not None: l[s.l1].uv = uv
        return f

    def tris(s):
        return sum(len(f.verts) - 2 for f in s.bm.faces)

    def finish(s, coll=None):
        if len(s.bm.faces) == 0: s.bm.free(); return None
        bmesh.ops.remove_doubles(s.bm, verts=s.bm.verts, dist=2e-4)
        me = bpy.data.meshes.new(s.name); s.bm.to_mesh(me); s.bm.free()
        for m in s.mats: me.materials.append(m)
        o = bpy.data.objects.new(s.name, me); (coll or bpy.context.scene.collection).objects.link(o)
        import json as _j
        for k, v in s.props.items(): o[k] = _j.dumps(v) if isinstance(v, (list, tuple, dict)) else v
        o["bake"] = 0 if s.thin else 1
        if len(me.uv_layers): me.uv_layers[0].active_render = True
        return o

# ---------------- primitives ----------------
def prism(mb, poly, z0, z1, m, top=True, bottom=False, mtop=None, smooth=False, closed=True):
    """Extrude a CCW (seen from above) 2D polygon from z0 to z1. Sides are one UV strip (u = perimeter distance)."""
    P = [Vector((x, y, 0)) for x, y in poly]; n = len(P); u = 0.0
    rng_ = range(n) if closed else range(n - 1)
    for i in rng_:
        a, b = P[i], P[(i + 1) % n]; L = (b - a).length
        if L < 1e-6: continue
        out = Vector((b.y - a.y, -(b.x - a.x), 0))
        mb.face([(a.x, a.y, z0), (b.x, b.y, z0), (b.x, b.y, z1), (a.x, a.y, z1)], m, hint=out,
                uvs=[(u, z0), (u + L, z0), (u + L, z1), (u, z1)], smooth=smooth)
        u += L
    if top: mb.face([(p.x, p.y, z1) for p in P], mtop or m, hint=Z)
    if bottom: mb.face([(p.x, p.y, z0) for p in P], mtop or m, hint=-Z)

def rect_pts(cx, cy, w, d, rot=0.0):
    c, s_ = math.cos(rot), math.sin(rot)
    return [(cx + x * c - y * s_, cy + x * s_ + y * c) for x, y in ((-w / 2, -d / 2), (w / 2, -d / 2), (w / 2, d / 2), (-w / 2, d / 2))]

def box(mb, cx, cy, z0, w, d, h, m, rot=0.0, top=True, bottom=False, mtop=None):
    prism(mb, rect_pts(cx, cy, w, d, rot), z0, z0 + h, m, top=top, bottom=bottom, mtop=mtop)

def obox(mb, c, ax, ay, az, m, faces="all"):
    """Oriented box: centre c, half axis vectors ax, ay, az (any directions). One strip round ax/ay, caps on az."""
    c = Vector(c); ax = Vector(ax); ay = Vector(ay); az = Vector(az)
    cs = [c - ax - ay, c + ax - ay, c + ax + ay, c - ax + ay]; u = 0.0
    for i in range(4):
        a, b = cs[i], cs[(i + 1) % 4]; L = (b - a).length; out = ((a + b) / 2 - c)
        mb.face([a - az, b - az, b + az, a + az], m, hint=out, uvs=[(u, 0), (u + L, 0), (u + L, 2 * az.length), (u, 2 * az.length)])
        u += L
    if faces == "all" or "top" in faces: mb.face([p + az for p in cs], m, hint=az)
    if faces == "all" or "bot" in faces: mb.face([p - az for p in cs], m, hint=-az)

def member(mb, p, q, w, h, m, up=None, caps=False):
    """A square or rectangular bar from p to q (w across, h in the 'up' direction). Open ends unless caps."""
    p = Vector(p); q = Vector(q); d = q - p; L = d.length
    if L < 1e-6: return
    t = d / L; up = Vector(up) if up is not None else (Z if abs(t.z) < 0.9 else Vector((1, 0, 0)))
    a = t.cross(up).normalized() * (w / 2); b = a.cross(t).normalized() * (h / 2)
    obox(mb, (p + q) / 2, a, b, t * (L / 2), m, faces="all" if caps else "none")

def cyl(mb, p, q, r, seg, m, caps=True, smooth=True, r2=None, cap_m=None, start=0.0):
    """Cylinder (or frustum) from p to q. Side strip UV: u = arc length, v = along axis."""
    p = Vector(p); q = Vector(q); ax = q - p; L = ax.length; t = ax / L
    a = (t.cross(Z) if abs(t.z) < 0.95 else t.cross(Vector((1, 0, 0)))).normalized(); b = t.cross(a).normalized()
    r2 = r if r2 is None else r2
    ring = [(math.cos(start + 2 * math.pi * k / seg), math.sin(start + 2 * math.pi * k / seg)) for k in range(seg + 1)]
    P0 = [p + (a * c + b * s_) * r for c, s_ in ring]; P1 = [q + (a * c + b * s_) * r2 for c, s_ in ring]
    arc = 2 * math.pi * r / seg
    for k in range(seg):
        out = (P0[k] + P0[k + 1]) / 2 - p
        mb.face([P0[k], P0[k + 1], P1[k + 1], P1[k]], m, hint=out, uvs=[(k * arc, 0), ((k + 1) * arc, 0), ((k + 1) * arc, L), (k * arc, L)], smooth=smooth)
    if caps:
        mb.face(P1[:seg], cap_m or m, hint=t); mb.face(P0[:seg], cap_m or m, hint=-t)

def tube(mb, pts, r, seg, m, smooth=True, caps=False):
    """A pipe along a polyline (thin parts)."""
    for a, b in zip(pts[:-1], pts[1:]): cyl(mb, a, b, r, seg, m, caps=caps, smooth=smooth)

def disc(mb, c, r, seg, m, n=(0, 0, 1)):
    c = Vector(c); n = Vector(n).normalized(); a, b = auto_basis(n)
    mb.face([c + (a * math.cos(2 * math.pi * k / seg) + b * math.sin(2 * math.pi * k / seg)) * r for k in range(seg)], m, hint=n)

def torus(mb, c, R, r, seg, rseg, m, n=(0, 0, 1)):
    c = Vector(c); n = Vector(n).normalized(); a, b = auto_basis(n)
    def pt(i, j):
        u = 2 * math.pi * i / seg; v = 2 * math.pi * j / rseg
        d = a * math.cos(u) + b * math.sin(u)
        return c + d * (R + r * math.cos(v)) + n * (r * math.sin(v))
    for i in range(seg):
        for j in range(rseg):
            q = [pt(i, j), pt(i + 1, j), pt(i + 1, j + 1), pt(i, j + 1)]
            ctr = c + (a * math.cos(2 * math.pi * (i + .5) / seg) + b * math.sin(2 * math.pi * (i + .5) / seg)) * R
            mb.face(q, m, hint=(sum(q, Vector()) / 4 - ctr), smooth=True)

# ---------------- ribbed (trapezoidal R panel) cladding ----------------
RIB_P = 0.305           # 12 inch rib spacing
RIB_PROFILE = [(0.0, 0.0), (0.219, 0.0), (0.247, 1.0), (0.277, 1.0), (0.305, 0.0)]   # (s within period, depth fraction)

def rib_profile(L, depth, breaks=(), phase=0.0):
    """profile points (s, d) along local 0..L for ribs laid out in absolute wall position (s + phase), plus exact breaks."""
    s_list = [0.0, L] + [b for b in breaks if 0 < b < L]
    k = int(math.floor(phase / RIB_P)) - 1
    while k * RIB_P <= phase + L + 1e-9:
        for sp, dp in RIB_PROFILE[:-1]:
            s = k * RIB_P + sp - phase
            if -1e-9 <= s <= L + 1e-9: s_list.append(min(max(s, 0.0), L))
        k += 1
    s_list = sorted(set(round(x, 5) for x in s_list))
    def d_at(s):
        f = (s + phase) % RIB_P
        for (s0, d0), (s1, d1) in zip(RIB_PROFILE[:-1], RIB_PROFILE[1:]):
            if s0 - 1e-9 <= f <= s1 + 1e-9:
                t = 0 if s1 == s0 else (f - s0) / (s1 - s0); return (d0 + (d1 - d0) * t) * depth
        return 0.0
    return [(s, d_at(s)) for s in s_list]

def ribbed(mb, origin, U, Vd, N, L, vb, vt, m, depth=0.028, flat=False, breaks=(), v_offset=0.0, phase=0.0):
    """Cladding from s = 0..L along U (unit), extending along Vd (unit) from vb(s) to vt(s); ribs stand out along N.
    UV basis (s, v): one island. flat=True gives a plain panel (lite tier) with the same outline."""
    O = Vector(origin); U = Vector(U); Vd = Vector(Vd); N = Vector(N)
    prof = rib_profile(L, depth, breaks, phase) if not flat else [(s, 0.0) for s in sorted(set([0.0, L] + [b for b in breaks if 0 < b < L]))]
    if flat:   # sample outline breaks every few metres so sloped tops stay exact at the apex
        prof = [(s, 0.0) for s in sorted(set([x for x, _ in prof]))]
    for (s0, d0), (s1, d1) in zip(prof[:-1], prof[1:]):
        a0, a1 = vb(s0), vb(s1); b0, b1 = vt(s0), vt(s1)
        if b0 - a0 < 1e-4 and b1 - a1 < 1e-4: continue
        P = [O + U * s0 + N * d0 + Vd * a0, O + U * s1 + N * d1 + Vd * a1, O + U * s1 + N * d1 + Vd * b1, O + U * s0 + N * d0 + Vd * b0]
        uv = [(s0 + phase, a0 + v_offset), (s1 + phase, a1 + v_offset), (s1 + phase, b1 + v_offset), (s0 + phase, b0 + v_offset)]
        if b0 - a0 < 1e-4: P = [P[0], P[1], P[2]]; uv = [uv[0], uv[1], uv[2]]
        elif b1 - a1 < 1e-4: P = [P[0], P[1], P[3]]; uv = [uv[0], uv[1], uv[3]]
        mb.face(P, m, hint=N, uvs=uv)
