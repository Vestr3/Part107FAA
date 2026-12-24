"""Revision 8, row 3: the ground plates (field/ground_*.webp masters).

ground_inner (4096, +-1300 m) and ground_outer (2048, +-5000 m) are rebuilt with today's layout (build_airport.py's
build_ground, copied with the same seed so the fields, roads and farms land where they are today) plus the r8 drone
site (gravel pad, farm track from the north gate, mown grass edge) and a detailed apron (slab joints, slab tone,
oil stains, tyre marks, tie down paint). Sky visibility comes from the new buildings (buildings.build("full"), shadow
casters only) and from the trees in public/airport/trees.json as canopy volumes. A white sky and no sun: each pixel
is albedo times the sky it sees, straight down, encoded like today's plates (gamma 1/2.2; the web decodes pow 2.2).
New close plates: ground_apron 4096 by 1280 over the apron (9.5 cm per pixel) and ground_site 2048 over 96 m round
the drone site (4.7 cm per pixel). No runway markings in any plate (the web's ground shader draws them).
Outputs in --out: exr/NAME.exr (linear float), NAME.png (16 bit, gamma 1/2.2), plates.json, ground.report.json;
proofs in --proofs (default ../../proofs/ground from --out).
Usage: python ground.py -- --out OUT --stage proof|final [--gpu] [--threads N] [--only inner,outer,apron,site]
"""
import bpy, bmesh, sys, os, math, json, time
import numpy as np
from mathutils import Vector
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import common as C
import proofkit as PK
import airport_layout as L
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
T0 = time.time()

def extra(ap):
    ap.add_argument("--proofs", default=""); ap.add_argument("--only", default="")
    ap.add_argument("--trees", default=os.path.join(REPO, "public", "airport", "trees.json"))
    ap.add_argument("--today", default=os.path.join(REPO, "public", "airport"))
A = C.args(extra)
PROOFS = os.path.abspath(A.proofs) if A.proofs else os.path.abspath(os.path.join(A.out, "..", "..", "proofs", "ground"))
os.makedirs(PROOFS, exist_ok=True)
FINAL_SAMPLES = 256
FT, X9, XE, THR27, BLAST, RW_L, RW_W = L.FT, L.X9, L.XE, L.THR27, L.BLAST, L.RW_L, L.RW_W
TW_Y, TW_W, CONN, APRON, INNER, OUTER = L.TW_Y, L.TW_W, L.CONN, L.APRON, L.INNER, L.OUTER

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
rng = np.random.default_rng(1107)        # build_airport.py's seed: same field patchwork, farms and town as today

# ---------------- helpers copied from build_airport.py (unchanged) ----------------
def mat(name, base=None, rough=0.8, metal=0.0, emit=None, estr=0.0, nodes_fn=None):
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree; b = nt.nodes["Principled BSDF"]
    if base: b.inputs["Base Color"].default_value = (*base, 1)
    b.inputs["Roughness"].default_value = rough; b.inputs["Metallic"].default_value = metal
    if emit:
        b.inputs["Emission Color"].default_value = (*emit, 1); b.inputs["Emission Strength"].default_value = estr
    if nodes_fn: nodes_fn(nt, b)
    return m

def noise_col(nt, b, c0, c1, scale, detail=6, rough=0.6, lo=0.3, hi=0.7, extra=None):
    n = nt.nodes.new("ShaderNodeTexNoise"); n.inputs["Scale"].default_value = scale
    n.inputs["Detail"].default_value = detail; n.inputs["Roughness"].default_value = rough
    tc = nt.nodes.new("ShaderNodeTexCoord"); nt.links.new(tc.outputs["Object"], n.inputs["Vector"])
    r = nt.nodes.new("ShaderNodeValToRGB")
    r.color_ramp.elements[0].color = (*c0, 1); r.color_ramp.elements[1].color = (*c1, 1)
    r.color_ramp.elements[0].position = lo; r.color_ramp.elements[1].position = hi
    nt.links.new(n.outputs["Fac"], r.inputs["Fac"])
    out = r.outputs["Color"]
    if extra: out = extra(nt, tc, out)
    nt.links.new(out, b.inputs["Base Color"])

def bands(axis_deg, period, amp, sharp=False):
    def f(nt, tc, col):
        w = nt.nodes.new("ShaderNodeTexWave"); w.wave_type = "BANDS"; w.bands_direction = "X"
        w.inputs["Scale"].default_value = 1.0 / period; w.inputs["Distortion"].default_value = 0.3
        if sharp: w.wave_profile = "SAW"
        mp = nt.nodes.new("ShaderNodeMapping"); mp.inputs["Rotation"].default_value[2] = math.radians(axis_deg)
        nt.links.new(tc.outputs["Object"], mp.inputs["Vector"]); nt.links.new(mp.outputs["Vector"], w.inputs["Vector"])
        mr = nt.nodes.new("ShaderNodeMath"); mr.operation = "MULTIPLY_ADD"
        mr.inputs[1].default_value = amp; mr.inputs[2].default_value = 1.0 - amp
        nt.links.new(w.outputs["Fac"], mr.inputs[0])
        mx = nt.nodes.new("ShaderNodeVectorMath"); mx.operation = "SCALE"
        nt.links.new(col, mx.inputs[0]); nt.links.new(mr.outputs[0], mx.inputs["Scale"])
        return mx.outputs[0]
    return f

def chain(*fs):
    def f(nt, tc, col):
        for g in fs: col = g(nt, tc, col)
        return col
    return f

def spots(scale, lo, hi, dark):
    def f(nt, tc, col):
        n = nt.nodes.new("ShaderNodeTexNoise"); n.inputs["Scale"].default_value = scale; n.inputs["Detail"].default_value = 8
        nt.links.new(tc.outputs["Object"], n.inputs["Vector"])
        mr = nt.nodes.new("ShaderNodeMapRange"); mr.inputs["From Min"].default_value = lo; mr.inputs["From Max"].default_value = hi
        mr.inputs["To Min"].default_value = 1.0; mr.inputs["To Max"].default_value = dark
        nt.links.new(n.outputs["Fac"], mr.inputs["Value"])
        mx = nt.nodes.new("ShaderNodeVectorMath"); mx.operation = "SCALE"
        nt.links.new(col, mx.inputs[0]); nt.links.new(mr.outputs[0], mx.inputs["Scale"])
        return mx.outputs[0]
    return f

# r8: fine detail for the close plates (a mean preserving multiply: 1 + amp * (noise - 0.5) * 2)
def fine(scale, amp, detail=6):
    def f(nt, tc, col):
        n = nt.nodes.new("ShaderNodeTexNoise"); n.inputs["Scale"].default_value = scale; n.inputs["Detail"].default_value = detail
        n.inputs["Roughness"].default_value = 0.65
        nt.links.new(tc.outputs["Object"], n.inputs["Vector"])
        mr = nt.nodes.new("ShaderNodeMapRange"); mr.inputs["From Min"].default_value = 0.3; mr.inputs["From Max"].default_value = 0.7
        mr.inputs["To Min"].default_value = 1.0 - amp; mr.inputs["To Max"].default_value = 1.0 + amp
        nt.links.new(n.outputs["Fac"], mr.inputs["Value"])
        mx = nt.nodes.new("ShaderNodeVectorMath"); mx.operation = "SCALE"
        nt.links.new(col, mx.inputs[0]); nt.links.new(mr.outputs[0], mx.inputs["Scale"])
        return mx.outputs[0]
    return f

def decal(img, rect, nodes):
    """multiply by (1 - dark) and lay paint over it, from an RGBA decal image mapped onto a world rectangle.
    img channels: R,G,B paint colour (linear), A paint cover; the darkening lives in a second image."""
    def f(nt, tc, col):
        x0, y0, x1, y1 = rect
        mp = nt.nodes.new("ShaderNodeMapping"); mp.vector_type = "POINT"
        mp.inputs["Location"].default_value = (-x0 / (x1 - x0), -y0 / (y1 - y0), 0)
        mp.inputs["Scale"].default_value = (1.0 / (x1 - x0), 1.0 / (y1 - y0), 1)
        nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
        tp = nt.nodes.new("ShaderNodeTexImage"); tp.image = img["paint"]; tp.extension = "CLIP"; tp.interpolation = "Closest" if False else "Linear"
        td = nt.nodes.new("ShaderNodeTexImage"); td.image = img["dark"]; td.extension = "CLIP"; td.interpolation = "Linear"
        for t in (tp, td): nt.links.new(mp.outputs[0], t.inputs[0])
        inv = nt.nodes.new("ShaderNodeMath"); inv.operation = "SUBTRACT"; inv.inputs[0].default_value = 1.0
        nt.links.new(td.outputs["Color"], inv.inputs[1])
        mx = nt.nodes.new("ShaderNodeVectorMath"); mx.operation = "SCALE"
        nt.links.new(col, mx.inputs[0]); nt.links.new(inv.outputs[0], mx.inputs["Scale"])
        mix = nt.nodes.new("ShaderNodeMix"); mix.data_type = "RGBA"
        nt.links.new(tp.outputs["Alpha"], mix.inputs["Factor"]); nt.links.new(mx.outputs[0], mix.inputs[6]); nt.links.new(tp.outputs["Color"], mix.inputs[7])
        return mix.outputs[2]
    return f

def obj(name, me, m=None, coll=None):
    o = bpy.data.objects.new(name, me); (coll or sc.collection).objects.link(o)
    if m: o.data.materials.append(m)
    return o

def poly(name, pts, z, m, coll=None):
    bm = bmesh.new(); vs = [bm.verts.new((x, y, z)) for x, y in pts]; bm.faces.new(vs)
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free(); return obj(name, me, m, coll)

def rect(name, cx, cy, w, h, z, m, rot=0.0, coll=None):
    c, s = math.cos(rot), math.sin(rot)
    return poly(name, [(cx + x * c - y * s, cy + x * s + y * c) for x, y in ((-w/2, -h/2), (w/2, -h/2), (w/2, h/2), (-w/2, h/2))], z, m, coll)

def strip(name, pts, width, z, m):
    bm = bmesh.new(); left, right = [], []
    for i, (x, y) in enumerate(pts):
        a = pts[max(0, i - 1)]; b = pts[min(len(pts) - 1, i + 1)]
        dx, dy = b[0] - a[0], b[1] - a[1]; l = math.hypot(dx, dy) or 1
        nx, ny = -dy / l * width / 2, dx / l * width / 2
        left.append(bm.verts.new((x + nx, y + ny, z))); right.append(bm.verts.new((x - nx, y - ny, z)))
    for i in range(len(pts) - 1): bm.faces.new((left[i], right[i], right[i + 1], left[i + 1]))
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free(); return obj(name, me, m)

def coll(name):
    c = bpy.data.collections.new(name); sc.collection.children.link(c); return c

# ---------------- r8 decals over the apron: tie down paint, oil stains, tyre marks ----------------
def apron_decals():
    """Two images over the apron plate's rectangle at its final pixel grid (9.5 cm): paint (RGBA) and darkening."""
    x0, y0, x1, y1 = L.PLATES["ground_apron"]["rect"]; W, H = L.PLATES["ground_apron"]["px"]
    px = (x1 - x0) / W
    dr = np.random.default_rng(31)
    paint = np.zeros((H, W, 4), np.float32); dark = np.zeros((H, W), np.float32)
    def to_px(x, y): return (x - x0) / px, (y - y0) / px
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32); xx = x0 + (xx + 0.5) * px; yy = y0 + (yy + 0.5) * px
    def seg_mask(p, q, half_w, aa=None):
        aa = aa or px * 0.7
        (ax, ay), (bx, by) = p, q; mxx = (min(ax, bx) - half_w - 1, max(ax, bx) + half_w + 1); myy = (min(ay, by) - half_w - 1, max(ay, by) + half_w + 1)
        c0, r0 = to_px(mxx[0], myy[0]); c1, r1 = to_px(mxx[1], myy[1])
        c0, c1 = max(0, int(c0)), min(W, int(c1) + 1); r0, r1 = max(0, int(r0)), min(H, int(r1) + 1)
        if c1 <= c0 or r1 <= r0: return None
        X = xx[r0:r1, c0:c1]; Y = yy[r0:r1, c0:c1]
        dx, dy = bx - ax, by - ay; L2 = dx * dx + dy * dy
        t = np.clip(((X - ax) * dx + (Y - ay) * dy) / max(L2, 1e-9), 0, 1)
        d = np.hypot(X - (ax + t * dx), Y - (ay + t * dy))
        return (slice(r0, r1), slice(c0, c1)), np.clip((half_w - d) / aa + 0.5, 0, 1)
    def put_paint(mk, col, wear):
        if mk is None: return
        sl, a = mk; a = a * wear(sl)
        P = paint[sl]; old = P[..., 3]
        P[..., :3] = P[..., :3] * (1 - a[..., None]) + np.array(col, np.float32) * a[..., None]; P[..., 3] = np.maximum(old, a)
    wear_noise = dr.uniform(0.75, 1.0, (H // 8 + 2, W // 8 + 2)).astype(np.float32)
    def wear(sl):
        r = np.arange(sl[0].start, sl[0].stop) // 8; c = np.arange(sl[1].start, sl[1].stop) // 8
        return wear_noise[r][:, c] * 0.92
    yellow, white = (0.62, 0.42, 0.05), (0.62, 0.62, 0.60)       # the web's own paint colours (engine.ts)
    for (sx, sy) in L.tiedown_spots():
        (rx0, ry0), (rx1, ry1), (tx, ty) = [(sx + dx, sy + dy) for dx, dy in L.TIEDOWN_RING]
        put_paint(seg_mask((rx0, ry0), (rx1, ry1), 0.075), yellow, wear)          # the T: bar between the wing rings
        put_paint(seg_mask((sx, ry0), (tx, ty + 0.4), 0.075), yellow, wear)       # stem to the tail ring
        for (cx_, cy_) in ((rx0, ry0), (rx1, ry1), (tx, ty)):                     # white ring round each anchor
            for k in range(16):
                a0, a1 = 2 * math.pi * k / 16, 2 * math.pi * (k + 1) / 16
                put_paint(seg_mask((cx_ + 0.40 * math.cos(a0), cy_ + 0.40 * math.sin(a0)), (cx_ + 0.40 * math.cos(a1), cy_ + 0.40 * math.sin(a1)), 0.05), white, wear)
        # oil and fuel stain under the cowling (nose 1.5 to 3 m ahead of the spot), soft and irregular
        for k in range(int(dr.integers(2, 5))):
            ox, oy = sx + dr.normal(0, 0.25), sy + 2.4 + dr.normal(0, 0.35); r = dr.uniform(0.25, 0.75)
            sl_r = (max(0, int((oy - r * 2 - y0) / px)), min(H, int((oy + r * 2 - y0) / px) + 1)); sl_c = (max(0, int((ox - r * 2 - x0) / px)), min(W, int((ox + r * 2 - x0) / px) + 1))
            X = xx[sl_r[0]:sl_r[1], sl_c[0]:sl_c[1]]; Y = yy[sl_r[0]:sl_r[1], sl_c[0]:sl_c[1]]
            d = np.hypot((X - ox) / r, (Y - oy) / (r * dr.uniform(0.7, 1.3)))
            dark[sl_r[0]:sl_r[1], sl_c[0]:sl_c[1]] = np.maximum(dark[sl_r[0]:sl_r[1], sl_c[0]:sl_c[1]], np.clip(1.2 - d, 0, 1) ** 1.5 * dr.uniform(0.18, 0.4))
    # tyre marks: main gear tracks (2.3 m apart) and the nose wheel arcing in from the taxi lane to each spot
    for (sx, sy) in L.tiedown_spots():
        if dr.random() < 0.35: continue
        side = 1 if dr.random() < 0.5 else -1; lane = sy + 18.0
        pts = []
        for k in range(25):
            t = k / 24.0; ang = t * math.pi / 2
            pts.append((sx + side * 14.0 * (1 - math.sin(ang)), sy + 1.0 + (lane - sy - 1.0) * math.cos(ang)))
        for off in (-1.15, 1.15, 0.0):
            prev = None
            for (px_, py_) in pts:
                q = (px_ + off, py_ - (1.6 if off == 0 else 0.0))
                if prev is not None:
                    mk = seg_mask(prev, q, 0.07 if off else 0.05)
                    if mk is not None:
                        sl, a = mk; dark[sl] = np.maximum(dark[sl], a * float(dr.uniform(0.06, 0.13)))
                prev = q
    # general rubber along the apron taxi lane (y about -185) and in front of the hangars
    for (yl, amp) in ((-185.0, 0.07), (-248.0, 0.05)):
        band = np.exp(-((yy - yl) / 3.0) ** 2) * amp
        dark = np.maximum(dark, band * (0.6 + 0.4 * np.sin(xx * 0.37) * np.sin(xx * 0.11 + 1.0) ** 2))
    imgs = {}
    for name, arr in (("paint", paint), ("dark", np.repeat(dark[..., None], 4, 2))):
        if name == "dark": arr[..., 3] = 1.0
        im = bpy.data.images.new("apron_" + name, W, H, alpha=True, float_buffer=True)
        im.colorspace_settings.name = "Non-Color"; im.pixels.foreach_set(arr.astype(np.float32).ravel()); im.pack() if False else None
        imgs[name] = im
    return imgs

def site_decals():
    """Paint and darkening over the drone site plate (final grid, 4.7 cm): gravel spilled past the pad edge, tyre
    tracks from the farm track onto the pad and round a turning loop, bare worn grass at the track mouth."""
    x0, y0, x1, y1 = L.PLATES["ground_site"]["rect"]; W, H = L.PLATES["ground_site"]["px"]; px = (x1 - x0) / W
    dr = np.random.default_rng(47)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32); X = x0 + (xx + 0.5) * px; Y = y0 + (yy + 0.5) * px
    def vnoise(scale, seed):
        g = np.random.default_rng(seed).uniform(0, 1, (int(H * px / scale) + 3, int(W * px / scale) + 3)).astype(np.float32)
        fx = (X - x0) / scale; fy = (Y - y0) / scale; ix = fx.astype(int); iy = fy.astype(int); tx = fx - ix; ty = fy - iy
        tx = tx * tx * (3 - 2 * tx); ty = ty * ty * (3 - 2 * ty)
        a = g[iy, ix]; b = g[iy, ix + 1]; c = g[iy + 1, ix]; d = g[iy + 1, ix + 1]
        return (a * (1 - tx) + b * tx) * (1 - ty) + (c * (1 - tx) + d * tx) * ty
    n1 = vnoise(0.6, 1) * 0.6 + vnoise(0.15, 2) * 0.4; n2 = vnoise(1.5, 3)
    S = L.SITE_PAD; hx, hy = S["w"] / 2, S["d"] / 2
    dx = np.maximum(np.abs(X - S["cx"]) - hx, 0); dy = np.maximum(np.abs(Y - S["cy"]) - hy, 0); dist = np.hypot(dx, dy)
    inside = (np.abs(X - S["cx"]) <= hx) & (np.abs(Y - S["cy"]) <= hy)
    spill = np.clip(1.0 - dist / (0.25 + 0.9 * n2), 0, 1) * np.clip((n1 - 0.35) / 0.2, 0, 1) * (~inside)
    paint = np.zeros((H, W, 4), np.float32); dark = np.zeros((H, W), np.float32)
    gcol = np.array([0.235, 0.225, 0.20], np.float32)            # the pad gravel's mean albedo
    paint[..., :3] = gcol; paint[..., 3] = spill * 0.9
    # bare worn grass and dirt where the track meets the pad
    mouth = np.exp(-(((X - S["cx"]) / 3.5) ** 2 + ((Y - (S["cy"] - hy - 5.0)) / 4.0) ** 2))
    bare = np.clip(mouth * 1.6 - 0.35 + (n1 - 0.5), 0, 1) * (~inside)
    dcol = np.array([0.15, 0.118, 0.082], np.float32)
    a_new = np.maximum(paint[..., 3], bare * 0.85); w_ = np.where(a_new > 0, bare * 0.85 / np.maximum(a_new, 1e-6), 0)[..., None]
    paint[..., :3] = paint[..., :3] * (1 - w_) + dcol * w_; paint[..., 3] = a_new
    # tyre tracks: the two ruts carried onto the pad and round a loop, darker where wheels compacted the gravel
    for off in (-0.85, 0.85):
        pts = [(S["cx"] + off, S["cy"] - hy - 6.0), (S["cx"] + off, S["cy"] - hy + 1.0)] + [(S["cx"] + (4.2 + off * 0.5) * math.sin(a_) + off * math.cos(a_), S["cy"] - hy + 1.0 + (4.2 + off * 0.5) * (1 - math.cos(a_))) for a_ in np.linspace(0, 1.75 * math.pi, 40)]
        for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
            vx, vy = bx - ax, by - ay; L2 = vx * vx + vy * vy + 1e-9
            sl = (slice(max(0, int((min(ay, by) - 1 - y0) / px)), min(H, int((max(ay, by) + 1 - y0) / px) + 1)), slice(max(0, int((min(ax, bx) - 1 - x0) / px)), min(W, int((max(ax, bx) + 1 - x0) / px) + 1)))
            Xs, Ys = X[sl], Y[sl]; t = np.clip(((Xs - ax) * vx + (Ys - ay) * vy) / L2, 0, 1)
            d = np.hypot(Xs - (ax + t * vx), Ys - (ay + t * vy)); m = np.clip((0.22 - d) / 0.06, 0, 1) * (0.55 + 0.45 * n1[sl])
            dark[sl] = np.maximum(dark[sl], m * 0.11)
    imgs = {}
    for name, arr in (("paint", paint), ("dark", np.repeat(dark[..., None], 4, 2))):
        if name == "dark": arr[..., 3] = 1.0
        im = bpy.data.images.new("site_" + name, W, H, alpha=True, float_buffer=True)
        im.colorspace_settings.name = "Non-Color"; im.pixels.foreach_set(arr.astype(np.float32).ravel()); imgs[name] = im
    return imgs

# ================= the ground (build_airport.py build_ground, copied; r8 additions marked) =================
def build_ground():
    grass = mat("grass", rough=0.95, nodes_fn=lambda nt, b: noise_col(nt, b, (0.060, 0.088, 0.030), (0.092, 0.120, 0.044), 0.02, detail=8,
                extra=chain(bands(0, 12.0, 0.10), spots(0.6, 0.45, 0.75, 0.9), fine(3.0, 0.10), fine(14.0, 0.08))))
    rough_g = mat("rough_grass", rough=0.95, nodes_fn=lambda nt, b: noise_col(nt, b, (0.070, 0.085, 0.034), (0.110, 0.115, 0.055), 0.03, detail=8,
                  extra=chain(spots(0.25, 0.4, 0.8, 0.85), fine(2.5, 0.12), fine(12.0, 0.10))))
    crops = [
        mat("wheat", rough=0.95, nodes_fn=lambda nt, b: noise_col(nt, b, (0.20, 0.16, 0.07), (0.28, 0.22, 0.10), 0.01, extra=chain(bands(90, 1.2, 0.25), fine(6.0, 0.10)))),
        mat("corn", rough=0.95, nodes_fn=lambda nt, b: noise_col(nt, b, (0.045, 0.085, 0.022), (0.070, 0.115, 0.032), 0.02, extra=chain(bands(0, 0.9, 0.30), fine(6.0, 0.12)))),
        mat("soy", rough=0.95, nodes_fn=lambda nt, b: noise_col(nt, b, (0.060, 0.100, 0.030), (0.090, 0.130, 0.040), 0.015, extra=chain(bands(90, 0.8, 0.22), fine(6.0, 0.12)))),
        mat("tilled", rough=0.95, nodes_fn=lambda nt, b: noise_col(nt, b, (0.10, 0.075, 0.050), (0.14, 0.105, 0.070), 0.03, extra=chain(bands(0, 1.0, 0.30), fine(8.0, 0.10)))),
        mat("hay", rough=0.95, nodes_fn=lambda nt, b: noise_col(nt, b, (0.13, 0.13, 0.06), (0.17, 0.16, 0.08), 0.02, extra=chain(bands(90, 6.0, 0.12), fine(5.0, 0.10)))),
        mat("pasture", rough=0.95, nodes_fn=lambda nt, b: noise_col(nt, b, (0.070, 0.100, 0.035), (0.100, 0.125, 0.050), 0.008, detail=8, extra=fine(4.0, 0.12))),
    ]
    asphalt = mat("asphalt", rough=0.8, nodes_fn=lambda nt, b: noise_col(nt, b, (0.060, 0.061, 0.064), (0.088, 0.089, 0.092), 0.9, detail=10,
                  extra=spots(0.05, 0.4, 0.75, 0.86)))
    rubber = mat("rubber", rough=0.8, nodes_fn=lambda nt, b: noise_col(nt, b, (0.030, 0.031, 0.033), (0.064, 0.065, 0.068), 0.9, detail=10,
                 extra=chain(bands(90, 3.0, 0.35), spots(0.08, 0.35, 0.7, 0.7))))
    tw_asph = mat("tw_asphalt", rough=0.8, nodes_fn=lambda nt, b: noise_col(nt, b, (0.072, 0.072, 0.074), (0.100, 0.100, 0.102), 0.9, detail=10,
                  extra=spots(0.1, 0.4, 0.75, 0.9)))
    concrete = mat("concrete", rough=0.8, nodes_fn=lambda nt, b: noise_col(nt, b, (0.30, 0.295, 0.28), (0.36, 0.355, 0.34), 3.0, detail=10,
                   extra=chain(bands(0, 7.5, 0.06, sharp=True), bands(90, 7.5, 0.06, sharp=True), spots(0.12, 0.45, 0.75, 0.75))))
    # r8: the apron's own concrete: the same base plus slab joints, a tone per slab, and the decals
    dec = apron_decals()
    def apron_fn(nt, b):
        def joints(nt, tc, col):
            sep = nt.nodes.new("ShaderNodeSeparateXYZ"); nt.links.new(tc.outputs["Object"], sep.inputs[0])
            outs = []
            for ax in (0, 1):
                d = nt.nodes.new("ShaderNodeMath"); d.operation = "PINGPONG"; d.inputs[1].default_value = 3.75
                nt.links.new(sep.outputs[ax], d.inputs[0])                     # distance to the nearest joint (0 at x = 7.5 k)
                j = nt.nodes.new("ShaderNodeMapRange"); j.inputs["From Min"].default_value = 0.0; j.inputs["From Max"].default_value = 0.035
                j.inputs["To Min"].default_value = 0.42; j.inputs["To Max"].default_value = 1.0
                nt.links.new(d.outputs[0], j.inputs["Value"])
                e = nt.nodes.new("ShaderNodeMapRange"); e.inputs["From Min"].default_value = 0.0; e.inputs["From Max"].default_value = 0.12
                e.inputs["To Min"].default_value = 0.93; e.inputs["To Max"].default_value = 1.0
                nt.links.new(d.outputs[0], e.inputs["Value"])
                m1 = nt.nodes.new("ShaderNodeMath"); m1.operation = "MULTIPLY"; nt.links.new(j.outputs[0], m1.inputs[0]); nt.links.new(e.outputs[0], m1.inputs[1])
                outs.append(m1.outputs[0])
            mm = nt.nodes.new("ShaderNodeMath"); mm.operation = "MULTIPLY"; nt.links.new(outs[0], mm.inputs[0]); nt.links.new(outs[1], mm.inputs[1])
            # one tone per slab: white noise on the slab index
            vs = nt.nodes.new("ShaderNodeVectorMath"); vs.operation = "SCALE"; vs.inputs["Scale"].default_value = 1 / 7.5
            nt.links.new(tc.outputs["Object"], vs.inputs[0])
            fl = nt.nodes.new("ShaderNodeVectorMath"); fl.operation = "FLOOR"; nt.links.new(vs.outputs[0], fl.inputs[0])
            wn = nt.nodes.new("ShaderNodeTexWhiteNoise"); wn.noise_dimensions = "3D"; nt.links.new(fl.outputs[0], wn.inputs["Vector"])
            tone = nt.nodes.new("ShaderNodeMapRange"); tone.inputs["To Min"].default_value = 0.955; tone.inputs["To Max"].default_value = 1.045
            nt.links.new(wn.outputs["Value"], tone.inputs["Value"])
            t2 = nt.nodes.new("ShaderNodeMath"); t2.operation = "MULTIPLY"; nt.links.new(mm.outputs[0], t2.inputs[0]); nt.links.new(tone.outputs[0], t2.inputs[1])
            mx = nt.nodes.new("ShaderNodeVectorMath"); mx.operation = "SCALE"
            nt.links.new(col, mx.inputs[0]); nt.links.new(t2.outputs[0], mx.inputs["Scale"])
            return mx.outputs[0]
        # 1.012: brightens the base by the mean the joints and decals take away (measured in the proof, gate G5)
        noise_col(nt, b, (0.30 * 1.012, 0.295 * 1.012, 0.28 * 1.012), (0.36 * 1.012, 0.355 * 1.012, 0.34 * 1.012), 3.0, detail=6,
                  extra=chain(bands(0, 7.5, 0.06, sharp=True), bands(90, 7.5, 0.06, sharp=True), spots(0.12, 0.45, 0.75, 0.75),
                              fine(9.0, 0.05), joints, decal(dec, L.PLATES["ground_apron"]["rect"], None)))
    apron_m = mat("apron_concrete", rough=0.8, nodes_fn=apron_fn)
    gravel = mat("gravel", rough=0.95, nodes_fn=lambda nt, b: noise_col(nt, b, (0.20, 0.19, 0.17), (0.27, 0.26, 0.23), 4.0, detail=10))
    dirt = mat("dirt", rough=0.95, nodes_fn=lambda nt, b: noise_col(nt, b, (0.15, 0.115, 0.08), (0.20, 0.155, 0.11), 0.2))
    road = mat("road", rough=0.85, nodes_fn=lambda nt, b: noise_col(nt, b, (0.050, 0.050, 0.052), (0.075, 0.075, 0.078), 1.2, detail=10))
    water = mat("water", base=(0.020, 0.032, 0.036), rough=0.1)
    roofs = [mat(f"roof{i}", base=c, rough=0.6) for i, c in enumerate(((0.22, 0.22, 0.23), (0.30, 0.10, 0.07), (0.12, 0.13, 0.14), (0.35, 0.34, 0.32)))]
    G = coll("ground")
    rect("base", 0, 0, 2 * OUTER + 200, 2 * OUTER + 200, -0.05, rough_g, coll=G)
    P = 360.0; N = int(OUTER // P) + 2
    jit = {(i, j): (i * P + rng.uniform(-70, 70), j * P + rng.uniform(-70, 70)) for i in range(-N, N + 1) for j in range(-N, N + 1)}
    fence = (X9 - BLAST - 260, -560, XE + 260, 420)
    for i in range(-N, N):
        for j in range(-N, N):
            c = [jit[(i, j)], jit[(i + 1, j)], jit[(i + 1, j + 1)], jit[(i, j + 1)]]
            cx = sum(p[0] for p in c) / 4; cy = sum(p[1] for p in c) / 4
            if fence[0] - 120 < cx < fence[2] + 120 and fence[1] - 120 < cy < fence[3] + 120: continue
            sh = [(cx + (x - cx) * 0.97, cy + (y - cy) * 0.97) for x, y in c]
            u = rng.uniform(0.3, 0.7)
            if rng.random() < 0.5:
                a = (sh[0][0] + (sh[1][0] - sh[0][0]) * u, sh[0][1] + (sh[1][1] - sh[0][1]) * u)
                b = (sh[3][0] + (sh[2][0] - sh[3][0]) * u, sh[3][1] + (sh[2][1] - sh[3][1]) * u)
                parts = [[sh[0], a, b, sh[3]], [a, sh[1], sh[2], b]]
            else:
                a = (sh[0][0] + (sh[3][0] - sh[0][0]) * u, sh[0][1] + (sh[3][1] - sh[0][1]) * u)
                b = (sh[1][0] + (sh[2][0] - sh[1][0]) * u, sh[1][1] + (sh[2][1] - sh[1][1]) * u)
                parts = [[sh[0], sh[1], b, a], [a, b, sh[2], sh[3]]]
            for k, pp in enumerate(parts):
                poly(f"f{i}_{j}_{k}", pp, -0.03, crops[int(rng.integers(0, len(crops)))], G)
    rect("airfield", (fence[0] + fence[2]) / 2, (fence[1] + fence[3]) / 2, fence[2] - fence[0], fence[3] - fence[1], -0.02, grass, coll=G)
    rect("runway", 0, 0, RW_L, RW_W, 0.0, asphalt, coll=G)
    TZ = 2500 * FT
    rect("rubber9", X9 + 150 * FT + TZ / 2, 0, TZ, RW_W * 0.55, 0.002, rubber, coll=G)
    rect("rubber27", THR27 - 150 * FT - TZ / 2, 0, TZ, RW_W * 0.55, 0.002, rubber, coll=G)
    rect("blast", X9 - BLAST / 2, 0, BLAST, RW_W, 0.0, tw_asph, coll=G)
    for k, (x0, x1) in enumerate(((X9 - 30, XE + 30),)):
        rect("taxiway", (x0 + x1) / 2, TW_Y, x1 - x0, TW_W, 0.0, tw_asph, coll=G)
    for k, x in CONN.items():
        rect(f"conn{k}", x, TW_Y / 2, TW_W, abs(TW_Y) - RW_W / 2 + 2, -0.001, tw_asph, coll=G)
        for sgn in (-1, 1):
            for yy, dir_ in ((-RW_W / 2, -1), (TW_Y + TW_W / 2, 1)):
                pts = [(x + sgn * TW_W / 2, yy)] + [(x + sgn * (TW_W / 2 + 18 * (1 - math.sin(t))), yy + dir_ * 18 * (1 - math.cos(t))) for t in np.linspace(0, math.pi / 2, 9)]
                poly(f"fil{k}{sgn}{dir_}", pts, -0.001, tw_asph, G)
    x0, y0, x1, y1 = APRON
    rect("apron", (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y0 - y1, 0.001, apron_m, coll=G)          # r8: apron_concrete
    # r8 fix: today's apron connector sat at z 0, coplanar with the taxiway where they overlap, and the coplanar pair
    # rendered black in today's plates (a 270 m by 8 m black band on taxiway A); it now sits just under the taxiway
    rect("apron_conn", (x0 + x1) / 2, (TW_Y + y0) / 2, x1 - x0 - 120, abs(TW_Y - y0) + 2, -0.0005, concrete, coll=G)
    for i in range(4): rect(f"hpad{i}", x0 + 45 + i * 62, y1 - 30, 52, 40, 0.001, concrete, coll=G)
    rect("thpad", 20.0, -215.0, 150, 70, 0.001, concrete, coll=G)
    rect("lot", -60.0, -320.0, 70, 40, 0.001, road, coll=G)
    strip("access", [(-60, -340), (-60, -420), (-40, -520), (0, -600)], 8, 0.002, road)
    strip("county", [(-OUTER - 100, -610), (-1500, -605), (0, -600), (1500, -615), (OUTER + 100, -640)], 9, 0.003, road)
    for xr in (-3200, 3300):
        strip(f"sect{xr}", [(xr, -OUTER - 100), (xr + 20, -600), (xr - 10, 1500), (xr + 30, OUTER + 100)], 7, 0.003, gravel)
    strip("north_rd", [(-OUTER - 100, 1680), (-1000, 1690), (1200, 1670), (OUTER + 100, 1660)], 7, 0.003, gravel)
    strip("perim", [(fence[0], fence[1]), (fence[2], fence[1]), (fence[2], fence[3]), (fence[0], fence[3]), (fence[0], fence[1])], 4, 0.001, gravel)
    cr = [(-OUTER - 100, 900)]
    for k in range(1, 40):
        x = -OUTER + k * (2 * OUTER / 39); cr.append((x, 900 + 220 * math.sin(x / 900) + 90 * math.sin(x / 260 + 1)))
    strip("creek", cr, 10, 0.004, water)
    bpy.ops.mesh.primitive_circle_add(vertices=64, radius=1, fill_type="NGON", location=(-1900, -1300, 0.004))
    pond = bpy.context.active_object; pond.scale = (80, 55, 1); pond.data.materials.append(water)
    houses = []
    for (hx, hy) in ((-2300, -900), (1900, -1100), (2500, 1300), (-1700, 1500), (-3600, 300), (3900, -300), (600, 2600), (-900, -2400), (2200, -2600)):
        rect(f"yard{hx}", hx + 10, hy, 70, 50, 0.002, gravel, coll=G)
        houses += [(hx, hy, 14, 10, 6, 0), (hx + 30, hy + 8, 24, 14, 9, 1), (hx + 20, hy - 18, 12, 8, 4, 2)]
    for k in range(70):
        tx, ty = 2700 + rng.uniform(0, 1500), 400 + rng.uniform(-900, 700)
        houses.append((tx, ty, rng.uniform(10, 16), rng.uniform(8, 12), rng.uniform(5, 7), int(rng.integers(0, 4))))
    for k in range(6):
        strip(f"town{k}", [(2650, -600 + k * 280), (4300, -600 + k * 280)], 6, 0.003, road)
    TB = coll("ground_blocks")
    for n, (hx, hy, w, d, h, r) in enumerate(houses):
        bpy.ops.mesh.primitive_cube_add(size=1, location=(hx, hy, h / 2), rotation=(0, 0, math.radians(rng.uniform(-4, 4))))
        o = bpy.context.active_object; o.scale = (w, d, h); o.data.materials.append(roofs[r % 4])
        o.users_collection[0].objects.unlink(o); TB.objects.link(o)
    # ---- r8: the drone site: mown grass edge, a two rut farm track from the north gate, a gravel pad ----
    sdec = site_decals(); SR = L.PLATES["ground_site"]["rect"]
    head = mat("headland", rough=0.95, nodes_fn=lambda nt, b: noise_col(nt, b, (0.064, 0.090, 0.032), (0.096, 0.118, 0.046), 0.05, detail=8,
               extra=chain(bands(0, 1.6, 0.08), fine(4.0, 0.10), fine(18.0, 0.10), decal(sdec, SR, None))))
    track_dirt = mat("track_dirt", rough=0.95, nodes_fn=lambda nt, b: noise_col(nt, b, (0.135, 0.105, 0.072), (0.19, 0.15, 0.105), 0.6, detail=10,
                     extra=chain(fine(5.0, 0.12), fine(22.0, 0.10))))
    track_mid = mat("track_mid", rough=0.95, nodes_fn=lambda nt, b: noise_col(nt, b, (0.085, 0.095, 0.040), (0.125, 0.118, 0.058), 0.4, detail=8,
                    extra=chain(fine(6.0, 0.15), fine(25.0, 0.12), decal(sdec, SR, None))))
    def gravel_fn(nt, b):
        noise_col(nt, b, (0.19, 0.18, 0.16), (0.29, 0.275, 0.24), 4.0, detail=5, extra=chain(fine(9.0, 0.18), fine(30.0, 0.12), decal(sdec, SR, None)))
        # stones: a Voronoi pebble pattern darkening the gaps between stones
        tc = [n for n in nt.nodes if n.type == "TEX_COORD"][0]
        vo = nt.nodes.new("ShaderNodeTexVoronoi"); vo.feature = "DISTANCE_TO_EDGE"; vo.inputs["Scale"].default_value = 11.0
        nt.links.new(tc.outputs["Object"], vo.inputs["Vector"])
        mr = nt.nodes.new("ShaderNodeMapRange"); mr.inputs["From Min"].default_value = 0.0; mr.inputs["From Max"].default_value = 0.12
        mr.inputs["To Min"].default_value = 0.72; mr.inputs["To Max"].default_value = 1.04
        nt.links.new(vo.outputs["Distance"], mr.inputs["Value"])
        src = b.inputs["Base Color"].links[0].from_socket
        mx = nt.nodes.new("ShaderNodeVectorMath"); mx.operation = "SCALE"
        nt.links.new(src, mx.inputs[0]); nt.links.new(mr.outputs[0], mx.inputs["Scale"]); nt.links.new(mx.outputs[0], b.inputs["Base Color"])
    pad_gravel = mat("pad_gravel", rough=0.95, nodes_fn=gravel_fn)
    S = L.SITE_PAD
    rect("site_headland", S["cx"], S["cy"], S["w"] + 2 * L.HEADLAND, S["d"] + 2 * L.HEADLAND, 0.0005, head, coll=G)
    strip("track_headland", L.TRACK, L.TRACK_W + 2 * L.HEADLAND, 0.0006, head)
    strip("track", L.TRACK, L.TRACK_W, 0.0015, track_mid)
    for off in (-0.85, 0.85):
        pts = []
        for i, (x, y) in enumerate(L.TRACK):
            a = L.TRACK[max(0, i - 1)]; b = L.TRACK[min(len(L.TRACK) - 1, i + 1)]
            dx, dy = b[0] - a[0], b[1] - a[1]; l = math.hypot(dx, dy)
            pts.append((x - dy / l * off, y + dx / l * off))
        strip(f"rut{off}", pts, 0.55, 0.0025, track_dirt)
    rect("site_pad", S["cx"], S["cy"], S["w"], S["d"], 0.003, pad_gravel, coll=G)
    # a gravel apron where the track meets the pad
    poly("site_pad_mouth", [(S["cx"] - 3.2, S["cy"] - S["d"] / 2 - 4.0), (S["cx"] + 3.2, S["cy"] - S["d"] / 2 - 4.0), (S["cx"] + 5.0, S["cy"] - S["d"] / 2 + 0.1), (S["cx"] - 5.0, S["cy"] - S["d"] / 2 + 0.1)], 0.0028, pad_gravel, G)
    return G, TB

def trees_occluders(path):
    """canopy volumes from trees.json (x, y, r, h), the web's proportions: centre at 0.56 h, half height 0.46 h,
    plus a short trunk. Built from one template with numpy (fast for 4,790 trees)."""
    T = np.array(json.load(open(path)), np.float64)
    bm = bmesh.new(); bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0)
    tv = np.array([v.co[:] for v in bm.verts]); tf = [[v.index for v in f.verts] for f in bm.faces]; bm.free()
    seg = 6; ang = np.arange(seg) * 2 * np.pi / seg
    cv = np.concatenate([np.stack([np.cos(ang) * 0.18, np.sin(ang) * 0.18, np.zeros(seg)], 1), np.stack([np.cos(ang) * 0.14, np.sin(ang) * 0.14, np.ones(seg)], 1)])
    cf = [[k, (k + 1) % seg, seg + (k + 1) % seg, seg + k] for k in range(seg)]
    nv, nc = len(tv), len(cv); V = []; F = []
    for i, (x, y, r, h) in enumerate(T):
        base = i * (nv + nc)
        V.append(tv * np.array([r, r, h * 0.46]) + np.array([x, y, h * 0.56]))
        V.append(cv * np.array([1, 1, h * 0.3]) + np.array([x, y, 0.0]))
        F += [[base + j for j in f] for f in tf] + [[base + nv + j for j in f] for f in cf]
    V = np.concatenate(V)
    me = bpy.data.meshes.new("tree_canopies"); me.from_pydata(V.tolist(), [], F); me.update()
    m = bpy.data.materials.new("tree_occ"); m.use_nodes = True; m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.03, 0.05, 0.02, 1)
    o = obj("tree_canopies", me, m); return o, len(T)

# ---------------- colour gate: today's plates vs the new ones ----------------
def regions(n, half):
    """boolean masks (top row = north) for grass, runway asphalt, taxiway asphalt and apron concrete."""
    c = (np.arange(n) + 0.5) / n * 2 * half - half; X, Y = np.meshgrid(c, -c)
    conn = np.zeros_like(X, bool)
    for x in CONN.values(): conn |= np.abs(X - x) < 40
    asph = (X > -800) & (X < 600) & (np.abs(Y) > 9.5) & (np.abs(Y) < 14.0)
    apc = (X > APRON[0] + 50) & (X < APRON[2] - 70)                 # the apron connector band (black in today's plates)
    twy = (X > -800) & (X < 800) & (np.abs(Y - TW_Y) < 5.0) & ~conn & ~apc
    conc = (X > -455) & (X < -120) & (Y > -255) & (Y < -160)
    grass = (X > -1100) & (X < 1100) & (((Y > 40) & (Y < 140)) | ((Y > 200) & (Y < 380))) & (np.hypot(X - 300, Y - 175) > 70) & ~conn
    return {"grass": grass, "asphalt_runway": asph, "asphalt_taxiway": twy, "concrete_apron": conc}

def load_today(name):
    p = os.path.join(A.today, name + ".webp")
    if not os.path.exists(p): return None
    return PK.png_read(p)          # display values 0..1 (gamma encoded), top row first

def means(img, masks):
    return {k: [round(float(img[..., c][m].mean()), 4) for c in range(3)] for k, m in masks.items() if m.any()}

# ---------------- render ----------------
def render_plate(name, rect_, px, samples):
    x0, y0, x1, y1 = rect_; W, H = px
    cd = bpy.data.cameras.get("platecam") or bpy.data.cameras.new("platecam")
    cam = bpy.data.objects.get("platecam") or obj("platecam", cd)
    sc.camera = cam; cd.type = "ORTHO"; cd.clip_start = 1; cd.clip_end = 600
    cd.ortho_scale = max(x1 - x0, y1 - y0); cam.location = ((x0 + x1) / 2, (y0 + y1) / 2, 400); cam.rotation_euler = (0, 0, 0)
    sc.render.resolution_x, sc.render.resolution_y = W, H; sc.render.resolution_percentage = 100
    sc.render.pixel_aspect_x = sc.render.pixel_aspect_y = 1
    sc.cycles.samples = samples
    exr = os.path.join(A.out, "exr", name + ".exr"); sc.render.filepath = exr
    sc.render.image_settings.file_format = "OPEN_EXR"; sc.render.image_settings.color_depth = "32"; sc.render.image_settings.color_mode = "RGB"
    t0 = time.time(); bpy.ops.render.render(write_still=True); dt = time.time() - t0
    img = bpy.data.images.load(exr); a = np.array(img.pixels[:], np.float32).reshape(img.size[1], img.size[0], 4)[..., :3]
    bpy.data.images.remove(img); a = np.flipud(a)             # top row = north
    enc = np.power(np.clip(a, 0, 1), 1 / 2.2)
    # 16 bit PNG master in the same encoding as today's plates
    im = bpy.data.images.new("_pl", W, H, float_buffer=True, alpha=False); im.colorspace_settings.name = "Non-Color"
    rgba = np.ones((H, W, 4), np.float32); rgba[..., :3] = np.flipud(enc); im.pixels.foreach_set(rgba.ravel())
    s = sc.render.image_settings; s.file_format = "PNG"; s.color_depth = "16"; s.color_mode = "RGB"
    im.save_render(os.path.join(A.out, name + ".png"), scene=sc); bpy.data.images.remove(im)
    s.file_format = "OPEN_EXR"
    return a, enc, dt

def main():
    only = [x for x in A.only.split(",") if x] or ["inner", "outer", "apron", "site"]
    G, TB = build_ground()
    # occluders: the r8 buildings (shadow casters only, never seen) and the tree canopies
    import buildings as B
    M, baked, thin, glass, info, groups = B.build("full", reset=False)
    occ = [o for o in baked + thin if not o.name.startswith("fence")]
    for o in bpy.data.objects:
        if o.name.startswith("fence"): o.hide_render = True
    for o in list(bpy.data.objects):
        if o.type == "LIGHT": bpy.data.objects.remove(o)
    tr, ntrees = trees_occluders(A.trees)
    for o in occ + [tr]: o.visible_camera = False; o.visible_glossy = False
    for o in glass: o.visible_shadow = False
    w = bpy.data.worlds.new("sky"); sc.world = w; w.use_nodes = True
    w.node_tree.nodes["Background"].inputs["Color"].default_value = (1, 1, 1, 1); w.node_tree.nodes["Background"].inputs["Strength"].default_value = 1.0
    sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"; sc.cycles.use_denoising = True; sc.cycles.denoiser = "OPENIMAGEDENOISE"
    sc.render.threads_mode = "FIXED"; sc.render.threads = max(1, A.threads)
    if A.gpu:
        pr = bpy.context.preferences.addons["cycles"].preferences; pr.compute_device_type = "OPTIX"; pr.get_devices()
        for d in pr.devices: d.use = d.type == "OPTIX"
        sc.cycles.device = "GPU"
    sc.cycles.max_bounces = 3; sc.cycles.diffuse_bounces = 2; sc.cycles.glossy_bounces = 0; sc.cycles.transmission_bounces = 0
    sc.view_settings.view_transform = "Standard"; sc.view_settings.look = "None"
    samples = A.samples or (FINAL_SAMPLES if A.stage == "final" else 48)
    rep = {"item": "ground", "stage": A.stage, "scale": A.scale, "samples": samples, "trees": ntrees, "plates": {}, "blender": bpy.app.version_string}
    pj = {"units": "metres; Blender x east, y north; web x = x, web z = -y", "encoding": "gamma 1/2.2 of linear albedo times sky visibility (web decodes pow 2.2); masters EXR linear",
          "orientation": "image top row = north (web v = north / (2 half) + 0.5 with flipY)", "plates": {}}
    outs = {}
    for key in only:
        name = "ground_" + key; P = L.PLATES[name]; W, H = P["px"]
        w_, h_ = max(16, int(round(W * A.scale))), max(16, int(round(H * A.scale)))
        a, enc, dt = render_plate(name, P["rect"], (w_, h_), samples)
        outs[key] = enc
        st = {"px": [w_, h_], "final_px": [W, H], "seconds": round(dt, 1), "nan": int(np.isnan(a).sum()), "mean_lin": [round(float(a[..., c].mean()), 4) for c in range(3)],
              "max_lin": round(float(a.max()), 4), "min_lin": round(float(a.min()), 5)}
        rep["plates"][name] = st
        x0, y0, x1, y1 = P["rect"]
        pj["plates"][name] = {"file": name + ".webp", "master": "exr/" + name + ".exr", "rect_blender": [x0, y0, x1, y1],
                              "rect_web": {"x0": x0, "x1": x1, "z0": -y1, "z1": -y0}, "px": [W, H], "m_per_px": round((x1 - x0) / W, 5)}
        # previews: quarter of the proof, plus 1:1 crops
        PK.png_write(os.path.join(PROOFS, f"{name}_proof.png"), enc[::max(1, h_ // 900 + (1 if h_ > 900 else 0)), ::max(1, w_ // 1600 + (1 if w_ > 1600 else 0))] if max(w_, h_) > 1024 else enc)
        print("PLATE", name, json.dumps(st))
    # ---- colour gate (G5): today's plates against the new ones in the same regions, display values
    g5 = {}
    for key in ("inner", "outer"):
        if key not in outs: continue
        today = load_today("ground_" + key)
        if today is None: g5[key] = "today's plate not found"; continue
        half = INNER if key == "inner" else OUTER
        new = outs[key]
        f = today.shape[0] // new.shape[0]
        if f > 1: today = today[:f * new.shape[0], :f * new.shape[0]].reshape(new.shape[0], f, new.shape[0], f, 3).mean((1, 3))
        mt = regions(today.shape[0], half); mn = regions(new.shape[0], half)
        mT, mN = means(today, mt), means(new, mn)
        g5[key] = {k: {"today": mT[k], "new": mN[k], "max_abs_diff": round(max(abs(a - b) for a, b in zip(mT[k], mN[k])), 4),
                       "ok": max(abs(a - b) for a, b in zip(mT[k], mN[k])) <= 0.03} for k in mT if k in mN}
    # close plates against the inner plate over the same ground (so the distance blend keeps its tone)
    if "inner" in outs:
        inn = outs["inner"]; n = inn.shape[0]
        for key in ("apron", "site"):
            if key not in outs: continue
            x0, y0, x1, y1 = L.PLATES["ground_" + key]["rect"]
            c0 = int((x0 + INNER) / (2 * INNER) * n); c1 = int(math.ceil((x1 + INNER) / (2 * INNER) * n))
            r0 = int((INNER - y1) / (2 * INNER) * n); r1 = int(math.ceil((INNER - y0) / (2 * INNER) * n))
            sub = inn[r0:r1, c0:c1]; cl = outs[key]
            mi = [float(sub[..., c].mean()) for c in range(3)]; mc = [float(cl[..., c].mean()) for c in range(3)]
            g5["close_" + key + "_vs_inner"] = {"inner": [round(x, 4) for x in mi], "close": [round(x, 4) for x in mc],
                                                "max_abs_diff": round(max(abs(a - b) for a, b in zip(mi, mc)), 4), "ok": max(abs(a - b) for a, b in zip(mi, mc)) <= 0.03}
            # concrete only on the apron plate
            if key == "apron":
                H_, W_ = cl.shape[:2]; cx = (np.arange(W_) + 0.5) / W_ * (x1 - x0) + x0; cy = y1 - (np.arange(H_) + 0.5) / H_ * (y1 - y0)
                X, Y = np.meshgrid(cx, cy); m = (X > -455) & (X < -120) & (Y > -255) & (Y < -160)
                mcon = [round(float(cl[..., c][m].mean()), 4) for c in range(3)]
                g5["close_apron_concrete"] = {"close": mcon, "inner_concrete": g5.get("inner", {}).get("concrete_apron", {}).get("new"),
                                              "today_concrete": g5.get("inner", {}).get("concrete_apron", {}).get("today")}
                if g5["close_apron_concrete"]["today_concrete"]:
                    d = max(abs(a - b) for a, b in zip(mcon, g5["close_apron_concrete"]["today_concrete"]))
                    g5["close_apron_concrete"].update({"max_abs_diff_vs_today": round(d, 4), "ok": d <= 0.03})
    rep["colour_gate"] = g5
    rep["colour_ok"] = all(v.get("ok", True) if isinstance(v, dict) and "ok" in v else all(x.get("ok", True) for x in v.values() if isinstance(x, dict))
                           for v in g5.values() if isinstance(v, dict))
    # 1:1 crops of the close plates and an inner plate crop of the apron for the contact sheet
    crops = []
    if "apron" in outs:
        a_ = outs["apron"]; h_, w_ = a_.shape[:2]; cw = min(w_, 960); ch = min(h_, 600)
        # the tie down row by the parked trainers (x -410..-362, y -165)
        x0, y0, x1, y1 = L.PLATES["ground_apron"]["rect"]; cxp = int((-386 - x0) / (x1 - x0) * w_); cyp = int((y1 - (-170)) / (y1 - y0) * h_)
        cxp = min(max(cw // 2, cxp), w_ - cw // 2); cyp = min(max(ch // 2, cyp), h_ - ch // 2)
        crop = a_[cyp - ch // 2: cyp + ch // 2, cxp - cw // 2: cxp + cw // 2]; p = os.path.join(PROOFS, "ground_apron_crop_1to1.png"); PK.png_write(p, crop); crops.append(p)
    if "site" in outs:
        p = os.path.join(PROOFS, "ground_site_full.png"); PK.png_write(p, outs["site"]); crops.append(p)
    if "inner" in outs:
        inn = outs["inner"]; n = inn.shape[0]
        def crop_w(xa, xb, ya, yb):
            c0 = int((xa + INNER) / (2 * INNER) * n); c1 = int((xb + INNER) / (2 * INNER) * n); r0 = int((INNER - yb) / (2 * INNER) * n); r1 = int((INNER - ya) / (2 * INNER) * n)
            return inn[r0:r1, c0:c1]
        p = os.path.join(PROOFS, "ground_inner_crop_buildings.png"); PK.png_write(p, crop_w(-600, 120, -420, -120)); crops.append(p)
        p = os.path.join(PROOFS, "ground_inner_crop_site.png"); PK.png_write(p, crop_w(-260, 100, 400, 760)); crops.append(p)
        today = load_today("ground_inner")
        if today is not None:
            nt_ = today.shape[0]; c0 = int((-600 + INNER) / (2 * INNER) * nt_); c1 = int((120 + INNER) / (2 * INNER) * nt_); r0 = int((INNER + 120) / (2 * INNER) * nt_); r1 = int((INNER + 420) / (2 * INNER) * nt_)
            p = os.path.join(PROOFS, "ground_inner_today_crop_buildings.png"); PK.png_write(p, today[r0:r1, c0:c1]); crops.append(p)
    # 1:1 crops at the final pixel size (the proof plates are quarter size): tie down row, site pad and track
    for nm, rect_, mpp in (("apron_tiedowns", (-420.0, -178.0, -360.0, -150.0), L.PLATES["ground_apron"]["rect"]), ("site_pad", (-104.0, 668.0, -56.0, 716.0), L.PLATES["ground_site"]["rect"])):
        P_ = L.PLATES["ground_" + nm.split("_")[0]]; m_ = (P_["rect"][2] - P_["rect"][0]) / P_["px"][0]
        Wc = int(round((rect_[2] - rect_[0]) / m_)); Hc = int(round((rect_[3] - rect_[1]) / m_))
        a_, enc_, _ = render_plate("crop_" + nm, rect_, (Wc, Hc), samples)
        p = os.path.join(PROOFS, f"ground_{nm}_final_density.png"); PK.png_write(p, enc_); crops.append(p)
        os.remove(os.path.join(A.out, "exr", "crop_" + nm + ".exr")); os.remove(os.path.join(A.out, "crop_" + nm + ".png"))
    rep["proofs"] = [os.path.basename(x) for x in crops] + [f"ground_{k}_proof.png" for k in outs]
    json.dump(pj, open(os.path.join(A.out, "plates.json"), "w"), indent=1)
    rep["plates_json"] = pj
    rep["job"] = {"command": "blender -b --factory-startup --python-exit-code 1 -P r8/ground.py -- --out r8/out/ground --stage final --gpu",
                  "depends_on": "buildings.py geometry (imported, not its outputs); public/airport/trees.json",
                  "estimate_rtx5090_min": 4,
                  "estimate_basis": "(4096^2 + 2048^2 + 4096 x 1280 + 2048^2) x 256 samples = 7.8e9 pixel samples at about 6e9 a minute (plan section 5) = 1.3 min, plus scene build, BVH of 1.5 M tree triangles and the decal images, about 2 min"}
    # G3 for the close plates: texels per screen pixel at their designed cameras (vertical fov, 900 px high)
    tpp = lambda m_per_px, d, fov: round((2 * d * math.tan(math.radians(fov / 2)) / 900) / m_per_px, 3)
    rep["g3"] = {"apron_plate_intro_camera_ground_at_20m_across": tpp(390 / 4096, 20, 36),
                 "apron_plate_intro_camera_ground_at_20m_along_ray": round(tpp(390 / 4096, 20, 36) / math.sin(math.atan2(1.7, 20)), 3),
                 "site_plate_site_view_ground_122m_below": tpp(96 / 2048, 122, 50),
                 "inner_plate_orbit_5000m": tpp(2600 / 4096, 5000, 36),
                 "note": "the apron plate is sized by the plan (9.5 cm); at the intro camera's grazing view the web's world space detail tiles carry the ground within 150 m"}
    rep["seconds"] = round(time.time() - T0, 1)
    C.report(A, "ground", rep); print("DONE", rep["seconds"])

main()
