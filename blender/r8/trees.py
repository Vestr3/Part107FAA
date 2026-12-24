"""Revision 8 row 5: the field trees. Four variants (broad oak, tall ash, scrub, pine), three levels each.

near (under 200 m): branch tubes plus alpha tested spray cards (folded on their spine; flat needle cards on the pine),
     2,700 to 4,600 triangles (budget 9,000; the 350 KB encoded geometry budget sets the card count)
mid  (200 to 800 m): trunk and limbs plus large "chunk" cards, at most 900 triangles
far  (beyond 800 m): a lumpy 116 triangle hull fitted to the mid level's leaf texels, colour and occlusion in its vertex
     colours, normals leaned up and scattered as a crown's leaves are

Every level is built from the same crown and the same leaf area grid, so silhouette and colour agree at the switch.
Self occlusion: a leaf area density grid from the near cards, sky visibility by 48 cosine weighted rays through it
(Beer Lambert, G = 0.5), written to vertex colour "Col" on every level (canopy darker inside).
Leaf atlas: real leaf, needle and twig geometry built here with Blender procedural colour, rendered top down with
Cycles (orthographic, emission passes) into leaves_color (RGBA, sRGB) and leaves_normal (tangent space). Bark tile:
a tiling procedural (4D noise on a torus) rendered the same way. Atlas: 4 rows (oak, ash, scrub, pine) x 4 columns
(3 sprays for near cards, 1 chunk for mid cards).

Frame: Blender metres, z up, origin at the trunk base, object scale 1 (glTF y up). Each object carries extras
ref_height and ref_radius: the web scales an instance by (r / ref_radius, h / ref_height, r / ref_radius) from
trees.json [x, y, r, h]. Outputs (in --out): trees.glb (all 12), trees-lite.glb (mid and far only), leaves_color.png,
leaves_normal.png, leaves_color_512.png, leaves_normal_512.png, bark.png, trees.report.json; proofs in --proofs.

Run: python trees.py -- --out OUT --stage proof|final [--gpu] [--threads N] [--proofs DIR] [--no-proofs]
"""
import bpy, bmesh, sys, os, json, math, time, hashlib
import numpy as np
from mathutils import Vector, Matrix

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import common as C

VARIANTS = ["oak", "ash", "scrub", "pine"]
# true sizes (metres): height, crown radius, crown base, trunk radius at breast height, spray tile size, layers.
# h and R are the glb extras ref_height / ref_radius the web scales each instance by: keep them as they are.
# Round 2 (Dec 24): fewer, larger and denser spray cards (the 350 KB geometry budget is the near cards' vertex count),
# folded along the spray's spine so a card seen edge on still shows leaves; a forked ash; a needle card for the pine.
SPEC = {
    "oak":   dict(h=12.5, R=6.4, zb=2.1, rt=0.34, tile=2.1, layers=3.4, limbs=7, seed=11, clumps=50, clump_r=1.50, cards=560, mid_cards=250, fold=1, mid_scale=0.86),
    "ash":   dict(h=15.0, R=4.9, zb=3.4, rt=0.25, tile=2.0, layers=3.2, limbs=8, seed=23, clumps=40, clump_r=1.35, cards=540, mid_cards=240, fold=1, mid_scale=0.78),
    "scrub": dict(h=5.2,  R=3.1, zb=0.3, rt=0.07, tile=1.25, layers=3.4, limbs=5, seed=37, clumps=38, clump_r=0.85, cards=440, mid_cards=220, fold=1, mid_scale=0.78),
    "pine":  dict(h=16.5, R=3.5, zb=7.4, rt=0.27, tile=1.4, layers=3.8, limbs=0, seed=41, clumps=0, clump_r=1.05, cards=1040, mid_cards=300, fold=0, mid_scale=0.96),
}
NEAR_MAX, MID_MAX, FAR_MAX = 9000, 900, 120
CARD_FOLD = math.radians(28)   # each near card is two quads hinged on the spray's spine (6 vertices), 28 degrees each side
FAR_DIRS = 56                  # far hull: 56 directions -> 108 triangles, plus the 8 triangle trunk prism = 116
# far hull fit, measured in the cloud against the mid level at 800 m (constants, so the PC builds the same geometry)
HULL_PCT = {"oak": 95, "ash": 95, "scrub": 95, "pine": 96}
HULL_FLAT = {"oak": 0.35, "ash": 0.35, "scrub": 0.35, "pine": 0.35}   # far hull normals lean up by this share
HULL_SIDE = {"oak": 0.70, "ash": 0.70, "scrub": 0.70, "pine": 0.45}
HULL_SCATTER = {"oak": 0.5, "ash": 0.5, "scrub": 0.5, "pine": 0.4}
if os.environ.get("TREES_DEV_SCATTER"): HULL_SCATTER = {k: float(os.environ["TREES_DEV_SCATTER"]) for k in VARIANTS}
if os.environ.get("TREES_DEV_FLAT"): HULL_FLAT = {k: float(os.environ["TREES_DEV_FLAT"]) for k in VARIANTS}   # cloud search only
if os.environ.get("TREES_DEV_SIDE"): HULL_SIDE = {k: float(os.environ["TREES_DEV_SIDE"]) for k in VARIANTS}
MID_UP = {"oak": 0.35, "ash": 0.35, "scrub": 0.55, "pine": 0.0}   # mid card shading normals: share pointing up
SWITCH_NM, SWITCH_MF = 200.0, 800.0
PX_PER_M = 1.0 / 0.000722   # web: vertical fov 36 degrees at 900 px tall -> metres per pixel = d * 0.000722
ATLAS = 1024
ATLAS_ALPHA = None           # leaf atlas alpha, row 0 = top (set by build_atlas)

def log(*a): print("[trees]", *a, flush=True)

# ------------------------------------------------------------------------------------------------ small mesh helpers
def new_obj(name, me, mats=(), coll=None):
    o = bpy.data.objects.new(name, me); (coll or bpy.context.scene.collection).objects.link(o)
    for m in mats: o.data.materials.append(m)
    return o

def mesh_from(name, verts, faces, uvs=None, cols=None, normals=None, mat_idx=None, uv_name="UV0"):
    """verts Nx3, faces list of index tuples, uvs per vertex Nx2, cols per vertex Nx4 (linear), normals per vertex."""
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], [tuple(f) for f in faces]); me.update()
    if uvs is not None:
        ul = me.uv_layers.new(name=uv_name); li = np.zeros(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", li)
        ul.data.foreach_set("uv", np.asarray(uvs, np.float32)[li].ravel())
    if cols is not None:
        ca = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT"); ca.data.foreach_set("color", np.asarray(cols, np.float32).ravel())
        me.color_attributes.active_color = ca
    if mat_idx is not None: me.polygons.foreach_set("material_index", np.asarray(mat_idx, np.int32))
    me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
    if normals is not None:
        li = np.zeros(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", li)
        n = np.asarray(normals, np.float64); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        me.normals_split_custom_set([tuple(x) for x in n[li]])
    return me

def frames(P):
    """parallel transport frames along a polyline P (Nx3): tangents, normals, binormals"""
    P = np.asarray(P, float); T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
    a = np.array([0, 0, 1.0]) if abs(T[0][2]) < 0.9 else np.array([1.0, 0, 0])
    N = [np.cross(T[0], a)]; N[0] /= np.linalg.norm(N[0])
    for i in range(1, len(P)):
        n = N[-1] - T[i] * np.dot(N[-1], T[i]); n /= np.linalg.norm(n) + 1e-12; N.append(n)
    N = np.array(N); B = np.cross(T, N); return T, N, B

def tube(P, R, sides, tile=0.5, flare=None):
    """a tapered tube along P with radii R; returns verts, faces, uvs, normals. UV0: bark tile of `tile` metres."""
    P = np.asarray(P, float); R = np.asarray(R, float); T, N, B = frames(P)
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    rep = max(1, int(round(2 * math.pi * R.max() / tile)))
    V, UV, NR, F = [], [], [], []
    for i in range(len(P)):
        for k in range(sides + 1):
            a = 2 * math.pi * k / sides; d = math.cos(a) * N[i] + math.sin(a) * B[i]
            r = R[i] * (1 + (flare(i, a) if flare else 0))
            V.append(P[i] + r * d); NR.append(d); UV.append((rep * k / sides, L[i] / tile))
    for i in range(len(P) - 1):
        for k in range(sides):
            a = i * (sides + 1) + k; b = a + sides + 1
            F.append((a, a + 1, b + 1, b))
    return np.array(V), F, np.array(UV), np.array(NR)

def bezier(p0, p1, p2, n):
    t = np.linspace(0, 1, n)[:, None]; return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t * t * p2

def tri_count(me): return sum(len(p.vertices) - 2 for p in me.polygons)

# ------------------------------------------------------------------------------------------------ materials
def principled(name, base=(0.8, 0.8, 0.8), rough=0.8, metal=0.0, spec=0.5):
    m = bpy.data.materials.new(name); nt = m.node_tree; b = nt.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*base, 1); b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal; b.inputs["Specular IOR Level"].default_value = spec
    return m, nt, b

def emission_mat(name, build):
    """material whose surface is pure emission of build(nt) -> socket (for atlas renders)"""
    m = bpy.data.materials.new(name); nt = m.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial"); em = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(build(nt), em.inputs[0]); nt.links.new(em.outputs[0], out.inputs[0]); return m

# ------------------------------------------------------------------------------------------------ render helpers
def set_view(sc, vt="Khronos PBR Neutral", look="None"):
    try: sc.view_settings.view_transform = vt
    except Exception: sc.view_settings.view_transform = "Standard"
    sc.view_settings.exposure = 0.0; sc.view_settings.gamma = 1.0

def ortho_cam(name, loc, rot, scale):
    cd = bpy.data.cameras.new(name); cd.type = "ORTHO"; cd.ortho_scale = scale; cd.clip_start = 0.01; cd.clip_end = 2000
    c = bpy.data.objects.new(name, cd); bpy.context.scene.collection.objects.link(c); c.location = loc; c.rotation_euler = rot; return c

def persp_cam(name, loc, target, fov_v_deg, aspect):
    cd = bpy.data.cameras.new(name); cd.sensor_fit = "VERTICAL"; cd.angle_y = math.radians(fov_v_deg); cd.clip_start = 0.05; cd.clip_end = 5000
    c = bpy.data.objects.new(name, cd); bpy.context.scene.collection.objects.link(c); c.location = loc
    d = Vector(target) - Vector(loc); c.rotation_euler = d.to_track_quat("-Z", "Y").to_euler(); return c

def render(path, w, h, exr=False, transparent=False):
    sc = bpy.context.scene; sc.render.resolution_x = w; sc.render.resolution_y = h; sc.render.resolution_percentage = 100
    sc.render.film_transparent = transparent; s = sc.render.image_settings
    if exr: s.file_format = "OPEN_EXR"; s.color_depth = "32"; s.color_mode = "RGBA"; s.exr_codec = "ZIP"
    else: s.file_format = "PNG"; s.color_depth = "8"; s.color_mode = "RGBA" if transparent else "RGB"
    sc.render.filepath = path; t = time.time(); bpy.ops.render.render(write_still=True); return time.time() - t

def load_px(path):
    im = bpy.data.images.load(path); a = np.array(im.pixels[:], np.float32).reshape(im.size[1], im.size[0], im.channels)
    bpy.data.images.remove(im); return np.flipud(a)   # row 0 = top

def save_png8(path, a, srgb_encode=False):
    """a: HxWx(3|4) float 0..1, row 0 = top. Written as raw 8 bit (Non-Color) so values are kept exactly."""
    a = np.clip(a, 0, 1).astype(np.float32)
    if srgb_encode:
        c = a[..., :3]; a = a.copy(); a[..., :3] = np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1 / 2.4) - 0.055)
    h, w, c = a.shape
    if c == 3: a = np.concatenate([a, np.ones((h, w, 1), np.float32)], 2)
    img = bpy.data.images.new("_s", w, h, alpha=True, float_buffer=False); img.colorspace_settings.name = "Non-Color"
    img.pixels.foreach_set(np.flipud(a).ravel()); img.filepath_raw = path; img.file_format = "PNG"; img.save(); bpy.data.images.remove(img)

def srgb_to_lin(c): return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
def lin_to_srgb(c): return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(np.maximum(c, 0), 1 / 2.4) - 0.055)

def world_sky(strength=0.045, elev=35.0, rot=140.0):
    w = bpy.context.scene.world; nt = w.node_tree; nt.nodes.clear()
    sky = nt.nodes.new("ShaderNodeTexSky"); sky.sky_type = "MULTIPLE_SCATTERING"
    sky.sun_elevation = math.radians(elev); sky.sun_rotation = math.radians(rot)
    bg = nt.nodes.new("ShaderNodeBackground"); out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(sky.outputs[0], bg.inputs[0]); nt.links.new(bg.outputs[0], out.inputs[0]); bg.inputs[1].default_value = strength

def world_flat(c=(0, 0, 0), s=0.0):
    w = bpy.context.scene.world; nt = w.node_tree; nt.nodes.clear()
    bg = nt.nodes.new("ShaderNodeBackground"); out = nt.nodes.new("ShaderNodeOutputWorld")
    bg.inputs[0].default_value = (*c, 1); bg.inputs[1].default_value = s; nt.links.new(bg.outputs[0], out.inputs[0])

# ================================================================================================ 1. leaf atlas
def leaf_outline(kind, rng):
    """half width profile w(t), t 0 (petiole) .. 1 (tip), and length / width in metres"""
    if kind == "oak":
        L = rng.uniform(0.14, 0.20); W = L * 0.40; lobes = rng.integers(3, 5); ph = rng.uniform(0, 0.3)
        def w(t): return W * np.sin(np.pi * np.clip(t, 0, 1)) ** 0.7 * (0.62 + 0.38 * np.abs(np.cos(np.pi * (lobes * t + ph)))) * (0.5 + 0.5 * np.minimum(1, t * 4))
    elif kind == "ash":
        L = rng.uniform(0.075, 0.10); W = L * 0.29   # lanceolate leaflets; wide enough to keep two texels after the clip
        def w(t): return W * np.sin(np.pi * np.clip(t, 0, 1) ** 0.8) ** 0.8
    elif kind == "scrub":
        L = rng.uniform(0.055, 0.075); W = L * 0.42
        def w(t): return W * np.sin(np.pi * np.clip(t, 0, 1) ** 0.8) ** 0.7
    else:
        # a pine needle as a stroke at least two atlas texels wide (the 1.4 m needle card puts 5.6 mm in a texel), so
        # every needle survives the 0.5 alpha clip as a line instead of melting with its neighbours into a blob
        L = rng.uniform(0.15, 0.21); W = 0.0052
        def w(t): return W * (1 - 0.45 * t ** 1.5)
    return w, L, W

def leaf_geo(kind, rng, n_t=10):
    """one leaf in local space: petiole at origin, along +y, face up (+z). Returns verts, faces, local uvs."""
    w, L, W = leaf_outline(kind, rng)
    ts = np.linspace(0, 1, n_t); fold = rng.uniform(0.15, 0.45); curl = rng.uniform(-0.25, 0.35) * L
    V, UV, F = [], [], []
    for t in ts:
        hw = w(t) if t < 1 else 0.0
        for s in (-1.0, 0.0, 1.0):
            x = s * hw; z = abs(x) * fold + curl * t * t   # a crease along the midrib, the tip curling
            V.append((x, t * L, z)); UV.append((0.5 + 0.5 * s * (hw / max(W, 1e-6)), t))
    for i in range(n_t - 1):
        a = i * 3
        F += [(a, a + 1, a + 4, a + 3), (a + 1, a + 2, a + 5, a + 4)]
    return np.array(V), F, np.array(UV), L

def place(V, M):
    V = np.asarray(V); return V @ np.array(M)[:3, :3].T + np.array(M)[:3, 3]

def rot_to(d, up=(0, 0, 1)):
    """rotation matrix taking +y to direction d with +z leaning toward `up`"""
    d = Vector(d).normalized(); u = Vector(up)
    x = d.cross(u)
    if x.length < 1e-6: x = d.cross(Vector((1, 0, 0)))
    x.normalize(); z = x.cross(d).normalized()
    return Matrix(((x[0], d[0], z[0]), (x[1], d[1], z[1]), (x[2], d[2], z[2])))

class Acc:
    """accumulates geometry with per vertex colour and a per vertex 'kind' (0 leaf, 1 stem) for the atlas scene"""
    def __init__(s): s.V, s.F, s.UV, s.C = [], [], [], []
    def add(s, V, F, UV, col):
        o = sum(len(v) for v in s.V); s.V.append(np.asarray(V)); s.UV.append(np.asarray(UV))
        s.F += [tuple(i + o for i in f) for f in F]; s.C.append(np.tile(np.asarray(col, np.float32), (len(V), 1)))
    def mesh(s, name):
        V = np.concatenate(s.V); UV = np.concatenate(s.UV); Cc = np.concatenate(s.C)
        return mesh_from(name, V, s.F, uvs=UV, cols=Cc)

LEAF_BASE = {   # linear albedo of a healthy leaf top surface per variant
    "oak": (0.050, 0.088, 0.024), "ash": (0.066, 0.110, 0.028), "scrub": (0.044, 0.066, 0.026), "pine": (0.040, 0.066, 0.030)}
STEM_COL = {"oak": (0.075, 0.058, 0.040), "ash": (0.090, 0.075, 0.055), "scrub": (0.070, 0.055, 0.040), "pine": (0.095, 0.060, 0.035)}

def leaf_colour(kind, rng):
    b = np.array(LEAF_BASE[kind]); v = rng.normal(1.0, 0.13); h = rng.normal(0, 0.12)
    c = b * v * np.array([1 + h, 1, 1 - h * 0.5])
    r = rng.random()
    if r < 0.02: c = np.array([0.16, 0.12, 0.03]) * rng.uniform(0.6, 1.0)       # yellowed
    elif r < 0.03: c = np.array([0.10, 0.06, 0.03]) * rng.uniform(0.6, 1.0)      # dry brown
    return np.clip(c, 0.013, 0.8)

def _shoot_dir(td, a, lift=0.0):
    """direction turned by angle a from the in-plane tangent td, with a small lift out of the card plane"""
    return np.array([td[0] * math.cos(a) - td[1] * math.sin(a), td[0] * math.sin(a) + td[1] * math.cos(a), lift])

def _add_leaf(acc_leaf, kind, rng, p, dv, roll=0.35):
    Vl, Fl, UVl, L = leaf_geo(kind, rng, 5 if kind == "pine" else 10)
    M = Matrix.Translation(Vector(p)) @ rot_to(dv).to_4x4() @ Matrix.Rotation(rng.normal(0, roll), 4, "Y")
    acc_leaf.add(place(Vl, M), Fl, UVl, (*leaf_colour(kind, rng), 1))

def build_spray(acc_leaf, acc_stem, kind, rng, origin, size, dense=1.0):
    """one twig spray filling about a size x size square from origin (bottom middle) toward +y in the xy plane.
    Built as a botanist would draw the branchlet: a main twig with side shoots, and per kind
    oak: rosettes of lobed leaves at every shoot tip; ash: pinnate compound leaves in opposite pairs;
    scrub: small alternate leaves packed along every shoot; pine: needle brushes on the outer half of every shoot.
    Leaves overlap in clusters with open gaps between clusters, so the card keeps its shape after the 0.5 alpha clip."""
    o = np.array(origin, float); sc = size; stem_c = STEM_COL[kind]
    ang = rng.normal(0, 0.10); d0 = np.array([math.sin(ang), math.cos(ang), 0.0])
    main = bezier(o, o + d0 * sc * 0.45 + np.array([rng.normal(0, 0.06) * sc, 0, 0]), o + np.array([rng.normal(0, 0.09) * sc, sc * 0.80, 0]), 16)
    V, F, UV, _ = tube(main, np.linspace(0.008, 0.002, 16) * (sc / 1.2) ** 0.5, 5); acc_stem.add(V, F, UV, (*stem_c, 1))
    nb = {"oak": 8, "ash": 8, "scrub": 10, "pine": 9}[kind]
    shoots = []
    for i in range(nb):
        if kind == "ash": t = 0.20 + 0.70 * (i // 2) / max(1, nb // 2 - 1); side = 1 if i % 2 == 0 else -1   # opposite pairs
        else: t = 0.16 + 0.76 * i / max(1, nb - 1) + rng.normal(0, 0.025); side = 1 if i % 2 == 0 else -1
        t = min(0.95, max(0.1, t)); k = int(t * 15); p = main[k]
        tang = main[min(15, k + 1)] - main[max(0, k - 1)]; tang /= np.linalg.norm(tang)
        a = side * ({"oak": rng.uniform(0.55, 1.05), "ash": rng.uniform(0.85, 1.05), "scrub": rng.uniform(0.6, 1.15), "pine": rng.uniform(0.45, 0.85)}[kind])
        dd = _shoot_dir(tang, a)
        ln = sc * rng.uniform(0.27, 0.38) * (1.18 - 0.55 * t)
        e = p + dd * ln + np.array([0, 0, rng.normal(0, 0.02)])
        sh = bezier(p, (p + e) / 2 + np.array([0, ln * 0.10, 0]), e, 7)
        V, F, UV, _ = tube(sh, np.linspace(0.0032, 0.0012, 7) * (sc / 1.2) ** 0.5, 4); acc_stem.add(V, F, UV, (*stem_c, 1))
        shoots.append(sh)
    shoots.append(main[7:])
    # second order shoots: two or three short ones on every shoot (oak, scrub), each ending in its own leaf cluster
    if kind in ("oak", "scrub"):
        for sh in list(shoots):
            n = len(sh); td0 = sh[-1] - sh[0]; ls = np.linalg.norm(td0); td0 /= ls + 1e-9
            for j in range(int(rng.integers(2, 4))):
                q = rng.uniform(0.3, 0.8); idx = min(n - 2, int(q * (n - 1))); p = sh[idx]
                e = p + _shoot_dir(td0, (1 if j % 2 else -1) * rng.uniform(0.6, 1.0)) * ls * rng.uniform(0.35, 0.5)
                s2 = bezier(p, (p + e) / 2 + np.array([0, 0, 0.005]), e, 4)
                V, F, UV, _ = tube(s2, np.linspace(0.0018, 0.0009, 4), 3); acc_stem.add(V, F, UV, (*stem_c, 1)); shoots.append(s2)
    elif kind == "pine":
        shoots = [sh[:max(3, int(len(sh) * 0.75))] for sh in shoots]   # short shoots: the brush covers each one
    for sh in shoots:
        n = len(sh); tip = sh[-1]; td = sh[-1] - sh[-2]; td /= np.linalg.norm(td) + 1e-9
        if kind == "oak":
            # a rosette at the tip (oak leaves crowd at the end of each year's shoot) and a few along the shoot
            nr = int(rng.integers(6, 9) * dense + 0.5)
            for j in range(nr):
                a = -1.45 + 2.9 * (j + rng.uniform(0.2, 0.8)) / nr
                _add_leaf(acc_leaf, kind, rng, tip, _shoot_dir(td, a, rng.normal(0.08, 0.2)), 0.45)
            for j in range(int(rng.integers(2, 5) * dense + 0.5)):
                q = rng.uniform(0.25, 0.8); idx = min(n - 2, int(q * (n - 1))); p = sh[idx]
                sd = 1 if j % 2 else -1
                _add_leaf(acc_leaf, kind, rng, p, _shoot_dir(td, sd * rng.uniform(0.6, 1.2), rng.normal(0.1, 0.2)), 0.45)
        elif kind == "ash":
            # opposite pairs of pinnate leaves along the shoot plus one at its tip; each leaf 3 or 4 leaflet pairs
            pts = [(sh[min(n - 1, int(q * (n - 1)))], sd) for q in (0.3, 0.55, 0.8) for sd in (-1, 1)] + [(tip, 0)]
            for p, sd in pts:
                dv = _shoot_dir(td, sd * rng.uniform(0.75, 1.05), rng.normal(0.05, 0.15)); dv /= np.linalg.norm(dv)
                rl = rng.uniform(0.22, 0.30) * (1.0 if sd else 1.1); e = p + dv * rl
                rach = bezier(p, (p + e) / 2 + np.array([0, 0, 0.012]), e, 5)
                Vr, Fr, UVr, _ = tube(rach, np.linspace(0.0016, 0.0008, 5), 3); acc_stem.add(Vr, Fr, UVr, (0.07, 0.085, 0.03, 1))
                npair = int(rng.integers(3, 5)); rd = rach[-1] - rach[0]; rd /= np.linalg.norm(rd)
                for q in range(npair + 1):
                    tt = 0.22 + 0.78 * q / npair; pq = rach[0] + (rach[-1] - rach[0]) * tt
                    for s2 in ((-1, 1) if q < npair else (0,)):
                        ld = _shoot_dir(rd, s2 * rng.uniform(1.0, 1.25), rng.normal(0.05, 0.15))
                        _add_leaf(acc_leaf, kind, rng, pq, ld, 0.3)
        elif kind == "scrub":
            for j in range(int(rng.integers(16, 22) * dense + 0.5)):
                q = rng.uniform(0.1, 1.0); idx = min(n - 2, int(q * (n - 1))); p = sh[idx]
                tdj = sh[idx + 1] - sh[idx]; tdj /= np.linalg.norm(tdj) + 1e-9
                _add_leaf(acc_leaf, kind, rng, p, _shoot_dir(tdj, (1 if j % 2 else -1) * rng.uniform(0.5, 1.1), rng.normal(0.1, 0.25)), 0.5)
            for j in range(3): _add_leaf(acc_leaf, kind, rng, tip, _shoot_dir(td, -0.6 + 0.6 * j, 0.1), 0.4)
        else:
            # needle brushes: fascicles along the outer part of the shoot, needles fanned in the card plane (a needle
            # pointing at the camera would render as a dot), and a forward tuft at the tip
            nf = int(rng.integers(64, 76) * dense + 0.5)
            for j in range(nf):
                q = rng.uniform(0.25, 1.0) ** 0.6; idx = min(n - 2, int(q * (n - 1))); p = sh[idx]
                tdj = sh[idx + 1] - sh[idx]; tdj /= np.linalg.norm(tdj) + 1e-9
                a = (1 if j % 2 else -1) * rng.uniform(0.25, 0.95)   # needles sweep forward along the shoot
                _add_leaf(acc_leaf, kind, rng, p, _shoot_dir(tdj, a, rng.normal(0.05, 0.12)), 0.2)
            for j in range(24):
                _add_leaf(acc_leaf, kind, rng, tip, _shoot_dir(td, rng.uniform(-0.75, 0.75), rng.normal(0.05, 0.1)), 0.2)

def leaf_material(kind_normal=False):
    """atlas render material for leaves: emission of albedo (vertex colour with veins and a lighter base),
    or of the tangent space normal (bump of the veins on the geometry normal)."""
    def build(nt):
        uv = nt.nodes.new("ShaderNodeUVMap"); uv.uv_map = "UV0"
        sep = nt.nodes.new("ShaderNodeSeparateXYZ"); nt.links.new(uv.outputs[0], sep.inputs[0])
        # veins: midrib |u - 0.5| small, laterals from a wave along v + |u - 0.5|
        mid = nt.nodes.new("ShaderNodeMath"); mid.operation = "SUBTRACT"; mid.inputs[1].default_value = 0.5; nt.links.new(sep.outputs[0], mid.inputs[0])
        ab = nt.nodes.new("ShaderNodeMath"); ab.operation = "ABSOLUTE"; nt.links.new(mid.outputs[0], ab.inputs[0])
        rib = nt.nodes.new("ShaderNodeMapRange"); rib.inputs[1].default_value = 0.0; rib.inputs[2].default_value = 0.05
        rib.inputs[3].default_value = 1.0; rib.inputs[4].default_value = 0.0; nt.links.new(ab.outputs[0], rib.inputs[0])
        lat = nt.nodes.new("ShaderNodeMath"); lat.operation = "MULTIPLY_ADD"; lat.inputs[1].default_value = 0.9
        nt.links.new(ab.outputs[0], lat.inputs[0]); nt.links.new(sep.outputs[1], lat.inputs[2])
        sn = nt.nodes.new("ShaderNodeMath"); sn.operation = "MULTIPLY"; sn.inputs[1].default_value = 7 * 2 * math.pi; nt.links.new(lat.outputs[0], sn.inputs[0])
        sin = nt.nodes.new("ShaderNodeMath"); sin.operation = "SINE"; nt.links.new(sn.outputs[0], sin.inputs[0])
        pw = nt.nodes.new("ShaderNodeMath"); pw.operation = "POWER"; pw.inputs[1].default_value = 24
        ab2 = nt.nodes.new("ShaderNodeMath"); ab2.operation = "ABSOLUTE"; nt.links.new(sin.outputs[0], ab2.inputs[0]); nt.links.new(ab2.outputs[0], pw.inputs[0])
        vein = nt.nodes.new("ShaderNodeMath"); vein.operation = "MAXIMUM"; nt.links.new(rib.outputs[0], vein.inputs[0]); nt.links.new(pw.outputs[0], vein.inputs[1])
        # fine mottling
        nz = nt.nodes.new("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value = 180; nz.inputs["Detail"].default_value = 4
        if kind_normal:
            geo = nt.nodes.new("ShaderNodeNewGeometry")
            h = nt.nodes.new("ShaderNodeMath"); h.operation = "MULTIPLY_ADD"; h.inputs[1].default_value = -1.0; h.inputs[2].default_value = 1.0
            nt.links.new(vein.outputs[0], h.inputs[0])
            hh = nt.nodes.new("ShaderNodeMath"); hh.operation = "MULTIPLY_ADD"; hh.inputs[1].default_value = 0.15; nt.links.new(nz.outputs[0], hh.inputs[0]); nt.links.new(h.outputs[0], hh.inputs[2])
            bump = nt.nodes.new("ShaderNodeBump"); bump.inputs["Strength"].default_value = 0.35; bump.inputs["Distance"].default_value = 0.0006
            nt.links.new(hh.outputs[0], bump.inputs["Height"]); nt.links.new(geo.outputs["Normal"], bump.inputs["Normal"])
            # world normal (camera looks down -z, image x = +x, image y = +y): encode 0.5 + 0.5 n, flipped to face up
            dp = nt.nodes.new("ShaderNodeVectorMath"); dp.operation = "MULTIPLY_ADD"
            dp.inputs[1].default_value = (0.5, 0.5, 0.5); dp.inputs[2].default_value = (0.5, 0.5, 0.5)
            flip = nt.nodes.new("ShaderNodeVectorMath"); flip.operation = "MULTIPLY"
            # face the camera: if the normal points away (z < 0) flip it, as a two sided leaf seen from above
            sepn = nt.nodes.new("ShaderNodeSeparateXYZ"); nt.links.new(bump.outputs[0], sepn.inputs[0])
            sg = nt.nodes.new("ShaderNodeMath"); sg.operation = "SIGN"; nt.links.new(sepn.outputs[2], sg.inputs[0])
            cmb = nt.nodes.new("ShaderNodeCombineXYZ"); [nt.links.new(sg.outputs[0], cmb.inputs[i]) for i in range(3)]
            nt.links.new(bump.outputs[0], flip.inputs[0]); nt.links.new(cmb.outputs[0], flip.inputs[1])
            nt.links.new(flip.outputs[0], dp.inputs[0]); return dp.outputs[0]
        att = nt.nodes.new("ShaderNodeVertexColor"); att.layer_name = "Col"
        m1 = nt.nodes.new("ShaderNodeMix"); m1.data_type = "RGBA"; m1.blend_type = "MULTIPLY"
        m1.inputs["Factor"].default_value = 1.0; nt.links.new(att.outputs[0], m1.inputs["A"])
        vr = nt.nodes.new("ShaderNodeMapRange"); vr.inputs[3].default_value = 1.0; vr.inputs[4].default_value = 1.55; nt.links.new(vein.outputs[0], vr.inputs[0])
        mr = nt.nodes.new("ShaderNodeMapRange"); mr.inputs[3].default_value = 0.86; mr.inputs[4].default_value = 1.14; nt.links.new(nz.outputs[0], mr.inputs[0])
        mm = nt.nodes.new("ShaderNodeMath"); mm.operation = "MULTIPLY"; nt.links.new(vr.outputs[0], mm.inputs[0]); nt.links.new(mr.outputs[0], mm.inputs[1])
        # petiole end a little lighter, tip a little darker
        tv = nt.nodes.new("ShaderNodeMapRange"); tv.inputs[3].default_value = 1.08; tv.inputs[4].default_value = 0.92; nt.links.new(sep.outputs[1], tv.inputs[0])
        m3 = nt.nodes.new("ShaderNodeMath"); m3.operation = "MULTIPLY"; nt.links.new(mm.outputs[0], m3.inputs[0]); nt.links.new(tv.outputs[0], m3.inputs[1])
        cm = nt.nodes.new("ShaderNodeCombineColor"); [nt.links.new(m3.outputs[0], cm.inputs[i]) for i in range(3)]
        nt.links.new(cm.outputs[0], m1.inputs["B"]); return m1.outputs[2]
    return build

def stem_material(normal=False):
    def build(nt):
        if normal:
            geo = nt.nodes.new("ShaderNodeNewGeometry")
            dp = nt.nodes.new("ShaderNodeVectorMath"); dp.operation = "MULTIPLY_ADD"
            dp.inputs[1].default_value = (0.5, 0.5, 0.5); dp.inputs[2].default_value = (0.5, 0.5, 0.5)
            nt.links.new(geo.outputs["Normal"], dp.inputs[0]); return dp.outputs[0]
        att = nt.nodes.new("ShaderNodeVertexColor"); att.layer_name = "Col"; return att.outputs[0]
    return build

def build_atlas(A, out_dir):
    """4 x 4 cells of 256 px (at 1024): row = variant, columns 0..2 sprays (near cards), column 3 chunk (mid cards).
    Returns per variant: mean linear albedo of covered texels and coverage per column."""
    sc = C.reset(); C.device(A, 32); set_view(sc, "Standard"); world_flat((0, 0, 0), 0)
    sc.cycles.samples = 64 if A.stage == "proof" else 256; sc.cycles.use_denoising = False
    sc.cycles.max_bounces = 0; sc.cycles.transparent_max_bounces = 0
    sc.cycles.filter_width = 1.2
    cell = 1.0   # world units per cell; each cell content is scaled from its true size into it
    meta = {}
    leaf_c = emission_mat("leafC", leaf_material(False)); leaf_n = emission_mat("leafN", leaf_material(True))
    stem_c = emission_mat("stemC", stem_material(False)); stem_n = emission_mat("stemN", stem_material(True))
    objs_leaf, objs_stem = [], []; fits = []
    for r, kind in enumerate(VARIANTS):
        S = SPEC[kind]; rng = np.random.default_rng(1000 + S["seed"])
        for col in range(4):
            al, ast = Acc(), Acc()
            cx, cy = (col + 0.5) * cell, (3 - r + 0.5) * cell   # image row 0 = top = oak
            if col < 3:
                true = S["tile"]; k = cell / true * 0.98
                build_spray(al, ast, kind, rng, (0, -true * 0.49, 0), true * 0.98, dense=1.0)
            else:
                true = S["chunk"]; k = cell / true * 0.98
                # a chunk of canopy as the mid level sees it from 200 to 800 m: sprays at true scale radiating from a
                # centre, two deep, so the chunk is a dense mass with a ragged leafy edge (coverage about 0.6)
                n = {"oak": 22, "ash": 22, "scrub": 24, "pine": 22}[kind]; ssz = S["tile"] * 0.62
                for j in range(n):
                    a = 6.2832 * j / n + rng.normal(0, 0.18); rr = true * (0.02 + 0.10 * rng.random())
                    rot = a - math.pi / 2 + rng.normal(0, 0.25) + (math.pi if j % 3 == 0 else 0)   # outward, every third one inward over the centre
                    if kind == "pine":   # needle sprays crossing at random (radiating ones read as one big star from afar)
                        rr = true * 0.16 * math.sqrt(rng.random()); rot = rng.uniform(0, 6.2832)
                    p0 = np.array([math.cos(a) * rr, math.sin(a) * rr, 0])
                    al2, as2 = Acc(), Acc(); build_spray(al2, as2, kind, rng, (0, 0, 0), ssz * rng.uniform(0.85, 1.1), dense=1.0)
                    M = Matrix.Translation(Vector(p0)) @ Matrix.Rotation(rot, 4, "Z")
                    for src, dst in ((al2, al), (as2, ast)):
                        o = sum(len(v) for v in dst.V)
                        Vs = place(np.concatenate(src.V), M) + np.array([0, 0, j * 0.002]); dst.V.append(Vs); dst.UV.append(np.concatenate(src.UV))
                        dst.F += [tuple(i + o for i in f) for f in src.F]; dst.C.append(np.concatenate(src.C))
            # fit the cell: scale the content so its bounds fill 94 percent of the cell, record the true size it stands for
            allv = np.concatenate(al.V + ast.V); lo, hi = allv[:, :2].min(0), allv[:, :2].max(0); ext = float((hi - lo).max())
            k = cell * 0.94 / ext; ctr = (lo + hi) / 2
            fits.append((kind, col, cell / k, float(0.5 + (0.0 - ctr[1]) * k / cell) if col < 3 else 0.5))
            for acc, lst, nm in ((al, objs_leaf, "L"), (ast, objs_stem, "S")):
                if not acc.V: continue
                me = acc.mesh(f"atlas_{kind}_{col}_{nm}")
                o = new_obj(me.name, me); o.scale = (k, k, k); o.location = (cx - ctr[0] * k, cy - ctr[1] * k, 0); lst.append(o)
    for o in objs_leaf: o.data.materials.append(leaf_c)
    for o in objs_stem: o.data.materials.append(stem_c)
    cam = ortho_cam("atlascam", (2.0, 2.0, 10.0), (0, 0, 0), 4.0); sc.camera = cam
    exr_c = os.path.join(out_dir, "exr", "leaves_color.exr"); render(exr_c, ATLAS, ATLAS, exr=True, transparent=True)
    for o in objs_leaf: o.data.materials[0] = leaf_n
    for o in objs_stem: o.data.materials[0] = stem_n
    exr_n = os.path.join(out_dir, "exr", "leaves_normal.exr"); render(exr_n, ATLAS, ATLAS, exr=True, transparent=True)
    col = load_px(exr_c); nrm = load_px(exr_n)
    alpha = np.clip(col[..., 3], 0, 1)
    # unpremultiply (Cycles writes premultiplied alpha into EXR), then bleed colour into empty texels so mips do not halo
    rgb = col[..., :3] / np.maximum(alpha[..., None], 1e-4); n3 = nrm[..., :3] / np.maximum(alpha[..., None], 1e-4)
    rgb[alpha < 0.02] = 0; n3[alpha < 0.02] = 0
    rgb, n3 = bleed(rgb, n3, alpha)
    n3 = n3 * 2 - 1; n3[..., 2] = np.maximum(n3[..., 2], 0.05); n3 /= np.linalg.norm(n3, axis=2, keepdims=True) + 1e-9; n3 = n3 * 0.5 + 0.5
    cs = ATLAS // 4
    for r, kind in enumerate(VARIANTS):
        m = {}
        for c in range(4):
            a = alpha[r * cs:(r + 1) * cs, c * cs:(c + 1) * cs]; cc = rgb[r * cs:(r + 1) * cs, c * cs:(c + 1) * cs]
            f = [x for x in fits if x[0] == kind and x[1] == c][0]
            m[c] = dict(coverage=float(a.mean()), mean_lin=[float(x) for x in (cc * a[..., None]).sum((0, 1)) / max(1e-6, a.sum())],
                        true_m=round(f[2], 4), base_v=round(f[3], 4))
        meta[kind] = m
    global ATLAS_ALPHA; ATLAS_ALPHA = alpha.copy()
    rgba = np.concatenate([rgb, alpha[..., None]], 2)
    save_png8(os.path.join(out_dir, "leaves_color.png"), rgba, srgb_encode=True)
    save_png8(os.path.join(out_dir, "leaves_normal.png"), n3)
    # lite: 512 by a 2 x 2 box filter (alpha kept as coverage, colour already bled)
    def half(a): return a.reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2, -1).mean((1, 3))
    save_png8(os.path.join(out_dir, "leaves_color_512.png"), half(rgba), srgb_encode=True)
    h = half(n3) * 2 - 1; h /= np.linalg.norm(h, axis=2, keepdims=True) + 1e-9
    save_png8(os.path.join(out_dir, "leaves_normal_512.png"), h * 0.5 + 0.5)
    return meta

def bleed(rgb, n3, alpha, iters=24):
    """push covered colour outward into empty texels (a dilation), so filtered lookups at leaf edges stay leaf coloured"""
    m = (alpha >= 0.02).astype(np.float32); c = rgb.copy(); n = n3.copy()
    for _ in range(iters):
        acc = np.zeros_like(c); accn = np.zeros_like(n); w = np.zeros(m.shape, np.float32)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)):
            mm = np.roll(np.roll(m, dy, 0), dx, 1); acc += np.roll(np.roll(c, dy, 0), dx, 1) * mm[..., None]
            accn += np.roll(np.roll(n, dy, 0), dx, 1) * mm[..., None]; w += mm
        new = (m == 0) & (w > 0)
        c[new] = acc[new] / w[new][:, None]; n[new] = accn[new] / w[new][:, None]; m[new] = 1
    rest = m == 0
    if rest.any():
        c[rest] = c[~rest].mean(0); n[rest] = (0.5, 0.5, 1.0)
    return c, n

def build_bark(A, out_dir, res=256):
    """tiling bark: furrowed ridges from 4D noise and voronoi on a torus (u, v each wrap), rendered as emission"""
    sc = C.reset(); C.device(A, 16); set_view(sc, "Standard"); world_flat((0, 0, 0), 0)
    sc.cycles.samples = 16; sc.cycles.use_denoising = False; sc.cycles.max_bounces = 0
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0.5, 0.5, 0)); p = bpy.context.object
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord"); sep = nt.nodes.new("ShaderNodeSeparateXYZ"); nt.links.new(tc.outputs["Generated"], sep.inputs[0])
        def trig(sock, op, k):
            m = nt.nodes.new("ShaderNodeMath"); m.operation = "MULTIPLY"; m.inputs[1].default_value = 2 * math.pi; nt.links.new(sock, m.inputs[0])
            f = nt.nodes.new("ShaderNodeMath"); f.operation = op; nt.links.new(m.outputs[0], f.inputs[0])
            s = nt.nodes.new("ShaderNodeMath"); s.operation = "MULTIPLY"; s.inputs[1].default_value = k; nt.links.new(f.outputs[0], s.inputs[0]); return s.outputs[0]
        ru, rv = 0.55, 1.6   # torus radii: furrows run along v (up the trunk), stretched 3:1
        cu, su = trig(sep.outputs[0], "COSINE", ru), trig(sep.outputs[0], "SINE", ru)
        cv, sv = trig(sep.outputs[1], "COSINE", rv), trig(sep.outputs[1], "SINE", rv)
        vec = nt.nodes.new("ShaderNodeCombineXYZ"); nt.links.new(cu, vec.inputs[0]); nt.links.new(su, vec.inputs[1]); nt.links.new(cv, vec.inputs[2])
        vo = nt.nodes.new("ShaderNodeTexVoronoi"); vo.voronoi_dimensions = "4D"; vo.feature = "DISTANCE_TO_EDGE"
        vo.inputs["Scale"].default_value = 2.2; nt.links.new(vec.outputs[0], vo.inputs["Vector"]); nt.links.new(sv, vo.inputs["W"])
        nz = nt.nodes.new("ShaderNodeTexNoise"); nz.noise_dimensions = "4D"; nz.inputs["Scale"].default_value = 3.0; nz.inputs["Detail"].default_value = 8
        nz.inputs["Roughness"].default_value = 0.62; nt.links.new(vec.outputs[0], nz.inputs["Vector"]); nt.links.new(sv, nz.inputs["W"])
        ridge = nt.nodes.new("ShaderNodeMapRange"); ridge.inputs[1].default_value = 0.0; ridge.inputs[2].default_value = 0.16
        nt.links.new(vo.outputs["Distance"], ridge.inputs[0])
        mix = nt.nodes.new("ShaderNodeMath"); mix.operation = "MULTIPLY"; nt.links.new(ridge.outputs[0], mix.inputs[0])
        nr = nt.nodes.new("ShaderNodeMapRange"); nr.inputs[3].default_value = 0.6; nr.inputs[4].default_value = 1.25; nt.links.new(nz.outputs[0], nr.inputs[0]); nt.links.new(nr.outputs[0], mix.inputs[1])
        ramp = nt.nodes.new("ShaderNodeValToRGB"); el = ramp.color_ramp.elements
        el[0].position = 0.0; el[0].color = (0.020, 0.016, 0.013, 1); el[1].position = 1.0; el[1].color = (0.135, 0.118, 0.100, 1)
        e2 = el.new(0.45); e2.color = (0.058, 0.048, 0.039, 1)
        nt.links.new(mix.outputs[0], ramp.inputs[0]); return ramp.outputs[0]
    p.data.materials.append(emission_mat("barkE", build))
    cam = ortho_cam("barkcam", (0.5, 0.5, 5), (0, 0, 0), 1.0); sc.camera = cam
    exr = os.path.join(out_dir, "exr", "bark.exr"); render(exr, res, res, exr=True)
    a = load_px(exr)[..., :3]
    save_png8(os.path.join(out_dir, "bark.png"), a, srgb_encode=True)
    seam = float(max(np.abs(lin_to_srgb(a[0]) - lin_to_srgb(a[-1])).mean(), np.abs(lin_to_srgb(a[:, 0]) - lin_to_srgb(a[:, -1])).mean()) * 255)
    edge_mean = float(max(np.abs(lin_to_srgb(a[0]).mean(0) - lin_to_srgb(a[-1]).mean(0)).max(), np.abs(lin_to_srgb(a[:, 0]).mean(0) - lin_to_srgb(a[:, -1]).mean(0)).max()) * 255)
    inner = float(np.abs(np.diff(lin_to_srgb(a), axis=0)).mean() * 255)
    return dict(mean_lin=[float(x) for x in a.reshape(-1, 3).mean(0)], edge_step_255=seam, inner_step_255=inner, edge_mean_diff_255=edge_mean)

# ================================================================================================ 2. the trees
class Crown:
    """crown envelope: a lumpy superellipsoid (pine: a rounded cone), with a point test and a radius per direction"""
    def __init__(s, kind, S, rng):
        s.kind = kind; s.zb, s.zt, s.R = S["zb"], S["h"], S["R"]
        s.c = np.array([0, 0, (s.zb + s.zt) / 2]); s.rz = (s.zt - s.zb) / 2
        n = {"oak": 10, "ash": 9, "scrub": 12, "pine": 12}[kind]
        d = rng.normal(size=(n, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True); s.bd = d
        s.ba = rng.uniform(0.5, 1.0, n) * {"oak": 0.26, "ash": 0.30, "scrub": 0.28, "pine": 0.16}[kind]
        s.lean = rng.normal(0, 0.03, 2)
    def shape(s, d):
        """radius multiplier for unit direction(s) d (in normalized crown space)"""
        d = np.atleast_2d(d); w = np.exp(-(1 - d @ s.bd.T) * 5.0)
        lump = 1 + (w * s.ba).sum(1) - (s.ba.sum() * 0.12)
        z = d[:, 2]
        if s.kind == "oak": prof = np.where(z < 0, 1 - 0.10 * z * z, 1 - 0.10 * z * z)          # broad dome
        elif s.kind == "ash": prof = 1 + 0.08 * z - 0.06 * z * z                                   # egg, wider above the middle
        elif s.kind == "scrub": prof = np.where(z < 0, 1 - 0.15 * z * z, 1.0)
        else: prof = np.clip(1.0 - 0.42 * np.maximum(z, 0) ** 1.2 + 0.1 * np.minimum(z, 0), 0.2, 1.2)   # cone toward the top
        return lump * prof
    def norm_coords(s, p):
        p = np.atleast_2d(p) - s.c; p = p.copy(); p[:, :2] -= s.lean * (p[:, 2:3] + s.rz)
        return p / np.array([s.R, s.R, s.rz])
    def rho(s, p):
        q = s.norm_coords(p); r = np.linalg.norm(q, axis=1); d = q / (r[:, None] + 1e-9)
        return r / s.shape(d)
    def surface(s, d, k=1.0):
        d = np.atleast_2d(d); r = s.shape(d) * k
        p = d * r[:, None] * np.array([s.R, s.R, s.rz])
        p[:, :2] += s.lean * (p[:, 2:3] + s.rz); return p + s.c

def fib_dirs(n, zmin=-1.0, zmax=1.0, rng=None):
    i = np.arange(n) + 0.5; z = zmax - (zmax - zmin) * i / n; ph = i * math.pi * (3 - math.sqrt(5)) + (rng.uniform(0, 6.28) if rng is not None else 0)
    r = np.sqrt(1 - z * z); return np.stack([r * np.cos(ph), r * np.sin(ph), z], 1)

def grow_tree(kind, S, rng, crown):
    """skeleton: list of branches (points, radii, level). Level 0 trunk/stems, 1 limbs, 2 branches. Also targets."""
    br = []
    h, zb, rt = S["h"], S["zb"], S["rt"]
    if kind == "scrub":
        stems = []
        for i in range(S["limbs"]):
            a = i / S["limbs"] * 6.28 + rng.normal(0, 0.3); lean = rng.uniform(0.25, 0.55)
            d = np.array([math.cos(a) * lean, math.sin(a) * lean, 1.0]); d /= np.linalg.norm(d)
            top = crown.surface(np.array([[d[0] * 1.3, d[1] * 1.3, 0.55]]) / np.linalg.norm([d[0] * 1.3, d[1] * 1.3, 0.55]), 0.8)[0]
            p0 = np.array([math.cos(a) * 0.08, math.sin(a) * 0.08, 0.0])
            P = bezier(p0, p0 + d * h * 0.35, top, 10); R = np.linspace(rt * rng.uniform(0.8, 1.1), rt * 0.25, 10)
            br.append(dict(P=P, R=R, lvl=0)); stems.append(P)
        limbs = stems
    else:
        # trunk with a slight bend; pine runs to the top
        ttop = h * (0.96 if kind == "pine" else 0.46 if kind == "oak" else 0.72)
        bend = np.array([rng.normal(0, 0.15), rng.normal(0, 0.15), 0])
        P = bezier(np.zeros(3), np.array([0, 0, ttop * 0.5]) + bend, np.array([crown.lean[0] * ttop, crown.lean[1] * ttop, ttop]), 14)
        R = rt * np.interp(np.linspace(0, 1, 14), [0, 0.04, 0.15, 1], [1.45, 1.12, 1.0, 0.18 if kind == "pine" else 0.42])
        br.append(dict(P=P, R=R, lvl=0, flare=True)); trunk = P
        limbs = []
        if kind == "pine":
            nwh = 9
            for w in range(nwh):
                t = w / (nwh - 1); z = zb + (h - zb) * (0.02 + 0.9 * t)
                k = int(np.clip(np.searchsorted(trunk[:, 2], z), 1, 13)); p0 = trunk[k]
                for j in range(4 if t < 0.7 else 3):
                    a = j / 4 * 6.28 + w * 1.3 + rng.normal(0, 0.35)
                    d = np.array([math.cos(a), math.sin(a), rng.uniform(-0.15, 0.10) + t * 0.25]); d /= np.linalg.norm(d)
                    # whorl branches reach out level (a cone overall: long below, short near the leader), drooping a little
                    reach = (0.35 + S["R"] * 0.95 * (1 - t) ** 0.75) * rng.uniform(0.75, 1.1)
                    hd = np.array([d[0], d[1], 0.0]); hd /= np.linalg.norm(hd)
                    tip = p0 + hd * reach + np.array([0, 0, reach * (0.18 + 0.25 * t) - 0.15])
                    mid = (p0 + tip) / 2 + np.array([0, 0, -0.18 * reach * (1 - t)])   # droop
                    P = bezier(p0, mid, tip, 7); R = np.linspace(rt * (0.32 - 0.18 * t), 0.012, 7)
                    br.append(dict(P=P, R=R, lvl=1)); limbs.append(P)
        elif kind == "ash":
            # a forked ash: the stem splits at about 30 percent of the height (just above the crown base) into three ascending leaders that hold
            # the crown; limbs leave the leaders in opposite pairs (ash branches are opposite) and rise at 40 to 60
            # degrees, so the crown is a cluster of masses on visible forks, not one ball on a pole
            kf = int(np.clip(np.searchsorted(trunk[:, 2], h * 0.29), 2, 12)); fork = trunk[kf]
            br[0]["P"] = trunk[:kf + 1]; br[0]["R"] = br[0]["R"][:kf + 1]; trunk = br[0]["P"]
            rf = float(br[0]["R"][-1])
            a0 = rng.uniform(0, 6.28); leaders = []
            for j in range(3):
                a = a0 + j * 2.09 + rng.normal(0, 0.25); el = rng.uniform(1.25, 1.7)   # rad of elevation ~ 50 to 70 deg
                d = np.array([math.cos(a) * math.cos(el - 0.0) , math.sin(a) * math.cos(el), math.sin(el)]); d /= np.linalg.norm(d)
                tip = crown.surface(np.array([[math.cos(a) * 0.55, math.sin(a) * 0.55, 0.83]]) / np.linalg.norm([0.55, 0, 0.83]), 0.86)[0]
                mid = fork + (tip - fork) * 0.42 + np.array([math.cos(a), math.sin(a), 0]) * 0.35
                P = bezier(fork, mid, tip, 10); R = np.linspace(rf * rng.uniform(0.66, 0.78), 0.035, 10)
                br.append(dict(P=P, R=R, lvl=0)); leaders.append(P); limbs.append(P)
            for i in range(S["limbs"]):
                L = leaders[i % 3]; t = 0.25 + 0.55 * (i // 3) / max(1, S["limbs"] // 3) + rng.normal(0, 0.04)
                k = int(np.clip(t * 9, 1, 8)); p0 = L[k]; ld = L[min(9, k + 1)] - L[k - 1]; ld /= np.linalg.norm(ld)
                for sd in (-1, 1):
                    a = math.atan2(ld[1], ld[0]) + sd * rng.uniform(1.1, 1.6)
                    el = rng.uniform(0.65, 1.0)
                    d = np.array([math.cos(a) * math.cos(el), math.sin(a) * math.cos(el), math.sin(el)])
                    tip = crown.surface(d[None], 0.80)[0]
                    if np.linalg.norm(tip - p0) < 1.2: continue
                    mid = p0 + (tip - p0) * 0.5 + np.array([0, 0, 0.35])
                    P = bezier(p0, mid, tip, 8); R = np.linspace(rf * 0.38, 0.025, 8)
                    br.append(dict(P=P, R=R, lvl=1)); limbs.append(P)
            # two low limbs below the fork
            for j in range(2):
                a = a0 + 1.05 + j * 3.14 + rng.normal(0, 0.3); k = max(2, kf - 1 - j); p0 = trunk[k]
                d = np.array([math.cos(a) * 0.62, math.sin(a) * 0.62, 0.78]); d /= np.linalg.norm(d)
                tip = crown.surface(d[None], 0.82)[0]; mid = p0 + (tip - p0) * 0.45 + np.array([0, 0, 0.3])
                P = bezier(p0, mid, tip, 8); R = np.linspace(rf * 0.42, 0.025, 8); br.append(dict(P=P, R=R, lvl=1)); limbs.append(P)
        else:
            n = S["limbs"]
            for i in range(n):
                t = i / max(1, n - 1)
                z = zb * 0.85 + (ttop - zb * 0.85) * (0.08 + 0.85 * t)
                k = int(np.clip(np.searchsorted(trunk[:, 2], z), 1, 13)); p0 = trunk[k]
                a = i * 2.39996 + rng.normal(0, 0.25)
                el = (0.55 if kind == "oak" else 0.85) + 0.7 * t + rng.normal(0, 0.15)
                d = np.array([math.cos(a), math.sin(a), el]); d /= np.linalg.norm(d)
                tip = crown.surface(d[None], 0.78)[0]
                mid = p0 + (tip - p0) * 0.45 + np.array([0, 0, 0.6 if kind == "oak" else 0.3])
                P = bezier(p0, mid, tip, 9); R = np.linspace(rt * (0.62 - 0.25 * t) * (1.0 if kind == "oak" else 0.8), 0.03, 9)
                br.append(dict(P=P, R=R, lvl=1)); limbs.append(P)
    # branches: from the nearest limb point toward targets spread over the crown surface
    ntar = S["clumps"]
    tips = []
    if ntar:
        dirs = fib_dirs(ntar, -0.62 if kind != "scrub" else -0.45, 0.98, rng) + rng.normal(0, 0.08, (ntar, 3))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        targets = crown.surface(dirs, 1.0) * 0 + crown.surface(dirs, 1.0) - (crown.surface(dirs, 1.0) - crown.c) * (rng.uniform(0.10, 0.22, (ntar, 1)))
        allp = np.concatenate([L[2:] for L in limbs]);
        for tg in targets:
            j = int(np.argmin(np.linalg.norm(allp - tg, axis=1) + np.maximum(0, (allp[:, 2] - tg[2])) * 0.5)); p0 = allp[j]
            mid = (p0 + tg) / 2 + np.array([0, 0, 0.25 * np.linalg.norm(tg - p0)]) * (0.6 if kind == "oak" else 0.3) + rng.normal(0, 0.15, 3)
            P = bezier(p0, mid, tg, 5); R = np.linspace(min(0.07, 0.025 + 0.01 * np.linalg.norm(tg - p0)), 0.008, 5)
            br.append(dict(P=P, R=R, lvl=2)); tips.append(P)
    else:
        tips = [L for L in limbs]
    for L in limbs: tips.append(L)
    return br, tips

def place_cards(kind, S, rng, crown, tips, n_cards, clumps):
    """leaf card centres in foliage clumps at the branch ends (gaps between clumps show the limbs and the dark inside)"""
    cc = np.array([c for c, r in clumps]); rr = np.array([r for c, r in clumps]); w = rr ** 2 / (rr ** 2).sum()
    pts, nrm, up = [], [], []
    tries = 0
    while len(pts) < n_cards and tries < n_cards * 40:
        tries += 1; k = rng.choice(len(cc), p=w); off = rng.normal(0, 1, 3); off /= max(1e-6, np.linalg.norm(off))
        rad = rr[k] * rng.random() ** 0.45; p = cc[k] + off * rad * np.array([1, 1, 0.8])
        if crown.rho(p)[0] > (1.05 if kind != "pine" else 1.8) or p[2] < 0.3: continue   # pine: the whorls set the shape
        q = crown.norm_coords(p)[0]; radial = q / (np.linalg.norm(q) + 1e-9) / np.array([crown.R, crown.R, crown.rz]); radial /= np.linalg.norm(radial)
        loc = (p - cc[k]) / (np.linalg.norm(p - cc[k]) + 1e-9)
        if kind == "pine": n = 0.30 * loc + 0.30 * radial + np.array([0, 0, 0.62]) + rng.normal(0, 0.30, 3)   # needle sprays lie flat along the whorls
        else: n = 0.45 * loc + 0.40 * radial + np.array([0, 0, 0.30]) + rng.normal(0, 0.30, 3)
        n /= np.linalg.norm(n)
        u = loc - n * np.dot(loc, n)
        if np.linalg.norm(u) < 1e-3: u = np.cross(n, [1, 0, 0])
        u /= np.linalg.norm(u)
        pts.append(p); nrm.append(n); up.append(u)
    return np.array(pts), np.array(nrm), np.array(up)

def clumps_for(kind, S, rng, crown, br):
    """foliage clumps: at the ends of the branches and limbs (pine: tufts along the outer part of each whorl branch)"""
    out = []
    for b in br:
        P = b["P"]
        if kind == "pine":
            if b["lvl"] != 1: continue
            L = len(P)
            for t in (0.45, 0.68, 0.88, 1.0):
                i = min(L - 1, int(t * (L - 1))); out.append((P[i] + rng.normal(0, 0.1, 3), S["clump_r"] * rng.uniform(0.8, 1.2) * (0.7 + 0.3 * t)))
            continue
        if b["lvl"] == 2: out.append((P[-1], S["clump_r"] * rng.uniform(0.75, 1.25)))
        elif b["lvl"] == 1: out.append((P[-1], S["clump_r"] * rng.uniform(0.9, 1.3)))
        elif b["lvl"] == 0 and kind == "scrub": out.append((P[-1], S["clump_r"] * 1.1))
    if kind == "pine":   # the leader at the top, dense down its last quarter (the crown must close over the web's core)
        top = br[0]["P"][-1]; out.append((top - np.array([0, 0, 0.4]), S["clump_r"] * 1.1))
        for f in (0.08, 0.16, 0.24): out.append((top - np.array([0, 0, f * (S["h"] - S["zb"])]) + rng.normal(0, 0.15, 3), S["clump_r"] * 1.2))
    return out

def card_geo(P, N, U, sizes, bases, uv_cells, rng, jitter=0.18, fold=0.0):
    """cards: centre P, normal N, up U (card v toward U). The spray base (v = bases[i]) sits at P.
    fold > 0: two quads hinged on the card's spine (u = 0.5), each side tilted back by `fold` radians, 6 vertices;
    a card seen edge on then still shows one half of its spray instead of a sliver."""
    V, UV, F = [], [], []
    for i in range(len(P)):
        s = sizes[i] * rng.uniform(1 - jitter, 1 + jitter); u = U[i]; n = N[i]; r = np.cross(u, n)
        a = rng.normal(0, 0.25); u2 = u * math.cos(a) + r * math.sin(a); r2 = np.cross(u2, n)
        c = P[i]; c0 = c - u2 * s * (bases[i] - 0.5) + u2 * s * 0.25   # base a quarter card back toward the branch
        x0, y0, cs = uv_cells[i]
        b = len(V)
        if fold > 0:
            cf, sf = math.cos(fold), math.sin(fold)
            for (cx, cy) in ((-0.5, -0.5), (0.0, -0.5), (0.5, -0.5), (-0.5, 0.5), (0.0, 0.5), (0.5, 0.5)):
                off = r2 * cx * s * cf - n * abs(cx) * s * sf   # the halves fold away from the card's front
                V.append(c0 + off + u2 * cy * s); UV.append((x0 + (cx + 0.5) * cs, y0 + (cy + 0.5) * cs))
            F += [(b, b + 1, b + 4, b + 3), (b + 1, b + 2, b + 5, b + 4)]
        else:
            for (cx, cy) in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)):
                V.append(c0 + r2 * cx * s + u2 * cy * s); UV.append((x0 + (cx + 0.5) * cs, y0 + (cy + 0.5) * cs))
            F.append((b, b + 1, b + 2, b + 3))
    return np.array(V), F, np.array(UV)

def atlas_cell(kind, col, inset=0.004):
    """UV rectangle of an atlas cell (glTF/three flips v; Blender UV origin bottom left). Returns x0, y0, size."""
    r = VARIANTS.index(kind); cs = 0.25
    return (col * cs + inset, (3 - r) * cs + inset, cs - 2 * inset)

class LAD:
    """leaf area density grid and sky visibility through it"""
    def __init__(s, P, area, lo, hi, vox=0.35):
        s.lo = lo - 1.0; s.vox = vox; s.n = np.ceil((hi + 1.0 - s.lo) / vox).astype(int)
        g = np.zeros(s.n, np.float32); idx = np.clip(((P - s.lo) / vox).astype(int), 0, s.n - 1)
        np.add.at(g, (idx[:, 0], idx[:, 1], idx[:, 2]), area / vox ** 3)
        # spread one voxel (a card spans about 2 voxels)
        k = g.copy()
        for ax in range(3): k = (np.roll(k, 1, ax) + k * 2 + np.roll(k, -1, ax)) / 4
        s.g = k
    def vis(s, Q, dirs, G=0.5, step=None, extra=None):
        step = step or s.vox * 0.7; out = np.zeros(len(Q))
        nmax = int(np.linalg.norm(s.n * s.vox) / step) + 1
        for d, w in dirs:
            tau = np.zeros(len(Q)); p = Q.copy() + d * step * 0.5
            for k in range(nmax):
                idx = ((p - s.lo) / s.vox).astype(int); ok = np.all((idx >= 0) & (idx < s.n), axis=1)
                if not ok.any(): break
                v = np.zeros(len(Q)); ii = idx[ok]; v[ok] = s.g[ii[:, 0], ii[:, 1], ii[:, 2]]
                tau += v * step; p += d * step
            T = np.exp(-G * tau)
            if extra is not None: T *= extra(Q, d)
            out += w * T
        return out

def hemi_dirs(n=48):
    """cosine weighted directions over the upper hemisphere plus a little from below (ground bounce)"""
    i = np.arange(n) + 0.5; u = i / n; ph = i * math.pi * (3 - math.sqrt(5))
    r = np.sqrt(u); z = np.sqrt(1 - u); d = np.stack([r * np.cos(ph), r * np.sin(ph), z], 1)
    out = [(x, 0.88 / n) for x in d]
    for x in fib_dirs(12, -0.95, -0.15): out.append((x, 0.12 / 12))   # ground bounce: weight 0.12 total
    return out

def build_variant(kind, meta, A):
    S = SPEC[kind]; rng = np.random.default_rng(S["seed"]); crown = Crown(kind, S, rng)
    br, tips = grow_tree(kind, S, rng, crown)
    # shell area of the crown (numeric) -> card count for the wanted number of leaf layers
    d = fib_dirs(2000); sp = crown.surface(d)
    area = 4 * math.pi * np.mean(np.linalg.norm((sp - crown.c) * 1.0, axis=1) ** 2) * 0.92
    cov = np.mean([meta[kind][c]["coverage"] for c in range(3)])
    # near branch tubes
    bv, bf, buv, bn = [], [], [], []
    def add_tube(b, sides, segs=None):
        P, R = b["P"], b["R"]
        if segs and segs < len(P):
            t = np.linspace(0, 1, segs); tt = np.linspace(0, 1, len(P))
            P = np.stack([np.interp(t, tt, P[:, k]) for k in range(3)], 1); R = np.interp(t, tt, R)
        fl = (lambda i, a: 0.22 * max(0, 1 - i / 2.0) * (0.5 + 0.5 * math.cos(5 * a))) if b.get("flare") else None
        V, F, UV, N = tube(P, R, sides, flare=fl)
        o = sum(len(x) for x in bv); bv.append(V); buv.append(UV); bn.append(N); bf.extend([tuple(i + o for i in f) for f in F])
    sides0 = {"oak": 10, "ash": 9, "scrub": 6, "pine": 10}[kind]
    for b in br:
        add_tube(b, sides0 if b["lvl"] == 0 else ((4 if kind == "pine" else 5) if b["lvl"] == 1 else 3), None if b["lvl"] < 2 else 3)
    near_branch_tris = sum(2 if len(f) == 4 else 1 for f in bf)
    n_cards = int(min((NEAR_MAX - near_branch_tris - 40) / (4 if S["fold"] else 2), S["cards"]))   # folded cards: 4 triangles, 6 vertices
    P, N, U = place_cards(kind, S, rng, crown, tips, n_cards, clumps_for(kind, S, rng, crown, br))
    cols_ = rng.integers(0, 3, len(P)); cells = [atlas_cell(kind, int(c)) for c in cols_]
    sizes = np.array([meta[kind][int(c)]["true_m"] for c in cols_]); bases = np.array([meta[kind][int(c)]["base_v"] for c in cols_])
    cv, cf, cuv = card_geo(P, N, U, sizes, bases, cells, rng, fold=CARD_FOLD if S["fold"] else 0.0)
    # leaf area grid from the near cards, sky visibility on every level from it
    lad = LAD(P, np.full(len(P), S["tile"] ** 2 * cov), sp.min(0), sp.max(0))
    dirs = hemi_dirs(48)
    # mid level: k means of the near cards into chunk cards, trunk and limbs simplified
    mv, mf, muv, mn = [], [], [], []
    def add_mid_tube(b, sides, segs):
        P2, R2 = b["P"], b["R"]; t = np.linspace(0, 1, segs); tt = np.linspace(0, 1, len(P2))
        P2 = np.stack([np.interp(t, tt, P2[:, k]) for k in range(3)], 1); R2 = np.interp(t, tt, R2)
        V, F, UV, Nn = tube(P2, R2, sides); o = sum(len(x) for x in mv); mv.append(V); muv.append(UV); mn.append(Nn)
        mf.extend([tuple(i + o for i in f) for f in F])
    for bi, b in enumerate(br):
        if b["lvl"] == 0: add_mid_tube(b, 6, 5 if kind != "pine" else 6)
        elif b["lvl"] == 1 and (kind != "pine" or bi % 2 == 0): add_mid_tube(b, 3, 3)   # pine: every other whorl branch (needles hide the rest)
    mid_branch_tris = sum(2 for f in mf)
    n_mid = int(min((MID_MAX - mid_branch_tris) / 2, S["mid_cards"]))
    km = kmeans(np.concatenate([P, N * 0.6], 1), n_mid, rng)
    MP = np.zeros((n_mid, 3)); MN = np.zeros((n_mid, 3)); MU = np.zeros((n_mid, 3)); msz = np.zeros(n_mid)
    for k in range(n_mid):
        sel = km == k
        if not sel.any(): sel = np.zeros(len(P), bool); sel[rng.integers(len(P))] = True
        MP[k] = P[sel].mean(0); nn = N[sel].mean(0) + rng.normal(0, 0.35, 3)
        if kind == "pine": nn = nn + np.array([0, 0, -0.30]) + rng.normal(0, 0.25, 3)   # the mean of up leaning sprays is flatter than any one of them
        MN[k] = nn / (np.linalg.norm(nn) + 1e-9)
        uu = U[sel].mean(0); uu -= MN[k] * np.dot(uu, MN[k]); MU[k] = uu / (np.linalg.norm(uu) + 1e-9) if np.linalg.norm(uu) > 1e-3 else np.cross(MN[k], [1, 0, 0])
        spread = np.linalg.norm(P[sel] - MP[k], axis=1); msz[k] = spread.max() if sel.sum() > 1 else 0
    chunk = S["chunk"]
    # push mid cards outward a little so the chunks sit where the outer leaves of the cluster are
    q = crown.norm_coords(MP)   # (round 1 pushed them 0.12 m outward; measured: the mid crown then outgrew the near one)
    mcells = [atlas_cell(kind, 3) for _ in range(n_mid)]
    mcv, mcf, mcuv = card_geo(MP, MN, MU, np.full(n_mid, meta[kind][3]["true_m"] * S["mid_scale"]), np.full(n_mid, 0.5), mcells, rng, jitter=0.12)
    # far hull: radius per direction from the leaf texels of the mid cards (alpha > 0.5), so it holds the mid level's
    # silhouette with its lumps
    hv, hf = far_hull(kind, S, crown, mcv, mcuv)
    tr_v, tr_f = [], []
    if True:   # trunk prism (4 sides) from the ground into the crown
        t0 = br[0]; zt = min(float(t0["P"][-1, 2]), S["zb"] + 0.25 * (S["h"] - S["zb"]))   # into the crown, never above the trunk
        kk = int(np.clip(np.searchsorted(t0["P"][:, 2], zt), 1, len(t0["P"]) - 1)); top = t0["P"][kk]
        rr = S["rt"] * 1.1
        for zz, cc in ((0.0, np.zeros(3)), (1.0, top)):
            for k in range(4):
                a = k / 4 * 6.28 + 0.785; tr_v.append(cc + np.array([math.cos(a) * rr, math.sin(a) * rr, 0]) * (1 if zz == 0 else 0.7))
        for k in range(4): tr_f.append((k, (k + 1) % 4, 4 + (k + 1) % 4, 4 + k))
    return dict(crown=crown, lad=lad, dirs=dirs, area=area, cov=cov,
                branch=(np.concatenate(bv), bf, np.concatenate(buv), np.concatenate(bn)),
                cards=(cv, cf, cuv, P, N), card_cols=cols_, mid_branch=(np.concatenate(mv), mf, np.concatenate(muv), np.concatenate(mn)),
                mid_cards=(mcv, mcf, mcuv, MP, MN), hull=(hv, hf), trunk_far=(np.array(tr_v), tr_f), n_cards=len(P), n_mid=n_mid)

def kmeans(X, k, rng, iters=12):
    c = X[rng.choice(len(X), k, replace=False)].copy()
    for _ in range(iters):
        d = ((X[:, None, :] - c[None, :, :]) ** 2).sum(2); lab = d.argmin(1)
        for j in range(k):
            s = lab == j
            if s.any(): c[j] = X[s].mean(0)
            else: c[j] = X[rng.integers(len(X))]
    return lab

def leaf_samples(cardV, cardUV, vpc=4, grid=7):
    """points on the leaf texels (atlas alpha > 0.5) of flat cards: corners in card_geo order (-,-) (+,-) (+,+) (-,+)"""
    al = ATLAS_ALPHA; H, W = al.shape
    t = (np.arange(grid) + 0.5) / grid; su, sv = np.meshgrid(t, t); su = su.ravel(); sv = sv.ravel()
    w00 = (1 - su) * (1 - sv); w10 = su * (1 - sv); w11 = su * sv; w01 = (1 - su) * sv
    out = []
    for i in range(0, len(cardV), vpc):
        c = cardV[i:i + 4]; u = cardUV[i:i + 4]
        P = w00[:, None] * c[0] + w10[:, None] * c[1] + w11[:, None] * c[2] + w01[:, None] * c[3]
        UV = w00[:, None] * u[0] + w10[:, None] * u[1] + w11[:, None] * u[2] + w01[:, None] * u[3]
        rr = np.clip(((1 - UV[:, 1]) * H).astype(int), 0, H - 1); cc = np.clip((UV[:, 0] * W).astype(int), 0, W - 1)
        out.append(P[al[rr, cc] > 0.5])
    return np.concatenate(out) if out else np.zeros((0, 3))

def far_hull(kind, S, crown, cardV, cardUV):
    """a lumpy closed hull of FAR_DIRS vertices: one per direction of a Fibonacci sphere, at the HULL_PCT percentile
    of the leaf texels' distance within 24 degrees of that direction (crown space), smoothed once with its neighbours;
    triangulated as the convex hull of the unit directions, so the surface is closed and star shaped (2N - 4 faces)"""
    pts = leaf_samples(cardV, cardUV)
    q = crown.norm_coords(pts); r = np.linalg.norm(q, axis=1); dq = q / (r[:, None] + 1e-9)
    D = fib_dirs(FAR_DIRS, -0.985, 0.985)
    rad = np.zeros(len(D)); pc = HULL_PCT[kind]
    for i, d in enumerate(D):
        sel = dq @ d > math.cos(math.radians(24))
        rad[i] = np.percentile(r[sel], pc) if sel.sum() > 12 else crown.shape(d[None])[0] * 0.85
    nb = [np.argsort(-(D @ d))[1:6] for d in D]
    rad = np.array([0.6 * rad[i] + 0.4 * rad[nb[i]].mean() for i in range(len(D))])
    bm = bmesh.new()
    for d in D: bm.verts.new(Vector(d))
    bm.verts.ensure_lookup_table()
    res = bmesh.ops.convex_hull(bm, input=bm.verts[:], use_existing_faces=False)
    for f in [x for x in res["geom"] if isinstance(x, bmesh.types.BMFace)]: pass
    bm.faces.ensure_lookup_table()
    F = []
    for f in bm.faces:
        idx = [v.index for v in f.verts]
        for k in range(1, len(idx) - 1): F.append((idx[0], idx[k], idx[k + 1]))
    # outward winding
    F = [f if np.dot(np.cross(D[f[1]] - D[f[0]], D[f[2]] - D[f[0]]), D[f[0]] + D[f[1]] + D[f[2]]) > 0 else (f[0], f[2], f[1]) for f in F]
    bm.free()
    V = D * rad[:, None]
    W = V * np.array([crown.R, crown.R, crown.rz]); W[:, :2] += crown.lean * (W[:, 2:3] + crown.rz); W += crown.c
    return W, F

# ------------------------------------------------------------------------------------------------ colours and objects
def occ_col(vis, lo=0.30):
    return lo + (1 - lo) * np.clip(vis, 0, 1)

def make_objects(kind, T, meta, mats, coll):
    S = SPEC[kind]; lad, dirs, crown = T["lad"], T["dirs"], T["crown"]
    objs = {}
    # trunk occlusion by its own crown comes from the grid; the ground blocks the lower hemisphere already (weights)
    def radial_normals(V, w=0.62):
        q = crown.norm_coords(V); n = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-9) / np.array([crown.R, crown.R, crown.rz])
        return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-9)
    # near
    bV, bF, bUV, bN = T["branch"]; cV, cF, cUV, P, N = T["cards"]
    vb = lad.vis(bV + bN * 0.05, dirs); vc = lad.vis(cV, dirs)
    stats = {"near_vis_mean": float(vc.mean()), "branch_vis_mean": float(vb.mean())}
    VPC = len(cV) // len(P)   # vertices per card (6: folded)
    tint = np.random.default_rng(S["seed"] + 5).normal(1, 0.07, len(P))   # per card brightness
    vcc = np.repeat(vc.reshape(-1, VPC).mean(1), VPC)   # one value per card: compresses far better, the card is small
    ccol = np.ones((len(cV), 4), np.float32); ccol[:, :3] = occ_col(vcc)[:, None] * np.repeat(tint, VPC)[:, None]
    cN = N[np.repeat(np.arange(len(P)), VPC)] * 0.38 + radial_normals(cV) * 0.62
    bcol = np.ones((len(bV), 4), np.float32); bcol[:, :3] = occ_col(vb, 0.22)[:, None]
    V = np.concatenate([bV, cV]); o = len(bV)
    F = list(bF) + [tuple(i + o for i in f) for f in cF]
    UV = np.concatenate([bUV, cUV]); COL = np.concatenate([bcol, ccol]); NR = np.concatenate([bN, cN])
    mi = [0] * len(bF) + [1] * len(cF)
    me = mesh_from(f"tree_{kind}_near", V, F, uvs=UV, cols=COL, normals=NR, mat_idx=mi)
    objs["near"] = new_obj(f"tree_{kind}_near", me, (mats["bark"], mats["leaf"]), coll)
    # mid
    mV, mF, mUV, mN = T["mid_branch"]; kV, kF, kUV, MP, MN = T["mid_cards"]
    vmb = lad.vis(mV + mN * 0.05, dirs); vk = lad.vis(kV, dirs)
    mcol = np.ones((len(mV), 4), np.float32); mcol[:, :3] = occ_col(vmb, 0.22)[:, None]
    vk = np.repeat(vk.reshape(-1, 4).mean(1), 4)
    kcol = np.ones((len(kV), 4), np.float32); kcol[:, :3] = occ_col(vk)[:, None]
    # mid chunk cards are denser than the near sprays (coverage 0.55 against 0.3), so sun and shade sides part more;
    # their shading normals lean toward up (MID_UP) to keep the lit to shade contrast of the near level
    kN = MN[np.repeat(np.arange(len(MP)), 4)] * 0.38 * (1 - MID_UP[kind]) + radial_normals(kV) * 0.62 * (1 - MID_UP[kind]) + np.array([0, 0, MID_UP[kind]])
    V = np.concatenate([mV, kV]); o = len(mV); F = list(mF) + [tuple(i + o for i in f) for f in kF]
    me = mesh_from(f"tree_{kind}_mid", V, F, uvs=np.concatenate([mUV, kUV]), cols=np.concatenate([mcol, kcol]),
                   normals=np.concatenate([mN, kN]), mat_idx=[0] * len(mF) + [1] * len(kF))
    objs["mid"] = new_obj(f"tree_{kind}_mid", me, (mats["bark"], mats["leaf"]), coll)
    stats["mid_vis_mean"] = float(vk.mean())
    # far: colour = leaf albedo of the chunk tile x visibility a little inside the hull; trunk = bark mean
    hV, hF = T["hull"]; tV, tF = T["trunk_far"]
    inward = crown.c + (hV - crown.c) * 0.86
    vh = lad.vis(inward, dirs)
    leafm = np.array(meta[kind][3]["mean_lin"])
    # colour from the near cards around each hull vertex (their tile colour x their occlusion), so the clumps and the
    # dark gaps of the near crown carry over; the grid visibility fills in where no card is close
    cardc = np.array([meta[kind][int(c)]["mean_lin"] for c in T["card_cols"]]) * ccol[0::VPC, :3]
    cc_ = P; hcol = np.ones((len(hV), 4), np.float32)
    for i, q in enumerate(hV):
        d = np.linalg.norm(cc_ - q, axis=1); w = np.exp(-(d / (0.22 * S["R"])) ** 2)
        hcol[i, :3] = (cardc * w[:, None]).sum(0) / w.sum() if w.sum() > 1e-3 else leafm * occ_col(vh[i])
    # sides and underside darker than the top (HULL_SIDE at the equator): a hull has no self shadow, a crown does
    rz = radial_normals(hV)[:, 2]; hcol[:, :3] *= (HULL_SIDE[kind] + (1 - HULL_SIDE[kind]) * np.clip(rz, 0, 1))[:, None]
    barkm = np.array(meta["_bark"]["mean_lin"])
    vt = lad.vis(tV, dirs); tcol = np.ones((len(tV), 4), np.float32); tcol[:, :3] = barkm[None] * occ_col(vt, 0.22)[:, None]
    V = np.concatenate([hV, tV]); o = len(hV); F = list(hF) + [tuple(i + o for i in f) for f in tF]
    # far hull normals: radial, leaned up by HULL_FLAT, and scattered (HULL_SCATTER) as a crown's leaves face every way;
    # a smooth hull alone lights its sun side fully where the crown it stands for is half in its own shade
    nz = np.random.default_rng(S["seed"] + 9).normal(0, 1, (len(hV), 3))
    hN = radial_normals(hV) * (1 - HULL_FLAT[kind]) + np.array([0, 0, HULL_FLAT[kind]]) + nz * HULL_SCATTER[kind]
    hN /= np.linalg.norm(hN, axis=1, keepdims=True); tN = np.concatenate([tV[:, :2], np.zeros((len(tV), 1))], 1); tN /= np.linalg.norm(tN, axis=1, keepdims=True) + 1e-9
    me = mesh_from(f"tree_{kind}_far", V, F, uvs=np.zeros((len(V), 2)), cols=np.concatenate([hcol, tcol]), normals=np.concatenate([hN, tN]))
    objs["far"] = new_obj(f"tree_{kind}_far", me, (mats["far"],), coll)
    stats["far_vis_mean"] = float(vh.mean())
    for lvl, ob in objs.items():
        ob["ref_height"] = S["h"]; ob["ref_radius"] = S["R"]; ob["level"] = lvl; ob["variant"] = kind
        ob["switch_near_mid_m"] = SWITCH_NM; ob["switch_mid_far_m"] = SWITCH_MF
    return objs, stats

def make_materials(out_dir, lite=False):
    """proof and export materials. Leaves: leaves_color x vertex colour, alpha clip 0.5, leaves_normal (tangent)."""
    mats = {}
    cimg = bpy.data.images.load(os.path.join(out_dir, "leaves_color.png")); cimg.colorspace_settings.name = "sRGB"; cimg.alpha_mode = "STRAIGHT"
    nimg = bpy.data.images.load(os.path.join(out_dir, "leaves_normal.png")); nimg.colorspace_settings.name = "Non-Color"
    bimg = bpy.data.images.load(os.path.join(out_dir, "bark.png")); bimg.colorspace_settings.name = "sRGB"
    m, nt, b = principled("foliage_leaves", rough=0.58, spec=0.4)
    tx = nt.nodes.new("ShaderNodeTexImage"); tx.image = cimg; tx.interpolation = "Cubic"
    vc = nt.nodes.new("ShaderNodeVertexColor"); vc.layer_name = "Col"
    mul = nt.nodes.new("ShaderNodeMix"); mul.data_type = "RGBA"; mul.blend_type = "MULTIPLY"; mul.inputs["Factor"].default_value = 1
    nt.links.new(tx.outputs["Color"], mul.inputs["A"]); nt.links.new(vc.outputs["Color"], mul.inputs["B"]); nt.links.new(mul.outputs[2], b.inputs["Base Color"])
    # alpha clip at 0.5, as the web will
    gt = nt.nodes.new("ShaderNodeMath"); gt.operation = "GREATER_THAN"; gt.inputs[1].default_value = 0.5
    nt.links.new(tx.outputs["Alpha"], gt.inputs[0]); nt.links.new(gt.outputs[0], b.inputs["Alpha"])
    nm = nt.nodes.new("ShaderNodeNormalMap"); nm.uv_map = "UV0"; nx = nt.nodes.new("ShaderNodeTexImage"); nx.image = nimg
    nt.links.new(nx.outputs["Color"], nm.inputs["Color"]); nt.links.new(nm.outputs[0], b.inputs["Normal"])
    m["map"] = "leaves_color"; m["normalMap"] = "leaves_normal"; m["alphaTest"] = 0.5; m["doubleSided"] = True; m["vertexColors"] = "COLOR_0 multiplies the map"
    m.use_backface_culling = False; mats["leaf"] = m
    m, nt, b = principled("bark_trees", rough=0.9, spec=0.3)
    tx = nt.nodes.new("ShaderNodeTexImage"); tx.image = bimg
    vc = nt.nodes.new("ShaderNodeVertexColor"); vc.layer_name = "Col"
    mul = nt.nodes.new("ShaderNodeMix"); mul.data_type = "RGBA"; mul.blend_type = "MULTIPLY"; mul.inputs["Factor"].default_value = 1
    nt.links.new(tx.outputs["Color"], mul.inputs["A"]); nt.links.new(vc.outputs["Color"], mul.inputs["B"]); nt.links.new(mul.outputs[2], b.inputs["Base Color"])
    m["map"] = "bark"; m["vertexColors"] = "COLOR_0 multiplies the map"; m.use_backface_culling = True; mats["bark"] = m
    m, nt, b = principled("foliage_far", rough=0.85, spec=0.35)
    vc = nt.nodes.new("ShaderNodeVertexColor"); vc.layer_name = "Col"; nt.links.new(vc.outputs["Color"], b.inputs["Base Color"])
    m["vertexColors"] = "COLOR_0 is the colour (leaf albedo x self occlusion)"; m.use_backface_culling = True; mats["far"] = m
    return mats

# ================================================================================================ 3. proofs
def ground(size=6000, grey=0.30):
    bpy.ops.mesh.primitive_plane_add(size=size, location=(0, 0, 0)); g = bpy.context.object; g.name = "_proof_ground"
    m, nt, b = principled("_proof_grey", base=(grey, grey, grey), rough=0.95); g.data.materials.append(m); return g

def proof_settings(sc, samples):
    sc.cycles.samples = samples; sc.cycles.use_denoising = True; sc.cycles.denoiser = "OPENIMAGEDENOISE"
    sc.cycles.max_bounces = 6; sc.cycles.diffuse_bounces = 2; sc.cycles.glossy_bounces = 2; sc.cycles.transparent_max_bounces = 24
    sc.cycles.transmission_bounces = 2; set_view(sc, "Khronos PBR Neutral")

def web_core(near, far, mats):
    """the solid core the web puts inside every near crown (app/scene-kit/field.ts): the far hull fitted to 72 percent
    of the leaf cards' box across and from 20 to 88 percent of its height, shaded at 0.8 of the far colour. Built here
    only so the near level is measured as the page draws it; never exported."""
    me = near.data; lv = set()
    for p in me.polygons:
        if p.material_index == 1: lv.update(p.vertices)
    co = np.array([me.vertices[i].co[:] for i in sorted(lv)]); lo, hi = co.min(0), co.max(0)
    fc = np.array([v.co[:] for v in far.data.vertices]); flo, fhi = fc.min(0), fc.max(0)
    sz = hi - lo; c = (lo + hi) / 2; z0 = lo[2] + 0.2 * sz[2]; z1 = hi[2] - 0.12 * sz[2]
    hs = fhi - flo; hc = (flo + fhi) / 2
    k = np.array([0.72 * sz[0] / hs[0], 0.72 * sz[1] / hs[1], (z1 - z0) / hs[2]])
    nc = (fc - hc) * k + np.array([c[0], c[1], (z0 + z1) / 2])
    m2 = far.data.copy(); m2.vertices.foreach_set("co", nc.astype(np.float32).ravel()); m2.update()
    if "_core" not in bpy.data.materials:
        m, nt, b = principled("_core", rough=0.85, spec=0.35)
        vc = nt.nodes.new("ShaderNodeVertexColor"); vc.layer_name = "Col"
        mm = nt.nodes.new("ShaderNodeMix"); mm.data_type = "RGBA"; mm.blend_type = "MULTIPLY"; mm.inputs["Factor"].default_value = 1
        nt.links.new(vc.outputs["Color"], mm.inputs["A"]); mm.inputs["B"].default_value = (0.8, 0.8, 0.8, 1); nt.links.new(mm.outputs[2], b.inputs["Base Color"])
    m2.materials.clear(); m2.materials.append(bpy.data.materials["_core"])
    o = bpy.data.objects.new(near.name + "_core", m2); bpy.context.scene.collection.objects.link(o); o.location = near.location
    return o

def match_test(objs_a, objs_b, dist, name, proofs, samples, views=((-38.0, 8.0),), res=None, with_a=()):
    """render level a and level b alone at the web pixel size for `dist` (orthographic), compare alpha masks and colour.
    with_a: objects drawn together with a (the web's solid core inside a near crown)"""
    sc = bpy.context.scene; mpp = dist * 0.000722
    hide = [o for o in sc.objects if o.type == "MESH"]
    res_out = []
    for vi, (az, el) in enumerate(views):
        dims = objs_a.dimensions; h = dims.z + 1; w = max(dims.x, dims.y) + 1; ext = max(h, w) * 1.12
        n = max(24, int(math.ceil(ext / mpp))); ctr = Vector((0, 0, dims.z / 2 if el < 80 else 0))
        for tag, ob in (("a", objs_a), ("b", objs_b)):
            for o in hide: o.hide_render = not (o is ob or (tag == "a" and o in with_a))
            dv = Vector((math.cos(math.radians(az)) * math.cos(math.radians(el)), math.sin(math.radians(az)) * math.cos(math.radians(el)), math.sin(math.radians(el))))
            cam = ortho_cam("_mt", ctr + dv * 300, (0, 0, 0), n * mpp); cam.rotation_euler = (-dv).to_track_quat("-Z", "Y").to_euler()
            sc.camera = cam; p = os.path.join(proofs, f"match_{name}_{vi}_{tag}.exr")
            sc.cycles.samples = samples; render(p, n, n, exr=True, transparent=True)
            bpy.data.objects.remove(cam)
            res_out.append(load_px(p))
    for o in hide: o.hide_render = False
    out = []
    for vi in range(len(views)):
        a, b = res_out[vi * 2], res_out[vi * 2 + 1]
        ma, mb = a[..., 3] > 0.5, b[..., 3] > 0.5
        iou = float((ma & mb).sum() / max(1, (ma | mb).sum()))
        both = ma & mb
        ca = a[..., :3] / np.maximum(a[..., 3:4], 1e-4); cb = b[..., :3] / np.maximum(b[..., 3:4], 1e-4)
        sa = lin_to_srgb(np.clip(ca, 0, 4)); sb = lin_to_srgb(np.clip(cb, 0, 4))
        mean_a = sa[both].mean(0) if both.any() else np.zeros(3); mean_b = sb[both].mean(0) if both.any() else np.zeros(3)
        # coverage-weighted colour over a mid grey background, as a distant viewer sees it
        bg = 0.45
        va = (sa * a[..., 3:4] + bg * (1 - a[..., 3:4])); vb = (sb * b[..., 3:4] + bg * (1 - b[..., 3:4]))
        uni = ma | mb
        out.append(dict(view=list(views[vi]), px=list(a.shape[:2]), iou=iou, alpha_mean_a=float(a[..., 3][uni].mean()), alpha_mean_b=float(b[..., 3][uni].mean()),
                        mean_srgb_a=[float(x) for x in mean_a], mean_srgb_b=[float(x) for x in mean_b],
                        mean_abs_diff_srgb=float(np.abs(mean_a - mean_b).mean()),
                        over_grey_diff_srgb=float(np.abs(va[uni].mean(0) - vb[uni].mean(0)).mean()),
                        lum_ratio_lin=float(srgb_to_lin(mean_a).mean() / max(1e-6, srgb_to_lin(mean_b).mean()))))
        # side by side picture of the pair, enlarged 4x
        pa = np.concatenate([np.concatenate([np.clip(sa, 0, 1) * a[..., 3:4] + 0.5 * (1 - a[..., 3:4]), np.ones(a.shape[:2] + (1,))], 2),
                             np.ones((a.shape[0], 4, 4)), np.concatenate([np.clip(sb, 0, 1) * b[..., 3:4] + 0.5 * (1 - b[..., 3:4]), np.ones(b.shape[:2] + (1,))], 2)], 1)
        pa = np.repeat(np.repeat(pa, 4, 0), 4, 1)
        save_png8(os.path.join(proofs, f"match_{name}_{vi}.png"), pa)
    return out

def contact_views(kind, objs, proofs, samples, W, H):
    """four views of one variant, near, mid and far side by side; close detail of the near level at 30 m"""
    sc = bpy.context.scene; S = SPEC[kind]; R = S["R"]; h = S["h"]; gap = 2.3 * R + 2
    for o in objs.values(): o.hide_render = False
    objs["near"].location = (-gap, 0, 0); objs["mid"].location = (0, 0, 0); objs["far"].location = (gap, 0, 0)
    paths = []
    span = 3 * gap
    dist = max(span / (2 * math.tan(math.radians(18)) * (W / H)), h / (2 * math.tan(math.radians(18)))) * 1.18
    for vi, (az, el, tgt, d, fov) in enumerate([(-55, 12, (0, 0, h * 0.45), dist, 36), (125, 12, (0, 0, h * 0.45), dist, 36),
                                               (-90, 89, (0, 0, 0), dist * 0.95, 36), (-40, 8, (-gap, 0, h * 0.52), 30.0, 36)]):
        dv = Vector((math.cos(math.radians(az)) * math.cos(math.radians(el)), math.sin(math.radians(az)) * math.cos(math.radians(el)), math.sin(math.radians(el))))
        cam = persp_cam("_cv", Vector(tgt) + dv * d + Vector((0, 0, 1.6 if el < 80 else 0)), tgt, fov, W / H); sc.camera = cam
        p = os.path.join(proofs, f"{kind}_view{vi}.png"); t = render(p, W, H); log(kind, "view", vi, f"{t:.0f}s")
        bpy.data.objects.remove(cam); paths.append(p)
    for o in objs.values(): o.location = (0, 0, 0)
    return paths

def compose(paths, out, cols=2, label_rows=None):
    ims = [load_px(p)[..., :3] for p in paths]; h, w = ims[0].shape[:2]
    rows = int(math.ceil(len(ims) / cols)); sheet = np.ones((rows * h + (rows - 1) * 6, cols * w + (cols - 1) * 6, 3), np.float32)
    for i, im in enumerate(ims):
        r, c = divmod(i, cols); sheet[r * (h + 6):r * (h + 6) + h, c * (w + 6):c * (w + 6) + w] = im[:h, :w]
    save_png8(out, sheet)

# ================================================================================================ main
def export(objs, path, meshopt=False):
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs: o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    kw = dict(filepath=path, export_format="GLB", use_selection=True, export_apply=True, export_yup=True, export_texcoords=True,
              export_normals=True, export_tangents=False, export_materials="EXPORT", export_image_format="NONE",
              export_vertex_color="ACTIVE", export_all_vertex_colors=False, export_extras=True, export_animations=False,
              export_cameras=False, export_lights=False)
    if meshopt: kw["export_meshopt_compression_enable"] = True
    bpy.ops.export_scene.gltf(**kw); return os.path.getsize(path)

def glb_json(path):
    import struct
    b = open(path, "rb").read(); n = struct.unpack("<I", b[12:16])[0]; return json.loads(b[20:20 + n])

def main():
    def extra(ap):
        ap.add_argument("--proofs", default=""); ap.add_argument("--no-proofs", action="store_true")
        ap.add_argument("--dev-variants", default="", help="cloud iteration only: build these variants only (the glb is then partial)")
        ap.add_argument("--dev-atlas-only", action="store_true", help="cloud iteration only: stop after the atlas")
        ap.add_argument("--dev-reuse-atlas", action="store_true", help="cloud iteration only: reuse leaves_color.png, bark.png and atlas_meta.json in --out")
    A = C.args(extra)
    out = A.out; proofs = A.proofs or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(out))), "proofs", "trees")
    os.makedirs(proofs, exist_ok=True); t0 = time.time()
    rep = {"item": "trees", "stage": A.stage, "blender": bpy.app.version_string, "gates": {}}
    for k in VARIANTS:   # chunk card size from the mid budget and crown area (deterministic)
        S = SPEC[k]; crown = Crown(k, S, np.random.default_rng(S["seed"]))
        sp = crown.surface(fib_dirs(2000)); area = 4 * math.pi * np.mean(np.linalg.norm(sp - crown.c, axis=1) ** 2) * 0.92
        S["chunk"] = round(float(math.sqrt(2.4 * area / (0.62 * S["mid_cards"]))), 2)   # about 2.4 layers of chunk cards
    global VARIANTS_BUILD; VARIANTS_BUILD = [v for v in VARIANTS if not A.dev_variants or v in A.dev_variants.split(",")]
    mp = os.path.join(out, "atlas_meta.json")
    if A.dev_reuse_atlas and os.path.exists(mp):
        meta = {k: ({int(c): v for c, v in m.items()} if k != "_bark" else m) for k, m in json.load(open(mp)).items()}
        global ATLAS_ALPHA; ATLAS_ALPHA = load_px(os.path.join(out, "leaves_color.png"))[..., 3].copy(); log("atlas reused")
    else:
        meta = build_atlas(A, out); log("atlas", json.dumps({k: {c: round(v["coverage"], 3) for c, v in m.items()} for k, m in meta.items()}))
        meta["_bark"] = build_bark(A, out); log("bark", meta["_bark"])
        json.dump(meta, open(mp, "w"), indent=1)
        if A.dev_atlas_only: log("atlas only"); return
    rep["atlas"] = {k: meta[k] for k in VARIANTS}; rep["bark"] = meta["_bark"]
    rep["chunk_tile_m"] = {k: SPEC[k]["chunk"] for k in VARIANTS}
    # ---- build
    sc = C.reset(); C.device(A, 48); proof_settings(sc, 48)
    coll = bpy.data.collections.new("trees"); sc.collection.children.link(coll)
    mats = make_materials(out)
    allobjs = {}; vstats = {}
    for kind in VARIANTS_BUILD:
        T = build_variant(kind, meta, A); objs, st = make_objects(kind, T, meta, mats, coll); allobjs[kind] = objs
        st.update(n_cards=T["n_cards"], n_mid_cards=T["n_mid"], crown_area_m2=round(T["area"], 1), spray_coverage=round(T["cov"], 3))
        st["tris"] = {l: tri_count(o.data) for l, o in objs.items()}; vstats[kind] = st; log(kind, st["tris"])
    world_sky(0.045)
    # ---- level matching at the switch distances: calibrate mid and far vertex colours to the level before, then verify
    match = {}
    if not A.no_proofs or True:
        for kind in VARIANTS_BUILD:
            o = allobjs[kind]; others = [x for k, v in allobjs.items() if k != kind for x in v.values()]
            for x in others: x.hide_render = True
            cv = ((-38.0, 8.0), (142.0, 25.0), (0.0, 89.0))   # the gate views
            core = web_core(o["near"], o["far"], mats); core.hide_render = True
            # two rounds each (measured: one round lands short of 1.0, the ratio of sRGB means is not linear in the colour)
            k1 = k2 = 1.0
            for it in range(2):
                m1 = match_test(o["near"], o["mid"], SWITCH_NM, f"{kind}_nm_cal", proofs, 32, views=cv, with_a=(core,))
                r = float(np.mean([m["lum_ratio_lin"] for m in m1])); fix_colour(o["mid"], r, material_index=1); k1 *= r
            for it in range(2):
                m2 = match_test(o["mid"], o["far"], SWITCH_MF, f"{kind}_mf_cal", proofs, 32, views=cv)
                r = float(np.mean([m["lum_ratio_lin"] for m in m2])); fix_colour(o["far"], r, material_index=None); k2 *= r
            bpy.data.objects.remove(core); core = web_core(o["near"], o["far"], mats); core.hide_render = True   # with the far colour as calibrated
            v1 = match_test(o["near"], o["mid"], SWITCH_NM, f"{kind}_nm", proofs, 48, views=((-38.0, 8.0), (142.0, 25.0), (0.0, 89.0)), with_a=(core,))
            v2 = match_test(o["mid"], o["far"], SWITCH_MF, f"{kind}_mf", proofs, 48, views=((-38.0, 8.0), (142.0, 25.0), (0.0, 89.0)))
            match[kind] = dict(cal_mid_factor=k1, cal_far_factor=k2, near_mid_200m=v1, mid_far_800m=v2)
            bpy.data.objects.remove(core)
            for x in others: x.hide_render = False
            log(kind, "match nm", [(round(v["iou"], 3), round(v["mean_abs_diff_srgb"], 4)) for v in v1], "mf", [(round(v["iou"], 3), round(v["mean_abs_diff_srgb"], 4)) for v in v2])
    rep["level_match"] = match
    # ---- export
    objs_all = [o for k in VARIANTS_BUILD for o in allobjs[k].values()]
    fp = C.fingerprint(objs_all)
    raw = export(objs_all, os.path.join(out, "trees.glb"))
    mo = None   # the Blender exporter here writes no meshopt (no encoder in pip bpy); measured outside Blender, see the report note
    lite_objs = [allobjs[k][l] for k in VARIANTS_BUILD for l in ("mid", "far")]
    raw_l = export(lite_objs, os.path.join(out, "trees-lite.glb")); mo_l = None
    J = glb_json(os.path.join(out, "trees.glb"))
    rep["glb"] = dict(trees_raw_bytes=raw, lite_raw_bytes=raw_l,
                      nodes=[n["name"] for n in J["nodes"]], materials=[(m["name"], m.get("alphaMode", "OPAQUE"), m.get("doubleSided", False)) for m in J["materials"]],
                      attributes=sorted({k for m in J["meshes"] for p in m["primitives"] for k in p["attributes"]}))
    rep["fingerprint"] = fp
    rep["variants"] = vstats
    # ---- gates
    g = rep["gates"]
    g["tris"] = {k: {**vstats[k]["tris"], "budget": {"near": NEAR_MAX, "mid": MID_MAX, "far": FAR_MAX},
                     "pass": vstats[k]["tris"]["near"] <= NEAR_MAX and vstats[k]["tris"]["mid"] <= MID_MAX and vstats[k]["tris"]["far"] <= FAR_MAX} for k in VARIANTS_BUILD}
    g["geometry_bytes"] = {"raw_trees_glb": raw, "raw_lite_glb": raw_l, "budget_meshopt": 350 * 1024,
                           "meshopt": "filled in by the cloud measure step (gltf-transform quantize + EXT_meshopt_compression filter mode)"}
    mins = {k: min(min(v["iou"] for v in match[k]["near_mid_200m"]), min(v["iou"] for v in match[k]["mid_far_800m"])) for k in match}
    cdiff = {k: max(max(v["mean_abs_diff_srgb"] for v in match[k]["near_mid_200m"]), max(v["mean_abs_diff_srgb"] for v in match[k]["mid_far_800m"])) for k in match}
    g["level_switch"] = {k: dict(min_iou=mins[k], max_colour_diff_srgb=cdiff[k], pass_iou_0_80=mins[k] >= 0.80, pass_colour_0_03=cdiff[k] <= 0.03) for k in match}
    alb = []
    a = load_px(os.path.join(out, "leaves_color.png")); m = a[..., 3] > 0.5; s255 = a[..., :3][m] * 255
    g["albedo_srgb"] = {"leaves_p1": float(np.percentile(s255.mean(1), 1)), "leaves_p99": float(np.percentile(s255.mean(1), 99)),
                        "leaves_min_channel_p1": float(np.percentile(s255.min(1), 1)), "leaves_max_channel_p99": float(np.percentile(s255.max(1), 99))}
    bk = load_px(os.path.join(out, "bark.png"))[..., :3] * 255
    g["albedo_srgb"].update(bark_min=float(bk.mean(2).min()), bark_max=float(bk.mean(2).max()))
    g["bark_tile_seam"] = {"wrap_step_255": meta["_bark"]["edge_step_255"], "interior_step_255": meta["_bark"]["inner_step_255"],
                           "edge_mean_diff_255": meta["_bark"]["edge_mean_diff_255"], "pass_edge_mean_under_2": meta["_bark"]["edge_mean_diff_255"] < 2,
                           "pass_wrap_no_worse_than_interior": meta["_bark"]["edge_step_255"] <= meta["_bark"]["inner_step_255"]}
    vis = {k: vstats[k]["near_vis_mean"] for k in VARIANTS_BUILD}
    g["self_occlusion_vertex_vis_mean"] = {"near": vis, "note": "vertex colour = 0.30 + 0.70 x sky visibility through the leaf grid; the 0.55 to 0.90 gate is written for map bakes"}
    g["uv1"] = "not used: trees carry self occlusion in vertex colours (COLOR_0); UV0 = atlas cell or bark tile"
    rep["switch"] = dict(near_mid_m=SWITCH_NM, mid_far_m=SWITCH_MF, hysteresis="10 percent (web)")
    rep["frame"] = "metres, glTF y up, origin at the trunk base, object scale 1; extras ref_height and ref_radius per object"
    rep["texel_density"] = {k: dict(spray_texels_per_m=(ATLAS / 4) / SPEC[k]["tile"], screen_px_per_m_at_30m=PX_PER_M / 30,
                                    texel_per_screen_px_at_30m=((ATLAS / 4) / SPEC[k]["tile"]) / (PX_PER_M / 30)) for k in VARIANTS_BUILD}
    rep["job"] = {"command": "blender -b --factory-startup -P blender/r8/trees.py -- --out OUT/trees --stage final --gpu --no-proofs (r8/run.py)",
                  "estimate_rtx5090_min": 3, "note": "leaf atlas and bark at full size in both stages (final: 256 atlas samples), level match renders at 31 to 146 px; the 16 contact sheet views are cloud proofs only (--no-proofs on the PC)"}
    rep["round2"] = {"cards_near": {k: SPEC[k]["cards"] for k in VARIANTS}, "card_fold_deg": round(math.degrees(CARD_FOLD), 1),
                     "fold": {k: bool(SPEC[k]["fold"]) for k in VARIANTS}, "mid_cards": {k: SPEC[k]["mid_cards"] for k in VARIANTS},
                     "mid_scale": {k: SPEC[k]["mid_scale"] for k in VARIANTS}, "hull_pct": HULL_PCT, "hull_flat": HULL_FLAT, "hull_side": HULL_SIDE,
                     "hull_scatter": HULL_SCATTER, "mid_up": MID_UP, "far_dirs": FAR_DIRS,
                     "near_match_with_web_core": "the near level is measured with the solid core the web adds inside it (app/scene-kit/field.ts), as the page draws it"}
    # ---- proofs
    if not A.no_proofs:
        W, H = (960, 600) if A.stage == "proof" else (1920, 1200)
        sc.cycles.samples = 48 if A.stage == "proof" else 512
        gnd = ground(); sheets = []
        for kind in VARIANTS_BUILD:
            others = [x for k, v in allobjs.items() if k != kind for x in v.values()]
            for x in others: x.hide_render = True
            ps = contact_views(kind, allobjs[kind], proofs, sc.cycles.samples, W, H)
            compose(ps, os.path.join(proofs, f"sheet_{kind}.png")); sheets.append(os.path.join(proofs, f"sheet_{kind}.png"))
            for x in others: x.hide_render = False
        bpy.data.objects.remove(gnd)
        # atlas preview on grey
        a = load_px(os.path.join(out, "leaves_color.png")); a3 = a[..., :3] * a[..., 3:4] + 0.5 * (1 - a[..., 3:4])
        n = load_px(os.path.join(out, "leaves_normal.png"))[..., :3]; bk = load_px(os.path.join(out, "bark.png"))[..., :3]
        bk4 = np.tile(bk, (4, 4, 1))
        save_png8(os.path.join(proofs, "atlas_preview.png"), np.concatenate([a3, np.ones((1024, 8, 3)), n, np.ones((1024, 8, 3)), bk4[:1024, :1024]], 1))
    rep["seconds"] = round(time.time() - t0, 1)
    C.report(A, "trees", rep)
    for f in ("trees.meshopt-check.glb", "trees-lite.meshopt-check.glb"): pass
    log("done", rep["seconds"], "s")

def fix_colour(ob, ratio, material_index=1):
    """scale the leaf (or all) vertex colours of ob by ratio, so its distant brightness equals the level before"""
    ratio = float(np.clip(ratio, 0.35, 2.0)); me = ob.data; ca = me.color_attributes["Col"]
    col = np.zeros(len(me.vertices) * 4, np.float32); ca.data.foreach_get("color", col); col = col.reshape(-1, 4)
    if material_index is None: sel = np.ones(len(me.vertices), bool)
    else:
        sel = np.zeros(len(me.vertices), bool)
        for p in me.polygons:
            if p.material_index == material_index: sel[list(p.vertices)] = True
    col[sel, :3] *= ratio; ca.data.foreach_set("color", col.ravel()); me.update()

if __name__ == "__main__":
    main()
