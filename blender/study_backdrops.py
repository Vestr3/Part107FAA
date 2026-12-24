"""M6: Blender backdrops for the study app (tab header bands and the study Home band). Same art direction as M5
(study_art.py): night, moonlight az -150 el 32, cool rim on the drone, warm practicals, cyan the only UI glow,
no text, no brand marks, no faces. Built from the published drone and pad (public/scene1/*.glb, decoded first
with blender/decode-glb.mjs because Blender's importer needs the meshopt decoder).
Usage: python study_backdrops.py -- --assets DIR --out DIR [--only NAME[,NAME]] [--scale 1.0] [--samples 160] [--gpu]
DIR must hold drone-raw.glb, pad-raw.glb, pad_night.hdr. Writes OUT/NAME.npy (sRGB float16, H x W x 3, after bloom
and the PBR Neutral tone map) and OUT/NAME.exr. Then: python blender/encode.py OUT public/study-art
On the RTX 5090 pass --gpu (OPTIX) and raise --samples to 512 or 1024 for the final pass.
"""
import bpy, sys, os, math, argparse, numpy as np
from mathutils import Vector, Euler

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
ap = argparse.ArgumentParser()
ap.add_argument("--assets"); ap.add_argument("--out"); ap.add_argument("--only", default=""); ap.add_argument("--scale", type=float, default=1.0)
ap.add_argument("--samples", type=int, default=160); ap.add_argument("--gpu", action="store_true")
A = ap.parse_args(argv)
os.makedirs(A.out, exist_ok=True)
DRONE, PAD, ENV = (os.path.join(A.assets, f) for f in ("drone-raw.glb", "pad-raw.glb", "pad_night.hdr"))
CHART = os.path.join(A.assets, "chart.webp")
CYAN = (0.12, 0.75, 1.0)
rng = np.random.default_rng(107)


# ---------------------------------------------------------------- scene basics (shared with study_art.py)
# ---------------------------------------------------------------- scene basics
def reset():
    """Empty the open file (works under blender -b -P as well as the bpy module)."""
    for coll in (bpy.data.objects, bpy.data.meshes, bpy.data.materials, bpy.data.lights, bpy.data.cameras, bpy.data.curves,
                 bpy.data.metaballs, bpy.data.images, bpy.data.actions, bpy.data.worlds, bpy.data.node_groups, bpy.data.textures):
        if len(coll): bpy.data.batch_remove(list(coll))
    for c in list(bpy.data.collections): bpy.data.collections.remove(c)
    sc = bpy.context.scene; sc.frame_start, sc.frame_end = 0, 48


def fresh(drone=True, folded=False):
    """Empty scene with the published drone (decoded glb). Frame 0 is folded, 48 unfolded (action "unfold")."""
    reset()
    bpy.ops.import_scene.gltf(filepath=DRONE)
    sc = bpy.context.scene
    sc.frame_set(0 if folded else 48)
    root = bpy.data.objects["drone_root"]; root.rotation_mode = "XYZ"
    parts = desc(root)
    if not drone:
        for o in parts: o.hide_render = True
    return sc, root, parts


def desc(o):
    s = [o]
    for c in o.children: s += desc(c)
    return s


def drone_state(root, loc=(0, 0, 0), rot=(0, 0, 0), spin=False, nav=True, strobe=0.0, status=True):
    root.location = loc; root.rotation_euler = Euler([math.radians(a) for a in rot], "XYZ")
    for k in ("FL", "FR", "RL", "RR"):
        bpy.data.objects["prop_disc_" + k].hide_render = not spin
        for b in ("_b0", "_b1"): bpy.data.objects["prop_" + k + b].hide_render = spin
    M = bpy.data.materials
    def es(n, v): M[n].node_tree.nodes["Principled BSDF"].inputs["Emission Strength"].default_value = v
    es("led_red", 20 if nav else 0); es("led_green", 20 if nav else 0); es("led_white", 5 if nav else 0)
    es("led_cyan", 6 if status else 0); es("led_strobe", strobe)


def link_pad(sc):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=PAD)
    return [o for o in bpy.data.objects if o not in before]


def node(nt, t, **kw):
    n = nt.nodes.new(t)
    for k, v in kw.items(): setattr(n, k, v)
    return n


def sky(sc, hz, top, env=1.0, env_col=None, stars=0.0, ground=None, glow=None):
    """World: lighting from the night env (or a flat colour); camera rays see a graded sky, optional stars and a sun or
    town glow band (glow = (azimuth deg, colour, width))."""
    w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; nt = w.node_tree; L = nt.links
    out = nt.nodes["World Output"]; bg_light = nt.nodes["Background"]
    if env_col is None:
        et = node(nt, "ShaderNodeTexEnvironment"); et.image = bpy.data.images.load(ENV); L.new(et.outputs[0], bg_light.inputs["Color"])
    else:
        bg_light.inputs["Color"].default_value = (*env_col, 1)
    bg_light.inputs["Strength"].default_value = env
    tc = node(nt, "ShaderNodeTexCoord"); nrm = node(nt, "ShaderNodeVectorMath", operation="NORMALIZE"); L.new(tc.outputs["Generated"], nrm.inputs[0])
    sp = node(nt, "ShaderNodeSeparateXYZ"); L.new(nrm.outputs[0], sp.inputs[0])
    mr = node(nt, "ShaderNodeMapRange"); mr.inputs["From Min"].default_value = -0.02; mr.inputs["From Max"].default_value = 0.55
    L.new(sp.outputs["Z"], mr.inputs["Value"])
    pw = node(nt, "ShaderNodeMath", operation="POWER"); L.new(mr.outputs[0], pw.inputs[0]); pw.inputs[1].default_value = 0.6
    ramp = node(nt, "ShaderNodeValToRGB"); L.new(pw.outputs[0], ramp.inputs["Fac"])
    ramp.color_ramp.elements[0].color = (*hz, 1); ramp.color_ramp.elements[1].color = (*top, 1)
    col = ramp.outputs["Color"]
    if ground is not None:   # below the horizon (if the camera ever sees it)
        lt = node(nt, "ShaderNodeMath", operation="LESS_THAN"); L.new(sp.outputs["Z"], lt.inputs[0]); lt.inputs[1].default_value = -0.01
        mx = node(nt, "ShaderNodeMix", data_type="RGBA"); L.new(lt.outputs[0], mx.inputs["Factor"]); L.new(col, mx.inputs[6]); mx.inputs[7].default_value = (*ground, 1)
        col = mx.outputs[2]
    if glow:
        az, gc, wd = glow
        d = Vector((math.cos(math.radians(az)), math.sin(math.radians(az)), 0))
        dp = node(nt, "ShaderNodeVectorMath", operation="DOT_PRODUCT"); L.new(nrm.outputs[0], dp.inputs[0]); dp.inputs[1].default_value = d
        cl = node(nt, "ShaderNodeMath", operation="MAXIMUM"); L.new(dp.outputs["Value"], cl.inputs[0]); cl.inputs[1].default_value = 0
        p2 = node(nt, "ShaderNodeMath", operation="POWER"); L.new(cl.outputs[0], p2.inputs[0]); p2.inputs[1].default_value = wd
        hzf = node(nt, "ShaderNodeMath", operation="ABSOLUTE"); L.new(sp.outputs["Z"], hzf.inputs[0])
        e = node(nt, "ShaderNodeMath", operation="MULTIPLY"); L.new(hzf.outputs[0], e.inputs[0]); e.inputs[1].default_value = -9.0
        ex = node(nt, "ShaderNodeMath", operation="EXPONENT"); L.new(e.outputs[0], ex.inputs[0])
        m2 = node(nt, "ShaderNodeMath", operation="MULTIPLY"); L.new(p2.outputs[0], m2.inputs[0]); L.new(ex.outputs[0], m2.inputs[1])
        sc_ = node(nt, "ShaderNodeVectorMath", operation="SCALE"); sc_.inputs[0].default_value = gc; L.new(m2.outputs[0], sc_.inputs["Scale"])
        ad = node(nt, "ShaderNodeVectorMath", operation="ADD"); L.new(col, ad.inputs[0]); L.new(sc_.outputs[0], ad.inputs[1]); col = ad.outputs[0]
    if stars > 0:
        vo = node(nt, "ShaderNodeTexVoronoi"); vo.inputs["Scale"].default_value = 260.0; L.new(nrm.outputs[0], vo.inputs["Vector"])
        st = node(nt, "ShaderNodeMapRange"); st.inputs["From Min"].default_value = 0.035; st.inputs["From Max"].default_value = 0.0
        L.new(vo.outputs["Distance"], st.inputs["Value"])
        st2 = node(nt, "ShaderNodeMath", operation="POWER"); L.new(st.outputs[0], st2.inputs[0]); st2.inputs[1].default_value = 3.0
        sep2 = node(nt, "ShaderNodeSeparateColor"); L.new(vo.outputs["Color"], sep2.inputs[0])
        br = node(nt, "ShaderNodeMath", operation="POWER"); L.new(sep2.outputs[0], br.inputs[0]); br.inputs[1].default_value = 6.0
        m3 = node(nt, "ShaderNodeMath", operation="MULTIPLY"); L.new(st2.outputs[0], m3.inputs[0]); L.new(br.outputs[0], m3.inputs[1])
        up = node(nt, "ShaderNodeMapRange"); up.inputs["From Min"].default_value = 0.04; up.inputs["From Max"].default_value = 0.3; L.new(sp.outputs["Z"], up.inputs["Value"])
        m4 = node(nt, "ShaderNodeMath", operation="MULTIPLY"); L.new(m3.outputs[0], m4.inputs[0]); L.new(up.outputs[0], m4.inputs[1])
        m5 = node(nt, "ShaderNodeMath", operation="MULTIPLY"); L.new(m4.outputs[0], m5.inputs[0]); m5.inputs[1].default_value = stars
        ad2 = node(nt, "ShaderNodeVectorMath", operation="ADD"); L.new(col, ad2.inputs[0]); L.new(m5.outputs[0], ad2.inputs[1]); col = ad2.outputs[0]
    bg_cam = node(nt, "ShaderNodeBackground"); L.new(col, bg_cam.inputs["Color"])
    lp = node(nt, "ShaderNodeLightPath"); mix = node(nt, "ShaderNodeMixShader")
    L.new(lp.outputs["Is Camera Ray"], mix.inputs[0]); L.new(bg_light.outputs[0], mix.inputs[1]); L.new(bg_cam.outputs[0], mix.inputs[2])
    L.new(mix.outputs[0], out.inputs["Surface"])


def sun(sc, az, el, energy, color, angle=1.0, name="sun", shadow=True):
    d = bpy.data.lights.new(name, "SUN"); d.energy = energy; d.color = color; d.angle = math.radians(angle)
    if hasattr(d, "use_shadow"): d.use_shadow = shadow
    o = bpy.data.objects.new(name, d); sc.collection.objects.link(o)
    a, e = math.radians(az), math.radians(el)
    o.rotation_euler = Vector((math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e))).to_track_quat("Z", "Y").to_euler()
    return o


def moon(sc, energy=0.18): return sun(sc, -150, 32, energy, (0.62, 0.74, 1.0), 0.6, "moon")


def rim(sc, parts, az=-75, el=28, energy=6.0):
    rc = bpy.data.collections.new("rim_rx")
    for o in parts:
        if o.type == "MESH": rc.objects.link(o)
    o = sun(sc, az, el, energy, (0.55, 0.72, 1.0), 6, "rim", shadow=False)
    o.light_linking.receiver_collection = rc
    return o


def point(sc, loc, energy, color, radius=0.05, kind="POINT", name="p"):
    d = bpy.data.lights.new(name, kind); d.energy = energy; d.color = color
    if kind in ("POINT", "SPOT"): d.shadow_soft_size = radius
    o = bpy.data.objects.new(name, d); o.location = loc; sc.collection.objects.link(o)
    return o


def aim(o, target):
    o.rotation_euler = (Vector(target) - o.location).to_track_quat("-Z", "Y").to_euler()


def camera(sc, pos, target, lens=50, fstop=0.0, focus=None, shift=(0, 0)):
    cd = bpy.data.cameras.new("cam"); cd.lens = lens; cd.sensor_width = 36; cd.sensor_fit = "HORIZONTAL"
    cd.clip_start = 0.01; cd.clip_end = 20000; cd.shift_x, cd.shift_y = shift
    o = bpy.data.objects.new("cam", cd); o.location = pos; sc.collection.objects.link(o); aim(o, target); sc.camera = o
    if fstop:
        cd.dof.use_dof = True; cd.dof.aperture_fstop = fstop
        cd.dof.focus_distance = (Vector(focus if focus else target) - Vector(pos)).length
    return o


# ---------------------------------------------------------------- materials
def pbsdf(name, base=(0.5, 0.5, 0.5), rough=0.5, metal=0.0, emit=None, estr=0.0, coat=0.0, trans=0.0, ior=1.45, alpha=1.0):
    m = bpy.data.materials.new(name); m.use_nodes = True; b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*base, 1); b.inputs["Roughness"].default_value = rough; b.inputs["Metallic"].default_value = metal
    if emit: b.inputs["Emission Color"].default_value = (*emit, 1); b.inputs["Emission Strength"].default_value = estr
    if coat: b.inputs["Coat Weight"].default_value = coat
    if trans: b.inputs["Transmission Weight"].default_value = trans; b.inputs["IOR"].default_value = ior
    if alpha < 1: b.inputs["Alpha"].default_value = alpha
    return m


def emis(name, color, strength):
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree
    for n in list(nt.nodes): nt.nodes.remove(n)
    e = node(nt, "ShaderNodeEmission"); o = node(nt, "ShaderNodeOutputMaterial")
    e.inputs["Color"].default_value = (*color, 1); e.inputs["Strength"].default_value = strength
    nt.links.new(e.outputs[0], o.inputs[0]); return m


def noisy(name, c0, c1, scale=4.0, rough=(0.6, 0.9), bump=0.2, detail=10, metal=0.0, scale2=None):
    """Two tone procedural surface (asphalt, concrete, grass, wood stain) with roughness and bump from the same noise."""
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; L = nt.links; b = nt.nodes["Principled BSDF"]
    tc = node(nt, "ShaderNodeTexCoord")
    n = node(nt, "ShaderNodeTexNoise"); n.inputs["Scale"].default_value = scale; n.inputs["Detail"].default_value = detail; n.inputs["Roughness"].default_value = 0.6
    L.new(tc.outputs["Object"], n.inputs["Vector"])
    r = node(nt, "ShaderNodeValToRGB"); L.new(n.outputs["Fac"], r.inputs["Fac"])
    r.color_ramp.elements[0].color = (*c0, 1); r.color_ramp.elements[1].color = (*c1, 1)
    r.color_ramp.elements[0].position = 0.3; r.color_ramp.elements[1].position = 0.7
    L.new(r.outputs["Color"], b.inputs["Base Color"])
    rr = node(nt, "ShaderNodeMapRange"); rr.inputs["To Min"].default_value, rr.inputs["To Max"].default_value = rough
    L.new(n.outputs["Fac"], rr.inputs["Value"]); L.new(rr.outputs[0], b.inputs["Roughness"])
    src = n.outputs["Fac"]
    if scale2:
        n2 = node(nt, "ShaderNodeTexNoise"); n2.inputs["Scale"].default_value = scale2; n2.inputs["Detail"].default_value = 4
        L.new(tc.outputs["Object"], n2.inputs["Vector"]); src = n2.outputs["Fac"]
    bm = node(nt, "ShaderNodeBump"); bm.inputs["Strength"].default_value = bump; bm.inputs["Distance"].default_value = 0.01
    L.new(src, bm.inputs["Height"]); L.new(bm.outputs[0], b.inputs["Normal"])
    b.inputs["Metallic"].default_value = metal
    return m


def chart_mat(expo=1.0):
    m = bpy.data.materials.new("chart"); m.use_nodes = True; nt = m.node_tree; b = nt.nodes["Principled BSDF"]
    t = node(nt, "ShaderNodeTexImage"); t.image = bpy.data.images.load(CHART); t.interpolation = "Cubic"
    hs = node(nt, "ShaderNodeHueSaturation"); hs.inputs["Value"].default_value = expo; hs.inputs["Saturation"].default_value = 1.1
    nt.links.new(t.outputs[0], hs.inputs["Color"]); nt.links.new(hs.outputs[0], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.42; b.inputs["Coat Weight"].default_value = 0.0
    return m


def glass_volume(name, color, strength=1.2, facing=0.5):
    """Airspace wall: see-through, glowing more at grazing angles (like the web's fresnel walls)."""
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; L = nt.links
    for n in list(nt.nodes): nt.nodes.remove(n)
    o = node(nt, "ShaderNodeOutputMaterial"); tr = node(nt, "ShaderNodeBsdfTransparent"); em = node(nt, "ShaderNodeEmission")
    lw = node(nt, "ShaderNodeLayerWeight"); lw.inputs["Blend"].default_value = facing
    pw = node(nt, "ShaderNodeMath", operation="POWER"); L.new(lw.outputs["Facing"], pw.inputs[0]); pw.inputs[1].default_value = 2.0
    ad = node(nt, "ShaderNodeMath", operation="MULTIPLY_ADD"); L.new(pw.outputs[0], ad.inputs[0]); ad.inputs[1].default_value = strength; ad.inputs[2].default_value = strength * 0.03
    em.inputs["Color"].default_value = (*color, 1); L.new(ad.outputs[0], em.inputs["Strength"])
    add = node(nt, "ShaderNodeAddShader"); L.new(tr.outputs[0], add.inputs[0]); L.new(em.outputs[0], add.inputs[1])
    L.new(add.outputs[0], o.inputs["Surface"])
    return m


# ---------------------------------------------------------------- geometry helpers
def obj(me, name="o", mat=None, loc=(0, 0, 0), rot=(0, 0, 0), sc_=None):
    o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o)
    o.location = loc; o.rotation_euler = Euler([math.radians(a) for a in rot], "XYZ")
    if sc_: o.scale = sc_
    if mat: o.data.materials.append(mat)
    return o


def prim(kind, mat=None, loc=(0, 0, 0), rot=(0, 0, 0), size=None, smooth=False, **kw):
    fn = {"cube": bpy.ops.mesh.primitive_cube_add, "cyl": bpy.ops.mesh.primitive_cylinder_add, "sphere": bpy.ops.mesh.primitive_uv_sphere_add,
          "plane": bpy.ops.mesh.primitive_plane_add, "cone": bpy.ops.mesh.primitive_cone_add, "torus": bpy.ops.mesh.primitive_torus_add,
          "ico": bpy.ops.mesh.primitive_ico_sphere_add}[kind]
    fn(location=loc, rotation=[math.radians(a) for a in rot], **kw)
    o = bpy.context.active_object
    if size: o.scale = size
    if mat: o.data.materials.append(mat)
    if smooth: bpy.ops.object.shade_smooth()
    return o


def bevel(o, w=0.002, seg=3):
    m = o.modifiers.new("bv", "BEVEL"); m.width = w; m.segments = seg; m.limit_method = "ANGLE"; return o


def curve(points, mat, depth=0.01, name="cv", closed=False, res=2):
    cu = bpy.data.curves.new(name, "CURVE"); cu.dimensions = "3D"; cu.bevel_depth = depth; cu.bevel_resolution = res
    sp = cu.splines.new("POLY"); sp.points.add(len(points) - 1)
    for i, p in enumerate(points): sp.points[i].co = (*p, 1)
    sp.use_cyclic_u = closed
    o = bpy.data.objects.new(name, cu); bpy.context.scene.collection.objects.link(o); cu.materials.append(mat); return o


def dashed(p0, p1, mat, depth, dash, gap, name="dash"):
    p0, p1 = Vector(p0), Vector(p1); L_ = (p1 - p0).length; d = (p1 - p0).normalized(); t = 0.0; out = []
    while t < L_:
        a, b = p0 + d * t, p0 + d * min(L_, t + dash); out.append(curve([a, b], mat, depth, name)); t += dash + gap
    return out


def ring(c, r, z, mat, depth, dashed_=False, n=256, name="ring"):
    pts = [(c[0] + r * math.cos(2 * math.pi * i / n), c[1] + r * math.sin(2 * math.pi * i / n), z) for i in range(n + 1)]
    if not dashed_: return [curve(pts, mat, depth, name, closed=True)]
    out = []
    for i in range(0, n, 8): out.append(curve(pts[i:i + 5], mat, depth, name))
    return out


def tube(c, r0, r1, z0, z1, mat, segs=192, caps=True, name="tube"):
    """Open walls (and annular caps) of an airspace shell."""
    verts, faces = [], []
    def wall(r):
        b = len(verts)
        for i in range(segs):
            a = 2 * math.pi * i / segs; verts.extend([(c[0] + r * math.cos(a), c[1] + r * math.sin(a), z0), (c[0] + r * math.cos(a), c[1] + r * math.sin(a), z1)])
        for i in range(segs):
            j = (i + 1) % segs; faces.append((b + 2 * i, b + 2 * j, b + 2 * j + 1, b + 2 * i + 1))
    def cap(z):
        b = len(verts)
        for i in range(segs):
            a = 2 * math.pi * i / segs; verts.extend([(c[0] + r0 * math.cos(a), c[1] + r0 * math.sin(a), z), (c[0] + r1 * math.cos(a), c[1] + r1 * math.sin(a), z)])
        for i in range(segs):
            j = (i + 1) % segs; faces.append((b + 2 * i, b + 2 * j, b + 2 * j + 1, b + 2 * i + 1)) if r0 > 0 else faces.append((b + 2 * i + 1, b + 2 * j + 1, b + 2 * i)) if False else None
    wall(r1)
    if r0 > 0: wall(r0)
    if caps:
        for z in ([z1] + ([z0] if z0 > 0 else [])):
            b = len(verts)
            for i in range(segs):
                a = 2 * math.pi * i / segs; verts.extend([(c[0] + r0 * math.cos(a), c[1] + r0 * math.sin(a), z), (c[0] + r1 * math.cos(a), c[1] + r1 * math.sin(a), z)])
            for i in range(segs):
                j = (i + 1) % segs; faces.append((b + 2 * i, b + 2 * j, b + 2 * j + 1, b + 2 * i + 1))
    me = bpy.data.meshes.new(name); me.from_pydata(verts, [], [f for f in faces if f]); return obj(me, name, mat)


def cloud(L, seed, center=(0, 0, 0), dens=0.15, color=(0.92, 0.93, 0.95), flat=False, aniso=0.55):
    """Cumulus from build_clouds.py: metaball towers with billowed tops, noise eroded, flat base."""
    r_ = np.random.default_rng(seed); blobs = []
    for k in range(int(r_.integers(14, 22))):
        x = r_.uniform(-0.42, 0.42) * L; r = r_.uniform(0.08, 0.17) * L * (1.0 - 0.6 * abs(x) / L)
        z = r * r_.uniform(0.35, 0.9) + (0 if flat else r_.uniform(0, 0.15) * L); y = r_.uniform(-0.15, 0.15) * L
        blobs.append((x, y, z * (0.45 if flat else 1.0), r))
    small = []
    for (x, y, z, r) in blobs:
        for _ in range(int(r_.integers(10, 16))):
            t, ph = r_.uniform(0, 2 * math.pi), r_.uniform(0.0, 1.35)
            d = np.array([math.cos(t) * math.sin(ph), math.sin(t) * math.sin(ph), math.cos(ph)])
            rr = r * r_.uniform(0.28, 0.48); c = np.array([x, y, z]) + d * r * 0.86; small.append((*c, rr))
            for _ in range(3):
                t2, p2 = r_.uniform(0, 2 * math.pi), r_.uniform(0.0, 1.2)
                d2 = np.array([math.cos(t2) * math.sin(p2), math.sin(t2) * math.sin(p2), math.cos(p2)])
                small.append((*(c + d2 * rr * 0.85), rr * r_.uniform(0.3, 0.5)))
    mb = bpy.data.metaballs.new("cloud"); mb.resolution = L / 120; mb.render_resolution = L / 260; mb.threshold = 0.6
    for (x, y, z, r) in blobs + small:
        e = mb.elements.new(); e.co = (x, y, z); e.radius = r * 1.25; e.type = "BALL"
    o = bpy.data.objects.new("cloud", mb); bpy.context.scene.collection.objects.link(o); o.location = center
    m = bpy.data.materials.new("vol"); m.use_nodes = True; nt = m.node_tree; Ln = nt.links
    for n in list(nt.nodes): nt.nodes.remove(n)
    out = node(nt, "ShaderNodeOutputMaterial"); vol = node(nt, "ShaderNodeVolumePrincipled"); tc = node(nt, "ShaderNodeTexCoord")
    n1 = node(nt, "ShaderNodeTexNoise"); n1.inputs["Scale"].default_value = 9.0 / L; n1.inputs["Detail"].default_value = 8; n1.inputs["Roughness"].default_value = 0.62
    Ln.new(tc.outputs["Object"], n1.inputs["Vector"])
    n2 = node(nt, "ShaderNodeTexNoise"); n2.inputs["Scale"].default_value = 45.0 / L; n2.inputs["Detail"].default_value = 6; n2.inputs["Roughness"].default_value = 0.65
    Ln.new(tc.outputs["Object"], n2.inputs["Vector"])
    mixn = node(nt, "ShaderNodeMix", data_type="FLOAT"); mixn.inputs["Factor"].default_value = 0.4
    Ln.new(n1.outputs["Fac"], mixn.inputs[2]); Ln.new(n2.outputs["Fac"], mixn.inputs[3])
    ramp = node(nt, "ShaderNodeValToRGB"); ramp.color_ramp.elements[0].position = 0.36; ramp.color_ramp.elements[1].position = 0.56
    Ln.new(mixn.outputs[0], ramp.inputs["Fac"])
    sep = node(nt, "ShaderNodeSeparateXYZ"); Ln.new(tc.outputs["Object"], sep.inputs[0])
    base = node(nt, "ShaderNodeMapRange"); base.inputs["From Min"].default_value = 0.0; base.inputs["From Max"].default_value = L * 0.01
    Ln.new(sep.outputs["Z"], base.inputs["Value"])
    mul = node(nt, "ShaderNodeMath", operation="MULTIPLY"); Ln.new(ramp.outputs["Color"], mul.inputs[0]); Ln.new(base.outputs["Result"], mul.inputs[1])
    dn = node(nt, "ShaderNodeMath", operation="MULTIPLY"); dn.inputs[1].default_value = dens; Ln.new(mul.outputs[0], dn.inputs[0]); Ln.new(dn.outputs[0], vol.inputs["Density"])
    vol.inputs["Color"].default_value = (*color, 1); vol.inputs["Anisotropy"].default_value = aniso
    Ln.new(vol.outputs[0], out.inputs["Volume"]); o.data.materials.append(m)
    return o


def hide_drone(parts):
    for o in parts: o.hide_render = True


# ---------------------------------------------------------------- reusable sets
def runway(sc, dusk=False):
    """A runway seen from its edge: asphalt, painted marks, edge lights every 60 m (white, last 600 m amber),
    blue taxiway lights, green threshold, grass, a distant tree line. Metres; runway along +X from x=0."""
    asph = noisy("asphalt", (0.03, 0.03, 0.033), (0.06, 0.058, 0.056), 0.6, (0.22, 0.6), 0.15, scale2=40)
    grass = noisy("grass", (0.018, 0.028, 0.012), (0.045, 0.055, 0.025), 0.15, (0.8, 0.95), 0.3, scale2=25)
    paint = pbsdf("paint", (0.62, 0.62, 0.6), 0.6)
    prim("plane", grass, (1500, 0, -0.03), size=(3000, 3000, 1))
    prim("plane", asph, (1500, 0, 0), size=(1600, 23, 1))
    for i in range(60): prim("plane", paint, (60 + i * 50, 0, 0.003), size=(9, 0.45, 1))       # centre line, 18 m dashes
    for s in (-1, 1):
        prim("plane", paint, (1500, s * 21.5, 0.003), size=(1600, 0.45, 1))                    # side stripes
        for k in range(8): prim("plane", paint, (25, s * (3 + k * 2.3), 0.003), size=(15, 0.9, 1))   # threshold piano keys
    white = emis("edge_w", (1.0, 0.86, 0.62), 160.0); amber = emis("edge_a", (1.0, 0.55, 0.12), 160.0)
    blue = emis("edge_b", (0.10, 0.25, 1.0), 220.0); green = emis("thr_g", (0.1, 1.0, 0.35), 160.0)
    housing = pbsdf("lamp_post", (0.32, 0.3, 0.25), 0.5)
    def lamp(x, y, m):
        prim("cyl", housing, (x, y, 0.18), size=(0.06, 0.06, 0.18), vertices=12)
        prim("sphere", m, (x, y, 0.4), size=(0.05, 0.05, 0.05), segments=12, ring_count=8)
    for i in range(0, 41):
        x = i * 60
        for s in (-1, 1): lamp(x, s * 25, white if x < 1800 else amber)
    for k in range(-6, 7): lamp(-1.5, k * 3.5, green)
    for i in range(12):                                                                        # parallel taxiway, blue
        for s in (-1, 1):
            pass
    taxi_y = -110
    prim("plane", asph, (900, taxi_y, 0.001), size=(1000, 11, 1))
    for i in range(34):
        for s in (-1, 1): lamp(30 + i * 60, taxi_y + s * 13, blue)
    # tree line and a hangar far off
    trees = pbsdf("trees", (0.01, 0.013, 0.01), 0.95)
    for i in range(120):
        x = rng.uniform(-600, 3200); y = rng.choice([-1, 1]) * rng.uniform(900, 1400); h = rng.uniform(12, 26)
        prim("ico", trees, (x, y, h * 0.6), size=(rng.uniform(10, 22), rng.uniform(10, 22), h), subdivisions=2)
    return white


def windsock(sc, loc, az=30, lit=True):
    pole = pbsdf("pole", (0.45, 0.45, 0.45), 0.4, 0.8)
    prim("cyl", pole, (loc[0], loc[1], 3.0), size=(0.05, 0.05, 3.0), vertices=16)
    # five banded segments, tapering, slightly drooping: orange and white
    org = pbsdf("sock_o", (0.85, 0.22, 0.02), 0.7); wht = pbsdf("sock_w", (0.85, 0.85, 0.82), 0.7)
    a = math.radians(az)
    for k in range(5):
        r0 = 0.45 - k * 0.055; ln = 0.72
        d = 0.35 + k * ln + ln / 2
        x, y = loc[0] + d * math.cos(a), loc[1] + d * math.sin(a)
        c = prim("cone", org if k % 2 == 0 else wht, (x, y, 5.75 - k * 0.07), (0, 90 - 4 * k, az), radius1=r0, radius2=r0 - 0.05, depth=ln, vertices=32, end_fill_type="NOTHING")
        bpy.ops.object.shade_smooth()
    prim("torus", pole, (loc[0] + 0.35 * math.cos(a), loc[1] + 0.35 * math.sin(a), 5.75), (0, 90, az), major_radius=0.45, minor_radius=0.02)
    if lit:
        f = point(sc, (loc[0] - 2.5, loc[1] - 2.5, 7.5), 900, (1.0, 0.85, 0.65), 0.3, "SPOT", "sock_flood"); aim(f, (loc[0] + 1.5 * math.cos(a), loc[1] + 1.5 * math.sin(a), 5.6))
        f.data.spot_size = math.radians(30); f.data.spot_blend = 0.6


def weather_station(sc, loc):
    """An automated weather station (AWOS style): 10 m mast, cup anemometer and vane on a crossarm,
    a temperature shield, a small solar panel and an equipment box. Metres."""
    alu = pbsdf("alu", (0.62, 0.63, 0.65), 0.35, 1.0); dark = pbsdf("dark", (0.04, 0.04, 0.045), 0.5)
    white = pbsdf("whiteplastic", (0.75, 0.76, 0.74), 0.45)
    x, y = loc
    prim("cyl", alu, (x, y, 5.0), size=(0.06, 0.06, 5.0), vertices=20)
    for z in (1.5, 4.0, 7.0): prim("cyl", alu, (x, y, z), (0, 0, 0), size=(0.08, 0.08, 0.06), vertices=20)
    prim("cube", alu, (x, y, 9.8), size=(0.85, 0.03, 0.03))                                       # crossarm
    # anemometer on the left end: three cups on arms
    ax = x - 0.8; prim("cyl", alu, (ax, y, 10.05), size=(0.02, 0.02, 0.25), vertices=12)
    for k in range(3):
        a = 2 * math.pi * k / 3 + 0.4
        cx, cy = ax + 0.17 * math.cos(a), y + 0.17 * math.sin(a)
        prim("cyl", alu, ((ax + cx) / 2, (y + cy) / 2, 10.3), (90, 0, math.degrees(a) + 90), size=(0.006, 0.006, 0.085), vertices=8)
        c = prim("sphere", white, (cx, cy, 10.3), (0, 90, math.degrees(a) + 90), size=(0.055, 0.055, 0.055), segments=24, ring_count=12)
        bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="DESELECT"); bpy.ops.object.mode_set(mode="OBJECT")
        for v in c.data.vertices:
            if v.co.z > 0.2: v.select = True
        bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.delete(type="VERT"); bpy.ops.object.mode_set(mode="OBJECT")
        c.modifiers.new("s", "SOLIDIFY").thickness = 0.06
        bpy.ops.object.shade_smooth()
    prim("cyl", white, (ax, y, 10.3), size=(0.03, 0.03, 0.03), vertices=16)
    # wind vane on the right end
    vx = x + 0.8; prim("cyl", alu, (vx, y, 10.05), size=(0.02, 0.02, 0.25), vertices=12)
    prim("cyl", alu, (vx + 0.1, y, 10.32), (0, 90, 0), size=(0.012, 0.012, 0.42), vertices=8)
    prim("cube", white, (vx + 0.45, y, 10.36), size=(0.12, 0.004, 0.09))
    prim("cone", white, (vx - 0.33, y, 10.32), (0, -90, 0), radius1=0.03, depth=0.08, vertices=16)
    # radiation shield: a stack of white plates
    for k in range(8): prim("cyl", white, (x + 0.35, y + 0.0, 6.6 + k * 0.045), size=(0.12 - k * 0.002, 0.12 - k * 0.002, 0.008), vertices=32)
    prim("cube", alu, (x + 0.18, y, 6.75), size=(0.18, 0.015, 0.015))
    # solar panel and box
    pnl = pbsdf("panel", (0.02, 0.03, 0.06), 0.15, coat=1.0)
    prim("cube", pnl, (x, y - 0.35, 3.6), (35, 0, 0), size=(0.35, 0.02, 0.28))
    prim("cube", white, (x, y + 0.2, 1.6), size=(0.25, 0.14, 0.32))
    prim("cube", dark, (x, y, 0.08), size=(0.5, 0.5, 0.08))
    # obstruction light on top
    prim("sphere", emis("obst_r", (1.0, 0.05, 0.02), 25), (x, y, 10.75), size=(0.04, 0.04, 0.04))
    prim("cyl", alu, (x, y, 10.36), size=(0.02, 0.02, 0.4), vertices=10)


def controller():
    """A handheld remote controller: rounded body, two gimbal sticks, folded antennas, a bright screen
    with an abstract map and telemetry blocks (no text). Origin at its centre, screen facing +Z/-Y. Metres."""
    body = pbsdf("rc_body", (0.035, 0.036, 0.04), 0.42, coat=0.2); grip = noisy("rc_grip", (0.02, 0.02, 0.022), (0.035, 0.035, 0.038), 400, (0.75, 0.95), 0.3)
    alu = pbsdf("rc_alu", (0.5, 0.5, 0.52), 0.3, 1.0)
    b = prim("cube", body, (0, 0, 0), size=(0.09, 0.055, 0.016)); bevel(b, 0.012, 6); bpy.ops.object.shade_smooth()
    for s in (-1, 1):
        g = prim("cube", grip, (s * 0.085, -0.035, -0.01), (0, 0, s * 8), size=(0.03, 0.04, 0.02)); bevel(g, 0.015, 6); bpy.ops.object.shade_smooth()
        prim("cyl", alu, (s * 0.06, -0.025, 0.018), size=(0.018, 0.018, 0.004), vertices=32)            # gimbal ring
        prim("cyl", alu, (s * 0.06, -0.025, 0.03), size=(0.004, 0.004, 0.012), vertices=12)
        k = prim("cyl", grip, (s * 0.06, -0.025, 0.044), size=(0.009, 0.009, 0.004), vertices=24); bevel(k, 0.002, 3)
        a = prim("cube", body, (s * 0.06, 0.06, 0.012), (-15, 0, 0), size=(0.012, 0.045, 0.004)); bevel(a, 0.003, 3)
    scr = prim("cube", pbsdf("rc_glass", (0.0, 0.0, 0.0), 0.05, coat=1.0), (0, 0.012, 0.0165), size=(0.04, 0.028, 0.0008))
    # screen content: emissive UI layer just above the glass
    ui = bpy.data.materials.new("ui"); ui.use_nodes = True; nt = ui.node_tree; L = nt.links
    for n in list(nt.nodes): nt.nodes.remove(n)
    tc = node(nt, "ShaderNodeTexCoord"); sp = node(nt, "ShaderNodeSeparateXYZ"); L.new(tc.outputs["UV"], sp.inputs[0])
    out = node(nt, "ShaderNodeOutputMaterial"); em = node(nt, "ShaderNodeEmission")
    # base map: dark teal with grid and a magenta ring, cyan flight line
    vor = node(nt, "ShaderNodeTexWave"); vor.inputs["Scale"].default_value = 9; L.new(tc.outputs["UV"], vor.inputs["Vector"])
    r = node(nt, "ShaderNodeValToRGB"); L.new(vor.outputs["Fac"], r.inputs["Fac"]); r.color_ramp.elements[0].color = (0.004, 0.02, 0.03, 1); r.color_ramp.elements[1].color = (0.02, 0.07, 0.08, 1)
    L.new(r.outputs[0], em.inputs["Color"]); em.inputs["Strength"].default_value = 3.0; L.new(em.outputs[0], out.inputs[0])
    pl = prim("plane", ui, (0, 0.012, 0.0175), size=(0.037, 0.025, 1))
    # telemetry blocks and a flight line as separate emissive bits
    cy = emis("ui_cy", CYAN, 6.0); mg = emis("ui_mg", (0.9, 0.12, 0.6), 4.0); wt = emis("ui_w", (0.9, 0.95, 1.0), 3.0)
    for i in range(4): prim("plane", wt, (-0.03 + i * 0.016, -0.0065, 0.0177), size=(0.006, 0.0014, 1))
    for i in range(3): prim("plane", cy, (0.031, 0.02 - i * 0.008, 0.0177), size=(0.004, 0.0018, 1))
    curve([(-0.025, 0.0, 0.0178), (-0.01, 0.012, 0.0178), (0.005, 0.016, 0.0178), (0.018, 0.028, 0.0178)], cy, 0.0004, "fl")
    ring((0.006, 0.016), 0.009, 0.0178, mg, 0.0003)
    prim("cone", cy, (0.005, 0.016, 0.0179), (0, 0, -30), radius1=0.0022, depth=0.0005, vertices=3)


def tower(sc, loc, height=90.0):
    """A guyed lattice mast: triangular section from a wireframed tapered prism, red obstruction lights at intervals."""
    steel = pbsdf("steel", (0.6, 0.6, 0.62), 0.35, 0.9)
    me = bpy.data.meshes.new("mast"); n = int(height / 1.2); verts = []; faces = []
    for k in range(n + 1):
        z = k * height / n; w = 1.1 - 0.35 * z / height
        for i in range(3):
            a = 2 * math.pi * i / 3 + math.pi / 2; verts.append((w * math.cos(a), w * math.sin(a), z))
    for k in range(n):
        for i in range(3):
            j = (i + 1) % 3; a, b, c, d = 3 * k + i, 3 * k + j, 3 * (k + 1) + j, 3 * (k + 1) + i
            faces.append((a, b, c)); faces.append((a, c, d))
    me.from_pydata(verts, [], faces); o = obj(me, "mast", steel, (loc[0], loc[1], 0))
    wf = o.modifiers.new("wf", "WIREFRAME"); wf.thickness = 0.045; wf.use_relative_offset = False
    red = emis("obst", (1.0, 0.04, 0.02), 15.0)
    for z in (height * 0.33, height * 0.66, height + 0.3):
        for i in range(3 if z < height else 1):
            a = 2 * math.pi * i / 3 + math.pi / 2; w = 1.1 - 0.35 * z / height + 0.1
            prim("sphere", red, (loc[0] + (w * math.cos(a) if z < height else 0), loc[1] + (w * math.sin(a) if z < height else 0), z), size=(0.16, 0.16, 0.16))
        point(sc, (loc[0], loc[1], z), 25.0, (1.0, 0.06, 0.03), 0.3)
    guy = pbsdf("guy", (0.3, 0.3, 0.3), 0.4, 1.0)
    for z in (height * 0.33, height * 0.66, height * 0.95):
        for i in range(3):
            a = 2 * math.pi * i / 3 + math.pi / 2 + 0.3; R = 0.8 * z
            curve([(loc[0], loc[1], z), (loc[0] + R * math.cos(a), loc[1] + R * math.sin(a), 0)], guy, 0.012, "guy")
    return o


def people(sc, center, n, radius, seed=3):
    """Simple standing figures (no faces): capsule body, coat colours, a head; enough at distance and out of focus."""
    r_ = np.random.default_rng(seed); coats = [(0.06, 0.07, 0.1), (0.25, 0.04, 0.04), (0.1, 0.12, 0.08), (0.35, 0.3, 0.22), (0.02, 0.02, 0.02), (0.08, 0.14, 0.25)]
    mats = [pbsdf(f"coat{i}", c, 0.8) for i, c in enumerate(coats)]; skin = pbsdf("head", (0.2, 0.13, 0.09), 0.6)
    for k in range(n):
        a, d = r_.uniform(0, 2 * math.pi), radius * math.sqrt(r_.uniform(0, 1))
        x, y = center[0] + d * math.cos(a), center[1] + d * math.sin(a); h = r_.uniform(1.6, 1.85)
        z0 = center[2] if len(center) > 2 else 0.0
        prim("cyl", mats[int(r_.integers(0, len(mats)))], (x, y, z0 + h * 0.42), (0, 0, math.degrees(a)), size=(0.2, 0.14, h * 0.42), vertices=10)
        prim("sphere", skin, (x, y, z0 + h * 0.92), size=(0.1, 0.1, 0.12), segments=10, ring_count=6)


def ridge(y, x0, x1, h, seed, mat, n=400, name="ridge"):
    """A far ridgeline as one silhouette strip: smooth layered sines, so no blobs read as fake trees."""
    r_ = np.random.default_rng(seed); ph = r_.uniform(0, 2 * math.pi, 5); fr = [1.3, 2.9, 6.1, 13.0, 31.0]; am = [1.0, 0.45, 0.22, 0.1, 0.04]
    verts = []; faces = []
    for i in range(n + 1):
        t = i / n; x = x0 + (x1 - x0) * t
        z = h * (0.55 + 0.45 * sum(a * math.sin(f * t * 2 * math.pi + p) for a, f, p in zip(am, fr, ph)) / sum(am))
        verts += [(x, y, -1.0), (x, y, max(z, 0.5))]
    for i in range(n): faces.append((2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1))
    me = bpy.data.meshes.new(name); me.from_pydata(verts, [], faces); return obj(me, name, mat)




# ---------------------------------------------------------------- M6 shots

def edge_row(y, x0, x1, step, mat, z=0.25, r=0.06):
    for x in np.arange(x0, x1, step): prim("sphere", mat, (float(x), y, z), size=(r, r, r), segments=10, ring_count=6)


def s_dash(portrait=False):   # study Home: the drone hovering over its lit pad, the airfield lights on the horizon
    sc, root, parts = fresh(); link_pad(sc)
    drone_state(root, (0, 0, 0.4), (3, -2, 18), spin=True, nav=True, strobe=0, status=True)
    sky(sc, (0.014, 0.02, 0.032), (0.0012, 0.0018, 0.005), env=0.5, stars=0.8, glow=(80, (0.05, 0.04, 0.04), 6))
    moon(sc); rim(sc, parts, az=-60, el=22, energy=8.0)
    edge = emis("d_edge", (1.0, 0.8, 0.55), 120.0); blue = emis("d_blue", (0.1, 0.25, 1.0), 160.0)
    edge_row(90, -160, 160, 6.0, edge, 0.3, 0.09); edge_row(62, -120, 120, 9.0, blue, 0.25, 0.08)
    windsock(sc, (-22, 70), az=40, lit=True)
    land = noisy("far_field", (0.005, 0.008, 0.005), (0.013, 0.018, 0.01), 0.1, (0.8, 0.95), 0.2, scale2=3)
    prim("plane", land, (0, 0, -0.02), size=(400, 400, 1))
    ridge(260, -400, 400, 14, 5, pbsdf("d_ridge", (0.012, 0.014, 0.016), 0.95), name="ridge")
    if portrait:
        camera(sc, (0.06, -0.98, 0.24), (0.0, 0.0, 0.36), lens=26, fstop=2.0, focus=(0, 0, 0.4), shift=(0, 0.1))
    else:
        camera(sc, (0.05, -1.3, 0.22), (0.0, 0.0, 0.3), lens=30, fstop=2.0, focus=(0, 0, 0.4), shift=(-0.21, 0.0))
    return dict(ev=1.15)


def s_lab():   # Lab: the drone on a dark turntable under a cyan scan ring, a studio floor with a faint grid
    sc, root, parts = fresh()
    drone_state(root, (0, 0, 0.06), (0, 0, 28), spin=False, nav=True, status=True)
    sky(sc, (0.006, 0.008, 0.012), (0.002, 0.003, 0.005), env=0.15)
    floor = noisy("studio", (0.006, 0.007, 0.009), (0.012, 0.014, 0.017), 6, (0.22, 0.38), 0.03, scale2=60)
    prim("plane", floor, (0, 0, 0), size=(12, 12, 1))
    grid = emis("grid", CYAN, 0.35)
    for i in range(-16, 17):
        curve([(i * 0.25, -4, 0.0004), (i * 0.25, 4, 0.0004)], grid, 0.0007, "g")
        curve([(-4, i * 0.25, 0.0004), (4, i * 0.25, 0.0004)], grid, 0.0007, "g")
    plinth = pbsdf("plinth", (0.02, 0.021, 0.024), 0.35, coat=0.3)
    t = prim("cyl", plinth, (0, 0, 0.03), size=(0.36, 0.36, 0.03), vertices=128); bevel(t, 0.004, 3)
    edge = emis("plinth_led", CYAN, 6.0)
    prim("torus", edge, (0, 0, 0.058), major_radius=0.357, minor_radius=0.0016, major_segments=256)
    scan = emis("scan", CYAN, 9.0)
    prim("torus", scan, (0, 0, 0.12), major_radius=0.33, minor_radius=0.0013, major_segments=256)
    sheet = glass_volume("scan_sheet", CYAN, 0.25, 0.3)
    prim("cyl", sheet, (0, 0, 0.12), size=(0.33, 0.33, 0.0004), vertices=256)
    key = bpy.data.lights.new("key", "AREA"); key.energy = 22; key.size = 1.6; key.color = (0.95, 0.97, 1.0)
    k = bpy.data.objects.new("key", key); k.location = (-0.9, 0.5, 1.1); sc.collection.objects.link(k); aim(k, (0, 0, 0.1))
    rim(sc, parts, az=150, el=14, energy=4.0)
    point(sc, (0.0, 0.9, 0.4), 6, (0.3, 0.75, 1.0), 0.3, "POINT", "back")
    camera(sc, (0.95, -0.82, 0.36), (0.0, 0.0, 0.1), lens=55, fstop=2.8, focus=(0, 0, 0.1), shift=(-0.2, 0.0))
    return dict(ev=1.1)


def s_practice():   # Practice: a long exposure of a slalom run around cones, nav light trails, the drone frozen at the end
    sc, root, parts = fresh()
    path = []
    for t in np.linspace(0, 1, 240):
        x = -9.0 + 9.0 * t; y = 1.1 * math.sin(t * 3 * math.pi); z = 1.0 + 0.35 * t + 0.08 * math.sin(t * 5 * math.pi)
        path.append(Vector((x, y, z)))
    end, prev = path[-1], path[-6]
    tang = (end - prev).normalized(); yaw = math.degrees(math.atan2(tang.y, tang.x)) - 90
    drone_state(root, tuple(end), (6, -18, yaw), spin=True, nav=True, strobe=0, status=True)
    sky(sc, (0.014, 0.02, 0.032), (0.0012, 0.0018, 0.005), env=0.45, stars=0.9); moon(sc); rim(sc, parts, az=-40, el=18, energy=9.0)
    red = emis("tr_red", (1.0, 0.06, 0.04), 7.0); green = emis("tr_green", (0.08, 1.0, 0.25), 7.0); white = emis("tr_white", (1.0, 0.95, 0.9), 3.0)
    for off, m in ((0.2, red), (-0.2, green)):
        pts = []
        for i, p in enumerate(path[:-2]):
            tg = (path[min(i + 1, len(path) - 1)] - p).normalized(); side = Vector((-tg.y, tg.x, 0)).normalized()
            pts.append(tuple(p + side * off * 0.8 + Vector((0, 0, 0.03))))
        curve(pts, m, 0.0035, "trail")
    curve([tuple(p + Vector((0, 0, 0.07))) for p in path[:-2]], white, 0.002, "trail_w")
    grass = noisy("grass", (0.005, 0.009, 0.004), (0.014, 0.02, 0.009), 0.4, (0.8, 0.95), 0.3, scale2=30)
    prim("plane", grass, (0, 0, 0), size=(800, 800, 1))
    cone = pbsdf("cone", (0.9, 0.22, 0.02), 0.5); band = pbsdf("cone_band", (0.85, 0.85, 0.82), 0.25)
    for k, x in enumerate((-7.5, -4.5, -1.5)):
        y = -1.6 if k % 2 == 0 else 1.6
        prim("cone", cone, (x, y, 0.23), radius1=0.16, radius2=0.025, depth=0.46, vertices=48)
        prim("cyl", band, (x, y, 0.26), size=(0.094, 0.094, 0.035), vertices=48)
        prim("cube", cone, (x, y, 0.01), size=(0.2, 0.2, 0.01))
    lamp = point(sc, (-3.0, -5.0, 4.0), 260, (1.0, 0.72, 0.42), 0.4, "SPOT", "field_lamp"); aim(lamp, (-3.5, 0, 0)); lamp.data.spot_size = math.radians(70); lamp.data.spot_blend = 0.8
    ridge(300, -500, 500, 16, 9, pbsdf("p_ridge", (0.01, 0.012, 0.013), 0.95), name="ridge")
    town = emis("p_town", (1.0, 0.7, 0.35), 20.0)
    for i in range(60): prim("sphere", town, (rng.uniform(-400, 400), rng.uniform(220, 290), rng.uniform(0.5, 3)), size=(0.4, 0.4, 0.4), segments=6, ring_count=4)
    camera(sc, (1.7, -2.5, 0.95), tuple(end), lens=30, fstop=4.0, focus=tuple(end), shift=(-0.22, 0.02))
    return dict(ev=1.1)


def s_exams():   # Exams: test day at the runway threshold, edge lights running to the horizon, the drone holding steady
    sc, root, parts = fresh()
    runway(sc)
    sky(sc, (0.016, 0.022, 0.036), (0.0012, 0.0018, 0.005), env=0.4, stars=0.7, glow=(5, (0.07, 0.05, 0.04), 10)); moon(sc, 0.12)
    C = Vector((-22.0, -16.0, 1.5)); T = Vector((400.0, 4.0, 0.0))
    d = (T - C).normalized(); right = Vector((d.y, -d.x, 0)).normalized()
    pos = C + d * 2.2 + right * 0.52 + Vector((0, 0, 0.12))
    yaw = math.degrees(math.atan2(-d.y, -d.x)) - 90 + 35
    drone_state(root, tuple(pos), (2, -3, yaw), spin=True, nav=True, strobe=0, status=True)
    rim(sc, parts, az=math.degrees(math.atan2(d.y, d.x)), el=12, energy=9.0)
    windsock(sc, (140, -40), az=200, lit=True)
    camera(sc, tuple(C), tuple(T), lens=35, fstop=2.0, focus=tuple(pos), shift=(0, 0.06))
    return dict(ev=1.15)


def s_more():   # More: the folded drone on the bench with its controller and a spare battery under a warm lamp
    sc, root, parts = fresh(folded=True)
    drone_state(root, (0, 0, 0.0), (0, 0, -24), spin=False, nav=False, status=True)
    sky(sc, (0.01, 0.012, 0.018), (0.004, 0.005, 0.009), env=0.25)
    bench = noisy("bench", (0.035, 0.026, 0.018), (0.075, 0.055, 0.036), 2, (0.38, 0.6), 0.05, scale2=80)
    prim("plane", bench, (0, 0, -0.001), size=(3, 3, 1))
    mat_ = noisy("benchmat", (0.008, 0.012, 0.016), (0.014, 0.02, 0.026), 30, (0.7, 0.9), 0.06)
    prim("plane", mat_, (0.05, 0.02, 0.0), size=(0.42, 0.28, 1))
    grid = emis("matgrid", (0.2, 0.55, 0.7), 0.18)
    for i in range(-8, 9): curve([(0.05 + i * 0.05, -0.26, 0.0006), (0.05 + i * 0.05, 0.3, 0.0006)], grid, 0.0004, "mg")
    for i in range(-5, 6): curve([(-0.37, 0.02 + i * 0.05, 0.0006), (0.47, 0.02 + i * 0.05, 0.0006)], grid, 0.0004, "mg")
    before = set(bpy.data.objects)
    controller()
    pivot = bpy.data.objects.new("rc_pivot", None); sc.collection.objects.link(pivot)
    for o in set(bpy.data.objects) - before:
        if o is not pivot and o.type in ("MESH", "CURVE"): o.parent = pivot
    pivot.location = (0.21, 0.13, 0.023); pivot.rotation_euler = (0, 0, math.radians(18)); pivot.scale = (1.0, 1.0, 1.0)
    bat = bpy.data.objects.get("battery"); bpy.context.view_layer.update()
    spare = [o for o in desc(bat) if o.type == "MESH"] if bat else []
    piv_b = bpy.data.objects.new("spare_pivot", None); sc.collection.objects.link(piv_b)
    if spare:
        c0 = bat.matrix_world.translation.copy(); piv_b.location = c0; bpy.context.view_layer.update()
        for src in spare:
            cp = src.copy(); cp.data = src.data.copy(); sc.collection.objects.link(cp); mw = src.matrix_world.copy()
            cp.parent = piv_b; cp.matrix_world = mw
        lo = min((piv_b.matrix_world.inverted() @ (c.matrix_world @ Vector(v))).z for c in piv_b.children for v in c.bound_box)
        piv_b.location = (0.02, -0.2, -lo + 0.001); piv_b.rotation_euler = (0, 0, math.radians(62))
    lamp = point(sc, (0.35, -0.45, 0.65), 8, (1.0, 0.8, 0.58), 0.15, "SPOT", "work"); aim(lamp, (0.05, 0, 0)); lamp.data.spot_size = math.radians(65); lamp.data.spot_blend = 0.85
    point(sc, (-0.7, 0.5, 0.35), 10, (0.55, 0.72, 1.0), 0.4, "POINT", "fill")
    rim(sc, parts, 130, 22, 3.5)
    camera(sc, (0.66, -0.62, 0.34), (0.08, 0.02, 0.03), lens=50, fstop=2.8, focus=(0.02, 0.0, 0.04), shift=(-0.25, 0.035))
    return dict(ev=1.0)


SHOTS = {
    "b_dash": (2400, 1350, lambda: s_dash(False)), "b_dash-p": (1080, 1920, lambda: s_dash(True)),
    "b_lab": (2400, 800, s_lab), "b_practice": (2400, 800, s_practice), "b_exams": (2400, 800, s_exams), "b_more": (2400, 800, s_more),
}



# ---------------------------------------------------------------- post (same order as PF3: bloom, exposure, neutral, sRGB)
def box(a, r, axis):
    c = np.cumsum(np.pad(a, [(r + 1, r) if i == axis else (0, 0) for i in range(a.ndim)], mode="edge"), axis=axis)
    n = a.shape[axis]
    return (np.take(c, range(2 * r + 1, 2 * r + 1 + n), axis=axis) - np.take(c, range(0, n), axis=axis)) / (2 * r + 1)


def gblur(a, r):
    for _ in range(3): a = box(box(a, r, 0), r, 1)
    return a


def bloom(img, thr=1.0, intensity=0.7):
    lum = img.max(axis=2, keepdims=True); k = np.clip((lum - thr) / np.maximum(lum, 1e-6), 0, 1); bright = img * k
    acc = np.zeros_like(img); H, W = img.shape[:2]; s = max(1, round(W / 1280))
    for f, wgt in ((2, 0.35), (4, 0.3), (8, 0.2), (16, 0.15)):
        f = f * s; h2, w2 = H // f, W // f
        d = bright[:h2 * f, :w2 * f].reshape(h2, f, w2, f, 3).mean(axis=(1, 3)); d = gblur(d, 2)
        u = np.repeat(np.repeat(d, f, 0), f, 1); u = gblur(u, max(1, f // 2)); acc[:h2 * f, :w2 * f] += u * wgt
    return img + acc * intensity


def neutral(c):
    start = 0.8 - 0.04; desat = 0.15
    x = c.min(axis=2, keepdims=True); off = np.where(x < 0.08, x - 6.25 * x * x, 0.04); c = c - off
    peak = c.max(axis=2, keepdims=True); d = 1 - start; newpeak = 1 - d * d / (peak + d - start)
    comp = c * (newpeak / np.maximum(peak, 1e-6)); g = 1 - 1 / (desat * (peak - newpeak) + 1); comp = comp * (1 - g) + newpeak * g
    return np.where(peak < start, c, comp)


def srgb(c):
    c = np.clip(c, 0, 1); return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def render(name, W, H, opts):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    if A.gpu:
        prefs.compute_device_type = "OPTIX"; prefs.get_devices()
        for d in prefs.devices: d.use = d.type == "OPTIX"
        sc.cycles.device = "GPU"
    else:
        prefs.compute_device_type = "NONE"; sc.cycles.device = "CPU"
    sc.cycles.samples = A.samples; sc.cycles.use_adaptive_sampling = True; sc.cycles.adaptive_threshold = 0.012
    sc.cycles.use_denoising = True; sc.cycles.denoiser = "OPENIMAGEDENOISE"
    sc.cycles.max_bounces = 8; sc.cycles.transparent_max_bounces = 16
    sc.cycles.caustics_reflective = False; sc.cycles.caustics_refractive = False; sc.cycles.sample_clamp_indirect = 8.0
    sc.render.resolution_x, sc.render.resolution_y = int(W * A.scale), int(H * A.scale); sc.render.resolution_percentage = 100
    sc.view_settings.view_transform = "Standard"; sc.view_settings.look = "None"; sc.view_settings.exposure = 0
    sc.render.film_transparent = False; sc.render.use_motion_blur = False
    s = sc.render.image_settings; s.file_format = "OPEN_EXR"; s.color_depth = "32"; s.exr_codec = "ZIP"
    p = os.path.join(A.out, name + ".exr"); sc.render.filepath = p
    bpy.ops.render.render(write_still=True)
    im = bpy.data.images.load(p); im.colorspace_settings.name = "Non-Color"
    w_, h_ = sc.render.resolution_x, sc.render.resolution_y
    px = np.array(im.pixels[:], dtype=np.float32).reshape(h_, w_, 4)[::-1, :, :3].copy()
    px = bloom(px, 1.0, 0.7) * opts.get("ev", 1.0)
    yy, xx = np.mgrid[0:h_, 0:w_]; r2 = ((xx - w_ / 2) / (w_ / 2)) ** 2 + ((yy - h_ / 2) / (w_ / 2)) ** 2
    px *= (1 - 0.12 * np.clip(r2, 0, 1.5))[..., None]
    out = srgb(neutral(px)).astype(np.float16)
    np.save(os.path.join(A.out, name + ".npy"), out)
    print("SHOT", name, w_, h_, flush=True)


names = [n for n in SHOTS if not A.only or n in A.only.split(",")]
for n in names:
    W, H, fn = SHOTS[n]
    opts = fn() or {}
    render(n, W, H, opts)
