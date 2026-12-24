"""Revision 8, plan row 10: Cycles hero stills and posters at each page's opening camera, and the compare references
for gate G7.

Input (from tools/sky-export.mjs, run in the cloud against the build): IN/<scene>.scene.json, IN/<scene>_sky.exr,
IN/<scene>/<size>_{A,B}.png, _plate.exr, _fog.exr, _mask.json, _subject.png, IN/store/* (geometry and textures by hash).
The scene is the page's own scene as three.js holds it at the opening shot (kit geometry, code made props, instances,
materials, the kit's grime patch); the ground is the page's ground shader's own albedo, read in cascades from above.

Light, the physical part: the page's sun as a sun lamp (three's intensity is irradiance, W/m2 in Cycles), the page's
own sky (cube rendered at the camera, sun disc taken out, it is the lamp) as the world for lighting and reflections, the
page's backdrop plate for the camera rays (pixel exact sky, horizon ring and clouds). The page's hemisphere and ambient
fill lights are not physical and are not used: Cycles takes sky light and bounce from the scene itself.
Look, the page's part, in numpy after the render: the page's own fog per pixel, then its post chain as the page runs
it (mipmap bloom, vignette, neutral tone map with exposure, brightness and contrast, saturation, clamp, sRGB), then the
page's lesson overlays (the page's frame with overlays minus without) on the posters only.

Outputs in OUT: <scene>_poster.png (1920x1200 final, 480x300 proof), <scene>_poster-p.png (780x980 / 195x245),
<scene>_ref.png (1440x900 / 360x225, no overlays: the G7 compare reference), linear EXR masters in OUT/exr, and with
--stage final lossless WebP of the posters. --gates writes OUT/stills.report.json and the proof contact sheet.

    nice -n 10 /home/user/bpyenv/bin/python blender/r8/stills.py -- --in /tmp/r8/out/stills --out /tmp/r8/out/stills --stage proof --threads 2
    blender -b --factory-startup -P blender/r8/stills.py -- --in r8/stills --out r8/out/stills --stage final --gpu
"""
import bpy, os, sys, json, math, zlib, time, hashlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import common as K

REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
SCENES = ["airport", "weather", "rules", "performance", "operations", "drone-lab", "asset"]
# what each render is: name, export size, file size at final stage
OUTS = {"poster": ("poster", 1920, 1200), "phone": ("poster-p", 780, 980), "ref": ("ref", 1440, 900)}
FINAL_SAMPLES = 1024


def extra(ap):
    ap.add_argument("--in", dest="inp", default="")
    ap.add_argument("--proofs", default="")
    ap.add_argument("--scene", default="")
    ap.add_argument("--what", default="poster,phone,ref")
    ap.add_argument("--kit", default="", help="folder of final kit files named as in public/ (e.g. field/leaves_color.webp); used in place of the captured copies")
    ap.add_argument("--gates", action="store_true", help="numbers and contact sheet only, no render")
    ap.add_argument("--no-dof", action="store_true")
    ap.add_argument("--post", action="store_true", help="the page's part only, on EXRs already rendered (the cloud, after the PC run)")
    ap.add_argument("--probe-world", action="store_true", help="diagnosis only: light everything with the page's own probe file (J env) instead of its sky; drone-lab measured 3x too bright, because the page's pad and asphalt take that probe at envMapIntensity 0.4 to 0.8 beside their baked lightmaps")
    ap.add_argument("--probe-grey", action="store_true", help="diagnosis only: the page ground as a 0.5 grey Lambert surface, written as <scene>_<size>_grey.exr (no post)")


A = K.args(extra)
# paths: relative ones are taken from the repo root (the PC runs this from any folder); the default --out is the cloud's
# /tmp/r8/out/stills here and the repo's r8/out/stills anywhere else
def _rp(p): return p if (not p or os.path.isabs(p) or p.startswith(("/", "\\"))) else os.path.join(REPO, p)
_default_out = os.path.normpath(A.out) == os.path.normpath("/tmp/r8/out")
if _default_out: A.out = "/tmp/r8/out/stills" if os.path.isdir("/tmp/r8/out") else os.path.join(REPO, "r8", "out", "stills")
A.out = _rp(A.out); A.inp = _rp(A.inp); A.proofs = _rp(A.proofs); A.kit = _rp(A.kit)
os.makedirs(os.path.join(A.out, "exr"), exist_ok=True)
INP = A.inp or (os.path.join(REPO, "r8", "stills") if os.path.isdir(os.path.join(REPO, "r8", "stills")) else A.out)
PROOFS = A.proofs or (os.path.join(os.path.dirname(os.path.dirname(A.out)), "proofs", "stills") if A.stage == "proof" else os.path.join(A.out, "check"))
os.makedirs(PROOFS, exist_ok=True)
SCALE = A.scale

# three.js (y up, -z north) to Blender (z up, y north)
C4 = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], np.float64)
def m4(e): return np.array(e, np.float64).reshape(4, 4).T        # three's column major elements to a matrix
def MX(M):
    from mathutils import Matrix
    return Matrix(np.asarray(M, np.float64).tolist())        # (a list of numpy rows is silently ignored by matrix_world)
def bvec(v): return np.array([v[0], -v[2], v[1]], np.float64)


# ------------------------------------------------------------------------------------------------ images
_imgs = {}
def kit_override(rel):
    if not A.kit or not rel: return None
    r = rel[7:] if rel.startswith("public/") else rel
    for cand in (os.path.join(A.kit, r), os.path.join(A.kit, os.path.basename(r))):
        for ext in ("", ".png", ".webp", ".exr"):
            p = os.path.splitext(cand)[0] + ext if ext else cand
            if os.path.exists(p): return p
    return None


def image(path, cs="Non-Color"):
    key = (path, cs)
    if key in _imgs: return _imgs[key]
    im = bpy.data.images.load(path, check_existing=False); im.colorspace_settings.name = cs
    if path.lower().endswith(".exr"): im.colorspace_settings.name = "Non-Color"
    _imgs[key] = im; return im


def tex_image(T, tid, cs):
    t = T.get(tid)
    if not t or t.get("missing"): return None
    p = kit_override(t.get("src"))
    if not p and t.get("file"): p = os.path.join(INP, t["file"])
    if (not p or not os.path.exists(p)) and t.get("src"): p = os.path.join(REPO, t["src"])
    if not p or not os.path.exists(p): return None
    if p.endswith(".raw.z"): return None
    return image(p, "sRGB" if cs == "srgb" else "Non-Color")


def np_image(name, a):
    """float HxWx3 (rows top first) to a packed float image."""
    h, w = a.shape[:2]; im = bpy.data.images.new(name, w, h, float_buffer=True, alpha=True)
    rgba = np.ones((h, w, 4), np.float32); rgba[..., :3] = a[::-1]
    im.pixels.foreach_set(rgba.ravel()); im.colorspace_settings.name = "Non-Color"; im.pack(); return im


def read_exr(path):
    im = bpy.data.images.load(path, check_existing=False); im.colorspace_settings.name = "Non-Color"
    w, h = im.size; a = np.empty(w * h * 4, np.float32); im.pixels.foreach_get(a); bpy.data.images.remove(im)
    return a.reshape(h, w, 4)[::-1].copy()          # rows top first


def read_png(path):
    im = bpy.data.images.load(path, check_existing=False); im.colorspace_settings.name = "Non-Color"
    w, h = im.size; c = im.channels; a = np.empty(w * h * 4, np.float32); im.pixels.foreach_get(a); bpy.data.images.remove(im)
    return a.reshape(h, w, 4)[::-1].copy()


def write_png(path, a, depth="8"):
    h, w = a.shape[:2]; im = bpy.data.images.new("_o", w, h, float_buffer=True, alpha=False)
    im.colorspace_settings.name = "Non-Color"; rgba = np.ones((h, w, 4), np.float32); rgba[..., :3] = np.clip(a[::-1], 0, 1)
    im.pixels.foreach_set(rgba.ravel()); sc = bpy.context.scene; s = sc.render.image_settings
    old = (s.file_format, s.color_depth, s.color_mode)
    if path.endswith(".webp"): s.file_format = "WEBP"; s.color_mode = "RGB"; s.quality = 100
    else: s.file_format = "PNG"; s.color_depth = depth; s.color_mode = "RGB"
    im.filepath_raw = path; im.save_render(path, scene=sc); s.file_format, s.color_depth, s.color_mode = old
    bpy.data.images.remove(im)


def write_exr(path, a):
    """linear float EXR. (Image.save() on a generated float image writes it display encoded in 5.2: 0.3 comes back as
    0.58. save_render with the linear colour management override keeps the values: measured 0.3 -> 0.30001.)"""
    h, w = a.shape[:2]; im = bpy.data.images.new("_x", w, h, float_buffer=True, alpha=False)
    rgba = np.ones((h, w, 4), np.float32); rgba[..., :3] = a[::-1, :, :3]
    im.pixels.foreach_set(rgba.ravel()); sc = bpy.context.scene; s = sc.render.image_settings
    old = (s.file_format, s.color_depth, s.color_mode, s.exr_codec)
    s.file_format = "OPEN_EXR"; s.color_depth = "32"; s.color_mode = "RGB"; s.exr_codec = "ZIP"
    try: s.color_management = "OVERRIDE"; s.linear_colorspace_settings.name = "Linear Rec.709"
    except Exception: pass
    im.save_render(path, scene=sc); s.file_format, s.color_depth, s.color_mode, s.exr_codec = old
    bpy.data.images.remove(im)
    chk = read_exr(path)[..., :3]
    if not np.allclose(chk, a[..., :3], rtol=1e-3, atol=1e-4): raise RuntimeError("write_exr: values changed on save " + path)


# ------------------------------------------------------------------------------------------------ geometry
def load_geo(meta):
    raw = zlib.decompress(open(os.path.join(INP, meta["file"]), "rb").read())
    def arr(at, dt): o, n = at; return np.frombuffer(raw[o:o + n], dt)
    at = {k: arr(v["at"], np.float32).reshape(v["n"], v["s"]) for k, v in meta["attrs"].items()}
    nv = len(at["position"])
    idx = arr(meta["index"], np.uint32).astype(np.int64) if meta["index"] else np.arange(nv, dtype=np.int64)
    s0, cnt = meta["drawRange"]; cnt = len(idx) if cnt is None or cnt > len(idx) else int(cnt)
    tri_ids = np.arange(len(idx) // 3)
    grp = np.zeros(len(idx) // 3, np.int32)
    for st, c, mi in meta["groups"] or []:
        if c is None: c = len(idx) - st
        grp[st // 3:(st + c) // 3] = mi
    keep = (tri_ids * 3 >= s0) & (tri_ids * 3 < s0 + cnt)
    tri = idx[:len(idx) // 3 * 3].reshape(-1, 3)
    good = keep & (tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])
    return at, tri[good], grp[good]


_meshes = {}
def mesh_for(gid, G, flat=False):
    key = (gid, flat)
    if key in _meshes: return _meshes[key]
    at, tri, grp = load_geo(G[gid])
    me = bpy.data.meshes.new("g_" + gid[:8]); nv = len(at["position"]); nt = len(tri)
    me.vertices.add(nv); me.vertices.foreach_set("co", at["position"].astype(np.float32).ravel())
    me.loops.add(nt * 3); me.loops.foreach_set("vertex_index", tri.ravel().astype(np.int32))
    me.polygons.add(nt); me.polygons.foreach_set("loop_start", np.arange(0, nt * 3, 3, dtype=np.int32))
    me.update(calc_edges=True)
    if nt: me.polygons.foreach_set("material_index", grp.astype(np.int32))
    lv = tri.ravel()
    for k, nm in (("uv", "UV0"), ("uv1", "UV1"), ("uv2", "UV2")):
        if k in at:
            uvl = me.uv_layers.new(name=nm); uvl.data.foreach_set("uv", at[k][lv, :2].astype(np.float32).ravel())
    if "uv" not in at: me.uv_layers.new(name="UV0")
    for k, nm in (("color", "Col"), ("_bake", "bake"), ("_cm", "cm")):
        if k in at:
            c = at[k]; rgba = np.ones((nv, 4), np.float32); rgba[:, :c.shape[1]] = c[:, :4]
            if k == "_cm": rgba[:, :3] = eotf(rgba[:, :3])      # the kit stores the colour sRGB encoded (field.ts decodes it)
            ca = me.color_attributes.new(nm, "FLOAT_COLOR", "POINT"); ca.data.foreach_set("color", rgba.ravel())
    if "normal" in at and not flat and nt:
        me.polygons.foreach_set("use_smooth", np.ones(nt, bool))
        n = at["normal"].astype(np.float64); l = np.linalg.norm(n, axis=1, keepdims=True); n = n / np.maximum(l, 1e-9)
        try: me.normals_split_custom_set_from_vertices(n.astype(np.float32))
        except Exception as e: print("normals", gid, e)
    _meshes[key] = (me, "color" in at, "_bake" in at, "_cm" in at); return _meshes[key]


# ------------------------------------------------------------------------------------------------ materials
WRAP = {1000: "REPEAT", 1001: "EXTEND", 1002: "MIRROR"}
def nn(nt, t, x=0, y=0, **kw):
    n = nt.nodes.new(t); n.location = (x, y)
    for k, v in kw.items(): setattr(n, k, v)
    return n


def sample(nt, T, ref, cs, x, y):
    """Image node for a three texture reference: UV channel, uv transform (texture.matrix), flipY, wrap."""
    im = tex_image(T, ref["id"], cs)
    if im is None: return None
    L = nt.links
    uv = nn(nt, "ShaderNodeUVMap", x - 900, y, uv_map=["UV0", "UV1", "UV2", "UV0"][min(3, ref.get("channel", 0))])
    e = ref["matrix"]; sep = nn(nt, "ShaderNodeSeparateXYZ", x - 720, y); L.new(uv.outputs[0], sep.inputs[0])
    def lin(a, b, c, yy):   # a u + b v + c
        m1 = nn(nt, "ShaderNodeMath", x - 560, yy, operation="MULTIPLY_ADD"); m1.inputs[1].default_value = a; m1.inputs[2].default_value = c
        L.new(sep.outputs[0], m1.inputs[0])
        m2 = nn(nt, "ShaderNodeMath", x - 400, yy, operation="MULTIPLY_ADD"); m2.inputs[1].default_value = b
        L.new(sep.outputs[1], m2.inputs[0]); L.new(m1.outputs[0], m2.inputs[2]); return m2
    u2 = lin(e[0], e[3], e[6], y + 60); v2 = lin(e[1], e[4], e[7], y - 60)
    if not ref.get("flipY"):
        f = nn(nt, "ShaderNodeMath", x - 260, y - 60, operation="SUBTRACT"); f.inputs[0].default_value = 1.0; L.new(v2.outputs[0], f.inputs[1]); v2 = f
    cmb = nn(nt, "ShaderNodeCombineXYZ", x - 140, y); L.new(u2.outputs[0], cmb.inputs[0]); L.new(v2.outputs[0], cmb.inputs[1])
    it = nn(nt, "ShaderNodeTexImage", x, y, image=im, interpolation="Linear")
    it.extension = WRAP.get(ref.get("wrapS", 1001), "EXTEND"); L.new(cmb.outputs[0], it.inputs[0]); return it


def mul(nt, a, b, x, y, mode="MULTIPLY"):
    m = nn(nt, "ShaderNodeMix", x, y, data_type="RGBA", blend_type=mode); m.inputs[0].default_value = 1.0
    nt.links.new(a, sock(m.inputs, "A_Color")); nt.links.new(b, sock(m.inputs, "B_Color")); return sock(m.outputs, "Result_Color")


def sock(coll, ident):
    for x in coll:
        if x.identifier == ident: return x
    raise KeyError(ident)


_mats = {}
def material(rec, T, vcol, icol, vbake, vcm=False):
    """three material -> Principled BSDF; the field kit's patch (scene-kit/field.ts) as nodes: grime (UV1 map or the
    per vertex bake's G), roughness x bake A + 0.25 grime, per vertex colour x sRGB decoded _cm RGB, metalness x _cm A."""
    key = (rec["id"], vcol, icol, vbake, vcm)
    if key in _mats: return _mats[key]
    m = bpy.data.materials.new(rec.get("name") or rec["type"]); m.use_nodes = True
    nt = m.node_tree; nt.nodes.clear(); L = nt.links
    out = nn(nt, "ShaderNodeOutputMaterial", 900, 0)
    maps = rec.get("maps", {})
    col = rec.get("color") or [1, 1, 1]
    basic = rec["type"] == "MeshBasicMaterial"
    rgb = nn(nt, "ShaderNodeRGB", -600, 400); rgb.outputs[0].default_value = (*col[:3], 1); base = rgb.outputs[0]; alpha = None
    if "map" in maps:
        it = sample(nt, T, maps["map"], maps["map"]["cs"], -400, 500)
        if it: base = mul(nt, base, it.outputs[0], -200, 400); alpha = it.outputs[1]
    if vcol and rec.get("vertexColors"):
        ca = nn(nt, "ShaderNodeVertexColor", -400, 250, layer_name="Col"); base = mul(nt, base, ca.outputs[0], -150, 300)
    if icol:
        ia = nn(nt, "ShaderNodeAttribute", -400, 150, attribute_type="INSTANCER", attribute_name="icol"); base = mul(nt, base, ia.outputs[0], -100, 200)
    if "alphaMap" in maps:
        it = sample(nt, T, maps["alphaMap"], "", -400, -700)
        if it: alpha = it.outputs[0] if alpha is None else mul(nt, alpha, it.outputs[0], -200, -700)
    # alpha: opacity x texture alpha; alpha test is a hard cut (three discards below alphaTest)
    a_out = None
    op = rec.get("opacity", 1.0) if rec.get("transparent") else 1.0
    if alpha is not None and (rec.get("alphaTest", 0) > 0 or rec.get("transparent")):
        a_out = alpha
        if rec.get("alphaTest", 0) > 0:
            g = nn(nt, "ShaderNodeMath", 0, -500, operation="GREATER_THAN"); g.inputs[1].default_value = rec["alphaTest"] - 1e-4; L.new(a_out, g.inputs[0]); a_out = g.outputs[0]
        if op < 1:
            g2 = nn(nt, "ShaderNodeMath", 100, -500, operation="MULTIPLY"); g2.inputs[1].default_value = op; L.new(a_out, g2.inputs[0]); a_out = g2.outputs[0]
    if basic:
        em = nn(nt, "ShaderNodeEmission", 400, 0); L.new(base, em.inputs[0]); em.inputs[1].default_value = 1.0; sh = em.outputs[0]
    else:
        b = nn(nt, "ShaderNodeBsdfPrincipled", 400, 0); sh = b.outputs[0]
        lam = rec["type"] in ("MeshLambertMaterial",)
        rough = 1.0 if lam else (rec.get("roughness") if rec.get("roughness") is not None else 0.5)
        if rec["type"] == "MeshPhongMaterial": rough = 0.45
        metal = rec.get("metalness") or 0.0
        grime = None
        if rec.get("patch", {}).get("grime"):
            it = sample(nt, T, rec["patch"]["grime"], "", -400, -150)
            if it: grime = it.outputs[0]
        bake_a = None
        if vbake:
            ba = nn(nt, "ShaderNodeVertexColor", -400, -150, layer_name="bake"); sp = nn(nt, "ShaderNodeSeparateColor", -250, -150)
            L.new(ba.outputs[0], sp.inputs[0]); bake_a = ba.outputs[1]
            if grime is None: grime = sp.outputs[1]
        cm = None
        if vcm:
            cma = nn(nt, "ShaderNodeVertexColor", -400, 80, layer_name="cm"); base = mul(nt, base, cma.outputs[0], -50, 350); cm = cma.outputs[1]
        if grime is not None:   # base colour x mix(1, 0.55, g), roughness + 0.25 g (scene-kit/field.ts)
            gm = nn(nt, "ShaderNodeMapRange", -100, -100); gm.inputs[3].default_value = 1.0; gm.inputs[4].default_value = 0.55
            L.new(grime, gm.inputs[0]); base = mul(nt, base, gm.outputs[0], 100, 300)
        L.new(base, b.inputs["Base Color"])
        # roughness and metalness (glTF: G and B of their maps)
        def chan(mapk, ch, factor, sock, yy, add_grime=False):
            src = None
            if mapk in maps:
                it = sample(nt, T, maps[mapk], "", -400, yy)
                if it:
                    sp = nn(nt, "ShaderNodeSeparateColor", -150, yy); L.new(it.outputs[0], sp.inputs[0])
                    mm = nn(nt, "ShaderNodeMath", 0, yy, operation="MULTIPLY"); mm.inputs[1].default_value = factor; L.new(sp.outputs[ch], mm.inputs[0]); src = mm.outputs[0]
            extra_ = (bake_a if mapk == "roughnessMap" else cm if mapk == "metalnessMap" else None)
            if extra_ is not None:
                mx2 = nn(nt, "ShaderNodeMath", 60, yy - 40, operation="MULTIPLY"); L.new(extra_, mx2.inputs[0])
                if src is not None: L.new(src, mx2.inputs[1])
                else: mx2.inputs[1].default_value = factor
                src = mx2.outputs[0]
            if add_grime and grime is not None:
                ad = nn(nt, "ShaderNodeMath", 150, yy, operation="MULTIPLY_ADD", use_clamp=True); ad.inputs[1].default_value = 0.25
                L.new(grime, ad.inputs[0])
                if src is not None: L.new(src, ad.inputs[2])
                else: ad.inputs[2].default_value = factor
                src = ad.outputs[0]
            if src is not None: L.new(src, b.inputs[sock])
            else: b.inputs[sock].default_value = factor
        chan("roughnessMap", 1, rough, "Roughness", -300, True)
        chan("metalnessMap", 2, metal, "Metallic", -450)
        if "normalMap" in maps:
            it = sample(nt, T, maps["normalMap"], "", -400, -800)
            if it:
                ns = rec.get("normalScale") or [1, 1]; src = it.outputs[0]
                if ns[1] * ns[0] < 0:
                    sp = nn(nt, "ShaderNodeSeparateColor", -150, -800); L.new(src, sp.inputs[0]); inv = nn(nt, "ShaderNodeMath", 0, -850, operation="SUBTRACT")
                    inv.inputs[0].default_value = 1; L.new(sp.outputs[1], inv.inputs[1]); cb = nn(nt, "ShaderNodeCombineColor", 120, -800)
                    L.new(sp.outputs[0], cb.inputs[0]); L.new(inv.outputs[0], cb.inputs[1]); L.new(sp.outputs[2], cb.inputs[2]); src = cb.outputs[0]
                nm = nn(nt, "ShaderNodeNormalMap", 250, -800, uv_map=["UV0", "UV1", "UV2", "UV0"][min(3, maps["normalMap"].get("channel", 0))])
                nm.inputs[0].default_value = abs(ns[0]); L.new(src, nm.inputs[1]); L.new(nm.outputs[0], b.inputs["Normal"])
        em = rec.get("emissive"); ei = rec.get("emissiveIntensity") or 0.0
        if em and ei and max(em) * ei > 1e-4:
            ec = nn(nt, "ShaderNodeRGB", -100, -1000); ec.outputs[0].default_value = (em[0] * ei, em[1] * ei, em[2] * ei, 1); es = ec.outputs[0]
            if "emissiveMap" in maps:
                it = sample(nt, T, maps["emissiveMap"], maps["emissiveMap"]["cs"], -400, -1000)
                if it: es = mul(nt, es, it.outputs[0], 100, -1000)
            L.new(es, b.inputs["Emission Color"]); b.inputs["Emission Strength"].default_value = 1.0
        if rec.get("clearcoat"):
            b.inputs["Coat Weight"].default_value = rec["clearcoat"]; b.inputs["Coat Roughness"].default_value = rec.get("clearcoatRoughness") or 0.0
        if rec.get("transmission"):
            b.inputs["Transmission Weight"].default_value = rec["transmission"]; b.inputs["IOR"].default_value = rec.get("ior") or 1.5
        elif rec.get("ior"): b.inputs["IOR"].default_value = rec["ior"]
        if rec.get("sheen"):
            b.inputs["Sheen Weight"].default_value = rec["sheen"]; b.inputs["Sheen Roughness"].default_value = rec.get("sheenRoughness") or 1.0
            if rec.get("sheenColor"): b.inputs["Sheen Tint"].default_value = (*rec["sheenColor"], 1)
        if rec.get("specularIntensity") is not None and rec["type"] == "MeshPhysicalMaterial":
            b.inputs["Specular IOR Level"].default_value = 0.5 * rec["specularIntensity"]
            if rec.get("specularColor"): b.inputs["Specular Tint"].default_value = (*rec["specularColor"], 1)
    if a_out is not None or (rec.get("transparent") and op < 1):
        tr = nn(nt, "ShaderNodeBsdfTransparent", 400, -300); mx = nn(nt, "ShaderNodeMixShader", 700, 0)
        if a_out is not None: L.new(a_out, mx.inputs[0])
        else: mx.inputs[0].default_value = op
        L.new(tr.outputs[0], mx.inputs[1]); L.new(sh, mx.inputs[2]); sh = mx.outputs[0]
    L.new(sh, out.inputs[0])
    _mats[key] = m; return m


def ground_material(casc):
    """The ground: the page's own albedo (cascades read from above), a Lambert surface as in the page's ground shader."""
    m = bpy.data.materials.new("ground_page"); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear(); L = nt.links
    out = nn(nt, "ShaderNodeOutputMaterial", 1400, 0); bs = nn(nt, "ShaderNodeBsdfDiffuse", 1200, 0); L.new(bs.outputs[0], out.inputs[0])
    geo = nn(nt, "ShaderNodeNewGeometry", -1200, 0); sep = nn(nt, "ShaderNodeSeparateXYZ", -1000, 0); L.new(geo.outputs["Position"], sep.inputs[0])
    col = None
    for i, c in enumerate(sorted(casc, key=lambda c: -c["size_m"])):
        S = c["size_m"]; cx, cy = c["centre_web"][0], -c["centre_web"][1]; y0 = 400 - i * 300
        def coord(si, c0, yy):
            mm = nn(nt, "ShaderNodeMath", -800, yy, operation="MULTIPLY_ADD"); mm.inputs[1].default_value = 1.0 / S; mm.inputs[2].default_value = 0.5 - c0 / S
            L.new(sep.outputs[si], mm.inputs[0]); return mm.outputs[0]
        u, v = coord(0, cx, y0), coord(1, cy, y0 - 60)
        cb = nn(nt, "ShaderNodeCombineXYZ", -600, y0); L.new(u, cb.inputs[0]); L.new(v, cb.inputs[1])
        it = nn(nt, "ShaderNodeTexImage", -400, y0, image=image(os.path.join(INP, c["file"]), "Non-Color"), interpolation="Linear", extension="EXTEND")
        L.new(cb.outputs[0], it.inputs[0])
        gm = nn(nt, "ShaderNodeGamma", -200, y0); gm.inputs[1].default_value = 2.2; L.new(it.outputs[0], gm.inputs[0])
        if col is None: col = gm.outputs[0]; continue
        # weight: inside the cascade, feathered over its outer 5 percent
        w = None
        for s_ in (u, v):
            for lo, hi in ((0.0, 0.05), (1.0, 0.95)):
                mr = nn(nt, "ShaderNodeMapRange", -200, y0 - 120, interpolation_type="SMOOTHSTEP"); mr.inputs[1].default_value = lo; mr.inputs[2].default_value = hi
                L.new(s_, mr.inputs[0])
                if w is None: w = mr.outputs[0]
                else: mx = nn(nt, "ShaderNodeMath", 0, y0 - 120, operation="MULTIPLY"); L.new(w, mx.inputs[0]); L.new(mr.outputs[0], mx.inputs[1]); w = mx.outputs[0]
        mix = nn(nt, "ShaderNodeMix", 200, y0, data_type="RGBA"); L.new(w, mix.inputs[0]); L.new(col, sock(mix.inputs, "A_Color")); L.new(gm.outputs[0], sock(mix.inputs, "B_Color")); col = sock(mix.outputs, "Result_Color")
    if col is not None: L.new(col, bs.inputs[0])
    if A.probe_grey: bs.inputs[0].default_value = (0.5, 0.5, 0.5, 1); [L.remove(l) for l in list(bs.inputs[0].links)]
    return m


def cloud_shadow(J, sun_dir):
    """weather: the page's clouds shade its ground (float sun = exp(...) in the ground shader). Here: a plane at H_CS
    metres that only the sun's shadow rays see (Transparent BSDF, colour = the page's own sun factor read from above,
    shifted along the sun so a ground point p looks up its own value); rays in other directions (sky light, bounces)
    pass it untouched, as the page's sky term is not cloud shaded."""
    casc = J["dump"].get("sun_cascades") or []
    if not casc or sun_dir is None: return None
    d = np.asarray(sun_dir, np.float64); d = d / np.linalg.norm(d)
    if d[2] <= 0.05: return None
    H_CS = 1500.0; sh = d[:2] * H_CS / d[2]       # a plane point q sees the ground point q - sh
    m = bpy.data.materials.new("cloud_shadow"); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear(); L = nt.links
    out = nn(nt, "ShaderNodeOutputMaterial", 1400, 0); tr = nn(nt, "ShaderNodeBsdfTransparent", 1200, 0); L.new(tr.outputs[0], out.inputs[0])
    geo = nn(nt, "ShaderNodeNewGeometry", -1200, 0); sep = nn(nt, "ShaderNodeSeparateXYZ", -1000, 0); L.new(geo.outputs["Position"], sep.inputs[0])
    col = None
    for i, c in enumerate(sorted(casc, key=lambda c: -c["size_m"])):
        S = c["size_m"]; cx, cy = c["centre_web"][0] + sh[0], -c["centre_web"][1] + sh[1]; y0 = 400 - i * 300
        uv = []
        for si, c0 in ((0, cx), (1, cy)):
            mm = nn(nt, "ShaderNodeMath", -800, y0 - 60 * si, operation="MULTIPLY_ADD"); mm.inputs[1].default_value = 1.0 / S; mm.inputs[2].default_value = 0.5 - c0 / S
            L.new(sep.outputs[si], mm.inputs[0]); uv.append(mm.outputs[0])
        cb = nn(nt, "ShaderNodeCombineXYZ", -600, y0); L.new(uv[0], cb.inputs[0]); L.new(uv[1], cb.inputs[1])
        it = nn(nt, "ShaderNodeTexImage", -400, y0, image=image(os.path.join(INP, c["file"]), "Non-Color"), interpolation="Linear", extension="EXTEND")
        L.new(cb.outputs[0], it.inputs[0])
        gm = nn(nt, "ShaderNodeGamma", -200, y0); gm.inputs[1].default_value = 2.2; L.new(it.outputs[0], gm.inputs[0])
        if col is None: col = gm.outputs[0]; continue
        w = None
        for s_ in uv:
            for lo, hi in ((0.0, 0.05), (1.0, 0.95)):
                mr = nn(nt, "ShaderNodeMapRange", -200, y0 - 120, interpolation_type="SMOOTHSTEP"); mr.inputs[1].default_value = lo; mr.inputs[2].default_value = hi
                L.new(s_, mr.inputs[0])
                if w is None: w = mr.outputs[0]
                else: mx = nn(nt, "ShaderNodeMath", 0, y0 - 120, operation="MULTIPLY"); L.new(w, mx.inputs[0]); L.new(mr.outputs[0], mx.inputs[1]); w = mx.outputs[0]
        mix = nn(nt, "ShaderNodeMix", 200, y0, data_type="RGBA"); L.new(w, mix.inputs[0]); L.new(col, sock(mix.inputs, "A_Color")); L.new(gm.outputs[0], sock(mix.inputs, "B_Color")); col = sock(mix.outputs, "Result_Color")
    # only the sun's shadow rays: the ray arrives from below along the sun direction (Incoming points back down it)
    dt = nn(nt, "ShaderNodeVectorMath", 400, -200, operation="DOT_PRODUCT"); L.new(geo.outputs["Incoming"], dt.inputs[0]); dt.inputs[1].default_value = (-d).tolist()
    gt = nn(nt, "ShaderNodeMath", 600, -200, operation="GREATER_THAN"); gt.inputs[1].default_value = math.cos(math.radians(1.0)); L.new(dt.outputs["Value"], gt.inputs[0])
    mx2 = nn(nt, "ShaderNodeMix", 900, 0, data_type="RGBA"); L.new(gt.outputs[0], mx2.inputs[0]); sock(mx2.inputs, "A_Color").default_value = (1, 1, 1, 1)
    L.new(col, sock(mx2.inputs, "B_Color")); L.new(sock(mx2.outputs, "Result_Color"), tr.inputs[0])
    me = bpy.data.meshes.new("cloud_shadow"); R_ = 30000.0
    me.from_pydata([(-R_, -R_, H_CS), (R_, -R_, H_CS), (R_, R_, H_CS), (-R_, R_, H_CS)], [], [(0, 1, 2, 3)]); me.materials.append(m)
    ob = bpy.data.objects.new("cloud_shadow", me); bpy.context.scene.collection.objects.link(ob)
    cam = bpy.context.scene.camera
    if cam is not None: ob.location = (cam.matrix_world.translation.x, cam.matrix_world.translation.y, 0.0)
    ob.visible_camera = False; ob.visible_diffuse = False; ob.visible_glossy = False; ob.visible_transmission = False; ob.visible_volume_scatter = False; ob.visible_shadow = True
    return {"plane_height_m": H_CS, "cascades": [c["size_m"] for c in casc], "only": "sun shadow rays (within 1 degree of the sun)"}


# ------------------------------------------------------------------------------------------------ instancing
_ng = None
def inst_group():
    global _ng
    if _ng: return _ng
    ng = bpy.data.node_groups.new("inst_xf", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    so = ng.interface.new_socket("Proto", in_out="INPUT", socket_type="NodeSocketObject")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gi = ng.nodes.new("NodeGroupInput"); go = ng.nodes.new("NodeGroupOutput")
    oi = ng.nodes.new("GeometryNodeObjectInfo"); oi.transform_space = "ORIGINAL"; oi.inputs["As Instance"].default_value = True
    iop = ng.nodes.new("GeometryNodeInstanceOnPoints"); sit = ng.nodes.new("GeometryNodeSetInstanceTransform")
    na = ng.nodes.new("GeometryNodeInputNamedAttribute"); na.data_type = "FLOAT4X4"; na.inputs[0].default_value = "xf"
    L = ng.links
    L.new(gi.outputs[1], oi.inputs[0]); L.new(gi.outputs[0], iop.inputs["Points"]); L.new(oi.outputs["Geometry"], iop.inputs["Instance"])
    L.new(iop.outputs[0], sit.inputs[0]); L.new(na.outputs[0], sit.inputs["Transform"]); L.new(sit.outputs[0], go.inputs[0])
    _ng = (ng, so.identifier); return _ng


def set_input(md, sid, value):
    """a geometry nodes modifier input: Blender 5 keeps them on md.properties.inputs, older versions as id properties"""
    P = getattr(md, "properties", None)
    if P is not None and hasattr(P, "inputs") and hasattr(P.inputs, sid): getattr(P.inputs, sid).value = value
    else: md[sid] = value


# ------------------------------------------------------------------------------------------------ scene
def build(J, sz):
    K.reset()
    for w in list(bpy.data.worlds): bpy.data.worlds.remove(w)
    _meshes.clear(); _mats.clear(); _imgs.clear(); globals()["_ng"] = None
    sc = bpy.context.scene; sc.world = bpy.data.worlds.new("world")
    D = J["dump"]; G = D["geos"]; T = D["texs"]; M = {m["id"]: m for m in D["mats"]}
    coll = sc.collection; protos = bpy.data.collections.new("protos"); sc.collection.children.link(protos)
    stats = {"objects": 0, "instances": 0, "tris": 0, "skipped": []}
    for i, o in enumerate(D["objs"]):
        mrecs = [M[x] for x in o["mats"]]
        if o.get("skinned") or o.get("morph"): stats["skipped"].append(o["name"] + " (skinned/morph: drawn at rest)")
        flat = any(r.get("flatShading") for r in mrecs)
        me, hasc, hasb, hascm = mesh_for(o["geo"], G, flat)
        Mw = C4 @ m4(o["matrix"])
        if o["kind"] == "ground":
            ob = bpy.data.objects.new("ground_page", me); coll.objects.link(ob); ob.matrix_world = MX(Mw)
            ob.data = me.copy(); ob.data.materials.clear(); ob.data.materials.append(ground_material(D["cascades"])); stats["objects"] += 1; continue
        icol = "instColor" in o
        mats = [material(r, T, hasc, icol, hasb, hascm) for r in mrecs]
        if "count" in o:   # a prototype for instances: its own mesh with its materials on the data
            me = me.copy()
            for mt in mats: me.materials.append(mt)
            ob = bpy.data.objects.new(o["name"] or "o%d" % i, me)
        else:              # materials on the object, so meshes shared between objects keep their own looks
            while len(me.materials) < len(mats): me.materials.append(None)
            ob = bpy.data.objects.new(o["name"] or "o%d" % i, me)
            for k, mt in enumerate(mats): ob.material_slots[k].link = "OBJECT"; ob.material_slots[k].material = mt
        ob.pass_index = 2 if o.get("subject") else 1
        if "count" in o:
            n = o["count"]
            if n == 0: continue
            inst = np.frombuffer(__import__("base64").b64decode(o["inst"]), np.float32).reshape(n, 16)
            protos.objects.link(ob); ob.hide_render = True; ob.matrix_world = MX(np.eye(4))
            pts = bpy.data.meshes.new("pts_" + ob.name); pts.vertices.add(n)
            W = np.einsum("ij,njk->nik", Mw, inst.astype(np.float64).reshape(n, 4, 4).transpose(0, 2, 1))   # world = C M_obj M_inst
            pts.vertices.foreach_set("co", W[:, :3, 3].astype(np.float32).ravel())
            at = pts.attributes.new("xf", "FLOAT4X4", "POINT"); at.data.foreach_set("value", W.transpose(0, 2, 1).astype(np.float32).ravel())
            if icol:
                ic = np.frombuffer(__import__("base64").b64decode(o["instColor"]), np.float32).reshape(n, 3); rgba = np.ones((n, 4), np.float32); rgba[:, :3] = ic
                ca = pts.attributes.new("icol", "FLOAT_COLOR", "POINT"); ca.data.foreach_set("color", rgba.ravel())
            po = bpy.data.objects.new("inst_" + ob.name, pts); coll.objects.link(po)
            ng, sid = inst_group(); md = po.modifiers.new("inst", "NODES"); md.node_group = ng; set_input(md, sid, ob)
            po.pass_index = ob.pass_index; stats["instances"] += n; stats["tris"] += n * len(me.polygons)
        else:
            coll.objects.link(ob); ob.matrix_world = MX(Mw); stats["objects"] += 1; stats["tris"] += len(me.polygons)
    return stats


def camera(J, sz, W, H):
    v = J["sizes"][sz]["view"]; c = v["camera"]
    cam = bpy.data.cameras.new("cam"); ob = bpy.data.objects.new("cam", cam); bpy.context.scene.collection.objects.link(ob)
    ob.matrix_world = MX(C4 @ m4(c["matrixWorld"]))
    P = m4(c["projection"])
    fy = P[1, 1]                       # 1 / tan(vfov / 2), zoom and film included
    cw, ch = J["sizes"][sz]["view"]["canvas"]
    # the phone poster (780x980) is drawn with object-fit: cover over a narrower canvas box (390x558 css), so its rows
    # are the canvas's rows and its sides overhang: keep the canvas's vertical field of view, widen the frame
    cam.sensor_fit = "VERTICAL"; cam.sensor_height = 24.0; cam.lens = 12.0 * fy
    # the page's view offset (setViewOffset: the subject framed beside the panel) as lens shift. Blender shifts in units
    # of the fitted sensor side (the frame height here); three's P[0][2], P[1][2] are the frustum centre in half extents
    rows = ch
    cam.shift_x = P[0, 2] * cw / 2.0 / rows; cam.shift_y = P[1, 2] * ch / 2.0 / rows
    cam.clip_start = max(0.005, c["near"] * 0.5); cam.clip_end = c["far"] * 1.5
    bpy.context.scene.camera = ob
    return ob


def dof(J, cam_ob, W):
    """The page's depth of field: focus on its focus distance, aperture so the far blur is the page's bokeh size."""
    coc = [p for p in J.get("post", []) if p["name"] == "CircleOfConfusionMaterial"]
    bok = [p for p in J.get("post", []) if p["name"] == "BokehMaterial"]
    if A.no_dof or not coc or not bok: return None
    fd = coc[0]["uniforms"].get("focusDistance"); sc_ = bok[0]["uniforms"].get("scale", 0)
    cw = J["sizes"]["ref"]["view"]["canvas"][0]
    if not fd or not sc_: return None
    blur_px = 2.0 * sc_ / cw                 # far blur diameter as a share of the frame width (page: scale px at its width)
    cam = cam_ob.data; f = cam.lens; sensor_w = cam.sensor_height * (W / float(bpy.context.scene.render.resolution_y))
    D = blur_px * sensor_w * (fd * 1000.0) / f       # aperture diameter in mm
    cam.dof.use_dof = True; cam.dof.focus_distance = fd; cam.dof.aperture_fstop = max(0.05, f / max(D, 1e-6))
    return {"focus_m": fd, "fstop": round(cam.dof.aperture_fstop, 3), "far_blur_share_of_width": round(blur_px, 5)}


def lights(J, sz):
    out = []
    Ls = J["sizes"][sz]["view"]["lights"]
    dirs = [L for L in Ls if L["type"] == "DirectionalLight" and L["intensity"] > 0]
    # the sun: the directional light that casts the page's shadows (else the brightest); any other directional light
    # is the page's studio fill: kept, without shadows, on the scene's objects only (the page's ground shader takes
    # only the sun and its sky term, so the fills never reach the ground there either)
    sun_L = next((L for L in dirs if L.get("castShadow")), None) or (max(dirs, key=lambda L: L["intensity"]) if dirs else None)
    fill_coll = None
    for L in Ls:
        if L["type"] == "DirectionalLight" and L["intensity"] > 0:
            d = bvec(np.array(L["target"]) - np.array(L["pos"])); d /= np.linalg.norm(d)
            fill = L is not sun_L
            li = bpy.data.lights.new("fill" if fill else "sun", "SUN"); li.energy = L["intensity"]; li.color = L["color"]; li.angle = math.radians(0.53 if not fill else 10.0)
            ob = bpy.data.objects.new(li.name, li); bpy.context.scene.collection.objects.link(ob)
            from mathutils import Vector
            ob.rotation_mode = "QUATERNION"; ob.rotation_quaternion = Vector((0, 0, -1)).rotation_difference(Vector(d.tolist()))
            if fill:
                li.use_shadow = False
                if fill_coll is None:
                    fill_coll = bpy.data.collections.new("fill_receivers")
                    for o in bpy.context.scene.objects:
                        if o.type == "MESH" and o.name != "ground_page" and not o.hide_render: fill_coll.objects.link(o)
                ob.light_linking.receiver_collection = fill_coll
                out.append({"fill_dir_to_light": (-d).round(4).tolist(), "strength": L["intensity"], "color": L["color"], "receivers": "all but the ground", "shadow": False})
            else:
                out.append({"sun_dir_to_light": (-d).round(4).tolist(), "strength": L["intensity"], "color": L["color"]})
        elif L["type"] in ("PointLight", "SpotLight") and L["intensity"] > 0:
            # three: intensity in candela, irradiance I / d^2 at normal incidence (same unit as the sun's intensity);
            # a Cycles point lamp of power P gives irradiance P / (4 pi d^2), so P = 4 pi I (measured in Cycles 5.2.5, as
            # the sun: strength S gives a white Lambert surface radiance S / pi, the same as three)
            kind = "POINT" if L["type"] == "PointLight" else "SPOT"
            li = bpy.data.lights.new(kind.lower(), kind); li.energy = 4 * math.pi * L["intensity"]; li.color = L["color"]; li.shadow_soft_size = 0.02
            ob = bpy.data.objects.new(kind.lower(), li); bpy.context.scene.collection.objects.link(ob); ob.location = bvec(L["pos"]).tolist()
            if kind == "SPOT":
                from mathutils import Vector
                d = bvec(np.array(L["target"]) - np.array(L["pos"])); d /= np.linalg.norm(d)
                ob.rotation_mode = "QUATERNION"; ob.rotation_quaternion = Vector((0, 0, -1)).rotation_difference(Vector(d.tolist()))
                li.spot_size = 2 * L["angle"]; li.spot_blend = L.get("penumbra", 0)
            out.append({"type": kind, "power_W": li.energy, "pos": bvec(L["pos"]).round(3).tolist()})
        else:
            out.append({"type": L["type"], "intensity": L["intensity"], "used": False, "why": "not physical (sky and bounce come from the world and the scene)" if L["type"] in ("HemisphereLight", "AmbientLight") else "off"})
    return out


def world(J, sz, sun_dir):
    """Lighting and reflections: the page's sky equirect with the sun disc taken out (the sun lamp is the sun).
    Camera rays: the page's own backdrop plate through this camera."""
    sky = read_exr(os.path.join(INP, J["sky"]["file"]))[..., :3]
    Hh, Ww = sky.shape[:2]
    if sun_dir is not None:
        v = 1 - (np.arange(Hh) + 0.5) / Hh; u = (np.arange(Ww) + 0.5) / Ww
        th = (v - 0.5) * np.pi; ph = (0.5 - u) * 2 * np.pi
        dx = np.cos(th)[:, None] * np.cos(ph)[None]; dy = np.cos(th)[:, None] * np.sin(ph)[None]; dz = np.sin(th)[:, None] * np.ones(Ww)[None]
        ang = np.degrees(np.arccos(np.clip(dx * sun_dir[0] + dy * sun_dir[1] + dz * sun_dir[2], -1, 1)))
        ring = (ang > 5.0) & (ang < 6.0)
        if ring.any():
            fill = sky[ring].mean(0); disc = ang <= 5.0; t = np.clip((ang - 4.0) / 1.0, 0, 1)[..., None]
            sky = np.where(disc[..., None], fill * (1 - t) + sky * t, sky)
    w = bpy.context.scene.world; w.use_nodes = True; nt = w.node_tree; nt.nodes.clear(); L = nt.links
    out = nn(nt, "ShaderNodeOutputWorld", 800, 0)
    sp = os.path.join(A.out, "exr", J["scene"] + "_sky_light.exr"); write_exr(sp, sky)   # a generated packed float image renders black in 5.2
    v = J["sizes"][sz]["view"]; envf = J.get("env"); info = {"sky_mean": sky.reshape(-1, 3).mean(0).round(4).tolist()}
    if envf and A.probe_world and os.path.exists(os.path.join(REPO, envf)):
        # the page lights with its own probe (not its sky): that file, at the page's environmentIntensity, turned as the
        # page turns it (three looks up R(-rotation.y) d about its up axis = Blender's z; same equirect layout otherwise)
        env = nn(nt, "ShaderNodeTexEnvironment", -200, 200, image=image(os.path.join(REPO, envf), "Linear Rec.709"), interpolation="Linear")
        tc = nn(nt, "ShaderNodeTexCoord", -700, 200); mp = nn(nt, "ShaderNodeMapping", -450, 200, vector_type="VECTOR")
        rot = (v.get("environmentRotation") or [0, 0, 0])[1]; mp.inputs["Rotation"].default_value = (0.0, 0.0, -rot)
        L.new(tc.outputs["Generated"], mp.inputs["Vector"]); L.new(mp.outputs[0], env.inputs[0])
        bg1 = nn(nt, "ShaderNodeBackground", 100, 200); L.new(env.outputs[0], bg1.inputs[0]); bg1.inputs[1].default_value = v.get("environmentIntensity") or 1.0
        info.update({"light_probe": envf, "strength": v.get("environmentIntensity"), "rotation_y": rot})
    else:
        env = nn(nt, "ShaderNodeTexEnvironment", -200, 200, image=image(sp, "Non-Color"), interpolation="Linear")
        bg1 = nn(nt, "ShaderNodeBackground", 100, 200); L.new(env.outputs[0], bg1.inputs[0])
    L.new(bg1.outputs[0], out.inputs[0])
    return info


def render_settings(W, H, samples):
    sc = K.device(A, samples)
    sc.cycles.seed = 0; sc.cycles.use_animated_seed = False
    sc.cycles.use_adaptive_sampling = True; sc.cycles.adaptive_threshold = 0.01 if A.stage == "final" else 0.02
    sc.cycles.max_bounces = 8; sc.cycles.diffuse_bounces = 4; sc.cycles.glossy_bounces = 4; sc.cycles.transmission_bounces = 8; sc.cycles.transparent_max_bounces = 24
    sc.cycles.caustics_reflective = False; sc.cycles.caustics_refractive = False; sc.cycles.sample_clamp_indirect = 10.0
    sc.cycles.use_light_tree = True
    sc.render.resolution_x, sc.render.resolution_y = W, H; sc.render.resolution_percentage = 100
    sc.render.film_transparent = True; sc.render.use_motion_blur = False   # the page's backdrop is composited behind in post
    sc.view_settings.view_transform = "Standard"; sc.view_settings.look = "None"; sc.view_settings.exposure = 0; sc.view_settings.gamma = 1
    sc.display_settings.display_device = "sRGB"
    s = sc.render.image_settings; s.file_format = "OPEN_EXR"; s.color_depth = "16"; s.exr_codec = "ZIP"; s.color_mode = "RGBA"   # half float masters: the PC sends them back
    try: s.color_management = "OVERRIDE"; s.linear_colorspace_settings.name = "Linear Rec.709"
    except Exception: pass
    return sc


# ------------------------------------------------------------------------------------------------ the page's look, in numpy
def area_down(a, f):
    if f == 1: return a
    h, w = a.shape[:2]; h2, w2 = h // f, w // f
    return a[:h2 * f, :w2 * f].reshape(h2, f, w2, f, *a.shape[2:]).mean(axis=(1, 3))


def resize_to(a, h, w):
    """area average when the source is an integer multiple, else bilinear."""
    H0, W0 = a.shape[:2]
    if (H0, W0) == (h, w): return a
    if H0 % h == 0 and W0 % w == 0 and H0 // h == W0 // w: return area_down(a, H0 // h)
    return bilinear(a, (np.arange(h) + 0.5) / h, (np.arange(w) + 0.5) / w)


def bilinear(a, vy, ux):
    """sample a (rows top first) at normalised centres vy (rows) x ux (cols), clamp to edge."""
    H0, W0 = a.shape[:2]
    y = np.clip(vy * H0 - 0.5, 0, H0 - 1); x = np.clip(ux * W0 - 0.5, 0, W0 - 1)
    y0 = np.floor(y).astype(int); x0 = np.floor(x).astype(int); y1 = np.minimum(y0 + 1, H0 - 1); x1 = np.minimum(x0 + 1, W0 - 1)
    fy = (y - y0)[:, None, None] if a.ndim == 3 else (y - y0)[:, None]; fx = (x - x0)[None, :, None] if a.ndim == 3 else (x - x0)[None, :]
    r0 = a[y0][:, x0] * (1 - fx) + a[y0][:, x1] * fx; r1 = a[y1][:, x0] * (1 - fx) + a[y1][:, x1] * fx
    return r0 * (1 - fy) + r1 * fy


def samp_off(a, dx, dy):
    """a sampled at every pixel centre shifted by (dx, dy) of its own texels, bilinear, clamp to border = 0 outside."""
    H0, W0 = a.shape[:2]
    vy = (np.arange(H0) + 0.5 + dy) / H0; ux = (np.arange(W0) + 0.5 + dx) / W0
    s = bilinear(a, vy, ux)
    inside = ((vy >= 0) & (vy <= 1))[:, None] & ((ux >= 0) & (ux <= 1))[None, :]
    return s * inside[..., None], inside


def mipmap_bloom(c, thr, smooth, radius, levels, intensity):
    """postprocessing 6.39 BloomEffect with mipmapBlur: luminance mask (smoothstep), a chain of 13 tap downsamples, tent
    upsamples mixed with each level by radius, the result added x intensity (rows top first; texel offsets are
    symmetric so row order does not matter)."""
    lum = c @ np.array([0.2126729, 0.7151522, 0.0721750])
    t = np.clip((lum - thr) / max(smooth, 1e-6), 0, 1); mask = t * t * (3 - 2 * t)
    x = c * mask[..., None]
    down = []
    for _ in range(levels):
        H0, W0 = x.shape[:2]; h2, w2 = max(1, round(H0 / 2)), max(1, round(W0 / 2))
        # sample the source at the target's pixel centres plus offsets of one and two source texels (the 13 taps)
        vy = (np.arange(h2) + 0.5) / h2; ux = (np.arange(w2) + 0.5) / w2
        acc = np.zeros((h2, w2, 3))
        def tap(dx, dy, wt):
            yy = vy + dy / H0; xx = ux + dx / W0
            ins = ((yy >= 0) & (yy <= 1))[:, None] & ((xx >= 0) & (xx <= 1))[None, :]
            return bilinear(x, yy, xx) * (ins * wt)[..., None]
        for dx, dy in ((-1, 1), (1, 1), (-1, -1), (1, -1)): acc += tap(dx, dy, 0.125)
        for dx, dy in ((-2, 2), (0, 2), (2, 2), (-2, 0), (2, 0), (-2, -2), (0, -2), (2, -2)): acc += tap(dx, dy, 0.05556)
        acc += tap(0, 0, 0.05556)
        down.append(acc); x = acc
    up = down[-1]
    for i in range(levels - 2, -1, -1):
        sup = down[i]; h2, w2 = sup.shape[:2]; Hs, Ws = up.shape[:2]
        vy = (np.arange(h2) + 0.5) / h2; ux = (np.arange(w2) + 0.5) / w2; acc = np.zeros((h2, w2, 3))
        for dx, dy, wt in ((-1, 1, .0625), (0, 1, .125), (1, 1, .0625), (-1, 0, .125), (0, 0, .25), (1, 0, .125), (-1, -1, .0625), (0, -1, .125), (1, -1, .0625)):
            acc += bilinear(up, vy + dy / Hs, ux + dx / Ws) * wt
        up = sup * (1 - radius) + acc * radius
    H, W = c.shape[:2]
    return c + bilinear(up, (np.arange(H) + 0.5) / H, (np.arange(W) + 0.5) / W) * intensity


def neutral(c, exposure):
    c = c * exposure
    x = c.min(axis=2, keepdims=True); off = np.where(x < 0.08, x - 6.25 * x * x, 0.04); c = c - off
    peak = c.max(axis=2, keepdims=True); start = 0.8 - 0.04; d = 1 - start
    newpeak = 1 - d * d / (peak + d - start); comp = c * (newpeak / np.maximum(peak, 1e-6))
    g = 1 - 1 / (0.15 * (peak - newpeak) + 1); comp = comp * (1 - g) + newpeak * g
    return np.where(peak < start, c, comp)


def srgb(c):
    c = np.clip(c, 0, 1); return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def oetf(c):   # three's sRGBTransferOETF, unclamped
    return np.where(c <= 0.0031308, c * 12.92, np.power(np.maximum(c, 0), 0.41666) * 1.055 - 0.055)


def eotf(c):   # three's sRGBTransferEOTF, unclamped
    return np.where(c <= 0.04045, c * 0.0773993808, np.power(np.maximum(c * 0.9478672986 + 0.0521327014, 0), 2.4))


def lin(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def chain_of(J):
    """The page's post chain, read from the uniforms of its last full screen pass and its bloom passes."""
    import re
    P = J.get("post", []); eff = [p for p in P if p["name"] == "EffectMaterial"]
    # the grading pass: the effect pass with the most of bloom, vignette, tone map, contrast and saturation (a page may
    # add later passes of its own, e.g. operations' gaze pass, which hold none of them)
    def score(p): return sum(1 for k in list(p["uniforms"]) + list(p["defines"]) if re.match(r"e\d+(Intensity|Offset|Contrast|Saturation|TONE_MAPPING_MODE)$", k))
    best = max(eff, key=lambda p: (score(p), eff.index(p))) if eff else None
    U = best["uniforms"] if best else {}; Dn = best["defines"] if best else {}
    ks = sorted({int(re.match(r"e(\d+)", k).group(1)) for k in U if re.match(r"e\d+[A-Z]", k)})
    steps = []
    for k in ks:
        p = "e%d" % k
        if p + "Intensity" in U and not (p + "Contrast" in U):
            lm = [x for x in P if x["name"] == "LuminanceMaterial"]; up = [x for x in P if x["name"] == "UpsamplingMaterial"]; dn = [x for x in P if x["name"] == "DownsamplingMaterial"]
            steps.append(("bloom", {"intensity": U[p + "Intensity"], "threshold": lm[-1]["uniforms"].get("threshold", 1.0) if lm else 1.0, "smoothing": lm[-1]["uniforms"].get("smoothing", 0.0) if lm else 0.0,
                                    "radius": up[-1]["uniforms"].get("radius", 0.85) if up else 0.85, "levels": len(dn) or 6}))
        elif p + "Offset" in U and p + "Darkness" in U: steps.append(("vignette", {"offset": U[p + "Offset"], "darkness": U[p + "Darkness"], "technique": int(Dn.get(p + "VIGNETTE_TECHNIQUE", 0))}))
        elif (p + "TONE_MAPPING_MODE") in Dn: steps.append(("tone", {"mode": int(Dn[p + "TONE_MAPPING_MODE"])}))
        elif p + "Contrast" in U:
            st = {"brightness": U.get(p + "Brightness", 0), "contrast": U[p + "Contrast"]}
            if p + "Knee" in U: st.update({"knee": U[p + "Knee"], "end_slope": U.get(p + "EndSlope", 0.25)})   # round 3: GradeEffect (app/scene-kit/light.ts)
            steps.append(("bc", st))
        elif p + "Saturation" in U: steps.append(("hs", {"hue": U.get(p + "Hue", [1, 0, 0]), "saturation": U[p + "Saturation"]}))
    steps.append(("clamp", {}))
    return steps


def page_look(lin_img, J, sz):
    """linear render (rows top first) -> display image as the page shows it (0..1, sRGB encoded)."""
    exposure = J["sizes"][sz]["view"]["exposure"]
    c = lin_img.astype(np.float64)
    H, W = c.shape[:2]; done_tone = False
    # the page's bloom pyramid is sized from the page's canvas; scale the level count to this render's size
    cw = J["sizes"][sz]["view"]["canvas"][0]
    for kind, p in chain_of(J):
        if kind == "bloom":
            lv = max(1, p["levels"] - int(round(math.log2(max(1.0, cw / W)))))
            c = mipmap_bloom(c, p["threshold"], p["smoothing"], p["radius"], lv, p["intensity"])
        elif kind == "vignette":
            yy, xx = np.mgrid[0:H, 0:W]; u = (xx + 0.5) / W; v = (yy + 0.5) / H; dd = np.hypot(u - 0.5, v - 0.5)
            if p["technique"] == 0:
                e0, e1 = 0.8, p["offset"] * 0.799; t = np.clip((dd * (p["darkness"] + p["offset"]) - e0) / (e1 - e0), 0, 1); c = c * (t * t * (3 - 2 * t))[..., None]
            else:
                q = (np.stack([u - 0.5, v - 0.5], -1) * p["offset"]); c = c + ((1 - p["darkness"]) - c) * (q ** 2).sum(-1)[..., None]
        elif kind == "tone":
            c = neutral(c, exposure) if p["mode"] == 8 else np.clip(c * exposure, 0, 1); done_tone = True
        elif kind == "bc":   # BrightnessContrastEffect takes sRGB input: the EffectPass encodes before it and decodes after
            c = oetf(c); sl = 1 / (1 - p["contrast"]) if p["contrast"] > 0 else 1 + p["contrast"]
            ln = (c + p["brightness"] - 0.5) * sl + 0.5
            if "knee" in p:   # the page's GradeEffect: the same line below the knee, a cubic shoulder to 1.0 above it
                k = p["knee"]; w = 1 - k; p0 = (k + p["brightness"] - 0.5) * sl + 0.5; t = np.clip((c - k) / w, 0, 1); t2 = t * t; t3 = t2 * t
                sh = p0 * (2 * t3 - 3 * t2 + 1) + sl * w * (t3 - 2 * t2 + t) + (-2 * t3 + 3 * t2) + p["end_slope"] * w * (t3 - t2)
                ln = np.where(c <= k, ln, sh)
            c = eotf(ln)
        elif kind == "hs":
            h = np.array(p["hue"]); c = np.stack([c @ h, c @ h[[2, 0, 1]], c @ h[[1, 2, 0]]], -1)
            avg = c.mean(-1, keepdims=True); diff = avg - c; s = p["saturation"]
            c = c + diff * (1 - 1 / (1.001 - s)) if s > 0 else c + diff * (-s); c = np.minimum(c, 1)
        elif kind == "clamp": c = np.clip(c, 0, 1)
    if not done_tone: c = np.clip(c * exposure, 0, 1)
    return srgb(c)


def frame_map(J, sz, H, W):
    """where the page's canvas sits in a still of H x W: scale x, scale y, x offset (frame px). Desktop: the canvas is the
    frame. Phone: the canvas's rows are the frame's rows, centred, the frame's sides overhang it (object-fit cover)."""
    cw, ch = J["sizes"][sz]["view"]["canvas"]
    if not J["sizes"][sz]["viewport"].get("cut"): return W / float(cw), H / float(ch), 0.0
    s_ = H / float(ch); return s_, s_, (W - cw * s_) / 2.0


def to_frame(a, J, sz, H, W):
    """a page capture (canvas sized, rows top first) resampled onto the still's frame; columns outside the canvas take
    the canvas's edge (they are never seen on a phone: the cover crop cuts them)."""
    sx, sy, off = frame_map(J, sz, H, W)
    if off == 0.0: return resize_to(a, H, W)
    cw = a.shape[1]; f = int(max(1, math.floor(a.shape[0] / float(H))))
    b = area_down(a, f) if f > 1 else a
    ux = ((np.arange(W) + 0.5) - off) / (cw * sx); vy = (np.arange(H) + 0.5) / H
    return bilinear(b, vy, ux)


def inside_cols(J, sz, H, W):
    sx, sy, off = frame_map(J, sz, H, W); cw = J["sizes"][sz]["view"]["canvas"][0]
    x = np.arange(W) + 0.5; return (x >= off) & (x <= off + cw * sx)


def post_one(J, scene, sz, exr, W, H):
    """the page's part, in the cloud (needs the page captures in IN/<scene>/): backdrop plate behind the render, the
    page's fog, its post chain, its overlays. On the PC the captures are not there and this is skipped."""
    name = OUTS[sz][0]; suffix = "" if A.stage == "final" else "_proof"
    rgba = read_exr(exr); img = rgba[..., :3]; alpha = rgba[..., 3:4]
    res = {"lin_mean": img.reshape(-1, 3).mean(0).round(4).tolist(), "nan": int(np.isnan(rgba).sum()), "alpha_mean": round(float(alpha.mean()), 4)}
    need = [os.path.join(INP, scene, sz + x) for x in ("_plate.exr", "_fog.exr", "_A.png", "_B.png")]
    if not all(os.path.exists(x) for x in need): res["post"] = "skipped: page captures not here (done in the cloud with --post)"; return res
    cutrows = lambda a: to_frame(a, J, sz, H, W)
    plate = cutrows(read_exr(need[0])[..., :3])
    img = img + plate * (1 - alpha)                 # premultiplied render over the page's own backdrop
    fog = cutrows(read_exr(need[1]))
    foggy = img * fog[..., 3:4] + fog[..., :3]
    look = page_look(foggy, J, sz)
    # the page's lesson overlays on the posters: the page's own frame with overlays minus without
    Af = cutrows(read_png(need[2])[..., :3])
    Bf = cutrows(read_png(need[3])[..., :3])
    final = np.clip(look + (Af - Bf), 0, 1) if sz != "ref" else look
    Yl = lin(look) @ np.array([0.2126, 0.7152, 0.0722]); med = median5(Yl)
    hot = (Yl > 4 * np.maximum(med, 1e-3)) & (Yl > 0.05)
    res["fireflies_before_overlays"] = int(hot.sum())          # the plan's rule as written: over 4x its 5 px median
    # an isolated hot pixel (a firefly): hot, and its 8 neighbours' mean under 1.5x the median (thin bright edges, wires
    # and lamp points have bright neighbours along them)
    P = np.pad(Yl, 1, mode="edge"); nb = (sum(P[1 + dy:1 + dy + Yl.shape[0], 1 + dx:1 + dx + Yl.shape[1]] for dy in (-1, 0, 1) for dx in (-1, 0, 1)) - Yl) / 8.0
    res["fireflies_isolated"] = int((hot & (nb < 1.5 * np.maximum(med, 1e-3))).sum())
    write_png(os.path.join(A.out, "%s_%s%s.png" % (scene, name, suffix)), final)
    if A.stage == "final" and sz != "ref": write_png(os.path.join(A.out, "%s_%s.webp" % (scene, name)), final)
    if sz == "ref": write_png(os.path.join(A.out, "%s_ref_web%s.png" % (scene, suffix)), Bf)
    res["out"] = "%s_%s%s.png" % (scene, name, suffix); return res


# ------------------------------------------------------------------------------------------------ one render
def render_one(J, scene, sz):
    name, FW, FH = OUTS[sz]
    W, H = int(round(FW * SCALE)), int(round(FH * SCALE))
    t0 = time.time()
    stats = build(J, sz)
    cam = camera(J, sz, W, H)
    samples = FINAL_SAMPLES if A.stage == "final" else 48
    sc = render_settings(W, H, samples)
    lt = lights(J, sz)
    sun = next((np.array(x["sun_dir_to_light"]) for x in lt if "sun_dir_to_light" in x), None)
    wd = world(J, sz, sun)
    cs_ = cloud_shadow(J, sun)
    if cs_: wd["cloud_shadow"] = cs_
    dd = dof(J, cam, W)
    exr = os.path.join(A.out, "exr", "%s_%s%s.exr" % (scene, name, "" if A.stage == "final" else "_proof"))
    if A.probe_grey: exr = exr[:-4] + "_grey.exr"
    sc.render.filepath = exr
    bpy.ops.render.render(write_still=True)
    secs = time.time() - t0
    if A.probe_grey: return {"exr": exr, "seconds": round(secs, 1)}
    post = post_one(J, scene, sz, exr, W, H)
    info = {"size": [W, H], "seconds": round(secs, 1), "samples": samples, "stats": stats, "lights": lt, "world": wd, "dof": dd,
            "chain": chain_of(J), "exr": os.path.relpath(exr, A.out), **post}
    print("STILL", scene, sz, json.dumps({k: info.get(k) for k in ("size", "seconds", "lin_mean", "nan")}), flush=True)
    return info


# ------------------------------------------------------------------------------------------------ gates
def rect_mask(mk, H, W, kinds=("panels", "text"), pad=4, J=None, sz="ref"):
    """the page's panels (and text) as a mask on an image of H x W, placed as frame_map places the canvas."""
    m = np.zeros((H, W), bool); cw_css, ch_css = mk["css"]; dpr = mk.get("dpr", 1)
    if J is not None: fx, fy, x_off = frame_map(J, sz, H, W); fx /= (J["sizes"][sz]["view"]["canvas"][0] / (cw_css * dpr)); fy /= (J["sizes"][sz]["view"]["canvas"][1] / (ch_css * dpr))
    else: fx, fy, x_off = W / (cw_css * dpr), H / (ch_css * dpr), 0.0
    y_off = 0.0
    for k in kinds:
        for r in mk[k]:
            x, y, w, h = r[:4]
            x0 = int(max(0, x * dpr * fx + x_off - pad)); x1 = int(min(W, (x + w) * dpr * fx + x_off + pad))
            y0 = int(max(0, (y * dpr - y_off) * fy - pad)); y1 = int(min(H, ((y + h) * dpr - y_off) * fy + pad))
            if x1 > x0 and y1 > y0: m[y0:y1, x0:x1] = True
    return m


def median5(a):
    """5x5 median of a 2D array (no scipy): stack the 25 shifts."""
    P = np.pad(a.astype(np.float32), 2, mode="edge"); H, W = a.shape; out = np.empty((H, W), np.float32)
    for y0 in range(0, H, 128):
        y1 = min(H, y0 + 128)
        st = np.stack([P[y0 + dy:y1 + dy, dx:dx + W] for dy in range(5) for dx in range(5)], 0); out[y0:y1] = np.median(st, 0)
    return out


RUNS = {}
def gates():
    rep = {"item": "stills", "stage": A.stage, "scale": SCALE, "blender": bpy.app.version_string, "scenes": {}, "notes": []}
    sheet = []
    for scene in SCENES:
        if A.scene and scene not in A.scene.split(","): continue
        jp = os.path.join(INP, scene + ".scene.json")
        if not os.path.exists(jp): continue
        J = json.load(open(jp)); suffix = "" if A.stage == "final" else "_proof"; R = {}
        day = scene != "drone-lab"
        # G7: the page's frame (no overlays) against the Cycles reference, panels and text masked
        refp = os.path.join(A.out, "%s_ref%s.png" % (scene, suffix)); webp_ = os.path.join(A.out, "%s_ref_web%s.png" % (scene, suffix))
        if os.path.exists(refp):
            cy = read_png(refp)[..., :3]; wb = read_png(webp_)[..., :3]; H, W = cy.shape[:2]
            mk = json.load(open(os.path.join(INP, scene, "ref_mask.json")))
            m = ~rect_mask(mk, H, W, J=J, sz="ref")
            d = cy - wb
            cells = []
            for i in range(4):
                row = []
                for j in range(4):
                    sl = (slice(i * H // 4, (i + 1) * H // 4), slice(j * W // 4, (j + 1) * W // 4)); mm = m[sl]
                    row.append(round(float(np.abs(d[sl][mm].mean(0)).max()), 4) if mm.sum() > 20 else None)
                cells.append(row)
            overall = np.abs(d[m].mean(0)); flat = [x for r in cells for x in r if x is not None]
            # where the difference lives: sky (backdrop) or scene, and what kind (exposure or colour)
            cp = os.path.join(INP, scene, "ref_cover.png")
            back = resize_to(read_png(cp)[..., 0], H, W) < 0.5 if os.path.exists(cp) else np.zeros((H, W), bool)
            plate = resize_to(read_exr(os.path.join(INP, scene, "ref_plate.exr"))[..., :3], H, W)
            sub = resize_to(read_png(os.path.join(INP, scene, "ref_subject.png"))[..., 0], H, W) > 0.5 if os.path.exists(os.path.join(INP, scene, "ref_subject.png")) else np.zeros((H, W), bool)
            def region(sel):
                s = sel & m
                if s.sum() < 50: return None
                return {"share": round(float(s.mean()), 3), "cycles": cy[s].mean(0).round(4).tolist(), "web": wb[s].mean(0).round(4).tolist(),
                        "diff": (cy[s].mean(0) - wb[s].mean(0)).round(4).tolist(), "lum_ratio_lin": round(float((lin(cy[s]) @ [0.2126, 0.7152, 0.0722]).mean() / max(1e-6, (lin(wb[s]) @ [0.2126, 0.7152, 0.0722]).mean())), 3)}
            R["G7"] = {"day": day, "overall_max_channel": round(float(overall.max()), 4), "overall": overall.round(4).tolist(), "cells": cells,
                       "worst_cell": max(flat) if flat else None, "limit_overall": 0.02 if day else 0.03, "limit_cell": 0.04,
                       "pass": bool(overall.max() <= (0.02 if day else 0.03) and (max(flat) if flat else 1) <= 0.04),
                       "regions": {"backdrop": region(back), "subject": region(sub), "scene_other": region(~back & ~sub)}, "masked_share": round(float(1 - m.mean()), 3)}
            # diagnosis: one exposure gain on the scene (backdrop excluded) that best matches the page, and what is left
            sm = m & ~back
            if sm.sum() > 50:
                gain = float(np.median(lin(wb[sm]) @ [0.2126, 0.7152, 0.0722]) / max(1e-6, np.median(lin(cy[sm]) @ [0.2126, 0.7152, 0.0722])))
                cy2 = srgb(lin(cy) * gain); d2 = np.abs((cy2 - wb)[m].mean(0))
                # shadowed scene pixels in the page (darker than half the scene median) vs Cycles in the same pixels
                Lw = lin(wb) @ [0.2126, 0.7152, 0.0722]; Lc = lin(cy) @ [0.2126, 0.7152, 0.0722]; sh = sm & (Lw < 0.5 * np.median(Lw[sm]))
                R["G7"]["diagnosis"] = {"scene_gain_web_over_cycles_linear": round(gain, 3), "overall_after_gain": d2.round(4).tolist(),
                    "dark_pixels_share": round(float(sh.mean()), 3), "dark_lum_ratio_cycles_over_web": round(float(Lc[sh].mean() / max(1e-6, Lw[sh].mean())), 3) if sh.sum() > 20 else None}
                # where the scene's difference comes from: pixels lit or in shadow in each image (shadow = under half
                # of that image's scene median), with each group's share of the compared pixels, its mean difference
                # (Cycles minus web, encoded) and its part of the overall difference
                mc, mw = np.median(Lc[sm]), np.median(Lw[sm]); tot = float(m.sum())
                split = {}
                for nm_, sel in (("lit_both", (Lc >= 0.5 * mc) & (Lw >= 0.5 * mw)), ("shadow_both", (Lc < 0.5 * mc) & (Lw < 0.5 * mw)),
                                 ("shadow_cycles_only", (Lc < 0.5 * mc) & (Lw >= 0.5 * mw)), ("shadow_web_only", (Lc >= 0.5 * mc) & (Lw < 0.5 * mw))):
                    ss = sel & sm
                    if ss.sum() < 20: split[nm_] = None; continue
                    dd_ = (cy[ss] - wb[ss]).mean(0)
                    split[nm_] = {"share": round(float(ss.sum() / tot), 3), "diff": dd_.round(4).tolist(), "part_of_overall": (dd_ * ss.sum() / tot).round(4).tolist(),
                                  "lin_ratio_rgb_cycles_over_web": (lin(cy[ss]).mean(0) / np.maximum(1e-6, lin(wb[ss]).mean(0))).round(3).tolist()}
                R["G7"]["diagnosis"]["light_split"] = split
        # G6 on each poster (on the phone: the columns the phone shows, the canvas's own box)
        for sz in ("poster", "phone"):
            nm = OUTS[sz][0]; pp = os.path.join(A.out, "%s_%s%s.png" % (scene, nm, suffix))
            if not os.path.exists(pp): continue
            im = read_png(pp)[..., :3]; H, W = im.shape[:2]
            ins = inside_cols(J, sz, H, W); vis_w = int(ins.sum())
            sp = os.path.join(INP, scene, sz + "_subject.png"); g = {}
            if os.path.exists(sp):
                s = (to_frame(read_png(sp)[..., :1], J, sz, H, W)[..., 0] > 0.5) & ins[None, :]
                cols = np.where(s.any(0))[0]; rows = np.where(s.any(1))[0]
                if len(cols):
                    cover = (cols[-1] - cols[0] + 1) / float(vis_w)
                    mk = json.load(open(os.path.join(INP, scene, sz + "_mask.json")))
                    panels = rect_mask(mk, H, W, ("panels",), 0, J, sz)
                    under = float((s & panels).sum() / max(1, s.sum()))
                    g.update({"subject_width_share": round(float(cover), 3), "subject_box": [int(cols[0]), int(rows[0]), int(cols[-1]), int(rows[-1])],
                              "subject_under_panels_share": round(under, 3), "framing_pass": bool(0.18 <= cover <= 0.45 and under < 0.02),
                              "subject_groups_in_page": J["sizes"][sz].get("subjectGroups")})
            imv = im[:, ins]
            L = lin(imv) @ np.array([0.2126, 0.7152, 0.0722]); luma = imv @ np.array([0.2126, 0.7152, 0.0722])
            clipped = float((imv.max(-1) >= 254.5 / 255).mean())
            fr = RUNS.get(scene, {}).get(sz, {})
            fire = fr.get("fireflies_before_overlays"); iso = fr.get("fireflies_isolated")
            g.update({"mean_lum_linear": round(float(L.mean()), 4), "mean_luma_encoded": round(float(luma.mean()), 4), "clipped_share": round(clipped, 5),
                      "fireflies_4x_median": fire, "fireflies_isolated": iso,
                      "exposure_pass": bool((0.18 <= float(L.mean()) <= 0.45) if day else True), "clip_pass": clipped < 0.005,
                      "firefly_pass": (iso == 0) if iso is not None else None, "day": day})
            # the page's own frame through the same checks (the still copies the page's camera and look)
            wbp = os.path.join(INP, scene, sz + "_B.png")
            if os.path.exists(wbp):
                wbi = read_png(wbp)[..., :3]
                g["web_frame"] = {"mean_lum_linear": round(float((lin(wbi) @ [0.2126, 0.7152, 0.0722]).mean()), 4), "clipped_share": round(float((wbi.max(-1) >= 254.5 / 255).mean()), 5)}
            R["G6_" + sz] = g
        # the page's sky as light: horizontal irradiance / pi of its own sky dome (sun disc out) against the constant
        # sky term the page's ground shader uses (uSky) and its hemisphere light
        try:
            sky = read_exr(os.path.join(INP, J["sky"]["file"]))[..., :3]; Hh, Ww = sky.shape[:2]
            th = (0.5 - (np.arange(Hh) + 0.5) / Hh) * np.pi; up = th > 0
            sv = None
            for x in J["sizes"]["ref"]["view"]["lights"]:
                if x["type"] == "DirectionalLight": dv = bvec(np.array(x["pos"]) - np.array(x["target"])); sv = dv / np.linalg.norm(dv)
            u = (np.arange(Ww) + 0.5) / Ww; ph = (0.5 - u) * 2 * np.pi
            w_ = (np.sin(th) * np.cos(th))[:, None] * np.ones(Ww)[None] * up[:, None]
            if sv is not None:
                dx = np.cos(th)[:, None] * np.cos(ph)[None]; dy = np.cos(th)[:, None] * np.sin(ph)[None]; dz = np.sin(th)[:, None]
                w_ = w_ * (np.degrees(np.arccos(np.clip(dx * sv[0] + dy * sv[1] + dz * sv[2], -1, 1))) > 5)
            dA = (np.pi / Hh) * (2 * np.pi / Ww); E = (sky * w_[..., None]).sum((0, 1)) * dA
            gU = next((o.get("groundUniforms") for o in J["dump"]["objs"] if o["kind"] == "ground"), None) or {}
            hemi = [x for x in J["sizes"]["ref"]["view"]["lights"] if x["type"] == "HemisphereLight"]
            R["sky_light"] = {"sky_dome_E_over_pi": (E / np.pi).round(4).tolist(), "page_ground_uSky": gU.get("uSky"),
                              "page_hemisphere": [round(hemi[0]["intensity"] / np.pi, 4), hemi[0]["color"], hemi[0]["groundColor"]] if hemi else None,
                              "page_environmentIntensity": J["sizes"]["ref"]["view"].get("environmentIntensity")}
        except Exception as e: R["sky_light"] = {"error": str(e)}
        rep["scenes"][scene] = R
        # contact sheet row: web ref | cycles ref | poster | phone
        tiles = []
        for f in ("%s_ref_web%s.png", "%s_ref%s.png", "%s_poster%s.png", "%s_poster-p%s.png"):
            p = os.path.join(A.out, f % (scene, suffix))
            tiles.append(read_png(p)[..., :3] if os.path.exists(p) else None)
        sheet.append(tiles)
    # the contact sheet: 4 columns at 300 px height
    if sheet:
        Hh = 300; rows = []
        for tiles in sheet:
            row = []
            for t in tiles:
                if t is None: row.append(np.zeros((Hh, 300, 3))); continue
                w = int(round(t.shape[1] * Hh / t.shape[0])); row.append(resize_to(t, Hh, w)); row.append(np.ones((Hh, 6, 3)))
            rows.append(np.concatenate(row, 1))
        Wm = max(r.shape[1] for r in rows); rows = [np.pad(r, ((0, 6), (0, Wm - r.shape[1]), (0, 0))) for r in rows]
        sp = os.path.join(PROOFS, "stills_contact%s.png" % ("" if A.stage == "final" else "_proof")); write_png(sp, np.concatenate(rows, 0)); rep["contact_sheet"] = sp
    return rep


# ------------------------------------------------------------------------------------------------ main
if __name__ == "__main__":
    todo = [s for s in SCENES if not A.scene or s in A.scene.split(",")]
    runs = {}
    rp = os.path.join(A.out, "stills.runs%s%s.json" % ("" if A.stage == "final" else "_proof", "_grey" if A.probe_grey else ""))
    if os.path.exists(rp): runs = json.load(open(rp))
    if A.post:
        for scene in todo:
            jp = os.path.join(INP, scene + ".scene.json"); J = json.load(open(jp))
            for sz in A.what.split(","):
                name, FW, FH = OUTS[sz]; W, H = int(round(FW * SCALE)), int(round(FH * SCALE))
                exr = os.path.join(A.out, "exr", "%s_%s%s.exr" % (scene, name, "" if A.stage == "final" else "_proof"))
                if os.path.exists(exr): runs.setdefault(scene, {}).setdefault(sz, {}).update({**post_one(J, scene, sz, exr, W, H), "chain": chain_of(J)})
        json.dump(runs, open(rp, "w"), indent=1)
    elif not A.gates:
        for scene in todo:
            jp = os.path.join(INP, scene + ".scene.json")
            if not os.path.exists(jp): print("missing", jp); continue
            J = json.load(open(jp))
            for sz in A.what.split(","):
                if sz not in J["sizes"]: continue
                info = render_one(J, scene, sz); runs.setdefault(scene, {})[sz] = info
                json.dump(runs, open(rp, "w"), indent=1)
    if A.probe_grey: sys.exit(0)
    RUNS = runs
    rep = gates(); rep["runs"] = runs
    hashes = {}
    for f in (__file__, os.path.join(HERE, "common.py"), os.path.join(REPO, "tools", "sky-export.mjs")):
        if os.path.exists(f): hashes[os.path.relpath(f, REPO)] = hashlib.sha256(open(f, "rb").read()).hexdigest()
    rep["script_sha256"] = hashes
    K.report(A, "stills", rep)
