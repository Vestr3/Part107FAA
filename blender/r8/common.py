"""Shared helpers for Revision 8 (the RTX 5090 renders). Every r8 script imports this.

One set of arguments on every script:
  --out DIR        where outputs go (EXR masters in DIR/exr, delivery files in DIR)
  --stage proof|final   proof = cloud CPU, quarter size bakes, 48 samples; final = full size, job.json samples
  --gpu            use OptiX on the first NVIDIA card (the RTX 5090); else CPU
  --threads N      CPU threads (cloud: keep 1 or 2 so workers do not fight)
  --samples N      override samples
  --scale S        override the bake/still size factor
Conventions: Blender x east, y north, z up, metres. UV0 = tiling detail, UV1 = unique lightmap UVs ("UV1").
Bakes are greyscale float, written as EXR masters and as 16 bit PNG for the cloud encoder.
"""
import bpy, sys, os, json, math, argparse, hashlib
import numpy as np

def args(extra=None):
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/r8/out"); ap.add_argument("--stage", default="proof")
    ap.add_argument("--gpu", action="store_true"); ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--samples", type=int, default=0); ap.add_argument("--scale", type=float, default=0.0)
    if extra: extra(ap)
    A = ap.parse_args(argv)
    if not A.scale: A.scale = 1.0 if A.stage == "final" else 0.25
    os.makedirs(A.out, exist_ok=True); os.makedirs(os.path.join(A.out, "exr"), exist_ok=True)
    return A

def reset():
    for c in (bpy.data.objects, bpy.data.meshes, bpy.data.materials, bpy.data.images, bpy.data.lights,
              bpy.data.cameras, bpy.data.curves, bpy.data.node_groups, bpy.data.collections, bpy.data.textures):
        for x in list(c):
            try: c.remove(x)
            except Exception: pass
    sc = bpy.context.scene
    if sc.world is None: sc.world = bpy.data.worlds.new("world")
    return sc

def device(A, samples):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.samples = A.samples or samples
    sc.cycles.use_denoising = True
    sc.cycles.denoiser = "OPENIMAGEDENOISE"
    sc.render.threads_mode = "FIXED"; sc.render.threads = max(1, A.threads)
    if A.gpu:
        pr = bpy.context.preferences.addons["cycles"].preferences
        pr.compute_device_type = "OPTIX"; pr.get_devices()
        for d in pr.devices: d.use = d.type == "OPTIX" and ("5090" in d.name or "RTX" in d.name)
        sc.cycles.device = "GPU"
    else:
        sc.cycles.device = "CPU"
    sc.view_settings.view_transform = "Khronos PBR Neutral" if "Khronos PBR Neutral" in [v.identifier for v in bpy.types.ColorManagedViewSettings.bl_rna.properties["view_transform"].enum_items] else "Standard"
    return sc

def mesh_objs(objs=None):
    return [o for o in (objs or bpy.context.scene.objects) if o.type == "MESH"]

def apply_all(objs):
    """Apply modifiers and scale so bakes and exports see the final geometry."""
    for o in objs:
        bpy.context.view_layer.objects.active = o
        for m in list(o.modifiers):
            try:
                with bpy.context.temp_override(object=o, active_object=o):
                    bpy.ops.object.modifier_apply(modifier=m.name)
            except Exception as e: print("modifier", o.name, m.name, e)

def uv1(objs, res, margin_px=8, name="UV1"):
    """Unique, non overlapping lightmap UVs packed into one atlas for all objs (one material set = one atlas)."""
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        me = o.data
        if name not in me.uv_layers:
            if len(me.uv_layers) == 0: me.uv_layers.new(name="UV0")
            me.uv_layers.new(name=name)
        me.uv_layers.active = me.uv_layers[name]
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(60), island_margin=0.0, area_weight=0.0, scale_to_bounds=False)
    bpy.ops.uv.average_islands_scale()
    bpy.ops.uv.pack_islands(margin=margin_px / res, rotate=True, shape_method="CONCAVE", margin_method="FRACTION")
    bpy.ops.object.mode_set(mode="OBJECT")
    for o in objs: o.data.uv_layers.active = o.data.uv_layers[0]; o.data.uv_layers[0].active_render = True

def uv1_stats(objs, res, name="UV1"):
    """Coverage, overlap (sampled raster) and texel density spread of the UV1 atlas."""
    import bmesh
    N = 1024; cov = np.zeros((N, N), np.uint16); dens = []
    for o in objs:
        bm = bmesh.new(); bm.from_mesh(o.data); bm.transform(o.matrix_world)
        lay = bm.loops.layers.uv[name]
        for f in bm.faces:
            uv = [l[lay].uv.copy() for l in f.loops]; a3 = f.calc_area()
            a2 = 0.0
            for i in range(1, len(uv) - 1):
                (x0, y0), (x1, y1), (x2, y2) = uv[0], uv[i], uv[i + 1]
                a2 += abs((x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)) / 2
                xs = np.array([x0, x1, x2]) * N; ys = np.array([y0, y1, y2]) * N
                xa, xb = int(max(0, xs.min())), int(min(N - 1, xs.max())); ya, yb = int(max(0, ys.min())), int(min(N - 1, ys.max()))
                if xb < xa or yb < ya: continue
                gx, gy = np.meshgrid(np.arange(xa, xb + 1) + 0.5, np.arange(ya, yb + 1) + 0.5)
                d = (ys[1] - ys[2]) * (xs[0] - xs[2]) + (xs[2] - xs[1]) * (ys[0] - ys[2])
                if abs(d) < 1e-12: continue
                l0 = ((ys[1] - ys[2]) * (gx - xs[2]) + (xs[2] - xs[1]) * (gy - ys[2])) / d
                l1 = ((ys[2] - ys[0]) * (gx - xs[2]) + (xs[0] - xs[2]) * (gy - ys[2])) / d
                ins = (l0 >= 0) & (l1 >= 0) & (l0 + l1 <= 1)
                cov[ya:yb + 1, xa:xb + 1] += ins.astype(np.uint16)
            if a3 > 1e-6 and a2 > 0: dens.append(math.sqrt(a2 / a3) * res)   # texels per metre
        bm.free()
    d = np.array(dens) if dens else np.array([0.0])
    return {"coverage": float((cov > 0).mean()), "overlap": float((cov > 1).sum() / max(1, (cov > 0).sum())),
            "texel_per_m_median": float(np.median(d)), "texel_p10": float(np.percentile(d, 10)), "texel_p90": float(np.percentile(d, 90))}

def _bake_image(name, res):
    if name in bpy.data.images: bpy.data.images.remove(bpy.data.images[name])
    return bpy.data.images.new(name, res, res, float_buffer=True, alpha=False)

def _targets(objs, img, name="UV1"):
    """Put an image node (active) in every material slot of objs, with UV1 as the bake target."""
    for o in objs:
        o.data.uv_layers.active = o.data.uv_layers[name]
        for s in o.material_slots:
            m = s.material
            if m is None: continue
            m.use_nodes = True; nt = m.node_tree
            n = nt.nodes.get("_bake") or nt.nodes.new("ShaderNodeTexImage"); n.name = "_bake"
            n.image = img; nt.nodes.active = n; n.select = True

def _clear_targets(objs):
    for o in objs:
        o.data.uv_layers.active = o.data.uv_layers[0]
        for s in o.material_slots:
            m = s.material
            if m and m.node_tree and "_bake" in m.node_tree.nodes: m.node_tree.nodes.remove(m.node_tree.nodes["_bake"])

def _select(objs):
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs: o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]

def _cover(objs, res):
    """Which pixels a bake writes: a 1 sample emission bake of 1 on every face, margin 0 (Cycles leaves the rest at 0)."""
    saved = []
    for o in objs:
        for s in o.material_slots:
            m = s.material
            if m is None or any(x[0] is m for x in saved): continue
            nt = m.node_tree; out = nt.nodes.get("Material Output")
            old = out.inputs["Surface"].links[0].from_socket if out.inputs["Surface"].links else None
            em = nt.nodes.new("ShaderNodeEmission"); em.inputs[0].default_value = (1, 1, 1, 1); em.inputs[1].default_value = 1.0
            nt.links.new(em.outputs[0], out.inputs["Surface"]); saved.append((m, old, em))
    sc = bpy.context.scene; ns = sc.cycles.samples; sc.cycles.samples = 1
    img = _bake_image("_cv", res); _targets(objs, img); _select(objs); sc.render.bake.margin = 0
    bpy.ops.object.bake(type="EMIT", margin=0)
    a = np.array(img.pixels[:], np.float32).reshape(res, res, 4)[..., 0] > 0.5
    _clear_targets(objs); sc.cycles.samples = ns
    for m, old, em in saved:
        nt = m.node_tree; out = nt.nodes["Material Output"]; nt.nodes.remove(em)
        if old: nt.links.new(old, out.inputs["Surface"])
    return a

def dilate(a, known, steps):
    """Grow baked islands into the gaps, one ring per step, stopping where islands meet (no island is overwritten)."""
    known = known.copy(); v = np.where(known, a, 0.0).astype(np.float64)
    for _ in range(steps):
        if known.all(): break
        P = np.pad(v, 1); K = np.pad(known.astype(np.float64), 1); sm = np.zeros_like(v); cnt = np.zeros_like(v)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0: continue
                k = K[1 + dy:1 + dy + v.shape[0], 1 + dx:1 + dx + v.shape[1]]
                sm += P[1 + dy:1 + dy + v.shape[0], 1 + dx:1 + dx + v.shape[1]] * k; cnt += k
        new = (~known) & (cnt > 0); v[new] = sm[new] / cnt[new]; known = known | new
    return v.astype(np.float32)

LAST_COVER = {}

def _bake_margin_safe(objs, res, kind, margin, pass_filter=None):
    """Bake at margin 0 (Cycles applies a margin per object, which overwrites neighbouring islands in a shared atlas),
    then dilate by `margin` px ourselves. LAST_COVER[res] holds the in-island mask for gates."""
    sc = bpy.context.scene
    cov = _cover(objs, res); LAST_COVER[res] = cov
    img = _bake_image("_bk", res); _targets(objs, img); _select(objs); sc.render.bake.margin = 0
    sc.render.bake.target = "IMAGE_TEXTURES"
    if kind == "DIFFUSE": bpy.ops.object.bake(type="DIFFUSE", pass_filter=pass_filter, margin=0)
    else: bpy.ops.object.bake(type=kind, margin=0)
    a = np.array(img.pixels[:], np.float32).reshape(res, res, 4)[..., 0].copy()
    _clear_targets(objs)
    return dilate(a, cov, margin)

def bake_light_only(objs, res, samples, margin, world_strength, occluders=()):
    """Diffuse light without colour on UV1. Returns float image array HxW (R channel)."""
    sc = bpy.context.scene; sc.cycles.samples = samples
    sc.render.bake.use_pass_direct = True; sc.render.bake.use_pass_indirect = True; sc.render.bake.use_pass_color = False
    return _bake_margin_safe(objs, res, "DIFFUSE", margin, {"DIRECT", "INDIRECT"})

def in_island_zero_frac(a, res):
    """Share of in-island pixels at 0 (gate G4), using the cover mask of the last bake at this size."""
    cov = LAST_COVER.get(res)
    if cov is None: return None
    return float(((a <= 1e-5) & cov).sum() / max(1, cov.sum()))

def grey_override(value=0.8):
    """Every material's base colour to a neutral grey (sky visibility bake), returns a restore function."""
    saved = []
    for m in bpy.data.materials:
        if not m.use_nodes: continue
        b = m.node_tree.nodes.get("Principled BSDF")
        if not b: continue
        inp = b.inputs["Base Color"]; link = inp.links[0] if inp.links else None
        saved.append((m, link.from_socket if link else None, tuple(inp.default_value), b.inputs["Emission Strength"].default_value))
        if link: m.node_tree.links.remove(link)
        inp.default_value = (value, value, value, 1); b.inputs["Emission Strength"].default_value = 0.0
    def restore():
        for m, src, dv, es in saved:
            b = m.node_tree.nodes["Principled BSDF"]; b.inputs["Base Color"].default_value = dv
            b.inputs["Emission Strength"].default_value = es
            if src: m.node_tree.links.new(src, b.inputs["Base Color"])
    return restore

def world_uniform(strength, color=(1, 1, 1)):
    w = bpy.context.scene.world; w.use_nodes = True; nt = w.node_tree; nt.nodes.clear()
    bg = nt.nodes.new("ShaderNodeBackground"); out = nt.nodes.new("ShaderNodeOutputWorld")
    bg.inputs[0].default_value = (*color, 1); bg.inputs[1].default_value = strength
    nt.links.new(bg.outputs[0], out.inputs[0])

def bake_skyvis(objs, res, samples, margin=16):
    """Sky visibility with bounce: white world strength 1, lights off, grey 0.8 albedo, 2 diffuse bounces."""
    sc = bpy.context.scene
    lights = [o for o in sc.objects if o.type == "LIGHT"]; hid = [(o, o.hide_render) for o in lights]
    for o in lights: o.hide_render = True
    world_uniform(1.0); sc.cycles.diffuse_bounces = 2; restore = grey_override(0.8)
    a = bake_light_only(objs, res, samples, margin, 1.0)
    restore(); [setattr(o, "hide_render", h) for o, h in hid]
    return np.clip(a, 0, 1.25)

def bake_night(objs, res, samples, lamps, margin=16):
    """Light from the lamps only (world black), light without colour. lamps: list of light objects to keep on."""
    sc = bpy.context.scene
    lights = [o for o in sc.objects if o.type == "LIGHT"]; hid = [(o, o.hide_render) for o in lights]
    for o in lights: o.hide_render = o not in lamps
    world_uniform(0.0); sc.cycles.diffuse_bounces = 3
    a = bake_light_only(objs, res, samples, margin, 0.0)
    [setattr(o, "hide_render", h) for o, h in hid]
    return np.maximum(a, 0)

def bake_emit(objs, res, samples, socket_fn, margin=16):
    """Bake a procedural mask: socket_fn(material) returns an output socket in that material to bake (0..1)."""
    sc = bpy.context.scene; sc.cycles.samples = max(1, min(samples, 16))
    saved = []
    for o in objs:
        for s in o.material_slots:
            m = s.material
            if m is None or any(x[0] is m for x in saved): continue
            nt = m.node_tree; out = nt.nodes.get("Material Output")
            old = out.inputs["Surface"].links[0].from_socket if out.inputs["Surface"].links else None
            em = nt.nodes.new("ShaderNodeEmission"); em.name = "_em"
            src = socket_fn(m)
            if src is not None: nt.links.new(src, em.inputs[0])
            else: em.inputs[0].default_value = (0, 0, 0, 1)
            nt.links.new(em.outputs[0], out.inputs["Surface"]); saved.append((m, old, em))
    a = _bake_margin_safe(objs, res, "EMIT", margin)
    for m, old, em in saved:
        nt = m.node_tree; out = nt.nodes["Material Output"]; nt.nodes.remove(em)
        if old: nt.links.new(old, out.inputs["Surface"])
    _clear_targets(objs); return np.clip(a, 0, 1)

def write_exr(path, a):
    h, w = a.shape[:2]; c = 1 if a.ndim == 2 else a.shape[2]
    img = bpy.data.images.new("_w", w, h, float_buffer=True, alpha=True)
    rgba = np.ones((h, w, 4), np.float32)
    if c == 1: rgba[..., 0] = rgba[..., 1] = rgba[..., 2] = a
    else: rgba[..., :c] = a[..., :c]
    img.pixels.foreach_set(rgba.ravel()); img.filepath_raw = path; img.file_format = "OPEN_EXR"
    img.save(); bpy.data.images.remove(img)

def write_png16(path, a):
    """0..1 float, linear values kept as they are (the cloud encoder applies the delivery curve)."""
    h, w = a.shape[:2]
    img = bpy.data.images.new("_p", w, h, float_buffer=True, alpha=False)
    img.colorspace_settings.name = "Non-Color"
    rgba = np.ones((h, w, 4), np.float32); g = np.clip(a if a.ndim == 2 else a[..., 0], 0, 1)
    rgba[..., 0] = rgba[..., 1] = rgba[..., 2] = g
    img.pixels.foreach_set(rgba.ravel()); img.filepath_raw = path; img.file_format = "PNG"
    sc = bpy.context.scene; s = sc.render.image_settings
    old = (s.file_format, s.color_depth, s.color_mode)
    s.file_format = "PNG"; s.color_depth = "16"; s.color_mode = "BW"
    img.save_render(path, scene=sc); s.file_format, s.color_depth, s.color_mode = old
    bpy.data.images.remove(img)

def save_bake(A, name, a):
    write_exr(os.path.join(A.out, "exr", name + ".exr"), a)
    write_png16(os.path.join(A.out, name + ".png"), a)
    st = {"mean": float(a.mean()), "min": float(a.min()), "max": float(a.max()), "nan": int(np.isnan(a).sum()),
          "zero_frac": float((a <= 1e-5).mean()), "shape": list(a.shape)}
    print("BAKE", name, json.dumps(st)); return st

def export_glb(objs, path, uv1=True):
    _select(objs)
    bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", use_selection=True, export_apply=True,
                              export_yup=True, export_texcoords=True, export_normals=True, export_tangents=False,
                              export_materials="EXPORT", export_image_format="WEBP", export_image_quality=90,
                              export_extras=True, export_animations=False, export_cameras=False, export_lights=False)
    return fingerprint(objs)

def fingerprint(objs):
    dg = bpy.context.evaluated_depsgraph_get(); V = T = 0; lo = np.full(3, 1e9); hi = np.full(3, -1e9); h = hashlib.sha256()
    for o in sorted(objs, key=lambda o: o.name):
        ev = o.evaluated_get(dg); me = ev.to_mesh()
        co = np.zeros(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
        M = np.array(o.matrix_world); co = co @ M[:3, :3].T + M[:3, 3]
        V += len(me.vertices); T += sum(len(p.vertices) - 2 for p in me.polygons)
        if len(co): lo = np.minimum(lo, co.min(0)); hi = np.maximum(hi, co.max(0)); h.update(np.round(co, 3).tobytes())
        ev.to_mesh_clear()
    return {"verts": V, "tris": T, "min": [round(float(x), 3) for x in lo], "max": [round(float(x), 3) for x in hi],
            "hash": h.hexdigest()[:16]}

def report(A, name, data):
    p = os.path.join(A.out, name + ".report.json"); json.dump(data, open(p, "w"), indent=1); print("REPORT", p)
