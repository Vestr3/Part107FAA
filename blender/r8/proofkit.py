"""Proof and gate helpers for the r8 airport items: sky, cameras, stills, contact sheets, UV1 atlas packing and the
atlas gate (coverage, overlap, island gap, texel density) measured on a raster at the final size."""
import bpy, bmesh, math, os, json
import numpy as np
from mathutils import Vector

def uv_islands(me, name="UV1"):
    """Polygon islands linked by shared vertices with the same UV (bpy_extras' mesh_linked_uv_islands links any loops
    with equal UV values, even on unconnected parts, which merges unrelated charts that start at the same UV)."""
    nl = len(me.loops); vi = np.zeros(nl, np.int64); me.loops.foreach_get("vertex_index", vi)
    uv = np.zeros(nl * 2, np.float64); me.uv_layers[name].data.foreach_get("uv", uv); uv = np.round(uv.reshape(-1, 2) * 1e5).astype(np.int64)
    ls = np.zeros(len(me.polygons), np.int64); me.polygons.foreach_get("loop_start", ls)
    lt = np.zeros(len(me.polygons), np.int64); me.polygons.foreach_get("loop_total", lt)
    poly_of_loop = np.repeat(np.arange(len(me.polygons)), lt)
    parent = list(range(len(me.polygons)))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    first = {}
    for li in range(nl):
        k = (int(vi[li]), int(uv[li, 0]), int(uv[li, 1])); p = int(poly_of_loop[li])
        q = first.setdefault(k, p)
        if q != p:
            ra, rb = find(p), find(q)
            if ra != rb: parent[ra] = rb
    groups = {}
    for p in range(len(me.polygons)): groups.setdefault(find(p), []).append(p)
    return list(groups.values())

class _MU:
    @staticmethod
    def mesh_linked_uv_islands(me):
        nm = me.uv_layers.active.name; return uv_islands(me, nm)
mu = _MU()

def png_write(path, rgb):
    """rgb float 0..1 HxWx3 (display referred), top row first."""
    h, w = rgb.shape[:2]
    img = bpy.data.images.new("_sheet", w, h, alpha=False, float_buffer=False)
    a = np.ones((h, w, 4), np.float32); a[..., :3] = np.clip(rgb, 0, 1)
    img.pixels.foreach_set(np.flipud(a).ravel()); img.filepath_raw = path; img.file_format = "PNG"; img.save()
    bpy.data.images.remove(img)

def png_read(path):
    img = bpy.data.images.load(path); w, h = img.size
    a = np.array(img.pixels[:], np.float32).reshape(h, w, img.channels)
    bpy.data.images.remove(img); return np.flipud(a)[..., :3]

def sky(elev_deg=35.0, az_deg=225.0, strength=1.0):
    """Physical sky (Nishita, called Multiple Scattering in Blender 5) with its sun disc. az = compass bearing of the sun."""
    w = bpy.context.scene.world; w.use_nodes = True; nt = w.node_tree; nt.nodes.clear()
    s = nt.nodes.new("ShaderNodeTexSky")
    types = [e.identifier for e in bpy.types.ShaderNodeTexSky.bl_rna.properties["sky_type"].enum_items]
    s.sky_type = "MULTIPLE_SCATTERING" if "MULTIPLE_SCATTERING" in types else "NISHITA"
    s.sun_disc = True; s.sun_elevation = math.radians(elev_deg)
    # Blender's sun_rotation is measured from +x toward +y? we set it from a measured convention below
    s.sun_rotation = math.radians((90.0 - az_deg) % 360.0) if False else math.radians((-az_deg + 90.0) % 360.0)
    bg = nt.nodes.new("ShaderNodeBackground"); bg.inputs[1].default_value = strength
    out = nt.nodes.new("ShaderNodeOutputWorld"); nt.links.new(s.outputs[0], bg.inputs[0]); nt.links.new(bg.outputs[0], out.inputs[0])
    return s

def night_world(strength=0.0008):
    w = bpy.context.scene.world; w.use_nodes = True; nt = w.node_tree; nt.nodes.clear()
    bg = nt.nodes.new("ShaderNodeBackground"); bg.inputs[0].default_value = (0.25, 0.32, 0.55, 1); bg.inputs[1].default_value = strength
    out = nt.nodes.new("ShaderNodeOutputWorld"); nt.links.new(bg.outputs[0], out.inputs[0])

def camera(pos, target, fov_v=36.0, ortho=0.0, w=960, h=600, clip=(0.1, 20000)):
    sc = bpy.context.scene
    cd = bpy.data.cameras.get("_proofcam") or bpy.data.cameras.new("_proofcam")
    cam = bpy.data.objects.get("_proofcam") or bpy.data.objects.new("_proofcam", cd)
    if cam.name not in sc.collection.objects: sc.collection.objects.link(cam)
    cd.clip_start, cd.clip_end = clip
    if ortho: cd.type = "ORTHO"; cd.ortho_scale = ortho; cd.sensor_fit = "AUTO"
    else:
        cd.type = "PERSP"; cd.sensor_fit = "VERTICAL"; cd.angle_y = math.radians(fov_v)
    cam.location = pos; d = Vector(target) - Vector(pos)
    cam.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    sc.camera = cam; sc.render.resolution_x = w; sc.render.resolution_y = h; sc.render.resolution_percentage = 100
    return cam

def still(path, samples, exposure=0.0):
    sc = bpy.context.scene; sc.cycles.samples = samples
    sc.view_settings.exposure = exposure
    sc.render.image_settings.file_format = "PNG"; sc.render.image_settings.color_depth = "8"; sc.render.image_settings.color_mode = "RGB"
    sc.render.filepath = path; bpy.ops.render.render(write_still=True)
    return path

def sheet(paths, cols, out, labels=None):
    ims = [png_read(p) for p in paths]; h, w = ims[0].shape[:2]
    rows = (len(ims) + cols - 1) // cols; S = np.ones((rows * h + (rows - 1) * 6, cols * w + (cols - 1) * 6, 3), np.float32) * 0.12
    for i, im in enumerate(ims):
        r, c = divmod(i, cols); im = im[:h, :w]
        S[r * (h + 6): r * (h + 6) + im.shape[0], c * (w + 6): c * (w + 6) + im.shape[1]] = im
    png_write(out, S); return out

def grey_ground(size=3000, z=-0.01, c=(0.18, 0.18, 0.18)):
    """Neutral ground for proofs only (never exported)."""
    me = bpy.data.meshes.new("_proofground"); s = size
    me.from_pydata([(-s, -s, z), (s, -s, z), (s, s, z), (-s, s, z)], [], [(0, 1, 2, 3)])
    m = bpy.data.materials.new("_proofground"); m.use_nodes = True
    m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (*c, 1)
    m.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.9
    me.materials.append(m); o = bpy.data.objects.new("_proofground", me); bpy.context.scene.collection.objects.link(o)
    return o

# ---------------- UV1 atlas ----------------
def pack_atlas(objs, res, gap_px, auto=()):
    """UV1 for objs: their planar metre charts (auto objects get smart project first), scaled to one texel density,
    then packed with gap_px at res (final size). Same layout at every stage."""
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.data.uv_layers.active = o.data.uv_layers["UV1"]; o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    if auto:
        bpy.ops.object.select_all(action="DESELECT")
        for o in auto: o.select_set(True)
        bpy.context.view_layer.objects.active = auto[0]
        bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(angle_limit=math.radians(55), island_margin=0.0, area_weight=0.0, scale_to_bounds=False)
        bpy.ops.object.mode_set(mode="OBJECT")
        for o in objs: o.select_set(True)
        bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT")
    try: bpy.ops.uv.select_all(action="SELECT")
    except Exception: pass
    bpy.ops.uv.average_islands_scale()
    bpy.ops.uv.pack_islands(rotate=True, rotate_method="CARDINAL", scale=True, margin_method="FRACTION",
                            margin=gap_px / res, shape_method="CONCAVE")
    bpy.ops.object.mode_set(mode="OBJECT")
    for o in objs:
        o.data.uv_layers.active = o.data.uv_layers["UV0"]; o.data.uv_layers["UV0"].active_render = True

def _raster_tri(idmap, xs, ys, val):
    N = idmap.shape[0]
    xa, xb = int(max(0, math.floor(xs.min()))), int(min(N - 1, math.ceil(xs.max()))); ya, yb = int(max(0, math.floor(ys.min()))), int(min(N - 1, math.ceil(ys.max())))
    if xb < xa or yb < ya: return 0
    gx, gy = np.meshgrid(np.arange(xa, xb + 1) + 0.5, np.arange(ya, yb + 1) + 0.5)
    d = (ys[1] - ys[2]) * (xs[0] - xs[2]) + (xs[2] - xs[1]) * (ys[0] - ys[2])
    if abs(d) < 1e-12: return 0
    l0 = ((ys[1] - ys[2]) * (gx - xs[2]) + (xs[2] - xs[1]) * (gy - ys[2])) / d
    l1 = ((ys[2] - ys[0]) * (gx - xs[2]) + (xs[0] - xs[2]) * (gy - ys[2])) / d
    ins = (l0 >= 0) & (l1 >= 0) & (l0 + l1 <= 1)
    sub = idmap[ya:yb + 1, xa:xb + 1]; clash = int(((sub >= 0) & (sub != val) & ins).sum())
    dup = int(((sub == val) & ins).sum())
    sub[ins] = val; return clash

def atlas_raster(objs, res, name="UV1"):
    """Island id map (-1 empty) at res, plus per face texel density and island count; overlap counted between islands."""
    idmap = -np.ones((res, res), np.int32); dens = []; area_w = []; nid = 0; clash = 0
    for o in objs:
        me = o.data; me.uv_layers.active = me.uv_layers[name]
        islands = mu.mesh_linked_uv_islands(me)
        fid = np.zeros(len(me.polygons), np.int32)
        for k, isl in enumerate(islands):
            for p in isl: fid[p] = nid + k
        nid += len(islands)
        uv = me.uv_layers[name].data; M = o.matrix_world
        for p in me.polygons:
            li = list(p.loop_indices); pts = [uv[i].uv for i in li]
            a2 = 0.0
            for i in range(1, len(pts) - 1):
                xs = np.array([pts[0].x, pts[i].x, pts[i + 1].x]) * res; ys = np.array([pts[0].y, pts[i].y, pts[i + 1].y]) * res
                a2 += abs((xs[1] - xs[0]) * (ys[2] - ys[0]) - (xs[2] - xs[0]) * (ys[1] - ys[0])) / 2
                clash += _raster_tri(idmap, xs, ys, fid[p.index])
            a3 = p.area * abs(M.determinant()) ** (2 / 3)
            if a3 > 1e-6 and a2 > 0: dens.append(math.sqrt(a2 / a3)); area_w.append(a3)
        me.uv_layers.active = me.uv_layers[0]
    return idmap, np.array(dens), np.array(area_w), nid, clash

def atlas_gate(objs, res, gap_px):
    idm, dens, aw, nid, clash = atlas_raster(objs, res)
    cov = float((idm >= 0).mean())
    # island gap: no pixel of another island within gap_px - 1 (chessboard) of any island pixel
    g = gap_px - 1; viol = 0; P = np.pad(idm, g, constant_values=-1)
    for dy in range(-g, g + 1):
        for dx in range(-g, g + 1):
            if dx == 0 and dy == 0: continue
            sh = P[g + dy: g + dy + res, g + dx: g + dx + res]
            viol += int(((idm >= 0) & (sh >= 0) & (sh != idm)).sum())
    # density percentiles weighted by area (texels per metre)
    order = np.argsort(dens); cw = np.cumsum(aw[order]) / aw.sum()
    pct = lambda q: float(dens[order][np.searchsorted(cw, q)])
    p10, p50, p90 = pct(0.10), pct(0.50), pct(0.90)
    return {"res": res, "coverage": round(cov, 4), "overlap_px": clash, "overlap_frac": round(clash / max(1, (idm >= 0).sum()), 6),
            "islands": nid, "gap_px_required": gap_px, "gap_violations_px": viol,
            "texel_per_m_p10": round(p10, 2), "texel_per_m_median": round(p50, 2), "texel_per_m_p90": round(p90, 2),
            "texel_p90_over_p10": round(p90 / p10, 3), "texel_min": round(float(dens.min()), 2), "texel_max": round(float(dens.max()), 2)}, idm

def uv_picture(idm, path, size=1024):
    r = idm.shape[0] // size if idm.shape[0] > size else 1
    m = idm[::r, ::r]; rng = np.random.default_rng(5)
    pal = rng.uniform(0.25, 0.95, (int(m.max()) + 2, 3)).astype(np.float32)
    img = np.where((m >= 0)[..., None], pal[np.maximum(m, 0)], 0.06)
    png_write(path, np.flipud(img))

def bake_picture(a, path, gamma=True, scale=1.0):
    v = np.clip(a * scale, 0, 1); v = np.sqrt(v) if gamma else v
    png_write(path, np.flipud(np.repeat(v[..., None], 3, 2)))

def coverage_mask(idm, res):
    """island mask at a bake resolution (nearest from the final raster)."""
    f = idm.shape[0] // res
    return (idm[f // 2::f, f // 2::f] >= 0)[:res, :res]

# ---------------- own atlas packer (skyline, rotation by 90 degrees), used instead of pack_islands ----------------
ORDERS = {"maxside": lambda r: (-max(r), -r[0] * r[1]), "area": lambda r: (-r[0] * r[1], -max(r)),
          "minside": lambda r: (-min(r), -max(r)), "perim": lambda r: (-(r[0] + r[1]), -max(r))}
def _skyline_pack(rects, W, H, order_key="maxside"):
    """rects: list of (w, h) integers. Returns list of (x, y, rot) or None if they do not fit."""
    sky = [[0, 0, W]]   # segments: x, y, width
    out = [None] * len(rects)
    order = sorted(range(len(rects)), key=lambda i: (ORDERS[order_key](rects[i]), i))
    for i in order:
        best = None
        for rot in (0, 1):
            w, h = rects[i] if rot == 0 else (rects[i][1], rects[i][0])
            if w > W or h > H: continue
            for si in range(len(sky)):
                x = sky[si][0]
                if x + w > W: break
                # height needed over [x, x + w)
                y = 0; wl = w; sj = si
                while wl > 0:
                    y = max(y, sky[sj][1]); wl -= sky[sj][2]; sj += 1
                    if sj >= len(sky) and wl > 0: y = None; break
                if y is None or y + h > H: continue
                # waste: area under the rect above the skyline
                waste = 0; wl = w; sj = si
                while wl > 0:
                    seg = min(wl, sky[sj][2]); waste += seg * (y - sky[sj][1]); wl -= seg; sj += 1
                key = (y + h, waste, x)
                if best is None or key < best[0]: best = (key, si, x, y, w, h, rot)
        if best is None: return None
        _, si, x, y, w, h, rot = best; out[i] = (x, y, rot)
        # update skyline
        new = [x, y + h, w]; res_ = []
        for seg in sky:
            sx, sy, sw = seg; ex = sx + sw
            if ex <= x or sx >= x + w: res_.append(seg); continue
            if sx < x: res_.append([sx, sy, x - sx])
            if ex > x + w: res_.append([x + w, sy, ex - (x + w)])
        res_.append(new); res_.sort(key=lambda s_: s_[0])
        merged = []
        for seg in res_:
            if merged and merged[-1][1] == seg[1] and merged[-1][0] + merged[-1][2] == seg[0]: merged[-1][2] += seg[2]
            else: merged.append(seg)
        sky = merged
    return out

def pack_atlas_skyline(objs, res, gap_px, auto=()):
    """UV1 atlas: (1) auto objects get a smart project; (2) every island is scaled to metres by its 3D area
    (one texel density everywhere); (3) islands are packed by their bounding boxes with a skyline packer, rotation
    allowed, each in a cell gap_px larger than the island; (4) the density is the largest that fits. Deterministic."""
    if auto:
        bpy.ops.object.select_all(action="DESELECT")
        for o in auto: o.data.uv_layers.active = o.data.uv_layers["UV1"]; o.select_set(True)
        bpy.context.view_layer.objects.active = auto[0]
        bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=0.0, area_weight=0.0, scale_to_bounds=False)
        bpy.ops.object.mode_set(mode="OBJECT")
    isl = []   # (obj, loop index array, u array, v array)
    for o in objs:
        me = o.data; me.uv_layers.active = me.uv_layers["UV1"]
        uvl = me.uv_layers["UV1"].data; n = len(uvl)
        uv = np.zeros(n * 2, np.float64); uvl.foreach_get("uv", uv); uv = uv.reshape(-1, 2)
        for I in mu.mesh_linked_uv_islands(me):
            loops = np.array([li for p in I for li in me.polygons[p].loop_indices], np.int64)
            a3 = sum(me.polygons[p].area for p in I)
            a2 = 0.0
            for p in I:
                li = list(me.polygons[p].loop_indices); P = uv[li]
                x, y = P[:, 0], P[:, 1]; a2 += abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2
            s_ = math.sqrt(a3 / a2) if a2 > 1e-12 else 1.0
            P = uv[loops] * s_; P -= P.min(0)
            isl.append([o, loops, P])
        me.uv_layers.active = me.uv_layers[0]
    sizes = [(float(P[:, 0].max()), float(P[:, 1].max())) for _, _, P in isl]
    def try_d(d, ok):
        rects = [(int(math.ceil(w * d)) + gap_px + 1, int(math.ceil(h * d)) + gap_px + 1) for w, h in sizes]
        return _skyline_pack(rects, res, res, ok)
    best = None
    for ok in ORDERS:                      # the densest of four deterministic orders
        lo, hi = 0.1, 200.0; b_ = None
        for _ in range(22):
            mid = math.sqrt(lo * hi); r = try_d(mid, ok)
            if r is None: hi = mid
            else: lo = mid; b_ = (mid, r)
        if b_ and (best is None or b_[0] > best[0]): best = b_
    d, place = best
    per = {}
    for (o, loops, P), (x, y, rot), (w, h) in zip(isl, place, sizes):
        Q = P * d
        if rot: Q = np.stack([Q[:, 1], w * d - Q[:, 0]], 1)
        Q = (Q + np.array([x + gap_px / 2 + 0.5, y + gap_px / 2 + 0.5])) / res
        per.setdefault(o.name, []).append((loops, Q))
    for o in objs:
        uvl = o.data.uv_layers["UV1"].data; uv = np.zeros(len(uvl) * 2, np.float64); uvl.foreach_get("uv", uv); uv = uv.reshape(-1, 2)
        for loops, Q in per.get(o.name, []): uv[loops] = Q
        uvl.foreach_set("uv", uv.ravel().astype(np.float32))
        o.data.uv_layers.active = o.data.uv_layers["UV0"]; o.data.uv_layers["UV0"].active_render = True
    return d
