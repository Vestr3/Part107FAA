"""Helpers shared by tiles.py, horizon.py, slab.py and tunnel.py (Revision 8). Pure bpy + numpy, no PIL, so the
same code runs inside Blender's own Python on the PC.
Image arrays are numpy float32 HxWxC with row 0 at the TOP (as people read pictures); bpy stores row 0 at the bottom,
so every read and write here flips."""
import bpy, os, math, json, hashlib
import numpy as np


def to_bpy(a):
    a = np.asarray(a, np.float32)
    if a.ndim == 2: a = a[..., None]
    h, w, c = a.shape
    rgba = np.ones((h, w, 4), np.float32)
    if c == 1: rgba[..., 0] = rgba[..., 1] = rgba[..., 2] = a[..., 0]
    else: rgba[..., :min(c, 4)] = a[..., :min(c, 4)]
    return np.ascontiguousarray(rgba[::-1]).ravel(), w, h


def write_img(path, a, fmt="PNG", depth="8", mode=None, colorspace="Non-Color"):
    """Write values exactly as given (no view transform): Non-Color keeps the numbers, sRGB marks them as colour."""
    px, w, h = to_bpy(a)
    c = 1 if np.asarray(a).ndim == 2 else np.asarray(a).shape[2]
    mode = mode or {1: "BW", 3: "RGB", 4: "RGBA"}.get(c, "RGBA")
    img = bpy.data.images.new("_wi", w, h, float_buffer=True, alpha=(mode == "RGBA"))
    img.colorspace_settings.name = colorspace if fmt == "PNG" else "Linear Rec.709"
    img.pixels.foreach_set(px)
    sc = bpy.context.scene; s = sc.render.image_settings
    old = (s.file_format, s.color_depth, s.color_mode, sc.view_settings.view_transform, sc.view_settings.look)
    try:
        s.file_format = "PNG" if fmt == "PNG" else "OPEN_EXR"
        s.color_depth = depth if fmt == "PNG" else "32"
        s.color_mode = mode
        if fmt != "PNG": s.exr_codec = "ZIP"
        sc.view_settings.view_transform = "Standard"; sc.view_settings.look = "None"
        # Non-Color images are written raw; a "Standard" view keeps sRGB images as they are
        img.save_render(path, scene=sc)
    finally:
        s.file_format, s.color_depth, s.color_mode = old[0], old[1], old[2]
        sc.view_settings.view_transform, sc.view_settings.look = old[3], old[4]
    bpy.data.images.remove(img)


def write_exr(path, a): write_img(path, a, fmt="EXR")


def read_img(path):
    img = bpy.data.images.load(path, check_existing=False)
    w, h = img.size; a = np.array(img.pixels[:], np.float32).reshape(h, w, img.channels)[::-1].copy()
    bpy.data.images.remove(img); return a


def stats(a):
    a = np.asarray(a, np.float64)
    return {"mean": round(float(a.mean()), 5), "min": round(float(a.min()), 5), "max": round(float(a.max()), 5),
            "nan": int(np.isnan(a).sum()), "shape": list(a.shape)}


def box_down(a, f):
    h, w = a.shape[:2]; h2, w2 = h // f, w // f
    return a[:h2 * f, :w2 * f].reshape(h2, f, w2, f, *a.shape[2:]).mean(axis=(1, 3))


def fit(a, W, H):
    """Nearest/box resize to W x H for contact sheets (keeps aspect by letterboxing on dark grey)."""
    a = np.asarray(a, np.float32)
    if a.ndim == 2: a = np.repeat(a[..., None], 3, 2)
    if a.shape[2] == 4: a = a[..., :3] * a[..., 3:] + 0.18 * (1 - a[..., 3:])
    if a.shape[2] == 1: a = np.repeat(a, 3, 2)
    h, w = a.shape[:2]; s = min(W / w, H / h)
    nw, nh = max(1, int(w * s)), max(1, int(h * s))
    ys = np.minimum((np.arange(nh) + 0.5) / s, h - 1).astype(int); xs = np.minimum((np.arange(nw) + 0.5) / s, w - 1).astype(int)
    if s < 1:   # average a small box so thin detail survives the shrink
        k = max(1, int(1 / s)); acc = np.zeros((nh, nw, 3), np.float32)
        for dy in range(k):
            for dx in range(k):
                acc += a[np.minimum(ys + dy - k // 2, h - 1).clip(0), :][:, np.minimum(xs + dx - k // 2, w - 1).clip(0)]
        r = acc / (k * k)
    else: r = a[ys][:, xs]
    out = np.full((H, W, 3), 0.12, np.float32); oy, ox = (H - nh) // 2, (W - nw) // 2
    out[oy:oy + nh, ox:ox + nw] = r[..., :3]; return out


def sheet(tiles, cols, W, H, gap=6):
    """Compose already display ready (0..1 sRGB) arrays into a grid."""
    rows = (len(tiles) + cols - 1) // cols
    out = np.full((rows * H + (rows + 1) * gap, cols * W + (cols + 1) * gap, 3), 0.06, np.float32)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols); y, x = gap + r * (H + gap), gap + c * (W + gap)
        out[y:y + H, x:x + W] = fit(t, W, H)
    return out


def lin2srgb(x):
    x = np.clip(x, 0, None); return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def show_map(a, gamma=True, scale=None):
    """A bake as a picture: greyscale or RGB, scaled to its 99.5 percentile, sRGB curve."""
    a = np.asarray(a, np.float32)
    s = scale or max(1e-6, float(np.percentile(a, 99.5)))
    b = np.clip(a / s, 0, 1); return lin2srgb(b) if gamma else b


def nishita(strength=0.25, elev=35.0, rot=200.0):
    w = bpy.context.scene.world; w.use_nodes = True; nt = w.node_tree; nt.nodes.clear()
    sk = nt.nodes.new("ShaderNodeTexSky"); sk.sky_type = "SINGLE_SCATTERING"
    sk.sun_elevation = math.radians(elev); sk.sun_rotation = math.radians(rot); sk.sun_disc = True
    bg = nt.nodes.new("ShaderNodeBackground"); bg.inputs[1].default_value = strength
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(sk.outputs[0], bg.inputs[0]); nt.links.new(bg.outputs[0], out.inputs[0])


def camera(name, loc, target, lens=35.0, ortho=None, clip=(0.05, 500)):
    cd = bpy.data.cameras.new(name)
    if ortho: cd.type = "ORTHO"; cd.ortho_scale = ortho
    else: cd.lens = lens
    cd.clip_start, cd.clip_end = clip
    co = bpy.data.objects.new(name, cd); bpy.context.scene.collection.objects.link(co)
    co.location = loc
    d = np.array(target, float) - np.array(loc, float)
    from mathutils import Vector
    co.rotation_euler = Vector(d.tolist()).to_track_quat("-Z", "Y").to_euler()
    return co


def render(path, cam, w, h, transparent=False):
    sc = bpy.context.scene; sc.camera = cam
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = w, h, 100
    sc.render.film_transparent = transparent
    s = sc.render.image_settings; s.file_format = "PNG"; s.color_mode = "RGBA" if transparent else "RGB"; s.color_depth = "8"
    sc.render.filepath = path; bpy.ops.render.render(write_still=True)
    return read_img(path)


def render_exr(path, cam, w, h, transparent=True):
    """Linear float render (no view transform applied to EXR), returns HxWx4 premultiplied."""
    sc = bpy.context.scene; sc.camera = cam
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = w, h, 100
    sc.render.film_transparent = transparent
    s = sc.render.image_settings; s.file_format = "OPEN_EXR"; s.color_mode = "RGBA"; s.color_depth = "32"; s.exr_codec = "ZIP"
    sc.render.filepath = path; bpy.ops.render.render(write_still=True)
    return read_img(path)


def ground_plane(size=60.0, z=0.0, grey=0.18, name="proof_ground"):
    bpy.ops.mesh.primitive_plane_add(size=size, location=(0, 0, z)); g = bpy.context.object; g.name = name
    m = bpy.data.materials.new("proof_grey"); m.use_nodes = True
    m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (grey, grey, grey, 1)
    m.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.9
    g.data.materials.append(m); return g


def tri_count(objs):
    dg = bpy.context.evaluated_depsgraph_get(); T = 0
    for o in objs:
        ev = o.evaluated_get(dg); me = ev.to_mesh(); T += sum(len(p.vertices) - 2 for p in me.polygons); ev.to_mesh_clear()
    return T


def uv_layout_img(objs, res=1024, name="UV1"):
    """Rasterise UV1 islands (filled light, edges dark) to an array for the proof."""
    import bmesh
    img = np.full((res, res, 3), 0.08, np.float32)
    for oi, o in enumerate(objs):
        bm = bmesh.new(); bm.from_mesh(o.data); lay = bm.loops.layers.uv[name]
        col = np.array([0.35 + 0.4 * ((oi * 0.37) % 1), 0.55, 0.75 - 0.4 * ((oi * 0.61) % 1)], np.float32)
        for f in bm.faces:
            uv = np.array([[l[lay].uv.x, l[lay].uv.y] for l in f.loops]) * res
            for i in range(1, len(uv) - 1):
                tri = uv[[0, i, i + 1]]
                xa, xb = int(max(0, tri[:, 0].min())), int(min(res - 1, tri[:, 0].max())); ya, yb = int(max(0, tri[:, 1].min())), int(min(res - 1, tri[:, 1].max()))
                if xb < xa or yb < ya: continue
                gx, gy = np.meshgrid(np.arange(xa, xb + 1) + 0.5, np.arange(ya, yb + 1) + 0.5)
                (x0, y0), (x1, y1), (x2, y2) = tri
                d = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
                if abs(d) < 1e-12: continue
                l0 = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) / d; l1 = ((y2 - y0) * (gx - x2) + (x0 - x2) * (gy - y2)) / d
                ins = (l0 >= 0) & (l1 >= 0) & (l0 + l1 <= 1)
                sub = img[ya:yb + 1, xa:xb + 1]; sub[ins] = col
        bm.free()
    return img[::-1]


def sha_file(p):
    h = hashlib.sha256(); h.update(open(p, "rb").read()); return h.hexdigest()


def script_sha(path):
    return sha_file(path)[:16]


def margin_px(objs, res, name="UV1"):
    """Smallest gap in pixels between different UV islands, measured on a raster at res (approximate, by distance
    transform of island labels). Returns the minimum over island pairs, sampled."""
    import bmesh
    N = res; lab = np.zeros((N, N), np.int32); nid = 0
    for o in objs:
        bm = bmesh.new(); bm.from_mesh(o.data); lay = bm.loops.layers.uv[name]
        # islands by shared UV coordinates
        bm.faces.ensure_lookup_table(); parent = list(range(len(bm.faces)))
        def find(i):
            while parent[i] != i: parent[i] = parent[parent[i]]; i = parent[i]
            return i
        key = {}
        for f in bm.faces:
            for l in f.loops:
                k = (round(l[lay].uv.x, 5), round(l[lay].uv.y, 5), l.vert.index)
                if k in key: parent[find(f.index)] = find(key[k])
                else: key[k] = f.index
        isl = {}
        for f in bm.faces:
            r = find(f.index); isl.setdefault(r, nid + len(isl) + 1)
            uv = np.array([[l[lay].uv.x, l[lay].uv.y] for l in f.loops]) * N
            for i in range(1, len(uv) - 1):
                tri = uv[[0, i, i + 1]]
                xa, xb = int(max(0, np.floor(tri[:, 0].min()))), int(min(N - 1, np.ceil(tri[:, 0].max()))); ya, yb = int(max(0, np.floor(tri[:, 1].min()))), int(min(N - 1, np.ceil(tri[:, 1].max())))
                gx, gy = np.meshgrid(np.arange(xa, xb + 1) + 0.5, np.arange(ya, yb + 1) + 0.5)
                (x0, y0), (x1, y1), (x2, y2) = tri
                d = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
                if abs(d) < 1e-12: continue
                l0 = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) / d; l1 = ((y2 - y0) * (gx - x2) + (x0 - x2) * (gy - y2)) / d
                e = 0.0
                ins = (l0 >= -e) & (l1 >= -e) & (l0 + l1 <= 1 + e)
                sub = lab[ya:yb + 1, xa:xb + 1]; sub[ins] = isl[r]
        nid += len(isl); bm.free()
    # nearest distance between pixels of different labels: grow each label ring by ring
    best = 999; cur = lab.copy()
    for step in range(1, 40):
        nb = cur.copy()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            sh = np.roll(cur, (dy, dx), (0, 1))
            clash = (nb > 0) & (sh > 0) & (sh != nb)
            if clash.any(): return step * 2 - 1
            nb = np.where(nb == 0, sh, nb)
        cur = nb
    return best
