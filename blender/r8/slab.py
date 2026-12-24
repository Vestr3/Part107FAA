"""Revision 8, row 8: the inspection slab (field/slab.glb) under the drone on Part by part, operations preflight and the
performance hot day scene. Replaces the canvas concrete of app/scene-kit/ground.ts (concreteTex): same outer size,
3.2 m square, 0.08 m tall, its base at the group origin (ground), its top at 0.08 m, centred on the origin.

Model: cast slab with a tooled (edger) round on the top arris and the corners, a tooled control joint across the middle
(x axis), four galvanised anchor bolts with washers and nuts near the corners. Detail is baked from procedurals in
object space onto one atlas (UV0 = UV1, unique, no overlap):
  slab_color  albedo (sRGB), painted landing ring (r 1.152 m to its centre line, 0.08 m wide, as today) and centre
              cross, both worn; a worn scuff ring where the drone's feet land; trowel swirls, curing blotches,
              edger bands, rust bleed at the bolts, an oil stain, efflorescence at the joint, soil at the edges
  slab_normal tangent space (OpenGL, +Y = +v) from the procedural relief
  slab_orm    R = sky visibility (method A, with the ground round it), G = roughness, B = metallic
Materials: concrete_slab (body) and metal_slab_anchor (bolts); both use the same three maps, factors 1.
Usage: python slab.py -- --out DIR --stage proof|final [--gpu] [--threads N]
"""
import bpy, bmesh, sys, os, math, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import common as C
import util_ths as U
from nodes_ths import G, new_mat

A = C.args(lambda ap: ap.add_argument("--fp-only", action="store_true"))
FINAL = A.stage == "final"
RES = int(round(2048 * A.scale))        # 2048 final, 512 proof
LITE = RES // 2
MARGIN = max(4, int(round(16 * A.scale)))
SKY_S = A.samples or (512 if FINAL else 48)
TEX_S = 16
PROOF = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(A.out))), "proofs", os.path.basename(os.path.abspath(A.out)))
os.makedirs(PROOF, exist_ok=True)
T0 = time.time()
SIZE, THICK = 3.2, 0.08
RING_R, RING_W = 1.152, 0.081          # ground.ts: N*0.36 of 3.2 m, line 26 of 1024 px
CROSS_L, CROSS_W = 0.5625, 0.0875      # 180 and 28 px of 1024
ANCH = [(sx * 1.35, sy * 1.35) for sx in (-1, 1) for sy in (-1, 1)]


# ---------------- geometry ----------------
def build():
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts: v.co.x *= SIZE; v.co.y *= SIZE; v.co.z = (v.co.z + 0.5) * THICK
    bot = [f for f in bm.faces if f.normal.z < -0.5]; bmesh.ops.delete(bm, geom=bot, context="FACES")
    edges = [e for e in bm.edges if (e.verts[0].co.z > THICK - 1e-4 and e.verts[1].co.z > THICK - 1e-4) or
             (abs(e.verts[0].co.x - e.verts[1].co.x) < 1e-6 and abs(e.verts[0].co.y - e.verts[1].co.y) < 1e-6)]
    bmesh.ops.bevel(bm, geom=edges, offset=0.012, segments=3, profile=0.5, affect="EDGES", clamp_overlap=True)
    me = bpy.data.meshes.new("slab"); bm.to_mesh(me); bm.free()
    body = bpy.data.objects.new("slab", me); bpy.context.scene.collection.objects.link(body)
    # the tooled control joint: 8 mm wide at the top, 22 mm deep, across the slab along x through the middle
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, THICK)); cut = bpy.context.object
    cut.scale = (SIZE + 0.2, 0.008, 0.044); bpy.ops.object.transform_apply(scale=True)
    md = body.modifiers.new("joint", "BOOLEAN"); md.object = cut; md.operation = "DIFFERENCE"; md.solver = "EXACT"
    C.apply_all([body]); bpy.data.objects.remove(cut)
    # anchors: galvanised J bolt stub (16 mm rod, 45 mm proud), 40 mm washer, 24 mm hex nut
    parts = []
    for (x, y) in ANCH:
        bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=0.008, depth=0.046, location=(x, y, THICK + 0.023)); parts.append(bpy.context.object)
        bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.020, depth=0.003, location=(x, y, THICK + 0.0015)); parts.append(bpy.context.object)
        bpy.ops.mesh.primitive_cylinder_add(vertices=6, radius=0.01386, depth=0.014, location=(x, y, THICK + 0.003 + 0.007)); n = bpy.context.object
        n.rotation_euler.z = math.radians(15 + 23 * (x > 0) + 11 * (y > 0)); parts.append(n)
    for p in parts:   # the faces that sit on the slab or inside the washer and nut are never seen: drop them
        bm = bmesh.new(); bm.from_mesh(p.data)
        dead = [f for f in bm.faces if f.normal.z < -0.9]
        bmesh.ops.delete(bm, geom=dead, context="FACES"); bm.to_mesh(p.data); bm.free()
    for p in parts:
        md = p.modifiers.new("b", "BEVEL"); md.width = 0.0012; md.segments = 1; md.limit_method = "ANGLE"
    C.apply_all(parts)
    bpy.ops.object.select_all(action="DESELECT")
    for p in parts: p.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]; bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    bpy.ops.object.join(); anch = bpy.context.object; anch.name = "slab_anchors"
    # one object, two materials
    mc = bpy.data.materials.new("concrete_slab"); mm = bpy.data.materials.new("metal_slab_anchor")
    body.data.materials.append(mc); anch.data.materials.append(mm)
    bpy.ops.object.select_all(action="DESELECT"); anch.select_set(True); body.select_set(True)
    bpy.context.view_layer.objects.active = body; bpy.ops.object.join()
    o = bpy.context.object; o.name = "slab"
    # faces the boolean cut out come in with the cutter's empty slot: they are concrete
    ci = [i for i, sl in enumerate(o.material_slots) if sl.material is mc][0]
    for p in o.data.polygons:
        if o.material_slots[p.material_index].material is None: p.material_index = ci
    for i in reversed(range(len(o.material_slots))):
        if o.material_slots[i].material is None:
            o.active_material_index = i
            with bpy.context.temp_override(object=o, active_object=o): bpy.ops.object.material_slot_remove()
    for p in o.data.polygons: p.use_smooth = False
    # smooth shading on the round arris and the bolts, flat on the big faces: split by angle
    o.data.set_sharp_from_angle(angle=math.radians(35)) if hasattr(o.data, "set_sharp_from_angle") else None
    for p in o.data.polygons: p.use_smooth = True
    return o


# ---------------- procedural surface (object space, metres) ----------------
def surface(m, kind, off=(0.0, 0.0, 0.0)):
    """kind: 'albedo' -> colour socket, 'rough' -> float, 'metal' -> float, 'height' -> float metres.
    off shifts the point the procedurals are read at (for the height gradient)."""
    g = G(m.node_tree); P = g.vadd(g.objco(), off); x, y, z = g.sep(P)
    r = g.sqrt(g.add(g.mul(x, x), g.mul(y, y)))
    is_metal = m.name.startswith("metal_")
    top = g.mrange(z, THICK - 0.004, THICK - 0.0005, 0.0, 1.0)            # 1 on the top face
    side = g.sub(1.0, top)
    edge_d = g.mn(g.sub(SIZE / 2, g.abs(x)), g.sub(SIZE / 2, g.abs(y)))   # distance to the slab's outer edge
    joint_d = g.abs(y)
    # base concrete
    agg_c = g.sep(g.vor3(P, 160.0, out="Color"))
    agg = g.sub(agg_c[0], 0.5)
    b1 = g.sub(g.noise3(P, 3.2, 6.0, 0.62), 0.5)
    b2 = g.sub(g.noise3(g.vadd(P, (11.0, 3.0, 0.0)), 0.9, 3.0, 0.5), 0.5)
    fine = g.sub(g.noise3(P, 420.0, 3.0, 0.6), 0.5)
    # power trowel swirls: arcs round random centres
    tv = g.vor3(g.vmul(P, (1.0, 1.0, 0.0)), 1.6, out="Distance")
    swirl = g.mul(g.sub(g.math("SINE", g.mul(tv, 60.0)), 0.0), g.mrange(g.noise3(g.vadd(P, (5.0, 0.0, 0.0)), 2.5, 2.0), 0.4, 0.7, 0.0, 1.0))
    # edger bands: 65 mm smooth band along the outer edge and both sides of the joint
    band = g.mx(g.mrange(edge_d, 0.075, 0.060, 0.0, 1.0, "SMOOTHSTEP"), g.mrange(joint_d, 0.072, 0.058, 0.0, 1.0, "SMOOTHSTEP"))
    band = g.mul(band, top)
    # bug holes and pores
    pd = g.vor3(P, 55.0); pc = g.sep(g.vor3(P, 55.0, out="Color"))[0]
    pore = g.mul(g.mrange(pd, 0.16, 0.06, 0.0, 1.0, "SMOOTHSTEP"), g.mrange(pc, 0.80, 0.83, 0.0, 1.0))
    pore = g.mul(pore, g.sub(1.0, g.mul(band, 0.8)))
    # the painted ring and the centre cross
    ringd = g.abs(g.sub(r, RING_R))
    ring = g.mul(g.mrange(ringd, RING_W / 2 + 0.002, RING_W / 2 - 0.002, 0.0, 1.0), top)
    cross = g.mul(g.mx(g.mul(g.mrange(g.abs(x), CROSS_L / 2 + 0.002, CROSS_L / 2 - 0.002, 0, 1), g.mrange(g.abs(y), CROSS_W / 2 + 0.002, CROSS_W / 2 - 0.002, 0, 1)),
                       g.mul(g.mrange(g.abs(y), CROSS_L / 2 + 0.002, CROSS_L / 2 - 0.002, 0, 1), g.mrange(g.abs(x), CROSS_W / 2 + 0.002, CROSS_W / 2 - 0.002, 0, 1))), top)
    # paint wear: the drone's feet land on a ring of about 0.3 m; people walk in from the -y side
    foot = g.mrange(g.abs(g.sub(r, 0.30)), 0.10, 0.03, 0.0, 1.0, "SMOOTHSTEP")
    walk = g.mrange(y, 0.2, -1.6, 0.0, 1.0)
    wn = g.noise3(P, 9.0, 6.0, 0.65)
    wn2 = g.noise3(g.vadd(P, (3.0, 7.0, 0.0)), 38.0, 3.0, 0.6)
    wear = g.add(g.add(g.mul(foot, 0.70), g.mul(walk, 0.30)), g.mul(g.sub(wn, 0.5), 1.4))
    wear = g.add(wear, g.mul(g.sub(wn2, 0.5), 0.7))
    keep = g.mrange(wear, 0.22, 0.14, 0.0, 1.0)              # 1 where the paint is still there
    peaks = g.mrange(agg_c[1], 0.78, 0.86, 0.0, 1.0)         # aggregate peaks show through thin paint
    paint_ring = g.mul(g.mul(ring, keep), g.sub(1.0, g.mul(peaks, 0.6)))
    paint_cross = g.mul(g.mul(cross, keep), g.sub(1.0, g.mul(peaks, 0.6)))
    # scuffs where the feet land: short dark tangential strokes
    ang = g.math("ARCTAN2", y, x)
    sc_n = g.noise3(g.comb(g.mul(ang, 9.0), g.mul(r, 70.0), 0.0), 1.0, 3.0, 0.5)
    sc_n2 = g.noise3(g.comb(g.mul(ang, 23.0), g.mul(r, 160.0), 3.0), 1.0, 3.0, 0.5)
    scuff = g.mul(g.mul(foot, g.mx(g.mrange(sc_n, 0.54, 0.66, 0.0, 1.0), g.mrange(sc_n2, 0.60, 0.68, 0.0, 0.8))), top)
    scour = g.mul(g.mrange(r, 0.9, 0.35, 0.0, 1.0, "SMOOTHSTEP"), top)    # downwash keeps the middle clean
    # dirt: soil and grass at the edges, in and by the joint; less where the downwash scours
    dn = g.noise3(g.vadd(P, (1.0, 9.0, 0.0)), 6.0, 5.0, 0.6)
    edgedirt = g.mul(g.mrange(edge_d, 0.30, 0.0, 0.0, 1.0), g.mrange(dn, 0.30, 0.65, 0.35, 1.0))
    jdirt = g.mul(g.mrange(joint_d, 0.03, 0.004, 0.0, 1.0), top)
    groove = g.mrange(joint_d, 0.0045, 0.0030, 0.0, 1.0)
    sidedirt = g.mul(side, g.mrange(z, 0.045, 0.0, 0.0, 1.0))
    dirt = g.mul(g.mx(g.mx(edgedirt, jdirt), sidedirt), g.sub(1.0, g.mul(scour, 0.7)))
    # rust bleed round each anchor, and runs toward the low (+x) edge
    rust = 0.0
    for (ax, ay) in ANCH:
        dx = g.sub(x, ax); dy = g.sub(y, ay); ra = g.sqrt(g.add(g.mul(dx, dx), g.mul(dy, dy)))
        rn = g.noise3(g.vadd(P, (ax * 7, ay * 7, 0.0)), 30.0, 4.0, 0.6)
        halo = g.mrange(g.add(ra, g.mul(g.sub(rn, 0.5), 0.05)), 0.065, 0.022, 0.0, 1.0, "SMOOTHSTEP")
        run = g.mul(g.mul(g.mrange(dx, 0.0, 0.18, 1.0, 0.0), g.mrange(dx, -0.01, 0.01, 0.0, 1.0)), g.mrange(g.abs(dy), g.add(0.012, g.mul(g.mx(dx, 0.0), 0.06)), 0.0, 0.0, 1.0))
        rust = g.mx(rust, g.mx(halo, g.mul(run, g.mrange(rn, 0.4, 0.6, 0.2, 0.7))))
    rust = g.mul(rust, top)
    # an old oil stain and efflorescence along one stretch of the joint
    od = g.sqrt(g.add(g.pw(g.sub(x, 0.92), 2), g.pw(g.mul(g.sub(y, -0.74), 1.3), 2)))
    oil = g.mul(g.mrange(g.add(od, g.mul(g.sub(g.noise3(P, 7.0, 4.0, 0.6), 0.5), 0.16)), 0.19, 0.08, 0.0, 1.0, "SMOOTHSTEP"), top)
    oil = g.mul(oil, g.add(0.55, g.mul(g.noise3(P, 60.0, 3.0, 0.5), 0.45)))
    eff = g.mul(g.mul(g.mrange(joint_d, 0.09, 0.01, 0.0, 1.0), g.mrange(g.noise3(g.vadd(P, (4.0, 4.0, 0.0)), 2.2, 3.0, 0.6), 0.55, 0.70, 0.0, 1.0)), top)
    # a hairline crack from the north east anchor to the north edge
    cn = g.noise3(g.comb(g.mul(x, 4.0), g.mul(y, 0.6), 0.0), 1.0, 4.0, 0.55)
    corr = g.mul(g.mul(g.mrange(x, 1.05, 1.18, 0.0, 1.0), g.mrange(x, 1.45, 1.36, 0.0, 1.0)), g.mrange(y, 1.30, 1.38, 0.0, 1.0))
    crack = g.mul(g.mul(g.mrange(g.abs(g.sub(x, g.add(1.30, g.mul(g.sub(cn, 0.5), 0.35)))), 0.0016, 0.0004, 0.0, 1.0), corr), top)

    if kind == "height":
        if is_metal:
            return g.mul(g.sub(g.noise3(P, 900.0, 2.0, 0.5), 0.5), 0.00015)
        h = g.add(g.mul(agg, 0.0005), g.mul(fine, 0.0006))
        h = g.mul(h, g.sub(1.0, g.mul(band, 0.7)))
        h = g.add(h, g.add(g.mul(b1, 0.0016), g.mul(swirl, g.mul(g.sub(1.0, band), 0.00012))))
        h = g.add(h, g.mul(g.mrange(joint_d, 0.009, 0.004, 0.0, -0.0025, "SMOOTHSTEP"), top))   # the groover's rounded lips
        h = g.add(h, g.add(g.mul(pore, -0.0018), g.mul(crack, -0.0012)))
        h = g.add(h, g.mul(g.add(paint_ring, paint_cross), 0.00035))
        return h
    if kind == "rough":
        if is_metal: return g.add(0.38, g.mul(rust, 0.4))
        rr = g.add(0.88, g.mul(fine, 0.06))
        rr = g.mix(band, rr, 0.76); rr = g.add(rr, g.mul(swirl, -0.025))
        rr = g.mix(g.add(paint_ring, paint_cross), rr, 0.58)
        rr = g.mix(g.mul(oil, 0.8), rr, 0.5); rr = g.mix(g.mul(foot, 0.35), rr, 0.74)
        return g.mx(g.mn(rr, 0.95), 0.3)
    if kind == "metal":
        return 1.0 if is_metal else 0.0
    # albedo (linear)
    if is_metal:
        gl = g.add(0.42, g.mul(g.sub(g.noise3(P, 300.0, 3.0, 0.6), 0.5), 0.12))
        nr = g.mrange(g.noise3(P, 120.0, 4.0, 0.6), 0.58, 0.70, 0.0, 0.7)
        return g.mixc(nr, g.comb(gl, g.mul(gl, 1.01), g.mul(gl, 1.03)), g.comb(0.20, 0.09, 0.04))
    spk = g.sub(g.sep(g.vor3(P, 420.0, out="Color"))[1], 0.5)            # sand and fines, salt and pepper
    L = g.add(0.325, g.add(g.add(g.mul(agg, 0.07), g.mul(b1, 0.17)), g.add(g.mul(b2, 0.10), g.mul(fine, 0.05))))
    L = g.add(L, g.add(g.mul(swirl, g.mul(g.sub(1.0, band), 0.014)), g.mul(band, 0.022)))
    L = g.add(L, g.mul(spk, 0.05))
    L = g.add(L, g.mul(scour, 0.025))
    L = g.mul(L, g.sub(1.0, g.mul(pore, 0.45)))
    conc = g.comb(L, g.mul(L, 0.955), g.mul(L, 0.86))
    c = g.mixc(g.mul(dirt, 0.55), conc, g.comb(0.115, 0.10, 0.075))
    c = g.mixc(g.mul(eff, 0.35), c, g.comb(0.62, 0.61, 0.58))
    c = g.mixc(g.mul(rust, 0.85), c, g.comb(0.30, 0.135, 0.055))
    c = g.mixc(g.mul(oil, 0.75), c, g.comb(0.10, 0.092, 0.08))
    fade = g.add(0.86, g.mul(g.sub(wn2, 0.5), 0.25))                      # paint chalked by sun, dirt in its pores
    c = g.mixc(paint_ring, c, g.comb(g.mul(fade, 0.74), g.mul(fade, 0.71), g.mul(fade, 0.63)))
    c = g.mixc(paint_cross, c, g.comb(g.mul(fade, 0.74), g.mul(fade, 0.31), g.mul(fade, 0.05)))
    c = g.mixc(g.mul(scuff, 0.75), c, g.comb(0.07, 0.066, 0.062))
    c = g.mixc(crack, c, g.comb(0.08, 0.075, 0.07))
    c = g.mixc(groove, c, g.comb(0.06, 0.055, 0.05))
    return c


def bake_emit_rgb(objs, res, samples, kind, margin):
    """EMIT bake of surface(kind) on UV1 for every material; returns HxWx3 (bpy row order)."""
    sc = bpy.context.scene; sc.cycles.samples = samples
    base_materials(objs)
    for o in objs:
        for s in o.material_slots:
            m = s.material; nt = m.node_tree
            out = nt.nodes.get("Material Output")
            g = G(nt); sock = surface(m, kind)
            if isinstance(sock, float): sock = g.s(sock)
            em = nt.nodes.new("ShaderNodeEmission"); em.name = "_kem"
            if sock.type == "VALUE": sock = g.comb(sock, sock, sock)
            nt.links.new(sock, em.inputs[0]); nt.links.new(em.outputs[0], out.inputs["Surface"])
    img = C._bake_image("_bk", res); C._targets(objs, img); C._select(objs)
    sc.render.bake.margin = margin; sc.render.bake.margin_type = "EXTEND"; sc.render.bake.target = "IMAGE_TEXTURES"
    bpy.ops.object.bake(type="EMIT", margin=margin)
    a = np.array(img.pixels[:], np.float32).reshape(res, res, 4)[..., :3].copy()
    C._clear_targets(objs); return a


def set_bump_material(objs):
    """Principled with the procedural relief through a Bump node, for the tangent space normal bake."""
    for o in objs:
        for s in o.material_slots:
            m = s.material; nt = m.node_tree; nt.nodes.clear()
            out = nt.nodes.new("ShaderNodeOutputMaterial"); b = nt.nodes.new("ShaderNodeBsdfPrincipled"); b.name = "Principled BSDF"
            nt.links.new(b.outputs[0], out.inputs["Surface"])
            g = G(nt); h = surface(m, "height")
            bp = nt.nodes.new("ShaderNodeBump"); bp.inputs["Strength"].default_value = 1.0; bp.inputs["Distance"].default_value = 1.0
            g._set(bp.inputs["Height"], h); nt.links.new(bp.outputs[0], b.inputs["Normal"])


def bake_normal(objs, res, samples, margin):
    sc = bpy.context.scene; sc.cycles.samples = samples
    sc.render.bake.normal_space = "TANGENT"; sc.render.bake.normal_r = "POS_X"; sc.render.bake.normal_g = "POS_Y"; sc.render.bake.normal_b = "POS_Z"
    img = C._bake_image("_bk", res); C._targets(objs, img); C._select(objs)
    sc.render.bake.margin = margin; sc.render.bake.margin_type = "EXTEND"
    bpy.ops.object.bake(type="NORMAL", margin=margin)
    a = np.array(img.pixels[:], np.float32).reshape(res, res, 4)[..., :3].copy()
    C._clear_targets(objs); return a


def bake_vec(objs, res, samples, sock_fn, margin):
    """EMIT bake of a vector socket built by sock_fn(G, material)"""
    sc = bpy.context.scene; sc.cycles.samples = samples
    base_materials(objs)
    for o in objs:
        for s in o.material_slots:
            m = s.material; nt = m.node_tree; out = nt.nodes.get("Material Output"); g = G(nt)
            em = nt.nodes.new("ShaderNodeEmission"); nt.links.new(sock_fn(g, m), em.inputs[0]); nt.links.new(em.outputs[0], out.inputs["Surface"])
    img = C._bake_image("_bk", res); C._targets(objs, img); C._select(objs)
    sc.render.bake.margin = margin; sc.render.bake.margin_type = "EXTEND"; sc.render.bake.target = "IMAGE_TEXTURES"
    bpy.ops.object.bake(type="EMIT", margin=margin)
    a = np.array(img.pixels[:], np.float32).reshape(res, res, 4)[..., :3].copy()
    C._clear_targets(objs); return a


def height_normals(objs, res, samples, margin, eps=0.0004):
    """Tangent space normals from the procedural relief without relying on bump in bakes: the height is baked at the
    point and 0.4 mm along x, y and z (object space), which gives its gradient; the surface gradient tilts the
    shading normal; the result goes into the tangent frame of UV0 (Cycles' own tangent, OpenGL +Y)."""
    def hsock(off):
        return lambda g, m: g.comb(g.add(surface(m, "height", off), 0.5), 0.0, 0.0)
    h0 = bake_vec(objs, res, samples, hsock((0.0, 0.0, 0.0)), margin)[..., 0]
    gx = (bake_vec(objs, res, samples, hsock((eps, 0.0, 0.0)), margin)[..., 0] - h0) / eps
    gy = (bake_vec(objs, res, samples, hsock((0.0, eps, 0.0)), margin)[..., 0] - h0) / eps
    gz = (bake_vec(objs, res, samples, hsock((0.0, 0.0, eps)), margin)[..., 0] - h0) / eps
    def nsock(g, m):
        n = g.node("ShaderNodeNewGeometry"); return g.vadd(g.vscale(n.outputs["Normal"], 0.5), (0.5, 0.5, 0.5))
    def tsock(g, m):
        t = g.node("ShaderNodeTangent"); t.direction_type = "UV_MAP"; t.uv_map = "UV0"
        return g.vadd(g.vscale(t.outputs["Tangent"], 0.5), (0.5, 0.5, 0.5))
    N = bake_vec(objs, res, 4, nsock, margin) * 2 - 1; T = bake_vec(objs, res, 4, tsock, margin) * 2 - 1
    nl = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)
    N = nl(N); T = nl(T - (T * N).sum(-1, keepdims=True) * N); B = np.cross(N, T)
    grad = np.stack([gx, gy, gz], -1); gs = grad - (grad * N).sum(-1, keepdims=True) * N
    n2 = nl(N - gs)
    tn = np.stack([(n2 * T).sum(-1), (n2 * B).sum(-1), (n2 * N).sum(-1)], -1)
    return np.clip((tn + 1) / 2, 0, 1)


def base_materials(objs):
    for o in objs:
        for s in o.material_slots:
            m = s.material; m.use_nodes = True; nt = m.node_tree; nt.nodes.clear()
            out = nt.nodes.new("ShaderNodeOutputMaterial"); out.name = "Material Output"
            b = nt.nodes.new("ShaderNodeBsdfPrincipled"); b.name = "Principled BSDF"; nt.links.new(b.outputs[0], out.inputs["Surface"])
            b.inputs["Base Color"].default_value = (1, 1, 1, 1); b.inputs["Roughness"].default_value = 1.0
            b.inputs["Metallic"].default_value = 1.0 if m.name.startswith("metal_") else 0.0


def preview_materials(objs, paths):
    """The delivered maps used as three.js will: map (sRGB), normalMap, ORM (R ao on indirect only is not possible in
    Cycles, so the proof shows R as a mild multiply), roughness G, metalness B."""
    imgs = {k: bpy.data.images.load(p, check_existing=False) for k, p in paths.items()}
    imgs["color"].colorspace_settings.name = "sRGB"
    for k in ("normal", "orm"): imgs[k].colorspace_settings.name = "Non-Color"
    for o in objs:
        for s in o.material_slots:
            m = s.material; nt = m.node_tree; nt.nodes.clear()
            out = nt.nodes.new("ShaderNodeOutputMaterial"); b = nt.nodes.new("ShaderNodeBsdfPrincipled"); nt.links.new(b.outputs[0], out.inputs["Surface"])
            uv = nt.nodes.new("ShaderNodeUVMap"); uv.uv_map = "UV0"
            t = {}
            for k, im in imgs.items():
                n = nt.nodes.new("ShaderNodeTexImage"); n.image = im; n.interpolation = "Cubic"; nt.links.new(uv.outputs[0], n.inputs[0]); t[k] = n
            sp = nt.nodes.new("ShaderNodeSeparateColor"); nt.links.new(t["orm"].outputs[0], sp.inputs[0])
            ao = nt.nodes.new("ShaderNodeMix"); ao.data_type = "RGBA"; ao.blend_type = "MULTIPLY"
            mr = nt.nodes.new("ShaderNodeMapRange"); mr.inputs["To Min"].default_value = 0.6
            nt.links.new(sp.outputs[0], mr.inputs[0]); nt.links.new(mr.outputs[0], ao.inputs[0])
            nt.links.new(t["color"].outputs[0], ao.inputs[6]); ao.inputs[7].default_value = (0, 0, 0, 1)
            mixao = nt.nodes.new("ShaderNodeMix"); mixao.data_type = "RGBA"; mixao.blend_type = "MULTIPLY"; mixao.inputs[0].default_value = 1.0
            nt.links.new(t["color"].outputs[0], mixao.inputs[6]); nt.links.new(mr.outputs[0], mixao.inputs[7])
            nt.links.new(mixao.outputs[2], b.inputs["Base Color"])
            nt.links.new(sp.outputs[1], b.inputs["Roughness"]); nt.links.new(sp.outputs[2], b.inputs["Metallic"])
            nm = nt.nodes.new("ShaderNodeNormalMap"); nm.uv_map = "UV0"; nt.links.new(t["normal"].outputs[0], nm.inputs["Color"]); nt.links.new(nm.outputs[0], b.inputs["Normal"])


def main():
    sc = C.reset(); C.device(A, 48)
    o = build()
    C.uv1([o], 2048, 8)          # pack for the final 2048 atlas in both stages: the same UVs in proof and final
    # repack: try the packer's shapes and keep the fullest atlas (deterministic for the same geometry)
    best = None
    for shape in ("CONCAVE", "CONVEX", "AABB"):
        bpy.ops.object.select_all(action="DESELECT"); o.select_set(True); bpy.context.view_layer.objects.active = o
        o.data.uv_layers.active = o.data.uv_layers["UV1"]
        bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.select_all(action="SELECT")
        bpy.ops.uv.pack_islands(margin=8 / 2048, rotate=True, rotate_method="ANY", shape_method=shape, margin_method="FRACTION")
        bpy.ops.object.mode_set(mode="OBJECT")
        cv = C.uv1_stats([o], RES)["coverage"]; print("PACK", shape, cv)
        if best is None or cv > best[0] + 1e-4: best = (cv, shape, [tuple(d.uv) for d in o.data.uv_layers["UV1"].data])
    for d, uvv in zip(o.data.uv_layers["UV1"].data, best[2]): d.uv = uvv
    print("PACK best", best[1], best[0])
    me = o.data
    # UV0 = UV1: the slab's own maps are unique, so the detail atlas and the lightmap layout are one
    u0 = me.uv_layers[0]; u0.name = "UV0"; u1 = me.uv_layers["UV1"]
    for i in range(len(me.loops)): u0.data[i].uv = u1.data[i].uv
    me.uv_layers.active = u0; u0.active_render = True
    st = C.uv1_stats([o], 2048)          # texels per metre at the final atlas size
    mpx = U.margin_px([o], 2048)        # at the final atlas size
    fp = C.fingerprint([o]); tris = U.tri_count([o])
    uvh = __import__("hashlib").sha256(np.round(np.array([d.uv[:] for d in o.data.uv_layers["UV1"].data]), 5).tobytes()).hexdigest()[:16]
    if A.fp_only:
        print("FP", A.stage, json.dumps(fp), "uv1", uvh); json.dump({"stage": A.stage, "fp": fp, "uv1_hash": uvh}, open(os.path.join(A.out, f"fp_{A.stage}.json"), "w")); return
    print("GEO", tris, json.dumps(fp), json.dumps(st), "margin_px", mpx)
    # ground round the slab (bake occluder and proof only, never exported)
    gnd = U.ground_plane(40.0, 0.0, 0.16, "ground_occluder")
    gnd.data.materials[0].name = "proof_ground"
    objs = [o]
    base_materials(objs)
    t1 = time.time()
    alb = bake_emit_rgb(objs, RES, TEX_S, "albedo", MARGIN)
    rough = bake_emit_rgb(objs, RES, TEX_S, "rough", MARGIN)[..., 0]
    metal = bake_emit_rgb(objs, RES, 4, "metal", MARGIN)[..., 0]
    nrm = height_normals(objs, RES, TEX_S, MARGIN)
    base_materials(objs)
    sky = C.bake_skyvis(objs, RES, SKY_S, MARGIN)
    t_bake = time.time() - t1
    top = lambda a: a[::-1]
    srgb = U.lin2srgb(np.clip(alb, 0, 1))
    orm = np.stack([np.clip(sky, 0, 1), np.clip(rough, 0, 1), np.clip(metal, 0, 1)], -1)
    paths = {"color": os.path.join(A.out, "slab_color.png"), "normal": os.path.join(A.out, "slab_normal.png"), "orm": os.path.join(A.out, "slab_orm.png")}
    U.write_img(paths["color"], top(srgb), depth="16", colorspace="sRGB")
    U.write_img(paths["normal"], top(nrm), depth="16")
    U.write_img(paths["orm"], top(orm), depth="16")
    for k, a in (("color", alb), ("normal", nrm), ("orm", orm)):
        U.write_exr(os.path.join(A.out, "exr", f"slab_{k}.exr"), top(a))
    for k, a in (("color", srgb), ("normal", nrm), ("orm", orm)):
        U.write_img(os.path.join(A.out, f"slab_{k}-lite.png"), U.box_down(top(a), 2), depth="16", colorspace="sRGB" if k == "color" else "Non-Color")
    # in island masks for the bake health numbers
    cov = top(sky) > -1
    isl = np.zeros((RES, RES), bool)
    lay = U.uv_layout_img([o], RES)
    isl = (np.abs(lay - 0.08).sum(-1) > 0.01)
    sky_t = top(sky)
    bake_stats = {"sky_mean_in_island": round(float(sky_t[isl].mean()), 4), "sky_zero_frac": round(float((sky_t[isl] <= 1e-3).mean()), 6),
                  "nan": int(np.isnan(alb).sum() + np.isnan(nrm).sum() + np.isnan(sky).sum()),
                  "albedo_srgb_min_max_in_island": [int(np.percentile(top(srgb)[isl] * 255, 0.1)), int(np.percentile(top(srgb)[isl] * 255, 99.9))],
                  "albedo_mean_srgb": [round(float(x), 3) for x in top(srgb)[isl].mean(0)],
                  "rough_mean": round(float(top(rough)[isl].mean()), 3), "normal_mean": [round(float(x), 3) for x in top(nrm)[isl].mean(0)]}
    print("BAKES", json.dumps(bake_stats), "seconds", round(t_bake, 1))
    # export (factors only; the web assigns the three maps)
    for s in o.material_slots:
        m = s.material; nt = m.node_tree; nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial"); b = nt.nodes.new("ShaderNodeBsdfPrincipled"); nt.links.new(b.outputs[0], out.inputs["Surface"])
        b.inputs["Base Color"].default_value = (1, 1, 1, 1); b.inputs["Roughness"].default_value = 1.0
        b.inputs["Metallic"].default_value = 1.0 if m.name.startswith("metal_") else 0.0
    gl = os.path.join(A.out, "slab.glb"); fp_exp = C.export_glb([o], gl)
    import shutil; shutil.copyfile(gl, os.path.join(A.out, "slab-lite.glb"))
    # proofs: 4 views under the Nishita sky, sun 35 degrees, with the delivered maps
    preview_materials(objs, paths)
    U.nishita(0.03, 35.0, 215.0); sc.cycles.samples = 48
    W, H = 960, 600
    views = [("front34", (3.0, -4.2, 1.7), (0, 0, 0.0), 40),
             ("back34", (-3.4, 3.9, 1.5), (0, 0, 0.0), 40),
             ("top", (0.001, 0.0, 6.0), (0, 0, 0), 32),
             ("close_hot", (-1.30, -0.41, 0.40), (0.0, 0.0, 0.20), 52),          # performance hot day: 1.36 m off, fov 24 deg
             ("close_pre", (0.60, -0.84, 0.56), (0.0, 0.0, 0.20), 33),           # operations preflight: 1.1 m off, fov 40 deg
             ("anchor", (1.62, -1.10, 0.28), (1.35, -1.35, 0.08), 70)]
    pics = []
    for name, loc, tgt, lens in views:
        cam = U.camera("cam_" + name, loc, tgt, lens, clip=(0.01, 200))
        pics.append(U.render(os.path.join(PROOF, f"slab_{name}.png"), cam, W, H)[..., :3])
    maps = [U.fit(top(srgb), 600, 600), U.fit(top(nrm), 600, 600), U.fit(np.repeat(top(sky)[..., None], 3, 2), 600, 600),
            U.fit(top(orm), 600, 600), U.fit(lay, 600, 600)]
    U.write_img(os.path.join(PROOF, "slab_sheet.png"), U.sheet(pics, 3, 640, 400), depth="8", colorspace="sRGB")
    U.write_img(os.path.join(PROOF, "slab_maps.png"), U.sheet(maps, 5, 400, 400), depth="8", colorspace="sRGB")
    rep = {"item": "slab", "stage": A.stage, "res": RES, "lite_res": LITE, "samples": {"sky": SKY_S, "maps": TEX_S},
           "triangles": {"full": tris, "lite": tris, "budget": 6000, "pass": tris <= 6000},
           "size_m": {"x": round(fp["max"][0] - fp["min"][0], 4), "y": round(fp["max"][1] - fp["min"][1], 4), "top_z": THICK,
                      "web": "3.2 x 3.2, 0.08 tall, base at group origin (scene-kit/ground.ts concreteSlab)",
                      "pass": abs(fp["max"][0] - fp["min"][0] - SIZE) <= 0.05 and abs(fp["max"][1] - fp["min"][1] - SIZE) <= 0.05},
           "bolts_top_z": round(fp["max"][2], 4),
           "glb_bytes_raw": os.path.getsize(gl), "lite_glb": "same geometry (6,000 triangle budget holds for both); lite maps are the full maps halved",
           "uv1": st, "uv1_margin_px_at_res": mpx, "uv0": "UV0 = UV1",
           "bakes": bake_stats, "fingerprint": fp_exp,
           "maps": {"slab_color": "sRGB albedo", "slab_normal": "tangent, OpenGL +Y", "slab_orm": "R sky visibility (aoMap, indirect only), G roughness, B metallic"},
           "materials": ["concrete_slab", "metal_slab_anchor"], "proof_sheet": os.path.join(PROOF, "slab_sheet.png"),
           "proof_maps": os.path.join(PROOF, "slab_maps.png"),
           "job": {"command": "blender -b --factory-startup -P r8/slab.py -- --out out/slab --stage final --gpu",
                   "est_rtx5090_s": 90, "cloud_seconds": round(time.time() - T0, 1)},
           "script_sha": U.script_sha(os.path.abspath(__file__))}
    C.report(A, "slab", rep)


main()
