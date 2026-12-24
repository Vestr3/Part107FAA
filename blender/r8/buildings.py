"""Revision 8, row 2: the airport buildings (field/buildings.glb and buildings-lite.glb) with their bakes.

Four box hangars with real 12 inch trapezoidal ribs on walls, roofs and bifold doors (hangar 2 open: lit interior with
portal frames, liner, high bays, racking, tool chests, bench, drums, tug, office), two T hangar rows with sliding
doors and door lamps, the FBO (storefront with mullions and a lobby behind it, canopy, blank sign panels, rooftop
units), the fuel farm (two tanks on saddles, containment wall, piping, pump skid, dispenser, kiosk, bollards), the
lattice beacon tower (angle legs, X bracing, caged ladder, deck with rail, beacon pedestal, obstruction light mast),
flood poles, the perimeter chain link fence with its two gates, cars in the car park, tie down rings, a ground power
cart and the electrical vault. Footprints and heights are today's (airport_layout.EXPECT, checked in the report).

Outputs in --out: buildings.glb, buildings-lite.glb, buildings_ao / buildings_grime / buildings_night (EXR in exr/,
16 bit PNG), buildings-lite_ao / buildings-lite_night, buildings_lamps.json, buildings.report.json; proofs in
--proofs (default: sibling proofs/buildings of the out folder).
Usage: python buildings.py -- --out OUT --stage proof|final [--gpu] [--threads N] [--proofs DIR] [--skip-proofs]
"""
import bpy, bmesh, sys, os, math, json, time, hashlib
import numpy as np
from mathutils import Vector, Matrix
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import common as C
import bgeo as G
import proofkit as PK
import airport_layout as L
from bgeo import mat, MB, box, prism, obox, member, cyl, tube, disc, torus, ribbed, rect_pts, Z

def extra(ap):
    ap.add_argument("--proofs", default=""); ap.add_argument("--skip-proofs", action="store_true")
A = None; PROOFS = None          # set in main(); ground.py imports this file only to build the geometry
T0 = time.time()
rng = np.random.default_rng(2208)

FINAL = {"ao": 2048, "grime": 1024, "night": 1024, "lite_ao": 1024, "lite_night": 512}
SAMPLES = {"ao": 512, "night": 1024}            # plan section 5 (proof stage: 48)
GAP_PX = 8                                      # island gap at the final size
BUDGET = {"full": 110000, "lite": 32000}

# ======================= materials =======================
def materials():
    M = {}
    M["clad_a"] = mat("metal_clad_hangar_grey", (212, 213, 207), 0.42, ribnormal=True)
    M["clad_b"] = mat("metal_clad_hangar_sand", (204, 197, 178), 0.45, ribnormal=True)
    M["roof"] = mat("metal_roof_galvalume", (162, 164, 162), 0.38, metal=0.75, ribnormal=True)
    M["door"] = mat("metal_door_bifold", (222, 223, 219), 0.52, ribnormal=True)
    M["door_geo"] = mat("metal_door_bifold_ribbed", (222, 223, 219), 0.52)     # the open door's leaves: real ribs in the geometry
    M["trim"] = mat("paint_trim_slate", (60, 70, 82), 0.45)
    M["frame"] = mat("paint_door_frame", (78, 84, 90), 0.5)
    M["transl"] = mat("plain_translucent_panel", (214, 218, 210), 0.55)
    M["transl_lit"] = mat("plain_translucent_lit", (214, 218, 210), 0.55, emit=(255, 236, 205))   # the open hangar's band and skylights glow at night
    M["liner"] = mat("metal_liner_white", (226, 226, 220), 0.6)
    M["steel_frame"] = mat("paint_steel_frame", (92, 108, 124), 0.5)
    M["floor"] = mat("concrete_floor_epoxy", (168, 171, 167), 0.32)
    M["floor_line"] = mat("paint_floor_line_yellow", (226, 178, 32), 0.45)
    M["chest"] = mat("paint_toolchest_red", (168, 32, 30), 0.3, coat=0.4)
    M["black"] = mat("paint_black", (36, 36, 38), 0.5)
    M["steel"] = mat("metal_steel", (152, 152, 154), 0.35, metal=0.9)
    M["drum_blue"] = mat("paint_drum_blue", (38, 70, 132), 0.45)
    M["drum_black"] = mat("paint_drum_black", (40, 40, 42), 0.45)
    M["rack_orange"] = mat("paint_rack_orange", (205, 92, 30), 0.45)
    M["rack_blue"] = mat("paint_rack_blue", (40, 72, 140), 0.45)
    M["cardboard"] = mat("plain_cardboard", (168, 132, 90), 0.85)
    M["wood"] = mat("wood_bench", (150, 112, 70), 0.6)
    M["peg"] = mat("wood_pegboard", (160, 128, 92), 0.8)
    M["tug"] = mat("paint_tug_yellow", (226, 172, 30), 0.4)
    M["rubber"] = mat("rubber_black", (32, 32, 33), 0.85)
    M["white"] = mat("paint_white", (226, 226, 222), 0.45)
    M["office"] = mat("block_office_wall", (206, 204, 196), 0.85)
    M["fbo"] = mat("block_fbo_eifs", (204, 194, 172), 0.85)
    M["fbo_base"] = mat("block_fbo_base", (118, 108, 96), 0.85)
    M["bronze"] = mat("paint_bronze_mullion", (64, 56, 48), 0.35, metal=0.3)
    M["glass_store"] = mat("glass_storefront", (48, 60, 64), 0.05, alpha=0.55)
    M["glass_dark"] = mat("glass_window", (34, 41, 46), 0.08, emit=(255, 214, 160))
    M["canopy"] = mat("paint_canopy_white", (230, 230, 226), 0.4)
    M["sign"] = mat("paint_sign_panel", (36, 52, 92), 0.35)
    M["membrane"] = mat("plain_roof_membrane", (178, 178, 172), 0.8)
    M["lobby_floor"] = mat("plain_lobby_floor", (150, 140, 124), 0.3)
    M["lobby_wall"] = mat("paint_lobby_wall", (222, 215, 200), 0.75)
    M["ceiling"] = mat("plain_ceiling_tile", (232, 232, 228), 0.9)
    M["sofa"] = mat("fabric_sofa", (70, 82, 98), 0.9)
    M["counter"] = mat("wood_counter", (118, 84, 56), 0.4)
    M["plant"] = mat("foliage_planter", (52, 84, 40), 0.7)
    M["screen"] = mat("plain_screen", (30, 32, 36), 0.15, emit=(160, 200, 255))
    M["thangar"] = mat("metal_clad_thangar", (192, 178, 152), 0.45, ribnormal=True)
    M["thangar_roof"] = mat("metal_roof_thangar", (156, 158, 156), 0.38, metal=0.75, ribnormal=True)
    M["thangar_door"] = mat("metal_door_thangar", (220, 220, 212), 0.42, ribnormal=True)
    M["trim_brown"] = mat("paint_trim_brown", (92, 70, 52), 0.45)
    M["pad"] = mat("concrete_pad", (176, 173, 166), 0.85)
    M["cwall"] = mat("concrete_wall", (166, 163, 156), 0.85)
    M["tank"] = mat("paint_tank_white", (220, 221, 216), 0.35, coat=0.2)
    M["label"] = mat("paint_label_blue", (36, 70, 150), 0.4)
    M["yellow"] = mat("paint_safety_yellow", (228, 178, 30), 0.4)
    M["disp"] = mat("paint_dispenser_blue", (40, 62, 112), 0.35)
    M["galv"] = mat("metal_galv", (150, 152, 148), 0.45, metal=0.85)
    M["housing"] = mat("paint_beacon_housing", (46, 49, 53), 0.4, metal=0.4)
    M["lens"] = mat("plain_lamp_lens", (222, 222, 216), 0.2, emit=(255, 230, 190))
    M["lens_red"] = mat("plain_lamp_red", (150, 34, 30), 0.2, emit=(255, 40, 20))
    M["vault"] = mat("block_vault", (190, 180, 160), 0.85)
    M["gpu"] = mat("paint_gpu_red", (160, 36, 30), 0.4, coat=0.3)
    for k, c in (("white", (226, 227, 229)), ("silver", (168, 171, 175)), ("black", (34, 35, 37)), ("blue", (36, 56, 104)),
                 ("red", (150, 30, 30)), ("grey", (96, 99, 103)), ("green", (52, 74, 62)), ("beige", (184, 170, 140))):
        M["car_" + k] = mat("paint_car_" + k, c, 0.25, metal=0.4 if k in ("silver", "grey", "blue") else 0.0, coat=1.0)
    M["car_glass"] = mat("glass_car", (32, 36, 40), 0.05)
    M["car_trim"] = mat("plain_car_trim", (40, 40, 42), 0.6)
    M["tail"] = mat("plain_taillight", (150, 30, 30), 0.2)
    M["fence"] = fence_material()
    return M

def fence_material():
    """Chain link fabric with top rail and three barbed strands, RGBA, alpha clipped. Tile: 0.6 m wide, 2.9 m tall."""
    W, H = 128, 1024; u = (np.arange(W) + 0.5) / W * 0.6; v = (np.arange(H) + 0.5) / H * 2.9
    U, V = np.meshgrid(u, v)
    a = np.zeros((H, W), np.float32); shade = np.ones((H, W), np.float32) * 0.78
    pitch = 0.05; wire = 0.0042
    for sgn in (1, -1):   # diamonds: two families of diagonal wires
        q = (U + sgn * V) / (pitch * math.sqrt(2)); dist = np.abs(q - np.round(q)) * pitch * math.sqrt(2) / math.sqrt(2)
        a = np.maximum(a, np.clip(1.5 - dist / (wire * 0.5), 0, 1))
    fab = (V > 0.05) & (V < 2.40); a = a * fab
    for zc, r, s in ((2.42, 0.021, 0.95), (0.06, 0.004, 0.7)):      # top rail pipe, bottom tension wire
        d = np.abs(V - zc); m_ = d < r; a[m_] = 1.0; shade[m_] = s * (1 - 0.4 * (d[m_] / r) ** 2)
    for zc in (2.56, 2.70, 2.84):                                       # barbed strands with a barb every 0.1 m
        d = np.abs(V - zc); a[d < 0.003] = 1.0
        barb = (np.abs(((U + 0.05 * (zc > 2.6)) % 0.1) - 0.05) < 0.006) & (d < 0.012); a[barb] = 1.0
    arm = (np.abs(U - 0.3) < 0.006) & (V > 2.42) & (V < 2.88)    # extension arm where a post would be is not drawn here
    rgb = np.stack([shade * 0.62, shade * 0.63, shade * 0.62], -1)
    img = bpy.data.images.new("fence_fabric", W, H, alpha=True, float_buffer=False)
    px = np.concatenate([rgb, a[..., None]], -1).astype(np.float32)
    img.pixels.foreach_set(px.ravel()); img.pack()
    return mat("plain_fence_fabric", (158, 160, 158), 0.5, metal=0.6, tex=img, clip=True)

# ======================= shared builders =======================
class Group:
    """baked part (UV1 atlas), thin parts (no lightmap), glass, and instanced parts (EXT_mesh_gpu_instancing) for one structure."""
    def __init__(s, name, props=None):
        s.name = name; s.b = MB(name); s.t = MB(name + "_thin", thin=True); s.g = MB(name + "_glass")
        s.props = props or {}; s.bb = {}; s.inst = []
    def tag(s, key, pts):
        P = np.array([tuple(p) for p in pts], np.float64)
        lo, hi = P.min(0), P.max(0)
        if key in s.bb: lo = np.minimum(lo, s.bb[key][0]); hi = np.maximum(hi, s.bb[key][1])
        s.bb[key] = (lo, hi)
    def mark(s, mb): mb.bm.verts.ensure_lookup_table(); return (mb, len(mb.bm.verts))
    def tagv(s, key, m):
        mb, i0 = m; mb.bm.verts.ensure_lookup_table(); s.tag(key, [mb.bm.verts[i].co for i in range(i0, len(mb.bm.verts))])

LAMPS = []   # (name, kind, position, direction or None, blender watts, lumens, kelvin, spot size deg, shape)
def lamp(name, kind, pos, direc, watts, lumens, kelvin, size_deg=110.0, shape="SPOT", area=(0.4, 0.4)):
    LAMPS.append(dict(name=name, kind=kind, pos=[round(float(x), 3) for x in pos],
                      dir=[round(float(x), 4) for x in direc] if direc is not None else None,
                      watts=round(float(watts), 2), lumens=int(lumens), kelvin=kelvin, size_deg=size_deg, shape=shape,
                      area=list(area)))

def lm_spot(lumens, size_deg):
    """Blender spot power for a lamp of given lumens spread over a cone (Cycles spot power is per full sphere)."""
    om = 2 * math.pi * (1 - math.cos(math.radians(size_deg) / 2)); I = lumens / om
    return 4 * math.pi * I / 683.0

# ======================= hangars =======================
def gable_z(H, s, w=None):
    """roof plane height over the gable wall at distance s from its west end (old roof: eave 10.5 at +-23.46, ridge 13.7)."""
    hw = H["w"] / 2 * L.ROOF_SCALE; x = s - H["w"] / 2
    return H["h"] + H["rise"] * (1 - abs(x) / hw)

def hangar(i, H, M, lod):
    full = lod == "full"; is_open = i == L.OPEN_HANGAR
    g = Group(f"hangar{i}", {"eave": H["h"], "sill": 8.9})
    b, t, gl = g.b, g.t, g.g
    cx, cy, w, d, h = H["cx"], H["cy"], H["w"], H["d"], H["h"]
    clad = M["clad_a"] if i % 2 == 0 else M["clad_b"]; transl = M["transl_lit"] if is_open else M["transl"]
    dep = 0.0; flat = True           # cladding ribs come from the rib normal tile (geometry budget); open door leaves are real ribs
    xw, xe, ys, yn = cx - w / 2, cx + w / 2, cy - d / 2, cy + d / 2
    eave_side = 10.53                               # side walls close up to the soffit (roof plane 10.563 at the wall line)
    def rib(origin, U, N, s0, s1, vb, vt, m=clad, breaks=(), Vd=Z):
        U = Vector(U); O = Vector(origin) + U * s0 - Vector(N) * dep
        ribbed(b, O, U, Vd, N, s1 - s0, lambda s: vb(s + s0), lambda s: vt(s + s0), m, depth=dep, flat=flat,
               breaks=[x - s0 for x in breaks], phase=s0)
    # --- north (door) gable: jambs, header with the translucent band, gable above
    dw, dh = H["door_w"], H["door_h"]; sd0, sd1 = (w - dw) / 2, (w + dw) / 2
    On = (xw, yn, 0); Nn = (0, 1, 0); mk = g.mark(b)
    gz = lambda s: gable_z(H, s)
    rib(On, (1, 0, 0), Nn, 0, sd0, lambda s: 0.0, gz)
    rib(On, (1, 0, 0), Nn, sd1, w, lambda s: 0.0, gz)
    rib(On, (1, 0, 0), Nn, sd0, sd1, lambda s: dh, lambda s: 8.9)
    rib(On, (1, 0, 0), Nn, sd0, sd0 + 1.0, lambda s: 8.9, lambda s: 9.8)
    rib(On, (1, 0, 0), Nn, sd1 - 1.0, sd1, lambda s: 8.9, lambda s: 9.8)
    rib(On, (1, 0, 0), Nn, sd0, sd1, lambda s: 9.8, gz, breaks=[w / 2])
    # translucent band 34 m by 0.9 m in the header (a flat panel set in the rib line)
    b.face([(xw + sd0 + 1.0, yn - dep * 0.5, 8.9), (xw + sd1 - 1.0, yn - dep * 0.5, 8.9), (xw + sd1 - 1.0, yn - dep * 0.5, 9.8), (xw + sd0 + 1.0, yn - dep * 0.5, 9.8)],
           transl, hint=Nn)
    # --- south gable, east and west side walls (walk door on the east wall)
    rib((xe, ys, 0), (-1, 0, 0), (0, -1, 0), 0, w, lambda s: 0.0, lambda s: gable_z(H, w - s), breaks=[w / 2])
    g.tagv("gables", mk); mk = g.mark(b)
    rib((xw, ys, 0), (0, 1, 0), (-1, 0, 0), 0, d, lambda s: 0.0, lambda s: eave_side)
    wd0, wd1, wdh = 6.0, 6.95, 2.15
    Oe = (xe, yn, 0); Ue = (0, -1, 0); Ne = (1, 0, 0)
    rib(Oe, Ue, Ne, 0, wd0, lambda s: 0.0, lambda s: eave_side)
    rib(Oe, Ue, Ne, wd1, d, lambda s: 0.0, lambda s: eave_side)
    rib(Oe, Ue, Ne, wd0, wd1, lambda s: wdh, lambda s: eave_side)
    g.tagv("walls", mk)
    # walk door: steel leaf set 5 cm in, frame, handle, a wall pack above it
    yd0, yd1 = yn - wd0, yn - wd1
    b.face([(xe - 0.05, yd0, 0), (xe - 0.05, yd1, 0), (xe - 0.05, yd1, wdh), (xe - 0.05, yd0, wdh)], M["trim"], hint=Ne)
    if full:
        for (p, q) in (((xe + 0.01, yd0 + 0.05, 0), (xe + 0.01, yd0 + 0.05, wdh + 0.05)), ((xe + 0.01, yd1 - 0.05, 0), (xe + 0.01, yd1 - 0.05, wdh + 0.05)),
                       ((xe + 0.01, yd0 + 0.05, wdh + 0.05), (xe + 0.01, yd1 - 0.05, wdh + 0.05))):
            member(t, p, q, 0.1, 0.08, M["trim"])
        member(t, (xe + 0.02, yd1 + 0.12, 1.0), (xe + 0.02, yd1 + 0.12, 1.15), 0.03, 0.03, M["steel"])
        box(t, xe + 0.07, (yd0 + yd1) / 2, wdh + 0.35, 0.14, 0.3, 0.22, M["black"])
    lamp(f"hangar{i}_walk", "door", (xe + 0.16, (yd0 + yd1) / 2, wdh + 0.33), (0.35, 0, -1), lm_spot(5000, 110), 5000, 4000, 110)
    # --- roof: two ribbed slopes, ribs down the slope; soffit under the overhang; trims
    hw, hd = w / 2 * L.ROOF_SCALE, d / 2 * L.ROOF_SCALE
    for sgn in (1, -1):
        mk = g.mark(b)
        e = Vector((cx + sgn * hw, cy - hd, h)); r_ = Vector((cx, cy - hd, h + H["rise"]))
        up = (r_ - e).normalized(); Ld = (r_ - e).length
        Nr = Vector((0, 1, 0)).cross(up) if sgn > 0 else up.cross(Vector((0, 1, 0)))
        Nr.normalize()
        if Nr.z < 0: Nr = -Nr
        ribbed(b, e, (0, 1, 0), up, Nr, 2 * hd, lambda s: 0.0, lambda s: Ld, M["roof"], depth=0.0, flat=True)
        g.tagv("roof", mk)
        # soffit strip under the eave overhang (0.46 m)
        zx = lambda x: h + H["rise"] * (1 - abs(x - cx) / hw)
        xa, xb = cx + sgn * w / 2, cx + sgn * hw
        b.face([(xa, cy - hd, eave_side), (xb, cy - hd, h - 0.03), (xb, cy + hd, h - 0.03), (xa, cy + hd, eave_side)], M["trim"], hint=(0, 0, -1))
        if full:
            # gutter (K style box) along the eave, inside the roof edge; downspouts at both ends
            gx = cx + sgn * (hw - 0.09)
            member(t, (gx, cy - hd + 0.05, h - 0.12), (gx, cy + hd - 0.05, h - 0.12), 0.16, 0.13, M["trim"])
            for yy in (cy - hd + 0.35, cy + hd - 0.35):
                tube(t, [(gx, yy, h - 0.2), (cx + sgn * (w / 2 + 0.09), yy, h - 0.6), (cx + sgn * (w / 2 + 0.09), yy, 0.35), (cx + sgn * (w / 2 + 0.3), yy, 0.08)], 0.045, 6, M["trim"])
            # skylights: two translucent strips per slope
            for yy in (cy - 9.0, cy + 6.0):
                p0 = e + Vector((0, yy - (cy - hd), 0)) + up * (Ld * 0.35) + Nr * 0.004
                gl.face([p0, p0 + Vector((0, 1.0, 0)), p0 + Vector((0, 1.0, 0)) + up * 3.0, p0 + up * 3.0], transl, hint=Nr)   # lets daylight in (glass group: no shadow in bakes)
    if full:
        # ridge cap, rake trims, corner trims, base trim
        for sgn in (1, -1):
            p = Vector((cx, cy - hd, h + H["rise"] + dep)); q = Vector((cx, cy + hd, h + H["rise"] + dep))
            off = Vector((sgn * 0.22, 0, -0.22 * H["rise"] / hw))
            t.face([p, q, q + off, p + off], M["roof"], hint=(sgn * 0.05, 0, 1))
        for yy in (cy - hd - 0.01, cy + hd + 0.01):
            for sgn in (1, -1):
                p = Vector((cx + sgn * hw, yy, h - 0.05)); q = Vector((cx, yy, h + H["rise"] - 0.05))
                member(t, p, q, 0.06, 0.25, M["trim"], up=(0, 0, 1))
        for (x, y_, nx, ny) in ((xw, ys, -1, -1), (xe, ys, 1, -1), (xw, yn, -1, 1), (xe, yn, 1, 1)):
            zt = eave_side
            member(t, (x + nx * 0.005, y_ + ny * 0.06, 0), (x + nx * 0.005, y_ + ny * 0.06, zt), 0.01, 0.13, M["trim"], up=(0, 1, 0))
            member(t, (x + nx * 0.06, y_ + ny * 0.005, 0), (x + nx * 0.06, y_ + ny * 0.005, zt), 0.13, 0.01, M["trim"], up=(0, 1, 0))
        for (p, q, n) in (((xw, ys, 0.1), (xe, ys, 0.1), (0, -1, 0)), ((xe, ys, 0.1), (xe, yn, 0.1), (1, 0, 0)), ((xw, yn, 0.1), (xw, ys, 0.1), (-1, 0, 0)),
                          ((xw, yn, 0.1), (xw + sd0, yn, 0.1), (0, 1, 0)), ((xw + sd1, yn, 0.1), (xe, yn, 0.1), (0, 1, 0))):
            P = Vector(p) + Vector(n) * 0.01; Q = Vector(q) + Vector(n) * 0.01
            t.face([P - Vector((0, 0, 0.1)), Q - Vector((0, 0, 0.1)), Q + Vector((0, 0, 0.06)), P + Vector((0, 0, 0.06))], M["trim"], hint=n)
        # gooseneck lamps over the main door
        for sx in (-8.0, 8.0):
            px = cx + sx
            tube(t, [(px, yn + 0.02, 9.95), (px, yn + 0.55, 10.1), (px, yn + 0.85, 9.85)], 0.025, 6, M["trim"])
            cyl(t, (px, yn + 0.85, 9.86), (px, yn + 0.85, 9.66), 0.06, 10, M["trim"], r2=0.28)
            disc(t, (px, yn + 0.85, 9.655), 0.26, 12, M["lens"], n=(0, 0, -1))
    for sx in (-8.0, 8.0):
        lamp(f"hangar{i}_door{int(sx)}", "door", (cx + sx, yn + 0.85, 9.6), (0, 0.15, -1), lm_spot(3000, 120), 3000, 3000, 120)
    # --- bifold door
    bifold(g, H, M, lod, is_open, sd0, sd1, xw, yn)
    if is_open: hangar_interior(g, H, M, lod)
    return g

def leaf(g, M, lod, origin, Ux, Tv, N, Wd, Ht, front=True, inner=True, geo=False):
    """One bifold leaf: outer skin (ribs along Tv: real geometry if geo, else the rib normal tile), inner face 0.12 m
    behind, edges; plus perimeter flashing."""
    full = lod == "full"; O = Vector(origin); Ux = Vector(Ux); Tv = Vector(Tv); N = Vector(N)
    geo = geo and full
    ribbed(g.b, O, Ux, Tv, N, Wd, lambda s: 0.0, lambda s: Ht, M["door_geo"] if geo else M["door"], depth=0.028 if geo else 0.0, flat=not geo)
    th = 0.12; I = O - N * th
    if inner: g.b.face([I, I + Ux * Wd, I + Ux * Wd + Tv * Ht, I + Tv * Ht], M["frame"], hint=-N)
    for (p, q) in ((O, O + Ux * Wd), (O + Tv * Ht, O + Ux * Wd + Tv * Ht)):
        g.t.face([p, q, q - N * th, p - N * th], M["frame"], hint=(Tv if (p - O).length > 0.1 and (p - O).dot(Tv) > 0 else -Tv))
    for (p, q) in ((O, O + Tv * Ht), (O + Ux * Wd, O + Ux * Wd + Tv * Ht)):
        g.t.face([p, q, q - N * th, p - N * th], M["frame"], hint=(-Ux if (p - O).dot(Ux) < 0.1 else Ux))
    if full:
        e = 0.06
        for (p, q, ax) in ((O, O + Ux * Wd, Tv), (O + Tv * Ht, O + Ux * Wd + Tv * Ht, -Tv), (O, O + Tv * Ht, Ux), (O + Ux * Wd, O + Ux * Wd + Tv * Ht, -Ux)):
            a = p + N * 0.035; c = q + N * 0.035
            g.t.face([a, c, c + ax * e, a + ax * e], M["trim"], hint=N)

def bifold(g, H, M, lod, is_open, sd0, sd1, xw, yn):
    full = lod == "full"; dh = H["door_h"]; Wd = sd1 - sd0; x0 = xw + sd0
    yf = yn + 0.15; h1 = dh / 2; X = Vector((1, 0, 0))
    if not is_open:
        # closed: bottom leaf 0..4.2, top leaf 4.2..8.4 hung 15 cm in front of the wall
        leaf(g, M, lod, (x0, yf, 0.0), X, Z, (0, 1, 0), Wd, h1 - 0.015, inner=False)      # the inside face is never seen
        leaf(g, M, lod, (x0, yf, h1 + 0.015), X, Z, (0, 1, 0), Wd, h1 - 0.015, inner=False)
        g.tag("door", [(x0, yf - 0.15, 0), (x0 + Wd, yf, dh)])
        if full:
            member(g.t, (x0, yf - 0.02, h1), (x0 + Wd, yf - 0.02, h1), 0.03, 0.08, M["steel"])       # knuckle hinge line
            for k in range(6):                                                                        # lift straps and rollers
                sx = x0 + Wd * (0.08 + 0.168 * k)
                g.t.face([(sx - 0.05, yf + 0.006, 0.12), (sx + 0.05, yf + 0.006, 0.12), (sx + 0.05, yf + 0.006, dh + 0.25), (sx - 0.05, yf + 0.006, dh + 0.25)], M["black"], hint=(0, 1, 0))
                cyl(g.t, (sx - 0.08, yf + 0.04, h1), (sx + 0.08, yf + 0.04, h1), 0.06, 8, M["steel"])
                cyl(g.t, (sx - 0.1, yf + 0.03, 0.12), (sx + 0.1, yf + 0.03, 0.12), 0.04, 6, M["steel"])
            member(g.t, (x0 - 0.3, yn + 0.18, dh + 0.3), (x0 + Wd + 0.3, yn + 0.18, dh + 0.3), 0.32, 0.3, M["trim"])  # header drum housing
            member(g.t, (x0, yf - 0.03, 0.02), (x0 + Wd, yf - 0.03, 0.02), 0.08, 0.05, M["rubber"])
            # walk door outline in the bottom leaf
            wx = x0 + Wd * 0.18
            for (p, q) in (((wx, yf + 0.03, 0.05), (wx, yf + 0.03, 2.15)), ((wx + 0.95, yf + 0.03, 0.05), (wx + 0.95, yf + 0.03, 2.15)), ((wx, yf + 0.03, 2.15), (wx + 0.95, yf + 0.03, 2.15))):
                member(g.t, p, q, 0.05, 0.04, M["trim"])
            member(g.t, (wx + 0.82, yf + 0.06, 1.0), (wx + 0.82, yf + 0.06, 1.2), 0.03, 0.03, M["steel"])
        return
    # open: top leaf swung out level from the header hinge, bottom leaf folded back under it (the eyebrow)
    hinge = Vector((x0, yf, dh))
    a1 = math.radians(90.0); T1 = Vector((0, math.sin(a1), -math.cos(a1)))          # hinge -> knuckle
    K = hinge + T1 * h1
    al = math.radians(13.0); T2 = Vector((0, -math.cos(al), -math.sin(al)))         # knuckle -> bottom edge
    # top leaf outer skin faces up, bottom leaf outer skin faces down/in
    leaf(g, M, lod, hinge, X, T1, Vector((0, 0, 1)), Wd, h1, geo=True)
    n2 = X.cross(T2).normalized()
    if n2.z > 0: n2 = -n2
    K2 = K + Vector((0, 0, -0.28))
    leaf(g, M, lod, K2, X, T2, n2, Wd, h1 - 0.05, geo=True)
    g.tag("door_open", [hinge, K2 + Vector((Wd, 0, 0)), K2 + T2 * (h1 - 0.05) + Vector((Wd, 0, 0))])
    if full:
        member(g.t, (x0 - 0.3, yn + 0.18, dh + 0.3), (x0 + Wd + 0.3, yn + 0.18, dh + 0.3), 0.32, 0.3, M["trim"])
        for k in range(6):
            sx = x0 + Wd * (0.08 + 0.168 * k); bot = K2 + T2 * (h1 - 0.05)
            g.t.face([(sx - 0.05, yn + 0.33, dh + 0.25), (sx + 0.05, yn + 0.33, dh + 0.25), (sx + 0.05, bot.y, bot.z), (sx - 0.05, bot.y, bot.z)], M["black"], hint=(0, 1, -0.2))
            cyl(g.t, (sx - 0.08, K.y + 0.05, K.z - 0.05), (sx + 0.08, K.y + 0.05, K.z - 0.05), 0.07, 8, M["steel"])
        # door frame jambs and a header beam visible in the open door
        for xx in (x0 - 0.15, x0 + Wd + 0.15):
            member(g.t, (xx, yn + 0.05, 0), (xx, yn + 0.05, dh), 0.3, 0.1, M["trim"])

def ibeam(mb, p, q, dpt, fl, m, up=None, tw=0.012, tf=0.02):
    """I section from p to q, depth along 'up'. One UV strip round the profile."""
    p = Vector(p); q = Vector(q); t_ = (q - p).normalized(); up = Vector(up) if up is not None else Z
    a = t_.cross(up).normalized(); b = a.cross(t_).normalized()
    h2, f2 = dpt / 2, fl / 2
    prof = [(-f2, -h2), (f2, -h2), (f2, -h2 + tf), (tw / 2, -h2 + tf), (tw / 2, h2 - tf), (f2, h2 - tf), (f2, h2), (-f2, h2),
            (-f2, h2 - tf), (-tw / 2, h2 - tf), (-tw / 2, -h2 + tf), (-f2, -h2 + tf)]
    L_ = (q - p).length; u = 0.0; n = len(prof)
    for k in range(n):
        (x0, y0), (x1, y1) = prof[k], prof[(k + 1) % n]
        P0 = p + a * x0 + b * y0; P1 = p + a * x1 + b * y1; seg = math.hypot(x1 - x0, y1 - y0)
        out = Vector((y1 - y0, -(x1 - x0)))
        o3 = a * out.x + b * out.y
        mb.face([P0, P1, P1 + t_ * L_, P0 + t_ * L_], m, hint=o3 if o3.length > 0 else None, uvs=[(u, 0), (u + seg, 0), (u + seg, L_), (u, L_)])
        u += seg

def hangar_interior(g, H, M, lod):
    full = lod == "full"; b, t = g.b, g.t
    cx, cy, w, d, h = H["cx"], H["cy"], H["w"], H["d"], H["h"]
    xw, xe, ys, yn = cx - w / 2, cx + w / 2, cy - d / 2, cy + d / 2
    ins = 0.25
    # floor with a yellow guide line down the middle, one connected island
    xa, xb = xw + 0.05, xe - 0.05; lx0, lx1 = cx - 0.075, cx + 0.075; ya, yb = ys + 0.05, yn - 0.02
    for (p, q, m) in ((xa, lx0, M["floor"]), (lx0, lx1, M["floor_line"]), (lx1, xb, M["floor"])):
        b.face([(p, ya, 0.02), (q, ya, 0.02), (q, yb, 0.02), (p, yb, 0.02)], m, hint=Z, basis=(Vector((1, 0, 0)), Vector((0, 1, 0))))
    # liner inside the walls and under the roof
    zr = lambda x: h + H["rise"] * (1 - abs(x - cx) / (w / 2 * L.ROOF_SCALE)) - 0.55
    for (p0, p1, n) in (((xw + ins, yn - 0.3, 0), (xw + ins, ys + ins, 0), (1, 0, 0)), ((xe - ins, ys + ins, 0), (xe - ins, yn - 0.3, 0), (-1, 0, 0))):
        P0, P1 = Vector(p0), Vector(p1); zt = zr(P0.x)
        b.face([P0, P1, P1 + Vector((0, 0, zt)), P0 + Vector((0, 0, zt))], M["liner"], hint=n)
    nS = 24; xs_ = np.linspace(xw + ins, xe - ins, nS + 1)
    pts = [Vector((x, ys + ins, 0)) for x in xs_] + [Vector((x, ys + ins, zr(x))) for x in reversed(xs_)]
    b.face(pts, M["liner"], hint=(0, 1, 0))
    # header inside face above the opening
    b.face([(xw + ins, yn - 0.3, H["door_h"]), (xe - ins, yn - 0.3, H["door_h"]), (xe - ins, yn - 0.3, zr(xe - ins)), (cx, yn - 0.3, zr(cx)), (xw + ins, yn - 0.3, zr(xw + ins))], M["liner"], hint=(0, -1, 0))
    for sgn in (1, -1):
        e0 = Vector((cx + sgn * (w / 2 - ins), ys + ins, zr(cx + sgn * (w / 2 - ins)))); r0 = Vector((cx, ys + ins, zr(cx)))
        e1 = e0 + Vector((0, d - ins - 0.3, 0)); r1 = r0 + Vector((0, d - ins - 0.3, 0))
        b.face([e0, r0, r1, e1], M["liner"], hint=(0, 0, -1), basis=(Vector((0, 1, 0)), (r0 - e0).normalized()))
    # portal frames: columns and rafters (I sections), front frame heavier
    fy = [ys + 0.6, cy - 11.7, cy - 5.85, cy, cy + 5.85, cy + 11.7, yn - 0.6]
    for k, y in enumerate(fy):
        dp = 0.55 if k == len(fy) - 1 else 0.42
        for sgn in (1, -1):
            xc = cx + sgn * (w / 2 - ins - dp / 2)
            ibeam(b if full else t, (xc, y, 0.0), (xc, y, zr(xc) - 0.05), dp, 0.22, M["steel_frame"], up=(sgn, 0, 0))
            p = Vector((xc, y, zr(xc) - dp / 2)); q = Vector((cx, y, zr(cx) - dp / 2))
            up = Vector((0, 1, 0)).cross(q - p).normalized()
            if up.z < 0: up = -up
            ibeam(b if full else t, p, q, dp, 0.2, M["steel_frame"], up=up)
    if full:
        # purlins and girts (thin)
        for sgn in (1, -1):
            for k in range(1, 9):
                x = cx + sgn * (w / 2 - ins) * (1 - k / 9.0)
                member(t, (x, ys + ins, zr(x) - 0.12), (x, yn - 0.3, zr(x) - 0.12), 0.06, 0.2, M["steel_frame"])
            for z in (2.2, 4.6, 7.0, 9.2):
                member(t, (cx + sgn * (w / 2 - ins - 0.08), ys + ins, z), (cx + sgn * (w / 2 - ins - 0.08), yn - 0.3, z), 0.16, 0.06, M["steel_frame"])
        for (p, q) in (((xw + 1, ys + 0.7, 0.3), (cx - 1, ys + 0.7, zr(cx - 1) - 0.6)), ((xe - 1, ys + 0.7, 0.3), (cx + 1, ys + 0.7, zr(cx + 1) - 0.6))):
            tube(t, [p, q], 0.012, 4, M["steel"])
    # high bay lights, 2 rows of 4, hung on rods
    for sx in (-9.0, 9.0):
        for yy in (-13.5, -4.5, 4.5, 13.5):
            px, py, pz = cx + sx, cy + yy, 8.1
            if full:
                tube(t, [(px, py, zr(px) - 0.4), (px, py, pz + 0.28)], 0.008, 4, M["steel"])
                cyl(t, (px, py, pz + 0.28), (px, py, pz + 0.1), 0.12, 12, M["housing"])
                cyl(t, (px, py, pz + 0.1), (px, py, pz), 0.24, 16, M["housing"], cap_m=M["lens"])
            else:
                cyl(t, (px, py, pz + 0.2), (px, py, pz), 0.24, 8, M["housing"], cap_m=M["lens"])
            lamp(f"hangar{L.OPEN_HANGAR}_hb_{int(sx)}_{int(yy)}", "interior", (px, py, pz - 0.02), (0, 0, -1), 21000 / 683.0, 21000, 4000, 180, "DISK", (0.44, 0.44))
    # office block in the south west corner with a door and a window
    ox0, oy0 = xw + ins + 0.7, ys + ins + 0.7; ow, od, oh = 6.0, 4.2, 3.0
    prism(b, [(ox0, oy0), (ox0 + ow, oy0), (ox0 + ow, oy0 + od), (ox0, oy0 + od)], 0.0, oh, M["office"], top=True)
    b.face([(ox0 + 1.0, oy0 + od + 0.01, 0.0), (ox0 + 1.95, oy0 + od + 0.01, 0.0), (ox0 + 1.95, oy0 + od + 0.01, 2.1), (ox0 + 1.0, oy0 + od + 0.01, 2.1)], M["trim"], hint=(0, 1, 0))
    g.g.face([(ox0 + 3.0, oy0 + od + 0.01, 1.0), (ox0 + 5.2, oy0 + od + 0.01, 1.0), (ox0 + 5.2, oy0 + od + 0.01, 2.2), (ox0 + 3.0, oy0 + od + 0.01, 2.2)], M["glass_dark"], hint=(0, 1, 0))
    if not full:
        box(b, xw + 2.0, cy + 4.0, 0, 1.4, 0.6, 1.6, M["chest"]); box(b, xe - 1.5, cy, 0, 1.0, 9.0, 2.4, M["cardboard"]); return
    # rolling tool chests and a top hutch on the west wall
    for k, yy in enumerate((cy + 2.0, cy + 4.2)):
        box(b, xw + ins + 0.45, yy, 0.12, 0.6, 1.5, 0.95, M["chest"]); box(b, xw + ins + 0.42, yy, 1.07, 0.55, 1.5, 0.55, M["chest"])
        for z in (0.35, 0.55, 0.75, 0.95, 1.2, 1.4):
            member(t, (xw + ins + 0.76, yy - 0.6, z), (xw + ins + 0.76, yy + 0.6, z), 0.02, 0.02, M["steel"])
        for dy in (-0.62, 0.62):
            cyl(t, (xw + ins + 0.45 - 0.2, yy + dy, 0.06), (xw + ins + 0.45 + 0.2, yy + dy, 0.06), 0.06, 8, M["rubber"])
    # workbench with pegboard on the back wall
    bx0 = cx - 6.0
    box(b, bx0, ys + ins + 0.45, 0.86, 3.2, 0.8, 0.06, M["wood"]); box(b, bx0, ys + ins + 0.45, 0.2, 3.0, 0.7, 0.03, M["wood"])
    for ex in (-1.5, 1.5):
        for ey in (-0.32, 0.32): member(t, (bx0 + ex, ys + ins + 0.45 + ey, 0), (bx0 + ex, ys + ins + 0.45 + ey, 0.86), 0.05, 0.05, M["steel"])
    b.face([(bx0 - 1.6, ys + ins + 0.02, 1.0), (bx0 + 1.6, ys + ins + 0.02, 1.0), (bx0 + 1.6, ys + ins + 0.02, 2.2), (bx0 - 1.6, ys + ins + 0.02, 2.2)], M["peg"], hint=(0, 1, 0))
    box(t, bx0 + 1.2, ys + ins + 0.55, 0.92, 0.25, 0.2, 0.18, M["steel"])
    for k in range(7):                                                                       # tools on the pegboard
        member(t, (bx0 - 1.3 + k * 0.4, ys + ins + 0.05, 1.3 + 0.2 * (k % 3)), (bx0 - 1.3 + k * 0.4, ys + ins + 0.05, 1.6 + 0.2 * (k % 3)), 0.03, 0.03, M["black"])
    # pallet racking on the east wall: 3 bays, uprights, beams, decking, boxes, drums below
    rx = xe - ins - 0.6; ry0 = cy - 8.0
    for k in range(4):
        yy = ry0 + k * 2.7
        for dx in (-0.5, 0.5): member(t, (rx + dx, yy, 0), (rx + dx, yy, 4.2), 0.08, 0.08, M["rack_blue"])
        member(t, (rx - 0.5, yy, 2.0), (rx + 0.5, yy, 2.4), 0.03, 0.03, M["rack_blue"])
    for lvl in (1.6, 3.2):
        for dx in (-0.5, 0.5): member(t, (rx + dx, ry0, lvl), (rx + dx, ry0 + 8.1, lvl), 0.05, 0.12, M["rack_orange"])
        box(b, rx, ry0 + 4.05, lvl + 0.06, 1.0, 8.1, 0.03, M["wood"])
    for k in range(9):
        bxs = 0.5 + 0.25 * ((k * 7) % 3); h_ = 0.4 + 0.15 * ((k * 5) % 4)
        box(b, rx, ry0 + 0.5 + k * 0.88, 1.69 if k % 2 else 3.29, bxs, 0.7, h_, M["cardboard"], rot=0.04 * ((k % 3) - 1))
    for k in range(4):
        cyl(b, (rx, ry0 + 0.8 + k * 0.75, 0.15), (rx, ry0 + 0.8 + k * 0.75, 1.03), 0.29, 16, M["drum_blue"] if k % 2 else M["drum_black"])
    box(b, rx, ry0 + 1.9, 0.0, 1.3, 3.2, 0.15, M["yellow"])                                    # spill pallet
    # oil drums in the north east corner and a compressor
    for k, (dx, dy) in enumerate(((0, 0), (0.62, 0.1), (0.3, 0.6))):
        cyl(b, (xe - 2.2 + dx, yn - 4.0 + dy, 0.02), (xe - 2.2 + dx, yn - 4.0 + dy, 0.9), 0.29, 16, M["drum_blue"])
    cyl(b, (xe - 2.0, ys + 3.0, 0.3), (xe - 2.0, ys + 3.0, 1.7), 0.3, 16, M["rack_orange"])
    box(b, xe - 2.0, ys + 3.0, 1.7, 0.55, 0.45, 0.35, M["black"])
    # tow tug, ladder, chocks, fire extinguisher
    tx, ty = cx + 6.0, cy + 9.0
    box(b, tx, ty, 0.22, 0.9, 1.7, 0.48, M["tug"]); box(b, tx, ty - 0.5, 0.7, 0.8, 0.5, 0.3, M["black"])
    for dx in (-0.47, 0.47):
        for dy in (-0.6, 0.6): cyl(t, (tx + dx - 0.07, ty + dy, 0.18), (tx + dx + 0.07, ty + dy, 0.18), 0.18, 10, M["rubber"])
    tube(t, [(tx, ty + 0.85, 0.3), (tx, ty + 2.6, 0.3), (tx + 0.25, ty + 2.9, 0.3), (tx - 0.25, ty + 2.9, 0.3), (tx, ty + 2.6, 0.3)], 0.03, 6, M["tug"])
    lx, ly = cx - 3.0, ys + 6.0
    for sgn in (-1, 1):
        member(t, (lx - 0.25, ly + sgn * 0.5, 0), (lx - 0.22, ly + sgn * 0.08, 2.4), 0.08, 0.03, M["tug"])
        member(t, (lx + 0.25, ly + sgn * 0.5, 0), (lx + 0.22, ly + sgn * 0.08, 2.4), 0.08, 0.03, M["tug"])
    for k in range(6): member(t, (lx - 0.24, ly - 0.45 + 0.07 * k, 0.4 * (k + 1)), (lx + 0.24, ly - 0.45 + 0.07 * k, 0.4 * (k + 1)), 0.08, 0.02, M["steel"])
    for k in range(3): box(b, cx - 1.0 + k * 0.5, yn - 6.0, 0.02, 0.35, 0.2, 0.16, M["yellow"])
    cyl(t, (xe - ins - 0.1, yn - 2.0, 1.0), (xe - ins - 0.1, yn - 2.0, 1.55), 0.08, 10, M["chest"])
    for k in range(3):                                                                      # drip pans
        box(b, cx - 4 + k * 4, cy - 2.0, 0.02, 1.0, 0.6, 0.06, M["black"])

# ======================= T hangars =======================
def thangar(r, T, M, lod):
    full = lod == "full"
    g = Group(f"thangar{r}", {"eave": T["h"], "sill": 3.5}); b, t = g.b, g.t
    cx, cy, w, d, h, rise = T["cx"], T["cy"], T["w"], T["d"], T["h"], T["rise"]
    xw, xe, ys, yn = cx - w / 2, cx + w / 2, cy - d / 2, cy + d / 2
    hw, hd = w / 2 * L.ROOF_SCALE, d / 2 * L.ROOF_SCALE
    zr_y = lambda y: h + rise * (1 - abs(y - cy) / hd)
    dw, dh, unit = 12.2, 3.5, 14.0
    doors = {"n": [xw + 7 + unit * k for k in range(10)], "s": [xw + 14 + unit * k for k in range(9)]}
    eave_w = zr_y(yn)
    def wall(side, y, N):
        cs = sorted(doors[side]); xs = [xw]
        for c in cs: xs += [c - dw / 2, c + dw / 2]
        xs.append(xe)
        U = Vector((1, 0, 0)); bas = (U, Z)
        for k in range(0, len(xs), 2):
            a, c = xs[k], xs[k + 1]
            if c - a > 1e-3: b.face([(a, y, 0), (c, y, 0), (c, y, eave_w), (a, y, eave_w)], M["thangar"], hint=N, basis=bas)
        for c in cs:
            b.face([(c - dw / 2, y, dh), (c + dw / 2, y, dh), (c + dw / 2, y, eave_w), (c - dw / 2, y, eave_w)], M["thangar"], hint=N, basis=bas)
    mk = g.mark(b); wall("n", yn, (0, 1, 0)); wall("s", ys, (0, -1, 0)); g.tagv("walls", mk)
    for side, y, N in (("n", yn, (0, 1, 0)), ("s", ys, (0, -1, 0))):
        for c in sorted(doors[side]): tdoor(g, M, lod, c, y, N, dw, dh)
    for (x, sg) in ((xe, 1), (xw, -1)):
        ys_ = np.linspace(ys, yn, 9)
        pts = [Vector((x, y_, 0)) for y_ in (ys, yn)] + [Vector((x, yy, zr_y(yy))) for yy in reversed(ys_)]
        pts = [Vector((x, ys, 0)), Vector((x, yn, 0)), Vector((x, yn, zr_y(yn))), Vector((x, cy, zr_y(cy))), Vector((x, ys, zr_y(ys)))]
        b.face(pts, M["thangar"], hint=(sg, 0, 0))
    for sgn in (1, -1):
        e0 = Vector((cx - hw, cy + sgn * hd, h)); r0 = Vector((cx - hw, cy, h + rise))
        up = (r0 - e0).normalized(); Ld = (r0 - e0).length
        Nr = Vector((1, 0, 0)).cross(up) * (-sgn); Nr.normalize()
        if Nr.z < 0: Nr = -Nr
        mk = g.mark(b); b.face([e0, e0 + Vector((2 * hw, 0, 0)), r0 + Vector((2 * hw, 0, 0)), r0], M["thangar_roof"], hint=Nr, basis=(Vector((1, 0, 0)), up), origin=e0); g.tagv("roof", mk)
        b.face([(xw, cy + sgn * d / 2, eave_w - 0.02), (xe, cy + sgn * d / 2, eave_w - 0.02), (xe, cy + sgn * hd, h - 0.02), (xw, cy + sgn * hd, h - 0.02)], M["trim_brown"], hint=(0, 0, -1))
        if full:
            gy = cy + sgn * (hd - 0.08)
            member(t, (xw - 1.3, gy, h - 0.1), (xe + 1.3, gy, h - 0.1), 0.14, 0.12, M["trim_brown"])
            for xx in np.linspace(xw + 0.4, xe - 0.4, 6):
                tube(t, [(xx, gy, h - 0.15), (xx, cy + sgn * (d / 2 + 0.08), h - 0.45), (xx, cy + sgn * (d / 2 + 0.08), 0.3), (xx, cy + sgn * (d / 2 + 0.25), 0.06)], 0.04, 6, M["trim_brown"])
    if full:
        for sgn in (1, -1):
            p = Vector((xw - 1.3, cy, h + rise + 0.01)); q = Vector((xe + 1.3, cy, h + rise + 0.01)); off = Vector((0, sgn * 0.22, -0.22 * rise / hd))
            t.face([p, q, q + off, p + off], M["thangar_roof"], hint=(0, sgn * 0.05, 1))
        for x in (xw - 0.01, xe + 0.01):
            for sgn in (1, -1):
                member(t, (x, cy + sgn * hd, h - 0.04), (x, cy, h + rise - 0.04), 0.05, 0.2, M["trim_brown"], up=(0, 0, 1))
        for (x, y_) in ((xw, ys), (xe, ys), (xw, yn), (xe, yn)):
            member(t, (x, y_, 0), (x, y_, eave_w), 0.14, 0.14, M["trim_brown"])
    return g

def tdoor(g, M, lod, c, y, N, dw, dh):
    """Bi parting sliding door: 4 leaves on two tracks, top track hood, door lamp."""
    full = lod == "full"; N = Vector(N); U = Vector((1, 0, 0)); lw = dw / 4 + 0.08
    if not full:
        P = Vector((c - dw / 2, y, 0.0))      # lite: the door sits in the wall plane and joins the wall's UV island
        g.b.face([P, P + U * dw, P + U * dw + Z * dh, P + Z * dh], M["thangar_door"], hint=N, basis=(U, Z))
        lamp(f"tdoor_{int(c)}_{int(y)}", "door", Vector((c, y, 3.70)) + N * 0.62, tuple(N * 0.25 + Vector((0, 0, -1))), lm_spot(2400, 120), 2400, 3000, 120)
        return
    for k in range(4):
        x0 = c - dw / 2 - 0.04 + k * (dw / 4) - (0.04 if k in (1, 2) else 0)
        off = 0.06 if k in (0, 3) else 0.14
        P = Vector((x0, y, 0.03)) + N * off
        g.b.face([P, P + U * lw, P + U * lw + Z * (dh + 0.06), P + Z * (dh + 0.06)], M["thangar_door"], hint=N, basis=(U, Z))
        if full:
            for (p, q) in ((P, P + Z * (dh + 0.06)), (P + U * lw, P + U * lw + Z * (dh + 0.06))):
                g.t.face([p, q, q - N * 0.05, p - N * 0.05], M["thangar_door"], hint=(U if (p - P).length > 0.1 else -U))
            hx = x0 + (lw - 0.15 if k in (0, 2) else 0.15)
            if k in (1, 2):
                member(g.t, Vector((c + (-0.18 if k == 1 else 0.18), y, 1.0)) + N * (off + 0.03), Vector((c + (-0.18 if k == 1 else 0.18), y, 1.3)) + N * (off + 0.03), 0.03, 0.03, M["steel"])
    if full:
        hood = Vector((c - dw / 2 - 0.2, y, dh + 0.12)) + N * 0.12
        member(g.t, hood, hood + U * (dw + 0.4), 0.26, 0.2, M["trim_brown"])
        tube(g.t, [Vector((c, y, 4.0)) + N * 0.02, Vector((c, y, 4.08)) + N * 0.4, Vector((c, y, 3.9)) + N * 0.62], 0.02, 6, M["trim_brown"])
        cyl(g.t, Vector((c, y, 3.9)) + N * 0.62, Vector((c, y, 3.74)) + N * 0.62, 0.05, 10, M["trim_brown"], r2=0.2)
        disc(g.t, Vector((c, y, 3.735)) + N * 0.62, 0.18, 10, M["lens"], n=(0, 0, -1))
    lp = Vector((c, y, 3.70)) + N * 0.62
    lamp(f"tdoor_{int(c)}_{int(y)}", "door", lp, tuple(N * 0.25 + Vector((0, 0, -1))), lm_spot(2400, 120), 2400, 3000, 120)

# ======================= FBO =======================
def fbo(M, lod):
    full = lod == "full"; F = L.FBO
    g = Group("fbo", {"eave": 7.2, "sill": 1.0}); b, t, gl = g.b, g.t, g.g
    x0, x1, y0, y1, h = -77.0, -43.0, -293.0, -277.0, F["h"]
    gx0, gx1, gz0, gz1 = -75.0, -45.0, 1.0, 6.0; ex0, ex1 = -61.5, -58.5
    N = (0, 1, 0); bas = (Vector((1, 0, 0)), Z); mk = g.mark(b)
    # north facade: piers, bulkhead, spandrel, glazing behind mullions
    for (a, c, z0, z1, m) in ((x0, gx0, 0, 0.6, M["fbo_base"]), (x0, gx0, 0.6, 3.25, M["fbo"]), (x0, gx0, 3.25, 3.4, M["fbo_base"]), (x0, gx0, 3.4, h, M["fbo"]),
                              (gx1, x1, 0, 0.6, M["fbo_base"]), (gx1, x1, 0.6, 3.25, M["fbo"]), (gx1, x1, 3.25, 3.4, M["fbo_base"]), (gx1, x1, 3.4, h, M["fbo"]),
                              (gx0, gx1, gz1, h, M["fbo"]),
                              (gx0, ex0, 0, gz0, M["fbo_base"]), (ex1, gx1, 0, gz0, M["fbo_base"])):
        b.face([(a, y1, z0), (c, y1, z0), (c, y1, z1), (a, y1, z1)], m, hint=N, basis=bas)
    yg = y1 - 0.12
    gl.face([(gx0, yg, gz0), (gx1, yg, gz0), (gx1, yg, gz1), (gx0, yg, gz1)], M["glass_store"], hint=N, basis=bas)
    gl.face([(ex0, yg, 0.0), (ex1, yg, 0.0), (ex1, yg, gz0), (ex0, yg, gz0)], M["glass_store"], hint=N, basis=bas)
    for (a, c, z0, z1, n) in ((gx0, gx1, gz0, gz0, (0, 0, 1)), (gx0, gx1, gz1, gz1, (0, 0, -1))):   # reveal sill and head
        t.face([(a, y1, z0), (c, y1, z0), (c, yg, z0), (a, yg, z0)], M["fbo"], hint=n)
    for (xx, n) in ((gx0, (1, 0, 0)), (gx1, (-1, 0, 0))):
        t.face([(xx, y1, gz0), (xx, y1, gz1), (xx, yg, gz1), (xx, yg, gz0)], M["fbo"], hint=n)
    if full:
        for k in range(21):
            xx = gx0 + 1.5 * k; z0 = 0.0 if ex0 - 0.01 <= xx <= ex1 + 0.01 else gz0
            member(t, (xx, yg + 0.07, z0), (xx, yg + 0.07, gz1), 0.06, 0.15, M["bronze"])
        for zz in (gz0, 3.0, gz1):
            member(t, (gx0, yg + 0.07, zz), (gx1, yg + 0.07, zz), 0.15, 0.08, M["bronze"], up=(0, 1, 0))
        for sx in (ex0 + 0.75, ex1 - 0.75):                                     # push bars on the entrance doors
            member(t, (sx - 0.5, yg + 0.12, 1.05), (sx + 0.5, yg + 0.12, 1.05), 0.04, 0.04, M["steel"])
        member(t, (ex0, yg + 0.06, 0.0), (ex0, yg + 0.06, 2.6), 0.08, 0.12, M["bronze"]); member(t, (ex1, yg + 0.06, 0.0), (ex1, yg + 0.06, 2.6), 0.08, 0.12, M["bronze"])
        member(t, (-60.0, yg + 0.06, 0.0), (-60.0, yg + 0.06, 2.6), 0.06, 0.12, M["bronze"]); member(t, (ex0, yg + 0.06, 2.6), (ex1, yg + 0.06, 2.6), 0.12, 0.1, M["bronze"], up=(0, 1, 0))
    # east, west, south walls with punched windows (glass set 15 cm in, reveals thin)
    def punched(p0, p1, n, wins):
        P0, P1 = Vector(p0), Vector(p1); U = (P1 - P0).normalized(); Lw = (P1 - P0).length
        cuts_u = sorted(set([0.0, Lw] + [u for (u0, u1, z0, z1) in wins for u in (u0, u1)]))
        bas_ = (U, Z)
        for ua, ub in zip(cuts_u[:-1], cuts_u[1:]):
            zs = sorted(set([0.0, 0.6, 3.25, 3.4, h] + [z for (u0, u1, z0, z1) in wins if u0 <= ua and ub <= u1 for z in (z0, z1)]))
            for za, zb in zip(zs[:-1], zs[1:]):
                hole = any(u0 <= ua and ub <= u1 and z0 <= za and zb <= z1 for (u0, u1, z0, z1) in wins)
                if hole: continue
                m = M["fbo_base"] if zb <= 0.6 + 1e-6 or (za >= 3.25 - 1e-6 and zb <= 3.4 + 1e-6) else M["fbo"]
                b.face([P0 + U * ua + Z * za, P0 + U * ub + Z * za, P0 + U * ub + Z * zb, P0 + U * ua + Z * zb], m, hint=n, basis=bas_)
        nv = Vector(n)
        for (u0, u1, z0, z1) in wins:
            q = [P0 + U * u0 + Z * z0, P0 + U * u1 + Z * z0, P0 + U * u1 + Z * z1, P0 + U * u0 + Z * z1]
            gm = M["trim"] if z0 < 0.01 else M["glass_dark"]
            (b if z0 < 0.01 else gl).face([p - nv * 0.15 for p in q], gm, hint=n, basis=bas_)
            for a_, c_ in zip(q, q[1:] + q[:1]):
                t.face([a_, c_, c_ - nv * 0.15, a_ - nv * 0.15], M["bronze"] if full else M["fbo"])
            if full and z0 > 0.01:
                member(t, (q[0] + q[1]) / 2 - U * ((u1 - u0) / 2 + 0.05) + nv * 0.03 + Z * -0.03, (q[0] + q[1]) / 2 + U * ((u1 - u0) / 2 + 0.05) + nv * 0.03 + Z * -0.03, 0.06, 0.05, M["fbo_base"])
    punched((x1, y1, 0), (x1, y0, 0), (1, 0, 0), [(2.0, 4.0, 1.2, 2.6), (9.0, 11.0, 1.2, 2.6), (2.0, 4.0, 4.4, 5.8), (9.0, 11.0, 4.4, 5.8)])
    punched((x0, y0, 0), (x0, y1, 0), (-1, 0, 0), [(5.0, 7.0, 1.2, 2.6), (12.0, 14.0, 1.2, 2.6), (5.0, 7.0, 4.4, 5.8), (12.0, 14.0, 4.4, 5.8)])
    punched((x1, y0, 0), (x0, y0, 0), (0, -1, 0), [(3.0, 4.0, 0.0, 2.1), (8.0, 10.5, 1.2, 2.6), (16.0, 18.5, 1.2, 2.6), (24.0, 26.5, 1.2, 2.6),
                                                  (8.0, 10.5, 4.4, 5.8), (16.0, 18.5, 4.4, 5.8), (24.0, 26.5, 4.4, 5.8)])
    g.tagv("walls", mk)
    lamp("fbo_service", "door", (x1 - 3.5, y0 - 0.25, 2.5), (0, -0.35, -1), lm_spot(5000, 110), 5000, 4000, 110)
    if full: box(t, x1 - 3.5, y0 - 0.07, 2.35, 0.3, 0.14, 0.22, M["black"])
    # roof band: fascia 7.2..7.6 overhanging 0.5, soffit ring, membrane top with a parapet line, rooftop units
    rx0, rx1, ry0, ry1 = -77.5, -42.5, -293.5, -276.5; zt = h + F["roof_t"]; mk = g.mark(b)
    prism(b, [(rx0, ry0), (rx1, ry0), (rx1, ry1), (rx0, ry1)], h, zt, M["bronze"], top=False)
    b.face([(rx0, ry0, zt), (rx1, ry0, zt), (rx1, ry1, zt), (rx0, ry1, zt)], M["membrane"], hint=Z)
    for (p, q, r_, s_) in (((rx0, ry0), (rx1, ry0), (x1, y0), (x0, y0)), ((rx1, ry0), (rx1, ry1), (x1, y1), (x1, y0)),
                           ((rx1, ry1), (rx0, ry1), (x0, y1), (x1, y1)), ((rx0, ry1), (rx0, ry0), (x0, y0), (x0, y1))):
        b.face([(p[0], p[1], h), (q[0], q[1], h), (r_[0], r_[1], h), (s_[0], s_[1], h)], M["canopy"], hint=(0, 0, -1))
    g.tagv("roof", mk)
    for (ux, uy) in ((-70.0, -288.0), (-52.0, -289.0)):
        box(b, ux, uy, zt, 2.4, 1.3, 0.9, M["white"])
        if full:
            for k in range(5): member(t, (ux - 1.21, uy - 0.5 + k * 0.25, zt + 0.15), (ux - 1.21, uy - 0.5 + k * 0.25, zt + 0.8), 0.02, 0.03, M["black"])
    if full:
        box(t, -48.0, -282.0, zt, 0.9, 0.9, 0.35, M["galv"])                      # roof hatch
        for (dx, dy) in ((x0 + 0.2, y0 - 0.06), (x1 - 0.2, y0 - 0.06)):           # downspouts at the back
            tube(t, [(dx, dy, zt - 0.1), (dx, dy, 0.25), (dx, dy - 0.25, 0.05)], 0.05, 6, M["bronze"])
    # canopy over the entrance: slab with fascia, two columns, soffit downlights, sign band (blank)
    cn = F["canopy"]; c0x, c1x, c0y, c1y = cn["cx"] - cn["w"] / 2, cn["cx"] + cn["w"] / 2, cn["cy"] - cn["d"] / 2, cn["cy"] + cn["d"] / 2
    mk = g.mark(b); prism(b, [(c0x, c0y), (c1x, c0y), (c1x, c1y), (c0x, c1y)], cn["z0"], cn["z0"] + cn["t"], M["canopy"], top=True, bottom=True)
    g.tagv("canopy", mk)
    b.face([(c0x + 2.5, c1y + 0.02, cn["z0"] + 0.02), (c1x - 2.5, c1y + 0.02, cn["z0"] + 0.02), (c1x - 2.5, c1y + 0.02, cn["z0"] + 0.28), (c0x + 2.5, c1y + 0.02, cn["z0"] + 0.28)], M["sign"], hint=(0, 1, 0))
    # building sign panel on the spandrel (no text): face and top in the atlas, the thin edges without
    b.face([(-65.5, y1 + 0.12, 6.15), (-54.5, y1 + 0.12, 6.15), (-54.5, y1 + 0.12, 7.0), (-65.5, y1 + 0.12, 7.0)], M["sign"], hint=(0, 1, 0))
    if full:
        for (p_, q_) in (((-65.5, y1, 7.0), (-54.5, y1, 7.0)), ((-65.5, y1, 6.15), (-54.5, y1, 6.15)), ((-65.5, y1, 6.15), (-65.5, y1, 7.0)), ((-54.5, y1, 6.15), (-54.5, y1, 7.0))):
            t.face([p_, q_, (q_[0], q_[1] + 0.12, q_[2]), (p_[0], p_[1] + 0.12, p_[2])], M["sign"])
    for sx in (c0x + 0.4, c1x - 0.4):
        member(t if not full else b, (sx, c1y - 0.4, 0), (sx, c1y - 0.4, cn["z0"]), 0.28, 0.28, M["canopy"])
    for k, (lx, ly) in enumerate(((-64.5, -275.5), (-55.5, -275.5), (-64.5, -272.5), (-55.5, -272.5))):
        if full: disc(t, (lx, ly, cn["z0"] - 0.005), 0.12, 10, M["lens"], n=(0, 0, -1))
        lamp(f"fbo_canopy{k}", "canopy", (lx, ly, cn["z0"] - 0.02), (0, 0, -1), lm_spot(2000, 80), 2000, 3000, 80)
    # wall flood high on the spandrel (the web's flood at -60, -280, 6)
    if full:
        member(t, (-60.0 - 3.2, y1 + 0.05, 6.65), (-60.0 - 3.2, y1 + 0.35, 6.65), 0.05, 0.05, M["black"])
        obox(t, (-63.2, y1 + 0.45, 6.6), (0.22, 0, 0), (0, 0.06, 0.03), (0, -0.02, 0.15), M["black"])
    lamp("fbo_wallflood", "flood", (-63.2, y1 + 0.5, 6.5), (0, 0.8, -0.6), lm_spot(20000, 110), 20000, 4000, 110)
    # lobby behind the glass (seen through it): floor, back wall, side walls, ceiling, mezzanine, counter, seating
    ly0 = -285.0; lz = 6.25
    b.face([(x0 + 0.2, ly0, 0.01), (x1 - 0.2, ly0, 0.01), (x1 - 0.2, y1 - 0.2, 0.01), (x0 + 0.2, y1 - 0.2, 0.01)], M["lobby_floor"], hint=Z)
    b.face([(x0 + 0.2, ly0, 0.0), (x1 - 0.2, ly0, 0.0), (x1 - 0.2, ly0, lz), (x0 + 0.2, ly0, lz)], M["lobby_wall"], hint=(0, 1, 0))
    b.face([(x0 + 0.2, ly0, lz), (x1 - 0.2, ly0, lz), (x1 - 0.2, y1 - 0.2, lz), (x0 + 0.2, y1 - 0.2, lz)], M["ceiling"], hint=(0, 0, -1))
    for (xx, n) in ((x0 + 0.2, (1, 0, 0)), (x1 - 0.2, (-1, 0, 0))):
        b.face([(xx, ly0, 0), (xx, y1 - 0.2, 0), (xx, y1 - 0.2, lz), (xx, ly0, lz)], M["lobby_wall"], hint=n)
    box(b, -60.0, ly0 + 2.0, 3.2, x1 - x0 - 0.6, 4.0, 0.25, M["lobby_wall"], bottom=True)     # mezzanine slab
    b.face([(-70.0, ly0 + 0.01, 0.9), (-66.0, ly0 + 0.01, 0.9), (-66.0, ly0 + 0.01, 2.6), (-70.0, ly0 + 0.01, 2.6)], M["screen"], hint=(0, 1, 0))
    box(b, -52.0, ly0 + 1.4, 0, 4.2, 0.8, 1.1, M["counter"])
    if full:
        member(t, (x0 + 0.3, ly0 + 4.0, 4.3), (x1 - 0.3, ly0 + 4.0, 4.3), 0.05, 0.05, M["steel"])
        for k in range(12): member(t, (x0 + 0.5 + k * 2.9, ly0 + 4.0, 3.45), (x0 + 0.5 + k * 2.9, ly0 + 4.0, 4.3), 0.04, 0.04, M["steel"])
        for (sx, sy) in ((-71.0, -280.0), (-65.0, -280.0)):
            box(b, sx, sy, 0, 2.0, 0.85, 0.42, M["sofa"]); box(b, sx, sy - 0.35, 0.42, 2.0, 0.18, 0.45, M["sofa"])
        box(b, -68.0, -279.0, 0, 1.2, 0.6, 0.42, M["counter"])
        for px in (-74.0, -47.0):
            cyl(b, (px, -278.2, 0), (px, -278.2, 0.6), 0.3, 12, M["black"]); cyl(b, (px, -278.2, 0.6), (px, -278.2, 1.8), 0.5, 10, M["plant"], r2=0.2)
        for k, px in enumerate((-70.0, -60.0, -50.0)):
            tube(t, [(px, -280.5, lz), (px, -280.5, 4.8)], 0.006, 4, M["steel"])
            cyl(t, (px, -280.5, 4.8), (px, -280.5, 4.6), 0.15, 10, M["housing"], r2=0.45, cap_m=M["lens"])
    for k, px in enumerate((-70.0, -60.0, -50.0)):
        lamp(f"fbo_lobby{k}", "interior", (px, -280.5, 4.55), (0, 0, -1), 4000 / 683.0, 4000, 3000, 180, "DISK", (0.9, 0.9))
    return g

# ======================= fuel farm =======================
def fuel(M, lod):
    full = lod == "full"; F = L.FUEL
    g = Group("fuel", {"eave": 3.5, "sill": 0.0}); b, t = g.b, g.t
    px, py, pw, pd, ph = F["pad"]
    mk = g.mark(b); box(b, px, py, 0.0, pw, pd, ph, M["pad"]); g.tagv("pad", mk)
    # containment wall on the pad edge, 0.2 thick, 0.9 high; steps over it on the east side
    o = [(px - pw / 2 + 0.05, py - pd / 2 + 0.05), (px + pw / 2 - 0.05, py - pd / 2 + 0.05), (px + pw / 2 - 0.05, py + pd / 2 - 0.05), (px - pw / 2 + 0.05, py + pd / 2 - 0.05)]
    i_ = [(x + (0.2 if x < px else -0.2), y + (0.2 if y < py else -0.2)) for x, y in o]
    prism(b, o, ph, ph + 0.9, M["cwall"], top=False)
    prism(b, list(reversed(i_)), ph, ph + 0.9, M["cwall"], top=False)
    for k in range(4):
        a, c = o[k], o[(k + 1) % 4]; ai, ci = i_[k], i_[(k + 1) % 4]
        b.face([(a[0], a[1], ph + 0.9), (c[0], c[1], ph + 0.9), (ci[0], ci[1], ph + 0.9), (ai[0], ai[1], ph + 0.9)], M["cwall"], hint=Z)
    R, Lt, zc = F["tank_r"], F["tank_len"], F["tank_z"]
    for k, (tx, ty) in enumerate(F["tanks"]):
        seg = 32 if full else 12; head = 0.4; mk = g.mark(b)
        ya, yb = ty - Lt / 2 + head, ty + Lt / 2 - head
        cyl(b, (tx, ya, zc), (tx, yb, zc), R, seg, M["tank"], caps=False)
        for (y_, sgn) in ((ya, -1), (yb, 1)):          # shallow dished heads, one island each (planar along the axis)
            rings = [(1.0, 0.0), (0.93, 0.45), (0.72, 0.8), (0.4, 0.96), (0.0, 1.0)] if full else [(1.0, 0.0), (0.6, 0.85), (0.0, 1.0)]
            basis = (Vector((1, 0, 0)), Z)
            for (r0, h0), (r1, h1) in zip(rings[:-1], rings[1:]):
                for j in range(seg):
                    a0 = 2 * math.pi * j / seg; a1 = 2 * math.pi * (j + 1) / seg
                    P = lambda r, hh, a: Vector((tx + R * r * math.cos(a), y_ + sgn * head * hh, zc + R * r * math.sin(a)))
                    pts = [P(r0, h0, a0), P(r0, h0, a1), P(r1, h1, a1)] + ([P(r1, h1, a0)] if r1 > 0 else [])
                    b.face(pts, M["tank"], hint=(0, sgn, 0) if r1 == 0 else (P(r0, h0, (a0 + a1) / 2) - Vector((tx, y_, zc))), basis=basis, smooth=True)
        g.tagv(f"tank{k}", mk)
        # blank product label band (blue, 100LL code colour), saddles, manway, vent
        b.face([(tx + R * math.cos(math.radians(a)) * 1.003, ty + sgn2, zc + R * math.sin(math.radians(a)) * 1.003) for (a, sgn2) in ((-20, -0.9), (-20, 0.9), (20, 0.9), (20, -0.9))],
               M["label"], hint=(1, 0, 0))
        for sy in (ty - 2.2, ty + 2.2):
            box(b, tx, sy, ph, 2.6, 0.3, zc - R * 0.6 - ph, M["galv"], top=False)     # the top is inside the tank
        if full:
            cyl(t, (tx, ty + 1.5, zc + R - 0.05), (tx, ty + 1.5, zc + R + 0.15), 0.3, 12, M["tank"])
            tube(t, [(tx, ty - 1.8, zc + R - 0.05), (tx, ty - 1.8, 3.9)], 0.05, 8, M["galv"])
            cyl(t, (tx, ty - 1.8, 3.9), (tx, ty - 1.8, 4.05), 0.12, 10, M["galv"])
            box(t, tx + 0.5, ty + 0.4, zc + R - 0.02, 0.2, 0.2, 0.25, M["galv"])
            tube(t, [(tx - 0.3, ty - Lt / 2 + 0.5, zc - R + 0.1), (tx - 0.3, ty - Lt / 2 + 0.5, ph + 0.35), (px - pw / 2 + 0.6, ty - Lt / 2 + 0.5, ph + 0.35),
                     (px - pw / 2 - 0.2, ty - Lt / 2 + 0.5, ph + 1.25), (px - pw / 2 - 1.2, ty - Lt / 2 + 0.5, 1.25), (px - pw / 2 - 1.2, py, 0.5)], 0.045, 8, M["galv"])
    if full:
        # catwalk between the tank tops and a stair over the wall at the north
        cwx = (F["tanks"][0][0] + F["tanks"][1][0]) / 2; ztop = zc + R + 0.05
        box(t, cwx, py, ztop - 0.05, 1.0, 3.0, 0.05, M["galv"])
        for sx in (-0.5, 0.5):
            for (y_a, y_b) in ((py - 1.5, py + 1.5),):
                member(t, (cwx + sx, y_a, ztop + 1.07), (cwx + sx, y_b, ztop + 1.07), 0.04, 0.04, M["yellow"])
                member(t, (cwx + sx, y_a, ztop + 0.55), (cwx + sx, y_b, ztop + 0.55), 0.03, 0.03, M["yellow"])
                for yy in (y_a, py, y_b): member(t, (cwx + sx, yy, ztop), (cwx + sx, yy, ztop + 1.07), 0.04, 0.04, M["yellow"])
        sx0 = cwx; sy0 = py + 1.5
        for k in range(12):
            zz = ztop - (k + 1) * (ztop - 0.25) / 12; yy = sy0 + (k + 1) * 0.24
            box(t, sx0, yy, zz, 0.8, 0.24, 0.04, M["galv"])
        for sxx in (-0.42, 0.42):
            member(t, (sx0 + sxx, sy0, ztop), (sx0 + sxx, sy0 + 2.9, 0.25), 0.04, 0.2, M["galv"])
            member(t, (sx0 + sxx, sy0, ztop + 1.0), (sx0 + sxx, sy0 + 2.9, 1.25), 0.04, 0.04, M["yellow"])
    # pump skid, filter vessel, dispenser with hose reel, card reader kiosk, spill kit, bollards, dispenser lights
    dx, dy = px - pw / 2 - 2.2, py
    box(b, dx, dy, 0.0, 2.2, 3.4, 0.15, M["pad"])                                    # dispenser island
    box(b, dx + 0.1, dy + 0.7, 0.15, 0.62, 1.2, 1.75, M["disp"]); box(b, dx + 0.1, dy + 0.7, 1.9, 0.66, 1.24, 0.12, M["white"])
    box(b, dx + 0.2, dy - 1.0, 0.15, 0.45, 0.35, 1.3, M["disp"])
    cyl(b, (dx + 0.6, dy - 0.3, 0.15), (dx + 0.6, dy - 0.3, 1.4), 0.24, 12 if full else 8, M["galv"])
    box(b, px + pw / 2 + 1.3, py + 3.0, 0, 1.0, 0.6, 0.75, M["yellow"])               # spill kit box
    if full:
        cyl(t, (dx - 0.24, dy + 0.45, 1.1), (dx - 0.24, dy + 0.95, 1.1), 0.36, 14, M["black"])
        tube(t, [(dx - 0.25, dy + 0.7, 0.75), (dx - 0.6, dy + 0.9, 0.4), (dx - 0.7, dy + 0.3, 0.6), (dx - 0.22, dy + 0.15, 1.2)], 0.025, 6, M["black"])
        box(t, dx - 0.21, dy + 0.15, 1.1, 0.08, 0.15, 0.3, M["black"])
        b.face([(dx - 0.03, dy - 1.12, 0.95), (dx - 0.03, dy - 0.88, 0.95), (dx - 0.03, dy - 0.88, 1.3), (dx - 0.03, dy - 1.12, 1.3)], M["screen"], hint=(-1, 0, 0))
        cyl(t, (dx + 0.2, dy + 1.6, 0.9), (dx + 0.2, dy + 1.9, 0.9), 0.15, 10, M["yellow"])
    bol = [(dx - 1.25, dy + 1.8), (dx - 1.25, dy - 1.8), (dx + 1.25, dy + 1.8), (dx + 1.25, dy - 1.8), (dx - 1.25, dy),
           (px - pw / 2 - 0.4, py + pd / 2 + 0.4), (px + pw / 2 + 0.4, py + pd / 2 + 0.4), (px - pw / 2 - 0.4, py - pd / 2 - 0.4), (px + pw / 2 + 0.4, py - pd / 2 - 0.4),
           (px, py - pd / 2 - 0.6)]
    for (bx_, by_) in bol:
        cyl(t, (bx_, by_, 0), (bx_, by_, 1.05), 0.085, 12 if full else 6, M["yellow"], caps=False)
        cyl(t, (bx_, by_, 1.05), (bx_, by_, 1.12), 0.085, 12 if full else 6, M["yellow"], r2=0.03, caps=False)
    for k, sy in enumerate((dy - 1.7, dy + 1.7)):
        tube(t, [(dx + 0.9, sy, 0.15), (dx + 0.9, sy, 4.5)], 0.07, 8, M["galv"])
        box(t, dx + 0.7, sy, 4.45, 0.55, 0.3, 0.1, M["black"])
        if full: t.face([(dx + 0.45, sy - 0.14, 4.445), (dx + 0.95, sy - 0.14, 4.445), (dx + 0.95, sy + 0.14, 4.445), (dx + 0.45, sy + 0.14, 4.445)], M["lens"], hint=(0, 0, -1))
        lamp(f"fuel_light{k}", "yard", (dx + 0.7, sy, 4.4), (0, 0, -1), lm_spot(6000, 120), 6000, 4000, 120)
    return g

# ======================= beacon tower =======================
def beacon(M, lod):
    full = lod == "full"; bx, by, bh = L.BEACON
    g = Group("beacon", {"eave": bh, "sill": 0.0}); b, t = g.b, g.t
    s = lambda z: 1.68 - 1.0 * z / bh          # leg heels sit where today's round legs had their outer edge
    def corner(z): return [Vector((bx - s(z), by - s(z), z)), Vector((bx + s(z), by - s(z), z)), Vector((bx + s(z), by + s(z), z)), Vector((bx - s(z), by + s(z), z))]
    def angle(p, q, f, out):
        """L angle from p to q, heel at the corner, flanges f wide running along the two tower faces."""
        p = Vector(p); q = Vector(q); a = Vector((out.x, out.y, 0)).normalized(); r1 = Vector((-a.y, a.x, 0)); th = 0.008
        u = (-a + r1).normalized(); v = (-a - r1).normalized()
        prof = [Vector((0, 0, 0)), u * f, u * f + v * th, v * th + u * th, v * f + u * th, v * f] if full else [Vector((0, 0, 0)), u * f, v * f]
        ctr = (u + v) * f * 0.3; n = len(prof)
        for k in range(n):
            P0 = p + prof[k]; P1 = p + prof[(k + 1) % n]
            t.face([P0, P1, P1 + (q - p), P0 + (q - p)], M["galv"], hint=((prof[k] + prof[(k + 1) % n]) / 2 - ctr))
    v0 = len(t.bm.verts)
    lv = np.linspace(0, bh, 9)
    for a_, c_ in zip(lv[:-1], lv[1:]):
        ca, cb = corner(a_), corner(c_)
        for k in range(4):
            out = Vector((ca[k].x - bx, ca[k].y - by, 0))
            angle(ca[k], cb[k], 0.09 if a_ < 12 else 0.075, out)
            nxt = (k + 1) % 4; mid = (cb[k] + cb[nxt]) / 2; outf = Vector((mid.x - bx, mid.y - by, 0))
            inw = -outf.normalized() * 0.03
            member(t, cb[k] + inw, cb[nxt] + inw, 0.05, 0.05, M["galv"])
            if full:
                member(t, ca[k] + inw, cb[nxt] + inw, 0.045, 0.012, M["galv"], up=outf); member(t, ca[nxt] + inw * 1.6, cb[k] + inw * 1.6, 0.045, 0.012, M["galv"], up=outf)
            else:
                member(t, ca[k] + inw, cb[nxt] + inw, 0.04, 0.02, M["galv"])
    t.bm.verts.ensure_lookup_table(); g.tag("tower", [t.bm.verts[i].co for i in range(v0, len(t.bm.verts))])
    for c in corner(0):                                             # concrete footings
        box(b, c.x, c.y, 0, 0.6, 0.6, 0.3, M["pad"])
    box(b, bx + 2.3, by, 0, 0.6, 0.4, 1.0, M["galv"])                 # electrical cabinet at the base
    box(b, bx, by, bh, 1.6, 1.6, 0.12, M["galv"])                     # deck (grating)
    g.tag("deck", [(bx - 0.8, by - 0.8, bh), (bx + 0.8, by + 0.8, bh + 0.12)])
    cyl(b, (bx, by, bh + 0.12), (bx, by, bh + 0.55), 0.32, 16 if full else 8, M["housing"])
    if not full: return g
    tube(t, [(bx + 2.3, by, 1.0), (bx + 1.7, by, 0.3), (bx + 1.62, by - 1.62, 0.5), (bx + 0.72, by - 0.72, bh - 0.3), (bx + 0.2, by - 0.2, bh + 0.12)], 0.02, 6, M["galv"])
    cs = [Vector((bx - 0.78, by - 0.78, bh + 0.12)), Vector((bx + 0.78, by - 0.78, bh + 0.12)), Vector((bx + 0.78, by + 0.78, bh + 0.12)), Vector((bx - 0.78, by + 0.78, bh + 0.12))]
    for k in range(4):                                                 # railing and toe board
        ca, cb = cs[k], cs[(k + 1) % 4]
        member(t, ca, ca + Vector((0, 0, 1.07)), 0.04, 0.04, M["galv"])
        for zz in (1.07, 0.55): member(t, ca + Vector((0, 0, zz)), cb + Vector((0, 0, zz)), 0.035, 0.035, M["galv"])
        t.face([ca, cb, cb + Vector((0, 0, 0.1)), ca + Vector((0, 0, 0.1))], M["galv"])
    # obstruction light mast from the deck corner, an arm over the centre, red globe at the web's light (BH + 2.2)
    mc = Vector((bx + 0.72, by + 0.72, bh + 0.12))
    tube(t, [mc, mc + Vector((0, 0, 2.25)), Vector((bx, by, bh + 2.37))], 0.03, 8, M["galv"])
    cyl(t, (bx, by, bh + 2.37), (bx, by, bh + 2.3), 0.06, 10, M["housing"])
    cyl(t, (bx, by, bh + 2.3), (bx, by, bh + 2.1), 0.09, 10, M["lens_red"], r2=0.07)
    tube(t, [(bx - 0.75, by - 0.75, bh + 0.12), (bx - 0.75, by - 0.75, bh + 3.0)], 0.01, 4, M["steel"])   # lightning rod
    # caged ladder inside the tower near the east face, climber on the west of the rungs
    lx = bx + 0.42; cxg = lx - 0.36
    for sy in (-0.21, 0.21): member(t, (lx, by + sy, 0.0), (lx, by + sy, bh + 1.1), 0.06, 0.02, M["galv"])
    for k in range(int(bh / 0.3)):
        cyl(t, (lx, by - 0.21, 0.3 * (k + 1)), (lx, by + 0.21, 0.3 * (k + 1)), 0.012, 6, M["galv"], caps=False)
    for k in range(int((bh - 2.4) / 1.2) + 1):
        z = 2.4 + 1.2 * k; prev = None
        for j in range(9):
            a_ = math.radians(40 + 280 * j / 8); p = Vector((cxg + 0.36 * math.cos(a_), by + 0.36 * math.sin(a_), z))
            if prev is not None: member(t, prev, p, 0.05, 0.008, M["galv"], up=(0, 0, 1))
            prev = p
    for a_ in (90, 135, 180, 225, 270):
        aa = math.radians(a_); p = Vector((cxg + 0.36 * math.cos(aa), by + 0.36 * math.sin(aa), 0))
        member(t, p + Vector((0, 0, 2.4)), p + Vector((0, 0, bh + 0.1)), 0.04, 0.008, M["galv"], up=(math.cos(aa), math.sin(aa), 0))
    return g

# ======================= flood poles, car park poles =======================
def poles(M, lod):
    full = lod == "full"; g = Group("poles", {"eave": 12.0, "sill": 0.0}); b, t = g.b, g.t
    seg = 12 if full else 6
    def pole(x, y, hgt, heads, aim, name, lumens, watts_head=None):
        cyl(b, (x, y, 0), (x, y, 0.6), 0.3, 16 if full else 8, M["pad"], caps=True)
        cyl(t, (x, y, 0.6), (x, y, hgt - 0.1), 0.11, seg, M["galv"], r2=0.065, caps=False)
        if full:
            box(t, x, y, 0.6, 0.36, 0.36, 0.025, M["galv"])
            for (dx, dy) in ((-0.13, -0.13), (0.13, -0.13), (0.13, 0.13), (-0.13, 0.13)):
                cyl(t, (x + dx, y + dy, 0.6), (x + dx, y + dy, 0.68), 0.02, 6, M["galv"])
            box(t, x + 0.1, y, 1.1, 0.02, 0.1, 0.2, M["galv"])
        A_ = Vector(aim).normalized(); side = Vector((-A_.y, A_.x, 0)).normalized()
        if heads > 1: member(t, Vector((x, y, hgt - 0.1)) - side * 0.75, Vector((x, y, hgt - 0.1)) + side * 0.75, 0.08, 0.08, M["galv"])
        for k in range(heads):
            off = 0.0 if heads == 1 else (-0.55 if k == 0 else 0.55)
            hp = Vector((x, y, hgt)) + side * off + Vector((A_.x, A_.y, 0)) * 0.25
            fwd = Vector((A_.x, A_.y, 0)).normalized(); tilt = math.radians(50)
            nrm = (fwd * math.sin(tilt) - Z * math.cos(tilt)).normalized(); upv = nrm.cross(side).normalized()
            obox(t, hp, side * 0.27, upv * 0.21, -nrm * 0.07, M["housing"])
            if full:
                for f in range(5): obox(t, hp - nrm * 0.1 + side * (-0.22 + 0.11 * f), side * 0.01, upv * 0.2, -nrm * 0.04, M["housing"])
                member(t, Vector((x, y, hgt - 0.1)) + side * off, hp - nrm * 0.05, 0.05, 0.05, M["galv"])
            t.face([hp + nrm * 0.071 + side * a + upv * c for (a, c) in ((-0.24, -0.18), (0.24, -0.18), (0.24, 0.18), (-0.24, 0.18))], M["lens"], hint=nrm)
            lamp(f"{name}_h{k}", "flood", hp + nrm * 0.1, tuple(nrm), lm_spot(lumens, 110), lumens, 4000, 110)
        g.tag(name, [(x - 0.3, y - 0.3, 0), (x + 0.3, y + 0.3, hgt + 0.3)])
    for k, (x, y, hgt) in enumerate(L.FLOODS_WEB[:4]):
        pole(x, y, hgt, 2, (0, -1, 0), f"apron_flood{k}", 40000)
    x, y, hgt = L.FLOODS_WEB[5]; pole(x, y, hgt, 2, (0, -1, 0), "thangar_flood", 20000)
    for k, (x, y, hgt) in enumerate(L.LOT_POLES): pole(x, y, hgt, 1, (1 if k == 0 else -1, 0, 0), f"lot_pole{k}", 15000)
    return g

# ======================= fence and gates =======================
def fence(M, lod):
    full = lod == "full"; g = Group("fence"); t = g.t
    x0, y0, x1, y1 = L.FENCE_LINE; H = 2.9; sp = 3.05
    gates = [("s", L.GATE_S["x"], L.GATE_S["w"]), ("n", L.GATE_N["x"], L.GATE_N["w"])]
    runs = [((x0, y0), (x1, y0), "s"), ((x1, y0), (x1, y1), "e"), ((x1, y1), (x0, y1), "n"), ((x0, y1), (x0, y0), "w")]
    near = lambda x, y: math.hypot(x + 60, y + 300) < 320 or math.hypot(x + 80, y - 423) < 120
    nposts = 0
    for (a, c, side) in runs:
        a = Vector((a[0], a[1], 0)); c = Vector((c[0], c[1], 0)); D = c - a; Lr = D.length; U = D / Lr
        cuts = [(0.0, Lr)]
        for (gs, gx, gw) in gates:
            if gs == side:
                s_ = abs(gx - a.x); cuts = [(0.0, s_ - gw / 2), (s_ + gw / 2, Lr)]
        for (sa, sb) in cuts:
            P, Q = a + U * sa, a + U * sb; seglen = sb - sa
            # fabric: one quad per 30 m (two sided material), UV0 in tile units (0.6 m by 2.9 m)
            n_ = max(1, int(seglen // 30.5) + 1)
            for k in range(n_):
                pa = P + U * (seglen * k / n_); pb = P + U * (seglen * (k + 1) / n_); u0 = (sa + seglen * k / n_) / 0.6; u1 = (sa + seglen * (k + 1) / n_) / 0.6
                t.face([pa, pb, pb + Z * H, pa + Z * H], M["fence"], uvs=[(u0, 0), (u1, 0), (u1, 1), (u0, 1)])
            np_ = int(seglen // sp) + 1
            for k in range(np_ + 1):
                s_ = min(seglen, k * sp); p = P + U * s_
                term = k == 0 or k == np_
                if not full and not near(p.x, p.y) and not term: continue
                g.inst.append(("post_term" if term else "post", (p.x, p.y, 0.0), math.atan2(U.y, U.x)))
                nposts += 1
                if term and full:
                    member(t, p + Z * 0.15, p + U * (sp if s_ < 1 else -sp) + Z * 1.4, 0.04, 0.04, M["galv"])
    # gates: double swing leaves (pipe frame plus fabric), closed, with a keypad pedestal on the outside
    for (gs, gx, gw) in gates:
        gy = y0 if gs == "s" else y1; outy = -1 if gs == "s" else 1
        for sgn in (-1, 1):
            hx = gx + sgn * gw / 2; lx = gx + sgn * 0.03
            for xx in (hx,): obox(t, Vector((xx, gy, 1.5)), Vector((0.06, 0, 0)), Vector((0, 0.06, 0)), Z * 1.5, M["galv"], faces="top")
            fr = [(hx, gy, 0.08), (lx, gy, 0.08), (lx, gy, 2.4), (hx, gy, 2.4)]
            for p, q in zip(fr, fr[1:] + fr[:1]): member(t, p, q, 0.045, 0.045, M["galv"])
            member(t, (hx, gy, 1.2), (lx, gy, 1.2), 0.035, 0.035, M["galv"])
            t.face([(hx, gy, 0.08), (lx, gy, 0.08), (lx, gy, 2.4), (hx, gy, 2.4)], M["fence"], uvs=[(0, 0.025), (abs(hx - lx) / 0.6, 0.025), (abs(hx - lx) / 0.6, 0.83), (0, 0.83)])
        if gs == "s":
            box(t, gx - gw / 2 - 2.5, gy + outy * 4.0, 0, 0.25, 0.25, 1.2, M["galv"]); box(t, gx - gw / 2 - 2.5, gy + outy * 4.0, 1.2, 0.3, 0.2, 0.3, M["black"])
    g.props["posts"] = nposts
    return g

# ======================= cars =======================
CAR_TYPES = {
    #           L     W     H    windshield base, roof front, roof back, rear glass base, belt, roof width, wheel r, wheelbase
    "sedan":  (4.85, 1.85, 1.45, 1.15, 0.30, -0.95, -1.70, 0.92, 0.66, 0.33, 2.82),
    "suv":    (4.75, 1.92, 1.75, 1.35, 0.62, -2.02, -2.25, 1.05, 0.76, 0.37, 2.85),
    "hatch":  (4.30, 1.80, 1.48, 1.05, 0.30, -1.45, -1.98, 0.93, 0.70, 0.32, 2.65),
    "pickup": (5.80, 2.03, 1.92, 1.25, 0.62, -0.62, -0.75, 1.12, 0.80, 0.40, 3.65),
}
def car(g, M, lod, x, y, heading, kind, paint):
    full = lod == "full"; b, t, gl = g.b, g.t, g.g
    Lc, Wc, Hc, cf, rf, rb, cb, belt, rw, wr, base = CAR_TYPES[kind]
    ch, sh = math.cos(heading), math.sin(heading)
    P = lambda a, s, z: Vector((x + a * ch - s * sh, y + a * sh + s * ch, z))     # a along the car (front +), s left
    hl = Lc / 2; hw = Wc / 2
    # lower body: stations along a, each a ring (s, z) with rounded shoulders; nose and tail tapered
    st = [(-hl, 0.84, 0.30, belt - 0.12), (-hl + 0.12, 0.96, 0.24, belt - 0.02), (-hl + 0.55, 1.0, 0.22, belt), (hl - 0.9, 1.0, 0.22, belt),
          (hl - 0.25, 0.97, 0.25, belt - 0.12), (hl, 0.86, 0.32, belt - 0.24)]
    if kind == "pickup": st[0] = (-hl, 0.95, 0.42, belt - 0.02); st[1] = (-hl + 0.05, 0.98, 0.40, belt)
    ring = [(0.0, 0.0), (0.92, 0.0), (1.0, 0.18), (1.0, 0.70), (0.96, 0.92), (0.80, 1.0)] if full else [(0.0, 0.0), (1.0, 0.0), (1.0, 0.85), (0.85, 1.0)]
    def section(a, wf, z0, z1):
        pts = []
        for (sf, zf) in ring: pts.append((sf * hw * wf, z0 + (z1 - z0) * zf))
        return pts
    secs = [section(a, wf, z0, z1) for (a, wf, z0, z1) in st]
    nR = len(ring)
    for i in range(len(st) - 1):
        a0, a1 = st[i][0], st[i + 1][0]
        for side in (1, -1):
            for j in range(nR - 1):
                p00 = P(a0, side * secs[i][j][0], secs[i][j][1]); p01 = P(a0, side * secs[i][j + 1][0], secs[i][j + 1][1])
                p10 = P(a1, side * secs[i + 1][j][0], secs[i + 1][j][1]); p11 = P(a1, side * secs[i + 1][j + 1][0], secs[i + 1][j + 1][1])
                ctr = P((a0 + a1) / 2, 0, (st[i][2] + st[i][3]) / 2)
                f = [p00, p10, p11, p01]; m = paint if j > 0 or True else M["car_trim"]
                b.face(f, paint, hint=(sum(f, Vector()) / 4 - ctr), smooth=True)
        # top deck between the shoulders
        p0l = P(a0, secs[i][-1][0], secs[i][-1][1]); p0r = P(a0, -secs[i][-1][0], secs[i][-1][1])
        p1l = P(a1, secs[i + 1][-1][0], secs[i + 1][-1][1]); p1r = P(a1, -secs[i + 1][-1][0], secs[i + 1][-1][1])
        b.face([p0r, p1r, p1l, p0l], paint, hint=Z, smooth=True)
    for (i, sg) in ((0, -1), (len(st) - 1, 1)):
        a = st[i][0]; pts = [P(a, s_, z) for (s_, z) in secs[i]] + [P(a, -s_, z) for (s_, z) in reversed(secs[i][1:])]
        b.face(pts, paint, hint=P(sg, 0, 0) - P(0, 0, 0))
    # cabin (glasshouse): pillars painted, glass faces on its own object
    za, zb = belt, Hc
    hwb, hwt = hw * 0.93, hw * rw
    cab = [P(cf, hwb, za), P(cb, hwb, za), P(cb, -hwb, za), P(cf, -hwb, za), P(rf, hwt, zb), P(rb, hwt, zb), P(rb, -hwt, zb), P(rf, -hwt, zb)]
    gl.face([cab[0], cab[3], cab[7], cab[4]], M["car_glass"], hint=P(1, 0, 0.6) - P(0, 0, 0))
    gl.face([cab[2], cab[1], cab[5], cab[6]], M["car_glass"], hint=P(-1, 0, 0.6) - P(0, 0, 0))
    gl.face([cab[1], cab[0], cab[4], cab[5]], M["car_glass"], hint=P(0, 1, 0.3) - P(0, 0, 0))
    gl.face([cab[3], cab[2], cab[6], cab[7]], M["car_glass"], hint=P(0, -1, 0.3) - P(0, 0, 0))
    b.face([cab[4], cab[7], cab[6], cab[5]], paint, hint=Z)
    if full:
        for (i0, i1) in ((0, 4), (3, 7), (1, 5), (2, 6)):                       # A and C pillars
            member(t, cab[i0], cab[i1], 0.07, 0.03, paint, up=Z)
        bm_ = (cab[0] + cab[1]) / 2; bt_ = (cab[4] + cab[5]) / 2; member(t, bm_, bt_, 0.08, 0.03, paint)       # B pillars
        bm2 = (cab[3] + cab[2]) / 2; bt2 = (cab[7] + cab[6]) / 2; member(t, bm2, bt2, 0.08, 0.03, paint)
        if kind == "pickup":                                                      # the bed: walls and tailgate inside
            for side in (1, -1):
                t.face([P(cb, side * (hw - 0.06), belt), P(-hl + 0.05, side * (hw - 0.06), belt), P(-hl + 0.05, side * (hw - 0.06), 0.62), P(cb, side * (hw - 0.06), 0.62)], M["car_trim"], hint=P(0, -side, 0) - P(0, 0, 0))
            t.face([P(cb, -hw + 0.06, 0.63), P(cb, hw - 0.06, 0.63), P(-hl + 0.05, hw - 0.06, 0.63), P(-hl + 0.05, -hw + 0.06, 0.63)], M["car_trim"], hint=Z)
        # bumpers, lamps, mirrors, plates area, wheels with arches
        for (a, sg) in ((hl + 0.01, 1), (-hl - 0.01, -1)):
            t.face([P(a, -hw * 0.85, 0.28), P(a, hw * 0.85, 0.28), P(a, hw * 0.85, 0.42), P(a, -hw * 0.85, 0.42)], M["car_trim"], hint=P(sg, 0, 0) - P(0, 0, 0))
        for side in (1, -1):
            t.face([P(hl - 0.06, side * hw * 0.55, belt - 0.32), P(hl - 0.06, side * hw * 0.88, belt - 0.32), P(hl - 0.2, side * hw * 0.9, belt - 0.14), P(hl - 0.15, side * hw * 0.55, belt - 0.16)], M["lens"], hint=P(1, 0, 0.3) - P(0, 0, 0))
            t.face([P(-hl + 0.02, side * hw * 0.6, belt - 0.25), P(-hl + 0.02, side * hw * 0.92, belt - 0.25), P(-hl + 0.05, side * hw * 0.92, belt - 0.06), P(-hl + 0.05, side * hw * 0.6, belt - 0.06)], M["tail"], hint=P(-1, 0, 0) - P(0, 0, 0))
            mp = P(cf - 0.05, side * (hw + 0.12), belt + 0.1); obox(t, mp, P(0.06, 0, 0) - P(0, 0, 0), P(0, side * 0.1, 0) - P(0, 0, 0), Vector((0, 0, 0.06)), paint)
    for (a, side) in ((base / 2 + (0.1 if kind == "pickup" else 0), 1), (base / 2 + (0.1 if kind == "pickup" else 0), -1), (-base / 2, 1), (-base / 2, -1)):
        c0 = P(a, side * (hw - 0.02), wr); c1 = P(a, side * (hw - 0.26), wr)
        cyl(t, c0, c1, wr, 12 if full else 8, M["rubber"], cap_m=M["steel"] if full else M["rubber"])
        if full:
            # dark arch behind the tyre top
            t.face([P(a - wr * 1.1, side * (hw + 0.004), wr * 1.05), P(a + wr * 1.1, side * (hw + 0.004), wr * 1.05), P(a + wr * 0.9, side * (hw + 0.004), wr * 1.45), P(a - wr * 0.9, side * (hw + 0.004), wr * 1.45)], M["car_trim"], hint=P(0, side, 0) - P(0, 0, 0))

def car_park(M, lod):
    g = Group("cars", {"eave": 1.5, "sill": 0.0})
    if lod != "full": g.b = MB("cars_lite", thin=True); g.g = MB("cars_lite_glass", thin=True)
    lot = L.LOT; x0 = lot["cx"] - lot["w"] / 2; ys = lot["cy"] + lot["d"] / 2
    kinds = ["sedan", "suv", "pickup", "sedan", "hatch", "suv", "sedan", "pickup", "hatch", "sedan", "suv"]
    paints = ["white", "silver", "black", "blue", "red", "grey", "white", "beige", "green", "silver", "black"]
    slots = [(x0 + 6.0 + 2.7 * k, ys - 3.0, math.pi / 2) for k in (0, 1, 2, 4, 5, 7, 9, 12)] + [(x0 + 10.0 + 2.7 * k, ys - 37.0, -math.pi / 2) for k in (1, 2, 6)]
    for k, (x, y, hd) in enumerate(slots):
        jit = float(rng.uniform(-0.12, 0.12)); jh = float(rng.uniform(-0.03, 0.03))
        car(g, M, lod, x + jit, y + float(rng.uniform(-0.25, 0.1)), hd + jh, kinds[k], M["car_" + paints[k]])
    g.tag("cars", [(x0, ys - 40, 0), (x0 + 70, ys, 2.0)])
    for k, (x, y, hd) in enumerate(slots): g.props[f"car{k}"] = [round(x, 2), round(y, 2), round(hd, 3), kinds[k]]
    return g

# ======================= small items: tie downs, ground power cart, vault =======================
def small(M, lod):
    full = lod == "full"; g = Group("apron_items", {"eave": 2.4, "sill": 0.0}); b, t = g.b, g.t
    nr = 0
    if full:
        for (sx, sy) in L.tiedown_spots():
            for (dx, dy) in L.TIEDOWN_RING:
                g.inst.append(("ring", (sx + dx, sy + dy, 0.0), 0.0)); nr += 1
    g.props["rings"] = nr
    # ground power unit cart near the open hangar
    hx = L.HANGARS[L.OPEN_HANGAR]["cx"] + 12.0; hy = L.APRON[3] + 7.0
    box(b, hx, hy, 0.35, 1.0, 1.5, 0.85, M["gpu"]); box(b, hx, hy - 0.2, 1.2, 0.9, 0.9, 0.15, M["white"])
    b.face([(hx + 0.505, hy + 0.2, 0.7), (hx + 0.505, hy + 0.6, 0.7), (hx + 0.505, hy + 0.6, 1.05), (hx + 0.505, hy + 0.2, 1.05)], M["screen"], hint=(1, 0, 0))
    if full:
        for dx in (-0.48, 0.48):
            for dy in (-0.55, 0.55): cyl(t, (hx + dx - 0.06, hy + dy, 0.2), (hx + dx + 0.06, hy + dy, 0.2), 0.2, 12, M["rubber"])
        tube(t, [(hx, hy + 0.75, 0.4), (hx, hy + 1.7, 0.25), (hx - 0.15, hy + 1.85, 0.25), (hx + 0.15, hy + 1.85, 0.25), (hx, hy + 1.7, 0.25)], 0.025, 6, M["black"])
        tube(t, [(hx + 0.5, hy - 0.5, 0.9), (hx + 0.75, hy - 0.5, 0.6), (hx + 0.95, hy - 0.2, 0.03), (hx + 1.6, hy + 0.4, 0.03), (hx + 1.7, hy + 0.9, 0.03)], 0.025, 6, M["black"])
        member(t, (hx - 0.51, hy - 0.4, 0.9), (hx - 0.51, hy + 0.4, 0.9), 0.03, 0.03, M["steel"])
    # electrical vault by the segmented circle: block walls, steel door, roof slab, louvre
    V = L.VAULT
    mk = g.mark(b); box(b, V["cx"], V["cy"], 0, V["w"], V["d"], V["h"] - 0.12, M["vault"], top=False); box(b, V["cx"], V["cy"], V["h"] - 0.12, V["w"], V["d"], 0.12, M["pad"]); g.tagv("vault", mk)
    b.face([(V["cx"] - 0.5, V["cy"] - V["d"] / 2 - 0.01, 0), (V["cx"] + 0.5, V["cy"] - V["d"] / 2 - 0.01, 0), (V["cx"] + 0.5, V["cy"] - V["d"] / 2 - 0.01, 2.05), (V["cx"] - 0.5, V["cy"] - V["d"] / 2 - 0.01, 2.05)], M["trim"], hint=(0, -1, 0))
    if full:
        for k in range(5): member(t, (V["cx"] + V["w"] / 2 + 0.01, V["cy"] - 0.4, 1.4 + k * 0.1), (V["cx"] + V["w"] / 2 + 0.01, V["cy"] + 0.4, 1.4 + k * 0.1), 0.03, 0.02, M["galv"])
    return g

# ======================= assemble =======================
def build(lod, reset=True):
    global rng
    rng = np.random.default_rng(2208)
    if reset: C.reset()
    G.MATS.clear(); LAMPS.clear()
    for o in list(bpy.data.lights): bpy.data.lights.remove(o)
    M = materials()
    groups = [hangar(i, H, M, lod) for i, H in enumerate(L.HANGARS)] + [thangar(r, T, M, lod) for r, T in enumerate(L.THANGARS)]
    groups += [fbo(M, lod), fuel(M, lod), beacon(M, lod), poles(M, lod), fence(M, lod), car_park(M, lod), small(M, lod)]
    coll = bpy.data.collections.new("buildings_" + lod); bpy.context.scene.collection.children.link(coll)
    baked, thin, glass, info = [], [], [], {}
    protos = {}
    def proto(kind):
        if kind in protos: return protos[kind]
        mb = MB("proto_" + kind, thin=True)
        if kind in ("post", "post_term"):
            r = 0.044 if kind == "post_term" else 0.03; H = 2.9
            obox(mb, (0, 0, H / 2), (r, 0, 0), (0, r, 0), (0, 0, H / 2), M["galv"], faces="top")
            if kind == "post_term": cyl(mb, (0, 0, H), (0, 0, H + 0.05), r + 0.01, 8, M["galv"])
        else:
            torus(mb, (0, 0, 0.012), 0.055, 0.009, 6, 3, M["steel"]); disc(mb, (0, 0, 0.004), 0.07, 8, M["steel"])
        o = mb.finish(coll); me = o.data; bpy.data.objects.remove(o); protos[kind] = me; return me
    for g in groups:
        for mb, lst in ((g.b, baked if not g.b.thin else thin), (g.g, baked if not g.g.thin else thin), (g.t, thin)):
            for k, v in g.props.items(): mb.props[k] = v
            o = mb.finish(coll)
            if o: lst.append(o)
            if o and mb is g.g: glass.append(o)
        info[g.name] = {k: [list(np.round(v[0], 3)), list(np.round(v[1], 3))] for k, v in g.bb.items()}
        if g.inst:
            parent = bpy.data.objects.new(g.name + "_instances", None); coll.objects.link(parent)
            for k, (kind, pos, rot) in enumerate(g.inst):
                o = bpy.data.objects.new(f"{g.name}_{kind}_{k:04d}", proto(kind)); coll.objects.link(o)
                o.parent = parent; o.location = pos; o.rotation_euler = (0, 0, rot); o["bake"] = 0
                thin.append(o)
            g.props["instances"] = len(g.inst)
    return M, baked, thin, glass, info, groups

def export_glb_inst(objs, path, meshopt=False):
    """glTF export like common.export_glb, plus EXT_mesh_gpu_instancing for the linked duplicate children of an empty."""
    bpy.ops.object.select_all(action="DESELECT")
    sel = list(objs) + list({o.parent for o in objs if o.parent is not None})
    for o in sel: o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    kw = dict(filepath=path, export_format="GLB", use_selection=True, export_apply=True, export_yup=True, export_texcoords=True,
              export_normals=True, export_tangents=False, export_materials="EXPORT", export_image_format="WEBP", export_image_quality=90,
              export_extras=True, export_animations=False, export_cameras=False, export_lights=False, export_gpu_instances=True)
    if meshopt: kw["export_meshopt_compression_enable"] = True
    bpy.ops.export_scene.gltf(**kw); return os.path.getsize(path)

def make_lights():
    objs = []
    for d in LAMPS:
        if d["shape"] == "DISK":
            ld = bpy.data.lights.new(d["name"], "AREA"); ld.shape = "DISK"; ld.size = d["area"][0]
        else:
            ld = bpy.data.lights.new(d["name"], "SPOT"); ld.spot_size = math.radians(d["size_deg"]); ld.spot_blend = 0.45
            ld.shadow_soft_size = 0.15
        ld.energy = d["watts"]; ld.color = (1, 1, 1)
        o = bpy.data.objects.new(d["name"], ld); bpy.context.scene.collection.objects.link(o); o.location = d["pos"]
        if d["dir"] is not None:
            o.rotation_euler = Vector(d["dir"]).normalized().to_track_quat("-Z", "Y").to_euler()
        objs.append(o)
    return objs

# ---------------- grime: a procedural mask baked to UV1 ----------------
def grime_group():
    ng = bpy.data.node_groups.new("_grime", "ShaderNodeTree")
    ng.interface.new_socket("Fac", in_out="OUTPUT", socket_type="NodeSocketFloat")
    ng.interface.new_socket("Strength", in_out="INPUT", socket_type="NodeSocketFloat")
    ng.interface.new_socket("Metal", in_out="INPUT", socket_type="NodeSocketFloat")
    N = ng.nodes; Lk = ng.links.new
    gi = N.new("NodeGroupInput"); go = N.new("NodeGroupOutput")
    geo = N.new("ShaderNodeNewGeometry"); sp = N.new("ShaderNodeSeparateXYZ"); Lk(geo.outputs["Position"], sp.inputs[0])
    sn = N.new("ShaderNodeSeparateXYZ"); Lk(geo.outputs["Normal"], sn.inputs[0])
    uv = N.new("ShaderNodeUVMap"); uv.uv_map = "UV0"; su = N.new("ShaderNodeSeparateXYZ"); Lk(uv.outputs[0], su.inputs[0])
    eave = N.new("ShaderNodeAttribute"); eave.attribute_type = "OBJECT"; eave.attribute_name = "eave"
    sill = N.new("ShaderNodeAttribute"); sill.attribute_type = "OBJECT"; sill.attribute_name = "sill"
    def math_(op, a, b=None, c=None, clamp=False):
        n = N.new("ShaderNodeMath"); n.operation = op; n.use_clamp = clamp
        for i, v in enumerate((a, b, c)):
            if v is None: continue
            if isinstance(v, (int, float)): n.inputs[i].default_value = v
            else: Lk(v, n.inputs[i])
        return n.outputs[0]
    def noise(vec_fn_scale, scale, detail=4.0, rough=0.6):
        n = N.new("ShaderNodeTexNoise"); n.inputs["Scale"].default_value = scale; n.inputs["Detail"].default_value = detail
        n.inputs["Roughness"].default_value = rough
        if vec_fn_scale is not None: Lk(vec_fn_scale, n.inputs["Vector"])
        return n.outputs["Fac"]
    def vec(x, y, z):
        c = N.new("ShaderNodeCombineXYZ")
        for i, v in enumerate((x, y, z)):
            if isinstance(v, (int, float)): c.inputs[i].default_value = v
            else: Lk(v, c.inputs[i])
        return c.outputs[0]
    z = sp.outputs[2]; nz = sn.outputs[2]; anz = math_("ABSOLUTE", nz)
    wallm = math_("LESS_THAN", anz, 0.55)                     # walls and other steep faces
    upm = math_("GREATER_THAN", nz, 0.55)                     # roofs, tops
    # 1. dirt splash at wall bases: strongest in the first 0.5 m, gone by 1.3 m, broken by noise
    base = math_("SUBTRACT", 1.0, math_("DIVIDE", z, 1.6), clamp=True); base = math_("POWER", base, 1.4)
    nb = noise(geo.outputs["Position"], 1.8, 6.0)
    base = math_("MULTIPLY", base, math_("MULTIPLY_ADD", nb, 0.9, 0.35))
    # 2. rain streaks under the eave and under sills: noise stretched along z (fine across, long down)
    ux = math_("ADD", sp.outputs[0], sp.outputs[1])
    # streak width about 0.5 to 1 m and runs of a few metres: they must survive the 1024 grime map (about 0.2 m a texel)
    streak = noise(vec(math_("MULTIPLY", ux, 1.4), math_("MULTIPLY", z, 0.12), 0.0), 1.0, 3.0, 0.55)
    streak = math_("POWER", math_("MULTIPLY_ADD", streak, 2.2, -0.75, clamp=True), 1.2)
    under_eave = math_("SUBTRACT", 1.0, math_("DIVIDE", math_("SUBTRACT", eave.outputs["Fac"], z), 4.5), clamp=True)
    below_sill = math_("MULTIPLY", math_("SUBTRACT", 1.0, math_("DIVIDE", math_("SUBTRACT", sill.outputs["Fac"], z), 2.2), clamp=True),
                       math_("LESS_THAN", z, sill.outputs["Fac"]))
    streaks = math_("MULTIPLY", streak, under_eave)      # (sill streaks dropped: one sill height per object drew hard lines on walls without windows)
    walls = math_("MULTIPLY", math_("MAXIMUM", math_("MULTIPLY", base, 0.85), streaks), wallm)
    # 3. rust at panel side laps (every 0.914 m along UV0 u) and at the panel feet on metal
    lap = math_("ABSOLUTE", math_("SUBTRACT", math_("FRACT", math_("DIVIDE", su.outputs[0], 0.914)), 0.5))
    lap = math_("SUBTRACT", 1.0, math_("DIVIDE", math_("SUBTRACT", 0.5, lap), 0.11), clamp=True)
    rn = noise(vec(math_("MULTIPLY", su.outputs[0], 3.0), math_("MULTIPLY", su.outputs[1], 0.6), 0.0), 1.0, 5.0, 0.7)
    rust = math_("MULTIPLY", math_("MULTIPLY", lap, math_("MULTIPLY_ADD", rn, 1.4, -0.45, clamp=True)), math_("MAXIMUM", under_eave, base))
    rust = math_("MULTIPLY", math_("MULTIPLY", rust, gi.outputs["Metal"]), wallm)
    # 4. roofs: streaks down the slope (UV0 v up the slope), dirt and lichen near the eave
    rs = noise(vec(math_("MULTIPLY", su.outputs[0], 1.2), math_("MULTIPLY", su.outputs[1], 0.15), 3.0), 1.0, 3.0, 0.5)
    rs = math_("MULTIPLY_ADD", rs, 1.5, -0.55, clamp=True)
    reave = math_("SUBTRACT", 1.0, math_("DIVIDE", su.outputs[1], 2.5), clamp=True)
    lich = math_("MULTIPLY_ADD", noise(geo.outputs["Position"], 0.9, 6.0), 1.6, -0.75, clamp=True)
    roof = math_("MULTIPLY", math_("MAXIMUM", math_("MULTIPLY", rs, 0.55), math_("MULTIPLY", math_("MAXIMUM", reave, lich), 0.45)), upm)
    tot = math_("MAXIMUM", math_("MAXIMUM", walls, rust), roof)
    tot = math_("MULTIPLY", tot, gi.outputs["Strength"], clamp=True)
    Lk(tot, go.inputs[0])
    return ng

GRIME_STRENGTH = {"metal_": (0.85, 1.0), "block_": (0.8, 0.0), "concrete_": (0.9, 0.0), "paint_": (0.6, 0.0), "glass_": (0.25, 0.0),
                  "plain_": (0.5, 0.0), "wood_": (0.4, 0.0), "fabric_": (0.1, 0.0), "foliage_": (0.0, 0.0), "rubber_": (0.3, 0.0)}
def grime_socket(ng):
    def fn(m):
        pre = m.name.split("_")[0] + "_"; s_, metal = GRIME_STRENGTH.get(pre, (0.5, 0.0))
        if m.name in ("concrete_floor_epoxy", "plain_lobby_floor", "plain_ceiling_tile", "metal_liner_white", "paint_lobby_wall"): s_ = 0.15
        if m.name.startswith("paint_car_") or m.name == "glass_car": s_ = 0.3
        if m.name.startswith("paint_tank"): s_, metal = 0.5, 0.6
        nt = m.node_tree; n = nt.nodes.new("ShaderNodeGroup"); n.node_tree = ng; n.name = "_grime_n"
        n.inputs["Strength"].default_value = s_; n.inputs["Metal"].default_value = metal
        return n.outputs[0]
    return fn

def clear_grime_nodes():
    for m in bpy.data.materials:
        if m.node_tree and "_grime_n" in m.node_tree.nodes: m.node_tree.nodes.remove(m.node_tree.nodes["_grime_n"])

# ---------------- run one tier ----------------
def stage_res(key):
    return max(64, int(FINAL[key] * A.scale))

GRIME_ARR = {}
# ---------------- own bake passes: common.bake_* bake many objects into one image with a 16 px EXTEND margin, and
# Cycles applies that margin per object, so an object's margin overwrites other objects' islands that lie closer than
# 16 px (measured: whole islands left at 0). Here: margin 0 into an image prefilled with -1, then our own dilation that
# grows every island into the empty gap and stops where two islands meet (no island is ever overwritten).
def _bake(objs, res, btype, samples, pass_filter=None, use_color=False):
    sc = bpy.context.scene; sc.cycles.samples = samples
    img = bpy.data.images.new("_bk8", res, res, float_buffer=True, alpha=False)
    img.pixels.foreach_set(np.full(res * res * 4, -1.0, np.float32))
    C._targets(objs, img); C._select(objs)
    sc.render.bake.margin = 0; sc.render.bake.target = "IMAGE_TEXTURES"
    if btype == "DIFFUSE":
        sc.render.bake.use_pass_direct = True; sc.render.bake.use_pass_indirect = True; sc.render.bake.use_pass_color = use_color
        bpy.ops.object.bake(type="DIFFUSE", pass_filter={"DIRECT", "INDIRECT"}, margin=0)
    else:
        bpy.ops.object.bake(type=btype, margin=0)
    a = np.array(img.pixels[:], np.float32).reshape(res, res, 4)[..., 0].copy()
    C._clear_targets(objs); bpy.data.images.remove(img)
    return a

_COVER = {}
def bake_cover(objs, res):
    """which pixels a bake writes: an emission bake of 1 on every face (Cycles clears the others to 0)."""
    if res in _COVER: return _COVER[res]
    saved = []
    for o in objs:
        for sl in o.material_slots:
            m = sl.material
            if m is None or any(x[0] is m for x in saved): continue
            nt = m.node_tree; out = nt.nodes.get("Material Output")
            old = out.inputs["Surface"].links[0].from_socket if out.inputs["Surface"].links else None
            em = nt.nodes.new("ShaderNodeEmission"); em.inputs[0].default_value = (1, 1, 1, 1); em.inputs[1].default_value = 1.0
            nt.links.new(em.outputs[0], out.inputs["Surface"]); saved.append((m, old, em))
    a = _bake(objs, res, "EMIT", 1)
    for m, old, em in saved:
        nt = m.node_tree; out = nt.nodes["Material Output"]; nt.nodes.remove(em)
        if old: nt.links.new(old, out.inputs["Surface"])
    _COVER[res] = a > 0.5; return _COVER[res]

def dilate(a, steps, known=None):
    """fill unbaked pixels from baked neighbours (known mask), one ring per step; returns array and the baked mask."""
    known = (a > -0.5) if known is None else known.copy(); mask = known.copy(); v = np.where(known, a, 0.0).astype(np.float64)
    for _ in range(steps):
        if known.all(): break
        P = np.pad(v, 1); K = np.pad(known.astype(np.float64), 1); sm = np.zeros_like(v); cnt = np.zeros_like(v)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0: continue
                sm += P[1 + dy:1 + dy + v.shape[0], 1 + dx:1 + dx + v.shape[1]] * K[1 + dy:1 + dy + v.shape[0], 1 + dx:1 + dx + v.shape[1]]
                cnt += K[1 + dy:1 + dy + v.shape[0], 1 + dx:1 + dx + v.shape[1]]
        new = (~known) & (cnt > 0); v[new] = sm[new] / cnt[new]; known = known | new
    return v.astype(np.float32), mask

def bake_skyvis8(objs, res, samples):
    sc = bpy.context.scene
    lights = [o for o in sc.objects if o.type == "LIGHT"]; hid = [(o, o.hide_render) for o in lights]
    for o in lights: o.hide_render = True
    C.world_uniform(1.0); sc.cycles.diffuse_bounces = 2; restore = C.grey_override(0.8)
    a = _bake(objs, res, "DIFFUSE", samples); restore(); [setattr(o, "hide_render", h) for o, h in hid]
    return a

def bake_night8(objs, res, samples, lamps):
    sc = bpy.context.scene
    lights = [o for o in sc.objects if o.type == "LIGHT"]; hid = [(o, o.hide_render) for o in lights]
    for o in lights: o.hide_render = o not in lamps
    C.world_uniform(0.0); sc.cycles.diffuse_bounces = 3
    a = _bake(objs, res, "DIFFUSE", samples); [setattr(o, "hide_render", h) for o, h in hid]
    return a

def bake_emit8(objs, res, socket_fn):
    saved = []
    for o in objs:
        for sl in o.material_slots:
            m = sl.material
            if m is None or any(x[0] is m for x in saved): continue
            nt = m.node_tree; out = nt.nodes.get("Material Output")
            old = out.inputs["Surface"].links[0].from_socket if out.inputs["Surface"].links else None
            em = nt.nodes.new("ShaderNodeEmission"); em.name = "_em"; src = socket_fn(m)
            if src is not None: nt.links.new(src, em.inputs[0])
            else: em.inputs[0].default_value = (0, 0, 0, 1)
            nt.links.new(em.outputs[0], out.inputs["Surface"]); saved.append((m, old, em))
    a = _bake(objs, res, "EMIT", 16)
    for m, old, em in saved:
        nt = m.node_tree; out = nt.nodes["Material Output"]; nt.nodes.remove(em)
        if old: nt.links.new(old, out.inputs["Surface"])
    return a
def grime_preview(arr):
    """proof only: lay the baked grime over every baked material as the web will (base x mix(1, 0.55, g))."""
    h, w = arr.shape; im = bpy.data.images.new("_grime_prev", w, h, float_buffer=True, alpha=False); im.colorspace_settings.name = "Non-Color"
    px = np.ones((h, w, 4), np.float32); px[..., 0] = px[..., 1] = px[..., 2] = arr; im.pixels.foreach_set(px.ravel())
    for m in bpy.data.materials:
        if not m.node_tree or "albedo_srgb" not in m: continue
        nt = m.node_tree; b = nt.nodes.get("Principled BSDF")
        if not b or b.inputs["Base Color"].links: continue
        uvn = nt.nodes.new("ShaderNodeUVMap"); uvn.uv_map = "UV1"; t = nt.nodes.new("ShaderNodeTexImage"); t.image = im
        nt.links.new(uvn.outputs[0], t.inputs[0])
        mr = nt.nodes.new("ShaderNodeMapRange"); mr.inputs["To Min"].default_value = 1.0; mr.inputs["To Max"].default_value = 0.55
        nt.links.new(t.outputs["Color"], mr.inputs["Value"])
        rgb = nt.nodes.new("ShaderNodeRGB"); rgb.outputs[0].default_value = tuple(b.inputs["Base Color"].default_value)
        mx = nt.nodes.new("ShaderNodeVectorMath"); mx.operation = "SCALE"
        nt.links.new(rgb.outputs[0], mx.inputs[0]); nt.links.new(mr.outputs[0], mx.inputs["Scale"]); nt.links.new(mx.outputs[0], b.inputs["Base Color"])

def run_tier(lod):
    t0 = time.time(); _COVER.clear()
    M, baked, thin, glass, info, groups = build(lod)
    tri = lambda objs: sum(sum(len(p.vertices) - 2 for p in o.data.polygons) for o in objs)
    tris = {"baked": tri(baked), "thin": tri(thin)}; tris["total"] = tris["baked"] + tris["thin"]
    print("TRIS", lod, tris, round(time.time() - t0, 1), "s")
    res_ao = FINAL["ao"] if lod == "full" else FINAL["lite_ao"]
    autos = [o for o in baked if o.name == "cars"]
    dens = PK.pack_atlas_skyline(baked, res_ao, GAP_PX, auto=autos)
    gate, idm = PK.atlas_gate(baked, res_ao, GAP_PX)
    gate["texel_per_m_packed"] = round(dens, 3); print("ATLAS", lod, json.dumps(gate))
    name = "buildings" if lod == "full" else "buildings-lite"
    PK.uv_picture(idm, os.path.join(PROOFS, f"{name}_uv1.png"))
    fp = C.fingerprint(baked + thin)
    glb = os.path.join(A.out, name + ".glb")
    for o in baked + thin: o.select_set(False)
    export_glb_inst(baked + thin, glb)
    mo_path = os.path.join(A.out, name + ".meshopt-check.glb")
    mo = export_glb_inst(baked + thin, mo_path, meshopt=True)
    if mo == os.path.getsize(glb): mo = None          # this Blender build has no meshopt bridge: the check is not available
    if os.path.exists(mo_path): os.remove(mo_path)
    out = {"tris": tris, "budget": BUDGET[lod], "tris_ok": tris["total"] <= BUDGET[lod], "glb": os.path.basename(glb),
           "glb_bytes_raw": os.path.getsize(glb), "glb_bytes_meshopt_check": mo,
           "glb_note": "raw glTF from Blender before meshopt; meshopt-check is Blender's own EXT_meshopt_compression export (the cloud encoder may differ)",
           "atlas": gate, "fingerprint": fp, "bboxes": info,
           "objects": sorted(o.name for o in baked + thin)}
    # ---------------- bakes ----------------
    C.device(A, 48)
    sc = bpy.context.scene; sc.cycles.max_bounces = 4
    lights = make_lights()
    for o in glass: o.visible_shadow = False
    # a ground plane for the bakes only (never exported): contact occlusion at wall bases and bounce from the apron
    gp = bpy.data.meshes.new("_bakeground"); S = 4000.0
    gp.from_pydata([(-S, -S, -0.005), (S, -S, -0.005), (S, S, -0.005), (-S, S, -0.005)], [], [(0, 1, 2, 3)])
    gm = bpy.data.materials.new("_bakeground"); gm.use_nodes = True
    gm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.25, 0.25, 0.24, 1)
    gm.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.95
    gp.materials.append(gm); gobj = bpy.data.objects.new("_bakeground", gp); bpy.context.scene.collection.objects.link(gobj)
    for o in thin: o.hide_render = False
    bakes = {}
    smp = lambda k: A.samples or (SAMPLES[k] if A.stage == "final" else 48)
    keys = ["ao", "grime", "night"] if lod == "full" else ["lite_ao", "lite_night"]
    for key in keys:
        res = max(64, int((FINAL[key]) * A.scale)); kind = key.replace("lite_", "")
        tb = time.time()
        if kind == "ao": raw = bake_skyvis8(baked, res, smp("ao"))
        elif kind == "night": raw = bake_night8(baked, res, smp("night"), lights)
        else:
            ng = grime_group(); raw = bake_emit8(baked, res, grime_socket(ng)); clear_grime_nodes()
        arr, bmask = dilate(raw, max(4, res // 64), bake_cover(baked, res))    # 32 px at 2048, 16 at 1024, 8 at 512
        arr = np.clip(arr, 0, 1.25 if kind == "ao" else (1.0 if kind == "grime" else 1e6))
        bname = f"{name}_{kind}"
        st = C.save_bake(A, bname, arr)
        mask = bmask                                           # the pixels the bake itself wrote (inside islands)
        vals = arr[mask]
        # structural zeros: island pixels whose 5 by 5 neighbourhood mean is ~0 (geometry with no sky at all),
        # as against single pixels that drew no sky ray at the proof's 48 samples
        k5 = np.ones(5) / 5.0; cv = lambda x: np.apply_along_axis(lambda r: np.convolve(r, k5, "same"), 0, np.apply_along_axis(lambda r: np.convolve(r, k5, "same"), 1, x))
        num = cv(arr * mask); den = cv(mask.astype(np.float32)); sm = num / np.maximum(den, 1e-6)    # mean over island pixels only
        struct = float((sm[mask] <= 2e-3).mean())
        st.update({"baked_px_frac": float(mask.mean()), "raster_cover_frac": float(PK.coverage_mask(idm, res).mean()), "res": res, "samples": smp(kind) if kind != "grime" else 16, "seconds": round(time.time() - tb, 1),
                   "island_mean": float(vals.mean()), "island_zero_frac": float((vals <= 1e-4).mean()),
                   "island_p05": float(np.percentile(vals, 5)), "island_p95": float(np.percentile(vals, 95)), "island_structural_zero_frac": struct})
        bakes[bname] = st
        if kind == "grime": GRIME_ARR[lod] = arr
        sc_ = 1.0 if kind != "night" else 1.0 / max(1e-6, float(np.percentile(vals, 99)))
        PK.bake_picture(arr, os.path.join(PROOFS, f"{bname}.png"), gamma=kind == "night", scale=sc_)
        print("BAKED", bname, json.dumps({k: st[k] for k in ("res", "island_mean", "island_zero_frac", "seconds")}))
    out["bakes"] = bakes
    bpy.data.objects.remove(gobj)
    return out, baked, thin, glass, lights, M

# ---------------- proofs ----------------
def proofs(baked, thin, glass, lights, lod):
    sc = bpy.context.scene; C.device(A, 48); sc.cycles.max_bounces = 6
    for o in glass: o.visible_shadow = True
    g = PK.grey_ground(4000); name = "buildings" if lod == "full" else "buildings-lite"
    for o in lights: o.hide_render = True
    sun = bpy.data.objects.get("_sun")
    if not sun:
        sd = bpy.data.lights.new("_sun", "SUN"); sd.energy = 2.6; sd.angle = math.radians(0.53); sd.color = (1.0, 0.93, 0.84)
        sun = bpy.data.objects.new("_sun", sd); sc.collection.objects.link(sun)
    el, az = math.radians(35), math.radians(225)        # sun 35 degrees up in the south west (the web's afternoon sun)
    to_sun = Vector((math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el)))
    sun.rotation_euler = (-to_sun).to_track_quat("-Z", "Y").to_euler()
    s = PK.sky(35, 225, 0.2); s.sun_disc = False
    bx, by = L.BEACON[0], L.BEACON[1]
    views = [("front34", (-560, -95, 40), (-300, -285, 4), 36, 0), ("back34", (20, -440, 42), (-270, -275, 4), 36, 0),
             ("top", (-235, -235, 600), (-235, -235, 0), 36, 700),
             ("intro_cam", (-399.5, -156.5, 1.7), (-392.8, -165.4, 1.25), 36, 0),
             ("detail_open_hangar", (-322, -252, 2.2), (-300, -280, 5.0), 50, 0),
             ("detail_fbo_fuel", (-118, -228, 3.0), (-78, -268, 3.0), 50, 0),
             ("detail_beacon_web", (bx + 65.7, by - 96.2, 14.4 + 29.7), (bx, by, 14.4), 36, 0),
             ("detail_thangar_cars", (-110, -345, 4.5), (-20, -232, 2.0), 40, 0),
             ("detail_hangar_close", (-420, -268, 1.7), (-402, -285, 6), 55, 0),
             ("detail_beacon_close", (bx + 9, by + 7, 3.0), (bx, by, 15.0), 60, 0)]
    if lod != "full": views = [views[0], views[1], views[3], views[4]]
    paths = []
    for (vn, pos, tgt, fov, orth) in views:
        PK.camera(pos, tgt, fov, orth, 960, 600)
        p = os.path.join(PROOFS, f"{name}_{vn}.png"); PK.still(p, 48); paths.append(p); print("PROOF", p)
    if lod in GRIME_ARR:   # check frames with the grime bake applied (needs UV1 on the thin parts: they show texel 0,0)
        grime_preview(GRIME_ARR[lod])
        for (vn, pos, tgt, fov) in (("grime_close", (-420, -268, 1.7), (-402, -285, 6), 55), ("grime_fbo_fuel", (-118, -228, 3.0), (-78, -268, 3.0), 50)):
            PK.camera(pos, tgt, fov, 0, 960, 600); p = os.path.join(PROOFS, f"{name}_{vn}.png"); PK.still(p, 48); paths.append(p); print("PROOF", p)
    # night: lamps on, dark sky, the front view
    sun.hide_render = True; PK.night_world(0.002)
    for o in lights: o.hide_render = False
    for m in bpy.data.materials:
        b = m.node_tree.nodes.get("Principled BSDF") if m.node_tree else None
        if b and m.name in ("glass_window", "plain_lamp_lens", "plain_translucent_lit", "plain_screen", "plain_lamp_red"):
            b.inputs["Emission Strength"].default_value = {"glass_window": 1.5, "plain_lamp_lens": 25.0, "plain_translucent_lit": 0.6, "plain_screen": 1.0, "plain_lamp_red": 8}[m.name]
    PK.camera((-560, -95, 40), (-300, -285, 4), 36, 0, 960, 600)
    p = os.path.join(PROOFS, f"{name}_night_front34.png"); PK.still(p, 48, exposure=4.0); paths.append(p)
    PK.camera((-322, -252, 2.2), (-300, -280, 5.0), 50, 0, 960, 600)
    p = os.path.join(PROOFS, f"{name}_night_open_hangar.png"); PK.still(p, 48, exposure=3.0); paths.append(p)
    PK.sheet(paths, 3 if lod == "full" else 3, os.path.join(PROOFS, f"{name}_sheet.png"))
    bpy.data.objects.remove(g)
    return paths

# ---------------- main ----------------
def main():
    global A, PROOFS
    A = C.args(extra)
    PROOFS = os.path.abspath(A.proofs) if A.proofs else os.path.abspath(os.path.join(A.out, "..", "..", "proofs", "buildings"))
    os.makedirs(PROOFS, exist_ok=True)
    report = {"item": "buildings", "stage": A.stage, "scale": A.scale, "blender": bpy.app.version_string, "tiers": {}}
    for lod in ("full", "lite"):
        out, baked, thin, glass, lights, M = run_tier(lod)
        if not A.skip_proofs: out["proofs"] = [os.path.basename(p) for p in proofs(baked, thin, glass, lights, lod)]
        report["tiers"][lod] = out
        if lod == "full":
            alb = {m.name: list(m["albedo_srgb"]) for m in bpy.data.materials if "albedo_srgb" in m}
            report["albedo_srgb"] = alb
            report["albedo_ok"] = all(30 <= c <= 240 for v in alb.values() for c in v)
            lampjs = {"units": "watts are Blender light power (Cycles); lumens are the fixture's rating; spot power is per full sphere",
                      "lamps": LAMPS}
            json.dump(lampjs, open(os.path.join(A.out, "buildings_lamps.json"), "w"), indent=1)
            report["lamps"] = {"count": len(LAMPS), "by_kind": {k: sum(1 for d in LAMPS if d["kind"] == k) for k in sorted(set(d["kind"] for d in LAMPS))},
                               "total_lumens": int(sum(d["lumens"] for d in LAMPS))}
    # footprint gate against today's buildings.glb (airport_layout.EXPECT), full tier
    fp_checks = {}; info = report["tiers"]["full"]["bboxes"]
    pairs = {}
    for i in range(4):
        pairs[f"hangar{i}_walls"] = ("hangar%d" % i, "walls"); pairs[f"hangar{i}_roof"] = ("hangar%d" % i, "roof"); pairs[f"hangar{i}_gables"] = ("hangar%d" % i, "gables")
    for r in range(2): pairs[f"thangar{r}_walls"] = ("thangar%d" % r, "walls"); pairs[f"thangar{r}_roof"] = ("thangar%d" % r, "roof")
    pairs.update({"fbo_walls": ("fbo", "walls"), "fbo_roof": ("fbo", "roof"), "fbo_canopy": ("fbo", "canopy"), "fuel_pad": ("fuel", "pad"),
                  "tank0": ("fuel", "tank0"), "tank1": ("fuel", "tank1"), "beacon_tower": ("beacon", "tower"), "beacon_deck": ("beacon", "deck"), "vault": ("apron_items", "vault")})
    for k, (gname, tag) in pairs.items():
        lo, hi = info[gname][tag]; elo, ehi = L.EXPECT[k]
        dev = max(max(abs(a - b) for a, b in zip(lo, elo)), max(abs(a - b) for a, b in zip(hi, ehi)))
        fp_checks[k] = {"got": [lo, hi], "expect": [list(elo), list(ehi)], "max_dev_m": round(float(dev), 3), "ok": bool(dev <= 0.05)}
    report["footprints"] = fp_checks
    report["footprints_ok"] = bool(all(v["ok"] for v in fp_checks.values()))
    report["job"] = {"command": "blender -b --factory-startup --python-exit-code 1 -P r8/buildings.py -- --out r8/out/buildings --stage final --gpu",
                     "cloud_equivalent": "python blender/r8/buildings.py -- --out /tmp/r8/out/buildings --stage final --gpu",
                     "estimate_rtx5090_min": 5,
                     "estimate_basis": "plan section 5: 3,000 samples per minute per 2 MP, bakes 3 times a still per pixel, so about 2e9 bake pixel samples a minute; this item bakes 2048^2 x 512 + 1024^2 x 1024 + lite 1024^2 x 512 + 512^2 x 1024 = 4.0e9 (2 min) plus about 3 min of CPU work (build, atlas raster gate, export)"}
    # G3: unique map texels per screen pixel at the nearest designed cameras (intro shot hangars and beacon focus, 120 m)
    def g3(tpm, d, h_px, fov=36.0):
        px_m = 2 * d * math.tan(math.radians(fov / 2)) / h_px; return round(tpm * px_m, 3)
    report["g3"] = {"full_1440x900_at_120m": g3(report["tiers"]["full"]["atlas"]["texel_per_m_packed"], 120, 900),
                    "lite_390x844_at_120m": g3(report["tiers"]["lite"]["atlas"]["texel_per_m_packed"], 120, 844),
                    "full_at_orbit_min_4m": g3(report["tiers"]["full"]["atlas"]["texel_per_m_packed"], 4, 900),
                    "rule": ">= 0.5 texel per screen pixel; the 4 m orbit minimum is shown for honesty, the web's detail tiles carry that range"}
    report["seconds"] = round(time.time() - T0, 1)
    C.report(A, "buildings", report)
    print("DONE", report["seconds"], "s")

if __name__ == "__main__":
    main()
