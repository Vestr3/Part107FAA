"""Revision 8, plan row 1: the farm kit (field/farm.glb) for the rules, operations and loading and performance pages.

Run from the repo root (cloud proof, then the PC final):
  python blender/r8/farm.py -- --out /tmp/r8/out/farm --stage proof --threads 1
  blender -b --factory-startup -P blender/r8/farm.py -- --out OUT --stage final --gpu

What it makes (Blender x east, y north, z up, metres; the web flips y to minus z):
  placed items at their real coordinates from app/rules/places.ts and the sizes in app/rules/engine.ts:
    barn (board and batten walls, sliding doors on tracks, standing seam roof, hay loft door), grain silo, hay bales,
    road fence with an open gate, 4 power poles with wires, 3 houses (porches, windows, gutters, a chimney, yard
    details), the picnic shelter with 3 tables, the fair (6 tents, 3 food stalls, a truss ferris wheel, string lights,
    flags, a fence, a ticket booth)
  instanced parts at the origin (the web places them): person_0..person_7 in a row along x, car_sedan, car_pickup,
  tower_section (6 m, leg circumradius 1.0 m, the web scales x and y per section to taper it), tower_top, hard_case.
Bakes: big surfaces carry a unique UV1 atlas (farm_ao 2048, farm_grime 1024, farm_night 1024 at final size).
Thin members and every instanced part carry their bakes per vertex instead: COLOR_0 = sky visibility (grey),
_GRIME and _NIGHT float attributes. The report lists which objects use which.
"""
import sys, os, math, json, time, hashlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bpy, bmesh
import numpy as np
from mathutils import Vector, Matrix
import common as C

T0 = time.time()
def log(*a): print("[farm %6.1fs]" % (time.time() - T0), *a, flush=True)

def extra(ap):
    ap.add_argument("--proofs", default="")
    ap.add_argument("--sheets", action="store_true", help="render the proof contact sheets at final stage too")
    ap.add_argument("--skip-render", action="store_true")
    ap.add_argument("--groups", default="", help="render only these proof groups (comma separated)")
A = C.args(extra)
PROOF = A.stage != "final"
if not A.proofs:
    A.proofs = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(A.out))), "proofs", "farm")
os.makedirs(A.proofs, exist_ok=True)

# ------------------------------------------------------------------ the web's constants (app/rules/places.ts, engine.ts)
P = dict(barn=(-210.0, 770.0), fair=(-450.0, 980.0), shelter=(-190.0, 975.0), parked=(-40.0, 606.0), roadN=600.0,
         houses=[(120.0, 1030.0, 0.2), (178.0, 1062.0, -0.15), (92.0, 1098.0, 0.05)], tower=(230.0, 830.0), you=(-80.0, 700.0))
FAIR_R, ROAD_W = 58.0, 7.5
BARN = dict(w=28.0, d=14.0, wall=6.5, ridge=11.5)
HOUSE = dict(w=14.0, d=10.0, wall=5.5, ridge=9.0)
SHELTER = dict(w=12.0, d=7.0, h=3.2, ridge=4.6)
CASE = dict(w=0.62, d=0.46, h=0.13, lid=0.05)        # app/operations/engine.ts, the pilot's hard case
RES = dict(ao=2048, grime=1024, night=1024)
SAMPLES = dict(ao=48 if PROOF else 512, night=48 if PROOF else 1024, grime=16, still=48 if PROOF else 256)
MARGIN_FINAL = 6.0                                   # pack margin, px at final size: measured gap between islands 9 px (G2 needs 8)
RNG = np.random.default_rng(1071)

# ------------------------------------------------------------------ materials
def srgb(c):
    c = np.array(c, float) / 255.0
    return tuple(np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4))

MATS = {}
# name: (sRGB colour, roughness, metallic, grime (base, streak, rust, top, all))
MSPEC = {
    "wood_barn_red_a": ((132, 42, 33), 0.82, 0.0, (1.2, 1.0, 0.0, 0.4, 0.3)),
    "wood_barn_red_b": ((121, 37, 30), 0.85, 0.0, (1.2, 1.0, 0.0, 0.4, 0.32)),
    "wood_barn_red_c": ((143, 52, 40), 0.80, 0.0, (1.2, 1.0, 0.0, 0.4, 0.26)),
    "paint_trim_white": ((214, 208, 194), 0.6, 0.0, (1.0, 0.8, 0.0, 0.3, 0.22)),
    "metal_roof_galv_a": ((118, 122, 122), 0.5, 0.65, (0.0, 0.7, 0.7, 0.55, 0.2)),
    "metal_roof_galv_b": ((106, 110, 111), 0.55, 0.65, (0.0, 0.7, 0.8, 0.55, 0.22)),
    "metal_track_steel": ((70, 70, 72), 0.5, 0.8, (0.2, 0.4, 0.8, 0.2, 0.2)),
    "concrete_plinth": ((150, 146, 138), 0.92, 0.0, (1.0, 0.5, 0.0, 0.3, 0.2)),
    "concrete_silo": ((168, 163, 152), 0.9, 0.0, (1.0, 1.2, 0.0, 0.3, 0.28)),
    "metal_silo_dome": ((138, 142, 142), 0.58, 0.6, (0.0, 0.7, 0.6, 0.5, 0.2)),
    "metal_silo_hoop": ((66, 64, 62), 0.6, 0.7, (0.3, 0.3, 0.9, 0.2, 0.2)),
    "glass_barn": ((38, 44, 48), 0.15, 0.0, (0.3, 0.5, 0.0, 0.0, 0.25)),
    "metal_lamp_green": ((40, 74, 58), 0.4, 0.5, (0.0, 0.3, 0.5, 0.3, 0.1)),
    "plain_bulb": ((240, 232, 210), 0.3, 0.0, (0.0, 0.0, 0.0, 0.0, 0.0)),
    "plain_hay_a": ((196, 168, 104), 0.95, 0.0, (0.6, 0.3, 0.0, 0.5, 0.1)),
    "plain_hay_b": ((160, 142, 104), 0.95, 0.0, (0.7, 0.3, 0.0, 0.6, 0.15)),
    "wood_fence_a": ((128, 120, 108), 0.9, 0.0, (1.0, 0.7, 0.0, 0.5, 0.32)),
    "wood_fence_b": ((112, 104, 94), 0.9, 0.0, (1.0, 0.7, 0.0, 0.5, 0.32)),
    "wood_fence_c": ((140, 132, 118), 0.9, 0.0, (1.0, 0.7, 0.0, 0.5, 0.32)),
    "metal_gate_galv": ((150, 152, 150), 0.45, 0.75, (0.4, 0.3, 0.6, 0.2, 0.1)),
    "wood_pole": ((92, 76, 60), 0.9, 0.0, (0.8, 0.4, 0.0, 0.2, 0.15)),
    "plain_insulator": ((150, 160, 150), 0.25, 0.0, (0.0, 0.2, 0.0, 0.1, 0.05)),
    "metal_wire": ((60, 58, 56), 0.5, 0.8, (0.0, 0.0, 0.0, 0.0, 0.0)),
    "metal_transformer": ((126, 130, 126), 0.5, 0.6, (0.1, 0.4, 0.5, 0.2, 0.1)),
    # houses
    "paint_siding_white": ((222, 218, 206), 0.7, 0.0, (1.1, 0.9, 0.0, 0.3, 0.2)),
    "paint_siding_blue": ((156, 173, 181), 0.7, 0.0, (1.1, 0.9, 0.0, 0.3, 0.2)),
    "paint_siding_tan": ((198, 179, 140), 0.72, 0.0, (1.1, 0.9, 0.0, 0.3, 0.2)),
    "block_foundation": ((128, 124, 118), 0.92, 0.0, (1.0, 0.5, 0.0, 0.3, 0.2)),
    "block_brick": ((132, 66, 50), 0.88, 0.0, (0.4, 0.6, 0.0, 0.3, 0.15)),
    "asphalt_shingle_charcoal_a": ((66, 64, 62), 0.9, 0.0, (0.0, 0.2, 0.0, 0.6, 0.12)),
    "asphalt_shingle_charcoal_b": ((76, 73, 70), 0.9, 0.0, (0.0, 0.2, 0.0, 0.6, 0.12)),
    "asphalt_shingle_charcoal_c": ((58, 57, 56), 0.9, 0.0, (0.0, 0.2, 0.0, 0.6, 0.12)),
    "asphalt_shingle_brown_a": ((96, 76, 60), 0.9, 0.0, (0.0, 0.2, 0.0, 0.6, 0.12)),
    "asphalt_shingle_brown_b": ((106, 86, 68), 0.9, 0.0, (0.0, 0.2, 0.0, 0.6, 0.12)),
    "asphalt_shingle_brown_c": ((86, 70, 58), 0.9, 0.0, (0.0, 0.2, 0.0, 0.6, 0.12)),
    "metal_roof_green": ((54, 78, 66), 0.45, 0.55, (0.0, 0.5, 0.5, 0.4, 0.12)),
    "metal_roof_green_b": ((48, 70, 60), 0.5, 0.55, (0.0, 0.5, 0.5, 0.4, 0.12)),
    "metal_gutter": ((206, 202, 192), 0.45, 0.4, (0.0, 0.6, 0.3, 0.3, 0.12)),
    "glass_window": ((44, 52, 60), 0.08, 0.0, (0.0, 0.5, 0.0, 0.0, 0.2)),
    "paint_door_red": ((122, 36, 34), 0.5, 0.0, (0.5, 0.3, 0.0, 0.0, 0.1)),
    "paint_door_green": ((44, 74, 56), 0.5, 0.0, (0.5, 0.3, 0.0, 0.0, 0.1)),
    "paint_door_navy": ((40, 52, 80), 0.5, 0.0, (0.5, 0.3, 0.0, 0.0, 0.1)),
    "paint_shutter_green": ((46, 70, 54), 0.6, 0.0, (0.3, 0.5, 0.0, 0.0, 0.12)),
    "wood_deck": ((132, 112, 90), 0.85, 0.0, (0.6, 0.3, 0.0, 0.6, 0.18)),
    "paint_ceiling_blue": ((178, 200, 204), 0.7, 0.0, (0.0, 0.0, 0.0, 0.0, 0.1)),
    "metal_mailbox": ((60, 62, 64), 0.4, 0.6, (0.2, 0.3, 0.5, 0.2, 0.1)),
    "paint_flag_red": ((170, 40, 34), 0.6, 0.0, (0.0, 0.0, 0.0, 0.0, 0.1)),
    "paint_propane": ((220, 220, 214), 0.4, 0.2, (0.5, 0.4, 0.3, 0.2, 0.1)),
    "paint_shed_red": ((128, 44, 36), 0.8, 0.0, (1.0, 0.8, 0.0, 0.3, 0.18)),
    # shelter
    "wood_timber": ((112, 82, 56), 0.85, 0.0, (0.8, 0.5, 0.0, 0.3, 0.16)),
    "wood_table": ((128, 100, 72), 0.85, 0.0, (0.4, 0.3, 0.0, 0.6, 0.18)),
    "metal_roof_shelter": ((47, 74, 58), 0.5, 0.5, (0.0, 0.5, 0.5, 0.4, 0.12)),
    "concrete_slab": ((156, 152, 144), 0.92, 0.0, (0.6, 0.0, 0.0, 0.6, 0.2)),
    "paint_drum_green": ((44, 84, 58), 0.5, 0.3, (0.5, 0.3, 0.6, 0.2, 0.12)),
    "metal_grill": ((40, 40, 42), 0.6, 0.6, (0.3, 0.3, 0.8, 0.2, 0.15)),
    # fair
    "fabric_white": ((232, 228, 216), 0.85, 0.0, (0.6, 0.5, 0.0, 0.5, 0.12)),
    "fabric_red": ((178, 44, 38), 0.85, 0.0, (0.6, 0.5, 0.0, 0.5, 0.12)),
    "fabric_blue": ((40, 88, 160), 0.85, 0.0, (0.6, 0.5, 0.0, 0.5, 0.12)),
    "fabric_yellow": ((222, 176, 46), 0.85, 0.0, (0.6, 0.5, 0.0, 0.5, 0.12)),
    "fabric_green": ((46, 126, 74), 0.85, 0.0, (0.6, 0.5, 0.0, 0.5, 0.12)),
    "metal_pole_alu": ((176, 178, 180), 0.35, 0.85, (0.3, 0.2, 0.2, 0.1, 0.08)),
    "plain_rope": ((196, 190, 172), 0.9, 0.0, (0.0, 0.0, 0.0, 0.0, 0.1)),
    "paint_stall_yellow": ((214, 172, 64), 0.7, 0.0, (0.8, 0.6, 0.0, 0.3, 0.14)),
    "paint_stall_blue": ((60, 104, 160), 0.7, 0.0, (0.8, 0.6, 0.0, 0.3, 0.14)),
    "paint_stall_white": ((226, 222, 210), 0.7, 0.0, (0.8, 0.6, 0.0, 0.3, 0.14)),
    "wood_plywood_dark": ((84, 66, 50), 0.85, 0.0, (0.3, 0.2, 0.0, 0.2, 0.1)),
    "paint_wheel_white": ((222, 222, 216), 0.45, 0.2, (0.3, 0.6, 0.5, 0.2, 0.1)),
    "paint_wheel_red": ((180, 46, 40), 0.45, 0.2, (0.3, 0.5, 0.5, 0.2, 0.1)),
    "paint_car_yellow": ((226, 180, 44), 0.4, 0.1, (0.2, 0.4, 0.2, 0.2, 0.08)),
    "paint_car_blue": ((44, 104, 176), 0.4, 0.1, (0.2, 0.4, 0.2, 0.2, 0.08)),
    "paint_car_green": ((50, 140, 80), 0.4, 0.1, (0.2, 0.4, 0.2, 0.2, 0.08)),
    "paint_car_red": ((186, 44, 40), 0.4, 0.1, (0.2, 0.4, 0.2, 0.2, 0.08)),
    "metal_deck_plate": ((112, 114, 114), 0.55, 0.7, (0.6, 0.0, 0.6, 0.5, 0.15)),
    "paint_fence_white": ((220, 216, 204), 0.7, 0.0, (0.9, 0.5, 0.0, 0.2, 0.14)),
    "fabric_flag_blue": ((40, 70, 150), 0.8, 0.0, (0.0, 0.0, 0.0, 0.0, 0.05)),
    "fabric_flag_yellow": ((226, 190, 50), 0.8, 0.0, (0.0, 0.0, 0.0, 0.0, 0.05)),
    "fabric_flag_red": ((190, 40, 36), 0.8, 0.0, (0.0, 0.0, 0.0, 0.0, 0.05)),
    "fabric_flag_green": ((40, 130, 70), 0.8, 0.0, (0.0, 0.0, 0.0, 0.0, 0.05)),
    "plain_cable": ((40, 40, 40), 0.6, 0.0, (0.0, 0.0, 0.0, 0.0, 0.0)),
    "plain_crate": ((150, 120, 84), 0.85, 0.0, (0.3, 0.2, 0.0, 0.3, 0.1)),
    "plain_table_white": ((224, 224, 220), 0.5, 0.0, (0.2, 0.0, 0.0, 0.3, 0.08)),
    # cars
    "paint_car_sedan": ((31, 95, 176), 0.28, 0.45, (0.4, 0.2, 0.0, 0.2, 0.06)),
    "paint_car_pickup": ((184, 184, 180), 0.3, 0.55, (0.5, 0.2, 0.0, 0.2, 0.08)),
    "glass_car": ((34, 40, 46), 0.05, 0.0, (0.0, 0.2, 0.0, 0.2, 0.05)),
    "glass_headlight": ((210, 214, 216), 0.08, 0.1, (0.1, 0.0, 0.0, 0.0, 0.05)),
    "glass_taillight": ((150, 32, 32), 0.15, 0.0, (0.1, 0.0, 0.0, 0.0, 0.05)),
    "glass_indicator": ((214, 128, 40), 0.15, 0.0, (0.1, 0.0, 0.0, 0.0, 0.05)),
    "rubber_tyre": ((36, 36, 38), 0.85, 0.0, (0.8, 0.0, 0.0, 0.0, 0.2)),
    "rubber_trim": ((40, 40, 42), 0.6, 0.0, (0.4, 0.0, 0.0, 0.0, 0.1)),
    "metal_rim": ((178, 180, 182), 0.3, 0.9, (0.7, 0.0, 0.0, 0.0, 0.15)),
    "metal_chrome": ((210, 212, 214), 0.12, 1.0, (0.2, 0.0, 0.0, 0.0, 0.05)),
    "plain_plate": ((222, 222, 210), 0.5, 0.0, (0.2, 0.0, 0.0, 0.0, 0.08)),
    "plain_underbody": ((34, 34, 34), 0.9, 0.0, (0.6, 0.0, 0.0, 0.0, 0.2)),
    # tower
    "paint_tower": ((226, 224, 218), 0.55, 0.3, (0.0, 0.4, 0.5, 0.0, 0.1)),
    "metal_tower_steel": ((128, 130, 132), 0.5, 0.8, (0.0, 0.3, 0.6, 0.0, 0.1)),
    "plain_antenna": ((214, 214, 210), 0.5, 0.0, (0.0, 0.3, 0.0, 0.0, 0.08)),
    "glass_beacon_red": ((170, 36, 30), 0.2, 0.0, (0.0, 0.0, 0.0, 0.0, 0.05)),
    # hard case
    "paint_case_yellow": ((216, 168, 44), 0.42, 0.0, (0.3, 0.0, 0.0, 0.3, 0.08)),
    "plain_case_black": ((34, 34, 36), 0.55, 0.0, (0.2, 0.0, 0.0, 0.2, 0.08)),
    "plain_foam": ((52, 52, 54), 0.98, 0.0, (0.0, 0.0, 0.0, 0.2, 0.08)),
    "metal_case_pin": ((160, 162, 164), 0.3, 0.9, (0.0, 0.0, 0.3, 0.0, 0.05)),
}
# skin and clothes for the people (person specific so the web can instance each mesh with its own look)
PEOPLE_LOOK = [
    dict(skin=(198, 150, 118), top=(52, 90, 150), bottom=(56, 60, 70), shoe=(48, 40, 34), hair=(52, 40, 32)),
    dict(skin=(164, 112, 82), top=(176, 54, 50), bottom=(70, 80, 104), shoe=(214, 210, 200), hair=(36, 32, 30)),
    dict(skin=(224, 182, 150), top=(230, 186, 52), bottom=(60, 90, 150), shoe=(190, 60, 50), hair=(150, 110, 60)),
    dict(skin=(120, 82, 60), top=(222, 222, 214), bottom=(110, 92, 70), shoe=(50, 44, 40), hair=(32, 30, 30)),
    dict(skin=(206, 160, 126), top=(60, 120, 76), bottom=(48, 52, 60), shoe=(90, 70, 50), hair=(120, 90, 60)),
    dict(skin=(150, 104, 76), top=(120, 70, 130), bottom=(64, 70, 84), shoe=(222, 222, 216), hair=(40, 34, 30)),
    dict(skin=(214, 168, 136), top=(200, 110, 48), bottom=(160, 140, 110), shoe=(60, 50, 44), hair=(200, 196, 188)),
    dict(skin=(176, 124, 92), top=(70, 70, 74), bottom=(52, 70, 110), shoe=(40, 40, 40), hair=(60, 44, 34)),
]
for i, L in enumerate(PEOPLE_LOOK):
    MSPEC["plain_p%d_skin" % i] = (L["skin"], 0.6, 0.0, (0.0, 0.0, 0.0, 0.0, 0.04))
    MSPEC["fabric_p%d_top" % i] = (L["top"], 0.85, 0.0, (0.1, 0.0, 0.0, 0.1, 0.1))
    MSPEC["fabric_p%d_bottom" % i] = (L["bottom"], 0.88, 0.0, (0.4, 0.0, 0.0, 0.1, 0.12))
    MSPEC["plain_p%d_shoe" % i] = (L["shoe"], 0.6, 0.0, (0.6, 0.0, 0.0, 0.0, 0.15))
    MSPEC["plain_p%d_hair" % i] = (L["hair"], 0.7, 0.0, (0.0, 0.0, 0.0, 0.0, 0.04))

def grime_group():
    """World space procedural grime: dirt at the base, rain streaks running down from the top of the object, rust spots on
    metal, dirt and moss on up facing faces, a light overall weathering. Inputs are weights; output 0..1."""
    if "GRIME" in bpy.data.node_groups: return bpy.data.node_groups["GRIME"]
    g = bpy.data.node_groups.new("GRIME", "ShaderNodeTree")
    for nm in ("base", "streak", "rust", "top", "all"):
        s = g.interface.new_socket(nm, in_out="INPUT", socket_type="NodeSocketFloat"); s.default_value = 0.0
    g.interface.new_socket("fac", in_out="OUTPUT", socket_type="NodeSocketFloat")
    N = g.nodes; L = g.links
    gi = N.new("NodeGroupInput"); go = N.new("NodeGroupOutput")
    geo = N.new("ShaderNodeNewGeometry"); tc = N.new("ShaderNodeTexCoord")
    sep = N.new("ShaderNodeSeparateXYZ"); L.new(geo.outputs["Position"], sep.inputs[0])
    sepn = N.new("ShaderNodeSeparateXYZ"); L.new(geo.outputs["Normal"], sepn.inputs[0])
    sepg = N.new("ShaderNodeSeparateXYZ"); L.new(tc.outputs["Generated"], sepg.inputs[0])
    def noise(scale, detail=4.0, stretch=None, rough=0.55):
        n = N.new("ShaderNodeTexNoise"); n.inputs["Scale"].default_value = scale; n.inputs["Detail"].default_value = detail
        n.inputs["Roughness"].default_value = rough
        if stretch:
            mp = N.new("ShaderNodeMapping"); mp.inputs["Scale"].default_value = stretch
            L.new(geo.outputs["Position"], mp.inputs[0]); L.new(mp.outputs[0], n.inputs["Vector"])
        else: L.new(geo.outputs["Position"], n.inputs["Vector"])
        return n.outputs["Fac"]
    def mr(x, a, b, c=0.0, d=1.0, smooth=True):
        m = N.new("ShaderNodeMapRange"); m.interpolation_type = "SMOOTHSTEP" if smooth else "LINEAR"; m.clamp = True
        L.new(x, m.inputs["Value"]); m.inputs["From Min"].default_value = a; m.inputs["From Max"].default_value = b
        m.inputs["To Min"].default_value = c; m.inputs["To Max"].default_value = d; return m.outputs["Result"]
    def op(o, a, b=None, v=None):
        m = N.new("ShaderNodeMath"); m.operation = o
        if isinstance(a, float) or isinstance(a, int): m.inputs[0].default_value = a
        else: L.new(a, m.inputs[0])
        if b is not None:
            if isinstance(b, float) or isinstance(b, int): m.inputs[1].default_value = b
            else: L.new(b, m.inputs[1])
        return m.outputs[0]
    z = sep.outputs["Z"]
    # dirt at the base: up to about 0.4 to 0.9 m, ragged
    zr = op("SUBTRACT", z, op("MULTIPLY", noise(0.9), 0.55))
    base = op("MULTIPLY", mr(zr, 0.55, -0.25), op("ADD", 0.45, op("MULTIPLY", noise(3.0, 6.0), 0.75)))
    vert = op("SUBTRACT", 1.0, op("ABSOLUTE", sepn.outputs["Z"]))
    # rain streaks: long vertical noise, stronger near the top of the object (under eaves, sills, rims)
    st = mr(noise(1.0, 3.0, (5.0, 5.0, 0.18), 0.6), 0.5, 0.72)
    st = op("MULTIPLY", st, op("MULTIPLY", vert, op("ADD", 0.35, mr(sepg.outputs["Z"], 0.25, 1.0, 0.0, 0.65))))
    # rust spots and runs
    ru = op("MULTIPLY", mr(noise(1.6, 8.0), 0.57, 0.7), op("ADD", 0.5, mr(noise(0.8, 2.0, (3.0, 3.0, 0.3)), 0.45, 0.65, 0.0, 0.8)))
    # dirt, pollen and moss on up facing faces
    up = mr(sepn.outputs["Z"], 0.3, 0.9)
    tp = op("MULTIPLY", up, op("ADD", 0.25, mr(noise(0.45, 5.0), 0.42, 0.68, 0.0, 0.75)))
    al = op("ADD", 0.4, op("MULTIPLY", noise(0.35, 3.0), 0.9))
    acc = op("MULTIPLY", base, gi.outputs["base"])
    acc = op("ADD", acc, op("MULTIPLY", st, gi.outputs["streak"]))
    acc = op("ADD", acc, op("MULTIPLY", ru, gi.outputs["rust"]))
    acc = op("ADD", acc, op("MULTIPLY", tp, gi.outputs["top"]))
    acc = op("ADD", acc, op("MULTIPLY", al, gi.outputs["all"]))
    out = op("MINIMUM", op("MAXIMUM", acc, 0.0), 1.0)
    L.new(out, go.inputs["fac"])
    return g

def make_materials():
    gg = grime_group()
    for name, (col, rough, metal, gr) in MSPEC.items():
        m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree
        b = nt.nodes.get("Principled BSDF")
        b.inputs["Base Color"].default_value = (*srgb(col), 1.0)
        b.inputs["Roughness"].default_value = rough; b.inputs["Metallic"].default_value = metal
        if name.startswith("paint_car") or name.startswith("paint_case"):
            b.inputs["Coat Weight"].default_value = 0.6 if name.startswith("paint_car") else 0.3
            b.inputs["Coat Roughness"].default_value = 0.08 if name.startswith("paint_car") else 0.3
        gn = nt.nodes.new("ShaderNodeGroup"); gn.node_tree = gg; gn.name = "grime"
        for k, v in zip(("base", "streak", "rust", "top", "all"), gr): gn.inputs[k].default_value = float(v)
        m["albedo_srgb"] = list(col)
        MATS[name] = m

# ------------------------------------------------------------------ mesh builder
def Tm(x=0.0, y=0.0, z=0.0):
    M = np.eye(4); M[:3, 3] = (x, y, z); return M
def Rz(a):
    c, s = math.cos(a), math.sin(a); M = np.eye(4); M[0, 0] = c; M[0, 1] = -s; M[1, 0] = s; M[1, 1] = c; return M
def Rx(a):
    c, s = math.cos(a), math.sin(a); M = np.eye(4); M[1, 1] = c; M[1, 2] = -s; M[2, 1] = s; M[2, 2] = c; return M
def Ry(a):
    c, s = math.cos(a), math.sin(a); M = np.eye(4); M[0, 0] = c; M[0, 2] = s; M[2, 0] = -s; M[2, 2] = c; return M
def Sc(x, y=None, z=None):
    M = np.eye(4); M[0, 0] = x; M[1, 1] = x if y is None else y; M[2, 2] = x if z is None else z; return M

def frame(axis):
    """Two unit vectors perpendicular to axis."""
    a = np.array(axis, float); a /= np.linalg.norm(a)
    h = np.array([0, 0, 1.0]) if abs(a[2]) < 0.9 else np.array([1.0, 0, 0])
    u = np.cross(a, h); u /= np.linalg.norm(u); v = np.cross(a, u); return a, u, v

class MB:
    """Collects vertices and faces in local coordinates. Faces carry a material name, a smooth flag and optionally a
    custom metric UV1 (metres) with an island id (for the walls and roofs, unwrapped along their profile)."""
    def __init__(s):
        s.V = []; s.F = []; s.FM = []; s.FS = []; s.UV = {}; s.ISL = {}; s.T = np.eye(4); s.st = []
    def push(s, M): s.st.append(s.T); s.T = s.T @ M
    def pop(s): s.T = s.st.pop()
    def v(s, p):
        q = s.T @ np.array([p[0], p[1], p[2], 1.0]); s.V.append(q[:3].copy()); return len(s.V) - 1
    def f(s, ids, m, smooth=False, uv=None, isl=None, out=None):
        ids = list(ids)
        if out is not None:
            P_ = [s.V[i] for i in ids]; n = np.zeros(3)
            for i in range(len(P_)):
                a, b = P_[i], P_[(i + 1) % len(P_)]
                n += np.array([(a[1] - b[1]) * (a[2] + b[2]), (a[2] - b[2]) * (a[0] + b[0]), (a[0] - b[0]) * (a[1] + b[1])])
            o = s.T[:3, :3] @ np.array(out, float)
            if np.dot(n, o) < 0:
                ids = ids[::-1]
                if uv is not None: uv = uv[::-1]
        s.F.append(ids); s.FM.append(m); s.FS.append(smooth)
        if uv is not None: s.UV[len(s.F) - 1] = [tuple(x) for x in uv]; s.ISL[len(s.F) - 1] = isl
        return len(s.F) - 1
    def quad(s, a, b, c, d, m, out=None, uv=None, isl=None, smooth=False):
        return s.f([s.v(a), s.v(b), s.v(c), s.v(d)], m, smooth, uv, isl, out)
    def box(s, c, size, m, skip="", R=None, out_scale=None):
        """Axis box centre c, size (sx,sy,sz); R optional 4x4 rotation about the centre; skip a string of faces
        to leave out among 'xXyYzZ' (lower case = minus side)."""
        sx, sy, sz = [x / 2 for x in size]
        M = Tm(*c) @ (R if R is not None else np.eye(4)); s.push(M)
        idx = {}
        for i, (dx, dy, dz) in enumerate([(a, b, c_) for a in (-1, 1) for b in (-1, 1) for c_ in (-1, 1)]):
            idx[(dx, dy, dz)] = s.v((dx * sx, dy * sy, dz * sz))
        F = {"X": ([(1, -1, -1), (1, 1, -1), (1, 1, 1), (1, -1, 1)], (1, 0, 0)),
             "x": ([(-1, -1, -1), (-1, -1, 1), (-1, 1, 1), (-1, 1, -1)], (-1, 0, 0)),
             "Y": ([(-1, 1, -1), (-1, 1, 1), (1, 1, 1), (1, 1, -1)], (0, 1, 0)),
             "y": ([(-1, -1, -1), (1, -1, -1), (1, -1, 1), (-1, -1, 1)], (0, -1, 0)),
             "Z": ([(-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)], (0, 0, 1)),
             "z": ([(-1, -1, -1), (-1, 1, -1), (1, 1, -1), (1, -1, -1)], (0, 0, -1))}
        for k, (cs, o) in F.items():
            if k in skip: continue
            s.f([idx[c_] for c_ in cs], m, out=o)
        s.pop()
    def beam(s, p0, p1, w, h, m, up=(0, 0, 1), skip_ends=False):
        """A rectangular member from p0 to p1, width w (sideways) and height h (along up)."""
        p0 = np.array(p0, float); p1 = np.array(p1, float); a = p1 - p0; L = np.linalg.norm(a)
        if L < 1e-6: return
        a /= L; u = np.array(up, float); u = u - a * np.dot(u, a)
        if np.linalg.norm(u) < 1e-6: u = frame(a)[1]
        u /= np.linalg.norm(u); sd = np.cross(u, a)
        R = np.eye(4); R[:3, 0] = a; R[:3, 1] = sd; R[:3, 2] = u
        s.box(tuple((p0 + p1) / 2), (L, w, h), m, skip="xX" if skip_ends else "", R=R)
    def tube(s, p0, p1, r, n, m, caps=False, r1=None, smooth=True):
        p0 = np.array(p0, float); p1 = np.array(p1, float); a, u, v = frame(p1 - p0); r1 = r if r1 is None else r1
        ring0 = []; ring1 = []
        for k in range(n):
            t = 2 * math.pi * (k + 0.5) / n; d = u * math.cos(t) + v * math.sin(t)
            ring0.append(s.v(p0 + d * r)); ring1.append(s.v(p1 + d * r1))
        for k in range(n):
            k2 = (k + 1) % n
            t = 2 * math.pi * (k + 1.0) / n; d = u * math.cos(t) + v * math.sin(t)
            s.f([ring0[k], ring0[k2], ring1[k2], ring1[k]], m, smooth, out=tuple(d))
        if caps:
            s.f(ring1, m, out=tuple(a)); s.f(ring0, m, out=tuple(-a))
    def path(s, pts, r, n, m, closed=False, smooth=True):
        """A tube along a polyline (parallel transported frames)."""
        pts = [np.array(p, float) for p in pts]; N_ = len(pts)
        tang = []
        for i in range(N_):
            if closed: d = pts[(i + 1) % N_] - pts[(i - 1) % N_]
            else: d = pts[min(i + 1, N_ - 1)] - pts[max(i - 1, 0)]
            tang.append(d / np.linalg.norm(d))
        _, u, _ = frame(tang[0]); rings = []
        for i in range(N_):
            t = tang[i]; u = u - t * np.dot(u, t); u /= np.linalg.norm(u); v = np.cross(t, u)
            rings.append([s.v(pts[i] + r * (u * math.cos(2 * math.pi * k / n) + v * math.sin(2 * math.pi * k / n))) for k in range(n)])
        segs = N_ if closed else N_ - 1
        for i in range(segs):
            A_, B_ = rings[i], rings[(i + 1) % N_]
            for k in range(n):
                k2 = (k + 1) % n
                c = (s.V[A_[k]] + s.V[A_[k2]]) / 2 - pts[i]
                s.f([A_[k], A_[k2], B_[k2], B_[k]], m, smooth, out=tuple(np.linalg.inv(s.T[:3, :3]) @ c))
    def revolve(s, prof, n, m, axis_frame=None, closed_top=False, closed_bot=False, smooth=True, mats=None, a0=0.0, a1=2 * math.pi):
        """Revolve a profile [(r, h)] about the local z axis (or axis_frame 4x4). mats: per profile segment material."""
        if axis_frame is not None: s.push(axis_frame)
        full = abs(a1 - a0 - 2 * math.pi) < 1e-6; cols = n if full else n + 1
        R_ = []
        for (r, h) in prof:
            if r < 1e-6:
                c = s.v((0.0, 0.0, h)); R_.append([c] * cols); continue
            ring = []
            for k in range(cols):
                t = a0 + (a1 - a0) * k / n
                ring.append(s.v((r * math.cos(t), r * math.sin(t), h)))
            R_.append(ring)
        for i in range(len(prof) - 1):
            mm = mats[i] if mats else m
            for k in range(n):
                k2 = (k + 1) % cols if full else k + 1
                t = a0 + (a1 - a0) * (k + 0.5) / n
                (r0, h0), (r1, h1) = prof[i], prof[i + 1]
                # outward normal of the profile segment (dh, -dr) rotated
                nr, nh = (h1 - h0), -(r1 - r0)
                out = (nr * math.cos(t), nr * math.sin(t), nh)
                if r0 < 1e-6 and r1 < 1e-6: continue
                q = [R_[i][k], R_[i][k2], R_[i + 1][k2], R_[i + 1][k]]
                if r0 < 1e-6: q = [R_[i][k], R_[i + 1][k2], R_[i + 1][k]]
                elif r1 < 1e-6: q = [R_[i][k], R_[i][k2], R_[i + 1][k]]
                s.f(q, mm, smooth, out=out)
        if closed_top and full and prof[-1][0] > 1e-6: s.f(R_[-1], mats[-1] if mats else m, out=(0, 0, 1))
        if closed_bot and full and prof[0][0] > 1e-6: s.f(R_[0], mats[0] if mats else m, out=(0, 0, -1))
        if axis_frame is not None: s.pop()

def build(mb, name, loc=(0, 0, 0), rot=0.0, coll=None):
    me = bpy.data.meshes.new(name)
    V = np.array(mb.V, float) if mb.V else np.zeros((0, 3))
    me.from_pydata([tuple(v) for v in V], [], mb.F)
    names = sorted(set(mb.FM), key=lambda x: list(MSPEC).index(x) if x in MSPEC else 999)
    for nm in names: me.materials.append(MATS[nm])
    mi = np.array([names.index(x) for x in mb.FM], np.int32)
    me.polygons.foreach_set("material_index", mi)
    me.polygons.foreach_set("use_smooth", np.array(mb.FS, bool))
    me.validate(clean_customdata=False); me.update()
    o = bpy.data.objects.new(name, me); o.location = loc; o.rotation_euler = (0, 0, rot)
    (coll or bpy.context.scene.collection).objects.link(o)
    if mb.UV:   # custom metric UV1, written straight into the UV1 layer (island id kept per face)
        me.uv_layers.new(name="UV0"); lay = me.uv_layers.new(name="UV1")
        uv = np.zeros((len(me.loops), 2), np.float32); isl = {}
        for fi, p in enumerate(me.polygons):
            if fi in mb.UV:
                for k, li in enumerate(p.loop_indices): uv[li] = mb.UV[fi][k]
                isl[fi] = mb.ISL[fi]
        lay.data.foreach_set("uv", uv.ravel())
        o["custom_uv1"] = True
        o["isl"] = json.dumps({str(k): v for k, v in isl.items()})
    return o

def merge_mb(*mbs):
    out = MB()
    for m in mbs:
        off = len(out.V); out.V += m.V
        for i, f in enumerate(m.F):
            out.F.append([x + off for x in f]); out.FM.append(m.FM[i]); out.FS.append(m.FS[i])
            if i in m.UV: out.UV[len(out.F) - 1] = m.UV[i]; out.ISL[len(out.F) - 1] = m.ISL[i]
    return out

# ------------------------------------------------------------------ walls and roofs, unwrapped along their profiles
def _out(W, nt, nd):
    a = np.array(W(nt, nd, 0.0)); b = np.array(W(0.0, 0.0, 0.0)); return tuple(a - b)

def batten_profile(t0, t1, pitch=0.30, bw=0.065, bd=0.025, edge=0.16):
    """Board and batten: boards at d=0, battens bw wide standing bd proud, every pitch metres; returns points and a
    per segment tag ('b' board, 'n' batten) and the board index."""
    n = int((t1 - t0 - 2 * edge) / pitch) + 1; span = (n - 1) * pitch; c0 = (t0 + t1) / 2 - span / 2
    pts = [(t0, 0.0)]; tags = []; bi = []
    for k in range(n):
        c = c0 + k * pitch
        for p, tg in (((c - bw / 2, 0.0), "b"), ((c - bw / 2, bd), "n"), ((c + bw / 2, bd), "n"), ((c + bw / 2, 0.0), "n")):
            pts.append(p); tags.append(tg); bi.append(k)
    pts.append((t1, 0.0)); tags.append("b"); bi.append(n)
    return pts, tags, bi

def arclen(pts):
    s = [0.0]
    for i in range(1, len(pts)): s.append(s[-1] + math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]))
    return s

def batten_wall(mb, W, t0, t1, z0, ztop, mats, isl, flat=False, apex=None, rng=None, openings=(), full=None):
    """Board and batten wall from t0 to t1 (UV1 u = arc length along the profile, v = z). openings: holes (ta, tb, za, zb)
    left for doors and windows, whose own frames close them. full: (t0, t1) of the layout the arc length is counted on."""
    ft0, ft1 = full or (t0, t1)
    pts, tags, bi = batten_profile(ft0, ft1); s = arclen(pts); S = s[-1]
    cuts = sorted(set([t0, t1] + ([apex] if apex is not None else []) + [o[0] for o in openings] + [o[1] for o in openings]))
    def split(P, tg, b):
        for c in cuts:
            for i in range(len(P) - 1):
                if P[i][0] < c - 1e-9 < P[i + 1][0] - 2e-9 and abs(P[i][1] - P[i + 1][1]) < 1e-9:
                    P.insert(i + 1, (c, P[i][1])); tg.insert(i, tg[i]); b.insert(i, b[i]); break
        return P, tg, b
    if flat:
        P = sorted(set([(ft0, 0.0), (ft1, 0.0)] + [(c, 0.0) for c in cuts])); u = [(p[0] - ft0) / (ft1 - ft0) * S for p in P]; M = [mats[0]] * (len(P) - 1)
    else:
        pts, tags, bi = split(pts, tags, bi); s = arclen(pts)
        P = pts; u = s
        pick = rng.integers(0, len(mats), size=max(bi) + 2)
        M = [mats[pick[bi[i]]] for i in range(len(P) - 1)]
    for i in range(len(P) - 1):
        (ta, da), (tb, db) = P[i], P[i + 1]
        tm = (ta + tb) / 2
        if tm < t0 or tm > t1: continue
        za, zb = ztop(ta), ztop(tb)
        if za - z0 < 0.02 and zb - z0 < 0.02: continue
        holes = sorted([(o[2], o[3]) for o in openings if o[0] - 1e-6 <= ta and tb <= o[1] + 1e-6])
        iv = []; lo = z0
        for (ha, hb) in holes: iv.append((lo, ha)); lo = hb
        iv.append((lo, None))
        for (ya, yb) in iv:
            ta_top = za if yb is None else yb; tb_top = zb if yb is None else yb
            if ta_top - ya < 1e-4 and tb_top - ya < 1e-4: continue
            mb.quad(W(ta, da, ya), W(tb, db, ya), W(tb, db, tb_top), W(ta, da, ta_top), M[i],
                    out=_out(W, -(db - da), (tb - ta)), uv=[(u[i], ya), (u[i + 1], ya), (u[i + 1], tb_top), (u[i], ta_top)], isl=isl)
    return S

LAP_E, LAP_LIP = 0.18, 0.016
def lap_wall(mb, W, t0, t1, z0, ztop_max, ext, openings, mat, isl, flat=False):
    """Lap siding courses from z0 up to ztop_max. ext(z) -> (ta, tb) allowed t range at height z (gable ends).
    openings: [(tc, w, z0, z1)] already snapped to the course grid."""
    e, lip = LAP_E, LAP_LIP; face = math.hypot(e, lip); per = face + lip
    nC = int(math.ceil((ztop_max - z0) / e - 1e-6))
    vz = lambda z: (z - z0) / e * per + lip
    if flat:
        B = sorted(set([z0 + k * e for k in range(0, nC + 1, 3)] + [ztop_max] + [o[2] for o in openings] + [o[3] for o in openings]))
        B = [b for b in B if z0 - 1e-6 <= b <= ztop_max + 1e-6]
    else: B = [z0 + k * e for k in range(nC)] + [ztop_max]
    for k in range(len(B) - 1):
        zb, zt = B[k], min(B[k + 1], ztop_max)
        if zt - zb < 1e-4: continue
        a0, a1 = ext(zb); c0, c1 = ext(zt)
        if a1 - a0 < 0.05: continue
        cuts = sorted([(o[0] - o[1] / 2 - 0.1, o[0] + o[1] / 2 + 0.1) for o in openings if o[2] < zt - 1e-4 and o[3] > zb + 1e-4])
        iv = []; cur = None
        lo_b, lo_t = a0, c0
        for (x0, x1) in cuts:
            iv.append(((lo_b, lo_t), (x0, x0))); lo_b = lo_t = x1
        iv.append(((lo_b, lo_t), (a1, c1)))
        for (lb, lt), (rb, rt) in iv:
            if rb - lb < 0.02 or rt - lt < 0.0: continue
            if flat:
                d = 0.012
                mb.quad(W(lb, d, zb), W(rb, d, zb), W(rt, d, zt), W(lt, d, zt), mat, out=_out(W, 0, 1),
                        uv=[(lb, vz(zb)), (rb, vz(zb)), (rt, vz(zt)), (lt, vz(zt))], isl=isl)
            else:
                v0 = k * per; v1 = v0 + lip; v2 = v1 + face * (zt - zb) / e
                # lip (faces down), then the board face
                if k > 0:
                    ids = [mb.v(W(lb, 0.003, zb)), mb.v(W(rb, 0.003, zb)), mb.v(W(rb, 0.019, zb)), mb.v(W(lb, 0.019, zb))]
                    mb.f(ids, mat, uv=[(lb, v0), (rb, v0), (rb, v1), (lb, v1)], isl=isl, out=(0, 0, -1))
                dt = 0.003 + 0.016 * (1 - (zt - zb) / e)
                mb.quad(W(lb, 0.019, zb), W(rb, 0.019, zb), W(rt, dt, zt), W(lt, dt, zt), mat, out=_out(W, 0, 1),
                        uv=[(lb, v1), (rb, v1), (rt, v2), (lt, v2)], isl=isl)

def snap_open(o, z0):
    tc, w, a, b = o; e = LAP_E
    return (tc, w, z0 + round((a - z0) / e) * e, z0 + round((b - z0) / e) * e)

def gable_roof(mb, tr, xh, yh, wall, ridge, over, rake, thick, kind, mats, isl, flat=False, rng=None, underside="overhang",
               pitch=0.45, under_mat=None):
    """Two slopes, ridge along x at height ridge (top surface), passing through height wall at |y| = yh. Atlas surfaces into
    mb (custom UV), trims (ridge cap, rakes, fascia) into tr. kind: seam | shingle | plain."""
    tana = (ridge - wall) / yh; al = math.atan(tana); ca, sa = math.cos(al), math.sin(al)
    L = (yh + over) / ca; x0, x1 = -xh - rake, xh + rake
    for s in (-1, 1):
        nrm = np.array([0, s * sa, ca])
        R = lambda x, w, h, s=s: (x, s * w * ca + h * s * sa, ridge - w * sa + h * ca)
        side = "N" if s > 0 else "S"
        if kind == "seam":
            P = [(x0, 0.0)]; tg = []
            n = int((x1 - x0) / pitch); c0 = (x0 + x1) / 2 - (n - 1) * pitch / 2; pk = rng.integers(0, len(mats), n + 1)
            for k in range(n):
                c = c0 + k * pitch
                for p in ((c - 0.016, 0.0), (c - 0.009, 0.042), (c + 0.009, 0.042), (c + 0.016, 0.0)):
                    P.append(p); tg.append(k)
            P.append((x1, 0.0)); tg.append(n); sP = arclen(P)
            if flat: P = [(x0, 0.0), (x1, 0.0)]; tg = [0]; sP = [0.0, sP[-1]]
            for i in range(len(P) - 1):
                (xa, ha), (xb, hb) = P[i], P[i + 1]
                m = mats[0] if flat else mats[pk[tg[i]] if tg[i] < len(pk) else 0]
                # outward normal in the (x, h) profile plane is (-dh, dx)
                o = (-(hb - ha), 0.0, (xb - xa)); out = (o[0], s * sa * o[2], ca * o[2])
                ids = [mb.v(R(xa, 0.0, ha)), mb.v(R(xb, 0.0, hb)), mb.v(R(xb, L, hb)), mb.v(R(xa, L, ha))]
                mb.f(ids, m, uv=[(sP[i], 0.0), (sP[i + 1], 0.0), (sP[i + 1], L), (sP[i], L)], isl=isl + side, out=out)
        elif kind == "shingle":
            e = 0.145; nC = int(math.ceil(L / e)); per = math.hypot(e, 0.012) + 0.012
            for k in range(nC):
                wa, wb = k * e, min((k + 1) * e, L)
                if flat and k % 4: continue
                if flat: wb = min((k + 4) * e, L)
                va = (wa / e) * per; vb = (wb / e) * per
                if flat:
                    mb.quad(R(x0, wa, 0.006), R(x1, wa, 0.006), R(x1, wb, 0.006), R(x0, wb, 0.006), mats[0], out=tuple(nrm),
                            uv=[(0, va), (x1 - x0, va), (x1 - x0, vb), (0, vb)], isl=isl + side)
                    continue
                cuts = [x0]
                while cuts[-1] < x1 - 0.6: cuts.append(min(x1, cuts[-1] + float(rng.uniform(0.9, 2.4))))
                if cuts[-1] < x1: cuts[-1] = x1
                for j in range(len(cuts) - 1):
                    xa, xb = cuts[j] - x0, cuts[j + 1] - x0; m = mats[int(rng.integers(0, len(mats)))]
                    ua, ub = xa, xb
                    mb.quad(R(cuts[j], wa, 0.0), R(cuts[j + 1], wa, 0.0), R(cuts[j + 1], wb, 0.012), R(cuts[j], wb, 0.012), m,
                            out=tuple(nrm), uv=[(ua, va), (ub, va), (ub, vb - 0.012), (ua, vb - 0.012)], isl=isl + side)
                    if wb < L - 1e-6:
                        mb.quad(R(cuts[j], wb, 0.012), R(cuts[j + 1], wb, 0.012), R(cuts[j + 1], wb, 0.0), R(cuts[j], wb, 0.0), m,
                                out=(0, s * ca, -sa), uv=[(ua, vb - 0.012), (ub, vb - 0.012), (ub, vb), (ua, vb)], isl=isl + side)
        else:
            mb.quad(R(x0, 0, 0), R(x1, 0, 0), R(x1, L, 0), R(x0, L, 0), mats[0], out=tuple(nrm),
                    uv=[(0, 0), (x1 - x0, 0), (x1 - x0, L), (0, L)], isl=isl + side)
        # underside: only the overhangs (a closed building), or all of it (an open shelter)
        um = under_mat or mats[0]
        Rb = lambda x, w, s=s: R(x, w, -thick)
        if underside == "full":
            mb.quad(Rb(x0, 0), Rb(x1, 0), Rb(x1, L), Rb(x0, L), um, out=tuple(-nrm), uv=[(0, 0), (x1 - x0, 0), (x1 - x0, L), (0, L)], isl=isl + side + "u")
        else:
            ww = yh / ca
            mb.quad(Rb(x0, ww), Rb(x1, ww), Rb(x1, L), Rb(x0, L), um, out=tuple(-nrm), uv=[(0, ww), (x1 - x0, ww), (x1 - x0, L), (0, L)], isl=isl + side + "e")
            for g, (xa, xb) in (("a", (x0, -xh)), ("b", (xh, x1))):
                mb.quad(Rb(xa, 0), Rb(xb, 0), Rb(xb, ww), Rb(xa, ww), um, out=tuple(-nrm), uv=[(xa, 0), (xb, 0), (xb, ww), (xa, ww)], isl=isl + side + "r" + g)
        # trims: fascia board along the eave and rake boards along both gable edges
        if tr is not None:
            fz = 0.05 if kind != "seam" else 0.0
            tr.push(np.eye(4))
            e0 = np.array(R(x0, L, -thick)); e1 = np.array(R(x1, L, -thick))
            mid = (e0 + e1) / 2 + nrm * (thick / 2 + 0.01) + np.array([0, s, 0]) * 0.02
            tr.beam(e0 + nrm * (thick / 2) + np.array([0, s * 0.02, 0]), e1 + nrm * (thick / 2) + np.array([0, s * 0.02, 0]), 0.035, thick + 0.08, mats[0] if kind == "seam" else "paint_trim_white", up=tuple(nrm))
            for xe in (x0, x1):
                a = np.array(R(xe, 0, -thick / 2 + 0.02)); b = np.array(R(xe, L, -thick / 2 + 0.02))
                off = np.array([np.sign(xe) * 0.018, 0, 0])
                tr.beam(a + off, b + off, 0.035, thick + 0.1, mats[0] if kind == "seam" else "paint_trim_white", up=tuple(nrm))
            tr.pop()
    if tr is not None:   # ridge cap
        cw = 0.24 if kind == "seam" else 0.16
        for s in (-1, 1):
            R = lambda x, w, h, s=s: (x, s * w * ca + h * s * sa, ridge - w * sa + h * ca)
            hh = 0.06 if kind == "seam" else 0.03
            a = [R(x0 - 0.01, 0, hh), R(x1 + 0.01, 0, hh), R(x1 + 0.01, cw, hh * 0.4), R(x0 - 0.01, cw, hh * 0.4)]
            tr.quad(*a, mats[0], out=(0, s * sa, ca))
            tr.quad(R(x0 - 0.01, cw, hh * 0.4), R(x1 + 0.01, cw, hh * 0.4), R(x1 + 0.01, cw, -0.01), R(x0 - 0.01, cw, -0.01), mats[0], out=(0, s * ca, -sa))
        for xe, sx in ((x0 - 0.01, -1), (x1 + 0.01, 1)):
            R1 = lambda w, h, s: (xe, s * w * ca + h * s * sa, ridge - w * sa + h * ca)
            hh = 0.06 if kind == "seam" else 0.03
            tr.f([tr.v(R1(0, hh, 1)), tr.v(R1(cw, hh * 0.4, 1)), tr.v(R1(cw, -0.01, 1)), tr.v(R1(cw, -0.01, -1)), tr.v(R1(cw, hh * 0.4, -1))], mats[0], out=(sx, 0, 0))
    return dict(tana=tana, ca=ca, sa=sa, L=L)

# ------------------------------------------------------------------ windows and doors
def window_overlay(tr, W, tc, w, z0, z1, d0, frame_mat, glass_mat, panes=(2, 2), sill=True):
    """A window laid over a wall surface at depth d0: casing boards, sill, sash bars and glass."""
    cw = 0.11; t0, t1 = tc - w / 2, tc + w / 2
    def bx(ta, tb, za, zb, da, db, m):
        cs = [W(ta, da, za), W(tb, da, za), W(tb, da, zb), W(ta, da, zb), W(ta, db, za), W(tb, db, za), W(tb, db, zb), W(ta, db, zb)]
        ids = [tr.v(c) for c in cs]
        tr.f([ids[4], ids[5], ids[6], ids[7]], m, out=_out(W, 0, 1))
        tr.f([ids[0], ids[4], ids[7], ids[3]], m, out=_out(W, -1, 0))
        tr.f([ids[1], ids[2], ids[6], ids[5]], m, out=_out(W, 1, 0))
        tr.f([ids[3], ids[7], ids[6], ids[2]], m, out=(0, 0, 1))
        tr.f([ids[0], ids[1], ids[5], ids[4]], m, out=(0, 0, -1))
    if glass_mat:
        g = [tr.v(W(t0, d0 + 0.004, z0)), tr.v(W(t1, d0 + 0.004, z0)), tr.v(W(t1, d0 + 0.004, z1)), tr.v(W(t0, d0 + 0.004, z1))]
        tr.f(g, glass_mat, out=_out(W, 0, 1))
    bx(t0 - cw, t0, z0 - 0.02, z1 + 0.02, d0, d0 + 0.03, frame_mat); bx(t1, t1 + cw, z0 - 0.02, z1 + 0.02, d0, d0 + 0.03, frame_mat)
    bx(t0 - cw - 0.02, t1 + cw + 0.02, z1 + 0.02, z1 + 0.16, d0, d0 + 0.035, frame_mat)
    if sill: bx(t0 - cw - 0.04, t1 + cw + 0.04, z0 - 0.07, z0 - 0.02, d0, d0 + 0.07, frame_mat)
    else: bx(t0 - cw, t1 + cw, z0 - 0.09, z0 - 0.02, d0, d0 + 0.03, frame_mat)
    nx, nz = panes
    for k in range(1, nx):
        tk = t0 + w * k / nx; bx(tk - 0.018, tk + 0.018, z0, z1, d0, d0 + 0.02, frame_mat)
    for k in range(1, nz):
        zk = z0 + (z1 - z0) * k / nz; bx(t0, t1, zk - 0.022, zk + 0.022, d0, d0 + 0.022, frame_mat)

def window_inset(tr, W, tc, w, z0, z1, frame_mat, glass_mat, sash_mat=None, depth=0.11, double_hung=True, shutters=None, barn=False):
    """A window in a wall hole: casing over the siding, reveal into the hole, two sashes and glass, a sill."""
    sash_mat = sash_mat or frame_mat; t0, t1 = tc - w / 2, tc + w / 2; cw = 0.1
    def bx(ta, tb, za, zb, da, db, m, skip=""):
        cs = [W(ta, da, za), W(tb, da, za), W(tb, da, zb), W(ta, da, zb), W(ta, db, za), W(tb, db, za), W(tb, db, zb), W(ta, db, zb)]
        ids = [tr.v(c) for c in cs]
        tr.f([ids[4], ids[5], ids[6], ids[7]], m, out=_out(W, 0, 1))
        if "l" not in skip: tr.f([ids[0], ids[4], ids[7], ids[3]], m, out=_out(W, -1, 0))
        if "r" not in skip: tr.f([ids[1], ids[2], ids[6], ids[5]], m, out=_out(W, 1, 0))
        if "t" not in skip: tr.f([ids[3], ids[7], ids[6], ids[2]], m, out=(0, 0, 1))
        if "b" not in skip: tr.f([ids[0], ids[1], ids[5], ids[4]], m, out=(0, 0, -1))
    # reveal (the jambs, head and stool inside the hole)
    D = -depth
    for (a, b, o) in (((t0, z0), (t0, z1), (1, 0)), ((t1, z1), (t1, z0), (-1, 0))):
        tr.quad(W(a[0], 0.02, a[1]), W(b[0], 0.02, b[1]), W(b[0], D, b[1]), W(a[0], D, a[1]), frame_mat, out=_out(W, o[0], 0))
    tr.quad(W(t0, 0.02, z1), W(t1, 0.02, z1), W(t1, D, z1), W(t0, D, z1), frame_mat, out=(0, 0, -1))
    tr.quad(W(t0, 0.02, z0), W(t1, 0.02, z0), W(t1, D, z0), W(t0, D, z0), frame_mat, out=(0, 0, 1))
    g = [tr.v(W(t0, D + 0.03, z0)), tr.v(W(t1, D + 0.03, z0)), tr.v(W(t1, D + 0.03, z1)), tr.v(W(t0, D + 0.03, z1))]
    tr.f(g, glass_mat, out=_out(W, 0, 1))
    sw = 0.05
    if barn and double_hung:
        zm = (z0 + z1) / 2
        bx(t0, t1, zm - 0.022, zm + 0.022, D + 0.03, D + 0.06, sash_mat); bx(tc - 0.022, tc + 0.022, z0, z1, D + 0.03, D + 0.06, sash_mat)
        bx(t0, t0 + sw, z0, z1, D + 0.03, D + 0.06, sash_mat); bx(t1 - sw, t1, z0, z1, D + 0.03, D + 0.06, sash_mat)
        bx(t0, t1, z1 - sw, z1, D + 0.03, D + 0.06, sash_mat); bx(t0, t1, z0, z0 + sw, D + 0.03, D + 0.06, sash_mat)
    elif double_hung:
        zm = (z0 + z1) / 2
        bx(t0, t1, zm - 0.03, zm + 0.03, D + 0.03, D + 0.075, sash_mat)
        bx(t0, t0 + sw, z0, z1, D + 0.03, D + 0.06, sash_mat); bx(t1 - sw, t1, z0, z1, D + 0.03, D + 0.06, sash_mat)
        bx(t0, t1, z1 - sw, z1, D + 0.03, D + 0.06, sash_mat); bx(t0, t1, z0, z0 + 0.07, D + 0.03, D + 0.06, sash_mat)
        bx(tc - 0.013, tc + 0.013, z0, z1, D + 0.03, D + 0.05, sash_mat)
    # casing on the wall face, the sill below, a drip cap above
    bx(t0 - cw, t0 + 0.01, z0 - 0.02, z1 + 0.02, 0.0, 0.035, frame_mat, skip="")
    bx(t1 - 0.01, t1 + cw, z0 - 0.02, z1 + 0.02, 0.0, 0.035, frame_mat)
    bx(t0 - cw - 0.03, t1 + cw + 0.03, z1 + 0.01, z1 + 0.15, 0.0, 0.04, frame_mat)
    bx(t0 - cw - 0.05, t1 + cw + 0.05, z1 + 0.15, z1 + 0.18, 0.0, 0.07, frame_mat)
    bx(t0 - cw - 0.04, t1 + cw + 0.04, z0 - 0.06, z0 - 0.0, -0.04, 0.075, frame_mat)
    if shutters:
        for (a, b) in ((t0 - cw - 0.42, t0 - cw - 0.02), (t1 + cw + 0.02, t1 + cw + 0.42)):
            bx(a, b, z0 - 0.02, z1 + 0.02, 0.0, 0.03, shutters)
            for k in range(1, 9):
                zk = z0 + (z1 - z0) * k / 9; bx(a + 0.03, b - 0.03, zk - 0.012, zk + 0.012, 0.03, 0.04, shutters)

def door_inset(tr, W, tc, w, z0, z1, slab_mat, frame_mat, knob=True, glass_mat=None):
    t0, t1 = tc - w / 2, tc + w / 2; D = -0.08
    def bx(ta, tb, za, zb, da, db, m):
        cs = [W(ta, da, za), W(tb, da, za), W(tb, da, zb), W(ta, da, zb), W(ta, db, za), W(tb, db, za), W(tb, db, zb), W(ta, db, zb)]
        ids = [tr.v(c) for c in cs]
        tr.f([ids[4], ids[5], ids[6], ids[7]], m, out=_out(W, 0, 1))
        tr.f([ids[0], ids[4], ids[7], ids[3]], m, out=_out(W, -1, 0)); tr.f([ids[1], ids[2], ids[6], ids[5]], m, out=_out(W, 1, 0))
        tr.f([ids[3], ids[7], ids[6], ids[2]], m, out=(0, 0, 1)); tr.f([ids[0], ids[1], ids[5], ids[4]], m, out=(0, 0, -1))
    for (a, b, o) in (((t0, z0), (t0, z1), (1, 0)), ((t1, z1), (t1, z0), (-1, 0))):
        tr.quad(W(a[0], 0.02, a[1]), W(b[0], 0.02, b[1]), W(b[0], D, b[1]), W(a[0], D, a[1]), frame_mat, out=_out(W, o[0], 0))
    tr.quad(W(t0, 0.02, z1), W(t1, 0.02, z1), W(t1, D, z1), W(t0, D, z1), frame_mat, out=(0, 0, -1))
    tr.quad(W(t0, D, z0), W(t1, D, z0), W(t1, D, z1), W(t0, D, z1), slab_mat, out=_out(W, 0, 1))
    # panels: two tall above, two short below (a four panel door), or a glass top
    pz = [(z0 + 0.12, z0 + 0.95), (z0 + 1.1, z1 - 0.12)]
    for i, (za, zb) in enumerate(pz):
        for (ta, tb) in ((t0 + 0.1, tc - 0.05), (tc + 0.05, t1 - 0.1)):
            if i == 1 and glass_mat:
                tr.quad(W(ta, D + 0.004, za), W(tb, D + 0.004, za), W(tb, D + 0.004, zb), W(ta, D + 0.004, zb), glass_mat, out=_out(W, 0, 1))
            else: bx(ta + 0.03, tb - 0.03, za + 0.03, zb - 0.03, D, D + 0.018, slab_mat)
    if knob: tr.tube(W(t1 - 0.09, D, z0 + 0.95), W(t1 - 0.09, D + 0.06, z0 + 0.95), 0.028, 8, "metal_chrome", caps=True)
    bx(t0 - 0.11, t0 + 0.01, z0, z1 + 0.02, 0.0, 0.035, frame_mat); bx(t1 - 0.01, t1 + 0.11, z0, z1 + 0.02, 0.0, 0.035, frame_mat)
    bx(t0 - 0.14, t1 + 0.14, z1 + 0.01, z1 + 0.16, 0.0, 0.04, frame_mat); bx(t0 - 0.16, t1 + 0.16, z1 + 0.16, z1 + 0.19, 0.0, 0.07, frame_mat)
    bx(t0 - 0.02, t1 + 0.02, z0 - 0.02, z0 + 0.015, -0.08, 0.06, frame_mat)

# ------------------------------------------------------------------ lights recorded for the night bake (world coordinates)
LAMPS = []
def lamp(name, kind, p, watts, radius=0.05, aim=(0, 0, -1), cone=150.0):
    LAMPS.append(dict(name=name, type=kind, loc=[float(x) for x in p], watts=float(watts), radius=radius, aim=list(aim), cone=cone))

def wloc(origin, rot, p):
    c, s = math.cos(rot), math.sin(rot)
    return (origin[0] + c * p[0] - s * p[1], origin[1] + s * p[0] + c * p[1], p[2])

def gooseneck(tr, base, outdir, shade_mat="metal_lamp_green"):
    """A barn yard light: wall plate, curved arm, enamel shade, bulb. Returns the bulb position."""
    b = np.array(base, float); o = np.array(outdir, float)
    pts = [b + o * 0.02 + np.array([0, 0, 0.0])]
    for k in range(1, 9):
        a = k / 8 * math.pi * 0.62
        pts.append(b + o * (0.02 + 0.45 * math.sin(a)) + np.array([0, 0, 0.42 * (1 - math.cos(a)) * 0.35 + 0.12 * math.sin(a)]))
    end = pts[-1]; pts.append(end + o * 0.12 + np.array([0, 0, -0.06]))
    tr.path(pts, 0.022, 6, shade_mat)
    tr.box(tuple(b + o * 0.01), (0.04 if abs(o[0]) > 0.5 else 0.16, 0.16 if abs(o[0]) > 0.5 else 0.04, 0.22), shade_mat)
    c = pts[-1] + np.array([0, 0, -0.04])
    tr.revolve([(0.012, 0.07), (0.05, 0.06), (0.11, 0.03), (0.19, -0.03), (0.215, -0.06), (0.22, -0.075)], 16, shade_mat, axis_frame=Tm(*c))
    tr.revolve([(0.2, -0.07), (0.18, -0.035), (0.1, 0.02), (0.045, 0.05), (0.01, 0.055)], 16, "paint_trim_white", axis_frame=Tm(*c))
    tr.revolve([(0.0, -0.11), (0.035, -0.1), (0.045, -0.07), (0.03, -0.03), (0.018, 0.0)], 8, "plain_bulb", axis_frame=Tm(*c))
    return tuple(c + np.array([0, 0, -0.09]))

def clip_poly(P, n, c):
    """Keep the part of polygon P (2D) where dot(n, p) >= c."""
    out = []
    for i in range(len(P)):
        a, b = np.array(P[i]), np.array(P[(i + 1) % len(P)]); da, db = np.dot(n, a) - c, np.dot(n, b) - c
        if da >= 0: out.append(tuple(a))
        if (da >= 0) != (db >= 0): t = da / (da - db); out.append(tuple(a + (b - a) * t))
    return out

def braced_face(mb, W, ta, tb, z0, z1, D, fw, mat, bw=0.12, rail=True, isl=None):
    """The face of a framed leaf with an X in each panel: only the triangles the frame, rail and braces leave open."""
    zm = (z0 + z1) / 2
    panels = [(z0 + fw, zm - fw / 2), (zm + fw / 2, z1 - fw)] if rail else [(z0 + fw, z1 - fw)]
    for (pa, pb) in panels:
        r = [(ta + fw, pa), (tb - fw, pa), (tb - fw, pb), (ta + fw, pb)]
        p0, p1, q0, q1 = np.array([ta + fw, pa]), np.array([tb - fw, pb]), np.array([ta + fw, pb]), np.array([tb - fw, pa])
        lines = []
        for (a, b) in ((p0, p1), (q0, q1)):
            d = (b - a) / np.linalg.norm(b - a); n = np.array([-d[1], d[0]]); lines.append((n, float(np.dot(n, a))))
        for s1 in (-1, 1):
            for s2 in (-1, 1):
                P_ = clip_poly(r, s1 * lines[0][0], s1 * lines[0][1] + bw / 2)
                if len(P_) >= 3: P_ = clip_poly(P_, s2 * lines[1][0], s2 * lines[1][1] + bw / 2)
                if len(P_) >= 3: mb.f([mb.v(W(t, D, z)) for (t, z) in P_], mat, out=_out(W, 0, 1), uv=[(t, z) for (t, z) in P_] if isl else None, isl=isl)

def sliding_doors(base, tr, W, tc, wl, z0, h, track_z, d0=0.07, mat="wood_barn_red_a", flat=False, name="door"):
    """Two sliding leaves hung on a track: leaves in base (atlas), trim frame, X braces, track, hangers and handles in tr."""
    for sgn in (-1, 1):
        ta, tb = (tc - wl, tc) if sgn < 0 else (tc, tc + wl)
        ta += 0.01 * (sgn > 0); tb -= 0.01 * (sgn < 0)
        z1 = z0 + h
        cs = [W(ta, d0, z0), W(tb, d0, z0), W(tb, d0, z1), W(ta, d0, z1), W(ta, d0 + 0.05, z0), W(tb, d0 + 0.05, z0), W(tb, d0 + 0.05, z1), W(ta, d0 + 0.05, z1)]
        ids = [base.v(c) for c in cs]
        D = d0 + 0.05; fw = 0.14
        braced_face(base, W, ta, tb, z0, z1, D, fw, mat, isl="%s_%d" % (name, sgn))
        base.f([ids[0], ids[4], ids[7], ids[3]], mat, out=_out(W, -1, 0)); base.f([ids[1], ids[2], ids[6], ids[5]], mat, out=_out(W, 1, 0))
        base.f([ids[3], ids[7], ids[6], ids[2]], mat, out=(0, 0, 1))
        def bx(t0_, t1_, za, zb, m="paint_trim_white", dd=0.028):
            P0 = np.array(W(t0_, D, za)); P1 = np.array(W(t1_, D, zb))
            tr.box(tuple((P0 + P1) / 2 + np.array(_out(W, 0, 1)) * dd / 2), tuple(np.abs(P1 - P0) + np.abs(np.array(_out(W, 0, 1))) * dd), m)
        bx(ta, ta + fw, z0, z1); bx(tb - fw, tb, z0, z1); bx(ta + fw, tb - fw, z0, z0 + fw); bx(ta + fw, tb - fw, z1 - fw, z1)
        bx(ta + fw, tb - fw, (z0 + z1) / 2 - fw / 2, (z0 + z1) / 2 + fw / 2)
        for (za, zb) in ((z0 + fw, (z0 + z1) / 2 - fw / 2), ((z0 + z1) / 2 + fw / 2, z1 - fw)):
            for j, (p, q) in enumerate((((ta + fw, za), (tb - fw, zb)), ((ta + fw, zb), (tb - fw, za)))):
                a = np.array(W(p[0], D + 0.014 + 0.003 * j, p[1])); b = np.array(W(q[0], D + 0.014 + 0.003 * j, q[1]))
                tr.beam(a, b, 0.028 + 0.006 * j, 0.12, "paint_trim_white", up=tuple(np.cross(b - a, np.array(_out(W, 0, 1)))))
        # hangers and a handle
        for tt in (ta + 0.35, tb - 0.35):
            tr.box(tuple(np.array(W(tt, d0 + 0.07, z1 + 0.12))), tuple(np.abs(np.array(W(0.08, 0.01, 0.3)) - np.array(W(0, 0, 0))) + 0.002), "metal_track_steel")
        th = tb - 0.25 if sgn < 0 else ta + 0.25
        tr.box(tuple(np.array(W(th, D + 0.05, z0 + 1.1))), tuple(np.abs(np.array(W(0.04, 0.03, 0.4)) - np.array(W(0, 0, 0))) + 0.001), "metal_track_steel")
    # track rail with brackets
    P0 = np.array(W(tc - 2 * wl - 0.4, 0.05, track_z)); P1 = np.array(W(tc + 2 * wl + 0.4, 0.15, track_z + 0.14))
    tr.box(tuple((P0 + P1) / 2), tuple(np.abs(P1 - P0)), "metal_track_steel")
    for k in range(6 if not flat else 0):
        t = tc - 2 * wl + k * (4 * wl) / 5
        P0 = np.array(W(t - 0.04, 0.02, track_z + 0.14)); P1 = np.array(W(t + 0.04, 0.12, track_z + 0.3))
        tr.box(tuple((P0 + P1) / 2), tuple(np.abs(P1 - P0)), "metal_track_steel")

def make_barn(flat):
    xh, yh, wall, ridge = BARN["w"] / 2, BARN["d"] / 2, BARN["wall"], BARN["ridge"]
    rng = np.random.default_rng(11)
    thick = 0.12; tana = (ridge - wall) / yh; ca = math.cos(math.atan(tana)); tv = thick / ca
    ztl = wall - tv - 0.01; zg = lambda t: min(ridge - abs(t) * tana - tv - 0.01, ridge)
    walls, roof, base, tr = MB(), MB(), MB(), MB()
    reds = ["wood_barn_red_a", "wood_barn_red_b", "wood_barn_red_c"]; z0 = 0.32
    S = lambda t, d, z: (t, -yh - d, z); N = lambda t, d, z: (-t, yh + d, z)
    E = lambda t, d, z: (xh + d, t, z); Wst = lambda t, d, z: (-xh - d, -t, z)
    cb = 0.15   # the walls stop short of the corners; the corner boards close them
    win = {"S": (-10.5, -6.5, 6.5, 10.5), "N": (-10.5, 1.5, 6.5, 10.5), "W": (-3.6, 3.6)}
    wo = lambda ts: [(t - 0.46 - 0.095, t + 0.46 + 0.095, 2.3 - 0.02, 3.22 + 0.02) for t in ts]
    dS = [(-1.95, 1.95, z0, z0 + 4.15)]; dN = [(-6.45, -3.55, z0, z0 + 3.45)]; dE = [(-2.2, 2.2, z0, z0 + 4.6), (-1.0, 1.0, 7.42, 9.38)]
    SL = {}
    SL["S"] = batten_wall(walls, S, -xh + cb, xh - cb, z0, lambda t: ztl, reds, "barn_S", flat, rng=rng, openings=wo(win["S"]) + dS, full=(-xh, xh))
    SL["N"] = batten_wall(walls, N, -xh + cb, xh - cb, z0, lambda t: ztl, reds, "barn_N", flat, rng=rng, openings=wo(win["N"]) + dN, full=(-xh, xh))
    SL["E"] = batten_wall(walls, E, -yh + cb, yh - cb, z0, zg, reds, "barn_E", flat, apex=0.0, rng=rng, openings=dE, full=(-yh, yh))
    SL["W"] = batten_wall(walls, Wst, -yh + cb, yh - cb, z0, zg, reds, "barn_W", flat, apex=0.0, rng=rng, openings=wo(win["W"]) + [(-0.4 - 0.095, 0.4 + 0.095, 7.7 - 0.02, 8.6 + 0.02)], full=(-yh, yh))
    # backing behind the door holes (the barn's dark inside, seen only round the leaves' edges)
    for W, (ta, tb, za, zb) in [(S, dS[0]), (N, dN[0]), (E, dE[0]), (E, dE[1])]:
        tr.quad(W(ta, -0.25, za), W(tb, -0.25, za), W(tb, -0.25, zb), W(ta, -0.25, zb), "wood_plywood_dark", out=_out(W, 0, 1))
        for (a, b, o) in (((ta, za), (ta, zb), (1, 0)), ((tb, zb), (tb, za), (-1, 0))):
            tr.quad(W(a[0], 0.0, a[1]), W(b[0], 0.0, b[1]), W(b[0], -0.25, b[1]), W(a[0], -0.25, a[1]), "wood_plywood_dark", out=_out(W, o[0], 0))
        tr.quad(W(ta, 0.0, zb), W(tb, 0.0, zb), W(tb, -0.25, zb), W(ta, -0.25, zb), "wood_plywood_dark", out=(0, 0, -1))
    # concrete plinth: a band 4 cm proud of the boards (no hidden faces)
    for k, W, (ta, tb) in (("S", S, (-xh, xh)), ("N", N, (-xh, xh)), ("E", E, (-yh, yh)), ("W", Wst, (-yh, yh))):
        uu = lambda t: (t - ta) / (tb - ta) * SL[k]   # on the wall's own unwrap, below its boards
        walls.quad(W(ta - 0.04, 0.04, 0), W(tb + 0.04, 0.04, 0), W(tb + 0.04, 0.04, z0), W(ta - 0.04, 0.04, z0), "concrete_plinth", out=_out(W, 0, 1),
                   uv=[(uu(ta - 0.04), -0.04), (uu(tb + 0.04), -0.04), (uu(tb + 0.04), z0 - 0.04), (uu(ta - 0.04), z0 - 0.04)], isl="barn_" + k)
        walls.quad(W(ta, 0.0, z0), W(tb, 0.0, z0), W(tb + 0.04, 0.04, z0), W(ta - 0.04, 0.04, z0), "concrete_plinth", out=(0, 0, 1),
                   uv=[(uu(ta), z0), (uu(tb), z0), (uu(tb + 0.04), z0 - 0.04), (uu(ta - 0.04), z0 - 0.04)], isl="barn_" + k)
    gable_roof(roof, tr, xh, yh, wall, ridge, 0.45, 0.45, thick, "seam", ["metal_roof_galv_a", "metal_roof_galv_b"], "barn_roof", flat, rng)
    # corner boards, set into the corners the walls leave open
    hc = zg(yh - cb) - z0
    for sx in (-1, 1):
        for sy in (-1, 1):
            tr.box((sx * (xh - cb - 0.02 + (cb + 0.065) / 2), sy * (yh + 0.0175), z0 + hc / 2), (cb + 0.065 + 0.02, 0.055, hc), "paint_trim_white")
            tr.box((sx * (xh + 0.0175), sy * (yh - cb - 0.02 + (cb + 0.065) / 2), z0 + hc / 2), (0.055, cb + 0.065 + 0.02, hc), "paint_trim_white")
    # doors: the main pair on the east gable, a pair on the south wall where the farm track arrives, one on the north
    sliding_doors(base, tr, E, 0.0, 2.35, z0, 4.75, z0 + 4.85, flat=flat, name="barn_doorE")
    sliding_doors(base, tr, S, 0.0, 2.1, z0, 4.3, z0 + 4.4, mat="wood_barn_red_b", flat=flat, name="barn_doorS")
    sliding_doors(base, tr, N, -5.0, 1.6, z0, 3.6, z0 + 3.7, mat="wood_barn_red_c", flat=flat, name="barn_doorN")
    # hay loft door on the east gable, hinged leaves with an X, and the hay beam with its pulley
    def leaf(W, ta, tb, za, zb, d=0.03):
        cs = [W(ta, d, za), W(tb, d, za), W(tb, d, zb), W(ta, d, zb), W(ta, d + 0.045, za), W(tb, d + 0.045, za), W(tb, d + 0.045, zb), W(ta, d + 0.045, zb)]
        ids = [base.v(c) for c in cs]
        braced_face(base, W, ta, tb, za, zb, d + 0.045, 0.12, "wood_barn_red_a", bw=0.11, rail=False, isl="barn_loft_%d" % int(ta > -0.5))
        base.f([ids[0], ids[4], ids[7], ids[3]], "wood_barn_red_a", out=_out(W, -1, 0)); base.f([ids[1], ids[2], ids[6], ids[5]], "wood_barn_red_a", out=_out(W, 1, 0))
        base.f([ids[3], ids[7], ids[6], ids[2]], "wood_barn_red_a", out=(0, 0, 1)); base.f([ids[0], ids[1], ids[5], ids[4]], "wood_barn_red_a", out=(0, 0, -1))
        D = d + 0.045
        for j, (p, q) in enumerate((((ta, za), (tb, zb)), ((ta, zb), (tb, za)))):
            a = np.array(W(p[0], D + 0.012 + 0.003 * j, p[1])); b = np.array(W(q[0], D + 0.012 + 0.003 * j, q[1]))
            tr.beam(a, b, 0.024 + 0.006 * j, 0.11, "paint_trim_white", up=tuple(np.cross(b - a, np.array(_out(W, 0, 1)))))
        for (t0_, t1_, z_0, z_1) in ((ta, ta + 0.12, za, zb), (tb - 0.12, tb, za, zb), (ta, tb, za, za + 0.12), (ta, tb, zb - 0.12, zb)):
            P0 = np.array(W(t0_, D, z_0)); P1 = np.array(W(t1_, D + 0.026, z_1)); tr.box(tuple((P0 + P1) / 2), tuple(np.abs(P1 - P0)), "paint_trim_white")
    leaf(E, -1.15, 0.0, 7.3, 9.5); leaf(E, 0.0, 1.15, 7.3, 9.5)
    tr.beam((xh - 0.3, 0, 10.45), (xh + 1.25, 0, 10.45), 0.2, 0.22, "wood_timber")
    tr.revolve([(0.0, -0.03), (0.13, -0.03), (0.13, 0.03), (0.0, 0.03)], 12, "metal_track_steel", axis_frame=Tm(xh + 1.05, 0, 10.1) @ Rx(math.pi / 2))
    tr.beam((xh + 1.05, 0, 10.34), (xh + 1.05, 0, 10.1), 0.03, 0.03, "metal_track_steel")
    tr.path([(xh + 1.05, 0.13, 10.1), (xh + 1.05, 0.13, 8.9), (xh + 1.06, 0.13, 8.75)], 0.008, 3, "plain_rope")
    # windows laid over the battens
    for W, ts in ((S, win["S"]), (N, win["N"]), (Wst, win["W"])):
        for t in ts: window_inset(tr, W, t, 0.92, 2.3, 3.22, "paint_trim_white", "glass_barn", depth=0.14, double_hung=not flat, barn=True)
    window_inset(tr, Wst, 0.0, 0.8, 7.7, 8.6, "paint_trim_white", "glass_barn", depth=0.14, double_hung=not flat, barn=True)
    # yard lights over the east and south doors
    org = (*P["barn"], 0.0)
    bE = gooseneck(tr, (xh + 0.05, 0.0, 5.95), (1, 0, 0)); lamp("barn_east_yard_light", "SPOT", wloc(P["barn"], 0, bE), 120)
    bS = gooseneck(tr, (3.2, -yh - 0.05, 5.6), (0, -1, 0)); lamp("barn_south_yard_light", "SPOT", wloc(P["barn"], 0, bS), 120)
    # meter box and conduit by the south door
    tr.box((-3.4, -yh - 0.1, 1.6), (0.32, 0.12, 0.45), "metal_transformer"); tr.tube((-3.4, -yh - 0.08, 1.85), (-3.4, -yh - 0.08, ztl - 0.1), 0.025, 6, "metal_transformer")
    return dict(atlas=[("barn_walls", walls), ("barn_roof", roof), ("barn_base", base)], vertex=[("barn_trim", tr)], loc=(*P["barn"], 0.0), rot=0.0)

def make_silo(flat):
    """A concrete stave silo with steel hoops, a galvanised dome and an unloading chute, west of the barn."""
    loc = (P["barn"][0] - 18.6, P["barn"][1] + 2.0, 0.0)
    body, tr = MB(), MB(); r = 2.5; n = 36; H = 15.0
    for k in range(n):
        if k in (0, n - 1): continue   # behind the chute
        a0, a1 = 2 * math.pi * k / n, 2 * math.pi * (k + 1) / n
        p = lambda a, z: (r * math.cos(a), r * math.sin(a), z)
        for (za, zb) in ((0.35, 7.6), (7.6, H)):
            body.quad(p(a0, za), p(a1, za), p(a1, zb), p(a0, zb), "concrete_silo", out=(math.cos((a0 + a1) / 2), math.sin((a0 + a1) / 2), 0),
                      uv=[(r * a0, za), (r * a1, za), (r * a1, zb), (r * a0, zb)], isl="silo_body")
    body.revolve([(2.68, 0.0), (2.68, 0.35), (2.5, 0.37)], n, "concrete_plinth")
    dome = [(2.56, H), (2.45, H + 0.55), (2.18, H + 1.1), (1.72, H + 1.6), (1.1, H + 1.95), (0.5, H + 2.12), (0.0, H + 2.16)]
    body.revolve(dome, 32, "metal_silo_dome")
    tr.revolve([(2.5, H - 0.05), (2.62, H - 0.02), (2.62, H + 0.04), (2.52, H + 0.05)], 32, "metal_silo_dome")
    tr.revolve([(0.0, H + 2.5), (0.42, H + 2.42), (0.44, H + 2.36), (0.2, H + 2.32), (0.2, H + 2.1)], 12, "metal_silo_dome")
    if not flat:
        for k in range(12):
            z = 1.2 + k * 1.15
            tr.revolve([(2.5, z - 0.035), (2.522, z - 0.022), (2.522, z + 0.022), (2.5, z + 0.035)], 36, "metal_silo_hoop")
    # chute facing the barn (east), a U channel, cut every 1.5 m so the per vertex bakes follow it
    cw, cd = r * math.sin(2 * math.pi / n), 0.48; rc = r * math.cos(2 * math.pi / n)
    zs = np.linspace(0.37, H + 0.4, 11)
    for i in range(len(zs) - 1):
        za, zb = zs[i], zs[i + 1]
        tr.quad((rc + cd, -cw, za), (rc + cd, cw, za), (rc + cd, cw, zb), (rc + cd, -cw, zb), "metal_silo_dome", out=(1, 0, 0))
        tr.quad((rc - 0.2, -cw + 0.02, za), (rc - 0.2, cw - 0.02, za), (rc - 0.2, cw - 0.02, zb), (rc - 0.2, -cw + 0.02, zb), "wood_plywood_dark", out=(1, 0, 0))
        for sy in (-1, 1):
            tr.quad((rc - 0.01, sy * cw, za), (rc + cd, sy * cw, za), (rc + cd, sy * cw, zb), (rc - 0.01, sy * cw, zb), "metal_silo_dome", out=(0, sy, 0))
    tr.quad((rc - 0.01, -cw, H + 0.4), (rc + cd, -cw, H + 0.4), (rc + cd, cw, H + 0.4), (rc - 0.01, cw, H + 0.4), "metal_silo_dome", out=(0, 0, 1))
    return dict(atlas=[("silo", body)], vertex=[("silo_trim", tr)], loc=loc, rot=0.0)

def make_bales(flat):
    mb = MB(); rng = np.random.default_rng(23)
    prof = [(0.55, -0.6), (0.66, -0.585), (0.73, -0.54), (0.76, -0.47), (0.76, 0.47), (0.73, 0.54), (0.66, 0.585), (0.55, 0.6)]
    bx, by = P["barn"]
    spots = [((-11.6 + 1.62 * k, 9.7, 0.0), math.pi / 2 + rng.uniform(-0.12, 0.12)) for k in range(5)]
    spots += [((-2.5, 9.2, 0.0), 0.04), ((-2.5, 10.75, 0.0), -0.03), ((-2.5, 9.975, 1.0), 0.0)]
    for i, ((x, y, lev), yaw) in enumerate(spots):
        rr = 1.0 + rng.uniform(-0.03, 0.03); m = "plain_hay_a" if i % 3 != 1 else "plain_hay_b"
        zc = 0.73 * rr if lev == 0 else 0.73 + 1.31
        M = Tm(x, y, zc) @ Rz(yaw) @ Sc(1.0, 1.0, 0.96) @ Ry(math.pi / 2) @ Sc(rr, rr, 1.0)
        mb.revolve(prof, 18, m, axis_frame=M, closed_top=True, closed_bot=True, smooth=True)
    return dict(atlas=[("hay_bales", mb)], vertex=[], loc=(bx, by, 0.0), rot=0.0)

def make_road_fence(flat):
    """Post and rail fence on the north side of the road, a steel farm gate swung open at the track."""
    mb = MB(); rng = np.random.default_rng(31); y0 = P["roadN"] + ROAD_W / 2 + 4.85; cx = -196.5
    woods = ["wood_fence_a", "wood_fence_b", "wood_fence_c"]
    runs = [(-330.0, -214.6), (-205.4, -63.0)]; step = 2.44 * (2 if flat else 1)
    for (xa, xb) in runs:
        n = int(round((xb - xa) / step)); xs = np.linspace(xa, xb, n + 1)
        for i, x in enumerate(xs):
            lean = rng.uniform(-0.025, 0.025); h = 1.38 + rng.uniform(-0.05, 0.05)
            mb.box((x - cx, 0.0, h / 2), (0.12, 0.12, h), woods[int(rng.integers(0, 3))], skip="z", R=Rx(lean))
        for j, z in enumerate((0.42, 0.82, 1.22) if not flat else (0.5, 1.15)):
            k = 0 if j % 2 == 0 else 1
            while k < n:
                ka = k; kb = min(k + 2, n)
                xa_, xb_ = xs[ka], xs[kb]; sag = rng.uniform(-0.012, 0.004)
                mb.beam((xa_ - cx - (0.06 if ka == 0 else 0.0), -0.078, z), (xb_ - cx + (0.06 if kb == n else 0.0), -0.078, z + sag), 0.035, 0.15, woods[int(rng.integers(0, 3))])
                k = kb
            if j % 2 == 1:
                mb.beam((xs[0] - cx - 0.06, -0.078, z), (xs[1] - cx, -0.078, z), 0.035, 0.15, woods[0])
    for x in (-214.6 - 0.2, -205.4 + 0.2):
        mb.box((x - cx, 0.0, 0.8), (0.2, 0.2, 1.6), "wood_fence_b", skip="z")
    # the gate, hinged on the west post, swung 70 degrees into the field
    hx = -214.6 + 0.08 - cx; a = math.radians(70); d = np.array([math.cos(a), math.sin(a), 0.0]); Lg = 4.2
    p0 = np.array([hx, 0.12, 0.0])
    for z in ((0.3, 0.55, 0.8, 1.05, 1.28) if not flat else (0.3, 0.8, 1.28)):
        mb.tube(p0 + np.array([0, 0, z]), p0 + d * Lg + np.array([0, 0, z]), 0.021, 6, "metal_gate_galv")
    for t in (0.04, Lg - 0.04):
        mb.tube(p0 + d * t + np.array([0, 0, 0.22]), p0 + d * t + np.array([0, 0, 1.33]), 0.026, 6, "metal_gate_galv")
    mb.tube(p0 + d * 0.1 + np.array([0, 0, 1.25]), p0 + d * (Lg * 0.55) + np.array([0, 0, 0.32]), 0.017, 5, "metal_gate_galv")
    return dict(atlas=[], vertex=[("road_fence", mb)], loc=(cx, y0, 0.0), rot=0.0)

def make_power_line(flat):
    mb = MB(); xs = [-320.0, -262.0, -204.0, -146.0]; y0 = P["roadN"] - ROAD_W / 2 - 2.0; cx = -233.0
    tops = []
    for i, x in enumerate(xs):
        lx = x - cx; H = 10.6
        mb.tube((lx, 0, 0), (lx, 0, H), 0.15, 8 if flat else 12, "wood_pole", r1=0.11, caps=True)
        mb.box((lx + 0.11, 0, 9.78), (0.09, 2.44, 0.11), "wood_pole")
        for sy in (-1, 1):
            mb.beam((lx + 0.08, 0, 9.15), (lx + 0.11, sy * 0.62, 9.72), 0.012, 0.05, "metal_transformer")
        ins = [(lx + 0.11, -1.06, 9.835), (lx + 0.11, 1.06, 9.835), (lx, 0, H + 0.02)]
        for (ix, iy, iz) in ins:
            mb.tube((ix, iy, iz), (ix, iy, iz + 0.06), 0.012, 4, "metal_transformer")
            ip = [(0.018, 0.0), (0.06, 0.025), (0.065, 0.05), (0.04, 0.075), (0.055, 0.1), (0.045, 0.13), (0.025, 0.155), (0.0, 0.16)]
            mb.revolve(ip if not flat else [ip[0], ip[2], ip[4], ip[7]], 8 if not flat else 5, "plain_insulator", axis_frame=Tm(ix, iy, iz + 0.04))
        mb.box((lx - 0.16, 0, 8.6), (0.06, 0.06, 0.2), "metal_transformer")
        mb.revolve([(0.0, -0.06), (0.04, -0.06), (0.04, 0.06), (0.0, 0.06)], 8, "plain_insulator", axis_frame=Tm(lx - 0.2, 0, 8.6))
        tops.append([(ix, iy, iz + 0.16) for (ix, iy, iz) in ins] + [(lx - 0.2, 0, 8.63)])
        if i == 2:
            mb.tube((lx + 0.22, 0.0, 7.6), (lx + 0.22, 0.0, 8.45), 0.24, 12, "metal_transformer", caps=True)
            mb.box((lx + 0.1, 0.0, 8.0), (0.1, 0.2, 0.5), "metal_transformer")
            for k in (-0.1, 0.1):
                mb.revolve([(0.03, 0.0), (0.04, 0.04), (0.025, 0.08), (0.035, 0.12), (0.0, 0.15)], 6, "plain_insulator", axis_frame=Tm(lx + 0.22, k, 8.45))
        if i in (0, 3):   # dead end poles get a down guy with a yellow guard
            sx = -1 if i == 0 else 1; anc = np.array([lx + sx * 4.6, 0, 0.0]); top = np.array([lx, 0, 9.5])
            mb.tube(top, anc, 0.008, 4, "metal_wire")
            g0 = anc + (top - anc) * 0.0; g1 = anc + (top - anc) * (2.4 / np.linalg.norm(top - anc))
            mb.tube(g0, g1, 0.035, 8, "paint_car_yellow", caps=True)
            mb.box(tuple(anc + np.array([0, 0, 0.05])), (0.25, 0.25, 0.1), "concrete_plinth", skip="z")
    for i in range(len(xs) - 1):
        for w in range(4):
            a = np.array(tops[i][w]); b = np.array(tops[i + 1][w]); sag = 0.55 if w < 3 else 0.45
            pts = [a + (b - a) * t - np.array([0, 0, sag * 4 * t * (1 - t)]) for t in np.linspace(0, 1, 8 if flat else 13)]
            mb.path(pts, 0.011, 3 if flat else 4, "metal_wire")
    return dict(atlas=[], vertex=[("power_line", mb)], loc=(cx, y0, 0.0), rot=0.0)

# ------------------------------------------------------------------ houses
HOUSE_LOOK = [
    dict(siding="paint_siding_white", roof="shingle", roofm=["asphalt_shingle_charcoal_a", "asphalt_shingle_charcoal_b", "asphalt_shingle_charcoal_c"], door="paint_door_red", chimney=True, shutters=None),
    dict(siding="paint_siding_blue", roof="seam", roofm=["metal_roof_green", "metal_roof_green_b"], door="paint_door_navy", chimney=False, shutters=None),
    dict(siding="paint_siding_tan", roof="shingle", roofm=["asphalt_shingle_brown_a", "asphalt_shingle_brown_b", "asphalt_shingle_brown_c"], door="paint_door_green", chimney=False, shutters="paint_shutter_green"),
]
def make_house(i, flat):
    L_ = HOUSE_LOOK[i]; xh, yh, wall, ridge = HOUSE["w"] / 2, HOUSE["d"] / 2, HOUSE["wall"], HOUSE["ridge"]
    rng = np.random.default_rng(40 + i)
    thick = 0.15; tana = (ridge - wall) / yh; ca = math.cos(math.atan(tana)); tv = thick / ca
    ztl = wall - tv - 0.01; z0 = 0.5
    body, roof, tr = MB(), MB(), MB()
    S = lambda t, d, z: (t, -yh - d, z); N = lambda t, d, z: (-t, yh + d, z)
    E = lambda t, d, z: (xh + d, t, z); Wst = lambda t, d, z: (-xh - d, -t, z)
    gl = lambda z: max(0.0, min(yh, (ridge - tv - 0.01 - z) / tana))
    G = lambda k0, k1: (z0 + k0 * LAP_E, z0 + k1 * LAP_E)
    gw, dz, up, at = G(5, 12), G(1, 13), G(18, 25), G(32, 36)
    win = {"S": [(-5.4, 0.9, *gw), (-2.3, 0.9, *gw), (2.3, 0.9, *gw), (5.4, 0.9, *gw), (-4.6, 0.9, *up), (0.0, 0.9, *up), (4.6, 0.9, *up)],
           "N": [(-3.8, 0.9, *gw), (3.4, 0.9, *gw), (-4.6, 0.9, *up), (0.0, 0.9, *up), (4.6, 0.9, *up)],
           "E": [(0.0, 0.9, *gw), (0.0, 0.9, *up), (0.0, 0.6, *at)], "W": [(-1.6, 0.9, *gw), (1.8, 0.9, *gw), (0.0, 0.9, *up), (0.0, 0.6, *at)]}
    doors = {"S": [(0.0, 0.95, *dz)], "N": [(1.0, 0.9, *dz)]}
    cb = 0.12   # walls stop short of the corners; the corner boards close them
    sides = {"S": (S, -xh + cb, xh - cb), "N": (N, -xh + cb, xh - cb), "E": (E, -yh + cb, yh - cb), "W": (Wst, -yh + cb, yh - cb)}
    for k, (W, t0, t1) in sides.items():
        ops = win[k] + doors.get(k, []) + ([(0.0, 8.3, z0, z0 + LAP_E)] if k == "S" else [(1.0, 1.3, z0, z0 + LAP_E)] if k == "N" else [])   # courses hidden by the porch deck and the back stoop
        if k in ("S", "N"):
            lap_wall(body, W, t0, t1, z0, ztl, lambda z, t0=t0, t1=t1: (t0, t1), ops, L_["siding"], "h%d_%s" % (i, k), flat)
        else:
            lap_wall(body, W, t0, t1, z0, ridge - tv - 0.01, lambda z: (-min(gl(z), yh - cb), min(gl(z), yh - cb)), ops, L_["siding"], "h%d_%s" % (i, k), flat)
        for (tc, w, a, b) in win[k]:
            if flat: window_overlay(tr, W, tc, w, a, b, -0.02, "paint_trim_white", "glass_window", panes=(1, 2))
            else: window_inset(tr, W, tc, w, a, b, "paint_trim_white", "glass_window", shutters=L_["shutters"] if k == "S" and b < 3.5 else None)
        for (tc, w, a, b) in doors.get(k, []):
            if flat:
                tr.quad(W(tc - w / 2, -0.02, a), W(tc + w / 2, -0.02, a), W(tc + w / 2, -0.02, b), W(tc - w / 2, -0.02, b), L_["door"], out=_out(W, 0, 1))
            else: door_inset(tr, W, tc, w, a, b, L_["door"] if k == "S" else "paint_trim_white", "paint_trim_white", glass_mat="glass_window" if k == "N" else None)
    # foundation: a block band 3 cm proud of the siding line
    for k, W, (ta, tb) in (("S", S, (-xh, -4.25)), ("S", S, (4.25, xh)), ("N", N, (-xh, 0.25)), ("N", N, (1.75, xh)), ("E", E, (-yh, yh)), ("W", Wst, (-yh, yh))):
        ea = 0.03 if abs(ta) > 4.4 else 0.0; eb = 0.03 if abs(tb) > 4.4 else 0.0; v0_ = LAP_LIP - 0.03   # on the wall's unwrap, below the siding
        body.quad(W(ta - ea, 0.03, 0), W(tb + eb, 0.03, 0), W(tb + eb, 0.03, z0), W(ta - ea, 0.03, z0), "block_foundation", out=_out(W, 0, 1),
                  uv=[(ta - ea, v0_ - z0), (tb + eb, v0_ - z0), (tb + eb, v0_), (ta - ea, v0_)], isl="h%d_%s" % (i, k))
        body.quad(W(ta, 0.0, z0), W(tb, 0.0, z0), W(tb + eb, 0.03, z0), W(ta - ea, 0.03, z0), "block_foundation", out=(0, 0, 1),
                  uv=[(ta, LAP_LIP), (tb, LAP_LIP), (tb + eb, v0_), (ta - ea, v0_)], isl="h%d_%s" % (i, k))
    # corner boards, set into the corners the siding leaves open
    hc = ztl - z0 + 0.12
    for sx in (-1, 1):
        for sy in (-1, 1):
            tr.box((sx * (xh - cb - 0.02 + (cb + 0.075) / 2), sy * (yh + 0.0125), z0 + hc / 2), (cb + 0.075, 0.045, hc), "paint_trim_white")
            tr.box((sx * (xh + 0.0125), sy * (yh - cb - 0.02 + (cb + 0.075) / 2), z0 + hc / 2), (0.045, cb + 0.075, hc), "paint_trim_white")
    gable_roof(roof, tr, xh, yh, wall, ridge, 0.4, 0.3, thick, L_["roof"], L_["roofm"], "h%d_roof" % i, flat, rng)
    # gutters on both eaves and four downspouts
    over = 0.4; ze = ridge - (yh + over) * tana
    for s in (-1, 1):
        y_in = s * (yh + over + 0.04)
        prof = [(0.0, 0.0), (0.0, -0.11), (0.09, -0.115), (0.125, -0.05), (0.13, 0.0)]
        pts = [(y_in + s * a, ze - 0.03 + b) for (a, b) in prof]
        for k in range(len(pts) - 1):
            (ya, za), (yb, zb) = pts[k], pts[k + 1]
            a_ = [tr.v((-xh - 0.32, ya, za)), tr.v((xh + 0.32, ya, za)), tr.v((xh + 0.32, yb, zb)), tr.v((-xh - 0.32, yb, zb))]
            tr.f(a_, "metal_gutter", out=(0, (zb - za), -(yb - ya)) if s > 0 else (0, -(zb - za), (yb - ya)))
            tr.f([tr.v((-xh - 0.32, ya, za)), tr.v((-xh - 0.32, yb, zb)), tr.v((xh + 0.32, yb, zb)), tr.v((xh + 0.32, ya, za))], "metal_gutter",
                 out=(0, -(zb - za), (yb - ya)) if s > 0 else (0, (zb - za), -(yb - ya)))
        for xe in (-xh - 0.32, xh + 0.32):
            tr.f([tr.v((xe, y, z)) for (y, z) in pts], "metal_gutter", out=(np.sign(xe), 0, 0))
        for xd in (-xh + 0.18, xh - 0.18):
            g = np.array([xd, s * (yh + over + 0.1), ze - 0.13]); w0 = np.array([xd, s * (yh + 0.07), ze - 0.55])
            tr.beam(g + np.array([0, 0, 0.06]), g, 0.075, 0.06, "metal_gutter", up=(0, 1, 0))
            tr.beam(g, w0, 0.075, 0.06, "metal_gutter", up=(1, 0, 0))
            b0 = np.array([xd, s * (yh + 0.07), 0.32])
            tr.beam(w0, b0, 0.075, 0.06, "metal_gutter", up=(0, 1, 0))
            tr.beam(b0, b0 + np.array([0, s * 0.32, -0.24]), 0.075, 0.06, "metal_gutter", up=(1, 0, 0))
            for zz in (1.6, 3.4):
                tr.box((xd, s * (yh + 0.06), zz), (0.1, 0.03, 0.03), "metal_gutter")
    # porch: deck, skirt, steps, posts, header, railing, shed roof with a painted ceiling, the porch light
    px, py0, py1, dk = 4.3, -yh, -yh - 2.45, 0.68
    body.box((0, (py0 + py1) / 2 - 0.01, dk - 0.05), (2 * px, py0 - py1, 0.1), "wood_deck", skip="zY")
    body.box((0, (py0 + py1) / 2 + 0.02, (dk - 0.1) / 2), (2 * px - 0.06, py0 - py1 - 0.04, dk - 0.1), "paint_trim_white", skip="zZY")
    for k in range(3):
        zt = dk - 0.17 * (k + 1)
        tr.box((0, py1 - 0.14 - 0.28 * k, zt / 2 + 0.0), (1.6, 0.28, zt), "wood_deck", skip="z")
    pr_w, pr_e = 3.42, 3.05; pyr = py1 - 0.12
    zr = lambda y: pr_w + (pr_e - pr_w) * (y - py0) / (pyr - py0)
    postx = [-4.15, -0.95, 0.95, 4.15]; ypost = py1 + 0.17
    zbeam = zr(ypost) - 0.1 - 0.24
    for x in postx:
        tr.box((x, ypost, (dk + zbeam) / 2), (0.14, 0.14, zbeam - dk), "paint_trim_white")
        tr.box((x, ypost, dk + 0.05), (0.2, 0.2, 0.1), "paint_trim_white"); tr.box((x, ypost, zbeam - 0.05), (0.2, 0.2, 0.1), "paint_trim_white")
    tr.box((0, ypost, zbeam + 0.12), (2 * px + 0.1, 0.16, 0.24), "paint_trim_white")
    spans = [((-4.15, ypost), (-0.95, ypost)), ((0.95, ypost), (4.15, ypost)), ((-4.15, py0 - 0.05), (-4.15, ypost)), ((4.15, py0 - 0.05), (4.15, ypost))]
    for (a, b) in spans:
        a = np.array(a); b = np.array(b); d = b - a; Ls = np.linalg.norm(d); u = d / Ls
        a2 = a + u * 0.08; b2 = b - u * 0.08
        tr.beam((*a2, dk + 0.9), (*b2, dk + 0.9), 0.09, 0.06, "paint_trim_white")
        tr.beam((*a2, dk + 0.1), (*b2, dk + 0.1), 0.06, 0.05, "paint_trim_white")
        if not flat:
            nb = int((Ls - 0.16) / 0.11)
            for k in range(1, nb):
                p = a2 + (b2 - a2) * k / nb
                tr.box((p[0], p[1], dk + 0.5), (0.036, 0.036, 0.75), "paint_trim_white", skip="zZ")
    rf = [(-px - 0.15, py0), (px + 0.15, py0), (px + 0.15, pyr), (-px - 0.15, pyr)]
    roof.quad(*[(x, y, zr(y)) for (x, y) in rf], L_["roofm"][0], out=(0, -0.15, 1), uv=[(x, -y) for (x, y) in rf], isl="h%d_porchroof" % i)
    roof.quad(*[(x, y, zr(y) - 0.1) for (x, y) in rf], "paint_ceiling_blue", out=(0, 0.1, -1), uv=[(x, -y) for (x, y) in rf], isl="h%d_porchceil" % i)
    for (a, b, o) in (((-px - 0.15, pyr), (px + 0.15, pyr), (0, -1, 0)), ((-px - 0.15, py0), (-px - 0.15, pyr), (-1, 0, 0)), ((px + 0.15, pyr), (px + 0.15, py0), (1, 0, 0))):
        tr.quad((*a, zr(a[1]) - 0.12), (*b, zr(b[1]) - 0.12), (*b, zr(b[1]) + 0.02), (*a, zr(a[1]) + 0.02), "paint_trim_white", out=o)
    sx = 0.78
    tr.box((sx, -yh - 0.045, 2.3), (0.13, 0.03, 0.22), "metal_mailbox")
    tr.box((sx, -yh - 0.13, 2.27), (0.11, 0.11, 0.16), "glass_headlight")
    tr.box((sx, -yh - 0.13, 2.38), (0.15, 0.15, 0.04), "metal_mailbox")
    tr.revolve([(0.0, -0.05), (0.03, -0.04), (0.035, 0.0), (0.02, 0.03), (0.0, 0.035)], 8, "plain_bulb", axis_frame=Tm(sx, -yh - 0.13, 2.27))
    h = P["houses"][i]
    lamp("house%d_porch_light" % i, "POINT", wloc(h[:2], h[2], (sx, -yh - 0.13, 2.25)), 40)
    lamp("house%d_back_light" % i, "POINT", wloc(h[:2], h[2], (1.0 + 0.75, yh + 0.13, 2.25)), 25)
    tr.box((1.75, yh + 0.045, 2.3), (0.13, 0.03, 0.22), "metal_mailbox"); tr.box((1.75, yh + 0.13, 2.27), (0.11, 0.11, 0.16), "glass_headlight")
    # back stoop
    tr.box((-1.0, yh + 0.55, dk / 2), (1.6, 1.1, dk), "concrete_slab", skip="z")
    tr.box((-1.0, yh + 1.25, (dk - 0.27) / 2), (1.2, 0.3, dk - 0.27), "concrete_slab", skip="z")
    if L_["chimney"]:
        body.box((5.4, 1.15, 8.96), (0.76, 0.62, 2.0), "block_brick", skip="z")
        tr.box((5.4, 1.15, 9.99), (0.88, 0.74, 0.08), "concrete_slab")
        tr.tube((5.4, 1.15, 10.03), (5.4, 1.15, 10.3), 0.11, 10, "block_brick", caps=True)
    yard = MB()
    if i == 0:   # mailbox on a post by the front walk
        yard.box((3.0, -13.5, 0.55), (0.1, 0.1, 1.1), "wood_fence_a", skip="z")
        yard.box((3.0, -13.45, 1.12), (0.12, 0.62, 0.05), "wood_fence_a")
        yard.box((3.0, -13.45, 1.21), (0.19, 0.5, 0.13), "metal_mailbox")
        yard.revolve([(0.095, 0.25), (0.095, -0.25)], 10, "metal_mailbox", axis_frame=Tm(3.0, -13.45, 1.275) @ Rx(math.pi / 2), a0=0, a1=math.pi)
        yard.box((3.1, -13.33, 1.36), (0.01, 0.04, 0.2), "paint_flag_red"); yard.box((3.1, -13.28, 1.43), (0.01, 0.12, 0.07), "paint_flag_red")
    if i == 1:   # garden shed behind the house and a propane tank on the east side
        sh = MB(); shx, shy = -4.4, 10.2
        sh.push(Tm(shx, shy, 0))
        sh.box((0, 0, 1.05), (2.6, 3.2, 2.1), "paint_shed_red", skip="zZ")
        sh.pop()
        # a shed gable along y with its roof
        sh2 = MB(); sh2.push(Tm(shx, shy, 0))
        sh2.f([sh2.v((-1.3, -1.6, 2.1)), sh2.v((1.3, -1.6, 2.1)), sh2.v((0, -1.6, 2.95))], "paint_shed_red", out=(0, -1, 0))
        sh2.f([sh2.v((-1.3, 1.6, 2.1)), sh2.v((1.3, 1.6, 2.1)), sh2.v((0, 1.6, 2.95))], "paint_shed_red", out=(0, 1, 0))
        sh2.pop()
        shr = MB(); shr.push(Tm(shx, shy, 0) @ Rz(math.pi / 2))
        gable_roof(shr, None, 1.6, 1.3, 2.1, 2.95, 0.25, 0.2, 0.06, "plain", ["asphalt_shingle_charcoal_a"], "h1_shedroof", flat, rng)
        shr.pop()
        shed_tr = MB(); shed_tr.push(Tm(shx, shy, 0))
        window_overlay(shed_tr, lambda t, d, z: (t, -1.6 - d, z), 0.0, 1.1, 0.09, 1.85, 0.0, "paint_trim_white", None, panes=(1, 2), sill=False)
        for sx_ in (-1, 1):
            for sy_ in (-1, 1): shed_tr.box((sx_ * 1.32, sy_ * 1.62, 1.05), (0.09, 0.09, 2.1), "paint_trim_white")
        shed_tr.pop()
        body = merge_mb(body, sh, sh2); roof = merge_mb(roof, shr); tr = merge_mb(tr, shed_tr)
        tk = MB(); tk.push(Tm(8.7, 1.2, 0.68) @ Ry(math.pi / 2))
        tk.revolve([(0.0, -1.25), (0.25, -1.2), (0.42, -1.05), (0.48, -0.85), (0.48, 0.85), (0.42, 1.05), (0.25, 1.2), (0.0, 1.25)], 14, "paint_propane")
        tk.pop()
        for xx in (8.1, 9.3): tk.box((xx, 1.2, 0.12), (0.3, 0.6, 0.24), "concrete_slab", skip="z")
        tk.revolve([(0.18, 0.0), (0.18, 0.14), (0.0, 0.2)], 10, "paint_propane", axis_frame=Tm(8.7, 1.2, 1.14))
        tr = merge_mb(tr, tk)
    if i == 2:   # picket fence round the front yard
        def picket(x, y, ax):
            hgt = 1.0; w = 0.08; t = 0.02
            pts = [(-w / 2, 0.0), (w / 2, 0.0), (w / 2, hgt - 0.06), (0.0, hgt), (-w / 2, hgt - 0.06)]
            for side in (-1, 1):
                ids = []
                for (a, b) in pts:
                    p = (x + a, y + side * t / 2, b) if ax == "x" else (x + side * t / 2, y + a, b)
                    ids.append(yard.v(p))
                yard.f(ids, "paint_fence_white", out=(0, side, 0) if ax == "x" else (side, 0, 0))
            for k in range(len(pts)):
                (a0_, b0_), (a1_, b1_) = pts[k], pts[(k + 1) % len(pts)]
                if k == 0: continue
                if ax == "x": q = [(x + a0_, y - t / 2, b0_), (x + a1_, y - t / 2, b1_), (x + a1_, y + t / 2, b1_), (x + a0_, y + t / 2, b0_)]
                else: q = [(x - t / 2, y + a0_, b0_), (x - t / 2, y + a1_, b1_), (x + t / 2, y + a1_, b1_), (x + t / 2, y + a0_, b0_)]
                nn = (b1_ - b0_, a0_ - a1_)
                yard.quad(*q, "paint_fence_white", out=(nn[0], 0, nn[1]) if ax == "x" else (0, nn[0], nn[1]))
        fy = -13.0; pitch = 0.15
        runs = [("x", fy, -8.0, -0.7), ("x", fy, 0.7, 8.0), ("y", -8.0, fy, -5.2), ("y", 8.0, fy, -5.2)]
        for (ax, c, a, b) in runs:
            n = int((b - a) / pitch)
            if not flat:
                for k in range(n + 1):
                    v = a + (b - a) * k / n
                    if ax == "x": picket(v, c, "x")
                    else: picket(c, v, "y")
            for z in (0.28, 0.78):
                if ax == "x": yard.beam((a, c + 0.04, z), (b, c + 0.04, z), 0.035, 0.07, "paint_fence_white")
                else: yard.beam((c + 0.04 * (1 if c < 0 else -1), a, z), (c + 0.04 * (1 if c < 0 else -1), b, z), 0.035, 0.07, "paint_fence_white")
            for v in np.linspace(a, b, max(2, int((b - a) / 2.4) + 1)):
                if ax == "x": yard.box((v, c + 0.09, 0.6), (0.09, 0.09, 1.2), "paint_fence_white", skip="z")
                else: yard.box((c + 0.09 * (1 if c < 0 else -1), v, 0.6), (0.09, 0.09, 1.2), "paint_fence_white", skip="z")
    h = P["houses"][i]
    out = dict(atlas=[("house%d" % i, body), ("house%d_roof" % i, roof)], vertex=[("house%d_trim" % i, tr)], loc=(h[0], h[1], 0.0), rot=h[2])
    if yard.F: out["vertex"].append(("house%d_yard" % i, yard))
    return out

# ------------------------------------------------------------------ the picnic shelter
def picnic_table(mb, x, y, yaw=0.0, wood="wood_table"):
    mb.push(Tm(x, y, 0) @ Rz(yaw))
    for k in range(5): mb.box((0, -0.3 + 0.15 * k, 0.76), (2.4, 0.135, 0.04), wood)
    for s in (-1, 1):
        for k in range(2): mb.box((0, s * (0.62 + 0.15 * k), 0.45), (2.4, 0.135, 0.04), wood)
    for xe in (-0.82, 0.82):
        for s in (-1, 1):
            mb.beam((xe, s * 0.74, 0.0), (xe, -s * 0.12, 0.74), 0.045, 0.12, wood, up=(0, 1, 0.3))
        mb.box((xe, 0, 0.405), (0.05, 1.86, 0.09), wood); mb.box((xe, 0, 0.705), (0.05, 0.72, 0.07), wood)
    for s in (-1, 1): mb.beam((s * 0.8, 0, 0.36), (0, 0, 0.72), 0.04, 0.08, wood, up=(0, 1, 0))
    mb.pop()

def make_shelter(flat):
    w2, d2, h, rd = SHELTER["w"] / 2, SHELTER["d"] / 2, SHELTER["h"], SHELTER["ridge"]
    rng = np.random.default_rng(55); at, tr = MB(), MB()
    at.box((0, 0, 0.06), (13.0, 8.0, 0.12), "concrete_slab", skip="z")
    th = 0.08; yh = d2 + 0.5   # the roof top passes through (|y| = 4.0, z = 3.2) and (0, 4.6), as the code's roof
    g = gable_roof(at, tr, w2, yh, h, rd, 0.0, 0.5, th, "seam", ["metal_roof_shelter"], "shelter_roof", flat, rng, underside="full", under_mat="wood_timber")
    tana = g["tana"]; ca = g["ca"]; zu = lambda y: rd - abs(y) * tana - th / ca
    xs = [-5.6, 0.0, 5.6]; yp = 3.1; rafd = 0.18
    zhead = zu(yp) - rafd
    for x in xs:
        for s in (-1, 1):
            tr.box((x, s * yp, (0.12 + zhead - 0.26) / 2), (0.25, 0.25, zhead - 0.26 - 0.12), "wood_timber")
            tr.box((x, s * yp, 0.16), (0.32, 0.32, 0.08), "concrete_slab")
    for s in (-1, 1):
        tr.box((0, s * yp, zhead - 0.13), (12.4, 0.16, 0.26), "wood_timber")
        for x in xs:
            for dx in (-1, 1):
                if abs(x + dx * 0.9) > 6.1: continue
                tr.beam((x + dx * 0.12, s * yp, zhead - 0.95), (x + dx * 0.9, s * yp, zhead - 0.27), 0.1, 0.1, "wood_timber", up=(0, 1, 0))
    tr.box((0, 0, zu(0) - 0.13), (12.6, 0.14, 0.26), "wood_timber")
    for x in xs:   # trusses on the post lines: tie beam, king post, struts
        tr.box((x, 0, zhead - 0.36), (0.1, 2 * yp, 0.2), "wood_timber")
        tr.box((x, 0, (zhead - 0.26 + zu(0) - 0.26) / 2), (0.1, 0.14, zu(0) - zhead), "wood_timber")
        for s in (-1, 1): tr.beam((x, 0, zhead - 0.2), (x, s * 1.6, zu(1.6) - 0.2), 0.08, 0.1, "wood_timber", up=(1, 0, 0))
    nr = 13 if not flat else 7
    for k in range(nr):
        x = -6.0 + 12.0 * k / (nr - 1)
        for s in (-1, 1):
            a = np.array([x, 0.0, zu(0) - rafd / 2]); b = np.array([x, s * 4.0, zu(4.0) - rafd / 2])
            nrm = np.array([0, s * math.sin(math.atan(tana)), math.cos(math.atan(tana))])
            tr.beam(a, b, 0.05, rafd, "wood_timber", up=tuple(nrm))
    for k, x in enumerate((-3.9, 0.0, 3.9)): picnic_table(tr, x, 0.0, rng.uniform(-0.04, 0.04))
    tr.revolve([(0.29, 0.0), (0.29, 0.88), (0.30, 0.89), (0.30, 0.92), (0.27, 0.93)], 16, "paint_drum_green", axis_frame=Tm(6.2, -3.75, 0))
    tr.revolve([(0.27, 0.93), (0.27, 0.94), (0.0, 0.95)], 16, "paint_drum_green", axis_frame=Tm(6.2, -3.75, 0))
    for z in (0.3, 0.6): tr.revolve([(0.291, z - 0.015), (0.298, z), (0.291, z + 0.015)], 16, "paint_drum_green", axis_frame=Tm(6.2, -3.75, 0))
    tr.tube((-6.5, -4.5, 0.0), (-6.5, -4.5, 0.82), 0.04, 8, "metal_grill")
    tr.box((-6.5, -4.5, 0.92), (0.62, 0.42, 0.2), "metal_grill", skip="Z")
    for k in range(7): tr.box((-6.5 - 0.27 + 0.09 * k, -4.5, 1.02), (0.012, 0.4, 0.012), "metal_grill")
    tr.box((0, 0, zu(0) - 0.29), (0.9, 0.16, 0.06), "metal_track_steel"); tr.box((0, 0, zu(0) - 0.325), (0.84, 0.12, 0.012), "plain_bulb")
    lamp("shelter_light", "POINT", wloc(P["shelter"], 0.0, (0.0, 0.0, zu(0) - 0.4)), 35)
    return dict(atlas=[("shelter", at)], vertex=[("shelter_trim", tr)], loc=(*P["shelter"], 0.0), rot=0.0)

# ------------------------------------------------------------------ the fair
TENT_C = ["fabric_red", "fabric_white", "fabric_blue", "fabric_yellow", "fabric_white", "fabric_green"]
def tent(at, inn, fr, k, flat):
    """A 6 by 6 m peak pole tent, open toward the fair's middle (local minus x): striped canopy sagging between its poles,
    valance, back and side walls, 9 poles, 8 guy lines to stakes, a folding table and crates inside."""
    c = TENT_C[k]; hs, eave, peak = 3.0, 2.4, 4.9
    cor = [(-hs, -hs), (hs, -hs), (hs, hs), (-hs, hs)]
    na, nb = 6, 4
    for e in range(4):
        p0 = np.array([*cor[e], eave]); p1 = np.array([*cor[(e + 1) % 4], eave]); pk = np.array([0.0, 0.0, peak])
        G = [[None] * (nb + 1) for _ in range(na + 1)]; Gi = [[None] * (nb + 1) for _ in range(na + 1)]
        for i in range(na + 1):
            for j in range(nb + 1):
                a, b = i / na, j / nb
                q = (p0 + (p1 - p0) * a) * (1 - b) + pk * b
                q = q - np.array([0, 0, 0.2 * math.sin(math.pi * a) * math.sin(math.pi * min(b * 1.15, 1.0)) * (1 - b) ** 0.3])
                G[i][j] = q
        mid = (p0 + p1) / 2; outd = np.array([mid[0], mid[1], 0.0]); outd /= np.linalg.norm(outd); up = outd * 0.55 + np.array([0, 0, 1.0])
        for i in range(na):
            m = c if (i % 2 == 0 or c == "fabric_white") else "fabric_white"
            for j in range(nb):
                q = [G[i][j], G[i + 1][j], G[i + 1][j + 1], G[i][j + 1]]
                if j == nb - 1: q = [G[i][j], G[i + 1][j], G[i][j + 1]]
                at.f([at.v(x) for x in q], m, smooth=True, out=tuple(up))
                inn.f([inn.v(x - np.array([0, 0, 0.004])) for x in q], m, smooth=True, out=tuple(-up))
            # valance strip
            a0_, a1_ = i / na, (i + 1) / na
            v0 = p0 + (p1 - p0) * a0_; v1 = p0 + (p1 - p0) * a1_; dz = np.array([0, 0, -0.32])
            at.quad(v0 + outd * 0.01, v1 + outd * 0.01, v1 + outd * 0.01 + dz, v0 + outd * 0.01 + dz, m, out=tuple(outd))
            inn.quad(v0, v1, v1 + dz, v0 + dz, m, out=tuple(-outd))
        # walls: back (plus x) and both sides; the front toward the fair stays open
        if e in (0, 1, 2):
            wm = "fabric_white"; nn = 3
            for i in range(nn):
                a0_, a1_ = i / nn, (i + 1) / nn
                v0 = p0 + (p1 - p0) * a0_; v1 = p0 + (p1 - p0) * a1_
                if e != 1:   # side walls cover only the back half
                    if (e == 0 and v1[0] < -0.01) or (e == 2 and v0[0] < -0.01): continue
                v0 = v0 - np.array([0, 0, 0.32]); v1 = v1 - np.array([0, 0, 0.32])
                b0 = np.array([v0[0], v0[1], 0.02]); b1 = np.array([v1[0], v1[1], 0.02])
                at.quad(b0, b1, v1, v0, wm, out=tuple(outd)); inn.quad(b0 - outd * 0.006, b1 - outd * 0.006, v1 - outd * 0.006, v0 - outd * 0.006, wm, out=tuple(-outd))
    poles = cor + [(0, -hs), (hs, 0), (0, hs), (-hs, 0)]
    for (x, y) in poles:
        fr.tube((x, y, 0.0), (x, y, eave + 0.08), 0.022, 6 if not flat else 4, "metal_pole_alu", caps=not flat)
        d = np.array([x, y, 0.0]); d /= np.linalg.norm(d); st = np.array([x, y, 0]) + d * 1.5
        fr.tube((x, y, eave + 0.05), st + np.array([0, 0, 0.12]), 0.006, 3, "plain_rope", smooth=False)
        if not flat: fr.box(tuple(st + np.array([0, 0, 0.06])), (0.03, 0.03, 0.16), "metal_pole_alu")
    fr.tube((0, 0, 0), (0, 0, peak + 0.45), 0.035, 8, "metal_pole_alu", caps=True)
    fm = ["fabric_flag_red", "fabric_flag_blue", "fabric_flag_yellow", "fabric_flag_green"][k % 4]
    fr.f([fr.v((0, 0, peak + 0.42)), fr.v((0, 0, peak + 0.18)), fr.v((-0.5, 0.06, peak + 0.3))], fm, out=(0, 1, 0))
    fr.f([fr.v((0, 0.005, peak + 0.42)), fr.v((-0.5, 0.065, peak + 0.3)), fr.v((0, 0.005, peak + 0.18))], fm, out=(0, -1, 0))
    if not flat:   # a folding table and two crates inside
        fr.box((0.9, 0, 0.74), (0.75, 1.8, 0.04), "plain_table_white")
        for (x, y) in ((0.6, -0.8), (1.2, -0.8), (0.6, 0.8), (1.2, 0.8)): fr.tube((x, y, 0), (x, y, 0.72), 0.016, 4, "metal_pole_alu")
        fr.box((1.9, 0.6, 0.18), (0.5, 0.36, 0.36), "plain_crate", skip="z"); fr.box((1.9, 0.6, 0.53), (0.5, 0.36, 0.34), "plain_crate", skip="z")
        fr.box((1.95, -1.2, 0.18), (0.5, 0.36, 0.36), "plain_crate", skip="z")

STALL_C = [("paint_stall_yellow", "fabric_red"), ("paint_stall_blue", "fabric_white"), ("paint_stall_white", "fabric_red")]
def stall(at, inn, k, flat, origin, rot):
    body, awn = STALL_C[k]; dx, wy, hb, hf = 1.25, 2.0, 2.5, 2.65
    # walls: back (+x), two sides, the front below the counter and above the window
    at.quad((dx, -wy, 0), (dx, wy, 0), (dx, wy, hb), (dx, -wy, hb), body, out=(1, 0, 0))
    for s in (-1, 1):
        at.f([at.v((-dx, s * wy, 0)), at.v((dx, s * wy, 0)), at.v((dx, s * wy, hb)), at.v((-dx, s * wy, hf))], body, out=(0, s, 0))
        inn.f([inn.v((-dx, s * (wy - 0.02), 0)), inn.v((dx, s * (wy - 0.02), 0)), inn.v((dx, s * (wy - 0.02), hb)), inn.v((-dx, s * (wy - 0.02), hf))], "wood_plywood_dark", out=(0, -s, 0))
    at.quad((-dx, -wy, 0), (-dx, wy, 0), (-dx, wy, 1.05), (-dx, -wy, 1.05), body, out=(-1, 0, 0))
    at.quad((-dx, -wy, 2.22), (-dx, wy, 2.22), (-dx, wy, hf), (-dx, -wy, hf), body, out=(-1, 0, 0))
    for (y0_, y1_) in ((-wy, -wy + 0.2), (wy - 0.2, wy)):
        at.quad((-dx, y0_, 1.05), (-dx, y1_, 1.05), (-dx, y1_, 2.22), (-dx, y0_, 2.22), body, out=(-1, 0, 0))
    at.quad((-dx - 0.1, -wy - 0.1, hf + 0.06), (dx + 0.1, -wy - 0.1, hb + 0.06), (dx + 0.1, wy + 0.1, hb + 0.06), (-dx - 0.1, wy + 0.1, hf + 0.06), "metal_roof_galv_a", out=(0.06, 0, 1))
    inn.quad((dx - 0.02, -wy, 0), (dx - 0.02, wy, 0), (dx - 0.02, wy, hb), (dx - 0.02, -wy, hb), "wood_plywood_dark", out=(-1, 0, 0))
    inn.quad((-dx, -wy, hf - 0.02), (dx, -wy, hb - 0.02), (dx, wy, hb - 0.02), (-dx, wy, hf - 0.02), "wood_plywood_dark", out=(0, 0, -1))
    inn.quad((-dx + 0.02, -wy, 1.05), (-dx + 0.02, wy, 1.05), (-dx + 0.02, wy, 0.0), (-dx + 0.02, -wy, 0.0), "wood_plywood_dark", out=(1, 0, 0))
    inn.box((-dx - 0.05, 0, 1.07), (0.4, 2 * wy + 0.1, 0.05), "wood_table")
    inn.box((-dx - 0.06, 0, 2.45), (0.04, 2 * wy + 0.2, 0.42), "paint_stall_white")
    inn.box((-dx - 0.075, 0, 2.45), (0.01, 2 * wy - 0.2, 0.3), awn)
    if not flat:
        inn.box((dx - 0.3, -1.2, 0.45), (0.5, 0.7, 0.9), "metal_grill", skip="z"); inn.box((dx - 0.3, 0.9, 0.42), (0.5, 0.9, 0.84), "paint_trim_white", skip="z")
        inn.box((dx - 0.05, 0.0, 1.8), (0.04, 1.4, 0.7), "metal_mailbox")
    # striped awning, scalloped edge, two poles
    ns = 8
    for i in range(ns):
        y0_, y1_ = -wy - 0.1 + (2 * wy + 0.2) * i / ns, -wy - 0.1 + (2 * wy + 0.2) * (i + 1) / ns
        m = awn if i % 2 == 0 else "fabric_white"
        q = [(-dx, y0_, 2.34), (-dx - 1.25, y0_, 2.02), (-dx - 1.25, y1_, 2.02), (-dx, y1_, 2.34)]
        at.f([at.v(x) for x in q], m, out=(-0.25, 0, 1)); inn.f([inn.v((x[0], x[1], x[2] - 0.004)) for x in q], m, out=(0.25, 0, -1))
        at.quad((-dx - 1.25, y0_, 2.02), (-dx - 1.25, y1_, 2.02), (-dx - 1.25, y1_, 1.82), (-dx - 1.25, y0_, 1.82), m, out=(-1, 0, 0))
    for s in (-1, 1): inn.tube((-dx - 1.2, s * (wy - 0.05), 0), (-dx - 1.2, s * (wy - 0.05), 2.03), 0.02, 6, "metal_pole_alu", caps=True)
    inn.revolve([(0.0, -0.08), (0.04, -0.06), (0.04, 0.0), (0.0, 0.02)], 8, "plain_bulb", axis_frame=Tm(-dx - 0.6, 0, 2.12))
    lamp("fair_stall%d_awning_light" % k, "POINT", wloc(origin[:2], rot, (-dx - 0.6, 0, 2.0)), 20)
    lamp("fair_stall%d_inside_light" % k, "POINT", wloc(origin[:2], rot, (0.2, 0, 2.3)), 15)

def ferris_wheel(fr, cars, base, flat):
    """A truss wheel as the code's (rim radius 9 m, hub 11 m up, 12 gondolas hanging 0.9 m), axle along y."""
    R, Ri, H = 9.0, 8.1, 11.0; nr = 48 if not flat else 24; ns = 16 if not flat else 8
    for yw in (-0.9, 0.9):
        for rr, r_ in ((R, 0.06), (Ri, 0.05)):
            pts = [(rr * math.cos(2 * math.pi * k / nr), yw, H + rr * math.sin(2 * math.pi * k / nr)) for k in range(nr)]
            fr.path(pts, r_, 6 if not flat else 4, "paint_wheel_white", closed=True)
        for k in range(nr):
            a0, a1 = 2 * math.pi * k / nr, 2 * math.pi * (k + 1) / nr
            pa = (R * math.cos(a0), yw, H + R * math.sin(a0)) if k % 2 == 0 else (Ri * math.cos(a0), yw, H + Ri * math.sin(a0))
            pb = (Ri * math.cos(a1), yw, H + Ri * math.sin(a1)) if k % 2 == 0 else (R * math.cos(a1), yw, H + R * math.sin(a1))
            if not flat or k % 2 == 0: fr.tube(pa, pb, 0.03, 4, "paint_wheel_white")
        for k in range(ns):
            a = 2 * math.pi * k / ns
            fr.tube((0.5 * math.cos(a), yw * 0.7, H + 0.5 * math.sin(a)), (Ri * math.cos(a), yw, H + Ri * math.sin(a)), 0.045, 5, "paint_wheel_red")
            if not flat: fr.tube((Ri * math.cos(a), -0.9, H + Ri * math.sin(a)), (Ri * math.cos(a), 0.9, H + Ri * math.sin(a)), 0.035, 4, "paint_wheel_white")
    fr.tube((0, -1.25, H), (0, 1.25, H), 0.55, 16, "paint_wheel_red", caps=True)
    fr.tube((0, -1.85, H), (0, 1.85, H), 0.16, 10, "metal_tower_steel", caps=True)
    for yw in (-1, 1):   # A frames
        top = np.array([0, yw * 1.75, H])
        feet = [np.array([sx * 4.4, yw * 2.4, 0.0]) for sx in (-1, 1)]
        for f in feet: fr.tube(f, top, 0.14, 8, "paint_wheel_white", r1=0.11)
        for z in (3.5, 7.0):
            t = z / H; a = feet[0] + (top - feet[0]) * t; b = feet[1] + (top - feet[1]) * t
            fr.tube(a, b, 0.06, 6, "paint_wheel_white")
        a = feet[0] + (top - feet[0]) * (3.5 / H); b = feet[1] + (top - feet[1]) * (7.0 / H)
        c = feet[1] + (top - feet[1]) * (3.5 / H); d = feet[0] + (top - feet[0]) * (7.0 / H)
        fr.tube(a, b, 0.045, 5, "paint_wheel_white"); fr.tube(c, d, 0.045, 5, "paint_wheel_white")
    if not flat:   # lights on the outer rings
        for yw in (-0.97, 0.97):
            for k in range(0, nr, 2):
                a = 2 * math.pi * k / nr
                fr.revolve([(0.0, -0.06), (0.05, 0.0), (0.0, 0.06)], 4, "plain_bulb", axis_frame=Tm(R * math.cos(a), yw, H + R * math.sin(a)))
    cols = ["paint_car_yellow", "paint_car_blue", "paint_car_green", "paint_car_red"]
    for k in range(12):
        a = 2 * math.pi * k / 12; px, pz = R * math.cos(a), H + R * math.sin(a)
        cars.tube((px, -0.95, pz), (px, 0.95, pz), 0.03, 6, "metal_tower_steel")
        cz = pz - 0.9; cm = cols[k % 4]
        for s in (-1, 1): cars.beam((px, s * 0.68, pz), (px, s * 0.68, cz + 0.55), 0.04, 0.04, "metal_tower_steel")
        # tub: outer walls, inner walls, rim, floor, two benches, a canopy
        bx_, by_, hz = 0.62, 0.66, 0.62
        cars.box((px, 0, cz - 0.38), (2 * bx_, 2 * by_, 0.06), cm)
        for (cx_, cy_, sx_, sy_) in ((px - bx_, 0, 0.05, 2 * by_), (px + bx_, 0, 0.05, 2 * by_), (px, -by_, 2 * bx_, 0.05), (px, by_, 2 * bx_, 0.05)):
            cars.box((cx_, cy_, cz - 0.35 + hz / 2), (sx_, sy_, hz), cm)
        if not flat:
            for s in (-1, 1): cars.box((px + s * 0.42, 0, cz - 0.12), (0.3, 1.2, 0.08), "plain_table_white")
            cars.f([cars.v((px - 0.75, -0.75, cz + 0.6)), cars.v((px + 0.75, -0.75, cz + 0.6)), cars.v((px, 0, cz + 0.85))], cm, out=(0, -1, 1))
            cars.f([cars.v((px + 0.75, -0.75, cz + 0.6)), cars.v((px + 0.75, 0.75, cz + 0.6)), cars.v((px, 0, cz + 0.85))], cm, out=(1, 0, 1))
            cars.f([cars.v((px + 0.75, 0.75, cz + 0.6)), cars.v((px - 0.75, 0.75, cz + 0.6)), cars.v((px, 0, cz + 0.85))], cm, out=(0, 1, 1))
            cars.f([cars.v((px - 0.75, 0.75, cz + 0.6)), cars.v((px - 0.75, -0.75, cz + 0.6)), cars.v((px, 0, cz + 0.85))], cm, out=(-1, 0, 1))
            for (x_, y_) in ((-0.58, -0.62), (0.58, -0.62), (0.58, 0.62), (-0.58, 0.62)):
                cars.tube((px + x_, y_, cz + 0.27), (px + x_, y_, cz + 0.62), 0.015, 4, "metal_tower_steel")
    # loading platform with a ramp and rails
    base.box((0, 0, 0.25), (7.0, 4.4, 0.5), "metal_deck_plate", skip="z")
    base.f([base.v((3.5, -0.9, 0.5)), base.v((3.5, 0.9, 0.5)), base.v((6.3, 0.9, 0.02)), base.v((6.3, -0.9, 0.02))], "metal_deck_plate", out=(0.17, 0, 1))
    for s in (-1, 1):
        base.f([base.v((3.5, s * 0.9, 0.5)), base.v((6.3, s * 0.9, 0.02)), base.v((3.5, s * 0.9, 0.02))], "metal_deck_plate", out=(0, s, 0))
        fr.tube((-3.4, s * 2.15, 1.5), (3.4, s * 2.15, 1.5), 0.03, 6, "paint_wheel_red")
        for x in np.linspace(-3.4, 3.4, 6): fr.tube((x, s * 2.15, 0.5), (x, s * 2.15, 1.5), 0.025, 5, "paint_wheel_red")

def make_fair(flat):
    at, inn, fr = MB(), MB(), MB(); sat, sinn = MB(), MB(); wheel, wcars, wbase = MB(), MB(), MB()
    lights, fence, flags = MB(), MB(), MB(); rng = np.random.default_rng(77)
    fx, fy = P["fair"]
    for k in range(6):   # the code: a = k/6 * 2 pi + 0.3, r = FAIR_R + 6, three.js (cos a r, sin a r) -> Blender (cos a r, -sin a r), yaw -a
        a = k / 6 * 2 * math.pi + 0.3; r = FAIR_R + 6
        M = Tm(math.cos(a) * r, -math.sin(a) * r, 0) @ Rz(-a)
        for mb in (at, inn, fr): mb.push(M)
        tent(at, inn, fr, k, flat)
        for mb in (at, inn, fr): mb.pop()
    for j, k in enumerate((0, 2, 4)):
        a = k / 6 * 2 * math.pi + 0.3 + math.pi / 6; r = FAIR_R + 5.5
        org = (fx + math.cos(a) * r, fy - math.sin(a) * r, 0.0)
        M = Tm(math.cos(a) * r, -math.sin(a) * r, 0) @ Rz(-a)
        sat.push(M); sinn.push(M); stall(sat, sinn, j, flat, org, -a); sat.pop(); sinn.pop()
    for mb in (wheel, wcars, wbase): mb.push(Tm(-FAIR_R - 16, -8.0, 0.0))
    ferris_wheel(wheel, wcars, wbase, flat)
    for mb in (wheel, wcars, wbase): mb.pop()
    # string lights: a mast in the middle, six poles round it, festoons out to them and between them
    poles = [(36 * math.cos(0.3 + math.pi / 6 + k * math.pi / 3), -36 * math.sin(0.3 + math.pi / 6 + k * math.pi / 3)) for k in range(6)]
    lights.tube((0, 0, 0), (0, 0, 9.0), 0.13, 10, "wood_pole", r1=0.1, caps=True)
    for (x, y) in poles: lights.tube((x, y, 0), (x, y, 6.3), 0.11, 8, "wood_pole", r1=0.09, caps=True)
    strings = [((0, 0, 8.7), (x, y, 6.0), 0.9) for (x, y) in poles] + ([((*poles[k], 6.0), (*poles[(k + 1) % 6], 6.0), 1.1) for k in range(6)] if not flat else [])
    nb = 0
    for (a, b, sag) in strings:
        a = np.array(a); b = np.array(b); Ls = np.linalg.norm(b - a)
        cur = lambda t: a + (b - a) * t - np.array([0, 0, sag * 4 * t * (1 - t)])
        lights.path([cur(t) for t in np.linspace(0, 1, 9 if flat else 17)], 0.008, 3, "plain_cable", smooth=False)
        n = int(Ls / 1.6)
        for i in range(1, n):
            p = cur(i / n) - np.array([0, 0, 0.07])
            if not flat or i % 3 == 0:
                lights.revolve([(0.0, -0.06), (0.04, -0.03), (0.035, 0.02), (0.0, 0.05)], 4, "plain_bulb", axis_frame=Tm(*p))
            if i % 4 == 2:
                lamp("fair_string_light_%03d" % nb, "POINT", (fx + p[0], fy + p[1], p[2]), 12, radius=0.05); nb += 1
    # fence round the fair with an entrance toward you, flags and an arch, a ticket booth
    phi_e = math.atan2(P["you"][1] - fy, P["you"][0] - fx); gap = 5.5 / 84.0; Rf = 84.0
    step = (3.2 if not flat else 6.4) / Rf; n = int((2 * math.pi - 2 * gap) / step)
    angs = [phi_e + gap + k * (2 * math.pi - 2 * gap) / n for k in range(n + 1)]
    for i, a in enumerate(angs):
        p = (Rf * math.cos(a), Rf * math.sin(a))
        fence.box((p[0], p[1], 0.58), (0.1, 0.1, 1.16), "paint_fence_white", skip="z", R=Rz(a))
        if i < len(angs) - 1:
            q = (Rf * math.cos(angs[i + 1]), Rf * math.sin(angs[i + 1]))
            for z in ((0.45, 1.0) if not flat else (1.0,)):
                fence.beam((p[0], p[1], z), (q[0], q[1], z), 0.04, 0.11, "paint_fence_white")
    for s in (-1, 1):
        a = phi_e + s * gap; p = np.array([Rf * math.cos(a), Rf * math.sin(a), 0.0])
        fence.box((p[0], p[1], 2.1), (0.22, 0.22, 4.2), "paint_fence_white", skip="z", R=Rz(a))
        out = np.array([math.cos(phi_e), math.sin(phi_e), 0.0]); tg = np.array([-math.sin(phi_e), math.cos(phi_e), 0.0])
        for kf in range(2):
            fp = p + out * 2.0 + tg * s * (1.2 + 1.6 * kf)
            flags.tube(fp, fp + np.array([0, 0, 7.0]), 0.04, 6, "metal_pole_alu", caps=True)
            fm = ["fabric_flag_red", "fabric_flag_blue", "fabric_flag_yellow", "fabric_flag_green"][(kf + (s > 0) * 2) % 4]
            wd = np.array([math.cos(2.6), math.sin(2.6), 0.0])   # flags stream to the north west in a light wind
            G = [[fp + np.array([0, 0, 6.85 - 0.75 * j / 3]) + wd * (1.2 * i / 6) + np.cross(wd, [0, 0, 1]) * 0.08 * math.sin(i * 1.3 + j * 0.2) * (i / 6)
                  for j in range(4)] for i in range(7)]
            for i in range(6):
                for j in range(3):
                    q = [G[i][j], G[i + 1][j], G[i + 1][j + 1], G[i][j + 1]]
                    flags.f([flags.v(x) for x in q], fm, smooth=True)
                    flags.f([flags.v(x) for x in q[::-1]], fm, smooth=True)
    pa = np.array([Rf * math.cos(phi_e - gap), Rf * math.sin(phi_e - gap), 3.7]); pb = np.array([Rf * math.cos(phi_e + gap), Rf * math.sin(phi_e + gap), 3.7])
    fence.beam(pa, pb, 0.06, 0.9, "fabric_red"); fence.beam(pa + np.array([0, 0, 0.5]), pb + np.array([0, 0, 0.5]), 0.08, 0.1, "paint_fence_white")
    fence.beam(pa - np.array([0, 0, 0.5]), pb - np.array([0, 0, 0.5]), 0.08, 0.1, "paint_fence_white")
    # ticket booth just inside the entrance
    ba = phi_e + 0.12; bp = (78.0 * math.cos(ba), 78.0 * math.sin(ba))
    sat.push(Tm(bp[0], bp[1], 0) @ Rz(phi_e + math.pi))
    sat.box((0, 0, 1.1), (1.6, 1.6, 2.2), "paint_stall_white", skip="zZx")
    sat.quad((-0.8, -0.8, 0), (-0.8, 0.8, 0), (-0.8, 0.8, 1.0), (-0.8, -0.8, 1.0), "paint_stall_white", out=(-1, 0, 0))
    sat.quad((-0.8, -0.8, 1.9), (-0.8, 0.8, 1.9), (-0.8, 0.8, 2.2), (-0.8, -0.8, 2.2), "paint_stall_white", out=(-1, 0, 0))
    sat.box((0, 0, 2.28), (2.0, 2.0, 0.16), "fabric_red")
    sat.pop()
    sinn.push(Tm(bp[0], bp[1], 0) @ Rz(phi_e + math.pi))
    for s in (-1, 1): sinn.box((-0.8, s * 0.72, 1.45), (0.06, 0.16, 0.9), "paint_stall_white")
    sinn.quad((-0.6, -0.78, 0), (-0.6, 0.78, 0), (-0.6, 0.78, 2.18), (-0.6, -0.78, 2.18), "wood_plywood_dark", out=(-1, 0, 0))
    sinn.box((-0.85, 0, 1.02), (0.3, 1.7, 0.04), "wood_table")
    sinn.pop()
    lamp("fair_ticket_booth_light", "POINT", wloc((fx, fy), 0.0, (bp[0] - 1.1 * math.cos(phi_e + math.pi), bp[1] - 1.1 * math.sin(phi_e + math.pi), 2.0)), 15)
    # fair dressing: a row of portable toilets by the entrance, picnic tables by the stalls, trash drums round the ring
    ex = MB()
    for k in range(4):
        a = phi_e + 0.62 + k * 1.45 / 78.0; p = (78.0 * math.cos(a), 78.0 * math.sin(a))
        ex.push(Tm(p[0], p[1], 0) @ Rz(a + math.pi))
        ex.box((0, 0, 1.12), (1.12, 1.12, 2.24), "paint_stall_blue", skip="z")
        ex.box((0, 0, 2.3), (1.2, 1.2, 0.12), "plain_table_white")
        ex.box((0.565, 0, 1.05), (0.02, 0.8, 1.9), "paint_stall_blue"); ex.box((0.58, 0.3, 1.1), (0.03, 0.06, 0.12), "plain_case_black")
        ex.pop()
    for j, k in enumerate((0, 2, 4)):
        a = k / 6 * 2 * math.pi + 0.3 + math.pi / 6; r = FAIR_R - 6.0
        for dt in ((-0.07, 0.07) if not flat else (0.07,)):
            b = a + dt; ex.push(Tm(r * math.cos(b), -r * math.sin(b), 0)); picnic_table(ex, 0, 0, -b + math.pi / 2); ex.pop()
    for k in range(6 if not flat else 3):
        a = 0.3 + k * math.pi / 3 + math.pi / 2 * 0.5; p = (FAIR_R * math.cos(a), -FAIR_R * math.sin(a))
        ex.revolve([(0.29, 0.0), (0.29, 0.88), (0.30, 0.89), (0.30, 0.92), (0.27, 0.93), (0.0, 0.95)], 12, "paint_drum_green", axis_frame=Tm(p[0], p[1], 0))
    return dict(atlas=[("fair_tents", at), ("fair_stalls", sat), ("fair_wheel_base", wbase)],
                vertex=[("fair_tents_inner", inn), ("fair_tent_frames", fr), ("fair_stalls_inner", sinn), ("fair_wheel", wheel), ("fair_wheel_cars", wcars),
                        ("fair_lights", lights), ("fair_fence", fence), ("fair_flags", flags), ("fair_dressing", ex)], loc=(fx, fy, 0.0), rot=0.0)

# ------------------------------------------------------------------ people: posed, faceless, about 1,400 triangles each, facing minus y
POSES = [
    dict(kind="stand", h=1.78, arms=(0.06, 0.12), sleeves="short", legs="pants", hair="short"),
    dict(kind="walk", h=1.66, phase=1, sleeves="long", legs="pants", hair="long"),
    dict(kind="walk", h=1.18, phase=-1, child=True, sleeves="short", legs="shorts", hair="short"),
    dict(kind="sit", h=1.74, sleeves="short", legs="pants", hair="short"),
    dict(kind="point", h=1.72, sleeves="long", legs="pants", hair="cap"),
    dict(kind="walk", h=1.80, phase=-1, sleeves="short", legs="shorts", hair="short"),
    dict(kind="stand", h=1.68, arms=(0.1, 0.4), lean=0.14, sleeves="long", legs="pants", hair="short", knees=0.12),
    dict(kind="phone", h=1.70, sleeves="long", legs="pants", hair="long"),
]
def person_skeleton(p):
    s = p["h"] / 1.75; child = p.get("child", False); hs = 1.22 if child else 1.0
    if child: s = p["h"] / 1.60   # a child: shorter legs and torso for the height, a larger head
    def leg(hip, th, tk):
        L1, L2 = 0.44 * s, 0.43 * s
        kn = hip + L1 * np.array([0, -math.sin(th), -math.cos(th)]); a2 = th - tk
        an = kn + L2 * np.array([0, -math.sin(a2), -math.cos(a2)])
        toe = an + np.array([0, -0.15 * s, -0.045 * s])
        return kn, an, toe
    def arm(sh, ts, te, ab=0.07):
        L1, L2 = 0.29 * s, 0.25 * s; d1 = np.array([math.sin(ab) * np.sign(sh[0]), -math.sin(ts), -math.cos(ts)]); d1 /= np.linalg.norm(d1)
        el = sh + L1 * d1; a2 = ts + te; d2 = np.array([math.sin(ab * 0.6) * np.sign(sh[0]), -math.sin(a2), -math.cos(a2)]); d2 /= np.linalg.norm(d2)
        wr = el + L2 * d2; hd = wr + 0.085 * s * d2
        return el, wr, hd
    k = p["kind"]; th = dict(l=(0.0, 0.0), r=(0.0, 0.0)); ar = dict(l=(0.05, 0.12), r=(0.05, 0.12))
    if k == "stand": a = p.get("arms", (0.06, 0.12)); kn = p.get("knees", 0.0); th = dict(l=(kn * 0.5, kn), r=(kn * 0.5, kn)); ar = dict(l=a, r=a)
    if k == "walk":
        f = p["phase"]; th = dict(l=(0.36 * f, 0.08 if f > 0 else 0.42), r=(-0.36 * f, 0.42 if f > 0 else 0.08)); ar = dict(l=(-0.32 * f, 0.25), r=(0.32 * f, 0.25))
    if k == "sit": th = dict(l=(1.52, 1.5), r=(1.46, 1.38)); ar = dict(l=(0.55, 0.95), r=(0.5, 1.0))
    if k == "point": ar = dict(l=(0.05, 0.15), r=(2.35, 0.1))
    if k == "phone": ar = dict(l=(0.05, 0.15), r=(0.35, 1.95))
    hipz = 0.93 * s
    pel = np.array([0, 0, hipz + 0.03 * s]); lean = p.get("lean", 0.0) + (0.04 if k == "walk" else 0.0)
    up = lambda z: pel + np.array([0, -math.sin(lean) * (z - pel[2]), math.cos(lean) * (z - pel[2])])
    J = {"pelvis": pel, "waist": up(1.08 * s), "chest": up(1.28 * s), "upchest": up(1.39 * s), "neck0": up(1.46 * s), "neck1": up(1.52 * s)}
    hd = 0.095 * s * hs
    J["chin"] = up(1.52 * s + 0.045 * s * hs) + np.array([0, -0.012, 0]); J["head"] = up(1.52 * s + 0.12 * s * hs); J["crown"] = up(1.52 * s + 0.2 * s * hs)
    if k == "phone": J["head"] += np.array([0, -0.03, -0.01]); J["crown"] += np.array([0, -0.05, -0.02])
    for side, sx in (("l", -1), ("r", 1)):
        hip = np.array([sx * 0.09 * s, 0, hipz])
        kn, an, toe = leg(hip, *th[side])
        J["hip" + side], J["knee" + side], J["ankle" + side], J["toe" + side] = hip, kn, an, toe
        sh = up(1.42 * s) + np.array([sx * 0.185 * s * (1.0 if not child else 0.92), 0, 0])
        el, wr, hd_ = arm(sh, *ar[side])
        J["sh" + side], J["elbow" + side], J["wrist" + side], J["hand" + side] = sh, el, wr, hd_
    if k == "sit":   # seat height 0.45: drop the body until the hips sit there, feet on the floor
        dz = (0.45 + 0.075 * s) - J["hipl"][2]
        for n_ in J:
            if not (n_.startswith("knee") or n_.startswith("ankle") or n_.startswith("toe")): J[n_] = J[n_] + np.array([0, 0, dz])
        for side in ("l", "r"):
            hip = J["hip" + side]; L2 = 0.43 * s
            kz = 0.075 * s + L2; kn = np.array([hip[0], hip[1] - math.sqrt(max(0.01, (0.44 * s) ** 2 - (hip[2] - kz) ** 2)), kz]); an = np.array([kn[0], kn[1] - 0.04, 0.075 * s])
            J["knee" + side], J["ankle" + side], J["toe" + side] = kn, an, an + np.array([0, -0.15 * s, -0.045 * s])
    zmin = min(J["anklel"][2], J["ankler"][2]) - 0.075 * s
    if k != "sit":
        for n_ in J: J[n_] = J[n_] - np.array([0, 0, zmin])
    R = {"pelvis": 0.15, "waist": 0.13, "chest": 0.15, "upchest": 0.14, "neck0": 0.055, "neck1": 0.05, "chin": 0.07 * hs, "head": 0.098 * hs, "crown": 0.072 * hs,
         "hipl": 0.088, "kneel": 0.056, "anklel": 0.043, "toel": 0.04, "shl": 0.058, "elbowl": 0.042, "wristl": 0.032, "handl": 0.038}
    for n_ in list(R):
        if n_.endswith("l") and n_[:-1] + "r" not in R and n_ not in ("pelvis",): R[n_[:-1] + "r"] = R[n_]
    R = {k_: v * s for k_, v in R.items()}
    if p.get("child"): R["pelvis"] *= 0.95
    E = [("pelvis", "waist"), ("waist", "chest"), ("chest", "upchest"), ("upchest", "neck0"), ("neck0", "neck1"), ("neck1", "chin"), ("chin", "head"), ("head", "crown")]
    for sd in ("l", "r"):
        E += [("pelvis", "hip" + sd), ("hip" + sd, "knee" + sd), ("knee" + sd, "ankle" + sd), ("ankle" + sd, "toe" + sd),
              ("upchest", "sh" + sd), ("sh" + sd, "elbow" + sd), ("elbow" + sd, "wrist" + sd), ("wrist" + sd, "hand" + sd)]
    return J, R, E, s

def make_person(i, flat):
    p = POSES[i]; J, R, E, s = person_skeleton(p)
    names = list(J); me = bpy.data.meshes.new("person_%d" % i)
    me.from_pydata([tuple(J[n]) for n in names], [(names.index(a), names.index(b)) for a, b in E], [])
    o = bpy.data.objects.new("person_%d" % i, me); bpy.context.scene.collection.objects.link(o)
    sk = o.modifiers.new("skin", "SKIN"); sk.use_smooth_shade = True; sk.branch_smoothing = 0.6
    sv = me.skin_vertices[0].data
    for k, n in enumerate(names):
        sv[k].radius = (R[n], R[n])
        sv[k].use_root = (n == "pelvis")
    o.modifiers.new("sub", "SUBSURF").levels = 2
    C.apply_all([o])
    # flatten the torso front to back, give the feet a flatter sole
    co = np.zeros(len(me.vertices) * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    zl, zh = J["pelvis"][2] - 0.08 * s, J["neck0"][2]
    mask = (co[:, 2] > zl) & (co[:, 2] < zh) & (np.abs(co[:, 0]) < 0.17 * s)
    yc = np.interp(co[:, 2], [J["pelvis"][2], J["upchest"][2]], [J["pelvis"][1], J["upchest"][1]])
    co[mask, 1] = yc[mask] + (co[mask, 1] - yc[mask]) * 0.7
    if p["kind"] != "sit": co[:, 2] = np.maximum(co[:, 2], 0.0)
    me.vertices.foreach_set("co", co.ravel()); me.update()
    # clean hems: cut the dense mesh along the clothing lines first, give each face its material, then decimate
    # with the hem vertices held so the lines stay straight
    zw = J["waist"][2] - 0.035 * s; hc = J["head"]
    planes = {"waist": (np.array([0, 0, zw]), np.array([0, 0, 1.0]))}
    for sd in ("l", "r"):
        sh, el, wr, hip, kn, an = J["sh" + sd], J["elbow" + sd], J["wrist" + sd], J["hip" + sd], J["knee" + sd], J["ankle" + sd]
        d = el - sh; planes["sleeve" + sd] = (sh + 0.55 * d, d / np.linalg.norm(d))
        d = wr - el; planes["cuff" + sd] = (el + 0.93 * d, d / np.linalg.norm(d))
        d = kn - hip; planes["short" + sd] = (hip + 0.72 * d, d / np.linalg.norm(d))
        d = an - kn; planes["shoe" + sd] = (kn + 0.9 * d, d / np.linalg.norm(d))
    hn = {"cap": np.array([0, 0, 1.0]), "long": np.array([0, 0.7, 0.71]), "short": np.array([0, 0.5, 0.87])}[p["hair"]]
    planes["hair"] = (hc + {"cap": np.array([0, 0, 0.035]), "long": np.array([0, 0, 0.012]), "short": np.array([0, 0.0, 0.032])}[p["hair"]] * s, hn / np.linalg.norm(hn))
    use = ["waist", "hair"] + [k + sd for sd in ("l", "r") for k in (("sleeve",) if p["sleeves"] == "short" else ("cuff",)) + (("short",) if p["legs"] == "shorts" else ()) + ("shoe",)]
    bm = bmesh.new(); bm.from_mesh(me)
    for k in use:
        co_, no_ = planes[k]
        bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], dist=1e-5, plane_co=tuple(co_), plane_no=tuple(no_))
    bm.to_mesh(me); bm.free(); me.update()
    look = ["plain_p%d_skin" % i, "fabric_p%d_top" % i, "fabric_p%d_bottom" % i, "plain_p%d_shoe" % i, "plain_p%d_hair" % i]
    for m in look: me.materials.append(MATS[m])
    bones = []
    for a_, b_ in E:
        part = "torso"
        if a_.startswith("neck") or b_ in ("chin",) or a_ in ("chin", "head"): part = "head"
        if a_.startswith("hip") and b_.startswith("knee"): part = "thigh"
        if a_ == "pelvis" and b_.startswith("hip"): part = "hips"
        if a_.startswith("knee"): part = "shin"
        if a_.startswith("ankle"): part = "foot"
        if a_.startswith("sh"): part = "upper"
        if a_.startswith("elbow"): part = "fore"
        if a_.startswith("wrist"): part = "hand"
        bones.append((J[a_], J[b_], part, a_[-1] if a_[-1] in "lr" and a_ not in ("pelvis",) else (b_[-1] if b_[-1] in "lr" else "")))
    cen = np.array([np.array(q.center) for q in me.polygons]); best = np.full(len(cen), 1e9); lab = np.empty(len(cen), object); sid = np.empty(len(cen), object)
    for (a_, b_, part, sd) in bones:
        d = b_ - a_; t = np.clip(((cen - a_) @ d) / max(1e-9, d @ d), 0, 1); dist = np.linalg.norm(cen - (a_ + np.outer(t, d)), axis=1)
        w = dist < best; best[w] = dist[w]; lab[w] = part; sid[w] = sd
    side = lambda k, c: float(np.dot(c - planes[k][0], planes[k][1]))
    mi = np.zeros(len(cen), np.int32)
    for k, part in enumerate(lab):
        c = cen[k]; sd = sid[k] or "l"; m = 0
        if part in ("torso", "hips"): m = 1 if side("waist", c) > 0 else 2
        if part == "upper": m = 1 if (p["sleeves"] == "long" or side("sleeve" + sd, c) < 0) else 0
        if part == "fore": m = 1 if (p["sleeves"] == "long" and side("cuff" + sd, c) < 0) else 0
        if part == "thigh": m = 2 if (p["legs"] == "pants" or side("short" + sd, c) < 0) else 0
        if part == "shin": m = (2 if p["legs"] == "pants" else 0) if side("shoe" + sd, c) < 0 else 3
        if part == "foot": m = 3
        if part == "head": m = 4 if side("hair", c) > 0 else (1 if p["hair"] == "cap" and side("hair", c) > -0.004 else 0)
        if part == "head" and p["hair"] == "cap" and side("hair", c) > 0: m = 1
        mi[k] = m
    me.polygons.foreach_set("material_index", mi); me.update()
    # hold the hem vertices, decimate the rest
    vg = o.vertex_groups.new(name="free"); hem = set()
    vm = {}
    for q in me.polygons:
        for v in q.vertices: vm.setdefault(v, set()).add(q.material_index)
    free = [v for v, ms in vm.items() if len(ms) == 1]
    vg.add(free, 1.0, "REPLACE")
    tris = sum(len(q.vertices) - 2 for q in me.polygons); target = 1400 if not flat else 420
    if tris > target * 1.03:
        d = o.modifiers.new("dec", "DECIMATE"); d.ratio = target / tris; d.use_collapse_triangulate = True
        d.vertex_group = "free"; d.vertex_group_factor = 1.0; C.apply_all([o])
        t2 = sum(len(q.vertices) - 2 for q in me.polygons)
        if t2 > target * 1.05:   # the held hems kept too many: a second pass without them
            d = o.modifiers.new("dec2", "DECIMATE"); d.ratio = target / t2; d.use_collapse_triangulate = True; C.apply_all([o])
    o.vertex_groups.clear()
    o["instanced"] = True
    return o

# ------------------------------------------------------------------ cars: lofted bodies, front toward plus x
def loft(mb, xs, sect, mats, caps=True, cap_mat=None):
    """Loft half sections (right side, y >= 0, from bottom centre round to top centre) along x, mirrored to the left."""
    S = [sect(x) for x in xs]; n = len(S[0])
    for side in (1, -1):
        R_ = [[mb.v((x, side * y, z)) for (y, z, _) in S[i]] for i, x in enumerate(xs)]
        for i in range(len(xs) - 1):
            for k in range(n - 1):
                m = S[i][k][2]
                (y0, z0), (y1, z1) = S[i][k][:2], S[i][k + 1][:2]
                out = (0, side * (z1 - z0), -(y1 - y0))
                mb.f([R_[i][k], R_[i][k + 1], R_[i + 1][k + 1], R_[i + 1][k]], mats[m], smooth=True, out=out)
        if caps:
            for i, sgn in ((0, -1), (len(xs) - 1, 1)):
                ring = R_[i] if side > 0 else R_[i][::-1]
                mb.f(ring, cap_mat or mats[S[i][0][2]], out=(sgn, 0, 0))

def interp(x, X, Y): return float(np.interp(x, X, Y))

def make_car(kind, flat):
    mb = MB(); mats = {0: "paint_car_sedan" if kind == "sedan" else "paint_car_pickup", 1: "glass_car", 2: "plain_underbody", 3: "rubber_trim"}
    if kind == "sedan":
        L, W, wb, rt, tw = 4.86, 1.86, 2.83, 0.33, 0.225; ax = (1.47, 1.47 - wb); Ra = 0.40
        X = [-2.43, -2.40, -2.30, -2.0, -1.62, -1.0, 0.0, 1.0, 1.9, 2.25, 2.40, 2.43]
        ZT = [0.62, 0.80, 0.93, 0.975, 0.98, 0.95, 0.93, 0.905, 0.84, 0.78, 0.70, 0.56]
        ZB = [0.42, 0.33, 0.29, 0.29, 0.28, 0.27, 0.27, 0.27, 0.28, 0.29, 0.32, 0.40]
        roof = dict(X=[-1.64, -1.4, -0.95, -0.4, 0.15, 0.6, 1.0], Z=[0.975, 1.18, 1.41, 1.445, 1.425, 1.2, 0.905])
        glass_top = lambda x: x > 0.16 or x < -0.96
    else:
        L, W, wb, rt, tw = 5.90, 2.03, 3.68, 0.40, 0.27; ax = (1.72, 1.72 - wb); Ra = 0.48
        X = [-0.98, 0.0, 0.7, 1.4, 2.3, 2.75, 2.92, 2.95]
        ZT = [1.15, 1.13, 1.12, 1.15, 1.16, 1.13, 1.02, 0.78]
        ZB = [0.36, 0.36, 0.36, 0.36, 0.37, 0.40, 0.46, 0.55]
        roof = dict(X=[-0.96, -0.94, -0.6, 0.0, 0.42, 0.78], Z=[1.12, 1.88, 1.92, 1.91, 1.6, 1.13])
        glass_top = lambda x: x > 0.02 or x < -0.945
    def zb(x):
        z = interp(x, X, ZB)
        for a in ax:
            if abs(x - a) < Ra: z = max(z, rt + math.sqrt(Ra * Ra - (x - a) ** 2) * 0.95)
        return z
    def hw(x, xa, xb):
        e = min(x - xa, xb - x); return W / 2 * (1 - 0.07 * max(0, 1 - e / 0.45) ** 2)
    def sect_body(x, xa, xb):
        w = hw(x, xa, xb); b = zb(x); t = interp(x, X, ZT)
        return [(0.0, b, 2), (w - 0.06, b, 2), (w - 0.01, b + 0.05, 0), (w, b + 0.12, 0), (w, t - 0.12, 0), (w - 0.025, t - 0.03, 0), (w - 0.09, t, 0), (0.0, t + 0.012, 0)]
    def stations(xa, xb, extra=()):
        xs = set(np.round(np.linspace(xa, xb, 18 if not flat else 8), 4))
        for a in ax:
            for t in np.linspace(-Ra, Ra, 11 if not flat else 5):
                if xa < a + t < xb: xs.add(round(a + t, 4))
        for e in extra:
            if xa < e < xb: xs.add(round(e, 4))
        for e in (xa + 0.06, xb - 0.06): xs.add(round(e, 4))
        return sorted(xs)
    if kind == "sedan":
        xa, xb = -L / 2, L / 2
        loft(mb, stations(xa, xb, X), lambda x: sect_body(x, xa, xb), mats, cap_mat=mats[0])
    else:
        xa, xb = -0.98, 2.95; loft(mb, stations(xa, xb, X), lambda x: sect_body(x, xa, xb), mats, cap_mat=mats[0])
        ba, bb = -2.95, -1.02
        def sect_bed(x):
            w = hw(x, ba - 0.3, bb + 2.0); b = zb(x) if x > ax[1] - Ra - 0.05 else interp(x, [-2.95, -2.6], [0.52, 0.40])
            return [(0.0, b, 2), (w - 0.06, b, 2), (w - 0.01, b + 0.05, 0), (w, b + 0.12, 0), (w, 1.08, 0), (w - 0.02, 1.13, 0), (w - 0.075, 1.13, 0), (w - 0.075, 0.80, 0), (0.0, 0.80, 0)]
        loft(mb, stations(ba, bb), sect_bed, mats, cap_mat=mats[0])
    # greenhouse: glass sides between pillars, glass top over the windscreen and the rear window
    RX, RZ = roof["X"], roof["Z"]; ga, gb = RX[0], RX[-1]
    def sect_g(x):
        base = interp(x, X, ZT) if kind == "sedan" else 1.12; top = max(base + 0.004, interp(x, RX, RZ)); w0 = hw(x, -L / 2, L / 2) - 0.07; w1 = w0 - 0.2
        pil = (kind == "sedan" and (-0.36 < x < -0.2 or x < -0.98)) or (kind == "pickup" and (x < -0.86 or -0.02 < x < 0.05))
        tm = 1 if glass_top(x) else 0
        return [(w0, base, 0 if pil else 1), (w1 + 0.02, top - 0.035, 0), (w1 - 0.05, top, tm), (0.0, top + 0.01, tm)]
    gx = sorted(set(np.round(np.linspace(ga, gb, 22 if not flat else 9), 4)) | set(RX) | {-0.36, -0.2, -0.98, -0.86, -0.02, 0.05, 0.16, -0.96})
    gx = [x for x in gx if ga <= x <= gb]
    loft(mb, gx, sect_g, mats, caps=False)
    # under tray between the wheels so the body does not look hollow
    mb.box(((xa + xb) / 2 if kind == "sedan" else 0.0, 0, 0.3), ((xb - xa) * 0.92 if kind == "sedan" else 5.5, W - 0.28, 0.16), "plain_underbody")
    # wheels: tyre, rim with five spokes, a dark well behind
    for a in ax:
        for sy in (-1, 1):
            yo = sy * (W / 2 - tw / 2 - 0.02)
            M = Tm(a, yo, rt) @ Rx(-sy * math.pi / 2)
            prof = [(rt * 0.64, -tw / 2 + 0.01), (rt * 0.88, -tw / 2), (rt * 0.98, -tw * 0.42), (rt, -tw * 0.2), (rt, tw * 0.2), (rt * 0.98, tw * 0.42), (rt * 0.88, tw / 2), (rt * 0.64, tw / 2 - 0.01)]
            if flat: prof = [prof[0], prof[2], prof[5], prof[7]]
            mb.revolve(prof, 24 if not flat else 12, "rubber_tyre", axis_frame=M)
            mb.revolve([(rt * 0.64, tw / 2 - 0.01), (rt * 0.6, tw / 2 - 0.035), (rt * 0.2, tw / 2 - 0.05), (0.0, tw / 2 - 0.03)], 20 if not flat else 10, "metal_rim", axis_frame=M)
            mb.revolve([(rt * 0.64, -tw / 2 + 0.01), (0.0, -tw / 2 + 0.03)], 12, "plain_underbody", axis_frame=M)
            if not flat:
                for k in range(5):
                    t = 2 * math.pi * k / 5
                    p0 = np.array(M[:3, :3] @ np.array([rt * 0.18 * math.cos(t), rt * 0.18 * math.sin(t), tw / 2 - 0.035])) + M[:3, 3]
                    p1 = np.array(M[:3, :3] @ np.array([rt * 0.6 * math.cos(t), rt * 0.6 * math.sin(t), tw / 2 - 0.03])) + M[:3, 3]
                    mb.beam(p0, p1, 0.045, 0.025, "metal_rim", up=tuple(M[:3, :3] @ np.array([0, 0, 1.0])))
    # lights, grille, plates, mirrors, handles, bumpers
    fz = interp(xb - 0.02, X, ZT); w = W / 2
    if flat:   # the lite car keeps only its lamps and plates
        for sy in (-1, 1):
            mb.box((xb - 0.06, sy * (w - 0.3), 0.7 if kind == "sedan" else 0.98), (0.1, 0.4, 0.12), "glass_headlight")
            mb.box(((xa if kind == "sedan" else -2.95) + 0.04, sy * (w - 0.2), 0.84 if kind == "sedan" else 0.95), (0.06, 0.3, 0.14), "glass_taillight")
        mb.box((xb + 0.005, 0, 0.52), (0.02, 0.5, 0.12), "plain_plate"); mb.box(((xa if kind == "sedan" else -2.95) - 0.005, 0, 0.62), (0.02, 0.52, 0.12), "plain_plate")
    elif kind == "sedan":
        for sy in (-1, 1):
            mb.box((xb - 0.1, sy * (w - 0.28), 0.68), (0.16, 0.42, 0.11), "glass_headlight")
            mb.box((xa + 0.06, sy * (w - 0.24), 0.84), (0.08, 0.42, 0.12), "glass_taillight")
            mb.box((xa + 0.05, sy * (w - 0.46), 0.84), (0.08, 0.06, 0.1), "glass_indicator")
            mb.box((0.86, sy * (w + 0.075), 1.0), (0.11, 0.15, 0.095), mats[0]); mb.box((0.88, sy * (w + 0.13), 1.0), (0.012, 0.03, 0.07), "glass_car")
            mb.box((0.88, sy * (w + 0.015), 0.97), (0.06, 0.05, 0.035), "rubber_trim")
            for xh_ in (0.35, -0.75): mb.box((xh_, sy * (w + 0.005), 0.86), (0.16, 0.025, 0.03), "metal_chrome")
        mb.box((xb - 0.01, 0, 0.52), (0.06, 0.9, 0.16), "rubber_trim")
        mb.box((xb, 0, 0.52), (0.02, 0.5, 0.12), "plain_plate"); mb.box((xa - 0.005, 0, 0.62), (0.02, 0.52, 0.12), "plain_plate")
        mb.box((xa + 0.02, 0, 0.42), (0.08, W - 0.3, 0.1), "rubber_trim")
        mb.tube((xa + 0.05, -0.55, 0.32), (xa - 0.04, -0.55, 0.32), 0.035, 8, "metal_chrome", caps=True)
    else:
        for sy in (-1, 1):
            mb.box((xb - 0.04, sy * (w - 0.3), 0.98), (0.1, 0.4, 0.17), "glass_headlight")
            mb.box((-2.94, sy * (w - 0.08), 0.95), (0.06, 0.13, 0.32), "glass_taillight")
            mb.box((0.62, sy * (w + 0.09), 1.35), (0.26, 0.12, 0.2), "rubber_trim"); mb.tube((0.62, sy * w, 1.3), (0.62, sy * (w + 0.06), 1.3), 0.02, 5, "rubber_trim")
            for xh_ in (0.35, -0.55): mb.box((xh_, sy * (w + 0.005), 1.02), (0.18, 0.025, 0.04), "rubber_trim")
            mb.box((-1.6, sy * (w + 0.02), 0.6), (0.08, 0.02, 0.04), "glass_indicator")
        mb.box((xb - 0.02, 0, 0.86), (0.06, 1.1, 0.34), "rubber_trim")
        for k in range(4): mb.box((xb + 0.015, 0, 0.74 + 0.08 * k), (0.02, 1.0, 0.03), "metal_chrome")
        mb.box((xb + 0.06, 0, 0.5), (0.14, W - 0.06, 0.2), "metal_chrome"); mb.box((xb + 0.08, 0, 0.5), (0.02, 0.52, 0.12), "plain_plate")
        mb.box((-2.99, 0, 0.46), (0.16, W - 0.1, 0.16), "metal_chrome"); mb.box((-2.965, 0, 0.72), (0.02, 0.52, 0.12), "plain_plate")
        mb.box((-2.96, 0, 1.0), (0.02, 0.3, 0.05), "metal_chrome")
        for sy in (-1, 1): mb.box((-1.02, sy * (w - 0.04), 0.96), (0.03, 0.06, 0.32), "rubber_trim")
    o = build(mb, "car_" + kind)
    o["instanced"] = True
    return o

# ------------------------------------------------------------------ the radio tower parts
def make_tower_section(flat):
    """6 m of a three legged lattice, leg circumradius 1.0 m (the web scales x and y per section: 3.2 at the base, 0.7 at
    300 ft, as the code's taper), zig zag bracing on each face, a horizontal at the top, a ladder and a coax run."""
    mb = MB(); H = 6.0; Rl = 1.0
    leg = lambda i, z: np.array([Rl * math.cos(2 * math.pi * i / 3), -Rl * math.sin(2 * math.pi * i / 3), z])
    for i in range(3):
        mb.tube(leg(i, 0), leg(i, H), 0.055, 8 if not flat else 6, "paint_tower")
        for z in (0.03, H - 0.03): mb.tube(leg(i, z - 0.03), leg(i, z + 0.03), 0.085, 8 if not flat else 6, "metal_tower_steel", caps=True)
        a, b = leg(i, 0), leg((i + 1) % 3, 0)
        npan = 4
        for k in range(npan):
            z0, z1 = H * k / npan, H * (k + 1) / npan
            p, q = (a, b) if k % 2 == 0 else (b, a)
            mb.tube(p + np.array([0, 0, z0]), q + np.array([0, 0, z1]), 0.028, 6 if not flat else 4, "paint_tower")
        mb.tube(a + np.array([0, 0, H - 0.08]), b + np.array([0, 0, H - 0.08]), 0.03, 6 if not flat else 4, "paint_tower")
        if not flat: mb.tube(a + np.array([0, 0, H / 2]), b + np.array([0, 0, H / 2]), 0.022, 5, "paint_tower")
    # ladder on the face between legs 0 and 1, coax up leg 2
    a, b = leg(0, 0), leg(1, 0); m = (a + b) / 2; t = (b - a) / np.linalg.norm(b - a); n = np.cross(t, [0, 0, 1.0]); n /= np.linalg.norm(n)
    if np.dot(n, m) < 0: n = -n
    for s in (-1, 1): mb.tube(m + t * s * 0.2 + n * 0.12, m + t * s * 0.2 + n * 0.12 + np.array([0, 0, H]), 0.016, 5, "metal_tower_steel")
    if not flat:
        for k in range(20): z = 0.15 + k * 0.3; mb.tube(m - t * 0.2 + n * 0.12 + np.array([0, 0, z]), m + t * 0.2 + n * 0.12 + np.array([0, 0, z]), 0.01, 4, "metal_tower_steel")
    for k in range(3):
        c = leg(2, 0) * 0.86 + np.array([0.0, 0.05 * (k - 1), 0]); mb.tube(c, c + np.array([0, 0, H]), 0.02, 6, "plain_cable")
    o = build(mb, "tower_section"); o["instanced"] = True; return o

def make_tower_top(flat):
    """The top: a 3 m tapering lattice at the code's top width (leg circumradius 0.7 m), a platform, six panel antennas
    on pipe mounts, a microwave dish, the mast to 8.2 m and the red obstruction light housing on it."""
    mb = MB(); Rl0, Rl1, H = 0.7, 0.55, 3.0
    leg = lambda i, z: np.array([(Rl0 + (Rl1 - Rl0) * z / H) * math.cos(2 * math.pi * i / 3), -(Rl0 + (Rl1 - Rl0) * z / H) * math.sin(2 * math.pi * i / 3), z])
    for i in range(3):
        mb.tube(leg(i, 0), leg(i, H), 0.05, 8, "paint_tower")
        for k in range(2):
            z0, z1 = H * k / 2, H * (k + 1) / 2; a0, b1 = leg(i, z0), leg((i + 1) % 3, z1)
            if k % 2: a0, b1 = leg((i + 1) % 3, z0), leg(i, z1)
            mb.tube(a0, b1, 0.026, 6, "paint_tower")
    mb.tube((0, 0, H - 0.06), (0, 0, H + 0.02), 0.95, 3, "metal_deck_plate", caps=True)
    for i in range(3):   # handrail on the platform
        a, b = leg(i, H) * np.array([1.55, 1.55, 1.0]), leg((i + 1) % 3, H) * np.array([1.55, 1.55, 1.0])
        for z in (0.55, 1.05): mb.tube(a + np.array([0, 0, z]), b + np.array([0, 0, z]), 0.02, 5, "metal_tower_steel")
        mb.tube(a, a + np.array([0, 0, 1.05]), 0.025, 5, "metal_tower_steel")
    for i in range(3):   # two panel antennas per sector, on pipe mounts below the platform
        ang = 2 * math.pi * (i + 0.5) / 3; d = np.array([math.cos(ang), -math.sin(ang), 0.0]); sd = np.cross([0, 0, 1.0], d)
        for s in (-1, 1):
            c = d * 0.95 + sd * s * 0.3 + np.array([0, 0, 1.35])
            mb.tube(c - d * 0.25 + np.array([0, 0, -0.9]), c - d * 0.25 + np.array([0, 0, 0.9]), 0.03, 6, "metal_tower_steel")
            R = np.eye(4); R[:3, 0] = sd; R[:3, 1] = d; R[:3, 2] = [0, 0, 1.0]
            mb.box(tuple(c), (0.3, 0.12, 1.4), "plain_antenna", R=R)
            for z in (-0.5, 0.5): mb.beam(c - d * 0.25 + np.array([0, 0, z]), c - d * 0.06 + np.array([0, 0, z]), 0.03, 0.03, "metal_tower_steel")
    dd = np.array([math.cos(0.2), -math.sin(0.2), 0]); dc = dd * 0.9 + np.array([0, 0, 0.6])
    mb.revolve([(0.0, 0.0), (0.3, 0.02), (0.34, 0.12), (0.34, 0.2), (0.0, 0.22)], 16, "plain_antenna", axis_frame=Tm(*dc) @ Rz(-0.2) @ Ry(math.pi / 2))
    mb.tube((0, 0, H), (0, 0, 8.0), 0.09, 10, "metal_tower_steel", caps=True)
    for z in (5.0, 6.5): mb.tube((0.0, 0.0, z), (0.0, 0.55, z), 0.02, 5, "metal_tower_steel"); mb.tube((0.0, 0.55, z - 0.6), (0.0, 0.55, z + 0.9), 0.018, 5, "plain_antenna")
    mb.revolve([(0.0, 7.98), (0.16, 7.98), (0.16, 8.06), (0.1, 8.08)], 12, "metal_tower_steel")
    mb.revolve([(0.1, 8.08), (0.1, 8.2), (0.085, 8.3), (0.05, 8.36), (0.0, 8.38)], 12, "glass_beacon_red")
    mb.revolve([(0.0, 8.38), (0.03, 8.385), (0.0, 8.44)], 6, "metal_tower_steel")
    o = build(mb, "tower_top"); o["instanced"] = True
    return o

# ------------------------------------------------------------------ the pilot's hard case
def _mbobj(mb, name):
    o = build(mb, name); return o
def _bevel(o, w, seg=3, angle=35):
    m = o.modifiers.new("bev", "BEVEL"); m.width = w; m.segments = seg; m.limit_method = "ANGLE"; m.angle_limit = math.radians(angle)
    m.harden_normals = False
def _bool(o, cutters):
    for c in cutters:
        m = o.modifiers.new("b", "BOOLEAN"); m.operation = "DIFFERENCE"; m.solver = "EXACT"; m.object = c
    C.apply_all([o])
    for c in cutters: bpy.data.objects.remove(c, do_unlink=True)
def _join(objs, name):
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs: o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    with bpy.context.temp_override(active_object=objs[0], selected_editable_objects=objs, selected_objects=objs):
        bpy.ops.object.join()
    o = objs[0]; o.name = name; o.data.name = name; return o

def make_case(flat):
    """Same outer size as the code's case (base 0.62 x 0.46 x 0.13, lid 0.05 thick); front toward minus y, hinge at the
    back, lid open 100 degrees, grey foam with pockets in the base and convoluted foam in the lid."""
    w, d, h, lt = CASE["w"], CASE["d"], CASE["h"], CASE["lid"]; parts = []
    def boxobj(name, c, size, mat, bevel=None, seg=3):
        mb = MB(); mb.box(c, size, mat); o = _mbobj(mb, name)
        if bevel: _bevel(o, bevel, seg); C.apply_all([o])
        return o
    base = boxobj("_cb", (0, 0, 0.006 + (h - 0.006) / 2), (w, d, h - 0.006), "paint_case_yellow", 0.022, 3 if not flat else 2)
    _bool(base, [boxobj("_cbi", (0, 0, 0.018 + 0.1), (w - 0.036, d - 0.036, 0.2), "paint_case_yellow", 0.01, 2)])
    rim = boxobj("_cr", (0, 0, h - 0.016), (w + 0.012, d + 0.012, 0.022), "paint_case_yellow", 0.02, 2)
    _bool(rim, [boxobj("_cri", (0, 0, h - 0.016), (w - 0.03, d - 0.03, 0.1), "paint_case_yellow")])
    foam = boxobj("_cf", (0, 0, 0.018 + (h - 0.008 - 0.018) / 2), (w - 0.038, d - 0.038, h - 0.008 - 0.018), "plain_foam")
    cut = []
    def cbox(c, s): cut.append(boxobj("_cc%d" % len(cut), c, s, "plain_foam", 0.006, 1))
    top = h - 0.008
    cbox((-0.12, 0.05, top), (0.26, 0.17, 0.13))
    cbox((-0.12, -0.135, top), (0.2, 0.095, 0.09))
    for x in (0.135, 0.215): cbox((x, 0.11, top), (0.07, 0.125, 0.1))
    for k in range(4): cbox((0.175, -0.035 - 0.048 * k, top), (0.22, 0.028, 0.045))
    if not flat:
        for (x, y) in ((-0.12, 0.135), (-0.12, -0.035)):
            mb = MB(); mb.tube((x, y, top - 0.05), (x, y, top + 0.05), 0.024, 12, "plain_foam", caps=True); cut.append(_mbobj(mb, "_ccn%d" % len(cut)))
    _bool(foam, cut)
    lid = boxobj("_cl", (0, 0, h + lt / 2), (w, d, lt), "paint_case_yellow", 0.02, 3 if not flat else 2)
    _bool(lid, [boxobj("_cli", (0, 0, h + lt - 0.008 - 0.05), (w - 0.036, d - 0.036, 0.1), "paint_case_yellow", 0.01, 2)])
    lrim = boxobj("_clr", (0, 0, h + 0.012), (w + 0.012, d + 0.012, 0.022), "paint_case_yellow", 0.02, 2)
    _bool(lrim, [boxobj("_clri", (0, 0, h + 0.012), (w - 0.03, d - 0.03, 0.1), "paint_case_yellow")])
    tr = MB()   # egg crate foam in the lid, facing down while closed
    nx, ny = (30, 22) if not flat else (12, 9); x0, x1, y0, y1 = -(w - 0.04) / 2, (w - 0.04) / 2, -(d - 0.04) / 2, (d - 0.04) / 2
    G = [[tr.v((x0 + (x1 - x0) * i / nx, y0 + (y1 - y0) * j / ny,
                h + lt - 0.008 - 0.026 - 0.008 * math.sin(2 * math.pi * (x0 + (x1 - x0) * i / nx) / 0.06) * math.sin(2 * math.pi * (y0 + (y1 - y0) * j / ny) / 0.06)))
          for j in range(ny + 1)] for i in range(nx + 1)]
    for i in range(nx):
        for j in range(ny): tr.f([G[i][j], G[i][j + 1], G[i + 1][j + 1], G[i + 1][j]], "plain_foam", smooth=True, out=(0, 0, -1))
    for (a, b, c_, e) in ((x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)):
        zt, zb_ = h + lt - 0.009, h + lt - 0.042
        tr.quad((a, b, zt), (c_, e, zt), (c_, e, zb_), (a, b, zb_), "plain_foam", out=(-(e - b), (c_ - a), 0))
    eg = _mbobj(tr, "_ce")
    hw = MB()   # latches, keepers, handle, hinge, feet, valve, a spare battery in its pocket
    for x in (-0.17, 0.17):
        hw.box((x, -d / 2 - 0.006, h - 0.004), (0.07, 0.014, 0.05), "plain_case_black")
        hw.box((x, -d / 2 - 0.016, h - 0.012), (0.058, 0.016, 0.072), "plain_case_black")
        hw.box((x, -d / 2 - 0.0245, h - 0.03), (0.04, 0.003, 0.02), "metal_case_pin")
    for x in (-0.085, 0.085): hw.box((x, -d / 2 - 0.012, 0.085), (0.03, 0.026, 0.035), "plain_case_black")
    hw.path([(-0.085, -d / 2 - 0.022, 0.082), (-0.06, -d / 2 - 0.05, 0.068), (0.0, -d / 2 - 0.056, 0.064), (0.06, -d / 2 - 0.05, 0.068), (0.085, -d / 2 - 0.022, 0.082)], 0.011, 8 if not flat else 5, "plain_case_black")
    for k in range(5):
        x = -0.24 + 0.12 * k; hw.box((x, d / 2 + 0.006, h + 0.002), (0.05, 0.016, 0.028), "plain_case_black")
    hw.tube((-0.26, d / 2 + 0.008, h + 0.002), (0.26, d / 2 + 0.008, h + 0.002), 0.006, 6, "metal_case_pin", caps=True)
    for (x, y) in ((-0.26, -0.18), (0.26, -0.18), (-0.26, 0.18), (0.26, 0.18)): hw.box((x, y, 0.003), (0.05, 0.03, 0.006), "plain_case_black", skip="z")
    hw.tube((-0.25, -d / 2 + 0.002, 0.06), (-0.25, -d / 2 - 0.01, 0.06), 0.014, 10, "plain_case_black", caps=True)
    hw.box((0.135, 0.11, 0.098), (0.062, 0.112, 0.042), "plain_case_black"); hw.box((0.135, 0.11, 0.1195), (0.05, 0.06, 0.001), "metal_case_pin")
    hwo = _mbobj(hw, "_ch")
    # open the lid: rotate the lid parts about the hinge line (y = d/2, z = h) by 100 degrees
    M = Matrix.Translation((0, d / 2, h)) @ Matrix.Rotation(math.radians(-100), 4, "X") @ Matrix.Translation((0, -d / 2, -h))
    for o in (lid, lrim, eg):
        o.data.transform(M); o.data.update()
    for p_ in (base, rim, foam, lid, lrim, hwo):
        for p in p_.data.polygons: p.use_smooth = False
    o = _join([base, rim, foam, lid, lrim, eg, hwo], "hard_case")
    if flat:
        tris = sum(len(p.vertices) - 2 for p in o.data.polygons)
        if tris > 1100:
            dm = o.modifiers.new("dec", "DECIMATE"); dm.ratio = 1100 / tris; C.apply_all([o])
    o["instanced"] = True
    return o

# ================================================================== pipeline
def ensure_uv0(o):
    """UV0: metric tiling coordinates (1 unit = 1 m), projected per face on its main axis, in the object's own frame."""
    me = o.data
    if len(me.uv_layers) == 0: me.uv_layers.new(name="UV0")
    lay = me.uv_layers[0]
    if lay.name != "UV0": lay.name = "UV0"
    nl = len(me.loops); vi = np.zeros(nl, np.int32); me.loops.foreach_get("vertex_index", vi)
    co = np.zeros(len(me.vertices) * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    fn = np.zeros(len(me.polygons) * 3); me.polygons.foreach_get("normal", fn); fn = fn.reshape(-1, 3)
    ls = np.zeros(len(me.polygons), np.int32); me.polygons.foreach_get("loop_start", ls)
    lt = np.zeros(len(me.polygons), np.int32); me.polygons.foreach_get("loop_total", lt)
    fid = np.repeat(np.arange(len(me.polygons)), lt); ax = np.argmax(np.abs(fn), 1)[fid]; p = co[vi]
    uv = np.where(ax[:, None] == 0, p[:, [1, 2]], np.where(ax[:, None] == 1, p[:, [0, 2]], p[:, [0, 1]]))
    lay.data.foreach_set("uv", uv.astype(np.float32).ravel())

def mesh_tris(o): return sum(len(p.vertices) - 2 for p in o.data.polygons)

def finish(spec, flat, coll):
    """Turn a make_* result into objects: atlas objects (custom islands kept as a face attribute), vertex objects."""
    out = dict(atlas=[], vertex=[])
    for kind in ("atlas", "vertex"):
        for (name, mb) in spec[kind]:
            if not mb.F: continue
            o = build(mb, name + ("__lite" if flat else ""), spec["loc"], spec["rot"], coll)
            o["base_name"] = name; o["bake"] = kind
            names = sorted(set(v for v in mb.ISL.values()))
            if names:
                a = o.data.attributes.new("isl", "INT", "FACE"); ids = np.full(len(o.data.polygons), -1, np.int32)
                for fi, nm in mb.ISL.items(): ids[fi] = names.index(nm)
                a.data.foreach_set("value", ids); o["isl_names"] = json.dumps(names)
            out[kind].append(o)
    return out

def merge_close(objs, dist=2e-5):
    for o in objs:
        bm = bmesh.new(); bm.from_mesh(o.data)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=dist)
        bm.to_mesh(o.data); bm.free(); o.data.update()

def isl_ids(o):
    if "isl" not in o.data.attributes: return np.full(len(o.data.polygons), -1, np.int32)
    a = np.zeros(len(o.data.polygons), np.int32); o.data.attributes["isl"].data.foreach_get("value", a); return a

def loops_of(o):
    me = o.data; ls = np.zeros(len(me.polygons), np.int32); lt = np.zeros(len(me.polygons), np.int32)
    me.polygons.foreach_get("loop_start", ls); me.polygons.foreach_get("loop_total", lt); return ls, lt

def get_uv(o, name):
    lay = o.data.uv_layers[name]; a = np.zeros(len(o.data.loops) * 2, np.float32); lay.data.foreach_get("uv", a); return a.reshape(-1, 2)
def set_uv(o, name, a):
    me = o.data
    if name not in me.uv_layers: me.uv_layers.new(name=name)
    me.uv_layers[name].data.foreach_set("uv", np.asarray(a, np.float32).ravel())

def hull2d(P):
    """Convex hull (counter clockwise) of 2D points: the outline a custom block packs as."""
    P = np.unique(np.round(np.asarray(P, float), 6), axis=0); P = P[np.lexsort((P[:, 1], P[:, 0]))]
    if len(P) < 3: return P
    cr = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p in P:
        while len(lo) >= 2 and cr(lo[-2], lo[-1], p) <= 1e-12: lo.pop()
        lo.append(tuple(p))
    for p in P[::-1]:
        while len(up) >= 2 and cr(up[-2], up[-1], p) <= 1e-12: up.pop()
        up.append(tuple(p))
    return np.array(lo[:-1] + up[:-1])

def atlas_uv1(objs, res_final):
    """Unique UV1 over every atlas object. Custom islands (walls, roofs, unwrapped along their profiles) are packed as one
    block each through a proxy rectangle of their metric bounds, so a wall keeps its layout even where its courses do not
    share edges; the other faces are smart projected. All islands share one texel density and are packed with a margin of
    MARGIN_FINAL px at final size. Returns the metric -> atlas map of each custom block (used for the lite walls)."""
    for o in objs:
        ensure_uv0(o)
        if "UV1" not in o.data.uv_layers: o.data.uv_layers.new(name="UV1")
    merge_close(objs)
    pm = MB(); corners = {}; k = 0
    for o in objs:
        set_uv(o, "UVM", get_uv(o, "UV1"))
        ids = isl_ids(o)
        if not (ids >= 0).any(): continue
        names = json.loads(o["isl_names"]); ls, lt = loops_of(o); M = get_uv(o, "UVM"); fl = np.repeat(ids, lt)
        for gi, nm in enumerate(names):
            sel = fl == gi
            if not sel.any(): continue
            H = hull2d(M[sel]); x = k * 200.0; k += 1
            ids_ = [pm.v((x + a, b, -5000.0)) for (a, b) in H]
            pm.f(ids_, "plain_rope", uv=[tuple(p) for p in H], isl=nm)
            corners[nm] = [tuple(p) for p in H]
    proxy = build(pm, "_uvproxy") if pm.F else None; allo = objs + ([proxy] if proxy else [])
    bpy.ops.object.select_all(action="DESELECT")
    for o in allo:
        o.select_set(True); o.data.uv_layers.active = o.data.uv_layers["UV1"]
    bpy.context.view_layer.objects.active = objs[0]
    bpy.context.tool_settings.use_uv_select_sync = True
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.context.tool_settings.mesh_select_mode = (False, False, True)
    def select(custom_proxy):
        bpy.ops.mesh.select_all(action="DESELECT")
        for o in allo:
            bm = bmesh.from_edit_mesh(o.data); lay = bm.faces.layers.int.get("isl")
            for f in bm.faces:
                if o is proxy: f.select_set(custom_proxy)
                else: f.select_set(lay is None or f[lay] < 0)
            bm.select_flush_mode(); bmesh.update_edit_mesh(o.data)
    select(False)
    bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=0.0, area_weight=0.0, correct_aspect=True, scale_to_bounds=False)
    select(True)
    bpy.ops.uv.average_islands_scale()
    bpy.ops.uv.pack_islands(margin=MARGIN_FINAL / res_final, rotate=True, rotate_method="ANY", shape_method="CONCAVE", margin_method="FRACTION")
    bpy.ops.object.mode_set(mode="OBJECT")
    # each block's affine map metric -> atlas from its proxy's four corners, then applied to the real faces
    T = {}; PU = get_uv(proxy, "UV1") if proxy else None; pnames = [pm.ISL[i] for i in range(len(pm.F))]
    for fi, p in enumerate(proxy.data.polygons if proxy else []):
        nm = pnames[fi]; li = list(p.loop_indices)
        X = np.c_[np.array(corners[nm]), np.ones(len(li))]; sol, *_ = np.linalg.lstsq(X, PU[li], rcond=None); T[nm] = sol.tolist()
    for o in objs:
        ids = isl_ids(o)
        if not (ids >= 0).any(): continue
        names = json.loads(o["isl_names"]); ls, lt = loops_of(o); M = get_uv(o, "UVM"); U = get_uv(o, "UV1"); fl = np.repeat(ids, lt)
        for gi, nm in enumerate(names):
            sel = fl == gi
            if sel.any(): U[sel] = np.c_[M[sel], np.ones(sel.sum())] @ np.array(T[nm])
        set_uv(o, "UV1", U)
    for o in objs:
        o.data.uv_layers.active = o.data.uv_layers["UV0"]; o.data.uv_layers["UV0"].active_render = True
    if proxy: me = proxy.data; bpy.data.objects.remove(proxy, do_unlink=True); bpy.data.meshes.remove(me)
    return T

def lite_uv1(lite_objs, full_objs, T):
    """UV1 for the lite atlas objects: custom islands through the full layout's island maps, every other face copied from
    the identical full face (matched by its vertex positions)."""
    lut = {}
    for o in full_objs:
        me = o.data; U = get_uv(o, "UV1"); ids = isl_ids(o); key0 = o["base_name"]
        co = np.zeros(len(me.vertices) * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
        for p in me.polygons:
            if ids[p.index] >= 0: continue
            pts = co[list(p.vertices)]; k = (key0, tuple(np.round(pts.mean(0), 3)), len(pts))
            lut[k] = {tuple(np.round(co[v], 3)): U[li] for v, li in zip(p.vertices, p.loop_indices)}
    miss = 0
    for o in lite_objs:
        ensure_uv0(o)
        if "UV1" not in o.data.uv_layers: o.data.uv_layers.new(name="UV1")
        merge_close([o])
        me = o.data; U = get_uv(o, "UV1"); ids = isl_ids(o); names = json.loads(o["isl_names"]) if "isl_names" in o else []
        M = get_uv(o, "UV1").copy()
        co = np.zeros(len(me.vertices) * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
        for p in me.polygons:
            li = list(p.loop_indices)
            if ids[p.index] >= 0:
                nm = names[ids[p.index]]; A_ = np.array(T[nm])
                U[li] = np.c_[M[li], np.ones(len(li))] @ A_
            else:
                pts = co[list(p.vertices)]; k = (o["base_name"], tuple(np.round(pts.mean(0), 3)), len(pts))
                m = lut.get(k)
                if m is None: miss += 1; continue
                for v, l in zip(p.vertices, li):
                    U[l] = m.get(tuple(np.round(co[v], 3)), U[l])
        set_uv(o, "UV1", U)
        o.data.uv_layers.active = o.data.uv_layers["UV0"]; o.data.uv_layers["UV0"].active_render = True
    return miss

def island_margin_px(objs, res=2048, need=8):
    """Smallest gap between different UV1 islands, measured on a raster at the final size (capped at need + 1)."""
    lab = np.zeros((res, res), np.int32); nid = 0
    for o in objs:
        me = o.data; bm = bmesh.new(); bm.from_mesh(me); lay = bm.loops.layers.uv["UV1"]
        bm.faces.ensure_lookup_table(); seen = set()
        # islands by uv connectivity
        parent = {}
        def find(a):
            while parent.setdefault(a, a) != a: parent[a] = parent[parent[a]]; a = parent[a]
            return a
        for f in bm.faces:
            for l in f.loops:
                k = (l.vert.index, round(l[lay].uv.x, 6), round(l[lay].uv.y, 6))
                parent.setdefault(("f", f.index), ("f", f.index)); ra, rb = find(("f", f.index)), find(k)
                if ra != rb: parent[ra] = rb
        roots = {}; il = bm.faces.layers.int.get("isl")
        for f in bm.faces:   # a custom block (one wall, one roof side) counts as one island
            if il is not None and f[il] >= 0: parent[find(("f", f.index))] = find(("blk", int(f[il])))
        for f in bm.faces:
            r = find(("f", f.index)); roots.setdefault(r, nid + 1 + len(roots))
            iid = roots[r]; uv = [l[lay].uv.copy() for l in f.loops]
            for i in range(1, len(uv) - 1):
                xs = np.array([uv[0].x, uv[i].x, uv[i + 1].x]) * res; ys = np.array([uv[0].y, uv[i].y, uv[i + 1].y]) * res
                xa, xb = int(max(0, math.floor(xs.min()))), int(min(res - 1, math.ceil(xs.max()))); ya, yb = int(max(0, math.floor(ys.min()))), int(min(res - 1, math.ceil(ys.max())))
                if xb < xa or yb < ya: continue
                gx, gy = np.meshgrid(np.arange(xa, xb + 1) + 0.5, np.arange(ya, yb + 1) + 0.5)
                dd = (ys[1] - ys[2]) * (xs[0] - xs[2]) + (xs[2] - xs[1]) * (ys[0] - ys[2])
                if abs(dd) < 1e-12: continue
                l0 = ((ys[1] - ys[2]) * (gx - xs[2]) + (xs[2] - xs[1]) * (gy - ys[2])) / dd
                l1 = ((ys[2] - ys[0]) * (gx - xs[2]) + (xs[0] - xs[2]) * (gy - ys[2])) / dd
                ins = (l0 >= -0.02) & (l1 >= -0.02) & (l0 + l1 <= 1.02)
                sub = lab[ya:yb + 1, xa:xb + 1]; sub[ins] = iid
        nid += len(roots); bm.free()
    worst = need + 1
    for r in range(1, need + 1):
        bad = False
        for dx in range(-r, r + 1):
            for dy in (-r, r) if abs(dx) != r else range(-r, r + 1):
                if dx * dx + dy * dy > r * r + r: continue
                a = lab[max(0, dy):res + min(0, dy), max(0, dx):res + min(0, dx)]
                b = lab[max(0, -dy):res + min(0, -dy), max(0, -dx):res + min(0, -dx)]
                if ((a > 0) & (b > 0) & (a != b)).any(): bad = True; break
            if bad: break
        if bad: worst = r - 1; break
    return worst, nid

# ------------------------------------------------------------------ bakes
def island_mask(objs, res):
    """Pixels covered by UV1 triangles (no margin), for bake statistics."""
    m = np.zeros((res, res), bool)
    for o in objs:
        U = get_uv(o, "UV1"); ls, lt = loops_of(o)
        for s, t in zip(ls, lt):
            uv = U[s:s + t] * res
            for i in range(1, t - 1):
                xs = uv[[0, i, i + 1], 0]; ys = uv[[0, i, i + 1], 1]
                xa, xb = int(max(0, math.floor(xs.min()))), int(min(res - 1, math.ceil(xs.max()))); ya, yb = int(max(0, math.floor(ys.min()))), int(min(res - 1, math.ceil(ys.max())))
                if xb < xa or yb < ya: continue
                gx, gy = np.meshgrid(np.arange(xa, xb + 1) + 0.5, np.arange(ya, yb + 1) + 0.5)
                dd = (ys[1] - ys[2]) * (xs[0] - xs[2]) + (xs[2] - xs[1]) * (ys[0] - ys[2])
                if abs(dd) < 1e-12: continue
                l0 = ((ys[1] - ys[2]) * (gx - xs[2]) + (xs[2] - xs[1]) * (gy - ys[2])) / dd
                l1 = ((ys[2] - ys[0]) * (gx - xs[2]) + (xs[0] - xs[2]) * (gy - ys[2])) / dd
                ins = (l0 >= 0) & (l1 >= 0) & (l0 + l1 <= 1)
                m[ya:yb + 1, xa:xb + 1] |= ins
    return m

def emission_swap(objs, socket_fn):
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
    def restore():
        for m, old, em in saved:
            nt = m.node_tree; out = nt.nodes["Material Output"]; nt.nodes.remove(em)
            if old: nt.links.new(old, out.inputs["Surface"])
    return restore

def bake_vertex(objs, kind, samples, lamps=()):
    """Per vertex bakes (sky visibility, grime, night) into point attributes. Returns {object name: array}."""
    sc = bpy.context.scene; sc.render.bake.target = "VERTEX_COLORS"; sc.cycles.samples = samples
    for o in objs:
        me = o.data
        if "_bk" in me.color_attributes: me.color_attributes.remove(me.color_attributes["_bk"])
        ca = me.color_attributes.new("_bk", "FLOAT_COLOR", "POINT"); me.color_attributes.active_color = ca
    lights = [o for o in sc.objects if o.type == "LIGHT"]; hid = [(o, o.hide_render) for o in lights]
    restore = None
    if kind == "ao":
        for o in lights: o.hide_render = True
        C.world_uniform(1.0); sc.cycles.diffuse_bounces = 2; restore = C.grey_override(0.8)
        sc.render.bake.use_pass_direct = True; sc.render.bake.use_pass_indirect = True; sc.render.bake.use_pass_color = False
        C._select(objs); bpy.ops.object.bake(type="DIFFUSE", pass_filter={"DIRECT", "INDIRECT"})
    elif kind == "night":
        for o in lights: o.hide_render = o not in lamps
        C.world_uniform(0.0); sc.cycles.diffuse_bounces = 3
        sc.render.bake.use_pass_direct = True; sc.render.bake.use_pass_indirect = True; sc.render.bake.use_pass_color = False
        C._select(objs); bpy.ops.object.bake(type="DIFFUSE", pass_filter={"DIRECT", "INDIRECT"})
    else:
        sc.cycles.samples = max(1, min(samples, 16))
        restore = emission_swap(objs, lambda m: m.node_tree.nodes["grime"].outputs["fac"] if "grime" in m.node_tree.nodes else None)
        C._select(objs); bpy.ops.object.bake(type="EMIT")
    if restore: restore()
    [setattr(o, "hide_render", h) for o, h in hid]
    res = {}
    for o in objs:
        ca = o.data.color_attributes["_bk"]; a = np.zeros(len(o.data.vertices) * 4, np.float32); ca.data.foreach_get("color", a)
        res[o.name] = a.reshape(-1, 4)[:, 0].copy(); o.data.color_attributes.remove(ca)
    sc.render.bake.target = "IMAGE_TEXTURES"
    return res

def store_vertex(o, ao=None, grime=None, night=None):
    me = o.data
    if ao is not None:
        for nm in ("ao",):
            if nm in me.color_attributes: me.color_attributes.remove(me.color_attributes[nm])
        ca = me.color_attributes.new("ao", "BYTE_COLOR", "POINT"); a = np.clip(ao, 0, 1)
        ca.data.foreach_set("color", np.c_[a, a, a, np.ones_like(a)].astype(np.float32).ravel()); me.color_attributes.active_color = ca
        me.color_attributes.render_color_index = me.color_attributes.active_color_index
    for nm, v in (("_GRIME", grime), ("_NIGHT", night)):
        if v is None or (nm == "_NIGHT" and float(np.max(v)) < 1e-4): continue   # no lamp reaches it: no attribute
        if nm in me.attributes: me.attributes.remove(me.attributes[nm])
        at = me.attributes.new(nm, "FLOAT", "POINT"); at.data.foreach_set("value", np.asarray(v, np.float32))

def make_lamps():
    objs = []
    for L in LAMPS:
        ld = bpy.data.lights.new(L["name"], L["type"]); ld.energy = L["watts"]; ld.shadow_soft_size = L["radius"]; ld.color = (1, 1, 1)
        if L["type"] == "SPOT": ld.spot_size = math.radians(L["cone"]); ld.spot_blend = 0.6
        o = bpy.data.objects.new(L["name"], ld); o.location = L["loc"]
        if L["type"] == "SPOT": o.rotation_euler = (0, 0, 0)   # spots point down (minus z) by default
        bpy.context.scene.collection.objects.link(o); objs.append(o)
    return objs

def ground_plane(size=6000.0):
    mb = MB(); mb.quad((-size / 2, -size / 2, 0), (size / 2, -size / 2, 0), (size / 2, size / 2, 0), (-size / 2, size / 2, 0), "plain_rope", out=(0, 0, 1))
    me = bpy.data.meshes.new("_ground"); me.from_pydata([tuple(v) for v in mb.V], [], mb.F)
    m = bpy.data.materials.new("_ground_grey"); m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]; b.inputs["Base Color"].default_value = (0.2, 0.2, 0.2, 1); b.inputs["Roughness"].default_value = 0.95
    me.materials.append(m)
    o = bpy.data.objects.new("_ground", me); bpy.context.scene.collection.objects.link(o); return o

def preview_png(path, a, mode="lin"):
    a = np.asarray(a, np.float32)
    if mode == "night": v = np.sqrt(a / (a + 0.5))
    else: v = np.clip(a, 0, 1)
    h, w = v.shape[:2]; img = bpy.data.images.new("_pv", w, h, alpha=False)
    rgba = np.ones((h, w, 4), np.float32); rgba[..., 0] = rgba[..., 1] = rgba[..., 2] = v
    img.pixels.foreach_set(rgba.ravel()); img.filepath_raw = path; img.file_format = "PNG"; img.save(); bpy.data.images.remove(img)

def bake_stats(a, mask):
    v = a[mask]
    return {"mean_in_island": float(v.mean()) if v.size else 0.0, "min": float(a.min()), "max": float(a.max()), "nan": int(np.isnan(a).sum()),
            "zero_frac_in_island": float((v <= 1e-4).mean()) if v.size else 0.0, "p01": float(np.percentile(v, 1)) if v.size else 0.0,
            "island_px": int(mask.sum()), "res": int(a.shape[0])}

def downsample(a, f):
    h, w = a.shape; return a.reshape(h // f, f, w // f, f).mean((1, 3))

# ------------------------------------------------------------------ proof renders
HFOV = 2 * math.atan(18.0 / 40.0)
def setup_sky(sc):
    w = sc.world; w.use_nodes = True; nt = w.node_tree; nt.nodes.clear()
    sky = nt.nodes.new("ShaderNodeTexSky"); sky.sky_type = "MULTIPLE_SCATTERING"
    sky.sun_elevation = math.radians(35); sky.sun_rotation = math.atan2(-0.52, -0.68) % (2 * math.pi)   # the web's sun, from the south west
    bg = nt.nodes.new("ShaderNodeBackground"); out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(sky.outputs[0], bg.inputs[0]); nt.links.new(bg.outputs[0], out.inputs[0])
    try: sc.view_settings.view_transform = "Khronos PBR Neutral"
    except Exception: sc.view_settings.view_transform = "Standard"
    sc.view_settings.exposure = -4.6; sc.cycles.diffuse_bounces = 3; sc.cycles.glossy_bounces = 2; sc.cycles.max_bounces = 6

def proof_materials(grime_img):
    for m in MATS.values():
        nt = m.node_tree; b = nt.nodes["Principled BSDF"]; N = nt.nodes; L = nt.links
        base = tuple(b.inputs["Base Color"].default_value)[:3]; rough = b.inputs["Roughness"].default_value
        uvm = N.new("ShaderNodeUVMap"); uvm.uv_map = "UV1"
        tex = N.new("ShaderNodeTexImage"); tex.image = grime_img; L.new(uvm.outputs[0], tex.inputs[0])
        at = N.new("ShaderNodeAttribute"); at.attribute_type = "GEOMETRY"; at.attribute_name = "_GRIME"
        ob = N.new("ShaderNodeAttribute"); ob.attribute_type = "OBJECT"; ob.attribute_name = "is_atlas"
        mx = N.new("ShaderNodeMix"); mx.data_type = "FLOAT"; L.new(ob.outputs["Fac"], mx.inputs[0]); L.new(at.outputs["Fac"], mx.inputs[2]); L.new(tex.outputs["Color"], mx.inputs[3])
        k = N.new("ShaderNodeMath"); k.operation = "MULTIPLY_ADD"; L.new(mx.outputs[0], k.inputs[0]); k.inputs[1].default_value = -0.45; k.inputs[2].default_value = 1.0
        vs = N.new("ShaderNodeVectorMath"); vs.operation = "SCALE"; vs.inputs[0].default_value = base; L.new(k.outputs[0], vs.inputs["Scale"])
        L.new(vs.outputs[0], b.inputs["Base Color"])
        r = N.new("ShaderNodeMath"); r.operation = "MULTIPLY_ADD"; r.use_clamp = True; L.new(mx.outputs[0], r.inputs[0]); r.inputs[1].default_value = 0.25; r.inputs[2].default_value = rough
        L.new(r.outputs[0], b.inputs["Roughness"])
        if m.name.startswith("glass_window") or m.name.startswith("glass_barn"):
            b.inputs["Specular IOR Level"].default_value = 0.8

def look(cam, pos, tgt):
    cam.location = Vector(pos); cam.rotation_euler = (Vector(tgt) - Vector(pos)).to_track_quat("-Z", "Y").to_euler()

def bbox(objs):
    lo = np.full(3, 1e9); hi = np.full(3, -1e9)
    for o in objs:
        for c in o.bound_box:
            w = np.array(o.matrix_world @ Vector(c)); lo = np.minimum(lo, w); hi = np.maximum(hi, w)
    return lo, hi

def render_views(sc, cam, name, objs, az, close, w=960, h=600, fixed=None):
    lo, hi = bbox(objs); c = (lo + hi) / 2; r = np.linalg.norm(hi - lo) / 2
    vf = 2 * math.atan(math.tan(HFOV / 2) * h / w); dist = r / math.sin(vf / 2) * 0.9
    views = []
    for k, (a, el) in enumerate(((az, 0.26), (az + math.radians(165), 0.34))):
        p = c + dist * np.array([math.cos(a) * math.cos(el), math.sin(a) * math.cos(el), math.sin(el)])
        views.append((p, c))
    dt = max(hi[0] - lo[0], (hi[1] - lo[1]) * w / h) / 2 / math.tan(HFOV / 2) * 1.08
    views.append((c + np.array([0.0, -0.02 * dt, dt + (hi[2] - c[2])]), c))
    views.append(close)
    if fixed: views = fixed + views[len(fixed):]
    files = []
    sc.render.resolution_x, sc.render.resolution_y = w, h
    for k, (p, t) in enumerate(views):
        look(cam, p, t); cam.data.clip_start = max(0.01, 0.002 * np.linalg.norm(np.array(p) - np.array(t))); cam.data.clip_end = 20000
        f = os.path.join(A.proofs, "%s_%d.png" % (name, k)); sc.render.filepath = f
        t0 = time.time(); bpy.ops.render.render(write_still=True); log("render", name, k, "%.0fs" % (time.time() - t0)); files.append(f)
    sheet(files, os.path.join(A.proofs, "%s_sheet.png" % name), w, h)
    return files

def sheet(files, out, w, h):
    S = np.zeros((2 * h, 2 * w, 4), np.float32); S[..., 3] = 1
    for k, f in enumerate(files):
        im = bpy.data.images.load(f); a = np.array(im.pixels[:], np.float32).reshape(im.size[1], im.size[0], 4)
        r, c = divmod(k, 2); S[(1 - r) * h:(2 - r) * h, c * w:(c + 1) * w] = a[:h, :w]; bpy.data.images.remove(im)
    img = bpy.data.images.new("_sheet", 2 * w, 2 * h, alpha=False); img.pixels.foreach_set(S.ravel())
    img.filepath_raw = out; img.file_format = "PNG"; img.save(); bpy.data.images.remove(img)

def uv_picture(objs, path, res=1024):
    rng = np.random.default_rng(5); img = np.zeros((res, res, 3), np.float32) + 0.08
    for o in objs:
        col = rng.uniform(0.3, 1.0, 3); m = island_mask([o], res); img[m] = col
    h, w = img.shape[:2]; im = bpy.data.images.new("_uv", w, h, alpha=False); rgba = np.ones((h, w, 4), np.float32); rgba[..., :3] = img
    im.pixels.foreach_set(rgba.ravel()); im.filepath_raw = path; im.file_format = "PNG"; im.save(); bpy.data.images.remove(im)

# ------------------------------------------------------------------ export
def export(objs, path):
    keep = {}
    for o in objs:
        keep[o.name] = {k: o[k] for k in list(o.keys())}
        for k in list(o.keys()):
            if k not in ("bake",): del o[k]
    C._select(objs)
    bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", use_selection=True, export_apply=True, export_yup=True,
                              export_texcoords=True, export_normals=True, export_tangents=False, export_materials="EXPORT",
                              export_vertex_color="ACTIVE", export_attributes=True, export_extras=True,
                              export_animations=False, export_cameras=False, export_lights=False)
    for o in objs:
        for k, v in keep[o.name].items(): o[k] = v
    return os.path.getsize(path)

def glb_check(path):
    import struct
    b = open(path, "rb").read(); l = struct.unpack("<I", b[12:16])[0]; j = json.loads(b[20:20 + l])
    nodes = {n.get("name"): n for n in j.get("nodes", [])}; att = {}
    for n in j.get("nodes", []):
        if "mesh" in n: att[n["name"]] = sorted(set(k for p in j["meshes"][n["mesh"]]["primitives"] for k in p["attributes"]))
    return dict(nodes=len(nodes), materials=len(j.get("materials", [])), meshes=len(j.get("meshes", [])), attributes=att,
                translations={k: [round(x, 3) for x in v.get("translation", [0, 0, 0])] for k, v in nodes.items()})

# ------------------------------------------------------------------ main
INST_EXPORT = {}   # name -> location for the glb (people in a row along x, the rest at the origin)
def layout(objs, mode):
    for o in objs:
        n = o["base_name"]
        if n.startswith("person_"):
            i = int(n.split("_")[1]); o.location = {"export": (i * 1.2, 0, 0), "bake": (i * 8.0, 0, 0), "proof": (i * 1.2, 0, 0)}[mode]
        elif n == "car_sedan": o.location = {"export": (0, 0, 0), "bake": (0, -14, 0), "proof": (0, -9, 0)}[mode]
        elif n == "car_pickup": o.location = {"export": (0, 0, 0), "bake": (0, -24, 0), "proof": (7.0, -9, 0)}[mode]
        elif n == "tower_section": o.location = {"export": (0, 0, 0), "bake": (-40, 0, 500), "proof": (-12, 6, 0)}[mode]
        elif n == "tower_top": o.location = {"export": (0, 0, 0), "bake": (-60, 0, 500), "proof": (-7, 6, 0)}[mode]
        elif n == "hard_case": o.location = {"export": (0, 0, 0), "bake": (0, -40, 0), "proof": (0, -30, 0)}[mode]

def make_all(flat, coll):
    specs = [make_barn(flat), make_silo(flat), make_bales(flat), make_road_fence(flat), make_power_line(flat)]
    specs += [make_house(i, flat) for i in range(3)] + [make_shelter(flat), make_fair(flat)]
    atlas, vert = [], []
    for sp in specs:
        r = finish(sp, flat, coll); atlas += r["atlas"]; vert += r["vertex"]
    inst = [make_person(i, flat) for i in range(8)] + [make_car("sedan", flat), make_car("pickup", flat), make_tower_section(flat), make_tower_top(flat), make_case(flat)]
    for o in inst:
        base = o.name.split(".")[0]; o["base_name"] = base; o["bake"] = "vertex"
        if flat: o.name = base + "__lite"
        if o.name not in coll.objects: 
            for c in o.users_collection: c.objects.unlink(o)
            coll.objects.link(o)
    for o in atlas: o["is_atlas"] = 1.0
    for o in vert + inst: o["is_atlas"] = 0.0
    for o in vert + inst: ensure_uv0(o)
    return atlas, vert, inst

def main():
    sc = C.reset(); C.device(A, SAMPLES["still"])
    make_materials()
    full = bpy.data.collections.new("full"); sc.collection.children.link(full)
    LAMPS.clear()
    atlas, vert, inst = make_all(False, full)
    lamps_rec = [dict(x) for x in LAMPS]
    log("built full: atlas %d objs, vertex %d, instanced %d" % (len(atlas), len(vert), len(inst)))
    tri = {o.name: mesh_tris(o) for o in atlas + vert + inst}
    log("triangles full", sum(tri.values()))
    T = atlas_uv1(atlas, RES["ao"])
    log("uv1 packed")
    uvs = C.uv1_stats(atlas, RES["ao"]); marg, nisl = island_margin_px(atlas, RES["ao"], 8)
    log("uv1", json.dumps(uvs), "margin px", marg, "islands", nisl)
    g = ground_plane(); lamp_objs = make_lamps()
    sc.render.bake.target = "IMAGE_TEXTURES"
    # ---- atlas bakes
    fac = A.scale; r_ao, r_gr, r_ni = int(RES["ao"] * fac), int(RES["grime"] * fac), int(RES["night"] * fac)
    mg = max(2, int(round(MARGIN_FINAL * fac)))
    # the inner skins of tents and stalls sit millimetres under their atlas skins: out of the atlas bakes (they would block them)
    inner = [o for o in vert if o.name.endswith("_inner")]
    for o in inner: o.hide_render = True
    t0 = time.time(); ao = C.bake_skyvis(atlas, r_ao, SAMPLES["ao"], margin=mg); t_ao = time.time() - t0; log("ao bake %.0fs" % t_ao)
    t0 = time.time(); sc.render.bake.target = "IMAGE_TEXTURES"
    gr = C.bake_emit(atlas, r_gr, SAMPLES["grime"], lambda m: m.node_tree.nodes["grime"].outputs["fac"] if "grime" in m.node_tree.nodes else None, margin=max(1, mg // 2)); t_gr = time.time() - t0; log("grime bake %.0fs" % t_gr)
    t0 = time.time(); ni = C.bake_night(atlas, r_ni, SAMPLES["night"], lamp_objs, margin=max(1, mg // 2)); t_ni = time.time() - t0; log("night bake %.0fs" % t_ni)
    for o in inner: o.hide_render = False
    # bake images come out of Cycles in the image's own orientation (row 0 = v 0); keep that orientation in the masters
    st = {}
    for nm, a, mode in (("farm_ao", ao, "lin"), ("farm_grime", gr, "lin"), ("farm_night", ni, "night")):
        C.save_bake(A, nm, a); m = island_mask(atlas, a.shape[0]); st[nm] = bake_stats(a, m)
        preview_png(os.path.join(A.proofs, nm + "_preview.png"), np.flipud(a), mode)
    uv_picture(atlas, os.path.join(A.proofs, "farm_uv1_layout.png"))
    # ---- per vertex bakes: thin members and the instanced parts
    layout(inst, "bake")
    t0 = time.time()
    vao = bake_vertex(vert + inst, "ao", SAMPLES["ao"]); vgr = bake_vertex(vert + inst, "grime", 16); vni = bake_vertex(vert, "night", SAMPLES["night"], lamp_objs)
    t_v = time.time() - t0; log("vertex bakes %.0fs" % t_v)
    vst = {}
    for o in vert + inst:
        store_vertex(o, vao[o.name], vgr[o.name], vni.get(o.name))
        vst[o.name] = dict(ao_mean=float(vao[o.name].mean()), ao_min=float(vao[o.name].min()), grime_mean=float(vgr[o.name].mean()),
                           night_max=float(vni[o.name].max()) if o.name in vni else None, nan=int(np.isnan(vao[o.name]).sum() + np.isnan(vgr[o.name]).sum()))
    layout(inst, "export")
    # ---- export the full kit
    for o in atlas:
        if "UVM" in o.data.uv_layers: pass
    fp_full = C.fingerprint(atlas + vert + inst)
    keep_uvm = {o.name: get_uv(o, "UVM") for o in atlas}
    for o in atlas: o.data.uv_layers.remove(o.data.uv_layers["UVM"])
    size_full = export(atlas + vert + inst, os.path.join(A.out, "farm.glb"))
    log("farm.glb", size_full, "bytes")
    # ---- lite kit: flat walls and roofs on the same UV1 layout, simpler members, lighter people and parts
    litec = bpy.data.collections.new("lite"); sc.collection.children.link(litec)
    LAMPS.clear(); la, lv, li = make_all(True, litec); LAMPS.clear(); LAMPS.extend(lamps_rec)
    miss = lite_uv1(la, atlas, T); log("lite uv1, unmatched faces", miss)
    for o in la:
        o["is_atlas"] = 1.0
        if "UVM" in o.data.uv_layers: o.data.uv_layers.remove(o.data.uv_layers["UVM"])
    for o in atlas + vert + inst: o.hide_render = True
    layout(li, "bake")
    lvao = bake_vertex(lv + li, "ao", SAMPLES["ao"]); lvni = bake_vertex(lv, "night", SAMPLES["night"], lamp_objs)
    for o in lv + li: store_vertex(o, lvao[o.name], None, lvni.get(o.name))
    layout(li, "export")
    for o in atlas + vert + inst: o.hide_render = False
    lao = downsample(ao, 2); lni = downsample(ni, 2)
    st["farm-lite_ao"] = bake_stats(lao, island_mask(la, lao.shape[0])); st["farm-lite_night"] = bake_stats(lni, island_mask(la, lni.shape[0]))
    C.save_bake(A, "farm-lite_ao", lao); C.save_bake(A, "farm-lite_night", lni)
    fp_lite = C.fingerprint(la + lv + li)
    ren = {}
    for o in atlas + vert + inst: ren[o] = o.name; o.name = o.name + "__full"
    for o in la + lv + li: o.name = o["base_name"]
    size_lite = export(la + lv + li, os.path.join(A.out, "farm-lite.glb"))
    for o in la + lv + li: o.name = o["base_name"] + "__lite"
    for o, n in ren.items(): o.name = n
    tri_lite = {o["base_name"]: mesh_tris(o) for o in la + lv + li}
    log("farm-lite.glb", size_lite, "bytes, triangles", sum(tri_lite.values()))
    uvs_lite = C.uv1_stats(la, RES["ao"])
    # ---- checks against the web's numbers
    def ext(objs_):
        lo, hi = bbox(objs_); return [round(float(x), 3) for x in lo], [round(float(x), 3) for x in hi]
    ob = {o.name: o for o in atlas + vert + inst}
    wl = ob["barn_walls"]; co = np.array([wl.matrix_world @ v.co for v in wl.data.vertices])
    board = co[np.isclose(np.abs(co[:, 1] - P["barn"][1]), BARN["d"] / 2, atol=0.002) | np.isclose(np.abs(co[:, 0] - P["barn"][0]), BARN["w"] / 2, atol=0.002)]
    rf = ob["barn_roof"]; rco = np.array([rf.matrix_world @ v.co for v in rf.data.vertices])
    checks = {
        "barn": dict(code=dict(center=P["barn"], w=BARN["w"], d=BARN["d"], wall=BARN["wall"], ridge=BARN["ridge"]),
                     board_face_x=[round(float(board[:, 0].min()), 3), round(float(board[:, 0].max()), 3)],
                     board_face_y=[round(float(board[:, 1].min()), 3), round(float(board[:, 1].max()), 3)],
                     roof_top_at_ridge=round(float(rco[np.abs(rco[:, 1] - P["barn"][1]) < 0.01][:, 2].max()), 3),
                     roof_panel_top_at_ridge=round(float(rco[(np.abs(rco[:, 1] - P["barn"][1]) < 0.01)][:, 2].min()), 3),
                     ridge_cap_top=round(float(np.array([ob["barn_trim"].matrix_world @ v.co for v in ob["barn_trim"].data.vertices])[:, 2].max()), 3),
                     roof_extent=ext([rf]), all_extent=ext([ob["barn_walls"], ob["barn_roof"], ob["barn_base"]]))}
    for i in range(3):
        hw_ = ob["house%d" % i]; R = np.array(hw_.matrix_world.inverted()); pts = np.array([v.co for v in hw_.data.vertices])
        sid = pts[(np.abs(pts[:, 2]) > 0.6)]
        checks["house%d" % i] = dict(code=dict(center=P["houses"][i][:2], yaw=P["houses"][i][2], w=HOUSE["w"], d=HOUSE["d"], wall=HOUSE["wall"], ridge=HOUSE["ridge"]),
                                     location=[round(x, 3) for x in hw_.location], yaw=round(hw_.rotation_euler[2], 4),
                                     body_local_x=[round(float(sid[:, 0].min()), 3), round(float(sid[:, 0].max()), 3)],
                                     body_local_y_wall_faces=[round(float(np.percentile(sid[:, 1], 0.5)), 3), round(float(sid[:, 1].max()), 3)],
                                     roof_top=round(float(max(v.co.z for v in ob["house%d_roof" % i].data.vertices)), 3),
                                     note="the porch reaches 2.45 m south of the body (local minus y) and its steps 0.85 m more")
    sh = ob["shelter"]; spts = np.array([v.co for v in sh.data.vertices])
    checks["shelter"] = dict(code=dict(center=P["shelter"], w=SHELTER["w"], d=SHELTER["d"], h=SHELTER["h"], ridge=SHELTER["ridge"], roof="w + 1 by d/2 + 0.5 each side"),
                             location=[round(x, 3) for x in sh.location], roof_x=[round(float(spts[:, 0].min()), 3), round(float(spts[:, 0].max()), 3)],
                             roof_y=[round(float(spts[:, 1].min()), 3), round(float(spts[:, 1].max()), 3)], roof_top=round(float(spts[:, 2].max()), 3))
    checks["fair"] = dict(code=dict(center=P["fair"], FAIR_R=FAIR_R, tents="6 at r = FAIR_R + 6, a = k/6 2pi + 0.3", wheel="rim r 9 at (-FAIR_R - 16, 8 three.js z) hub 11 m"),
                          location=[round(x, 3) for x in ob["fair_tents"].location], fence_radius=84.0, wheel_hub_local=[-FAIR_R - 16, -8.0, 11.0], wheel_rim_r=9.0)
    cs = ob["hard_case"]; cpts = np.array([v.co for v in cs.data.vertices]); base_pts = cpts[cpts[:, 2] <= CASE["h"] + 1e-4]
    checks["hard_case"] = dict(code=CASE, base_x=[round(float(base_pts[:, 0].min()), 3), round(float(base_pts[:, 0].max()), 3)],
                               base_y=[round(float(base_pts[:, 1].min()), 3), round(float(base_pts[:, 1].max()), 3)], base_top=round(float(base_pts[:, 2].max()), 3),
                               lid="open 100 degrees about the back hinge; the code's lid transform puts its far edge below the ground, so the open angle follows the brief")
    for n in ("car_sedan", "car_pickup", "tower_section", "tower_top"):
        p_ = np.array([v.co for v in ob[n].data.vertices]); checks[n] = dict(size=[round(float(x), 3) for x in (p_.max(0) - p_.min(0))], min=[round(float(x), 3) for x in p_.min(0)])
    for i in range(8):
        p_ = np.array([v.co for v in ob["person_%d" % i].data.vertices]); checks["person_%d" % i] = dict(pose=POSES[i]["kind"], height=round(float(p_[:, 2].max()), 3), tris=tri["person_%d" % i])
    # albedo range
    alb = {n: m["albedo_srgb"] for n, m in MATS.items()}; bad = {n: c for n, c in alb.items() if min(c) < 30 or max(c) > 240}
    # ---- proofs
    times = dict(ao=t_ao, grime=t_gr, night=t_ni, vertex=t_v)
    if (PROOF or A.sheets) and not A.skip_render:
        for o in la + lv + li: o.hide_render = True
        for o in lamp_objs: o.hide_render = True
        gimg = bpy.data.images.new("_grime_proof", gr.shape[1], gr.shape[0], float_buffer=True, alpha=False); gimg.colorspace_settings.name = "Non-Color"
        rgba = np.ones((gr.shape[0], gr.shape[1], 4), np.float32); rgba[..., 0] = rgba[..., 1] = rgba[..., 2] = gr; gimg.pixels.foreach_set(rgba.ravel()); gimg.pack()
        proof_materials(gimg); setup_sky(sc); sc.cycles.samples = 48 if PROOF else SAMPLES["still"]
        cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); cam.data.lens = 40; sc.collection.objects.link(cam); sc.camera = cam
        layout(inst, "proof")
        t0 = time.time()
        bx, by = P["barn"]
        G = [("barn", [ob[n] for n in ("barn_walls", "barn_roof", "barn_base", "barn_trim", "silo", "silo_trim", "hay_bales")], math.atan2(P["you"][1] - by, P["you"][0] - bx),
              ((bx + 30, by - 22, 7), (bx + 10, by - 2, 4.5))),
             ("road", [ob["road_fence"], ob["power_line"]], -math.pi / 2 + 0.3, ((-224, 597, 2.0), (-212, 607.5, 1.0))),
             ("houses", [o for o in atlas + vert if o.name.startswith("house")], -math.pi / 2 - 0.5,
              ((P["houses"][0][0] + 9, P["houses"][0][1] - 16, 3.5), (P["houses"][0][0] + 1, P["houses"][0][1] - 5, 2.5))),
             ("shelter", [ob["shelter"], ob["shelter_trim"]], -math.pi / 2 + 0.4, ((P["shelter"][0] + 9, P["shelter"][1] - 9, 3.0), (P["shelter"][0], P["shelter"][1], 1.6))),
             ("fair", [o for o in atlas + vert if o.name.startswith("fair")], math.atan2(P["you"][1] - P["fair"][1], P["you"][0] - P["fair"][0]),
              ((P["fair"][0] + 26, P["fair"][1] - 38, 6), (P["fair"][0] + 12, P["fair"][1] - 55, 2.5))),
             ("cars", [ob["car_sedan"], ob["car_pickup"]], -math.pi / 2 - 0.6, ((-3.5, -14.5, 1.6), (1.2, -9, 0.7))),
             ("people", [ob["person_%d" % i] for i in range(8)], -math.pi / 2 + 0.3, ((3.0, -4.2, 1.5), (2.4, 0, 1.0))),
             ("tower", [ob["tower_section"], ob["tower_top"]], -math.pi / 2 + 0.5, ((-6.0, -2.5, 5.5), (-7.5, 6, 5.0))),
             ("hard_case", [ob["hard_case"]], -math.pi / 2 + 0.6, ((0.55, -30.75, 0.55), (0.0, -30, 0.1)))]
        FIX = {"road": [((-150, 566, 16), (-220, 602, 4)), ((-290, 640, 18), (-215, 600, 4)), ((-196, 601, 330), (-196, 601.3, 0))]}
        for (nm, objs_, az, close) in G:
            if A.groups and nm not in A.groups.split(","): continue
            render_views(sc, cam, nm, objs_, az, close, fixed=FIX.get(nm))
        times["proof_renders"] = time.time() - t0
        layout(inst, "export")
    # ---- report
    tri_full = sum(tri.values()); tri_l = sum(tri_lite.values())
    fp_now = C.fingerprint(atlas + vert + inst)
    below = {o.name: round(min((o.matrix_world @ v.co).z for v in o.data.vertices), 3) for o in atlas + vert + inst if min((o.matrix_world @ v.co).z for v in o.data.vertices) < -0.005}
    rep = dict(item="farm", stage=A.stage, blender=bpy.app.version_string, seconds=round(time.time() - T0, 1), times={k: round(v, 1) for k, v in times.items()},
               triangles=dict(full=tri_full, full_budget=150000, full_ok=tri_full <= 150000, lite=tri_l, lite_budget=40000, lite_ok=tri_l <= 40000,
                              per_object_full=tri, per_object_lite=tri_lite),
               glb=dict(full_bytes=size_full, lite_bytes=size_lite, note="raw glTF from Blender, before meshopt; the cloud encoder compresses (budget 1,000 KB and 330 KB after meshopt)",
                        full=glb_check(os.path.join(A.out, "farm.glb")), lite=glb_check(os.path.join(A.out, "farm-lite.glb"))),
               bake_split=dict(atlas_objects=sorted(o.name for o in atlas), vertex_objects=sorted(o.name for o in vert + inst),
                               note="atlas objects read UV1 (TEXCOORD_1) into farm_ao, farm_grime, farm_night; vertex objects carry COLOR_0 = sky visibility (grey), _GRIME and _NIGHT (placed members only) as vertex attributes"),
               uv1=dict(full=uvs, lite=uvs_lite, islands=nisl, min_island_gap_px_at_2048=marg, lite_unmatched_faces=miss,
                        texel_per_screen_px=dict(shelter_pose_70m=round(uvs["texel_per_m_median"] / (900 / (2 * 70 * math.tan(math.radians(18)))), 2),
                                                 barn_pose_190m=round(uvs["texel_per_m_median"] / (900 / (2 * 190 * math.tan(math.radians(18)))), 2),
                                                 night_and_grime_1024_at_70m=round(uvs["texel_per_m_median"] / 2 / (900 / (2 * 70 * math.tan(math.radians(18)))), 2),
                                                 note="1440 by 900, vertical fov 36 degrees (RulesView), unique map texels per screen pixel")),
               bakes=st, vertex_bakes=vst, lamps=lamps_rec, lamps_note="night bake: these lights only, white, black world, 3 diffuse bounces; the web tints them warm",
               checks=checks, albedo=dict(min=int(min(min(c) for c in alb.values())), max=int(max(max(c) for c in alb.values())), out_of_range=bad),
               fingerprint=dict(full=fp_full, lite=fp_lite, full_after_proofs=fp_now), below_ground=below,
               instanced=dict(people="person_0..7 at x = 0, 1.2, ... 8.4 m, y 0, feet on z 0, facing minus y (three.js plus z); person_3 sits, seat height 0.45 m, origin under the hips",
                              cars="car_sedan and car_pickup at the origin, front toward plus x, wheels on z 0", tower="tower_section 6 m, leg circumradius 1.0 m at legs 0, 120, 240 degrees (three.js x, z as the code), scale x and y per section to taper; tower_top leg circumradius 0.7 m, light at 8.38 m",
                              hard_case="at the origin, front (latches) toward minus y, hinge at plus y"),
               job=dict(command="blender -b --factory-startup -P blender/r8/farm.py -- --out OUT/farm --stage final --gpu",
                        final_samples=dict(ao=512, night=1024, grime=16), final_sizes=RES,
                        estimate_rtx5090_minutes=None))
    cpu_s = t_ao + t_gr + t_ni + t_v
    if PROOF:
        # CPU proof: quarter size and 48 samples; final: 16 times the pixels, ao 512 and night 1024 samples
        px_ratio = 16; est_cpu = t_ao * px_ratio * 512 / 48 + t_ni * px_ratio * 1024 / 48 + t_gr * px_ratio + t_v * 1024 / 48
        rep["job"]["estimate_cpu1_seconds_final"] = round(est_cpu)
        rep["job"]["estimate_rtx5090_minutes"] = round(max(2.0, est_cpu / 60 / 150), 1)
        rep["job"]["estimate_note"] = "single CPU thread here to an RTX 5090 with OptiX taken as about 150 times faster for bakes; the calibration frame replaces it"
    C.report(A, "farm", rep)
    log("done")

if __name__ == "__main__":
    main()
