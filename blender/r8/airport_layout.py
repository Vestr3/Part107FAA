"""Revision 8 airport layout: the constants of blender/airport/build_airport.py (copied, not imported, because that
script writes app/airport/layout.json when it runs) plus the r8 placements shared by buildings.py and ground.py
(tie down spots, the drone site pad and farm track, the car park, the fence line and gates, the flood poles).
Pure Python, no bpy. Blender x east, y north, z up, metres. The web reads app/airport/layout.json (unchanged)."""
import math

FT = 0.3048
RW_L, RW_W = 6000 * FT, 100 * FT
X9, XE = -RW_L / 2, RW_L / 2
THR27 = XE - 700 * FT
BLAST = 200 * FT
TW_Y, TW_W = -400 * FT, 50 * FT
HOLD_Y = -250 * FT
CONN = {"A1": X9 + 25.0, "A2": 0.0, "A3": XE - 25.0}
APRON = (-470.0, -150.0, -80.0, -265.0)       # x0, y0 (north edge), x1, y1
SEG = (300.0, 175.0)
BEACON = (-545.0, -300.0, 24.0)
INNER, OUTER = 1300.0, 5000.0
FENCE = (X9 - BLAST - 260, -560.0, XE + 260, 420.0)   # airfield grass rectangle in the plates: x0, y0, x1, y1

# ---- structures, footprints exactly as build_airport.py builds them today (checked against public/airport/buildings.glb)
x0, y0, x1, y1 = APRON
HANGARS = [dict(cx=x0 + 45 + i * 62, cy=y1 - 30, w=46.0, d=36.0, h=10.5, rise=3.2, door_w=36.0, door_h=8.4) for i in range(4)]
OPEN_HANGAR = 2          # the one with its bifold door up and the lights on (in the opening shot behind the trainers)
THANGARS = [dict(cx=20.0, cy=-200.0 - r * 30, w=140.0, d=14.0, h=4.2, rise=1.0) for r in range(2)]
FBO = dict(cx=-60.0, cy=-285.0, w=34.0, d=16.0, h=7.2, roof_w=35.0, roof_d=17.0, roof_t=0.4,
           glass=dict(w=30.0, z0=1.0, z1=6.0), canopy=dict(cx=-60.0, cy=-274.0, w=14.0, d=6.0, z0=3.2, t=0.3))
FUEL = dict(pad=(x1 - 16, y1 + 22, 14.0, 11.0, 0.25), tanks=[(x1 - 18 + k * 4.2, y1 + 22) for k in range(2)],
            tank_r=1.6, tank_len=7.0, tank_z=1.9)
VAULT = dict(cx=SEG[0] - 40, cy=SEG[1] - 8, w=3.0, d=2.5, h=2.4)
LOT = dict(cx=-60.0, cy=-320.0, w=70.0, d=40.0)
ROOF_SCALE = 1.02        # today's gable roofs overhang the walls by 1 percent each side

# ---- expected bounding boxes of the main masses (today's buildings.glb, Blender coordinates) for the footprint gate
EXPECT = {}
for i, H in enumerate(HANGARS):
    EXPECT[f"hangar{i}_walls"] = ((H["cx"] - 23, H["cy"] - 18, 0.0), (H["cx"] + 23, H["cy"] + 18, 10.5))
    EXPECT[f"hangar{i}_gables"] = ((H["cx"] - 23, H["cy"] - 18, 0.0), (H["cx"] + 23, H["cy"] + 18, 13.7))
    EXPECT[f"hangar{i}_roof"] = ((H["cx"] - 23.46, H["cy"] - 18.36, 10.5), (H["cx"] + 23.46, H["cy"] + 18.36, 13.7))
for r, T in enumerate(THANGARS):
    EXPECT[f"thangar{r}_walls"] = ((T["cx"] - 70, T["cy"] - 7, 0.0), (T["cx"] + 70, T["cy"] + 7, 4.2))
    EXPECT[f"thangar{r}_roof"] = ((T["cx"] - 71.4, T["cy"] - 7.14, 4.2), (T["cx"] + 71.4, T["cy"] + 7.14, 5.2))
EXPECT["fbo_walls"] = ((-77.0, -293.0, 0.0), (-43.0, -277.0, 7.2))
EXPECT["fbo_roof"] = ((-77.5, -293.5, 7.2), (-42.5, -276.5, 7.6))
EXPECT["fbo_canopy"] = ((-67.0, -277.0, 3.2), (-53.0, -271.0, 3.5))
EXPECT["fuel_pad"] = ((-103.0, -248.5, 0.0), (-89.0, -237.5, 0.25))
EXPECT["tank0"] = ((-99.6, -246.5, 0.3), (-96.4, -239.5, 3.5))
EXPECT["tank1"] = ((-95.4, -246.5, 0.3), (-92.2, -239.5, 3.5))
EXPECT["beacon_tower"] = ((-546.71, -301.71, 0.0), (-543.29, -298.29, 24.05))
EXPECT["beacon_deck"] = ((-545.8, -300.8, 24.0), (-544.2, -299.2, 24.12))
EXPECT["vault"] = ((258.5, 165.75, 0.0), (261.5, 168.25, 2.4))

# ---- flood poles: the web's ground shader puts its night pools under these (engine.ts floods, x, north, height)
FLOODS_WEB = [(-430, -150, 12), (-330, -150, 12), (-230, -150, 12), (-130, -150, 12), (-60, -280, 6), (20, -190, 6)]
LOT_POLES = [(-96.6, -318.0, 6.0), (-23.4, -318.0, 6.0)]     # new: car park lights on the lot edges (not yet in the web's pool list)

# ---- tie down spots on the apron: row 1 holds the four parked trainers (engine.ts: x = apron x0 + 60 + 16 k, y -165)
def tiedown_spots():
    s = []
    for k in range(16): s.append((x0 + 60 + 16 * k, -165.0))
    for k in range(14): s.append((x0 + 60 + 16 * k, -205.0))
    return s
TIEDOWN_RING = [(-4.6, 1.3), (4.6, 1.3), (0.0, -4.6)]       # wing struts and tail, relative to a trainer nose north

# ---- fence: chain link 3 m outside the airfield grass rectangle, gates at the access road and the north track
FENCE_OFF = 3.0
FENCE_LINE = (FENCE[0] - FENCE_OFF, FENCE[1] - FENCE_OFF, FENCE[2] + FENCE_OFF, FENCE[3] + FENCE_OFF)
def access_x_at(y):
    pts = [(-60, -340), (-60, -420), (-40, -520), (0, -600)]
    for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
        if min(ay, by) <= y <= max(ay, by):
            t = (y - ay) / (by - ay); return ax + (bx - ax) * t
    return pts[-1][0]
GATE_S = dict(x=access_x_at(FENCE_LINE[1]), y=FENCE_LINE[1], w=10.0)      # double swing vehicle gate on the access road
GATE_N = dict(x=-80.0, y=FENCE_LINE[3], w=6.0)                             # farm track gate toward the drone site

# ---- the drone site (engine.ts site at V(-80, -side * 700); side = -1 with runway 27, the default)
SITE = (-80.0, 700.0)
SITE_PAD = dict(cx=-80.0, cy=700.0, w=14.0, d=14.0)            # gravel pad
TRACK = [(-80.0, FENCE[3] + 2.0), (-80.5, 520.0), (-78.0, 600.0), (-80.0, 693.0)]   # farm track from the north gate
TRACK_W = 3.4
HEADLAND = 3.0                                                 # mown grass edge round the pad and along the track

# ---- plates: world rectangles (Blender x0, y0, x1, y1) and pixel sizes at the final stage
PLATES = {
    "ground_inner": dict(rect=(-INNER, -INNER, INNER, INNER), px=(4096, 4096)),
    "ground_outer": dict(rect=(-OUTER, -OUTER, OUTER, OUTER), px=(2048, 2048)),
    "ground_apron": dict(rect=None, px=(4096, 1280)),
    "ground_site": dict(rect=(SITE[0] - 48, SITE[1] - 48, SITE[0] + 48, SITE[1] + 48), px=(2048, 2048)),
}
_aw = APRON[2] - APRON[0]; _ah = _aw * 1280 / 4096; _acy = (APRON[1] + APRON[3]) / 2
PLATES["ground_apron"]["rect"] = (APRON[0], _acy - _ah / 2, APRON[2], _acy + _ah / 2)
