"""Revision 8: the G3 texel density numbers and the proof/final fingerprint comparison for tiles, horizon, slab and
tunnel, merged into each item's report.json. Plain Python (no Blender). Usage: python gates_ths.py OUT_ROOT
(OUT_ROOT holds tiles/, horizon/, slab/, tunnel/ with their report.json and the fp_final.json the --fp-only runs wrote)."""
import json, math, os, sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/r8/out"
H = 900   # screen height in px (1440 by 900)


def mpp(d, fov_v):
    """metres per screen pixel at distance d for a vertical field of view fov_v degrees"""
    return d * 2 * math.tan(math.radians(fov_v) / 2) / H


def load(item):
    p = os.path.join(ROOT, item, item + ".report.json"); return p, json.load(open(p))


def fpcmp(item, rep, key_proof):
    p = os.path.join(ROOT, item, "fp_final.json")
    if not os.path.exists(p): return {"measured": False}
    fin = json.load(open(p)); return {"measured": True, "proof": key_proof, "final": fin, "match": None}


# tiles: detail tiles must give at least 1 texel per screen pixel at the nearest camera they are used from
p, r = load("tiles")
cams = {"slab hot day 1.36 m fov 23.8": mpp(1.36, 23.76), "preflight 1.1 m fov 40": mpp(1.1, 40), "eye 2 m fov 36": mpp(2, 36),
        "apron 10 m fov 36": mpp(10, 36), "buildings 30 m fov 36": mpp(30, 36)}
g3 = {}
for n, t in r["tiles"].items():
    final_mpx = t["tile_m"] / 512
    g3[n] = {"tile_mm_per_texel_final": round(final_mpx * 1000, 2), **{c: round(m / final_mpx, 2) for c, m in cams.items()}}
r["G3_texel_per_screen_px"] = {"rule": ">= 1.0 for detail tiles", "by_camera": g3}
json.dump(r, open(p, "w"), indent=1)

# slab: unique maps >= 0.5 texel per screen pixel
p, r = load("slab")
tpm = r["uv1"]["texel_per_m_median"]
r["G3_texel_per_screen_px"] = {"rule": ">= 0.5 unique", "texel_per_m_final": round(tpm, 1),
                               "hot day 1.36 m fov 23.8": round(mpp(1.36, 23.76) * tpm, 2), "preflight 1.1 m fov 40": round(mpp(1.1, 40) * tpm, 2),
                               "part by part about 2.5 m fov 30": round(mpp(2.5, 30) * tpm, 2)}
fp = os.path.join(ROOT, "slab", "fp_final.json")
if os.path.exists(fp):
    fin = json.load(open(fp)); r["fingerprint_final"] = fin
    r["fingerprint_match"] = fin["fp"] == r["fingerprint"]
json.dump(r, open(p, "w"), indent=1)

# tunnel
p, r = load("tunnel")
tpm = r["uv1"]["full"]["texel_per_m_median"]
r["G3_texel_per_screen_px"] = {"rule": ">= 0.5 unique", "texel_per_m_final": round(tpm, 1),
                               "opening camera to back wall 18.3 m": round(mpp(18.3, 36) * tpm, 2),
                               "opening camera to the floor below the wing 14.4 m": round(mpp(14.4, 36) * tpm, 2),
                               "nearest orbit 4 m": round(mpp(4, 36) * tpm, 2)}
r["uv1_margin_note"] = ("the packer keeps 8 px at 1024 (lite: at 512) between islands by construction; inside the "
                        "honeycomb island the wall rectangles sit 0.07 m (1.7 texels) apart and inside a box island the "
                        "unrolled faces touch, which the raster margin tool reports as 1 px")
fp = os.path.join(ROOT, "tunnel", "fp_final.json")
if os.path.exists(fp):
    fin = json.load(open(fp)); r["fingerprint_final"] = fin
    r["fingerprint_match"] = {"full": fin["full"]["fp"] == r["fingerprint"]["full"], "lite": fin["lite"]["fp"] == r["fingerprint"]["lite"]}
json.dump(r, open(p, "w"), indent=1)

# horizon: one texel is 360/4096 deg across and (el1-el0)/384 deg up
p, r = load("horizon")
eq = r["meta"]["equirect"]
deg_u = 360 / 4096; deg_v = (eq["el1_deg"] - eq["el0_deg"]) / 384
scr = 36 / H
r["G3_texel_per_screen_px"] = {"rule": ">= 0.5 unique", "equirect_across": round(scr / deg_u, 2), "equirect_up": round(scr / deg_v, 2),
                               "note": "across is the binding direction: 4096 px round 360 deg is 0.088 deg a texel, a 36 deg view on 900 px is 0.04 deg a pixel"}
fp = os.path.join(ROOT, "horizon", "fp_final.json")
if os.path.exists(fp):
    fin = json.load(open(fp)); r["fingerprint_final"] = fin; r["fingerprint_match"] = fin["fp"] == r["fingerprint"]
json.dump(r, open(p, "w"), indent=1)
print("gates merged")
