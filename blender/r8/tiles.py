"""Revision 8, row 4: tiling detail textures (t_*), baked from Blender procedurals that are periodic by construction.

Every noise and Voronoi lookup runs in 4D on a flat torus: (ru cos 2pi u, ru sin 2pi u, rv cos 2pi v, rv sin 2pi v),
so the pattern repeats exactly at u = 1 and v = 1. Regular structure (ribs, blocks, boards, fasteners) is built from
fract() of whole multiples of u and v, which repeats too. Colour and height are baked (EMIT) on a plane whose UVs cover
0..1 at the tile's real size; the normal map is made from the baked height by central differences with wrap round, so
it is periodic and its scale is physical (metres per pixel known).

Delivery contract (also written to tiles.report.json):
- t_NAME_color: stored values (Non-Color data), each channel's mean is 0.5. The web loads it as linear data
  (NoColorSpace) and multiplies: albedo = base colour * 2 * texel. The base colour to pair is in the report.
- t_NAME_normal: tangent space, OpenGL convention (+X = +u, +Y = +v, as three.js and glTF), 8 bit stored as (n+1)/2.
- Tile size in metres per item in the report (repeat = surface size / tile size).
Usage: python tiles.py -- --out DIR --stage proof|final [--gpu] [--threads N]
"""
import bpy, sys, os, math, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import common as C
import util_ths as U
from nodes_ths import G, new_mat, TAU

A = C.args(lambda ap: ap.add_argument("--only", default=""))
FINAL = A.stage == "final"
RES = int(round(512 * A.scale))          # 512 final, 128 proof
LITE = RES // 2                          # 256 final colour only
SAMPLES = A.samples or (64 if FINAL else 48)
PROOF = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(A.out))), "proofs", os.path.basename(os.path.abspath(A.out)))
os.makedirs(PROOF, exist_ok=True)
T0 = time.time()

# name: (tile size in metres, paired base colour sRGB hex, what it is for)
TILES = {
    "metal":    (1.2192, "#9ea3a6", "ribbed sheet metal (R panel, 12 inch rib pitch, ribs run along v); hangar and barn cladding and roofs"),
    "block":    (1.6256, "#d8d3c8", "painted concrete block, running bond, 16 by 8 inch units, tooled joints; FBO and sheds"),
    "concrete": (2.0,    "#a8a397", "cast concrete, aggregate, pores and curing blotches; slabs, pads, footings"),
    "asphalt":  (2.0,    "#4a4a48", "dense graded asphalt, exposed aggregate, hairline cracks; roads, car park, apron edges"),
    "grass":    (1.5,    "#5d7a3a", "mown grass with clover and bare soil, seen from above or low; ground within 150 m"),
    "wood":     (1.12,   "#9b958a", "weathered boards 5.5 inch wide running along v, gaps, checks, knots, nails; barn, fence, shelter"),
}


def tor(g, u, v, S, fu, fv, off=(0, 0, 0, 0)):
    """torus coordinates whose features are about fu metres apart along u and fv metres along v"""
    return g.torus(u, v, S / (TAU * fu), S / (TAU * fv), off)


def mat_metal(g, u, v, S):
    P = 0.3048
    xm = g.mul(g.fract(g.mul(u, 4)), P)
    d = g.abs(g.sub(xm, P / 2))
    major = g.mrange(d, 0.046, 0.013, 0.0, 0.038, "SMOOTHSTEP")
    dmin = g.mn(g.abs(g.sub(xm, 0.055)), g.abs(g.sub(xm, P - 0.055)))
    minor = g.mrange(dmin, 0.011, 0.0, 0.0, 0.0045, "SMOOTHSTEP")
    pan = g.mrange(d, 0.050, 0.060, 0.0, 1.0)
    c1, w1 = tor(g, u, v, S, 0.35, 0.9)
    oil = g.mul(g.mul(g.sub(g.noise4(c1, w1, 1.0, 2.0, 0.5), 0.5), 0.0016), pan)
    ys = g.mul(g.sub(v, 0.5), S)
    r = g.sqrt(g.add(g.pw(g.sub(xm, 0.086), 2), g.pw(ys, 2)))
    screw = g.mul(g.sqrt(g.mx(g.sub(1.0, g.pw(g.div(r, 0.0085), 2)), 0.0)), 0.0035)
    height = g.add(g.add(major, minor), g.add(oil, screw))
    # colour: long streaks down the sheet, curing and chalk blotches, worn crests, dirt where water runs by the ribs
    c2, w2 = tor(g, u, v, S, 0.012, 0.45)
    streak = g.mul(g.sub(g.noise4(c2, w2, 1.0, 3.0, 0.55), 0.5), 0.16)
    c3, w3 = tor(g, u, v, S, 0.22, 0.22)
    blot = g.mul(g.sub(g.noise4(c3, w3, 1.0, 5.0, 0.6), 0.5), 0.12)
    crest = g.mul(g.mrange(d, 0.017, 0.010, 0.0, 1.0, "SMOOTHSTEP"), 0.045)
    run = g.mul(g.mrange(g.abs(g.sub(d, 0.049)), 0.009, 0.0, 0.0, 1.0, "SMOOTHSTEP"), -0.06)
    L = g.add(0.5, g.add(g.add(streak, blot), g.add(crest, run)))
    # rust: a halo round each screw and a run below it (v smaller is down the wall)
    halo = g.mrange(r, 0.016, 0.006, 0.0, 1.0, "SMOOTHSTEP")
    below = g.mul(g.mrange(ys, -0.20, 0.0, 0.0, 1.0), g.mrange(ys, 0.004, 0.0, 0.0, 1.0))   # only under the screw
    lane = g.mrange(g.abs(g.sub(xm, 0.086)), g.add(0.004, g.mul(g.mx(g.sub(0.0, ys), 0.0), 0.03)), 0.0, 0.0, 1.0, "SMOOTHSTEP")
    c4, w4 = tor(g, u, v, S, 0.004, 0.03)
    rn = g.mrange(g.noise4(c4, w4, 1.0, 3.0, 0.6), 0.35, 0.65, 0.3, 1.0)
    rust = g.mx(g.mul(halo, 0.9), g.mul(g.mul(g.mul(below, lane), rn), 0.55))
    ccol = g.comb(L, L, L)
    rcol = g.comb(g.mul(L, 1.22), g.mul(L, 0.86), g.mul(L, 0.62))
    return g.mixc(rust, ccol, rcol), height


def mat_block(g, u, v, S):
    BW, BH = S / 4, S / 8
    row = g.mod(g.floor(g.mul(v, 8)), 8); par = g.mod(row, 2)
    cx = g.add(g.mul(u, 4), g.mul(par, 0.5)); col = g.mod(g.floor(cx), 4)
    fx = g.fract(cx); fy = g.fract(g.mul(v, 8))
    dxj = g.mul(g.mn(fx, g.sub(1, fx)), BW); dyj = g.mul(g.mn(fy, g.sub(1, fy)), BH); dj = g.mn(dxj, dyj)
    tj = g.mn(g.div(dj, 0.0055), 1.0)
    hj = g.mul(g.sub(1.0, g.mul(tj, tj)), -0.005)
    arr = g.mrange(dj, 0.0055, 0.011, -0.0012, 0.0, "SMOOTHSTEP")
    rb = g.white(g.comb(col, row, 7.0))
    hb = g.mul(g.sub(rb, 0.5), 0.0012)
    cp, wp = tor(g, u, v, S, 0.0060, 0.0060)
    pd = g.vor4(cp, wp, 1.0); pcc = g.sep(g.vor4(cp, wp, 1.0, out="Color"))[0]
    pit = g.mul(g.mrange(pd, 0.38, 0.16, 0.0, 1.0, "SMOOTHSTEP"), g.mrange(pcc, 0.45, 0.55, 0.0, 1.0))
    cm, wm = tor(g, u, v, S, 0.06, 0.06)
    mott = g.sub(g.noise4(cm, wm, 1.0, 4.0, 0.6), 0.5)
    cf, wf = tor(g, u, v, S, 0.0025, 0.0025)
    fine = g.mul(g.sub(g.noise4(cf, wf, 1.0, 3.0, 0.6), 0.5), 0.0005)
    cc, wc = tor(g, u, v, S, 0.025, 0.025)
    chip = g.mul(g.mrange(g.noise4(cc, wc, 1.0, 4.0, 0.6), 0.64, 0.74, 0.0, 1.0), g.mrange(dj, 0.022, 0.006, 0.0, 1.0))
    face = g.mul(g.sub(1.0, g.mrange(dj, 0.0055, 0.004, 0.0, 1.0)), 1.0)
    height = g.add(g.add(hj, arr), g.mul(face, g.add(g.add(hb, fine), g.add(g.mul(pit, -0.0012), g.mul(chip, -0.003)))))
    cd, wd = tor(g, u, v, S, 0.35, 0.35)
    dirt = g.mul(g.sub(g.noise4(cd, wd, 1.0, 5.0, 0.6), 0.5), 0.09)
    jm = g.mrange(dj, 0.0065, 0.0035, 0.0, 1.0, "SMOOTHSTEP")
    L = g.add(0.5, g.add(g.add(dirt, g.mul(g.sub(rb, 0.5), 0.05)), g.add(g.mul(jm, -0.10), g.mul(pit, -0.16))))
    L = g.add(L, g.add(g.mul(mott, 0.07), g.mul(fine, 60.0)))
    paint = g.comb(L, g.mul(L, 0.995), g.mul(L, 0.98))
    bare = g.comb(g.mul(L, 0.84), g.mul(L, 0.82), g.mul(L, 0.78))
    return g.mixc(chip, paint, bare), height


def mat_concrete(g, u, v, S):
    ca, wa = tor(g, u, v, S, 0.007, 0.007)
    vc = g.vor4(ca, wa, 1.0, out="Color"); agg = g.sep(vc)[0]
    cb, wb = tor(g, u, v, S, 0.28, 0.28)
    b1 = g.sub(g.noise4(cb, wb, 1.0, 6.0, 0.62), 0.5)
    cb2, wb2 = tor(g, u, v, S, 0.9, 0.9)
    b2 = g.sub(g.noise4(cb2, wb2, 1.0, 2.0, 0.5), 0.5)
    cp, wp = tor(g, u, v, S, 0.035, 0.035)
    pdist = g.vor4(cp, wp, 1.0); pcol = g.sep(g.vor4(cp, wp, 1.0, out="Color"))[0]
    pore = g.mul(g.mrange(pdist, 0.11, 0.05, 0.0, 1.0, "SMOOTHSTEP"), g.mrange(pcol, 0.62, 0.66, 0.0, 1.0))
    cs, ws = tor(g, u, v, S, 0.05, 0.5)
    stre = g.sub(g.noise4(cs, ws, 1.0, 3.0, 0.5), 0.5)
    cf, wf = tor(g, u, v, S, 0.004, 0.004)
    fine = g.sub(g.noise4(cf, wf, 1.0, 3.0, 0.6), 0.5)
    ch, wh = tor(g, u, v, S, 0.012, 0.012)
    hd = g.vor4(ch, wh, 1.0); hc = g.sep(g.vor4(ch, wh, 1.0, out="Color"))[0]
    pin = g.mul(g.mrange(hd, 0.26, 0.10, 0.0, 1.0, "SMOOTHSTEP"), g.mrange(hc, 0.62, 0.66, 0.0, 1.0))
    ct, wt = tor(g, u, v, S, 0.45, 0.45)
    tv = g.vor4(ct, wt, 1.0)
    swirl = g.mul(g.sin(g.mul(tv, 55.0)), g.mrange(g.noise4(cb2, g.add(wb2, 3.0), 1.0, 2.0, 0.5), 0.45, 0.65, 0.0, 1.0))
    height = g.add(g.add(g.mul(fine, 0.0008), g.mul(b1, 0.0012)), g.add(g.mul(pore, -0.0025), g.mul(pin, -0.0012)))
    height = g.add(height, g.mul(swirl, 0.00012))
    L = g.add(0.5, g.add(g.add(g.mul(g.sub(agg, 0.5), 0.12), g.mul(b1, 0.18)), g.add(g.add(g.mul(b2, 0.08), g.mul(stre, 0.035)), g.mul(pore, -0.22))))
    L = g.add(L, g.add(g.add(g.mul(pin, -0.22), g.mul(swirl, 0.018)), g.mul(fine, 0.06)))
    tint = g.mul(b2, 0.04)
    return g.comb(g.add(L, tint), L, g.sub(L, tint)), height


def mat_asphalt(g, u, v, S):
    ca, wa = tor(g, u, v, S, 0.0095, 0.0095)
    d = g.vor4(ca, wa, 1.0); cc = g.sep(g.vor4(ca, wa, 1.0, out="Color"))
    de = g.vor4(ca, wa, 1.0, feature="DISTANCE_TO_EDGE")
    stone = g.mul(g.mrange(de, 0.03, 0.12, 0.0, 1.0, "SMOOTHSTEP"), g.mrange(cc[0], 0.10, 0.20, 0.0, 1.0))
    cb, wb = tor(g, u, v, S, 0.35, 0.35)
    blot = g.sub(g.noise4(cb, wb, 1.0, 5.0, 0.6), 0.5)
    ck, wk = tor(g, u, v, S, 0.55, 0.55)
    edge = g.vor4(ck, wk, 1.0, feature="DISTANCE_TO_EDGE")
    cn, wn = tor(g, u, v, S, 0.12, 0.12)
    brk = g.mrange(g.noise4(cn, wn, 1.0, 3.0, 0.5), 0.48, 0.60, 0.0, 1.0)
    crack = g.mul(g.mrange(edge, 0.018, 0.004, 0.0, 1.0, "SMOOTHSTEP"), brk)
    cf, wf = tor(g, u, v, S, 0.003, 0.003)
    fine = g.sub(g.noise4(cf, wf, 1.0, 3.0, 0.6), 0.5)
    height = g.add(g.add(g.mul(stone, g.add(0.0006, g.mul(g.mrange(de, 0.02, 0.2, 0.0, 1.0), 0.0012))), g.mul(fine, 0.0004)), g.mul(crack, -0.004))
    stoneL = g.add(0.50, g.mul(g.sub(cc[1], 0.5), 0.36))
    stoneL = g.add(stoneL, g.mul(g.mrange(de, 0.05, 0.25, 0.0, 1.0), 0.10))   # worn stone tops lighter in the middle
    binder = g.add(0.26, g.mul(fine, 0.10))
    L = g.add(g.mix(stone, binder, stoneL), g.add(g.mul(blot, 0.13), g.mul(crack, -0.20)))
    warm = g.mul(g.sub(cc[2], 0.5), g.mul(stone, 0.06))
    return g.comb(g.add(L, warm), L, g.sub(L, warm)), height


def mat_grass(g, u, v, S):
    """mown grass seen from above: six layers of blade strokes in six directions, painted bottom to top (the lower
    layers darker, in the shade of the ones above), on dark thatch and soil; patches of denser, yellower or bluer
    grass and of clover. All directions are whole number combinations of u and v, so every layer still tiles."""
    cpz, wpz = tor(g, u, v, S, 0.30, 0.30)
    patch = g.noise4(cpz, wpz, 1.0, 3.0, 0.55)
    cs, ws = tor(g, u, v, S, 0.10, 0.10)
    sparse = g.mrange(g.noise4(cs, ws, 1.0, 5.0, 0.6), 0.30, 0.42, 0.55, 0.0)     # thin spots show the thatch
    L = g.comb(0.17, 0.14, 0.09)                                                   # thatch and soil
    height = g.s(0.0)
    dirs = ((u, v, 1.0), (v, u, 1.0), (g.add(u, v), g.sub(u, v), 1.41421), (g.sub(u, v), g.add(u, v), 1.41421),
            (g.add(u, g.mul(v, 2)), g.sub(g.mul(u, 2), v), 2.23607), (g.sub(g.mul(u, 2), v), g.add(u, g.mul(v, 2)), 2.23607))
    order = (4, 0, 2, 5, 1, 3)
    for n, k in enumerate(order):
        a, b, sc = dirs[k]
        c, w = tor(g, a, b, S * sc, 0.0048, 0.034, (k * 3.1, n * 1.3, k * 1.7, n * 0.7))
        d = g.vor4(c, w, 1.0); cc = g.sep(g.vor4(c, w, 1.0, out="Color"))
        present = g.mrange(g.add(cc[0], g.mul(g.sub(sparse, 0.0), -0.6)), 0.18, 0.30, 0.0, 1.0)
        blade = g.mul(g.mrange(d, 0.52, 0.18, 0.0, 1.0, "SMOOTHSTEP"), present)
        bright = 0.42 + 0.58 * n / 5.0
        lum = g.mul(bright, g.add(0.75, g.mul(cc[1], 0.5)))
        hue = g.mul(g.sub(patch, 0.5), 0.35)
        dry = g.mrange(cc[2], 0.90, 0.95, 0.0, 1.0)
        green = g.comb(g.mul(lum, g.add(0.42, hue)), g.mul(lum, 0.62), g.mul(lum, g.sub(0.22, g.mul(hue, 0.5))))
        straw = g.comb(g.mul(lum, 0.70), g.mul(lum, 0.62), g.mul(lum, 0.34))
        L = g.mixc(blade, L, g.mixc(dry, green, straw))
        height = g.mx(height, g.mul(blade, 0.0008 * (n + 1)))
    ck, wk = tor(g, u, v, S, 0.010, 0.010)
    cl = g.mrange(g.vor4(ck, wk, 1.0), 0.50, 0.22, 0.0, 1.0, "SMOOTHSTEP")
    cz, wz = tor(g, u, v, S, 0.18, 0.18)
    clover = g.mul(cl, g.mrange(g.noise4(cz, wz, 1.0, 4.0, 0.55), 0.58, 0.66, 0.0, 0.85))
    L = g.mixc(clover, L, g.comb(0.20, 0.36, 0.17))
    height = g.add(height, g.mul(clover, 0.002))
    return L, height


def mat_wood(g, u, v, S):
    BWm = S / 8
    b = g.mod(g.floor(g.mul(u, 8)), 8); t = g.fract(g.mul(u, 8))
    rb = g.white(g.comb(b, 3.1, 0.0)); rb2 = g.white(g.comb(b, 5.7, 1.0)); rb3 = g.white(g.comb(b, 9.3, 2.0))
    dg = g.mul(g.mn(t, g.sub(1, t)), BWm)
    gap = g.mrange(dg, 0.0036, 0.0016, 0.0, 1.0, "SMOOTHSTEP")
    ease = g.mrange(dg, 0.014, 0.0036, 0.0, -0.0016, "SMOOTHSTEP")
    tc = g.mul(g.sub(t, 0.5), 2.0); cup = g.mul(g.mul(tc, tc), g.add(0.0006, g.mul(rb3, 0.0012)))
    s = g.fract(g.add(v, rb)); djn = g.mul(g.mn(s, g.sub(1, s)), S)
    butt = g.mrange(djn, 0.0026, 0.0010, 0.0, 1.0, "SMOOTHSTEP")
    off = (g.mul(rb, 7.0), g.mul(rb2, 7.0), g.mul(rb3, 5.0), 0.0)
    cg, wg = tor(g, u, v, S, 0.010, 0.30, off)
    gn = g.noise4(cg, wg, 1.0, 5.0, 0.55, distort=0.25)
    rings = g.fract(g.mul(gn, 11.0))
    late = g.mrange(rings, 0.55, 0.80, 0.0, 1.0, "SMOOTHSTEP")
    cf, wf = tor(g, u, v, S, 0.0015, 0.05, off)
    fiber = g.sub(g.noise4(cf, wf, 1.0, 3.0, 0.6), 0.5)
    ck, wk = tor(g, u, v, S, 0.0022, 0.16, (g.mul(rb2, 3.0), 0.0, g.mul(rb, 3.0), 0.0))
    ckn = g.noise4(ck, wk, 1.0, 2.0, 0.5)
    cm, wm = tor(g, u, v, S, 0.09, 0.09, off)
    chk = g.mul(g.mrange(g.abs(g.sub(ckn, 0.5)), 0.016, 0.003, 0.0, 1.0, "SMOOTHSTEP"), g.mrange(g.noise4(cm, wm, 1.0, 2.0, 0.5), 0.56, 0.66, 0.0, 1.0))
    cn, wn = tor(g, u, v, S, 0.22, 0.22, off)
    kd = g.vor4(cn, wn, 1.0); kc = g.sep(g.vor4(cn, wn, 1.0, out="Color"))[0]
    knot = g.mul(g.mrange(kd, 0.075, 0.035, 0.0, 1.0, "SMOOTHSTEP"), g.mrange(kc, 0.80, 0.82, 0.0, 1.0))
    yn = g.mul(g.sub(g.fract(g.add(g.mul(v, 2), 0.5)), 0.5), S / 2)
    rn = g.mn(g.sqrt(g.add(g.pw(g.mul(g.sub(t, 0.28), BWm), 2), g.pw(yn, 2))), g.sqrt(g.add(g.pw(g.mul(g.sub(t, 0.72), BWm), 2), g.pw(yn, 2))))
    nail = g.mrange(rn, 0.0042, 0.0030, 0.0, 1.0, "SMOOTHSTEP")
    stain = g.mul(g.mrange(rn, 0.016, 0.004, 0.0, 1.0, "SMOOTHSTEP"), g.mrange(yn, 0.006, -0.03, 1.0, 0.0))
    board = g.sub(1.0, gap)
    height = g.add(g.mul(gap, -0.006), g.mul(board, g.add(g.add(g.add(ease, cup), g.mul(late, 0.0007)),
                   g.add(g.add(g.mul(fiber, 0.0003), g.mul(chk, -0.0022)), g.add(g.mul(butt, -0.003), g.mul(nail, 0.0004))))))
    cw, ww = tor(g, u, v, S, 0.25, 0.6)
    weath = g.noise4(cw, ww, 1.0, 4.0, 0.55)
    L = g.add(0.53, g.add(g.add(g.mul(g.sub(rb, 0.5), 0.12), g.mul(g.sub(late, 0.5), 0.09)), g.add(g.mul(fiber, 0.10), g.mul(g.sub(weath, 0.5), 0.10))))
    L = g.add(L, g.add(g.add(g.mul(chk, -0.22), g.mul(gap, -0.35)), g.add(g.mul(butt, -0.20), g.mul(knot, -0.18))))
    grey = g.comb(L, g.mul(L, 0.985), g.mul(L, 0.955))
    brown = g.comb(g.mul(L, 1.12), g.mul(L, 0.95), g.mul(L, 0.76))
    wb = g.mrange(weath, 0.42, 0.62, 0.55, 0.0)
    c1 = g.mixc(g.add(wb, g.mul(knot, 0.6)), grey, brown)
    rust = g.comb(0.42, 0.26, 0.17)
    c2 = g.mixc(g.mul(stain, 0.5), c1, rust)
    return g.mixc(nail, c2, g.comb(0.16, 0.15, 0.14)), height


MATS = {"metal": mat_metal, "block": mat_block, "concrete": mat_concrete, "asphalt": mat_asphalt, "grass": mat_grass, "wood": mat_wood}


PAD = 4   # pixels baked beyond each edge and cut off, so no edge pixel loses half its filter footprint


def bake_plane(S, res):
    """Plane with two UV maps: bakeuv (0..1, the bake target) and UVMap (tile coordinates -PAD/res .. 1+PAD/res,
    read by the procedurals). The baked image is res + 2 PAD pixels and is cropped back to res."""
    e = PAD / res
    bpy.ops.mesh.primitive_plane_add(size=S * (1 + 2 * e)); p = bpy.context.object; p.name = "tile_plane"
    me = p.data; tile = me.uv_layers[0]; tile.name = "UVMap"; bk = me.uv_layers.new(name="bakeuv")
    for lp in me.loops:
        uvb = bk.data[lp.index].uv; uvt = tile.data[lp.index].uv
        uvt.x = -e + uvb.x * (1 + 2 * e); uvt.y = -e + uvb.y * (1 + 2 * e)
    me.uv_layers.active = bk; bk.active_render = True
    return p


def bake_array(p, res):
    full = res + 2 * PAD
    img = bpy.data.images.new("_tb", full, full, float_buffer=True, alpha=False)
    nt = p.active_material.node_tree
    n = nt.nodes.get("_bake") or nt.nodes.new("ShaderNodeTexImage"); n.name = "_bake"; n.image = img
    nt.nodes.active = n; n.select = True
    bpy.ops.object.select_all(action="DESELECT"); p.select_set(True); bpy.context.view_layer.objects.active = p
    sc = bpy.context.scene; sc.render.bake.margin = 0; sc.render.bake.target = "IMAGE_TEXTURES"
    bpy.ops.object.bake(type="EMIT", margin=0)
    a = np.array(img.pixels[:], np.float32).reshape(full, full, 4)[PAD:PAD + res, PAD:PAD + res, :3].copy()   # bpy rows: v from 0
    bpy.data.images.remove(img); return a


def normal_from_height(h, S):
    """h in metres, bpy row order (row = v). Central differences with wrap; OpenGL tangent space."""
    px = S / h.shape[0]
    dhdu = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) / (2 * px)
    dhdv = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) / (2 * px)
    n = np.stack([-dhdu, -dhdv, np.ones_like(h)], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return n


def seam(a8):
    """a8: HxWxC 0..255 ints (top row first). Excess of the wrap step over the mean interior step, both ways."""
    a = a8.astype(np.float64)
    wrap_u = np.abs(a[:, 0] - a[:, -1]).mean(); in_u = np.abs(np.diff(a, axis=1)).mean()
    wrap_v = np.abs(a[0] - a[-1]).mean(); in_v = np.abs(np.diff(a, axis=0)).mean()
    return {"wrap_step_u": round(wrap_u, 3), "interior_step_u": round(in_u, 3), "wrap_step_v": round(wrap_v, 3),
            "interior_step_v": round(in_v, 3), "excess_max": round(max(wrap_u - in_u, wrap_v - in_v), 3),
            "pass": bool(max(wrap_u - in_u, wrap_v - in_v) < 2.0)}


def preview_material(name, base_hex, col_path, nrm_path, S):
    """A plane 3 by 3 tiles with the delivered maps used as the web will: base * 2 * detail, normal map."""
    m = bpy.data.materials.new("prev_" + name); m.use_nodes = True; nt = m.node_tree; b = nt.nodes["Principled BSDF"]
    tc = nt.nodes.new("ShaderNodeTexCoord"); mp = nt.nodes.new("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (3, 3, 1)
    nt.links.new(tc.outputs["UV"], mp.inputs[0])
    ci = nt.nodes.new("ShaderNodeTexImage"); ci.image = bpy.data.images.load(col_path); ci.image.colorspace_settings.name = "Non-Color"
    ni = nt.nodes.new("ShaderNodeTexImage"); ni.image = bpy.data.images.load(nrm_path); ni.image.colorspace_settings.name = "Non-Color"
    for t in (ci, ni): nt.links.new(mp.outputs[0], t.inputs[0]); t.interpolation = "Cubic"
    h = base_hex.lstrip("#"); srgb = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in srgb]
    mul = nt.nodes.new("ShaderNodeMix"); mul.data_type = "RGBA"; mul.blend_type = "MULTIPLY"; mul.inputs[0].default_value = 1.0
    mul.inputs[6].default_value = (lin[0] * 2, lin[1] * 2, lin[2] * 2, 1); nt.links.new(ci.outputs[0], mul.inputs[7])
    nt.links.new(mul.outputs[2], b.inputs["Base Color"])
    nm = nt.nodes.new("ShaderNodeNormalMap"); nt.links.new(ni.outputs[0], nm.inputs["Color"]); nt.links.new(nm.outputs[0], b.inputs["Normal"])
    rough = {"metal": 0.45, "glass": 0.1}.get(name, 0.88); b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = 0.6 if name == "metal" else 0.0
    return m


def main():
    sc = C.reset(); C.device(A, SAMPLES)
    sc.cycles.samples = SAMPLES
    rep = {"item": "tiles", "stage": A.stage, "res": RES, "lite_res": LITE, "samples": SAMPLES, "tiles": {},
           "contract": {"color": "Non-Color data, per channel mean 0.5; web: albedo = base * 2 * texel (load as NoColorSpace)",
                        "normal": "tangent space, OpenGL (+Y = +v), (n+1)/2", "periodic": "4D noise on a flat torus plus whole multiple fract() structure"}}
    sheets = []
    names = [n for n in TILES if not A.only or n in A.only.split(",")]
    for name in names:
        S, base, what = TILES[name]
        t1 = time.time()
        for o in list(bpy.data.objects): bpy.data.objects.remove(o)
        p = bake_plane(S, RES)

        def bake_both(shift):
            m, g = new_mat(f"tile_{name}_{shift}"); p.data.materials.clear(); p.data.materials.append(m)
            uv = g.uv("UVMap"); u, v, _ = g.sep(uv)
            if shift: u, v = g.add(u, shift), g.add(v, shift)
            col, hgt = MATS[name](g, u, v, S)
            em = g.emit_out(col)
            c = bake_array(p, RES)
            g.nt.links.new(g.comb(g.add(hgt, 0.5), 0.0, 0.0), em.inputs[0])
            return c, bake_array(p, RES)[..., 0] - 0.5
        c, h = bake_both(0.0)
        cs, hs = bake_both(0.5)      # the same tile moved half a tile: its middle is where the first one wraps
        raw_mean = c.reshape(-1, 3).mean(0)
        cn = np.clip(c - raw_mean + 0.5, 0.02, 0.98)
        nrm = normal_from_height(h, S)
        top = lambda a: a[::-1]
        col8 = np.round(top(cn) * 255).astype(np.uint8); nrm8 = np.round(top((nrm + 1) / 2) * 255).astype(np.uint8)
        base_p = os.path.join(A.out, f"t_{name}")
        U.write_img(base_p + "_color.png", col8 / 255.0, depth="8")
        U.write_img(base_p + "_normal.png", nrm8 / 255.0, depth="8")
        U.write_exr(os.path.join(A.out, "exr", f"t_{name}_color.exr"), top(cn))
        U.write_exr(os.path.join(A.out, "exr", f"t_{name}_normal.exr"), top((nrm + 1) / 2))
        U.write_exr(os.path.join(A.out, "exr", f"t_{name}_height.exr"), top(h))
        lite = U.box_down(top(cn), 2); U.write_img(base_p + "_color-lite.png", np.round(lite * 255) / 255.0, depth="8")
        sl = np.degrees(np.arccos(np.clip(nrm[..., 2], -1, 1)))
        rep["tiles"][name] = {
            "what": what, "tile_m": S, "m_per_px": round(S / RES, 5), "pair_base_srgb": base,
            "color_mean_raw": [round(float(x), 4) for x in raw_mean], "color_mean": [round(float(x), 4) for x in (col8.reshape(-1, 3).mean(0) / 255)],
            "color_std": [round(float(x), 4) for x in (col8.reshape(-1, 3).std(0) / 255)],
            "color_min_max": [int(col8.min()), int(col8.max())],
            "height_mm": [round(float(h.min() * 1000), 2), round(float(h.max() * 1000), 2)],
            "normal_slope_deg_p50_p99": [round(float(np.percentile(sl, 50)), 1), round(float(np.percentile(sl, 99)), 1)],
            "nan": int(np.isnan(c).sum() + np.isnan(h).sum()),
            "seam_color": seam(col8), "seam_normal": seam(nrm8), "seconds": round(time.time() - t1, 1)}
        # the seam test that counts: roll the tile by half so its edges meet in the middle, and compare with the
        # tile baked half a tile over (no edges there). The difference along the meeting lines is the seam.
        hN = RES // 2
        csn = np.clip(cs - raw_mean + 0.5, 0.02, 0.98); ns = normal_from_height(hs, S)
        rc = np.roll(cn, (hN, hN), (0, 1)); rn = np.roll((nrm + 1) / 2, (hN, hN), (0, 1))
        band = np.zeros((RES, RES), bool); band[hN - 2:hN + 2] = True; band[:, hN - 2:hN + 2] = True
        dc = np.abs(rc - csn) * 255; dn = np.abs(rn - (ns + 1) / 2) * 255
        rep["tiles"][name]["seam_test"] = {
            "color_seam_mean": round(float(dc[band].mean()), 3), "color_elsewhere_mean": round(float(dc[~band].mean()), 3),
            "color_seam_p99": round(float(np.percentile(dc[band], 99)), 3),
            "normal_seam_mean": round(float(dn[band].mean()), 3), "normal_elsewhere_mean": round(float(dn[~band].mean()), 3),
            "normal_seam_p99": round(float(np.percentile(dn[band], 99)), 3)}
        st = rep["tiles"][name]["seam_test"]
        # both bakes carry their own sampling noise, so the seam is what the meeting lines add over that floor
        st["color_excess"] = round(st["color_seam_mean"] - st["color_elsewhere_mean"], 3)
        st["normal_excess"] = round(st["normal_seam_mean"] - st["normal_elsewhere_mean"], 3)
        st["pass"] = bool(st["color_excess"] < 2.0 and st["normal_excess"] < 2.0 and st["color_elsewhere_mean"] < 8 and st["normal_elsewhere_mean"] < 8)
        print("SEAM", name, json.dumps(st))
        print("TILE", name, json.dumps(rep["tiles"][name]["seam_color"]), json.dumps(rep["tiles"][name]["seam_normal"]))
        sheets.append((name, base, base_p + "_color.png", base_p + "_normal.png", col8, nrm8, S))
    # proof: per tile, the colour, the normal, a 2 by 2 repeat (seams would show as lines), a lit 3 by 3 plane
    sc.cycles.samples = 48 if not FINAL else 128
    pics = []
    for name, base, cp, npth, col8, nrm8, S in sheets:
        for o in list(bpy.data.objects): bpy.data.objects.remove(o)
        bpy.ops.mesh.primitive_plane_add(size=3 * S); pl = bpy.context.object
        pl.data.materials.append(preview_material(name, base, cp, npth, S))
        U.nishita(0.03, 35.0, 230.0)   # 0.18 grey reads about 0.45 sRGB under PBR Neutral
        cam = U.camera("cam", (2.4 * S, -2.6 * S, 1.35 * S), (0.1 * S, 0.1 * S, 0), lens=40)
        W, H = (960, 600) if FINAL else (480, 300)
        lit = U.render(os.path.join(PROOF, f"lit_{name}.png"), cam, W, H)
        rep2 = np.tile(col8, (2, 2, 1)) / 255.0
        pics += [col8 / 255.0, nrm8 / 255.0, rep2, lit[..., :3]]
    if pics:
        U.write_img(os.path.join(PROOF, "tiles_sheet.png"), U.sheet(pics, 4, 360, 225), depth="8", colorspace="sRGB")
    rep["proof_sheet"] = os.path.join(PROOF, "tiles_sheet.png")
    rep["sheet_columns"] = "colour, normal, 2x2 repeat of colour, lit 3x3 plane (base*2*detail, Nishita sun 35 deg)"
    rep["gates"] = {"seam_all_pass": all(t["seam_test"]["pass"] for t in rep["tiles"].values()),
                    "mean_0p5_all": all(max(abs(x - 0.5) for x in t["color_mean"]) < 0.01 for t in rep["tiles"].values()),
                    "nan": sum(t["nan"] for t in rep["tiles"].values())}
    rep["job"] = {"command": "blender -b --factory-startup -P r8/tiles.py -- --out out/tiles --stage final --gpu",
                  "est_rtx5090_s": 60, "cloud_seconds": round(time.time() - T0, 1)}
    rep["script_sha"] = U.script_sha(os.path.abspath(__file__))
    C.report(A, "tiles", rep)


main()
