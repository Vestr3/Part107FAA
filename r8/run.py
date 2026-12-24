"""Revision 8 render job: the one entry point (plan section 5).

On the PC (Windows, from the folder that holds repo\\):
    %BL% -b --factory-startup -P repo\\r8\\run.py -- --stage preflight [--push]
    %BL% -b --factory-startup -P repo\\r8\\run.py -- --stage proof
    %BL% -b --factory-startup -P repo\\r8\\run.py -- --stage final --push
Options: --only ITEM[,ITEM]  --skip ITEM[,ITEM]  --work DIR (default: the folder beside repo, work\\)
Cloud only (never on the PC): --cpu --threads N (no GPU), --samples N (smoke test of the final stage; the done files
then say so and a real final run redoes those items), --stage proof --record (writes the proof numbers into
expected.json), --stage pack (rebuilds r8/inputs from the cloud folders), --stage hashes (script hashes only).

What each stage does
  preflight  Blender 5.2.x, OptiX with only the RTX 5090 ticked, script hashes against expected.json, 12 GB free video
             memory (waits and checks every 60 s for up to 30 min), 5 GB free disk, inputs unpacked and checked, with
             --push an empty test commit and git push --dry-run, then one 256 sample calibration frame: samples per
             second and a projected time for every item.
  proof      every item at the cloud proof settings (48 samples, quarter size) on this machine: geometry fingerprints
             must equal expected.json and every proof frame's mean colour must be within 0.015 of the cloud's.
  final      one Blender process per item at the job.json settings. EXR masters stay in work\\final\\out\\ITEM (never
             pushed); the files the cloud needs go to repo\\r8\\out\\ITEM, then repo\\r8\\done\\ITEM.json (parameter
             hash, SHA256 of every output, seconds, peak memory). Finished items are skipped on a rerun; a failed item
             is retried once at the end. With --push, r8/out and r8/done are committed and pushed after each group.
"""
import sys, os, json, time, hashlib, shutil, subprocess, argparse, glob, fnmatch, platform, threading, tarfile, io, struct

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
JOB = os.path.join(HERE, "job.json")
EXPECTED = os.path.join(HERE, "expected.json")
OUT = os.path.join(HERE, "out")
DONE = os.path.join(HERE, "done")
MEAN_TOL = 0.015
VRAM_NEED_MB = 12 * 1024
DISK_NEED_GB = 5

try:
    import bpy
except Exception:
    bpy = None


def log(*a):
    print("[r8]", *a, flush=True)


def die(msg, code=1):
    print("\n[r8] STOP: " + msg + "\n", flush=True)
    sys.exit(code)


def args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser(prog="r8/run.py")
    ap.add_argument("--stage", required=True, choices=["preflight", "proof", "final", "pack", "hashes"])
    ap.add_argument("--only", default=""); ap.add_argument("--skip", default="")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--work", default="")
    ap.add_argument("--cpu", action="store_true", help="cloud only: CPU, no GPU checks")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--samples", type=int, default=0, help="cloud smoke test of the final stage only")
    ap.add_argument("--record", action="store_true", help="cloud only: proof stage writes its numbers into expected.json")
    ap.add_argument("--remote", default="origin"); ap.add_argument("--branch", default="renders-r8")
    A = ap.parse_args(argv)
    A.work = os.path.abspath(A.work or os.path.join(os.path.dirname(REPO), "work"))
    A.threads = A.threads or (os.cpu_count() or 8)
    return A


# ------------------------------------------------------------------------------------------------ small helpers
def sha_file(p, text=False):
    h = hashlib.sha256()
    if text:   # scripts: line endings normalised, so a Windows checkout with autocrlf hashes the same
        h.update(open(p, "rb").read().replace(b"\r\n", b"\n"))
    else:
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def jload(p, default=None):
    if not os.path.exists(p): return default
    with open(p, "r", encoding="utf-8") as f: return json.load(f)


def jsave(p, d):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f: json.dump(d, f, indent=1, sort_keys=False)
    os.replace(tmp, p)


def human_s(s):
    s = int(round(s)); return f"{s // 3600} h {s % 3600 // 60:02d} min" if s >= 3600 else f"{s // 60} min {s % 60:02d} s"


def items(job, A):
    only = [x for x in A.only.split(",") if x]; skip = [x for x in A.skip.split(",") if x]
    known = {it["id"] for it in job["items"]}
    for x in only + skip:
        if x not in known: die(f"unknown item {x}; items are: {', '.join(it['id'] for it in job['items'])}")
    return [it for it in job["items"] if (not only or it["id"] in only) and it["id"] not in skip]


def script_list(job):
    """every script file the job runs or imports (hashed in expected.json)"""
    files = sorted(set(job["scripts"]))
    return [f for f in files]


# ------------------------------------------------------------------------------------------------ inputs
def ensure_inputs(job, name, A):
    """unpack r8/inputs/<name> (parts joined, archive and every file checked by SHA256) to work/inputs/<name>"""
    spec = job["inputs"][name]
    dst = os.path.join(A.work, "inputs", name)
    mark = os.path.join(dst, ".r8-unpacked.json")
    m = jload(mark)
    if m and m.get("archive_sha256") == spec["archive_sha256"]: return dst
    if os.path.isdir(dst): shutil.rmtree(dst)
    os.makedirs(dst, exist_ok=True)
    buf = io.BytesIO()
    for p in spec["parts"]:
        f = os.path.join(HERE, "inputs", p["file"])
        if not os.path.exists(f): die(f"input part missing: r8/inputs/{p['file']} (is the clone complete?)")
        b = open(f, "rb").read()
        if hashlib.sha256(b).hexdigest() != p["sha256"]: die(f"input part r8/inputs/{p['file']} does not match its SHA256 (damaged download or line ending conversion)")
        buf.write(b)
    if hashlib.sha256(buf.getvalue()).hexdigest() != spec["archive_sha256"]: die(f"input archive {name} does not match its SHA256")
    buf.seek(0)
    with tarfile.open(fileobj=buf, mode="r:xz") as t:
        for mem in t.getmembers():
            if mem.name.startswith("/") or ".." in mem.name.split("/"): die("bad path in input archive: " + mem.name)
        try: t.extractall(dst, filter="data")
        except TypeError: t.extractall(dst)
    bad = [f for f, h in spec["files"].items() if not os.path.exists(os.path.join(dst, f)) or sha_file(os.path.join(dst, f)) != h]
    if bad: die(f"{len(bad)} files of input {name} do not match the manifest, first: {bad[0]}")
    for f, src in spec.get("from_repo", {}).items():   # files the repo already holds (not packed twice)
        shutil.copyfile(os.path.join(REPO, src), os.path.join(dst, f))
    jsave(mark, {"archive_sha256": spec["archive_sha256"], "files": len(spec["files"])})
    log(f"inputs {name}: {len(spec['files'])} files unpacked and checked")
    return dst


# ------------------------------------------------------------------------------------------------ item command
def build_cmd(it, stage, A, job):
    out = os.path.join(A.work, stage, "out", it["id"]); proofs = os.path.join(A.work, stage, "proofs", it["id"])
    os.makedirs(out, exist_ok=True); os.makedirs(proofs, exist_ok=True)
    subs = {"{out}": out, "{proofs}": proofs, "{repo}": REPO}
    for name in it.get("inputs", []): subs["{inputs:%s}" % name] = ensure_inputs(job, name, A)
    a = list(it.get("args_" + stage, it.get("args", [])))
    a = [x for x in a]
    res = []
    for x in a:
        for k, v in subs.items(): x = x.replace(k, v)
        res.append(x)
    if it.get("common_args", True):
        res += ["--out", out, "--stage", stage, "--threads", str(A.threads)]
        if it.get("proofs_arg"): res += ["--proofs", proofs]
    if not A.cpu: res += ["--gpu"]
    if A.samples and stage == "final":
        if it.get("samples_flag", True): res += ["--samples", str(A.samples)]
    script = os.path.join(REPO, it["script"])
    exe = bpy.app.binary_path if bpy and bpy.app.binary_path and os.path.basename(bpy.app.binary_path).lower().startswith("blender") else ""
    if exe:
        cmd = [exe, "-b", "--factory-startup", "--python-exit-code", "1", "-P", script, "--"] + res
    else:   # the cloud: pip bpy, scripts run as plain Python
        cmd = [sys.executable, script, "--"] + res
    return cmd, out, proofs


class Watch:
    """peak GPU memory (nvidia-smi, whole card, every 2 s) and peak RAM of the item's process"""
    def __init__(s, proc, gpu):
        s.p = proc; s.gpu = gpu; s.gpu_peak = 0; s.base = gpu_used_mb() if gpu else 0; s.stop = False
        s.t = threading.Thread(target=s.run, daemon=True); s.t.start()
    def run(s):
        while not s.stop and s.p.poll() is None:
            if s.gpu:
                u = gpu_used_mb()
                if u: s.gpu_peak = max(s.gpu_peak, u)
            time.sleep(2)
    def done(s):
        s.stop = True; s.t.join(timeout=5)
        ram = peak_ram_mb(s.p)
        return {"gpu_mem_peak_mib": (s.gpu_peak or None), "gpu_mem_before_mib": (s.base or None), "ram_peak_mib": ram}


def peak_ram_mb(p):
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes
            class PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                            ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
            c = PMC(); c.cb = ctypes.sizeof(PMC)
            if ctypes.windll.psapi.GetProcessMemoryInfo(int(p._handle), ctypes.byref(c), c.cb): return round(c.PeakWorkingSetSize / 2 ** 20)
            return None
        import resource
        return round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024)   # Linux: KiB; the largest child so far
    except Exception:
        return None


def run_item(it, stage, A, job, logdir):
    cmd, out, proofs = build_cmd(it, stage, A, job)
    os.makedirs(logdir, exist_ok=True); lp = os.path.join(logdir, f"{it['id']}.log")
    log(f"{it['id']}: start ({stage}) log {lp}")
    t0 = time.time()
    env = dict(os.environ); env["PYTHONUNBUFFERED"] = "1"
    with open(lp, "w", encoding="utf-8", errors="replace") as lf:
        lf.write(" ".join(cmd) + "\n\n"); lf.flush()
        p = subprocess.Popen(cmd, cwd=REPO, stdout=lf, stderr=subprocess.STDOUT, env=env)
        w = Watch(p, gpu=not A.cpu)
        rc = p.wait()
        mem = w.done()
    secs = time.time() - t0
    log(f"{it['id']}: {'ok' if rc == 0 else 'FAILED (exit %d)' % rc} in {human_s(secs)}")
    if rc != 0:
        try:
            tail = open(lp, encoding="utf-8", errors="replace").read().splitlines()[-15:]
            print("\n".join("    " + x for x in tail), flush=True)
        except Exception: pass
    return rc, secs, mem, out, proofs, lp


# ------------------------------------------------------------------------------------------------ measures
def img_mean(p):
    """mean colour of an image file as display values 0..1 (EXR: clipped and sRGB encoded first), alpha ignored"""
    import numpy as np
    im = bpy.data.images.load(p, check_existing=False)
    try:
        im.colorspace_settings.name = "Non-Color"
        w, h = im.size; c = im.channels
        a = np.empty(w * h * 4, np.float32); im.pixels.foreach_get(a); a = a.reshape(-1, 4)[:, :3]
        if p.lower().endswith(".exr"):
            a = np.clip(a, 0, 1); a = np.where(a <= 0.0031308, 12.92 * a, 1.055 * np.power(a, 1 / 2.4) - 0.055)
        return [round(float(x), 5) for x in a.mean(0)]
    finally:
        bpy.data.images.remove(im)


def glb_fingerprint(p):
    """vertex and triangle counts, bounds and a hash of positions rounded to 1 mm, from the glb itself (float positions)"""
    import numpy as np
    b = open(p, "rb").read()
    n = struct.unpack("<I", b[12:16])[0]; J = json.loads(b[20:20 + n]); off = 20 + n
    binlen = struct.unpack("<I", b[off:off + 4])[0]; BIN = b[off + 8:off + 8 + binlen]
    V = T = 0; lo = np.full(3, 1e30); hi = np.full(3, -1e30); h = hashlib.sha256()
    names = []
    for nd in sorted(J.get("nodes", []), key=lambda x: x.get("name", "")):
        if "mesh" not in nd: continue
        names.append(nd.get("name", ""))
        for pr in J["meshes"][nd["mesh"]]["primitives"]:
            acc = J["accessors"][pr["attributes"]["POSITION"]]; bv = J["bufferViews"][acc["bufferView"]]
            o = bv.get("byteOffset", 0) + acc.get("byteOffset", 0); cnt = acc["count"]; st = bv.get("byteStride", 12)
            raw = np.frombuffer(BIN, np.uint8, count=st * (cnt - 1) + 12, offset=o)
            pos = np.lib.stride_tricks.as_strided(raw.view(np.float32), shape=(cnt, 3), strides=(st, 4)).copy() if st != 12 else raw.view(np.float32).reshape(cnt, 3)
            V += cnt
            if "indices" in pr: T += J["accessors"][pr["indices"]]["count"] // 3
            else: T += cnt // 3
            if cnt: lo = np.minimum(lo, pos.min(0)); hi = np.maximum(hi, pos.max(0)); h.update(np.round(pos.astype(np.float64), 3).tobytes())
    return {"nodes": len(names), "verts": int(V), "tris": int(T), "min": [round(float(x), 3) for x in lo], "max": [round(float(x), 3) for x in hi], "hash": h.hexdigest()[:16]}


def compare_files(it, out, proofs):
    """the item's proof files to compare, as {"out/<rel>" or "proofs/<rel>": path}"""
    res = {}
    for pat in it.get("compare", []):
        where, g = pat.split(":", 1); base = out if where == "out" else proofs
        for p in sorted(glob.glob(os.path.join(base, g))):
            res[where + "/" + os.path.relpath(p, base).replace("\\", "/")] = p
    return res


def measure(it, out, proofs):
    fp = {}
    for g in it.get("glb", []):
        for p in sorted(glob.glob(os.path.join(out, g))): fp[os.path.basename(p)] = glb_fingerprint(p)
    means = {k: img_mean(p) for k, p in compare_files(it, out, proofs).items()}
    return fp, means


def fp_equal(a, b):
    if a.keys() != b.keys(): return False, f"glb files {sorted(a)} against {sorted(b)}"
    for k in a:
        x, y = a[k], b[k]
        for f in ("nodes", "verts", "tris", "hash"):
            if x.get(f) != y.get(f): return False, f"{k}: {f} {x.get(f)} against expected {y.get(f)}"
        if max(abs(p - q) for p, q in zip(x["min"] + x["max"], y["min"] + y["max"])) > 0.002: return False, f"{k}: bounds differ"
    return True, ""


# ------------------------------------------------------------------------------------------------ GPU, disk, git
def nvsmi(q):
    try:
        r = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
        return [l.split(", ") for l in r.stdout.strip().splitlines()] if r.returncode == 0 else None
    except Exception:
        return None


def gpu_used_mb():
    r = nvsmi("name,memory.used")
    if not r: return 0
    for name, used in r:
        if "5090" in name: return int(float(used))
    return int(float(r[0][1]))


def setup_optix():
    pr = bpy.context.preferences.addons["cycles"].preferences
    pr.compute_device_type = "OPTIX"; pr.get_devices()
    found = []
    for d in pr.devices:
        d.use = d.type == "OPTIX" and "5090" in d.name
        if d.use: found.append(d.name)
    return found, [(d.name, d.type) for d in pr.devices]


def git(*a, check=True):
    r = subprocess.run(["git", "-C", REPO] + list(a), capture_output=True, text=True)
    if check and r.returncode != 0: raise RuntimeError(f"git {' '.join(a)}: {r.stderr.strip() or r.stdout.strip()}")
    return r


def git_ident():
    have = git("config", "user.email", check=False).stdout.strip()
    return [] if have else ["-c", "user.name=Part107 render job", "-c", "user.email=render-job@localhost"]


def push_group(A, label):
    """commit r8/out and r8/done and push to the renders branch; a failure is reported, the renders are kept"""
    try:
        git("add", "-A", "r8/out", "r8/done")
        if git("diff", "--cached", "--quiet", check=False).returncode == 0: log(f"push {label}: nothing new"); return True
        git(*git_ident(), "commit", "-m", f"r8 renders: {label}")
        r = subprocess.run(["git", "-C", REPO, "push", A.remote, f"HEAD:{A.branch}"], capture_output=True, text=True, timeout=3600)
        if r.returncode != 0: log(f"push {label} FAILED (renders kept, the next group pushes them too): {r.stderr.strip()[-400:]}"); return False
        log(f"push {label}: pushed to {A.branch}"); return True
    except Exception as e:
        log(f"push {label} FAILED: {e}"); return False


# ------------------------------------------------------------------------------------------------ stages
def check_hashes(job, exp):
    bad = []
    for f, h in exp.get("scripts", {}).items():
        p = os.path.join(REPO, f)
        if not os.path.exists(p): bad.append(f + " (missing)")
        elif sha_file(p, text=True) != h: bad.append(f)
    for f, h in exp.get("repo_inputs", {}).items():
        p = os.path.join(REPO, f)
        if not os.path.exists(p) or sha_file(p) != h: bad.append(f + " (repo input)")
    return bad


def preflight(job, exp, A):
    ok = True
    v = bpy.app.version_string if bpy else "none"
    log(f"Blender {v} on {platform.system()} {platform.release()}, {os.cpu_count()} CPU threads")
    if not v.startswith("5.2"): die(f"Blender {v}: this job needs Blender 5.2.x (the cloud proofs were made with 5.2.5 LTS)")
    if not A.cpu:
        found, devs = setup_optix()
        log("Cycles devices: " + "; ".join(f"{n} ({t})" for n, t in devs))
        if not found: die("no OptiX device named RTX 5090: is the NVIDIA driver current and the card in this PC?")
        log("OptiX on: " + ", ".join(found) + " (every other device off)")
    bad = check_hashes(job, exp)
    if bad: die("these files differ from the ones the cloud proofed (expected.json): " + ", ".join(bad) + ". Pull the renders-r8 branch again.")
    log(f"script hashes: {len(exp.get('scripts', {}))} files match expected.json")
    if not A.cpu:
        t0 = time.time()
        while True:
            r = nvsmi("name,memory.free,memory.total")
            if not r: die("nvidia-smi did not answer: install or repair the NVIDIA driver")
            card = next((x for x in r if "5090" in x[0]), None)
            if not card: die("nvidia-smi lists no RTX 5090: " + "; ".join(x[0] for x in r))
            free = int(float(card[1]))
            if free >= VRAM_NEED_MB: log(f"video memory: {free} MiB free of {card[2]} MiB"); break
            if time.time() - t0 > 30 * 60:
                die(f"only {free} MiB of video memory free after 30 minutes of waiting (needs {VRAM_NEED_MB}); another render holds the card. Run preflight again when it is done.")
            log(f"video memory: {free} MiB free, needs {VRAM_NEED_MB}; another program holds the card, checking again in 60 s")
            time.sleep(60)
    os.makedirs(A.work, exist_ok=True)
    free_gb = shutil.disk_usage(A.work).free / 2 ** 30
    if free_gb < DISK_NEED_GB: die(f"{free_gb:.1f} GB free on the drive of {A.work}; needs {DISK_NEED_GB} GB")
    log(f"disk: {free_gb:.0f} GB free at {A.work}")
    need = sorted({n for it in items(job, A) for n in it.get("inputs", [])})   # only the inputs of the items this run does
    for name in need: ensure_inputs(job, name, A)
    if A.push:
        try:
            br = git("rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
            git(*git_ident(), "commit", "--allow-empty", "-m", "r8 preflight: push test")
            r = subprocess.run(["git", "-C", REPO, "push", "--dry-run", A.remote, f"HEAD:{A.branch}"], capture_output=True, text=True, timeout=600)
            git("reset", "--soft", "HEAD~1")
            if r.returncode != 0: die("git push --dry-run failed, so finished renders could not go home: " + (r.stderr.strip()[-500:] or r.stdout.strip()[-500:]) + "\nRun final without --push and use the Chrome upload of r8\\out instead.")
            log(f"git push --dry-run to {A.remote} {A.branch} works (branch here: {br})")
        except RuntimeError as e:
            die(str(e))
    # calibration frame
    rate = calibrate(A)
    total = 0.0
    log("projected final times on this machine (calibration rate %.0f megapixel-samples a second):" % rate)
    for it in job["items"]:
        c = it.get("cost", {}); t = c.get("work_mps", 0) / rate * c.get("factor", 1.0) + c.get("overhead_s", 0); total += t
        log(f"   {it['id']:<10} {human_s(t):>12}   ({c.get('note', '')})")
    log(f"   {'total':<10} {human_s(total):>12}   (the plan's estimate was about 1 h 50 min; up to 4 h if another render shares the card)")
    jsave(os.path.join(A.work, "preflight.json"), {"when": time.strftime("%Y-%m-%d %H:%M:%S"), "blender": v, "rate_mps_per_s": rate, "projected_s": total})
    log("preflight passed")


def calibrate(A):
    """one 1920 x 1080 frame at 256 samples (sun, sky, a few spheres on a ground): megapixel-samples a second"""
    import numpy as np
    sc = bpy.context.scene
    for o in list(bpy.data.objects): bpy.data.objects.remove(o)
    sc.render.engine = "CYCLES"; sc.cycles.samples = A.samples or 256; sc.cycles.use_adaptive_sampling = False
    sc.cycles.use_denoising = False
    if A.cpu: sc.cycles.device = "CPU"; sc.render.threads_mode = "FIXED"; sc.render.threads = A.threads
    else: sc.cycles.device = "GPU"
    W, H = (1920, 1080) if not A.cpu else (480, 270)
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = W, H, 100
    w = sc.world or bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; nt = w.node_tree; nt.nodes.clear()
    sky = nt.nodes.new("ShaderNodeTexSky"); bg = nt.nodes.new("ShaderNodeBackground"); o = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(sky.outputs[0], bg.inputs[0]); nt.links.new(bg.outputs[0], o.inputs[0])
    bpy.ops.mesh.primitive_plane_add(size=200)
    for i in range(5): bpy.ops.mesh.primitive_uv_sphere_add(radius=1.0, location=(i * 2.5 - 5, 0, 1), segments=64, ring_count=32)
    cd = bpy.data.cameras.new("c"); cam = bpy.data.objects.new("c", cd); sc.collection.objects.link(cam); cam.location = (0, -14, 4); cam.rotation_euler = (1.32, 0, 0); sc.camera = cam
    ld = bpy.data.lights.new("s", "SUN"); ld.energy = 3; l = bpy.data.objects.new("s", ld); sc.collection.objects.link(l); l.rotation_euler = (0.8, 0.2, 0.5)
    sc.render.filepath = os.path.join(A.work, "calibration.png")
    t0 = time.time(); bpy.ops.render.render(write_still=True); t = time.time() - t0
    rate = W * H * sc.cycles.samples / 1e6 / t
    log(f"calibration: {W}x{H} at {sc.cycles.samples} samples in {t:.1f} s = {sc.cycles.samples / t:.1f} samples a second at full HD-equivalent, {rate:.0f} megapixel-samples a second")
    return rate


def stage_proof(job, exp, A):
    if not A.cpu:
        found, _ = setup_optix()
        if not found: die("no OptiX RTX 5090 (run preflight)")
    if not A.record:
        bad = check_hashes(job, exp)
        if bad: die("script hashes differ from expected.json: " + ", ".join(bad))
    todo = items(job, A); fails = []; result = {}
    logdir = os.path.join(A.work, "proof", "logs")
    for it in todo:
        if it.get("proof", True) is False: log(f"{it['id']}: no proof (job.json)"); continue
        rc, secs, mem, out, proofs, lp = run_item(it, "proof", A, job, logdir)
        if rc != 0: fails.append(f"{it['id']}: the proof run failed, see {lp}"); continue
        fp, means = measure(it, out, proofs)
        result[it["id"]] = {"seconds": round(secs, 1), "fingerprints": fp, "means": means, **mem}
        if A.record:
            e = exp.setdefault("items", {}).setdefault(it["id"], {})
            e.update({"fingerprints": fp, "means": means, "cloud_proof_seconds": round(secs, 1), "recorded": time.strftime("%Y-%m-%d %H:%M"), "cloud_threads": A.threads})
            jsave(EXPECTED, exp); log(f"{it['id']}: recorded {len(fp)} fingerprints and {len(means)} frame means")
            continue
        e = exp.get("items", {}).get(it["id"])
        if not e: fails.append(f"{it['id']}: no expected numbers in expected.json"); continue
        ok, why = fp_equal(fp, e.get("fingerprints", {}))
        if not ok: fails.append(f"{it['id']}: geometry differs from the cloud ({why})")
        miss = [k for k in e.get("means", {}) if k not in means]
        if miss: fails.append(f"{it['id']}: {len(miss)} proof frames missing, first {miss[0]}")
        worst = (0.0, "")
        for k, m in means.items():
            ref = e.get("means", {}).get(k)
            if ref is None: continue
            d = max(abs(a - b) for a, b in zip(m, ref))
            if d > worst[0]: worst = (d, k)
            if d > MEAN_TOL: fails.append(f"{it['id']}: {k} mean {m} against the cloud's {ref} (difference {d:.4f}, limit {MEAN_TOL})")
        result[it["id"]]["worst_mean_diff"] = [round(worst[0], 5), worst[1]]
        log(f"{it['id']}: fingerprints {'equal' if ok else 'DIFFER'}, {len(means)} frames, worst mean difference {worst[0]:.4f} ({worst[1]})")
    if A.record:
        exp["scripts"] = {f: sha_file(os.path.join(REPO, f), text=True) for f in script_list(job)}
        exp["repo_inputs"] = {f: sha_file(os.path.join(REPO, f)) for f in job.get("repo_inputs", [])}
        jsave(EXPECTED, exp)
    jsave(os.path.join(A.work, "proof", "proof_result.json"), {"when": time.strftime("%Y-%m-%d %H:%M:%S"), "items": result, "fails": fails})
    if fails:
        print("\n".join("[r8] PROOF FAIL  " + f for f in fails), flush=True)
        die("the proof does not match the cloud: do not start the final stage. Send work\\proof\\proof_result.json and the logs back.")
    log("proof passed: every fingerprint equal and every frame within %.3f of the cloud" % MEAN_TOL if not A.record else "proof numbers recorded")


def param_hash(it, exp, A):
    d = {"item": {k: v for k, v in it.items() if k not in ("cost", "note")}, "scripts": {f: exp.get("scripts", {}).get(f) for f in it["scripts"]},
         "samples_override": A.samples or None, "cpu": bool(A.cpu), "blender": bpy.app.version_string if bpy else ""}
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:20]


job_scripts_cache = []


def done_ok(it, ph):
    d = jload(os.path.join(DONE, it["id"] + ".json"))
    if not d or d.get("param_hash") != ph or d.get("status") != "done": return False
    for rel, h in d.get("outputs", {}).items():
        p = os.path.join(OUT, it["id"], rel)
        if not os.path.exists(p) or sha_file(p) != h["sha256"]: return False
    return True


def collect(it, out):
    """copy the files the cloud needs from work/final/out/ITEM into r8/out/ITEM (with the job's conversions)"""
    dst = os.path.join(OUT, it["id"])
    if os.path.isdir(dst): shutil.rmtree(dst)
    os.makedirs(dst, exist_ok=True)
    outputs = {}
    conv = it.get("convert", {})
    for g in it["return"]:
        opt = g.startswith("?"); g = g.lstrip("?")
        hits = sorted(glob.glob(os.path.join(out, g)))
        if not hits and not opt: raise RuntimeError(f"expected output {g} not found in {out}")
        for p in hits:
            rel = os.path.relpath(p, out).replace("\\", "/")
            mode = next((m for pat, m in conv.items() if fnmatch.fnmatch(rel, pat)), None)
            if mode:
                rel2 = os.path.splitext(rel)[0] + ".webp"; q = os.path.join(dst, rel2); os.makedirs(os.path.dirname(q), exist_ok=True)
                to_webp8(p, q, mode); rel = rel2
            else:
                q = os.path.join(dst, rel); os.makedirs(os.path.dirname(q), exist_ok=True); shutil.copyfile(p, q)
            sz = os.path.getsize(q)
            if sz > 95 * 2 ** 20: raise RuntimeError(f"{rel} is {sz / 2 ** 20:.0f} MiB, over GitHub's 100 MiB file limit")
            outputs[rel] = {"sha256": sha_file(q), "bytes": sz}
    return outputs


def to_webp8(src, dst, mode):
    """lossless 8 bit WebP (Blender quality 100) of a 16 bit PNG (mode png16) or of a study backdrop .npy (mode npy):
    values rounded as the cloud encoder rounds them (v * 255 + 0.5), so the cloud gets the same bytes back"""
    import numpy as np
    if mode == "npy":
        a = np.load(src).astype(np.float32)
    else:
        im = bpy.data.images.load(src, check_existing=False); im.colorspace_settings.name = "Non-Color"
        w, h = im.size; buf = np.empty(w * h * 4, np.float32); im.pixels.foreach_get(buf); a = np.flipud(buf.reshape(h, w, 4))[..., :im.channels if im.channels in (3, 4) else 3]
        bpy.data.images.remove(im)
    H, W = a.shape[:2]; c = a.shape[2] if a.ndim == 3 else 1
    q = (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)
    rgba = np.full((H, W, 4), 255, np.uint8)
    if c == 1: rgba[..., 0] = rgba[..., 1] = rgba[..., 2] = q
    else: rgba[..., :min(c, 4)] = q[..., :min(c, 4)]
    img = bpy.data.images.new("_w8", W, H, alpha=(c == 4), float_buffer=False); img.colorspace_settings.name = "Non-Color"
    img.pixels.foreach_set((np.flipud(rgba).astype(np.float32) / 255.0).ravel())
    img.filepath_raw = dst; img.file_format = "WEBP"
    sc = bpy.context.scene; s = sc.render.image_settings; old = (s.file_format, s.quality, s.color_mode)
    s.file_format = "WEBP"; s.quality = 100; s.color_mode = "RGBA" if c == 4 else "RGB"
    try:
        img.save(filepath=dst, quality=100)
    except TypeError:
        img.save()
    s.file_format, s.quality, s.color_mode = old
    bpy.data.images.remove(img)
    back = bpy.data.images.load(dst, check_existing=False); back.colorspace_settings.name = "Non-Color"
    bb = np.empty(W * H * 4, np.float32); back.pixels.foreach_get(bb); bpy.data.images.remove(back)
    bb = np.flipud((bb.reshape(H, W, 4) * 255 + 0.5).astype(np.int16))
    err = int(np.abs(bb[..., :3] - rgba[..., :3].astype(np.int16)).max())
    if err: raise RuntimeError(f"lossless WebP check failed for {dst}: max error {err}")


def stage_final(job, exp, A):
    global job_scripts_cache
    job_scripts_cache = script_list(job)
    if not A.cpu:
        found, _ = setup_optix()
        if not found: die("no OptiX RTX 5090 (run preflight)")
    bad = check_hashes(job, exp)
    if bad: die("script hashes differ from expected.json: " + ", ".join(bad) + " (pull the renders-r8 branch again)")
    if A.push:
        try: git("rev-parse", "HEAD")
        except RuntimeError as e: die(str(e))
    todo = items(job, A); logdir = os.path.join(A.work, "final", "logs"); os.makedirs(DONE, exist_ok=True)
    failed = []; skipped = []; t_start = time.time()
    groups = []
    for it in todo:
        if not groups or groups[-1][0] != it["group"]: groups.append((it["group"], []))
        groups[-1][1].append(it)

    def one(it):
        ph = param_hash(it, exp, A)
        if done_ok(it, ph): skipped.append(it["id"]); log(f"{it['id']}: finished before (done/{it['id']}.json matches), skipped"); return True
        for dep in it.get("deps", []):
            dj = jload(os.path.join(DONE, dep + ".json"))
            if not dj or dj.get("status") != "done": log(f"{it['id']}: waits on {dep}, which is not done; skipped this pass"); return False
        rc, secs, mem, out, proofs, lp = run_item(it, "final", A, job, logdir)
        rec = {"item": it["id"], "status": "failed", "param_hash": ph, "seconds": round(secs, 1), **mem, "log": os.path.relpath(lp, A.work),
               "blender": bpy.app.version_string if bpy else "", "samples_override": A.samples or None, "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
               "machine": platform.node(), "device": "CPU" if A.cpu else "OptiX RTX 5090"}
        if rc == 0:
            try:
                rec["outputs"] = collect(it, out); rec["status"] = "done"
                rec["masters_kept_at"] = out
            except Exception as e:
                rec["error"] = str(e); log(f"{it['id']}: outputs incomplete: {e}")
        jsave(os.path.join(DONE, it["id"] + ".json"), rec)
        if rec["status"] == "done":
            mb = sum(v["bytes"] for v in rec["outputs"].values()) / 2 ** 20
            log(f"{it['id']}: done, {len(rec['outputs'])} files ({mb:.1f} MiB) in r8/out/{it['id']}")
        return rec["status"] == "done"

    for g, its in groups:
        log(f"---- group {g}: {', '.join(i['id'] for i in its)}")
        for it in its:
            if not one(it): failed.append(it)
        if A.push: push_group(A, g)
    if failed:
        log("retrying once: " + ", ".join(i["id"] for i in failed))
        again = [it for it in failed if not one(it)]
        if A.push: push_group(A, "retry")
        failed = again
    total = time.time() - t_start
    summary = {"when": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": round(total, 1), "skipped": skipped, "failed": [i["id"] for i in failed],
               "items": {it["id"]: jload(os.path.join(DONE, it["id"] + ".json"), {}).get("status") for it in todo}}
    jsave(os.path.join(A.work, "final", "final_summary.json"), summary)
    if failed: die(f"final stage ended with {len(failed)} failed item(s): {', '.join(i['id'] for i in failed)}. Everything else is in r8/out; run the same command again to retry only these.")
    log(f"final stage complete in {human_s(total)} ({len(skipped)} skipped as finished before)")


def stage_hashes(job, exp, A):
    exp["scripts"] = {f: sha_file(os.path.join(REPO, f), text=True) for f in script_list(job)}
    exp["repo_inputs"] = {f: sha_file(os.path.join(REPO, f)) for f in job.get("repo_inputs", [])}
    jsave(EXPECTED, exp); log(f"expected.json: {len(exp['scripts'])} script hashes written")


def stage_pack(job, A):
    """cloud only: build r8/inputs/<name>.tar.xz.NN parts (3.5 MiB at most, under the ~4 MB browser upload limit) from
    the cloud folders named in job.json input_sources, and write the manifest into job.json"""
    import lzma
    PART = int(3.5 * 2 ** 20)
    os.makedirs(os.path.join(HERE, "inputs"), exist_ok=True)
    for name, src in job["input_sources"].items():
        files = {}
        for base, pats in src["from"]:
            for pat in pats:
                for p in sorted(glob.glob(os.path.join(base, pat), recursive=True)):
                    if os.path.isfile(p): files[src.get("prefix", {}).get(pat, "") + os.path.relpath(p, base).replace("\\", "/")] = p
        if src.get("referenced_store"):   # only the store files the scene files name
            import re
            keep = set()
            for rel, p in list(files.items()):
                if rel.endswith(".scene.json"):
                    t = open(p, encoding="utf-8").read()
                    for m in re.findall(r'"file"\s*:\s*"([^"]+)"', t): keep.add(m.replace("\\", "/"))
            store = src["referenced_store"]
            for k in sorted(keep):
                p = os.path.join(store["base"], k)
                if os.path.isfile(p): files[k] = p
                else: log(f"pack {name}: referenced file missing in the cloud: {k}")
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:xz", preset=6) as t:
            for rel in sorted(files):
                ti = t.gettarinfo(files[rel], arcname=rel); ti.mtime = 0; ti.uid = ti.gid = 0; ti.uname = ti.gname = ""
                with open(files[rel], "rb") as f: t.addfile(ti, f)
        data = buf.getvalue()
        for old in glob.glob(os.path.join(HERE, "inputs", name + ".tar.xz.*")): os.remove(old)
        parts = []
        for i in range(0, len(data), PART):
            fn = f"{name}.tar.xz.{i // PART:02d}"; open(os.path.join(HERE, "inputs", fn), "wb").write(data[i:i + PART])
            parts.append({"file": fn, "sha256": hashlib.sha256(data[i:i + PART]).hexdigest(), "bytes": len(data[i:i + PART])})
        job["inputs"][name] = {"note": src.get("note", ""), "archive_sha256": hashlib.sha256(data).hexdigest(), "archive_bytes": len(data),
                               "unpacked_bytes": sum(os.path.getsize(p) for p in files.values()), "parts": parts,
                               "files": {rel: sha_file(p) for rel, p in sorted(files.items())}, "from_repo": src.get("from_repo", {})}
        log(f"pack {name}: {len(files)} files, {sum(os.path.getsize(p) for p in files.values()) / 2 ** 20:.1f} MiB -> {len(data) / 2 ** 20:.1f} MiB in {len(parts)} parts")
    jsave(JOB, job)


def main():
    A = args()
    job = jload(JOB); exp = jload(EXPECTED, {})
    if job is None: die("r8/job.json missing")
    log(f"stage {A.stage}; repo {REPO}; work {A.work}" + ("; CPU (cloud test)" if A.cpu else ""))
    if A.stage in ("pack", "hashes") or A.record:
        if not A.cpu: die("pack, hashes and --record are cloud steps (add --cpu)")
    if A.stage == "pack": stage_pack(job, A)
    elif A.stage == "hashes": stage_hashes(job, exp, A)
    elif A.stage == "preflight": preflight(job, exp, A)
    elif A.stage == "proof": stage_proof(job, exp, A)
    elif A.stage == "final": stage_final(job, exp, A)


if __name__ == "__main__":
    try:
        main()
    except SystemExit as e:
        if bpy and bpy.app.background: os._exit(e.code if isinstance(e.code, int) else 1)
        raise
