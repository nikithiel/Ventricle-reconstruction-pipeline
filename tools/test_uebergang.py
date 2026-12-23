"""T5: headless reconstruction of the Übergang against the add-on before its smoothing by optimisation. Run by hand, not
in tools/check.py:

    blender -b --factory-startup --python tools/test_uebergang.py [-- --base REV]

Needs Blender 3.1 with the Python packages of the add-on. Every run starts its own Blender on a temp copy of
GVR-Pipeline.blend (the repo file is never saved) and does Remove basal, Create basal and Connect like 'Quick
reconstruction', once with the add-on of this working tree ('new') and once with the add-on of commit REV ('today',
default 8fd480d, the band with the smoothing about the long axis). Valve sizes, cut, reference and approach are always
set explicitly. Run S44 replaces the frames of the copy by the twelve frames of tools/synthetic_ventricle.py and places
the valves like in the first real case. Background mode has no window, so for both add-ons LoopTools' 'view' plane is
the top view normal (0, 0, 1), the switch of the view is skipped and the session log is off. The smoothing of the
Übergang is wrapped to record every frame right before it (the measure of the basal region needs that position); the
remesh after it is wrapped to carry that position over to the new nodes with the same mix.

Hard criteria (exit code 1 if one fails), approach 4:
  topology  all frames share vertex count and triangle list; every edge on exactly two triangles; no duplicate
            triangles; all triangles oriented alike (no directed edge twice); Euler characteristic 2
  valves    AV and MV nodes: per frame the same number and, sorted, bit-identical coordinates as today
  B1-B3     mesh quality of the worst frame near the Übergang (T cut, H Unterkante, V lowest valve node):
            B1 median edge in the Übergang / finer median apical or basal, B2 shortest edge / half of that median,
            B3 smallest triangle angle; B1 >= 0.95, B2 >= 1, B3 >= 20 deg, or not worse than today where today
            already misses the limit
  growth    per zone (valve rims; above the cut; 0 to -5, -5 to -10, -10 to -13 mm below it) the growth factor of
            every edge outside the valves, the larger over the smaller mean edge length of its two nodes: at most
            GROWTH_MAX in every frame; reported with its 95th percentile and the size jump between neighbouring triangles
  volume   per frame |V_new / V_input - 1| - |V_today / V_input - 1| <= 5 percentage points
  flattern  the basal region swings in and out over the cycle at most basal_measure's limit (0.5 mm)
  measure   tools/basal_measure.py in every frame: winkel, delle, knick, knie of AV and MV within the limits and
            measurable; hard in S44 and in every run whose AV lies inside the cut edge in the frame with the largest
            input volume (no AV node more than AV_OUTSIDE mm outside it in the top view); else reported only
The self-test of basal_measure runs once at the start. Approach 5: vertices and triangles of every frame bit-identical
to today. Node-connectivity check: a copy of a frame without one triangle fails it, returns an error text that names
the frame, and ends in Object mode. Reported only: the stroke volume error against the input, the time of Connect, the
smallest angle of the triangles the remesh added, over all frames, and the folded edges (two triangles facing apart).
"""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / "tools"))  # Blender's Python does not put the script's folder on the path
import basal_measure

BASE = "8fd480d"
VALVES = {"A": {"mitral_width": 13.57153, "mitral_depth": 10.43964, "aortic_diameter": 6.81116},
          "B": {"mitral_width": 11.16358, "mitral_depth": 8.58737, "aortic_diameter": 10.82364}}  # B: the repo's
REAL_CASE = {"translation_mitral": (0.0, 0.0, 56.7), "angle_mitral": (0.0, 0.0, 0.0),
             "translation_aortic": (0.0, 17.0, 56.0), "angle_aortic": (-30.0, 0.0, 0.0)}  # valve pose of the first real case
# name, valves, cut [mm], mean reference, approach
RUNS = ([(f"{v}{t}", v, t, False, 4) for v in "AB" for t in (40, 42, 44)]
        + [("B42 mean", "B", 42, True, 4), ("A5 B42", "B", 42, False, 5), ("S44", "A", 44, False, 4)])
NETCHECK_RUN = "B42"
SYNTHETIC_RUN = "S44"  # frames of tools/synthetic_ventricle.py, valves placed like in REAL_CASE
LIMITS = {"B1": 0.95, "B2": 1.0, "B3": 20.0}
GROWTH_MAX = 2.5  # even triangles aim at 1.2 per layer; today up to 4.9 at the valve rims
ZONES = (("valve rim", None, None), ("above cut", 0.0, np.inf), ("0 to -5", -5.0, 0.0), ("-5 to -10", -10.0, -5.0),
         ("-10 to -13", -13.0, -10.0))  # height z - T [mm]; the valve rim zone down to -13 too
VOLUME_POINTS = 5.0
AV_OUTSIDE = 1.0  # mm: up to this the AV counts as inside the cut edge, so the measure is hard (examples sit at 0 mm)


# ---------------------------------------------------------------------------- child: one run inside its own Blender
def load_addon(addons):
    """The registered main add-on from the folder addons, set up to run without a window."""
    sys.path.insert(0, addons)
    import addon_utils
    import mathutils
    addon_utils.enable("mesh_looptools", default_set=True)
    import mesh_looptools
    calculate_plane = mesh_looptools.calculate_plane

    def top_view_plane(bm_mod, loop, method="best_fit", object=False):
        if method != "view":
            return calculate_plane(bm_mod, loop, method, object)
        com = sum((bm_mod.verts[v].co for v in loop[0]), mathutils.Vector()) / len(loop[0])
        normal = mathutils.Vector((0.0, 0.0, 1.0))
        if object:
            normal = object.matrix_world.inverted().to_euler().to_matrix() @ normal
        return com, normal
    mesh_looptools.calculate_plane = top_view_plane

    import geometrical_heart_reconstruction as g
    g.session_log = None
    g.cons_print = lambda data: print("[GVR]", data, flush=True)
    g.change_to_viewpoint = lambda alignment_type: None
    g.register()
    return g


def run(spec, out):
    import bmesh
    g = load_addon(spec["addons"])
    scene = bpy.context.scene
    for key, value in spec["settings"].items():
        setattr(scene, key, value)

    names = [o.name for o in g.find_ventricle_objects(bpy.data.objects) if o.name.startswith("ventricle_")]  # A5_MV_<n> too
    if spec["synthetic"]:
        import synthetic_ventricle
        for name in names:
            bpy.data.objects.remove(bpy.data.objects[name], do_unlink=True)
        cos, tris = synthetic_ventricle.frames()
        names = []
        for k, co in enumerate(cos):
            me = bpy.data.meshes.new(f"ventricle_{k}")
            me.from_pydata(co.tolist(), [], tris.tolist())
            obj = bpy.data.objects.new(f"ventricle_{k}", me)
            scene.collection.objects.link(obj)
            names.append(obj.name)
    dump = {}

    smooth = getattr(g, "smooth_uebergang", None)
    if smooth:  # approaches 3 and 4: record every frame right before the smoothing of the Übergang
        def recorded(context, obj, n_apical):
            dump[obj.name + "/pre"] = world_triangles(obj)[0]
            dump[obj.name + "/n_apical"] = n_apical
            smooth(context, obj, n_apical)
        g.smooth_uebergang = recorded
    remesh = getattr(g, "apply_remesh", None)
    if remesh:  # the remesh after the smoothing: the recorded position gets the new structure by the same mix
        def remeshed(obj, keep, tri, w, faces):
            pre = dump[obj.name + "/pre"]
            dump[obj.name + "/pre"] = np.vstack([pre[keep], (w[:, :, None] * pre[tri]).sum(1)])
            dump[obj.name + "/n_keep"] = len(keep)  # the nodes from here on are new
            remesh(obj, keep, tri, w, faces)
        g.apply_remesh = remeshed

    def select_frames():
        for o in bpy.data.objects:
            o.select_set(o.name in names)
        bpy.context.view_layer.objects.active = bpy.data.objects[names[0]]

    inputs = {name: world_triangles(bpy.data.objects[name]) for name in names}
    for name, (co, tris) in inputs.items():
        dump[name + "/v_input"] = volume(co, tris)
    largest = max(names, key=lambda name: dump[name + "/v_input"])
    dump["input/co"], dump["input/tris"] = inputs[largest]  # for the cut edge in the top view
    try:
        select_frames()
        g.remove_multiple_basal_region(bpy.context)
        if not g.mesh_create_basal(bpy.context):
            raise RuntimeError("Create basal returned False")
        select_frames()
        t0 = time.time()
        if not g.mesh_connect_apical_and_basal(bpy.context):
            raise RuntimeError("Connect returned False")
        dump["meta/connect_s"] = time.time() - t0
    except Exception as err:  # the new add-on stops with a message instead of a broken mesh
        np.savez(out, error=f"{type(err).__name__}: {err}")
        return
    for name in names:
        obj = bpy.data.objects[name]
        co, tris = world_triangles(obj)
        dump[name + "/co"] = co
        dump[name + "/tris"] = tris
        dump[name + "/ngons"] = sum(len(p.vertices) != 3 for p in obj.data.polygons)
        for group in ("AV", "MV"):
            gi = obj.vertex_groups[group].index
            idx = np.array([v.index for v in obj.data.vertices if any(e.group == gi for e in v.groups)], dtype=np.int64)
            dump[name + "/" + group] = co[idx]
            dump[name + "/" + group + "_idx"] = idx
    dump["meta/T"], dump["meta/H"], dump["meta/V"] = scene.remove_basal_threshold, scene.height_plane, scene.min_valves
    dump["meta/ref"] = scene.reference_object_name
    dump["meta/largest"] = largest
    if spec["netcheck"]:
        copy = g.copy_object(names[0], "netcheck")
        bm = bmesh.new()
        bm.from_mesh(copy.data)
        bm.faces.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[bm.faces[0]], context='FACES_ONLY')
        bm.to_mesh(copy.data)
        bm.free()
        for o in bpy.data.objects:
            o.select_set(o == copy)
        bpy.context.view_layer.objects.active = copy
        dump["netcheck/error"] = str(g.check_node_connectivity(bpy.context)) # "None" when it passes, else the error text
        dump["netcheck/mode"] = copy.mode
    np.savez(out, **dump)


def world_triangles(obj):
    me = obj.data
    me.calc_loop_triangles()
    mw = np.array(obj.matrix_world)
    co = np.array([v.co[:] for v in me.vertices]) @ mw[:3, :3].T + mw[:3, 3]
    return co, np.array([t.vertices[:] for t in me.loop_triangles], dtype=np.int64)


def volume(co, tris):
    return abs(np.einsum("ij,ij->i", np.cross(co[tris[:, 0]], co[tris[:, 1]]), co[tris[:, 2]]).sum() / 6)


# ---------------------------------------------------------------------------- parent: runs and criteria
def extract_addons(rev, target):
    """The addons/ folder of commit rev, written to target."""
    git = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, check=True).stdout
    for path in git("ls-tree", "--name-only", rev, "addons/").decode().split():
        dest = target / Path(path).name
        dest.write_bytes(git("show", f"{rev}:{path}"))


def start(tmp, tag, addons, settings, netcheck, synthetic):
    blend, out, log = tmp / f"{tag}.blend", tmp / f"{tag}.npz", tmp / f"{tag}.log"
    spec_file = tmp / f"{tag}.json"
    spec_file.write_text(json.dumps({"addons": str(addons), "settings": settings, "netcheck": netcheck,
                                     "synthetic": synthetic}))
    shutil.copyfile(ROOT / "GVR-Pipeline.blend", blend)
    with open(log, "w") as fh:
        subprocess.run([bpy.app.binary_path, "-b", "--factory-startup", str(blend), "--python", str(Path(__file__).resolve()),
                        "--", "--run", str(spec_file), "--out", str(out)], stdout=fh, stderr=subprocess.STDOUT)
    blend.unlink()
    if not out.exists():
        tail = log.read_text(errors="replace").splitlines()[-20:]
        return {"error": "no result, Blender log ends with:\n    " + "\n    ".join(tail)}
    with np.load(out, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def frames(r):
    return sorted({k.split("/")[0] for k in r if k.startswith("ventricle_")}, key=lambda s: int(s.split("_")[1]))


def edges(tris):
    e = np.sort(np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), 1)
    return np.unique(e, axis=0, return_counts=True)


def topology(r):
    fr = frames(r)
    t0, n0 = r[fr[0] + "/tris"], len(r[fr[0] + "/co"])
    same = all(len(r[f + "/co"]) == n0 and np.array_equal(r[f + "/tris"], t0) for f in fr)
    e, count = edges(t0)
    dup = len(t0) - len(np.unique(np.sort(t0, 1), axis=0))
    ngons = sum(int(r[f + "/ngons"]) for f in fr)
    _, directed = np.unique(np.vstack([t0[:, [0, 1]], t0[:, [1, 2]], t0[:, [2, 0]]]), axis=0, return_counts=True)
    ok = same and ngons == 0 and (count == 2).all() and dup == 0 and (directed == 1).all() and n0 - len(e) + len(t0) == 2
    return ok, (f"V {n0} same {same} open/multi edges {int((count != 2).sum())} dup {dup} ngons {ngons} "
                f"Euler {n0 - len(e) + len(t0)} flipped edges {int((directed > 1).sum())}")


def sort_rows(a):
    return a[np.lexsort(a.T[::-1])]


def valves_same(new, today):
    return all(new[f + "/" + g].shape == today[f + "/" + g].shape
               and np.array_equal(sort_rows(new[f + "/" + g]), sort_rows(today[f + "/" + g]))
               for f in frames(new) for g in ("AV", "MV"))


def quality(r):
    """B1, B2, B3 of the worst frame; windows as in the acceptance criteria of the band (edges by their middle, triangles by centroid)."""
    T, H, V = (float(r["meta/" + k]) for k in "THV")
    worst = [np.inf, np.inf, np.inf]
    for f in frames(r):
        co, tris = r[f + "/co"], r[f + "/tris"]
        e, _ = edges(tris)
        length = np.linalg.norm(co[e[:, 0]] - co[e[:, 1]], axis=1)
        ze = co[e].mean(1)[:, 2]
        med = lambda lo, hi: np.median(length[(ze >= lo) & (ze < hi)])
        fine = min(med(T - 4.5, T - 0.5), med(H + 0.73, min(H + 4.23, V + 0.5)))
        zone = (ze >= T - 0.5) & (ze < H + 1.23)
        tz = co[tris].mean(1)[:, 2]
        angle = float(smallest_angle(co[tris[(tz >= T - 0.5) & (tz < H + 1.23)]]).min())
        values = (med(T + 0.2, H - 0.07) / fine, length[zone].min() / (fine / 2), angle)
        worst = [min(w, x) for w, x in zip(worst, values)]
    return worst


def smallest_angle(P):
    """Smallest corner angle in degrees of each triangle P (m, 3, 3)"""
    a, b = np.roll(P, -1, 1) - P, np.roll(P, -2, 1) - P
    cos = (a * b).sum(2) / np.linalg.norm(a, axis=2) / np.linalg.norm(b, axis=2)
    return np.degrees(np.arccos(np.clip(cos, -1, 1))).min(1)


def growth(co, tris, valves, T):
    """Per zone of ZONES: largest growth factor g, its 95th percentile and the 95th percentile of the size jump d.

    A node's size is the mean length of its edges; g of an edge is the larger size of its two nodes over the smaller,
    d of an edge the larger mean edge length of its two triangles over the smaller. Edges with a valve node count only
    in the valve rim zone, edges inside a valve nowhere.
    """
    half = np.sort(np.stack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]], 1), 2).reshape(-1, 2)
    e, inv, count = np.unique(half, axis=0, return_inverse=True, return_counts=True)
    L = np.linalg.norm(co[e[:, 0]] - co[e[:, 1]], axis=1)
    s = np.bincount(e.ravel(), np.repeat(L, 2), len(co)) / np.maximum(np.bincount(e.ravel(), minlength=len(co)), 1)
    g = s[e].max(1) / s[e].min(1)
    size = L[inv].reshape(-1, 3).mean(1)
    two = count == 2  # d only where two triangles meet (all edges of a closed mesh)
    first = (np.cumsum(count) - count)[two]
    order = np.argsort(inv, kind="stable")
    d = np.full(len(e), np.nan)
    d[two] = np.maximum(size[order[first] // 3], size[order[first + 1] // 3]) / np.minimum(size[order[first] // 3],
                                                                                         size[order[first + 1] // 3])
    z = co[e].mean(1)[:, 2] - T
    v = valves[e]
    out = {}
    for zone, lo, hi in ZONES:
        m = v.any(1) & ~v.all(1) & (z >= ZONES[-1][1]) if lo is None else ~v.any(1) & (z >= lo) & (z < hi)
        if m.any():
            out[zone] = (float(g[m].max()), float(np.percentile(g[m], 95)), float(np.nanpercentile(d[m & two], 95)))
    return out


def check_growth():
    """Self-check of growth on a tube with 24 nodes per ring: even rings give g = d = 1, rings 1.2 times taller each about 1.2"""
    for factor, lo, hi in ((1.0, 1.0, 1.0), (1.2, 1.1, 1.25)):
        z = np.concatenate([[0.0], np.cumsum(factor ** np.arange(12))]) - 10
        a = 2 * np.pi * np.arange(24) / 24
        co = np.array([(10 * np.cos(x), 10 * np.sin(x), h) for h in z for x in a])
        k, r = np.arange(24), 24 * np.arange(len(z) - 1)[:, None]
        tris = np.vstack([np.stack([r + k, r + (k + 1) % 24, r + 24 + (k + 1) % 24], 2).reshape(-1, 3),
                          np.stack([r + k, r + 24 + (k + 1) % 24, r + 24 + k], 2).reshape(-1, 3)])
        valves = np.zeros(len(co), bool)
        valves[:24] = valves[-24:] = True  # the open rims, so their short node sizes do not count
        free = np.array([x for zone, x in growth(co, tris, valves, 0.0).items() if zone != "valve rim"])
        assert len(free) and all(lo - 1e-9 <= free[:, i].max() <= hi + 1e-9 for i in (0, 2)), (factor, free)


def worst_growth(r):
    """growth of the frame with the largest g per zone"""
    worst = {}
    for f in frames(r):
        for zone, x in growth(r[f + "/co"], r[f + "/tris"], mask(r, f, "AV") | mask(r, f, "MV"), float(r["meta/T"])).items():
            if zone not in worst or x[0] > worst[zone][0]:
                worst[zone] = x
    return worst


def new_triangles(r):
    """Smallest angle over all frames of the triangles with a node the remesh added, and their number; None without remesh"""
    fr = frames(r)
    if fr[0] + "/n_keep" not in r:
        return None
    tris = r[fr[0] + "/tris"]
    tris = tris[(tris >= int(r[fr[0] + "/n_keep"])).any(1)]
    return min(float(smallest_angle(r[f + "/co"][tris]).min()) for f in fr), len(tris)


def folds(r):
    """Edges not next to a triangle of the valve discs whose two triangles face apart (a fold of 90 degrees or more), summed over the
    frames, and the number of frames with one; None if not every edge has exactly two triangles"""
    fr = frames(r)
    tris = r[fr[0] + "/tris"]
    e = np.sort(np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), 1)
    o = np.lexsort(e.T[::-1])
    if len(o) % 2 or not (e[o[0::2]] == e[o[1::2]]).all():
        return None
    face = np.tile(np.arange(len(tris)), 3)
    f1, f2 = face[o[0::2]], face[o[1::2]]
    disc = (mask(r, fr[0], "AV") | mask(r, fr[0], "MV"))[tris].all(1) # At a disc the wall angle counts, not a fold.
    outside = ~(disc[f1] | disc[f2])
    per = []
    for f in fr:
        P = r[f + "/co"][tris]
        n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        per.append(int((((n[f1] * n[f2]).sum(1) <= 0) & outside).sum()))
    return sum(per), sum(k > 0 for k in per)


def volumes(r):
    fr = frames(r)
    v_in = np.array([float(r[f + "/v_input"]) for f in fr])
    v = np.array([volume(r[f + "/co"], r[f + "/tris"]) for f in fr])
    edv, esv = v_in.argmax(), v_in.argmin()
    return v_in, v, 100 * ((v[edv] - v[esv]) / (v_in[edv] - v_in[esv]) - 1)


def cut_segments(co, tris, T):
    """The cut of the mesh with the plane z = T: one 2D segment per crossed triangle"""
    P = co[tris]
    z = P[..., 2] - T
    pts, cross = [], []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        c = (z[:, i] > 0) != (z[:, j] > 0)
        w = z[:, i] / np.where(c, z[:, i] - z[:, j], 1.0)
        pts.append(P[:, i, :2] + w[:, None] * (P[:, j, :2] - P[:, i, :2]))
        cross.append(c)
    pts, cross = np.stack(pts, 1), np.stack(cross, 1)
    sel = cross.sum(1) == 2
    return pts[sel][cross[sel]].reshape(-1, 2, 2)


def outside(points, seg):
    """Largest distance of the 2D points outside the closed contour seg (0 inside; inside by the parity of a ray in +x)"""
    a, ab = seg[:, 0], seg[:, 1] - seg[:, 0]
    worst = 0.0
    for p in points:
        u = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12), 0, 1)
        straddle = (a[:, 1] > p[1]) != (seg[:, 1, 1] > p[1])
        x = a[:, 0] + (p[1] - a[:, 1]) / np.where(straddle, ab[:, 1], 1.0) * ab[:, 0]
        if (straddle & (x > p[0])).sum() % 2 == 0:
            worst = max(worst, float(np.linalg.norm(a + u[:, None] * ab - p, axis=1).min()))
    return worst


def check_cut():
    """Self-check of cut_segments and outside on an octahedron: its cut at z = 0.5 is the square |x| + |y| = 0.5"""
    co = np.array([(1, 0, 0), (0, 1, 0), (-1, 0, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)], float)
    seg = cut_segments(co, np.array([(i, (i + 1) % 4, k) for i in range(4) for k in (4, 5)]), 0.5)
    assert len(seg) == 4 and outside(np.zeros((1, 2)), seg) == 0 and np.isclose(outside(np.array([(1.0, 0)]), seg), 0.5)


def mask(r, f, group):
    m = np.zeros(len(r[f + "/co"]), bool)
    m[r[f + "/" + group + "_idx"]] = True
    return m


def av_outside(r):
    """How far the AV lies outside the cut edge in the top view, in the frame with the largest input volume [mm]"""
    return outside(r[str(r["meta/largest"]) + "/AV"][:, :2], cut_segments(r["input/co"], r["input/tris"], float(r["meta/T"])))


def measure(r):
    """Per frame: name, values of basal_measure and their violations"""
    T = float(r["meta/T"])
    out = []
    for f in frames(r):
        values = basal_measure.measure_frame(r[f + "/co"], r[f + "/tris"], mask(r, f, "AV"), mask(r, f, "MV"),
                                             int(r[f + "/n_apical"]), T)
        out.append((f, values, basal_measure.violations(values)))
    return out


def flattern(r):
    fr = frames(r)
    valves = mask(r, fr[0], "AV") | mask(r, fr[0], "MV")
    return basal_measure.flattern(np.stack([r[f + "/co"] for f in fr]), np.stack([r[f + "/pre"] for f in fr]),
                                  r[fr[0] + "/tris"], valves, int(r[fr[0] + "/n_apical"]), float(r["meta/T"]),
                                  fr.index(str(r["meta/ref"])))


def judge(name, approach, new, today):
    """(criterion, passed, text) for one run; passed None: reported only."""
    for side, r in (("new", new), ("today", today)):
        if "error" in r:
            return [(f"run {side}", False, str(r["error"]))]
    if approach == 5:
        same = all(np.array_equal(new[f + k], today[f + k]) for f in frames(new) for k in ("/co", "/tris"))
        return [("approach 5 bit-identical", same and frames(new) == frames(today), f"{len(frames(new))} frames")]
    ok, text = topology(new)
    result = [("topology", ok, text + f" (today: {topology(today)[1]})"),
              ("valves", valves_same(new, today), "AV and MV nodes sorted against today")]
    qn, qt = quality(new), quality(today)
    for i, key in enumerate(("B1", "B2", "B3")):
        limit = min(LIMITS[key], qt[i])  # where today already misses the limit: not worse than today
        result.append((key, qn[i] >= limit, f"{qn[i]:.2f} (today {qt[i]:.2f}, limit {limit:.2f})"))
    grown = {side: worst_growth(r) for side, r in (("new", new), ("today", today))}
    result.append(("growth", max(x[0] for x in grown["new"].values()) <= GROWTH_MAX,
                   f"g max (today) / g p95 / d p95 per zone, worst frame, limit g max {GROWTH_MAX:g}:\n" + " " * 34
                   + " | ".join(f"{zone} {x[0]:.2f} ({grown['today'][zone][0]:.2f}) / {x[1]:.2f} / {x[2]:.2f}"
                                for zone, x in grown["new"].items())))
    added = new_triangles(new)
    result.append(("new triangles", None, "no remesh" if added is None else
                   f"smallest angle {added[0]:.1f} deg over all frames, {added[1]} triangles"))
    fold = {side: folds(r) for side, r in (("new", new), ("today", today))}
    text = lambda x: "not closed" if x is None else f"{x[0]} in {x[1]} frames"
    result.append(("folded edges", None, f"{text(fold['new'])} (today {text(fold['today'])}); the add-on warns about them"))
    v_in, vn, sv_new = volumes(new)
    _, vt, sv_today = volumes(today)
    points = 100 * (np.abs(vn / v_in - 1) - np.abs(vt / v_in - 1))
    result.append(("volume", points.max() <= VOLUME_POINTS,
                   f"worst frame {points.max():+.2f} points (limit {VOLUME_POINTS:+.2f}); "
                   f"stroke volume error {sv_new:+.2f} % (today {sv_today:+.2f} %, reported only)"))
    limits = basal_measure.LIMITS
    try:
        fl = flattern(new)
        result.append(("flattern", fl <= limits["flattern"], f"{fl:.2f} mm (limit {limits['flattern']:.2f})"))
        frames_measured = measure(new)
    except ValueError as err:  # basal_measure refuses an input that cannot be a frame in mm
        return result + [("measure", False, str(err))]
    out = av_outside(new)
    hard = name == SYNTHETIC_RUN or out <= AV_OUTSIDE
    bad = [f"{f}: {', '.join(v)}" for f, _, v in frames_measured if v]
    worst = lambda c, pick: pick([values[k][c] for _, values, _ in frames_measured for k in ("AV", "MV")])
    result.append(("measure", not bad if hard else None,
                   f"{len(frames_measured) - len(bad)}/{len(frames_measured)} frames good; AV {out:.1f} mm outside the "
                   f"cut edge ({'hard' if hard else f'over {AV_OUTSIDE:g} mm: reported only'}); worst winkel "
                   f"{worst('winkel', np.nanmin):.1f}, delle {worst('delle', np.nanmax):.2f}, knick {worst('knick', np.nanmax):.1f}, "
                   f"knie {worst('knie', np.nanmax):.1f}" + "".join("\n" + " " * 34 + b for b in bad)))
    result.append(("time of Connect", None, f"{float(new['meta/connect_s']):.1f} s (today {float(today['meta/connect_s']):.1f} s)"))
    if "netcheck/error" in new:
        error, mode = str(new["netcheck/error"]), str(new["netcheck/mode"])
        named = "'netcheck'" in error and "not closed" in error # The text names the frame and the fault.
        result.append(("node-connectivity check", named and mode == "OBJECT",
                       f"one triangle deleted: {error!r}, ends in {mode} mode"))
    return result


def main(argv):
    ap = argparse.ArgumentParser(description="T5: headless reconstruction of the Übergang against the add-on before its smoothing by optimisation")
    ap.add_argument("--base", default=BASE, help=f"commit of the add-on to compare with (default {BASE})")
    args = ap.parse_args(argv)
    failed = 0
    for criterion, check in (("self-test of basal_measure", basal_measure.self_test), ("self-test of the cut edge", check_cut),
                             ("self-test of growth", check_growth)):
        try:
            check()
            print(f"  PASS  {criterion}", flush=True)
        except AssertionError as err:
            failed += 1
            print(f"  FAIL  {criterion}: {err}", flush=True)
    with tempfile.TemporaryDirectory(prefix="gvr_t5_") as tmp:
        tmp = Path(tmp)
        base_addons = tmp / "base_addons"
        base_addons.mkdir()
        extract_addons(args.base, base_addons)
        for i, (name, valves, cut, mean, approach) in enumerate(RUNS):
            settings = dict(VALVES[valves], remove_basal_threshold=float(cut), mean_reference=mean, approach=approach)
            synthetic = name == SYNTHETIC_RUN
            if synthetic:
                settings.update(REAL_CASE)
            t0 = time.time()
            new = start(tmp, f"run{i}_new", ROOT / "addons", settings, name == NETCHECK_RUN, synthetic)
            today = start(tmp, f"run{i}_today", base_addons, settings, False, synthetic)
            print(f"\n{name}  ({time.time() - t0:.0f} s, approach {approach}, cut {cut}, "
                  f"{'mean' if mean else 'max'} reference)", flush=True)
            for criterion, ok, text in judge(name, approach, new, today):
                failed += ok is not None and not ok  # ok may be a numpy bool
                print(f"  {'info' if ok is None else 'PASS' if ok else 'FAIL'}  {criterion:24s} {text}", flush=True)
    print(f"\nT5: {'all criteria passed' if not failed else f'{failed} criteria failed'} ({2 * len(RUNS)} Blender runs, base {args.base})")
    return 1 if failed else 0


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if "--run" in argv:
        run(json.loads(Path(argv[argv.index("--run") + 1]).read_text()), argv[argv.index("--out") + 1])
    else:
        sys.exit(main(argv))
