"""T5: headless reconstruction of the Übergang against the add-on before the band was built. Run by hand, not in tools/check.py:

    blender -b --factory-startup --python tools/test_uebergang.py [-- --base REV]

Needs Blender 3.1 with the Python packages of the add-on. Every run starts its own Blender on a temp copy of
GVR-Pipeline.blend (the repo file is never saved) and does Remove basal, Create basal and Connect like 'Quick
reconstruction', once with the add-on of this working tree ('new') and once with the add-on of commit REV ('today',
default 8e1dee4, the last commit before the band). Valve sizes, cut, reference and approach are always set explicitly.
Background mode has no window, so for both add-ons LoopTools' 'view' plane is the top view normal (0, 0, 1), the switch
of the view is skipped and the session log is off.

Hard criteria (exit code 1 if one fails), approach 4:
  topology  all frames share vertex count and triangle list; every edge on exactly two triangles; no duplicate
            triangles; all triangles oriented alike (no directed edge twice); Euler characteristic 2
  valves    AV and MV nodes: per frame the same number and, sorted, bit-identical coordinates as today
  B1-B3     mesh quality of the worst frame near the Übergang (T cut, H Unterkante, V lowest valve node):
            B1 median edge in the Übergang / finer median apical or basal, B2 shortest edge / half of that median,
            B3 smallest triangle angle; cut 42: B1 >= 0.95, B2 >= 1, B3 >= 20 deg; cut 40 and 44 and the mean
            reference: not worse than today
  volume    per frame |V_new / V_input - 1| - |V_today / V_input - 1| <= 3 percentage points; reported only for the
            mean reference
Approach 5: vertices and triangles of every frame bit-identical to today. Node-connectivity check: a copy of a frame
without one triangle fails it, returns an error text that names the frame, and ends in Object mode. Reported only:
the stroke volume error against the input.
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
BASE = "8e1dee4"
VALVES = {"A": {"mitral_width": 13.57153, "mitral_depth": 10.43964, "aortic_diameter": 6.81116},
          "B": {"mitral_width": 11.16358, "mitral_depth": 8.58737, "aortic_diameter": 10.82364}}  # B: the repo's
# name, valves, cut [mm], mean reference, approach
RUNS = ([(f"{v}{t}", v, t, False, 4) for v in "AB" for t in (40, 42, 44)]
        + [("B42 mean", "B", 42, True, 4), ("A5 B42", "B", 42, False, 5)])
NETCHECK_RUN = "B42"
LIMITS = {"B1": 0.95, "B2": 1.0, "B3": 20.0}  # at cut 42 with the max reference
VOLUME_POINTS = 3.0


# ---------------------------------------------------------------------------- child: one run inside its own Blender
def run(spec, out):
    sys.path.insert(0, spec["addons"])
    import addon_utils
    import bmesh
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
    scene = bpy.context.scene
    for key, value in spec["settings"].items():
        setattr(scene, key, value)

    names = [o.name for o in g.find_ventricle_objects(bpy.data.objects) if o.name.startswith("ventricle_")]  # A5_MV_<n> too
    dump = {}

    def select_frames():
        for o in bpy.data.objects:
            o.select_set(o.name in names)
        bpy.context.view_layer.objects.active = bpy.data.objects[names[0]]

    for name in names:
        co, tris = world_triangles(bpy.data.objects[name])
        dump[name + "/v_input"] = volume(co, tris)
    try:
        select_frames()
        g.remove_multiple_basal_region(bpy.context)
        if not g.mesh_create_basal(bpy.context):
            raise RuntimeError("Create basal returned False")
        select_frames()
        if not g.mesh_connect_apical_and_basal(bpy.context):
            raise RuntimeError("Connect returned False")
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
            dump[name + "/" + group] = co[[v.index for v in obj.data.vertices if any(e.group == gi for e in v.groups)]]
    dump["meta/T"], dump["meta/H"], dump["meta/V"] = scene.remove_basal_threshold, scene.height_plane, scene.min_valves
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


def start(tmp, tag, addons, settings, netcheck):
    blend, out, log = tmp / f"{tag}.blend", tmp / f"{tag}.npz", tmp / f"{tag}.log"
    spec_file = tmp / f"{tag}.json"
    spec_file.write_text(json.dumps({"addons": str(addons), "settings": settings, "netcheck": netcheck}))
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
        P = co[tris[(tz >= T - 0.5) & (tz < H + 1.23)]]
        angle = 180.0
        for k in range(3):
            a, b = P[:, (k + 1) % 3] - P[:, k], P[:, (k + 2) % 3] - P[:, k]
            cos = (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
            angle = min(angle, float(np.degrees(np.arccos(np.clip(cos, -1, 1))).min()))
        values = (med(T + 0.2, H - 0.07) / fine, length[zone].min() / (fine / 2), angle)
        worst = [min(w, x) for w, x in zip(worst, values)]
    return worst


def volumes(r):
    fr = frames(r)
    v_in = np.array([float(r[f + "/v_input"]) for f in fr])
    v = np.array([volume(r[f + "/co"], r[f + "/tris"]) for f in fr])
    edv, esv = v_in.argmax(), v_in.argmin()
    return v_in, v, 100 * ((v[edv] - v[esv]) / (v_in[edv] - v_in[esv]) - 1)


def judge(name, cut, mean, approach, new, today):
    """(criterion, passed, text) for one run."""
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
        # Mean reference: raw apical nodes at the cut keep B2 below 1 and the reference-sized basal region adds
        # volume to the smallest frames, so not worse than today and volume reported only; the user checks the shape.
        limit = LIMITS[key] if cut == 42 and not mean else qt[i]
        result.append((key, qn[i] >= limit, f"{qn[i]:.2f} (today {qt[i]:.2f}, limit {limit:.2f})"))
    v_in, vn, sv_new = volumes(new)
    _, vt, sv_today = volumes(today)
    points = 100 * (np.abs(vn / v_in - 1) - np.abs(vt / v_in - 1))
    result.append(("volume", mean or points.max() <= VOLUME_POINTS,
                   f"worst frame {points.max():+.2f} points ({'reported only' if mean else f'limit {VOLUME_POINTS:+.2f}'}); "
                   f"stroke volume error {sv_new:+.2f} % (today {sv_today:+.2f} %, reported only)"))
    if "netcheck/error" in new:
        error, mode = str(new["netcheck/error"]), str(new["netcheck/mode"])
        named = "'netcheck'" in error and "not closed" in error # The text names the frame and the fault.
        result.append(("node-connectivity check", named and mode == "OBJECT",
                       f"one triangle deleted: {error!r}, ends in {mode} mode"))
    return result


def main(argv):
    ap = argparse.ArgumentParser(description="T5: headless reconstruction of the Übergang against the add-on before the band was built")
    ap.add_argument("--base", default=BASE, help=f"commit of the add-on before the band (default {BASE})")
    args = ap.parse_args(argv)
    failed = 0
    with tempfile.TemporaryDirectory(prefix="gvr_t5_") as tmp:
        tmp = Path(tmp)
        base_addons = tmp / "base_addons"
        base_addons.mkdir()
        extract_addons(args.base, base_addons)
        for i, (name, valves, cut, mean, approach) in enumerate(RUNS):
            settings = dict(VALVES[valves], remove_basal_threshold=float(cut), mean_reference=mean, approach=approach)
            t0 = time.time()
            new = start(tmp, f"run{i}_new", ROOT / "addons", settings, name == NETCHECK_RUN)
            today = start(tmp, f"run{i}_today", base_addons, settings, False)
            print(f"\n{name}  ({time.time() - t0:.0f} s, approach {approach}, cut {cut}, "
                  f"{'mean' if mean else 'max'} reference)", flush=True)
            for criterion, ok, text in judge(name, cut, mean, approach, new, today):
                failed += not ok
                print(f"  {'PASS' if ok else 'FAIL'}  {criterion:24s} {text}", flush=True)
    print(f"\nT5: {'all criteria passed' if not failed else f'{failed} criteria failed'} ({2 * len(RUNS)} Blender runs, base {args.base})")
    return 1 if failed else 0


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if "--run" in argv:
        run(json.loads(Path(argv[argv.index("--run") + 1]).read_text()), argv[argv.index("--out") + 1])
    else:
        sys.exit(main(argv))
