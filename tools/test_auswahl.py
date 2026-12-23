"""T6: headless check of what the buttons leave selected, and in which order the frames come in. Run by hand, not in
tools/check.py (about half a minute):

    blender -b --factory-startup --python-exit-code 1 --python tools/test_auswahl.py

Needs Blender 3.1 with the Python packages of the add-on. It opens GVR-Pipeline.blend for the templates and never saves
it; the frames are those of tools/synthetic_ventricle.py in a temp folder. Background mode has no window, so a stand-in
answers whether 'Export ventricle' asks before it writes raw data; the look of that window is not covered.
"""
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import bpy

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / "tools"))  # Blender's Python does not put the script's folder on the path
import synthetic_ventricle
from test_uebergang import REAL_CASE, VALVES, load_addon

ZONES = {"aorta", "atrium", "av_perm", "av_res", "mv_perm", "mv_res"}  # what approach 4 builds next to the frames


def write_case(case, count):
    """Case folder with the first count synthetic frames, raw and as saved by 'Translate and rotate'."""
    cos, tris = synthetic_ventricle.frames()
    rotated = case / "STL" / "rotated"
    rotated.mkdir(parents=True)
    for k, co in enumerate(cos[:count]):
        for folder in (rotated.parent, rotated):
            synthetic_ventricle.write_stl(folder / f"ventricle_{k}.stl", co, tris)
    synthetic_ventricle.write_stl(rotated / "other_mesh.stl", cos[0], tris)  # was selected during 'Translate and rotate'


def main():
    bpy.ops.wm.open_mainfile(filepath=str(ROOT / "GVR-Pipeline.blend"))
    g = load_addon(str(ROOT / "addons"))
    scene, ops = bpy.context.scene, bpy.ops.heart
    failed = []

    def check(name, got, expected):
        print(f"  {'PASS' if got == expected else 'FAIL'}  {name}" + ("" if got == expected else f": {got}, expected {expected}"), flush=True)
        if got != expected: failed.append(name)

    selected = lambda: {o.name for o in bpy.context.selected_objects}
    active = lambda: getattr(bpy.context.view_layer.objects.active, "name", None)
    names = lambda count: [f"ventricle_{k}" for k in range(count)]
    in_scene = lambda: [o.name for o in scene.collection.objects if o.name.startswith("ventricle_")]
    volumes = lambda: [round(v) for v in g.compute_volumes([bpy.data.objects[n] for n in names(12)], False)]
    nodes = lambda: [[v.co[:] for v in bpy.data.objects[n].data.vertices] for n in names(3)]

    def error_of(operator):
        try:
            operator()
        except RuntimeError as err:  # bpy.ops raises what an operator reports as an error
            return str(err)
        return "no error"

    def export_asks():
        manager = SimpleNamespace(invoke_props_dialog=lambda operator, width: "asks")
        window = SimpleNamespace(width=0, height=0, cursor_warp=lambda x, y: None)
        context = SimpleNamespace(selected_objects=bpy.context.selected_objects, window=window, window_manager=manager)
        operator = SimpleNamespace(execute=lambda context: "exports")
        return g.MESH_OT_export_ventricle.invoke(operator, context, None)

    with tempfile.TemporaryDirectory(prefix="gvr_t6_") as tmp:
        twelve, three, export = Path(tmp, "twelve"), Path(tmp, "three"), Path(tmp, "export")
        write_case(twelve, 12)
        write_case(three, 3)

        scene.ventricle_import_dir = str(twelve / "STL")
        ops.quick_reset()
        check("Quick reset: all frames selected, no other mesh", selected(), set(names(12)))
        check("Quick reset: first frame active", active(), "ventricle_0")
        check("Quick reset: other mesh loaded", "other_mesh" in bpy.data.objects, True)
        check("Quick reset: frames by number", in_scene(), names(12))
        raw = volumes()
        scene.frames_ventricle = 12  # as many as there are: the interpolation must give the same frames back
        ops.ventricle_interpolation()
        check("Interpolation after Quick reset keeps the frame order", volumes(), raw)

        ops.quick_reset()
        bpy.context.view_layer.active_layer_collection = bpy.context.view_layer.layer_collection.children[0]
        ops.import_ventricle()  # the frames of the reset are still there, so Blender adds .001 to the names
        check("Import ventricles: exactly the imported frames selected", selected(), {n + ".001" for n in names(12)})
        check("Import ventricles: into the top level", in_scene()[12:], [n + ".001" for n in names(12)])
        check("Import ventricles: first frame active", active(), "ventricle_0.001")

        scene.ventricle_import_dir = str(three / "STL")
        for key, value in dict(VALVES["A"], **REAL_CASE, remove_basal_threshold=44.0, mean_reference=False, approach=4).items():
            setattr(scene, key, value)
        ops.quick_reset()
        check("Export of raw frames asks first", export_asks(), "asks")
        ops.quick_recon()
        check("Quick reconstruction: everything built selected", selected(), set(names(3)) | ZONES)
        check("Quick reconstruction: first frame active", active(), "ventricle_0")
        check("Export of reconstructed frames does not ask", export_asks(), "exports")

        before = nodes()
        for name, operator in (("Quick reconstruction", ops.quick_recon), ("Remove basal region", ops.remove_basal)):
            check(f"{name} stops on built frames", "press 'Quick reset' first" in error_of(operator), True)
            check(f"{name} left the built frames alone", nodes() == before, True)
        saved = [p.read_bytes() for p in sorted((three / "STL" / "rotated").iterdir())]
        check("Translate and rotate stops on built frames", "already reconstructed" in error_of(ops.ventricle_rotate), True)
        check("Translate and rotate left the saved frames alone",
              [p.read_bytes() for p in sorted((three / "STL" / "rotated").iterdir())] == saved, True)

        ops.import_ventricle()  # selects the new raw frames only, the built ones stay in the scene
        for name, operator in (("Quick reconstruction", ops.quick_recon), ("Remove basal region", ops.remove_basal)):
            check(f"{name} stops while built frames are left", "press 'Quick reset' first" in error_of(operator), True)
        for name in names(3): bpy.data.objects.remove(bpy.data.objects[name + ".001"], do_unlink=True)
        for name in [*names(3), *ZONES]: bpy.data.objects[name].select_set(True)

        scene.ventricle_export_dir = str(export)
        ops.export_ventricle()
        check("Export writes everything built", {p.stem for p in export.glob("*.stl")}, set(names(3)) | ZONES)

        for name in ZONES: bpy.data.objects.remove(bpy.data.objects[name], do_unlink=True)
        ops.add_vessels_valves()  # with the frames still selected
        check("Add atrium, aorta and valves: everything built selected", selected(), set(names(3)) | ZONES)
        check("Add atrium, aorta and valves left the frames alone", nodes() == before, True)

        for path in (three / "STL" / "rotated").iterdir(): path.unlink()
        there = len(scene.collection.objects)
        check("Quick reset stops without saved frames", "nothing was deleted" in error_of(ops.quick_reset), True)
        check("Quick reset without saved frames deletes nothing", len(scene.collection.objects), there)

    print(f"T6: {'all checks passed' if not failed else f'{len(failed)} checks failed'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
