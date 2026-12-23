bl_info = {
    "name" : "Geometrical heart reconstrucion", 
    "author" : "Daniel Verhuelsdonk",
    "version" : (2, 3),
    "blender" : (3, 1, 0),
    "location" : "Operator Search",
    "description": "Panel and operators to geometrically reconstruct the upper heart shape",
    "warning" : "",
    "wiki_url" : "",
    "category" : "Add Mesh",
}
# Imports
import bpy
import numba as nb
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import ConvexHull
import bmesh
import math
from collections import namedtuple
import mathutils 
import open3d as o3d
import os
import re
import shutil
import uuid
import sys
import subprocess
import importlib.util
import tempfile
import textwrap
import time
import warnings

import matplotlib
matplotlib.use('Qt5Agg')
import matplotlib.pyplot as plt

import multiprocessing as mp
try:
    from threadpoolctl import threadpool_limits # Comes with open3d (through scikit-learn), no new package.
except ImportError: # shortcut: without it BLAS keeps all threads and single frames of Connect can take minutes; install threadpoolctl then.
    from contextlib import nullcontext as threadpool_limits

from pathlib import Path


from stl_plot import derive_ed_es_from_volume_curve, parseRunTimeVariables_unique, _connectivity_errors, compute_frame_volume_diff, format_volume_diff_lines, _read_input_kv
from calculate_valve_diameters import main_calc_diameter, ValveInputError
from valve_geometry import run_valve_area_check, template_shapes, mv_stretch, av_stretch, ratio_in_band, BAND_TEXT, TemplateError
import load_settings

try: # A broken settings log must never keep the addon from registering.
    import session_log
except Exception as _session_log_error:
    session_log = None
    print(f"[GVR] session_log unavailable: {_session_log_error}")

scene = bpy.types.Scene

dev_env_tools = True

# Generally used functions.
def _cons_rule(title):
    """Console separator so each button press forms one visually grouped block."""
    cons_print("")
    cons_print(f"===== {title} =====")


def cons_print(data):
    """Print to console for button presses. Used for error messages, information outputs and warnings"""
    print(data) # The System Console, also when no Python Console area is open.
    for window in bpy.context.window_manager.windows:
        screen = window.screen
        for area in screen.areas:
            if area.type == 'CONSOLE':
                override = {'window': window, 'screen': screen, 'area': area}
                bpy.ops.console.scrollback_append(override, text=str(data), type="OUTPUT")   

class PipelineError(Exception):
    """A pipeline step cannot build a clean mesh. The message names the step, the object, what does not fit and what to try."""

RETRY_TIP = "Try another 'Threshold for basal region removal' or other valve positions."

def report_error(operator, err):
    """Show a PipelineError in the System Console and the status bar and cancel the operator"""
    cons_print(str(err))
    operator.report({'ERROR'}, str(err))
    return {'CANCELLED'}

def select_objects(objs):
    """Select only objs and make the first one active"""
    bpy.ops.object.select_all(action='DESELECT')
    for obj in objs: obj.select_set(True)
    bpy.context.view_layer.objects.active = objs[0] if objs else None

ALREADY_BUILT = "Frames are already reconstructed, press 'Quick reset' first."

def built_frames(objs):
    """The ventricle frames among objs that have their valves built in: only those have the vertex group AV"""
    return [obj for obj in find_ventricle_objects(objs) if "AV" in obj.vertex_groups]

def built_frames_left(context):
    """Built frames in the selection or at the top level of the scene: a new reconstruction would cut them or leave them selected for the export"""
    return built_frames([*context.scene.collection.objects, *context.selected_objects])

def copy_object(input_name, output_name):
    """Copy object with given name"""
    src_obj = bpy.data.objects[input_name]
    new_obj = src_obj.copy()
    new_obj.data = src_obj.data.copy()
    new_obj.data.name = output_name 
    new_obj.animation_data_clear()
    new_obj.name = output_name
    bpy.context.collection.objects.link(new_obj)
    return new_obj

def deselect_object_vertices(obj):
    """Go into edit mode and deselect all vertices of an object"""
    # Transfer data into edit mode.
    me = obj.data
    bpy.ops.object.mode_set(mode='EDIT') 
    bm = bmesh.from_edit_mesh(me)
    # Deselect all vertices.
    for v in bm.verts: v.select = False
    # Return to object mode and update the mesh to the obeject.
    bm.select_flush_mode()   
    me.update()
    bpy.ops.object.mode_set(mode='OBJECT')

def join_objects(obj, joined_obj):
    """Join two objects without changing the selection"""
    # Set correct selections before joining geometries.
    bpy.ops.object.mode_set(mode='OBJECT') 
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    joined_obj.select_set(True)
    bpy.ops.object.mode_set(mode='OBJECT') 
    bpy.ops.object.join() # Join objects.

def get_selected_edges(obj):
    """Return currenctly selected edges and corresponding vertices of active object"""
    mesh = bmesh.from_edit_mesh(obj.data)
    active_edges_verts, active_edges_indices = ([] for i in range(2))
    for e in mesh.edges:
        if e.select:
            active_edges_verts.append((e.verts[0].index, e.verts[1].index))
            active_edges_indices.append(e.index)
    return active_edges_indices, active_edges_verts

def list_diff(list1, list2):
    """Difference between two lists"""
    li_dif = [i for i in list1 + list2 if i not in list1 or i not in list2]
    return li_dif

def transfer_data_to_mesh(obj):
    """Transfer input object data to mesh and return bmesh object"""
    bm = bmesh.new()       
    bm.from_mesh(obj.data)
    bm.faces.ensure_lookup_table()
    return bm

def triangulate_mesh_object(obj, quad_method, source=""):
    """Split every non-triangular face of obj into triangles and return how many were split.

    No vertex is added, removed or moved, so vertex indices, vertex groups and the vertex selection
    all survive. Existing triangles are never handed to the operation, which keeps the valve discs
    (vertex groups AV and MV) bit-for-bit identical.

    quad_method has no default on purpose: every call states its choice, so a new per-frame site cannot
    silently inherit BEAUTY and let the frames diverge. 'FIXED' takes the diagonal from the vertex order
    alone and is mandatory wherever this runs once per ventricle frame, because all frames must keep the
    same connectivity: the CFD export writes the faces only once, from ventricles[0]. 'BEAUTY' takes the
    diagonal from the geometry and is only safe on a mesh built once and then copied into every frame.
    """
    was_edit = obj.mode == 'EDIT'
    if was_edit: bpy.ops.object.mode_set(mode='OBJECT')
    bm = transfer_data_to_mesh(obj)
    ngons = [f for f in bm.faces if len(f.verts) > 3]
    if ngons:
        bmesh.ops.triangulate(bm, faces=ngons, quad_method=quad_method, ngon_method='BEAUTY')
        bm.to_mesh(obj.data)
        obj.data.update()
    bm.free()
    if was_edit: bpy.ops.object.mode_set(mode='EDIT')
    if ngons: cons_print(f"{source}: triangulated {len(ngons)} non-triangular face(s) in '{obj.name}'.")
    return len(ngons)

def get_value(self):
    return "//"

def set_value(self,value):
    self["ventricle_import_dir"] = value
# UI-interface functions.
class MESH_OT_get_node(bpy.types.Operator):
    """Get node position coordinates and save coordinates in UI"""
    bl_idname = 'heart.get_point'
    bl_label = 'Get node position coordinates and save coordinates in UI.' 
    point_mode: bpy.props.StringProperty(name = "point_mode", description="Which point to select", default = "Top") # Which point is selected with this function(Top/basal, bottom/apical, septum)
    def execute(self, context):
        obj = context.object
        if obj.mode != 'EDIT': # Exception when in object mode.
            cons_print('This process only works in edit mode.')
            return{'CANCELLED'} 
        # Get vector-coordinates.
        bm = bmesh.from_edit_mesh(obj.data)
        counter = 0
        for v in bm.verts:
            if v.select:
                counter += 1 # Increment to get the number of selected nodes
                vertice_coords = obj.matrix_world @ v.co # Transform to global coordinate system
        # Check for the correct number of nodes selected.
        if counter !=1:
            cons_print('Incorrect amount of nodes. Only one node may be selected.')
            return{'CANCELLED'}  
        # Using temporary veriables prevents the change of the global variable, when to many nodes are selected.
        if self.point_mode == "Top":  
            context.scene.pos_top = vertice_coords
        elif self.point_mode == "Bot": context.scene.pos_bot = vertice_coords
        elif self.point_mode == "Septum": context.scene.pos_septum = vertice_coords
        else:
            cons_print('Unsupported point mode input. Only Top, Bot and Septum available.')
            return{'CANCELLED'}    
        return{'FINISHED'}

class MESH_OT_ventricle_rotate(bpy.types.Operator):
    """Rotate Ventricle using the node-coordinates of the basal, apical and septum node"""
    bl_idname = 'heart.ventricle_rotate'
    bl_label = 'Rotate Ventricle using the node-coordinates of the basal, apical and septum node.' 
    def execute(self, context):
        if built_frames(context.selected_objects): # They would replace the raw frames that 'Quick reset' loads.
            return report_error(self, "Translate and rotate: the frames are already reconstructed. Delete them and load the raw data again with 'Import ventricles'.")
        scene = context.scene
        view_layer = context.view_layer

        # --- Remember original selection & active object, also which meshes were selected ---
        original_selection = list(context.selected_objects)
        original_active = view_layer.objects.active
        selected_meshes_for_stl = [obj for obj in original_selection if obj.type == 'MESH']

        def restore_selection():
            bpy.ops.object.select_all(action='DESELECT')

            # Reselect original objects (only if they still exist)
            for obj in original_selection:
                if obj and obj.name in view_layer.objects:
                    view_layer.objects[obj.name].select_set(True)

            # Restore active object if it still exists
            if original_active and original_active.name in view_layer.objects:
                view_layer.objects.active = view_layer.objects[original_active.name]

        # ------------------------------------------------------------------
        # 1) Find ventricles only among the currently selected objects
        # ------------------------------------------------------------------
        ventricles = find_ventricle_objects(original_selection)
        if not ventricles:
            cons_print("Export ventricle: no ventricle_* meshes found in the current selection.")
            return {'CANCELLED'}

        # ------------------------------------------------------------------
        # 2) Node-connectivity check using only these ventricles
        # ------------------------------------------------------------------
        bpy.ops.object.select_all(action='DESELECT')
        for obj in ventricles:
            obj.select_set(True)
        view_layer.objects.active = ventricles[0]

        # This prints success message itself if everything is fine
        error = check_node_connectivity(context)
        if error:
            restore_selection()
            self.report({'ERROR'}, error)
            return {'CANCELLED'}
        # Rotate only now: the check does not depend on the rotation, and a failed check leaves the scene unrotated.
        restore_selection() # rotate_ventricle moves every selected object, as before.
        rotation = rotate_ventricle(context)
        if not rotation: return{'CANCELLED'}

        # ------------------------------------------------------------------
        # 3) Determine export directories:
        #    uses whatever is at the import directory as the export directory
        # ------------------------------------------------------------------
        export_dir_raw = (scene.ventricle_import_dir or "").strip()
        if not export_dir_raw:
            export_dir_raw = "//"

        base_dir = os.path.normpath(bpy.path.abspath(os.path.join(export_dir_raw,"rotated")))
        connectivity_dir = os.path.normpath(os.path.join(base_dir, "Connectivity"))

        try:
            os.makedirs(connectivity_dir, exist_ok=True)
        except Exception as e:
            cons_print(f"Export ventricle: cannot create directory '{connectivity_dir}': {e}")
            restore_selection()
            return {'CANCELLED'}

        # ------------------------------------------------------------------
        # 4) Export connectivity (faces from ventricles[0]) + per-frame vertices
        # ------------------------------------------------------------------
        if not write_ventricle_connectivity(ventricles, connectivity_dir, triangulate=False):
            restore_selection()
            return {'CANCELLED'}

        # ------------------------------------------------------------------
        # 5) Collect manifest entries (ventricle_verts_0, ventricle_verts_1, ...)
        # ------------------------------------------------------------------
        manifest_entries = [
            (i, f"ventricle_{i}.stl", os.path.join("Connectivity", f"ventricle_verts_{i}.txt"), obj.name)
            for i, obj in enumerate(ventricles)
        ]

        # ------------------------------------------------------------------
        # 6) Restore original selection (for user convenience)
        # ------------------------------------------------------------------
        restore_selection()

        # ------------------------------------------------------------------
        # 7) Export STLs
        #       - ventricles -> ventricle_0.stl, ventricle_1.stl, ...
        #       - all other originally selected meshes -> <safe_name>.stl
        # ------------------------------------------------------------------
        depsgraph = context.evaluated_depsgraph_get()

        # 7a) ventricles with canonical names
        for export_index, obj in enumerate(ventricles):
            stl_path = os.path.join(base_dir, f"ventricle_{export_index}.stl")
            export_object_to_stl(obj, stl_path, depsgraph=depsgraph)

        # 7b) other selected meshes (non-ventricles) with their own names
        other_meshes = [obj for obj in selected_meshes_for_stl if obj not in ventricles]
        for obj in other_meshes:
            safe_name = re.sub(r'[^0-9A-Za-z_]+', '_', obj.name)
            stl_path = os.path.join(base_dir, f"{safe_name}.stl")
            export_object_to_stl(obj, stl_path, depsgraph=depsgraph)

        # ------------------------------------------------------------------
        # 8) Write manifest file mapping ventricle indices to files + original names
        # ------------------------------------------------------------------
        manifest_path = os.path.join(base_dir, "ventricle_export_manifest.txt")
        try:
            with open(manifest_path, "w") as mf:
                mf.write("# Ventricle export manifest\n")
                mf.write("# base directory for STL and this manifest: {}\n".format(base_dir))
                mf.write("# Connectivity files are in subfolder: {}\n".format(connectivity_dir))
                mf.write("#\n")
                mf.write("# index  STL_file            verts_file                         source_object_name\n")
                for idx, stl_file, verts_file, source_name in manifest_entries:
                    mf.write(
                        f"{idx:3d}  {stl_file:18s}  {verts_file:30s}  {source_name}\n"
                    )
        except Exception as e:
            cons_print(f"Export ventricle: error writing manifest file: {e}")
            # Don't cancel export; STLs and verts already written.

        # ------------------------------------------------------------------
        # 9) Write the picked landmarks and the applied transformation next to the raw data
        # ------------------------------------------------------------------
        if session_log:
            try:
                log_path = session_log.write_rotation_log(scene, base_dir, rotation)
                if log_path:
                    cons_print(f"Rotation log -> '{log_path}'")
            except Exception as e:
                cons_print(f"Rotation log: could not be written: {e}")

        # Single, light console summary line
        cons_print(
            f"Export ventricle: STL -> '{base_dir}', connectivity -> '{connectivity_dir}', manifest -> '{manifest_path}'"
        )

        return {'FINISHED'}

def rotate_ventricle(context):
    """Rotate ventricle geometry using three points on the ventricle.

    Returns a dict describing the applied transformation, or None if the rotation was aborted.
    """
    ## Coniditions to terminate the code.
    if bpy.context.mode != 'OBJECT': bpy.ops.object.editmode_toggle() # Toggle to object mode.
    if len(bpy.context.selected_objects) < 1:# Only works if and object is selected
        cons_print("No object selected.")
        return None
    # Keep the nodes the user picked: the code below overwrites pos_top/pos_septum with the
    # post-rotation values and resets pos_bot to the origin.
    context.scene.pos_top_selected = context.scene.pos_top[:]
    context.scene.pos_bot_selected = context.scene.pos_bot[:]
    context.scene.pos_septum_selected = context.scene.pos_septum[:]
    ## Precompute the rotation angles using the relative positions between top, bottom and septum node.
    # Initialize points.
    top = mathutils.Vector((context.scene.pos_top[0], context.scene.pos_top[1], context.scene.pos_top[2]))
    bottom = mathutils.Vector((context.scene.pos_bot[0], context.scene.pos_bot[1], context.scene.pos_bot[2]))
    septum = mathutils.Vector((context.scene.pos_septum[0], context.scene.pos_septum[1], context.scene.pos_septum[2]))
    vec_difference = np.array([top.x - bottom.x, top.y - bottom.y, top.z - bottom.z]) # Compute difference between Top and Bottom to compute the angle for the first rotation.
    # First rotation precomputation - X.
    angle_x = get_rotation_angle(vec_difference[1], vec_difference[2]) # Get angle.
    # Compute rotated top and septum node using rotation matrix around x-axis.
    rot_matrix = np.array([[1, 0, 0], [0, math.cos(angle_x), -math.sin(angle_x)], [0, math.sin(angle_x), math.cos(angle_x)]]) 
    rot_top = rot_matrix.dot(vec_difference) 
    rot_septum = rot_matrix.dot(septum-bottom) 
    # Second rotation precomputation - Y.
    angle_y = - get_rotation_angle(rot_top[0], rot_top[2]) # Get angle. Turn the rotation direction with a minus sign.
    # Compute second rotation of septum node using rotation matrix around y-axis.
    rot_matrix_two = np.array([[math.cos(angle_y), 0, math.sin(angle_y)], [0, 1, 0], [-math.sin(angle_y), 0, math.cos(angle_y)]]) 
    double_rot_top = rot_matrix_two.dot(rot_top)
    double_rot_septum = rot_matrix_two.dot(rot_septum)
    context.scene.pos_top = (round(abs(double_rot_top[0]), 6), round(abs(double_rot_top[1]), 6), round(abs(double_rot_top[2]), 6)) # Update UI top-variables.
    # Third rotation precomputation - Z.
    angle_z = get_rotation_angle(double_rot_septum[0], double_rot_septum[1]) # Get angle.
    # Compute third rotation of septum node using rotation matrix around y-axis.
    rot_matrix_three = np.array([[math.cos(angle_z), -math.sin(angle_z), 0], [math.sin(angle_z), math.cos(angle_z), 0], [0, 0, 1]]) 
    third_rot_septum = rot_matrix_three.dot(double_rot_septum)
    context.scene.pos_septum = (round(abs(third_rot_septum[0]), 6), round(abs(third_rot_septum[1]), 6), round(abs(third_rot_septum[2]), 6)) # Update UI septum-variables.
    ## Translation and rotation-process for all selected objects.
    # Translation.
    translation = [0.0, 0.0, 0.0]
    if context.scene.pos_bot != (0, 0, 0):
        # Translate Coordinate system to (0,0,0) by subtracting the bottom node for easier rotation
        translation = [-bottom.x, -bottom.y, -bottom.z]
        bpy.ops.transform.translate(value=(-bottom), orient_axis_ortho='X', orient_type='GLOBAL', orient_matrix=((1, 0, 0), (0, 1, 0), (0, 0, 1)), orient_matrix_type='GLOBAL', constraint_axis=(False, False, True), mirror=False, use_proportional_edit=False, proportional_edit_falloff='SMOOTH', proportional_size=1, use_proportional_connected=False, use_proportional_projected=False, release_confirm=True)
        bpy.ops.object.transform_apply(location=True, scale=False, rotation=False)
        # Update UI bottom-variables.
        context.scene.pos_bot = (0, 0, 0)
    # Rotation operations around x-, y- and z-axis. 
    bpy.ops.transform.rotate(value=angle_x, orient_axis='X', orient_type='GLOBAL', orient_matrix=((1, 0, 0), (0, 1, 0), (0, 0, 1)), orient_matrix_type='GLOBAL', constraint_axis=(True, False, False), mirror=False, use_proportional_edit=False, proportional_edit_falloff='SMOOTH', proportional_size=1, use_proportional_connected=False, use_proportional_projected=False, release_confirm=True)
    bpy.ops.transform.rotate(value=angle_y, orient_axis='Y', orient_type='GLOBAL', orient_matrix=((1, 0, 0), (0, 1, 0), (0, 0, 1)), orient_matrix_type='GLOBAL', constraint_axis=(False, True, False), mirror=False, use_proportional_edit=False, proportional_edit_falloff='SMOOTH', proportional_size=1, use_proportional_connected=False, use_proportional_projected=False, release_confirm=True)
    bpy.ops.transform.rotate(value=angle_z, orient_axis='Z', orient_type='GLOBAL', orient_matrix=((1, 0, 0), (0, 1, 0), (0, 0, 1)), orient_matrix_type='GLOBAL', constraint_axis=(False, False, True), mirror=False, use_proportional_edit=False, proportional_edit_falloff='SMOOTH', proportional_size=1, use_proportional_connected=False, use_proportional_projected=False, release_confirm=True)
    # Apply all transformations.
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    # Persist the transformation so the settings log can reproduce it long after the rotation.
    context.scene.last_rotation_angles = (angle_x, angle_y, angle_z)
    context.scene.last_rotation_translation = translation
    context.scene.last_rotation_time = time.strftime("%Y-%m-%d %H:%M:%S")
    return {"rotation_rad": (angle_x, angle_y, angle_z),
            "translation": translation,
            "time": context.scene.last_rotation_time}

def get_rotation_angle(numerator, denominator):
    """Function to quickly and reliably compute the rotation angle. Python tan-functions did not give the correct angles for some cases"""
    angle = 0
    if denominator > 0: angle = math.atan(numerator/denominator)
    elif denominator < 0:
        if numerator > 0: angle = math.pi + math.atan(numerator/denominator)
        elif numerator < 0: angle = - math.pi + math.atan(numerator/denominator)
    else:
        if numerator > 0: angle = math.pi    
        elif numerator < 0: angle = - math.pi 
    return angle

def get_neighbour_vertices(v):
    """Return neighbouring vertices of a vertex"""
    neighbours_index = []
    for e in v.link_edges: neighbours_index.append(e.other_vert(v).index)
    return neighbours_index
    
class MESH_OT_remove_basal(bpy.types.Operator): 
    """Remove the basal region using a threshold value"""
    bl_idname = 'heart.remove_basal'
    bl_label = 'Remove basal region.'
    def execute(self, context): 
        if built_frames_left(context): return report_error(self, ALREADY_BUILT)
        remove_multiple_basal_region(context)
        return{'FINISHED'} 

def remove_multiple_basal_region(context):
    """Remove multiple basal regions selecting the EDV as the reference element"""
    cons_print(f"Removing original basal region.")
    # Setup objects before basal region removal.
    if not context.selected_objects:
        cons_print("No elements selected.")
        return False
    selected_objects = context.selected_objects
    # Find reference object and create a copy of it as a reference object. This is either the mean or max value between all selected objects.
    if context.scene.mean_reference:
        reference_name = find_reference_ventricle_mean(selected_objects)
    else:
        reference_name = find_reference_ventricle_max(selected_objects)

    context.scene.reference_object_name = reference_name
    reference_copy = copy_object(reference_name, 'reference')
    cons_print(f"Chosen reference object: {context.scene.reference_object_name}")

    for obj in selected_objects: obj.select_set(False) # Deselect objects.
    # Basal region removal. First for reference, then remaining objects.
    deleted_verts = remove_basal_region(context, reference_copy, []) # Remove in reference object
    for obj in selected_objects: remove_basal_region(context, obj, deleted_verts) 
    # Longitudinal shift of each ventricle to match reference object, reducing volume discrepancy between systole and diastole between raw data and reconstructed data.
    shift_ventricles_longitudinally(context, selected_objects)
    context.scene.ref_maxima, context.scene.ref_minima = get_min_max(reference_copy)    
    # Cleanup.
    for obj in selected_objects: obj.select_set(True) # Reselect objects from original selection after main operations are executed.
    bpy.data.objects.remove(bpy.data.objects["reference"], do_unlink=True) # Remove reference object.

def remove_basal_region(context, obj, del_nodes):
    """Remove basal region of the ventricle using a threshold"""
    if obj.mode == 'OBJECT': 
        bpy.ops.object.mode_set(mode='EDIT') # Toggle to object mode.
    bpy.context.tool_settings.mesh_select_mode = (True, False, False) # Go into vertex mode
    bpy.ops.object.mode_set(mode='OBJECT') # Toggle to object mode.
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    deselect_object_vertices(obj)
    # Select vertices to delete (above z-coordinate threshold).
    bm = transfer_data_to_mesh(obj) 
    if del_nodes == []: # Initialisation of deleted node selection for reference object.
        for v in bm.verts:
            vertice_coords = obj.matrix_world @ v.co # Transfer to global coordinate system.
            if vertice_coords[2] > context.scene.remove_basal_threshold: # Only vertices above threshold are selected to be deleted.
                v.select = True
                del_nodes.append(v.index)
    else:
        for v in bm.verts:
            if v.index in del_nodes: v.select = True
    bm.to_mesh(obj.data) # Update selection to object.
    bm.free()
    ## Remove selected nodes.
    bpy.ops.object.mode_set(mode='EDIT') 
    bpy.ops.mesh.delete_edgeloop()
    bpy.ops.object.mode_set(mode='OBJECT')
    # Save upper apical edge loop in a vertex group to be selected again later on.
    bm = transfer_data_to_mesh(obj)
    marked_verts = [v.index for v in bm.verts if v.select]
    bm.free()
    vg_upper_apical = "upper_apical_edge_loop"
    vg_orifice = obj.vertex_groups.new(name = vg_upper_apical)
    vg_orifice.add(marked_verts, 1, 'ADD' )
    # Remove remaining face create after delete_edgeloop().
    bpy.ops.object.mode_set(mode='EDIT') 
    bpy.ops.mesh.delete(type='FACE') 
    # Refinement
    refine_upper_apical_edge_loop(vg_orifice)
    smooth_apical_region(obj, vg_orifice)
    # delete_edgeloop() above merges the neighbouring faces into an n-gon. Runs once per frame, so FIXED.
    triangulate_mesh_object(obj, quad_method='FIXED', source="remove_basal_region")
    # Close function.
    obj.select_set(False)
    return del_nodes

def refine_upper_apical_edge_loop(vg_orifice):
    """Flatten the upper apical edge loop"""
    # Select upper apical edge loop with vertex group.
    bpy.ops.object.vertex_group_set_active(group=vg_orifice.name)
    bpy.ops.object.vertex_group_select()
    # Smooth highest edge loop of apical region aligning the vertices onto a plane.
    change_to_viewpoint('TOP') # Change view to top view.
    bpy.ops.mesh.looptools_relax(input='selected', interpolation='linear', iterations='5', regular=True) # Reduce spikes on the highest edge loop.
    bpy.ops.mesh.looptools_flatten(influence=90, lock_x=True, lock_y=True, lock_z=False, plane='view', restriction='none')

def change_to_viewpoint(alignment_type):
    """Update 3D view"""
    for area in bpy.context.screen.areas:
        if area.type == 'VIEW_3D':
            ctx = {
                "window": bpy.context.window, # current window, could also copy context
                "area": area, # our 3D View (the first found only actually)
                "region": None # just to suppress PyContext warning, doesn't seem to have any effect
            }
            bpy.ops.view3d.view_axis(ctx, type=alignment_type, align_active=False)
            area.spaces.active.region_3d.update()  # <---

def subdivide_last_edge_loop(obj, vg_orifice):
    """Subdivide last edge loop in two steps before bridging for a better transition between coarse apical and fine basal mesh"""
    # Select upper apical edge loop with vertex group.
    deselect_object_vertices(obj)
    bpy.ops.object.mode_set(mode='EDIT') 
    bpy.ops.object.vertex_group_set_active(group=vg_orifice.name)
    bpy.ops.object.vertex_group_select()
    # Iteratively subdivide edge loop with surrounding mesh creating a less skewed transition between subdivides and unsibdivided elements.
    bpy.ops.mesh.select_more()
    bpy.ops.mesh.subdivide(number_cuts=1, ngon=False)
    bpy.ops.mesh.select_less()
    bpy.ops.mesh.select_less()
    bpy.ops.object.mode_set(mode='OBJECT')
    # subdivide(ngon=False) yields quads as soon as the apical mesh carries one. Runs once per frame, so FIXED.
    triangulate_mesh_object(obj, quad_method='FIXED', source="subdivide_last_edge_loop")
    # Re-initialize vertex group for upper apical edge loop.
    bpy.ops.object.mode_set(mode='OBJECT')
    bm = transfer_data_to_mesh(obj)
    selected_verts = [v.index for v in bm.verts if v.select] # Re-read selected vertices.
    bm.free()
    vg_name = vg_orifice.name
    if vg_orifice is not None: obj.vertex_groups.remove(vg_orifice) # Delete previous vertex group to make room for new one.
    vg_orifice = obj.vertex_groups.new(name = vg_name)
    vg_orifice.add(selected_verts, 1, 'ADD' )
    return vg_orifice

def smooth_apical_region(obj, vg_orifice):
    """Smooth apical region in the region of the cut"""
    deselect_object_vertices(obj)
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.object.vertex_group_set_active(group=vg_orifice.name)
    # Find vertices to select initially for smoothing.
    init_edge_loops = 2 # Initially selected vertices for smoothing operation.
    bpy.ops.object.vertex_group_select()
    for i in range(init_edge_loops): 
        bpy.ops.mesh.select_more()
    bpy.ops.object.vertex_group_deselect()
    # # Continuously weaker smoothing operations with more nodes to create a smooth transition between smoothed and unsmoothed region.
    n_smooth_iter = 3
    for i in range(n_smooth_iter): 
        bpy.ops.mesh.vertices_smooth(factor=0.5, repeat=n_smooth_iter+1-i)
        bpy.ops.mesh.select_more()
        bpy.ops.object.vertex_group_deselect()
    bpy.ops.object.mode_set(mode='OBJECT')

def shift_ventricles_longitudinally(context, objects):
    """Shift ventricle to reference ventricle"""
    for obj in objects:
        max_obj_val, min_obj_val = get_min_max(obj)
        shift_distance =  context.scene.remove_basal_threshold - max_obj_val[2] 
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        obj['long_shift'] = shift_distance
        bpy.context.object.location[2] = shift_distance
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        obj.select_set(False)

class MESH_OT_build_valves(bpy.types.Operator):
    """Create geometry for mitral and aortic valve"""
    bl_idname = 'heart.build_valve'
    bl_label = 'Create geometry for mitral or aortic valve.'
    def execute(self, context):
        if valve_template_shapes(self, context) is None: return {'CANCELLED'} # Stop before anything is built while imperm templates are left.
        ratio_annulli = 1
        for obj in context.selected_objects:
            if not build_both_valves(context, obj, ratio_annulli): return{'CANCELLED'} 
            merge_overlap(threshold = 0.0001) # Protection against double insertion of valves.
        return{'FINISHED'}

def build_both_valves(context, obj, ratio):
    """Build both the aortic and mitral valve"""
    aortic_min = build_valve(context, obj, valve_mode = "Aortic" , ratio = ratio)
    mitral_min = build_valve(context, obj,  valve_mode = "Mitral", ratio =  ratio)
    return aortic_min, mitral_min

def build_valve(context, obj,  valve_mode, ratio):
    """Build ventricle valve and connect it to current geometry"""
    if valve_mode == "Aortic": obj_name = f"A{context.scene.approach}_AV_Boundary"
    elif valve_mode == "Mitral": obj_name = f"A{context.scene.approach}_MV_Boundary"
    else: return False
    return add_and_join_object(context, obj, obj_name, valve_mode, ratio)

def add_and_join_object(context, obj, new_obj_name, valve_mode, ratio):
    """Add an object and join it with the currently selected geometries"""
    # Create new object by copying it from existing object.
    new_obj = copy_object(new_obj_name, "new_obj")
    new_obj.select_set(True)
    bpy.context.view_layer.objects.active = new_obj
    # Modify the copied object to fit in the correct place.
    scale_rotate_translate_object(context, new_obj, valve_mode, ratio)
    maxim, minim = get_min_max(new_obj)
    # Combine new object with selected object.
    join_objects(obj, new_obj) 
    return minim[2]

def scale_rotate_translate_object(context, new_obj, valve_mode, ratio):
    """Scale, rotate and shift object and save transformation"""
    if valve_mode == "Mitral" or valve_mode == "Aortic":
        translation, angles, stretch = get_valve_data(context, valve_mode) # Stretch factors from the panel sizes.
    else:
        # For support structure only. For now no changes to rotation, but slightly increased scaling.
        angles = (0,0,0)
        stretch = (2, 2, 2)
        # Find position furthest away from any other points before Poisson surface reconstruction to reduce the size of the largest wholes in the geometry. This will improve Poisson surface reconstruction.
        x_center = (context.scene.ref_minima[0] + context.scene.ref_maxima[0]) / 2
        y_value = (context.scene.translation_aortic[1] + context.scene.translation_mitral[1]) / 2
        z_value = (context.scene.translation_aortic[2] + context.scene.translation_mitral[2]) / 2
        if valve_mode == "Front":
            x_value = (x_center + context.scene.ref_maxima[0]) / 2
            translation = (x_value, y_value, z_value)
        elif valve_mode =="Back":
            x_value = (x_center +  context.scene.ref_minima[0]) / 2
            translation = (x_value, y_value, z_value)
        else:
            return False
    new_obj.scale = tuple(ratio * s for s in stretch) # Scale object with given ratio.
    new_obj.rotation_euler = angles # Rotate object by input angles.
    new_obj.location = translation # Translate object with input translation.
    if new_obj.mode == 'OBJECT': bpy.ops.object.mode_set()
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True) # Apply changes.
    bpy.ops.object.mode_set()

def get_min_max(obj):
    """Return smallest and highest value of an object in each dimension"""
    maxim = np.array([-1000.0, -1000.0, -1000.0])
    minim = np.array([1000.0, 1000.0, 1000.0])
    for p in obj.data.vertices: # Find maxima and minima.
        vertice_coords = obj.matrix_world @ p.co # Transform to global coordinate system.
        if vertice_coords[0] > maxim[0]: maxim[0] = vertice_coords[0]
        if vertice_coords[0] < minim[0]: minim[0] = vertice_coords[0]
        if vertice_coords[1] > maxim[1]: maxim[1] = vertice_coords[1]
        if vertice_coords[1] < minim[1]: minim[1] = vertice_coords[1]
        if vertice_coords[2] > maxim[2]: maxim[2] = vertice_coords[2]
        if vertice_coords[2] < minim[2]: minim[2] = vertice_coords[2]
    return maxim, minim

def merge_overlap(threshold):
    """Merge overlapping vertices of currently selected object"""
    bpy.ops.object.mode_set(mode='EDIT') 
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.mesh.remove_doubles(threshold=threshold, use_sharp_edge_from_normals=False, use_unselected=False)
    bpy.ops.object.mode_set(mode='OBJECT') 

class MESH_OT_support_struct(bpy.types.Operator):
    """Create supporting structure to help poisson algorithm accurately build basal ventricle region"""
    bl_idname = 'heart.support_struct'
    bl_label = 'Create supporting structure to help poisson algorithm accurately build basal ventricle region.'
    def execute(self, context):
        if valve_template_shapes(self, context) is None: return {'CANCELLED'} # Stop before anything is built while imperm templates are left.
        for obj in context.selected_objects:
            build_support_structure(context, obj, ratio=1.1)
            merge_overlap(threshold = 0.0001) # Protection against double insertion of valves.
        return{'FINISHED'}

def build_support_structure(context, obj, ratio):
    """Build support structure to help the poisson surface reconstrucion algorithm create a smooth surface after Poisson surface reconstruction"""
    aortic_min_up, mitral_min_up = build_both_valves(context, obj, ratio) # Larger annulus structure (upscaled).
    aortic_min_down, mitral_min_down =  build_both_valves(context, obj, 1 / ratio) # Smaller annulus structure (downscaled).
    build_both_centers(context, obj)
    build_ouside_support_structure(context, obj)
    return aortic_min_up, mitral_min_up, aortic_min_down, mitral_min_down

def build_both_centers(context, obj):
    """Build both the aortic and mitral valve"""
    if build_center(context, obj, valve_mode = "Aortic" ) and build_center(context, obj,  valve_mode = "Mitral"): return True
    else: return False

def build_center(context, obj,  valve_mode):
    """Build ventricle valve and connect it to current geometry"""
    if valve_mode == "Aortic": obj_name = f"A{context.scene.approach}_AV_Center"
    elif valve_mode == "Mitral": obj_name = f"A{context.scene.approach}_MV_Center"
    else: return False
    return add_and_join_object(context, obj, obj_name, valve_mode, 1)

def build_ouside_support_structure(context, obj):
    """Build support structure in large holes between valves and the apical region"""
    add_and_join_object(context, obj, f"A{context.scene.approach}_AV_Center", "Front", 1)
    add_and_join_object(context, obj, f"A{context.scene.approach}_AV_Center", "Back", 1)

class MESH_OT_poisson(bpy.types.Operator):
    """Apply Poisson surface reconstrucion to point cloud creating a surface mesh"""
    bl_idname = 'heart.poisson'
    bl_label = 'Apply Poisson surface reconstrucion to point cloud creating a surface mesh.'
    def execute(self, context):
        if len(bpy.context.selected_objects) == 0 or bpy.context.mode != 'OBJECT': return{'CANCELLED'} # Check if any object is selected and correct context mode.
        for object in bpy.context.selected_objects: create_poisson_from_object_pointcloud(context, object) # Repeat Poisson-surface-reconstruction algorithm for all selected objects.
        return{'FINISHED'}

def create_poisson_from_object_pointcloud(context, obj): 
    """Create poisson surface reconstruction for a single point cloud"""
    point_data = np.asarray(obj.data.vertices) # Get point data of current object.
    # Initialize and fill entries of object vertices.
    object_vertices = np.empty(shape=[0, 3])
    for point in point_data:
        vertice_coords = obj.matrix_world @ point.co # Rotate points to put them in global coordinate system.
        # Append new vertex to point cloud array.
        new_point = np.array([[vertice_coords[0], vertice_coords[1], vertice_coords[2]]])
        object_vertices = np.concatenate((object_vertices, new_point), axis=0)
    # Create Point cloud object and fill it with points.
    point_cloud_data = o3d.geometry.PointCloud()
    point_cloud_data.points = o3d.utility.Vector3dVector(object_vertices)
    # Prepare point cloud for poisson surface reconstruction. It needs the normals of the points in the point cloud.
    point_cloud_data.estimate_normals()
    point_cloud_data.normalize_normals()
    point_cloud_data.orient_normals_consistent_tangent_plane(20)
    # Apply poisson surface reconstruction.
    poisson_mesh, poisson_dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(point_cloud_data, depth = context.scene.poisson_depth, width=0, scale=1.1, linear_fit=False, n_threads= 1)
    # Initialize empty arrays for object data and assign faces vertices and edges.
    vertices, edges, faces = ([] for i in range(3))
    vertices = poisson_mesh.vertices
    faces = poisson_mesh.triangles
    # Create object from vertices, edges and faces in Blender.
    emptyMesh = bpy.data.meshes.new('emptyMesh')
    emptyMesh.from_pydata(vertices, edges, faces)
    emptyMesh.update()
    poisson_obj = bpy.data.objects.new(obj.name + "_poisson", emptyMesh)    
    bpy.context.collection.objects.link(poisson_obj)
    # Change selection.
    obj.select_set(False)
    poisson_obj.select_set(True)
    bpy.context.view_layer.objects.active = poisson_obj
    obj.hide_set(True)
    return poisson_obj

class MESH_OT_create_valve_orifice(bpy.types.Operator):
    """Remove vertices blocking the valve entries into a single face, delete this face and create a vertex group for all vertices around that face"""
    bl_idname = 'heart.create_valve_orifice'
    bl_label = 'Remove vertices blocking the valve entries into a single face, delete this face and create a vertex group for all vertices around that face.'
    def execute(self, context):
        if valve_template_shapes(self, context) is None: return {'CANCELLED'} # Stop before anything is built while imperm templates are left.
        # Check for the right amount of objects and context mode.
        if len(bpy.context.selected_objects) == 0 or bpy.context.mode != 'OBJECT': return{'CANCELLED'}
        for obj in context.selected_objects:
            deselect_object_vertices(obj) # Deselect all vertices as preparation for the deletion of the valve orifice.
            # Delete nodes in areas around the valves to create valve orifices.
            create_valve_orifice(context, "Aortic")
            create_valve_orifice(context, "Mitral")
        return{'FINISHED'}

def create_valve_orifice(context, valve_mode): 
    """Create orifice in the geometry, where valve interface nodes will be inserted later"""
    # Dissolve vertices inside of a given area-object placed around the valve vertices.
    select_valve_vertices(context, valve_mode) 
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.dissolve_verts()
    bpy.ops.object.mode_set(mode='OBJECT')
    # Remove face remaining after dissolving vertices.
    translation, angles, stretch = get_valve_data(context, valve_mode)
    obj = bpy.context.active_object
    if obj.mode == 'EDIT': bpy.ops.object.mode_set() # Toggle to object mode.
    bpy.context.tool_settings.mesh_select_mode = (False, True, False)
    bm = transfer_data_to_mesh(obj)
    vertices_orifice = []
    # Select vertices of newly created face after dissolving.
    for f in bm.faces:
        f.select = False
        # Compute difference between center and translation vector and check if it is smaller than the smaller valve radius.
        if distance_vec(f.calc_center_median(), translation) < min(stretch[:2]) / 2: 
            for v in f.verts: vertices_orifice.append(v.index)
            f.select = True
    # Delete face in orifice.
    faces = [f for f in bm.faces if f.select]
    bmesh.ops.delete(bm, geom = faces, context = 'FACES_ONLY')
    bm.to_mesh(obj.data)
    bm.free()
    # Create vertex group containing orifice edge loop vertices.
    vg_orifice = obj.vertex_groups.new( name = f"{valve_mode}_orifice")
    vg_orifice.add( vertices_orifice, 1, 'ADD')
    # Remove troubling vertices(vertices with 2 neighbours) in (currently selected) orifice vertex group and smooth this edge loop.
    smooth_relax_edgeloop(obj, vg_orifice) 
    bpy.ops.object.mode_set(mode='OBJECT')
    # dissolve_verts() above always merges the dissolved region into an n-gon. Only the one closest to the
    # valve centre is deleted, so a second one survives whenever that region falls apart. Triangulate after
    # smooth_relax_edgeloop(), which deletes vertices with two neighbours and would otherwise see a different valence.
    triangulate_mesh_object(obj, quad_method='BEAUTY', source="create_valve_orifice")
    return True

def select_valve_vertices(context, valve_mode):
    """Select all vertices of a given valve"""
    if 'Valve_area' in [obj.name for obj in bpy.data.objects]: bpy.data.objects.remove(bpy.data.objects['Valve_area'], do_unlink=True) # Remove valve area object, if an object with the same name already exists.
    original_obj = bpy.context.active_object
    if valve_mode == "Mitral":   valve_area = copy_object(f'A{context.scene.approach}_MV_Hull', 'Valve_area')
    elif valve_mode == "Aortic": valve_area = copy_object(f'A{context.scene.approach}_AV_Hull', 'Valve_area')
    else: return False
    # Rescale, translate and rotate valve area.
    scale_rotate_translate_object(context, valve_area, valve_mode, ratio=1.025) 
    # Select all vertices in the valve area object.
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action="DESELECT")
    mesh=bmesh.from_edit_mesh(bpy.context.object.data)
    cut_obj_matrix = valve_area.matrix_world.inverted()
    mat = cut_obj_matrix @ original_obj.matrix_world         
    selected_verts = [v
        for v in mesh.verts
        if is_inside((mat @ v.co), valve_area)]  
    for v in selected_verts: 
        if v.co.z > -1: v.select = True 
    # Exclude vertice in lower basal edge loopa
    for group in bpy.context.active_object.vertex_groups:
        if group.name == "lower_basal_edge_loop":
            bpy.ops.object.vertex_group_set_active(group=group.name)
            bpy.ops.object.vertex_group_deselect()
            break
    # Remove vertices
    bpy.ops.object.mode_set(mode='OBJECT')
    bpy.data.objects.remove(bpy.data.objects[valve_area.name], do_unlink=True) # Remove valve area object.
    
def distance_vec(point1, point2) -> float:
    """Calculate distance between two nodes"""
    return math.sqrt((point2[0] - point1[0]) ** 2 +
                     (point2[1] - point1[1]) ** 2 +
                     (point2[2] - point1[2]) ** 2)

def is_inside(p, cut_obj):
    """Check if a point p is inside the object cut_obj"""
    result, point, normal, face = cut_obj.closest_point_on_mesh(p)
    if not result: return False
    p2 = point-p
    v = p2.dot(normal)
    return not (v < 0.0)

def get_valve_data(context, valve_mode):
    """ Return translation, angles and the stretch factors (x, y, z) of a valve.

    The stretch factors follow from the panel sizes (mm) and the template outline measured in the .blend,
    which raises TemplateError while imperm templates are left (valve_geometry.template_shapes)."""
    if valve_mode == "Aortic":
        translation = context.scene.translation_aortic
        angles = np.radians(context.scene.angle_aortic)
        stretch = av_stretch(context.scene.aortic_diameter)
    elif valve_mode == "Mitral":
        translation = context.scene.translation_mitral
        angles = np.radians(context.scene.angle_mitral)
        shape = template_shapes(bpy, context.scene.approach)["MV"]
        stretch = mv_stretch(context.scene.mitral_width, context.scene.mitral_depth, shape)
    elif valve_mode == "Front":
        pass
    elif valve_mode == "Back":
        pass

    else: return False, False, False
    return translation, angles, stretch
    
class MESH_OT_connect_valves(bpy.types.Operator):
    """Connect valve interface nodes with orifice for mitral and aortic valve"""
    bl_idname = 'heart.connect_valve'
    bl_label = 'Connect valve interface nodes with orifice for mitral and aortic valve.'
    def execute(self, context):
        if valve_template_shapes(self, context) is None: return {'CANCELLED'} # Stop before anything is built while imperm templates are left.
        connect_valve_orifice(context, "Aortic", valve_index = 4)
        connect_valve_orifice(context, "Mitral", valve_index = 4)
        return{'FINISHED'}

def connect_valve_orifice(context, valve_mode, valve_index):
    """Connect orifices around valves with surrounding mesh nodes"""
    obj = bpy.context.active_object
    build_valve_surface(context, obj, valve_mode = valve_mode, ratio = 1, valve_index = valve_index) # Create interface valve nodes.
    bpy.ops.object.mode_set(mode='EDIT') # Change selection mode in edit mode for brige loop operator.
    bpy.ops.mesh.bridge_edge_loops()
    bpy.ops.mesh.quads_convert_to_tris(quad_method='BEAUTY', ngon_method='BEAUTY') # Bridging leaves quads. Only the bridge ring is selected, so the valve disc stays untouched.
    bpy.ops.object.mode_set(mode='OBJECT')
    bpy.context.tool_settings.mesh_select_mode = (True, False, False)

def smooth_relax_edgeloop(obj, vg_orifice):
    """Relax selected edge loop such that vertices with only two edges get deleted before relaxation, because these vertices will create skew triangles, when using the bridge_edgeloop() command"""
    bpy.ops.object.mode_set(mode='EDIT') 
    bpy.context.tool_settings.mesh_select_mode = (True, False, False) # Activate edge mode in edit mode.
    i = 0 # Breakup-condition for while-loop to prevent infinite loops.
    while select_vertices_outside_of_edge_loop(obj) and i < 100: # Select vertices with only two neighbours. 100 is to prevent infinite loops.
        i = i + 1
        bpy.ops.object.mode_set(mode='OBJECT') # Update Mesh in Blender.
        bpy.ops.object.mode_set(mode='EDIT') 
        bpy.ops.mesh.delete(type='VERT') # Remove selected vertices.
        # Reselect vertices in orifice vertex group.
        bpy.ops.object.vertex_group_set_active(group=str(vg_orifice.name))
        bpy.ops.object.vertex_group_select()
    # Select vertices in vertex group of orifice vertices.
    bpy.ops.object.mode_set(mode='EDIT') 
    bpy.ops.object.vertex_group_set_active(group=str(vg_orifice.name))
    bpy.ops.object.vertex_group_select()
    bpy.ops.object.vertex_group_set_active(group=str('lower_basal_edge_loop'))
    bpy.ops.object.vertex_group_deselect()
    # Relax orifice loop to reduce spikes in transition to valve.
    bpy.ops.mesh.looptools_relax(input='selected', interpolation='linear', iterations='5', regular=True)
    bpy.context.tool_settings.mesh_select_mode = (True, False, False)

def select_vertices_outside_of_edge_loop(obj):
    """Select vertices in an edge loop with two or less neighbours"""
    # Transfer data into edit mode.
    me = obj.data
    bpy.ops.object.mode_set(mode='EDIT') 
    bm = bmesh.from_edit_mesh(me)
    # Initialize return type
    must_remove = False # No vertices needs to be removed.
    # Select vertices in edge loop with only two connecting vertices.
    for v in bm.verts:
        if len(get_neighbour_vertices(v)) <= 2 and v.select: 
            if vertex_in_vertex_group(obj, v, 'lower_basal_edge_loop'):
                v.select = False
                continue   
            v.select = True
            must_remove = True
        else: v.select = False
    bpy.ops.object.vertex_group_set_active(group="lower_basal_edge_loop")
    bpy.ops.object.vertex_group_deselect()
    # Return to object mode and update the mesh to the obeject.
    bm.select_flush_mode()
    me.update()
    bpy.ops.object.mode_set(mode='OBJECT') 
    return must_remove

def vertex_in_vertex_group(obj, v, vertex_group_name):
    """Check if a vertex v is in a given vertex groupof an object"""
    if "lower_basal_edge_loop" in obj.vertex_groups:
        for vg_v in [vert for vert in bpy.context.object.data.vertices if bpy.context.object.vertex_groups[vertex_group_name].index in [i.group for i in vert.groups]]:
            if vg_v.index == v.index: return True
    return False

def build_valve_surface(context, obj, valve_mode, ratio, valve_index):
    """Copy valve object(mitral/aortic), combine it with the active geometry and select only boundary vertices. Boundary_only allows to delete all vertices except the boundary edge loop on the ventricle side"""
    # Assign names for further operations:
    if valve_mode == "Aortic": 
        obj_name = f"A{context.scene.approach}_AV_Surface"
        vg_boundary = "AV_Boundary"   # Vertex group of the boundary of the valve depending on valve_mode (MV_Boundary/AV_Boundary):
        vg_orifice = "Aortic_orifice"
    elif valve_mode == "Mitral": 
        vg_boundary = "MV_Boundary"
        vg_orifice = "Mitral_orifice"
        if context.scene.approach == 3 or context.scene.approach == 4: obj_name = f"A{context.scene.approach}_MV_Surface" # A3 or A4.
        elif valve_index in range(5): # Interpolated mitral valve (A5).
            obj_name = f"A{context.scene.approach}_MV_{valve_index}"
        else: return False
    else: return False
    add_and_join_object(context, obj, obj_name, valve_mode, ratio) # Add valve object for the given valve type.
    # Select valve boundary and orifice vertices.
    deselect_object_vertices(obj)
    bpy.ops.object.mode_set(mode='EDIT') 
    bpy.ops.object.vertex_group_set_active(group=str(vg_boundary))
    bpy.ops.object.vertex_group_select()
    bpy.ops.object.vertex_group_set_active(group=str(vg_orifice))
    bpy.ops.object.vertex_group_select()
    bpy.ops.object.mode_set(mode='OBJECT') 

"""class MESH_OT_create_basal(bpy.types.Operator):
    bl_idname = 'heart.create_basal'
    bl_label = 'Create basal region of ventricle using the position and angles of the heart valves.'
    def execute(self, context):
        if not context.selected_objects:
            cons_print("No elements selected.")
            return False
        selected_objects = context.selected_objects
        for obj in selected_objects:
            if not mesh_create_basal(context, [obj]): return{'CANCELLED'}
        return{'FINISHED'} """

class MESH_OT_create_basal(bpy.types.Operator):
    """Create basal region of ventricle using the position and angles of the heart valves"""
    bl_idname = 'heart.create_basal'
    bl_label = 'Create basal region of ventricle using the position and angles of the heart valves.'
    def execute(self, context):
        if valve_template_shapes(self, context) is None: return {'CANCELLED'} # Stop before anything is built while imperm templates are left.
        try:
            if not mesh_create_basal(context): return{'CANCELLED'}
        except PipelineError as err: return report_error(self, err)
        return{'FINISHED'} 

"""def mesh_create_basal(context, selected_objects):
    if len(selected_objects) == 1:
        #bpy.types.Scene.reference_object_name = selected_objects[0].name
        context.scene.reference_object_name = selected_objects[0].name
    else:
        cons_print(f"Currently does not work :(")
        return False
    #reference_copy = copy_object(bpy.types.Scene.reference_object_name, 'basal_region')
    reference_copy = copy_object(selected_objects[0].name, 'basal_region')
    # Deselect objects.
    for obj in selected_objects: obj.select_set(False)
    # Operations to create basal region of the ventricle.
    basal_regions = create_basal_region_for_object(context, reference_copy)
    if not basal_regions: 
        cons_print(f"Error during the creation of the basal regions.")
        return False # If an error ocurred during creation of basal region, dont continue.
    # Cleanup.
    # Reselect objects to state previous to this operation and deselect (and hide for performance) created objects.
    for obj in selected_objects: obj.select_set(True)
    for basal in basal_regions:  
        basal.select_set(False)
        basal.hide_set(True)
    # Remove old basal region objects.
    if context.scene.approach == 5: bpy.data.objects.remove(bpy.data.objects["basal_ref"], do_unlink=True)
    bpy.data.objects.remove(bpy.data.objects["basal_region"], do_unlink=True)
    bpy.data.objects.remove(bpy.data.objects["basal_region_poisson"], do_unlink=True)
    return basal_regions"""

def mesh_create_basal(context):
    """Create basal region"""
    cons_print("Create basal regions for selected ventricles...")
    # Read selected objects.
    if not context.selected_objects:
        cons_print("No elements selected.")
        return False
    selected_objects = context.selected_objects
    # Find object with mean volume and create a copy of it as a reference object to create the reference basal region from.
    reference_copy = copy_object(context.scene.reference_object_name, 'basal_region')
    # Deselect objects.
    for obj in selected_objects: obj.select_set(False)
    # Operations to create basal region of the ventricle.
    basal_regions = create_basal_region_for_object(context, reference_copy)
    if not basal_regions: 
        cons_print(f"Error during the creation of the basal regions.")
        return False # If an error ocurred during creation of basal region, dont continue.
    # Cleanup.
    # Reselect objects to state previous to this operation and deselect (and hide for performance) created objects.
    for obj in selected_objects: obj.select_set(True)
    for basal in basal_regions:  
        basal.select_set(False)
        basal.hide_set(True)
    # Remove old basal region objects.
    if context.scene.approach == 5: bpy.data.objects.remove(bpy.data.objects["basal_ref"], do_unlink=True)
    bpy.data.objects.remove(bpy.data.objects["basal_region"], do_unlink=True)
    bpy.data.objects.remove(bpy.data.objects["basal_region_poisson"], do_unlink=True)
    return basal_regions


def find_reference_ventricle_max(objects): 
    """Find reference object with the largest volume and return its name"""
    max_volume = -float('inf')
    reference_name = ""
    for obj in objects:  
        bm = transfer_data_to_mesh(obj)
        volume = abs(bm.calc_volume(signed=True))  # abs() -> robust gegen invertierte Normalen.
        bm.free()
        if volume > max_volume:
            max_volume = volume
            reference_name = obj.name
    return reference_name


def find_reference_ventricle_mean(objects): 
    """Find reference object with mean volume and return its name"""
    volumes = []
    for obj in objects: 
        bm = transfer_data_to_mesh(obj)
        volumes.append(bm.calc_volume(signed=True))
        bm.free()
    mean_volume = sum(volumes) / len(volumes)
    diff_to_mean = 2 * max(volumes)
    reference_name = ""
    for counter, obj in enumerate(objects):  
        if abs(volumes[counter] - mean_volume) < diff_to_mean: 
            diff_to_mean = abs(volumes[counter] - mean_volume)
            reference_name = obj.name
    return reference_name

def create_basal_region_for_object(context, reference_copy):
    """Create basal part for a given ventricle"""
    for obj in context.selected_objects: obj.select_set(False) # Deselect all objects.
    # Remove basal region of reference object.
    bpy.context.view_layer.objects.active = reference_copy
    deselect_object_vertices(reference_copy)
    # Add valve and support structure boundary nodes.
    aortic_min, mitral_min = build_both_valves(context, reference_copy, ratio= 1) # Valves have a annuli ratio of 1.
    aortic_min_up, mitral_min_up, aortic_min_down, mitral_min_down = build_support_structure(context, reference_copy, ratio=1.1) # Support structure for the valves have a annulie ratio of 1.1 and 1/1.1.
    # Compute height plane   
    context.scene.min_valves = np.amin([aortic_min, mitral_min, aortic_min_up, mitral_min_up, aortic_min_down, mitral_min_down]) # Compute minimal valve value for the position of the cutting plane.
    if not compute_height_plane(context): return False # Compute height plane for the removal of the apical region.
    # Poisson with remeshing and triangulation.
    poisson_basal = create_poisson_from_object_pointcloud(context, reference_copy)
    # Compute voxel_size for remesh and merge dependent of the smallest valve size. Reduced for approach 5.
    mitral_x, mitral_y, _ = get_valve_data(context, "Mitral")[2]
    aortic_s = get_valve_data(context, "Aortic")[2][0]
    if context.scene.approach == 5: voxel_size = min(aortic_s, mitral_x, mitral_y) / 6 
    else: voxel_size = min(aortic_s, mitral_x, mitral_y) / 4 
    apply_voxel_remesh(voxel_size) # Apply Remesh for better mesh quality (remove small mesh elements with high cell skewness).
    # Triangulate remesh.
    bpy.ops.object.modifier_add(type='TRIANGULATE')
    bpy.ops.object.modifier_apply(modifier="Triangulate")
    merge_vertices(voxel_size) # Merge vertices close to each other.
    # Remove apical regions.
    remove_apical_region(context, poisson_basal)
    # Remove nodes in valve areas, insert of interface nodes and smooth the basal region.
    create_valve_orifice(context, "Aortic")
    create_valve_orifice(context, "Mitral")
    basal_regions = insert_valves_into_basal(context, poisson_basal) # Create exact inputs for the valve boundaries and connect it with the remaining basal region.
    for basal in basal_regions: basal.select_set(False)
    for basal in basal_regions: smooth_basal_region(context, basal, voxel_size) # Smooth basal region nodes excluding valves and lower edge loop.
    return basal_regions

def compute_height_plane(context): 
    """Compute height of the plane used to cut off the apical region from the basal region of the reference geometry"""
    if context.scene.min_valves <= context.scene.remove_basal_threshold: # The apical region extends over the basal region.
        cons_print(f"Error: Valves ({context.scene.min_valves}) lie beneath the highest point of the ventricle({context.scene.remove_basal_threshold}). Try a different setup for valve position or dissolve loops.")
        return False
    elif context.scene.min_valves < 1.025 * context.scene.remove_basal_threshold: # Basal and apical region lie very close to one another. This could lead to large kinks in the geometry.
        cons_print("Info: The basal and apical region are very close to one another. The geometry may contain large kinks especially in the connection between those regions. Try a higher dissolve loop number or higher z-value for the input valves.")
    else: pass # Basal and apical region have enough distance.
    context.scene.height_plane = (context.scene.remove_basal_threshold + context.scene.min_valves) / 2 # Choose z-value between lowest valve vertex and highest basal vertex.
    return True

def apply_voxel_remesh(voxel_size):
    """Apply remesh modifier with given depth to currently active object"""
    bpy.ops.object.modifier_add(type='REMESH')
    bpy.context.object.modifiers["Remesh"].mode = 'VOXEL'
    bpy.context.object.modifiers["Remesh"].voxel_size = voxel_size
    bpy.context.object.modifiers["Remesh"].adaptivity = 0
    bpy.context.object.modifiers["Remesh"].use_smooth_shade = False
    bpy.ops.object.modifier_apply(modifier="Remesh")

def merge_vertices(voxel_size):
    """Merge all vertices dependent on voxel size to eliminate vertices close to each other and thus reducing skewness in certain areas"""
    bpy.ops.object.mode_set(mode='EDIT') 
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.mesh.remove_doubles(threshold=voxel_size / 2, use_sharp_edge_from_normals=False, use_unselected=True)
    bpy.ops.object.mode_set(mode='OBJECT')

def remove_apical_region(context, obj):
    """Remove the apical ventricle region from the geometry to create solely the basal region used for all timeframes"""
    # Find vertices to delete.
    deselect_object_vertices(obj)
    bm = transfer_data_to_mesh(obj)
    for v in bm.verts:
        vertice_coords = obj.matrix_world @ v.co # Transfer to global coordinates.
        if vertice_coords[2] < context.scene.height_plane: v.select = True # Only vertices below threshold (height-plane) shall be deleted.
        else:  v.select = False
    bm.to_mesh(obj.data) # Transfer selection to object.
    bm.free()
    # Remove selected vertices.
    bpy.ops.object.mode_set(mode='EDIT') 
    bpy.ops.mesh.delete_edgeloop()
    bpy.ops.object.mode_set(mode='OBJECT')
    # Save bottom edge loop to be selected again later on.
    bm = transfer_data_to_mesh(obj)
    marked_verts = [v.index for v in bm.verts if v.select] # Saved selected vertices.
    bm.free()
    # Create vertex group for lower basal edge loop and add selected vertices to it.
    vg_lower_basal = "lower_basal_edge_loop"
    vg_orifice = obj.vertex_groups.new( name = vg_lower_basal)
    vg_orifice.add(marked_verts, 1, 'ADD' )
    # Remove remaining face created during delete_edgeloop() to create the orifice.
    bpy.ops.object.mode_set(mode='EDIT') 
    bpy.ops.mesh.delete(type='FACE') 
    # Select vertex group.
    bpy.ops.object.vertex_group_set_active(group=str(vg_lower_basal))
    bpy.ops.object.vertex_group_select()
    # Relax and flatten lower edge loop.   
    bpy.ops.mesh.looptools_relax(input='selected', interpolation='linear', iterations='1', regular=True) # Reduce spikes on the cutting edge loop.
    bpy.ops.mesh.looptools_flatten(influence=100, lock_x=False, lock_y=False, lock_z=False, plane='best_fit', restriction='none')
    # delete_edgeloop() above merges the neighbouring faces into an n-gon. Built once for all frames, so BEAUTY.
    triangulate_mesh_object(obj, quad_method='BEAUTY', source="remove_apical_region")

def insert_valves_into_basal(context, poisson_basal): 
    """Insert valve geometry into geometry and connect it to orifice"""
    connect_valve_orifice(context, "Aortic", 0) # Insert aortic valve disk into basal region. 
    poisson_basal.select_set(False)
    basal_regions = []
    # Porous mitral valve.
    if context.scene.approach == 3 or context.scene.approach == 4: 
        # Copy basal region.
        bpy.ops.object.mode_set(mode='OBJECT')
        curr_basal = copy_object(poisson_basal.name, f"basal_0")
        curr_basal.select_set(True)
        bpy.context.view_layer.objects.active = curr_basal
        # Connect basal region to valve (Only one basal region necessary for porous medium).
        connect_valve_orifice(context, "Mitral", valve_index = 0) 
        basal_regions.append(curr_basal)
    # Interpolated mitral valve.
    elif context.scene.approach == 5:
        # Create reference basal region to derive node-connectivity in the valve orifice region from.
        bpy.ops.object.mode_set(mode='OBJECT')
        curr_basal = copy_object(poisson_basal.name, f"basal_ref")
        curr_basal.select_set(True)
        bpy.context.view_layer.objects.active = curr_basal
        deselect_object_vertices(curr_basal)
        bpy.ops.object.mode_set(mode='EDIT')
        # Connect basal region to valve.
        edges_reference = connect_valve_orifice_reference(context, "Mitral", valve_index = 1) 
        for i in range(5): # Use reference connection for the other basal regions.
            # Copy basal region and prepare it for mitral valve insertion.
            bpy.ops.object.mode_set(mode='OBJECT')
            curr_basal = copy_object(poisson_basal.name, f"basal_{i}")
            curr_basal.select_set(True) 
            bpy.context.view_layer.objects.active = curr_basal
            deselect_object_vertices(curr_basal)
            bpy.ops.object.mode_set(mode='EDIT')
            # Connect basal region to valve.
            connect_valve_orifice_from_reference(context, "Mitral", valve_index = i, edges_reference = edges_reference) 
            basal_regions.append(curr_basal)
    else: return False
    return basal_regions

def connect_valve_orifice_reference(context, valve_mode, valve_index): 
    """Connect orifices around valves with surrounding mesh nodes"""
    obj = bpy.context.active_object
    build_valve_surface(context, obj, valve_mode = valve_mode, ratio = 1, valve_index = valve_index) # Create valve interface nodes.
    bpy.ops.object.mode_set(mode='EDIT') # Change selection mode in edit mode for brige loop operator.
    selected_edges_before_indices, selected_edges_before_verts = get_selected_edges(obj)
    bpy.ops.mesh.looptools_bridge(cubic_strength=1, interpolation='linear', loft=False, loft_loop=False, min_width=100, mode='shortest', remove_faces=False, reverse=False, segments=1, twist=0)
    bpy.ops.mesh.quads_convert_to_tris(quad_method='BEAUTY', ngon_method='BEAUTY')
    selected_edges_after_indices, selected_edges_after_verts = get_selected_edges(obj)
    # Change to object mode 
    bpy.ops.object.mode_set(mode='OBJECT')
    bpy.context.tool_settings.mesh_select_mode = (True, False, False)
    # Save newly created edges
    new_edges = []
    new_edges_vert_indices = []
    for counter, e in enumerate(selected_edges_after_indices):
        if e not in selected_edges_before_indices:
            new_edges.append(e)
            new_edges_vert_indices.append(selected_edges_after_verts[counter])
        
    bpy.ops.object.mode_set(mode='OBJECT') 
    obj.select_set(False)
    return new_edges_vert_indices

def connect_valve_orifice_from_reference(context, valve_mode, valve_index, edges_reference): 
    """Connect the valve interface nodes with the valve orifice nodes from reference"""
    obj = bpy.context.active_object
    # Create exact valve nodes.
    build_valve_surface(context, obj, valve_mode = valve_mode, ratio = 1, valve_index = valve_index)
    bridge_edges_ventricle(obj, edges_reference)
    
def smooth_basal_region(context, basal, voxel_size):
    """Smooth basal region"""
    a34 = context.scene.approach == 3 or context.scene.approach == 4
    if a34: close_valve_gap(basal) # Approach 5 leaves the hole to the edge_face_add of Connect.
    # Set current basal region active and go into edit mode.
    basal.select_set(True)
    bpy.context.view_layer.objects.active = basal
    select_only_inner_basal_vertices()
    bpy.ops.object.mode_set(mode='EDIT')
    # Merge close nodes and smooth them.
    if a34: bpy.ops.mesh.remove_doubles(threshold= voxel_size * 0.8, use_sharp_edge_from_normals=False, use_unselected=False) # Don't remove for approach 5
    bpy.ops.mesh.vertices_smooth(factor=0.75, repeat=10)
    # Select valve orifice edge loops for a better smoothing transition between valves and basal region.
    bpy.ops.object.vertex_group_set_active(group=str("Aortic_orifice"))
    bpy.ops.object.vertex_group_select()
    bpy.ops.object.vertex_group_set_active(group=str("Mitral_orifice"))
    bpy.ops.object.vertex_group_select()
    bpy.ops.object.vertex_group_set_active(group=str("lower_basal_edge_loop"))
    bpy.ops.object.vertex_group_deselect()
    # Smooth again with orifice selected.
    if a34: bpy.ops.mesh.remove_doubles(threshold=voxel_size * 0.9, use_sharp_edge_from_normals=False, use_unselected=False) # Don't remove for approach 5
    bpy.ops.mesh.vertices_smooth(factor=0.75, repeat=20)     
    # Relax lower orifice edge loop.
    bpy.ops.mesh.select_all(action="DESELECT")
    bpy.ops.object.vertex_group_set_active(group=str("lower_basal_edge_loop"))
    bpy.ops.object.vertex_group_select()
    bpy.ops.mesh.looptools_relax(input='selected', interpolation='linear', iterations='5', regular=True)
    # Smooth inner vertices in an iterative process, removing small cells in the process.
    select_only_inner_basal_vertices()
    bpy.ops.object.mode_set(mode='EDIT')
    smooth_basal_iterations = 5
    for i in range(smooth_basal_iterations + (1 if a34 else 0)): # Approaches 3 and 4 thin the lower edge loop of the smoothed region and smooth once more.
        if i == smooth_basal_iterations:
            thin_lower_basal_edge_loop(basal)
            bpy.ops.object.mode_set(mode='EDIT')
            bpy.ops.mesh.select_all(action="DESELECT")
            bpy.ops.object.vertex_group_set_active(group=str("lower_basal_edge_loop"))
            bpy.ops.object.vertex_group_select()
            bpy.ops.mesh.looptools_relax(input='selected', interpolation='linear', iterations='5', regular=True)
            select_only_inner_basal_vertices()
            bpy.ops.object.mode_set(mode='EDIT')
        if a34: bpy.ops.mesh.remove_doubles(threshold= voxel_size, use_sharp_edge_from_normals=False, use_unselected=False) # Don't remove for approach 5
        bpy.ops.mesh.vertices_smooth(factor=0.5, repeat=10)
    bpy.ops.object.mode_set(mode='OBJECT') 
    basal.select_set(False)

def close_valve_gap(basal):
    """Fill the hole left between the aortic and the mitral valve, so that only the lower basal edge loop stays open.

    The hole appears when the mitral opening cuts into the aortic one. A hole whose rim leaves the valves and
    their orifices points to a bigger fault, so the step stops instead of patching it.
    """
    bpy.ops.object.mode_set(mode='OBJECT') 
    bm = transfer_data_to_mesh(basal)
    rim = vertex_group_mask(basal, bm, ("lower_basal_edge_loop",))
    allowed = vertex_group_mask(basal, bm, ("AV", "MV", "Aortic_orifice", "Mitral_orifice"))
    open_edges = lambda: [e for e in bm.edges if e.is_boundary and not (rim[e.verts[0].index] and rim[e.verts[1].index])]
    gap = open_edges()
    between = bool(gap) and all(allowed[v.index] for e in gap for v in e.verts)
    if between:
        new_faces = bmesh.ops.holes_fill(bm, edges=gap, sides=0)["faces"]
        bmesh.ops.triangulate(bm, faces=new_faces, quad_method='BEAUTY', ngon_method='BEAUTY') # Built once for all frames, so BEAUTY.
        gap = open_edges()
        if not gap:
            bm.to_mesh(basal.data)
            basal.data.update()
    if gap:
        z = [(basal.matrix_world @ v.co)[2] for e in gap for v in e.verts]
        bm.free()
        where = "between the valves that cannot be closed" if between else "besides the lower edge loop, and not only between the valves"
        raise PipelineError(f"Create basal region: '{basal.name}' has {len(gap)} open edges at a height of {min(z):.1f} to "
                            f"{max(z):.1f} mm {where}. Check the position and size of the valves, then press 'Quick reset'.")
    bm.free()

def thin_lower_basal_edge_loop(basal):
    """Dissolve evenly spread nodes of the lower basal edge loop until their spacing is about h.

    h is the median edge length of the basal region without the edges at valve nodes and at the loop itself;
    Connect builds the band with the same spacing. Never two neighbours and never a node next to a valve node.
    """
    bpy.ops.object.mode_set(mode='OBJECT') 
    bm = transfer_data_to_mesh(basal)
    bm.verts.ensure_lookup_table()
    rim = vertex_group_mask(basal, bm, ("lower_basal_edge_loop",))
    valves = vertex_group_mask(basal, bm, ("AV", "MV"))
    loop = boundary_loop(bm, rim)
    if loop is None:
        bm.free()
        raise PipelineError(f"Create basal region: the lower edge loop of '{basal.name}' is not one closed loop. Check the "
                            "position and size of the valves, then press 'Quick reset'.")
    co = np.array([v.co[:] for v in bm.verts])
    h = median_edge_length(co, mesh_edges(bm), valves | rim)
    perimeter = np.linalg.norm(co[loop] - co[np.roll(loop, 1)], axis=1).sum()
    n = len(loop)
    m = n - max((n + 1) // 2, round(perimeter / h)) # Nodes to dissolve; at most every second one.
    pick = [bm.verts[i] for i in loop[np.floor((np.arange(max(m, 0)) + 0.5) * n / max(m, 1)).astype(int)]]
    pick = [v for v in pick if not any(valves[e.other_vert(v).index] for e in v.link_edges)]
    if pick:
        bmesh.ops.dissolve_verts(bm, verts=pick)
        bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3], quad_method='BEAUTY', ngon_method='BEAUTY')
    bm.to_mesh(basal.data)
    bm.free()
    basal.data.update()
    cons_print(f"Lower edge loop: {n} -> {n - len(pick)} nodes for an edge length of {h:.2f} mm.")

def select_only_inner_basal_vertices():
    """Select all vertices in basal region except valve regions including the orifice edge loop and lower orifice loop"""
    bpy.ops.object.mode_set(mode='EDIT') 
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.object.vertex_group_set_active(group=str("lower_basal_edge_loop"))
    bpy.ops.object.vertex_group_deselect()
    bpy.ops.object.vertex_group_set_active(group=str("AV"))
    bpy.ops.object.vertex_group_deselect()
    bpy.ops.object.vertex_group_set_active(group=str("MV"))
    bpy.ops.object.vertex_group_deselect()
    bpy.ops.object.mode_set(mode='OBJECT') 

class MESH_OT_connect_apical_and_basal(bpy.types.Operator):
    """Connect apical and basal region of ventricle"""
    bl_idname = 'heart.connect_apical_and_basal'
    bl_label = 'Connect apical and basal region of ventricle.'
    def execute(self, context):
        notes = []
        try:
            if not mesh_connect_apical_and_basal(context, notes): return {'CANCELLED'}
        except PipelineError as err: return report_error(self, err)
        for note in notes: self.report({'WARNING'}, note)
        return {'FINISHED'}
        
def mesh_connect_apical_and_basal(context, notes=None):
    """Connect apical and basal region of ventricle; warnings for the user are appended to the list notes"""
    cons_print("Connecting apical and basal regions...")
    selected_objects = context.selected_objects
    if not selected_objects:
        cons_print("No elements selected.")
        return False
    # Initialize names for basal regions.
    if context.scene.approach == 5: names = ["basal_0", "basal_1", "basal_2", "basal_3", "basal_4"]
    else: names = ["basal_0"]
    basal_regions = []
    # Set up basal regions so that the lower edge loop is selected.
    for name in names:
        if not name in bpy.data.objects: # Check if all necessary basal regions are present.
            cons_print(f"Missing following basal region: {name}")
            return False       
        else:  
            curr_basal = bpy.data.objects[name]
            basal_regions.append(curr_basal) # Add object to list of basal regions.
            # Unhide current basal region and use it as active object.
            curr_basal.hide_set(False)
            curr_basal.select_set(True)
            bpy.context.view_layer.objects.active = curr_basal
            # Select only lower basal edge loop vertex group.
            deselect_object_vertices(curr_basal)
            bpy.ops.object.mode_set(mode='EDIT')
            bpy.ops.object.vertex_group_set_active(group=str("lower_basal_edge_loop"))
            bpy.ops.object.vertex_group_select()
            bpy.ops.object.mode_set(mode='OBJECT')
            # Hide current basal region to improve solution speed as Blender does not need to render all objects at the same time.
            curr_basal.select_set(False)
            curr_basal.hide_set(True)
    a34 = context.scene.approach != 5 # Approaches 3 and 4 build the band, smooth and remesh it.
    def warn(text): # Into the console, and with Quick reconstruction into its notes.
        cons_print(text)
        if notes is not None: notes.append(text)
    if not a34:
        # Create initial connection using a reference copy.
        reference = copy_object(context.scene.reference_object_name, "reference")
        if not combine_apical_and_basal_region(context, basal_regions, reference, selected_objects): return False
    else:
        if not gmsh_loads(): # Before the first frame is changed.
            raise PipelineError("Connect: the Python package 'gmsh' is missing or does not load. Install it in Blender's "
                                "Python like the other packages (README, installation) and restart Blender.")
        if not REMESH_SCRIPT.exists():
            raise PipelineError(f"Connect: the file '{REMESH_SCRIPT.name}' is missing next to the add-on. Install it "
                                "like the other files of the add-on (README, installation).")
        check_uebergang_rims(context, basal_regions[0], selected_objects) # Before the first frame is changed.
        reference = copy_object(context.scene.reference_object_name, "reference")
        warning = combine_with_band(context, basal_regions[0], reference, selected_objects)
        if warning: warn(warning)
    cleanup_basal_region(context) # Cleanup: Delete basal regions.
    # All frames must be closed and share one topology.
    bpy.ops.object.select_all(action='DESELECT')
    for obj in selected_objects: obj.select_set(True)
    bpy.context.view_layer.objects.active = selected_objects[0]
    error = check_node_connectivity(context)
    if error: raise PipelineError(f"Connect: {error} Press 'Quick reset'. {RETRY_TIP}")
    folded = folded_frames(selected_objects) if a34 else []
    if folded:
        warn(f"Connect: the surface folds over in {len(folded)} of {len(selected_objects)} frames (folded edges: "
             f"{', '.join(folded)}). Such a mesh can intersect itself; check it before a simulation, for example with "
             f"the aortic valve further inside the cut edge.")
    bpy.ops.object.select_all(action='DESELECT') # As before: later steps such as add_aorta() must not transform the frames.
    return True

def check_uebergang_rims(context, basal, frames):
    """Stop before any frame is changed unless the band can be built between the rims of every frame.

    The lower basal edge loop and each upper apical edge loop must be one closed loop, star-shaped about the long
    axis of the band, and the lower basal edge loop must lie above the upper apical one at every angle.
    """
    def rim(obj, group):
        bm = transfer_data_to_mesh(obj)
        loop = boundary_loop(bm, vertex_group_mask(obj, bm, (group,)))
        co = np.array([obj.matrix_world @ v.co for v in bm.verts])
        bm.free()
        if loop is None: raise PipelineError(f"Connect: the edge loop '{group}' of '{obj.name}' is not one closed loop. {RETRY_TIP}")
        return co[loop]
    lower = rim(basal, "lower_basal_edge_loop")
    c = rim(bpy.data.objects[context.scene.reference_object_name], "upper_apical_edge_loop")[:, :2].mean(0) # The long axis of the band.
    if not star_shaped(lower, c):
        raise PipelineError(f"Connect: the edge loop 'lower_basal_edge_loop' of '{basal.name}' does not go once around the "
                            f"long axis without turning back. {RETRY_TIP}")
    for obj in frames:
        upper = rim(obj, "upper_apical_edge_loop")
        if not star_shaped(upper, c):
            raise PipelineError(f"Connect: the edge loop 'upper_apical_edge_loop' of '{obj.name}' does not go once around "
                                f"the long axis without turning back. {RETRY_TIP}")
        th = np.concatenate([loop_angles(upper, c), loop_angles(lower, c)]) # Both rims are linear between these angles.
        if np.any(rim_at(lower, c, th)[:, 2] <= rim_at(upper, c, th)[:, 2]):
            raise PipelineError(f"Connect: the edge loop 'lower_basal_edge_loop' does not lie above the edge loop "
                                f"'upper_apical_edge_loop' of '{obj.name}' at every angle. {RETRY_TIP}")

def combine_with_band(context, basal, reference, frames):
    """Approaches 3 and 4: join every frame with the basal region, fill the Übergang with the band built once on the
    reference, smooth it and even out the triangles. Return the warning of remesh_uebergang or None."""
    for obj in frames:
        obj.select_set(False)
        obj.hide_set(True)
    reference.select_set(False)
    wm = context.window_manager
    wm.progress_begin(0, len(frames) + 1) # Blender does not respond meanwhile; the mouse pointer counts up to 9999.
    try:
        band = build_band(reference, prepare_geometry_for_bridging(reference, basal))
        bpy.data.objects.remove(reference, do_unlink=True)
        for k, obj in enumerate(frames, 1):
            wm.progress_update(k - 1)
            cons_print(f"Connect: smoothing the Übergang of '{obj.name}' ({k} of {len(frames)})...")
            n_apical = prepare_geometry_for_bridging(obj, basal)
            apply_band(obj, band)
            smooth_uebergang(context, obj, n_apical)
            obj.hide_set(True)
        wm.progress_update(len(frames))
        return remesh_uebergang(context, frames, n_apical)
    finally:
        wm.progress_end()
        for obj in frames: obj.hide_set(False)

# A new node of the band: the point at weight cut_w between the nodes cut_a and cut_b of the edge loop at the cut, the
# same on the lower edge loop, mixed by the row height t (0 at the cut, 1 at the lower edge loop).
BandNode = namedtuple("BandNode", "cut_a cut_b cut_w lower_a lower_b lower_w t")

def build_band(obj, n_apical):
    """Plan the band between the upper apical and the lower basal edge loop of the reference.

    Rows of about h*sqrt(3)/2 and loops with a node spacing of about h, matched by the angle about the long axis
    and joined like a zipper. Every new node is a fixed blend of two nodes of each rim, so every frame replays the
    same nodes and triangles and all frames keep one topology.
    """
    bm = transfer_data_to_mesh(obj)
    co = np.array([v.co[:] for v in bm.verts])
    cut_loop = boundary_loop(bm, vertex_group_mask(obj, bm, ("upper_apical_edge_loop",)))
    lower_loop = boundary_loop(bm, vertex_group_mask(obj, bm, ("lower_basal_edge_loop",)))
    excluded = vertex_group_mask(obj, bm, ("AV", "MV", "lower_basal_edge_loop"))
    excluded[:n_apical] = True # h comes from the basal region only.
    h = median_edge_length(co, mesh_edges(bm), excluded)
    bm.free()
    axis_xy = co[cut_loop, :2].mean(0)
    dense = np.linspace(-np.pi, np.pi, 2049)[:-1]
    cut_dense, lower_dense = rim_at(co[cut_loop], axis_xy, dense), rim_at(co[lower_loop], axis_xy, dense)
    height = np.median(np.linalg.norm(lower_dense - cut_dense, axis=1))
    rows = max(1, round(height / (h * np.sqrt(3) / 2)))
    n0 = len(co)
    loops = [(cut_loop, loop_angles(co[cut_loop], axis_xy))]
    verts = [] # One BandNode per new node.
    for j in range(1, rows):
        t = j / rows
        row = (1 - t) * cut_dense + t * lower_dense
        arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.roll(row, -1, 0) - row, axis=1))])
        n = max(3, round(arc[-1] / h))
        angles = np.interp(np.arange(n) * arc[-1] / n, arc, np.concatenate([dense, [np.pi]])) # Equal arc length.
        ca, cb, cw = rim_blend(co[cut_loop], axis_xy, angles)
        la, lb, lw = rim_blend(co[lower_loop], axis_xy, angles)
        verts += [BandNode(cut_loop[ca[i]], cut_loop[cb[i]], cw[i], lower_loop[la[i]], lower_loop[lb[i]], lw[i], t)
                  for i in range(n)]
        loops.append((np.arange(n0 + len(verts) - n, n0 + len(verts)), angles))
    loops.append((lower_loop, loop_angles(co[lower_loop], axis_xy)))
    faces = []
    for (lo, tl), (up, tu) in zip(loops[:-1], loops[1:]):
        ol, ou = np.argsort(tl), np.argsort(tu)
        lo, tl, up, tu = lo[ol], tl[ol], up[ou], tu[ou]
        tl2, tu2 = np.concatenate([tl, tl + 2 * np.pi]), np.concatenate([tu, tu + 2 * np.pi])
        i = j = 0
        nl, nu = len(lo), len(up)
        while i < nl or j < nu: # Zipper: advance on the side whose next node comes first around the axis.
            if j >= nu or (i < nl and tl2[i + 1] <= tu2[j + 1]):
                faces.append((lo[i % nl], lo[(i + 1) % nl], up[j % nu]))
                i += 1
            else:
                faces.append((lo[i % nl], up[(j + 1) % nu], up[j % nu]))
                j += 1
    cons_print(f"Connect: band of {rows} rows with an edge length of {h:.2f} mm, {len(verts)} new nodes and {len(faces)} triangles per frame.")
    return verts, faces

def apply_band(obj, band):
    """Add the nodes and triangles of the band to a frame joined with the basal region"""
    verts, faces = band
    bm = transfer_data_to_mesh(obj)
    co = np.array([v.co[:] for v in bm.verts])
    for p in verts:
        bm.verts.new((1 - p.t) * ((1 - p.cut_w) * co[p.cut_a] + p.cut_w * co[p.cut_b])
                     + p.t * ((1 - p.lower_w) * co[p.lower_a] + p.lower_w * co[p.lower_b]))
    bm.verts.ensure_lookup_table()
    for f in faces: bm.faces.new([bm.verts[i] for i in f])
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()

def combine_apical_and_basal_region(context, basal_regions, reference, selected_objects):
    """Combine the two regions by copying and joining the basal region for each ventricle and connecting the orifice edge loops between these newly joined objects"""
    # Deselect (and hide) all objects.
    for obj in selected_objects: 
        obj.select_set(False)  
        obj.hide_set(True)
    reference.select_set(False)
    ## Apply connecting operation for reference and save connecting edges used in the connection.
    prepare_geometry_for_bridging(reference, basal_regions[0]) # Prepare geometry for bridging by removing the original basal region and replacing it with the reconstructed basal region.
    edge_indices_bridge = bridge_edges_reference(context, reference) # Create initial connection between the upper apical and lower basal edge loop.
    inset_faces_smooth(context) # Refine connection by separating long connection faces into more uniformly sized faces.
    edge_indices_triangulate = triangulate_connection(True, reference, ref_edge_indices=[]) # Triangulate connection faces saving newly created edges.
    bpy.data.objects.remove(reference, do_unlink=True) # Cleanup: Remove reference object.
    # Compute the frame of the end diastole. Necessary for interpolated mitral valve.
    frame_EDV = round(context.scene.time_diastole / context.scene.time_rr *  context.scene.frames_ventricle) 
    # Compute volume list for computation of the intensity of smoothing of the connection between basal and apical region.
    volumelist = compute_volumes(selected_objects, False)
    if volumelist.index(min(volumelist)) > volumelist.index(max(volumelist)) or volumelist.index(min(volumelist)) != 0: cons_print(f"Warning: Ventricles not sorted.") # If list is not sorted
    ## Apply connecting-operation for remaining ventricle geometries.
    for counter, obj in enumerate(selected_objects):
        basal = basal_regions[get_valve_state_index(context, counter, frame_EDV)] # Choose basal region.
        # Apply connecting operation from reference.
        prepare_geometry_for_bridging(obj, basal) 
        bridge_edges_ventricle(obj, edge_indices_bridge)
        inset_faces_smooth(context)
        # Remove faces before triangulation.
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.select_more()
        bpy.ops.mesh.delete(type='ONLY_FACE') 
        bpy.ops.object.mode_set(mode='OBJECT')
        # Triangulate mesh.
        triangulate_connection(False, obj, edge_indices_triangulate)        
        # Add faces onto triangulation.
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.select_all(action='SELECT')
        bpy.ops.mesh.edge_face_add()
        bpy.ops.object.mode_set(mode='OBJECT')
        # edge_face_add() fills every face-less edge cycle in the whole mesh, so a cycle with more than
        # three edges becomes an n-gon. Runs once per frame, so FIXED.
        triangulate_mesh_object(obj, quad_method='FIXED', source="combine_apical_and_basal_region")
        # Smooth connection dependent on which geometry is smoothed.
        smoothing_iter_factor = compute_smoothing_iteration_factor_connection(context, counter, volumelist)
        smooth_connection_and_basal_region(context, obj, smoothing_iter_factor)
        obj.hide_set(True)  
    for obj in selected_objects: obj.hide_set(False) # Cleanup: Unhide objects.
    return True

def get_valve_state_index(context, counter, frame_EDV):
    """Return the index of the basal region to be used for the given timestep"""
    if context.scene.approach == 3 or context.scene.approach == 4: return 0
    # Define the opening state of the mitral valve during multiple timeframes.
    begin_mvo = 4
    frames_mv_1 = [begin_mvo, frame_EDV-1] #  Fill with indices.
    frames_mv_2 = [begin_mvo + 1, frame_EDV-2]
    frames_mv_3 = [begin_mvo + 2, frame_EDV-3]
    frames_mv_4 = range(begin_mvo + 3, (frame_EDV-3))
    # Return index.
    if counter in frames_mv_1: return 1
    if counter in frames_mv_2: return 2
    if counter in frames_mv_3: return 3
    if counter in frames_mv_4: return 4
    else: return 0

def prepare_geometry_for_bridging(obj, final_basal_region):
    """Prepare the individual ventricle geometries for the bridging process. The original basal region is removed and the remaining apical region is joined into one object with the reconstructed basal region.

    Return the number of apical nodes: after the join they are the first nodes of obj.
    """
    current_basal = copy_object(final_basal_region.name, 'temp') # Copy basal region for current object.
    # Change selection such that the copy of the basal region is merged into the input-object (obj).
    current_basal.select_set(False)
    obj.hide_set(False)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    deselect_object_vertices(obj)
    if bpy.context.scene.approach == 5: # The band of approaches 3 and 4 takes the upper apical edge loop as it is.
        # Cut basal part of the ventricle.
        for group in obj.vertex_groups:
            if group.name == "upper_apical_edge_loop":
                vg_orifice = group
                break
        subdivide_last_edge_loop(obj, vg_orifice) # Apply subdivide to smooth out further connection.
    n_apical = len(obj.data.vertices)
    # Combine both geometries.
    current_basal.select_set(True)
    bpy.ops.object.join()
    return n_apical

def bridge_edges_reference(context, reference):
    """Connect basal with apical part of the reference ventricle"""
    bpy.ops.object.mode_set(mode='EDIT') # Need to switch to edit mode. 
    selected_edges_before_indices, selected_edges_before_verts = get_selected_edges(reference) # Collect edge indices before operation.
    # Connect apical and basal region.
    bpy.context.tool_settings.mesh_select_mode = (False, True, False) # Activate edge mode in edit mode.
    bpy.ops.mesh.looptools_bridge(cubic_strength=1, interpolation='linear', loft=False, loft_loop=False, min_width=100, mode='shortest', remove_faces=False, reverse=False, segments=1, twist=context.scene.connection_twist) # Command used to connect two edge loops.
    bpy.context.tool_settings.mesh_select_mode = (True, False, False) # Return to vertex mode in edit mode.
    selected_edges_after_indices, selected_edges_after_verts = get_selected_edges(reference) # Save edge indices after operation.
    # Compare edges before and after operation and only keep the deviating edges and save their vertex indices in a list.
    new_edges, new_edges_vert_indices = ([] for i in range(2))
    for counter, e in enumerate(selected_edges_after_indices):
        if e not in selected_edges_before_indices:
            new_edges.append(e)
            new_edges_vert_indices.append(selected_edges_after_verts[counter])
    bpy.ops.object.mode_set(mode='OBJECT')
    return new_edges_vert_indices

def bridge_edges_ventricle(obj, new_edges_vert_indices): 
    """Connect basal with apical part of ventricle"""
    deselect_object_vertices(obj) # Deselect object vertices. This is necessary to add faces later in the function call.
    # Transfer data to edit-mode.
    bpy.ops.object.mode_set(mode='EDIT') 
    bm = bmesh.from_edit_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    for a, b in new_edges_vert_indices: # Create connecting edges between all vertex pairs a and b and keep them selected.
        bm.edges.new((bm.verts[a], bm.verts[b]))
        bm.verts[a].select = True
        bm.verts[b].select = True
    # Create faces between all selected connecting edges (Wireframe to Surface-mesh).
    bpy.ops.object.mode_set(mode='OBJECT') # Necessary switch between object and edit mode to update blender-object.
    bpy.ops.object.mode_set(mode='EDIT') 
    bpy.ops.mesh.edge_face_add() # Create faces between connection edges.
    bpy.ops.object.mode_set(mode='OBJECT')

def inset_faces_smooth(context):
    """Create new vertices along the connection between apical and basal region. This subdivision aims to more equally space the height and width of these faces"""
    distance = context.scene.min_valves - context.scene.remove_basal_threshold # Distance between lowest valve node and highest apical point of all ventricles after basal removal in z-direction.
    bpy.ops.object.mode_set(mode='EDIT')
    for counter, value in enumerate(range(context.scene.inset_faces_refinement_steps)):
        inset_thickness = distance / (4 * 2**(counter)) # Reduce the offset between newly added edge_loops by the factor 4.
        bpy.ops.mesh.inset(thickness= inset_thickness, use_even_offset=False, depth=0, use_select_inset=True) # Insert faces along the bridge between apical and basal.
        bpy.ops.mesh.vertices_smooth(factor=0.5, repeat= 1 + counter)  # Smooth connection between apical and basal region including the newly added faces.
    bpy.ops.object.mode_set(mode='OBJECT')
  
def triangulate_connection(bool_ref, obj, ref_edge_indices):
    """Triangulate connection between apical and basal region"""
    edges_vert_indices_tri = []
    if bool_ref: # Initial triangulation as a reference.
        bpy.ops.object.mode_set(mode='EDIT') 
        selected_edges_before_indices, selected_edges_before_verts = get_selected_edges(obj) # Collect edge indices before operation.
        bpy.ops.mesh.quads_convert_to_tris(quad_method='BEAUTY', ngon_method='BEAUTY') # Triangulate connection.
        selected_edges_after_indices, selected_edges_after_verts = get_selected_edges(obj) # Collect edge indices after operation.
        # Compare edges before and after operation and only keep the new edges and save their corresponding vertex indices in a list.
        for counter, e in enumerate(selected_edges_after_indices):
            if e not in selected_edges_before_indices:
                edges_vert_indices_tri.append(selected_edges_after_verts[counter])
        bpy.ops.object.mode_set(mode='OBJECT') 
    else: # Apply triangulation from reference.
        deselect_object_vertices(obj) # Deselect all faces to add faces later.
        bpy.ops.object.mode_set(mode='EDIT') 
        bm = bmesh.from_edit_mesh(obj.data)
        bm.verts.ensure_lookup_table()
        # Create connecting edge between a and b
        for a, b in ref_edge_indices:
            bm.edges.new((bm.verts[a], bm.verts[b]))
            bm.verts[a].select = True
            bm.verts[b].select = True
        # Create faces between connecting edges
        bpy.ops.object.mode_set(mode='OBJECT') # Necessary to update geometry in Blender.
        bpy.ops.object.mode_set(mode='EDIT') 
        bpy.ops.object.mode_set(mode='OBJECT') # Change to object mode.
    return edges_vert_indices_tri


def compute_smoothing_iteration_factor_connection(context, counter, volumelist):
    """Compute how strongly the connection between basal and apical region is smoothed.

    The factor is coupled to the ventricle volume: 1 at the smallest volume
    (ESV, mesh most contracted -> highest vertex density -> needs strong smoothing)
    and 0 at the largest volume (EDV). Works regardless of the ordering of the
    volume list, so the geometries no longer need to be sorted.
    """
    v_min = min(volumelist)  # ESV
    v_max = max(volumelist)  # EDV
    if v_max == v_min:  # All volumes equal -> avoid division by zero.
        smoothing_iter_factor = 1.0
    else:
        smoothing_iter_factor = 1 - (volumelist[counter] - v_min) / (v_max - v_min)
    smoothing_iter_factor *= 2  # Base scaling of the smoothing intensity.
    if context.scene.approach == 5:  # Higher vertex density in the basal region.
        smoothing_iter_factor *= 2
    return smoothing_iter_factor

def build_vertex_neighbourhood(bm):
    """Return the symmetric edge list and the valence of every vertex.

    The two index arrays let np.bincount average over the direct edge neighbours of
    a vertex without rebuilding the adjacency in every smoothing iteration.
    """
    edges = np.array([(e.verts[0].index, e.verts[1].index) for e in bm.edges], dtype=np.int64)
    vertex_indices = np.concatenate((edges[:, 0], edges[:, 1]))
    neighbour_indices = np.concatenate((edges[:, 1], edges[:, 0]))
    valence = np.bincount(vertex_indices, minlength=len(bm.verts))
    return vertex_indices, neighbour_indices, valence

def vertex_group_mask(obj, bm, group_names):
    """Return a boolean mask of all vertices belonging to any of the given vertex groups"""
    deform_layer = bm.verts.layers.deform.active
    mask = np.zeros(len(bm.verts), dtype=bool)
    if deform_layer is None: return mask
    group_ids = {obj.vertex_groups[name].index for name in group_names if name in obj.vertex_groups}
    for v in bm.verts:
        if not group_ids.isdisjoint(v[deform_layer].keys()): mask[v.index] = True
    return mask

def mesh_edges(bm):
    """Return the vertex indices of every edge as an (n, 2) array"""
    return np.array([(e.verts[0].index, e.verts[1].index) for e in bm.edges], dtype=np.int64)

def median_edge_length(co, edges, excluded):
    """Return the median length of the edges without an end in the boolean mask excluded"""
    keep = ~excluded[edges[:, 0]] & ~excluded[edges[:, 1]]
    return float(np.median(np.linalg.norm(co[edges[keep, 0]] - co[edges[keep, 1]], axis=1)))

def boundary_loop(bm, mask):
    """Return the vertices of mask in walking order along their open edges, or None unless they form one closed loop"""
    neighbours = {}
    for e in bm.edges:
        a, b = e.verts[0].index, e.verts[1].index
        if mask[a] and mask[b] and e.is_boundary:
            neighbours.setdefault(a, []).append(b)
            neighbours.setdefault(b, []).append(a)
    if not neighbours or len(neighbours) != mask.sum() or any(len(n) != 2 for n in neighbours.values()): return None
    loop, previous = [next(iter(neighbours))], None
    while True:
        a, b = neighbours[loop[-1]]
        following = b if a == previous else a
        if following == loop[0]: break
        previous = loop[-1]
        loop.append(following)
    return np.array(loop) if len(loop) == len(neighbours) else None

def loop_angles(P, c):
    """Return the angle of every point of P about the long axis through c (top view)"""
    return np.arctan2(P[:, 1] - c[1], P[:, 0] - c[0])

def star_shaped(P, c):
    """Return True if the closed loop P goes exactly once around c and its angle never turns back"""
    d = np.diff(loop_angles(np.vstack([P, P[:1]]), c))
    d = (d + np.pi) % (2 * np.pi) - np.pi
    if d.sum() < 0: d = -d
    return bool(np.all(d > 0) and abs(d.sum() - 2 * np.pi) < 1e-6)

def rim_blend(P, c, th):
    """For every angle th: the indices a, b of the edge of the star-shaped loop P that the ray from c crosses, and the weight of b"""
    ang = loop_angles(P, c)
    o = np.argsort(ang)
    a_s = ang[o]
    ext, idx = np.concatenate([a_s - 2 * np.pi, a_s, a_s + 2 * np.pi]), np.concatenate([o, o, o])
    th = (th + np.pi) % (2 * np.pi) - np.pi
    j = np.searchsorted(ext, th, side='right') - 1
    return idx[j], idx[j + 1], (th - ext[j]) / (ext[j + 1] - ext[j])

def rim_at(P, c, th):
    """Return the points of the star-shaped loop P at the angles th"""
    a, b, w = rim_blend(P, c, th)
    return (1 - w)[:, None] * P[a] + w[:, None] * P[b]

def cosine_fade_weights(depth, fade_depth):
    """Return the smoothing weight of every vertex: 1 at and above the cut, cosine ramp down to 0 below it.

    depth is the distance of a vertex below the cutting plane, fade_depth the height over
    which the smoothing fades out. Fading over the height rather than over topological edge
    loops keeps the smoothing an even function of the distance from the seam: a single edge
    loop of the apical mesh wanders up to twelve millimetres in z although the loops are only
    three and a half millimetres apart.
    """
    weights = np.zeros(len(depth))
    weights[depth <= 0] = 1.0
    fade = (depth > 0) & (depth < fade_depth)
    weights[fade] = 0.5 * (1 + np.cos(np.pi * depth[fade] / fade_depth))
    return weights

def smooth_vertices_weighted(coords, vertex_indices, neighbour_indices, valence, weights, factor, repeat):
    """Apply weighted umbrella smoothing to the given coordinates.

    Reproduces bpy.ops.mesh.vertices_smooth(factor, repeat) for weight 1 and leaves a
    vertex untouched for weight 0. Each repetition is computed simultaneously from the
    coordinates of the previous repetition and averages over all direct neighbours,
    regardless of their own weight. Vertices without any edge cannot be averaged.
    """
    moves = (weights * factor * (valence > 0))[:, None]
    inverse_valence = np.where(valence > 0, 1.0 / np.maximum(valence, 1), 0.0)[:, None]
    coords = coords.copy()
    for _ in range(repeat):
        neighbour_mean = np.empty_like(coords)
        for axis in range(3):
            neighbour_mean[:, axis] = np.bincount(vertex_indices, weights=coords[neighbour_indices, axis], minlength=len(coords))
        neighbour_mean *= inverse_valence
        coords += moves * (neighbour_mean - coords)
    return coords

def taubin_smooth_vertices(coords, vertex_indices, neighbour_indices, valence, weights, factor, repeat):
    """Apply volume preserving Taubin smoothing to the given coordinates.

    Every repetition is a shrinking umbrella pass followed by an inflating one of the same
    strength. The two cancel on the low frequencies that carry the volume and damp the high
    ones that make the surface rough, so the mesh is de-noised instead of collapsing inwards.
    Plain umbrella smoothing loses a third of the volume in the same number of passes.
    """
    for _ in range(repeat):
        coords = smooth_vertices_weighted(coords, vertex_indices, neighbour_indices, valence, weights, factor, 1)
        coords = smooth_vertices_weighted(coords, vertex_indices, neighbour_indices, valence, weights, -factor, 1)
    return coords

def smooth_connection_and_basal_region(context, obj, smoothing_iter_factor):
    """Smooth basal ventricle region excluding the valves"""
    deselect_object_vertices(obj) # Reset node selection.
    bm = transfer_data_to_mesh(obj)
    bm.verts.ensure_lookup_table()
    coords = np.array([v.co[:] for v in bm.verts], dtype=np.float64)
    # Depth of every vertex below the cutting plane. Everything at or above it, the connection and the basal region, is smoothed fully.
    world_row_z = np.array(obj.matrix_world)[2] # Third row of the world matrix maps a local coordinate onto its world z-value.
    depth = context.scene.remove_basal_threshold - (coords @ world_row_z[:3] + world_row_z[3])
    connection = vertex_group_mask(obj, bm, ("lower_basal_edge_loop", "upper_apical_edge_loop")) # The seam straddles the cut and is always smoothed fully.
    valves = vertex_group_mask(obj, bm, ("AV", "MV")) # Valve nodes are pinned and must not move at all.
    vertex_indices, neighbour_indices, valence = build_vertex_neighbourhood(bm)
    fade_height = depth.max() * context.scene.con_fade_percentage / 100 # The apex is the deepest vertex, so the fade-out is given as a share of the apical height.
    weights = np.zeros(len(bm.verts))
    # Smooth the region below the connection as well. Smoothing all apical nodes would greatly shrink the ventricle volume in that region.
    for i in range(context.scene.sm_reps):  # Iteratively widen the smoothed band. This especially smooths the transition between connection and apical nodes.
        # A binary selection boundary leaves a heavily smoothed node next to an untouched one, which creates kinks. The strong smoothing of the first iteration therefore fades out over a narrow band, the weaker ones over the full height.
        weights = cosine_fade_weights(depth, fade_height * (i + 1) / context.scene.sm_reps)
        weights[connection] = 1
        weights[valves] = 0
        if i == 0:
            smooth_iter = max(1, round(context.scene.max_con_sm_iter * smoothing_iter_factor) + context.scene.min_con_sm_iter) # Strong smoothing initially.
        else:
            smooth_iter = round(context.scene.max_con_sm_iter / 5 * smoothing_iter_factor * (context.scene.sm_reps-i)) + context.scene.min_con_sm_iter # Weaker smoothing after first iteration.
        coords = smooth_vertices_weighted(coords, vertex_indices, neighbour_indices, valence, weights, 0.5, smooth_iter)
    # Relax the whole ventricle except the pinned valves. Volume preserving, so the apical data is de-noised rather than shrunk.
    unpinned = np.ones(len(bm.verts))
    unpinned[valves] = 0
    coords = taubin_smooth_vertices(coords, vertex_indices, neighbour_indices, valence, unpinned, 0.5, context.scene.final_sm_iter)
    for v in bm.verts: # Write back the coordinates and mark every node the connection smoothing has moved.
        v.co = coords[v.index]
        v.select = bool(weights[v.index] > 0)
    bm.select_flush(True)
    bm.to_mesh(obj.data)
    bm.free()

# Smoothing of the Übergang in approaches 3 and 4: the free nodes minimise an energy (see _kern). Fixed, not settings.
ZONE = 10.0 # mm below the cut: apical nodes down to here may move, and their shift fades out to zero there.
A_BEND, A_CONC = 1.0, 7.0 # Weight of bending and extra weight of concave bending: dents and kinks look worst.
W_RIM = 1000.0 # Weight of the rim and support terms: high enough to act as hard limits.
RIM_DEPTH, RIM_MARGIN = 3.0, 12.0 # mm along the mesh, deg: the wall this close to a valve rim leaves the valve plane at 90 + RIM_MARGIN deg or more; the margin covers coarse triangles at a small rim.
SUP_TOL = 0.5 # mm: how far the wall may sink inside the hull of the valve rims and the raw data at T - ZONE; stops a waist under a valve.
L0, LA = 0.02, 0.5 # Weight that keeps the raw data at the cut, and its growth towards the end of the zone.
MU, MU_S, MU_T = 0.2, 1.0, 1.0 # Membrane tension against bulging, edge springs against squeezing at the rim, hold against sliding along the surface.
W_VOL, VOL_HI, VOL_LO = 1e6, 0.01, 0.03 # The volume stays within VOL_HI above and VOL_LO below its reference.
OUTER, RELAX = 4, 3 # Solves, with RELAX steps of tangential relaxation before each further one to even out the triangles.
GN_IT, GN_STEP = 100, 0.02 # Gauss-Newton: at most GN_IT steps; converged when a full step moves no coordinate by more than GN_STEP mm.

def smooth_uebergang(context, obj, n_apical):
    """Smooth the Übergang of a frame: the free nodes take the shape of least energy (uebergang_kern), then Taubin.

    Free are all nodes except the valve discs that are not apical (basal region, roof, wall under the valves and the
    band) and the apical nodes down to ZONE mm below the cut. Solved until it converges or GN_IT steps are done (in a
    very narrow roof the last steps still move single nodes by hundredths of a millimetre), so the result depends on the
    frame only and the basal region does not swing in and out over the cycle.
    """
    scene = context.scene
    deselect_object_vertices(obj)
    bm = transfer_data_to_mesh(obj)
    bm.verts.ensure_lookup_table()
    X, t, valves = frame_arrays(obj, bm)
    Mw = np.array(obj.matrix_world)
    local = np.array([v.co[:] for v in bm.verts], dtype=np.float64) # The valve nodes are written back from it.
    X = uebergang_kern(X, t, valves, n_apical, scene.remove_basal_threshold, obj.name)
    vertex_indices, neighbour_indices, valence = build_vertex_neighbourhood(bm)
    X = taubin_smooth_vertices(X, vertex_indices, neighbour_indices, valence, (~valves).astype(float), 0.5, scene.final_sm_iter)
    local_new = (X - Mw[:3, 3]) @ np.linalg.inv(Mw[:3, :3]).T
    local_new[valves] = local[valves] # Valve nodes stay bit-identical.
    for v in bm.verts: v.co = local_new[v.index]
    bm.to_mesh(obj.data)
    bm.free()

def frame_arrays(obj, bm):
    """World coordinates X, triangles t and the valve mask (AV, MV) of the frame obj, read from its bmesh bm"""
    Mw = np.array(obj.matrix_world)
    X = np.array([v.co[:] for v in bm.verts], dtype=np.float64) @ Mw[:3, :3].T + Mw[:3, 3]
    t = np.array([[v.index for v in f.verts] for f in bm.faces], dtype=np.int64)
    return X, t, vertex_group_mask(obj, bm, ("AV", "MV"))

def uebergang_kern(X, t, valves, n_apical, T, name):
    """_kern with BLAS on one thread: SuperLU calls BLAS, and with many threads single frames took minutes instead of seconds"""
    with threadpool_limits(1):
        return _kern(X, t, valves, n_apical, T, name)

def _kern(X, t, valves, n_apical, T, name):
    """Return the world coordinates X of the frame name with the Übergang smoothed (numpy and scipy only, no bpy).

    Valve nodes and apical nodes deeper than ZONE below the cut T stay. The free nodes minimise
      bending   per edge c (A_BEND th^2 + A_CONC min(th, 0)^2), th the dihedral angle (convex > 0), c = 3 |e|^2 / area
      rim       W_RIM per wall node up to RIM_DEPTH along the mesh from a valve rim: how far it lies inside the valve's
                prism widened by RIM_MARGIN, squared (no undercut at the rim)
      raw data  per apical node in the zone w |x - x0|^2, w = L0 + LA s^2 / (1 - s)^2, s = depth below T / ZONE
      membrane  MU per edge |e|^2 (taut) and MU_S per edge ((|e| - |e0|) / |e0|)^2 (springs)
      hold      MU_T per node the squared shift along the surface since the last relaxation
      support   W_RIM per wall node above T - ZONE (not the roof, whose normal points up by more than 0.5): how far it
                lies more than SUP_TOL inside the convex hull of the valve rims and the raw data at T - ZONE, squared
      volume    W_VOL (distance of the volume from the band [vref (1 - VOL_LO), vref (1 + VOL_HI)] / vref (1 + VOL_HI))^2,
                vref the smaller of the volume before and that of a thin plate
    with Gauss-Newton (sparse 2 J^T J, the volume as a rank-one term) and backtracking, OUTER times with weights, normals
    and the nearest rim piece and hull side renewed each time.
    """
    tip = f"Press 'Quick reset'. {RETRY_TIP}"
    X0, X, n = X.copy(), X.copy(), len(X)
    apical = np.arange(n) < n_apical
    zone = apical & (X0[:, 2] > T - ZONE)
    free = ~valves & (~apical | zone)
    fi = np.flatnonzero(free)
    half_edges = _half_edges(t, n)
    if half_edges is None:
        raise PipelineError(f"Connect: '{name}' is not closed and consistently oriented, so its Übergang cannot be smoothed. {tip}")
    a, b, c, d = half_edges
    use = (free[a] | free[b] | free[c] | free[d]) & ~(valves[a] & valves[b] & (valves[c] | valves[d])) # Rim corner: a hinge.
    a, b, c, d = a[use], b[use], c[use], d[use]
    s = np.clip((T - X0[:, 2]) / ZONE, 0, 0.999)
    w_raw = np.where(zone, L0 + LA * s ** 2 / (1 - s) ** 2, 0.0)
    e = triangle_edges(t)
    G = sp.coo_matrix((np.linalg.norm(X0[e[:, 0]] - X0[e[:, 1]], axis=1), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    kl = _valves(X0, t, valves)
    for k in kl: # Nodes near the rim along the mesh: a fixed set, so no node escapes the rim term by moving.
        dist = dijkstra(G, directed=False, indices=np.unique(k["seg"]), min_only=True, limit=RIM_DEPTH + 0.5)
        k["near"] = np.flatnonzero(free & (dist <= RIM_DEPTH))
    tm = np.tan(np.radians(RIM_MARGIN))
    try: # The support: a.x + b <= 0 inside the hull, a of length 1.
        HE = ConvexHull(np.vstack([X0[np.unique(k["seg"])] for k in kl] + [_ring(X0, t, apical, T)])).equations
    except Exception as err: # qhull: too few or flat points
        raise PipelineError(f"Connect: the support of the Übergang of '{name}' cannot be built ({err}). {tip}") from err
    sup = np.flatnonzero(free & (X0[:, 2] > T - ZONE) & (_normals(X0, t)[:, 2] < 0.5)) # Wall, band and zone; not the roof.
    ue = e[free[e[:, 0]] | free[e[:, 1]]]
    l0 = np.linalg.norm(X0[ue[:, 0]] - X0[ue[:, 1]], axis=1)
    vol = lambda Y: np.einsum("ij,ij->i", Y[t[:, 0]], np.cross(Y[t[:, 1]], Y[t[:, 2]])).sum() / 6
    lap, mass = cotan_laplacian(X0, t)
    plate = (lap.T @ sp.diags(1 / mass) @ lap).tocsr()
    fixed = np.flatnonzero(~free)
    Xtp = X0.copy()
    try:
        Xtp[fi] = spla.splu(plate[fi][:, fi].tocsc(), relax=1).solve(-(plate[fi][:, fixed] @ X0[fixed]))
    except RuntimeError as err:
        raise PipelineError(f"Connect: the smoothing of the Übergang of '{name}' cannot be solved ({err}). {tip}") from err
    vref = min(vol(X0), vol(Xtp))
    vcap, vlo = vref * (1 + VOL_HI), vref * (1 - VOL_LO)
    vtol = lambda v: max(0.0, v - vcap) / vcap - max(0.0, vlo - v) / vcap # Relative distance outside [vlo, vcap].

    def rim(X):
        """Per valve: the nodes near the rim, their nearest point on the rim and the rim's outward normal in the valve plane"""
        res = []
        for k in kl:
            P0, D = X[k["seg"][:, 0]], X[k["seg"][:, 1]] - X[k["seg"][:, 0]]
            near = k["near"]
            q = X[near]
            u = np.clip(((q[:, None] - P0[None]) * D[None]).sum(2) / (D * D).sum(1)[None], 0, 1)
            Q = P0[None] + u[..., None] * D[None]
            j = np.argmin(((q[:, None] - Q) ** 2).sum(2), axis=1)
            Qj = Q[np.arange(len(q)), j]
            nu = np.cross(D[j], k["n"])
            nu /= np.linalg.norm(nu, axis=1)[:, None]
            res.append((near, Qj, nu * np.sign(((Qj - k["c0"]) * nu).sum(1))[:, None], k["n"]))
        return res

    def hull(X):
        """Per support node the side of the hull it is nearest to from inside: a, b"""
        j = np.argmax(X[sup] @ HE[:, :3].T + HE[:, 3], axis=1)
        return HE[j, :3], HE[j, 3]

    def energy(xf, ce, rz, Xr, Nr, hz):
        Y = X.copy()
        Y[fi] = xf.reshape(-1, 3)
        th, ua, ub, uc, ud, _, _ = _dihedral(Y, a, b, c, d)
        neg = np.maximum(0, -th)
        E = (ce * (A_BEND * th ** 2 + A_CONC * neg ** 2)).sum()
        g = (ce * (2 * A_BEND * th - 2 * A_CONC * neg))[:, None]
        Gr = sum(_scatter(n, idx, g * u) for idx, u in ((a, ua), (b, ub), (c, uc), (d, ud)))
        for near, Q, nu, nn in rz:
            dv = Y[near] - Q
            depth = -(dv @ nn)
            v = np.maximum(0, tm * np.maximum(depth, 0) - (dv * nu).sum(1))
            E += W_RIM * (v ** 2).sum()
            Gr[near] += (2 * W_RIM * v)[:, None] * (-tm * (depth > 0)[:, None] * nn[None] - nu)
        ha, hb = hz
        v = np.maximum(0, -SUP_TOL - ((Y[sup] * ha).sum(1) + hb))
        E += W_RIM * (v ** 2).sum()
        Gr[sup] -= (2 * W_RIM * v)[:, None] * ha
        dz = Y - X0
        E += (w_raw * (dz ** 2).sum(1)).sum()
        Gr += 2 * w_raw[:, None] * dz
        de = Y[ue[:, 0]] - Y[ue[:, 1]]
        le = np.linalg.norm(de, axis=1)
        q = (le - l0) / l0
        E += MU * (de ** 2).sum() + MU_S * (q ** 2).sum()
        ge = 2 * MU * de + (2 * MU_S * q / l0 / le)[:, None] * de
        Gr += _scatter(n, ue[:, 0], ge) - _scatter(n, ue[:, 1], ge)
        dt = Y[fi] - Xr[fi]
        dt -= (dt * Nr[fi]).sum(1)[:, None] * Nr[fi]
        E += MU_T * (dt ** 2).sum()
        Gr[fi] += 2 * MU_T * dt
        r = vtol(vol(Y))
        if r:
            E += W_VOL * r ** 2
            Gr += 2 * W_VOL * r / vcap * sum(_scatter(n, t[:, k], np.cross(Y[t[:, (k + 1) % 3]], Y[t[:, (k + 2) % 3]]) / 6)
                                                  for k in range(3))
        return E, Gr[fi].ravel()

    fc = (3 * fi[:, None] + np.arange(3)).ravel() # Free coordinates.
    Lg = sp.coo_matrix((np.ones(len(ue)), (ue[:, 0], ue[:, 1])), shape=(n, n))
    Lg = sp.diags(np.asarray((Lg + Lg.T).sum(1)).ravel()) - (Lg + Lg.T)
    H_lin = (2 * MU * sp.kron(Lg, sp.eye(3)) + sp.diags(np.repeat(2 * w_raw, 3))).tocsr()[fc][:, fc] # Membrane and raw data.
    nf = len(fi)
    bd_r = np.broadcast_to(3 * np.arange(nf)[:, None, None] + np.arange(3)[None, :, None], (nf, 3, 3)).ravel()
    bd_c = np.broadcast_to(3 * np.arange(nf)[:, None, None] + np.arange(3)[None, None, :], (nf, 3, 3)).ravel()

    def hessian(xf, ce, rz, Xr, Nr, hz):
        """Gauss-Newton matrix of the energy without the volume (2 J^T J, over the free coordinates)"""
        Y = X.copy()
        Y[fi] = xf.reshape(-1, 3)
        th, ua, ub, uc, ud, _, _ = _dihedral(Y, a, b, c, d)
        blocks = [(np.column_stack([a, b, c, d]),
                   np.sqrt(ce * (A_BEND + A_CONC * (th < 0)))[:, None, None] * np.stack([ua, ub, uc, ud], 1))]
        for near, Q, nu, nn in rz:
            dv = Y[near] - Q
            depth = -(dv @ nn)
            on = tm * np.maximum(depth, 0) - (dv * nu).sum(1) > 0
            blocks.append((near[on, None], np.sqrt(W_RIM) * (-tm * (depth[on] > 0)[:, None] * nn[None] - nu[on])[:, None]))
        ha, hb = hz
        on = -SUP_TOL - ((Y[sup] * ha).sum(1) + hb) > 0
        blocks.append((sup[on, None], -np.sqrt(W_RIM) * ha[on][:, None]))
        de = Y[ue[:, 0]] - Y[ue[:, 1]]
        u = de * (np.sqrt(MU_S) / l0 / np.linalg.norm(de, axis=1))[:, None]
        blocks.append((ue, np.stack([u, -u], 1)))
        rr, cc, vv, r0 = [], [], [], 0
        for nodes, Jv in blocks:
            k, m = nodes.shape
            rr.append(np.repeat(r0 + np.arange(k), 3 * m))
            cc.append((3 * nodes[:, :, None] + np.arange(3)).ravel())
            vv.append(Jv.ravel())
            r0 += k
        J = sp.csr_matrix((np.concatenate(vv), (np.concatenate(rr), np.concatenate(cc))), shape=(r0, 3 * n))[:, fc]
        P = np.eye(3)[None] - Nr[fi][:, :, None] * Nr[fi][:, None, :]
        return 2 * (J.T @ J) + H_lin + sp.csr_matrix((2 * MU_T * P.ravel(), (bd_r, bd_c)), shape=(3 * nf, 3 * nf))

    def solve(x, args):
        """Gauss-Newton with backtracking until a full step moves no coordinate by more than GN_STEP mm (converged, so the
        result depends on the frame only, not on how far a fixed number of iterations got)"""
        E, g = energy(x, *args)
        for _ in range(GN_IT):
            try: # relax=1: relaxed supernodes with multithreaded BLAS made single frames 100 times slower.
                lu = spla.splu(hessian(x, *args).tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0, relax=1,
                               options=dict(SymmetricMode=True))
            except RuntimeError as err:
                raise PipelineError(f"Connect: the smoothing of the Übergang of '{name}' cannot be solved ({err}). {tip}") from err
            p = -lu.solve(g)
            Y = X.copy()
            Y[fi] = x.reshape(-1, 3)
            if vtol(vol(Y)): # Volume band active: its rank-one Gauss-Newton term by Sherman-Morrison.
                gv = sum(_scatter(n, t[:, j], np.cross(Y[t[:, (j + 1) % 3]], Y[t[:, (j + 2) % 3]]) / 6) for j in range(3))[fi].ravel()
                z, cv = lu.solve(gv), 2 * W_VOL / vcap ** 2
                p -= z * (cv * (gv @ p)) / (1 + cv * (gv @ z))
            al, slope = 1.0, g @ p
            while True:
                En, gn = energy(x + al * p, *args)
                if En <= E + 1e-4 * al * slope or al < 1e-3:
                    break
                al /= 2
            if En >= E: # No descent left.
                break
            x, E, g = x + al * p, En, gn
            if al == 1 and np.abs(p).max() < GN_STEP:
                break
        return x

    ha, hb = hull(X) # Start on the support.
    X[sup] += np.maximum(0, -SUP_TOL - ((X[sup] * ha).sum(1) + hb))[:, None] * ha
    for it in range(OUTER):
        if it: # Even out the triangles, then solve again: the result always comes from a solve.
            X = tangential_relax(X, t, np.where(zone, (1 - s) ** 2, free.astype(float)), RELAX)
        _, _, _, _, _, A2, l = _dihedral(X, a, b, c, d)
        xf = solve(X[fi].ravel(), (3 * l ** 2 / np.maximum(A2, 1e-9), rim(X), X.copy(), _normals(X, t), hull(X)))
        if not np.isfinite(xf).all():
            raise PipelineError(f"Connect: the smoothing of the Übergang of '{name}' gives no finite positions. {tip}")
        X[fi] = xf.reshape(-1, 3)
    return X

def _half_edges(t, n):
    """Every edge once as (a, b, c, d): triangles (a, b, c) and (b, a, d); None if the mesh is not closed and consistently oriented"""
    a, b, c = t.ravel(), t[:, [1, 2, 0]].ravel(), t[:, [2, 0, 1]].ravel()
    key = np.minimum(a, b).astype(np.int64) * n + np.maximum(a, b)
    o = np.argsort(key, kind="stable")
    h1, h2 = o[0::2], o[1::2]
    if len(o) % 2 or not ((key[h1] == key[h2]).all() and (a[h2] == b[h1]).all()):
        return None
    return a[h1], b[h1], c[h1], c[h2]

def _dihedral(X, a, b, c, d):
    """Signed dihedral angle of every edge (convex > 0 for outward normals), its gradients for a, b, c, d, the summed
    area of the two triangles and the edge length"""
    E = X[b] - X[a]
    N1, N2 = np.cross(E, X[c] - X[a]), np.cross(X[a] - X[b], X[d] - X[b])
    l = np.linalg.norm(E, axis=1)
    q1, q2 = (N1 * N1).sum(1), (N2 * N2).sum(1)
    n1, n2 = N1 / np.sqrt(q1)[:, None], N2 / np.sqrt(q2)[:, None]
    th = np.arctan2((np.cross(n1, n2) * E).sum(1) / l, (n1 * n2).sum(1))
    g1, g2 = N1 / q1[:, None], N2 / q2[:, None]
    proj = lambda P: ((P * E).sum(1) / l)[:, None]
    ua = -(proj(X[c] - X[b]) * g1 + proj(X[d] - X[b]) * g2)
    ub = proj(X[c] - X[a]) * g1 + proj(X[d] - X[a]) * g2
    return th, ua, ub, -l[:, None] * g1, -l[:, None] * g2, (np.sqrt(q1) + np.sqrt(q2)) / 2, l

def _scatter(n, idx, vals):
    """Sum the rows vals (k, 3) into n rows by the node indices idx"""
    return np.column_stack([np.bincount(idx, vals[:, j], minlength=n) for j in range(3)])

def _normals(X, t):
    """Unit node normals, area weighted"""
    fn = np.cross(X[t[:, 1]] - X[t[:, 0]], X[t[:, 2]] - X[t[:, 0]])
    vn = sum(_scatter(len(X), t[:, k], fn) for k in range(3))
    return vn / np.maximum(np.linalg.norm(vn, axis=1), 1e-12)[:, None]

def _valves(X, t, valves):
    """Per valve disc: centre c0, normal n (up) and rim edges seg (edges of the disc with exactly one disc triangle).

    A disc is a connected piece of valve nodes, so AV and MV that share an edge (a very narrow roof) count as one disc.
    """
    n = len(X)
    e = triangle_edges(t)
    ev = e[valves[e[:, 0]] & valves[e[:, 1]]]
    lab = connected_components(sp.coo_matrix((np.ones(len(ev)), (ev[:, 0], ev[:, 1])), shape=(n, n)), directed=False)[1]
    disc_tri = np.repeat(valves[t].all(1), 3)
    a, b = t.ravel(), t[:, [1, 2, 0]].ravel()
    out = []
    for L in np.unique(lab[valves]):
        m = valves & (lab == L)
        if m.sum() < 10:
            continue
        c0 = X[m].mean(0)
        nn = np.linalg.svd(X[m] - c0)[2][2]
        sel = m[a] & m[b]
        key = np.minimum(a[sel], b[sel]) * n + np.maximum(a[sel], b[sel])
        uk, inv = np.unique(key, return_inverse=True)
        rk = uk[np.bincount(inv, disc_tri[sel].astype(int)) == 1]
        out.append(dict(c0=c0, n=nn if nn[2] > 0 else -nn, seg=np.column_stack([rk // n, rk % n])))
    return out

def _ring(X0, t, apical, T):
    """Points where the edges of the raw data cross the height T - ZONE"""
    e = triangle_edges(t)
    e = e[apical[e[:, 0]] & apical[e[:, 1]]]
    z = X0[e, 2] - (T - ZONE)
    k = (z[:, 0] > 0) != (z[:, 1] > 0)
    e, z = e[k], z[k]
    return X0[e[:, 0]] + (z[:, 0] / (z[:, 0] - z[:, 1]))[:, None] * (X0[e[:, 1]] - X0[e[:, 0]])

def triangle_edges(t):
    """Return every edge of the triangles t once, as sorted vertex pairs"""
    e = np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    return np.unique(np.sort(e, 1), axis=0)

def cotan_laplacian(X, t):
    """Return the cotangent Laplacian and the lumped vertex areas of the triangle mesh X, t"""
    n = len(X)
    I, J, W = [], [], []
    for k in range(3):
        i, j, o = t[:, k], t[:, (k + 1) % 3], t[:, (k + 2) % 3]
        a, b = X[i] - X[o], X[j] - X[o]
        cot = (a * b).sum(1) / np.maximum(np.linalg.norm(np.cross(a, b), axis=1), 1e-12)
        I += [i, j]
        J += [j, i]
        W += [0.5 * cot, 0.5 * cot]
    Wm = sp.coo_matrix((np.concatenate(W), (np.concatenate(I), np.concatenate(J))), shape=(n, n)).tocsr()
    area = np.linalg.norm(np.cross(X[t[:, 1]] - X[t[:, 0]], X[t[:, 2]] - X[t[:, 0]]), axis=1) / 2
    mass = sum(np.bincount(t[:, k], area / 3, minlength=n) for k in range(3))
    return (sp.diags(np.asarray(Wm.sum(1)).ravel()) - Wm).tocsr(), mass

def tangential_relax(X, t, w, repeat):
    """Move every node with weight w towards the mean of its neighbours, but only along the surface"""
    e = triangle_edges(t)
    vi, ni = np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]]
    inv = (1 / np.maximum(np.bincount(vi, minlength=len(X)), 1))[:, None]
    for _ in range(repeat):
        fn = np.cross(X[t[:, 1]] - X[t[:, 0]], X[t[:, 2]] - X[t[:, 0]])
        vn = np.column_stack([sum(np.bincount(t[:, k], fn[:, j], minlength=len(X)) for k in range(3)) for j in range(3)])
        vn /= np.maximum(np.linalg.norm(vn, axis=1), 1e-12)[:, None]
        dx = np.column_stack([np.bincount(vi, X[ni, k], minlength=len(X)) for k in range(3)]) * inv - X
        X = X + (0.5 * w)[:, None] * (dx - (dx * vn).sum(1)[:, None] * vn)
    return X

# Even triangles after the smoothing: gmsh remeshes the basal region and the Übergang once on the smoothed reference.
REMESH_TIMEOUT = 120 # s for gmsh; it takes 0.3 to 5 s on the test cases.
REMESH_SMOOTH = 10 # Smoothing steps of the target size; 10 remove most steps above 1.2 per layer, more change nothing.
REMESH_SCRIPT = Path(__file__).parent / "remesh_gmsh.py" # gmsh crashes inside Blender, so it runs in its own process.
SLIDE_ANGLE = 30.0 # deg: nodes of new triangles below this angle in any frame slide; well above the 20 degrees T5 demands.
SLIDE_PASSES = 3 # Passes over those nodes: one is not enough in a narrow roof between the valves, ten add only 2 degrees there.
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) # Windows: the child process opens no console window.

def gmsh_loads():
    """True if gmsh imports in the Python that remesh_plan starts; it sees other folders than Blender's own Python."""
    try:
        return subprocess.run([sys.executable, "-c", "import gmsh"], capture_output=True, timeout=REMESH_TIMEOUT,
                              creationflags=NO_WINDOW).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False

def folded_frames(frames):
    """'name (count)' for every frame with edges outside the valve discs where the surface folds over (90 degrees or more)"""
    out = []
    for obj in frames:
        bm = transfer_data_to_mesh(obj)
        X, t, valves = frame_arrays(obj, bm)
        bm.free()
        a, b, c, d = _half_edges(t, len(X)) # Closed and consistent: check_node_connectivity has passed.
        disc = valves[a] & valves[b] & (valves[c] | valves[d]) # Next to a triangle of a valve disc the wall angle counts.
        k = int(((np.abs(_dihedral(X, a, b, c, d)[0]) >= np.pi / 2) & ~disc).sum())
        if k: out.append(f"{obj.name} ({k})")
    return out

def remesh_uebergang(context, frames, n_apical):
    """Give the basal region and the Übergang of every frame even triangles, planned once on the smoothed reference.

    Everything that is neither valve disc nor apical gets new triangles whose size grows evenly from the valve rims to the
    cut edge. Every new node is a fixed mix of the three nodes of an old triangle, so all frames get the same structure and
    keep the shape the smoothing built. Return a warning if gmsh fails (the frames then stay as smoothed), else None.
    """
    reference = next((o for o in frames if o.name == context.scene.reference_object_name), frames[0]) # Both are smoothed.
    bm = transfer_data_to_mesh(reference)
    X, t, valves = frame_arrays(reference, bm)
    bm.free()
    free = ~valves & (np.arange(len(X)) >= n_apical)
    scene = surface_scene(X, t[free[t].any(1)])
    try:
        keep, tri, w, faces = remesh_plan(X, t, free, valves, scene)
    except RuntimeError as err: # The frames are smoothed and closed already, so they stay as they are.
        return (f"Connect: the triangles of the basal region could not be evened out ({err}). The frames keep the smoothed "
                f"shape with uneven triangles; check them before a simulation.")
    world = [np.array([v.co[:] for v in obj.data.vertices]) @ np.array(obj.matrix_world)[:3, :3].T
             + np.array(obj.matrix_world)[:3, 3] for obj in frames]
    tri, w = slide_acute_nodes(X, t, free, valves, keep, tri, w, faces, world, scene)
    for obj in frames: apply_remesh(obj, keep, tri, w, faces)
    cons_print(f"Connect: basal region and Übergang remeshed, {len(tri)} new nodes and {len(faces)} triangles per frame.")
    return None

def remesh_target_size(X, t, free, cut_edge, valves):
    """Target edge length per node of X, t for remeshing the nodes free (no axis).

    At a valve rim node it is the length of its rim edges, at a node of the cut edge the mean length of
    its raw edges; in between it runs linearly with the distances along the surface to both rims, so it grows by the
    same factor from layer to layer. That factor stays below 1.2 wherever the surface is high enough; where not, the
    step is spread evenly over the whole height.
    """
    n = len(X)
    R = free[t].any(1)
    rim = np.zeros(n, bool)
    rim[t[R].ravel()] = True
    rim &= ~free & valves
    e = triangle_edges(t)
    eR, count = np.unique(np.sort(np.vstack([t[R][:, [0, 1]], t[R][:, [1, 2]], t[R][:, [2, 0]]]), 1), axis=0, return_counts=True)
    fixed = np.vstack([e[~(free | valves)[e].any(1)], eR[(count == 1) & valves[eR].all(1)]]) # Raw edges; valve rim edges.
    L = np.linalg.norm(X[fixed[:, 0]] - X[fixed[:, 1]], axis=1)
    size = np.bincount(fixed.T.ravel(), np.r_[L, L], n) / np.maximum(np.bincount(fixed.T.ravel(), minlength=n), 1)
    LR = np.linalg.norm(X[eR[:, 0]] - X[eR[:, 1]], axis=1) # Distances only through the remeshed region (and along its rims).
    G = sp.coo_matrix((np.r_[LR, LR], (np.r_[eR[:, 0], eR[:, 1]], np.r_[eR[:, 1], eR[:, 0]])), shape=(n, n)).tocsr()
    dv, _, sv = dijkstra(G, indices=np.flatnonzero(rim), min_only=True, return_predecessors=True)
    du, _, su = dijkstra(G, indices=np.flatnonzero(cut_edge), min_only=True, return_predecessors=True)
    if not (np.isfinite(dv[free]).all() and np.isfinite(du[free]).all()):
        raise RuntimeError("a part of the basal region touches no valve rim or no cut edge")
    h = size.copy()
    h[free] = size[sv[free]] + (size[su[free]] - size[sv[free]]) * dv[free] / (dv[free] + du[free])
    G.data[:] = 1 # Neighbour means even out the jumps where the nearest rim node changes; the rims stay.
    degree = np.asarray(G.sum(1)).ravel()
    for _ in range(REMESH_SMOOTH): h[free] = (G @ h)[free] / degree[free]
    return h

def surface_scene(X, tR):
    """The triangles tR of X for the search of the closest point (on_surface)"""
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(X.astype(np.float32)), o3d.core.Tensor(tR.astype(np.uint32)))
    return scene

def remesh_plan(X, t, free, valves, scene):
    """New triangles for the nodes free of X, t: gmsh in its own process (REMESH_SCRIPT) with remesh_target_size, then
    each new node as a mix w of the three nodes tri of the old triangle it lies on (scene: surface_scene of the triangles
    with a free node). Return keep, tri, w, faces as
    apply_remesh takes them; raise RuntimeError if gmsh fails."""
    R = free[t].any(1)
    cut_edge = np.zeros(len(X), bool)
    cut_edge[t[R].ravel()] = True
    cut_edge &= ~free & ~valves # The fixed rim that is not a valve.
    h = remesh_target_size(X, t, free, cut_edge, valves)
    with tempfile.TemporaryDirectory(prefix="gvr_remesh_", ignore_cleanup_errors=True) as tmp: # Windows: a virus scanner may still hold a file.
        tmp = Path(tmp)
        np.savez(tmp / "in.npz", X=X, t=t, free=free, h=h)
        try:
            run = subprocess.run([sys.executable, str(REMESH_SCRIPT), str(tmp / "in.npz"), str(tmp / "out.npz")],
                                 capture_output=True, text=True, timeout=REMESH_TIMEOUT, creationflags=NO_WINDOW)
        except subprocess.TimeoutExpired as err:
            raise RuntimeError(f"gmsh gave no answer within {REMESH_TIMEOUT} s") from err
        except OSError as err: # The Python of Blender could not be started.
            raise RuntimeError(f"gmsh could not be started: {err}") from err
        if run.returncode != 0: raise RuntimeError("gmsh: " + ((run.stderr.strip().splitlines() or ["no message"])[-1]))
        with np.load(tmp / "out.npz") as d:
            keep, P, faces = d["keep"], d["P"], d["faces"]
    tri, w = on_surface(scene, X, t[R], P)
    rest = np.searchsorted(keep, t[~R]) # Same orientation as the triangles that stay: no directed edge twice.
    directed = lambda f: np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    consistent = lambda f: len(np.unique(directed(np.vstack([rest, f])), axis=0)) == 3 * (len(rest) + len(f))
    if not consistent(faces): faces = faces[:, ::-1]
    if not consistent(faces): raise RuntimeError("the orientation of the new triangles does not fit")
    return keep, tri, w, faces

def on_surface(scene, X, tR, P):
    """For points P: the closest triangle tri of tR (the triangles in scene, on X) and the mix w of its nodes"""
    tri = tR[scene.compute_closest_points(o3d.core.Tensor(P.astype(np.float32)))["primitive_ids"].numpy().astype(np.int64)]
    a, b, c = X[tri[:, 0]], X[tri[:, 1]], X[tri[:, 2]]
    u, v, p = b - a, c - a, P - a
    uu, uv, vv, pu, pv = (u * u).sum(1), (u * v).sum(1), (v * v).sum(1), (p * u).sum(1), (p * v).sum(1)
    w1, w2 = (vv * pu - uv * pv) / (uu * vv - uv ** 2), (uu * pv - uv * pu) / (uu * vv - uv ** 2)
    w = np.clip(np.column_stack([1 - w1 - w2, w1, w2]), 0, None)
    return tri, w / w.sum(1)[:, None]

def smallest_angle(P):
    """Smallest corner angle in degrees of triangles P (..., 3, 3)"""
    a, b = np.roll(P, -1, -2) - P, np.roll(P, -2, -2) - P
    cos = (a * b).sum(-1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)
    return np.degrees(np.arccos(np.clip(cos, -1, 1))).min(-1)

def slide_acute_nodes(X, t, free, valves, keep, tri, w, faces, world, scene):
    """Slide the new nodes of acute triangles along the smoothed reference X, t so that the smallest angle of their
    triangles over all frames grows (no axis). world: the world coordinates of every frame before the remesh; scene:
    surface_scene of the triangles with a free node.

    Only nodes of triangles below SLIDE_ANGLE in some frame move, also those next to a valve rim, each by a compass search
    in the tangent plane of the reference, put back onto the old triangles of the remeshed region (new tri, w). So a
    moved node stays a fixed mix of old nodes, follows each frame on the smoothed surface, and the shape hardly changes.
    A step is taken only if the smallest angle of the node's triangles over all frames grows and no more of their edges
    fold (neighbouring triangles facing apart, also against the raw data at the cut; next to a valve disc the wall angle
    counts instead, as in folded_frames) in any frame. Return tri, w.
    """
    R = free[t].any(1)
    tR = t[R]
    old, k, tri, w = np.stack(world), len(keep), tri.copy(), w.copy()
    C = np.concatenate([old[:, keep], (w[None, :, :, None] * old[:, tri]).sum(2)], 1) # Every frame after the remesh.
    Y = np.vstack([X[keep], (w[:, :, None] * X[tri]).sum(1)]) # The reference after the remesh.
    def unit(Q):
        n = np.cross(Q[..., 1, :] - Q[..., 0, :], Q[..., 2, :] - Q[..., 0, :])
        return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
    raw = np.searchsorted(keep, t[~R & ~valves[t].all(1)]) # The raw triangles that stay, numbered as after the remesh.
    in_faces = np.zeros(C.shape[1], bool)
    in_faces[faces] = True
    F = np.vstack([faces, raw[in_faces[raw].sum(1) >= 2]]) # The new triangles, then the raw ones at the cut edge.
    N = unit(C[:, F])
    e = np.sort(np.stack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1), 2).reshape(-1, 2) @ [C.shape[1], 1]
    o = np.argsort(e, kind="stable")
    twin = np.flatnonzero(e[o[1:]] == e[o[:-1]])
    across = np.full(len(e), -1)
    across[o[twin]], across[o[twin + 1]] = o[twin + 1] // 3, o[twin] // 3
    across = across.reshape(-1, 3)[:len(faces)] # The triangle across each edge of a new one, -1 at a valve disc.
    # Compass search: 8 directions in the tangent plane, first a quarter of the mean edge length, halved down to 2 %; a
    # step must gain more than 0.01 degrees (no endless tiny steps); a candidate that lands more than half a step from
    # its aim on the surface went over a rim or a fold.
    turn = np.exp(2j * np.pi * np.arange(8) / 8)
    for _ in range(SLIDE_PASSES):
        nodes = np.unique(faces[smallest_angle(C[:, faces]).min(0) < SLIDE_ANGLE])
        for j in nodes[nodes >= k]:
            i = np.flatnonzero((faces == j).any(1))
            own, adj = faces[i], across[i]
            at = (own == j)[None, None, :, :, None]
            pos = np.searchsorted(i, adj).clip(0, len(i) - 1)
            moves = (i[pos] == adj)[..., None] # The neighbour across is one of the node's own triangles.
            def folds(Q): # Per frame and edge of the node's triangles: the two triangles there face apart.
                n = unit(Q)
                return ((n[..., :, None, :] * np.where(moves, n[..., pos, :], N[:, adj])).sum(-1) <= 0) & (adj >= 0)
            Q = C[:, own]
            best, fold0 = smallest_angle(Q).min(), folds(Q).sum()
            length = np.linalg.norm(Y[own] - np.roll(Y[own], 1, 1), axis=-1).mean()
            step = 0.25 * length
            for _ in range(30): # At most 30 tries per node and pass; most stop after a few halvings.
                if step < 0.02 * length: break
                a, b, c = X[tri[j - k]]
                u = (b - a) / np.linalg.norm(b - a)
                v = np.cross(np.cross(b - a, c - a), u)
                cand = Y[j] + step * (turn.real[:, None] * u + turn.imag[:, None] * v / np.linalg.norm(v))
                ct, cw = on_surface(scene, X, tR, cand)
                P = (cw[:, None, :, None] * old[:, ct].transpose(1, 0, 2, 3)).sum(2) # (candidates, frames, 3)
                Qc = np.where(at, P[:, :, None, None, :], Q[None])
                ok = (np.linalg.norm((cw[:, :, None] * X[ct]).sum(1) - cand, axis=1) < 0.5 * step) \
                    & (folds(Qc).sum((1, 2, 3)) <= fold0) # Not over a rim or a fold of the reference; no new fold.
                score = np.where(ok, smallest_angle(Qc).min((1, 2)), -1)
                m = score.argmax()
                if score[m] > best + 0.01:
                    best, tri[j - k], w[j - k], Q, C[:, j] = score[m], ct[m], cw[m], Qc[m], P[m]
                    Y[j], N[:, i], fold0 = cw[m] @ X[ct[m]], unit(Qc[m]), folds(Qc[m]).sum()
                else: step /= 2
    return tri, w

def apply_remesh(obj, keep, tri, w, faces):
    """Replace the basal region and the Übergang of a frame: keep the nodes keep, add per new node the mix w of the nodes
    tri, add the triangles faces (indices into keep, then the new nodes). The nodes end in that order."""
    bm = transfer_data_to_mesh(obj)
    bm.verts.ensure_lookup_table()
    co = np.array([v.co[:] for v in bm.verts]) # Local coordinates: a mix of nodes is the same in any frame of reference.
    new = (w[:, :, None] * co[tri]).sum(1)
    stay = np.zeros(len(co), bool)
    stay[keep] = True
    verts = [bm.verts[i] for i in keep]
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not stay[v.index]], context='VERTS') # Also their triangles.
    verts += [bm.verts.new(p) for p in new]
    for f in faces: bm.faces.new([verts[i] for i in f])
    bmesh.ops.delete(bm, geom=[e for e in bm.edges if not e.link_faces], context='EDGES') # Old edges between two kept nodes.
    for i, v in enumerate(verts): v.index = i
    bm.verts.sort(key=lambda v: v.index) # Blender puts new nodes where deleted ones were; this restores keep, then new.
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()

class MESH_OT_Ventricle_Sort(bpy.types.Operator):
    """Sort ventricles by volume starting with ESV"""
    bl_idname = 'heart.sort_ventricles'
    bl_label = 'Sort ventricles by volume starting with ESV.'
    def execute(self, context):
        if not sort_ventricles(context.selected_objects): return{'CANCELLED'}
        return{'FINISHED'}

def sort_ventricles(selected_objects):
    """Sort ventricles by volume starting with minimal volume (End-systolic volume)"""
    cons_print(f"Sorting ventricle geometries starting in End-systolic state.")
    volumes = compute_volumes(selected_objects, False)
    val, idx = min((val, idx) for (idx, val) in enumerate(volumes))
    # Free up names by renaming the objects to temporary names.
    for counter, obj in enumerate(selected_objects): obj.name = f"temp_ven_{counter}" 
    # Re-arrange names of ventricles.
    for old_index, obj in enumerate(selected_objects): 
        if old_index < idx: new_index = old_index - idx + len(volumes) # If index would go below 0 revert to the other side of the list.
        else:new_index = old_index - idx 
        obj.name = f"ventricle_{new_index}" # Rename selected objects.

class MESH_OT_Ventricle_Interpolation(bpy.types.Operator): 
    """(Linearly) Interpolate ventricle geometry to a larger amount of timesteps"""
    bl_idname = 'heart.ventricle_interpolation'
    bl_label = 'Interpolate selected objects.'
    def execute(self, context):
        if not interpolate_ventricle(context): return{'CANCELLED'}
        return{'FINISHED'}
    
def interpolate_ventricle(context):
    """Interpolate selected objects to n(frames_ventricle) objects"""
    cons_print("Interpolating ventricle geometries...")
    selected_objects = context.selected_objects
    for counter, obj in enumerate(selected_objects): obj.name = f"z_ven_{counter}" # Rename selected objects.
    # Compute timesteps before and after interpolation.
    timestep_original = context.scene.time_rr / len(selected_objects) 
    timestep_int = context.scene.time_rr / (context.scene.frames_ventricle) 
    int_objects = []
    # Copy first object and add it to the end of the object list to be able to interpolate between the last timestep and the first.
    initial_obj = copy_object(selected_objects[0].name, f"z_ven_{len(selected_objects)}")
    selected_objects.append(initial_obj)
    for i in range(context.scene.frames_ventricle): 
        if i == 0: # Exceptions for first object, since it doesn not have to be interpolated.
           int_objects.append(copy_object(selected_objects[0].name, 'ventricle_0')) 
           continue # Skip further functionality and fo straight to the second iteration.
        # Compute indices of the objects used in the current interpolation.
        current_time = (i) * timestep_int
        object_one_index = math.floor(current_time / timestep_original) # Find first object in the current timestep.
        object_one = selected_objects[object_one_index]
        object_two = selected_objects[object_one_index + 1]
        # Interpolate chosen objects using an interpolation factor defining how strongly each object influences the resulting object after interpolation.
        int_factor = (current_time - (object_one_index * timestep_original)) / timestep_original 
        int_obj = interpolate_two_object(object_one, object_two, int_factor, new_obj_index=i) 
        # Add the interpolated object to the list of interpolated objects.
        if not int_obj: # Exception when object could not be interpolated.
            cons_print(f"Problem during interpolation of timestep: {i}.")
            return False
        int_obj.select_set(True)
        int_objects.append(int_obj)
    for i in range(len(selected_objects)): bpy.data.objects.remove(bpy.data.objects[f"z_ven_{i}"], do_unlink=True) # Cleanup: Delete original objects.
    return int_objects

def interpolate_two_object(object_one, object_two, int_factor, new_obj_index):
    """Interpolate two objects using an interpolation factor"""
    # Get list of node coordinates for both objects.
    coords_one = get_object_vertices(object_one)
    coords_two = get_object_vertices(object_two)
    if len(coords_one) != len(coords_two): # Check if both objects have the same amount of nodes.
        cons_print("Tried interpolating objects with deviating amount of nodes.")
        return False
    # Compute interpolation for all nodes.
    int_coords = []
    for index in range(len(coords_one)):
        vec_int = coords_one[index] + (coords_two[index] - coords_one[index]) * int_factor # Interpolation of a single node.
        int_coords.append(vec_int)
    # Create new object by copying the first object and change the nodes coordinates to the interpolated node coordinates.
    int_obj = copy_object(object_one.name, f"ventricle_{new_obj_index}") # Copy object_one to create object between original timeframes.
    bpy.context.view_layer.objects.active = int_obj # Set new object as active object.
    change_object_vertices(int_obj, int_coords) # Change node coordinates.
    return int_obj
    
def get_object_vertices(obj):  
    """Return list of vertex coordinates of an object"""
    if obj.mode == 'EDIT': bpy.ops.object.mode_set() # Change to object mode if in edit mode to be able to use obj.data.vertices.
    coords = []
    for v in obj.data.vertices: coords.append(obj.matrix_world @ v.co)
    return coords

def change_object_vertices(obj, vertices):
    """Change object vertices with a list of vertices"""
    bpy.ops.object.mode_set(mode='EDIT')
    bm = bmesh.from_edit_mesh(obj.data) # Transfer data to mesh.
    for v in bm.verts: v.co = vertices[v.index] # Change vertices.
    bpy.ops.object.mode_set(mode='OBJECT')

class MESH_OT_Add_Vessels_Valves(bpy.types.Operator):
    """Create objects for aorta, atrium and valves"""
    bl_idname = 'heart.add_vessels_valves'
    bl_label = 'Create objects for aorta, atrium and valves.'
    def execute(self, context):
        if valve_template_shapes(self, context) is None: return {'CANCELLED'} # Stop before anything is built while imperm templates are left.
        add_vessels_and_valves(context)
        return{'FINISHED'}
    
def add_vessels_and_valves(context): 
    """Create objects for aorta, atrium and valves and leave everything built selected, ready for the export"""
    bpy.ops.object.select_all(action='DESELECT') # The steps below apply the transformation of every selected object.
    add_aorta(context)
    add_atrium(context)
    # Porous mitral valve are only inserted in the porous medium approach. For the interpolated mitral valve approach the mitral valve becomes part of the ventricle. Aortic valve is not inserted in A3.
    # imperm is merged into res in the .blend (tools/merge_imperm_into_res.py); get_valve_data() stops while it is left.
    if context.scene.approach == 4 or context.scene.approach == 5: create_porous_valve_zones(context, 'Aortic', ['A4_AV_perm', 'A4_AV_res']) 
    if context.scene.approach == 4: create_porous_valve_zones(context, 'Mitral', ['A4_MV_perm', 'A4_MV_res']) 
    select_objects(built_frames(context.scene.collection.objects) + context.selected_objects)

def add_atrium(context):
    """Copy atrium and place it above the mitral valve as a separate object"""
    # Choose the atrium fitting the current case.
    atrium = copy_object(f"A{context.scene.approach}_Atrium", "atrium")
    atrium.select_set(True)
    bpy.context.view_layer.objects.active = atrium
    scale_rotate_translate_object(context, atrium, "Mitral", ratio=1)
    triangulate_mesh_object(atrium, quad_method='BEAUTY', source="add_atrium") # A5_Atrium ships one quad; A3/A4 are already triangles.
    return atrium

def add_aorta(context):
    """Copy aorta and place it above the aortic valve as a separate object"""
    aorta = copy_object(f"A{context.scene.approach}_Aorta", "aorta")
    aorta.select_set(True)
    bpy.context.view_layer.objects.active = aorta
    scale_rotate_translate_object(context, aorta, "Aortic", ratio=1)
    triangulate_mesh_object(aorta, quad_method='BEAUTY', source="add_aorta") # A5_Aorta ships 64 quads; A3/A4 are already triangles.
    return aorta

def create_porous_valve_zones(context, valve_mode, valve_strings):
    """Add separate porous zone objects (valves, atrium and aorta) into workspace"""
    # Set up object name after insertion.
    if valve_mode == 'Aortic':
        valve_substring = "av"
    elif valve_mode == 'Mitral':
        valve_substring = "mv"
    else: return False
    obj_types = ["_perm", "_res"] # Collection of valve types for name setup.
    for obj_str in valve_strings:
        for obj_type in obj_types:
            if obj_type in obj_str: new_name = f"{valve_substring}{obj_type}" # Combine substrings to string of new object.
        # Create new object by copying it from existing object.
        new_obj = copy_object(obj_str, new_name)
        new_obj.select_set(True)
        bpy.context.view_layer.objects.active = new_obj
        scale_rotate_translate_object(context, new_obj, valve_mode = valve_mode, ratio = 1)
        triangulate_mesh_object(new_obj, quad_method='BEAUTY', source="create_porous_valve_zones") # Guard against a template carrying n-gons.

# Objects shipped in GVR-Pipeline.blend. They are pipeline input, not pipeline output, so the guard
# below skips them. A*_AV_Hull carries 1152 quads on purpose: select_valve_vertices() copies it only
# to run is_inside() against and deletes the copy again, so triangulating it would move the
# closest_point_on_mesh() surface and change which vertices the valve orifice removes.
TEMPLATE_PREFIXES = ("A3_", "A4_", "A5_")

def face_vertex_group_names(obj, poly):
    """Names of every vertex group the corners of poly belong to"""
    return sorted({obj.vertex_groups[g.group].name for vi in poly.vertices for g in obj.data.vertices[vi].groups})

def mesh_face_signature(obj):
    """Fingerprint of an object's face topology, independent of face and corner order"""
    return tuple(sorted(tuple(sorted(poly.vertices)) for poly in obj.data.polygons))

def check_pipeline_triangulated(context, ventricles):
    """Return an error message if the reconstruction left a non-triangular face, or if the ventricle
    frames no longer share one topology. Return None when everything is in order.

    The frame check is not redundant: quad_method='FIXED' keeps quads deterministic across frames, but
    an n-gon falls back to ngon_method, and both 'BEAUTY' and 'EAR_CLIP' split it by geometry. The CFD
    export writes the connectivity once, from ventricles[0], and only the coordinates per frame, so
    frames that disagree on topology would be written out silently wrong.
    """
    for obj in bpy.data.objects:
        if obj.type != 'MESH' or obj.name.startswith(TEMPLATE_PREFIXES): continue
        for poly in obj.data.polygons:
            if len(poly.vertices) != 3:
                groups = ", ".join(face_vertex_group_names(obj, poly)) or "none"
                return (f"Quick reconstruction: non-triangular face {poly.index} in '{obj.name}' with "
                        f"{len(poly.vertices)} corners (vertex groups: {groups}).")
    if len(ventricles) > 1:
        vertex_counts = sorted({len(obj.data.vertices) for obj in ventricles})
        if len(vertex_counts) != 1:
            return (f"Quick reconstruction: ventricle frames disagree on vertex count {vertex_counts}. "
                    f"The CFD export needs one shared topology across all frames.")
        if len({mesh_face_signature(obj) for obj in ventricles}) != 1:
            return (f"Quick reconstruction: ventricle frames disagree on face topology. "
                    f"The CFD export needs one shared topology across all frames.")
    return None

def valve_template_shapes(operator, context):
    """Template outlines of the current approach, or None after reporting why they cannot be used (imperm left)"""
    try:
        return template_shapes(bpy, context.scene.approach)
    except TemplateError as e:
        cons_print(str(e))
        operator.report({'ERROR'}, str(e))
        return None

def report_valve_areas(operator, context, ventricles):
    """Compare the built valve areas with calculate_valve_diameters.py and print the result.

    Warns only: a deviation is reported in the System Console and as a warning, but never aborts.
    """
    _cons_rule("Valve area check")
    try:
        ok, lines, short = run_valve_area_check(context, ventricles)
    except Exception as e: # The check must never break a finished reconstruction.
        msg = f"Valve area check failed: {e}"
        cons_print(msg)
        operator.report({'WARNING'}, msg)
        return False
    for line in lines: cons_print(line)
    operator.report({'INFO'} if ok else {'WARNING'}, short)
    return ok

class MESH_OT_check_valve_areas(bpy.types.Operator):
    """Compare the built mitral and aortic valve areas with the areas fitted by 'Calculate valve sizes' (summary.csv)"""
    bl_idname = 'heart.check_valve_areas'
    bl_label = 'Check valve areas'
    def execute(self, context):
        ventricles = find_ventricle_objects(context.selected_objects)
        if not ventricles: # Nothing selected: take all top-level ventricle frames of the scene.
            ventricles = find_ventricle_objects([o for o in context.scene.objects if o.parent is None and o.name.startswith("ventricle_")])
        if not ventricles:
            msg = "Check valve areas: no ventricle objects (ventricle_<n>) found."
            cons_print(msg)
            self.report({'ERROR'}, msg)
            return {'CANCELLED'}
        report_valve_areas(self, context, ventricles)
        return {'FINISHED'}

class MESH_OT_Quick_Recon(bpy.types.Operator):
    """Quick geometrical reconstruction of all ventricles containing all steps of the reconstruction algorithm in one execution"""
    bl_idname = 'heart.quick_recon'
    bl_label = 'Quick geometrical reconstruction of all ventricles containing all steps of the reconstruction algorithm in one execution.'
    def execute(self, context):
        if valve_template_shapes(self, context) is None: return {'CANCELLED'} # Stop before anything is built while imperm templates are left.
        if built_frames_left(context): return report_error(self, ALREADY_BUILT)
        if context.scene.approach == 5:
            if not interpolate_ventricle(context): return{'CANCELLED'} # Interpolate ventricle geometry.
        # Remember the ventricles by name: mesh_connect_apical_and_basal() clears the selection, and the
        # guard below still needs to compare all frames against each other.
        ventricle_names = [obj.name for obj in find_ventricle_objects(context.selected_objects)]
        remove_multiple_basal_region(context) # Remove old basal region.
        notes = []
        try:
            if not mesh_create_basal(context): return{'CANCELLED'}# Operations to create basal region of the ventricle containing valve orifices.
            if not mesh_connect_apical_and_basal(context, notes): return {'CANCELLED'} # Connect apical regions with corresponding bassal regions.
        except PipelineError as err: return report_error(self, err)
        add_vessels_and_valves(context) # Add surrounding objects including aorta, atrium and valves.
        ventricles = [bpy.data.objects[name] for name in ventricle_names if name in bpy.data.objects]
        error = check_pipeline_triangulated(context, ventricles)
        if error:
            cons_print(error)
            self.report({'ERROR'}, error)
            return {'CANCELLED'}
        report_valve_areas(self, context, ventricles) # Warn only if the built valve areas differ from 'Calculate valve sizes'.
        for note in notes: self.report({'WARNING'}, note) # Last, so the status bar shows it.
        return{'FINISHED'}

def cleanup_basal_region(context):
    """Remove basal regions as part of the reconstruction pipeline cleanup"""
    if context.scene.approach == 3 or context.scene.approach == 4: amount_basal_regions=1
    else: amount_basal_regions=5
    for i in range(amount_basal_regions): bpy.data.objects.remove(bpy.data.objects["basal_" + str(i)], do_unlink=True)
    
class MESH_DEV_volumes(bpy.types.Operator):  
    """Compute volumes of selected objects"""
    bl_idname = 'heart.dev_volumes'
    bl_label = 'Compute volumes of selected objects.'
    def execute(self, context):
        compute_volumes(bpy.context.selected_objects, True)
        return{'FINISHED'}

def compute_volumes(objects, bool_print):
    """Print each volume and surface area of a given list of objects"""
    volumelist = []
    for obj in objects:
        volume, area = compute_volume_area(obj)
        volumelist.append(volume)
        if bool_print: cons_print(f"{obj.name} with volume: {round(volume/1000, 4)} ml and surface area: {round(area/100, 4)} mm^2.")
    if bool_print:
        cons_print(f"Max volume (EDV): {max(volumelist)/1000} ml at position: {volumelist.index(max(volumelist))}")  
        cons_print(f"Min volume (ESV): {min(volumelist)/1000} ml at position: {volumelist.index(min(volumelist))}")  
        cons_print(f"Stroke volume: {(max(volumelist)-min(volumelist))/1000} ml")
        cons_print(f"Volumelist: {volumelist}")
    return volumelist

def compute_volume_area(obj):
    """Return volume and surface area of object of object"""  
    # Transfer object into mesh.
    bm = transfer_data_to_mesh(obj)
    # Compute volume and surface area.
    volume = bm.calc_volume(signed=True) 
    area = sum(f.calc_area() for f in bm.faces)
    bm.free()
    return volume, area

class MESH_DEV_indices(bpy.types.Operator):
    """Print indices of selected nodes and print the total number of selected nodes"""
    bl_idname = 'heart.dev_indices'
    bl_label = 'Print indices of selected nodes and print the total number of selected nodes.'
    def execute(self, context):
        if not get_selected_objects_vertices(context): return{'CANCELLED'}
        return{'FINISHED'}
    
def get_selected_objects_vertices(context):
    """Return indices of currently selected vertices"""
    if bpy.context.mode != 'EDIT': bpy.ops.object.mode_set(mode='EDIT') # Toggle to edit mode.
    obj = context.object
    bm = bmesh.from_edit_mesh(obj.data)
    verts = []
    for v in bm.verts:
        if v.select:
            vertice_coords = obj.matrix_world @ v.co # Transform to global coordinate system.
            cons_print(f"Vertex {v.index} at ({round(vertice_coords.x, 2)}|{round(vertice_coords.y, 2)}|{round(vertice_coords.z, 2)})")
            verts.append(v)
    cons_print(f"Amount of selected vertices: {len(verts)}")
    return verts

class MESH_DEV_edge_index(bpy.types.Operator): 
    """Print edge index between two selected indices"""
    bl_idname = 'heart.dev_check_edges'
    bl_label = 'Print edge index between two selected indices.'
    def execute(self, context):
        if not check_edge(context): return{'CANCELLED'}
        return{'FINISHED'}

def check_edge(context):
    """Print edge index between two selected indices"""
    # Read selected vertices.
    obj = context.edit_object
    me = obj.data
    bm = bmesh.from_edit_mesh(me)
    if hasattr(bm.verts, "ensure_lookup_table"): bm.verts.ensure_lookup_table()
    verts = [v for v in bm.verts if v.select] # Get selected vertices.
    # Only two vertices may be selected.
    if len(verts) != 2:
        cons_print(f"Select exactly two vertices.")
        return False
    # Check edge connectivity between vertices and print out result.
    V1 = verts[0] # Define vertices one and two.
    V2 = verts[1]
    for e in V1.link_edges: 
        if e.other_vert(V1) is V2:
            cons_print(f"Vertex indices : {V1.index}, {V2.index} with edge index: {e.index}.")
            return e.index
    cons_print(f"Nodes not connected.")
    return False

class MESH_OT_check_node_connectivity(bpy.types.Operator):
    """Check node connectivity between all selected objects"""
    bl_idname = 'heart.dev_check_node_connectivity'
    bl_label = 'Check node connectivity between all selected objects.'
    def execute(self, context):
        error = check_node_connectivity(context)
        if error: self.report({'ERROR'}, error)
        return{'FINISHED'}

def check_node_connectivity(context):
    """Check node-connectivity between all selected objects. Return None if they pass, else the printed error text."""
    def fail(text):
        text = "Node-connectivity check failed: " + text
        cons_print(text)
        return text
    vertices, edges, faces = ([] for i in range(3))
    for i, obj in enumerate(context.selected_objects):
        deselect_object_vertices(obj)
        # Check for vertices with only two neighbour vertices.
        me = obj.data
        bpy.ops.object.mode_set(mode='EDIT') 
        bm = bmesh.from_edit_mesh(me)
        # Select vertices in edge loop with only two connecting vertices.
        for v in bm.verts:
            if len(get_neighbour_vertices(v)) <= 2: 
                error = fail(f"object '{obj.name}' has a vertex with only 2 neighbour vertices (index {v.index}, at "
                             f"{obj.matrix_world @ v.co}). It is selected.") # Before object mode, which frees v.
                v.select = True
                bm.select_flush_mode()
                me.update()
                bpy.ops.object.mode_set(mode='OBJECT')
                return error
        # Every edge must lie on exactly two faces: the surface is closed.
        bad_edges = [e for e in bm.edges if len(e.link_faces) != 2]
        open_edges = sum(len(e.link_faces) < 2 for e in bad_edges) # Counted here: the edges are gone in object mode.
        for e in bad_edges: e.select = True
        # Return to object mode and update the mesh to the object.
        bm.select_flush_mode()   
        me.update()
        bpy.ops.object.mode_set(mode='OBJECT') 
        if bad_edges:
            return fail(f"object '{obj.name}' is not closed: {open_edges} open edges and {len(bad_edges) - open_edges} "
                        "edges on more than two faces. They are selected.")
    # Initialize the list of vertices, edges and faces each with their respective connecting vertices.
        if i == 0:
            first = obj.name
            for v in obj.data.vertices: vertices.append(v.index)
            for e in obj.data.edges: edges.append([e.index, e.vertices[0] , e.vertices[1]])
            for f in obj.data.polygons: faces.append([f.index, f.vertices[0], f.vertices[1], f.vertices[2]])
        else:
    # Checks for the length of vertices, edges and faces.
            # Check if the amount of vertices matches.
            if len(obj.data.vertices) != len(vertices):
                return fail(f"object '{obj.name}' has another number of vertices than '{first}'.")
            # Check if the amount of edges matches.
            if len(obj.data.edges) != len(edges):
                return fail(f"object '{obj.name}' has another number of edges than '{first}'.")
            # Check if the amount of faces matches.
            if len(obj.data.polygons) != len(faces):
                return fail(f"object '{obj.name}' has another number of faces than '{first}'.")
    # Connectivity checks. 
            # Face-connectivity check.
            for counter, f in enumerate(obj.data.polygons):
                if not (faces[counter][0] == f.index and faces[counter][1]== f.vertices[0] and faces[counter][2] ==  f.vertices[1] and faces[counter][3] ==  f.vertices[2]):
                    f.select = True # Select problematic face.
                    return fail(f"object '{obj.name}' differs from '{first}' at face {f.index} (centre {f.center}).")
            # Edge-connectivity check.
            for counter, e in enumerate(obj.data.edges):
                if not (edges[counter][0] == e.index and edges[counter][1]== e.vertices[0] and edges[counter][2] ==  e.vertices[1]):
                    e.select = True # Select problematic edge.
                    return fail(f"object '{obj.name}' differs from '{first}' at edge {e.index}.")
    cons_print(f"Node-connectivity matched for all {len(context.selected_objects)} selected elements.")
    return None

class MESH_OT_ApproachSelection(bpy.types.Operator):
    """Select approach"""
    bl_label = "Select approach"
    bl_idname = "wm.approach_selection"
    
    approach_enum : bpy.props.EnumProperty(
        name= "Select approach",
        description= "Select approach",
        items= [('Op_A3', 'Porous jump (A3)', 'Interpolated MV (A5)'),
                ('Op_A4', 'Porous Medium (A4)', 'Interpolated MV (A5)'),
                ('Op_A5', 'Interpolated MV (A5)', 'Interpolated MV (A5)')
                ]
    ) 
    def invoke(self, context, event):
        wm = context.window_manager
        return wm.invoke_props_dialog(self)
    
    def draw(self, context):
        layout = self.layout
        layout.prop(self, "approach_enum")
        
    def execute(self, context):
        if self.approach_enum == "Op_A3": context.scene.approach = 3
        if self.approach_enum == "Op_A4": context.scene.approach = 4
        if self.approach_enum == "Op_A5": context.scene.approach = 5
        return {'FINISHED'} 

class MESH_DEV_color_min_dist(bpy.types.Operator):
    """Color all faces of the currently selected object with the minimal distance to a reference object 'ref_obj'. The colors range from blue to red (0-1) and are normalized with the maximum over all minimal distances"""
    bl_idname = 'heart.color_min_dist'
    bl_label = 'Color an object with its facewise minimal distance to a reference object'
    def execute(self, context):
        if not color_min_dist(context): return{'CANCELLED'}
        return{'FINISHED'}
    
def compute_colors(distances):
    """Compute face colors for the normalized distance value."""
    colors = []
    for dist in distances:
        if dist <= 0.5: colors.append([ 2 * dist , 2 * dist  , 1   , 1 ])
        else: colors.append([ 1 , 1 - (2 * dist - 1) , 1 - (2 * dist - 1) , 1 ])
    return colors
    
def get_face_centers_of_object(obj):
    """Return all face centers of an object as a numpy vector."""
    obj_face_centers = []
    long_shift = obj.get("long_shift", 0)
    if long_shift == 0: # Object without longitudinal shift
        for obj_face in obj.data.polygons:
            objFacePos = obj_face.center
            face_vector_np = np.array([objFacePos.x, objFacePos.y, objFacePos.z])
            obj_face_centers.append(face_vector_np)
    else: # Object with longitudinal shift
        for obj_face in obj.data.polygons:
            objFacePos = obj_face.center
            face_vector_np = np.array([objFacePos.x, objFacePos.y, objFacePos.z - long_shift])
            obj_face_centers.append(face_vector_np)
    return obj_face_centers

def compute_norm_face_distances(ico_obj_face_centers, other_obj_face_centers): 
    """Compute the normalized minimal distance for each face of on object to any dace of another object"""
    distances = []
    # Compute all distances minimum face distances between one face of a chosen abject to any face of another object
    for ico_face_center in ico_obj_face_centers: distances.append(compute_min_face_distance(ico_face_center, other_obj_face_centers))
    max_dist = max(distances)
    cons_print(f"Maximum distance: {max_dist}")
    for index, dist in enumerate(distances): distances[index] = dist / max_dist # Normalize distances.
    return distances

def compute_min_face_distance(ico_face_center, other_obj_face_centers):
    """Find minimum distance of a given face to any face of a given body."""
    dist = 1000000
    for other_face_center in other_obj_face_centers:
        curr_dist = compute_distance(ico_face_center, other_face_center)
        if curr_dist < dist: dist = curr_dist
    return dist

# Njit decorator to run this at machine speed
@nb.njit
def compute_distance(ico_face_center, other_face_center):
    """Efficiently compute distance between two vectors"""
    return np.linalg.norm(ico_face_center - other_face_center)

def color_min_dist(context):
    """Color an object with its facewise minimal distance to a reference object"""
    cons_print(f"Coloring minimal face distance for obj.")
    # Deselect object vertices and faces
    if context.active_object: ico_object = context.active_object
    else: 
        cons_print(f"No active object. Terminating coloring function.")
        return False
    deselect_object_vertices(context.active_object) # Deselect vertices
    ico_object.data.materials.clear()# Clear material slots
    # Switch to edit mode
    bpy.ops.object.editmode_toggle()
    # Set geometry data from mesh object
    ico_bmesh = bmesh.from_edit_mesh(ico_object.data)
    other_obj = bpy.data.objects["ref_obj"]
    # Create list of the face centers of both objects.
    ico_obj_face_centers = get_face_centers_of_object(ico_object)
    other_obj_face_centers = get_face_centers_of_object(other_obj)
    # Compute colors and normalize them
    distances = compute_norm_face_distances(ico_obj_face_centers, other_obj_face_centers)
    colors = compute_colors(distances)
    # Iterate through each face of the mesh to color the faces
    for index, face in enumerate(ico_bmesh.faces):
        # create a new material
        mat = bpy.data.materials.new(name=f"face_{face.index}")
        mat.diffuse_color = colors[index]
        # Add the material to the object and set it active
        ico_object.data.materials.append(mat)
        ico_object.active_material_index = face.index
        # Select the face and assign the active material
        face.select = True
        bpy.ops.object.material_slot_assign()
        face.select = False
    # Turn off edit mode
    bpy.ops.object.editmode_toggle()

class MESH_DEV_test(bpy.types.Operator):
    """Test function for development"""
    bl_idname = 'heart.test'
    bl_label = 'Empty test function'
    def execute(self, context):
        test_function(context)
        return{'FINISHED'}

def test_function(context):
    """Empty test function"""
    cons_print(f"Running test function")

#-----

#PANELS

#-----

class PANEL_Files(bpy.types.Panel):
    bl_label = "File Management"
    bl_idname = "PT_File_tools"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'GVR-Pipeline'
    bl_option = {'DEFAULT_CLOSED'}
    def draw(self, context):
        layout = self.layout

        # Load all case settings from a log: the first step when switching cases
        row = layout.row()
        row.operator('heart.load_settings', text="Load settings", icon='PRESET')

        # Import button
        row = layout.row()
        layout.operator('heart.import_ventricle', text= "Import ventricles", icon= "IMPORT")

        # Import folder path selector
        row = layout.row()
        row.prop(context.scene, "ventricle_import_dir", text="Import folder")
        
        # Quick reset
        row = layout.row()
        layout.operator('heart.quick_reset', text="Quick reset", icon="FILE_REFRESH")

        # Export button
        row = layout.row()
        layout.operator('heart.export_ventricle', text= "Export ventricle", icon = 'EXPORT')

        # Export folder path selector
        row = layout.row()
        row.prop(context.scene, "ventricle_export_dir", text="Export folder")

class PANEL_Position_Ventricle(bpy.types.Panel):
    bl_label = "Ventricle position (mm)"
    bl_idname = "PT_Ventricle"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'GVR-Pipeline'
    bl_option = {'DEFALUT_CLOSED'}
    def draw(self, context):
        layout = self.layout 
        row = layout.row()
        row.prop(context.scene, 'pos_top', text="Basal (Top)")  
        row = layout.row()
        props = layout.operator('heart.get_point', text= "Select basal node")
        props.point_mode = "Top"
        row = layout.row()
        row.prop(context.scene, 'pos_bot', text="Apex (bottom)")    
        row = layout.row()
        props = layout.operator('heart.get_point', text= "Select apex node")
        props.point_mode = "Bot"
        row = layout.row()
        row.prop(context.scene, 'pos_septum', text="Septum (side)")  
        row = layout.row()
        props = layout.operator('heart.get_point', text= "Select node at septum")
        props.point_mode = "Septum"  
        row = layout.row()
        row = layout.row()
        layout.operator('heart.ventricle_rotate', text= "Translate and rotate", icon = 'CON_ROTLIKE')

class PANEL_Valves(bpy.types.Panel):
    bl_label = "Valve options"
    bl_idname = "PT_Valves"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'GVR-Pipeline'
    bl_option = {'DEFALUT_CLOSED'}
    def draw(self, context):
        layout = self.layout
        row = layout.row()
        row.label(text= "Mitral valve", icon = 'META_ELLIPSOID')  
        row = layout.row()
        row.prop(context.scene, 'translation_mitral', text="Translation(mm)", icon='META_ELLIPSOID')
        row = layout.row()
        row.prop(context.scene, 'angle_mitral', text="Angle", icon='META_ELLIPSOID')
        row = layout.row()
        row.prop(context.scene, 'mitral_width', text="MV width (mm)", icon='META_ELLIPSOID')
        row = layout.row()
        row.prop(context.scene, 'mitral_depth', text="MV depth (mm)")
        row = layout.row()
        ratio = context.scene.mitral_width / context.scene.mitral_depth
        text = f"width/depth = {ratio:.2f} (R_target {context.scene.valve_R_target:.2f})"
        if ratio_in_band(ratio): row.label(text=text)
        else: row.label(text=f"{text}, outside {BAND_TEXT}", icon='ERROR')
        row = layout.row()
        row.label(text= "Aortic valve", icon = 'MESH_CIRCLE')   
        row = layout.row()
        row.prop(context.scene, 'translation_aortic', text="Translation(mm)")
        row = layout.row()
        row.prop(context.scene, 'angle_aortic', text="Angle")
        row = layout.row()
        row.prop(context.scene, 'aortic_diameter', text="AV diameter (mm)", icon='META_BALL')
        if dev_env_tools:
            # Calculate valve sizes
            row = layout.row()
            row.operator('heart.calculate_valve_diameter', text = "Calculate valve sizes", icon = "MESH_CIRCLE")
            row = layout.row()
            row.prop(context.scene, 'valve_R_target', text="R_target")
            row = layout.row()
            layout.operator('heart.build_valve',  text= "Add valve interface nodes", icon = 'PROP_OFF')
            row = layout.row()
            layout.operator('heart.support_struct',  text= "Build support structure around valves", icon = 'PROP_ON')
        row = layout.row()
        row.label(text= "Valve area check")
        row = layout.row()
        row.prop(context.scene, 'valve_check_tolerance', text="Tolerance")
        if dev_env_tools: # The check operator is a development tool; Quick reconstruction runs the check anyway.
            row = layout.row()
            row.operator('heart.check_valve_areas', text= "Check valve areas", icon = 'MESH_CIRCLE')
                
class PANEL_Poisson(bpy.types.Panel): 
    bl_label = "Poisson Surface Reconstruction"
    bl_idname = "PT_Poisson"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'GVR-Pipeline'
    bl_option = {'DEFALUT_CLOSED'}
    def draw(self, context):
        layout = self.layout      
        row = layout.row()
        layout.operator('heart.poisson', text= "Apply Poisson surface reconstruction", icon = 'PROP_ON')
        row = layout.row()
        layout.operator('heart.create_valve_orifice', text= "Create valve orifices", icon = 'ALIASED')
        row = layout.row()
        layout.operator('heart.connect_valve', text= "Connect valves to orifices", icon = 'ANTIALIASED')
   
class PANEL_Setup_Variables(bpy.types.Panel):
    bl_label = "Algorithm setup variables"
    bl_idname = "PT_test"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'GVR-Pipeline'
    bl_option = {'DEFALUT_CLOSED'}
    def draw(self, context):
        layout = self.layout   
        row = layout.row()
        row.prop(context.scene, 'remove_basal_threshold', text="Threshold for basal region removal") 
        row = layout.row()
        row.prop(context.scene, 'mean_reference', text="Use mean instead of max volume as reference") 
        row = layout.row()
        row.label(text= "Interpolation variables") 
        row = layout.row()
        row.prop(context.scene, 'time_rr', text="Time RR-duration") 
        row = layout.row()
        row.prop(context.scene, 'time_diastole', text="Time diastole") 
        row = layout.row()
        row.prop(context.scene, 'frames_ventricle', text="Frames after interpolation") 
        row = layout.row()
        row.label(text= "Advanced setup variables", icon = 'HOME') 
        row = layout.row()
        row.prop(context.scene, 'poisson_depth', text="Depth of poisson reconstruction algorithm") 
        row = layout.row()
        row.prop(context.scene, "final_sm_iter", text="Volume preserving smoothing iterations")
        col = layout.column()
        col.enabled = context.scene.approach == 5 # Approaches 3 and 4 build the Übergang without these.
        col.label(text= "Connection initialization variables (approach 5 only)")
        col.prop(context.scene, "connection_twist", text="Twist during connecting algorithm")
        col.prop(context.scene, "inset_faces_refinement_steps", text="Refinement steps for insetting faces")
        col.label(text= "Connection smoothing variables (approach 5 only)")
        col.prop(context.scene, "max_con_sm_iter", text="Maximum smoothing iterations")
        col.prop(context.scene, "min_con_sm_iter", text="Minimum smoothing iterations")
        col.prop(context.scene, "sm_reps", text="Smoothing repetitions")
        col.prop(context.scene, "con_fade_percentage", text="Smoothing fade-out share of apical height")

class PANEL_Pipeline(bpy.types.Panel):
    bl_label = "Geometric ventricle reconstruction pipeline"
    bl_idname = "PT_Pipeline"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'GVR-Pipeline'
    bl_option = {'DEFALUT_CLOSED'}
    def draw(self, context):
        layout = self.layout
        row = layout.row()
        row.label(text= "Setup pipeline", icon = 'SETTINGS')
        row = layout.row()
        layout.operator('heart.sort_ventricles', text= "Sort volumes", icon = 'EVENT_F1')
        row = layout.row()
        row.label(text= "Setup ventricle position and rotation", icon = 'EVENT_F2')
        row = layout.row()
        row.label(text= "Setup valves", icon = 'EVENT_F3')
        row = layout.row()
        row.label(text= "Setup algorithm variables", icon = 'EVENT_F4')
        row = layout.row()
        row.label(text= f"Current approach: A{context.scene.approach}")
        row = layout.row()
        layout.operator("wm.approach_selection", icon = 'EVENT_F5')
        row = layout.row()
        if context.scene.approach == 5:
            layout.operator('heart.ventricle_interpolation', text= "Interpolate ventricle", icon = 'EVENT_F6')
            row = layout.row()
        row.label(text= "Run pipeline", icon = 'PLAY')
        row = layout.row()
        row.operator('heart.remove_basal', text= "Remove basal region", icon = 'LIBRARY_DATA_OVERRIDE')  
        row = layout.row()
        layout.operator('heart.create_basal', text= "Create basal region", icon = 'SPHERECURVE')
        row = layout.row()
        layout.operator('heart.connect_apical_and_basal', text= "Connect basal and apical regions", icon = 'ORPHAN_DATA')
        row = layout.row()
        layout.operator('heart.add_vessels_valves', text= "Add atrium, aorta and valves", icon = 'HANDLE_AUTO')
        row = layout.row()
        layout.operator('heart.quick_recon', text= "Quick reconstruction", icon = 'HEART')

class PANEL_Dev_tools(bpy.types.Panel):
    bl_label = "Development tools"
    bl_idname = "PT_Dev_tools"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'GVR-Pipeline'
    bl_option = {'DEFAULT_CLOSED'}
    def draw(self, context):
        layout = self.layout
        row = layout.row()
        layout.operator('heart.dev_volumes', text= "Compute volumes", icon = 'MESH_CUBE')
        row = layout.row()
        layout.operator('heart.dev_indices', text= "Get vertex indices", icon = 'THREE_DOTS')
        row = layout.row()
        layout.operator('heart.dev_check_edges', text= "Get edge index", icon = 'ARROW_LEFTRIGHT')
        row = layout.row()
        layout.operator('heart.dev_check_node_connectivity', text= "Node-connectivity check", icon = 'MOD_PARTICLES') 
        # Color minimal distance button
        row = layout.row()
        layout.operator('heart.color_min_dist', text= "Color minimal distance to raw object", icon = 'COLORSET_04_VEC') 
        
        row = layout.row()
        layout.label(text='Comparison of volume curves')
        # Live mode: compare the current selection instead of an exported folder
        row = layout.row()
        row.prop(context.scene, "live_compare", text = "Live (current selection)")
        row = layout.row()
        row.enabled = context.scene.live_compare
        row.prop(context.scene, "live_delete_temp", text = "Delete temp after showing")
        # Plot STL setting file (disabled in live mode)
        row = layout.row()
        row.enabled = not context.scene.live_compare
        row.prop(context.scene, "plot_input_path", text = "Processed geometries")
        # Plot STL and display
        row = layout.row(align=True)
        row.operator('heart.plot_stl', text = "Show", icon = 'AXIS_FRONT')
        sub = row.row(align=True)
        sub.enabled = not context.scene.live_compare
        sub.operator('heart.save_plot_stl', text = 'Save', icon = 'DISK_DRIVE')
        # Topologically Transforming multiple object to all have the same topology by transforming one reference object into everything else
        row = layout.row(align=True)
        row.operator('heart.object_transform', text = "Transform Objects", icon = "SHAPEKEY_DATA")

#------

#BUTTONS


#----
_loaded_plan = None  # The plan of the last 'Load settings', shown by the 'Settings loaded' window.
_question = None  # The question of the last 'Load settings', asked by the window 'Load settings: which case?'.
_choice_items = []  # Blender needs the texts of a dynamic enum kept referenced in Python, else it shows garbage.

class MESH_OT_load_settings(bpy.types.Operator):
    """Load the case settings from an export, session or rotation log (.json) into the scene. For a log of another case, a window asks first: switch to its case or stay in the scene's case"""
    bl_idname = 'heart.load_settings'
    bl_label = 'Load settings'
    bl_options = {'REGISTER', 'UNDO'}

    filepath: bpy.props.StringProperty(name="File path", description="Export, session or rotation log to load", subtype='FILE_PATH')
    filter_glob: bpy.props.StringProperty(default="*.json", options={'HIDDEN'})

    def invoke(self, context, event):
        # Start in the case folder of the current Import folder, else next to the .blend.
        start = (session_log.resolve_case_dir(context.scene) if session_log else None) or os.path.dirname(bpy.data.filepath)
        if start:
            self.filepath = os.path.join(start, "")
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        global _question
        _cons_rule("Load settings")
        plan = _plan_load(self, context, self.filepath)
        if plan is None:
            return {'CANCELLED'}
        if isinstance(plan, load_settings.Question):  # another case: the window asks first, nothing is set here
            _question = plan
            _choice_items[:] = [(c, plan.label(c), plan.tooltip(c)) for c in plan.choices]
            cons_print("Asking which case: 'Switch' to the case of the log or 'Stay' in the case of the scene.")
            bpy.ops.heart.load_settings_choice('INVOKE_DEFAULT')  # no report: a WARNING would open a second popup
            return {'FINISHED'}
        _apply_plan(self, context, plan)
        return {'FINISHED'}

def _plan_load(op, context, path, choice=None):
    """plan_load() with the current scene values; None after reporting a broken or foreign file."""
    current = {}
    for name in scene_properties:
        value = getattr(context.scene, name)
        current[name] = value if isinstance(value, (str, bool, int, float)) else tuple(value) # Copy vectors before they change.
    try:
        return load_settings.plan_load(path, current, bpy.path.abspath, choice)
    except load_settings.SettingsLogError as err:
        msg = f"Load settings: nothing changed, '{path}' cannot be loaded: {err}"
        cons_print(msg)
        op.report({'ERROR'}, msg)
        return None

def _apply_plan(op, context, plan):
    """Set the planned values, then show the console lines, the status line and the window 'Settings loaded'."""
    global _loaded_plan
    for name, value in plan.values.items():
        setattr(context.scene, name, value)
    for window in context.window_manager.windows:  # setting from Python does not redraw the panels
        for area in window.screen.areas:
            area.tag_redraw()
    for line in plan.console_lines():
        cons_print(line)
    op.report({'INFO'}, plan.status())  # a WARNING would open a second popup over the window
    _loaded_plan = plan
    bpy.ops.heart.settings_loaded('INVOKE_DEFAULT')

def _mouse_to_middle(context):
    """Blender 3.1 opens a dialog hanging down from the mouse and takes no position: move the mouse first."""
    window = context.window
    window.cursor_warp(window.width // 2, window.height * 3 // 4)  # the dialog then sits about in the middle

class MESH_OT_load_settings_choice(bpy.types.Operator):
    """Ask whether to switch to the case of the loaded log or to stay in the case of the scene"""
    bl_idname = 'heart.load_settings_choice'
    bl_label = 'Load settings: which case?'
    # No REGISTER: 'Adjust Last Operation' would show the choice and load again on a change there.
    # UNDO: the values are set only here, so one Ctrl+Z brings back the state before loading.
    bl_options = {'UNDO', 'INTERNAL'}

    choice: bpy.props.EnumProperty(items=lambda self, context: _choice_items)  # drawn one by one with prop_enum

    def invoke(self, context, event):
        if _question is None:
            return {'CANCELLED'}
        self.choice = _question.default  # a dynamic enum takes no default text
        _mouse_to_middle(context)
        return context.window_manager.invoke_props_dialog(self, width=800)  # room for long folder paths under Switch

    def draw(self, context):
        layout = self.layout
        q = _question
        if q is None:
            return
        for line in q.lines():
            for part in textwrap.wrap(line, 80, break_on_hyphens=False):  # keep a folder like Ventricle-reconstruction-pipeline whole
                layout.label(text=part)
        for i, part in enumerate(textwrap.wrap(q.warning or "", 80)):
            layout.label(text=part, icon='ERROR' if i == 0 else 'BLANK1')
        layout.separator()
        for choice in (load_settings.SWITCH, load_settings.STAY):
            if choice not in q.choices:
                for i, part in enumerate(textwrap.wrap(q.reason or "", 80, break_on_hyphens=False)):
                    layout.label(text=part, icon='ERROR' if i == 0 else 'BLANK1')
                continue
            layout.prop_enum(self, "choice", choice)  # one by one, so each explanation stands under its choice
            for line in q.explanation(choice):
                layout.label(text=line, icon='BLANK1')
            if choice == load_settings.SWITCH:
                for label, folder in q.switch_folders:
                    # Blender cuts a text that is too long in the middle; 'or': an empty folder keeps its line
                    for i, part in enumerate(textwrap.wrap(folder, 110, break_on_hyphens=False) or [""]):
                        split = layout.split(factor=0.2)
                        split.label(text=label if i == 0 else "", icon='BLANK1')
                        split.label(text=part)
        layout.separator()
        layout.label(text="OK runs the selected choice. Esc or a click outside: nothing changes.")

    def execute(self, context):
        global _question
        q, _question = _question, None
        if q is None:
            return {'CANCELLED'}
        try:
            plan = _plan_load(self, context, q.path, self.choice)
        except ValueError:  # the choice is no longer offered: folders appeared or vanished while the window was open
            msg = "Load settings: nothing changed, the folders changed while the window was open: load again."
            cons_print(msg)
            self.report({'ERROR'}, msg)
            return {'CANCELLED'}
        if plan is None:
            return {'CANCELLED'}
        _apply_plan(self, context, plan)  # Blender closed the dialog before execute, so 'Settings loaded' can open
        return {'FINISHED'}

class MESH_OT_settings_loaded(bpy.types.Operator):
    """Show what 'Load settings' loaded, what it kept and what is left to do"""
    bl_idname = 'heart.settings_loaded'
    bl_label = 'Settings loaded'
    bl_options = {'INTERNAL'}

    def invoke(self, context, event):
        # Blender 3.1 dialogs have a fixed 'OK' button (no confirm_text before 4.1): OK means 'not now'.
        _mouse_to_middle(context)
        return context.window_manager.invoke_props_dialog(self, width=600)

    def draw(self, context):
        layout = self.layout
        plan = _loaded_plan
        if plan is None:
            return
        for line in plan.header:
            for part in textwrap.wrap(line, 80, break_on_hyphens=False):
                layout.label(text=part)
        for line in plan.notes:
            for i, part in enumerate(textwrap.wrap(line, 80)):
                layout.label(text=part, icon='ERROR' if i == 0 else 'BLANK1')  # one icon per note, not per line
        for title, lines in (("Kept", plan.kept), ("To do", plan.todo)):
            if not lines:
                continue
            box = layout.box()
            box.label(text=title)
            for line in lines:
                for part in textwrap.wrap(line, 80):
                    box.label(text=part)
                if line == load_settings.TODO_VALVE_SIZES:
                    if plan.import_dir:  # the loaded case's Import folder, as Calculate valve sizes reads it
                        box.operator('heart.calculate_valve_diameter', text="Calculate valve sizes now", icon='MESH_CIRCLE')
                    else:
                        box.label(text="Set the Import folder first", icon='ERROR')
        if plan.todo:
            layout.label(text="OK closes this window: do the steps later, the console keeps this list.")

    def execute(self, context):
        return {'FINISHED'}

class MESH_OT_import_ventricle(bpy.types.Operator):
    """Imports all indexed stl files contained within the import directory"""
    bl_idname = 'heart.import_ventricle'
    bl_label = 'Import ventricle data'

    def execute(self,context):
        scene = context.scene

        import_dir = bpy.path.abspath((scene.ventricle_import_dir or "").strip() or "//")
        if not os.path.isdir(import_dir):
            msg = f"Import ventricle: directory not found: '{import_dir}'"
            cons_print(msg)
            self.report({'ERROR'}, msg)
            return {'CANCELLED'}

        candidates = []
        skipped = 0
        for name in sorted(os.listdir(import_dir)):
            stem, ext = os.path.splitext(name)
            path = os.path.join(import_dir, name)
            if ext.lower() != ".stl" or not os.path.isfile(path):
                continue
            index = get_ventricle_index_from_name(stem)
            if index is None:
                skipped += 1
                continue
            candidates.append((index, name, path))

        if not candidates:
            msg = (f"Import ventricle: no indexed .stl files in '{import_dir}'. "
                   f"Expected names such as 'ventricle_0.stl', 'LV_(01).stl' or 'NJ 1.11 (1).stl'.")
            cons_print(msg)
            self.report({'WARNING'}, msg)
            return {'CANCELLED'}

        # Import order defines the frame order, so ambiguous indices must not pass silently.
        candidates.sort()
        indices = [index for index, _, _ in candidates]
        duplicates = sorted({index for index in indices if indices.count(index) > 1})
        if duplicates:
            cons_print(f"Import ventricle: warning, duplicate frame indices {duplicates}; "
                       f"files with the same index are ordered by name.")

        context.view_layer.active_layer_collection = context.view_layer.layer_collection # Into the top level, like 'Quick reset'.
        imported = []
        for _, name, path in candidates:
            try:
                imported.append(import_stl(path))
            except Exception as exc:
                cons_print(f"Import ventricle: failed to import '{name}': {exc}")
        if imported: select_objects(imported)

        msg = f"Import ventricle: imported {len(imported)}/{len(candidates)} stl files from '{import_dir}'."
        if skipped:
            msg += f" Skipped {skipped} stl file(s) without a trailing index."
        cons_print(msg)
        self.report({'INFO'} if imported else {'ERROR'}, msg)
        return {'FINISHED'} if imported else {'CANCELLED'}
    
class MESH_OT_quick_reset(bpy.types.Operator):
    """Delete all objects at the top level of the scene, load the frames saved by the last 'Translate and rotate' and select them"""
    bl_idname = 'heart.quick_reset'
    bl_label = 'Quick reset'

    def execute(self, context):
        scene = context.scene
        view_layer = context.view_layer

        import_dir_raw = bpy.path.abspath((scene.ventricle_import_dir or "").strip())
        if not import_dir_raw:
            import_dir_raw = "//"
        temp_path = os.path.join(bpy.path.abspath(import_dir_raw), 'rotated')

        # Frames by number, not by name (0, 1, 10, 11, 2, ...): 'Sort volumes' and the interpolation
        # of approach 5 take the order of the frames in time from the order in the scene.
        frames, others = {}, []
        for name in sorted(os.listdir(temp_path)) if os.path.isdir(temp_path) else []:
            frame = re.fullmatch(r"ventricle_(\d+)\.stl", name)
            if frame: frames[int(frame.group(1))] = name
            elif name.lower().endswith(".stl"): others.append(name)
        if not frames:
            return report_error(self, f"Quick reset: no saved frames in '{temp_path}', nothing was deleted. 'Translate and rotate' saves them there.")

        # 1) Alle Objekte der obersten Ebene löschen.
        #    scene.collection.objects = nur die direkt in der Wurzel liegenden
        #    Objekte; Unter-Collections und deren Inhalt bleiben unberührt.
        #    list(...) als Snapshot, da wir während des Löschens iterieren.
        for obj in list(scene.collection.objects):
            bpy.data.objects.remove(obj, do_unlink=True)

        # 2) Reimport. Wurzel-Collection aktiv setzen, damit die neuen
        #    Objekte wieder auf oberster Ebene landen und ein erneuter
        #    Reset sie ebenfalls erfasst.
        view_layer.active_layer_collection = view_layer.layer_collection

        for name in others: import_stl(os.path.join(temp_path, name)) # Stay unselected.
        select_objects([import_stl(os.path.join(temp_path, frames[i])) for i in sorted(frames)])

        return {'FINISHED'}

class MESH_OT_export_ventricle(bpy.types.Operator):
    """Exports ventricle coordinates, connectivity and STL"""
    bl_idname = 'heart.export_ventricle'
    bl_label = 'Export ventricle'

    def invoke(self, context, event):
        """Ask first if a selected frame has no valves: raw data would overwrite a finished reconstruction"""
        frames = find_ventricle_objects(context.selected_objects)
        if len(built_frames(frames)) == len(frames): return self.execute(context)
        _mouse_to_middle(context)
        return context.window_manager.invoke_props_dialog(self, width=800) # Room for a long folder path.

    def draw(self, context):
        frames = find_ventricle_objects(context.selected_objects)
        layout = self.layout
        layout.label(text=f"{len(frames) - len(built_frames(frames))} of {len(frames)} selected frames are not reconstructed yet (no valves).", icon='ERROR')
        layout.label(text="The export overwrites the frames in the Export folder:")
        layout.label(text=bpy.path.abspath((context.scene.ventricle_export_dir or "").strip() or "//"))
        layout.label(text="OK exports anyway. Esc or a click outside: nothing happens.")

    def execute(self, context):
        scene = context.scene
        view_layer = context.view_layer

        # --- Remember original selection & active object, also which meshes were selected ---
        original_selection = list(context.selected_objects)
        original_active = view_layer.objects.active
        selected_meshes_for_stl = [obj for obj in original_selection if obj.type == 'MESH']

        def restore_selection():
            bpy.ops.object.select_all(action='DESELECT')

            # Reselect original objects (only if they still exist)
            for obj in original_selection:
                if obj and obj.name in view_layer.objects:
                    view_layer.objects[obj.name].select_set(True)

            # Restore active object if it still exists
            if original_active and original_active.name in view_layer.objects:
                view_layer.objects.active = view_layer.objects[original_active.name]

        # ------------------------------------------------------------------
        # 1) Find ventricles only among the currently selected objects
        # ------------------------------------------------------------------
        ventricles = find_ventricle_objects(original_selection)
        if not ventricles:
            cons_print("Export ventricle: no ventricle_* meshes found in the current selection.")
            return {'CANCELLED'}

        # ------------------------------------------------------------------
        # 2) Node-connectivity check using only these ventricles
        # ------------------------------------------------------------------
        bpy.ops.object.select_all(action='DESELECT')
        for obj in ventricles:
            obj.select_set(True)
        view_layer.objects.active = ventricles[0]

        # This prints success message itself if everything is fine
        error = check_node_connectivity(context)
        if error:
            restore_selection()
            self.report({'ERROR'}, error)
            return {'CANCELLED'}

        # ------------------------------------------------------------------
        # 3) Determine export directories:
        #    base_dir (for STL + manifest) + Connectivity subfolder
        # ------------------------------------------------------------------
        export_dir_raw = bpy.path.abspath((scene.ventricle_export_dir or "").strip())
        if not export_dir_raw:
            export_dir_raw = "//"

        base_dir = os.path.normpath(bpy.path.abspath(export_dir_raw))
        connectivity_dir = os.path.normpath(os.path.join(base_dir, "Connectivity"))

        try:
            os.makedirs(connectivity_dir, exist_ok=True)
        except Exception as e:
            cons_print(f"Export ventricle: cannot create directory '{connectivity_dir}': {e}")
            restore_selection()
            return {'CANCELLED'}

        # ------------------------------------------------------------------
        # 4) Export connectivity (faces from ventricles[0]) + per-frame vertices
        # ------------------------------------------------------------------
        # Every face-creating step of the reconstruction triangulates right away, so a reconstructed
        # ventricle is all triangles. Validate instead of silently repairing: a quad here means the mesh
        # never went through quick_recon, or a new face-creating step was left unguarded.
        if not write_ventricle_connectivity(ventricles, connectivity_dir, triangulate=False):
            restore_selection()
            return {'CANCELLED'}

        # ------------------------------------------------------------------
        # 5) Collect manifest entries (ventricle_verts_0, ventricle_verts_1, ...)
        # ------------------------------------------------------------------
        manifest_entries = [
            (i, f"ventricle_{i}.stl", os.path.join("Connectivity", f"ventricle_verts_{i}.txt"), obj.name)
            for i, obj in enumerate(ventricles)
        ]

        # ------------------------------------------------------------------
        # 6) Restore original selection (for user convenience)
        # ------------------------------------------------------------------
        restore_selection()

        # ------------------------------------------------------------------
        # 7) Export STLs
        #       - ventricles -> ventricle_0.stl, ventricle_1.stl, ...
        #       - all other originally selected meshes -> <safe_name>.stl
        # ------------------------------------------------------------------
        depsgraph = context.evaluated_depsgraph_get()

        # 7a) ventricles with canonical names
        for export_index, obj in enumerate(ventricles):
            stl_path = os.path.join(base_dir, f"ventricle_{export_index}.stl")
            export_object_to_stl(obj, stl_path, depsgraph=depsgraph)

        # 7b) other selected meshes (non-ventricles) with their own names
        other_meshes = [obj for obj in selected_meshes_for_stl if obj not in ventricles]
        for obj in other_meshes:
            safe_name = re.sub(r'[^0-9A-Za-z_]+', '_', obj.name)
            stl_path = os.path.join(base_dir, f"{safe_name}.stl")
            export_object_to_stl(obj, stl_path, depsgraph=depsgraph)

        # ------------------------------------------------------------------
        # 8) Write manifest file mapping ventricle indices to files + original names
        # ------------------------------------------------------------------
        manifest_path = os.path.join(base_dir, "ventricle_export_manifest.txt")
        try:
            with open(manifest_path, "w") as mf:
                mf.write("# Ventricle export manifest\n")
                mf.write("# base directory for STL and this manifest: {}\n".format(base_dir))
                mf.write("# Connectivity files are in subfolder: {}\n".format(connectivity_dir))
                mf.write("#\n")
                mf.write("# index  STL_file            verts_file                         source_object_name\n")
                for idx, stl_file, verts_file, source_name in manifest_entries:
                    mf.write(
                        f"{idx:3d}  {stl_file:18s}  {verts_file:30s}  {source_name}\n"
                    )
        except Exception as e:
            cons_print(f"Export ventricle: error writing manifest file: {e}")
            # Don't cancel export; STLs and verts already written.

        # ------------------------------------------------------------------
        # 9) Write the final settings next to the exported geometries
        # ------------------------------------------------------------------
        if session_log:
            try:
                log_path = session_log.write_full_settings(
                    scene, base_dir, trigger="export",
                    addon_version=".".join(str(v) for v in bl_info["version"]))
                if log_path:
                    cons_print(f"Settings log -> '{log_path}'")
            except Exception as e:
                cons_print(f"Settings log: could not be written: {e}")

        # Single, light console summary line
        cons_print(
            f"Export ventricle: STL -> '{base_dir}', connectivity -> '{connectivity_dir}', manifest -> '{manifest_path}'"
        )

        return {'FINISHED'}

def resolve_raw_and_settings_paths(scene):
    """Resolve and validate the raw-data + settings inputs shared by every volume-curve
    comparison, independent of the 'Processed geometries' folder.

    Folder layout:
      <Import folder>        = the STL frames folder (ventricle_import_dir)
        rotated/             = raw data, created by 'Translate and rotate'
      <Import folder>/..     = case folder, holds inputPython.txt (one level above)

    Returns a dict (inputsetting, rotated_dir); raises PipelineError with a user-facing
    message if a required input is missing.
    """
    import_dir = bpy.path.abspath((scene.ventricle_import_dir or "").strip())

    # (1) Raw data: <import>/rotated
    rotated_dir = os.path.join(import_dir, "rotated")
    if not os.path.isdir(rotated_dir):
        raise PipelineError(
            f"Volume comparison: no 'rotated' folder found in the import folder "
            f"('{rotated_dir}'). Create it first with 'Translate and rotate'."
        )

    # (2) Settings: inputPython.txt in the import folder or one level above it (case folder)
    inputsetting = None
    for cand in (
        os.path.join(import_dir, "inputPython.txt"),
        os.path.join(os.path.dirname(os.path.normpath(import_dir)), "inputPython.txt"),
    ):
        if os.path.isfile(cand):
            inputsetting = cand
            break
    if inputsetting is None:
        raise PipelineError(
            f"Volume comparison: 'inputPython.txt' not found in the import folder "
            f"('{import_dir}') or one level above it."
        )
    # The comparison needs these; parseRunTimeVariables_unique would silently fall back to defaults.
    params = _read_input_kv(inputsetting)
    missing = [k for k in ("numberFrames", "RRDurationInMS") if k not in params]
    if (float(params.get("autoEdEsFromVolume", 0)) != 1
            and not {"EndDiastoleInMS", "EndSystoleInMS"} <= params.keys()):
        missing.append("autoEdEsFromVolume 1 (or EndDiastoleInMS and EndSystoleInMS)")
    if missing:
        raise PipelineError(f"Volume comparison: '{inputsetting}' is missing {', '.join(missing)}. Add them to this file.")

    # Raw-side connectivity pre-check: derive validates <rotated>/Connectivity at runtime and
    # raises. In the subprocess path that raise is only visible in the log, so surface it here.
    (_, _, sFrameID, eFrameID, _, _, _) = parseRunTimeVariables_unique(inputsetting)
    base_conn_errors = _connectivity_errors(
        os.path.join(rotated_dir, "Connectivity"), sFrameID, eFrameID)
    if base_conn_errors:
        raise PipelineError(
            "Volume comparison: connectivity check of the raw 'rotated' folder failed:\n"
            + "\n".join("- " + e for e in base_conn_errors)
            + "\nRun 'Translate and rotate' first."
        )

    return {
        "inputsetting": inputsetting,
        "rotated_dir": rotated_dir,
    }

def resolve_volume_comparison_paths(scene):
    """Resolve and validate all inputs for the file-based volume-curve comparison.

    Extends resolve_raw_and_settings_paths with the 'Processed geometries' folder
    (<Processed geometries> = reconstructed geometries / ventricle_export_dir; may live anywhere).
    Returns a dict (inputsetting, plot_input_dir, rotated_dir, interpolMethod); raises
    PipelineError with a user-facing message if a required input is missing.
    """
    base = resolve_raw_and_settings_paths(scene)
    inputsetting = base["inputsetting"]
    rotated_dir = base["rotated_dir"]

    # (3) Processed geometries: use 'Processed geometries' path, else fall back to Export folder
    processed_raw = (scene.plot_input_path or "").strip()
    if processed_raw in ("", "//"):
        processed_raw = (scene.ventricle_export_dir or "").strip()
    plot_input_dir = bpy.path.abspath(processed_raw)
    if not os.path.isdir(plot_input_dir):
        raise PipelineError(
            f"Volume comparison: processed-geometries folder not found ('{plot_input_dir}'). "
            f"Set 'Processed geometries' or the 'Export folder', and export the reconstructed "
            f"ventricle first."
        )

    # Runtime settings (frame range + interpolation method)
    (_, _, sFrameID, eFrameID, numFrame, _, interpolMethod) = parseRunTimeVariables_unique(inputsetting)

    # (3b) Connectivity-only pre-check of the processed-geometries folder
    conn_errors = _connectivity_errors(os.path.join(plot_input_dir, "Connectivity"), sFrameID, eFrameID)
    if conn_errors:
        raise PipelineError(
            "Volume comparison: connectivity check of the processed-geometries folder failed:\n"
            + "\n".join("- " + e for e in conn_errors)
            + "\nExport the reconstructed ventricle first."
        )

    return {
        "inputsetting": inputsetting,
        "plot_input_dir": plot_input_dir,
        "rotated_dir": rotated_dir,
        "interpolMethod": interpolMethod,
    }

def _qt_available():
    """True if a Qt binding matplotlib can use is importable. Checked WITHOUT importing it,
    so Blender's own process never loads Qt (that would reintroduce the freeze risk)."""
    for m in ("PyQt5", "PySide2", "PySide6", "PyQt6"):
        try:
            if importlib.util.find_spec(m) is not None:
                return True
        except Exception:
            pass
    return False


def _plot_python_exe():
    """Pick a Python that actually has matplotlib/numpy/scipy (and ideally PyQt5). This
    addon is normally run from a project venv exposed to Blender via PYTHONPATH, so PREFER
    that venv's interpreter (its packages live there). Fall back to Blender's bundled
    python.exe only if no venv is found.

    Detection order:
      1) an activated venv        -> VIRTUAL_ENV (set by the venv 'activate' script)
      2) a venv next to the project -> <project>/.venv-blender (even if not activated)
      3) Blender's bundled python
    """
    bases = []
    venv = os.environ.get("VIRTUAL_ENV")
    if venv:
        bases.append(venv)
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # <project>/addons/..
    for name in (".venv-blender", ".venv", "venv"):
        bases.append(os.path.join(project_dir, name))
    for base in bases:
        for cand in (os.path.join(base, "Scripts", "python.exe"),  # Windows
                     os.path.join(base, "bin", "python")):          # POSIX
            if os.path.isfile(cand):
                return cand
    return os.path.join(sys.exec_prefix, "bin", "python.exe")  # Blender's bundled python


def _launch_plot_subprocess(input_path, plot_input_dir, base_dir, interp_method,
                            save_csv=False, save_png="", delete_dir=""):
    """Spawn the detached Qt plot process (Blender's bundled python + the standalone
    _volume_compare_subprocess.py) so Blender's main thread never runs the Qt event loop.
    Returns the child's log-file path (str) if launched, else None (caller falls back to an
    in-Blender PNG). On success the CHILD owns derive + save + show and deleting `delete_dir`."""
    exe = _plot_python_exe()
    runner = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "_volume_compare_subprocess.py")
    if not (os.path.isfile(exe) and os.path.isfile(runner)):
        return None

    argv = [exe, runner,
            "--input-path", input_path,
            "--plot-input-dir", plot_input_dir,
            "--base-dir", base_dir or "",
            "--temp-root", bpy.app.tempdir]
    if interp_method is not None:
        argv += ["--interp-method", str(int(interp_method))]
    if save_csv:
        argv += ["--save-csv"]
    if save_png:
        argv += ["--save-png", save_png]
    if delete_dir:
        argv += ["--delete-dir", delete_dir]

    # Inherit Blender's FULL environment: this addon is normally run with a project venv
    # exposed via PYTHONPATH (blender --python-use-system-env), and the plot process must
    # see those packages the same way Blender does. Do NOT strip PYTHONPATH/PYTHONHOME here.
    log_path = os.path.join(bpy.app.tempdir,
                            f"volume_plot_{os.getpid()}_{int(time.time() * 1000)}.log")
    try:
        log = open(log_path, "w")
        try:
            subprocess.Popen(argv, stdout=log, stderr=log,
                             cwd=os.path.dirname(runner),
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        finally:
            log.close()  # the child keeps its own inherited handle
    except Exception as e:
        cons_print(f"Could not launch plot process ({e}); using PNG fallback.")
        return None

    return log_path


def _report_volume_diff(inputsetting, plot_input_dir, rotated_dir):
    """Print the per-frame processed-vs-raw volume % difference (min/max) to the Blender
    console. derive_* prints the same numbers, but in the normal 'Show' path it runs in a
    detached subprocess whose stdout only reaches a log file -- so recompute the cheap
    per-frame diff (no interpolation) here to surface it where the user actually looks."""
    try:
        d = compute_frame_volume_diff(inputsetting, plot_input_dir, rotated_dir)
    except Exception as e:
        cons_print(f"Volume difference: could not compute ({e}).")
        return
    if d is None:
        return
    for line in format_volume_diff_lines(d):
        cons_print(line)


class MESH_OT_plot_STL(bpy.types.Operator):
    """Display the plot"""
    bl_idname = 'heart.plot_stl'
    bl_label = 'plot STL files'
    
    def execute(self,context):
        scene = context.scene
        click_dir = None
        _cons_rule("Volume comparison — live" if scene.live_compare else "Volume comparison")
        if scene.live_compare:
            # Live mode: build a throwaway Connectivity folder from the current selection
            # (not yet exported) and feed that to the same file-based comparison path.
            try: base = resolve_raw_and_settings_paths(scene)
            except PipelineError as err: return report_error(self, err)
            if context.mode != 'OBJECT':
                cons_print("Live comparison: please switch to Object Mode first.")
                return {'CANCELLED'}
            (_, _, sFrameID, eFrameID, numFrame, _, interpolMethod) = \
                parseRunTimeVariables_unique(base["inputsetting"])
            # Prefer a complete frame set from the current selection; otherwise fall back to
            # all top-level ventricle_* meshes (direct children of the Scene Collection, no
            # sub-collections). Covers "nothing selected" and "one stray object left selected
            # by a previous operation".
            def _is_full_frame_set(cand):
                cand_idx = sorted(get_ventricle_index_from_name(o.name) for o in cand)
                return len(cand) == numFrame and cand_idx == list(range(numFrame))

            objs = find_ventricle_objects(context.selected_objects)
            if not _is_full_frame_set(objs):
                objs = find_ventricle_objects(scene.collection.objects)
                if objs:
                    cons_print(
                        f"Objects: using all {len(objs)} top-level ventricle_* "
                        f"(no complete frame set selected)."
                    )
            if not objs:
                cons_print(
                    "Live comparison: no ventricle_* meshes found (neither selected nor at the "
                    "top level of the scene)."
                )
                return {'CANCELLED'}
            indices = [get_ventricle_index_from_name(o.name) for o in objs]
            if len(objs) != numFrame or sorted(indices) != list(range(numFrame)):
                cons_print(
                    f"Live comparison: need exactly ventricle_0..ventricle_{numFrame - 1} "
                    f"({numFrame} frames from inputPython.txt); got {len(objs)} with indices {sorted(indices)}."
                )
                return {'CANCELLED'}
            # Read-only topology consistency: derive uses ONE faces array for every frame,
            # so each selected object must share the reference's vertex order and connectivity.
            ref = objs[0]
            ref_polys = [tuple(p.vertices) for p in ref.data.polygons]
            for o in objs[1:]:
                if (len(o.data.vertices) != len(ref.data.vertices)
                        or len(o.data.polygons) != len(ref.data.polygons)
                        or [tuple(p.vertices) for p in o.data.polygons] != ref_polys):
                    cons_print(
                        f"Live comparison: '{o.name}' has a different topology than '{ref.name}'. "
                        f"All frames must share one topology."
                    )
                    return {'CANCELLED'}
            # New unique per-click temp folder; it only ever holds Connectivity.
            click_dir = os.path.join(bpy.app.tempdir, f"gvr_live_compare_{uuid.uuid4().hex}")
            conn_dir = os.path.join(click_dir, "Connectivity")
            os.makedirs(conn_dir, exist_ok=True)
            if not write_ventricle_connectivity(objs, conn_dir, triangulate=True, start_index=sFrameID):
                if scene.live_delete_temp:
                    shutil.rmtree(click_dir, ignore_errors=True)
                return {'CANCELLED'}
            # derive (save_csv=True) writes its CSVs into <plot_input_dir>/volume_comparison/;
            # create it so the plot + CSVs land next to the temp connectivity.
            os.makedirs(os.path.join(click_dir, "volume_comparison"), exist_ok=True)
            inputsetting = base["inputsetting"]
            plot_input_dir = click_dir
            rotated_dir = base["rotated_dir"]
            save_flag = True
        else:
            try: paths = resolve_volume_comparison_paths(scene)
            except PipelineError as err: return report_error(self, err)
            inputsetting = paths["inputsetting"]
            plot_input_dir = paths["plot_input_dir"]
            rotated_dir = paths["rotated_dir"]
            interpolMethod = paths["interpolMethod"]
            save_flag = False

        # Surface the processed-vs-raw volume difference in the Blender console. The
        # interactive plot runs in a detached subprocess whose stdout goes to a log file,
        # so compute the cheap per-frame diff (no interpolation) here as well.
        _report_volume_diff(inputsetting, plot_input_dir, rotated_dir)

        # Live outputs (kept next to the temp connectivity) + optional cleanup ownership.
        save_png = (os.path.join(click_dir, "volume_comparison", "volume_curve_comparison.png")
                    if scene.live_compare else "")
        delete_dir = click_dir if (scene.live_compare and scene.live_delete_temp) else ""

        # Interactive display runs in a SEPARATE process so Blender's main thread never runs
        # the Qt event loop (which froze the UI until the plot window was closed). The child
        # re-derives, (optionally) saves, shows the window and owns deleting `delete_dir`.
        log_path = None
        if _qt_available():
            log_path = _launch_plot_subprocess(
                inputsetting, plot_input_dir, rotated_dir, interpolMethod,
                save_flag, save_png, delete_dir)
        if log_path:
            cons_print("Plot: interactive window (separate process — Blender stays responsive; "
                       "may open behind Blender, Alt-Tab to it).")
            if scene.live_compare:
                note = ("deleted when you close the plot window" if delete_dir
                        else "kept until Blender exits")
                cons_print(f"Output: {click_dir}  ({note})")
            cons_print(f"Log: {log_path}")
            return {'FINISHED'}  # child owns derive / save / show / cleanup

        # Fallback: no Qt binding (or launch failed) -> build on Agg here and open a temp PNG
        # with the OS default viewer. path_open returns immediately, so this is non-blocking.
        try:
            _, _, _, fig = derive_ed_es_from_volume_curve(
                inputsetting, plot_input_dir, rotated_dir,
                interpolMethod, "volume", save_flag)
            if scene.live_compare:
                fig.savefig(os.path.join(click_dir, "volume_comparison", "volume_curve_comparison.png"))
            tmp_png = os.path.join(bpy.app.tempdir, "volume_curve_comparison.png")
            fig.savefig(tmp_png)
            plt.close(fig)
            bpy.ops.wm.path_open(filepath=tmp_png)
            cons_print(f"Plot: opened as a PNG image ({tmp_png}).")
            if scene.live_compare:
                note = ("removed now the image is open" if delete_dir
                        else "kept until Blender exits")
                cons_print(f"Output: {click_dir}  ({note})")
        finally:
            if delete_dir:
                shutil.rmtree(delete_dir, ignore_errors=True)

        return {'FINISHED'}

class MESH_OT_save_plot_STL(bpy.types.Operator):
    """Save the plot without displaying and also any additional files within the input folder"""
    bl_idname = 'heart.save_plot_stl'
    bl_label = 'plot STL files'
    
    def execute(self,context):
        _cons_rule("Volume comparison — save")
        if context.scene.live_compare:
            cons_print(
                "'Save' is disabled in live mode. Use 'Show', or turn off live mode "
                "to save a processed-geometries comparison."
            )
            return {'CANCELLED'}
        try: paths = resolve_volume_comparison_paths(context.scene)
        except PipelineError as err: return report_error(self, err)

        out_dir = os.path.join(paths["plot_input_dir"], "volume_comparison")
        os.makedirs(out_dir, exist_ok=True)

        _report_volume_diff(paths["inputsetting"], paths["plot_input_dir"], paths["rotated_dir"])

        _,_,_, fig = derive_ed_es_from_volume_curve(
            paths["inputsetting"], paths["plot_input_dir"], paths["rotated_dir"],
            paths["interpolMethod"], "volume", True)

        plot_path = os.path.join(out_dir, "volume_curve_comparison.png")
        fig.savefig(plot_path)
        cons_print(f"Saved to: {out_dir}")

        return{'FINISHED'}

class MESH_OT_calculate_valve_diameter(bpy.types.Operator):
    """Fit the valve areas from the Doppler curves and set MV width, MV depth and AV diameter"""
    bl_idname = 'heart.calculate_valve_diameter'
    bl_label = 'Calculate valve sizes'
    
    def execute(self,context):
        _cons_rule("Calculate valve sizes")
        scene = context.scene

        # No silent fallback to '//': an unset import folder used to resolve to the
        # .blend directory and fail somewhere deep inside the computation.
        raw_dir = (scene.ventricle_import_dir or "").strip()
        import_dir = bpy.path.abspath(raw_dir) if raw_dir else ""
        if not os.path.isdir(import_dir):
            msg = ("Calculate valve sizes: set the 'Import folder' to the folder holding the "
                   f"numbered ventricle STL frames (current value: '{raw_dir or '<empty>'}').")
            cons_print(msg)
            self.report({'ERROR'}, msg)
            return {'CANCELLED'}

        shapes = valve_template_shapes(self, context) # Template outlines of the current approach; stops while imperm is left.
        if shapes is None: return {'CANCELLED'}

        cons_print(f"Calculating valve sizes from: {import_dir}")

        try:
            # calculate_valve_diameters is bpy-free and reports through warnings.warn,
            # which never reaches Blender's console -- collect and forward them here.
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                try:
                    figs, fit = main_calc_diameter(import_dir, 400, scene.approach, scene.valve_R_target, shapes)
                finally:
                    for w in caught:
                        cons_print(f"Warning: {w.message}")
        except ValveInputError as err:
            cons_print("Calculate valve sizes: cannot compute - please fix the inputs:")
            for problem in err.errors:
                cons_print(f"  - {problem}")
            self.report({'ERROR'}, err.summary)
            return {'CANCELLED'}

        # Reached on success only, so the scene keeps its previous values on failure.
        width, depth, diameter = (1000 * v for v in (fit.sizes.width_MV, fit.sizes.depth_MV, fit.sizes.d_AV))
        scene.mitral_width = width
        scene.mitral_depth = depth
        scene.aortic_diameter = diameter

        mv, av = shapes["MV"], shapes["AV"]
        cons_print(f"MV: A_fit {fit.A_MV * 1e6:.3f} mm2, template A{scene.approach} a = {mv.area:.5f} (c = {mv.fill:.5f}), "
                   f"R_target {scene.valve_R_target:g}: width {width:.3f} mm, depth {depth:.3f} mm, "
                   "stretch factors x {:.3f}, y {:.3f}, z {:.3f}".format(*mv_stretch(width, depth, mv)))
        cons_print(f"AV: A_fit {fit.A_AV * 1e6:.3f} mm2, template A{scene.approach} a = {av.area:.5f}: "
                   f"diameter {diameter:.3f} mm, stretch factor {av_stretch(diameter)[0]:.3f}")
        if scene.approach == 5:
            cons_print("Warning: A5 scales the MV to its ring area, not yet to the opening of the fully open leaflets "
                       "(not implemented yet). Read the A5 MV results with that in mind.")

        msg = (f"Calculate valve sizes: MV width={width:.3f} mm, depth={depth:.3f} mm, "
               f"AV diameter={diameter:.3f} mm.")
        cons_print(msg)
        self.report({'INFO'}, msg)
        return{"FINISHED"}
            
# -------------------------------------------------------------------
# Helpers for ventricle detection and STL export
# -------------------------------------------------------------------

# Trailing index, optionally in parentheses, separated by '_', '-' or a space:
#   "..._0", "..._00", "..._(000)", "...-1", "... (1)", "...(01)"
# A separator or an opening parenthesis is required, so the trailing "11" of a name
# like "NJ 1.11" is not mistaken for an index.
VENTRICLE_SUFFIX_RE = re.compile(r"(?:[_\-\s]+\(?|\()(\d+)\)?\s*$")

def get_ventricle_index_from_name(name: str):
    """
    Return integer index from names like 'ventricle_0', 'LV_00', 'foo_(000)',
    'NJ 1.11 (1)', or None if there is no trailing index.
    """
    m = VENTRICLE_SUFFIX_RE.search(name)
    return int(m.group(1)) if m else None

def import_stl(filepath):
    """Import a single STL file with whichever importer this Blender version ships and return the new object."""
    if "stl_import" in dir(bpy.ops.wm):
        bpy.ops.wm.stl_import(filepath=filepath)
    else:
        bpy.ops.import_mesh.stl(filepath=filepath)
    return bpy.context.view_layer.objects.active # Both importers make the new object active.

def find_ventricle_objects(objs):
    """
    Return list of mesh objects in `objs` whose name ends with '_<digits>',
    sorted by that numeric suffix.
    """
    items = []
    for obj in objs:
        if obj.type != 'MESH':
            continue

        idx = get_ventricle_index_from_name(obj.name)
        if idx is None:
            continue

        items.append((idx, obj))

    items.sort(key=lambda x: x[0])
    return [o for (_, o) in items]

def write_ventricle_connectivity(objects, connectivity_dir, triangulate=True, start_index=0):
    """Write ventricle connectivity into an existing <connectivity_dir>:
      - ventricle_faces.txt                     triangle indices from objects[0]
      - ventricle_verts_<start_index + k>.txt   world coords per object k (8 decimals)

    triangulate=True  -> triangulate a TEMPORARY bmesh copy of objects[0]. Triangulation
                         adds no vertices, so vertex indices stay consistent across frames.
    triangulate=False -> require objects[0] to be all triangles (validate-only, matching
                         the original export/rotate behaviour).

    Returns True on success, or False after a cons_print on the first failure. Never mutates
    the input objects (bmesh copy via from_mesh; no to_mesh).
    """
    ref_obj = objects[0]
    mesh = ref_obj.data

    # --- Faces (from the reference object) ---
    if triangulate:
        bm = bmesh.new()
        bm.from_mesh(mesh)                       # copy of the mesh data; ref_obj is untouched
        bm.faces.ensure_lookup_table()
        bmesh.ops.triangulate(bm, faces=bm.faces[:])
        bm.verts.index_update()
        faces = [tuple(v.index for v in f.verts) for f in bm.faces]
        bm.free()
    else:
        faces = []
        for poly in mesh.polygons:
            if len(poly.vertices) != 3:
                cons_print(
                    f"Export ventricle: non-triangular face {poly.index} in "
                    f"'{ref_obj.name}'. Please triangulate the mesh first."
                )
                return False
            faces.append(tuple(poly.vertices))

    faces_path = os.path.join(connectivity_dir, "ventricle_faces.txt")
    try:
        with open(faces_path, "w") as f:
            for v0, v1, v2 in faces:
                f.write(f"{v0} {v1} {v2}\n")
    except Exception as e:
        cons_print(f"Export ventricle: error writing faces file: {e}")
        return False

    # --- Per-object vertex coordinates (world space) ---
    for k, obj in enumerate(objects):
        verts_path = os.path.join(connectivity_dir, f"ventricle_verts_{start_index + k}.txt")
        try:
            with open(verts_path, "w") as f:
                for v in obj.data.vertices:
                    co_world = obj.matrix_world @ v.co
                    f.write(f"{co_world.x:.8f} {co_world.y:.8f} {co_world.z:.8f}\n")
        except Exception as e:
            cons_print(f"Export ventricle: error writing vertices for '{obj.name}': {e}")
            return False

    return True

from mathutils.bvhtree import BVHTree
def export_object_to_stl(obj, filepath, depsgraph=None):
    """Custom ASCII STL export for a single object."""
    if depsgraph is None:
        depsgraph = bpy.context.evaluated_depsgraph_get()

    eval_obj = obj.evaluated_get(depsgraph)
    mesh = eval_obj.to_mesh()
    mesh.calc_loop_triangles()

    mw = eval_obj.matrix_world
    nmat = mw.to_3x3()

    safe_name = re.sub(r'[^0-9A-Za-z_]+', '_', obj.name)

    with open(filepath, "w") as f:
        f.write(f"solid {safe_name}\n")
        for tri in mesh.loop_triangles:
            n = nmat @ tri.normal
            try:
                n.normalize()
            except Exception:
                pass
            f.write(f"  facet normal {n.x} {n.y} {n.z}\n")
            f.write("    outer loop\n")
            for li in tri.loops:
                vid = mesh.loops[li].vertex_index
                co = mw @ mesh.vertices[vid].co
                f.write(f"      vertex {co.x} {co.y} {co.z}\n")
            f.write("    endloop\n")
            f.write("  endfacet\n")
        f.write("endsolid\n")

    eval_obj.to_mesh_clear()

class MESH_OT_object_transform(bpy.types.Operator):
    """Reshape mesh object to preserve mesh connetivity and topology between objects. Currently uses the object with max mesh count as reference (WIP)"""
    bl_idname = 'heart.object_transform'
    bl_label = 'Object Transformation'
    def execute(self,context):
        scene = context.scene
        view_layer = context.view_layer

        # --- Remember original selection & active object, also which meshes were selected ---
        selected_objects = context.selected_objects
        
        if len(selected_objects) == 0 or not selected_objects:
            cons_print(f"No objects selected")
            return False

        max = 0
        for a in selected_objects:
            if len(bmesh.from_edit_mesh(a.data).verts) > max:
                source = a
                max = len(bmesh.from_edit_mesh(a.data).verts)
        
        cons_print(f"Object used as reference {source.name}")
        
        bpy.ops.object.mode_set(mode='OBJECT') 
        
        for obj in selected_objects:
            if obj != source:
                cons_print(f"current object target {obj.name}")
                copied_source = copy_object(source.name, obj.name + "_transformed")
                BvH_transform(copied_source,obj)
                copied_source.data.update()
        cons_print(f"Operation completed")    
        return{"FINISHED"}

def BvH_transform(source,target):
    cons_print(f"source {source}")
    cons_print(f"target {target}")
    bvh = BVHTree.FromObject(target, bpy.context.evaluated_depsgraph_get())
    
    for v in source.data.vertices:
        world_co = source.matrix_world @ v.co

        loc, normal, index, dist = bvh.find_nearest(world_co)

        if loc:
            v.co = source.matrix_world.inverted() @ loc
    
classes = [
    PANEL_Files, MESH_OT_load_settings, MESH_OT_load_settings_choice, MESH_OT_settings_loaded, MESH_OT_export_ventricle, MESH_OT_import_ventricle, PANEL_Position_Ventricle, MESH_OT_quick_reset, MESH_OT_ApproachSelection,
    PANEL_Valves, PANEL_Pipeline, PANEL_Setup_Variables, MESH_OT_get_node, MESH_OT_ventricle_rotate, MESH_OT_build_valves, MESH_OT_support_struct, 
    MESH_OT_Ventricle_Sort, MESH_OT_Quick_Recon, MESH_OT_remove_basal,
    MESH_OT_create_basal, MESH_OT_connect_apical_and_basal, MESH_OT_Ventricle_Interpolation, MESH_OT_Add_Vessels_Valves, MESH_OT_check_node_connectivity,
]

dev_classes = [PANEL_Poisson, MESH_OT_poisson, MESH_OT_create_valve_orifice, MESH_OT_connect_valves, PANEL_Dev_tools, MESH_DEV_volumes, MESH_DEV_indices, MESH_DEV_edge_index, MESH_DEV_color_min_dist, MESH_DEV_test, MESH_OT_plot_STL, MESH_OT_save_plot_STL, MESH_OT_object_transform, MESH_OT_calculate_valve_diameter, MESH_OT_check_valve_areas]

# Add new properties to the dict. register() and unregister() does not need to be changed. They will automatically register/unregister all properties in the dict.
scene_properties = {
    # Position variables.
    "pos_top": bpy.props.FloatVectorProperty(name="Top position", default=(0, 0, 1)),
    "pos_bot": bpy.props.FloatVectorProperty(name="Bottom position", default=(0, 0, 0)),
    "pos_septum": bpy.props.FloatVectorProperty(name="Septum position", default=(0, 1, 0)),
    # Settings log. Not drawn in any panel: the nodes the user picked before 'Translate and
    # rotate' overwrote pos_top/pos_bot/pos_septum, plus the transformation it applied.
    "pos_top_selected": bpy.props.FloatVectorProperty(name="Selected top position", default=(0, 0, 0)),
    "pos_bot_selected": bpy.props.FloatVectorProperty(name="Selected bottom position", default=(0, 0, 0)),
    "pos_septum_selected": bpy.props.FloatVectorProperty(name="Selected septum position", default=(0, 0, 0)),
    "last_rotation_angles": bpy.props.FloatVectorProperty(name="Angles of the last rotation in radians", default=(0, 0, 0)),
    "last_rotation_translation": bpy.props.FloatVectorProperty(name="Translation of the last rotation", default=(0, 0, 0)),
    "last_rotation_time": bpy.props.StringProperty(name="Time of the last rotation", default=""),
    # Mitral valve.
    "mitral_width": bpy.props.FloatProperty(name="MV width", description="Mitral valve width in mm, commissure to commissure (template x). 'Calculate valve sizes' fills it from A_fit", default=13.0, min=0.01),
    "mitral_depth": bpy.props.FloatProperty(name="MV depth", description="Mitral valve depth in mm, antero-posterior (template y). 'Calculate valve sizes' fills it from A_fit", default=10.0, min=0.01),
    "valve_R_target": bpy.props.FloatProperty(name="R_target", description="MV width/depth that 'Calculate valve sizes' builds (model parameter, the same for all cases)", default=1.3, min=0.1),
    "translation_mitral": bpy.props.FloatVectorProperty(name="Mitral valve translation", default=(0, 0, 1)),
    "angle_mitral": bpy.props.FloatVectorProperty(name="Mitral valve rotation", default=(0, 0, 0)),
    # Aortic valve.
    "aortic_diameter": bpy.props.FloatProperty(name="AV diameter", description="Aortic valve diameter in mm. 'Calculate valve sizes' fills it from A_fit", default=7.0, min=0.01),
    "translation_aortic": bpy.props.FloatVectorProperty(name="Aortic valve translation", default=(0, 0, 1)),
    "angle_aortic": bpy.props.FloatVectorProperty(name="Aortic valve rotation", default=(0, 0, 0)),
    # Valve area check (valve_geometry.py), run at the end of 'Quick reconstruction'.
    "valve_check_tolerance": bpy.props.FloatProperty(name="Valve area tolerance", description="Valve area check: allowed deviation of the checked valve area from the fitted area", default=2.0, min=0.0, max=100.0, subtype='PERCENTAGE'),
    # Support structure.
    "ref_minima": bpy.props.FloatVectorProperty(name="Minima of reference object", default=(0, 0, 0)),
    "ref_maxima": bpy.props.FloatVectorProperty(name="Maxima of reference object", default=(0, 0, 1)),
    # Cutting plane variables.
    "remove_basal_threshold": bpy.props.FloatProperty(name="Threshold for the removal of the basal region", default=28.5, min=0),
    "height_plane": bpy.props.FloatProperty(name="Cut-off value for the creation of the reference basal region", default=40, min=0.01),
    "min_valves": bpy.props.FloatProperty(name="Minimal z-value of valves", default=45),
    # Approach selection.
    "approach": bpy.props.IntProperty(name="Chosen modeling approach", default=3, min=3, max=5),
    "mean_reference": bpy.props.BoolProperty(name="Mean volume as reference", default=True),
    # Poisson algorithm.
    "poisson_depth": bpy.props.IntProperty(name="Depth of poisson algorithm", default=10, min=1),
    # Interpolation variables.
    "time_rr": bpy.props.FloatProperty(name="Time RR-duration", default=0.6, min=0.01),
    "time_diastole": bpy.props.FloatProperty(name="Time diastole", default=0.35, min=0.01),
    "frames_ventricle": bpy.props.IntProperty(name="Amount of frames ventricle after interpolation", default=10, min=10),
    # Connection algorithm variables.
    "reference_object_name": bpy.props.StringProperty(name="Name of the reference object", default="ventricle_0"),
    "inset_faces_refinement_steps": bpy.props.IntProperty(name="Refinement steps when insetting faces in the connection algorithm", default=1, min=1),
    "connection_twist": bpy.props.IntProperty(name="Twist for bridging algorithm in connection", default=0),
    "max_con_sm_iter": bpy.props.IntProperty(name="Maximum smoothing iterations for the smoothing of the connection between basal and apical region", default=25, min=5),
    "min_con_sm_iter": bpy.props.IntProperty(name="Minimum smoothing iterations for the smoothing of the connection between basal and apical region", default=2, min=0),
    "sm_reps": bpy.props.IntProperty(name="Repitions of reselection and smoothing application when smoothing basal and apical region", default=3, min=0),
    "con_fade_percentage": bpy.props.FloatProperty(name="Share of the apical height over which the smoothing of the connection fades out below the cut", default=20.0, min=0.1, max=100.0, subtype='PERCENTAGE'),
    "final_sm_iter": bpy.props.IntProperty(name="Volume preserving smoothing iterations applied to the whole ventricle except the valves", default=10, min=0),
    # Import variables.
    "ventricle_import_dir": bpy.props.StringProperty(name="Import folder", description="Folder to import the ventricle STL dataset", subtype='DIR_PATH', default="//"),
    # Export / CFD pipeline variables.
    "ventricle_export_dir": bpy.props.StringProperty(name="Export folder", description="Folder to export for ventricle connectivity/coordinates and STL export", subtype='DIR_PATH', default="//"),
    "plot_input_path": bpy.props.StringProperty(name="Processed geometries", description="Folder with the processed (reconstructed) geometries from this pipeline, to compare against the raw data. If empty, the Export folder is used", subtype="DIR_PATH", default="//"),
    # Live volume-curve comparison (compare the current selection instead of an exported folder).
    "live_compare": bpy.props.BoolProperty(name="Live comparison", description="Compare the currently selected, not-yet-exported ventricle objects directly against the raw data, instead of a processed-geometries folder", default=False),
    "live_delete_temp": bpy.props.BoolProperty(name="Delete temp after showing", description="In live mode, delete the per-click temporary Connectivity folder after the plot is shown. If off, temp folders are kept for the session and cleared on Blender exit", default=False),
}

def register(): # Register classes from scene_properties.
    for name, prop in scene_properties.items():
        setattr(bpy.types.Scene, name, prop)
    for c in classes:
        bpy.utils.register_class(c)
    if dev_env_tools:
        for c in dev_classes:
            bpy.utils.register_class(c)
    if session_log:
        try:
            session_log.start_session_logging(".".join(str(v) for v in bl_info["version"]))
        except Exception as e:
            print(f"[GVR] cannot start session logging: {e}")


def unregister(): # Unregister classes.
    if session_log: # Before delattr, so no timer tick reads a scene property that is already gone.
        try:
            session_log.stop_session_logging()
        except Exception as e:
            print(f"[GVR] cannot stop session logging: {e}")
    for c in classes:
        bpy.utils.unregister_class(c)
    if dev_env_tools:
        for c in dev_classes:
            bpy.utils.unregister_class(c)
    for name in scene_properties:
        delattr(bpy.types.Scene, name)


if __name__ == '__main__': 
    register() 