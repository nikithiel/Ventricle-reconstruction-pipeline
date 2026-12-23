# Geometric-ventricle-reconstruction Pipeline
## Description
Blender-addon for the geometric reconstruction of time-varying 3D ventricle geometries lacking good spatial resolution of the mitral and the aortic valve. Detailed information can be found in this [paper](https://doi.org/10.1002/eng2.13041).

Three accompanying videos exist and will be referred to throughout the tutorial.

Installation - https://www.youtube.com/watch?v=cKEKuLW4oYE

Use - https://www.youtube.com/watch?v=0sduwcDeSm8

Downstream CFD simulations - https://www.youtube.com/watch?v=C1O20YvkCJs

# Installation
Video walking through installation: https://www.youtube.com/watch?v=cKEKuLW4oYE
- Install Blender 3.1
- Install Python (tested with Python 3.12.2)
- Install pip: https://pip.pypa.io/en/stable/installation/
- Install Python Packages open3D and numba in console (using virtual environment recommended)
```bash
py -3.12 -m venv .venv-blender
.venv-blender\Scripts\Activate.ps1
python.exe -m pip install -U pip wheel setuptools
pip install open3d numba scipy gmsh
```
To add a package to an existing environment later, for example gmsh, activate it again with
`.venv-blender\Scripts\Activate.ps1` and run `pip install gmsh`.
## Running Blender with Python environment variables
Windows: Run Powershell or any other terminal \
Go to the directory of Blender and run it with Python system environment
```bash
cd <BLENDERPATH>
./blender.exe --python-use-system-env
```
## Installation of scipy numba in Blender Python console
This way needs write access to the folder of Blender. If Blender is installed under `C:\Program Files`, pip stops with
"Permission denied"; then install the packages into the virtual environment as above instead.

After opening Blender 3.1 using Powershell load the blend-file provided in the repository. It contains objects used in the addon.
Open the integrated Blender Python console.
```bash
import sys
import subprocess
subprocess.call([sys.exec_prefix + '\\bin\\python.exe', '-m', 'ensurepip'])
subprocess.call([sys.exec_prefix + '\\bin\\python.exe', '-m', 'pip', 'install', 'numba'])
subprocess.call([sys.exec_prefix + '\\bin\\python.exe', '-m', 'pip', 'install', 'scipy'])
subprocess.call([sys.exec_prefix + '\\bin\\python.exe', '-m', 'pip', 'install', 'open3d'])
subprocess.call([sys.exec_prefix + '\\bin\\python.exe', '-m', 'pip', 'install', 'matplotlib'])
subprocess.call([sys.exec_prefix + '\\bin\\python.exe', '-m', 'pip', 'install', 'PyQt5'])
subprocess.call([sys.exec_prefix + '\\bin\\python.exe', '-m', 'pip', 'install', 'trimesh'])
subprocess.call([sys.exec_prefix + '\\bin\\python.exe', '-m', 'pip', 'install', 'pandas'])
subprocess.call([sys.exec_prefix + '\\bin\\python.exe', '-m', 'pip', 'install', 'gmsh'])
```
If pip is missing (Output 0 in Blender Python console):
```bash
import ensurepip
ensurepip.bootstrap()
from pip._internal import main
main(args=['install','numba'])
main(args=['install','scipy'])
main(args=['install','open3d'])
main(args=['install','matplotlib'])
main(args=['install','PyQt5'])
main(args=['install','trimesh'])
main(args=['install','pandas'])
main(args=['install','gmsh'])
```
## Check that Connect finds gmsh
Connect needs gmsh in approaches 3 and 4 to even out the triangles of the basal region. It runs gmsh in a separate
Python process, because loading gmsh inside Blender can crash Blender; so do not enter `import gmsh` in the Blender
Python console. After installing gmsh, restart Blender and enter instead:
```bash
import sys, subprocess
subprocess.call([sys.executable, '-c', 'import gmsh; print(gmsh.__version__)'])
```
The console shows 0, and the System Console (Window → Toggle System Console) shows the version of gmsh.
## Installation of Blender case with addons
In Blender go to Edit→Preferences→Add-ons:
- Search *LoopTools* → check *Mesh: LoopTools* → Save Preferences.
- Install stl_plot.py, valve_geometry.py, calculate_valve_diameters.py, session_log.py, load_settings.py, remesh_gmsh.py, _volume_compare_subprocess.py and then geometrical_heart_reconstruction.py (**in this order**) from the `addons` folder of the repository → search *Geometrical heart* → check *Add Mesh: Geometrical heart reconstruction*
- Open the GVR-Pipeline.blend scene from the repository → after that a new category should appear on the right side of the 3D Viewport called 'GVR-Pipeline'. Clicking it will open panels containing buttons, etc. used for the pipeline.

Instead of installing the files, Blender can also read the add-ons directly from the repository. Then a restart of
Blender is enough after the repository has changed:
- Edit → Preferences → File Paths → Scripts: choose the folder of the repository (the folder that contains `addons`)
  → Save Preferences → restart Blender.
- Search *Geometrical heart* → check *Add Mesh: Geometrical heart reconstruction*. Its helper files are found in
  `addons` as well, nothing else needs to be installed. *Install…* now refuses files from the repository, because
  they are already in the search path of Blender.
- Remove copies installed earlier with *Install…* from `%APPDATA%\Blender Foundation\Blender\3.1\scripts\addons`.
  Otherwise Blender finds the add-on twice and uses the copy, which does not follow the repository.
- To check, enter in the Blender Python console:
  ```bash
  import geometrical_heart_reconstruction as g; print(g.__file__)
  print(bpy.context.preferences.filepaths.script_directory)
  ```
  Both lines show the folder of the repository.
## Merge imperm into res
The porous valve zones used to have three parts: *perm*, *res* and *imperm* (the outer band at the annulus). *imperm* is now part of *res*: the CFD lets the flow pass the whole valve disc, and *Calculate valve sizes* scales that disc to the fitted area. A `GVR-Pipeline.blend` from before this change still holds the templates `A3_*_imperm`, `A4_*_imperm` and `A5_AV_imperm`, and the pipeline stops with an error until they are merged. Do this once:
1. Close Blender and copy the .blend to a place outside the repository as a backup.
2. Open the .blend in **Blender 3.1**, switch to the *Scripting* workspace and open *Window → Toggle System Console*.
3. Open `tools/merge_imperm_into_res.py` in the Text Editor (*Text → Open*) and press *Run Script*.
4. The console lists one `OK` line per template pair (area res + imperm, joined vertices, removed inner walls). The script changes all templates or none, and a second run does nothing. On a `FAIL` line nothing was changed: do not save.
5. Save the file with Blender 3.1. Files saved with Blender 3.5 or newer cannot be read by the offline tools (`tools/valve_area_diagnosis.py`, the tests).

Case files that were copied from an older `GVR-Pipeline.blend` need the same step.
# Usage
Video-tutorial: https://www.youtube.com/watch?v=0sduwcDeSm8 \
Installation description: https://www.youtube.com/watch?v=cKEKuLW4oYE \
→ Open blend-file provided in the repository and follow the following steps.
## Load settings
`Load settings` at the top of the File Management panel loads the settings of a case from an export, session or rotation log, so switching between cases or rebuilding a case needs no retyping. Pick the log in the file browser; it shows `*.json` files and starts in the case folder of the current `Import folder`. The pipeline writes three logs:
- **Export log:** `gvr_settings.json` in the `Export folder`, written by `Export ventricle`;
- **Session log:** `Session_Logs/session_<date>_<time>.json` in the case folder (one level above the `Import folder`), kept up to date while Blender runs;
- **Rotation log:** `rotated/gvr_rotation.json` in the `Import folder`, written by `Translate and rotate`.

**Which case?** If the scene is not on the case of an export or session log already (also if it has no case), the window *Load settings: which case?* asks first. `OK` runs the selected choice; `Esc` or a click outside changes nothing.
- *Switch to case '…'* (preselected if offered): the scene works on the case of the log from now on, with its folders and all its settings as listed below. No folder of the scene's old case stays.
- *Stay in case '…'*: the scene keeps its folders, its landmarks and its valve sizes. The other settings (valve translation and angle, the 13 setup variables, the approach) come from the log as a starting point. Then run `Calculate valve sizes` for the scene's case; the window offers it as a button if the scene has an `Import folder`.

The case is where the log lies, so you can copy a case folder to another computer or place and load its settings from there. `Load settings` goes up from the log to the first folder that holds the `Import folder` of the log (for example `STL`): this is the case folder, even if the folders in the log exist as well.
- *The case folder has another name than in the log:* the window warns, because the log could also have been put into the wrong case by mistake. Check the folders it shows before `OK`.
- *The scene is on this case folder already:* no question comes, and *Settings loaded* shows the warning instead. A folder of the log outside the case folder is not used if it is not on this computer or belongs to another case; then the scene keeps its own, and *Settings loaded* lists it as kept. If the `Export folder` changes, *Settings loaded* shows the old and the new one: check it before you export.
- *The log does not lie in a case folder:* the folders in the log are used if they are on this computer; otherwise only *Stay* is offered.

In the window, `//…` is a folder inside the folder of the .blend.

What *Switch* loads, all at once:
- `Import folder`: the one in the case folder where the log lies;
- `Export folder`:
  - export log: the folder where the log lies. If that is not in a case folder, the `Export folder` in the log counts first;
  - session log: the same place in the case folder as in the log, even if it does not exist yet (`Export ventricle` creates it). A folder outside the case folder is used if it is on this computer and the scene does not export there already (the next export would overwrite the old case);
  - otherwise it is set to `//` (not set). Then set it before you export, or the export lands next to the .blend;
- `Processed geometries`: the `Export folder` if both were the same folder in the log. Another folder is found as for a session log; if that fails, it becomes the `Export folder` too. `//` or empty stays;
- translation and angle of both valves, MV width, MV depth and AV diameter;
- the 13 algorithm setup variables and the approach.

What is not loaded: R_target and the valve area check tolerance (model parameters, the same for all cases; a different R_target in the log is reported), the values the pipeline steps compute themselves, the positions after the rotation, and the check boxes of the live comparison.

The landmarks (basal, apex, septum) come from the rotation log in the `Import folder` of the log's case on this computer, never from the rotation part of an export or session log and never from another case. After a fresh import, `Translate and rotate` then repeats the old rotation without picking nodes. Press it only after a fresh import, otherwise the geometry is rotated twice. Without a rotation log in that `Import folder`, pick the landmarks by hand. A rotation log chosen directly never asks and sets only the landmarks; the window warns if it is not in the current `Import folder`.

After loading, the window *Settings loaded* shows the case, the file, the kind of log, its date, what was kept and what is left to do. The console lists every changed value as `old -> new`. `OK` closes the window and leaves the steps for later. A broken or foreign file changes nothing, and `Ctrl+Z` undoes the whole load.

Logs written before the valve size fix (schema 1) hold out-of-date valve sizes, so their sizes are not loaded. Run `Calculate valve sizes` again; the window offers it as a button.

Logs of approach 3 or 4 written before schema 4 get a note: Connect builds the Übergang (the band between the apical part and the basal region) differently since then, so a new reconstruction differs from the export of that log. All settings are still loaded.
## Import ventricle geometries 
![Image of the import folder](/readme_images/Import.png)\
In the File Panel select an import folder either by manually input or by clicking the folder icon on the right side to browse through the file explorer. 
Afterwards just click "Import ventricles" to import all the *.STL* files within the selected folder automatically. They are placed at the top level of the scene. When it is done, all imported ventricles are selected.
## Setup pipeline
![Image of the setup pipeline](/readme_images/Pipeline.png)\
The steps for using this pipeline are indicated by the buttons F1 up to F5. 
F1 and F5 includes a clickable button for sorting the volumes and selecting the approach respectively. 
1. Sort volumes\
    1.1. Select all volumes (right after the import they are selected already)\
    1.2. Click button 'Sort volumes'\
    ![Image of the setup pipeline](/readme_images/Pipeline_button_one.png)
    \
    This restructures the list of selected objects such that the object with the smallest volume is the first object and all objects that were before that object are concatenated in the original order at the end of the object list. It also changes the names of the objects to the naming convention ventricle 0 ... X.
2. Setup ventricle position and rotation\
    2.1. Open panel 'Ventricle position (mm)'\
    ![Image of the Ventricle position panel](/readme_images/Ventricle_position.png)\
    2.2. Select only one ventricle and hide the others ('h'-key while selected)\
    2.3. Go into Edit mode\
    2.4. Select a single node centrally in the basal region and press button 'Select basal node' or manually change location of the basal node (before transformation) using the editboxes above the button\
    2.5. Select a single node at the ventricle apex and press button 'Select apex node' or manually change location of the apex node (before transformation) using the editboxes above the button\
    2.6. Select a single node at the ventricle septal ventricle wall and press button 'Select node at septum' or manually change location of the septal ventricle node (before transformation) using the editboxes above the button\
    2.7. Leave Edit mode\
    2.8. Unhide all ventricles and reselect them\
    2.9. Press button 'Translate and rotate'. This will rotate the ventricle and saves the result on a temporary save file named 'rotate' within the same directory as the import directory. It stops if a selected ventricle is already reconstructed, because it would replace the saved raw data: delete the ventricles and import the raw data again first. Before it rotates, it runs the node-connectivity check on the selected ventricles (see *Node-connectivity check*); if that fails, for example on an open raw mesh, nothing is rotated.\
    \
    Three points are selected on a ventricle to translate and rotate the ventricles. These transformations of the local ventricle coordinate system to a global coordinate system streamline the handling of the ventricle objects in future steps.
3. Setup valves\
    3.1. Open panel 'Valve options'\
    ![Image of the Valve options panel](/readme_images/Valve_options.png)\
    3.2. Change position (translation), rotation (angle) and size of the mitral and aortic valve using the respective textboxes: *MV width* (commissure to commissure), *MV depth* (antero-posterior) and *AV diameter*, all in mm\
    \
    This sets up the arrangement of the mitral and aortic valve. (These inputs can be checked by pressing the buttons 'Add valve interface nodes' and 'Build support structure around valves'. Note that this will add nodes to an existing object. So consider creating a copy before pressing those buttons.) The panel shows the MV width/depth and warns if it lies outside 1.15 to 1.35, which also catches swapped values.

    An additional button *Calculate valve sizes* reads directly from the import folder (Doppler CSVs, `inputPython.txt`, STL frames), fits the effective valve areas *A_fit* and sets MV width, MV depth and AV diameter so that the built valves have exactly these areas:
    - MV: depth = √(A_fit / (c · R_target)), width = R_target · depth;
    - AV: diameter = 2 · √(A_fit / a).

    *a* is the area of the valve template (`A<n>_MV_Boundary`, `A<n>_AV_Boundary`) at unit scale and *c* = a / (W_t · D_t) its fill factor, where W_t and D_t are the template's width and depth. Both are measured in the .blend for the current approach. *R_target* (field below the button, default 1.3) is the MV width/depth, a model parameter that is the same for all cases. The build multiplies the templates with the stretch factors s_x = width / W_t, s_y = depth / D_t (MV) and s = diameter / 2 (AV); the height follows with (s_x + s_y) / 2. The System Console lists A_fit, a, c, the sizes and the stretch factors. In A5 the MV is scaled to its ring area, not yet to the opening of the fully open leaflets; a warning says so.

    The results go to `calc_valve_diameters_outputs/summary.csv`, one row per case, SI units in the column names: `path, bpm_mv [1/min], bpm_av [1/min], approach, A_MV [m^2], A_AV [m^2], R_target [-], width_MV [m], depth_MV [m], d_AV [m]`. Both areas are positive magnitudes. If a fit has an unexpected sign (AV positive, MV negative), a warning says that the Doppler CSV probably uses the opposite direction convention (towards the probe = positive).
4. Setup algorithm variables\
    4.1. Open panel 'Algorithm setup variables'\
    ![Image of the Algorithm setup variables panel](/readme_images/Algorithm_setup.png)\
    4.2. Change variables for the algorithm. Threshold needs to be adjusted depending on geometry. The other settings are advanced and should not be changed lightly.\
    The six connection variables marked 'approach 5 only' are greyed out in approaches 3 and 4, whose connection does not use them.\
    \
    Description variables:
    - Threshold for basal region removal: Cartesian z-coordinate. All vertices above this threshold are deleted during the basal region removal
    - Use mean instead of max volume as reference: Changes the method for finding the reference ventricle to either the max or mean volume (True = Mean volume, False = Max volume)
    - Time RR-duration: Cardiac cycle duration
    - Time diastole: Diastole duration
    - Frames after interpolation: When using approach A5 the ventricle objects are interpolated to this amount of timeframes
    - Depth of poisson surface reconstruction algorithm: Maximum tree depth for Poisson surface reconstruction (https://hhoppe.com/poissonrecon.pdf)
    - Twist during connection algorithm (approach 5 only): Value for 'twist'-variable used in the bridge function of the looptools addon used to connect the apical and the basal region. (Usally the default value 0 fits best)
    - Refinement steps for insetting faces (approach 5 only): Amount of iterations of insetting faces during the connection algorithm
    - Maximum smoothing iterations (approach 5 only): Used in smoothing the connection of basal and apical region. Highest (initial) smoothing value
    - Minimum smoothing iterations (approach 5 only): Used in smoothing the connection of basal and apical region. Smallest smoothing value
    - Smoothing repetitions (approach 5 only): Used in smoothing the connection of basal and apical region. Amount of smoothing repetitions, each fading out over a wider band
    - Smoothing fade-out share of apical height (approach 5 only): The connection smoothing acts at full strength on everything above the removal threshold and fades out below it, following a cosine. The fade-out height is this share of the distance from the threshold down to the apex, so it scales with the size of the ventricle. Larger values give a softer transition but smooth more of the apical measurement data (default 20 %)
    - Volume preserving smoothing iterations: Taubin smoothing of the whole ventricle except the valve discs, applied after the connection has been smoothed, in all approaches. It removes segmentation noise from the apical region, which the connection smoothing never reaches, without shrinking the volume. Set to 0 to disable it (default 10)
5. Select approach\
    5.1. In panel 'Geometric ventricle reconstrucion pipeline press button 'Select approach'\
    ![Image of the setup pipeline](/readme_images/Pipeline_button_five.png)\
    5.2. In pop-up window choose approach from drop-down menu and confirm with 'OK'\
    \
    Change the valve modeling approach.
## Run pipeline
Select all ventricle objects (right after 'Quick reset' they are selected already) and either run all steps with the button 'Quick reconstruction' in the panel 'Geometric ventricle reconstruction pipeline' or do the following steps for a more comprehensive execution of the pipeline:\
![Image of the setup pipeline](/readme_images/Pipeline_optional.png)

Every step triangulates the geometry it creates, so all reconstructed objects (ventricles, aorta, atrium, valve zones) are pure triangle meshes; the per-ventricle vertex count therefore rises slightly. The mitral and aortic valve discs stay untouched — same nodes, same faces — as they form the interface to atrium and aorta. **Quick reconstruction** checks the result at the end and aborts, naming the object and face in the System Console, if a non-triangular face remains or the frames stop sharing one topology. The four manual buttons triangulate too; only *Quick reconstruction* runs that final check. After it, *Quick reconstruction* also runs the valve area check (see *Check valve areas* below). That check only warns and never aborts.

After *Quick reconstruction*, and after the last manual step 'Add atrium, aorta and valves', everything that was built is selected: the ventricles, aorta, atrium and valve zones. `Export ventricle` then writes all of it without selecting anything again. To reconstruct once more, for example with other valve positions, press 'Quick reset' first: *Quick reconstruction* and 'Remove basal region' stop with a message and change nothing as long as a reconstructed ventricle is selected or lies at the top level of the scene.

1. Remove basal region\
    1.1. Press button 'Remove basal region' in the panel 'Geometric ventricle reconstruction pipeline'\
    \
    This removes all vertices above the z-value for a reference ventricle. The vertices of the other ventricle object with identical indices to the deleted one in the reference are also deleted. The upper edge loop is smoothed such that all its vertices lay on the same xy-plane. Lastly the ventricle objects are shifted along the z-axis such that all xy-planes match with the reference ventricle xy-plane.
2. Create basal region\
    2.1. Press button 'Create basal region' in the panel 'Geometric ventricle reconstruction pipeline'\
    \
    This creates a reference basal region used the selected object. For that first the valve indices and a support structure are added to a copy of the reference ventricle. Then the Poisson surface reconstruction is applied to the vertices to create a surface object from all vertices. After that the object is remeshed and the apical region is removed while smoothing the lower edge loop of the resulting basal region. If multiple objects are selected, then a basal region will be created for each of the selected object, however, these basal regions will most likely not share the same topology. The button "Mesh Transformation" is required to remesh the objects to share the same topology.\
    \
    In approaches 3 and 4 a small hole between the aortic and the mitral valve is closed, so that only the lower edge loop stays open, and the lower edge loop is thinned to the typical edge length of the basal region. If an open edge is left that does not lie between the valves and their orifices, or the hole between the valves cannot be closed, the step stops with a message giving the number of open edges and their height: check the position and size of the valves, press 'Quick reset' and try again.
3. Connect basal and apical parts\
    3.1. Press button 'Connect basal and apical regions' in the panel 'Geometric ventricle reconstruction pipeline'\
    \
    **Approaches 3 and 4:** Every frame keeps its upper apical edge loop as it is, so it is not doubled. The lower edge loop of the basal region is the thinned one from 'Create basal region'. A band of triangles, the Übergang, fills the gap between the two loops; no Looptools bridge is used. The band is planned once on the reference ventricle: rows and loops with about the edge length of the basal region, matched by the angle around the long axis of the ventricle. Every new node is a fixed mix of nodes of both edge loops, so all frames get the same nodes and triangles.\
    \
    Then the Übergang is smoothed in every frame. The basal region except the valve discs, the band and the apical wall down to about 10 mm below the cut may move; on the apical wall the movement fades out downwards, so the data from the imaging stays as it is further down. The smoothing looks for the smoothest wall: no bumps or dents, the wall runs down from the edge of each valve instead of running in under it, and it does not narrow under a valve that sits further out than the wall below. Each frame is computed until its shape no longer changes, so the basal region follows the heart cycle calmly instead of moving in and out several times. The volume of each frame stays about the same, and the valve discs do not change. Finally the whole ventricle except the valve discs is relaxed with the volume preserving Taubin pass. This smoothing takes a few seconds per frame, up to about half a minute for a fine frame; Blender does not respond meanwhile; the mouse pointer shows a counter up to 9999, the System Console the frame being smoothed.\
    \
    After the smoothing the basal region and the Übergang get new, even triangles, planned once on the reference ventricle with the package gmsh: their size grows evenly from the small triangles at the valve rims to the triangles of the imaging data at the cut, and the corners of narrow triangles are widened along the smoothed surface. The valve discs and the apical part below the cut keep their nodes, the shape stays as smoothed, and all frames get the same nodes and triangles. If gmsh fails, Connect keeps the smoothed frames with their uneven triangles and shows a warning. At the end Connect also warns if the surface of a frame folds over, for example with the aortic valve far outside the cut edge; such a mesh can intersect itself, so check it before a simulation.\
    \
    Before any frame is changed, Connect checks that the package gmsh and the add-on file remesh_gmsh.py are installed, that both edge loops go once around the long axis without turning back and that the basal one lies above the apical one at every angle. Otherwise it stops with a message and the scene stays as it was. During the smoothing it stops with a message if a frame cannot be smoothed, for example if the frame is not a closed surface or the calculation gives no result; the frames before are then connected already, so press 'Quick reset' first. In both cases try another 'Threshold for basal region removal' or other valve positions.\
    \
    **Approach 5:** This creates a copy of the reference basal region for all apical region ventricle objects and connects them with the looptools_bridge function from the Blender addon Looptools. Since this connection creates long quadrangular faces, the faces need to be split using an integrated insetting algorithm leading to faces where the deviation of edge lengths are reduced. After that the faces are triangulated and iteratively smoothed. These processes are done for the reference ventricle object first and then copied to the other ventricles to remain node-connectivity.\
    \
    The smoothing works on weights rather than on a node selection. Every node above the removal threshold is smoothed at full strength, below it the strength fades out with a cosine (see 'Smoothing fade-out share of apical height'). A hard selection border would leave a heavily smoothed node next to an untouched one and visibly kink the surface. The nodes of the mitral and aortic valve discs are pinned and never move. Finally the whole ventricle, again except the valve discs, is relaxed with a volume preserving Taubin pass.\
    \
    In all approaches Connect ends with the node-connectivity check over all frames (see *Node-connectivity check* below) and stops with a message if it fails.
4. Add atrium, aorta and valves\
    4.1. Press button 'Add atrium, aorta and valves' in the panel 'Geometric ventricle reconstruction pipeline'\
    \
    This copies objects for aorta, atrium, mitral and aortic valve found in the Blender-project and scales, rotates and positions them at their respective places.

## Quick reset
![Image of the dev tools panel](/readme_images/File_management_quick_reset.png)\
Brings back the ventricles as they were saved by the last 'Translate and rotate', for example to reconstruct again with other settings. It deletes all objects at the top level of the scene, whether they are selected or not (objects inside sub-collections, such as the templates, stay), and loads the files from the folder `rotated` in the `Import folder`. Afterwards all ventricles are selected, so *Quick reconstruction* can be started right away. Other meshes that were selected during 'Translate and rotate' are loaded too, but not selected. If the folder `rotated` holds no ventricles, it stops with a message and deletes nothing.

## Export files
Option 1: Export ventricle function
- specify the path in `Export folder`
- select all objects to export (right after the reconstruction they are selected already)
- klick `Export ventricle`\
![Image of the dev tools panel](/readme_images/File_management_export_directory.png)

`Export ventricle` accepts pure triangle meshes only; otherwise it stops with `non-triangular face … Please triangulate the mesh first`. Pipeline output always satisfies this, so that message means the selected object did not come from the reconstruction.

If a selected ventricle is not reconstructed yet, for example right after 'Quick reset', a window asks first, because the export overwrites the ventricles in the `Export folder`. `OK` exports anyway; `Esc` or a click outside does nothing. It also asks for a finished ventricle that was imported again from an STL file, because an STL file does not store which part is a valve.

Option 2: Use Blender built-in export. For this:

Select all objects to export. Then go to `File→Export→.STL→...`
- tick ASCII checkbox
- Batch Mode Object
- tick selection only checkbox
- keep the other options at default
- leave name empty\
→export STL

## Optional usage: Development tools panel
![Image of the dev tools panel](/readme_images/Dev_tools.png)
### Compute volumes
Compute volumes of all selected objects and prints them to the Blender Python console.
### Get vertex indices
Print indices and their position vectors of all selected vertices.
### Get edge index
While exactly two neighbouring vertices are selected print the vertex indices and the edge index.
### Node-connectivity check
Check the node-connectivity of all selected objects. This includes:
- a check if there are any nodes with only two neighbouring vertices (this would lead to bad triangle face generation when exporting from blender)
- a check if the amount of vertices, edges and faces match
- a check if the edges and faces of all objects are created with the same vertices
- a check that every edge lies on exactly two faces, so the surface is closed (open edges and edges on more than two faces are selected)

A failed check names the object and what does not fit, in the status bar and in the System Console. Connect, 'Translate and rotate' and the export then stop.
### Color minimal distance to raw object
During the usage of the pipeline the longitudinal shift is saved as a variable bound to the respective object (ventricle 0 ... X). The user has to re-import the raw data and rename it to 'ref_obj'. While the reconstructed object is selected pressing the button 'Color minimal distance to raw object' will compute the minimal distance from each face-center of the reconstructed ventricle to any face-center of the reference object resulting in a 3d-representation of the Hausdorff distance (https://cgm.cs.mcgill.ca/~godfried/teaching/cg-projects/98/normand/main.html). The faces of the object are then colored with the distances which are normalized with the maximum value resulting in a scale from 0 to 1 (blue→white→red). To view the colors select 'Material Preview' in Blender (top right in 3D Viewport). This process give a qualitative visual representation of the quality of the reconstruction pipeline.

### Check valve areas
Compares the mitral and aortic valve areas of the built geometry with the areas that *Calculate valve sizes* fitted. It runs automatically at the end of *Quick reconstruction* and on the button *Check valve areas* at the end of the panel *Valve options* (shown with the development tools), for the selected ventricles or, if none are selected, for all `ventricle_<n>` objects. The result goes to the System Console; a deviation above the tolerance and an MV width/depth outside 1.15 to 1.35 are reported as warnings. The check never stops the reconstruction.
- **Why it is needed:** the panel sizes are not drawn as circles or ellipses. They stretch template meshes (`A*_MV_Boundary`, `A*_MV_Surface`, the porous zones, atrium, aorta). The check confirms that the built flow opening area, perm + res (the whole disc), equals A_fit and that the MV has the intended width/depth.
- **What it measures:**
  - the valve disc of every frame (faces in vertex group `MV` / `AV`); the output states how many frames were measured and whether they are identical;
  - the porous zones `mv_perm`, `mv_res`, `av_perm`, `av_res` (A4), or for A3 an estimate from the zone shares of the templates;
  - the MV width and depth in the valve frame of the scene;
  - as a cross-check, the bottom discs of `atrium` and `aorta`. In A3 they lie in the valve plane; in A4 they sit on top of the porous zones (0.1 · s_z above the valve plane, s_z = (s_x + s_y)/2). The note gives the height and the area; a gap or overlap between zones and vessel is reported.
  - The A5 mitral valve is a 3D valve and is not checked.
- **Target:** `A_MV` / `A_AV` from `calc_valve_diameters_outputs/summary.csv` of the case the Import folder belongs to. Without that file the target is the area the panel values stand for (c · width · depth, a · (d/2)²). Notes are printed if
  - the panel values differ from `summary.csv` by more than 0.5 %, for example after a manual change;
  - `summary.csv` was computed for another approach;
  - `summary.csv` has the old format (radii instead of sizes): then only A_fit is used; run *Calculate valve sizes* again.
- **Settings** (panel *Valve options*): *Tolerance*, the allowed area deviation, default 2 %.
- **Output per valve:** the areas, their share of the target, the mean velocity factor at equal flow, the size factor for width and depth (or the diameter) that would make the area match, the MV width/depth and the stretch factors.
- *Calculate valve sizes* and the build stop with an error while the .blend still holds imperm templates (see *Merge imperm into res*). The check then reports a warning with the same hint and leaves the reconstruction as it is.

The same comparison runs outside Blender with `tools/valve_area_diagnosis.py` (standard library only). It reads the templates from `GVR-Pipeline.blend` and measures exported STLs. Example from the repository root:
```bash
python tools/valve_area_diagnosis.py --map --export dataset/example/export --session dataset/example/Session_Logs/<session>.json --summary dataset/example/calc_valve_diameters_outputs/summary.csv
```

### Transform Objects
By selecting multiple meshes with similar orientation, this button picks a mesh to use as reference, and then creates of copy and transform it into each of the other selected meshes. This aims to make sure that all the meshes share the same topology. It is transformed using a BvH Tree based transformation.

# Comparison of volume curves (raw vs. reconstructed)
![Image of the plotting functionality](/readme_images/Plot_volume_comparison.png)\
This panel (labelled **"Comparison of volume curves"** in the *Development tools* panel) compares the left-ventricular **volume over the cardiac cycle** of your **raw input data** against the **reconstructed geometries** produced by this pipeline. It draws three curves — the raw frames, the reconstructed frames, and the temporally interpolated reconstruction — and marks end-diastole (**ED**, volume maximum) and end-systole (**ES**, volume minimum). Use it to judge how well the reconstruction preserves the volume dynamics. The legend and the System Console also give the **stroke volume** (largest minus smallest frame volume) and the **ejection fraction** of both sides, and by how many percent the reconstructed stroke volume differs from the raw one. Two modes are available: the default **file-based** comparison against an exported folder, and a **Live** mode (below) that compares the ventricles currently in your scene without exporting first.

Volumes are computed from the mesh **connectivity** (`Connectivity/*.txt`), not from the STL files directly, so both the raw and the reconstructed side must have been exported together with their `Connectivity/` folder (see the structure below).

**Prerequisites**
- Run **"Translate and rotate"** first — it writes the raw, aligned data (including its `Connectivity/`) into `<Import folder>/rotated/`.
- **Export** the reconstructed ventricles (**"Export ventricle"**) so the processed geometries also have a `Connectivity/` folder. *(File-based mode only — skipped in **Live** mode.)*

**Inputs — set these before running**
- **Import folder** (in the *File* panel) — points at the raw STL frames. The raw comparison data is taken from `<Import folder>/rotated/`. If that folder is missing, you are asked to run *Translate and rotate* first.
- **`inputPython.txt`** — the settings file shared with the rest of the pipeline (RR duration, number of frames, start/end frame, interpolation method). It is found **automatically** in the *Import folder* or **one level above** it — there is no field for it.
- **Processed geometries** (in this panel) — the folder holding the reconstructed geometries to compare. **If it is left empty, the *Export folder* is used instead.**

**Running it**
- **Show** — displays the plot. If an interactive matplotlib backend is available (a Qt binding such as *PyQt5* installed in Blender's Python), the plot opens in an interactive window **in a separate process, so Blender stays responsive** (the window may appear behind Blender — Alt-Tab to it). Otherwise the plot is written to a temporary PNG and opened with your operating system's default image viewer.
- **Save** — writes the plot and the underlying data to disk (see *Outputs*).

**Outputs** — **Save** writes into `<Processed geometries>/volume_comparison/`:
- `volume_curve_comparison.png` — the plotted curves
- `_volume_frames_volumes.csv` — per-frame volumes of the reconstructed geometry
- `_volume_interp_volumes.csv` — the interpolated volume curve

### Live mode — compare the current selection (no export needed)
Tick **Live comparison** to compare the ventricles **currently in your scene** against the raw data, without exporting first (only *Translate and rotate* is required, for the raw side).
- **Objects used:** if a complete frame set (`ventricle_0 … ventricle_N-1`) is selected, that selection is used; otherwise all top-level `ventricle_*` meshes in the scene are taken automatically. A wrong count or a mismatched topology between frames is reported to the System Console and nothing is plotted.
- **Processed geometries** and **Save** are disabled in this mode — use **Show**.
- **Outputs** go to a fresh folder under Blender's temp directory (`gvr_live_compare_<id>/`), holding `Connectivity/` and the same `volume_comparison/` PNG + CSVs that *Save* produces. The exact path is printed to the System Console.
- **Delete temp after showing:** when ticked, that temp folder is removed as soon as the plot has been prepared (the plot window itself is unaffected); when unticked it is kept until Blender exits.

If a required input is missing (no `rotated/`, no `inputPython.txt`, an `inputPython.txt` without the number of frames, the RR duration or the ED/ES setting, or no valid *Processed geometries* folder), a clear message appears in Blender's status bar and in the **System Console** (`Window → Toggle System Console`) and nothing is plotted.

**Case folder structure**\
A typical case is organised as shown below; the entries relevant to this panel are annotated. The *Processed geometries* / *Export folder* does **not** have to live inside the case folder — it can be anywhere; this is just a common layout.
```
<case>/
├── inputPython.txt              ← settings; found here or inside the Import folder
├── STL/                         ← set as "Import folder" (the raw STL frames)
│   └── rotated/                 ← created by "Translate and rotate" -> RAW comparison data
│       ├── ventricle_0.stl, ventricle_1.stl, ...
│       └── Connectivity/
│           ├── ventricle_faces.txt
│           └── ventricle_verts_0.txt, ventricle_verts_1.txt, ...
├── export/                      ← "Export folder" / "Processed geometries" -> RECONSTRUCTED data
│   ├── ventricle_0.stl, ventricle_1.stl, ...
│   ├── Connectivity/
│   │   ├── ventricle_faces.txt
│   │   └── ventricle_verts_0.txt, ...
│   └── volume_comparison/       ← created by "Save" (png + csv outputs)
└── calc_valve_diameters_outputs/
```

# Authors and acknowledgment
- Author: Daniel Verhülsdonk
- Supervision by: Jan-Niklas Thiel (thiel@ame.rwth-aachen.de) and Michael Neidlin

# Application
Video on how to use the pipeline in further CFD simulations at https://www.youtube.com/watch?v=C1O20YvkCJs\
This tool was used in the following 2 publications:

### 1. Quantifying the Impact of Mitral Valve Anatomy on Clinical Markers Using Surrogate Models and Sensitivity Analysis
https://doi.org/10.1016/j.compbiomed.2025.110265

This pipeline was used to create the ventricle geometries that were used to run Ansys Fluent CFD simulations necessary for training the surrogate models. More details on using this automated CFD model and the corresponding setup files can be found here:

https://doi.org/10.5281/zenodo.12519189

https://www.youtube.com/watch?v=gO0ZYzpblLA

### 2. An interactive computational pipeline to investigate ventricular hemodynamics with real-time three-dimensional echocardiography and computational fluid dynamics
https://doi.org/10.1002/eng2.13041

This pipeline was used to perform geometry processing for CFD models of ventricular blood flow. We showcase its use on real-time three-dimensional echocardiography data of three patient datasets from two different clinical centers.

# License
MIT License

Copyright (c) [2024] [Institute of Applied Medical Engineering - Cardiovascular Engineering (AME-CVE) RWTH Aachen]

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
