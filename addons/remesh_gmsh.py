"""New triangles for the basal region and the Übergang with gmsh, run in its own Python process (no bpy).

    python remesh_gmsh.py IN.npz OUT.npz

IN: X (n, 3) world coordinates of the smoothed reference, t (m, 3) its triangles, free (n,) the nodes to replace (neither
valve nor apical), h (n,) the target edge length per node (remesh_target_size in the add-on). OUT: keep (the old nodes that
stay, in their order), P (k, 3) the new nodes, faces (indices into keep, then into P). The nodes on the rim of the
replaced region (cut edge, valve rims) stay.
gmsh runs in this separate process because gmsh.initialize() crashes inside Blender 3.1 (Linux, gmsh 4.15.2).
"""
import sys

import gmsh
import numpy as np


def remesh(X, t, free, h):
    n = len(X)
    R = free[t].any(1)  # The triangles to replace; their rim is the cut edge and the two valve rims.
    rim = np.zeros(n, bool)
    rim[t[R].ravel()] = True
    rim &= ~free
    gmsh.initialize(readConfigFiles=False, interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("uebergang")
        s = gmsh.model.addDiscreteEntity(2)
        nodes = np.unique(t[R])
        gmsh.model.mesh.addNodes(2, s, nodes + 1, X[nodes].ravel())
        gmsh.model.mesh.addElementsByType(s, 2, [], (t[R] + 1).ravel())
        gmsh.model.mesh.classifySurfaces(np.pi, True, True, np.pi)  # Rims become curves; pieces that one map can flatten.
        gmsh.model.mesh.createGeometry()  # A map of the old triangles: the new nodes lie on them.
        gmsh.model.geo.synchronize()  # Sets the model size; without it gmsh caps every element size at 1.
        surfaces = gmsh.model.getEntities(2)
        inner = [(1, c) for _, c in gmsh.model.getEntities(1) if len(gmsh.model.getAdjacencies(1, c)[0]) > 1]
        gmsh.model.mesh.clear(surfaces + inner)  # Curves between two pieces get new nodes, the rims keep theirs.
        # The target size h lives on the old triangles as a view (x1 x2 x3 y1 y2 y3 z1 z2 z3 h1 h2 h3 per triangle);
        # gmsh interpolates it linearly wherever it places a node.
        view = gmsh.view.add("h")
        gmsh.view.addListData(view, "ST", int(R.sum()),
                              np.hstack([X[t[R]].transpose(0, 2, 1).reshape(-1, 9), h[t[R]]]).ravel())
        field = gmsh.model.mesh.field.add("PostView")
        gmsh.model.mesh.field.setNumber(field, "ViewTag", view)
        gmsh.model.mesh.field.setNumber(field, "UseClosest", 0)  # Interpolate, not the value of the closest node.
        gmsh.model.mesh.field.setAsBackgroundMesh(field)
        # The spacing of the rims also runs inwards (the smaller size counts): no triangle coarser than a fine rim, which
        # would join rim nodes; sizes from points and curvature off.
        for key, value in (("Mesh.MeshOnlyEmpty", 1), ("Mesh.Renumber", 0), ("Mesh.Algorithm", 1),
                           ("Mesh.MeshSizeExtendFromBoundary", 1), ("Mesh.MeshSizeFromPoints", 0),
                           ("Mesh.MeshSizeFromCurvature", 0)):
            gmsh.option.setNumber(key, value)
        gmsh.model.mesh.generate(2)
        gmsh.model.mesh.optimize("Laplace2D", False, 10, surfaces)  # Smooth the new nodes along the old triangles once.
        tags, xyz, _ = gmsh.model.mesh.getNodes()
        types, _, conn = gmsh.model.mesh.getElements(2)
    finally:
        gmsh.finalize()
    if list(types) != [2]:
        raise RuntimeError(f"gmsh returned element types {list(types)}, not triangles only")
    tags, xyz = tags.astype(np.int64), xyz.reshape(-1, 3)
    i = np.minimum(tags - 1, n - 1)
    old = (tags <= n) & rim[i] & (np.abs(xyz - X[i]).max(1) < 1e-9)
    if old.sum() != rim.sum():
        raise RuntimeError("gmsh moved a node of the cut edge or of a valve rim")
    keep = np.flatnonzero(~free)
    index = np.full(tags.max() + 1, -1)
    index[tags[old]] = np.searchsorted(keep, tags[old] - 1)
    index[tags[~old]] = len(keep) + np.arange((~old).sum())
    faces = flip_rim_triangles(index[np.asarray(conn[0], np.int64).reshape(-1, 3)], len(keep), np.vstack([X[keep], xyz[~old]]))
    if (faces < len(keep)).all(1).any():  # Such a triangle would join a valve disc or lie flat along a rim.
        raise RuntimeError("gmsh joined three rim nodes in one triangle")
    return keep, xyz[~old], faces


def flip_rim_triangles(faces, n_old, Y):
    """Flip away new triangles made of three old rim nodes: gmsh sometimes lays one flat along a straight valve rim (seen
    at the straight side of the MV). Its longest inner edge goes to the neighbour's far node, if both new triangles keep
    the neighbour's side of the surface."""
    normal = lambda f: np.cross(Y[f[1]] - Y[f[0]], Y[f[2]] - Y[f[0]])
    for _ in range(len(faces)):
        rim = np.flatnonzero((faces < n_old).all(1))
        if not len(rim):
            break
        i, f = rim[0], faces[rim[0]]
        best = None
        for k in range(3):  # edge f[k] -> f[k + 1], the far node f[k + 2]
            a, c, b = f[k], f[(k + 1) % 3], f[(k + 2) % 3]
            j = np.flatnonzero((faces == a).any(1) & (faces == c).any(1))
            j = j[j != i]
            if len(j) == 1 and (best is None or np.linalg.norm(Y[a] - Y[c]) > best[0]):
                best = (np.linalg.norm(Y[a] - Y[c]), a, c, b, j[0])
        if best is None:
            break
        _, a, c, b, j = best
        d = faces[j][(faces[j] != a) & (faces[j] != c)][0]
        new = np.array([[a, d, b], [c, b, d]])
        if min(normal(x) @ normal(faces[j]) for x in new) <= 0:
            break
        faces[i], faces[j] = new
    return faces


if __name__ == "__main__":
    with np.load(sys.argv[1]) as d:
        keep, P, faces = remesh(d["X"], d["t"], d["free"], d["h"])
    np.savez(sys.argv[2], keep=keep, P=P, faces=faces)
