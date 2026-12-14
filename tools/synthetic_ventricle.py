"""Synthetic left ventricle: twelve frames of one closed triangle mesh, already in the pose of 'Translate and rotate'.

    python tools/synthetic_ventricle.py OUT_DIR    # writes ventricle_0.stl ... ventricle_11.stl (binary)

Apex at z = 0, long axis along z. The shape is an egg (two half ellipsoids) with an elliptic cross-section and a
smooth dent, so the cut is not round. Every frame has the same vertex and triangle list, like tracked STL frames;
ventricle_2 is the largest and ventricle_8 the smallest. The rings of the mesh are tilted against the horizontal cut so
that the cut crosses them like in real data. Sizes, volume curve and position follow the numbers of the first real case
(cut at 44 mm, mitral valve at the origin, aortic valve 17 mm away in +y): the long axis passes through the
mitral valve close to its edge, and the aortic valve sits outside the wall at the cut.
"""
import struct
import sys
from pathlib import Path

import numpy as np

SEGMENTS, RINGS = 56, 40  # mesh resolution around and along the long axis (edges of about 2.5 mm)
HEIGHT = 70.0  # mm, apex to top in the largest frame
EQUATOR = 0.62  # share of the height where the egg is widest
SEMI_AXES = (17.4, 16.6)  # mm, x and y half widths in the largest frame
RING_TILT = 2.0  # mm, how far the rings of the mesh leave the horizontal
DENT = 1.0  # mm, depth of a smooth dent with three lobes around the axis
# Filling of each frame from 0 (end systole) to 1 (end diastole), like the volume curve of the real case; size and
# position follow it. Pairs below are (end systole, end diastole).
FILLING = (0.88, 0.89, 1.0, 0.85, 0.61, 0.37, 0.17, 0.06, 0.0, 0.09, 0.48, 0.72)
RADIUS_SCALE = ((0.90, 0.80), (1.0, 1.0))  # x and y; the wall towards the aortic valve moves in more
HEIGHT_SCALE = (0.89, 1.0)
CENTRE = ((-4.4, -2.0), (-3.3, 1.5))  # mm, xy of the long axis; it moves away from the aortic valve in systole


def triangles():
    """The triangles of the closed mesh: a fan at the apex, staggered strips between the rings and a fan at the top"""
    ring = lambda i: 1 + (i - 1) * SEGMENTS  # first vertex of ring i (1 .. RINGS - 1)
    top = 1 + (RINGS - 1) * SEGMENTS
    tris = [(0, ring(1) + (j + 1) % SEGMENTS, ring(1) + j) for j in range(SEGMENTS)]
    for i in range(1, RINGS - 1):
        a, b = ring(i), ring(i + 1)
        for j in range(SEGMENTS):
            j1 = (j + 1) % SEGMENTS
            if i % 2:  # ring i + 1 is turned by half a segment against ring i
                tris += [(a + j, a + j1, b + j), (a + j1, b + j1, b + j)]
            else:
                tris += [(a + j, a + j1, b + j1), (a + j, b + j1, b + j)]
    tris += [(top, ring(RINGS - 1) + j, ring(RINGS - 1) + (j + 1) % SEGMENTS) for j in range(SEGMENTS)]
    return np.array(tris, dtype=np.int64)


def vertices(filling):
    """The vertices of one frame for a filling between 0 (end systole) and 1 (end diastole)"""
    mix = lambda pair: np.add(pair[0], filling * np.subtract(pair[1], pair[0]))
    (s_x, s_y), height, (cx, cy) = mix(RADIUS_SCALE), HEIGHT * mix(HEIGHT_SCALE), mix(CENTRE)
    t = np.arange(1, RINGS) / RINGS
    th = 2 * np.pi * np.arange(SEGMENTS) / SEGMENTS + np.where(np.arange(1, RINGS) % 2 == 0, np.pi / SEGMENTS, 0)[:, None]
    tt = np.broadcast_to(t[:, None], th.shape)
    rel = (tt - EQUATOR) / np.where(tt < EQUATOR, EQUATOR, 1 - EQUATOR)
    rho = np.sqrt(np.clip(1 - rel ** 2, 0, 1)) * (1 - DENT / SEMI_AXES[0] * np.cos(3 * th) ** 2 * np.sin(np.pi * tt))
    x = cx + s_x * SEMI_AXES[0] * rho * np.cos(th)
    y = cy + s_y * SEMI_AXES[1] * rho * np.sin(th)
    z = height * tt + RING_TILT * np.sin(th) * np.sin(np.pi * tt)
    ring_co = np.stack([x, y, z], axis=-1).reshape(-1, 3)
    return np.vstack([[cx, cy, 0.0], ring_co, [cx, cy, height]])


def frames():
    """Vertices of every frame and the shared triangle list"""
    return [vertices(f) for f in FILLING], triangles()


def write_stl(path, co, tris):
    """Write a binary STL with outward normals"""
    p = co[tris]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    n /= np.linalg.norm(n, axis=1)[:, None]
    with open(path, "wb") as fh:
        fh.write(b"synthetic ventricle".ljust(80, b" ") + struct.pack("<I", len(tris)))
        for normal, tri in zip(n, p):
            fh.write(struct.pack("<12fH", *normal, *tri.ravel(), 0))


def self_check():
    """Closed, consistently oriented with outward normals, same topology, largest ventricle_2, smallest ventricle_8"""
    cos, tris = frames()
    e = np.sort(np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), 1)
    assert (np.unique(e, axis=0, return_counts=True)[1] == 2).all(), "every edge on two triangles"
    directed = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    assert len(np.unique(directed, axis=0)) == len(directed), "all triangles oriented alike"
    vol = [np.einsum("ij,ij->i", np.cross(c[tris[:, 0]], c[tris[:, 1]]), c[tris[:, 2]]).sum() / 6 for c in cos]
    assert min(vol) > 0 and int(np.argmax(vol)) == 2 and int(np.argmin(vol)) == 8, vol
    return vol


if __name__ == "__main__":
    volumes = self_check()
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    cos, tris = frames()
    for k, co in enumerate(cos):
        write_stl(out / f"ventricle_{k}.stl", co, tris)
    print(f"{len(cos)} frames, {len(cos[0])} vertices, {len(tris)} triangles, volumes "
          f"{min(volumes) / 1000:.1f} to {max(volumes) / 1000:.1f} ml -> {out}")
