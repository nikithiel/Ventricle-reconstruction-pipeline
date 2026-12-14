"""A measure of the basal region after Connect: four numbers per frame and valve, one over the cycle.

    python tools/basal_measure.py --self-test

Library, numpy and scipy only (no bpy):
    values = measure_frame(co, tris, av, mv, n_apical, T)   # {"AV": {"winkel": ..., ...}, "MV": {...}}
    violations(values)                                      # e.g. ["AV winkel", "AV delle not measurable"]; [] = good
    flattern(post, pre, tris, valves, n_apical, T, ref)     # mm, good up to LIMITS["flattern"]
    self_test()                                             # AssertionError if the measure is broken

co (n, 3): world coordinates in mm, z up, of a closed triangle mesh tris (m, 3); av, mv: boolean node masks of the
valve discs (vertex groups AV and MV); the first n_apical nodes are the apical part; T: height of the cut. post, pre
(frames, n, 3): all frames of the cycle in numerical order, after Connect and before the smoothing of the Übergang
(valves: av | mv, ref: index of the reference frame in that order; all frames share tris). Inputs that cannot be a
frame in mm with the apical nodes first raise ValueError; the order of the frames and ref are the caller's duty.

Per valve, thresholds in LIMITS:
winkel  smallest angle between wall and valve plane over the rim nodes where wall starts (not the roof) [deg]; 90 = the
        wall runs down along the valve normal. Wall direction: mean of the cut points 1 to 2.5 mm from the node in the
        plane of the valve normal and the outward direction. Good from 85.
delle   deepest concave bay [mm]: sections across the valve rim every STEP deg trace the wall from the rim (or from
        the edge of the roof) to ZONE mm below T; largest gap under a ruler laid on from outside. Good up to 1.
knick   strongest inward bend over ELL mm in any direction [deg], quadric fit to the surface; wall nodes from RIM mm
        off the rim down to ZONE mm below T, each to the nearer valve; the value that 3 mm² reach. Good up to 20.
knie    strongest outward bend over ELL mm along the sections that start at the rim, minus the same on the target
        contour: the least bent curve from the rim to the cut that runs into the apical wall and leaves the rim at
        90 deg or more [deg]. Good up to 25.
flattern  over the cycle [mm]: the surface swings in and out more than once. Per node the largest extra stroke
        (rainflow beyond one in and one out) of its distance along the reference normal, minus the largest one of
        the 8 nearest raw apical nodes; the value that 10 mm² reach, worst of four regions (near the valves, rest of
        the basal region, band, apical nodes 20 mm below T). Good up to 0.5.
A value that cannot be measured (no rim node or section counts) is a violation, "not measurable". Known limit: a
section that crosses less than RIM mm of roof counts from the rim, so knie also sees a sharp edge of the roof there and
then depends on the STEP grid.
"""
import sys

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import Delaunay, cKDTree

RHO = 3.0  # mm: radius of the curvature fits, Gauss weight sigma RHO / 2
ELL = 3.0  # mm: a bend is curvature * ELL
RIM = 1.5  # mm off the valve rim: there only winkel counts
STEP = 15  # deg between the sections around a valve
OBLIQUE = 40  # deg: a section meeting the wall at the cut more obliquely than this does not count
ZONE = 10.0  # mm below T: delle and knick count down to here, the apical part may change there
KNEE_BELOW = 6.0  # mm of contour below the cut for knie and its target contour
H = 0.25  # mm: spacing of the resampled contours
SAMPLE = 0.6  # mm: spacing of the samples on the triangles for the surface curvature
LIMITS = dict(winkel=85.0, delle=1.0, knick=20.0, knie=25.0, flattern=0.5)


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-300)


class _Mesh:
    def __init__(self, co, tris, av, mv, n_apical):
        t = np.asarray(tris, np.int64)
        if np.einsum("ij,ij->i", co[t[:, 0]], np.cross(co[t[:, 1]], co[t[:, 2]])).sum() < 0:
            t = t[:, ::-1]  # outward
        n, self.co, self.t = len(co), co, t
        self.val, self.apical = av | mv, np.arange(n) < n_apical
        self.fn, (self.vn, self.area) = _unit(np.cross(co[t[:, 1]] - co[t[:, 0]], co[t[:, 2]] - co[t[:, 0]])), _normals(co, t)
        self.edge_tris = {}
        for ti, (a, b, c) in enumerate(t.tolist()):
            for e in ((a, b), (b, c), (c, a)):
                self.edge_tris.setdefault((min(e), max(e)), []).append(ti)
        e = np.array(list(self.edge_tris))
        self.graph = coo_matrix((np.linalg.norm(co[e[:, 0]] - co[e[:, 1]], axis=1), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
        self.hull = Delaunay(co[self.val, :2])
        self.roof = ~self.val & (self.hull.find_simplex(co[:, :2]) >= 0) & (self.vn[:, 2] > 0.5)
        self.valves = {}
        for name, m in (("AV", av), ("MV", mv)):
            c0 = co[m].mean(0)
            nrm = np.linalg.svd(co[m] - c0)[2][2]
            inside = m[t].all(1)
            rim = np.array([k for k, ts in self.edge_tris.items() if m[k[0]] and m[k[1]] and len(ts) == 2
                            and inside[ts[0]] != inside[ts[1]]])
            self.valves[name] = dict(mask=m, c0=c0, n=nrm if nrm[2] > 0 else -nrm, rim=rim, disc=Delaunay(co[m, :2]),
                                     dist=dijkstra(self.graph, directed=False, indices=np.unique(rim), min_only=True))


def measure_frame(co, tris, av, mv, n_apical, T):
    """{"AV": {"winkel", "delle", "knick", "knie"}, "MV": {...}} of one frame (nan where nothing counts)"""
    co, av, mv = np.asarray(co, float), np.asarray(av, bool), np.asarray(mv, bool)
    if av.shape != (len(co),) or mv.shape != (len(co),) or not av.any() or not mv.any() or (av & mv).any():
        raise ValueError("basal measure: av and mv must be masks of all nodes, neither empty, without a common node")
    _check(co, av | mv, n_apical, T)
    m = _Mesh(co, tris, av, mv, n_apical)
    d_av, d_mv = m.valves["AV"]["dist"], m.valves["MV"]["dist"]
    nodes = np.flatnonzero(~m.val & ~m.roof & (m.co[:, 2] > T - ZONE) & (np.minimum(d_av, d_mv) >= RIM))
    bend, to_av = _inward_bend(m, nodes), d_av[nodes] <= d_mv[nodes]
    out = {}
    for name in ("AV", "MV"):
        sections = [s for phi in range(-180, 180, STEP) if (s := _section(m, name, phi, T)) is not None]
        mine = to_av if name == "AV" else ~to_av
        out[name] = dict(winkel=_winkel(m, name), delle=max((d for d, _ in sections), default=np.nan),
                         knick=_peak(bend[mine], m.area[nodes][mine], 3.0),
                         knie=max((k for _, k in sections if np.isfinite(k)), default=np.nan))
    return out


def violations(values):
    """the thresholds a frame violates, e.g. ["AV winkel", "AV delle not measurable"]"""
    return [f"{k} {c}" + ("" if np.isfinite(v) else " not measurable") for k in ("AV", "MV")
            for c in ("winkel", "delle", "knick", "knie") for v in [values[k][c]]
            if not (v >= LIMITS[c] if c == "winkel" else v <= LIMITS[c])]  # nan fails both


def _check(co, val, n_apical, T):
    """ValueError unless co (nodes or frames x nodes) is finite and the first n_apical nodes are the apical part: at
    most 3 mm above the cut T and reaching ZONE mm below it, the other nodes at most 3 mm below it, the valves above it
    (catches metres, a wrong T and a node order without the apical part first)"""
    z = co[..., 2]
    if not np.isfinite(co).all():
        raise ValueError("basal measure: coordinates must be finite")
    if not 0 < n_apical < co.shape[-2]:
        raise ValueError(f"basal measure: n_apical = {n_apical} must lie between 0 and the node count {co.shape[-2]}")
    apical, other = z[..., :n_apical], z[..., n_apical:][..., ~val[n_apical:]]
    if apical.max() > T + 3 or apical.min() > T - ZONE or other.min() < T - 3 or z[..., val].min() <= T:
        raise ValueError(f"basal measure: expected coordinates in mm with the first n_apical = {n_apical} nodes below the "
                         f"cut T = {T:g} mm, reaching {ZONE:g} mm below it, and the valves above it")


def _peak(values, area, a0):
    """the largest value that at least a0 mm² reach (one node alone does not count)"""
    if not len(values):
        return np.nan
    o = np.argsort(-values)
    return float(values[o[min(np.searchsorted(np.cumsum(area[o]), a0), len(o) - 1)]])


# ---------------------------------------------------------------------------- winkel and knick on the surface
def _winkel(m, name):
    co, t, K = m.co, m.t, m.valves[name]
    e = np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    r = np.unique(e[K["mask"][e[:, 0]] & ~m.val[e[:, 1]], 0])
    u = co[r] - K["c0"]
    u = _unit(u - np.outer(u @ K["n"], K["n"]))
    q = (co[r] + 2.0 * u)[:, :2]  # 2 mm outside the rim: roof if in the top view hull of the valves but in no disc
    roof = (m.hull.find_simplex(q) >= 0) & np.all([v["disc"].find_simplex(q) < 0 for v in m.valves.values()], axis=0)
    r, u = r[~roof], u[~roof]
    near = np.isfinite(dijkstra(m.graph, directed=False, indices=r, unweighted=True, limit=4))  # no other layer
    wall_tris, angles = ~m.val[t].all(1), []
    for i in range(len(r)):
        sub = t[wall_tris & near[i][t].all(1)]
        a, b = sub.ravel(), np.roll(sub, -1, axis=1).ravel()  # the three edges of each triangle
        d = (co - co[r[i]]) @ np.cross(K["n"], u[i])
        cut = (d[a] >= 0) != (d[b] >= 0)
        a, b = a[cut], b[cut]
        p = co[a] + (d[a] / (d[a] - d[b]))[:, None] * (co[b] - co[a]) - co[r[i]]
        p = p[(np.linalg.norm(p, axis=1) >= 1.0) & (np.linalg.norm(p, axis=1) <= 2.5)]
        if len(p):
            w = _unit(p.mean(0))
            th = np.degrees(np.arctan2(-(w @ K["n"]), -(w @ u[i])))
            angles.append(th + 360 if th <= -90 else th)
    return float(min(angles)) if angles else np.nan


def _samples(co, t, skip):
    """points on the triangles (without skip) at most about SAMPLE mm apart, their area and triangle: the curvature
    then does not depend on the node density"""
    longest = np.max([np.linalg.norm(co[t[:, a]] - co[t[:, b]], axis=1) for a, b in ((0, 1), (1, 2), (2, 0))], axis=0)
    split = np.maximum(1, np.ceil(longest / SAMPLE).astype(int))
    area = np.linalg.norm(np.cross(co[t[:, 1]] - co[t[:, 0]], co[t[:, 2]] - co[t[:, 0]]), axis=1) / 2
    P, A, I = [], [], []
    for k in np.unique(split[~skip]):
        b = np.array([((i + 1 / 3) / k, (j + 1 / 3) / k) for i in range(k) for j in range(k - i)]
                     + [((i + 2 / 3) / k, (j + 2 / 3) / k) for i in range(k - 1) for j in range(k - 1 - i)])
        b = np.column_stack([b, 1 - b.sum(1)])
        idx = np.flatnonzero((split == k) & ~skip)
        P.append(np.einsum("kb,ibd->ikd", b, co[t[idx]]).reshape(-1, 3))
        A.append(np.repeat(area[idx] / len(b), len(b)))
        I.append(np.repeat(idx, len(b)))
    return np.vstack(P), np.concatenate(A), np.concatenate(I)


def _inward_bend(m, nodes):
    """inward bend over ELL [deg] at the nodes: quadric in the tangent frame of the node, fitted to the samples on the
    triangles within RHO along the mesh (valve discs left out), weight area * Gauss"""
    co, t = m.co, m.t
    P, A, I = _samples(co, t, m.val[t].all(1))
    out = np.zeros(len(nodes))
    for i, p in enumerate(nodes):
        if i % 500 == 0:  # in blocks: the distance matrix is block x all nodes
            D = dijkstra(m.graph, directed=False, indices=nodes[i:i + 500], limit=RHO + 0.5)
        nb = np.flatnonzero(np.isfinite(D[i % 500])[t].any(1)[I])
        q = P[nb] - co[p]
        r2 = (q * q).sum(1)
        nb, q, r2 = nb[r2 <= RHO * RHO], q[r2 <= RHO * RHO], r2[r2 <= RHO * RHO]
        if len(nb) < 12:
            continue
        n = m.vn[p]
        e1 = _unit(np.cross(n, [1.0, 0, 0]) if abs(n[0]) < 0.9 else np.cross(n, [0, 1.0, 0]))
        u, v, w = q @ e1, q @ np.cross(n, e1), q @ n
        wt = np.sqrt(A[nb] * np.exp(-r2 / (2 * (RHO / 2) ** 2)))
        a, b, c, d, e, _ = np.linalg.lstsq(np.stack([u * u, u * v, v * v, u, v, np.ones_like(u)], 1) * wt[:, None],
                                           w * wt, rcond=None)[0]
        S = np.linalg.solve([[1 + d * d, d * e], [d * e, 1 + e * e]], np.array([[2 * a, b], [b, 2 * c]]) / np.sqrt(1 + d * d + e * e))
        out[i] = np.degrees(max(0.0, np.linalg.eigvals(S).real.max()) * ELL)
    return out


# ---------------------------------------------------------------------------- sections across the rim: delle, knie
def _trace(m, dist, edge, tri):
    """from edge into tri and on through the mesh along the plane dist = 0, up to 200 mm, to an edge between two valve
    nodes or to the border: the points (without the start) and the triangles crossed"""
    co, t = m.co, m.t
    point = lambda k: co[k[0]] + dist[k[0]] / (dist[k[0]] - dist[k[1]]) * (co[k[1]] - co[k[0]])
    P, tris, s = [point(edge)], [], 0.0
    while s < 200.0 and len(tris) < 5000:
        edge = next(k for a, b in ((0, 1), (1, 2), (2, 0)) if (k := (min(t[tri][a], t[tri][b]), max(t[tri][a], t[tri][b])))
                    != edge and (dist[k[0]] > 0) != (dist[k[1]] > 0))  # the plane leaves the triangle by one other edge
        P.append(point(edge))
        tris.append(tri)
        s += np.linalg.norm(P[-1] - P[-2])
        other = [x for x in m.edge_tris[edge] if x != tri]
        if (m.val[edge[0]] and m.val[edge[1]]) or not other:
            break
        tri = other[0]
    return np.array(P[1:]).reshape(-1, 3), tris


def _section(m, name, phi, T):
    """(delle, knie over the target contour or nan if it starts at the roof) in the section across the rim at phi deg
    around the valve (0 = away from the other valve): the plane through the rim point, normal to the rim, holding the
    valve normal. None if it does not count: the wall does not reach ZONE + 4 mm below the cut, meets it obliquely,
    or is shorter than 2 mm from rim to cut."""
    co, t, K = m.co, m.t, m.valves[name]
    c0, n = K["c0"], K["n"]
    e0 = c0 - m.valves["MV" if name == "AV" else "AV"]["c0"]
    e0 = _unit(e0 - (e0 @ n) * n)
    r = np.cos(np.radians(phi)) * e0 + np.sin(np.radians(phi)) * np.cross(n, e0)
    across = (co - c0) @ np.cross(n, r)
    start = None
    for i, j in K["rim"][(across[K["rim"][:, 0]] > 0) != (across[K["rim"][:, 1]] > 0)]:
        R = co[i] + across[i] / (across[i] - across[j]) * (co[j] - co[i])
        if (R - c0) @ r > 0 and (start is None or (R - c0) @ r > (start[0] - c0) @ r):
            start = (R, (min(i, j), max(i, j)))
    if start is None:
        return None
    R, edge = start
    tau = _unit(co[edge[1]] - co[edge[0]] - ((co[edge[1]] - co[edge[0]]) @ n) * n)
    nu = np.cross(tau, n)
    nu = nu if nu @ (R - c0) > 0 else -nu
    dist = (co - R) @ tau
    dist = np.where(dist == 0, 1e-12, dist)
    tri = [x for x in m.edge_tris[edge] if not m.val[t[x]].all()]
    if not tri or (dist[edge[0]] > 0) == (dist[edge[1]] > 0):
        return None
    P, tris = _trace(m, dist, edge, tri[0])
    P = np.vstack([R, P])
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    ap = np.flatnonzero(m.apical[t[tris]].all(1))
    if not len(ap) or arc[-1] - arc[ap[0]] < ZONE + 4:  # 4 mm more: the arc must get down to T - ZONE
        return None
    iC = int(ap[0])  # P[iC] lies on the cut edge
    keep = int(np.searchsorted(arc, arc[iC] + ZONE + 4)) + 1
    P, tris, arc = P[:keep], tris[:keep - 1], arc[:keep]
    if np.degrees(np.arcsin(min(1.0, abs(m.fn[tris[iC]] @ tau)))) > OBLIQUE:
        return None
    up = _unit(np.array([0, 0, 1.0]) - tau[2] * tau)  # 2D frame in the plane: height and outward
    out = np.cross(up, tau)
    out = out if out @ nu > 0 else -out
    ab = np.stack([(P - c0) @ out, c0[2] + (P - c0) @ up], 1)
    Pr, sr = _resample(P)
    seg = np.clip(np.searchsorted(arc, sr, side="right") - 1, 0, len(tris) - 1)
    roof = (m.fn[np.array(tris)[seg]][:, 2] > 0.5) & (m.hull.find_simplex(Pr[:, :2]) >= 0) & (sr < arc[iC])
    i0 = int(np.flatnonzero(roof)[-1]) + 1 if roof.any() else 0  # the wall starts at the edge of the roof
    i0 = 0 if i0 * H < RIM else i0
    Q, C = _resample(ab)[0][i0:], ab[iC]
    if np.linalg.norm(C - Q[0]) < 2.0:
        return None
    nC = int(np.argmin(np.linalg.norm(Q - C, axis=1))) + 1
    low = np.flatnonzero(Q[nC:, 1] <= T - ZONE)
    end = nC + int(low[0]) + 1 if len(low) else len(Q)
    end = nC + int(np.argmin(Q[nC:end, 1])) + 1  # the ruler ends at the lowest point below the cut
    delle = _bay(Q[:end], Q[0], Q[end - 1])
    if i0 > 0:
        return delle, np.nan  # the round edge of the roof is wanted
    below = lambda a: np.array([np.interp(a, arc - arc[iC], ab[:, k]) for k in (0, 1)])
    Q = Q[:min(len(Q), nC + int(round(KNEE_BELOW / H)))]
    S = _resample(np.vstack([_target(Q[0], C, _unit(below(4.0) - below(1.0)), np.array([-(n @ out), -(n @ up)])), Q[nC:]]))[0]
    knee = lambda X: np.degrees(max(0.0, _curvature2d(X)[np.arange(len(X)) * H >= RIM].max()) * ELL)
    return delle, knee(Q) - knee(S)


def _resample(P):
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    si = np.arange(0, s[-1], H)
    return np.stack([np.interp(si, s, P[:, k]) for k in range(P.shape[1])], 1), si


def _curvature2d(Q):
    """curvature [1/mm] along a contour resampled at H, outward positive when it runs down with the outside on the
    left: parabola in the local frame through the points within RHO of arc, Gauss weight sigma RHO / 2"""
    n, w0 = len(Q), int(round(RHO / H))
    k = np.zeros(n)
    for i in range(n):
        a, b = max(0, i - w0), min(n, i + w0 + 1)
        q = Q[a:b] - Q[i]
        wt = np.exp(-((np.arange(a, b) - i) * H) ** 2 / (4 * (RHO / 2) ** 2))  # square root of the Gauss weight
        d = np.linalg.eigh((q * wt[:, None]).T @ (q * wt[:, None]))[1][:, 1]
        d = d if d @ (Q[b - 1] - Q[a]) >= 0 else -d
        u, v = q @ d, q @ np.array([d[1], -d[0]])
        c = np.linalg.lstsq(np.stack([u * u, u, np.ones_like(u)], 1) * wt[:, None], v * wt, rcond=None)[0]
        k[i] = 2 * c[0] / (1 + c[1] ** 2) ** 1.5
    return k


def _start_angle(K, t90):
    """angle wall/valve plane at the start of contour K, like winkel; t90 = direction of a wall at 90 deg"""
    a = np.linalg.norm(K - K[0], axis=1)
    pick = (a >= 1.0) & (a <= 2.5) & (np.arange(len(K)) * H <= 4.0)
    if not pick.any():
        return np.nan
    w = _unit((K[pick] - K[0]).mean(0))
    th = np.degrees(np.arctan2(w @ t90, -(w @ np.array([-t90[1], t90[0]]))))
    return th + 360 if th <= -90 else th


def _target(R, C, tC, t90):
    """least bent curve from the rim R to the cut C: a cubic over the chord, tangent to the apical wall tC in C, free in
    R unless it would leave the rim at less than 90 deg; then turned out just enough to make 90"""
    L = np.linalg.norm(C - R)
    c = (C - R) / L
    e = np.array([-c[1], c[0]])
    lim = np.tan(np.radians(75))
    q = np.clip((tC @ e) / max(tC @ c, 1e-9), -lim, lim)
    xi = np.linspace(0, 1, max(int(L / H), 2) + 1)
    curve = lambda p: R + np.outer(xi * L, c) + np.outer(L * (p * xi * (1 - xi) ** 2 - q * xi ** 2 * (1 - xi)), e)
    steep = lambda p: _start_angle(_resample(curve(p))[0], t90) < 90
    p = -q / 2
    if steep(p):
        lo, hi = p, lim
        for _ in range(30):
            lo, hi = ((lo + hi) / 2, hi) if steep((lo + hi) / 2) else (lo, (lo + hi) / 2)
        p = hi
    return curve(p)


def _bay(Q, R, C):
    """ruler test: depth [mm] of the deepest bay of contour Q under the upper convex hull over the chord R -> C"""
    c = _unit(C - R)
    e = np.array([-c[1], c[0]])
    x, y = (Q - R) @ c, (Q - R) @ e
    hull = []
    for i in np.argsort(x, kind="stable"):
        while len(hull) >= 2 and ((x[hull[-1]] - x[hull[-2]]) * (y[i] - y[hull[-2]])
                                  - (y[hull[-1]] - y[hull[-2]]) * (x[i] - x[hull[-2]])) >= 0:
            hull.pop()
        hull.append(i)
    return float((np.interp(x, x[hull], y[hull]) - y).max())


# ---------------------------------------------------------------------------- flattern over the cycle
def flattern(post, pre, tris, valves, n_apical, T, ref):
    """the extra in-and-out stroke [mm] the solution adds to that of the raw data (see the module doc)"""
    X, P, t, val = np.asarray(post, float), np.asarray(pre, float), np.asarray(tris, np.int64), np.asarray(valves, bool)
    if X.ndim != 3 or X.shape != P.shape or X.shape[1:] != (len(val), 3) or not 0 <= ref < len(X):
        raise ValueError("flattern: post and pre must be frames x nodes x 3 alike, valves a node mask, ref a frame index")
    _check(X, val, n_apical, T)
    _check(P, val, n_apical, T)
    idx = np.arange(X.shape[1])
    basal = (idx >= n_apical) & ~val & (np.abs(P - P[ref]).max(axis=(0, 2)) == 0)  # the same in all frames before
    near = cKDTree(X[ref][val]).query(X[ref])[0] <= 3.0
    regions = [basal & near, basal & ~near, (idx >= n_apical) & ~basal & ~val, (idx < n_apical) & (P[ref][:, 2] > T - 20.0)]
    measured, raw = np.flatnonzero(np.any(regions, axis=0)), np.flatnonzero(regions[3])
    h_raw = _extra_stroke(_signals(P, t, ref, raw))  # pre of the apical nodes is the raw data
    credit = h_raw[cKDTree(P[ref][raw]).query(X[ref][measured], k=list(range(1, min(8, len(raw)) + 1)))[1]].max(1)
    e, area = np.maximum(0.0, _extra_stroke(_signals(X, t, ref, measured)) - credit), _normals(X[ref], t)[1][measured]
    return float(np.nanmax([_peak(e[g[measured]], area[g[measured]], 10.0) for g in regions]))


def _normals(X, t):
    """outward node normals and node areas"""
    fn = np.cross(X[t[:, 1]] - X[t[:, 0]], X[t[:, 2]] - X[t[:, 0]])
    vn, a = np.zeros_like(X), np.zeros(len(X))
    for k in range(3):
        np.add.at(vn, t[:, k], fn)
        np.add.at(a, t[:, k], np.linalg.norm(fn, axis=1) / 6)
    return _unit(vn if np.einsum("ij,ij->i", X[t[:, 0]], fn).sum() >= 0 else -vn), a


def _signals(Xs, t, ref, nodes):
    """(frames, nodes): distance along the outward reference normal from the reference position of each node to the
    surface of each frame; of several hits the one nearest to the first order estimate. Sliding nodes do not count."""
    o, n = Xs[ref][nodes], _normals(Xs[ref], t)[0][nodes]
    S = np.zeros((len(Xs), len(nodes)))
    for f, X in enumerate(Xs):
        nf = _normals(X, t)[0][nodes]
        est = np.einsum("ij,ij->i", X[nodes] - o, nf) / np.maximum(np.einsum("ij,ij->i", n, nf), 0.3)
        cand = cKDTree(X[t].mean(1)).query(o + est[:, None] * n, k=min(32, len(t)))[1]
        v0, e1, e2 = X[t[cand, 0]], X[t[cand, 1]] - X[t[cand, 0]], X[t[cand, 2]] - X[t[cand, 0]]
        p = np.cross(n[:, None], e2)  # Moeller-Trumbore
        det = np.einsum("ijk,ijk->ij", e1, p)
        det = np.where(np.abs(det) < 1e-12, 1e-12, det)
        tv = o[:, None] - v0
        qv = np.cross(tv, e1)
        u, v, s = (np.einsum("ijk,ijk->ij", tv, p) / det, np.einsum("ijk,ijk->ij", n[:, None], qv) / det,
                   np.einsum("ijk,ijk->ij", e2, qv) / det)
        miss = np.where((u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9), np.abs(s - est[:, None]), np.inf)
        rows, j = np.arange(len(o)), miss.argmin(1)
        S[f] = np.where(np.isfinite(miss[rows, j]), s[rows, j], est)  # no hit: first order
    return S


def _extra_stroke(S):
    """per column of S (closed cycle): the span of the largest rainflow cycle besides the main one, max - min"""
    out = np.zeros(S.shape[1])
    for c in range(S.shape[1]):
        s, k = S[:, c], int(np.argmax(S[:, c]))
        turns = [s[k]]
        for x in np.r_[np.roll(s, -k)[1:], s[k]]:  # reversals, from the maximum round to it again
            if x == turns[-1]:
                continue
            if len(turns) >= 2 and (turns[-1] - turns[-2]) * (x - turns[-1]) > 0:
                turns[-1] = x
            else:
                turns.append(x)
        stack = []
        for x in turns:
            stack.append(x)
            while len(stack) >= 4 and abs(stack[-3] - stack[-2]) <= min(abs(stack[-4] - stack[-3]), abs(stack[-2] - stack[-1])):
                out[c] = max(out[c], abs(stack[-3] - stack[-2]))
                del stack[-3:-1]
    return out


# ---------------------------------------------------------------------------- self-test
def _test_ventricle():
    """closed test mesh, cut T = 44: a flat stadium on top at z = 60 (half circles r 9 mm about x = -8 and 8), MV where
    x <= 1, AV where x >= 5, the roof between; the wall straight down to z = 30, a round cap below; apical nodes
    (z < 44) first. The roof meets the wall only between the valves, so no section crosses the edge of the roof."""
    a, x = np.linspace(-np.pi / 2, np.pi / 2, 28, endpoint=False), np.arange(-8.0, 8.0)
    ring = np.vstack([np.c_[x, np.full(16, -9.0)], np.c_[8 + 9 * np.cos(a), 9 * np.sin(a)],
                      np.c_[-x, np.full(16, 9.0)], np.c_[-8 - 9 * np.cos(a), -9 * np.sin(a)]])  # counterclockwise
    g = np.mgrid[-17:18, -9:10].reshape(2, -1).T.astype(float)
    lid = np.vstack([ring, g[np.hypot(np.maximum(np.abs(g[:, 0]) - 8, 0), g[:, 1]) < 8.3]])  # grid 0.7 mm inside
    lt = Delaunay(lid).simplices
    u, v = lid[lt[:, 1]] - lid[lt[:, 0]], lid[lt[:, 2]] - lid[lt[:, 0]]
    lt = np.where((u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0] > 0)[:, None], lt, lt[:, ::-1])  # facing up
    k, c = len(ring), lid.mean(0)
    shrink = np.cos(np.linspace(0, np.pi / 2, 9)[1:-1])
    co = np.vstack([np.c_[lid, np.full(len(lid), 60.0)]] + [np.c_[ring, np.full(k, z)] for z in np.arange(59.0, 29.5, -1.0)]
                   + [np.c_[c + (ring - c) * f, np.full(k, 30 - 12 * np.sqrt(1 - f * f))] for f in shrink] + [[[*c, 18.0]]])
    rows = [np.arange(k)] + [len(lid) + np.arange(i, i + k) for i in range(0, len(co) - len(lid) - 1, k)]
    t = np.vstack([lt] + [np.r_[np.c_[a, b, np.roll(b, -1)], np.c_[a, np.roll(b, -1), np.roll(a, -1)]]
                          for a, b in zip(rows[:-1], rows[1:])] + [np.c_[rows[-1], np.full(k, len(co) - 1), np.roll(rows[-1], -1)]])
    mv, av = (np.r_[side, np.zeros(len(co) - len(lid), bool)] for side in (lid[:, 0] <= 1, lid[:, 0] >= 5))
    order = np.argsort(co[:, 2] >= 44, kind="stable")
    return co[order], np.argsort(order)[t], av[order], mv[order], int((co[:, 2] < 44).sum())


def self_test():
    """AssertionError unless the measure finds on the test mesh what it should"""
    co, t, av, mv, na = _test_ventricle()
    faults = co.copy()
    for x0, z in ((17.0, 52.0), (-17.0, 40.0)):  # 2 mm deep round dents: under the AV, and under the MV below the cut
        hit = 2 * np.exp(-np.sum((co - [x0, 0, z]) ** 2, 1) / (2 * 2.5 ** 2)) * (co[:, 2] < 59.5)
        faults[:, :2] -= hit[:, None] * _unit(co[:, :2] - [np.sign(x0) * 8, 0])
    faults[mv, 2] += np.tan(np.radians(10)) * (co[mv, 0].mean() - co[mv, 0])  # MV tilted, outer rim 10 deg higher
    pin = lambda *per_valve: {(k, c): v for k, vs in zip(("AV", "MV"), per_valve)
                              for c, v in zip(("winkel", "delle", "knick", "knie"), vs)}
    for name, x, expect, pins in (  # pins: the values of this version, so any change of the measure shows
            ("smooth", co, [], pin((90, 0, 2.94, 0), (90, 0, 2.97, 0))),
            ("dents and a tilted MV", faults, ["AV delle", "AV knick", "MV winkel", "MV delle", "MV knick"],
             pin((87.10, 1.98, 31.02, 16.95), (80.14, 1.87, 31.02, 3.94)))):
        w = measure_frame(x, t, av, mv, na, 44.0)
        print(f"{name}: " + "; ".join(f"{k} " + ", ".join(f"{c} {v:.2f}" for c, v in w[k].items()) for k in w))
        assert violations(w) == expect, (name, violations(w))
        assert all(abs(w[k][c] - v) < (0.05 if c == "delle" else 0.5) for (k, c), v in pins.items()), (name, w)
    assert violations({k: dict(winkel=90.0, delle=np.nan, knick=0.0, knie=0.0) for k in ("AV", "MV")}) == [
        "AV delle not measurable", "MV delle not measurable"]
    for bad in ((co / 1000, t, av, mv, na, 0.044), (co, t, av, av, na, 44.0), (co, t, av, mv, na, 100.0)):
        try:
            measure_frame(*bad)
        except ValueError:
            continue
        raise AssertionError("measure_frame took a wrong input")
    # a calm cycle (apical part breathing, basal region fixed before smoothing), then 2 mm bumps in frame 5: in the
    # raw data (credited) and in the basal region (flattern)
    c = co[:, :2].mean(0)
    pre, post = (np.stack([np.c_[c + (co[:, :2] - c) * (1 + 0.06 * np.cos(2 * np.pi * f / 12) * moving[:, None]), co[:, 2]]
                           for f in range(12)]) for moving in (np.arange(len(co)) < na, ~(av | mv)))
    bump = lambda z, where: (2 * np.exp(-np.sum((co - [-4.0, -9, z]) ** 2, 1) / (2 * 2.5 ** 2)) * where)[:, None] \
        * _unit(co[:, :2] - c)
    calm = flattern(post, pre, t, av | mv, na, 44.0, 0)
    raw = [x.copy() for x in (post, pre)]
    for x in raw:
        x[5, :, :2] += bump(40, np.arange(len(co)) < na)
    raw = flattern(*raw, t, av | mv, na, 44.0, 0)
    post[5, :, :2] += bump(52, ~(av | mv))
    bumped = flattern(post, pre, t, av | mv, na, 44.0, 0)
    print(f"flattern: calm {calm:.2f} mm, bump in the raw data {raw:.2f} mm, bump in the basal region {bumped:.2f} mm")
    assert max(calm, raw) <= LIMITS["flattern"] < bumped, (calm, raw, bumped)
    print("self-test ok")


if __name__ == "__main__":
    if sys.argv[1:] != ["--self-test"]:
        sys.exit(__doc__)
    self_test()
