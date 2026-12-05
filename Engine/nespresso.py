"""nespresso — 2-D acoustic scattering toolkit for ACS shape optimization.

One module for everything the project scripts need, so new scripts import
it instead of copying kernels:

    geometry    Panels, shape generators, spline/polygon resampling,
                convexity / simplicity / containment checks
    solvers     Physical Optics (PO) and Method of Moments (MoM),
                sound-hard ('hard', Neumann) and sound-soft ('soft', Dirichlet),
                optional CHIEF points against interior resonances
    outputs     far-field amplitude F, ACS (2-D scattering width), near field
    reference   exact eigenfunction series for a circular cylinder
    gradients   analytic PO shape gradient of a weighted ACS objective,
                finite-difference checks, backtracking step, Sobolev smoothing
    legacy      compute_shape_rcs_fields(...) with the call signature and
                return tuple used by main.py

Conventions (identical to the kernels in main.py)
-------------------------------------------------
* Time dependence exp(+i w t); outgoing waves use H^(2).
  Green's function  Phi(x, y) = (-i/4) H0^(2)(k|x - y|),
  (Laplace + k^2) Phi = -delta.
* An incident plane wave propagating along unit vector p is
  u_inc(r) = exp(-i k p.r).  Every *incidence angle* in this module is a
  PROPAGATION angle.  A source "looking" from angle a propagates at a + 180.
* Observation direction s = (cos t, sin t).  Monostatic: p = -s.
* Boundary: closed polygon, counter-clockwise, no repeated closing vertex.
  Panel j runs from vertex j to vertex j+1; its normal n_j is OUTWARD.
* Far field: u_s(r) ~ C(r) F(s),  C(r) = (-i/4) sqrt(2/(pi k r)) exp(-i(k r - pi/4)).
      hard:  F(s) =  sum_j u_j   int_j (i k s.n_j) exp(i k s.y) dy
      soft:  F(s) = -sum_j dudn_j int_j            exp(i k s.y) dy
* ACS (2-D scattering width) = lim 2 pi r |u_s|^2 / |u_inc|^2 = |F|^2 / (4 k).
* "density" means the unknown boundary quantity:
      hard -> total pressure u on the boundary,
      soft -> normal derivative du/dn of the total field.

With quad_order=1 (the default) every quantity is exactly the midpoint-rule
discretization used in main.py, so results and analytic gradients agree with it.

Run `python nespresso.py` for a self-test against the exact circle solution.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from matplotlib.path import Path as _MplPath
from scipy.interpolate import CubicSpline
from scipy.linalg import lu_factor, lu_solve
from scipy.special import h2vp, hankel2, itj0y0, jv, jvp

__version__ = "1.0.0"

BOUNDARY_CONDITIONS = ("hard", "soft")
METHODS = ("po", "mom")

# J d = (d_y, -d_x) = (panel length) * (outward normal) for a CCW boundary.
# J rotates a vector clockwise by 90 degrees.
JROT = np.array([[0.0, 1.0], [-1.0, 0.0]])


# =============================================================================
# Angles and directions
# =============================================================================
def unit_vectors(theta_deg):
    """Unit vectors (M, 2) for angles in degrees."""
    th = np.deg2rad(np.atleast_1d(np.asarray(theta_deg, dtype=float)))
    return np.column_stack((np.cos(th), np.sin(th)))


def look_to_propagation(look_deg):
    """Angle the source sits at (look angle) -> propagation angle of its wave."""
    return (np.asarray(look_deg, dtype=float) + 180.0) % 360.0


def directions(obs_deg, inc_deg=None):
    """Paired observation / propagation unit vectors, both (M, 2).

    inc_deg=None   -> monostatic sweep, p = -s for every observation angle.
    scalar inc_deg -> fixed incidence (bistatic sweep), p repeated.
    array inc_deg  -> one propagation angle per observation angle.
    """
    s = unit_vectors(obs_deg)
    if inc_deg is None:
        return s, -s
    inc = np.atleast_1d(np.asarray(inc_deg, dtype=float))
    if inc.size == 1:
        return s, np.repeat(unit_vectors(inc), len(s), axis=0)
    if inc.size == len(s):
        return s, unit_vectors(inc)
    raise ValueError("inc_deg must be None, a scalar, or match obs_deg in length")


# =============================================================================
# Geometry
# =============================================================================
def _as_vertices(vertices):
    v = np.asarray(vertices, dtype=float)
    if v.ndim != 2 or v.shape[1] != 2 or len(v) < 3:
        raise ValueError("vertices must have shape (N, 2), N >= 3")
    if not np.all(np.isfinite(v)):
        raise ValueError("Non-finite vertices")
    return v


def signed_area(vertices):
    """Shoelace area; positive for counter-clockwise polygons."""
    v = _as_vertices(vertices)
    nxt = np.roll(v, -1, axis=0)
    return 0.5 * float(np.sum(v[:, 0] * nxt[:, 1] - v[:, 1] * nxt[:, 0]))


def ensure_ccw(vertices):
    """Return the polygon in counter-clockwise order (first vertex kept)."""
    v = _as_vertices(vertices)
    if signed_area(v) < 0:
        v = np.vstack((v[:1], v[:0:-1]))
    return v


def drop_closing_vertex(vertices, tol=1e-12):
    """Remove a repeated closing vertex if present."""
    v = _as_vertices(vertices)
    if np.linalg.norm(v[0] - v[-1]) <= tol:
        v = v[:-1]
    return v


def rotate(vertices, angle_deg, center=(0.0, 0.0)):
    """Rotate points counter-clockwise by angle_deg about center."""
    a = np.deg2rad(angle_deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    c = np.asarray(center, dtype=float)
    return (np.asarray(vertices, dtype=float) - c) @ R.T + c


def closed(vertices):
    """Vertices with the first point appended (for plotting)."""
    v = np.asarray(vertices)
    return np.vstack((v, v[:1]))


@dataclass(frozen=True, eq=False)
class Panels:
    """Straight-panel discretization of a closed CCW boundary.

    vertices (N,2); m midpoints (N,2); d edge vectors (N,2);
    dl lengths (N,); n outward unit normals (N,).  Row j = panel j.
    """
    vertices: np.ndarray
    m: np.ndarray
    d: np.ndarray
    dl: np.ndarray
    n: np.ndarray

    @classmethod
    def from_vertices(cls, vertices):
        v = _as_vertices(vertices)
        nxt = np.roll(v, -1, axis=0)
        d = nxt - v
        dl = np.linalg.norm(d, axis=1)
        if np.any(dl <= 0):
            raise ValueError("Zero-length panel; do not repeat the closing vertex")
        if signed_area(v) <= 0:
            raise ValueError("Boundary must be counterclockwise (use ensure_ccw)")
        m = 0.5 * (v + nxt)
        n = (d @ JROT.T) / dl[:, None]
        return cls(v, m, d, dl, n)

    @property
    def N(self):
        return len(self.vertices)

    @property
    def perimeter(self):
        return float(self.dl.sum())

    @property
    def area(self):
        return signed_area(self.vertices)

    @property
    def centroid(self):
        v, nxt = self.vertices, np.roll(self.vertices, -1, axis=0)
        cr = v[:, 0] * nxt[:, 1] - v[:, 1] * nxt[:, 0]
        return np.array([np.sum((v[:, 0] + nxt[:, 0]) * cr),
                         np.sum((v[:, 1] + nxt[:, 1]) * cr)]) / (6.0 * self.area)

    def nodes(self, order=1):
        """Gauss-Legendre nodes (N,Q,2) and weights (N,Q) on every panel.
        order=1 is the midpoint rule (node = m_j, weight = dl_j)."""
        t, w = np.polynomial.legendre.leggauss(int(order))
        pts = self.m[:, None, :] + 0.5 * t[None, :, None] * self.d[:, None, :]
        wts = 0.5 * self.dl[:, None] * w[None, :]
        return pts, wts


def as_panels(geometry):
    """Accept Panels or an (N,2) vertex array."""
    return geometry if isinstance(geometry, Panels) else Panels.from_vertices(geometry)


def panel_geometry(vertices):
    """main.py-compatible: return (m, d, dl, n)."""
    p = Panels.from_vertices(vertices)
    return p.m, p.d, p.dl, p.n


def is_convex(vertices, tol=1e-13):
    """For a simple CCW polygon: all turns non-negative <=> convex."""
    v = _as_vertices(vertices)
    d = np.roll(v, -1, axis=0) - v
    e = np.roll(d, -1, axis=0)
    return bool(np.all(d[:, 0] * e[:, 1] - d[:, 1] * e[:, 0] >= -tol))


def _orient(a, b, c):
    return ((b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1])
            - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0]))


def _segments_cross(P0, P1, Q0, Q1):
    """Matrix (len P, len Q) of proper crossings between segment sets."""
    P0, P1 = P0[:, None, :], P1[:, None, :]
    Q0, Q1 = Q0[None, :, :], Q1[None, :, :]
    o1, o2 = _orient(P0, P1, Q0), _orient(P0, P1, Q1)
    o3, o4 = _orient(Q0, Q1, P0), _orient(Q0, Q1, P1)
    return (o1 * o2 < 0) & (o3 * o4 < 0)


def is_simple(vertices):
    """True if no two non-adjacent edges properly cross.
    (Touching / collinear overlaps are not detected.)"""
    v = _as_vertices(vertices)
    nxt = np.roll(v, -1, axis=0)
    X = _segments_cross(v, nxt, v, nxt)
    N = len(v)
    i, j = np.indices((N, N))
    adjacent = (np.abs(i - j) <= 1) | (np.abs(i - j) == N - 1)
    return not bool(np.any(X & ~adjacent))


def contains(vertices, points):
    """Boolean mask: points strictly inside the polygon."""
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    return _MplPath(_as_vertices(vertices)).contains_points(pts)


def distance_to_boundary(vertices, points, chunk=4096):
    """Unsigned distance from points (P,2) to the polygon boundary."""
    v = _as_vertices(vertices)
    a, b = v, np.roll(v, -1, axis=0)
    ab = b - a
    ab2 = np.sum(ab ** 2, axis=1)
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    out = np.empty(len(pts))
    for i0 in range(0, len(pts), chunk):
        p = pts[i0:i0 + chunk, None, :]
        t = np.clip(np.sum((p - a) * ab, axis=2) / ab2, 0.0, 1.0)
        out[i0:i0 + chunk] = np.min(np.linalg.norm(p - a - t[..., None] * ab, axis=2), axis=1)
    return out


def signed_distance(vertices, points):
    """Signed distance to the boundary: negative inside, positive outside."""
    dist = distance_to_boundary(vertices, points)
    return np.where(contains(vertices, points), -dist, dist)


def contains_polygon(outer, inner, margin=0.0):
    """True if polygon `inner` lies inside `outer` with clearance >= margin.
    Useful for the 'given shape must stay inscribed' constraint."""
    outer, inner = _as_vertices(outer), _as_vertices(inner)
    if np.any(signed_distance(outer, inner) > -margin):
        return False
    X = _segments_cross(outer, np.roll(outer, -1, 0), inner, np.roll(inner, -1, 0))
    return not bool(np.any(X))


# -----------------------------------------------------------------------------
# Shapes (all return CCW (N,2) arrays without a closing vertex)
# -----------------------------------------------------------------------------
def _resample_by_arclength(dense, n):
    """Resample a dense closed polyline at n points uniform in arc length."""
    c = closed(dense)
    seg = np.linalg.norm(np.diff(c, axis=0), axis=1)
    s = np.concatenate(([0.0], np.cumsum(seg)))
    target = np.linspace(0.0, s[-1], n, endpoint=False)
    return np.column_stack((np.interp(target, s, c[:, 0]), np.interp(target, s, c[:, 1])))


def circle(n, radius=1.0, center=(0.0, 0.0), phase_deg=0.0):
    t = np.deg2rad(phase_deg) + np.linspace(0.0, 2 * np.pi, n, endpoint=False)
    return np.asarray(center, float) + radius * np.column_stack((np.cos(t), np.sin(t)))


def ellipse(n, a=1.0, b=0.5, center=(0.0, 0.0), angle_deg=0.0, uniform_arclength=True):
    if uniform_arclength:
        t = np.linspace(0.0, 2 * np.pi, 64 * n, endpoint=False)
        v = _resample_by_arclength(np.column_stack((a * np.cos(t), b * np.sin(t))), n)
    else:
        t = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
        v = np.column_stack((a * np.cos(t), b * np.sin(t)))
    return rotate(v, angle_deg) + np.asarray(center, float)


def superellipse(n, a=1.0, b=1.0, power=4.0, center=(0.0, 0.0), angle_deg=0.0):
    """|x/a|^power + |y/b|^power = 1 (power=2: ellipse; large: rectangle)."""
    t = np.linspace(0.0, 2 * np.pi, 64 * n, endpoint=False)
    c, s = np.cos(t), np.sin(t)
    dense = np.column_stack((a * np.sign(c) * np.abs(c) ** (2 / power),
                             b * np.sign(s) * np.abs(s) ** (2 / power)))
    return rotate(_resample_by_arclength(dense, n), angle_deg) + np.asarray(center, float)


def fourier_shape(n, r0=1.0, cos_coeffs=(), sin_coeffs=(), center=(0.0, 0.0)):
    """Star-shaped curve r(t) = r0 + sum_j a_j cos(j t) + b_j sin(j t), j = 1, 2, ..."""
    t = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
    r = np.full_like(t, r0)
    for j, a in enumerate(cos_coeffs, start=1):
        r += a * np.cos(j * t)
    for j, b in enumerate(sin_coeffs, start=1):
        r += b * np.sin(j * t)
    if np.any(r <= 0):
        raise ValueError("Fourier shape has r <= 0")
    return np.asarray(center, float) + r[:, None] * np.column_stack((np.cos(t), np.sin(t)))


def resample_polygon(corners, n):
    """Points along a polygon's edges, every corner kept as a vertex, the
    remaining points distributed in proportion to edge length."""
    c = ensure_ccw(drop_closing_vertex(corners))
    seg = np.roll(c, -1, axis=0) - c
    L = np.linalg.norm(seg, axis=1)
    if n < len(c):
        raise ValueError("n must be >= number of corners")
    counts = np.maximum(1, np.floor(n * L / L.sum()).astype(int))
    while counts.sum() < n:                      # largest remaining spacing first
        counts[np.argmax(L / counts)] += 1
    while counts.sum() > n:
        counts[np.argmin(np.where(counts > 1, L / counts, np.inf))] -= 1
    pts = [c[i] + np.outer(np.arange(k) / k, seg[i]) for i, k in enumerate(counts)]
    return np.vstack(pts)


def rectangle(n, width=2.0, height=1.0, center=(0.0, 0.0), angle_deg=0.0, corner_radius=0.0):
    """Rectangle with exact corners, or rounded corners if corner_radius > 0."""
    w, h = 0.5 * width, 0.5 * height
    if corner_radius <= 0:
        v = resample_polygon([[-w, -h], [w, -h], [w, h], [-w, h]], n)
    else:
        r = min(corner_radius, w, h)
        arcs = []
        for (cx, cy), a0 in [((w - r, -h + r), -90), ((w - r, h - r), 0),
                             ((-w + r, h - r), 90), ((-w + r, -h + r), 180)]:
            t = np.deg2rad(np.linspace(a0, a0 + 90, 64))
            arcs.append(np.column_stack((cx + r * np.cos(t), cy + r * np.sin(t))))
        v = _resample_by_arclength(np.vstack(arcs), n)
    return rotate(v, angle_deg) + np.asarray(center, float)


def spline_resample(points, n, uniform_arclength=True):
    """Periodic cubic spline through closed-curve points, resampled to n points."""
    p = ensure_ccw(drop_closing_vertex(points))
    c = closed(p)
    u = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))))
    spl = CubicSpline(u, c, bc_type="periodic", axis=0)
    if not uniform_arclength:
        return spl(np.linspace(0.0, u[-1], n, endpoint=False))
    dense = spl(np.linspace(0.0, u[-1], max(64 * n, 4096), endpoint=False))
    return _resample_by_arclength(dense, n)


def remesh(vertices, n=None, kind="linear"):
    """Redistribute vertices uniformly in arc length (keeps N by default).
    kind='linear' stays on the current polygon; 'spline' smooths it."""
    v = _as_vertices(vertices)
    n = len(v) if n is None else int(n)
    if kind == "spline":
        return spline_resample(v, n)
    return _resample_by_arclength(v, n)


SHAPES: dict[str, Callable] = {
    "circle": circle,
    "ellipse": ellipse,
    "rectangle": rectangle,
    "superellipse": superellipse,
    "fourier": fourier_shape,
}


def make_shape(name, n, **kwargs):
    """Build a named shape: circle, ellipse, rectangle, superellipse, fourier,
    polygon (corners=...), spline (points=...)."""
    if name == "polygon":
        return resample_polygon(kwargs["corners"], n)
    if name == "spline":
        return spline_resample(kwargs["points"], n)
    if name not in SHAPES:
        raise ValueError(f"Unknown shape {name!r}; options: {sorted(SHAPES) + ['polygon', 'spline']}")
    return ensure_ccw(SHAPES[name](n, **kwargs))


# =============================================================================
# Kernels
# =============================================================================
def _check_bc(bc):
    if bc not in BOUNDARY_CONDITIONS:
        raise ValueError(f"bc must be one of {BOUNDARY_CONDITIONS}")


def _operator_rows(panels, k, targets, bc, quad_order):
    """A[i, j] = int_panel_j K(x_i, y) dy, with
         hard: K = -dPhi/dn_y = (i k/4) H1^(2)(kR) (x - y).n_j / R
         soft: K =  Phi       = (-i/4) H0^(2)(kR)
    Self/singular entries are NOT treated here."""
    y, w = panels.nodes(quad_order)                           # (N,Q,2), (N,Q)
    diff = targets[:, None, None, :] - y[None, :, :, :]       # (P,N,Q,2)
    R = np.linalg.norm(diff, axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        if bc == "hard":
            ndot = np.einsum("pnqc,nc->pnq", diff, panels.n)
            K = (0.25j * k) * hankel2(1, k * R) * ndot / R
        else:
            K = -0.25j * hankel2(0, k * R)
    return np.sum(K * w[None], axis=-1)


def _soft_self_term(k, dl):
    """int over a flat panel of Phi(m, y) dy, exact: (-i/4)(2/k) int_0^{k dl/2} H0^(2)."""
    IJ, IY = itj0y0(0.5 * k * dl)
    return -0.25j * (2.0 / k) * (IJ - 1j * IY)


def mom_matrix(geometry, k, bc="hard", quad_order=1):
    """Collocation matrix Z at panel midpoints.
    hard:  (1/2) u_i + sum_j Z_ij u_j      = u_inc(m_i)   (double layer, Z_ii = 1/2)
    soft:            sum_j Z_ij dudn_j     = u_inc(m_i)   (single layer, exact flat self term)
    quad_order=1, bc='hard' reproduces main.py's mom_boundary_field exactly."""
    _check_bc(bc)
    pan = as_panels(geometry)
    Z = _operator_rows(pan, k, pan.m, bc, quad_order)
    idx = np.arange(pan.N)
    Z[idx, idx] = 0.5 if bc == "hard" else _soft_self_term(k, pan.dl)
    return Z


def chief_points(geometry, count, seed=0, min_clearance=None):
    """Random interior points for CHIEF, kept away from the boundary."""
    pan = as_panels(geometry)
    v = pan.vertices
    rng = np.random.default_rng(seed)
    lo, hi = v.min(axis=0), v.max(axis=0)
    if min_clearance is None:
        min_clearance = 0.1 * np.sqrt(abs(pan.area))
    out = np.empty((0, 2))
    for _ in range(200):
        cand = rng.uniform(lo, hi, size=(8 * count, 2))
        cand = cand[contains(v, cand)]
        cand = cand[distance_to_boundary(v, cand) >= min_clearance]
        out = np.vstack((out, cand))
        if len(out) >= count:
            return out[:count]
    raise RuntimeError("Could not place CHIEF points; lower min_clearance")


# =============================================================================
# Boundary densities
# =============================================================================
def incident_field(points, k, p):
    """exp(-i k p.r) for propagation directions p (M,2) at points (...,2) -> (M,...)."""
    p = np.atleast_2d(p)
    pts = np.asarray(points, dtype=float)
    return np.exp(-1j * k * np.tensordot(p, pts, axes=([1], [-1])))


def po_density(geometry, k, p, bc="hard", lit=None):
    """PO density (M,N) and lit mask (M,N).  Lit: p.n < 0.
    hard: u = 2 u_inc on lit panels;  soft: du/dn = 2 du_inc/dn on lit panels.
    `lit` overrides the mask (freeze illumination for gradient tests)."""
    _check_bc(bc)
    pan = as_panels(geometry)
    p = np.atleast_2d(p)
    pn = p @ pan.n.T
    is_lit = pn < 0 if lit is None else np.broadcast_to(np.asarray(lit, bool), pn.shape)
    u_inc = np.exp(-1j * k * (p @ pan.m.T))
    val = 2 * u_inc if bc == "hard" else 2 * (-1j * k * pn) * u_inc
    return np.where(is_lit, val, 0j), is_lit


def mom_density(geometry, k, p, bc="hard", quad_order=1, chief=0, seed=0, Z=None):
    """MoM density (M,N) for propagation directions p (M,2).
    Repeated directions are solved once.  chief>0 adds that many interior
    CHIEF rows and solves in least squares (suppresses fictitious interior
    resonances of the single-formulation BIE)."""
    _check_bc(bc)
    pan = as_panels(geometry)
    p = np.atleast_2d(p)
    pu, inv = np.unique(p, axis=0, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    Z = mom_matrix(pan, k, bc, quad_order) if Z is None else Z
    rhs = np.exp(-1j * k * (pan.m @ pu.T))                    # (N, U)
    if chief:
        xc = chief_points(pan, int(chief), seed=seed)
        A = np.vstack((Z, _operator_rows(pan, k, xc, bc, quad_order)))
        b = np.vstack((rhs, np.exp(-1j * k * (xc @ pu.T))))
        sol = np.linalg.lstsq(A, b, rcond=None)[0]
    else:
        sol = lu_solve(lu_factor(Z), rhs)
    return sol.T[inv]


def solve_density(geometry, k, p, method="po", bc="hard", lit=None, quad_order=1, chief=0):
    """Dispatch to po_density / mom_density.  Returns (density, lit_or_None)."""
    if method == "po":
        return po_density(geometry, k, p, bc, lit)
    if method == "mom":
        if lit is not None:
            raise ValueError("MoM does not use the PO lit mask")
        return mom_density(geometry, k, p, bc, quad_order, chief), None
    raise ValueError(f"method must be one of {METHODS}")


# =============================================================================
# Far field, ACS
# =============================================================================
def far_field_panels(geometry, k, s, density, bc="hard", quad_order=1):
    """Per-panel far-field contributions f (M,N); F = f.sum(axis=1).
    density is (M,N) or broadcastable (1,N)."""
    _check_bc(bc)
    pan = as_panels(geometry)
    s = np.atleast_2d(s)
    y, w = pan.nodes(quad_order)
    G = np.sum(np.exp(1j * k * np.einsum("mc,nqc->mnq", s, y)) * w[None], axis=-1)
    if bc == "hard":
        return density * G * (1j * k * (s @ pan.n.T))
    return -density * G


def acs_from_far_field(F, k):
    """2-D acoustic cross-section (scattering width) |F|^2/(4k), units of length."""
    return np.abs(F) ** 2 / (4.0 * k)


def to_db(x, ref=1.0):
    return 10.0 * np.log10(np.maximum(np.asarray(x, float), 1e-300) / ref)


@dataclass
class ScatterResult:
    obs_deg: np.ndarray
    s: np.ndarray
    p: np.ndarray
    acs: np.ndarray        # (M,)
    F: np.ndarray          # (M,) complex far-field amplitude
    f: np.ndarray          # (M,N) per-panel contributions
    density: np.ndarray    # (M,N)
    lit: Optional[np.ndarray]
    method: str
    bc: str
    k: float


def scatter(geometry, k, obs_deg, inc_deg=None, method="po", bc="hard",
            lit=None, quad_order=1, chief=0):
    """Raw far-field ACS for a sweep of observation angles.

    inc_deg=None: monostatic (p = -s).  Scalar: fixed propagation angle.
    No rotation, resampling or smoothing is applied to anything.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    pan = as_panels(geometry)
    s, p = directions(obs_deg, inc_deg)
    dens, mask = solve_density(pan, k, p, method, bc, lit, quad_order, chief)
    f = far_field_panels(pan, k, s, dens, bc, quad_order)
    F = f.sum(axis=1)
    return ScatterResult(np.atleast_1d(np.asarray(obs_deg, float)), s, p,
                         acs_from_far_field(F, k), F, f, dens, mask, method, bc, k)


def scattering_raw(vertices, k, theta_deg, method="po", lit=None, inc_deg=None, bc="hard"):
    """main.py-compatible tuple (acs, F, f, mask)."""
    r = scatter(vertices, k, theta_deg, inc_deg, method, bc, lit)
    return r.acs, r.F, r.f, r.lit


def acs_objective(geometry, k, obs_deg, inc_deg=None, method="po", bc="hard",
                  weights=None, lit=None, quad_order=1, chief=0):
    """Psi = sum_m w_m ACS(theta_m)  (w = 1 by default)."""
    r = scatter(geometry, k, obs_deg, inc_deg, method, bc, lit, quad_order, chief)
    w = 1.0 if weights is None else np.asarray(weights, float)
    return float(np.sum(w * r.acs))


def smooth_circular(values, angles_deg, sigma_deg):
    """Gaussian smoothing on a uniform 360-degree angle grid (FFT, periodic)."""
    if sigma_deg <= 0:
        return np.asarray(values)
    M = len(values)
    step = 360.0 / M
    freq = np.fft.fftfreq(M, d=step)                       # cycles per degree
    kernel = np.exp(-2 * (np.pi * freq * sigma_deg) ** 2)
    return np.real(np.fft.ifft(np.fft.fft(values) * kernel))


# =============================================================================
# Near field
# =============================================================================
def scattered_field(geometry, k, density, points, bc="hard", quad_order=3, chunk=2048):
    """Scattered field u_s at points (P,2) from piecewise-constant densities.
    density (N,) -> (P,);  density (M,N) -> (M,P).
    hard: u_s = int u dPhi/dn_y;   soft: u_s = -int Phi du/dn.
    Accuracy degrades within ~one panel length of the boundary."""
    _check_bc(bc)
    pan = as_panels(geometry)
    dens = np.atleast_2d(density)
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    out = np.empty((dens.shape[0], len(pts)), dtype=complex)
    for i0 in range(0, len(pts), chunk):
        A = _operator_rows(pan, k, pts[i0:i0 + chunk], bc, quad_order)   # (P,N)
        out[:, i0:i0 + chunk] = -(A @ dens.T).T
    return out[0] if np.ndim(density) == 1 else out


def field_map(geometry, k, inc_deg, methods=("po", "mom"), bc="hard", extent=4.0,
              n_grid=201, quad_order=1, near_quad=3, chief=0, mask_inside=True):
    """Complex incident / scattered / total fields on a square grid for one
    fixed propagation angle.  Points inside the body are NaN."""
    pan = as_panels(geometry)
    x = np.linspace(-extent, extent, n_grid)
    X, Y = np.meshgrid(x, x)
    pts = np.column_stack((X.ravel(), Y.ravel()))
    p = unit_vectors(inc_deg)
    dens = np.vstack([solve_density(pan, k, p, mth, bc, None, quad_order, chief)[0]
                      for mth in methods])
    us = scattered_field(pan, k, dens, pts, bc, near_quad)
    uinc = incident_field(pts, k, p)[0]
    inside = contains(pan.vertices, pts) if mask_inside else np.zeros(len(pts), bool)
    out = {"X": X, "Y": Y, "incident": uinc.reshape(X.shape),
           "inside": inside.reshape(X.shape), "scattered": {}, "total": {}}
    for mth, u in zip(methods, us):
        u = np.where(inside, np.nan, u)
        out["scattered"][mth] = u.reshape(X.shape)
        out["total"][mth] = (u + np.where(inside, np.nan, uinc)).reshape(X.shape)
    return out


# =============================================================================
# Exact reference: circular cylinder (eigenfunction series)
# =============================================================================
def _series_coeffs(k, radius, bc, n_max):
    _check_bc(bc)
    n = np.arange(-n_max, n_max + 1)
    ka = k * radius
    if bc == "hard":
        c = -jvp(n, ka) / h2vp(n, ka)
    else:
        c = -jv(n, ka) / hankel2(n, ka)
    return n, c


def _default_nmax(k, radius):
    ka = k * radius
    return int(np.ceil(ka + 4.0 * ka ** (1 / 3) + 10))


def circle_far_field(k, radius, obs_deg, inc_deg=None, bc="hard", center=(0.0, 0.0), n_max=None):
    """Exact far-field amplitude F (same normalization as scatter()) for a
    circular cylinder.  ACS = acs_from_far_field(F, k)."""
    n_max = _default_nmax(k, radius) if n_max is None else n_max
    s, p = directions(obs_deg, inc_deg)
    psi = np.arctan2(s[:, 1], s[:, 0]) - np.arctan2(p[:, 1], p[:, 0])
    n, c = _series_coeffs(k, radius, bc, n_max)
    F = 4j * (np.exp(1j * np.outer(psi, n)) @ c)
    c0 = np.asarray(center, float)
    return F * np.exp(1j * k * ((s - p) @ c0))


def circle_scattered_field(k, radius, points, inc_deg, bc="hard", center=(0.0, 0.0), n_max=None):
    """Exact scattered field at points outside a circular cylinder (single incidence)."""
    n_max = _default_nmax(k, radius) if n_max is None else n_max
    c0 = np.asarray(center, float)
    pts = np.asarray(points, float).reshape(-1, 2) - c0
    r = np.hypot(pts[:, 0], pts[:, 1])
    phi = np.arctan2(pts[:, 1], pts[:, 0])
    alpha = np.deg2rad(float(inc_deg))
    n, c = _series_coeffs(k, radius, bc, n_max)
    terms = ((-1j) ** n * c)[None, :] * hankel2(n[None, :], k * r[:, None]) \
        * np.exp(1j * np.outer(phi - alpha, n))
    shift = np.exp(-1j * k * (unit_vectors(inc_deg)[0] @ c0))
    return shift * terms.sum(axis=1)


# =============================================================================
# Gradients
# =============================================================================
@dataclass
class GradientResult:
    value: float           # Psi = sum w_m ACS_m
    grad: np.ndarray       # (N,2) dPsi/d(vertex)
    dF: np.ndarray         # (M,N,2) complex dF_m/d(vertex)
    acs: np.ndarray
    F: np.ndarray
    lit: np.ndarray


def po_shape_gradient(vertices, k, obs_deg, inc_deg=None, bc="hard", weights=None):
    """Analytic gradient of Psi = sum_m w_m ACS_m for PO (midpoint rule).

    Per panel i (from vertex r_i to r_{i+1}), with q = s - p:
        f_i = 2 i k (a . J d_i) exp(i k q.m_i) lit_i,   a = s (hard) or p (soft)
        df_i/dr_i     = 2ik E [ i k b_i q/2 - J^T a ]
        df_i/dr_{i+1} = 2ik E [ i k b_i q/2 + J^T a ],     b_i = a . J d_i
    Vertex j collects the start term of panel j and the end term of panel j-1.
    The lit mask is held fixed (its derivative is zero almost everywhere).
    dPsi = sum_m w_m Re(F_m^* dF_m) / (2k).
    """
    _check_bc(bc)
    pan = Panels.from_vertices(vertices)
    s, p = directions(obs_deg, inc_deg)
    dens, lit = po_density(pan, k, p, bc)
    F = far_field_panels(pan, k, s, dens, bc).sum(axis=1)
    acs = acs_from_far_field(F, k)
    q = s - p
    a = s if bc == "hard" else p
    b = a @ (pan.d @ JROT.T).T                        # (M,N)
    E = np.exp(1j * k * (q @ pan.m.T))                # (M,N)
    t = a @ JROT                                      # rows (J^T a)^T
    phase = 0.5j * k * b[..., None] * q[:, None, :]
    pref = (2j * k * E * lit)[..., None]
    dF = pref * (phase - t[:, None, :]) + np.roll(pref * (phase + t[:, None, :]), 1, axis=1)
    w = np.ones(len(s)) if weights is None else np.broadcast_to(np.asarray(weights, float), (len(s),))
    grad = np.real(np.sum((w * F.conj())[:, None, None] * dF, axis=0)) / (2 * k)
    return GradientResult(float(np.sum(w * acs)), grad, dF, acs, F, lit)


def finite_difference_gradient(fun, x, h):
    """Central differences of a scalar function of an (N,2) array."""
    x = np.asarray(x, float)
    g = np.zeros_like(x)
    for idx in np.ndindex(x.shape):
        xp, xm = x.copy(), x.copy()
        xp[idx] += h
        xm[idx] -= h
        g[idx] = (fun(xp) - fun(xm)) / (2 * h)
    return g


def rel_error(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(a), np.linalg.norm(b), 1e-15))


def check_po_gradient(vertices, k, obs_deg, inc_deg=None, bc="hard", weights=None,
                      h=None, full=True, seed=42):
    """Compare po_shape_gradient with finite differences (frozen lit mask)."""
    h = 1e-6 * (2 * np.pi / k) if h is None else h
    res = po_shape_gradient(vertices, k, obs_deg, inc_deg, bc, weights)

    def fun(x):
        return acs_objective(x, k, obs_deg, inc_deg, "po", bc, weights, lit=res.lit)

    out = {"value": res.value, "translation_residual": float(np.linalg.norm(res.grad.sum(axis=0)))}
    if full:
        out["full_rel_error"] = rel_error(res.grad, finite_difference_gradient(fun, vertices, h))
    v = np.random.default_rng(seed).normal(size=np.shape(vertices))
    v /= np.linalg.norm(v)
    out["directional_analytic"] = float(np.sum(res.grad * v))
    out["directional_fd"] = (fun(vertices + h * v) - fun(vertices - h * v)) / (2 * h)
    return out


def sobolev_smooth(grad, vertices, length):
    """H1 (Sobolev) gradient smoothing: solve (I - length^2 d^2/ds^2) g_s = g
    on the closed curve (FFT; assumes roughly uniform panels).  Removes
    vertex-scale oscillations that make raw PO gradients zig-zag."""
    g = np.asarray(grad, float)
    if length <= 0:
        return g.copy()
    N = len(g)
    hs = Panels.from_vertices(vertices).perimeter / N
    lam = (2 * np.sin(np.pi * np.fft.fftfreq(N)) / hs) ** 2
    return np.real(np.fft.ifft(np.fft.fft(g, axis=0) / (1 + length ** 2 * lam)[:, None], axis=0))


def backtracking_step(x, grad, fun, value, max_displacement, c1=1e-4, shrink=0.5,
                      max_iter=40, accept=None, direction=None):
    """One Armijo backtracking step x -> x - eta * direction.
    direction defaults to grad.  The first trial moves the fastest vertex by
    max_displacement.  accept(candidate) -> bool adds constraints (convexity,
    containment, ...).  Returns (x_new, value_new, eta, n_backtracks)."""
    dirn = np.asarray(grad if direction is None else direction, float)
    dmax = np.max(np.linalg.norm(dirn, axis=1))
    if dmax < 1e-14:
        raise RuntimeError("Search direction is effectively zero")
    slope = float(np.sum(grad * dirn))
    if slope <= 0:
        raise RuntimeError("Direction is not a descent direction")
    eta = max_displacement / dmax
    for attempt in range(max_iter):
        cand = x - eta * dirn
        if accept is None or accept(cand):
            val = fun(cand)
            if val <= value - c1 * eta * slope:
                return cand, val, eta, attempt
        eta *= shrink
    raise RuntimeError("No acceptable step found")


# =============================================================================
# Legacy interface used by main.py
# =============================================================================
def compute_shape_rcs_fields(shape, x=None, y=None, rotation_deg=0.0, *, k=10.0,
                             theta_inc=0.0, Ns=480, n_obs=720, extent=4.0, n_grid=201,
                             bc="hard", smooth_deg=0.0, quad_order=1, near_quad=3,
                             chief=0, rotate_input=True, **shape_kwargs):
    """Fixed-incidence ACS sweep + real total near fields, PO and MoM.

    shape: 'custom_spline' (periodic spline through x, y, resampled to Ns),
           'custom_polygon' (x, y used as vertices as given),
           or any make_shape() name (dimensions in shape_kwargs).
    theta_inc: PROPAGATION angle in degrees.
    rotate_input=True keeps the legacy behaviour main.py relies on: the input
    geometry is rotated by theta_inc (+ rotation_deg) before solving, and all
    outputs are in that rotated (lab) frame.
    Returns (phi_rad, acs_mom, acs_po, X, Y, Re(u_tot_mom), Re(u_tot_po), gx, gy)
    with gx, gy the closed outline.  ACS is raw unless smooth_deg > 0.
    """
    if shape in ("custom_spline", "spline"):
        v = spline_resample(np.column_stack((x, y)), Ns)
    elif shape in ("custom_polygon", "custom"):
        v = ensure_ccw(drop_closing_vertex(np.column_stack((x, y))))
    else:
        v = make_shape(shape, Ns, **shape_kwargs)
    v = rotate(v, rotation_deg + (theta_inc if rotate_input else 0.0))
    pan = Panels.from_vertices(v)
    obs = np.arange(n_obs) * 360.0 / n_obs
    acs = {}
    for mth in METHODS:
        r = scatter(pan, k, obs, theta_inc, mth, bc, None, quad_order, chief)
        acs[mth] = smooth_circular(r.acs, obs, smooth_deg)
    fm = field_map(pan, k, theta_inc, METHODS, bc, extent, n_grid, quad_order, near_quad, chief)
    g = closed(v)
    return (np.deg2rad(obs), acs["mom"], acs["po"], fm["X"], fm["Y"],
            np.real(fm["total"]["mom"]), np.real(fm["total"]["po"]), g[:, 0], g[:, 1])


# =============================================================================
# Self-test
# =============================================================================
def _self_test():
    k, a, N = 10.0, 1.5, 480
    v = circle(N, a)
    obs = np.linspace(0, 360, 181)
    print(f"nespresso {__version__} self-test: circle ka={k * a:g}, N={N}")
    for bc in BOUNDARY_CONDITIONS:
        ex = acs_from_far_field(circle_far_field(k, a, obs, 270.0, bc), k)
        for chief in (0, 16):
            mom = scatter(v, k, obs, 270.0, "mom", bc, chief=chief).acs
            print(f"  {bc:4s} MoM bistatic (CHIEF={chief:2d})  rel L2 error vs series: {rel_error(mom, ex):.2e}")
        bs_ex = acs_from_far_field(circle_far_field(k, a, 90.0, None, bc), k)[0]
        bs_po = scatter(v, k, 90.0, None, "po", bc).acs[0]
        print(f"  {bc:4s} PO backscatter / exact = {bs_po / bs_ex:.4f}")
        pts = circle(64, 2.5 * a)
        u_ex = circle_scattered_field(k, a, pts, 270.0, bc)
        u_mom = scattered_field(v, k, mom_density(v, k, unit_vectors(270.0), bc, chief=16)[0], pts, bc)
        print(f"  {bc:4s} MoM near field (r=2.5a) rel error: {rel_error(u_mom, u_ex):.2e}")
    ang = np.linspace(85, 95, 41)
    for bc, inc in (("hard", None), ("hard", 270.0), ("soft", None)):
        c = check_po_gradient(circle(120, a), k, ang, inc, bc)
        print(f"  PO gradient {bc}, inc={inc}: full FD rel error {c['full_rel_error']:.2e}, "
              f"|sum grad| {c['translation_residual']:.1e}")


if __name__ == "__main__":
    _self_test()