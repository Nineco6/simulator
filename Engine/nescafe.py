import numpy as np
from scipy.special import hankel2
from matplotlib.path import Path
import matplotlib.pyplot as plt
import imageio.v2 as imageio
import io
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import warnings
import os

# Force NumPy to use only 1 thread per parallel worker to prevent CPU thrashing
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

# Ignore complex casting warnings for a cleaner console
warnings.filterwarnings('ignore')

# =======================================================================
#                           GEOMETRY HELPERS
# =======================================================================
def define_ellipse_geometry(a_ell, b_ell, phase_offset):
    t = np.linspace(0, 2 * np.pi, 2000, endpoint=False)
    ph = np.radians(phase_offset)
    x0 = a_ell * np.cos(t)
    y0 = b_ell * np.sin(t)
    out_x = x0 * np.cos(ph) - y0 * np.sin(ph)
    out_y = x0 * np.sin(ph) + y0 * np.cos(ph)
    return out_x, out_y


def define_rectangle_geometry(w, h, r, phase_offset):
    r_max = min(w / 2, h / 2)
    r = max(0, min(r, r_max))
    cx = (w / 2) - r
    cy = (h / 2) - r
    N_arc = 50

    if r > 0:
        t_tr = np.linspace(0, np.pi / 2, N_arc)
        x_tr = cx + r * np.cos(t_tr); y_tr = cy + r * np.sin(t_tr)

        t_tl = np.linspace(np.pi / 2, np.pi, N_arc)
        x_tl = -cx + r * np.cos(t_tl); y_tl = cy + r * np.sin(t_tl)

        t_bl = np.linspace(np.pi, 3 * np.pi / 2, N_arc)
        x_bl = -cx + r * np.cos(t_bl); y_bl = -cy + r * np.sin(t_bl)

        t_br = np.linspace(3 * np.pi / 2, 2 * np.pi, N_arc)
        x_br = cx + r * np.cos(t_br); y_br = -cy + r * np.sin(t_br)

        xv = np.concatenate([x_tr, x_tl, x_bl, x_br])
        yv = np.concatenate([y_tr, y_tl, y_bl, y_br])
    else:
        xv = np.array([w / 2, -w / 2, -w / 2, w / 2])
        yv = np.array([h / 2, h / 2, -h / 2, -h / 2])

    ph = np.radians(phase_offset)
    out_x = xv * np.cos(ph) - yv * np.sin(ph)
    out_y = xv * np.sin(ph) + yv * np.cos(ph)
    return out_x, out_y


def define_superellipse_geometry(a, b, n, phase_offset):
    t = np.linspace(0, 2 * np.pi, 2000, endpoint=False)
    ph = np.radians(phase_offset)
    x0 = a * np.sign(np.cos(t)) * np.abs(np.cos(t)) ** (2 / n)
    y0 = b * np.sign(np.sin(t)) * np.abs(np.sin(t)) ** (2 / n)
    out_x = x0 * np.cos(ph) - y0 * np.sin(ph)
    out_y = x0 * np.sin(ph) + y0 * np.cos(ph)
    return out_x, out_y


def strip_duplicates(xi, yi):
    xi = np.asarray(xi).flatten()
    yi = np.asarray(yi).flatten()

    if xi[-1] == xi[0] and yi[-1] == yi[0]:
        xi = xi[:-1]
        yi = yi[:-1]

    d = np.sqrt(np.diff(np.append(xi, xi[0])) ** 2 + np.diff(np.append(yi, yi[0])) ** 2)
    keep = d > 0
    return xi[keep], yi[keep]


# =======================================================================
#                     ACS SMOOTHING HELPER
# =======================================================================
def circular_smooth(arr, half_w):
    """
    Circular (wrap-around) moving average.

    Parameters
    ----------
    arr    : 1-D ndarray  – the ACS values at uniformly-spaced angles
    half_w : int          – number of samples on each side of centre
                           window width = 2*half_w + 1

    Returns
    -------
    smoothed 1-D ndarray of the same length
    """
    hw = int(half_w)
    padded = np.concatenate([arr[-hw:], arr, arr[:hw]])
    kernel  = np.ones(2 * hw + 1) / (2 * hw + 1)
    return np.convolve(padded, kernel, mode='valid')


# =======================================================================
#                           PHYSICS ENGINE
# =======================================================================
def compute_shape_rcs_fields(shape_str, p1, p2, p3,Ns=1000):
    """
    Core Physics Engine: Calculates MoM, PO, Near-Fields, and Far-Fields.

    Far-field (ACS) formulation
    ---------------------------
    2-D scattering cross-section (ACS) via the far-field amplitude:

        F(phi) = sum_n  J_n * dl_n * exp(j k r̂·r'_n) * (j k  r̂·n̂_n)

        ACS(phi) = |F(phi)|² / (4 k)

    This follows directly from the 2-D Green's function asymptotic form
    (Hankel function large-argument expansion) and is standard in 2-D
    electromagnetic / acoustic scattering (e.g. Peterson, Ray & Mittra,
    "Computational Methods for Electromagnetics", Ch. 4).

    The 5-degree moving average applied afterwards is a *post-processing*
    step only; it does not alter the physics, it reduces numerical noise
    from the discrete boundary-element representation.
    """
    k = 10
    theta_inc = 90
    phase_offset = theta_inc          # shape automatically faces incoming wave
    phi_i = np.radians(theta_inc)
    Ns    = Ns
    glim  = 8
    gres  = 0.15

    # ------------------------------------------------------------------
    # 1. Geometry
    # ------------------------------------------------------------------
    shape_str = shape_str.lower()
    if shape_str == 'ellipse':
        x, y = define_ellipse_geometry(p1, p2, phase_offset)
    elif shape_str == 'rectangle':
        x, y = define_rectangle_geometry(p1, p2, p3, phase_offset)
    elif shape_str == 'superellipse':
        x, y = define_superellipse_geometry(p1, p2, p3, phase_offset)
    else:
        raise ValueError(f"Shape '{shape_str}' is not supported.")

    # ------------------------------------------------------------------
    # 2. Parameterise boundary (arc-length uniform sampling)
    # ------------------------------------------------------------------
    x, y = strip_duplicates(x, y)
    x_closed = np.append(x, x[0])
    y_closed = np.append(y, y[0])

    ds_raw = np.sqrt(np.diff(x_closed) ** 2 + np.diff(y_closed) ** 2)
    s_cum  = np.concatenate(([0], np.cumsum(ds_raw)))

    _, idx_uniq = np.unique(s_cum, return_index=True)
    idx_uniq.sort()

    s_cum_uniq   = s_cum[idx_uniq]
    x_closed_uniq = x_closed[idx_uniq]
    y_closed_uniq = y_closed[idx_uniq]

    s_even = np.linspace(0, s_cum_uniq[-1], Ns + 1)[:-1]
    gx = np.interp(s_even, s_cum_uniq, x_closed_uniq)
    gy = np.interp(s_even, s_cum_uniq, y_closed_uniq)

    gx_next = np.roll(gx, -1)
    gy_next = np.roll(gy, -1)

    x_m = 0.5 * (gx + gx_next)
    y_m = 0.5 * (gy + gy_next)
    dx  = gx_next - gx
    dy  = gy_next - gy
    dl  = np.sqrt(dx ** 2 + dy ** 2)
    nx  =  dy / dl
    ny  = -dx / dl

    # ------------------------------------------------------------------
    # 3. MoM Matrix
    # ------------------------------------------------------------------
    V = np.exp(-1j * k * (x_m * np.cos(phi_i) + y_m * np.sin(phi_i)))

    XM_n, XM_m = np.meshgrid(x_m, x_m)
    YM_n, YM_m = np.meshgrid(y_m, y_m)
    R = np.sqrt((XM_m - XM_n) ** 2 + (YM_m - YM_n) ** 2)
    np.fill_diagonal(R, 1.0)

    NX_n, _ = np.meshgrid(nx, nx)
    NY_n, _ = np.meshgrid(ny, ny)
    R_hat_dot_n = ((XM_m - XM_n) * NX_n + (YM_m - YM_n) * NY_n) / R

    Z = (1j * k / 4) * hankel2(1, k * R) * R_hat_dot_n * dl
    np.fill_diagonal(Z, 0.5)
    J_s = np.linalg.solve(Z, V)

    # ------------------------------------------------------------------
    # 4. Physical Optics
    # ------------------------------------------------------------------
    u_inc_surf = np.exp(-1j * k * (x_m * np.cos(phi_i) + y_m * np.sin(phi_i)))
    is_lit     = (nx * np.cos(phi_i) + ny * np.sin(phi_i)) < 0
    J_po       = np.zeros(Ns, dtype=complex)
    J_po[is_lit] = 2 * u_inc_surf[is_lit]

    # ------------------------------------------------------------------
    # 5. Near-Field Grid
    # ------------------------------------------------------------------
    x_vec  = np.arange(-glim, glim + gres / 2, gres)
    y_vec  = np.arange(-glim, glim + gres / 2, gres)
    X_grid, Y_grid = np.meshgrid(x_vec, y_vec)

    u_inc      = np.exp(-1j * k * (X_grid * np.cos(phi_i) + Y_grid * np.sin(phi_i)))
    u_scat_mom = np.zeros_like(X_grid, dtype=complex)
    u_scat_po  = np.zeros_like(X_grid, dtype=complex)

    for n in range(Ns):
        R_grid          = np.sqrt((X_grid - x_m[n]) ** 2 + (Y_grid - y_m[n]) ** 2)
        R_hat_dot_n_grid = ((X_grid - x_m[n]) * nx[n] + (Y_grid - y_m[n]) * ny[n]) / R_grid
        dG_dn           = (1j * k / 4) * hankel2(1, k * R_grid) * R_hat_dot_n_grid

        u_scat_mom -= J_s[n]  * dG_dn * dl[n]
        u_scat_po  -= J_po[n] * dG_dn * dl[n]

    # ------------------------------------------------------------------
    # 6. Masking (interior of scatterer → NaN)
    # ------------------------------------------------------------------
    points  = np.column_stack((X_grid.ravel(), Y_grid.ravel()))
    poly    = Path(np.column_stack((gx * 1.05, gy * 1.05)))
    mask_in = poly.contains_points(points).reshape(X_grid.shape)

    u_tot_mom = u_inc + u_scat_mom
    u_tot_po  = u_inc + u_scat_po

    u_mom = np.real(u_tot_mom)
    u_po  = np.real(u_tot_po)
    u_mom[mask_in] = np.nan
    u_po[mask_in]  = np.nan

    # ------------------------------------------------------------------
    # 7. Far-Field ACS  (360 uniformly-spaced angles → 1 point per degree)
    # ------------------------------------------------------------------
    phi_acs = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    PHI_MAT = phi_acs[:, np.newaxis]

    PHASE        = np.exp(1j * k * (np.cos(PHI_MAT) * x_m + np.sin(PHI_MAT) * y_m))
    cos_psi_obs  = np.cos(PHI_MAT) * nx + np.sin(PHI_MAT) * ny

    ffs_mom = np.sum((J_s  * dl) * PHASE * (1j * k * cos_psi_obs), axis=1)
    ffs_po  = np.sum((J_po * dl) * PHASE * (1j * k * cos_psi_obs), axis=1)

    acs_mom_raw = (1 / (4 * k)) * np.abs(ffs_mom) ** 2
    acs_po_raw  = (1 / (4 * k)) * np.abs(ffs_po)  ** 2

    # ------------------------------------------------------------------
    # 8. Smooth ACS with a 5-degree circular moving average
    #
    #    phi_acs has 360 points, endpoint=False  →  1 point per degree.
    #    A 5-degree window has half_w = floor(5/2) = 2 neighbours on
    #    each side, giving a symmetric window of width 5.
    #    Circular padding ensures wrap-around continuity at 0°/360°.
    # ------------------------------------------------------------------
    half_w  = 2          # ← change this to widen/narrow the smoothing
    acs_mom = circular_smooth(acs_mom_raw, half_w)
    acs_po  = circular_smooth(acs_po_raw,  half_w)

    # ------------------------------------------------------------------
    # Close the boundary arrays for plotting
    # ------------------------------------------------------------------
    gx = np.append(gx, gx[0])
    gy = np.append(gy, gy[0])

    return phi_acs, acs_mom, acs_po, X_grid, Y_grid, u_mom, u_po, gx, gy


# =======================================================================
#                           PARALLEL WORKER
# =======================================================================
def process_shape(shape_name, p1, p2, p3):
    """Wrapper function to be distributed across CPU cores."""
    print(f"Calculating {shape_name.capitalize()} (p1={p1:.2f}, p2={p2:.2f}, p3={p3:.2f})...")
    try:
        phi, acs_m, acs_p, X, Y, u_m, u_p, gx, gy = compute_shape_rcs_fields(
            shape_name, p1, p2, p3
        )
        return p3, phi, acs_m, acs_p, X, Y, u_m, u_p, gx, gy
    except Exception as e:
        print(f"Error processing {shape_name}: {e}")
        return p2, None, None, None, None, None, None, None, None, None
