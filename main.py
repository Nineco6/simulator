"""One analytical PO gradient step: observation sector 85–95 degrees.
Default IS_MONOSTATIC=True: source/receiver sweep together, center look 90 deg.
Incidence angles are PROPAGATION angles, so center propagation is 270 deg.
Set IS_MONOSTATIC=False for fixed incidence; set INCIDENT_PROPAGATION as desired.
All physics comes from nespresso.py (keep it beside this script).
"""
import os
# Set before importing NumPy for reproducible, fast small matrix operations.
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import simulator.Engine.nespresso as ne

K = 10.0
N = 480
RADIUS = 1.5
ANGLES = np.linspace(85.0, 95.0, 41)
IS_MONOSTATIC = True
INCIDENT_PROPAGATION = 270.0  # fixed mode: source above circle; 90 means propagation upward
CENTER = 90.0
BC = 'hard'                   # 'hard' (rigid) or 'soft' (pressure release)
CHIEF = 16                    # CHIEF points for MoM; 0 = plain collocation (resonance-prone for 'hard')
INC = None if IS_MONOSTATIC else INCIDENT_PROPAGATION   # nespresso: None = monostatic


def objective(vertices, lit=None):
    """Unweighted sum of the RAW PO ACS values over the sector."""
    return ne.acs_objective(vertices, K, ANGLES, INC, 'po', BC, lit=lit)


def verify_gradient(x, h):
    """Full FD check (frozen illumination) + random-direction checks of Psi and F."""
    g = ne.po_shape_gradient(x, K, ANGLES, INC, BC)
    fd = ne.finite_difference_gradient(lambda v: objective(v, g.lit), x, h)
    err = ne.rel_error(g.grad, fd)
    # Random simultaneous perturbation with dynamic (recomputed) illumination.
    v = np.random.default_rng(42).normal(size=x.shape); v /= np.linalg.norm(v)
    rp = ne.scatter(x + h*v, K, ANGLES, INC, 'po', BC)
    rm = ne.scatter(x - h*v, K, ANGLES, INC, 'po', BC)
    fd_dir = (rp.acs.sum() - rm.acs.sum())/(2*h)
    an_dir = float(np.sum(g.grad*v))
    fd_F = (rp.F - rm.F)/(2*h)
    an_F = np.sum(g.dF*v[None, :, :], axis=(1, 2))
    same_mask = np.array_equal(rp.lit, g.lit) and np.array_equal(rm.lit, g.lit)
    err_F = ne.rel_error(an_F, fd_F)
    print(f'Gradient check (all {2*len(x)} coordinates): relative L2 error = {err:.3e}')
    print(f'Random directional check: analytic={an_dir:.10g}, FD={fd_dir:.10g}; mask unchanged={same_mask}')
    print(f'Complex F directional relative L2 error = {err_F:.3e}')
    print(f'Translation invariance |sum_j grad_j| = {np.linalg.norm(g.grad.sum(axis=0)):.3e}')
    if err > 1e-5 or (same_mask and err_F > 1e-5):
        raise RuntimeError('Gradient verification failed')
    return g, fd


def plot_engine_comparison(before, after, k, propagation):
    """Fixed-incidence full 360° ACS and near-field maps (lab frame, raw ACS)."""
    # This sweep holds incidence fixed; it is monostatic only at the
    # backscatter angle. Do not confuse it with the monostatic sector sweep.
    fig, ax = plt.subplots(figsize=(9, 4.5), layout='constrained')
    for d, style, when in [(before, '--', 'before'), (after, '-', 'after')]:
        for mth in ('po', 'mom'):
            ax.plot(d['obs'], d['acs'][mth], style, label=f'{mth.upper()} {when}')
    ax.axvspan(85, 95, alpha=.12, color='gray', label='Target sector')
    ax.set(xlabel='Observation angle (deg)', ylabel='ACS', xlim=(0, 359),
           title=f'Fixed propagation {propagation:g}° (raw ACS)')
    ax.legend(); ax.grid(alpha=.2)
    # Real part of the complex scattered field; one color scale throughout.
    fields = [np.real(d['map']['scattered'][mth]) for mth in ('po', 'mom') for d in (before, after)]
    titles = ['PO before', 'PO after', 'MoM before', 'MoM after']
    geoms = [before['v'], after['v']]*2
    vmax = max(np.nanmax(np.abs(f)) for f in fields)
    X, Y = before['map']['X'], before['map']['Y']
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), layout='constrained', sharex=True, sharey=True)
    for ax, f, v, title in zip(axes.flat, fields, geoms, titles):
        im = ax.pcolormesh(X, Y, f, cmap='RdBu_r', vmin=-vmax, vmax=vmax, shading='auto')
        ax.plot(*ne.closed(v).T, 'k-', lw=1)
        ax.set(aspect='equal', xlim=(-4, 4), ylim=(-4, 4), xlabel='x', ylabel='y', title=title)
    fig.colorbar(im, ax=axes, label='Re(scattered pressure)')
    fig.suptitle(f'Scattered fields: propagation {propagation:g}°')
    delta = [fields[1] - fields[0], fields[3] - fields[2]]
    dv = max(max(np.nanmax(np.abs(f)) for f in delta), 1e-15)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), layout='constrained')
    for ax, f, title in zip(axes, delta, ['PO field change', 'MoM field change']):
        im = ax.pcolormesh(X, Y, f, cmap='RdBu_r', vmin=-dv, vmax=dv, shading='auto')
        ax.plot(*ne.closed(after['v']).T, 'k-', lw=1)
        ax.set(aspect='equal', xlim=(-4, 4), ylim=(-4, 4), xlabel='x', ylabel='y', title=title)
    fig.colorbar(im, ax=axes, label='Change in real scattered pressure')


def fixed_incidence_data(v, propagation, n_obs=720):
    obs = np.arange(n_obs)*360.0/n_obs
    acs = {m: ne.scatter(v, K, obs, propagation, m, BC, chief=CHIEF if m == 'mom' else 0).acs
           for m in ('po', 'mom')}
    fmap = ne.field_map(v, K, propagation, ('po', 'mom'), BC, extent=4.0, n_grid=201, chief=CHIEF)
    return {'v': v, 'obs': obs, 'acs': acs, 'map': fmap}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--no-mom', action='store_true', help='skip MoM validation')
    parser.add_argument('--out', type=Path, default=Path(__file__).parent/'results_85_95')
    args = parser.parse_args()
    out = args.out; out.mkdir(parents=True, exist_ok=True)
    center_inc = float(ne.look_to_propagation(CENTER)) if IS_MONOSTATIC else INCIDENT_PROPAGATION % 360
    mode = 'monostatic' if IS_MONOSTATIC else 'fixed-incidence'
    print(f'Mode: {mode}; BC: {BC}; observation sector 85–95°; center propagation {center_inc:g}°')

    # Uniform angle sampling on the fixed circle.
    t = np.linspace(0, 2*np.pi, N, endpoint=False)
    x = ne.circle(N, RADIUS)
    h = 1e-6*(2*np.pi/K)
    g, fd = verify_gradient(x, h)
    psi, grad = g.value, g.grad

    # One backtracking step, limited to lambda/200, kept convex so the
    # normal-only PO visibility model applies. No Adam, splines or penalties.
    xnew, psi_new, eta, bt = ne.backtracking_step(
        x, grad, objective, psi, max_displacement=(2*np.pi/K)/200, accept=ne.is_convex)
    print(f'PO Psi before = {psi:.10f}; after = {psi_new:.10f}; change = {(psi_new/psi-1)*100:.6f}%')
    print(f'eta={eta:.8g}, backtracks={bt}, max displacement={np.linalg.norm(xnew-x, axis=1).max():.8g}')
    print(f'Linear prediction of change = {-eta*np.sum(grad**2):.10g}; actual = {psi_new-psi:.10g}')

    po0 = ne.scatter(x, K, ANGLES, INC, 'po', BC).acs
    po1 = ne.scatter(xnew, K, ANGLES, INC, 'po', BC).acs
    mom0 = mom1 = None
    if not args.no_mom:
        mom0 = ne.scatter(x, K, ANGLES, INC, 'mom', BC, chief=CHIEF).acs
        mom1 = ne.scatter(xnew, K, ANGLES, INC, 'mom', BC, chief=CHIEF).acs
        print(f'MoM Psi before = {mom0.sum():.10f}; after = {mom1.sum():.10f}; '
              f'change = {(mom1.sum()/mom0.sum()-1)*100:.6f}%')

    # Save coordinates/gradient and angular ACS data.
    np.savetxt(out/'vertices.csv', np.column_stack((x, grad, fd, xnew)), delimiter=',',
               header='x_old,y_old,grad_x,grad_y,fd_x,fd_y,x_new,y_new', comments='')
    cols = [ANGLES, po0, po1]; names = ['theta_deg', 'po_before', 'po_after']
    if mom0 is not None:
        cols += [mom0, mom1]; names += ['mom_before', 'mom_after']
    np.savetxt(out/'acs.csv', np.column_stack(cols), delimiter=',', header=','.join(names), comments='')

    # Figure 1: geometry and descent arrows (arrows magnified for readability).
    fig, ax = plt.subplots(figsize=(7, 6), layout='constrained')
    ax.plot(*ne.closed(x).T, '--', label='Before', lw=1.6)
    ax.plot(*ne.closed(xnew).T, label='After (actual)', lw=1.5)
    step = xnew - x; magnification = 0.22/np.max(np.linalg.norm(step, axis=1))
    sel = np.arange(0, N, 8)
    ax.quiver(x[sel, 0], x[sel, 1], step[sel, 0]*magnification, step[sel, 1]*magnification,
              angles='xy', scale_units='xy', scale=1, width=0.003,
              label=f'Descent arrows ×{magnification:.0f}')
    ax.set(aspect='equal', xlabel='x', ylabel='y', title='One PO gradient descent step (geometry)')
    p = ne.unit_vectors(center_inc)[0]
    ax.annotate('Incident wave', xy=-1.65*p, xytext=-2.0*p, ha='center', arrowprops={'arrowstyle': '->'})
    ax.set_xlim(-2.3, 2.3); ax.set_ylim(-2.3, 2.3)
    ax.legend(loc='upper right'); ax.grid(alpha=.2)

    # Figure 2: actual coordinate change vs. initial vertex angle.
    fig2, ax2 = plt.subplots(figsize=(8, 4), layout='constrained')
    ax2.plot(np.rad2deg(t), step[:, 0], label='Δx'); ax2.plot(np.rad2deg(t), step[:, 1], label='Δy')
    ax2.set(xlabel='Initial boundary vertex angle (deg)', ylabel='Actual displacement',
            title='Actual vertex displacements (not magnified)')
    ax2.grid(alpha=.2); ax2.legend()

    # Figure 3: raw angular curves, no smoothing.
    fig3, ax3 = plt.subplots(figsize=(8, 4.5), layout='constrained')
    ax3.plot(ANGLES, po0, '--', label='PO before'); ax3.plot(ANGLES, po1, label='PO after')
    if mom0 is not None:
        ax3.plot(ANGLES, mom0, '--', label='MoM before'); ax3.plot(ANGLES, mom1, label='MoM after')
    ax3.set(xlabel='Observation angle (deg)', ylabel='ACS', title=f'Raw {mode} ACS before and after')
    ax3.grid(alpha=.2); ax3.legend()

    # Figure 4: changes, so tiny improvements are visible.
    fig4, ax4 = plt.subplots(figsize=(8, 4.5), layout='constrained')
    ax4.plot(ANGLES, po1 - po0, label='PO after − before')
    if mom0 is not None:
        ax4.plot(ANGLES, mom1 - mom0, label='MoM after − before')
    ax4.axhline(0, lw=0.8, color='0.5'); ax4.grid(alpha=.2); ax4.legend()
    ax4.set(xlabel=f'{mode.capitalize()} observation angle (deg)', ylabel='ΔACS',
            title='Change in ACS at each angle')

    # Figure 5: shape after one iteration.
    fig5, ax5 = plt.subplots(figsize=(6, 6), layout='constrained')
    ax5.plot(*ne.closed(xnew).T, '-o', markersize=2, label='Shape after 1 iteration')
    ax5.set(aspect='equal', xlabel='x', ylabel='y', title='Scatterer shape after one iteration')
    ax5.grid(True); ax5.legend()

    # Figure 6: the analytical gradient itself.
    fig6, ax6 = plt.subplots(figsize=(8, 4.5), layout='constrained')
    ax6.plot(np.rad2deg(t), grad[:, 0], label='dPsi/dx')
    ax6.plot(np.rad2deg(t), grad[:, 1], label='dPsi/dy')
    ax6.set(xlabel='Initial vertex angle (deg)', ylabel='Analytical gradient', title='PO objective gradient')
    ax6.grid(alpha=.2); ax6.legend()

    if not args.no_mom:
        print('Computing fixed-incidence sweep and fields: original shape...', flush=True)
        before = fixed_incidence_data(x, center_inc)
        print('Computing fixed-incidence sweep and fields: updated shape...', flush=True)
        after = fixed_incidence_data(xnew, center_inc)
        plot_engine_comparison(before, after, K, center_inc)
    plt.show()


if __name__ == '__main__':
    main()