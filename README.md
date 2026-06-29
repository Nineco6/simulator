# taster's_choice — 2D RCS Simulator (Original)

Internal reference. Superseded by **nestcafe**.

---

## What it does

2D electromagnetic scattering simulation using two methods run in parallel:

- **MoM** (Method of Moments) — full boundary integral solution via EFIE
- **PO** (Physical Optics) — lit/shadow approximation for comparison

Outputs per shape: near-field wave maps (MoM and PO) and a bistatic ACS (Angular Cross Section) polar pattern.

---

## Supported shapes

| Shape | Parameters |
|---|---|
| `ellipse` | semi-axis a, semi-axis b |
| `rectangle` | width w, height h, corner radius r |
| `superellipse` | semi-axis a, semi-axis b, exponent n |

All shapes are automatically rotated to face the incoming wave (`phase_offset = theta_inc`).

---

## Physics

- **Wavenumber:** `k = 10`
- **Incident angle:** `theta_inc = 90°` (plane wave from the left)
- **Boundary elements:** `Ns = 1000` arc-length-uniform segments
- **Near-field grid:** `±8 λ`, resolution `0.15`
- **Far-field:** 360 observation angles, `ACS = |F(φ)|² / 4k`

The MoM impedance matrix uses the normal-derivative of the 2D Green's function (Hankel H₂⁽¹⁾). The diagonal self-term is set to `0.5` (jump condition).

---

## Known issue

The ACS output is **jagged** due to discrete boundary-element noise. No smoothing is applied. This was the main motivation for the nestcafe revision.

---

## Dependencies

```
numpy
scipy
matplotlib
imageio
```

---

## Notes

- Sets `OMP/OPENBLAS/MKL_NUM_THREADS=1` to prevent CPU thrashing when used inside a `ProcessPoolExecutor`.
- `process_shape()` is the parallel worker entry point.
- Interior grid points are masked to `NaN` using a scaled (×1.05) boundary polygon.



# nestcafe — 2D RCS Simulator (Revised)

Internal reference. Revised version of **taster's_choice**.

---

## What it does

2D electromagnetic scattering simulation using two methods run in parallel:

- **MoM** (Method of Moments) — full boundary integral solution via EFIE
- **PO** (Physical Optics) — lit/shadow approximation for comparison

Outputs per shape: near-field wave maps (MoM and PO) and a smoothed bistatic ACS polar pattern.

---

## What changed from taster's_choice

### ACS smoothing (`circular_smooth`)

The raw far-field ACS is now passed through a **5-degree circular moving average** before being returned.

```python
half_w  = 2          # 2 neighbours each side → window width = 5 degrees
acs_mom = circular_smooth(acs_mom_raw, half_w)
acs_po  = circular_smooth(acs_po_raw,  half_w)
```

Key details:
- `phi_acs` has 360 points with `endpoint=False` → exactly **1 point per degree**
- Padding is **circular** (wrap-around at 0°/360°), so the boundary doesn't smear
- Raw values are preserved as `acs_mom_raw` / `acs_po_raw` inside the function if you need to inspect them
- To widen the window, increase `half_w` (e.g. `half_w = 5` → 11-degree window)

The physics (MoM solve, PO, far-field summation, `|F|²/4k`) is **unchanged**.

---

## Supported shapes

| Shape | Parameters |
|---|---|
| `ellipse` | semi-axis a, semi-axis b |
| `rectangle` | width w, height h, corner radius r |
| `superellipse` | semi-axis a, semi-axis b, exponent n |

All shapes are automatically rotated to face the incoming wave (`phase_offset = theta_inc`).

---

## Physics

- **Wavenumber:** `k = 10`
- **Incident angle:** `theta_inc = 90°` (plane wave from the left)
- **Boundary elements:** `Ns = 1000` arc-length-uniform segments
- **Near-field grid:** `±8 λ`, resolution `0.15`
- **Far-field:** 360 observation angles, `ACS = |F(φ)|² / 4k`

The MoM impedance matrix uses the normal-derivative of the 2D Green's function (Hankel H₂⁽¹⁾). The diagonal self-term is set to `0.5` (jump condition).

---

## Dependencies

```
numpy
scipy
matplotlib
imageio
```

---

## Notes

- Sets `OMP/OPENBLAS/MKL_NUM_THREADS=1` to prevent CPU thrashing when used inside a `ProcessPoolExecutor`.
- `process_shape()` is the parallel worker entry point.
- Interior grid points are masked to `NaN` using a scaled (×1.05) boundary polygon.
