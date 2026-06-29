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
