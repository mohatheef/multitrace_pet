# ResidualFDGExplorer

**Research demo only — synthetic phantom data only.**

> **Important:** This is a simplified analytical simulation, **not scanner physics** (no scatter, attenuation, randoms, dead-time, PSF modeling beyond a 4 mm FWHM Gaussian blur, or iterative reconstruction).

## Purpose
Demonstrates how leftover `[18F]FDG` activity affects a subsequent `[18F]SiFAlin-TATE` PET scan when the inter-scan delay is shortened, and when simple image subtraction fails due to uptake changes (`g != 1`), spatial misalignment, or noise amplification.

![Residual FDG Contamination in Same-Day SiFAlin-TATE PET](graphical_abstract_full.png)

![Synthetic Demonstration: Residual FDG at Shorter Delays](graphical_abstract.png)

## Files
- `ResidualFDGExplorer.py` — 3D Slicer scripted module (UI, slice views, lesion table, delay-sweep plot, CSV export, screenshot capture).
- `physics.py` — Pure-NumPy analytical decay, mixing, subvoxel shift, correction, phantom, blur, and noise model.
- `tests/test_physics.py` — Unit tests for decay, contamination, exact recovery, dose scaling, phantom geometry, and lesion metrics.
- `README.md` — Documentation and demonstration walkthrough.

## Physics Summary
- Half-life `T = 109.8 min`, decay factor `d(t) = 2^(-t / T)`.
- `dt = delay_h * 60 + 100` min (FDG scan start to TATE scan start); residual fraction `r = d(dt)`.
- `FDG Bq/mL` at scan = `SUV_F * dose_F * 1000 * d(60)`.
- `TATE Bq/mL` at scan = `SUV_T * 3.0 * 1000 * d(90)`.
- `mixed = TATE_true + r * g * FDG_true`.
- `corrected = mixed - r * shift(FDG_measured)` (assumes `g = 1`; negative values retained).

## Synthetic Phantom (`128^3`, `2 mm` voxels)
- **Liver ellipsoid**: background FDG SUV `2.5`, TATE SUV `6.0`; `30 mm` liver reference sphere away from lesions.
- **Lesion A (`20 mm`, FDG `8.5`, TATE `4.2`)**: `FDG+/SSTR-` (true Negative).
- **Lesion B (`15 mm`, FDG `7.75`, TATE `16.8`)**: `FDG+/SSTR+` (true Positive).
- **Lesion C (`15 mm`, FDG `2.25`, TATE `16.8`)**: `FDG-/SSTR+` (true Positive).
- **Lesion D (`10 mm`, FDG `20.0`, TATE `5.4`)**: hot FDG, borderline `SSTR-` (true Negative).

## Running Tests
```bash
/Applications/Slicer.app/Contents/MacOS/Slicer --no-main-window --no-splash --python-script ResidualFDGExplorer/tests/test_physics.py
```

## Loading in 3D Slicer
```bash
/Applications/Slicer.app/Contents/MacOS/Slicer --additional-module-paths /path/to/ResidualFDGExplorer
```
Or add the `ResidualFDGExplorer` directory in **Slicer → Settings → Modules → Additional module paths** and restart Slicer.
