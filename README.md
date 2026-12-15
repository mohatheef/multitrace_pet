# ResidualFDGExplorer — Sequential Dual-Tracer PET Demo

**Research demo only — synthetic phantom data only.**

> **Important:** This is a simplified analytical simulation, **not scanner physics** (no scatter, attenuation, randoms, dead-time, PSF modeling beyond a 4 mm FWHM Gaussian blur, or iterative reconstruction).

A **3D Slicer** scripted Python module demonstrating how leftover `[18F]FDG` activity affects a subsequent same-day `[18F]SiFAlin-TATE` PET scan when the inter-scan delay is shortened, and when simple decay-scaled subtraction breaks down.

## Graphical Abstract

![Residual FDG Contamination in Same-Day SiFAlin-TATE PET](ResidualFDGExplorer/graphical_abstract_full.png)

![Synthetic Demonstration: Residual FDG at Shorter Delays](ResidualFDGExplorer/graphical_abstract.png)

## Structure
- `ResidualFDGExplorer/ResidualFDGExplorer.py` — 3D Slicer module (controls, synchronized slice views, lesion metrics table, delay-sweep plot, PNG screenshot & CSV export).
- `ResidualFDGExplorer/physics.py` — Pure-NumPy analytical decay, mixing, subvoxel shift, correction, `128³` (`2 mm` voxel) liver phantom, `4 mm` FWHM blur, and noise model.
- `ResidualFDGExplorer/tests/test_physics.py` — Unit tests (9 tests, verified under 3D Slicer).
- `ResidualFDGExplorer/README.md` — Module-level notes and equations.

## Running Tests
```bash
cd ResidualFDGExplorer
/Applications/Slicer.app/Contents/MacOS/Slicer --no-main-window --no-splash --python-script tests/test_physics.py
```

## Loading in 3D Slicer (macOS)
```bash
/Applications/Slicer.app/Contents/MacOS/Slicer --additional-module-paths /path/to/ResidualFDGExplorer --python-code "slicer.util.selectModule('ResidualFDGExplorer')"
```
Or add `ResidualFDGExplorer/` in **Slicer → Settings → Modules → Additional module paths** and restart Slicer.
