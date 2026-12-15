"""Pure-NumPy physics model for [18F]FDG / [18F]SiFAlin-TATE dual-tracer residual activity.

Research/educational simulation only — simplified analytical model, not full scanner physics.
"""

from __future__ import annotations

import numpy as np

HALF_LIFE_MIN: float = 109.8
FDG_UPTAKE_MIN: float = 60.0
TATE_UPTAKE_MIN: float = 90.0
TATE_DOSE_MBQ_PER_KG: float = 3.0
SCAN_OFFSET_MIN: float = 100.0


def decay_factor(t_min: float | np.ndarray, half_life_min: float = HALF_LIFE_MIN) -> float | np.ndarray:
    """Return radioactive decay factor d(t) = 2^(-t / T)."""
    t_arr = np.asarray(t_min, dtype=np.float64)
    result = np.power(2.0, -t_arr / half_life_min)
    if np.ndim(t_min) == 0:
        return float(result)
    return result


def scan_start_delta_min(delay_h: float) -> float:
    """Return dt (min) from FDG scan start to TATE scan start: delay_h * 60 + 100."""
    return float(delay_h) * 60.0 + SCAN_OFFSET_MIN


def residual_fraction(delay_h: float, half_life_min: float = HALF_LIFE_MIN) -> float:
    """Return residual FDG fraction r = d(dt) at the TATE scan start."""
    dt = scan_start_delta_min(delay_h)
    return float(decay_factor(dt, half_life_min=half_life_min))


def fdg_suv_to_bq_per_ml(
    suv_f: float | np.ndarray,
    dose_f_mbq_per_kg: float,
    half_life_min: float = HALF_LIFE_MIN,
) -> float | np.ndarray:
    """Convert FDG SUV to Bq/mL at FDG scan time (60 min post-injection)."""
    scale = float(dose_f_mbq_per_kg) * 1000.0 * float(decay_factor(FDG_UPTAKE_MIN, half_life_min))
    if np.ndim(suv_f) == 0:
        return float(suv_f) * scale
    return np.asarray(suv_f, dtype=np.float64) * scale


def tate_suv_to_bq_per_ml(
    suv_t: float | np.ndarray,
    half_life_min: float = HALF_LIFE_MIN,
) -> float | np.ndarray:
    """Convert TATE SUV to Bq/mL at TATE scan time (90 min post-injection, 3.0 MBq/kg)."""
    scale = TATE_DOSE_MBQ_PER_KG * 1000.0 * float(decay_factor(TATE_UPTAKE_MIN, half_life_min))
    if np.ndim(suv_t) == 0:
        return float(suv_t) * scale
    return np.asarray(suv_t, dtype=np.float64) * scale


def bq_per_ml_to_tate_suv(
    bq_per_ml: float | np.ndarray,
    half_life_min: float = HALF_LIFE_MIN,
) -> float | np.ndarray:
    """Convert Bq/mL at TATE scan time to TATE-calibrated SUV."""
    scale = TATE_DOSE_MBQ_PER_KG * 1000.0 * float(decay_factor(TATE_UPTAKE_MIN, half_life_min))
    if np.ndim(bq_per_ml) == 0:
        return float(bq_per_ml) / scale
    return np.asarray(bq_per_ml, dtype=np.float64) / scale


def mix_images(
    tate_true_bq: np.ndarray,
    fdg_true_bq: np.ndarray,
    delay_h: float,
    g: float = 1.0,
    half_life_min: float = HALF_LIFE_MIN,
) -> np.ndarray:
    """Compute mixed TATE + residual FDG image in Bq/mL: TATE_true + r * g * FDG_true."""
    r = residual_fraction(delay_h, half_life_min=half_life_min)
    return np.asarray(tate_true_bq, dtype=np.float64) + r * float(g) * np.asarray(fdg_true_bq, dtype=np.float64)


def shift_array_1d(arr: np.ndarray, shift_voxels: float, axis: int = 2) -> np.ndarray:
    """Shift a NumPy array along one axis by a fractional number of voxels (linear interpolation, zero-padded).

    Positive shift_voxels moves content toward higher indices: out[i] = arr[i - shift_voxels].
    """
    data = np.asarray(arr, dtype=np.float64)
    if shift_voxels == 0.0:
        return data.copy()

    n = data.shape[axis]
    coords = np.arange(n, dtype=np.float64) - float(shift_voxels)
    i0 = np.floor(coords).astype(np.int64)
    frac = coords - i0
    i1 = i0 + 1

    valid0 = (i0 >= 0) & (i0 < n)
    valid1 = (i1 >= 0) & (i1 < n)

    i0_clipped = np.clip(i0, 0, n - 1)
    i1_clipped = np.clip(i1, 0, n - 1)

    v0 = np.take(data, i0_clipped, axis=axis)
    v1 = np.take(data, i1_clipped, axis=axis)

    shape = [1] * data.ndim
    shape[axis] = n
    w0 = ((1.0 - frac) * valid0).reshape(shape)
    w1 = (frac * valid1).reshape(shape)

    return v0 * w0 + v1 * w1


def correct_image(
    mixed_bq: np.ndarray,
    fdg_measured_bq: np.ndarray,
    delay_h: float,
    shift_mm: float = 0.0,
    voxel_size_mm: float = 2.0,
    shift_axis: int = 2,
    half_life_min: float = HALF_LIFE_MIN,
) -> np.ndarray:
    """Subtract decayed, optionally shifted FDG image (assumes g = 1; retains negative values)."""
    r = residual_fraction(delay_h, half_life_min=half_life_min)
    if shift_mm != 0.0:
        fdg_shifted = shift_array_1d(fdg_measured_bq, shift_voxels=shift_mm / voxel_size_mm, axis=shift_axis)
    else:
        fdg_shifted = np.asarray(fdg_measured_bq, dtype=np.float64)
    return np.asarray(mixed_bq, dtype=np.float64) - r * fdg_shifted


def theoretical_suv_contamination(
    suv_f: float | np.ndarray,
    dose_f_mbq_per_kg: float,
    delay_h: float,
    g: float = 1.0,
    half_life_min: float = HALF_LIFE_MIN,
) -> float | np.ndarray:
    """Return analytical TATE-equivalent SUV contamination: r * g * SUV_F * (dose_F / 3.0) * 2^(30 / T)."""
    r = residual_fraction(delay_h, half_life_min=half_life_min)
    factor = r * float(g) * (float(dose_f_mbq_per_kg) / TATE_DOSE_MBQ_PER_KG) * (2.0 ** (30.0 / half_life_min))
    if np.ndim(suv_f) == 0:
        return float(suv_f) * factor
    return np.asarray(suv_f, dtype=np.float64) * factor


# ---------------------------------------------------------------------------
# Synthetic 3D Phantom (2 mm voxels, 128^3, fixed geometry)
# ---------------------------------------------------------------------------

PHANTOM_SHAPE: tuple[int, int, int] = (128, 128, 128)
VOXEL_SIZE_MM: float = 2.0
BLUR_FWHM_MM: float = 4.0
DEFAULT_RANDOM_SEED: int = 20261212

LIVER_SUV_FDG: float = 2.5
LIVER_SUV_TATE: float = 6.0
LIVER_SEMI_AXES_MM: tuple[float, float, float] = (60.0, 65.0, 85.0)  # (z, y, x)
LIVER_REF_CENTER_OFFSET_MM: tuple[float, float, float] = (0.0, 0.0, -45.0)  # (z, y, x)
LIVER_REF_DIAMETER_MM: float = 30.0

# (name, diameter_mm, suv_fdg, suv_tate, center_offset_mm_zyx, profile)
LESION_SPECS: tuple[tuple[str, float, float, float, tuple[float, float, float], str], ...] = (
    ("A", 20.0, 8.5, 4.2, (0.0, -25.0, 15.0), "FDG+/SSTR-"),
    ("B", 15.0, 7.75, 16.8, (0.0, 20.0, 35.0), "FDG+/SSTR+"),
    ("C", 15.0, 2.25, 16.8, (20.0, 25.0, 0.0), "FDG-/SSTR+"),
    ("D", 10.0, 20.0, 5.4, (-22.0, -5.0, 20.0), "hot FDG, borderline SSTR-"),
)


def _gaussian_kernel_1d(sigma_vox: float) -> np.ndarray:
    """Return a normalized 1D Gaussian kernel."""
    radius = max(1, int(np.ceil(4.0 * sigma_vox)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (x / sigma_vox) ** 2)
    kernel /= np.sum(kernel)
    return kernel


def gaussian_blur_3d(vol: np.ndarray, fwhm_mm: float = BLUR_FWHM_MM, voxel_size_mm: float = VOXEL_SIZE_MM) -> np.ndarray:
    """Apply isotropic 3D Gaussian blur (pure NumPy separable convolution, zero-padded)."""
    sigma_mm = fwhm_mm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    sigma_vox = sigma_mm / voxel_size_mm
    if sigma_vox <= 0.0:
        return np.asarray(vol, dtype=np.float64).copy()

    kernel = _gaussian_kernel_1d(sigma_vox)
    radius = len(kernel) // 2
    out = np.asarray(vol, dtype=np.float64)

    for axis in range(3):
        padded = np.pad(out, [(radius, radius) if i == axis else (0, 0) for i in range(3)], mode="constant")
        n = out.shape[axis]
        acc = np.zeros_like(out)
        for k_idx, weight in enumerate(kernel):
            slc = [slice(None)] * 3
            slc[axis] = slice(k_idx, k_idx + n)
            acc += weight * padded[tuple(slc)]
        out = acc
    return out


def build_phantom_masks(
    shape: tuple[int, int, int] = PHANTOM_SHAPE,
    voxel_size_mm: float = VOXEL_SIZE_MM,
) -> dict[str, np.ndarray]:
    """Build boolean masks for liver, liver reference sphere, and lesions A-D."""
    center_mm = np.array(shape, dtype=np.float64) * 0.5 * voxel_size_mm
    zz, yy, xx = np.ogrid[: shape[0], : shape[1], : shape[2]]
    z_mm = zz * voxel_size_mm - center_mm[0]
    y_mm = yy * voxel_size_mm - center_mm[1]
    x_mm = xx * voxel_size_mm - center_mm[2]

    rz, ry, rx = LIVER_SEMI_AXES_MM
    liver_mask = ((z_mm / rz) ** 2 + (y_mm / ry) ** 2 + (x_mm / rx) ** 2) <= 1.0

    def sphere_mask(offset_zyx: tuple[float, float, float], diameter_mm: float) -> np.ndarray:
        dz, dy, dx = offset_zyx
        r_mm = 0.5 * diameter_mm
        return ((z_mm - dz) ** 2 + (y_mm - dy) ** 2 + (x_mm - dx) ** 2) <= (r_mm ** 2)

    masks: dict[str, np.ndarray] = {
        "liver": liver_mask,
        "liver_ref": sphere_mask(LIVER_REF_CENTER_OFFSET_MM, LIVER_REF_DIAMETER_MM),
    }
    for name, dia_mm, _, _, offset_zyx, _ in LESION_SPECS:
        masks[name] = sphere_mask(offset_zyx, dia_mm)
    return masks


def build_true_suv_volumes(
    masks: dict[str, np.ndarray] | None = None,
    blur_fwhm_mm: float = BLUR_FWHM_MM,
    voxel_size_mm: float = VOXEL_SIZE_MM,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Generate blurred, noise-free FDG and TATE true SUV volumes and their masks."""
    if masks is None:
        masks = build_phantom_masks(PHANTOM_SHAPE, voxel_size_mm=voxel_size_mm)

    fdg_raw = np.zeros(PHANTOM_SHAPE, dtype=np.float64)
    tate_raw = np.zeros(PHANTOM_SHAPE, dtype=np.float64)

    liver_mask = masks["liver"]
    fdg_raw[liver_mask] = LIVER_SUV_FDG
    tate_raw[liver_mask] = LIVER_SUV_TATE

    for name, _, suv_fdg, suv_tate, _, _ in LESION_SPECS:
        m = masks[name]
        fdg_raw[m] = suv_fdg
        tate_raw[m] = suv_tate

    fdg_true_suv = gaussian_blur_3d(fdg_raw, fwhm_mm=blur_fwhm_mm, voxel_size_mm=voxel_size_mm)
    tate_true_suv = gaussian_blur_3d(tate_raw, fwhm_mm=blur_fwhm_mm, voxel_size_mm=voxel_size_mm)
    return fdg_true_suv, tate_true_suv, masks


def add_poisson_like_gaussian_noise(
    signal: np.ndarray,
    liver_ref_mask: np.ndarray,
    target_liver_cov: float,
    rng: np.random.Generator,
    reference_liver_signal: float | None = None,
) -> np.ndarray:
    """Add Gaussian noise with SD proportional to sqrt(signal), scaled to target liver CoV."""
    sig = np.asarray(signal, dtype=np.float64)
    liver_mean = float(np.mean(sig[liver_ref_mask])) if reference_liver_signal is None else float(reference_liver_signal)
    if liver_mean <= 0.0 or target_liver_cov <= 0.0:
        return sig.copy()

    # SD = k * sqrt(sig), so CoV at liver_mean is k / sqrt(liver_mean) => k = CoV * sqrt(liver_mean).
    k = float(target_liver_cov) * np.sqrt(liver_mean)
    sd = k * np.sqrt(np.maximum(sig, 0.0))
    return sig + rng.normal(0.0, 1.0, size=sig.shape) * sd


def simulate_volumes(
    fdg_true_suv: np.ndarray,
    tate_true_suv: np.ndarray,
    masks: dict[str, np.ndarray],
    delay_h: float = 4.2,
    dose_f_mbq_per_kg: float = 0.5,
    g: float = 1.0,
    shift_mm: float = 0.0,
    shift_axis: int = 2,
    noise_enabled: bool = True,
    seed: int = DEFAULT_RANDOM_SEED,
) -> dict[str, np.ndarray]:
    """Run full forward + correction simulation and return SUV volumes.

    Returns dict with keys:
      'tate_truth_suv', 'fdg_suv', 'mixed_suv', 'corrected_suv', 'error_suv',
      'dt_min', 'r'.
    """
    fdg_true_bq = fdg_suv_to_bq_per_ml(fdg_true_suv, dose_f_mbq_per_kg=dose_f_mbq_per_kg)
    tate_true_bq = tate_suv_to_bq_per_ml(tate_true_suv)
    mixed_true_bq = mix_images(tate_true_bq, fdg_true_bq, delay_h=delay_h, g=g)

    if noise_enabled:
        rng = np.random.default_rng(seed)
        # Reference FDG liver signal at 0.5 MBq/kg so 0.25 MBq/kg naturally scales CoV by sqrt(2).
        fdg_ref_05_bq = fdg_suv_to_bq_per_ml(float(np.mean(fdg_true_suv[masks["liver_ref"]])), dose_f_mbq_per_kg=0.5)
        fdg_meas_bq = add_poisson_like_gaussian_noise(
            fdg_true_bq,
            masks["liver_ref"],
            target_liver_cov=0.13,
            rng=rng,
            reference_liver_signal=fdg_ref_05_bq,
        )
        mixed_meas_bq = add_poisson_like_gaussian_noise(
            mixed_true_bq,
            masks["liver_ref"],
            target_liver_cov=0.10,
            rng=rng,
        )
    else:
        fdg_meas_bq = fdg_true_bq
        mixed_meas_bq = mixed_true_bq

    corrected_bq = correct_image(
        mixed_meas_bq,
        fdg_meas_bq,
        delay_h=delay_h,
        shift_mm=shift_mm,
        voxel_size_mm=VOXEL_SIZE_MM,
        shift_axis=shift_axis,
    )

    tate_truth_suv_out = np.asarray(tate_true_suv, dtype=np.float64)
    fdg_meas_suv = fdg_meas_bq / (float(dose_f_mbq_per_kg) * 1000.0 * float(decay_factor(FDG_UPTAKE_MIN)))
    mixed_suv = bq_per_ml_to_tate_suv(mixed_meas_bq)
    corrected_suv = bq_per_ml_to_tate_suv(corrected_bq)
    error_suv = corrected_suv - tate_truth_suv_out

    return {
        "tate_truth_suv": tate_truth_suv_out,
        "fdg_suv": fdg_meas_suv,
        "mixed_suv": mixed_suv,
        "corrected_suv": corrected_suv,
        "error_suv": error_suv,
        "dt_min": scan_start_delta_min(delay_h),
        "r": residual_fraction(delay_h),
    }


def compute_lesion_metrics(
    sim: dict[str, np.ndarray],
    masks: dict[str, np.ndarray],
) -> list[dict[str, object]]:
    """Compute per-lesion SUVmean, % error, TLR, and positive/negative calls (TLR > 1.0)."""
    ref_mask = masks["liver_ref"]
    tate_truth = sim["tate_truth_suv"]
    mixed = sim["mixed_suv"]
    corrected = sim["corrected_suv"]

    ref_truth = float(np.mean(tate_truth[ref_mask]))
    ref_mixed = float(np.mean(mixed[ref_mask]))
    ref_corr = float(np.mean(corrected[ref_mask]))

    rows: list[dict[str, object]] = []
    for name, dia_mm, _, _, _, profile in LESION_SPECS:
        m = masks[name]
        true_mean = float(np.mean(tate_truth[m]))
        mixed_mean = float(np.mean(mixed[m]))
        corr_mean = float(np.mean(corrected[m]))

        mixed_pct_err = 100.0 * (mixed_mean - true_mean) / true_mean if true_mean != 0.0 else 0.0
        corr_pct_err = 100.0 * (corr_mean - true_mean) / true_mean if true_mean != 0.0 else 0.0

        true_tlr = true_mean / ref_truth if ref_truth != 0.0 else 0.0
        mixed_tlr = mixed_mean / ref_mixed if ref_mixed != 0.0 else 0.0
        corr_tlr = corr_mean / ref_corr if ref_corr != 0.0 else 0.0

        true_pos = true_tlr > 1.0
        mixed_pos = mixed_tlr > 1.0
        corr_pos = corr_tlr > 1.0

        rows.append(
            {
                "lesion": name,
                "diameter_mm": dia_mm,
                "profile": profile,
                "true_suvmean": true_mean,
                "mixed_suvmean": mixed_mean,
                "corrected_suvmean": corr_mean,
                "mixed_pct_err": mixed_pct_err,
                "corrected_pct_err": corr_pct_err,
                "true_tlr": true_tlr,
                "mixed_tlr": mixed_tlr,
                "corrected_tlr": corr_tlr,
                "true_call": "Positive" if true_pos else "Negative",
                "mixed_call": "Positive" if mixed_pos else "Negative",
                "corrected_call": "Positive" if corr_pos else "Negative",
                "mixed_mismatch": mixed_pos != true_pos,
                "corrected_mismatch": corr_pos != true_pos,
            }
        )
    return rows


def compute_delay_sweep_errors(
    fdg_true_suv: np.ndarray,
    tate_true_suv: np.ndarray,
    masks: dict[str, np.ndarray],
    dose_f_mbq_per_kg: float = 0.5,
    g: float = 1.0,
    shift_mm: float = 0.0,
    shift_axis: int = 2,
    delays_h: np.ndarray | None = None,
) -> dict[str, object]:
    """Compute noise-free lesion SUVmean error (SUV units) vs delay for uncorrected and corrected images."""
    if delays_h is None:
        delays_h = np.linspace(1.0, 4.2, 17)

    fdg_true_bq = fdg_suv_to_bq_per_ml(fdg_true_suv, dose_f_mbq_per_kg=dose_f_mbq_per_kg)
    tate_true_bq = tate_suv_to_bq_per_ml(tate_true_suv)
    fdg_shifted_bq = (
        shift_array_1d(fdg_true_bq, shift_voxels=shift_mm / VOXEL_SIZE_MM, axis=shift_axis)
        if shift_mm != 0.0
        else fdg_true_bq
    )

    lesion_names = [spec[0] for spec in LESION_SPECS]
    uncorrected: dict[str, list[float]] = {name: [] for name in lesion_names}
    corrected: dict[str, list[float]] = {name: [] for name in lesion_names}

    # Precompute lesion means on blurred true images and shifted FDG image.
    tate_means = {name: float(np.mean(tate_true_suv[masks[name]])) for name in lesion_names}
    fdg_true_means_bq = {name: float(np.mean(fdg_true_bq[masks[name]])) for name in lesion_names}
    fdg_shift_means_bq = {name: float(np.mean(fdg_shifted_bq[masks[name]])) for name in lesion_names}

    tate_scale = TATE_DOSE_MBQ_PER_KG * 1000.0 * float(decay_factor(TATE_UPTAKE_MIN))

    for d_h in delays_h:
        r = residual_fraction(float(d_h))
        for name in lesion_names:
            mixed_err_suv = (r * float(g) * fdg_true_means_bq[name]) / tate_scale
            corr_err_suv = (r * (float(g) * fdg_true_means_bq[name] - fdg_shift_means_bq[name])) / tate_scale
            uncorrected[name].append(mixed_err_suv)
            corrected[name].append(corr_err_suv)

    return {
        "delays_h": [float(d) for d in delays_h],
        "uncorrected": uncorrected,
        "corrected": corrected,
    }
