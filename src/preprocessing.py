"""
CryoLunar AI — Preprocessing Module
======================================
Radiometric calibration, Lee speckle filter, SAR–optical co-registration,
shadow mask generation, and DEM terrain correction.

SAR pipeline follows ESA SNAP conventions where possible so outputs are
interchangeable with SNAP-processed products.
"""

import numpy as np
import logging
from typing import Dict, Optional, Tuple, Any
from scipy.ndimage import (
    uniform_filter,
    generic_filter,
    gaussian_filter,
    map_coordinates,
)
from scipy.signal import correlate2d

from src.utils import setup_logger, zscore_normalize, min_max_normalize

log = setup_logger("preprocessing")


# ── RADIOMETRIC CALIBRATION ───────────────────────────────────────────────────

def radiometric_calibration(
    raw_dn: np.ndarray,
    cal_factor: float = 1.0,
    incidence_angle: Optional[np.ndarray] = None,
    apply_sigma_nought: bool = True,
) -> np.ndarray:
    """
    Convert raw DFSAR digital numbers to calibrated sigma-nought (σ°).

    σ° = (DN² × cal_factor) / sin(θ)

    Parameters
    ----------
    raw_dn       : (H, W) raw backscatter digital numbers
    cal_factor   : radiometric calibration constant from DFSAR product header
    incidence_angle : (H, W) per-pixel incidence angle in degrees
    apply_sigma_nought : if True, normalise by incidence angle

    Returns
    -------
    sigma0_db : (H, W) sigma-nought in dB
    """
    # Power = DN² × cal_factor
    power = (raw_dn.astype(np.float64) ** 2) * cal_factor

    if apply_sigma_nought and incidence_angle is not None:
        theta_rad = np.radians(incidence_angle.astype(np.float64))
        sin_theta = np.sin(theta_rad)
        sin_theta = np.where(sin_theta < 1e-6, 1e-6, sin_theta)
        power = power / sin_theta

    # Convert to dB
    power = np.where(power <= 0, 1e-10, power)
    sigma0_db = 10.0 * np.log10(power)
    log.debug("Radiometric calibration complete — σ° range: %.2f to %.2f dB",
              sigma0_db.min(), sigma0_db.max())
    return sigma0_db.astype(np.float32)


# ── LEE SPECKLE FILTER ────────────────────────────────────────────────────────

def lee_speckle_filter(
    image: np.ndarray,
    window_size: int = 7,
    num_looks: int = 4,
) -> np.ndarray:
    """
    Lee adaptive speckle filter for SAR imagery.

    W = 1 - (ENL × var_speckle) / var_local
    filtered = mean + W × (pixel - mean)

    Parameters
    ----------
    image       : (H, W) SAR amplitude or dB image
    window_size : local filter window size (odd)
    num_looks   : number of looks (ENL)

    Returns
    -------
    filtered : (H, W) speckle-suppressed image
    """
    if window_size % 2 == 0:
        window_size += 1

    img = image.astype(np.float64)
    # Local statistics
    local_mean = uniform_filter(img, size=window_size)
    local_mean_sq = uniform_filter(img ** 2, size=window_size)
    local_var = local_mean_sq - local_mean ** 2
    local_var = np.maximum(local_var, 1e-10)

    # Speckle variance
    speckle_var = 1.0 / num_looks  # var(s) = 1/ENL for fully-developed speckle

    # Lee weight
    W = np.clip(1.0 - (speckle_var / (local_var / (local_mean ** 2 + 1e-10))), 0, 1)

    filtered = local_mean + W * (img - local_mean)
    log.debug("Lee filter applied — window=%d, num_looks=%d", window_size, num_looks)
    return filtered.astype(np.float32)


def boxcar_filter(image: np.ndarray, window_size: int = 5) -> np.ndarray:
    """Simple boxcar (mean) filter — fastest speckle reduction baseline."""
    return uniform_filter(image.astype(np.float64), size=window_size).astype(np.float32)


# ── SAR–OPTICAL CO-REGISTRATION ───────────────────────────────────────────────

def coregister_sar_optical(
    sar: np.ndarray,
    optical: np.ndarray,
    method: str = "cross_correlation",
    max_shift_pixels: int = 50,
) -> Tuple[np.ndarray, Tuple[int, int]]:
    """
    Co-register SAR image to optical reference via cross-correlation.

    Parameters
    ----------
    sar     : (H, W) SAR image (to be shifted)
    optical : (H, W) optical reference image
    method  : 'cross_correlation' (only method currently implemented)
    max_shift_pixels : maximum expected pixel shift

    Returns
    -------
    sar_coregistered : (H, W) shifted SAR image
    (dy, dx)         : applied pixel shift
    """
    if method != "cross_correlation":
        log.warning("Only cross_correlation supported; using that.")

    # Resize SAR to match optical if shapes differ
    if sar.shape != optical.shape:
        sar = _resize_array(sar, optical.shape)

    # Crop central region for correlation (avoid edge effects)
    h, w = sar.shape
    crop = min(128, h // 4, w // 4)
    s_crop = sar[crop:-crop, crop:-crop]
    o_crop = optical[crop:-crop, crop:-crop]

    # Normalise crops
    s_n = (s_crop - s_crop.mean()) / (s_crop.std() + 1e-8)
    o_n = (o_crop - o_crop.mean()) / (o_crop.std() + 1e-8)

    # Cross-correlation
    corr = correlate2d(s_n, o_n, mode="same")
    peak = np.unravel_index(np.argmax(corr), corr.shape)
    cy, cx = corr.shape[0] // 2, corr.shape[1] // 2
    dy = int(np.clip(peak[0] - cy, -max_shift_pixels, max_shift_pixels))
    dx = int(np.clip(peak[1] - cx, -max_shift_pixels, max_shift_pixels))

    # Apply shift via affine remap
    sar_shifted = _apply_shift(sar, dy, dx)
    log.info("Co-registration: shift = (dy=%d, dx=%d) pixels", dy, dx)
    return sar_shifted, (dy, dx)


def _apply_shift(image: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Shift image by (dy, dx) pixels using bilinear interpolation."""
    h, w = image.shape
    ys = np.arange(h) - dy
    xs = np.arange(w) - dx
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    shifted = map_coordinates(image, [yy, xx], order=1, mode="nearest")
    return shifted.astype(np.float32)


def _resize_array(arr: np.ndarray, target_shape: Tuple[int, int]) -> np.ndarray:
    """Resize array to target shape via affine mapping."""
    h_src, w_src = arr.shape
    h_tgt, w_tgt = target_shape
    ys = np.linspace(0, h_src - 1, h_tgt)
    xs = np.linspace(0, w_src - 1, w_tgt)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    return map_coordinates(arr, [yy, xx], order=1, mode="nearest").astype(np.float32)


# ── SHADOW MASK ───────────────────────────────────────────────────────────────

def compute_shadow_mask(
    reflectance: np.ndarray,
    dem: Optional[np.ndarray] = None,
    reflectance_threshold: float = 0.05,
    apply_topographic: bool = True,
    sun_elevation_deg: float = 1.5,
    sun_azimuth_deg: float = 90.0,
    dem_resolution_m: float = 30.0,
) -> np.ndarray:
    """
    Generate a binary shadow mask for lunar imagery.

    1. Photometric shadow: pixels below reflectance threshold (PSR proxy)
    2. Topographic shadow: DEM-based cast-shadow calculation (optional)

    Parameters
    ----------
    reflectance        : (H, W) normalised OHRC reflectance [0, 1]
    dem                : (H, W) elevation in metres (LOLA)
    reflectance_threshold : pixels below this are shadowed
    apply_topographic  : if True, compute topographic shadow from DEM + sun geometry
    sun_elevation_deg  : sun elevation at observation epoch (near-zero for south pole)
    sun_azimuth_deg    : sun azimuth in degrees
    dem_resolution_m   : DEM pixel spacing in metres

    Returns
    -------
    shadow_mask : (H, W) float32, 1.0 = shadowed, 0.0 = lit
    """
    # Photometric shadow (PSR proxy from OHRC)
    photo_shadow = (reflectance < reflectance_threshold).astype(np.float32)

    if not apply_topographic or dem is None:
        return photo_shadow

    # Topographic shadow via ray casting (simplified)
    topo_shadow = _topographic_shadow(dem, sun_elevation_deg,
                                      sun_azimuth_deg, dem_resolution_m)

    # Union of both shadow types
    combined = np.clip(photo_shadow + topo_shadow, 0, 1).astype(np.float32)
    log.debug("Shadow mask — photometric: %.1f%% | topo: %.1f%% | combined: %.1f%%",
              100 * photo_shadow.mean(),
              100 * topo_shadow.mean(),
              100 * combined.mean())
    return combined


def _topographic_shadow(dem: np.ndarray,
                         sun_elev: float,
                         sun_az: float,
                         res_m: float) -> np.ndarray:
    """
    Simplified topographic shadow mask using gradient-based horizon check.
    For production, replace with a full ray-march implementation.
    """
    az_rad = np.radians(sun_az)
    el_rad = np.radians(sun_elev)

    # Direction vector components (normalised)
    dx = np.sin(az_rad)
    dy = np.cos(az_rad)

    # Slope in sun direction
    gy, gx = np.gradient(dem, res_m)
    slope_in_sun_dir = gy * dy + gx * dx

    # Pixels where terrain rises faster than sun elevation are shadowed
    tan_sun = np.tan(el_rad) if el_rad > 0 else 0.02
    shadow = (slope_in_sun_dir > tan_sun).astype(np.float32)

    # Smooth shadow boundary
    shadow = gaussian_filter(shadow, sigma=1.5)
    return (shadow > 0.5).astype(np.float32)


# ── SURFACE ROUGHNESS INDEX ───────────────────────────────────────────────────

def compute_roughness_index(
    dem: np.ndarray,
    method: str = "stdev",
    window_size: int = 5,
) -> np.ndarray:
    """
    Compute surface roughness from DEM.

    Methods
    -------
    stdev    : local standard deviation (most common)
    TRI      : Terrain Ruggedness Index (Riley et al., 1999)
    ruggedness : variance-of-gradient measure

    Returns
    -------
    roughness : (H, W) float32
    """
    dem = dem.astype(np.float64)
    if method == "stdev":
        mean_ = uniform_filter(dem, size=window_size)
        mean_sq = uniform_filter(dem ** 2, size=window_size)
        roughness = np.sqrt(np.maximum(mean_sq - mean_ ** 2, 0))

    elif method == "TRI":
        # TRI: square root of sum of squared differences to 8-neighbours
        from scipy.ndimage import convolve
        kernel = np.array([[1, 1, 1], [1, -8, 1], [1, 1, 1]])
        diff = convolve(dem, kernel)
        roughness = np.abs(diff)

    elif method == "ruggedness":
        gy, gx = np.gradient(dem)
        roughness = gaussian_filter(np.sqrt(gx ** 2 + gy ** 2), sigma=window_size // 2)

    else:
        raise ValueError(f"Unknown roughness method: {method}")

    return min_max_normalize(roughness.astype(np.float32))


# ── DEM TERRAIN CORRECTION ────────────────────────────────────────────────────

def dem_terrain_correction(
    sar_image: np.ndarray,
    dem: np.ndarray,
    incidence_angle: Optional[np.ndarray] = None,
    dem_resolution_m: float = 30.0,
) -> np.ndarray:
    """
    Apply terrain-induced radiometric correction to SAR image.

    Corrects for local slope effects on backscatter using the
    differential scattering area normalisation.

    σ°_corrected = σ° × cos(local_incidence) / cos(reference_incidence)
    """
    gy, gx = np.gradient(dem, dem_resolution_m)
    local_slope = np.arctan(np.sqrt(gx ** 2 + gy ** 2))

    if incidence_angle is not None:
        ref_inc = np.radians(incidence_angle)
        local_inc = ref_inc - local_slope
    else:
        local_inc = np.full_like(local_slope, np.radians(35.0))
        ref_inc = local_inc.copy()

    # Correction factor in linear domain
    cos_local = np.cos(np.clip(local_inc, 0, np.radians(80)))
    cos_ref = np.cos(ref_inc)
    cos_local = np.where(cos_local < 1e-4, 1e-4, cos_local)
    cos_ref = np.where(cos_ref < 1e-4, 1e-4, cos_ref)

    correction_factor = cos_ref / cos_local

    # Convert SAR from dB to linear, apply correction, convert back
    sar_linear = 10.0 ** (sar_image / 10.0)
    sar_corrected = sar_linear * correction_factor
    sar_corrected_db = 10.0 * np.log10(np.maximum(sar_corrected, 1e-10))

    log.debug("DEM terrain correction applied.")
    return sar_corrected_db.astype(np.float32)


# ── FULL PREPROCESSING PIPELINE ───────────────────────────────────────────────

class Preprocessor:
    """
    End-to-end preprocessing orchestrator.

    Usage
    -----
    >>> prep = Preprocessor(config)
    >>> processed = prep.run(raw_data)
    """

    def __init__(self, config: Dict[str, Any]):
        self.cfg = config
        self.pp_cfg = config.get("preprocessing", {})
        log.info("Preprocessor initialised.")

    def run(self, raw_data: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """
        Execute full preprocessing pipeline.

        Parameters
        ----------
        raw_data : dict from DataIngestion.load_all()

        Returns
        -------
        processed : dict with all fields preprocessed
        """
        processed = dict(raw_data)
        incidence = raw_data.get("incidence_angle")
        dem = raw_data.get("dem")

        # 1. Radiometric calibration for SAR bands
        log.info("Step 1/6 — Radiometric calibration …")
        cal_cfg = self.pp_cfg.get("radiometric_calibration", {})
        apply_cal = cal_cfg.get("apply", True)
        for band in ["l_band", "s_band"]:
            if band in processed and apply_cal:
                processed[band] = radiometric_calibration(
                    processed[band],
                    incidence_angle=incidence,
                    apply_sigma_nought=cal_cfg.get("sigma_nought", True),
                )

        # 2. Speckle filtering
        log.info("Step 2/6 — Speckle filtering …")
        sp_cfg = self.pp_cfg.get("speckle_filter", {})
        filt_type = sp_cfg.get("type", "lee")
        wsize = sp_cfg.get("window_size", 7)
        num_looks = sp_cfg.get("num_looks", 4)
        for band in ["l_band", "s_band"]:
            if band in processed:
                if filt_type == "lee":
                    processed[band] = lee_speckle_filter(
                        processed[band], wsize, num_looks)
                else:
                    processed[band] = boxcar_filter(processed[band], wsize)

        # 3. Co-registration (SAR → optical reference)
        log.info("Step 3/6 — Co-registration …")
        cr_cfg = self.pp_cfg.get("coregistration", {})
        if "l_band" in processed and "reflectance" in processed:
            # Normalise both to [0,1] for correlation
            sar_norm = min_max_normalize(processed["l_band"])
            opt_norm = processed["reflectance"]
            # Only coregister if shapes match
            if sar_norm.shape == opt_norm.shape:
                processed["l_band"], shift = coregister_sar_optical(
                    processed["l_band"], opt_norm,
                    max_shift_pixels=cr_cfg.get("max_shift_pixels", 50),
                )
                # Apply same shift to S-band and CPR
                for band in ["s_band", "cpr"]:
                    if band in processed:
                        processed[band] = _apply_shift(
                            processed[band], *shift)

        # 4. Shadow mask
        log.info("Step 4/6 — Shadow mask …")
        sm_cfg = self.pp_cfg.get("shadow_mask", {})
        if "reflectance" in processed:
            processed["shadow_mask"] = compute_shadow_mask(
                processed["reflectance"],
                dem=dem,
                reflectance_threshold=0.05,
                apply_topographic=sm_cfg.get("apply_topographic_shadow", True),
                sun_elevation_deg=sm_cfg.get("solar_elevation_threshold_deg", 2.0),
                dem_resolution_m=30.0,
            )

        # 5. Roughness index
        log.info("Step 5/6 — Roughness index …")
        if dem is not None:
            feat_cfg = self.cfg.get("features", {}).get("roughness", {})
            processed["roughness"] = compute_roughness_index(
                dem,
                method=feat_cfg.get("method", "stdev"),
                window_size=feat_cfg.get("window_size", 5),
            )

        # 6. DEM terrain correction
        log.info("Step 6/6 — DEM terrain correction …")
        tc_cfg = self.pp_cfg.get("dem_correction", {})
        if dem is not None and tc_cfg.get("apply_slope_correction", True):
            for band in ["l_band", "s_band"]:
                if band in processed:
                    processed[band] = dem_terrain_correction(
                        processed[band], dem, incidence)

        log.info("Preprocessing complete.")
        return processed


# ── STANDALONE TEST ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from src.utils import load_config, generate_synthetic_dfsar, generate_synthetic_ohrc

    cfg = load_config("config.yaml")
    raw = {**generate_synthetic_dfsar(256, 256), **generate_synthetic_ohrc(256, 256)}
    raw["labels"] = np.zeros((256, 256), dtype=np.int64)

    prep = Preprocessor(cfg)
    out = prep.run(raw)

    print("\n=== Preprocessor Test ===")
    for k, v in out.items():
        print(f"  {k:25s}: shape={v.shape}  dtype={v.dtype}")
