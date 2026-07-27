"""
CryoLunar AI — Shared Utilities
================================
Common helpers: config loading, logging, geo helpers, synthetic data
generators for testing when real DFSAR/OHRC data is unavailable.
"""

import os
import logging
import yaml
import numpy as np
from pathlib import Path
from typing import Dict, Tuple, Optional, Any
from datetime import datetime


# ── CONFIG ────────────────────────────────────────────────────────────────────

def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    """Load YAML configuration file."""
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg


def get_config_value(cfg: Dict, *keys, default=None):
    """Safely retrieve nested config value."""
    val = cfg
    for k in keys:
        if not isinstance(val, dict):
            return default
        val = val.get(k, default)
    return val


# ── LOGGING ───────────────────────────────────────────────────────────────────

def setup_logger(name: str, log_file: Optional[str] = None,
                 level: str = "INFO") -> logging.Logger:
    """Configure and return a named logger."""
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    fmt = logging.Formatter(
        "[%(asctime)s] %(levelname)s — %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # Console handler
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File handler
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        fh = logging.FileHandler(log_file)
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger


# ── DIRECTORY HELPERS ─────────────────────────────────────────────────────────

def ensure_dirs(*dirs):
    """Create directories if they don't exist."""
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)


def timestamp_str() -> str:
    """Return a compact timestamp string for filenames."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


# ── SYNTHETIC DATA GENERATORS ─────────────────────────────────────────────────
# Used when real Chandrayaan-2 data is unavailable (development / testing).

def generate_synthetic_dfsar(height: int = 512, width: int = 512,
                              seed: int = 42) -> Dict[str, np.ndarray]:
    """
    Generate realistic synthetic DFSAR data for the lunar south pole.

    Simulates:
    - L-band & S-band backscatter with PSR (Permanently Shadowed Regions)
    - Elevated CPR zones mimicking subsurface ice scattering
    - Surface roughness proxy
    - Incidence angle map

    Returns
    -------
    dict with keys: l_band, s_band, cpr, roughness, incidence_angle
    """
    rng = np.random.default_rng(seed)
    height = max(height, 4)
    width  = max(width,  4)

    # Base terrain backscatter (low sigma0 for lunar regolith)
    l_band = rng.normal(-18, 3, (height, width)).astype(np.float32)
    s_band = rng.normal(-20, 3, (height, width)).astype(np.float32)

    # Inject ice anomaly clusters (simulate PSR deposits)
    ice_centers = [
        (128, 128, 60, 8),    # (cy, cx, radius_px, intensity_dB)
        (350, 200, 40, 10),
        (420, 380, 50, 7),
        (80, 400, 35, 9),
    ]
    for cy, cx, r, intensity in ice_centers:
        y, x = np.ogrid[:height, :width]
        mask = (y - cy) ** 2 + (x - cx) ** 2 <= r ** 2
        l_band[mask] += intensity + rng.normal(0, 1, mask.sum())
        s_band[mask] += intensity * 0.8 + rng.normal(0, 1, mask.sum())

    # CPR = circular polarisation ratio (high CPR → ice candidate)
    cpr = np.clip(s_band / (l_band + 1e-6) + rng.normal(0, 0.1, (height, width)),
                  0, 5).astype(np.float32)
    # Boost CPR in ice zones
    for cy, cx, r, _ in ice_centers:
        y, x = np.ogrid[:height, :width]
        mask = (y - cy) ** 2 + (x - cx) ** 2 <= r ** 2
        cpr[mask] = np.clip(cpr[mask] + 1.5, 0, 5)

    # Surface roughness (stdev proxy)
    roughness = np.abs(rng.normal(0.3, 0.1, (height, width))).astype(np.float32)

    # Incidence angle (varies across swath)
    inc_angle = np.linspace(25, 55, width, dtype=np.float32)
    incidence_angle = np.tile(inc_angle, (height, 1))

    return {
        "l_band": l_band,
        "s_band": s_band,
        "cpr": cpr,
        "roughness": roughness,
        "incidence_angle": incidence_angle,
    }


def generate_synthetic_ohrc(height: int = 512, width: int = 512,
                             seed: int = 42) -> Dict[str, np.ndarray]:
    """
    Generate synthetic OHRC optical imagery for lunar south pole.

    Simulates:
    - Panchromatic reflectance (0–1 normalised)
    - Shadow mask (PSR regions = dark)
    - Slope map from DEM
    - Aspect map
    """
    rng = np.random.default_rng(seed + 1)

    # Guard: minimum useful scene size
    height = max(height, 4)
    width  = max(width,  4)

    # Base reflectance (lunar regolith ~0.07–0.12 albedo)
    reflectance = np.clip(rng.normal(0.09, 0.02, (height, width)), 0, 1
                          ).astype(np.float32)

    # PSR shadow regions — scale centres to scene size
    shadow_mask = np.zeros((height, width), dtype=np.float32)
    # Define PSR zones as fractions of scene size so they always fit
    psr_regions_frac = [
        (0.25, 0.25, 0.14),   # (cy_frac, cx_frac, r_frac)
        (0.68, 0.39, 0.09),
        (0.82, 0.74, 0.11),
    ]
    for cy_f, cx_f, r_f in psr_regions_frac:
        cy = int(cy_f * height)
        cx = int(cx_f * width)
        r  = max(2, int(r_f * min(height, width)))
        y, x = np.ogrid[:height, :width]
        mask = (y - cy) ** 2 + (x - cx) ** 2 <= r ** 2
        n = int(mask.sum())
        if n > 0:
            shadow_mask[mask] = 1.0
            reflectance[mask] = np.clip(
                rng.normal(0.02, 0.005, n), 0, 0.05)

    # Synthetic DEM → slope / aspect
    from scipy.ndimage import gaussian_filter
    dem = rng.normal(0, 300, (height, width)).astype(np.float32)
    sigma = max(1, min(8, min(height, width) // 8))
    dem   = gaussian_filter(dem, sigma=sigma)

    if dem.size >= 4:
        gy, gx = np.gradient(dem, 30.0)
        slope  = np.degrees(
            np.arctan(np.sqrt(gx**2 + gy**2))).astype(np.float32)
        aspect = np.degrees(np.arctan2(-gx, gy)).astype(np.float32)
    else:
        slope  = np.zeros((height, width), dtype=np.float32)
        aspect = np.zeros((height, width), dtype=np.float32)

    return {
        "reflectance": reflectance,
        "shadow_mask": shadow_mask,
        "slope":       slope,
        "aspect":      aspect,
        "dem":         dem,
    }


def generate_synthetic_labels(height: int = 512, width: int = 512,
                               ice_centers=None) -> np.ndarray:
    """
    Generate pixel-wise ground truth labels.

    Classes
    -------
    0 — No ice
    1 — Possible ice (moderate confidence)
    2 — Probable ice (high confidence)
    """
    if ice_centers is None:
        ice_centers = [
            (128, 128, 60, 2),   # (cy, cx, r_outer, label)
            (350, 200, 40, 2),
            (420, 380, 50, 2),
            (80, 400, 35, 1),    # Possible-only zone
        ]

    labels = np.zeros((height, width), dtype=np.int64)
    for cy, cx, r, lbl in ice_centers:
        y, x = np.ogrid[:height, :width]
        # Inner core = probable ice (label = lbl)
        core = (y - cy) ** 2 + (x - cx) ** 2 <= (r * 0.6) ** 2
        # Outer ring = possible ice (label = lbl - 1 or 1)
        ring = ((y - cy) ** 2 + (x - cx) ** 2 <= r ** 2) & ~core
        labels[core] = lbl
        labels[ring] = max(1, lbl - 1)

    return labels


# ── GEO HELPERS ──────────────────────────────────────────────────────────────

def pixel_to_latlon(row: int, col: int, transform) -> Tuple[float, float]:
    """Convert pixel (row, col) to (lat, lon) using an affine transform."""
    lon = transform.c + col * transform.a
    lat = transform.f + row * transform.e
    return lat, lon


def latlon_to_pixel(lat: float, lon: float, transform) -> Tuple[int, int]:
    """Convert (lat, lon) to pixel (row, col)."""
    col = int((lon - transform.c) / transform.a)
    row = int((lat - transform.f) / transform.e)
    return row, col


def compute_slope_from_dem(dem: np.ndarray,
                            resolution_m: float = 30.0) -> np.ndarray:
    """Compute slope in degrees from a DEM array."""
    if dem.size < 4:
        return np.zeros_like(dem, dtype=np.float32)
    gy, gx = np.gradient(dem, resolution_m)
    slope = np.degrees(np.arctan(np.sqrt(gx ** 2 + gy ** 2)))
    return slope.astype(np.float32)


def haversine_distance_m(lat1: float, lon1: float,
                          lat2: float, lon2: float) -> float:
    """Haversine distance in metres (lunar radius = 1737.4 km)."""
    R = 1_737_400.0  # metres
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


# ── NORMALIZATION ─────────────────────────────────────────────────────────────

def min_max_normalize(arr: np.ndarray,
                      eps: float = 1e-8) -> np.ndarray:
    """Min-max normalise array to [0, 1]."""
    mn, mx = arr.min(), arr.max()
    return ((arr - mn) / (mx - mn + eps)).astype(np.float32)


def zscore_normalize(arr: np.ndarray,
                     eps: float = 1e-8) -> np.ndarray:
    """Z-score normalise array."""
    return ((arr - arr.mean()) / (arr.std() + eps)).astype(np.float32)


# ── PATCH UTILITIES ──────────────────────────────────────────────────────────

def extract_patches(image: np.ndarray, patch_size: int,
                    stride: int) -> Tuple[np.ndarray, list]:
    """
    Extract overlapping patches from a 2D or 3D image.

    Returns
    -------
    patches : np.ndarray, shape (N, C, patch_size, patch_size)
    positions : list of (row, col) top-left corners
    """
    if image.ndim == 2:
        image = image[np.newaxis]   # (1, H, W)
    C, H, W = image.shape
    patches, positions = [], []
    for r in range(0, H - patch_size + 1, stride):
        for c in range(0, W - patch_size + 1, stride):
            patch = image[:, r:r + patch_size, c:c + patch_size]
            patches.append(patch)
            positions.append((r, c))
    return np.stack(patches), positions


def stitch_patches(patches: np.ndarray, positions: list,
                   full_shape: Tuple[int, int],
                   patch_size: int) -> np.ndarray:
    """
    Stitch probability patches back into a full map (averaged overlap).
    """
    H, W = full_shape
    output = np.zeros((H, W), dtype=np.float32)
    count = np.zeros((H, W), dtype=np.float32)
    for patch, (r, c) in zip(patches, positions):
        output[r:r + patch_size, c:c + patch_size] += patch
        count[r:r + patch_size, c:c + patch_size] += 1.0
    count = np.maximum(count, 1.0)
    return (output / count).astype(np.float32)
