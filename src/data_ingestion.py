"""
CryoLunar AI — Data Ingestion Module
======================================
Loads Chandrayaan-2 DFSAR products (Y4R + MPCP decomposition)
and NASA LOLA 4 m DEM for the lunar south polar region.

Known data characteristics (from real file inspection)
-------------------------------------------------------
DFSAR Y4R  (evn/odd/hlx/vol):
  - Fill value = 0.0  (background pixels outside swath)
  - Valid range: small positive floats (scattering coefficients)
  - ~65% fill in east tile (circular swath geometry)
  - Use nearest-neighbour downsampling to avoid fill bleed

DFSAR MPCP (cpr/srd/trt):
  - Fill value = 0.0 or NaN
  - CPR valid range: 0.003 – 2.671 (confirmed from real files)
  - SRD valid range: 0.154 – 0.999
  - TRT valid range: 0.003 – 3.299

LOLA DEM:
  - Fill value = -3.40e+38 (very large negative)
  - Valid elevation range: -2641 to +1957 m
  - ~75% fill (DEM only covers part of the polar circle)

Normalisation strategy
----------------------
- Replace fill (abs > 1e6 OR exact 0 where nodata=0) with NaN
- NaN → 0 after normalisation (zero = "no signal" semantically)
- Use nearest-neighbour resampling to avoid fill bleeding into valid data
"""

import os
import numpy as np
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple, Any

from src.utils import (
    load_config, setup_logger, min_max_normalize,
    generate_synthetic_dfsar, generate_synthetic_ohrc,
    generate_synthetic_labels,
)

log = setup_logger("data_ingestion")

try:
    import rasterio
    import rasterio.enums
    from rasterio.windows import Window
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False
    log.warning("rasterio not installed — using synthetic data mode.")


# ── FILL VALUE CONSTANTS ─────────────────────────────────────────────────────
FILL_ABS_THRESHOLD = 1e6     # anything |value| > this is fill
LOLA_FILL_VALUE    = -3.4e38 # LOLA-specific fill
Y4R_FILL_VALUE     = 0.0     # Y4R fill (background outside swath)
MAX_PIXELS_IN_RAM  = 40_000_000  # ~40 MP cap per band before downsampling


# ── SAFE BAND LOADER ─────────────────────────────────────────────────────────

def _load_band_safe(path: str, band_type: str = "generic") -> Optional[np.ndarray]:
    """
    Load a single-band GeoTIFF safely, handling ISRO/LOLA fill values.

    Parameters
    ----------
    path      : full path to GeoTIFF
    band_type : 'y4r', 'mpcp', 'lola', or 'generic'

    Returns
    -------
    2D float32 array with fill replaced by NaN, or None if unreadable.
    """
    try:
        with rasterio.open(path) as src:
            H, W  = src.height, src.width
            total = H * W

            # Downsample if too large for RAM
            if total > MAX_PIXELS_IN_RAM:
                factor = int(np.ceil(np.sqrt(total / MAX_PIXELS_IN_RAM)))
                out_h  = max(4, H // factor)
                out_w  = max(4, W // factor)
                log.info("    Downsampling %dx%d → %dx%d (factor %d)",
                          H, W, out_h, out_w, factor)
                # Use nearest for Y4R/MPCP (avoid averaging fill into signal)
                # Use bilinear for DEM (smoother terrain)
                resample_method = (
                    rasterio.enums.Resampling.bilinear
                    if band_type == "lola"
                    else rasterio.enums.Resampling.nearest
                )
                data = src.read(
                    1,
                    out_shape=(out_h, out_w),
                    resampling=resample_method,
                ).astype(np.float32)
            else:
                data = src.read(1).astype(np.float32)

            # ── Mask fill values ───────────────────────────────────────────

            # 1. Rasterio nodata flag
            nodata = src.nodata
            if nodata is not None:
                data = np.where(data == np.float32(nodata), np.nan, data)

            # 2. Very large magnitude values (LOLA fill = -3.40e38)
            data = np.where(np.abs(data) > FILL_ABS_THRESHOLD, np.nan, data)

            # 3. Band-specific fill detection
            if band_type == "y4r":
                # Y4R background = exactly 0.0; valid data is > 0
                # Only mask 0s if >50% of pixels are zero (confirms fill pattern)
                zero_frac = (data == 0).mean()
                if zero_frac > 0.3:
                    data = np.where(data == 0.0, np.nan, data)
                    log.info("    Y4R: masked %.1f%% zero-fill pixels", zero_frac*100)
            elif band_type == "lola":
                # LOLA: also mask exact -3.40e38 in case abs check missed it
                data = np.where(data < -1e6, np.nan, data)

            # ── Quality report ─────────────────────────────────────────────
            nan_pct = 100 * np.isnan(data).mean()
            valid   = data[~np.isnan(data)]
            v_min   = float(valid.min()) if len(valid) > 0 else np.nan
            v_max   = float(valid.max()) if len(valid) > 0 else np.nan
            log.info("    Loaded %s: shape=%s  fill=%.1f%%  valid_range=[%.3f, %.3f]",
                     os.path.basename(path), data.shape, nan_pct, v_min, v_max)

            if len(valid) == 0:
                log.warning("    %s has no valid pixels — will fill zeros.",
                             os.path.basename(path))

            return data

    except Exception as e:
        log.error("    Failed to load %s: %s", path, e)
        return None


def _safe_normalize(arr: np.ndarray) -> np.ndarray:
    """
    Normalise to [0, 1].
    NaN (fill) → 0.0 (no signal).
    All-NaN or zero-range → zeros.
    """
    arr  = arr.copy().astype(np.float32)
    mask = np.isnan(arr)
    valid = arr[~mask]
    if len(valid) == 0 or (valid.max() - valid.min()) < 1e-8:
        arr[:] = 0.0
        return arr
    mn = valid.min()
    mx = valid.max()
    arr[~mask] = (valid - mn) / (mx - mn)
    arr[mask]  = 0.0       # fill → 0 (background)
    return arr


def _resize_to_target(arr: np.ndarray, target_h: int,
                       target_w: int) -> np.ndarray:
    """Resize 2D array to target shape using bilinear interpolation."""
    if arr.shape == (target_h, target_w):
        return arr
    from scipy.ndimage import map_coordinates
    src_h, src_w = arr.shape
    ys = np.linspace(0, src_h - 1, target_h)
    xs = np.linspace(0, src_w - 1, target_w)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    # Use order=0 (nearest) so NaN fill doesn't bleed into valid pixels
    return map_coordinates(arr, [yy, xx], order=0,
                           mode="constant", cval=np.nan).astype(np.float32)


# ── MAIN CLASS ────────────────────────────────────────────────────────────────

class DataIngestion:
    """
    Loads all sensor data for the CryoLunar AI pipeline.

    Priority: real DFSAR GeoTIFFs → synthetic fallback.
    """

    def __init__(self, config: Dict[str, Any],
                 synthetic: bool = False,
                 height: int = 512, width: int = 512):
        self.cfg       = config
        self.synthetic = synthetic
        self.height    = height
        self.width     = width
        self._data: Dict[str, np.ndarray] = {}
        self._metadata: Dict[str, Any]    = {}
        log.info("DataIngestion init | synthetic=%s | scene=%dx%d",
                 synthetic, height, width)

    # ── PUBLIC API ────────────────────────────────────────────────────────────

    def load_all(self) -> Dict[str, np.ndarray]:
        """Load and return all data bands."""
        log.info("Loading DFSAR (Y4R + MPCP) …")
        dfsar = self._load_dfsar()

        log.info("Loading LOLA DEM …")
        dem_data = self._load_lola_dem()

        # Align everything to a common shape
        ref_shape = self._find_reference_shape(dfsar, dem_data)
        self.height, self.width = ref_shape
        log.info("Reference scene shape: %dx%d", self.height, self.width)

        dfsar    = self._align_bands(dfsar,    ref_shape)
        dem_data = self._align_bands(dem_data, ref_shape)

        log.info("Deriving synthetic optical features from DEM …")
        optical = self._derive_optical_from_dem(dem_data)

        self._data = {**dfsar, **dem_data, **optical}

        # Labels
        labels_path = self.cfg.get("data", {}).get("labels_path", "")
        if labels_path and os.path.exists(labels_path) and HAS_RASTERIO:
            arr = _load_band_safe(labels_path, "generic")
            if arr is not None:
                self._data["labels"] = _resize_to_target(
                    arr, self.height, self.width).astype(np.int64)

        if "labels" not in self._data:
            log.info("Generating pseudo-labels from CPR threshold …")
            self._data["labels"] = self._cpr_pseudolabels(
                self._data.get("cpr",
                    np.zeros((self.height, self.width), np.float32)))

        log.info("Data loaded — bands: %s", list(self._data.keys()))
        return self._data

    def get_metadata(self) -> Dict[str, Any]:
        return self._metadata

    def get_band_stack(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return (sar_stack [8,H,W], optical_stack [6,H,W])."""
        if not self._data:
            self.load_all()
        return self._build_sar_stack(), self._build_optical_stack()

    # ── DFSAR LOADER ──────────────────────────────────────────────────────────

    def _load_dfsar(self) -> Dict[str, np.ndarray]:
        dcfg = self.cfg.get("data", {}).get("dfsar", {})

        # Support both old and new key names
        y4r_east  = dcfg.get("my4r_east",  dcfg.get("y4r_sp_east",  {}))
        y4r_west  = dcfg.get("my4r_west",  dcfg.get("y4r_sp_west",  {}))
        mpcp_east = dcfg.get("mpcp_east",  dcfg.get("mpcp_sp_east", {}))
        mpcp_west = dcfg.get("mpcp_west",  dcfg.get("mpcp_sp_west", {}))

        # Prefer east (smaller), fallback to west
        band_paths = {
            "evn": y4r_east.get("evn")  or y4r_west.get("evn",  ""),
            "odd": y4r_east.get("odd")  or y4r_west.get("odd",  ""),
            "hlx": y4r_east.get("hlx")  or y4r_west.get("hlx",  ""),
            "vol": y4r_east.get("vol")  or y4r_west.get("vol",  ""),
            "cpr": mpcp_east.get("cpr") or mpcp_west.get("cpr", ""),
            "srd": mpcp_east.get("srd") or mpcp_west.get("srd", ""),
            "trt": mpcp_east.get("trt") or mpcp_west.get("trt", ""),
        }
        # Flat key fallbacks
        if not band_paths["evn"]: band_paths["evn"] = dcfg.get("l_band_path", "")
        if not band_paths["vol"]: band_paths["vol"] = dcfg.get("s_band_path", "")
        if not band_paths["cpr"]: band_paths["cpr"] = dcfg.get("cpr_path",    "")

        existing = {k: p for k, p in band_paths.items()
                    if p and os.path.exists(p)}

        if not existing or not HAS_RASTERIO or self.synthetic:
            if not self.synthetic:
                missing = [k for k, p in band_paths.items()
                           if not p or not os.path.exists(p)]
                log.warning("DFSAR files missing: %s — using synthetic.", missing)
            return self._synthetic_dfsar()

        log.info("Loading %d real DFSAR GeoTIFFs …", len(existing))
        return self._read_real_dfsar(existing)

    def _read_real_dfsar(self, band_paths: Dict[str, str]) -> Dict[str, np.ndarray]:
        """Read real DFSAR bands with correct fill handling."""
        out = {}

        # Classify bands for correct fill masking
        y4r_bands  = {"evn", "odd", "hlx", "vol"}
        mpcp_bands = {"cpr", "srd", "trt"}

        for band, path in band_paths.items():
            band_type = "y4r" if band in y4r_bands else "mpcp"
            arr = _load_band_safe(path, band_type)
            if arr is not None:
                out[band] = arr    # raw, not yet normalised

        if not out:
            log.error("No DFSAR bands loaded — falling back to synthetic.")
            return self._synthetic_dfsar()

        # Reference shape = largest loaded band
        shapes = [v.shape for v in out.values()]
        ref_h  = max(s[0] for s in shapes)
        ref_w  = max(s[1] for s in shapes)

        # Align and normalise
        normalised = {}
        for band, arr in out.items():
            if arr.shape != (ref_h, ref_w):
                arr = _resize_to_target(arr, ref_h, ref_w)
            normalised[band] = _safe_normalize(arr)

        # Fill missing bands with zeros
        for band in ("evn", "odd", "hlx", "vol", "cpr", "srd", "trt"):
            if band not in normalised:
                log.warning("  Band '%s' missing — filling zeros.", band)
                normalised[band] = np.zeros((ref_h, ref_w), dtype=np.float32)

        self.height, self.width = ref_h, ref_w
        return normalised

    def _synthetic_dfsar(self) -> Dict[str, np.ndarray]:
        """Generate realistic synthetic DFSAR bands."""
        H, W = self.height, self.width
        rng  = np.random.default_rng(42)

        evn = rng.normal(0.20, 0.05, (H, W)).astype(np.float32)
        odd = rng.normal(0.45, 0.08, (H, W)).astype(np.float32)
        hlx = rng.normal(0.10, 0.03, (H, W)).astype(np.float32)
        vol = rng.normal(0.25, 0.07, (H, W)).astype(np.float32)
        cpr = rng.uniform(0.3, 0.9,  (H, W)).astype(np.float32)
        srd = rng.uniform(0.1, 0.6,  (H, W)).astype(np.float32)
        trt = rng.uniform(0.2, 0.7,  (H, W)).astype(np.float32)

        y_idx, x_idx = np.ogrid[:H, :W]
        for cy_f, cx_f, r_f in [(0.25, 0.25, 0.09), (0.68, 0.40, 0.07),
                                  (0.82, 0.75, 0.08), (0.15, 0.78, 0.06)]:
            cy, cx = int(cy_f*H), int(cx_f*W)
            r      = max(2, int(r_f*min(H, W)))
            mask   = (y_idx-cy)**2 + (x_idx-cx)**2 <= r**2
            n      = int(mask.sum())
            vol[mask] = np.clip(vol[mask] + rng.normal(0.35, 0.05, n), 0, 1)
            cpr[mask] = np.clip(cpr[mask] + rng.normal(1.20, 0.15, n), 0, 3)
            srd[mask] = np.clip(srd[mask] + rng.normal(0.40, 0.08, n), 0, 1)

        return {k: _safe_normalize(v) for k, v in
                {"evn": evn, "odd": odd, "hlx": hlx, "vol": vol,
                 "cpr": cpr, "srd": srd, "trt": trt}.items()}

    # ── LOLA DEM LOADER ──────────────────────────────────────────────────────

    def _load_lola_dem(self) -> Dict[str, np.ndarray]:
        dem_cfg  = self.cfg.get("data", {}).get("lola_dem", {})
        dem_path = dem_cfg.get("path", "")
        res_m    = float(dem_cfg.get("resolution_m", 4.0))

        if HAS_RASTERIO and not self.synthetic and os.path.exists(dem_path):
            arr = _load_band_safe(dem_path, "lola")
            if arr is not None:
                # Replace NaN fill with mean elevation of valid pixels
                valid_mean = float(np.nanmean(arr)) if not np.all(np.isnan(arr)) else 0.0
                arr = np.where(np.isnan(arr), valid_mean, arr)
                return self._dem_derivatives(arr.astype(np.float32), res_m)
            log.warning("LOLA DEM unreadable — using synthetic.")
        elif not self.synthetic and dem_path:
            log.warning("LOLA DEM not found at '%s' — using synthetic.", dem_path)

        return self._synthetic_dem(res_m)

    def _synthetic_dem(self, res_m: float) -> Dict[str, np.ndarray]:
        from scipy.ndimage import gaussian_filter
        H, W   = self.height, self.width
        rng    = np.random.default_rng(99)
        dem    = gaussian_filter(
            rng.normal(0, 600, (H, W)).astype(np.float32),
            sigma=max(1, min(H, W)//16))
        y_idx, x_idx = np.ogrid[:H, :W]
        for cy_f, cx_f, r_f, d in [(0.25, 0.25, 0.10, -400),
                                     (0.68, 0.40, 0.08, -300),
                                     (0.82, 0.75, 0.09, -350)]:
            cy, cx = int(cy_f*H), int(cx_f*W)
            r      = max(2, int(r_f*min(H, W)))
            dist   = np.sqrt((y_idx-cy)**2 + (x_idx-cx)**2).astype(np.float32)
            dem   += np.exp(-((dist-r)**2)/(2*(r*0.15)**2))*200
            dem   += np.where(dist < r, d*(1-(dist/r)**2), 0).astype(np.float32)
        return self._dem_derivatives(dem, res_m)

    def _dem_derivatives(self, dem: np.ndarray, res_m: float) -> Dict[str, np.ndarray]:
        """Compute slope, aspect, roughness from a NaN-free DEM."""
        from scipy.ndimage import uniform_filter
        if dem.size < 4:
            z = np.zeros_like(dem)
            return {"dem": dem, "slope": z, "aspect": z, "roughness": z}
        gy, gx    = np.gradient(dem, float(res_m))
        slope     = np.degrees(np.arctan(np.sqrt(gx**2 + gy**2))).astype(np.float32)
        aspect    = np.degrees(np.arctan2(-gx, gy)).astype(np.float32)
        lm        = uniform_filter(dem.astype(np.float64), size=5)
        lm2       = uniform_filter(dem.astype(np.float64)**2, size=5)
        roughness = np.sqrt(np.maximum(lm2 - lm**2, 0)).astype(np.float32)
        return {"dem": dem, "slope": slope, "aspect": aspect, "roughness": roughness}

    # ── SHAPE ALIGNMENT ───────────────────────────────────────────────────────

    def _find_reference_shape(self, *dicts) -> Tuple[int, int]:
        """Pick largest valid array shape as reference."""
        best_area, best_shape = 0, (self.height, self.width)
        for d in dicts:
            for v in d.values():
                if (isinstance(v, np.ndarray) and v.ndim == 2
                        and v.shape[0] > 4 and v.shape[1] > 4):
                    if v.size > best_area:
                        best_area, best_shape = v.size, v.shape
        return best_shape

    def _align_bands(self, data_dict: Dict[str, np.ndarray],
                      target: Tuple[int, int]) -> Dict[str, np.ndarray]:
        """Resize every 2D array to target shape."""
        return {k: (_resize_to_target(v, target[0], target[1])
                    if isinstance(v, np.ndarray) and v.ndim == 2
                    and v.shape != target else v)
                for k, v in data_dict.items()}

    # ── SYNTHETIC OPTICAL FROM DEM ────────────────────────────────────────────

    def _derive_optical_from_dem(self, dem_data: Dict) -> Dict[str, np.ndarray]:
        """Derive optical proxy channels from LOLA DEM."""
        from scipy.ndimage import uniform_filter, gaussian_filter

        dem   = dem_data.get("dem",   np.zeros((self.height, self.width), np.float32))
        slope = dem_data.get("slope", np.zeros_like(dem))

        if dem.size < 4:
            z = np.zeros_like(dem)
            return {"synth_reflectance": z, "shadow_mask": z,
                    "shadow_fraction": z, "thermal_proxy": z}

        res_m   = float(self.cfg.get("data", {}).get("lola_dem", {})
                         .get("resolution_m", 4.0))
        sun_el  = np.radians(max(float(
            self.cfg.get("preprocessing", {}).get("shadow_mask", {})
                        .get("solar_elevation_threshold_deg", 2.0)), 0.5))

        gy, gx        = np.gradient(dem, res_m)
        slope_sun_dir = gy * np.cos(np.radians(90.0)) + gx * np.sin(np.radians(90.0))
        topo_shadow   = (slope_sun_dir > np.tan(sun_el) * 15).astype(np.float32)
        topo_shadow   = gaussian_filter(topo_shadow, sigma=2.0)
        shadow_mask   = (topo_shadow > 0.4).astype(np.float32)

        rng         = np.random.default_rng(7)
        reflectance = np.clip(
            shadow_mask * 0.02
            + (1 - shadow_mask) * (0.09 + rng.normal(0, 0.01, dem.shape).astype(np.float32)),
            0.0, 1.0).astype(np.float32)

        shadow_frac   = uniform_filter(shadow_mask.astype(np.float64), size=11).astype(np.float32)
        temp_k        = np.clip(
            shadow_mask * 70.0 + (1 - shadow_mask) * (230.0 + slope * 1.5),
            40.0, 400.0).astype(np.float32)
        thermal_proxy = _safe_normalize(temp_k)

        return {"synth_reflectance": reflectance, "shadow_mask": shadow_mask,
                "shadow_fraction": shadow_frac, "thermal_proxy": thermal_proxy}

    # ── CPR PSEUDO-LABELS ─────────────────────────────────────────────────────

    def _cpr_pseudolabels(self, cpr: np.ndarray) -> np.ndarray:
        """
        Generate training pseudo-labels from normalised CPR.
        After normalisation, CPR is in [0,1].
        Thresholds are scaled accordingly:
          0.0–0.37 (raw < 1.0) → class 0  no ice
          0.37–0.75 (raw 1.0–2.0) → class 1  possible
          0.75–1.0  (raw > 2.0) → class 2  probable
        """
        from scipy.ndimage import median_filter
        # CPR was normalised: raw_max was ~2.671 → 1.0 normalised
        # raw 1.0 CPR → 1.0/2.671 ≈ 0.37 normalised
        # raw 2.0 CPR → 2.0/2.671 ≈ 0.75 normalised
        labels = np.zeros(cpr.shape, dtype=np.int64)
        labels[cpr >= 0.37] = 1
        labels[cpr >= 0.75] = 2
        labels = median_filter(labels, size=3).astype(np.int64)
        n0, n1, n2 = [(labels == c).sum() for c in range(3)]
        total = max(labels.size, 1)
        log.info("Pseudo-labels: no_ice=%.1f%% possible=%.1f%% probable=%.1f%%",
                 100*n0/total, 100*n1/total, 100*n2/total)
        return labels

    # ── BAND STACK BUILDERS ───────────────────────────────────────────────────

    def _build_sar_stack(self) -> np.ndarray:
        """SAR (8,H,W): evn|odd|hlx|vol|cpr|srd|trt|roughness_norm"""
        d = self._data
        H, W = self.height, self.width
        z    = np.zeros((H, W), dtype=np.float32)

        def g(key):
            v = d.get(key, z)
            if v.shape != (H, W):
                v = _resize_to_target(v, H, W)
            return np.nan_to_num(v.astype(np.float32), nan=0.0)

        return np.stack([
            g("evn"), g("odd"), g("hlx"), g("vol"),
            g("cpr"), g("srd"), g("trt"),
            _safe_normalize(g("roughness")),
        ], axis=0)

    def _build_optical_stack(self) -> np.ndarray:
        """Optical (6,H,W): refl|slope_n|aspect_n|shadow_frac|rough_n|thermal"""
        d = self._data
        H, W = self.height, self.width
        z    = np.zeros((H, W), dtype=np.float32)

        def g(key):
            v = d.get(key, z)
            if v.shape != (H, W):
                v = _resize_to_target(v, H, W)
            return np.nan_to_num(v.astype(np.float32), nan=0.0)

        return np.stack([
            g("synth_reflectance"),
            _safe_normalize(g("slope")),
            _safe_normalize(g("aspect")),
            g("shadow_fraction"),
            _safe_normalize(g("roughness")),
            g("thermal_proxy"),
        ], axis=0)


# ── STANDALONE TEST ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    cfg    = load_config("config.yaml")
    loader = DataIngestion(cfg, synthetic=True, height=128, width=128)
    data   = loader.load_all()
    print("\n=== DataIngestion Test (synthetic) ===")
    print(f"{'Band':<22} {'Shape':<14} {'Min':>8} {'Max':>8}")
    print("-" * 56)
    for k, v in data.items():
        print(f"{k:<22} {str(v.shape):<14} "
              f"{float(np.nanmin(v)):>8.3f} {float(np.nanmax(v)):>8.3f}")
    sar, opt = loader.get_band_stack()
    print(f"\nSAR stack : {sar.shape}  NaN={np.isnan(sar).any()}")
    print(f"OPT stack : {opt.shape}  NaN={np.isnan(opt).any()}")
