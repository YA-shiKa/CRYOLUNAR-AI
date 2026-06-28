"""
CryoLunar AI — Data Ingestion Module
======================================
Loads Chandrayaan-2 DFSAR products (Y4R + MPCP decomposition)
and NASA LOLA 4 m DEM for the lunar south polar region.

Real data layout (21.5 GB total)
---------------------------------
data/raw/dfsar/
  y4r_sp_west/   evn, odd, hlx, vol  (~9.6 GB)
  y4r_sp_east/   evn, odd, hlx, vol  (~2.5 GB)
  mpcp_sp_west/  cpr, srd, trt       (~7.2 GB)
  mpcp_sp_east/  cpr, srd, trt       (~1.9 GB)
data/raw/dem/
  MOON_LRO_NAC_DEM_89S210E_4mp.tif   (~296 MB)

OHRC not available for south pole — synthetic optical features
are derived from LOLA DEM + shadow modelling.

Channel layout (matches model config)
--------------------------------------
SAR branch  (8 ch): evn | odd | hlx | vol | cpr | srd | trt | roughness
Optical branch (6 ch): synth_refl | slope | aspect | shadow_frac |
                        roughness_norm | thermal_proxy

Reference: Putrevu et al. 2023, DOI:10.1029/2023JE007745
"""

import os
import numpy as np
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple, Any

from src.utils import (
    load_config,
    setup_logger,
    generate_synthetic_dfsar,
    generate_synthetic_ohrc,
    generate_synthetic_labels,
    min_max_normalize,
)

log = setup_logger("data_ingestion")

try:
    import rasterio
    from rasterio.windows import from_bounds
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False
    log.warning("rasterio not installed — using synthetic data mode.")


# ── BAND DESCRIPTIONS ────────────────────────────────────────────────────────

Y4R_BANDS = {
    "evn": "Even-bounce (double scatter) — surface / dihedral features",
    "odd": "Odd-bounce (single scatter) — direct surface backscatter",
    "hlx": "Helix scattering — cross-polarisation volume component",
    "vol": "Volume scattering — PRIMARY ice indicator (subsurface penetration)",
}

MPCP_BANDS = {
    "cpr": "Circular Polarisation Ratio — PRIMARY ice signal (coherent scatter)",
    "srd": "Single-bounce Eigenvalue Relative Difference — secondary ice indicator",
    "trt": "T-Ratio — scattering mechanism classification",
}


class DataIngestion:
    """
    Loads all sensor data for the CryoLunar AI pipeline.

    Priority
    --------
    1.  Real DFSAR GeoTIFFs from ISRO PRADAN (rasterio)
    2.  Synthetic fallback (for development / CI when files absent)

    Parameters
    ----------
    config   : dict from config.yaml
    synthetic: force synthetic mode
    height, width : scene dimensions for synthetic generation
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
        """
        Load all data sources.

        Returns dict with keys:
          Y4R:  evn, odd, hlx, vol
          MPCP: cpr, srd, trt
          DEM:  dem, slope, aspect, roughness
          OPT:  synth_reflectance, shadow_mask, shadow_fraction, thermal_proxy
          labels (synthetic if no labels_path set)
        """
        log.info("Loading DFSAR (Y4R + MPCP) …")
        dfsar = self._load_dfsar()

        log.info("Loading LOLA DEM …")
        dem_data = self._load_lola_dem()

        # Derive synthetic optical features from DEM
        log.info("Deriving synthetic optical features from DEM …")
        optical = self._derive_optical_from_dem(dem_data)

        self._data = {**dfsar, **dem_data, **optical}

        # Auto-generate labels if none provided
        labels_path = self.cfg.get("data", {}).get("labels_path", "")
        if labels_path and os.path.exists(labels_path) and HAS_RASTERIO:
            log.info("Loading labels from %s", labels_path)
            with rasterio.open(labels_path) as src:
                self._data["labels"] = src.read(1).astype(np.int64)
        else:
            log.info("Generating pseudo-labels from CPR threshold …")
            self._data["labels"] = self._cpr_pseudolabels(
                self._data.get("cpr",
                    np.zeros((self.height, self.width), np.float32)))

        log.info("Data loaded — bands: %s", list(self._data.keys()))
        return self._data

    def get_metadata(self) -> Dict[str, Any]:
        return self._metadata

    def get_band_stack(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return (sar_stack, optical_stack) ready for model input.

        SAR   (8, H, W): evn | odd | hlx | vol | cpr | srd | trt | roughness
        Optical (6, H, W): synth_refl | slope_norm | aspect_norm |
                            shadow_fraction | roughness_norm | thermal_proxy
        """
        if not self._data:
            self.load_all()
        return self._build_sar_stack(), self._build_optical_stack()

    # ── DFSAR LOADER ──────────────────────────────────────────────────────────

    def _load_dfsar(self) -> Dict[str, np.ndarray]:
        dcfg = self.cfg.get("data", {}).get("dfsar", {})

        # Decide which pass to use (primary_pass config key)
        primary = dcfg.get("primary_pass", "mpcp_sp_east")

        # Build full path maps for both east passes
        y4r_east  = dcfg.get("y4r_sp_east",  {})
        mpcp_east = dcfg.get("mpcp_sp_east", {})
        y4r_west  = dcfg.get("y4r_sp_west",  {})
        mpcp_west = dcfg.get("mpcp_sp_west", {})

        # Prefer east (smaller, quicker), fallback to west
        band_paths = {
            "evn": y4r_east.get("evn",  y4r_west.get("evn",  "")),
            "odd": y4r_east.get("odd",  y4r_west.get("odd",  "")),
            "hlx": y4r_east.get("hlx",  y4r_west.get("hlx",  "")),
            "vol": y4r_east.get("vol",  y4r_west.get("vol",  "")),
            "cpr": mpcp_east.get("cpr", mpcp_west.get("cpr", "")),
            "srd": mpcp_east.get("srd", mpcp_west.get("srd", "")),
            "trt": mpcp_east.get("trt", mpcp_west.get("trt", "")),
        }

        # Also accept flat keys (l_band_path etc.) for backwards compat
        if not band_paths["evn"]:
            band_paths["evn"] = dcfg.get("l_band_path", "")
        if not band_paths["vol"]:
            band_paths["vol"] = dcfg.get("s_band_path", "")
        if not band_paths["cpr"]:
            band_paths["cpr"] = dcfg.get("cpr_path", "")

        all_present = (
            HAS_RASTERIO
            and not self.synthetic
            and all(os.path.exists(p) for p in band_paths.values() if p)
            and any(os.path.exists(p) for p in band_paths.values() if p)
        )

        if all_present:
            return self._read_real_dfsar(band_paths)
        else:
            missing = [k for k, p in band_paths.items()
                       if not p or not os.path.exists(p)]
            if not self.synthetic:
                log.warning(
                    "Missing DFSAR files %s — falling back to synthetic data.\n"
                    "  Place real files in data/raw/dfsar/ as described in README.",
                    missing)
            return self._synthetic_dfsar()

    def _read_real_dfsar(self,
                          band_paths: Dict[str, str]) -> Dict[str, np.ndarray]:
        """Read real DFSAR GeoTIFFs using rasterio."""
        roi   = self.cfg.get("data", {}).get("roi", {})
        out   = {}
        ref_shape = None

        for band, path in band_paths.items():
            if not path or not os.path.exists(path):
                log.warning("Band '%s' file not found: %s", band, path)
                continue

            with rasterio.open(path) as src:
                meta = {
                    "crs": str(src.crs),
                    "transform": src.transform,
                    "bounds": src.bounds,
                    "resolution": src.res,
                    "shape": (src.height, src.width),
                }
                self._metadata[band] = meta

                # Crop to ROI if provided
                if all(k in roi for k in ("lat_min","lat_max","lon_min","lon_max")):
                    try:
                        window = from_bounds(
                            roi["lon_min"], roi["lat_min"],
                            roi["lon_max"], roi["lat_max"],
                            src.transform,
                        )
                        arr = src.read(1, window=window)
                    except Exception:
                        arr = src.read(1)
                else:
                    arr = src.read(1)

                arr = arr.astype(np.float32)
                # Replace nodata with 0
                nodata = src.nodata
                if nodata is not None:
                    arr[arr == nodata] = 0.0

                out[band] = arr
                ref_shape = arr.shape
                self.height, self.width = arr.shape
                log.info("  Loaded %s: %s  min=%.3f  max=%.3f",
                         band, arr.shape, float(arr.min()), float(arr.max()))

        # Fill any missing bands with zeros at matching shape
        if ref_shape:
            for band in ("evn","odd","hlx","vol","cpr","srd","trt"):
                if band not in out:
                    log.warning("  Band '%s' missing — filling zeros.", band)
                    out[band] = np.zeros(ref_shape, dtype=np.float32)

        # Normalise each band to [0,1]
        for k in out:
            out[k] = min_max_normalize(out[k])

        return out

    def _synthetic_dfsar(self) -> Dict[str, np.ndarray]:
        """Generate synthetic DFSAR bands matching real channel semantics."""
        H, W = self.height, self.width
        rng  = np.random.default_rng(42)

        # Base regolith scatter
        evn = rng.normal(0.20, 0.05, (H, W)).astype(np.float32)
        odd = rng.normal(0.45, 0.08, (H, W)).astype(np.float32)
        hlx = rng.normal(0.10, 0.03, (H, W)).astype(np.float32)
        vol = rng.normal(0.25, 0.07, (H, W)).astype(np.float32)
        cpr = rng.uniform(0.3, 0.9, (H, W)).astype(np.float32)
        srd = rng.uniform(0.1, 0.6, (H, W)).astype(np.float32)
        trt = rng.uniform(0.2, 0.7, (H, W)).astype(np.float32)

        # Inject ice deposit signatures (high vol, high CPR, high SRD)
        ice_zones = [
            (int(H*0.25), int(W*0.25), 55),  # (cy, cx, radius_px)
            (int(H*0.68), int(W*0.40), 40),
            (int(H*0.82), int(W*0.75), 48),
            (int(H*0.15), int(W*0.78), 35),
        ]
        y_idx, x_idx = np.ogrid[:H, :W]
        for cy, cx, r in ice_zones:
            mask = (y_idx - cy)**2 + (x_idx - cx)**2 <= r**2
            n    = int(mask.sum())
            vol[mask] = np.clip(vol[mask] + rng.normal(0.35, 0.05, n), 0, 1)
            cpr[mask] = np.clip(cpr[mask] + rng.normal(1.20, 0.15, n), 0, 3)
            srd[mask] = np.clip(srd[mask] + rng.normal(0.40, 0.08, n), 0, 1)
            trt[mask] = np.clip(trt[mask] + rng.normal(0.25, 0.06, n), 0, 1)
            evn[mask] = np.clip(evn[mask] - rng.normal(0.05, 0.02, n), 0, 1)

        return {
            "evn": min_max_normalize(evn),
            "odd": min_max_normalize(odd),
            "hlx": min_max_normalize(hlx),
            "vol": min_max_normalize(vol),
            "cpr": min_max_normalize(cpr),
            "srd": min_max_normalize(srd),
            "trt": min_max_normalize(trt),
        }

    # ── LOLA DEM LOADER ──────────────────────────────────────────────────────

    def _load_lola_dem(self) -> Dict[str, np.ndarray]:
        """Load LOLA 4 m DEM; fallback to synthetic if file absent."""
        dem_cfg  = self.cfg.get("data", {}).get("lola_dem", {})
        dem_path = dem_cfg.get("path", "")
        res_m    = dem_cfg.get("resolution_m", 4.0)

        if HAS_RASTERIO and not self.synthetic and os.path.exists(dem_path):
            return self._read_lola_geotiff(dem_path, res_m)
        else:
            if not self.synthetic and dem_path:
                log.warning(
                    "LOLA DEM not found at '%s' — using synthetic DEM.\n"
                    "  Download from USGS: https://astrogeology.usgs.gov",
                    dem_path)
            return self._synthetic_dem(res_m)

    def _read_lola_geotiff(self, path: str, res_m: float) -> Dict[str, np.ndarray]:
        """Read real LOLA DEM and derive slope / aspect."""
        roi = self.cfg.get("data", {}).get("roi", {})
        with rasterio.open(path) as src:
            self._metadata["dem"] = {
                "crs": str(src.crs),
                "transform": src.transform,
                "bounds": src.bounds,
                "resolution": src.res,
            }
            if all(k in roi for k in ("lat_min","lat_max","lon_min","lon_max")):
                try:
                    window = from_bounds(
                        roi["lon_min"], roi["lat_min"],
                        roi["lon_max"], roi["lat_max"],
                        src.transform)
                    dem = src.read(1, window=window)
                except Exception:
                    dem = src.read(1)
            else:
                dem = src.read(1)

            nodata = src.nodata
            if nodata is not None:
                dem = np.where(dem == nodata, 0, dem)

        dem = dem.astype(np.float32)
        self.height, self.width = dem.shape
        return self._dem_derivatives(dem, res_m)

    def _synthetic_dem(self, res_m: float) -> Dict[str, np.ndarray]:
        """Generate synthetic south-polar DEM (craters + polar cap)."""
        from scipy.ndimage import gaussian_filter
        H, W    = self.height, self.width
        rng     = np.random.default_rng(99)

        # Large-scale polar terrain (smoother)
        dem = gaussian_filter(
            rng.normal(0, 600, (H, W)).astype(np.float32), sigma=18)

        # Add crater rims at ice deposit locations
        y_idx, x_idx = np.ogrid[:H, :W]
        craters = [(int(H*0.25), int(W*0.25), 60, -400),
                   (int(H*0.68), int(W*0.40), 45, -300),
                   (int(H*0.82), int(W*0.75), 52, -350)]
        for cy, cx, r, depth in craters:
            dist  = np.sqrt((y_idx - cy)**2 + (x_idx - cx)**2).astype(np.float32)
            rim   = np.exp(-((dist - r)**2) / (2 * (r*0.15)**2)) * 200
            floor = np.where(dist < r, depth * (1 - (dist/r)**2), 0)
            dem   += rim.astype(np.float32) + floor.astype(np.float32)

        return self._dem_derivatives(dem, res_m)

    def _dem_derivatives(self, dem: np.ndarray,
                          res_m: float) -> Dict[str, np.ndarray]:
        """Compute slope, aspect, roughness from DEM."""
        from scipy.ndimage import uniform_filter
        gy, gx = np.gradient(dem, res_m)
        slope  = np.degrees(np.arctan(np.sqrt(gx**2 + gy**2))).astype(np.float32)
        aspect = np.degrees(np.arctan2(-gx, gy)).astype(np.float32)

        # Roughness = local stdev
        lm  = uniform_filter(dem.astype(np.float64), size=5)
        lm2 = uniform_filter(dem.astype(np.float64)**2, size=5)
        roughness = np.sqrt(np.maximum(lm2 - lm**2, 0)).astype(np.float32)

        return {
            "dem": dem,
            "slope": slope,
            "aspect": aspect,
            "roughness": roughness,
        }

    # ── SYNTHETIC OPTICAL FROM DEM ────────────────────────────────────────────

    def _derive_optical_from_dem(self,
                                   dem_data: Dict[str, np.ndarray]
                                   ) -> Dict[str, np.ndarray]:
        """
        Derive synthetic optical channels from LOLA DEM.
        Used because OHRC south pole coverage is unavailable.

        Channels produced
        -----------------
        synth_reflectance : albedo proxy (PSR → very dark, lit → lunar grey)
        shadow_mask       : binary PSR mask (topographic + photometric)
        shadow_fraction   : local fraction of shadowed pixels
        thermal_proxy     : analytical temperature model [K] normalised
        """
        from scipy.ndimage import uniform_filter, gaussian_filter

        dem    = dem_data.get("dem",   np.zeros((self.height, self.width), np.float32))
        slope  = dem_data.get("slope", np.zeros_like(dem))
        aspect = dem_data.get("aspect",np.zeros_like(dem))

        # Sun direction (near-zero elevation at south pole)
        sun_el  = np.radians(self.cfg.get("preprocessing", {})
                              .get("shadow_mask", {})
                              .get("solar_elevation_threshold_deg", 2.0))
        sun_az  = np.radians(90.0)

        # Topographic shadow (simplified illumination model)
        sun_dx, sun_dy = np.sin(sun_az), np.cos(sun_az)
        gy, gx = np.gradient(dem, float(self.cfg.get("data", {})
                                         .get("lola_dem", {})
                                         .get("resolution_m", 4.0)))
        slope_sun_dir = gy * sun_dy + gx * sun_dx
        tan_sun       = max(np.tan(sun_el), 0.02)
        topo_shadow   = (slope_sun_dir > tan_sun * 15).astype(np.float32)
        topo_shadow   = gaussian_filter(topo_shadow, sigma=2.0)
        shadow_mask   = (topo_shadow > 0.4).astype(np.float32)

        # Synthetic reflectance: PSR = 0.02, lit = 0.09 (lunar albedo)
        reflectance = (shadow_mask * 0.02
                       + (1 - shadow_mask) * np.clip(
                           0.09 + np.random.default_rng(7).normal(
                               0, 0.01, dem.shape), 0.04, 0.15)
                       ).astype(np.float32)

        # Shadow fraction
        shadow_frac = uniform_filter(
            shadow_mask.astype(np.float64), size=11).astype(np.float32)

        # Thermal proxy: PSR → ~70 K, lit → ~230 K, normalised to [0,1]
        T_psr = 70.0; T_lit = 230.0
        temp_k = (shadow_mask * T_psr
                  + (1 - shadow_mask) * (T_lit + slope * 1.5)).astype(np.float32)
        temp_k = np.clip(temp_k, 40.0, 400.0)
        thermal_proxy = min_max_normalize(temp_k)

        return {
            "synth_reflectance": reflectance,
            "shadow_mask":       shadow_mask,
            "shadow_fraction":   shadow_frac,
            "thermal_proxy":     thermal_proxy,
        }

    # ── PSEUDO-LABELS FROM CPR ────────────────────────────────────────────────

    def _cpr_pseudolabels(self, cpr: np.ndarray) -> np.ndarray:
        """
        Auto-generate training pseudo-labels from CPR threshold.
        Used when no manually annotated ground truth exists.

        Class 0: CPR < 1.0  (no ice)
        Class 1: 1.0 ≤ CPR < 2.0  (possible ice)
        Class 2: CPR ≥ 2.0  (probable ice)

        Denoise label map with a median-filter pass.
        """
        from scipy.ndimage import median_filter
        labels = np.zeros(cpr.shape, dtype=np.int64)
        labels[cpr >= 1.0] = 1
        labels[cpr >= 2.0] = 2
        # Light spatial cleanup (3×3 majority)
        labels = median_filter(labels, size=3).astype(np.int64)
        n0, n1, n2 = [(labels == c).sum() for c in range(3)]
        total = labels.size
        log.info("Pseudo-labels: no_ice=%.1f%% possible=%.1f%% probable=%.1f%%",
                 100*n0/total, 100*n1/total, 100*n2/total)
        return labels

    # ── STACK BUILDERS ────────────────────────────────────────────────────────

    def _build_sar_stack(self) -> np.ndarray:
        """
        SAR stack (8, H, W):
          0=evn | 1=odd | 2=hlx | 3=vol | 4=cpr | 5=srd | 6=trt | 7=roughness
        """
        d = self._data
        roughness_norm = min_max_normalize(
            d.get("roughness", np.zeros((self.height, self.width), np.float32)))
        return np.stack([
            d.get("evn", np.zeros((self.height, self.width), np.float32)),
            d.get("odd", np.zeros((self.height, self.width), np.float32)),
            d.get("hlx", np.zeros((self.height, self.width), np.float32)),
            d.get("vol", np.zeros((self.height, self.width), np.float32)),
            d.get("cpr", np.zeros((self.height, self.width), np.float32)),
            d.get("srd", np.zeros((self.height, self.width), np.float32)),
            d.get("trt", np.zeros((self.height, self.width), np.float32)),
            roughness_norm,
        ], axis=0).astype(np.float32)

    def _build_optical_stack(self) -> np.ndarray:
        """
        Optical stack (6, H, W):
          0=synth_refl | 1=slope_norm | 2=aspect_norm |
          3=shadow_frac | 4=roughness_norm | 5=thermal_proxy
        """
        d = self._data
        return np.stack([
            d.get("synth_reflectance",
                  np.zeros((self.height, self.width), np.float32)),
            min_max_normalize(
                d.get("slope", np.zeros((self.height, self.width), np.float32))),
            min_max_normalize(
                d.get("aspect", np.zeros((self.height, self.width), np.float32))),
            d.get("shadow_fraction",
                  np.zeros((self.height, self.width), np.float32)),
            min_max_normalize(
                d.get("roughness", np.zeros((self.height, self.width), np.float32))),
            d.get("thermal_proxy",
                  np.zeros((self.height, self.width), np.float32)),
        ], axis=0).astype(np.float32)


# ── STANDALONE TEST ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    cfg    = load_config("config.yaml")
    loader = DataIngestion(cfg, synthetic=True, height=128, width=128)
    data   = loader.load_all()

    print("\n=== DataIngestion Test (synthetic) ===")
    print(f"{'Band':<22} {'Shape':<14} {'Min':>8} {'Max':>8}")
    print("-" * 55)
    for k, v in data.items():
        print(f"{k:<22} {str(v.shape):<14} {v.min():>8.3f} {v.max():>8.3f}")

    sar, opt = loader.get_band_stack()
    print(f"\nSAR stack     : {sar.shape}   (8 channels)")
    print(f"Optical stack : {opt.shape}  (6 channels)")
    print("\nSAR channels : evn|odd|hlx|vol|cpr|srd|trt|roughness")
    print("OPT channels : refl|slope|aspect|shadow_frac|rough_norm|thermal")
