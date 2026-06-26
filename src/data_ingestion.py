"""
CryoLunar AI — Data Ingestion Module
======================================
Loads Chandrayaan-2 DFSAR (L & S band), OHRC optical imagery,
and NASA LOLA DEM data from the ISRO PRADAN portal.

When real data files are absent, falls back to synthetic data
(via utils.generate_synthetic_*) for development and testing.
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
)

log = setup_logger("data_ingestion")


# ── RASTERIO IMPORT (OPTIONAL — falls back to synthetic) ──────────────────────
try:
    import rasterio
    from rasterio.windows import from_bounds
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False
    log.warning("rasterio not installed — using synthetic data mode.")


class DataIngestion:
    """
    Loads all sensor data required by CryoLunar AI pipeline.

    Priority order for each band
    ----------------------------
    1. Real GeoTIFF from ISRO PRADAN / NASA PDS (rasterio)
    2. Synthetic generated arrays (development fallback)

    Parameters
    ----------
    config : dict
        Loaded from config.yaml
    synthetic : bool
        Force synthetic mode (useful for unit testing)
    height, width : int
        Spatial dimensions (only used in synthetic mode)
    """

    def __init__(self, config: Dict[str, Any],
                 synthetic: bool = False,
                 height: int = 512,
                 width: int = 512):
        self.cfg = config
        self.synthetic = synthetic
        self.height = height
        self.width = width
        self._data: Dict[str, np.ndarray] = {}
        self._metadata: Dict[str, Any] = {}
        log.info("DataIngestion initialised | synthetic=%s", synthetic)

    # ── PUBLIC API ────────────────────────────────────────────────────────────

    def load_all(self) -> Dict[str, np.ndarray]:
        """
        Load all data sources.

        Returns
        -------
        dict with keys:
            l_band, s_band, cpr, roughness, incidence_angle  (SAR)
            reflectance, shadow_mask, slope, aspect, dem      (optical/DEM)
            labels                                            (if available)
        """
        log.info("Loading DFSAR data …")
        dfsar = self._load_dfsar()
        log.info("Loading OHRC + DEM data …")
        ohrc = self._load_ohrc_and_dem()

        self._data = {**dfsar, **ohrc}

        # Try to load labels (for supervised training)
        labels = self._load_labels()
        if labels is not None:
            self._data["labels"] = labels

        log.info(
            "Data loaded — keys: %s | shape: %s",
            list(self._data.keys()),
            self._data["l_band"].shape,
        )
        return self._data

    def get_metadata(self) -> Dict[str, Any]:
        """Return spatial metadata (CRS, transform, bounds)."""
        return self._metadata

    def get_band_stack(self,
                       sar_bands: Optional[list] = None,
                       optical_bands: Optional[list] = None
                       ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Stack loaded bands into SAR and optical tensors.

        Returns
        -------
        sar_stack   : (C_sar, H, W)  float32
        optical_stack : (C_opt, H, W)  float32
        """
        if not self._data:
            self.load_all()

        sar_bands = sar_bands or ["l_band", "s_band", "cpr", "roughness"]
        optical_bands = optical_bands or ["reflectance", "slope", "shadow_mask"]

        sar_stack = np.stack([self._data[b] for b in sar_bands], axis=0)
        optical_stack = np.stack([self._data[b] for b in optical_bands], axis=0)

        return sar_stack.astype(np.float32), optical_stack.astype(np.float32)

    # ── PRIVATE LOADERS ───────────────────────────────────────────────────────

    def _load_dfsar(self) -> Dict[str, np.ndarray]:
        """Load DFSAR L-band, S-band, CPR data."""
        data_cfg = self.cfg.get("data", {})
        dfsar_cfg = data_cfg.get("dfsar", {})

        l_path = dfsar_cfg.get("l_band_path", "")
        s_path = dfsar_cfg.get("s_band_path", "")
        cpr_path = dfsar_cfg.get("cpr_path", "")

        files_present = (
            HAS_RASTERIO
            and not self.synthetic
            and all(os.path.exists(p) for p in [l_path, s_path, cpr_path] if p)
        )

        if files_present:
            log.info("Reading real DFSAR GeoTIFFs …")
            return self._read_dfsar_geotiffs(l_path, s_path, cpr_path)
        else:
            log.warning(
                "DFSAR files not found or synthetic mode active — "
                "generating synthetic DFSAR data."
            )
            return generate_synthetic_dfsar(self.height, self.width)

    def _load_ohrc_and_dem(self) -> Dict[str, np.ndarray]:
        """Load OHRC imagery and LOLA DEM."""
        data_cfg = self.cfg.get("data", {})
        ohrc_path = data_cfg.get("ohrc", {}).get("path", "")
        dem_path = data_cfg.get("lola_dem", {}).get("path", "")

        files_present = (
            HAS_RASTERIO
            and not self.synthetic
            and os.path.exists(ohrc_path)
        )

        if files_present:
            log.info("Reading real OHRC / LOLA GeoTIFFs …")
            return self._read_ohrc_geotiffs(ohrc_path, dem_path)
        else:
            log.warning(
                "OHRC/DEM files not found or synthetic mode active — "
                "generating synthetic optical data."
            )
            return generate_synthetic_ohrc(self.height, self.width)

    def _load_labels(self) -> Optional[np.ndarray]:
        """Load ground truth labels if available."""
        label_path = self.cfg.get("data", {}).get("labels_path", "")
        if label_path and os.path.exists(label_path) and HAS_RASTERIO:
            with rasterio.open(label_path) as src:
                return src.read(1).astype(np.int64)
        # In synthetic mode, generate synthetic labels
        if self.synthetic or not label_path:
            log.info("Generating synthetic labels for training.")
            return generate_synthetic_labels(self.height, self.width)
        return None

    # ── GEOTIFF READERS ───────────────────────────────────────────────────────

    def _read_dfsar_geotiffs(self,
                              l_path: str,
                              s_path: str,
                              cpr_path: str) -> Dict[str, np.ndarray]:
        """Read real DFSAR GeoTIFF files and return band arrays."""
        out = {}
        roi = self.cfg.get("data", {}).get("roi", {})

        for key, path in [("l_band", l_path),
                           ("s_band", s_path),
                           ("cpr", cpr_path)]:
            with rasterio.open(path) as src:
                self._metadata[key] = {
                    "crs": str(src.crs),
                    "transform": src.transform,
                    "bounds": src.bounds,
                    "resolution": src.res,
                }

                # Crop to ROI if defined
                if all(k in roi for k in ["lat_min", "lat_max", "lon_min", "lon_max"]):
                    window = from_bounds(
                        roi["lon_min"], roi["lat_min"],
                        roi["lon_max"], roi["lat_max"],
                        src.transform
                    )
                    data = src.read(1, window=window)
                else:
                    data = src.read(1)

                out[key] = data.astype(np.float32)
                self.height, self.width = data.shape

        # Compute roughness from S-band (stdev proxy)
        from scipy.ndimage import generic_filter
        out["roughness"] = generic_filter(
            out["s_band"], np.std, size=5
        ).astype(np.float32)

        # Incidence angle — constant across synthetic; real data provides SLC metadata
        out["incidence_angle"] = np.full(
            (self.height, self.width), 35.0, dtype=np.float32
        )

        return out

    def _read_ohrc_geotiffs(self,
                             ohrc_path: str,
                             dem_path: str) -> Dict[str, np.ndarray]:
        """Read OHRC and LOLA DEM GeoTIFFs."""
        out = {}
        roi = self.cfg.get("data", {}).get("roi", {})

        # OHRC
        with rasterio.open(ohrc_path) as src:
            self._metadata["ohrc"] = {
                "crs": str(src.crs),
                "transform": src.transform,
                "bounds": src.bounds,
                "resolution": src.res,
            }
            if all(k in roi for k in ["lat_min", "lat_max", "lon_min", "lon_max"]):
                window = from_bounds(
                    roi["lon_min"], roi["lat_min"],
                    roi["lon_max"], roi["lat_max"],
                    src.transform
                )
                ohrc_data = src.read(1, window=window)
            else:
                ohrc_data = src.read(1)

        # Normalise OHRC to reflectance [0, 1]
        ohrc_data = ohrc_data.astype(np.float32)
        ohrc_data = (ohrc_data - ohrc_data.min()) / (
            ohrc_data.max() - ohrc_data.min() + 1e-8
        )
        out["reflectance"] = ohrc_data

        # Shadow mask from OHRC — dark pixels in PSR
        threshold = float(self.cfg.get("preprocessing", {})
                         .get("shadow_mask", {})
                         .get("solar_elevation_threshold_deg", 2.0))
        out["shadow_mask"] = (ohrc_data < 0.05).astype(np.float32)

        # LOLA DEM → slope & aspect
        if dem_path and os.path.exists(dem_path):
            with rasterio.open(dem_path) as src:
                dem_res = src.res[0] * 30  # rough metres
                if all(k in roi for k in ["lat_min", "lat_max"]):
                    window = from_bounds(
                        roi["lon_min"], roi["lat_min"],
                        roi["lon_max"], roi["lat_max"],
                        src.transform
                    )
                    dem = src.read(1, window=window).astype(np.float32)
                else:
                    dem = src.read(1).astype(np.float32)
        else:
            log.warning("LOLA DEM not found — generating synthetic DEM.")
            from scipy.ndimage import gaussian_filter
            rng = np.random.default_rng(99)
            dem = gaussian_filter(
                rng.normal(0, 300, (self.height, self.width)).astype(np.float32),
                sigma=8
            )
            dem_res = 30.0

        out["dem"] = dem
        gy, gx = np.gradient(dem, dem_res)
        out["slope"] = np.degrees(np.arctan(np.sqrt(gx ** 2 + gy ** 2))).astype(np.float32)
        out["aspect"] = np.degrees(np.arctan2(-gx, gy)).astype(np.float32)

        return out


# ── STANDALONE TEST ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    cfg = load_config("config.yaml")
    loader = DataIngestion(cfg, synthetic=True, height=256, width=256)
    data = loader.load_all()

    print("\n=== DataIngestion Test ===")
    for k, v in data.items():
        print(f"  {k:25s}: shape={v.shape}  dtype={v.dtype}  "
              f"min={v.min():.3f}  max={v.max():.3f}")

    sar, opt = loader.get_band_stack()
    print(f"\nSAR stack     : {sar.shape}")
    print(f"Optical stack : {opt.shape}")