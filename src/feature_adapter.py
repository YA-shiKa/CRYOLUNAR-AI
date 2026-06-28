"""
CryoLunar AI — Feature Extraction Adapter
==========================================
Bridges the uploaded feature_extraction.py (which expects 'l_band'/'s_band')
to the real DFSAR data keys (evn/odd/hlx/vol/cpr/srd/trt).

Also exposes the build_sar_stack / build_optical_stack / build_patch_dataset
API that pipeline.py calls.
"""

import numpy as np
import logging
from typing import Dict, Tuple, Any
from scipy.ndimage import uniform_filter

from src.utils import setup_logger, extract_patches, min_max_normalize

log = setup_logger("feature_adapter")

try:
    from src.feature_extraction import FeatureExtractor as _UploadedFE
    _HAS_UPLOADED = True
except ImportError:
    _HAS_UPLOADED = False


def _add_legacy_keys(data: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """
    Add legacy l_band / s_band aliases so the uploaded feature_extraction.py
    works with the real DFSAR keys (evn / vol / cpr etc.).

    Mapping
    -------
    l_band   <- evn  (even-bounce — closest to L-band backscatter concept)
    s_band   <- vol  (volume scatter — strongest ice indicator, S-band proxy)
    cpr      <- cpr  (already correct)
    roughness <- roughness (already correct, derived from DEM)
    """
    patched = dict(data)
    if "l_band" not in patched:
        if "evn" in patched:
            patched["l_band"] = patched["evn"]
        elif "odd" in patched:
            patched["l_band"] = patched["odd"]
    if "s_band" not in patched:
        if "vol" in patched:
            patched["s_band"] = patched["vol"]
        elif "hlx" in patched:
            patched["s_band"] = patched["hlx"]
    # reflectance alias
    if "reflectance" not in patched and "synth_reflectance" in patched:
        patched["reflectance"] = patched["synth_reflectance"]
    return patched


class FeatureExtractorAdapter:
    """
    Wraps uploaded FeatureExtractor and exposes the pipeline API:
      .extract(data)                   -> flat feature dict
      .build_sar_stack(data, feats)    -> (8, H, W)
      .build_optical_stack(data, feats)-> (6, H, W)
      .build_patch_dataset(...)        -> (sar_p, opt_p, labels)
    """

    def __init__(self, config: Dict[str, Any]):
        self.cfg      = config
        self.feat_cfg = config.get("features", {})
        self._fe      = _UploadedFE(config) if _HAS_UPLOADED else None
        self._last_result: Dict = {}
        log.info("FeatureExtractorAdapter (uploaded=%s)", _HAS_UPLOADED)

    def extract(self, data: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Run feature extraction, returning flat feature dict."""
        patched = _add_legacy_keys(data)

        if self._fe is not None:
            try:
                result = self._fe.extract(patched)
                self._last_result = result
                flat = dict(result.get("features", {}))
                # Stash tensors under private keys
                flat["_sar_tensor"]    = result.get("sar_tensor")
                flat["_optical_tensor"] = result.get("optical_tensor")
                # Always compute hazard map if not present
                if "hazard_map" not in flat:
                    flat["hazard_map"] = self._hazard_map(data)
                return flat
            except Exception as e:
                log.warning("Uploaded FE failed (%s) — using fallback.", e)

        return self._fallback_extract(data)

    def build_sar_stack(self, data: Dict, features: Dict) -> np.ndarray:
        """
        Return (8, H, W) SAR feature stack.
        Channel order: evn|odd|hlx|vol|cpr|srd|trt|roughness
        """
        # If pipeline already built a proper 8-ch stack from DataIngestion
        # (passed via _sar_stack in pipeline), just return it.
        # Otherwise rebuild from data dict.
        t = features.get("_sar_tensor")
        if t is not None and t.shape[0] == 8:
            return t.astype(np.float32)

        H = data.get("evn", next(iter(data.values()))).shape[0]
        W = data.get("evn", next(iter(data.values()))).shape[1]
        z = np.zeros((H, W), dtype=np.float32)

        return np.stack([
            min_max_normalize(data.get("evn", z)),
            min_max_normalize(data.get("odd", z)),
            min_max_normalize(data.get("hlx", z)),
            min_max_normalize(data.get("vol", z)),
            min_max_normalize(data.get("cpr", z)),
            min_max_normalize(data.get("srd", z)),
            min_max_normalize(data.get("trt", z)),
            min_max_normalize(data.get("roughness", z)),
        ], axis=0).astype(np.float32)

    def build_optical_stack(self, data: Dict, features: Dict) -> np.ndarray:
        """
        Return (6, H, W) optical feature stack.
        Channel order: synth_refl|slope_norm|aspect_norm|
                       shadow_frac|roughness_norm|thermal_proxy
        """
        t = features.get("_optical_tensor")
        if t is not None and t.shape[0] == 6:
            return t.astype(np.float32)

        H = next(iter(data.values())).shape[0]
        W = next(iter(data.values())).shape[1]
        z = np.zeros((H, W), dtype=np.float32)

        return np.stack([
            data.get("synth_reflectance",
                     data.get("reflectance", z)).astype(np.float32),
            min_max_normalize(data.get("slope",   z)),
            min_max_normalize(data.get("aspect",  z)),
            data.get("shadow_fraction",
                     data.get("shadow_mask", z)).astype(np.float32),
            min_max_normalize(data.get("roughness", z)),
            data.get("thermal_proxy", z).astype(np.float32),
        ], axis=0).astype(np.float32)

    def build_patch_dataset(
        self,
        sar_stack: np.ndarray,
        opt_stack: np.ndarray,
        labels: np.ndarray,
        patch_size: int = 64,
        stride: int = 32,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract overlapping patches and return (sar_p, opt_p, labels_1d)."""
        sar_patches, positions = extract_patches(sar_stack, patch_size, stride)
        opt_patches, _         = extract_patches(opt_stack, patch_size, stride)
        lbl_patches, _         = extract_patches(labels[np.newaxis],
                                                  patch_size, stride)
        # Majority-class label per patch
        patch_labels = np.array([
            int(np.bincount(p.flatten().astype(np.int64),
                            minlength=3).argmax())
            for p in lbl_patches[:, 0]
        ])
        log.info("Patches: %d | SAR%s | OPT%s",
                 len(patch_labels), sar_patches.shape, opt_patches.shape)
        return sar_patches, opt_patches, patch_labels

    # ── HELPERS ───────────────────────────────────────────────────────────────

    def _hazard_map(self, data: Dict) -> np.ndarray:
        slope = data.get("slope",   np.zeros((1, 1), np.float32))
        rough = data.get("roughness", np.zeros_like(slope))
        return min_max_normalize(
            0.5 * min_max_normalize(slope) + 0.5 * min_max_normalize(rough))

    def _fallback_extract(self, data: Dict) -> Dict[str, np.ndarray]:
        """Minimal fallback feature extraction without uploaded FE."""
        ref = next(iter(data.values()))
        H, W = ref.shape[:2]
        z    = np.zeros((H, W), np.float32)

        feats = {
            "cpr_norm":         min_max_normalize(data.get("cpr", z)),
            "cpr_anomaly_mask": (data.get("cpr", z) > 1.0).astype(np.float32),
            "cpr_high_mask":    (data.get("cpr", z) > 2.0).astype(np.float32),
            "vol_norm":         min_max_normalize(data.get("vol", z)),
            "shadow_fraction":  data.get("shadow_fraction",
                                          data.get("shadow_mask", z)).astype(np.float32),
            "hazard_map":       self._hazard_map(data),
            "slope_norm":       min_max_normalize(data.get("slope", z)),
            "reflectance_norm": min_max_normalize(
                data.get("synth_reflectance", data.get("reflectance", z))),
        }
        # Store tensors
        feats["_sar_tensor"]    = self.build_sar_stack(data, {})
        feats["_optical_tensor"] = self.build_optical_stack(data, {})
        return feats


# Expose as FeatureExtractor
FeatureExtractor = FeatureExtractorAdapter
