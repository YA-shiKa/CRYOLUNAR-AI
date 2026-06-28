"""
CryoLunar AI — Feature Extraction Module
==========================================
Computes ice-discriminative features from preprocessed DFSAR + OHRC data:
  - Backscatter maps (L-band, S-band, dual-frequency ratio)
  - CPR (Circular Polarisation Ratio) anomaly maps
  - GLCM texture features
  - Surface roughness index
  - Shadow fraction
  - Thermal proxy (PSR temperature model)
  - Normalised feature stacks ready for CNN input
"""

import numpy as np
import logging
from typing import Dict, Tuple, List, Optional, Any
from scipy.ndimage import (
    uniform_filter,
    gaussian_filter,
    generic_filter,
    label as nd_label,
)

from src.utils import (
    setup_logger,
    min_max_normalize,
    zscore_normalize,
    extract_patches,
)

log = setup_logger("feature_extraction")


def compute_backscatter_features(l_band, s_band):
    features = {}
    features["l_band_norm"] = zscore_normalize(l_band)
    features["s_band_norm"] = zscore_normalize(s_band)
    l_lin = 10.0 ** (l_band / 10.0)
    s_lin = 10.0 ** (s_band / 10.0)
    df_ratio = s_lin / (l_lin + 1e-10)
    features["df_ratio"] = min_max_normalize(df_ratio)
    local_mean = uniform_filter(df_ratio, size=31)
    anomaly = df_ratio - local_mean
    features["df_ratio_anomaly"] = zscore_normalize(anomaly)
    log.debug("Backscatter features computed.")
    return features


def compute_cpr_features(cpr, high_cpr_threshold=1.0, very_high_threshold=2.0, window_size=5):
    features = {}
    cpr_clipped = np.clip(cpr, 0, 5.0)
    features["cpr_norm"] = min_max_normalize(cpr_clipped)
    local_bg = uniform_filter(cpr_clipped, size=window_size * 5)
    features["cpr_anomaly"] = zscore_normalize(cpr_clipped - local_bg)
    features["cpr_binary"] = (cpr_clipped > high_cpr_threshold).astype(np.float32)
    features["cpr_high_mask"] = (cpr_clipped > very_high_threshold).astype(np.float32)
    features["cpr_smoothed"] = min_max_normalize(
        gaussian_filter(cpr_clipped, sigma=window_size // 2).astype(np.float32)
    )
    log.debug("CPR features computed: high_CPR_fraction=%.3f%%", 100 * features["cpr_binary"].mean())
    return features


def compute_glcm_features(image, distances=[1, 3, 5], angles_deg=[0, 45, 90, 135], window_size=7):
    features = {}
    img = min_max_normalize(image)
    img_q = (img * 31).astype(np.uint8).astype(np.float64)
    for d in distances:
        for angle in angles_deg:
            angle_rad = np.radians(angle)
            dy = int(round(d * np.sin(angle_rad)))
            dx = int(round(d * np.cos(angle_rad)))
            shifted = np.roll(np.roll(img_q, -dy, axis=0), -dx, axis=1)
            contrast = uniform_filter((img_q - shifted) ** 2, size=window_size)
            key = f"contrast_d{d}_a{int(angle)}"
            features[key] = min_max_normalize(contrast.astype(np.float32))
    all_contrast = np.stack([v for k, v in features.items() if k.startswith("contrast")], axis=0)
    features["mean_contrast"] = all_contrast.mean(axis=0)
    features["contrast_variance"] = all_contrast.var(axis=0)
    features["homogeneity"] = min_max_normalize(1.0 / (1.0 + features["mean_contrast"]))
    features["local_entropy"] = min_max_normalize(
        generic_filter(img, np.std, size=window_size).astype(np.float32)
    )
    keep = ["mean_contrast", "contrast_variance", "homogeneity", "local_entropy"]
    return {k: features[k] for k in keep}


def compute_shadow_fraction(shadow_mask, window_size=11):
    return uniform_filter(shadow_mask.astype(np.float64), size=window_size).astype(np.float32)


def compute_thermal_proxy(dem, shadow_mask, latitude_map=None, max_stable_temp_k=110.0):
    shadow_contribution = shadow_mask.astype(np.float32)
    gy, gx = np.gradient(dem, 30.0)
    slope = np.degrees(np.arctan(np.sqrt(gx ** 2 + gy ** 2)))
    slope_norm = min_max_normalize(slope)
    if latitude_map is not None:
        lat_contrib = min_max_normalize(np.abs(latitude_map))
    else:
        lat_contrib = np.ones_like(shadow_mask, dtype=np.float32) * 0.7
    thermal_proxy = (0.50 * shadow_contribution + 0.30 * (1 - slope_norm) + 0.20 * lat_contrib)
    return np.clip(thermal_proxy, 0, 1).astype(np.float32)


class FeatureExtractor:
    SAR_FEATURE_KEYS = [
        "l_band_norm", "s_band_norm", "df_ratio",
        "cpr_norm", "cpr_anomaly", "cpr_high_mask",
        "mean_contrast", "local_entropy",
    ]
    OPTICAL_FEATURE_KEYS = [
        "reflectance", "slope_norm", "shadow_fraction",
        "thermal_proxy", "roughness", "homogeneity",
    ]

    def __init__(self, config):
        self.cfg = config
        self.feat_cfg = config.get("features", {})
        log.info("FeatureExtractor initialised.")

    def extract(self, data):
        features = {}
        log.info("Extracting backscatter features...")
        features.update(compute_backscatter_features(data["l_band"], data["s_band"]))
        log.info("Extracting CPR features...")
        cpr_cfg = self.feat_cfg.get("cpr", {})
        features.update(compute_cpr_features(
            data["cpr"],
            high_cpr_threshold=cpr_cfg.get("anomaly_threshold", 1.0),
            very_high_threshold=cpr_cfg.get("high_cpr_threshold", 2.0),
            window_size=cpr_cfg.get("window_size", 5),
        ))
        log.info("Extracting texture features...")
        tex_cfg = self.feat_cfg.get("texture", {})
        features.update(compute_glcm_features(
            data["l_band"], distances=tex_cfg.get("glcm_distances", [1, 3, 5])
        ))
        features["roughness"] = data.get("roughness", np.zeros_like(data["l_band"]))
        log.info("Extracting shadow fraction...")
        sf_cfg = self.feat_cfg.get("shadow_fraction", {})
        features["shadow_fraction"] = compute_shadow_fraction(
            data.get("shadow_mask", np.zeros_like(data["l_band"])),
            window_size=sf_cfg.get("window_size", 11),
        )
        features["reflectance"] = min_max_normalize(
            data.get("reflectance", np.zeros_like(data["l_band"]))
        )
        slope = data.get("slope", np.zeros_like(data["l_band"]))
        features["slope_norm"] = min_max_normalize(np.clip(slope, 0, 45))
        log.info("Extracting thermal proxy...")
        if self.feat_cfg.get("thermal", {}).get("use_temperature_model", True):
            features["thermal_proxy"] = compute_thermal_proxy(
                data.get("dem", np.zeros_like(data["l_band"])),
                data.get("shadow_mask", np.zeros_like(data["l_band"])),
            )
        else:
            features["thermal_proxy"] = np.zeros_like(data["l_band"])

        sar_tensor, optical_tensor = self._build_tensors(features)
        log.info("Feature extraction complete — SAR: %s | Optical: %s",
                 sar_tensor.shape, optical_tensor.shape)
        return {
            "features": features,
            "sar_tensor": sar_tensor,
            "optical_tensor": optical_tensor,
            "feature_names": {"sar": self.SAR_FEATURE_KEYS, "optical": self.OPTICAL_FEATURE_KEYS},
        }

    def _build_tensors(self, features):
        def safe_get(key):
            arr = features.get(key)
            if arr is None:
                ref = next(iter(features.values()))
                arr = np.zeros(ref.shape, dtype=np.float32)
                log.warning("Feature '%s' not found — filling with zeros.", key)
            return arr.astype(np.float32)
        sar_tensor = np.stack([safe_get(k) for k in self.SAR_FEATURE_KEYS], axis=0)
        optical_tensor = np.stack([safe_get(k) for k in self.OPTICAL_FEATURE_KEYS], axis=0)
        return sar_tensor, optical_tensor

    def extract_patches(self, data, labels=None):
        result = self.extract(data)
        patch_size = self.feat_cfg.get("patch_size", 64)
        stride = self.feat_cfg.get("stride", 32)
        sar_patches, positions = extract_patches(result["sar_tensor"], patch_size, stride)
        optical_patches, _ = extract_patches(result["optical_tensor"], patch_size, stride)
        out = {**result, "sar_patches": sar_patches, "optical_patches": optical_patches,
               "positions": positions, "patch_size": patch_size}
        if labels is not None:
            label_patches, _ = extract_patches(labels[np.newaxis], patch_size, stride)
            cp = patch_size // 2
            out["label_patches"] = label_patches[:, 0, cp, cp].astype(np.int64)
        log.info("Patches extracted — N=%d", sar_patches.shape[0])
        return out


def prescreen_ice_candidates(cpr, shadow_mask, slope, cpr_threshold=1.0,
                              max_slope_deg=20.0, min_shadow_fraction=0.3, min_area_px=25):
    cpr_mask = (cpr > cpr_threshold).astype(np.float32)
    slope_mask = (slope < max_slope_deg).astype(np.float32)
    shadow_frac = uniform_filter(shadow_mask.astype(np.float64), size=11)
    shadow_ok = (shadow_frac > min_shadow_fraction).astype(np.float32)
    combined = cpr_mask * slope_mask * shadow_ok
    labeled, n_comp = nd_label(combined)
    for i in range(1, n_comp + 1):
        if (labeled == i).sum() < min_area_px:
            combined[labeled == i] = 0
    log.info("Pre-screening: %.2f%% candidate pixels", 100 * combined.mean())
    return combined.astype(np.float32)


if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from src.utils import load_config, generate_synthetic_dfsar, generate_synthetic_ohrc, generate_synthetic_labels
    from src.preprocessing import Preprocessor

    cfg = load_config("config.yaml")
    raw = {**generate_synthetic_dfsar(256, 256), **generate_synthetic_ohrc(256, 256)}
    labels = generate_synthetic_labels(256, 256)
    prep = Preprocessor(cfg)
    processed = prep.run(raw)
    extractor = FeatureExtractor(cfg)
    result = extractor.extract_patches(processed, labels)

    print("\n=== Feature Extraction Test ===")
    print(f"  SAR patches     : {result['sar_patches'].shape}")
    print(f"  Optical patches : {result['optical_patches'].shape}")
    print(f"  Labels          : {result['label_patches'].shape}")
    print(f"  Unique labels   : {np.unique(result['label_patches'])}")
