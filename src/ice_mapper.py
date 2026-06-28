"""
CryoLunar AI — Ice Probability Map Generator
=============================================
Generates georeferenced subsurface ice probability maps from trained model.

Workflow
--------
1. Slide CryoLunarNet over full SAR + optical scene in patches
2. Stitch patch predictions into continuous probability map
3. Apply spatial smoothing + minimum-area filtering
4. Classify pixels into High / Medium / Low / No-ice zones
5. Compute MC Dropout uncertainty maps
6. Export to GeoTIFF + colour PNG
"""

import os
import numpy as np
import logging
from pathlib import Path
from typing import Dict, Tuple, Optional, Any

import torch
from scipy.ndimage import gaussian_filter, label as nd_label, binary_fill_holes

from src.utils import (
    setup_logger, extract_patches, stitch_patches,
    min_max_normalize, ensure_dirs,
)

log = setup_logger("ice_mapper")

# Optional rasterio for GeoTIFF export
try:
    import rasterio
    from rasterio.transform import from_bounds
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False
    log.warning("rasterio not installed — GeoTIFF export disabled.")


class IceMapper:
    """
    Inference engine: runs CryoLunarNet over a full scene and outputs
    a continuous ice probability map with uncertainty estimates.

    Parameters
    ----------
    model      : trained CryoLunarNet (or None to use rule-based fallback)
    config     : dict from config.yaml
    device     : torch device string ('cpu' or 'cuda')
    """
    def __init__(self, model=None, config: Dict[str, Any] = None,
                 device: str = "cpu"):
        self.model = model
        self.cfg = config or {}
        self.device = torch.device(device)
        self.im_cfg = self.cfg.get("ice_mapping", {})
        self.feat_cfg = self.cfg.get("features", {})
        if model is not None:
            self.model.to(self.device)
            self.model.eval()
        log.info("IceMapper initialised | device=%s | model=%s",
                 device, "CryoLunarNet" if model else "rule-based")

    # ── PUBLIC API ────────────────────────────────────────────────────────────

    def generate_ice_map(
        self,
        sar_tensor: np.ndarray,
        optical_tensor: np.ndarray,
        mc_passes: int = 50,
        metadata: Optional[Dict] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Generate ice probability and uncertainty maps for a full scene.

        Parameters
        ----------
        sar_tensor     : (C_sar, H, W)
        optical_tensor : (C_opt, H, W)
        mc_passes      : number of MC Dropout forward passes for uncertainty
        metadata       : spatial metadata (CRS, transform) for GeoTIFF export

        Returns
        -------
        dict with:
            ice_prob     : (H, W) — P(ice) in [0, 1]
            uncertainty  : (H, W) — predictive entropy
            ice_class    : (H, W) — 0/1/2/3 (no/low/med/high ice)
            class_labels : dict mapping int → label string
        """
        _, H, W = sar_tensor.shape
        patch_size = self.feat_cfg.get("patch_size", 64)
        stride = self.feat_cfg.get("stride", 32)

        log.info("Generating ice map — scene %dx%d | patch=%d stride=%d",
                 H, W, patch_size, stride)

        if self.model is not None:
            ice_prob, uncertainty = self._nn_inference(
                sar_tensor, optical_tensor, patch_size, stride, mc_passes
            )
        else:
            log.info("No model provided — using rule-based CPR fallback.")
            ice_prob = self._rule_based_ice_prob(sar_tensor)
            uncertainty = np.zeros((H, W), dtype=np.float32)

        # Post-processing
        ice_prob = self._postprocess(ice_prob)
        ice_class = self._classify_pixels(ice_prob)

        result = {
            "ice_prob": ice_prob,
            "uncertainty": uncertainty,
            "ice_class": ice_class,
            "class_labels": {
                0: "No Ice",
                1: "Low Confidence Ice",
                2: "Medium Confidence Ice",
                3: "High Confidence Ice",
            },
        }

        log.info(
            "Ice map complete — high:%.1f%% med:%.1f%% low:%.1f%% none:%.1f%%",
            100 * (ice_class == 3).mean(),
            100 * (ice_class == 2).mean(),
            100 * (ice_class == 1).mean(),
            100 * (ice_class == 0).mean(),
        )
        return result

    def export_geotiff(
        self,
        array: np.ndarray,
        output_path: str,
        metadata: Optional[Dict] = None,
        layer_name: str = "ice_probability",
    ):
        """Export a 2D array as a GeoTIFF."""
        ensure_dirs(os.path.dirname(output_path))
        if HAS_RASTERIO and metadata:
            transform = metadata.get("transform")
            crs = metadata.get("crs", "EPSG:4326")
            with rasterio.open(
                output_path, "w", driver="GTiff",
                height=array.shape[0], width=array.shape[1],
                count=1, dtype=array.dtype,
                crs=crs, transform=transform,
            ) as dst:
                dst.write(array, 1)
                dst.update_tags(layer=layer_name)
            log.info("GeoTIFF exported → %s", output_path)
        else:
            # Fallback: save as numpy
            np_path = output_path.replace(".tif", ".npy")
            np.save(np_path, array)
            log.info("GeoTIFF export unavailable — saved numpy → %s", np_path)

    def save_all_outputs(self, ice_result: Dict, output_dir: str,
                         metadata: Optional[Dict] = None):
        """Export ice probability, class, and uncertainty maps."""
        ensure_dirs(output_dir)
        for key, fname in [
            ("ice_prob", "ice_probability.tif"),
            ("ice_class", "ice_classification.tif"),
            ("uncertainty", "uncertainty_map.tif"),
        ]:
            self.export_geotiff(
                ice_result[key].astype(np.float32),
                os.path.join(output_dir, fname),
                metadata=metadata, layer_name=key,
            )
        # Also save PNG colour map
        self._save_colour_png(
            ice_result["ice_class"],
            os.path.join(output_dir, "ice_classification_colour.png"),
        )
        log.info("All outputs saved to %s", output_dir)

    # ── INFERENCE ─────────────────────────────────────────────────────────────

    def _nn_inference(self, sar_tensor, optical_tensor,
                      patch_size, stride, mc_passes):
        """Run CryoLunarNet in patch-sliding mode and stitch outputs."""
        _, H, W = sar_tensor.shape
        sar_patches, positions = extract_patches(sar_tensor, patch_size, stride)
        opt_patches, _ = extract_patches(optical_tensor, patch_size, stride)

        # Batch inference
        batch_size = 32
        all_ice_prob = []
        all_uncertainty = []

        mc_cfg = self.cfg.get("model", {}).get("uncertainty", {})
        passes = mc_cfg.get("num_forward_passes", mc_passes)

        for i in range(0, len(sar_patches), batch_size):
            sar_b = torch.from_numpy(sar_patches[i:i+batch_size]).to(self.device)
            opt_b = torch.from_numpy(opt_patches[i:i+batch_size]).to(self.device)

            mc_out = self.model.predict_with_uncertainty(sar_b, opt_b, passes)
            all_ice_prob.append(mc_out["ice_prob"].cpu().numpy())
            all_uncertainty.append(mc_out["uncertainty"].cpu().numpy())

        all_ice_prob = np.concatenate(all_ice_prob)
        all_uncertainty = np.concatenate(all_uncertainty)

        # Stitch patch predictions into full scene maps
        ice_map = stitch_patches(all_ice_prob, positions, (H, W), patch_size)
        unc_map = stitch_patches(all_uncertainty, positions, (H, W), patch_size)

        return ice_map, unc_map

    def _rule_based_ice_prob(self, sar_tensor):
        """
        Fallback rule-based ice probability from CPR channel.
        CPR is assumed to be channel index 3 in the SAR tensor.
        """
        cpr = sar_tensor[3] if sar_tensor.shape[0] > 3 else sar_tensor[0]
        cpr_norm = min_max_normalize(cpr)
        return cpr_norm

    # ── POST-PROCESSING ───────────────────────────────────────────────────────

    def _postprocess(self, ice_prob: np.ndarray) -> np.ndarray:
        """Smooth and filter ice probability map."""
        smoothing = self.im_cfg.get("spatial_smoothing", {})
        if smoothing.get("apply", True):
            k = smoothing.get("kernel_size", 5)
            ice_prob = gaussian_filter(ice_prob, sigma=k / 3)

        ice_prob = np.clip(ice_prob, 0, 1)

        # Remove tiny detections below minimum area
        min_area_km2 = self.im_cfg.get("minimum_patch_area_km2", 0.5)
        res_m = self.cfg.get("data", {}).get("dfsar", {}).get("resolution_m", 75)
        px_per_km2 = (1000 / res_m) ** 2
        min_px = max(1, int(min_area_km2 * px_per_km2))

        high_mask = ice_prob > 0.45
        labeled, n = nd_label(high_mask)
        for i in range(1, n + 1):
            if (labeled == i).sum() < min_px:
                ice_prob[labeled == i] *= 0.3   # Suppress, don't zero out

        return ice_prob.astype(np.float32)

    def _classify_pixels(self, ice_prob: np.ndarray) -> np.ndarray:
        """
        Convert continuous probability to integer class map.
        0=no_ice  1=low  2=medium  3=high
        """
        thresholds = self.im_cfg.get("probability_thresholds", {})
        t_high = thresholds.get("high", 0.75)
        t_med = thresholds.get("medium", 0.45)
        t_low = thresholds.get("low", 0.20)

        ice_class = np.zeros(ice_prob.shape, dtype=np.uint8)
        ice_class[ice_prob >= t_low] = 1
        ice_class[ice_prob >= t_med] = 2
        ice_class[ice_prob >= t_high] = 3
        return ice_class

    # ── VISUALISATION ─────────────────────────────────────────────────────────

    def _save_colour_png(self, ice_class: np.ndarray, path: str):
        """Save colour-coded ice classification map as PNG."""
        try:
            import matplotlib.pyplot as plt
            import matplotlib.colors as mcolors

            colours = ["#1a1a2e", "#16213e", "#f5a623", "#e74c3c"]
            cmap = mcolors.ListedColormap(colours)
            bounds = [-0.5, 0.5, 1.5, 2.5, 3.5]
            norm = mcolors.BoundaryNorm(bounds, cmap.N)

            fig, ax = plt.subplots(figsize=(10, 8), facecolor="#0a0a1a")
            im = ax.imshow(ice_class, cmap=cmap, norm=norm, aspect="auto")
            cb = plt.colorbar(im, ax=ax, ticks=[0, 1, 2, 3], fraction=0.046, pad=0.04)
            cb.ax.set_yticklabels(["No Ice", "Low", "Medium", "High"],
                                   color="white", fontsize=10)
            cb.ax.tick_params(colors="white")
            ax.set_title("CryoLunar AI — Ice Classification Map\n"
                         "Lunar South Polar Region (Chandrayaan-2 DFSAR)",
                         color="white", fontsize=13, pad=12)
            ax.set_xlabel("Column (pixels)", color="white")
            ax.set_ylabel("Row (pixels)", color="white")
            ax.tick_params(colors="white")
            for spine in ax.spines.values():
                spine.set_edgecolor("white")
            plt.tight_layout()
            plt.savefig(path, dpi=150, bbox_inches="tight",
                        facecolor="#0a0a1a")
            plt.close()
            log.info("Colour PNG saved → %s", path)
        except Exception as e:
            log.warning("Could not save colour PNG: %s", e)

    def plot_ice_summary(self, ice_result: Dict, save_path: Optional[str] = None):
        """4-panel summary figure: probability, uncertainty, class, histogram."""
        try:
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(1, 4, figsize=(20, 5), facecolor="#0d0d0d")
            fig.suptitle("CryoLunar AI — Ice Detection Summary",
                         color="white", fontsize=14, y=1.02)

            panels = [
                (ice_result["ice_prob"], "Ice Probability", "YlOrRd"),
                (ice_result["uncertainty"], "Predictive Uncertainty", "plasma"),
                (ice_result["ice_class"], "Ice Classification", "RdYlGn"),
            ]
            for ax, (data, title, cmap) in zip(axes[:3], panels):
                ax.set_facecolor("#111")
                im = ax.imshow(data, cmap=cmap, aspect="auto")
                plt.colorbar(im, ax=ax, fraction=0.046)
                ax.set_title(title, color="white", fontsize=10)
                ax.tick_params(colors="gray")

            # Histogram
            axes[3].set_facecolor("#111")
            axes[3].hist(ice_result["ice_prob"].ravel(), bins=50,
                         color="#e74c3c", alpha=0.8, edgecolor="none")
            axes[3].set_title("Ice Probability Distribution", color="white", fontsize=10)
            axes[3].set_xlabel("P(ice)", color="white")
            axes[3].set_ylabel("Pixel Count", color="white")
            axes[3].tick_params(colors="gray")

            plt.tight_layout()
            if save_path:
                plt.savefig(save_path, dpi=150, bbox_inches="tight",
                            facecolor="#0d0d0d")
                log.info("Summary plot saved → %s", save_path)
            plt.close()
        except Exception as e:
            log.warning("Could not generate summary plot: %s", e)


# ── STANDALONE TEST ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from src.utils import (load_config, generate_synthetic_dfsar,
                            generate_synthetic_ohrc, generate_synthetic_labels)
    from src.preprocessing import Preprocessor
    from src.feature_extraction import FeatureExtractor

    cfg = load_config("config.yaml")
    raw = {**generate_synthetic_dfsar(256, 256), **generate_synthetic_ohrc(256, 256)}
    processed = Preprocessor(cfg).run(raw)
    feat = FeatureExtractor(cfg).extract(processed)

    mapper = IceMapper(model=None, config=cfg)
    result = mapper.generate_ice_map(feat["sar_tensor"], feat["optical_tensor"])

    print("\n=== IceMapper Test ===")
    for k, v in result.items():
        if isinstance(v, np.ndarray):
            print(f"  {k:20s}: shape={v.shape}  min={v.min():.3f}  max={v.max():.3f}")

    mapper.save_all_outputs(result, "data/outputs/test_ice_maps")
    print("  Outputs saved to data/outputs/test_ice_maps/")
