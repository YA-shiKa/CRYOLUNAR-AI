"""
CryoLunar AI — Ice Mapper Adapter
====================================
Wraps the uploaded ice_mapper.py (which returns ice_prob/ice_class)
and exposes the pipeline-expected API:

    result = mapper.generate_ice_map(sar, opt, mc_passes=50)
    result["prob_map"]    (H, W) float32  ice probability
    result["zone_map"]    (H, W) int32    0-3 zone classes
    result["uncertainty"] (H, W) float32  epistemic uncertainty
    result["statistics"]  dict            zone coverage stats
    result["coloured_map"] (H, W, 3)     RGB visualisation

Also exposes:
    mapper.save_matplotlib_figure(prob, zone, unc, path)
    mapper.export_geotiff(prob, zone, unc, path, meta)
"""

import os
import numpy as np
import logging
from typing import Dict, Optional, Any
from scipy.ndimage import gaussian_filter

from src.ice_mapper import IceMapper as _UploadedMapper
from src.utils import setup_logger, ensure_dirs, min_max_normalize

log = setup_logger("ice_mapper_adapter")


# ── ZONE DEFINITIONS (match config thresholds) ─────────────────────────────

ZONE_NAMES = {
    0: "No Ice",
    1: "Zone C — Low (<20%)",
    2: "Zone B — Medium (20-45%)",
    3: "Zone A — High (>45%)",
}

ZONE_COLOURS_RGB = {
    0: np.array([0.12, 0.12, 0.25]),
    1: np.array([0.20, 0.40, 0.85]),
    2: np.array([0.95, 0.75, 0.10]),
    3: np.array([0.10, 0.85, 0.35]),
}


class IceMapper:
    """
    Pipeline-facing IceMapper.

    Wraps the uploaded IceMapper and normalises its output format.

    Parameters
    ----------
    config : config dict  (NOTE: positional first, matching pipeline.py)
    model  : trained CryoLunarNet  (NOTE: positional second)

    Also accepts keyword args: IceMapper(model=model, config=cfg)
    """

    def __init__(self, config: Dict[str, Any] = None,
                 model=None, **kwargs):
        # Support both IceMapper(cfg, model) and IceMapper(model=m, config=c)
        if config is None:
            config = kwargs.get("config", {})
        if model is None:
            model = kwargs.get("model", None)

        # Handle swapped-arg case: if config is actually a model
        if hasattr(config, "parameters"):
            config, model = model, config
        if config is None:
            config = {}

        self.cfg  = config
        self._map_cfg = config.get("ice_mapping", {})
        self.device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
        self._inner = _UploadedMapper(model=model, config=config, device=self.device)
        ensure_dirs(config.get("project", {}).get("output_dir", "data/outputs"))
        log.info("IceMapper adapter initialised (device=%s)", self.device)

    def generate_ice_map(
        self,
        sar_stack: np.ndarray,
        optical_stack: np.ndarray,
        spatial_metadata: Optional[Dict] = None,
        mc_passes: int = 50,
    ) -> Dict[str, Any]:
        """
        Generate ice maps and return pipeline-expected dict.

        Returns
        -------
        {
          "prob_map"    : (H, W) float32  [0,1]
          "zone_map"    : (H, W) int32    {0,1,2,3}
          "uncertainty" : (H, W) float32
          "statistics"  : dict per zone
          "coloured_map": (H, W, 3) float32
        }
        """
        raw = self._inner.generate_ice_map(
            sar_stack, optical_stack, mc_passes=mc_passes)

        # Normalise key names
        prob_map = raw.get("ice_prob",
                    raw.get("prob_map",
                        raw.get("probability_map",
                            np.zeros(sar_stack.shape[1:], np.float32))))
        zone_map = raw.get("ice_class",
                    raw.get("zone_map",
                        raw.get("ice_zones", None)))
        uncertainty = raw.get("uncertainty",
                       np.zeros_like(prob_map))

        prob_map = np.clip(prob_map.astype(np.float32), 0.0, 1.0)

        # Rebuild zone map from thresholds if missing or wrong scale
        thresholds = self._map_cfg.get("probability_thresholds", {})
        t_high = thresholds.get("high",   0.75)
        t_med  = thresholds.get("medium", 0.45)
        t_low  = thresholds.get("low",    0.20)

        if zone_map is None:
            zone_map = self._classify(prob_map, t_low, t_med, t_high)
        else:
            zone_map = zone_map.astype(np.int32)
            # If uploaded ice_class uses 0-3 but maps high differently, remap
            # Uploaded: 0=none,1=low,2=med,3=high — same as ours, keep as-is

        # Spatial smoothing
        smooth_cfg = self._map_cfg.get("spatial_smoothing", {})
        if smooth_cfg.get("apply", True):
            prob_map = gaussian_filter(
                prob_map, sigma=smooth_cfg.get("kernel_size", 5) / 2.5)
            prob_map = np.clip(prob_map, 0.0, 1.0)

        statistics = self._compute_stats(prob_map, zone_map)
        coloured   = self._make_colour_map(prob_map, zone_map)

        return {
            "prob_map":     prob_map,
            "zone_map":     zone_map,
            "uncertainty":  uncertainty.astype(np.float32),
            "statistics":   statistics,
            "coloured_map": coloured,
            "spatial_metadata": spatial_metadata,
        }

    def save_matplotlib_figure(
        self,
        prob_map: np.ndarray,
        zone_map: np.ndarray,
        uncertainty: Optional[np.ndarray],
        output_path: str,
    ):
        """Save 3-panel publication figure."""
        import matplotlib.pyplot as plt
        import matplotlib.colors as mcolors

        n = 3 if uncertainty is not None else 2
        fig, axes = plt.subplots(1, n, figsize=(6*n, 6), facecolor="#0a0a1a")

        zone_cmap = mcolors.ListedColormap(
            [v.tolist() for v in ZONE_COLOURS_RGB.values()])
        zone_norm = mcolors.BoundaryNorm([0,1,2,3,4], zone_cmap.N)

        im1 = axes[0].imshow(prob_map, cmap="YlOrRd", vmin=0, vmax=1,
                              interpolation="bilinear")
        axes[0].set_title("Ice Probability Map", color="white", fontsize=12)
        plt.colorbar(im1, ax=axes[0], label="Probability", fraction=0.046)

        im2 = axes[1].imshow(zone_map, cmap=zone_cmap, norm=zone_norm,
                              interpolation="nearest")
        axes[1].set_title("Ice Zone Classification", color="white", fontsize=12)
        cb2 = plt.colorbar(im2, ax=axes[1], fraction=0.046)
        cb2.set_ticks([0.5, 1.5, 2.5, 3.5])
        cb2.set_ticklabels(["No Ice", "Low", "Medium", "High"])

        if uncertainty is not None:
            im3 = axes[2].imshow(uncertainty, cmap="plasma",
                                  interpolation="bilinear")
            axes[2].set_title("Epistemic Uncertainty\n(MC Dropout)",
                               color="white", fontsize=12)
            plt.colorbar(im3, ax=axes[2], label="Entropy", fraction=0.046)

        for ax in axes:
            ax.set_facecolor("#0a0a1a")
            ax.tick_params(colors="white")
            for sp in ax.spines.values():
                sp.set_edgecolor("#444")

        fig.suptitle(
            "CryoLunar AI — Lunar South Polar Ice Detection\n"
            "Chandrayaan-2 DFSAR (Y4R+MPCP) + LOLA 4m DEM | Bennett University",
            color="white", fontsize=13, y=1.02,
        )
        plt.tight_layout()
        ensure_dirs(os.path.dirname(output_path) or ".")
        plt.savefig(output_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        plt.close()
        log.info("Figure saved: %s", output_path)

    def export_geotiff(
        self,
        prob_map: np.ndarray,
        zone_map: np.ndarray,
        uncertainty: Optional[np.ndarray],
        output_path: str,
        spatial_metadata: Optional[Dict] = None,
    ):
        """Export multi-band GeoTIFF (prob / zone / uncertainty)."""
        # Delegate to uploaded mapper if it has export_geotiff
        if hasattr(self._inner, "export_geotiff"):
            try:
                self._inner.export_geotiff(
                    prob_map, zone_map, uncertainty,
                    output_path, spatial_metadata)
                return
            except Exception as e:
                log.warning("Uploaded export_geotiff failed: %s — using fallback", e)

        # Fallback: numpy .npz
        npz_path = output_path.replace(".tif", ".npz")
        save = {"prob_map": prob_map, "zone_map": zone_map}
        if uncertainty is not None:
            save["uncertainty"] = uncertainty
        np.savez_compressed(npz_path, **save)
        log.info("Ice maps saved as .npz (rasterio unavailable): %s", npz_path)

    # ── PRIVATE ────────────────────────────────────────────────────────────

    @staticmethod
    def _classify(prob_map, t_low, t_med, t_high):
        zone = np.zeros_like(prob_map, dtype=np.int32)
        zone[prob_map >= t_low]  = 1
        zone[prob_map >= t_med]  = 2
        zone[prob_map >= t_high] = 3
        return zone

    @staticmethod
    def _compute_stats(prob_map, zone_map):
        total = prob_map.size
        stats = {}
        for z, name in ZONE_NAMES.items():
            mask = zone_map == z
            pct  = 100.0 * mask.sum() / total
            stats[name] = {
                "pixel_count":      int(mask.sum()),
                "coverage_pct":     round(float(pct), 2),
                "mean_probability": round(float(prob_map[mask].mean()), 3)
                                    if mask.any() else 0.0,
            }
        return stats

    @staticmethod
    def _make_colour_map(prob_map, zone_map):
        H, W = prob_map.shape
        rgb  = np.zeros((H, W, 3), dtype=np.float32)
        for z, colour in ZONE_COLOURS_RGB.items():
            mask = zone_map == z
            if mask.any():
                brightness = 0.5 + 0.5 * prob_map[mask]
                rgb[mask]  = colour[np.newaxis, :] * brightness[:, np.newaxis]
        return np.clip(rgb, 0, 1)
