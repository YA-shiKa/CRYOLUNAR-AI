"""
CryoLunar AI — Landing Site Ranker
=====================================
Multi-criteria scoring and ranking of candidate landing zones for
Chandrayaan-4 / LUPEX missions.

Scoring Formula
---------------
Score = w_ice × P(ice) + w_slope × S(slope) + w_hazard × S(hazard)
        + w_comm × S(communication)

where each S() is a 0–1 safety score (higher = safer).

Constraints (hard filters before ranking)
-----------------------------------------
• Slope ≤ max_slope_deg (lander tilt limit)
• Flat landing radius ≥ min_flat_radius_m
• Boulder density ≤ max_boulder_density
• Sun visibility ≥ min_sun_visibility_pct (solar power)
"""

import numpy as np
import logging
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field, asdict
from scipy.ndimage import uniform_filter, label as scipy_label

from src.utils import setup_logger, min_max_normalize, ensure_dirs

log = setup_logger("landing_site_ranker")


# ── DATA STRUCTURES ───────────────────────────────────────────────────────────

@dataclass
class LandingSite:
    """Represents a candidate lunar landing site."""
    rank: int
    site_id: str
    row: int                           # Pixel row in scene
    col: int                           # Pixel col in scene
    lat: float = 0.0
    lon: float = 0.0
    ice_probability: float = 0.0
    ice_zone: str = "Unknown"
    slope_deg: float = 0.0
    slope_score: float = 0.0
    hazard_score: float = 0.0
    communication_score: float = 0.0
    shadow_fraction: float = 0.0
    flatness_radius_m: float = 0.0
    composite_score: float = 0.0
    uncertainty: float = 0.0
    terrain_class: str = "Unknown"
    notes: str = ""
    pixel_coords: Tuple[int, int] = field(default_factory=lambda: (0, 0))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ── SCORING FUNCTIONS ─────────────────────────────────────────────────────────

def slope_safety_score(slope_deg: np.ndarray,
                        max_slope: float = 10.0) -> np.ndarray:
    """
    Convert slope (degrees) to a 0–1 safety score.
    Score = 1 at 0°, falls to 0 at max_slope°, stays 0 beyond.
    """
    score = np.clip(1.0 - slope_deg / max_slope, 0.0, 1.0)
    return score.astype(np.float32)


def hazard_clearance_score(hazard_map: np.ndarray) -> np.ndarray:
    """
    Convert hazard map [0=safe, 1=dangerous] to safety score [0–1].
    """
    return (1.0 - np.clip(hazard_map, 0.0, 1.0)).astype(np.float32)


def communication_score(
    shadow_mask: np.ndarray,
    slope: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Proxy for Earth-communication window score.
    Unshaded, low-slope sites near the pole rim get higher visibility.

    In the lunar south polar region, "elevation high points" on crater rims
    have near-continuous Earth line-of-sight — here proxied by:
    1 − shadow_fraction  (lit terrain = better comms potential)
    """
    shadow_frac = uniform_filter(shadow_mask.astype(np.float64), size=11)
    comm = 1.0 - shadow_frac
    if slope is not None:
        # Mild slope bonus for elevated terrain
        elev_bonus = np.clip(slope / 90.0, 0, 0.1)
        comm = np.clip(comm + elev_bonus, 0, 1)
    return comm.astype(np.float32)


def compute_flatness_radius(
    slope: np.ndarray,
    row: int, col: int,
    max_slope_deg: float = 10.0,
    pixel_resolution_m: float = 30.0,
    max_radius_px: int = 20,
) -> float:
    """
    Estimate the radius (metres) of the flat landing zone around a point.
    Expands a circle until slope constraint is violated.
    """
    H, W = slope.shape
    for r in range(1, max_radius_px + 1):
        y_lo = max(0, row - r); y_hi = min(H, row + r + 1)
        x_lo = max(0, col - r); x_hi = min(W, col + r + 1)
        patch = slope[y_lo:y_hi, x_lo:x_hi]
        if patch.max() > max_slope_deg:
            return (r - 1) * pixel_resolution_m
    return max_radius_px * pixel_resolution_m


def classify_terrain(slope: float, shadow: float, ice_prob: float) -> str:
    """Assign a human-readable terrain class to a landing site."""
    if ice_prob >= 0.75 and slope < 5:
        return "Flat PSR Basin (ideal)"
    elif ice_prob >= 0.45 and slope < 8:
        return "Near Crater Edge"
    elif slope > 10:
        return "Steep Terrain"
    elif shadow > 0.8:
        return "Permanently Shadowed Region"
    elif ice_prob >= 0.20:
        return "Marginal Ice Zone"
    else:
        return "No-Ice Terrain"


# ── CANDIDATE GENERATION ──────────────────────────────────────────────────────

def generate_candidate_grid(
    H: int, W: int,
    grid_spacing_px: int = 10,
) -> List[Tuple[int, int]]:
    """
    Generate a grid of candidate (row, col) positions over the scene.

    Parameters
    ----------
    H, W          : scene dimensions
    grid_spacing_px : spacing between candidates in pixels

    Returns
    -------
    list of (row, col) tuples
    """
    candidates = []
    for r in range(grid_spacing_px // 2, H - grid_spacing_px // 2,
                   grid_spacing_px):
        for c in range(grid_spacing_px // 2, W - grid_spacing_px // 2,
                       grid_spacing_px):
            candidates.append((r, c))
    return candidates


# ── MAIN RANKER ───────────────────────────────────────────────────────────────

class LandingSiteRanker:
    """
    Scores and ranks candidate landing sites using multi-criteria analysis.

    Parameters
    ----------
    config : full config dict
    """

    def __init__(self, config: Dict[str, Any]):
        self.cfg = config
        self.ls_cfg = config.get("landing_site", {})
        self.weights = self.ls_cfg.get("scoring_weights", {
            "ice_probability": 0.45,
            "slope_safety": 0.30,
            "hazard_clearance": 0.15,
            "communication_window": 0.10,
        })
        self.constraints = self.ls_cfg.get("constraints", {})
        self.n_top = self.ls_cfg.get("num_top_sites", 10)
        log.info("LandingSiteRanker initialised — top_n=%d", self.n_top)

    def rank(
        self,
        ice_prob_map: np.ndarray,
        zone_map: np.ndarray,
        slope: np.ndarray,
        hazard_map: np.ndarray,
        shadow_mask: np.ndarray,
        uncertainty: Optional[np.ndarray] = None,
        pixel_resolution_m: float = 75.0,
        spatial_metadata: Optional[Dict] = None,
    ) -> List[LandingSite]:
        """
        Execute full ranking pipeline.

        Parameters
        ----------
        ice_prob_map  : (H, W) ice probability
        zone_map      : (H, W) zone classes 0–3
        slope         : (H, W) slope in degrees
        hazard_map    : (H, W) composite hazard [0–1]
        shadow_mask   : (H, W) binary PSR mask
        uncertainty   : (H, W) MC uncertainty (optional)
        pixel_resolution_m : spatial resolution in metres

        Returns
        -------
        ranked list of LandingSite objects (descending score)
        """
        H, W = ice_prob_map.shape
        log.info("Scoring %d × %d scene …", H, W)

        # 1. Component score maps
        s_slope = slope_safety_score(
            slope, self.constraints.get("max_slope_deg", 10.0))
        s_hazard = hazard_clearance_score(hazard_map)
        s_comm = communication_score(shadow_mask, slope)

        # 2. Composite score map
        w = self.weights
        composite = (
            w.get("ice_probability", 0.45) * ice_prob_map
            + w.get("slope_safety", 0.30) * s_slope
            + w.get("hazard_clearance", 0.15) * s_hazard
            + w.get("communication_window", 0.10) * s_comm
        )

        # 3. Hard constraint mask
        constraint_mask = self._apply_constraints(
            slope, shadow_mask, hazard_map)
        composite_masked = composite * constraint_mask

        # 4. Non-maximum suppression — find local peaks
        candidates = self._find_candidate_peaks(
            composite_masked,
            n_candidates=self.n_top * 5,  # Over-generate then filter
            suppression_radius=max(5, int(
                self.constraints.get("min_flat_radius_m", 200)
                / pixel_resolution_m)),
        )

        # 5. Score each candidate
        sites = []
        for i, (row, col) in enumerate(candidates[:self.n_top * 3]):
            ice_p = float(ice_prob_map[row, col])
            slope_v = float(slope[row, col])
            haz_v = float(hazard_map[row, col])
            shadow_v = float(uniform_filter(shadow_mask.astype(np.float64),
                                            size=11)[row, col])
            comm_v = float(s_comm[row, col])
            slope_s = float(s_slope[row, col])
            haz_s = float(s_hazard[row, col])
            comp_s = float(composite_masked[row, col])
            unc_v = float(uncertainty[row, col]) if uncertainty is not None else 0.0

            flat_r = compute_flatness_radius(
                slope, row, col,
                max_slope_deg=self.constraints.get("max_slope_deg", 10.0),
                pixel_resolution_m=pixel_resolution_m,
            )

            # Skip if flat radius too small
            if flat_r < self.constraints.get("min_flat_radius_m", 200):
                continue

            lat, lon = self._pixel_to_latlon(row, col, H, W, spatial_metadata)
            zone_label = {
                0: "No Ice", 1: "Low", 2: "Medium", 3: "High"
            }.get(int(zone_map[row, col]), "Unknown")

            terrain = classify_terrain(slope_v, shadow_v, ice_p)

            site = LandingSite(
                rank=len(sites) + 1,
                site_id=f"SITE_{len(sites)+1:03d}",
                row=row, col=col,
                lat=lat, lon=lon,
                ice_probability=round(ice_p, 3),
                ice_zone=zone_label,
                slope_deg=round(slope_v, 2),
                slope_score=round(slope_s, 3),
                hazard_score=round(haz_s, 3),
                communication_score=round(comm_v, 3),
                shadow_fraction=round(shadow_v, 3),
                flatness_radius_m=round(flat_r, 1),
                composite_score=round(comp_s, 4),
                uncertainty=round(unc_v, 4),
                terrain_class=terrain,
                pixel_coords=(row, col),
                notes=self._generate_notes(ice_p, slope_v, shadow_v, flat_r),
            )
            sites.append(site)

            if len(sites) >= self.n_top:
                break

        # Re-rank by composite score
        sites.sort(key=lambda s: s.composite_score, reverse=True)
        for i, site in enumerate(sites):
            site.rank = i + 1

        log.info("Ranked %d landing sites.", len(sites))
        return sites

    def to_dataframe(self, sites: List[LandingSite]):
        """Convert ranked sites to pandas DataFrame."""
        try:
            import pandas as pd
            records = [s.to_dict() for s in sites]
            return pd.DataFrame(records)
        except ImportError:
            log.warning("pandas not available — returning list of dicts.")
            return [s.to_dict() for s in sites]

    def print_ranking_table(self, sites: List[LandingSite]):
        """Print a formatted ranking table to console."""
        header = (
            f"{'Rank':>4} | {'Site':>10} | {'Lat':>8} | {'Lon':>8} | "
            f"{'Ice%':>6} | {'Zone':>8} | {'Slope°':>7} | "
            f"{'Score':>7} | {'Terrain':<25}"
        )
        print("\n" + "=" * len(header))
        print("CryoLunar AI — Ranked Landing Sites")
        print("=" * len(header))
        print(header)
        print("-" * len(header))
        for s in sites:
            print(
                f"{s.rank:>4} | {s.site_id:>10} | {s.lat:>8.4f} | "
                f"{s.lon:>8.4f} | {s.ice_probability*100:>6.1f} | "
                f"{s.ice_zone:>8} | {s.slope_deg:>7.2f} | "
                f"{s.composite_score:>7.4f} | {s.terrain_class:<25}"
            )
        print("=" * len(header))

    # ── PRIVATE HELPERS ───────────────────────────────────────────────────────

    def _apply_constraints(
        self,
        slope: np.ndarray,
        shadow_mask: np.ndarray,
        hazard_map: np.ndarray,
    ) -> np.ndarray:
        """Build binary feasibility mask from hard constraints."""
        max_slope = self.constraints.get("max_slope_deg", 10.0)
        max_boulder = self.constraints.get("max_boulder_density", 0.15)

        mask = (
            (slope <= max_slope) &
            (hazard_map <= (1.0 - max_boulder))
        ).astype(np.float32)

        return mask

    def _find_candidate_peaks(
        self,
        score_map: np.ndarray,
        n_candidates: int = 50,
        suppression_radius: int = 10,
    ) -> List[Tuple[int, int]]:
        """
        Find local maxima in score map with non-maximum suppression.
        """
        candidates = []
        suppressed = score_map.copy()

        for _ in range(n_candidates):
            if suppressed.max() <= 0:
                break
            row, col = np.unravel_index(suppressed.argmax(), suppressed.shape)
            candidates.append((int(row), int(col)))

            # Suppress neighbourhood
            H, W = suppressed.shape
            r0 = max(0, row - suppression_radius)
            r1 = min(H, row + suppression_radius + 1)
            c0 = max(0, col - suppression_radius)
            c1 = min(W, col + suppression_radius + 1)
            suppressed[r0:r1, c0:c1] = 0.0

        return candidates

    def _pixel_to_latlon(
        self, row: int, col: int,
        H: int, W: int,
        spatial_metadata: Optional[Dict],
    ) -> Tuple[float, float]:
        """Convert pixel coords to lat/lon."""
        if spatial_metadata and "transform" in spatial_metadata:
            t = spatial_metadata["transform"]
            lon = t.c + col * t.a
            lat = t.f + row * t.e
            return float(lat), float(lon)
        # Default: interpolate over south polar region
        lat = -89.9 + (row / H) * 4.9     # -89.9 to -85°
        lon = -180.0 + (col / W) * 360.0
        return round(lat, 5), round(lon, 5)

    def _generate_notes(
        self, ice_p: float, slope: float, shadow: float, flat_r: float
    ) -> str:
        notes = []
        if ice_p >= 0.75:
            notes.append("High ice confidence")
        elif ice_p >= 0.45:
            notes.append("Moderate ice probability")
        if slope < 3:
            notes.append("Excellent terrain slope")
        elif slope < 7:
            notes.append("Good terrain slope")
        if shadow > 0.7:
            notes.append("PSR — thermal ice stability")
        if flat_r >= 500:
            notes.append(f"Large flat zone ({flat_r:.0f}m radius)")
        return " | ".join(notes) if notes else "Standard candidate"


# ── STANDALONE TEST ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from src.utils import load_config

    cfg = load_config("config.yaml")
    ranker = LandingSiteRanker(cfg)

    rng = np.random.default_rng(42)
    H, W = 256, 256

    prob_map = rng.random((H, W), dtype=np.float32)
    # Inject high-prob zones
    prob_map[100:140, 100:140] = 0.88
    prob_map[60:90, 180:210] = 0.72

    zone_map = np.zeros((H, W), dtype=np.int32)
    zone_map[prob_map >= 0.75] = 3
    zone_map[(prob_map >= 0.45) & (prob_map < 0.75)] = 2
    zone_map[(prob_map >= 0.20) & (prob_map < 0.45)] = 1

    slope = rng.uniform(0, 15, (H, W)).astype(np.float32)
    slope[100:140, 100:140] = rng.uniform(0, 3, (40, 40))  # Flat zone

    hazard = rng.uniform(0, 0.5, (H, W)).astype(np.float32)
    shadow = (prob_map > 0.5).astype(np.float32)

    sites = ranker.rank(
        prob_map, zone_map, slope, hazard, shadow,
        pixel_resolution_m=75.0
    )
    ranker.print_ranking_table(sites)
