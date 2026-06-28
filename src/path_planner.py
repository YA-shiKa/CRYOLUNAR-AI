"""
CryoLunar AI — Rover Path Planner
====================================
A* and Dijkstra graph-based traverse planning for lunar rover.

Cost function
-------------
edge_cost = w_dist × distance + w_slope × norm_slope
          + w_hazard × hazard + w_comm × (1 − comm_visibility)

Output
------
• Ordered waypoint list (pixel and lat/lon coords)
• Total traverse distance, time estimate, cumulative cost
• JSON + GeoJSON export of traverse path
• Matplotlib visualisation overlay
"""

import numpy as np
import heapq
import json
import logging
import os
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, asdict

from src.utils import setup_logger, ensure_dirs, haversine_distance_m

log = setup_logger("path_planner")


# ── DATA STRUCTURES ───────────────────────────────────────────────────────────

@dataclass
class Waypoint:
    """A single rover waypoint."""
    index: int
    row: int
    col: int
    lat: float
    lon: float
    distance_from_prev_m: float
    cumulative_distance_m: float
    slope_deg: float
    ice_probability: float
    hazard_level: float
    edge_cost: float
    note: str = ""

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class TraversePlan:
    """Complete rover traverse plan."""
    start_site: str
    end_site: str
    algorithm: str
    waypoints: List[Waypoint]
    total_distance_m: float
    total_time_hours: float
    total_cost: float
    max_slope_encountered: float
    mean_ice_probability: float
    feasible: bool
    notes: str = ""

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["waypoints"] = [w.to_dict() for w in self.waypoints]
        return d


# ── GRAPH CONSTRUCTION ────────────────────────────────────────────────────────

def build_traversal_graph(
    slope: np.ndarray,
    hazard_map: np.ndarray,
    shadow_mask: np.ndarray,
    ice_prob: np.ndarray,
    max_slope_deg: float = 15.0,
    pixel_resolution_m: float = 30.0,
    connectivity: int = 8,      # 4 or 8 neighbours
) -> Dict[Tuple[int, int], List[Tuple[float, Tuple[int, int]]]]:
    """
    Build adjacency graph for the rover terrain.

    Each node is a (row, col) pixel.
    Each edge has a cost based on distance, slope, and hazard.
    Pixels exceeding max_slope_deg are blocked (impassable).

    Parameters
    ----------
    slope          : (H, W) slope in degrees
    hazard_map     : (H, W) hazard [0–1]
    shadow_mask    : (H, W) PSR binary mask
    ice_prob       : (H, W) ice probability
    max_slope_deg  : maximum traversable slope
    pixel_resolution_m : metres per pixel
    connectivity   : 4 (cardinal) or 8 (diagonal included)

    Returns
    -------
    graph : adjacency dict (sparse) — NOT materialised in full for large scenes
    (We use lazy computation in A* instead — see AStarPlanner)
    """
    # Return passability mask — actual graph is built lazily
    passable = (slope <= max_slope_deg) & (hazard_map < 0.9)
    return passable


# ── EDGE COST ─────────────────────────────────────────────────────────────────

def edge_cost(
    r1: int, c1: int,
    r2: int, c2: int,
    slope: np.ndarray,
    hazard_map: np.ndarray,
    shadow_mask: np.ndarray,
    weights: Dict[str, float],
    pixel_resolution_m: float = 30.0,
) -> float:
    """
    Compute cost of traversing from (r1,c1) to (r2,c2).

    Cost components:
    1. Distance (diagonal = √2 × resolution)
    2. Slope cost (normalised to [0,1])
    3. Hazard cost [0–1]
    4. Communication penalty (shadowed → harder comms)
    """
    # Distance
    diagonal = (abs(r2 - r1) + abs(c2 - c1)) == 2
    dist_m = pixel_resolution_m * (1.4142 if diagonal else 1.0)

    # Midpoint values
    rm, cm = (r1 + r2) // 2, (c1 + c2) // 2
    H, W = slope.shape
    rm = max(0, min(H - 1, rm))
    cm = max(0, min(W - 1, cm))

    slope_v = float(slope[rm, cm])
    haz_v = float(hazard_map[rm, cm])
    shadow_v = float(shadow_mask[rm, cm])

    # Normalise slope: 0° → 0 cost, max_slope → 1.0
    slope_norm = np.clip(slope_v / 15.0, 0.0, 1.0)
    comm_penalty = shadow_v * 0.5   # shadowed regions have comm penalty

    cost = (
        weights.get("distance", 0.25) * dist_m / pixel_resolution_m
        + weights.get("slope", 0.30) * slope_norm
        + weights.get("hazard", 0.30) * haz_v
        + weights.get("communication_loss", 0.15) * comm_penalty
    )
    return float(cost)


# ── A* PLANNER ───────────────────────────────────────────────────────────────

class AStarPlanner:
    """
    A* path planning over the lunar terrain graph.

    Heuristic: Euclidean distance to goal (admissible for unit-weight graph).

    Parameters
    ----------
    slope, hazard_map, shadow_mask, ice_prob : terrain layers (H, W)
    config : config dict
    """

    def __init__(
        self,
        slope: np.ndarray,
        hazard_map: np.ndarray,
        shadow_mask: np.ndarray,
        ice_prob: np.ndarray,
        config: Dict[str, Any],
        pixel_resolution_m: float = 30.0,
    ):
        self.slope = slope
        self.hazard = hazard_map
        self.shadow = shadow_mask
        self.ice_prob = ice_prob
        self.H, self.W = slope.shape
        self.res = pixel_resolution_m

        pp_cfg = config.get("path_planning", {})
        self.max_slope = pp_cfg.get("max_slope_traversable_deg", 15.0)
        self.weights = pp_cfg.get("cost_weights", {
            "distance": 0.25, "slope": 0.30,
            "hazard": 0.30, "communication_loss": 0.15,
        })
        self.rover_speed = pp_cfg.get("rover_speed_kmh", 0.1)
        self.waypoint_spacing = pp_cfg.get("traverse_waypoint_spacing_m", 50)

        # Passability mask
        self.passable = (
            (slope <= self.max_slope) & (hazard_map < 0.9)
        )
        log.info("AStarPlanner initialised | terrain: %dx%d | passable: %.1f%%",
                 self.H, self.W,
                 100.0 * self.passable.mean())

    def plan(
        self,
        start: Tuple[int, int],
        goal: Tuple[int, int],
    ) -> Optional[List[Tuple[int, int]]]:
        """
        Run A* from start to goal.

        Returns
        -------
        path : ordered list of (row, col) pixel positions, or None if infeasible
        """
        if not self.passable[start] or not self.passable[goal]:
            log.warning("Start or goal in impassable terrain.")
            return None

        def heuristic(a: Tuple[int, int]) -> float:
            return np.sqrt((a[0] - goal[0]) ** 2 + (a[1] - goal[1]) ** 2)

        open_heap: List[Tuple[float, Tuple[int, int]]] = []
        heapq.heappush(open_heap, (0.0 + heuristic(start), start))

        came_from: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {start: None}
        g_score: Dict[Tuple[int, int], float] = {start: 0.0}

        neighbours = self._get_neighbours

        while open_heap:
            _, current = heapq.heappop(open_heap)

            if current == goal:
                return self._reconstruct_path(came_from, current)

            for neighbour in neighbours(current):
                if not self.passable[neighbour]:
                    continue
                e_cost = edge_cost(
                    current[0], current[1],
                    neighbour[0], neighbour[1],
                    self.slope, self.hazard, self.shadow,
                    self.weights, self.res,
                )
                tent_g = g_score[current] + e_cost

                if tent_g < g_score.get(neighbour, float("inf")):
                    came_from[neighbour] = current
                    g_score[neighbour] = tent_g
                    f = tent_g + heuristic(neighbour)
                    heapq.heappush(open_heap, (f, neighbour))

        log.warning("A* failed to find path from %s to %s", start, goal)
        return None

    def _get_neighbours(self, pos: Tuple[int, int]) -> List[Tuple[int, int]]:
        """Return 8-connected passable neighbours."""
        r, c = pos
        neighbours = []
        for dr in [-1, 0, 1]:
            for dc in [-1, 0, 1]:
                if dr == 0 and dc == 0:
                    continue
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.H and 0 <= nc < self.W:
                    neighbours.append((nr, nc))
        return neighbours

    def _reconstruct_path(
        self,
        came_from: Dict,
        current: Tuple[int, int],
    ) -> List[Tuple[int, int]]:
        path = []
        while current is not None:
            path.append(current)
            current = came_from[current]
        return path[::-1]


# ── PATH PLANNER ORCHESTRATOR ─────────────────────────────────────────────────

class RoverPathPlanner:
    """
    High-level rover path planner that calls A* and formats outputs.

    Parameters
    ----------
    config : config dict
    """

    def __init__(self, config: Dict[str, Any]):
        self.cfg = config
        self.pp_cfg = config.get("path_planning", {})
        self.algorithm = self.pp_cfg.get("algorithm", "astar")
        self.rover_speed_kmh = self.pp_cfg.get("rover_speed_kmh", 0.1)
        ensure_dirs(config.get("project", {}).get("output_dir", "data/outputs"))
        log.info("RoverPathPlanner initialised | algorithm=%s", self.algorithm)

    def plan_traverse(
        self,
        terrain: Dict[str, np.ndarray],
        landing_sites: List,   # List[LandingSite]
        ice_prob_map: np.ndarray,
        pixel_resolution_m: float = 30.0,
        spatial_metadata: Optional[Dict] = None,
    ) -> List[TraversePlan]:
        """
        Plan optimal rover traverses between ranked landing sites.

        Plans routes from each site to its nearest high-ice neighbours.

        Parameters
        ----------
        terrain        : dict with 'slope', 'hazard_map', 'shadow_mask'
        landing_sites  : ranked list from LandingSiteRanker
        ice_prob_map   : (H, W) ice probability
        pixel_resolution_m : spatial resolution

        Returns
        -------
        list of TraversePlan objects
        """
        slope = terrain.get("slope", np.zeros((256, 256)))
        hazard = terrain.get("hazard_map", np.zeros_like(slope))
        shadow = terrain.get("shadow_mask", np.zeros_like(slope))

        planner = AStarPlanner(
            slope, hazard, shadow, ice_prob_map,
            self.cfg, pixel_resolution_m,
        )

        plans = []
        # Plan between consecutive top sites
        for i in range(len(landing_sites) - 1):
            s1 = landing_sites[i]
            s2 = landing_sites[i + 1]

            log.info("Planning traverse: %s → %s", s1.site_id, s2.site_id)
            path_pixels = planner.plan(
                (s1.row, s1.col), (s2.row, s2.col))

            plan = self._build_traverse_plan(
                path_pixels,
                s1, s2,
                slope, hazard, shadow, ice_prob_map,
                pixel_resolution_m, spatial_metadata,
            )
            plans.append(plan)

        log.info("Planned %d traverses.", len(plans))
        return plans

    def _build_traverse_plan(
        self,
        path_pixels: Optional[List[Tuple[int, int]]],
        start_site,
        end_site,
        slope: np.ndarray,
        hazard: np.ndarray,
        shadow: np.ndarray,
        ice_prob: np.ndarray,
        pixel_resolution_m: float,
        spatial_metadata: Optional[Dict],
    ) -> TraversePlan:
        """Convert raw pixel path to a structured TraversePlan."""
        if path_pixels is None or len(path_pixels) < 2:
            return TraversePlan(
                start_site=start_site.site_id,
                end_site=end_site.site_id,
                algorithm=self.algorithm,
                waypoints=[],
                total_distance_m=0.0,
                total_time_hours=0.0,
                total_cost=0.0,
                max_slope_encountered=0.0,
                mean_ice_probability=0.0,
                feasible=False,
                notes="No feasible path found",
            )

        # Subsample waypoints to target spacing
        target_spacing_m = self.pp_cfg.get("traverse_waypoint_spacing_m", 50)
        spacing_px = max(1, int(target_spacing_m / pixel_resolution_m))
        sampled = path_pixels[::spacing_px]
        if sampled[-1] != path_pixels[-1]:
            sampled.append(path_pixels[-1])

        H, W = slope.shape
        waypoints = []
        cumulative_m = 0.0
        total_cost = 0.0

        for j, (r, c) in enumerate(sampled):
            if j == 0:
                dist_prev = 0.0
                e_cost = 0.0
            else:
                r_prev, c_prev = sampled[j - 1]
                dr, dc = r - r_prev, c - c_prev
                dist_prev = pixel_resolution_m * np.sqrt(dr ** 2 + dc ** 2)
                e_cost = edge_cost(
                    r_prev, c_prev, r, c,
                    slope, hazard, shadow,
                    self.pp_cfg.get("cost_weights", {}),
                    pixel_resolution_m,
                )
                total_cost += e_cost
            cumulative_m += dist_prev
            lat, lon = self._pixel_to_latlon(r, c, H, W, spatial_metadata)

            waypoints.append(Waypoint(
                index=j,
                row=r, col=c,
                lat=round(lat, 5), lon=round(lon, 5),
                distance_from_prev_m=round(dist_prev, 1),
                cumulative_distance_m=round(cumulative_m, 1),
                slope_deg=round(float(slope[r, c]), 2),
                ice_probability=round(float(ice_prob[r, c]), 3),
                hazard_level=round(float(hazard[r, c]), 3),
                edge_cost=round(e_cost, 4),
            ))

        total_dist = waypoints[-1].cumulative_distance_m
        total_time = (total_dist / 1000.0) / self.rover_speed_kmh

        slopes_on_path = [slope[r, c] for r, c in sampled]
        ice_on_path = [float(ice_prob[r, c]) for r, c in sampled]

        return TraversePlan(
            start_site=start_site.site_id,
            end_site=end_site.site_id,
            algorithm=self.algorithm,
            waypoints=waypoints,
            total_distance_m=round(total_dist, 1),
            total_time_hours=round(total_time, 2),
            total_cost=round(total_cost, 4),
            max_slope_encountered=round(float(max(slopes_on_path)), 2),
            mean_ice_probability=round(float(np.mean(ice_on_path)), 3),
            feasible=True,
            notes=self._traverse_notes(total_dist, total_time, max(slopes_on_path)),
        )

    def _pixel_to_latlon(self, row, col, H, W, spatial_metadata):
        if spatial_metadata and "transform" in spatial_metadata:
            t = spatial_metadata["transform"]
            return t.f + row * t.e, t.c + col * t.a
        lat = -89.9 + (row / H) * 4.9
        lon = -180.0 + (col / W) * 360.0
        return lat, lon

    def _traverse_notes(self, dist_m, time_h, max_slope):
        notes = []
        if dist_m < 500:
            notes.append("Short traverse")
        elif dist_m > 5000:
            notes.append("Long traverse — plan battery/comms carefully")
        if time_h > 24:
            notes.append(f"Multi-day traverse (~{time_h:.0f}h)")
        if max_slope > 10:
            notes.append(f"Steep section encountered ({max_slope:.1f}°)")
        return " | ".join(notes) if notes else "Standard traverse"

    # ── EXPORT ────────────────────────────────────────────────────────────────

    def export_json(
        self,
        plans: List[TraversePlan],
        output_path: str,
    ):
        """Export all traverse plans to JSON."""
        data = {
            "metadata": {
                "mission": "CryoLunar AI | Chandrayaan-4 / LUPEX Planning",
                "algorithm": self.algorithm,
                "team": "Bennett University",
            },
            "traverses": [p.to_dict() for p in plans],
        }
        with open(output_path, "w") as f:
            json.dump(data, f, indent=2)
        log.info("Traverse JSON exported: %s", output_path)

    def export_geojson(
        self,
        plans: List[TraversePlan],
        output_path: str,
    ):
        """Export traverse paths as GeoJSON LineStrings."""
        features = []
        for plan in plans:
            if not plan.feasible or not plan.waypoints:
                continue
            coords = [[w.lon, w.lat] for w in plan.waypoints]
            features.append({
                "type": "Feature",
                "geometry": {"type": "LineString", "coordinates": coords},
                "properties": {
                    "start": plan.start_site,
                    "end": plan.end_site,
                    "distance_m": plan.total_distance_m,
                    "time_hours": plan.total_time_hours,
                    "feasible": plan.feasible,
                },
            })
        geojson = {"type": "FeatureCollection", "features": features}
        with open(output_path, "w") as f:
            json.dump(geojson, f, indent=2)
        log.info("GeoJSON exported: %s", output_path)

    def plot_traverse(
        self,
        plans: List[TraversePlan],
        ice_prob_map: np.ndarray,
        landing_sites: List,
        output_path: str,
    ):
        """Plot rover traverses overlaid on ice probability map."""
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches

        fig, ax = plt.subplots(figsize=(10, 10), facecolor="#0a0a1a")
        im = ax.imshow(ice_prob_map, cmap="YlOrRd", vmin=0, vmax=1,
                       interpolation="bilinear", aspect="auto")
        plt.colorbar(im, ax=ax, label="Ice Probability", fraction=0.046)

        # Plot traverses
        colours = ["cyan", "lime", "orange", "magenta", "yellow"]
        for i, plan in enumerate(plans):
            if not plan.feasible or not plan.waypoints:
                continue
            rows = [w.row for w in plan.waypoints]
            cols = [w.col for w in plan.waypoints]
            colour = colours[i % len(colours)]
            ax.plot(cols, rows, "-", color=colour, linewidth=2.0,
                    alpha=0.85, label=f"{plan.start_site}→{plan.end_site}")

            # Waypoint dots
            ax.scatter(cols[1:-1], rows[1:-1], s=15, color=colour,
                       alpha=0.7, zorder=5)

        # Plot landing sites
        for site in landing_sites:
            ax.scatter(site.col, site.row, s=120, marker="*",
                       color="white", edgecolors="gold", linewidths=1.5,
                       zorder=10)
            ax.annotate(
                f"#{site.rank}", (site.col, site.row),
                color="white", fontsize=7,
                xytext=(5, 5), textcoords="offset points",
            )

        ax.set_title(
            "CryoLunar AI — Rover Traverse Plan\n"
            "Lunar South Polar Region | Chandrayaan-4 / LUPEX",
            color="white", fontsize=12,
        )
        ax.legend(loc="upper right", fontsize=8,
                  facecolor="#1a1a2e", edgecolor="white",
                  labelcolor="white")
        ax.set_facecolor("#0a0a1a")
        ax.tick_params(colors="white")
        for spine in ax.spines.values():
            spine.set_edgecolor("#444")

        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        plt.close()
        log.info("Traverse figure saved: %s", output_path)


# ── STANDALONE TEST ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from src.utils import load_config
    from src.landing_site_ranker import LandingSite

    cfg = load_config("config.yaml")
    planner = RoverPathPlanner(cfg)

    rng = np.random.default_rng(42)
    H, W = 256, 256

    slope = rng.uniform(0, 12, (H, W)).astype(np.float32)
    slope[100:200, 50:200] = rng.uniform(0, 5, (100, 150))   # Easy corridor

    hazard = rng.uniform(0, 0.4, (H, W)).astype(np.float32)
    shadow = (rng.random((H, W)) > 0.7).astype(np.float32)
    ice_prob = rng.random((H, W)).astype(np.float32)

    # Fake landing sites
    s1 = LandingSite(rank=1, site_id="SITE_001", row=110, col=60,
                     lat=-89.8, lon=-10.0, ice_probability=0.85,
                     composite_score=0.92, slope_deg=2.1,
                     slope_score=0.79, hazard_score=0.88,
                     communication_score=0.71, shadow_fraction=0.82,
                     flatness_radius_m=300, uncertainty=0.05,
                     ice_zone="High", terrain_class="Flat PSR Basin (ideal)")
    s2 = LandingSite(rank=2, site_id="SITE_002", row=180, col=180,
                     lat=-89.5, lon=20.0, ice_probability=0.68,
                     composite_score=0.74, slope_deg=4.5,
                     slope_score=0.55, hazard_score=0.72,
                     communication_score=0.65, shadow_fraction=0.55,
                     flatness_radius_m=220, uncertainty=0.09,
                     ice_zone="Medium", terrain_class="Near Crater Edge")

    terrain = {"slope": slope, "hazard_map": hazard, "shadow_mask": shadow}
    plans = planner.plan_traverse(terrain, [s1, s2], ice_prob,
                                  pixel_resolution_m=30.0)

    for plan in plans:
        print(f"\nTraverse: {plan.start_site} → {plan.end_site}")
        print(f"  Feasible   : {plan.feasible}")
        print(f"  Distance   : {plan.total_distance_m:.1f} m")
        print(f"  Time       : {plan.total_time_hours:.2f} h")
        print(f"  Waypoints  : {len(plan.waypoints)}")
        print(f"  Max slope  : {plan.max_slope_encountered:.1f}°")
        print(f"  Notes      : {plan.notes}")

    out = cfg.get("project", {}).get("output_dir", "data/outputs")
    ensure_dirs(out)
    planner.export_json(plans, os.path.join(out, "traverse_test.json"))
    print("\nJSON exported to data/outputs/traverse_test.json")
