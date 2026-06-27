"""
CryoLunar AI — End-to-End Pipeline Orchestrator
=================================================
Single entry-point that chains all pipeline stages:

  Stage 1  Data Ingestion     → load DFSAR, OHRC, LOLA
  Stage 2  Preprocessing      → calibration, speckle, co-reg, shadow mask
  Stage 3  Feature Extraction → CPR, backscatter, texture, thermal proxy
  Stage 4  Model (Train/Infer)→ CryoLunarNet dual-branch CNN
  Stage 5  Ice Mapping        → probability + uncertainty maps
  Stage 6  Landing Site Rank  → multi-criteria scoring
  Stage 7  Rover Path Plan    → A* / Dijkstra optimal traverse
  Stage 8  GIS Dashboard      → Folium/Plotly interactive map
  Stage 9  Report Generation  → PDF mission report

Usage
-----
  python pipeline.py                         # full pipeline, synthetic data
  python pipeline.py --config my_config.yaml # custom config
  python pipeline.py --skip-train            # inference only (needs checkpoint)
  python pipeline.py --stages 1,2,3          # run specific stages only
"""

import os
import sys
import time
import argparse
import json
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional, List

from src.utils import load_config, setup_logger, ensure_dirs, timestamp_str
from src.data_ingestion import DataIngestion
from src.preprocessing import Preprocessor
from src.feature_extraction import FeatureExtractor
from src.ice_mapper import IceMapper
from src.landing_site_ranker import LandingSiteRanker
from src.path_planner import RoverPathPlanner
from src.report_generator import ReportGenerator

log = setup_logger("pipeline")


# ── PIPELINE CLASS ────────────────────────────────────────────────────────────

class CryoLunarPipeline:
    """
    Master pipeline class for CryoLunar AI.

    Parameters
    ----------
    config_path : path to config.yaml
    synthetic   : force synthetic data (development mode)
    skip_train  : skip model training (use existing checkpoint)
    """

    def __init__(self,
                 config_path: str = "config.yaml",
                 synthetic: bool = True,
                 skip_train: bool = False):
        self.cfg = load_config(config_path)
        self.synthetic = synthetic
        self.skip_train = skip_train
        self.run_id = timestamp_str()

        # Output directories
        out_root = self.cfg.get("project", {}).get("output_dir", "data/outputs")
        self.run_dir = os.path.join(out_root, f"run_{self.run_id}")
        ensure_dirs(
            self.run_dir,
            os.path.join(self.run_dir, "maps"),
            os.path.join(self.run_dir, "reports"),
            os.path.join(self.run_dir, "traverse"),
        )

        log.info("=" * 60)
        log.info("CryoLunar AI Pipeline — Run ID: %s", self.run_id)
        log.info("Output directory: %s", self.run_dir)
        log.info("=" * 60)

        # State shared across stages
        self.raw_data: Dict = {}
        self.processed_data: Dict = {}
        self.features: Dict = {}
        self.model = None
        self.ice_result: Dict = {}
        self.landing_sites: List = []
        self.traverse: Dict = {}

    # ── STAGE RUNNERS ─────────────────────────────────────────────────────────

    def stage_1_ingest(self) -> Dict:
        log.info("── Stage 1: Data Ingestion ──────────────────────────────")
        loader = DataIngestion(self.cfg, synthetic=self.synthetic,
                               height=256, width=256)
        self.raw_data = loader.load_all()
        self._log_arrays(self.raw_data, "Raw data")
        return self.raw_data

    def stage_2_preprocess(self) -> Dict:
        log.info("── Stage 2: Preprocessing ───────────────────────────────")
        prep = Preprocessor(self.cfg)
        self.processed_data = prep.run(self.raw_data)
        self._log_arrays(self.processed_data, "Preprocessed data")
        return self.processed_data

    def stage_3_extract_features(self) -> Dict:
        log.info("── Stage 3: Feature Extraction ──────────────────────────")
        extractor = FeatureExtractor(self.cfg)
        labels = self.raw_data.get("labels")
        self.features = extractor.extract_patches(self.processed_data, labels)
        log.info("  SAR patches     : %s", self.features["sar_patches"].shape)
        log.info("  Optical patches : %s", self.features["optical_patches"].shape)
        if "label_patches" in self.features:
            log.info("  Labels          : %s", self.features["label_patches"].shape)
        return self.features

    def stage_4_train_or_load(self):
        log.info("── Stage 4: Model Training / Loading ─────────────────────")
        ckpt_dir = self.cfg.get("training", {}).get(
            "checkpoint_dir", "data/outputs/checkpoints"
        )
        ckpt_path = os.path.join(ckpt_dir, "best_model.pt")

        if self.skip_train and os.path.exists(ckpt_path):
            log.info("  Loading checkpoint: %s", ckpt_path)
            try:
                import torch
                from src.train import Trainer
                trainer = Trainer(self.cfg)
                self.model = trainer.load_checkpoint(ckpt_path)
                log.info("  Checkpoint loaded successfully.")
            except Exception as e:
                log.warning("  Could not load checkpoint (%s) — skipping model.", e)
                self.model = None
        elif "label_patches" in self.features:
            log.info("  Training CryoLunarNet …")
            try:
                from src.train import Trainer
                trainer = Trainer(self.cfg)
                result = trainer.train(
                    self.features["sar_patches"],
                    self.features["optical_patches"],
                    self.features["label_patches"],
                )
                self.model = result["model"]
                self._save_training_history(result["history"])
                log.info("  Training complete | test_acc=%.3f", result["test_acc"])
            except Exception as e:
                log.warning("  Training failed (%s) — using rule-based fallback.", e)
                self.model = None
        else:
            log.warning("  No labels available and no checkpoint found — "
                        "using rule-based fallback.")
            self.model = None

        return self.model

    def stage_5_ice_mapping(self) -> Dict:
        log.info("── Stage 5: Ice Probability Mapping ─────────────────────")
        mc_passes = self.cfg.get("model", {}).get(
            "uncertainty", {}).get("num_forward_passes", 20)

        mapper = IceMapper(model=self.model, config=self.cfg)
        self.ice_result = mapper.generate_ice_map(
            self.features["sar_tensor"],
            self.features["optical_tensor"],
            mc_passes=mc_passes,
        )

        # Save maps
        maps_dir = os.path.join(self.run_dir, "maps")
        mapper.save_all_outputs(self.ice_result, maps_dir)
        mapper.plot_ice_summary(
            self.ice_result,
            save_path=os.path.join(maps_dir, "ice_summary.png"),
        )
        log.info("  Maps saved to %s", maps_dir)
        return self.ice_result

    def stage_6_landing_sites(self) -> List:
        log.info("── Stage 6: Landing Site Ranking ─────────────────────────")
        ranker = LandingSiteRanker(self.cfg)
        slope = self.processed_data.get("slope",
                np.zeros_like(self.ice_result["ice_prob"]))
        self.landing_sites = ranker.rank(
            ice_prob=self.ice_result["ice_prob"],
            slope=slope,
            shadow_mask=self.processed_data.get(
                "shadow_mask", np.zeros_like(slope)),
        )

        # Save table
        out_path = os.path.join(self.run_dir, "landing_sites.json")
        with open(out_path, "w") as f:
            json.dump(self.landing_sites, f, indent=2, default=float)
        log.info("  %d landing sites ranked → %s",
                 len(self.landing_sites), out_path)

        # Print top 3
        for i, site in enumerate(self.landing_sites[:3]):
            log.info(
                "  Rank %d: score=%.3f  ice=%.3f  slope=%.1f°  row=%d col=%d",
                i + 1, site.get("score", 0), site.get("ice_prob", 0),
                site.get("slope_deg", 0), site.get("row", 0), site.get("col", 0),
            )
        return self.landing_sites

    def stage_7_path_planning(self) -> Dict:
        log.info("── Stage 7: Rover Path Planning ──────────────────────────")
        if len(self.landing_sites) < 2:
            log.warning("  Not enough landing sites for traverse planning.")
            self.traverse = {}
            return {}

        planner = RoverPathPlanner(self.cfg)
        slope = self.processed_data.get("slope",
                np.zeros_like(self.ice_result["ice_prob"]))

        # Plan from rank-1 site to rank-2 site via ice-rich regions
        start = (self.landing_sites[0]["row"], self.landing_sites[0]["col"])
        end = (self.landing_sites[1]["row"], self.landing_sites[1]["col"])

        self.traverse = planner.plan(
            ice_prob=self.ice_result["ice_prob"],
            slope=slope,
            start=start,
            end=end,
        )

        # Save traverse
        trav_dir = os.path.join(self.run_dir, "traverse")
        planner.save_traverse(self.traverse, trav_dir)
        log.info(
            "  Traverse: %d waypoints | %.2f km | est. %.1f hrs",
            len(self.traverse.get("waypoints", [])),
            self.traverse.get("total_distance_km", 0),
            self.traverse.get("estimated_time_hrs", 0),
        )
        return self.traverse

    def stage_8_dashboard(self):
        log.info("── Stage 8: GIS Dashboard ────────────────────────────────")
        try:
            from src.gis_dashboard import GISDashboard
            dash = GISDashboard(self.cfg)
            dash_path = os.path.join(self.run_dir, "reports", "dashboard.html")
            dash.generate_folium_map(
                ice_result=self.ice_result,
                landing_sites=self.landing_sites,
                traverse=self.traverse,
                output_path=dash_path,
            )
            log.info("  Interactive dashboard → %s", dash_path)
        except Exception as e:
            log.warning("  Dashboard generation failed: %s", e)

    def stage_9_report(self):
        log.info("── Stage 9: PDF Report Generation ───────────────────────")
        try:
            reporter = ReportGenerator(self.cfg)
            report_path = os.path.join(
                self.run_dir, "reports", "cryolunar_mission_report.pdf"
            )
            maps_dir = os.path.join(self.run_dir, "maps")
            reporter.generate(
                ice_result=self.ice_result,
                landing_sites=self.landing_sites,
                traverse=self.traverse,
                maps_dir=maps_dir,
                output_path=report_path,
                run_id=self.run_id,
            )
            log.info("  PDF report → %s", report_path)
        except Exception as e:
            log.warning("  Report generation failed: %s", e)

    # ── FULL PIPELINE ─────────────────────────────────────────────────────────

    def run(self, stages: Optional[List[int]] = None) -> Dict:
        """
        Execute the full CryoLunar AI pipeline.

        Parameters
        ----------
        stages : list of stage numbers to run (1–9). None = all.

        Returns
        -------
        dict with summary of all outputs
        """
        run_all = stages is None
        t_start = time.time()

        def should_run(n): return run_all or n in stages

        if should_run(1):  self.stage_1_ingest()
        if should_run(2):  self.stage_2_preprocess()
        if should_run(3):  self.stage_3_extract_features()
        if should_run(4):  self.stage_4_train_or_load()
        if should_run(5):  self.stage_5_ice_mapping()
        if should_run(6):  self.stage_6_landing_sites()
        if should_run(7):  self.stage_7_path_planning()
        if should_run(8):  self.stage_8_dashboard()
        if should_run(9):  self.stage_9_report()

        elapsed = time.time() - t_start
        log.info("=" * 60)
        log.info("Pipeline complete in %.1f seconds.", elapsed)
        log.info("Run directory: %s", self.run_dir)
        log.info("=" * 60)

        return {
            "run_id": self.run_id,
            "run_dir": self.run_dir,
            "ice_result": self.ice_result,
            "landing_sites": self.landing_sites,
            "traverse": self.traverse,
            "elapsed_s": elapsed,
        }

    # ── HELPERS ───────────────────────────────────────────────────────────────

    def _log_arrays(self, data: Dict, label: str):
        log.info("  %s keys: %s", label, list(data.keys()))
        for k, v in data.items():
            if isinstance(v, np.ndarray):
                log.debug("    %s: shape=%s dtype=%s", k, v.shape, v.dtype)

    def _save_training_history(self, history: Dict):
        path = os.path.join(self.run_dir, "training_history.json")
        with open(path, "w") as f:
            json.dump(history, f, indent=2)
        try:
            import matplotlib.pyplot as plt
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4),
                                            facecolor="#111")
            for ax in [ax1, ax2]: ax.set_facecolor("#1a1a1a")

            ax1.plot(history["train_loss"], color="#e74c3c", label="Train")
            ax1.plot(history["val_loss"], color="#3498db", label="Val")
            ax1.set_title("Loss", color="white"); ax1.legend()
            ax1.tick_params(colors="gray")

            ax2.plot(history["train_acc"], color="#e74c3c", label="Train")
            ax2.plot(history["val_acc"], color="#3498db", label="Val")
            ax2.set_title("Accuracy", color="white"); ax2.legend()
            ax2.tick_params(colors="gray")

            plt.tight_layout()
            plt.savefig(os.path.join(self.run_dir, "training_curves.png"),
                        dpi=120, facecolor="#111")
            plt.close()
        except Exception:
            pass


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="CryoLunar AI — Lunar Ice Detection Pipeline"
    )
    parser.add_argument("--config", default="config.yaml",
                        help="Path to config.yaml")
    parser.add_argument("--synthetic", action="store_true", default=True,
                        help="Use synthetic data (development mode)")
    parser.add_argument("--real-data", action="store_true",
                        help="Use real DFSAR/OHRC data from config paths")
    parser.add_argument("--skip-train", action="store_true",
                        help="Skip training, load existing checkpoint")
    parser.add_argument("--stages", type=str, default=None,
                        help="Comma-separated stage numbers, e.g. '1,2,3'")
    args = parser.parse_args()

    if args.real_data:
        args.synthetic = False

    stages = None
    if args.stages:
        stages = [int(s.strip()) for s in args.stages.split(",")]

    pipeline = CryoLunarPipeline(
        config_path=args.config,
        synthetic=args.synthetic,
        skip_train=args.skip_train,
    )
    result = pipeline.run(stages=stages)
    print(f"\n✓ CryoLunar AI pipeline complete | run_id={result['run_id']}")
    print(f"  Output: {result['run_dir']}")
    print(f"  Time:   {result['elapsed_s']:.1f}s")


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(__file__))
    main()