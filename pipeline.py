"""
CryoLunar AI — End-to-End Pipeline Orchestrator
=================================================
Run modes
---------
  python pipeline.py                          # synthetic, quick demo
  python pipeline.py --real-data              # use DFSAR + LOLA files
  python pipeline.py --real-data --stages 1,2,3,4   # run specific stages
  python pipeline.py --skip-train             # inference only
  python pipeline.py --dash                   # launch Dash at end
  python pipeline.py --epochs 50              # override epochs

Stages
------
  1 = Data Ingestion          5 = Ice Mapping
  2 = Preprocessing           6 = Landing Site Ranking
  3 = Feature Extraction      7 = Rover Path Planning
  4 = Model Training          8 = Evaluation
                              9 = Report & Dashboard
"""

import os, sys, json, argparse, time
import numpy as np
import torch
from pathlib import Path
from typing import Dict, Optional, Any, List, Set

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.utils import load_config, setup_logger, ensure_dirs, timestamp_str
from src.data_ingestion import DataIngestion
from src.preprocessing import Preprocessor
from src.feature_adapter import FeatureExtractor
from src.model_adapter import build_model, build_criterion
from src.train_adapter import Trainer
from src.ice_mapper_adapter import IceMapper
from src.landing_site_ranker import LandingSiteRanker
from src.path_planner import RoverPathPlanner
from src.evaluate import Evaluator
from src.report_generator import ReportGenerator
from src.gis_dashboard import DashboardBuilder

log = setup_logger("pipeline", level="INFO")


class CryoLunarPipeline:
    """
    Full CryoLunar AI pipeline (9 stages).

    When --real-data is used, scene size is determined by the loaded
    DFSAR file dimensions rather than the --scene-height/width args.
    """

    def __init__(self, config_path="config.yaml", synthetic=True,
                 skip_train=False, checkpoint=None,
                 scene_size=(256, 256)):
        self.cfg        = load_config(config_path)
        self.synthetic  = synthetic
        self.skip_train = skip_train
        self.ckpt_path  = checkpoint
        self.H, self.W  = scene_size   # may be overridden after real data loads
        self.device     = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")

        ts = timestamp_str()
        self.run_id  = ts
        self.out_dir = os.path.join(
            self.cfg.get("project", {}).get("output_dir", "data/outputs"),
            f"run_{ts}")
        self.rpt_dir = self.cfg.get("project", {}).get("report_dir", "reports")

        ensure_dirs(
            self.out_dir, self.rpt_dir,
            "data/raw/dfsar/y4r_sp_east", "data/raw/dfsar/y4r_sp_west",
            "data/raw/dfsar/mpcp_sp_east", "data/raw/dfsar/mpcp_sp_west",
            "data/raw/dem", "data/outputs/checkpoints",
        )

        # Pipeline state
        self._data: Dict[str, np.ndarray] = {}
        self._loader: Optional[DataIngestion] = None
        self._model = None
        self._results: Dict[str, Any] = {}
        self._fig_paths: Dict[str, str] = {}
        self._sar_stack:  Optional[np.ndarray] = None
        self._opt_stack:  Optional[np.ndarray] = None
        self._sar_patches: Optional[np.ndarray] = None
        self._opt_patches: Optional[np.ndarray] = None
        self._patch_labels: Optional[np.ndarray] = None
        self._features: Dict[str, np.ndarray] = {}
        self._prob_map: Optional[np.ndarray] = None
        self._zone_map: Optional[np.ndarray] = None
        self._uncertainty: Optional[np.ndarray] = None
        self._ice_stats: Dict = {}
        self._landing_sites: List = []
        self._traverse_plans: List = []
        self._eval_metrics: Dict = {}
        self._spatial_meta: Dict = {}
        self._training_history: Dict = {}

        log.info("="*60)
        log.info("CryoLunar AI Pipeline — Run ID: %s", ts)
        log.info("Output directory: %s", self.out_dir)
        log.info("="*60)

    # ── MAIN RUN ──────────────────────────────────────────────────────────────

    def run(self, stages: Optional[Set[int]] = None,
            launch_dash: bool = False) -> Dict[str, Any]:
        """
        Execute pipeline stages.

        Parameters
        ----------
        stages : set of stage numbers to run (1-9); None = run all
        """
        def should_run(n: int) -> bool:
            return stages is None or n in stages

        t0 = time.time()

        if should_run(1):
            log.info("── Stage 1: Data Ingestion ──────────────────────────────")
            self._ingest()

        if should_run(2):
            log.info("── Stage 2: Preprocessing ───────────────────────────────")
            self._preprocess()

        if should_run(3):
            log.info("── Stage 3: Feature Extraction ──────────────────────────")
            self._extract_features()

        if should_run(4):
            log.info("── Stage 4: Model Training ──────────────────────────────")
            self._train_or_load()

        if should_run(5):
            log.info("── Stage 5: Ice Probability Mapping ─────────────────────")
            self._ice_mapping()

        if should_run(6):
            log.info("── Stage 6: Landing Site Ranking ────────────────────────")
            self._rank_sites()

        if should_run(7):
            log.info("── Stage 7: Rover Path Planning ─────────────────────────")
            self._path_planning()

        if should_run(8):
            log.info("── Stage 8: Evaluation ──────────────────────────────────")
            self._evaluate()

        if should_run(9):
            log.info("── Stage 9: Report & Dashboard ──────────────────────────")
            self._report_and_dashboard(launch_dash)

        elapsed = time.time() - t0
        log.info("Pipeline complete in %.1f s (stages %s)",
                 elapsed,
                 str(sorted(stages)) if stages else "all")
        return self._results

    # ── STAGE IMPLEMENTATIONS ─────────────────────────────────────────────────

    def _ingest(self):
        self._loader = DataIngestion(
            self.cfg, synthetic=self.synthetic,
            height=self.H, width=self.W)
        self._data = self._loader.load_all()

        # Update H/W from what was actually loaded (real data sets its own size)
        self.H = self._loader.height
        self.W = self._loader.width
        self._spatial_meta = self._loader.get_metadata()

        self._sar_stack, self._opt_stack = self._loader.get_band_stack()
        log.info("  Loaded: SAR%s  OPT%s  (H=%d W=%d)",
                 self._sar_stack.shape, self._opt_stack.shape,
                 self.H, self.W)

    def _preprocess(self):
        if not self._data:
            raise RuntimeError("Stage 1 must run before Stage 2")
        prep = Preprocessor(self.cfg)
        self._data = prep.run(self._data)
        log.info("  Preprocessing complete")

    def _extract_features(self):
        if not self._data:
            raise RuntimeError("Stage 1 must run before Stage 3")
        if self._sar_stack is None:
            self._sar_stack, self._opt_stack = self._loader.get_band_stack()

        fe    = FeatureExtractor(self.cfg)
        feats = fe.extract(self._data)
        self._features = feats

        patch_size = self.cfg.get("features", {}).get("patch_size", 64)
        stride     = self.cfg.get("features", {}).get("stride", 32)

        labels = self._data.get("labels",
                     np.zeros((self.H, self.W), dtype=np.int64))
        self._sar_patches, self._opt_patches, self._patch_labels = \
            fe.build_patch_dataset(
                self._sar_stack, self._opt_stack, labels,
                patch_size=patch_size, stride=stride)

        log.info("  Patches: SAR%s  OPT%s  labels%s",
                 self._sar_patches.shape,
                 self._opt_patches.shape,
                 self._patch_labels.shape)

    def _train_or_load(self):
        if self._sar_patches is None:
            raise RuntimeError("Stage 3 must run before Stage 4")

        ckpt_dir  = self.cfg.get("training", {}).get(
            "checkpoint_dir", "data/outputs/checkpoints")
        best_ckpt = os.path.join(ckpt_dir, "best_model.pt")
        load_path = self.ckpt_path or (best_ckpt if self.skip_train else None)

        if load_path and os.path.exists(load_path):
            log.info("  Loading checkpoint: %s", load_path)
            n_sar = self._sar_patches.shape[1]
            n_opt = self._opt_patches.shape[1]
            # Build model matching actual channel counts
            cfg2 = json.loads(json.dumps(self.cfg, default=str))
            cfg2.setdefault("model", {}).setdefault("sar_branch", {})
            cfg2.setdefault("model", {}).setdefault("optical_branch", {})
            cfg2["model"]["sar_branch"]["in_channels"]     = n_sar
            cfg2["model"]["optical_branch"]["in_channels"] = n_opt
            self._model = build_model(cfg2, mode="classify")
            state = torch.load(load_path, map_location=self.device)
            self._model.load_state_dict(
                state.get("model_state", state), strict=False)
            self._model.to(self.device).eval()
            self._training_history = state.get("history", {})
            log.info("  Checkpoint loaded.")
            return

        trainer = Trainer(self.cfg)
        self._training_history = trainer.fit(
            self._sar_patches, self._opt_patches, self._patch_labels)
        self._model = trainer.model
        self._results["training_history"] = self._training_history
        self._save_training_plot()

        hist_json = os.path.join(self.out_dir, "training_history.json")
        with open(hist_json, "w") as f:
            json.dump({k: [float(x) for x in v]
                       for k, v in self._training_history.items()
                       if isinstance(v, list)}, f, indent=2)

        # Save best model to standard checkpoint path so --skip-train works
        best_ckpt = os.path.join(ckpt_dir, "best_model.pt")
        torch.save({
            "model_state": self._model.state_dict(),
            "history": self._training_history,
        }, best_ckpt)
        log.info("  Model saved to %s", best_ckpt)

    def _ice_mapping(self):
        if self._model is None:
            raise RuntimeError("Stage 4 must run before Stage 5")

        mc = (self.cfg.get("model", {})
                      .get("uncertainty", {})
                      .get("num_forward_passes", 50))

        mapper = IceMapper(config=self.cfg, model=self._model)
        res = mapper.generate_ice_map(
            self._sar_stack, self._opt_stack,
            spatial_metadata=self._spatial_meta, mc_passes=mc)

        self._prob_map    = res["prob_map"]
        self._zone_map    = res["zone_map"]
        self._uncertainty = res["uncertainty"]
        self._ice_stats   = res["statistics"]
        self._results["ice_statistics"] = self._ice_stats

        ice_png = os.path.join(self.out_dir, "ice_map.png")
        ice_tif = os.path.join(self.out_dir, "ice_map.tif")
        mapper.save_matplotlib_figure(
            self._prob_map, self._zone_map, self._uncertainty, ice_png)
        mapper.export_geotiff(
            self._prob_map, self._zone_map, self._uncertainty,
            ice_tif, self._spatial_meta)
        self._fig_paths["ice_map"] = ice_png
        log.info("  Ice map saved: %s", ice_png)

        for zone, stat in self._ice_stats.items():
            log.info("    %-36s %.1f%%", zone, stat["coverage_pct"])

    def _rank_sites(self):
        if self._prob_map is None:
            raise RuntimeError("Stage 5 must run before Stage 6")

        slope  = self._data.get("slope",   np.zeros((self.H, self.W)))
        hazard = self._features.get("hazard_map",
                     np.zeros((self.H, self.W)))
        shadow = self._data.get("shadow_mask",
                     np.zeros((self.H, self.W)))

        # Ensure all arrays match prob_map shape
        H, W = self._prob_map.shape
        from src.data_ingestion import _resize_to_target
        for name, arr in [("slope", slope), ("hazard", hazard),
                           ("shadow", shadow)]:
            if arr.shape != (H, W):
                log.warning("  Resizing %s %s → %s", name, arr.shape, (H, W))
        slope  = _resize_to_target(slope,  H, W)
        hazard = _resize_to_target(hazard, H, W)
        shadow = _resize_to_target(shadow, H, W)

        ranker = LandingSiteRanker(self.cfg)
        self._landing_sites = ranker.rank(
            self._prob_map, self._zone_map,
            slope, hazard, shadow,
            uncertainty=self._uncertainty,
            pixel_resolution_m=float(
                self.cfg["data"]["dfsar"]["resolution_m"]),
            spatial_metadata=self._spatial_meta,
        )
        self._results["landing_sites"] = self._landing_sites
        ranker.print_ranking_table(self._landing_sites)

        out_json = os.path.join(self.out_dir, "landing_sites.json")
        with open(out_json, "w") as f:
            json.dump([s.to_dict() for s in self._landing_sites], f, indent=2)

        try:
            import pandas as pd
            df = ranker.to_dataframe(self._landing_sites)
            df.to_csv(os.path.join(self.out_dir, "landing_sites.csv"),
                      index=False)
        except Exception:
            pass

    def _path_planning(self):
        if not self._landing_sites:
            log.warning("  No landing sites — skipping path planning.")
            self._traverse_plans = []
            return

        H, W = self._prob_map.shape
        from src.data_ingestion import _resize_to_target
        slope  = _resize_to_target(
            self._data.get("slope",   np.zeros((self.H, self.W))), H, W)
        hazard = _resize_to_target(
            self._features.get("hazard_map", np.zeros((self.H, self.W))), H, W)
        shadow = _resize_to_target(
            self._data.get("shadow_mask", np.zeros((self.H, self.W))), H, W)

        planner = RoverPathPlanner(self.cfg)
        terrain = {"slope": slope, "hazard_map": hazard, "shadow_mask": shadow}
        self._traverse_plans = planner.plan_traverse(
            terrain, self._landing_sites[:3], self._prob_map,
            pixel_resolution_m=float(
                self.cfg["data"]["lola_dem"]["resolution_m"]),
            spatial_metadata=self._spatial_meta,
        )
        self._results["traverse_plans"] = self._traverse_plans

        planner.export_json(self._traverse_plans,
                             os.path.join(self.out_dir, "traverse_plan.json"))
        planner.export_geojson(self._traverse_plans,
                                os.path.join(self.out_dir,
                                             "traverse_plan.geojson"))
        trav_fig = os.path.join(self.out_dir, "traverse_map.png")
        planner.plot_traverse(self._traverse_plans, self._prob_map,
                               self._landing_sites, trav_fig)
        self._fig_paths["traverse"] = trav_fig

    def _evaluate(self):
        if self._model is None or self._sar_patches is None:
            log.warning("  Skipping evaluation — no model or patches.")
            return

        mc = (self.cfg.get("model", {}).get("uncertainty", {})
                       .get("num_forward_passes", 50))
        ev = Evaluator(self.cfg, self._model, self.device)
        self._eval_metrics = ev.evaluate_dataset(
            self._sar_patches, self._opt_patches,
            self._patch_labels, mc_passes=mc, batch_size=32)
        self._results["evaluation"] = self._eval_metrics

        eval_fig = os.path.join(self.out_dir, "evaluation_plot.png")
        ev.plot_evaluation(self._eval_metrics, eval_fig)
        self._fig_paths["evaluation"] = eval_fig

        out_json = os.path.join(self.out_dir, "evaluation_metrics.json")
        with open(out_json, "w") as f:
            json.dump({k: v for k, v in self._eval_metrics.items()
                       if k not in ("fpr", "tpr")}, f, indent=2)

        log.info("  acc=%.4f  F1=%.4f  AUC=%.4f  ECE=%.4f",
                 self._eval_metrics.get("accuracy", 0),
                 self._eval_metrics.get("macro_f1", 0),
                 self._eval_metrics.get("roc_auc", 0),
                 self._eval_metrics.get("ece", 0))

    def _report_and_dashboard(self, launch_dash: bool):
        rg = ReportGenerator(self.cfg)
        pdf_path = os.path.join(self.rpt_dir, "cryolunar_mission_report.pdf")
        rg.generate(
            self._landing_sites, self._traverse_plans,
            self._ice_stats, self._eval_metrics,
            figure_paths=self._fig_paths, output_path=pdf_path)
        self._results["report_path"] = pdf_path

        builder = DashboardBuilder(self.cfg)
        html_path = os.path.join(self.out_dir, "cryolunar_map.html")
        builder.export_html_map(
            self._prob_map if self._prob_map is not None
            else np.zeros((self.H, self.W), np.float32),
            self._zone_map if self._zone_map is not None
            else np.zeros((self.H, self.W), np.int32),
            self._landing_sites, self._traverse_plans,
            slope=self._data.get("slope"),
            shadow_mask=self._data.get("shadow_mask"),
            uncertainty=self._uncertainty,
            ice_stats=self._ice_stats,
            output_path=html_path,
            spatial_metadata=self._spatial_meta,
        )
        self._results["html_map_path"] = html_path

        builder.export_plotly_figures(
            self._landing_sites, self._ice_stats,
            self._traverse_plans, self.out_dir)

        self._print_summary()

        if launch_dash:
            builder.launch_dash({
                "landing_sites":   self._landing_sites,
                "ice_statistics":  self._ice_stats,
                "traverse_plans":  self._traverse_plans,
            })

    # ── HELPERS ───────────────────────────────────────────────────────────────

    def _save_training_plot(self):
        try:
            import matplotlib.pyplot as plt
            h = self._training_history
            if not h.get("train_loss"):
                return
            epochs = range(1, len(h["train_loss"]) + 1)
            fig, axes = plt.subplots(1, 2, figsize=(12, 4), facecolor="#0a0a1a")
            axes[0].plot(epochs, h["train_loss"], "#00d4ff", label="Train", lw=2)
            axes[0].plot(epochs, h["val_loss"],   "#f39c12", label="Val",
                          lw=2, ls="--")
            axes[0].set_title("Loss", color="white")
            axes[0].legend(labelcolor="white",
                            facecolor="#1a1a2e", edgecolor="#444")
            axes[0].set_facecolor("#0d0d1f")
            axes[0].tick_params(colors="white")

            val_metric = h.get("val_f1", h.get("val_acc", []))
            if val_metric:
                axes[1].plot(epochs, val_metric, "#27ae60", label="Val F1/Acc",
                              lw=2)
                axes[1].set_title("Val Metric", color="white")
                axes[1].legend(labelcolor="white",
                                facecolor="#1a1a2e", edgecolor="#444")
                axes[1].set_facecolor("#0d0d1f")
                axes[1].tick_params(colors="white")

            fig.suptitle("CryoLunar AI — Training History", color="white")
            plt.tight_layout()
            path = os.path.join(self.out_dir, "training_history.png")
            plt.savefig(path, dpi=120, bbox_inches="tight",
                        facecolor=fig.get_facecolor())
            plt.close()
            self._fig_paths["training"] = path
        except Exception as e:
            log.warning("Training plot failed: %s", e)

    def _print_summary(self):
        log.info("\n" + "="*60)
        log.info("CRYOLUNAR AI — PIPELINE SUMMARY")
        log.info("="*60)
        log.info("ICE ZONES:")
        for zone, stat in self._ice_stats.items():
            log.info("  %-36s %5.1f%%  (mean prob %.3f)",
                     zone, stat["coverage_pct"], stat["mean_probability"])
        log.info("\nTOP LANDING SITES:")
        for s in self._landing_sites[:5]:
            log.info("  #%-2d %-12s ice=%5.1f%%  slope=%4.1f deg  "
                     "score=%.4f  %s",
                     s.rank, s.site_id,
                     s.ice_probability*100, s.slope_deg,
                     s.composite_score, s.terrain_class)
        log.info("\nTRAVERSES:")
        for p in self._traverse_plans:
            log.info("  %s->%s  %dm  %.1fh  [%s]",
                     p.start_site, p.end_site,
                     p.total_distance_m, p.total_time_hours,
                     "OK" if p.feasible else "INFEASIBLE")
        if self._eval_metrics:
            log.info("\nMODEL METRICS:")
            log.info("  acc=%.4f  F1=%.4f  AUC=%.4f  ECE=%.4f",
                     self._eval_metrics.get("accuracy", 0),
                     self._eval_metrics.get("macro_f1", 0),
                     self._eval_metrics.get("roc_auc", 0),
                     self._eval_metrics.get("ece", 0))
        log.info("\nOUTPUT FILES: %s", self.out_dir)
        for desc, fname in [
            ("Ice map PNG",      "ice_map.png"),
            ("Ice map GeoTIFF",  "ice_map.tif"),
            ("Landing sites",    "landing_sites.json"),
            ("Traverse JSON",    "traverse_plan.json"),
            ("GIS dashboard",    "cryolunar_map.html"),
            ("PDF report",       os.path.join("..", "..", self.rpt_dir,
                                              "cryolunar_mission_report.pdf")),
        ]:
            path = os.path.join(self.out_dir, fname) \
                   if not fname.startswith("..") else fname
            log.info("  [%s] %s",
                     "OK" if os.path.exists(path) else "  ", desc)
        log.info("="*60)


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="CryoLunar AI — Lunar South Polar Ice Detection Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--config",        default="config.yaml")
    p.add_argument("--synthetic",     action="store_true", default=False,
                   help="Force synthetic data (no real files needed)")
    p.add_argument("--real-data",     action="store_true",
                   help="Use real DFSAR + LOLA files from data/raw/")
    p.add_argument("--skip-train",    action="store_true",
                   help="Skip training; load best_model.pt checkpoint")
    p.add_argument("--checkpoint",    default=None,
                   help="Explicit checkpoint path (.pt file)")
    p.add_argument("--stages",        default=None,
                   help="Comma-separated stage numbers to run "
                        "(e.g. 1,2,3,4). Default: all stages.")
    p.add_argument("--scene-height",  type=int, default=256,
                   help="Scene H in pixels (synthetic mode only)")
    p.add_argument("--scene-width",   type=int, default=256,
                   help="Scene W in pixels (synthetic mode only)")
    p.add_argument("--dash",          action="store_true",
                   help="Launch interactive Dash app after pipeline")
    p.add_argument("--epochs",        type=int, default=None,
                   help="Override training epochs from config")
    p.add_argument("--batch-size",    type=int, default=None,
                   help="Override batch size from config")
    return p.parse_args()


def main():
    args = parse_args()
    cfg  = load_config(args.config)
    if args.epochs:     cfg["training"]["epochs"]     = args.epochs
    if args.batch_size: cfg["training"]["batch_size"] = args.batch_size

    # Parse stages
    stages = None
    if args.stages:
        try:
            stages = set(int(s.strip()) for s in args.stages.split(","))
        except ValueError:
            print(f"ERROR: --stages must be comma-separated integers, "
                  f"got '{args.stages}'")
            sys.exit(1)

    # Determine synthetic vs real
    use_synthetic = args.synthetic or not args.real_data

    pipeline = CryoLunarPipeline(
        config_path  = args.config,
        synthetic    = use_synthetic,
        skip_train   = args.skip_train,
        checkpoint   = args.checkpoint,
        scene_size   = (args.scene_height, args.scene_width),
    )
    pipeline.run(stages=stages, launch_dash=args.dash)


if __name__ == "__main__":
    main()
