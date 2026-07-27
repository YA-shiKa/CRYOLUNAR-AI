# %% [markdown]
# # 🌙 CryoLunar AI — Interactive Demo Notebook
# **Bharatiya Antariksh Hackathon 2026 | Bennett University**
#
# This notebook walks through the complete CryoLunar AI pipeline step-by-step
# using synthetic Chandrayaan-2 DFSAR + OHRC data.
#
# **Pipeline stages:**
# 1. Data Ingestion
# 2. Preprocessing
# 3. Feature Extraction
# 4. Model Training (Mini)
# 5. Ice Probability Mapping
# 6. Landing Site Ranking
# 7. Rover Path Planning
# 8. Evaluation
# 9. GIS Dashboard Export
# 10. PDF Report Generation

# %% [markdown]
# ## 0. Setup & Imports

# %%
import sys
import os
sys.path.insert(0, os.path.abspath(".."))  # Point to project root

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import torch
import warnings
warnings.filterwarnings("ignore")

from src.utils import load_config, setup_logger

# Load configuration
cfg = load_config("../config.yaml")

# Quick-run overrides for notebook demo
cfg["training"]["epochs"]      = 15
cfg["training"]["batch_size"]  = 8
cfg["features"]["patch_size"]  = 32
cfg["features"]["stride"]      = 16

print("✓ CryoLunar AI | Configuration loaded")
print(f"  Project : {cfg['project']['name']}")
print(f"  Device  : {'CUDA' if torch.cuda.is_available() else 'CPU'}")

# %% [markdown]
# ## 1. Data Ingestion
# Load Chandrayaan-2 DFSAR (L + S band + CPR) and OHRC optical imagery.
# Falls back to realistic synthetic data when real DFSAR files are not available.

# %%
from src.data_ingestion import DataIngestion

SCENE_H, SCENE_W = 256, 256

loader = DataIngestion(cfg, synthetic=True, height=SCENE_H, width=SCENE_W)
data   = loader.load_all()

print(f"\n✓ Data loaded — {len(data)} arrays")
print(f"{'Band':<20} {'Shape':<15} {'Min':>8} {'Max':>8}")
print("-" * 55)
for k, v in data.items():
    print(f"{k:<20} {str(v.shape):<15} {v.min():>8.3f} {v.max():>8.3f}")

# %% [markdown]
# ### Visualise raw DFSAR bands

# %%
fig, axes = plt.subplots(1, 4, figsize=(16, 4), facecolor="#0a0a1a")
titles = ["L-band (σ°)", "S-band (σ°)", "CPR Map", "Labels"]
arrays = [data["l_band"], data["s_band"], data["cpr"], data["labels"]]
cmaps  = ["inferno", "inferno", "YlOrRd", "Set1"]

for ax, arr, title, cmap in zip(axes, arrays, titles, cmaps):
    im = ax.imshow(arr, cmap=cmap, interpolation="bilinear")
    ax.set_title(title, color="white", fontsize=11)
    plt.colorbar(im, ax=ax, fraction=0.046)
    ax.set_facecolor("#0a0a1a")
    ax.tick_params(colors="white")

fig.suptitle("CryoLunar AI — Raw Input Data (Synthetic Chandrayaan-2 DFSAR)",
             color="white", fontsize=13)
plt.tight_layout()
plt.savefig("../data/outputs/nb_01_raw_data.png", dpi=120,
            bbox_inches="tight", facecolor=fig.get_facecolor())
plt.show()
print("✓ Figure saved: data/outputs/nb_01_raw_data.png")

# %% [markdown]
# ## 2. Preprocessing

# %%
from src.preprocessing import Preprocessor

prep      = Preprocessor(cfg)
proc_data = prep.run(data)

print(f"\n✓ Preprocessing complete — {len(proc_data)} arrays")

fig, axes = plt.subplots(1, 3, figsize=(14, 4), facecolor="#0a0a1a")
for ax, (key, cmap) in zip(axes, [
        ("l_band", "inferno"), ("shadow_mask", "Blues"), ("slope", "RdYlGn_r")]):
    im = ax.imshow(proc_data[key], cmap=cmap, interpolation="bilinear")
    ax.set_title(f"Processed: {key}", color="white")
    plt.colorbar(im, ax=ax, fraction=0.046)
    ax.set_facecolor("#0a0a1a")
    ax.tick_params(colors="white")

fig.suptitle("Preprocessed SAR + Shadow + Slope", color="white", fontsize=13)
plt.tight_layout()
plt.savefig("../data/outputs/nb_02_preprocessed.png", dpi=120,
            bbox_inches="tight", facecolor=fig.get_facecolor())
plt.show()

# %% [markdown]
# ## 3. Feature Extraction
# Extract ice-discriminative features: CPR anomalies, backscatter bands,
# shadow fraction, GLCM texture, and thermal proxy.

# %%
from src.feature_extraction import FeatureExtractor

fe    = FeatureExtractor(cfg)
feats = fe.extract(proc_data)

print(f"\n✓ Feature extraction — {len(feats)} feature maps")
key_feats = ["cpr_norm", "cpr_anomaly_mask", "shadow_fraction",
             "glcm_contrast", "ice_thermally_stable", "hazard_map"]
print(f"\n{'Feature':<30} {'Shape':<15} {'Min':>8} {'Max':>8}")
print("-" * 63)
for k in key_feats:
    if k in feats:
        v = feats[k]
        print(f"{k:<30} {str(v.shape):<15} {v.min():>8.3f} {v.max():>8.3f}")

# %%
fig, axes = plt.subplots(2, 3, figsize=(16, 9), facecolor="#0a0a1a")
axes = axes.flatten()

plot_feats = [
    ("cpr_norm",           "YlOrRd",   "CPR (normalised)"),
    ("cpr_anomaly_mask",   "hot",       "CPR Anomaly Mask (>1.0)"),
    ("shadow_fraction",    "Blues",     "Shadow Fraction"),
    ("glcm_contrast",      "viridis",   "GLCM Contrast"),
    ("ice_thermally_stable","coolwarm", "Thermally Stable (T<110K)"),
    ("hazard_map",         "Reds",      "Composite Hazard Map"),
]

for ax, (key, cmap, title) in zip(axes, plot_feats):
    if key in feats:
        im = ax.imshow(feats[key], cmap=cmap, interpolation="bilinear")
        ax.set_title(title, color="white", fontsize=10)
        plt.colorbar(im, ax=ax, fraction=0.046)
    ax.set_facecolor("#0a0a1a")
    ax.tick_params(colors="white")

fig.suptitle("CryoLunar AI — Ice-Discriminative Feature Maps", color="white",
             fontsize=13)
plt.tight_layout()
plt.savefig("../data/outputs/nb_03_features.png", dpi=120,
            bbox_inches="tight", facecolor=fig.get_facecolor())
plt.show()
print("✓ Figure saved: data/outputs/nb_03_features.png")

# %% [markdown]
# ### Build feature stacks and extract patches

# %%
sar_stack = fe.build_sar_stack(proc_data, feats)
opt_stack = fe.build_optical_stack(proc_data, feats)

labels_2d = proc_data.get(
    "labels", np.zeros((SCENE_H, SCENE_W), dtype=np.int64))

sar_patches, opt_patches, patch_labels = fe.build_patch_dataset(
    sar_stack, opt_stack, labels_2d,
    patch_size=cfg["features"]["patch_size"],
    stride=cfg["features"]["stride"],
)

print(f"\n✓ Patch dataset built")
print(f"  SAR patches   : {sar_patches.shape}")
print(f"  Optical patches: {opt_patches.shape}")
print(f"  Labels        : {patch_labels.shape}")
print(f"  Class counts  : {np.bincount(patch_labels)}")

# %% [markdown]
# ## 4. Model Architecture

# %%
from src.model import build_model, build_criterion

model     = build_model(cfg, mode="classify")
criterion = build_criterion(cfg)

print("\n✓ CryoLunarNet architecture")
print(f"  Total parameters  : {model.count_parameters():,}")
print(f"  SAR branch in_ch  : 4  (L-band, S-band, CPR, roughness)")
print(f"  Optical branch in_ch: 3  (reflectance, slope, shadow_fraction)")
print(f"  Fusion channels   : 512")
print(f"  Output classes    : 3  (No Ice / Possible / Probable)")
print(f"  Loss function     : Focal Loss (γ=2.0)")
print(f"  Uncertainty       : MC Dropout (50 passes)")

# Quick forward pass test
sar_t = torch.from_numpy(sar_patches[:2]).float()
opt_t = torch.from_numpy(opt_patches[:2]).float()
with torch.no_grad():
    logits = model(sar_t, opt_t)
print(f"\n  Test forward pass : logits shape = {logits.shape}")

# %% [markdown]
# ## 5. Training

# %%
from src.train import Trainer

print("\n⏳ Training CryoLunarNet …")
trainer = Trainer(cfg)
history = trainer.fit(sar_patches, opt_patches, patch_labels)

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4), facecolor="#0a0a1a")
epochs = range(1, len(history["train_loss"]) + 1)

axes[0].plot(epochs, history["train_loss"], color="#00d4ff",
             label="Train Loss", linewidth=2)
axes[0].plot(epochs, history["val_loss"], color="#f39c12",
             label="Val Loss", linewidth=2, linestyle="--")
axes[0].set_title("Loss Curves", color="white")
axes[0].set_xlabel("Epoch", color="white")
axes[0].set_ylabel("Loss", color="white")
axes[0].legend(labelcolor="white", facecolor="#1a1a2e", edgecolor="#444")
axes[0].set_facecolor("#0d0d1f")
axes[0].tick_params(colors="white")

axes[1].plot(epochs, history.get("val_f1", []), color="#27ae60",
             label="Val Macro F1", linewidth=2)
axes[1].plot(epochs, history.get("train_acc", []), color="#9b59b6",
             label="Train Acc", linewidth=2, linestyle="--")
axes[1].set_title("Val F1 & Train Accuracy", color="white")
axes[1].set_xlabel("Epoch", color="white")
axes[1].legend(labelcolor="white", facecolor="#1a1a2e", edgecolor="#444")
axes[1].set_facecolor("#0d0d1f")
axes[1].tick_params(colors="white")

fig.suptitle("Training History", color="white", fontsize=13)
plt.tight_layout()
plt.savefig("../data/outputs/nb_04_training.png", dpi=120,
            bbox_inches="tight", facecolor=fig.get_facecolor())
plt.show()
print(f"✓ Training complete")
print(f"  Final train loss : {history['train_loss'][-1]:.4f}")
print(f"  Final val loss   : {history['val_loss'][-1]:.4f}")
print(f"  Final val F1     : {history['val_f1'][-1]:.4f}")

# %% [markdown]
# ## 6. Ice Probability Map Generation
# Sliding-window inference across the full scene with MC Dropout uncertainty.

# %%
from src.ice_mapper import IceMapper, IceZoneClassifier

mapper = IceMapper(cfg, trainer.model)

print("\n⏳ Generating ice probability map (MC Dropout, 10 passes) …")
ice_result = mapper.generate_ice_map(
    sar_stack, opt_stack, mc_passes=10)

prob_map    = ice_result["prob_map"]
zone_map    = ice_result["zone_map"]
uncertainty = ice_result["uncertainty"]
ice_stats   = ice_result["statistics"]

print("\n✓ Ice map generated")
print(f"\n{'Zone':<40} {'Coverage':>10} {'Mean Prob':>10}")
print("-" * 62)
for zone_name, stat in ice_stats.items():
    print(f"{zone_name:<40} {stat['coverage_pct']:>9.1f}% "
          f"{stat['mean_probability']:>10.3f}")

# %%
ZONE_COLOURS = {0: "#1a1a3e", 1: "#3366cc", 2: "#f5a623", 3: "#27ae60"}
zone_cmap = mcolors.ListedColormap(list(ZONE_COLOURS.values()))
zone_norm = mcolors.BoundaryNorm([0, 1, 2, 3, 4], zone_cmap.N)

n_panels = 3 if uncertainty is not None else 2
fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 6),
                          facecolor="#0a0a1a")

im1 = axes[0].imshow(prob_map, cmap="YlOrRd", vmin=0, vmax=1,
                      interpolation="bilinear")
axes[0].set_title("Ice Probability Map", color="white", fontsize=12)
plt.colorbar(im1, ax=axes[0], label="Probability", fraction=0.046)

im2 = axes[1].imshow(zone_map, cmap=zone_cmap, norm=zone_norm,
                      interpolation="nearest")
axes[1].set_title("Ice Zone Classification", color="white", fontsize=12)
cbar2 = plt.colorbar(im2, ax=axes[1], fraction=0.046)
cbar2.set_ticks([0.5, 1.5, 2.5, 3.5])
cbar2.set_ticklabels(["No Ice", "Low", "Medium", "High"])

if uncertainty is not None:
    im3 = axes[2].imshow(uncertainty, cmap="plasma", interpolation="bilinear")
    axes[2].set_title("Epistemic Uncertainty\n(MC Dropout)", color="white",
                       fontsize=12)
    plt.colorbar(im3, ax=axes[2], label="Entropy", fraction=0.046)

for ax in axes:
    ax.set_facecolor("#0a0a1a")
    ax.tick_params(colors="white")

fig.suptitle(
    "CryoLunar AI — Lunar South Polar Ice Detection\n"
    "Chandrayaan-2 DFSAR + OHRC | Bennett University",
    color="white", fontsize=14,
)
plt.tight_layout()
plt.savefig("../data/outputs/nb_05_ice_map.png", dpi=150,
            bbox_inches="tight", facecolor=fig.get_facecolor())
plt.show()
print("✓ Ice map figure saved: data/outputs/nb_05_ice_map.png")

# %% [markdown]
# ## 7. Landing Site Ranking

# %%
from src.landing_site_ranker import LandingSiteRanker

slope  = proc_data.get("slope",  np.zeros((SCENE_H, SCENE_W)))
hazard = feats.get("hazard_map", np.zeros((SCENE_H, SCENE_W)))
shadow = proc_data.get("shadow_mask", np.zeros((SCENE_H, SCENE_W)))

ranker = LandingSiteRanker(cfg)
sites  = ranker.rank(
    prob_map, zone_map, slope, hazard, shadow,
    uncertainty=uncertainty,
    pixel_resolution_m=cfg["data"]["dfsar"]["resolution_m"],
)

ranker.print_ranking_table(sites)

# %%
fig, ax = plt.subplots(figsize=(10, 10), facecolor="#0a0a1a")
im = ax.imshow(prob_map, cmap="YlOrRd", vmin=0, vmax=1, interpolation="bilinear")
plt.colorbar(im, ax=ax, label="Ice Probability", fraction=0.046)

colours = ["#27ae60", "#2ecc71", "#f39c12", "#e67e22", "#e74c3c"]
for i, site in enumerate(sites):
    c = colours[min(i, len(colours) - 1)]
    ax.scatter(site.col, site.row, s=250, marker="*",
               color=c, edgecolors="white", linewidths=1.2, zorder=10)
    ax.annotate(f"#{site.rank}\n{site.ice_probability*100:.0f}%",
                (site.col, site.row),
                color="white", fontsize=8, fontweight="bold",
                xytext=(8, 8), textcoords="offset points")

ax.set_title(
    "CryoLunar AI — Ranked Landing Sites\n"
    "★ = Site rank | colour = rank order",
    color="white", fontsize=12,
)
ax.set_facecolor("#0a0a1a")
ax.tick_params(colors="white")
plt.tight_layout()
plt.savefig("../data/outputs/nb_06_landing_sites.png", dpi=150,
            bbox_inches="tight", facecolor=fig.get_facecolor())
plt.show()
print(f"✓ {len(sites)} landing sites ranked. Figure saved.")

# %% [markdown]
# ## 8. Rover Path Planning

# %%
from src.path_planner import RoverPathPlanner

planner = RoverPathPlanner(cfg)
terrain = {"slope": slope, "hazard_map": hazard, "shadow_mask": shadow}
top_sites = sites[:min(3, len(sites))]

print(f"\n⏳ Planning A* traverses between top {len(top_sites)} sites …")
plans = planner.plan_traverse(
    terrain, top_sites, prob_map,
    pixel_resolution_m=cfg["data"]["lola_dem"]["resolution_m"],
)

print(f"\n✓ {len(plans)} traverse(s) planned:")
for plan in plans:
    status = "FEASIBLE" if plan.feasible else "INFEASIBLE"
    print(f"  {plan.start_site} → {plan.end_site} | "
          f"{plan.total_distance_m:.0f} m | "
          f"{plan.total_time_hours:.1f} h | "
          f"max slope {plan.max_slope_encountered:.1f}° | [{status}]")

# %%
fig, ax = plt.subplots(figsize=(10, 10), facecolor="#0a0a1a")
im = ax.imshow(prob_map, cmap="YlOrRd", vmin=0, vmax=1, interpolation="bilinear")
plt.colorbar(im, ax=ax, label="Ice Probability", fraction=0.046)

path_colours = ["#00ffff", "#00ff88", "#ffaa00"]
for i, plan in enumerate(plans):
    if not plan.feasible or not plan.waypoints:
        continue
    rows = [w.row for w in plan.waypoints]
    cols = [w.col for w in plan.waypoints]
    c = path_colours[i % len(path_colours)]
    ax.plot(cols, rows, "-", color=c, linewidth=2.5, alpha=0.9,
            label=f"{plan.start_site}→{plan.end_site} "
                  f"({plan.total_distance_m:.0f}m)")
    ax.scatter(cols[1:-1:5], rows[1:-1:5], s=25, color=c, alpha=0.8, zorder=5)

for i, site in enumerate(sites):
    c = ["#27ae60", "#2ecc71", "#f39c12", "#e67e22", "#e74c3c"][
        min(i, 4)]
    ax.scatter(site.col, site.row, s=250, marker="*",
               color=c, edgecolors="white", linewidths=1.2, zorder=10)
    ax.annotate(f"#{site.rank}", (site.col, site.row),
                color="white", fontsize=9, fontweight="bold",
                xytext=(6, 6), textcoords="offset points")

ax.set_title(
    "CryoLunar AI — Rover Traverse Plan\n"
    "Lunar South Polar Region | A* Path Planning",
    color="white", fontsize=12,
)
ax.legend(loc="upper right", fontsize=9,
          facecolor="#1a1a2e", edgecolor="white", labelcolor="white")
ax.set_facecolor("#0a0a1a")
ax.tick_params(colors="white")
plt.tight_layout()
plt.savefig("../data/outputs/nb_07_traverse.png", dpi=150,
            bbox_inches="tight", facecolor=fig.get_facecolor())
plt.show()
print("✓ Traverse figure saved: data/outputs/nb_07_traverse.png")

# %%
# Traverse profile for first feasible plan
feasible = [p for p in plans if p.feasible and p.waypoints]
if feasible:
    plan = feasible[0]
    dists  = [w.cumulative_distance_m / 1000 for w in plan.waypoints]
    slopes = [w.slope_deg for w in plan.waypoints]
    ice_ps = [w.ice_probability for w in plan.waypoints]
    hazards = [w.hazard_level for w in plan.waypoints]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7),
                                     facecolor="#0a0a1a", sharex=True)
    ax1.fill_between(dists, slopes, alpha=0.4, color="#ff6422")
    ax1.plot(dists, slopes, color="#ff6422", linewidth=2)
    ax1.set_ylabel("Slope (°)", color="white")
    ax1.set_title(f"Traverse Profile: {plan.start_site} → {plan.end_site}",
                   color="white")
    ax1.set_facecolor("#0d0d1f"); ax1.tick_params(colors="white")

    ax2.plot(dists, ice_ps, color="#00d4ff", linewidth=2, label="Ice Prob")
    ax2.fill_between(dists, hazards, alpha=0.3, color="#e74c3c")
    ax2.plot(dists, hazards, color="#e74c3c", linewidth=1.5,
              linestyle="--", label="Hazard")
    ax2.set_xlabel("Distance (km)", color="white")
    ax2.set_ylabel("Value [0–1]", color="white")
    ax2.legend(labelcolor="white", facecolor="#1a1a2e", edgecolor="#444")
    ax2.set_facecolor("#0d0d1f"); ax2.tick_params(colors="white")

    plt.tight_layout()
    plt.savefig("../data/outputs/nb_07b_traverse_profile.png", dpi=120,
                bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.show()

# %% [markdown]
# ## 9. Model Evaluation

# %%
from src.evaluate import Evaluator, print_confusion_matrix
import numpy as np

evaluator = Evaluator(cfg, trainer.model)
print("\n⏳ Running evaluation with MC Dropout (10 passes) …")
eval_metrics = evaluator.evaluate_dataset(
    sar_patches, opt_patches, patch_labels, mc_passes=10)

print("\n✓ Evaluation complete")
print(f"  Accuracy      : {eval_metrics['accuracy']:.4f}")
print(f"  Macro F1      : {eval_metrics['macro_f1']:.4f}")
print(f"  Macro Prec.   : {eval_metrics['macro_precision']:.4f}")
print(f"  Macro Recall  : {eval_metrics['macro_recall']:.4f}")
print(f"  ROC-AUC       : {eval_metrics['roc_auc']:.4f}")
print(f"  ECE           : {eval_metrics['ece']:.4f}")

print("\n  Per-class metrics:")
for cls, m in eval_metrics["per_class"].items():
    print(f"    [{cls}] P={m['precision']:.3f} R={m['recall']:.3f} "
          f"F1={m['f1']:.3f} (n={m['support']})")

cm = np.array(eval_metrics["confusion_matrix"])
print_confusion_matrix(cm, ["No Ice", "Possible Ice", "Probable Ice"])

# %%
evaluator.plot_evaluation(eval_metrics, "../data/outputs/nb_08_evaluation.png")
print("✓ Evaluation plot saved: data/outputs/nb_08_evaluation.png")

# %% [markdown]
# ## 10. Export Outputs

# %%
from src.path_planner import RoverPathPlanner
from src.gis_dashboard import DashboardBuilder
from src.report_generator import ReportGenerator
import json, os

os.makedirs("../data/outputs", exist_ok=True)
os.makedirs("../reports", exist_ok=True)

# Export traverse JSON
planner.export_json(plans, "../data/outputs/traverse_plan.json")
planner.export_geojson(plans, "../data/outputs/traverse_plan.geojson")

# Export landing sites JSON
with open("../data/outputs/landing_sites.json", "w") as f:
    json.dump([s.to_dict() for s in sites], f, indent=2)

# Export GeoTIFF ice map
from src.ice_mapper import IceMapper
mapper2 = IceMapper(cfg, trainer.model)
mapper2.export_geotiff(
    prob_map, zone_map, uncertainty,
    "../data/outputs/ice_map.tif")

print("✓ Data exports complete:")
print("   • data/outputs/traverse_plan.json")
print("   • data/outputs/traverse_plan.geojson")
print("   • data/outputs/landing_sites.json")
print("   • data/outputs/ice_map.tif")

# %%
# Export GIS HTML map (requires folium)
builder = DashboardBuilder(cfg)
builder.export_html_map(
    prob_map, zone_map, sites, plans,
    slope=slope, shadow_mask=shadow, uncertainty=uncertainty,
    ice_stats=ice_stats,
    output_path="../data/outputs/cryolunar_map.html",
)

builder.export_plotly_figures(
    sites, ice_stats, plans,
    output_dir="../data/outputs",
)
print("✓ GIS Dashboard exported:")
print("   • data/outputs/cryolunar_map.html")
print("   • data/outputs/fig_radar.html")
print("   • data/outputs/fig_pie.html")
print("   • data/outputs/fig_bar.html")

# %%
# Generate PDF report
rg = ReportGenerator(cfg)
figure_paths = {
    "ice_map":  "../data/outputs/nb_05_ice_map.png",
    "traverse": "../data/outputs/nb_07_traverse.png",
}
pdf_path = rg.generate(
    sites, plans, ice_stats,
    evaluation_metrics=eval_metrics,
    figure_paths=figure_paths,
    output_path="../reports/cryolunar_mission_report.pdf",
)
print(f"\n✓ PDF mission report saved: {pdf_path}")

# %% [markdown]
# ## Summary

# %%
print("\n" + "=" * 65)
print("🌙  CryoLunar AI — Pipeline Complete")
print("=" * 65)
print(f"\nICE ZONE COVERAGE:")
for zone, stat in ice_stats.items():
    bar_len = int(stat["coverage_pct"] / 2)
    bar = "█" * bar_len + "░" * (50 - bar_len)
    print(f"  {zone:<40} {stat['coverage_pct']:>5.1f}% {bar[:20]}")

print(f"\nTOP LANDING SITES:")
for s in sites[:5]:
    print(f"  #{s.rank:<3} {s.site_id:<12} Ice:{s.ice_probability*100:>5.1f}%  "
          f"Score:{s.composite_score:.3f}  {s.terrain_class}")

print(f"\nTRAVERSE PLANS:")
for p in plans:
    print(f"  {p.start_site}→{p.end_site}  {p.total_distance_m:.0f}m  "
          f"{p.total_time_hours:.1f}h  feasible={p.feasible}")

print(f"\nMODEL METRICS:")
print(f"  Accuracy  : {eval_metrics['accuracy']:.4f}")
print(f"  Macro F1  : {eval_metrics['macro_f1']:.4f}")
print(f"  ROC-AUC   : {eval_metrics['roc_auc']:.4f}")

print(f"\nOUTPUT FILES:")
outputs = [
    ("data/outputs/ice_map.png",            "Ice probability map (PNG)"),
    ("data/outputs/ice_map.tif",            "Ice map GeoTIFF"),
    ("data/outputs/landing_sites.json",     "Ranked landing sites"),
    ("data/outputs/traverse_plan.json",     "Rover traverse waypoints"),
    ("data/outputs/traverse_plan.geojson",  "GeoJSON traverse path"),
    ("data/outputs/cryolunar_map.html",     "Interactive GIS dashboard"),
    ("reports/cryolunar_mission_report.pdf","PDF mission report"),
]
for path, desc in outputs:
    full = f"../{path}"
    exists = "✓" if os.path.exists(full) else "✗"
    print(f"  [{exists}] {desc:<40} {path}")

print("=" * 65)
