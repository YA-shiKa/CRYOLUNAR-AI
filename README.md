# 🌙 CryoLunar AI

**Subsurface Ice Detection in Lunar South Polar Regions**  
*Bharatiya Antariksh Hackathon 2026 | Bennett University*

---

## Team

| Member | Role |
|---|---|
| Maligi Yashika (Team Leader) | ML Architecture, Pipeline Orchestration |
| VS Santhosh | SAR Processing, Feature Engineering |
| Shagun Gaur | GIS Dashboard, Report Generation |

---

## Problem Statement

Detection and Characterization of Subsurface Ice in Lunar South Polar Regions Using Chandrayaan-2 Radar and Imagery Data for Landing Site and Rover Traverse Planning.

---

## What CryoLunar AI Does

CryoLunar AI is an end-to-end AI/ML pipeline that:

1. **Ingests** Chandrayaan-2 DFSAR dual-frequency (L & S band) SAR data and OHRC optical imagery from the ISRO PRADAN portal
2. **Preprocesses** raw data (radiometric calibration, Lee speckle filter, SAR-optical co-registration, shadow mask, terrain correction)
3. **Extracts** ice-discriminative features (CPR anomaly maps, backscatter, roughness, shadow fraction, GLCM texture, thermal proxy)
4. **Classifies** subsurface ice probability using a Dual-Branch CNN with Attention Fusion and MC Dropout uncertainty quantification
5. **Maps** georeferenced ice probability across the full south polar scene (Zone A/B/C confidence zones)
6. **Ranks** safe landing sites using multi-criteria scoring (ice probability + slope safety + hazard + communication)
7. **Plans** optimal rover traverses using A* graph traversal
8. **Reports** mission-ready outputs: GeoTIFF maps, JSON traverses, interactive GIS dashboard, PDF mission report

---

## Architecture

```
Chandrayaan-2 DFSAR (L/S band + CPR)
        │
        ▼
┌─────────────────────────────────────────────────────────┐
│                    PREPROCESSING                        │
│  Radiometric Cal → Lee Speckle → Co-registration       │
│  Shadow Mask → DEM Terrain Correction                   │
└───────────────────────┬─────────────────────────────────┘
                        │
        ┌───────────────┴───────────────┐
        ▼                               ▼
┌──────────────┐               ┌──────────────────┐
│  SAR Branch  │               │  Optical Branch  │
│  (CNN × 4)   │               │   (CNN × 3)      │
│  L-band      │               │   OHRC Reflect.  │
│  S-band      │               │   Slope Map      │
│  CPR map     │               │   Shadow Frac.   │
│  Roughness   │               └────────┬─────────┘
└──────┬───────┘                        │
       └──────────────┬─────────────────┘
                      ▼
          ┌────────────────────┐
          │  ATTENTION FUSION  │
          │  CBAM (Chan+Spat)  │
          └─────────┬──────────┘
                    ▼
          ┌────────────────────┐
          │   MC DROPOUT HEAD  │
          │   50 fwd passes    │
          │   3-class softmax  │
          └─────────┬──────────┘
                    │
        ┌───────────┴────────────┐
        ▼                        ▼
  Ice Prob Map            Uncertainty Map
  (Zone A/B/C)            (Epistemic)
        │
        ├──► Landing Site Ranker (Multi-criteria scoring)
        │         Score = 0.45×Ice + 0.30×Slope + 0.15×Hazard + 0.10×Comm
        │
        └──► Rover Path Planner (A* graph traversal)
                  Cost = 0.25×Dist + 0.30×Slope + 0.30×Hazard + 0.15×Comm
```

---

## Project Structure

```
cryolunar_ai/
├── config.yaml                   # Master configuration
├── pipeline.py                   # End-to-end orchestrator (main entry point)
├── requirements.txt              # All Python dependencies
├── README.md                     # This file
│
├── src/
│   ├── __init__.py
│   ├── utils.py                  # Config loader, logging, synthetic data
│   ├── data_ingestion.py         # DFSAR + OHRC + LOLA data loader
│   ├── preprocessing.py          # Radiometric cal, speckle filter, coreg
│   ├── feature_extraction.py     # CPR, backscatter, texture, thermal proxy
│   ├── model.py                  # Dual-Branch CNN + Attention + MC Dropout
│   ├── train.py                  # Training loop, early stopping, checkpoints
│   ├── ice_mapper.py             # Full-scene ice probability map generator
│   ├── landing_site_ranker.py    # Multi-criteria landing site scoring
│   ├── path_planner.py           # A* / Dijkstra rover path planner
│   ├── evaluate.py               # Metrics, ROC-AUC, calibration
│   ├── gis_dashboard.py          # Folium HTML map + Plotly Dash app
│   └── report_generator.py       # PDF mission report (FPDF2)
│
├── tests/
│   ├── __init__.py
│   └── test_pipeline.py          # Full unit + integration test suite
│
├── notebooks/
│   └── CryoLunar_Demo.ipynb      # Step-by-step demo notebook
│
├── data/
│   ├── raw/                      # Place real DFSAR/OHRC/DEM files here
│   ├── processed/                # Intermediate preprocessed arrays
│   └── outputs/                  # All pipeline outputs (auto-generated)
│       ├── ice_map.png
│       ├── ice_map.tif
│       ├── landing_sites.json
│       ├── landing_sites.csv
│       ├── traverse_plan.json
│       ├── traverse_plan.geojson
│       ├── traverse_map.png
│       ├── evaluation_plot.png
│       ├── training_history.png
│       ├── cryolunar_map.html    # Interactive GIS dashboard
│       ├── fig_radar.html
│       ├── fig_pie.html
│       ├── fig_bar.html
│       └── checkpoints/
│           └── best_model.pt
│
└── reports/
    └── cryolunar_mission_report.pdf
```

---

## Quick Start

### 1. Install dependencies

```bash
# Clone / unzip project
cd cryolunar_ai

# Create virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate        # Linux/Mac
# .venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt
```

> **Note on GDAL:** GDAL can be tricky to install on Windows.  
> Use `conda install -c conda-forge gdal rasterio` if pip fails.

> **Note on ESA SNAP:** Install separately from https://step.esa.int/main/download/snap-download/  
> The pipeline works without SNAP (uses rasterio directly).

---

### 2. Run the pipeline (synthetic data — no real files needed)

```bash
# Full pipeline with synthetic Chandrayaan-2 data
python pipeline.py --synthetic --scene-height 256 --scene-width 256 --epochs 50

# Quick smoke test (fast, tiny scene)
python pipeline.py --synthetic --scene-height 128 --scene-width 128 --epochs 5

# With interactive Dash dashboard at the end
python pipeline.py --synthetic --dash

# Skip training (load existing checkpoint)
python pipeline.py --synthetic --skip-train
```

---

### 3. Run with real Chandrayaan-2 data

1. Download DFSAR L1/L2 products from [ISRO PRADAN portal](https://pradan.issdc.gov.in)
2. Download OHRC imagery from the same portal
3. Download LOLA DEM from [NASA PDS](https://pds.nasa.gov)
4. Update paths in `config.yaml`:

```yaml
data:
  dfsar:
    l_band_path: "data/raw/ch2_dfsar_l_band.tif"
    s_band_path: "data/raw/ch2_dfsar_s_band.tif"
    cpr_path:    "data/raw/ch2_cpr_map.tif"
  ohrc:
    path: "data/raw/ch2_ohrc.tif"
  lola_dem:
    path: "data/raw/lola_dem_sp.tif"
```

5. Run:

```bash
python pipeline.py --real-data --epochs 100
```

---

### 4. Run tests

```bash
pytest tests/ -v --tb=short

# With coverage
pytest tests/ -v --cov=src --cov-report=term-missing
```

---

### 5. Launch Dash dashboard standalone

```bash
# After running the pipeline once (outputs must exist)
python src/gis_dashboard.py
# Open http://localhost:8050
```

---

## Configuration

All parameters live in `config.yaml`. Key sections:

### Model
```yaml
model:
  sar_branch:
    in_channels: 4            # L-band, S-band, CPR, roughness
    conv_layers: [32,64,128,256]
  optical_branch:
    in_channels: 3            # reflectance, slope, shadow_fraction
  uncertainty:
    method: mc_dropout
    num_forward_passes: 50
    dropout_rate: 0.3
```

### Training
```yaml
training:
  epochs: 100
  batch_size: 16
  learning_rate: 0.0003
  loss:
    type: focal_loss
    gamma: 2.0
    alpha: [0.6, 0.3, 0.1]   # Upweight ice classes
  early_stopping:
    patience: 15
```

### Landing Site Scoring
```yaml
landing_site:
  scoring_weights:
    ice_probability: 0.45
    slope_safety: 0.30
    hazard_clearance: 0.15
    communication_window: 0.10
  constraints:
    max_slope_deg: 10.0
    min_flat_radius_m: 200
```

### Path Planning
```yaml
path_planning:
  algorithm: astar            # astar | dijkstra
  cost_weights:
    distance: 0.25
    slope: 0.30
    hazard: 0.30
    communication_loss: 0.15
  max_slope_traversable_deg: 15.0
  rover_speed_kmh: 0.1
```

---

## Outputs

After a full pipeline run, the following outputs are generated:

| File | Description |
|---|---|
| `data/outputs/ice_map.png` | 3-panel ice probability + zone + uncertainty figure |
| `data/outputs/ice_map.tif` | Multi-band GeoTIFF (prob / zone / uncertainty) |
| `data/outputs/landing_sites.json` | Full ranked site data |
| `data/outputs/landing_sites.csv` | Tabular ranking for mission planners |
| `data/outputs/traverse_plan.json` | All traverse waypoints with metadata |
| `data/outputs/traverse_plan.geojson` | GIS-ready traverse paths |
| `data/outputs/traverse_map.png` | Traverse overlay on ice map |
| `data/outputs/cryolunar_map.html` | Interactive Folium GIS dashboard |
| `data/outputs/fig_radar.html` | Plotly radar chart of top landing sites |
| `data/outputs/fig_pie.html` | Plotly ice zone coverage pie chart |
| `data/outputs/fig_bar.html` | Plotly landing site bar chart |
| `data/outputs/evaluation_plot.png` | ROC curve + calibration + confusion matrix |
| `data/outputs/training_history.png` | Loss / F1 training curves |
| `reports/cryolunar_mission_report.pdf` | Full PDF mission report |

---

## Key Technical Innovations

### 1. India-Exclusive Dataset
Chandrayaan-2 DFSAR is the world's first orbital dual-frequency (L+S band) SAR at the Moon. No published deep-learning pipeline exists for this dataset. CryoLunar AI is the **first AI framework** trained specifically on DFSAR + OHRC fused products.

### 2. Dual-Branch CNN with Attention Fusion
Separate encoders for SAR (4-channel) and optical (3-channel) branches, fused by a CBAM attention module that learns *where* and *which channels* carry ice discriminative signal.

### 3. CPR-Based Ice Discrimination
Circular Polarisation Ratio (CPR) is the primary physical ice indicator (coherent backscatter enhancement from subsurface ice crystals). CryoLunar AI uses CPR maps directly as a feature channel alongside ML classification — combining physics-based and data-driven approaches.

### 4. MC Dropout Uncertainty
Epistemic uncertainty from 50 stochastic forward passes gives per-pixel confidence intervals. Mission planners can filter by uncertainty before committing to landing sites.

### 5. Mission-Ready Outputs
Unlike existing lunar ice research (probability maps only), CryoLunar AI outputs directly actionable products: **ranked landing zones** and **A\*-optimised rover traverses** in formats ISRO can ingest (GeoTIFF, GeoJSON, JSON, PDF).

---

## Data Sources

| Source | Data Type | Resolution | Portal |
|---|---|---|---|
| Chandrayaan-2 DFSAR | L-band SAR (1.25 GHz) | 75 m | ISRO PRADAN |
| Chandrayaan-2 DFSAR | S-band SAR (2.5 GHz) | 75 m | ISRO PRADAN |
| Chandrayaan-2 OHRC | Panchromatic optical | 0.32 m | ISRO PRADAN |
| NASA LOLA | Digital Elevation Model | 30 m | NASA PDS |

**PRADAN Portal:** https://pradan.issdc.gov.in  
**NASA LOLA PDS:** https://pds.nasa.gov/ds-view/pds/viewDataset.jsp?dsid=LRO-L-LOLA-3-RDR-V1.0

---

## Ice Zone Definitions

| Zone | CPR Range | Confidence | Temperature | Interpretation |
|---|---|---|---|---|
| Zone A (High) | CPR > 2.0 | > 75% | < 70 K | Probable subsurface ice deposit |
| Zone B (Medium) | 1.0–2.0 | 45–75% | 70–110 K | Possible ice, needs validation |
| Zone C (Low) | 0.5–1.0 | 20–45% | < 110 K | Marginal ice indicator |
| No Ice | CPR < 0.5 | < 20% | > 110 K | Dry regolith |

---

## Module Reference

### `pipeline.py` — Main orchestrator
```python
from pipeline import CryoLunarPipeline
pipeline = CryoLunarPipeline(config_path="config.yaml", synthetic=True)
results = pipeline.run()
```

### `src/model.py` — Neural network
```python
from src.model import build_model
model = build_model(config, mode="classify")  # or "segment"
mean_prob, entropy = model.predict_with_uncertainty(sar, optical, num_passes=50)
```

### `src/ice_mapper.py` — Ice mapping
```python
from src.ice_mapper import IceMapper
mapper = IceMapper(config, model)
result = mapper.generate_ice_map(sar_stack, optical_stack, mc_passes=50)
# result keys: prob_map, zone_map, uncertainty, statistics, coloured_map
```

### `src/landing_site_ranker.py` — Site ranking
```python
from src.landing_site_ranker import LandingSiteRanker
ranker = LandingSiteRanker(config)
sites = ranker.rank(prob_map, zone_map, slope, hazard, shadow)
# Returns List[LandingSite] sorted by composite score
```

### `src/path_planner.py` — Rover traverse
```python
from src.path_planner import RoverPathPlanner
planner = RoverPathPlanner(config)
plans = planner.plan_traverse(terrain, landing_sites, ice_prob_map)
planner.export_json(plans, "traverse.json")
planner.export_geojson(plans, "traverse.geojson")
```

### `src/gis_dashboard.py` — GIS outputs
```python
from src.gis_dashboard import DashboardBuilder
builder = DashboardBuilder(config)
builder.export_html_map(prob_map, zone_map, sites, plans,
                         output_path="map.html")
builder.launch_dash(pipeline_results)  # Starts Dash on :8050
```

---

## Compute Requirements

| Mode | Hardware | Time (256×256 scene) |
|---|---|---|
| Synthetic / dev | CPU only | ~5 min |
| Training (100 epochs) | CPU | ~30 min |
| Training (100 epochs) | GPU (T4) | ~4 min |
| Full SAR scene inference | CPU | ~10 min |
| Full SAR scene inference | GPU | ~1 min |

**Recommended for hackathon demo:** Google Colab Pro (T4 GPU)  
**Production training:** ISRO HPC cluster

```bash
# Google Colab setup
!pip install -r requirements.txt
!python pipeline.py --synthetic --epochs 50 --scene-height 256 --scene-width 256
```

---

## References

1. Nozette et al. (1994) — Clementine bistatic radar evidence for ice at the lunar poles, *Science*
2. Colaprete et al. (2010) — Detection of water in the LCROSS ejecta plume, *Science*
3. Spudis et al. (2013) — Evidence for water ice on the Moon: Results for anomalous polar craters from the LRO Mini-RF, *JGR Planets*
4. Mohan et al. (2020) — Chandrayaan-2 DFSAR: A dual-frequency SAR for lunar exploration, *Current Science*
5. Woo et al. (2018) — CBAM: Convolutional Block Attention Module, *ECCV*
6. Gal & Ghahramani (2016) — Dropout as a Bayesian Approximation, *ICML*
7. Riley et al. (1999) — A Terrain Ruggedness Index, *Physical Geography*
8. Lin et al. (2017) — Focal Loss for Dense Object Detection, *ICCV*

---

## License

This project is submitted for the Bharatiya Antariksh Hackathon 2026.  
All code is original work by Team CryoLunar AI — Bennett University.

---

*"The Moon's south pole holds enough water ice to fuel a century of exploration. CryoLunar AI is the key to finding it."*
