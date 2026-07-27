# """
# CryoLunar AI — FastAPI Inference Backend
# ==========================================
# POST /api/predict         -> ice map only (fast path), returns scene_id
# POST /api/analyze/{id}    -> landing sites + traverse, reusing cached terrain
# """
# import os, json, shutil, tempfile, uuid
# from collections import OrderedDict
# from pathlib import Path
# from typing import List, Optional

# import numpy as np
# import torch
# from fastapi import FastAPI, UploadFile, File, HTTPException, Path as PathParam
# from fastapi.middleware.cors import CORSMiddleware

# from src.utils import load_config
# from src.data_ingestion import DataIngestion, _resize_to_target
# from src.preprocessing import Preprocessor
# from src.feature_adapter import FeatureExtractor
# from src.model_adapter import build_model
# from src.ice_mapper_adapter import IceMapper
# from src.landing_site_ranker import LandingSiteRanker
# from src.path_planner import RoverPathPlanner

# CONFIG_PATH = os.environ.get("CRYOLUNAR_CONFIG", "config.yaml")
# CHECKPOINT_PATH = os.environ.get(
#     "CRYOLUNAR_CHECKPOINT", "data/outputs/checkpoints/best_model.pt")
# MAP_SIZE = int(os.environ.get("CRYOLUNAR_MAP_SIZE", "96"))
# MC_PASSES = int(os.environ.get("CRYOLUNAR_MC_PASSES", "20"))
# SCENE_CACHE_MAX = int(os.environ.get("CRYOLUNAR_SCENE_CACHE_MAX", "20"))

# app = FastAPI(title="CryoLunar AI Inference API")
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],   # tighten to your Vite origin before deploying
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# _cfg = None
# _model = None
# _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# # scene_id -> dict of arrays/metadata needed by /api/analyze.
# # OrderedDict as a crude LRU so a long demo session doesn't leak memory.
# _SCENE_CACHE: "OrderedDict[str, dict]" = OrderedDict()

# _ZONE_SUBSTR = {"No Ice": 0, "Low": 1, "Medium": 2, "High": 3}


# def _zone_index(label: str) -> Optional[int]:
#     for sub, idx in _ZONE_SUBSTR.items():
#         if sub in label:
#             return idx
#     return None


# def _cache_put(scene_id: str, payload: dict):
#     _SCENE_CACHE[scene_id] = payload
#     _SCENE_CACHE.move_to_end(scene_id)
#     while len(_SCENE_CACHE) > SCENE_CACHE_MAX:
#         _SCENE_CACHE.popitem(last=False)


# def _lazy_load():
#     global _cfg, _model
#     if _model is not None:
#         return
#     if not os.path.exists(CHECKPOINT_PATH):
#         raise RuntimeError(
#             f"Checkpoint not found at {CHECKPOINT_PATH}. Run `python pipeline.py` "
#             f"first (or point CRYOLUNAR_CHECKPOINT at a saved .pt file)."
#         )
#     _cfg = load_config(CONFIG_PATH)
#     state = torch.load(CHECKPOINT_PATH, map_location=_device)
#     sd = state.get("model_state", state.get("model_state_dict", state))

#     # Trust the checkpoint over config.yaml for channel counts — the model
#     # attribute is `opt_branch` even though the config key is `optical_branch`.
#     sar_in = sd["sar_branch.stem.block.0.weight"].shape[1]
#     opt_in = sd["opt_branch.stem.block.0.weight"].shape[1]

#     cfg2 = json.loads(json.dumps(_cfg, default=str))
#     cfg2.setdefault("model", {}).setdefault("sar_branch", {})["in_channels"] = sar_in
#     cfg2["model"].setdefault("optical_branch", {})["in_channels"] = opt_in

#     _model = build_model(cfg2, mode="classify")
#     missing, unexpected = _model.load_state_dict(sd, strict=False)
#     if missing or unexpected:
#         print(f"[api] load_state_dict: missing={missing} unexpected={unexpected}")
#     _model.to(_device).eval()


# def _downsample(arr: np.ndarray, size: int):
#     h, w = arr.shape
#     ys = np.linspace(0, h - 1, size).astype(int)
#     xs = np.linspace(0, w - 1, size).astype(int)
#     return arr[np.ix_(ys, xs)].round(4).tolist()


# @app.get("/api/health")
# def health():
#     return {
#         "status": "ok",
#         "device": str(_device),
#         "checkpoint": CHECKPOINT_PATH,
#         "checkpoint_exists": os.path.exists(CHECKPOINT_PATH),
#         "cached_scenes": len(_SCENE_CACHE),
#     }


# @app.post("/api/predict")
# async def predict(scene_files: List[UploadFile] = File(...)):
#     try:
#         _lazy_load()
#     except RuntimeError as e:
#         raise HTTPException(status_code=503, detail=str(e))

#     tmp_dir = tempfile.mkdtemp(prefix="cryolunar_scene_")
#     try:
#         saved_paths = []
#         for f in scene_files:
#             dest = Path(tmp_dir) / f.filename
#             with open(dest, "wb") as out:
#                 shutil.copyfileobj(f.file, out)
#             saved_paths.append(str(dest))

#         cfg = json.loads(json.dumps(_cfg, default=str))
#         y4r = cfg.setdefault("data", {}).setdefault("dfsar", {}).setdefault("my4r_east", {})
#         mpcp = cfg["data"]["dfsar"].setdefault("mpcp_east", {})
#         for p in saved_paths:
#             name = os.path.basename(p).lower()
#             for key in ("evn", "odd", "hlx", "vol"):
#                 if key in name:
#                     y4r[key] = p
#             for key in ("cpr", "srd", "trt"):
#                 if key in name:
#                     mpcp[key] = p

#         loader = DataIngestion(cfg, synthetic=False, height=256, width=256)
#         data = loader.load_all()
#         data = Preprocessor(cfg).run(data)

#         fe = FeatureExtractor(cfg)
#         feats = fe.extract(data)
#         sar_stack = fe.build_sar_stack(data, feats)
#         opt_stack = fe.build_optical_stack(data, feats)

#         mapper = IceMapper(config=cfg, model=_model)
#         ice_result = mapper.generate_ice_map(
#             sar_stack, opt_stack,
#             spatial_metadata=loader.get_metadata(),
#             mc_passes=MC_PASSES,
#         )
#         prob_map = ice_result["prob_map"]
#         zone_map = ice_result["zone_map"]
#         uncertainty = ice_result["uncertainty"]
#         H, W = prob_map.shape

#         remapped_stats = {}
#         for label, v in ice_result["statistics"].items():
#             idx = _zone_index(label)
#             if idx is None:
#                 continue
#             remapped_stats[str(idx)] = {
#                 "coveragePct": v["coverage_pct"],
#                 "meanProbability": v["mean_probability"],
#                 "pixelCount": v["pixel_count"],
#             }

#         # Cache everything /api/analyze needs, so "Analyze Mission
#         # Parameters" doesn't re-run ingestion + the model.
#         scene_id = uuid.uuid4().hex
#         _cache_put(scene_id, {
#             "cfg": cfg,
#             "prob_map": prob_map,
#             "zone_map": zone_map,
#             "uncertainty": uncertainty,
#             "slope": _resize_to_target(data.get("slope", np.zeros((H, W), np.float32)), H, W),
#             "hazard": _resize_to_target(feats.get("hazard_map", np.zeros((H, W), np.float32)), H, W),
#             "shadow": _resize_to_target(data.get("shadow_mask", np.zeros((H, W), np.float32)), H, W),
#             "spatial_metadata": loader.get_metadata(),
#             "resolution_m": float(cfg["data"]["dfsar"].get("resolution_m", 75)),
#         })

#         return {
#             "scene_id": scene_id,
#             "prob_map": _downsample(prob_map, MAP_SIZE),
#             "zone_map": _downsample(zone_map.astype(float), MAP_SIZE),
#             "uncertainty": _downsample(uncertainty, MAP_SIZE),
#             "statistics": remapped_stats,
#             "scene_shape": [H, W],
#         }
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=str(e))
#     finally:
#         shutil.rmtree(tmp_dir, ignore_errors=True)


# @app.post("/api/analyze/{scene_id}")
# async def analyze(scene_id: str = PathParam(...)):
#     """Run landing-site ranking + A* traverse planning against an
#     already-computed scene from /api/predict."""
#     cached = _SCENE_CACHE.get(scene_id)
#     if cached is None:
#         raise HTTPException(
#             status_code=404,
#             detail="Scene not found or expired — run inference again before analyzing.",
#         )
#     _SCENE_CACHE.move_to_end(scene_id)

#     try:
#         cfg = cached["cfg"]
#         prob_map = cached["prob_map"]
#         zone_map = cached["zone_map"]
#         uncertainty = cached["uncertainty"]

#         ranker = LandingSiteRanker(cfg)
#         sites = ranker.rank(
#             prob_map, zone_map,
#             cached["slope"], cached["hazard"], cached["shadow"],
#             uncertainty=uncertainty,
#             pixel_resolution_m=cached["resolution_m"],
#             spatial_metadata=cached["spatial_metadata"],
#         )
#         response = {
#             "scene_shape": list(prob_map.shape),
#             "landing_sites": [s.to_dict() for s in sites]}

#         if len(sites) >= 2:
#             planner = RoverPathPlanner(cfg)
#             terrain = {
#                 "slope": cached["slope"],
#                 "hazard_map": cached["hazard"],
#                 "shadow_mask": cached["shadow"],
#             }
#             plans = planner.plan_traverse(
#                 terrain, sites[:3], prob_map,
#                 pixel_resolution_m=cached["resolution_m"],
#                 spatial_metadata=cached["spatial_metadata"],
#             )
#             response["traverse_plans"] = [p.to_dict() for p in plans]
#         else:
#             response["traverse_plans"] = []

#         return response
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=str(e))


# if __name__ == "__main__":
#     import uvicorn
#     uvicorn.run("src.api:app", host="0.0.0.0", port=8000, reload=True)

"""
CryoLunar AI — FastAPI Inference Backend
==========================================
POST /api/upload_raw            -> stream a single large file to disk (no multipart)
POST /api/predict_from_dir/{id} -> run ice mapping on files uploaded via upload_raw
POST /api/predict                -> legacy multipart path (kept for small files/testing)
POST /api/analyze/{id}          -> landing-site ranking + traverse planning
GET  /api/health                 -> status check
"""
import os, json, shutil, tempfile, uuid
from collections import OrderedDict
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from fastapi import FastAPI, UploadFile, File, HTTPException, Query, Request, Path as PathParam
from fastapi.middleware.cors import CORSMiddleware
from starlette.exceptions import HTTPException as StarletteHTTPException
from fastapi.responses import JSONResponse

from src.utils import load_config
from src.data_ingestion import DataIngestion, _resize_to_target
from src.preprocessing import Preprocessor
from src.feature_adapter import FeatureExtractor
from src.model_adapter import build_model
from src.ice_mapper_adapter import IceMapper
from src.landing_site_ranker import LandingSiteRanker
from src.path_planner import RoverPathPlanner

CONFIG_PATH = os.environ.get("CRYOLUNAR_CONFIG", "config.yaml")
CHECKPOINT_PATH = os.environ.get(
    "CRYOLUNAR_CHECKPOINT", "data/outputs/checkpoints/best_model.pt")
MAP_SIZE = int(os.environ.get("CRYOLUNAR_MAP_SIZE", "96"))
MC_PASSES = int(os.environ.get("CRYOLUNAR_MC_PASSES", "20"))
SCENE_CACHE_MAX = int(os.environ.get("CRYOLUNAR_SCENE_CACHE_MAX", "20"))

app = FastAPI(title="CryoLunar AI Inference API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # tighten to your Vite origin before deploying
    allow_methods=["*"],
    allow_headers=["*"],
)

_cfg = None
_model = None
_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# scene_id -> dict of arrays/metadata needed by /api/analyze.
_SCENE_CACHE: "OrderedDict[str, dict]" = OrderedDict()

# ZONE_NAMES labels (from ice_mapper_adapter.py) -> the 0-3 index the
# frontend's ZONE_META expects.
_ZONE_SUBSTR = {"No Ice": 0, "Low": 1, "Medium": 2, "High": 3}


def _zone_index(label: str) -> Optional[int]:
    for sub, idx in _ZONE_SUBSTR.items():
        if sub in label:
            return idx
    return None


def _cache_put(scene_id: str, payload: dict):
    _SCENE_CACHE[scene_id] = payload
    _SCENE_CACHE.move_to_end(scene_id)
    while len(_SCENE_CACHE) > SCENE_CACHE_MAX:
        _SCENE_CACHE.popitem(last=False)


def _lazy_load():
    global _cfg, _model
    if _model is not None:
        return
    if not os.path.exists(CHECKPOINT_PATH):
        raise RuntimeError(
            f"Checkpoint not found at {CHECKPOINT_PATH}. Run `python pipeline.py` "
            f"first (or point CRYOLUNAR_CHECKPOINT at a saved .pt file)."
        )
    _cfg = load_config(CONFIG_PATH)
    state = torch.load(CHECKPOINT_PATH, map_location=_device)
    sd = state.get("model_state", state.get("model_state_dict", state))

    # Trust the checkpoint over config.yaml for channel counts — the
    # model attribute is `opt_branch` even though the config key is
    # `optical_branch`.
    sar_in = sd["sar_branch.stem.block.0.weight"].shape[1]
    opt_in = sd["opt_branch.stem.block.0.weight"].shape[1]

    cfg2 = json.loads(json.dumps(_cfg, default=str))
    cfg2.setdefault("model", {}).setdefault("sar_branch", {})["in_channels"] = sar_in
    cfg2["model"].setdefault("optical_branch", {})["in_channels"] = opt_in

    _model = build_model(cfg2, mode="classify")
    missing, unexpected = _model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        print(f"[api] load_state_dict: missing={missing} unexpected={unexpected}")
    _model.to(_device).eval()


def _downsample(arr: np.ndarray, size: int):
    h, w = arr.shape
    ys = np.linspace(0, h - 1, size).astype(int)
    xs = np.linspace(0, w - 1, size).astype(int)
    return arr[np.ix_(ys, xs)].round(4).tolist()


def _run_ice_pipeline(saved_paths: List[str], scene_id: str) -> dict:
    """Shared pipeline body used by both /predict and /predict_from_dir."""
    cfg = json.loads(json.dumps(_cfg, default=str))
    y4r = cfg.setdefault("data", {}).setdefault("dfsar", {}).setdefault("my4r_east", {})
    mpcp = cfg["data"]["dfsar"].setdefault("mpcp_east", {})
    for p in saved_paths:
        name = os.path.basename(p).lower()
        for key in ("evn", "odd", "hlx", "vol"):
            if key in name:
                y4r[key] = p
        for key in ("cpr", "srd", "trt"):
            if key in name:
                mpcp[key] = p

    loader = DataIngestion(cfg, synthetic=False, height=256, width=256)
    data = loader.load_all()
    data = Preprocessor(cfg).run(data)

    fe = FeatureExtractor(cfg)
    feats = fe.extract(data)
    sar_stack = fe.build_sar_stack(data, feats)
    opt_stack = fe.build_optical_stack(data, feats)

    mapper = IceMapper(config=cfg, model=_model)
    ice_result = mapper.generate_ice_map(
        sar_stack, opt_stack,
        spatial_metadata=loader.get_metadata(),
        mc_passes=MC_PASSES,
    )
    prob_map = ice_result["prob_map"]
    zone_map = ice_result["zone_map"]
    uncertainty = ice_result["uncertainty"]
    H, W = prob_map.shape

    remapped_stats = {}
    for label, v in ice_result["statistics"].items():
        idx = _zone_index(label)
        if idx is None:
            continue
        remapped_stats[str(idx)] = {
            "coveragePct": v["coverage_pct"],
            "meanProbability": v["mean_probability"],
            "pixelCount": v["pixel_count"],
        }

    _cache_put(scene_id, {
        "cfg": cfg,
        "prob_map": prob_map,
        "zone_map": zone_map,
        "uncertainty": uncertainty,
        "slope": _resize_to_target(data.get("slope", np.zeros((H, W), np.float32)), H, W),
        "hazard": _resize_to_target(feats.get("hazard_map", np.zeros((H, W), np.float32)), H, W),
        "shadow": _resize_to_target(data.get("shadow_mask", np.zeros((H, W), np.float32)), H, W),
        "spatial_metadata": loader.get_metadata(),
        "resolution_m": float(cfg["data"]["dfsar"].get("resolution_m", 75)),
    })

    return {
        "scene_id": scene_id,
        "prob_map": _downsample(prob_map, MAP_SIZE),
        "zone_map": _downsample(zone_map.astype(float), MAP_SIZE),
        "uncertainty": _downsample(uncertainty, MAP_SIZE),
        "statistics": remapped_stats,
        "scene_shape": [H, W],
    }


# ── Diagnostic logging for HTTP errors (helps debug body-parsing failures) ──

@app.exception_handler(StarletteHTTPException)
async def log_http_exceptions(request: Request, exc: StarletteHTTPException):
    import traceback
    print(f"[api] HTTPException {exc.status_code} on {request.url.path}: {exc.detail}")
    traceback.print_exc()
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "device": str(_device),
        "checkpoint": CHECKPOINT_PATH,
        "checkpoint_exists": os.path.exists(CHECKPOINT_PATH),
        "cached_scenes": len(_SCENE_CACHE),
    }


# ── RAW STREAM UPLOAD (bypasses multipart parsing — use for large files) ────

@app.post("/api/upload_raw")
async def upload_raw(request: Request, filename: str, scene_id: str):
    """
    Streamed single-file upload. Client sends raw bytes as the request
    body (no multipart envelope). Use this instead of /api/predict for
    large DFSAR band files — python-multipart has been unreliable on
    files in the hundreds-of-MB range.
    """
    upload_dir = Path(tempfile.gettempdir()) / f"cryolunar_scene_{scene_id}"
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest = upload_dir / filename

    size = 0
    with open(dest, "wb") as f:
        async for chunk in request.stream():
            f.write(chunk)
            size += len(chunk)

    return {"filename": filename, "bytes_received": size, "path": str(dest)}


@app.post("/api/predict_from_dir/{scene_id}")
async def predict_from_dir(scene_id: str = PathParam(...)):
    """Run the ice-mapping pipeline against files already uploaded via
    /api/upload_raw for this scene_id."""
    try:
        _lazy_load()
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    upload_dir = Path(tempfile.gettempdir()) / f"cryolunar_scene_{scene_id}"
    if not upload_dir.exists():
        raise HTTPException(status_code=404, detail="No uploaded files found for this scene_id")

    saved_paths = [str(p) for p in upload_dir.iterdir()]
    try:
        return _run_ice_pipeline(saved_paths, scene_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        shutil.rmtree(upload_dir, ignore_errors=True)


# ── LEGACY MULTIPART PATH (fine for small files; kept for compatibility) ────

@app.post("/api/predict")
async def predict(scene_files: List[UploadFile] = File(...)):
    try:
        _lazy_load()
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    tmp_dir = tempfile.mkdtemp(prefix="cryolunar_scene_")
    try:
        saved_paths = []
        for f in scene_files:
            dest = Path(tmp_dir) / f.filename
            with open(dest, "wb") as out:
                shutil.copyfileobj(f.file, out)
            saved_paths.append(str(dest))

        scene_id = uuid.uuid4().hex
        return _run_ice_pipeline(saved_paths, scene_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ── LANDING SITE ANALYSIS ────────────────────────────────────────────────────

@app.post("/api/analyze/{scene_id}")
async def analyze(scene_id: str = PathParam(...)):
    """Run landing-site ranking + A* traverse planning against an
    already-computed scene."""
    cached = _SCENE_CACHE.get(scene_id)
    if cached is None:
        raise HTTPException(
            status_code=404,
            detail="Scene not found or expired — run inference again before analyzing.",
        )
    _SCENE_CACHE.move_to_end(scene_id)

    try:
        cfg = cached["cfg"]
        prob_map = cached["prob_map"]
        zone_map = cached["zone_map"]
        uncertainty = cached["uncertainty"]

        ranker = LandingSiteRanker(cfg)
        sites = ranker.rank(
            prob_map, zone_map,
            cached["slope"], cached["hazard"], cached["shadow"],
            uncertainty=uncertainty,
            pixel_resolution_m=cached["resolution_m"],
            spatial_metadata=cached["spatial_metadata"],
        )
        response = {
            "scene_shape": list(prob_map.shape),
            "landing_sites": [s.to_dict() for s in sites],
        }

        if len(sites) >= 2:
            planner = RoverPathPlanner(cfg)
            terrain = {
                "slope": cached["slope"],
                "hazard_map": cached["hazard"],
                "shadow_mask": cached["shadow"],
            }
            plans = planner.plan_traverse(
                terrain, sites[:3], prob_map,
                pixel_resolution_m=cached["resolution_m"],
                spatial_metadata=cached["spatial_metadata"],
            )
            response["traverse_plans"] = [p.to_dict() for p in plans]
        else:
            response["traverse_plans"] = []

        return response
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api:app", host="0.0.0.0", port=8000, reload=True)