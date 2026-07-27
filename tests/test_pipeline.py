"""
CryoLunar AI — Unit Tests
===========================
Tests all pipeline modules using synthetic data.
Run with: pytest tests/ -v --tb=short
"""

import sys
import os
import pytest
import numpy as np

# Make sure project root is in path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# ── FIXTURES ─────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def config():
    from src.utils import load_config
    cfg = load_config("config.yaml")
    # Speed up training for tests
    cfg["training"]["epochs"] = 3
    cfg["training"]["batch_size"] = 4
    cfg["features"]["patch_size"] = 32
    cfg["features"]["stride"] = 16
    return cfg


@pytest.fixture(scope="session")
def synthetic_data():
    from src.utils import (generate_synthetic_dfsar,
                            generate_synthetic_ohrc,
                            generate_synthetic_labels)
    H, W = 128, 128
    data = {
        **generate_synthetic_dfsar(H, W, seed=1),
        **generate_synthetic_ohrc(H, W, seed=2),
        "labels": generate_synthetic_labels(H, W),
    }
    return data, H, W


@pytest.fixture(scope="session")
def preprocessed_data(config, synthetic_data):
    from src.preprocessing import Preprocessor
    data, H, W = synthetic_data
    prep = Preprocessor(config)
    return prep.run(data), H, W


@pytest.fixture(scope="session")
def feature_stacks(config, preprocessed_data):
    from src.feature_extraction import FeatureExtractor
    proc, H, W = preprocessed_data
    fe = FeatureExtractor(config)
    feats = fe.extract(proc)
    sar_s = fe.build_sar_stack(proc, feats)
    opt_s = fe.build_optical_stack(proc, feats)
    sar_p, opt_p, labels = fe.build_patch_dataset(
        sar_s, opt_s,
        proc.get("labels", np.zeros((H, W), dtype=np.int64)),
        patch_size=32, stride=16,
    )
    return sar_s, opt_s, sar_p, opt_p, labels, feats, proc


@pytest.fixture(scope="session")
def trained_model(config, feature_stacks):
    from src.train import Trainer
    _, _, sar_p, opt_p, labels, _, _ = feature_stacks
    trainer = Trainer(config)
    trainer.fit(sar_p, opt_p, labels)
    return trainer.model


# ── UTILS TESTS ───────────────────────────────────────────────────────────────

class TestUtils:
    def test_load_config(self):
        from src.utils import load_config
        cfg = load_config("config.yaml")
        assert "model" in cfg
        assert "training" in cfg
        assert "data" in cfg

    def test_synthetic_dfsar(self):
        from src.utils import generate_synthetic_dfsar
        data = generate_synthetic_dfsar(64, 64)
        assert set(data.keys()) >= {"l_band", "s_band", "cpr", "roughness"}
        assert data["l_band"].shape == (64, 64)
        assert data["l_band"].dtype == np.float32

    def test_synthetic_ohrc(self):
        from src.utils import generate_synthetic_ohrc
        data = generate_synthetic_ohrc(64, 64)
        assert set(data.keys()) >= {"reflectance", "shadow_mask", "slope"}
        assert data["reflectance"].min() >= 0.0
        assert data["reflectance"].max() <= 1.0

    def test_synthetic_labels(self):
        from src.utils import generate_synthetic_labels
        labels = generate_synthetic_labels(64, 64)
        assert labels.shape == (64, 64)
        assert labels.dtype == np.int64
        unique = np.unique(labels)
        assert set(unique).issubset({0, 1, 2})

    def test_min_max_normalize(self):
        from src.utils import min_max_normalize
        arr = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
        n = min_max_normalize(arr)
        assert abs(n.min()) < 1e-5
        assert abs(n.max() - 1.0) < 1e-5

    def test_zscore_normalize(self):
        from src.utils import zscore_normalize
        arr = np.random.randn(100).astype(np.float32)
        z = zscore_normalize(arr)
        assert abs(z.mean()) < 0.1
        assert abs(z.std() - 1.0) < 0.1

    def test_extract_stitch_patches(self):
        from src.utils import extract_patches, stitch_patches
        img = np.random.rand(3, 64, 64).astype(np.float32)
        patches, positions = extract_patches(img, patch_size=16, stride=8)
        assert patches.ndim == 4
        assert patches.shape[1] == 3
        assert patches.shape[2] == 16

        # Stitch first channel
        prob = np.ones((len(patches), 16, 16), dtype=np.float32) * 0.5
        stitched = stitch_patches(prob, positions, (64, 64), 16)
        assert stitched.shape == (64, 64)
        assert 0.4 < stitched.mean() < 0.6

    def test_haversine(self):
        from src.utils import haversine_distance_m
        # Distance from pole to 1 degree away ~30.3 km on Moon
        d = haversine_distance_m(-90.0, 0.0, -89.0, 0.0)
        assert 29000 < d < 31000


# ── PREPROCESSING TESTS ──────────────────────────────────────────────────────

class TestPreprocessing:
    def test_radiometric_calibration(self):
        from src.preprocessing import radiometric_calibration
        raw = np.random.uniform(0, 1000, (32, 32)).astype(np.float32)
        inc = np.full((32, 32), 35.0, dtype=np.float32)
        out = radiometric_calibration(raw, incidence_angle=inc)
        assert out.shape == (32, 32)
        assert out.dtype == np.float32

    def test_lee_speckle_filter(self):
        from src.preprocessing import lee_speckle_filter
        img = np.random.randn(64, 64).astype(np.float32) * 5 - 15
        filtered = lee_speckle_filter(img, window_size=5)
        assert filtered.shape == img.shape
        # Filtered image should have lower std than input
        assert filtered.std() <= img.std() * 1.05

    def test_coregistration(self):
        from src.preprocessing import coregister_sar_optical
        sar = np.random.rand(64, 64).astype(np.float32)
        opt = np.roll(sar, 3, axis=0)  # Shift by 3 pixels
        aligned, (dy, dx) = coregister_sar_optical(
            sar, opt, max_shift_pixels=10)
        assert aligned.shape == sar.shape

    def test_shadow_mask(self):
        from src.preprocessing import compute_shadow_mask
        reflectance = np.random.rand(64, 64).astype(np.float32)
        reflectance[20:30, 20:30] = 0.01  # Dark PSR region
        mask = compute_shadow_mask(reflectance, apply_topographic=False)
        assert mask.shape == (64, 64)
        assert mask[25, 25] == 1.0
        assert mask[0, 0] == 0.0

    def test_roughness_index(self):
        from src.preprocessing import compute_roughness_index
        dem = np.random.randn(64, 64).astype(np.float32) * 100
        for method in ["stdev", "TRI", "ruggedness"]:
            ri = compute_roughness_index(dem, method=method)
            assert ri.shape == (64, 64)
            assert ri.min() >= 0.0
            assert ri.max() <= 1.0 + 1e-5

    def test_full_preprocessor(self, config, synthetic_data):
        from src.preprocessing import Preprocessor
        data, H, W = synthetic_data
        prep = Preprocessor(config)
        out = prep.run(data)
        assert "l_band" in out
        assert "shadow_mask" in out
        assert out["l_band"].shape == (H, W)


# ── FEATURE EXTRACTION TESTS ─────────────────────────────────────────────────

class TestFeatureExtraction:
    def test_backscatter_features(self):
        from src.feature_extraction import compute_backscatter_features
        l = np.random.uniform(-25, -10, (32, 32)).astype(np.float32)
        s = np.random.uniform(-27, -12, (32, 32)).astype(np.float32)
        feats = compute_backscatter_features(l, s)
        assert "l_band_norm" in feats
        assert "band_ratio" in feats
        assert feats["l_band_norm"].min() >= 0.0
        assert feats["l_band_norm"].max() <= 1.0 + 1e-5

    def test_cpr_features(self):
        from src.feature_extraction import compute_cpr_features
        cpr = np.random.uniform(0, 4, (32, 32)).astype(np.float32)
        feats = compute_cpr_features(cpr, high_threshold=1.0,
                                      very_high_threshold=2.0)
        assert "cpr_norm" in feats
        assert "cpr_anomaly_mask" in feats
        assert "cpr_high_mask" in feats
        # Check masks are binary
        assert set(np.unique(feats["cpr_anomaly_mask"])).issubset({0.0, 1.0})

    def test_shadow_fraction(self):
        from src.feature_extraction import compute_shadow_fraction
        shadow = np.zeros((64, 64), dtype=np.float32)
        shadow[20:40, 20:40] = 1.0
        frac = compute_shadow_fraction(shadow, window_size=5)
        assert frac.shape == (64, 64)
        assert frac.min() >= 0.0
        assert frac.max() <= 1.0

    def test_thermal_proxy(self):
        from src.feature_extraction import compute_thermal_proxy
        shadow = np.zeros((32, 32), dtype=np.float32)
        shadow[10:20, 10:20] = 1.0
        slope = np.random.uniform(0, 20, (32, 32)).astype(np.float32)
        result = compute_thermal_proxy(shadow, slope)
        assert "temp_proxy_k" in result
        assert "ice_thermally_stable" in result
        # PSR pixels should be colder
        psr_temp = result["temp_proxy_k"][10:20, 10:20].mean()
        lit_temp = result["temp_proxy_k"][0:5, 0:5].mean()
        assert psr_temp < lit_temp

    def test_hazard_map(self):
        from src.feature_extraction import compute_hazard_map
        slope = np.random.uniform(0, 20, (32, 32)).astype(np.float32)
        roughness = np.random.rand(32, 32).astype(np.float32)
        cpr_high = np.zeros((32, 32), dtype=np.float32)
        hazard = compute_hazard_map(slope, roughness, cpr_high)
        assert hazard.shape == (32, 32)
        assert hazard.min() >= 0.0
        assert hazard.max() <= 1.0 + 1e-5

    def test_feature_extractor_stacks(self, config, preprocessed_data):
        from src.feature_extraction import FeatureExtractor
        proc, H, W = preprocessed_data
        fe = FeatureExtractor(config)
        feats = fe.extract(proc)
        sar = fe.build_sar_stack(proc, feats)
        opt = fe.build_optical_stack(proc, feats)
        assert sar.shape == (4, H, W)
        assert opt.shape == (3, H, W)
        assert sar.dtype == np.float32

    def test_patch_dataset(self, config, feature_stacks):
        _, _, sar_p, opt_p, labels, _, _ = feature_stacks
        assert sar_p.ndim == 4
        assert sar_p.shape[1] == 4
        assert opt_p.shape[1] == 3
        assert sar_p.shape[0] == len(labels)
        assert set(labels).issubset({0, 1, 2})


# ── MODEL TESTS ───────────────────────────────────────────────────────────────

class TestModel:
    def test_build_model_classify(self, config):
        from src.model import build_model
        model = build_model(config, mode="classify")
        assert model is not None
        assert model.count_parameters() > 0

    def test_build_model_segment(self, config):
        from src.model import build_model
        model = build_model(config, mode="segment")
        assert model is not None

    def test_forward_classify(self, config):
        import torch
        from src.model import build_model
        model = build_model(config, mode="classify")
        sar = torch.randn(2, 4, 32, 32)
        opt = torch.randn(2, 3, 32, 32)
        logits = model(sar, opt)
        assert logits.shape == (2, 3)

    def test_forward_segment(self, config):
        import torch
        from src.model import build_model
        model = build_model(config, mode="segment")
        sar = torch.randn(2, 4, 32, 32)
        opt = torch.randn(2, 3, 32, 32)
        out = model(sar, opt)
        assert out.ndim == 4
        assert out.shape[0] == 2
        assert out.shape[1] == 3

    def test_mc_dropout_uncertainty(self, config):
        import torch
        from src.model import build_model
        model = build_model(config, mode="classify")
        sar = torch.randn(3, 4, 32, 32)
        opt = torch.randn(3, 3, 32, 32)
        mean_p, entropy = model.predict_with_uncertainty(sar, opt, num_passes=5)
        assert mean_p.shape == (3, 3)
        assert entropy.shape == (3,)
        assert (mean_p >= 0).all()
        assert (mean_p <= 1).all()
        # Probabilities sum to 1
        assert torch.allclose(mean_p.sum(dim=-1),
                              torch.ones(3), atol=1e-4)

    def test_focal_loss(self, config):
        import torch
        from src.model import build_criterion
        criterion = build_criterion(config)
        logits = torch.randn(8, 3)
        targets = torch.randint(0, 3, (8,))
        loss = criterion(logits, targets)
        assert loss.item() > 0
        assert not torch.isnan(loss)


# ── TRAINING TESTS ────────────────────────────────────────────────────────────

class TestTraining:
    def test_training_runs(self, config, feature_stacks):
        from src.train import Trainer
        _, _, sar_p, opt_p, labels, _, _ = feature_stacks
        trainer = Trainer(config)
        history = trainer.fit(sar_p, opt_p, labels)
        assert "train_loss" in history
        assert len(history["train_loss"]) > 0
        assert history["train_loss"][0] > 0

    def test_metrics_computation(self):
        import torch
        from src.train import compute_metrics
        logits = torch.tensor([[2.0, 0.5, 0.1],
                                [0.1, 3.0, 0.2],
                                [0.2, 0.1, 4.0]])
        targets = torch.tensor([0, 1, 2])
        metrics = compute_metrics(logits, targets)
        assert metrics["accuracy"] == 1.0
        assert metrics["macro_f1"] > 0.99


# ── ICE MAPPER TESTS ──────────────────────────────────────────────────────────

class TestIceMapper:
    def test_zone_classification(self, config):
        from src.ice_mapper import IceZoneClassifier
        clf = IceZoneClassifier(high=0.75, medium=0.45, low=0.20)
        prob = np.array([[0.05, 0.30, 0.55, 0.85]])
        zones = clf.classify(prob)
        assert list(zones[0]) == [0, 1, 2, 3]

    def test_zone_statistics(self, config):
        from src.ice_mapper import IceZoneClassifier
        clf = IceZoneClassifier()
        prob = np.random.rand(64, 64).astype(np.float32)
        zones = clf.classify(prob)
        stats = clf.compute_statistics(prob, zones)
        total_pct = sum(s["coverage_pct"] for s in stats.values())
        assert abs(total_pct - 100.0) < 0.1

    def test_ice_mapper_full(self, config, trained_model):
        from src.ice_mapper import IceMapper
        mapper = IceMapper(config, trained_model)
        sar = np.random.rand(4, 64, 64).astype(np.float32)
        opt = np.random.rand(3, 64, 64).astype(np.float32)
        result = mapper.generate_ice_map(sar, opt, mc_passes=3)
        assert "prob_map" in result
        assert "zone_map" in result
        assert result["prob_map"].shape == (64, 64)
        assert result["prob_map"].min() >= 0.0
        assert result["prob_map"].max() <= 1.0


# ── LANDING SITE RANKER TESTS ─────────────────────────────────────────────────

class TestLandingSiteRanker:
    def test_ranker_outputs(self, config):
        from src.landing_site_ranker import LandingSiteRanker
        rng = np.random.default_rng(42)
        H, W = 128, 128
        prob  = rng.random((H, W)).astype(np.float32)
        prob[50:80, 50:80] = 0.88
        zone  = np.zeros((H, W), dtype=np.int32)
        zone[prob >= 0.75] = 3
        zone[(prob >= 0.45) & (prob < 0.75)] = 2
        slope  = rng.uniform(0, 8, (H, W)).astype(np.float32)
        slope[50:80, 50:80] = 1.5
        hazard = rng.uniform(0, 0.4, (H, W)).astype(np.float32)
        shadow = (prob > 0.5).astype(np.float32)

        ranker = LandingSiteRanker(config)
        sites = ranker.rank(prob, zone, slope, hazard, shadow,
                             pixel_resolution_m=75.0)
        assert len(sites) > 0
        for i in range(1, len(sites)):
            assert sites[i - 1].composite_score >= sites[i].composite_score

    def test_slope_safety_score(self):
        from src.landing_site_ranker import slope_safety_score
        slope = np.array([0.0, 5.0, 10.0, 15.0])
        scores = slope_safety_score(slope, max_slope=10.0)
        assert scores[0] == pytest.approx(1.0, abs=1e-5)
        assert scores[2] == pytest.approx(0.0, abs=1e-5)
        assert scores[3] == pytest.approx(0.0, abs=1e-5)

    def test_communication_score(self):
        from src.landing_site_ranker import communication_score
        shadow = np.zeros((32, 32), dtype=np.float32)
        shadow[10:20, 10:20] = 1.0
        comm = communication_score(shadow)
        assert comm.shape == (32, 32)
        lit_score = comm[0, 0]
        shadow_score = comm[15, 15]
        assert lit_score > shadow_score


# ── PATH PLANNER TESTS ────────────────────────────────────────────────────────

class TestPathPlanner:
    def test_astar_finds_path(self, config):
        from src.path_planner import AStarPlanner
        H, W = 64, 64
        slope   = np.full((H, W), 5.0, dtype=np.float32)
        hazard  = np.full((H, W), 0.2, dtype=np.float32)
        shadow  = np.zeros((H, W), dtype=np.float32)
        ice_p   = np.random.rand(H, W).astype(np.float32)

        planner = AStarPlanner(slope, hazard, shadow, ice_p, config)
        path = planner.plan((5, 5), (55, 55))
        assert path is not None
        assert len(path) > 1
        assert path[0] == (5, 5)
        assert path[-1] == (55, 55)

    def test_astar_blocked_terrain(self, config):
        from src.path_planner import AStarPlanner
        H, W = 32, 32
        slope   = np.full((H, W), 20.0, dtype=np.float32)  # all blocked
        hazard  = np.zeros((H, W), dtype=np.float32)
        shadow  = np.zeros((H, W), dtype=np.float32)
        ice_p   = np.random.rand(H, W).astype(np.float32)

        planner = AStarPlanner(slope, hazard, shadow, ice_p, config)
        path = planner.plan((1, 1), (30, 30))
        assert path is None

    def test_edge_cost(self, config):
        from src.path_planner import edge_cost
        slope   = np.full((10, 10), 5.0, dtype=np.float32)
        hazard  = np.full((10, 10), 0.2, dtype=np.float32)
        shadow  = np.zeros((10, 10), dtype=np.float32)
        weights = {"distance": 0.25, "slope": 0.30,
                   "hazard": 0.30, "communication_loss": 0.15}
        cost = edge_cost(0, 0, 0, 1, slope, hazard, shadow, weights, 30.0)
        assert cost > 0

    def test_export_json(self, config, tmp_path):
        from src.path_planner import RoverPathPlanner, TraversePlan, Waypoint
        planner = RoverPathPlanner(config)
        wp = [Waypoint(i, i * 5, i * 5, -89.8 + i * 0.01,
                       -5.0 + i * 0.5, 50.0, i * 50.0, 3.0, 0.7, 0.1, 0.3)
              for i in range(4)]
        plan = TraversePlan("S001", "S002", "astar", wp,
                             200.0, 2.0, 0.8, 4.0, 0.7, True)
        out = str(tmp_path / "traverse.json")
        planner.export_json([plan], out)
        assert os.path.exists(out)
        import json
        with open(out) as f:
            data = json.load(f)
        assert "traverses" in data
        assert len(data["traverses"]) == 1


# ── EVALUATOR TESTS ───────────────────────────────────────────────────────────

class TestEvaluator:
    def test_confusion_matrix(self):
        from src.evaluate import confusion_matrix
        y_true = np.array([0, 1, 2, 0, 1, 2])
        y_pred = np.array([0, 1, 2, 0, 2, 1])
        cm = confusion_matrix(y_true, y_pred, num_classes=3)
        assert cm.shape == (3, 3)
        assert cm.sum() == 6
        assert cm[0, 0] == 2  # Both 0s correct

    def test_roc_auc(self):
        from src.evaluate import compute_roc_auc
        y_true  = np.array([0, 0, 1, 1, 1, 0])
        y_score = np.array([0.1, 0.2, 0.8, 0.9, 0.7, 0.3])
        fpr, tpr, auc = compute_roc_auc(y_true, y_score)
        assert 0.5 <= auc <= 1.0
        assert len(fpr) == len(tpr)

    def test_reliability_diagram(self):
        from src.evaluate import reliability_diagram
        y_true  = np.random.randint(0, 2, 200)
        y_prob  = np.clip(y_true + np.random.randn(200) * 0.3, 0, 1)
        result  = reliability_diagram(y_true, y_prob, n_bins=10)
        assert "ece" in result
        assert 0 <= result["ece"] <= 1.0

    def test_cpr_baseline(self):
        from src.evaluate import cpr_threshold_baseline
        cpr  = np.array([[0.5, 1.5, 0.8], [2.0, 0.3, 1.2]])
        pred = cpr_threshold_baseline(cpr, threshold=1.0)
        assert pred.shape == cpr.shape
        assert pred[0, 0] == 0
        assert pred[0, 1] == 1

    def test_evaluator_full(self, config, trained_model, feature_stacks):
        from src.evaluate import Evaluator
        _, _, sar_p, opt_p, labels, _, _ = feature_stacks
        ev = Evaluator(config, trained_model)
        results = ev.evaluate_dataset(sar_p, opt_p, labels, mc_passes=3)
        assert "accuracy" in results
        assert "macro_f1" in results
        assert "roc_auc" in results
        assert 0.0 <= results["accuracy"] <= 1.0


# ── INTEGRATION TEST ──────────────────────────────────────────────────────────

class TestIntegration:
    def test_mini_pipeline(self, config):
        """Run the full pipeline with tiny synthetic data."""
        from src.utils import (generate_synthetic_dfsar,
                                generate_synthetic_ohrc,
                                generate_synthetic_labels)
        from src.preprocessing import Preprocessor
        from src.feature_extraction import FeatureExtractor
        from src.train import Trainer
        from src.ice_mapper import IceMapper
        from src.landing_site_ranker import LandingSiteRanker

        H, W = 64, 64
        cfg = dict(config)
        cfg["training"] = dict(cfg["training"])
        cfg["training"]["epochs"] = 2
        cfg["training"]["batch_size"] = 4
        cfg["features"] = dict(cfg["features"])
        cfg["features"]["patch_size"] = 16
        cfg["features"]["stride"] = 8

        raw = {**generate_synthetic_dfsar(H, W, seed=7),
               **generate_synthetic_ohrc(H, W, seed=8),
               "labels": generate_synthetic_labels(H, W)}

        proc = Preprocessor(cfg).run(raw)
        fe = FeatureExtractor(cfg)
        feats = fe.extract(proc)
        sar_s = fe.build_sar_stack(proc, feats)
        opt_s = fe.build_optical_stack(proc, feats)
        sar_p, opt_p, labels = fe.build_patch_dataset(
            sar_s, opt_s, proc["labels"], 16, 8)

        trainer = Trainer(cfg)
        history = trainer.fit(sar_p, opt_p, labels)
        assert len(history["train_loss"]) > 0

        mapper = IceMapper(cfg, trainer.model)
        result = mapper.generate_ice_map(sar_s, opt_s, mc_passes=3)
        assert result["prob_map"].shape == (H, W)

        ranker = LandingSiteRanker(cfg)
        slope  = proc.get("slope", np.zeros((H, W)))
        hazard = feats.get("hazard_map", np.zeros((H, W)))
        shadow = proc.get("shadow_mask", np.zeros((H, W)))
        sites  = ranker.rank(result["prob_map"], result["zone_map"],
                              slope, hazard, shadow, pixel_resolution_m=75.0)
        # At minimum the pipeline runs without error
        assert isinstance(sites, list)
