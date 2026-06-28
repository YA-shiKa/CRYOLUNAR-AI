"""
CryoLunar AI — Evaluation Module
===================================
Post-training evaluation with:
  • Confusion matrix + per-class metrics
  • ROC-AUC for ice detection (binary: ice vs no-ice)
  • MC Dropout calibration (reliability diagram)
  • Spatial uncertainty statistics
  • Comparison with baseline (random / simple threshold)
"""

import numpy as np
import logging
import os
from typing import Dict, List, Optional, Tuple, Any

import torch
import torch.nn.functional as F

from src.utils import setup_logger, ensure_dirs

log = setup_logger("evaluate")


# ── CONFUSION MATRIX ─────────────────────────────────────────────────────────

def confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = 3,
) -> np.ndarray:
    """
    Compute multi-class confusion matrix.

    Returns
    -------
    cm : (num_classes, num_classes) int array
         cm[i, j] = samples with true class i predicted as j
    """
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true.flatten(), y_pred.flatten()):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[int(t), int(p)] += 1
    return cm


def per_class_metrics(cm: np.ndarray) -> Dict[str, List[float]]:
    """Derive precision, recall, F1 from confusion matrix."""
    K = cm.shape[0]
    precision, recall, f1, support = [], [], [], []
    for c in range(K):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        p = tp / (tp + fp + 1e-8)
        r = tp / (tp + fn + 1e-8)
        f = 2 * p * r / (p + r + 1e-8)
        precision.append(float(p))
        recall.append(float(r))
        f1.append(float(f))
        support.append(int(cm[c, :].sum()))
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": support,
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "macro_f1": float(np.mean(f1)),
        "accuracy": float(np.trace(cm) / cm.sum()),
    }


def print_confusion_matrix(cm: np.ndarray, class_names: List[str]):
    """Pretty-print a confusion matrix."""
    K = len(class_names)
    width = max(len(n) for n in class_names) + 2
    header = " " * (width + 2) + "  ".join(f"{n:>{width}}" for n in class_names)
    print("\nConfusion Matrix (rows=true, cols=predicted)")
    print(header)
    print("-" * len(header))
    for i, name in enumerate(class_names):
        row = "  ".join(f"{cm[i, j]:>{width}d}" for j in range(K))
        print(f"{name:>{width}} | {row}")


# ── ROC-AUC (BINARY ICE DETECTION) ───────────────────────────────────────────

def compute_roc_auc(
    y_true: np.ndarray,    # 0 or 1 (no_ice=0, ice=1+)
    y_score: np.ndarray,   # probability score for ice class
    n_thresholds: int = 200,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Compute ROC curve and AUC for binary ice detection.

    Parameters
    ----------
    y_true  : binary labels (0 = no ice, 1 = ice)
    y_score : continuous score (higher → more likely ice)
    n_thresholds : number of threshold points

    Returns
    -------
    fpr, tpr, auc
    """
    thresholds = np.linspace(0.0, 1.0, n_thresholds)
    fpr_list, tpr_list = [], []

    for t in thresholds:
        pred = (y_score >= t).astype(int)
        tp = ((pred == 1) & (y_true == 1)).sum()
        fp = ((pred == 1) & (y_true == 0)).sum()
        tn = ((pred == 0) & (y_true == 0)).sum()
        fn = ((pred == 0) & (y_true == 1)).sum()
        fpr = fp / (fp + tn + 1e-8)
        tpr = tp / (tp + fn + 1e-8)
        fpr_list.append(fpr)
        tpr_list.append(tpr)

    fpr_arr = np.array(fpr_list)
    tpr_arr = np.array(tpr_list)
    auc = float(np.trapezoid(tpr_arr[::-1], fpr_arr[::-1]))
    return fpr_arr, tpr_arr, auc


# ── CALIBRATION (RELIABILITY DIAGRAM) ────────────────────────────────────────

def reliability_diagram(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, np.ndarray]:
    """
    Compute reliability diagram data (confidence calibration).

    Parameters
    ----------
    y_true : binary true labels
    y_prob : predicted probabilities for positive class
    n_bins : number of confidence bins

    Returns
    -------
    dict with 'bin_confs', 'bin_accs', 'bin_sizes', 'ece'
    """
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_confs, bin_accs, bin_sizes = [], [], []

    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (y_prob >= lo) & (y_prob < hi)
        if mask.sum() == 0:
            bin_confs.append((lo + hi) / 2)
            bin_accs.append(0.0)
            bin_sizes.append(0)
        else:
            bin_confs.append(float(y_prob[mask].mean()))
            bin_accs.append(float(y_true[mask].mean()))
            bin_sizes.append(int(mask.sum()))

    bin_confs = np.array(bin_confs)
    bin_accs = np.array(bin_accs)
    bin_sizes = np.array(bin_sizes)

    # Expected Calibration Error
    ece = float(np.sum(bin_sizes * np.abs(bin_accs - bin_confs)) / bin_sizes.sum())

    return {
        "bin_confs": bin_confs,
        "bin_accs": bin_accs,
        "bin_sizes": bin_sizes,
        "ece": ece,
    }


# ── UNCERTAINTY STATISTICS ────────────────────────────────────────────────────

def uncertainty_statistics(
    uncertainty_map: np.ndarray,
    zone_map: np.ndarray,
) -> Dict[str, Any]:
    """
    Compute per-zone uncertainty statistics.

    Parameters
    ----------
    uncertainty_map : (H, W) MC Dropout entropy
    zone_map        : (H, W) int zone labels 0–3

    Returns
    -------
    dict with per-zone mean/std uncertainty
    """
    zone_names = {0: "No Ice", 1: "Low", 2: "Medium", 3: "High"}
    stats = {}
    for z in range(4):
        mask = zone_map == z
        if mask.any():
            vals = uncertainty_map[mask]
            stats[zone_names[z]] = {
                "mean_entropy": round(float(vals.mean()), 5),
                "std_entropy": round(float(vals.std()), 5),
                "max_entropy": round(float(vals.max()), 5),
                "pixel_count": int(mask.sum()),
            }
    return stats


# ── BASELINE COMPARISONS ──────────────────────────────────────────────────────

def cpr_threshold_baseline(
    cpr_map: np.ndarray,
    threshold: float = 1.0,
) -> np.ndarray:
    """
    Simple CPR-threshold baseline (no ML).
    Predicts ice wherever CPR > threshold.

    Returns
    -------
    pred_labels : (H, W) binary — 1 = ice, 0 = no-ice
    """
    return (cpr_map > threshold).astype(np.int64)


def random_baseline(shape: Tuple[int, int], seed: int = 0) -> np.ndarray:
    """Random classifier baseline — predicts uniform class distribution."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, 3, size=shape)


# ── FULL EVALUATOR ────────────────────────────────────────────────────────────

class Evaluator:
    """
    Runs a complete evaluation suite for CryoLunarNet.

    Parameters
    ----------
    config : config dict
    model  : trained CryoLunarNet
    device : torch device
    """

    CLASS_NAMES = ["No Ice", "Possible Ice", "Probable Ice"]

    def __init__(self, config: Dict[str, Any],
                 model: torch.nn.Module,
                 device: Optional[torch.device] = None):
        self.cfg = config
        self.model = model
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()
        log.info("Evaluator initialised.")

    def evaluate_dataset(
        self,
        sar_patches: np.ndarray,
        opt_patches: np.ndarray,
        labels: np.ndarray,
        mc_passes: int = 50,
        batch_size: int = 32,
    ) -> Dict[str, Any]:
        """
        Full evaluation: accuracy, F1, AUC, calibration, uncertainty.

        Returns
        -------
        dict with all metrics
        """
        all_probs, all_preds, all_entropies = [], [], []
        N = len(labels)

        for i in range(0, N, batch_size):
            sar_b = torch.from_numpy(
                sar_patches[i:i + batch_size]).float().to(self.device)
            opt_b = torch.from_numpy(
                opt_patches[i:i + batch_size]).float().to(self.device)

            with torch.no_grad():
                if mc_passes > 0:
                    mean_p, entropy = self.model.predict_with_uncertainty(
                        sar_b, opt_b, num_passes=mc_passes)
                    probs = mean_p.cpu().numpy()
                    ent = entropy.cpu().numpy()
                else:
                    logits = self.model(sar_b, opt_b)
                    probs = F.softmax(logits, dim=-1).cpu().numpy()
                    ent = np.zeros(len(sar_b))

            preds = probs.argmax(axis=-1)
            all_probs.extend(probs)
            all_preds.extend(preds)
            all_entropies.extend(ent)

        all_probs = np.array(all_probs)
        all_preds = np.array(all_preds, dtype=np.int64)
        all_entropies = np.array(all_entropies)

        # 1. Confusion matrix
        cm = confusion_matrix(labels, all_preds, num_classes=3)
        clf_metrics = per_class_metrics(cm)

        # 2. ROC-AUC (binary: ice vs no-ice)
        binary_true = (labels >= 1).astype(int)
        ice_score = all_probs[:, 2] + 0.5 * all_probs[:, 1]
        fpr, tpr, auc = compute_roc_auc(binary_true, ice_score)

        # 3. Calibration
        calib = reliability_diagram(binary_true, ice_score)

        # 4. Uncertainty statistics
        unc_stats = {
            "mean_entropy": float(all_entropies.mean()),
            "std_entropy": float(all_entropies.std()),
            "high_uncertainty_pct": float((
                all_entropies > np.percentile(all_entropies, 90)).mean() * 100),
        }

        # 5. Per-class breakdown
        class_stats = {}
        for c, name in enumerate(self.CLASS_NAMES):
            class_stats[name] = {
                "precision": round(clf_metrics["precision"][c], 4),
                "recall": round(clf_metrics["recall"][c], 4),
                "f1": round(clf_metrics["f1"][c], 4),
                "support": clf_metrics["support"][c],
            }

        results = {
            "accuracy": round(clf_metrics["accuracy"], 4),
            "macro_f1": round(clf_metrics["macro_f1"], 4),
            "macro_precision": round(clf_metrics["macro_precision"], 4),
            "macro_recall": round(clf_metrics["macro_recall"], 4),
            "roc_auc": round(auc, 4),
            "ece": round(calib["ece"], 4),
            "per_class": class_stats,
            "uncertainty": unc_stats,
            "confusion_matrix": cm.tolist(),
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist(),
        }

        self._log_results(results)
        return results

    def _log_results(self, results: Dict):
        log.info("=" * 50)
        log.info("CryoLunar AI — Evaluation Results")
        log.info("  Accuracy    : %.4f", results["accuracy"])
        log.info("  Macro F1    : %.4f", results["macro_f1"])
        log.info("  ROC-AUC     : %.4f", results["roc_auc"])
        log.info("  ECE         : %.4f", results["ece"])
        for cls, m in results["per_class"].items():
            log.info("  [%s] P=%.3f R=%.3f F1=%.3f (n=%d)",
                     cls, m["precision"], m["recall"], m["f1"], m["support"])
        log.info("=" * 50)

    def plot_evaluation(
        self,
        results: Dict[str, Any],
        output_path: str,
    ):
        """Plot ROC curve, calibration diagram, and confusion matrix."""
        import matplotlib.pyplot as plt
        import matplotlib.colors as mcolors

        fig, axes = plt.subplots(1, 3, figsize=(18, 5), facecolor="#0a0a1a")

        # --- ROC Curve ---
        fpr = np.array(results["fpr"])
        tpr = np.array(results["tpr"])
        ax = axes[0]
        ax.plot(fpr, tpr, color="cyan", lw=2,
                label=f"AUC = {results['roc_auc']:.4f}")
        ax.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1)
        ax.set_title("ROC Curve — Ice Detection", color="white")
        ax.set_xlabel("False Positive Rate", color="white")
        ax.set_ylabel("True Positive Rate", color="white")
        ax.legend(facecolor="#1a1a2e", edgecolor="white", labelcolor="white")
        ax.set_facecolor("#1a1a2e")
        ax.tick_params(colors="white")

        # --- Calibration Diagram ---
        # Recompute from stored confusion matrix data
        ax = axes[1]
        ax.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1,
                label="Perfect calibration")
        ax.set_title(f"Calibration Diagram (ECE={results['ece']:.4f})",
                     color="white")
        ax.set_xlabel("Mean Confidence", color="white")
        ax.set_ylabel("Fraction Correct", color="white")
        ax.set_facecolor("#1a1a2e")
        ax.tick_params(colors="white")
        ax.legend(facecolor="#1a1a2e", edgecolor="white", labelcolor="white")

        # --- Confusion Matrix ---
        cm = np.array(results["confusion_matrix"])
        ax = axes[2]
        im = ax.imshow(cm, cmap="Blues", interpolation="nearest")
        plt.colorbar(im, ax=ax, fraction=0.046)
        ax.set_title("Confusion Matrix", color="white")
        ax.set_xlabel("Predicted", color="white")
        ax.set_ylabel("True", color="white")
        ax.set_xticks(range(3))
        ax.set_yticks(range(3))
        ax.set_xticklabels(["No Ice", "Possible", "Probable"],
                           color="white", rotation=30)
        ax.set_yticklabels(["No Ice", "Possible", "Probable"], color="white")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white", fontsize=10)
        ax.set_facecolor("#1a1a2e")

        fig.suptitle(
            "CryoLunar AI — Model Evaluation | Chandrayaan-2 SAR + OHRC",
            color="white", fontsize=13,
        )
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        plt.close()
        log.info("Evaluation plot saved: %s", output_path)


# ── STANDALONE TEST ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from src.utils import load_config, generate_synthetic_dfsar, generate_synthetic_ohrc, generate_synthetic_labels
    from src.preprocessing import Preprocessor
    from src.feature_extraction import FeatureExtractor
    from src.model_adapter import build_model

    cfg = load_config("config.yaml")
    raw = {**generate_synthetic_dfsar(128, 128), **generate_synthetic_ohrc(128, 128)}
    raw["labels"] = generate_synthetic_labels(128, 128)

    prep = Preprocessor(cfg)
    proc = prep.run(raw)
    fe = FeatureExtractor(cfg)
    feats = fe.extract(proc)
    sar_s = fe.build_sar_stack(proc, feats)
    opt_s = fe.build_optical_stack(proc, feats)
    sar_p, opt_p, labels = fe.build_patch_dataset(sar_s, opt_s, proc["labels"],
                                                   patch_size=32, stride=16)

    model = build_model(cfg, mode="classify")
    evaluator = Evaluator(cfg, model)

    # Quick eval with untrained model (just to test the pipeline)
    results = evaluator.evaluate_dataset(sar_p, opt_p, labels, mc_passes=5)

    print("\n=== Evaluation Summary ===")
    print(f"  Accuracy  : {results['accuracy']:.4f}")
    print(f"  Macro F1  : {results['macro_f1']:.4f}")
    print(f"  ROC-AUC   : {results['roc_auc']:.4f}")
    print(f"  ECE       : {results['ece']:.4f}")

    cm = np.array(results["confusion_matrix"])
    print_confusion_matrix(cm, ["No Ice", "Possible", "Probable"])
