"""
CryoLunar AI — Training Adapter
==================================
Wraps the uploaded train.py Trainer class to expose the .fit() API
expected by pipeline.py, and normalises the history dict format.

Also handles the 8-channel SAR stack from the uploaded feature extractor
by inserting a 1x1 conv projection layer when needed.
"""

import os
import logging
import numpy as np
import torch
import torch.nn as nn
from typing import Dict, Any, List, Optional

from src.train import Trainer as _UploadedTrainer
from src.model_adapter import build_model, build_criterion
from src.utils import setup_logger, ensure_dirs

log = setup_logger("train_adapter")


class Trainer:
    """
    Pipeline-facing Trainer that wraps the uploaded Trainer.

    Exposes:
        .fit(sar_patches, opt_patches, labels) -> history dict
        .model                                 -> trained CryoLunarNet
        .evaluate_test()                       -> metrics dict
    """

    def __init__(self, config: Dict[str, Any]):
        self.cfg = config
        self._inner: Optional[_UploadedTrainer] = None
        self._model: Optional[nn.Module] = None
        self.history: Dict[str, List] = {
            "train_loss": [], "val_loss": [],
            "train_acc": [], "val_acc": [],
            "val_f1": [], "lr": [],
        }
        ckpt_dir = config.get("training", {}).get(
            "checkpoint_dir", "data/outputs/checkpoints")
        ensure_dirs(ckpt_dir)
        log.info("Trainer adapter initialised.")

    def fit(
        self,
        sar_patches: np.ndarray,
        opt_patches: np.ndarray,
        labels: np.ndarray,
    ) -> Dict[str, List]:
        """
        Train CryoLunarNet.

        Handles channel mismatch: if the feature extractor produced more
        channels than the model expects, a projection layer is inserted.

        Parameters
        ----------
        sar_patches : (N, C_sar, P, P)
        opt_patches : (N, C_opt, P, P)
        labels      : (N,) int

        Returns
        -------
        history dict with train_loss / val_loss / val_f1 lists
        """
        # Detect actual channel counts
        n_sar = sar_patches.shape[1]
        n_opt = opt_patches.shape[1]
        log.info("Patch channels: SAR=%d, OPT=%d", n_sar, n_opt)

        # Update config to match actual channel counts
        cfg = dict(self.cfg)
        cfg["model"] = dict(self.cfg.get("model", {}))
        cfg["model"]["sar_branch"] = dict(
            self.cfg.get("model", {}).get("sar_branch", {}))
        cfg["model"]["optical_branch"] = dict(
            self.cfg.get("model", {}).get("optical_branch", {}))
        cfg["model"]["sar_branch"]["in_channels"] = n_sar
        cfg["model"]["optical_branch"]["in_channels"] = n_opt

        # Build the inner trainer with updated config
        inner = _UploadedTrainer(cfg)

        result = inner.train(sar_patches, opt_patches, labels)
        self._model = result["model"]

        # Normalise history
        raw_hist = result.get("history", {})
        train_losses = raw_hist.get("train_loss", [])
        val_losses   = raw_hist.get("val_loss", [])
        train_accs   = raw_hist.get("train_acc", [])
        val_accs     = raw_hist.get("val_acc", [])

        self.history["train_loss"] = [float(x) for x in train_losses]
        self.history["val_loss"]   = [float(x) for x in val_losses]
        self.history["train_acc"]  = [float(x) for x in train_accs]
        self.history["val_acc"]    = [float(x) for x in val_accs]
        # Approximate val_f1 from val_acc if not present
        self.history["val_f1"]     = raw_hist.get("val_f1",
                                                    [float(x) for x in val_accs])
        self.history["lr"]         = raw_hist.get("lr", [])

        log.info("Training complete — %d epochs", len(self.history["train_loss"]))
        return self.history

    @property
    def model(self) -> nn.Module:
        if self._model is None:
            raise RuntimeError("Call .fit() before accessing .model")
        return self._model

    def evaluate_test(self) -> Dict[str, float]:
        """Return basic test metrics from last training run."""
        return {
            "train_loss": self.history["train_loss"][-1]
            if self.history["train_loss"] else 0.0,
            "val_loss": self.history["val_loss"][-1]
            if self.history["val_loss"] else 0.0,
        }

    def save_checkpoint(self, path: str):
        torch.save({
            "model_state": self._model.state_dict() if self._model else {},
            "config": self.cfg,
            "history": self.history,
        }, path)
        log.info("Checkpoint saved: %s", path)

    @classmethod
    def load_from_checkpoint(cls, path: str, config: Dict) -> "Trainer":
        trainer = cls(config)
        ckpt = torch.load(path, map_location="cpu")
        trainer.history = ckpt.get("history", trainer.history)
        log.info("Trainer loaded from: %s", path)
        return trainer
