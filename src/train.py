"""
CryoLunar AI — Training Module
================================
Full supervised training loop for CryoLunarNet with:
  - Focal loss (handles ice / no-ice class imbalance)
  - AdamW + CosineAnnealing LR scheduler
  - Early stopping + model checkpointing
  - On-the-fly patch augmentation (flips, rotations, Gaussian noise)
  - Train / val / test split reporting
"""

import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

from src.utils import load_config, setup_logger, ensure_dirs
from src.model import CryoLunarNet, FocalLoss
from src.model_adapter import build_model, build_criterion

log = setup_logger("train")


# ── DATASET ───────────────────────────────────────────────────────────────────

class IcePatchDataset(Dataset):
    """
    PyTorch Dataset for CryoLunar AI patch training.

    Parameters
    ----------
    sar_patches     : (N, C_sar, P, P) float32
    optical_patches : (N, C_opt, P, P) float32
    labels          : (N,) int64   0=no_ice 1=possible 2=probable
    augment         : bool — apply random flips / rotations / noise
    noise_std       : Gaussian noise standard deviation
    """
    def __init__(self, sar_patches, optical_patches, labels,
                 augment=True, noise_std=0.02):
        assert len(sar_patches) == len(optical_patches) == len(labels)
        self.sar = torch.from_numpy(sar_patches.astype(np.float32))
        self.opt = torch.from_numpy(optical_patches.astype(np.float32))
        self.lbl = torch.from_numpy(labels.astype(np.int64))
        self.augment = augment
        self.noise_std = noise_std

    def __len__(self): return len(self.lbl)

    def __getitem__(self, idx):
        sar = self.sar[idx].clone()
        opt = self.opt[idx].clone()
        lbl = self.lbl[idx]

        if self.augment:
            # Random horizontal / vertical flip
            if torch.rand(1) > 0.5:
                sar = torch.flip(sar, [-1]); opt = torch.flip(opt, [-1])
            if torch.rand(1) > 0.5:
                sar = torch.flip(sar, [-2]); opt = torch.flip(opt, [-2])
            # Random 90° rotation
            k = torch.randint(0, 4, (1,)).item()
            sar = torch.rot90(sar, k, [-2, -1])
            opt = torch.rot90(opt, k, [-2, -1])
            # Gaussian noise
            if self.noise_std > 0:
                sar = sar + torch.randn_like(sar) * self.noise_std
                opt = opt + torch.randn_like(opt) * self.noise_std

        return sar, opt, lbl


# ── TRAINER ───────────────────────────────────────────────────────────────────

class Trainer:
    """
    Training orchestrator for CryoLunarNet.

    Usage
    -----
    >>> trainer = Trainer(config)
    >>> metrics = trainer.train(sar_patches, optical_patches, labels)
    """
    def __init__(self, config: Dict[str, Any]):
        self.cfg = config
        self.tr_cfg = config.get("training", {})
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        log.info("Trainer initialised | device=%s", self.device)

    def train(self, sar_patches: np.ndarray,
              optical_patches: np.ndarray,
              labels: np.ndarray) -> Dict[str, Any]:
        """
        Full training loop.

        Returns
        -------
        dict with trained model, history, best validation accuracy
        """
        seed = self.tr_cfg.get("seed", 42)
        torch.manual_seed(seed)
        np.random.seed(seed)

        # ── Build datasets ────────────────────────────────────────────────────
        aug_cfg = self.cfg.get("features", {}).get("augmentation", {})
        full_ds = IcePatchDataset(
            sar_patches, optical_patches, labels,
            augment=True,
            noise_std=aug_cfg.get("noise_std", 0.02),
        )
        n = len(full_ds)
        val_frac = self.tr_cfg.get("validation_split", 0.2)
        test_frac = self.tr_cfg.get("test_split", 0.1)
        n_val = int(n * val_frac)
        n_test = int(n * test_frac)
        n_train = n - n_val - n_test

        train_ds, val_ds, test_ds = random_split(
            full_ds, [n_train, n_val, n_test],
            generator=torch.Generator().manual_seed(seed),
        )
        # Disable augmentation for val / test
        val_ds.dataset.augment = False
        test_ds.dataset.augment = False

        bs = self.tr_cfg.get("batch_size", 16)
        train_dl = DataLoader(train_ds, batch_size=bs, shuffle=True,
                              num_workers=0, pin_memory=self.device.type == "cuda")
        val_dl = DataLoader(val_ds, batch_size=bs * 2, shuffle=False, num_workers=0)
        test_dl = DataLoader(test_ds, batch_size=bs * 2, shuffle=False, num_workers=0)

        log.info("Dataset: train=%d  val=%d  test=%d", n_train, n_val, n_test)

        # ── Model ─────────────────────────────────────────────────────────────
        model = CryoLunarNet.from_config(self.cfg).to(self.device)
        log.info("Model parameters: %d", model.count_parameters())

        # ── Loss ──────────────────────────────────────────────────────────────
        loss_cfg = self.tr_cfg.get("loss", {})
        alpha = loss_cfg.get("alpha", [0.6, 0.3, 0.1])
        criterion = FocalLoss(
            gamma=loss_cfg.get("gamma", 2.0),
            alpha=alpha,
            label_smoothing=self.tr_cfg.get("label_smoothing", 0.05),
        )

        # ── Optimizer ─────────────────────────────────────────────────────────
        lr = self.tr_cfg.get("learning_rate", 3e-4)
        wd = self.tr_cfg.get("weight_decay", 1e-4)
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

        # ── Scheduler ─────────────────────────────────────────────────────────
        sch_cfg = self.tr_cfg.get("scheduler", {})
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=sch_cfg.get("T_max", self.tr_cfg.get("epochs", 100)),
            eta_min=sch_cfg.get("eta_min", 1e-5),
        )

        # ── Training loop ─────────────────────────────────────────────────────
        epochs = self.tr_cfg.get("epochs", 100)
        patience = self.tr_cfg.get("early_stopping", {}).get("patience", 15)
        min_delta = self.tr_cfg.get("early_stopping", {}).get("min_delta", 1e-3)

        ckpt_dir = self.tr_cfg.get("checkpoint_dir", "data/outputs/checkpoints")
        ensure_dirs(ckpt_dir)
        best_val_loss = float("inf")
        epochs_no_improve = 0
        history = {"train_loss": [], "val_loss": [],
                   "train_acc": [], "val_acc": []}

        for epoch in range(1, epochs + 1):
            t0 = time.time()

            # Train
            train_loss, train_acc = self._run_epoch(
                model, train_dl, criterion, optimizer, train=True
            )
            # Validate
            val_loss, val_acc = self._run_epoch(
                model, val_dl, criterion, optimizer=None, train=False
            )

            scheduler.step()

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["train_acc"].append(train_acc)
            history["val_acc"].append(val_acc)

            dt = time.time() - t0
            log.info(
                "Epoch %3d/%d | train_loss=%.4f acc=%.3f | "
                "val_loss=%.4f acc=%.3f | lr=%.2e | %.1fs",
                epoch, epochs, train_loss, train_acc,
                val_loss, val_acc, scheduler.get_last_lr()[0], dt,
            )

            # Checkpoint best model
            if val_loss < best_val_loss - min_delta:
                best_val_loss = val_loss
                epochs_no_improve = 0
                if self.tr_cfg.get("save_best", True):
                    ckpt_path = os.path.join(ckpt_dir, "best_model.pt")
                    torch.save({
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "val_loss": val_loss,
                        "val_acc": val_acc,
                        "config": self.cfg,
                    }, ckpt_path)
                    log.info("  ✓ Best model saved → %s", ckpt_path)
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    log.info("Early stopping triggered at epoch %d.", epoch)
                    break

        # ── Test evaluation ───────────────────────────────────────────────────
        test_loss, test_acc = self._run_epoch(
            model, test_dl, criterion, optimizer=None, train=False
        )
        log.info("Test  | loss=%.4f  acc=%.3f", test_loss, test_acc)

        return {
            "model": model,
            "history": history,
            "best_val_loss": best_val_loss,
            "test_loss": test_loss,
            "test_acc": test_acc,
        }

    def _run_epoch(self, model, dataloader, criterion,
                   optimizer, train: bool) -> Tuple[float, float]:
        model.train() if train else model.eval()
        total_loss, correct, total = 0.0, 0, 0

        ctx = torch.enable_grad() if train else torch.no_grad()
        with ctx:
            for sar, opt, labels in dataloader:
                sar = sar.to(self.device)
                opt = opt.to(self.device)
                labels = labels.to(self.device)

                out = model(sar, opt)
                loss = criterion(out["logits"], labels)

                if train:
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()

                total_loss += loss.item() * len(labels)
                preds = out["logits"].argmax(dim=-1)
                correct += (preds == labels).sum().item()
                total += len(labels)

        return total_loss / max(total, 1), correct / max(total, 1)

    def load_checkpoint(self, ckpt_path: str) -> CryoLunarNet:
        """Load a saved checkpoint and return the model."""
        ckpt = torch.load(ckpt_path, map_location=self.device)
        model = CryoLunarNet.from_config(ckpt.get("config", self.cfg))
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(self.device)
        model.eval()
        log.info("Checkpoint loaded: epoch=%d  val_loss=%.4f  val_acc=%.3f",
                 ckpt.get("epoch", "?"), ckpt.get("val_loss", 0),
                 ckpt.get("val_acc", 0))
        return model


# ── STANDALONE TEST ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from src.utils import (load_config, generate_synthetic_dfsar,
                            generate_synthetic_ohrc, generate_synthetic_labels)
    from src.preprocessing import Preprocessor
    from src.feature_extraction import FeatureExtractor

    cfg = load_config("config.yaml")
    cfg["training"]["epochs"] = 3
    cfg["training"]["batch_size"] = 8

    raw = {**generate_synthetic_dfsar(128, 128), **generate_synthetic_ohrc(128, 128)}
    labels = generate_synthetic_labels(128, 128)
    processed = Preprocessor(cfg).run(raw)
    extracted = FeatureExtractor(cfg).extract_patches(processed, labels)

    trainer = Trainer(cfg)
    result = trainer.train(
        extracted["sar_patches"],
        extracted["optical_patches"],
        extracted["label_patches"],
    )
    print(f"\nTraining complete | test_acc={result['test_acc']:.3f}")
