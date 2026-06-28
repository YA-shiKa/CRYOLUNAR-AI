"""
CryoLunar AI — Model Adapter
==============================
Wraps the uploaded model.py to expose build_model() / build_criterion()
and ensures predict_with_uncertainty() always returns (tensor, tensor).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
from typing import Dict, Tuple, Any

log = logging.getLogger("model_adapter")

from src.model import CryoLunarNet, FocalLoss


# ── Normalise predict_with_uncertainty to always return (tensor, tensor) ──────

def _pwu_tuple(self, sar, optical, num_passes=50):
    """Wrap dict-returning predict_with_uncertainty to return (mean_p, entropy)."""
    raw = self._orig_ppu(sar, optical, num_passes)
    if isinstance(raw, dict):
        return raw["mean_probs"], raw["uncertainty"]
    if isinstance(raw, (tuple, list)):
        return raw[0], raw[1]
    raise RuntimeError(f"Unexpected predict_with_uncertainty output: {type(raw)}")


def _pwu_fallback(self, sar, optical, num_passes=50):
    """MC Dropout fallback for models without predict_with_uncertainty."""
    self.train()
    with torch.no_grad():
        probs = []
        for _ in range(num_passes):
            out = self(sar, optical)
            p = out.get("probs", F.softmax(out.get("logits", out), dim=-1)) \
                if isinstance(out, dict) else F.softmax(out, dim=-1)
            probs.append(p)
    self.eval()
    stack  = torch.stack(probs, dim=0)
    mean_p = stack.mean(dim=0)
    entropy = -(mean_p * torch.log(mean_p + 1e-8)).sum(dim=-1)
    return mean_p, entropy


def _count_params(self):
    return sum(p.numel() for p in self.parameters() if p.requires_grad)


# Apply patches
if not hasattr(CryoLunarNet, "count_parameters"):
    CryoLunarNet.count_parameters = _count_params

if hasattr(CryoLunarNet, "predict_with_uncertainty"):
    CryoLunarNet._orig_ppu = CryoLunarNet.predict_with_uncertainty
    CryoLunarNet.predict_with_uncertainty = _pwu_tuple
else:
    CryoLunarNet.predict_with_uncertainty = _pwu_fallback


# ── FACTORY FUNCTIONS ─────────────────────────────────────────────────────────

def build_model(config: Dict[str, Any], mode: str = "classify") -> CryoLunarNet:
    """Instantiate CryoLunarNet from config."""
    m_cfg   = config.get("model", {})
    sar_cfg = m_cfg.get("sar_branch", {})
    opt_cfg = m_cfg.get("optical_branch", {})
    clf_cfg = m_cfg.get("classifier", {})
    unc_cfg = m_cfg.get("uncertainty", {})

    import inspect
    sig    = inspect.signature(CryoLunarNet.__init__)
    params = list(sig.parameters.keys())

    # Try the uploaded from_config static method first
    if hasattr(CryoLunarNet, "from_config"):
        try:
            model = CryoLunarNet.from_config(config)
            log.info("CryoLunarNet built via from_config()")
            return model
        except Exception:
            pass

    # Try various constructor signatures
    for kwargs in [
        dict(sar_in_channels  = sar_cfg.get("in_channels", 4),
             opt_in_channels  = opt_cfg.get("in_channels", 3),
             encoder_channels = sar_cfg.get("conv_layers", [32, 64, 128, 256]),
             num_classes      = clf_cfg.get("output_classes", 3),
             mc_dropout_p     = unc_cfg.get("dropout_rate", 0.3),
             mode             = mode),
        dict(sar_channels = sar_cfg.get("in_channels", 4),
             opt_channels = opt_cfg.get("in_channels", 3),
             num_classes  = clf_cfg.get("output_classes", 3)),
        dict(sar_in = sar_cfg.get("in_channels", 4),
             opt_in = opt_cfg.get("in_channels", 3)),
        {},
    ]:
        # Filter to only accepted params
        valid = {k: v for k, v in kwargs.items() if k in params}
        try:
            model = CryoLunarNet(**valid)
            n = sum(p.numel() for p in model.parameters() if p.requires_grad)
            log.info("CryoLunarNet built — %s params | kwargs=%s",
                     f"{n:,}", list(valid.keys()))
            return model
        except TypeError:
            continue

    raise RuntimeError("Could not instantiate CryoLunarNet with any signature.")


def build_criterion(config: Dict[str, Any]) -> nn.Module:
    """Build loss function from config."""
    loss_cfg  = config.get("training", {}).get("loss", {})
    loss_type = loss_cfg.get("type", "focal_loss")

    if loss_type == "focal_loss":
        import inspect
        fl_params = list(inspect.signature(FocalLoss.__init__).parameters.keys())
        kwargs = {}
        if "alpha"    in fl_params: kwargs["alpha"] = loss_cfg.get("alpha")
        if "gamma"    in fl_params: kwargs["gamma"] = loss_cfg.get("gamma", 2.0)
        if "num_classes" in fl_params:
            kwargs["num_classes"] = config.get("model", {}) \
                .get("classifier", {}).get("output_classes", 3)
        try:
            return FocalLoss(**kwargs)
        except Exception:
            return FocalLoss()
    else:
        alpha  = loss_cfg.get("alpha")
        weight = torch.tensor(alpha) if alpha else None
        return nn.CrossEntropyLoss(weight=weight)


# ── Fix predict_with_uncertainty to return dict (for ice_mapper) AND
#    support tuple unpacking (for train/evaluate) ───────────────────────────

class _MCResult:
    """
    Dual-mode return object: supports both dict-access and tuple unpacking.
    ice_mapper.py uses result["ice_prob"] / result["uncertainty"]
    train_adapter / evaluate use:  mean_p, entropy = result
    """
    def __init__(self, mean_probs, entropy):
        self.mean_probs = mean_probs
        self.uncertainty = entropy
        # ice_prob: P(probable) + P(possible)  (classes 2 and 1)
        self.ice_prob = mean_probs[:, 2] + mean_probs[:, 1] \
            if mean_probs.shape[-1] >= 3 else mean_probs[:, -1]

    def __getitem__(self, key):
        return getattr(self, key)

    def __iter__(self):
        return iter([self.mean_probs, self.uncertainty])


def _pwu_compat(self, sar, optical, num_passes=50):
    """Return _MCResult supporting both dict and tuple unpacking."""
    raw = self._orig_ppu(sar, optical, num_passes)
    if isinstance(raw, dict):
        mean_p  = raw["mean_probs"]
        entropy = raw["uncertainty"]
    elif isinstance(raw, (tuple, list)):
        mean_p, entropy = raw[0], raw[1]
    elif isinstance(raw, _MCResult):
        return raw
    else:
        raise RuntimeError(f"Unexpected predict_with_uncertainty output: {type(raw)}")
    return _MCResult(mean_p, entropy)


# Re-apply the compatible wrapper
CryoLunarNet._orig_ppu = getattr(
    CryoLunarNet, "_orig_ppu",
    CryoLunarNet.predict_with_uncertainty)
CryoLunarNet.predict_with_uncertainty = _pwu_compat
