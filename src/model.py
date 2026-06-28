"""
CryoLunar AI — Neural Network Architecture
============================================
Dual-Branch CNN with Cross-Modal Attention Fusion (CBAM-style)
and Monte Carlo Dropout for uncertainty quantification.

Architecture
------------
  Branch A (SAR)    : Conv→BN→ReLU stages + Residual + CBAM → GAP → embedding
  Branch B (Optical): Conv→BN→ReLU stages + Residual + CBAM → GAP → embedding
  Fusion            : Cross-Modal Attention → fused vector
  Head              : MLP + MC Dropout → 3-class softmax
Classes: 0=no_ice  1=possible_ice  2=probable_ice
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Dict, Optional


# ── BLOCKS ───────────────────────────────────────────────────────────────────

class ConvBNReLU(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3, padding=1, stride=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.block(x)


class ResidualBlock(nn.Module):
    def __init__(self, channels, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            ConvBNReLU(channels, channels),
            nn.Dropout2d(dropout),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)
    def forward(self, x): return self.relu(self.net(x) + x)


class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        mid = max(channels // reduction, 4)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(nn.Linear(channels, mid, bias=False),
                                nn.ReLU(inplace=True),
                                nn.Linear(mid, channels, bias=False))
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        B, C = x.shape[:2]
        a = self.fc(self.avg_pool(x).view(B, C))
        m = self.fc(self.max_pool(x).view(B, C))
        return x * self.sigmoid(a + m).view(B, C, 1, 1)


class SpatialAttention(nn.Module):
    def __init__(self, kernel=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel, padding=kernel // 2, bias=False)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        avg = x.mean(dim=1, keepdim=True)
        mx, _ = x.max(dim=1, keepdim=True)
        return x * self.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))


class CBAMBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.ch = ChannelAttention(channels, reduction)
        self.sp = SpatialAttention()
    def forward(self, x): return self.sp(self.ch(x))


# ── CNN BRANCH ───────────────────────────────────────────────────────────────

class CNNBranch(nn.Module):
    """Single modality encoder: (B, C_in, H, W) → (B, D)"""
    def __init__(self, in_channels, stage_channels=[32, 64, 128, 256], dropout=0.3):
        super().__init__()
        self.stem = ConvBNReLU(in_channels, stage_channels[0], kernel=5, padding=2)
        stages = []
        prev = stage_channels[0]
        for out_ch in stage_channels:
            stages.append(nn.Sequential(
                ConvBNReLU(prev, out_ch, stride=2) if prev != out_ch
                else ConvBNReLU(prev, out_ch),
                ResidualBlock(out_ch, dropout),
                CBAMBlock(out_ch),
            ))
            prev = out_ch
        self.stages = nn.ModuleList(stages)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.out_channels = stage_channels[-1]

    def forward(self, x):
        x = self.stem(x)
        for s in self.stages: x = s(x)
        return self.gap(x).flatten(1)


# ── FUSION ───────────────────────────────────────────────────────────────────

class AttentionFusion(nn.Module):
    """Cross-modal attention: (f_sar, f_opt) → fused (B, fusion_dim)"""
    def __init__(self, feat_dim, fusion_dim=512, num_heads=4, dropout=0.2):
        super().__init__()
        self.proj_sar = nn.Linear(feat_dim, fusion_dim)
        self.proj_opt = nn.Linear(feat_dim, fusion_dim)
        self.attn = nn.MultiheadAttention(fusion_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(fusion_dim)
        self.ffn = nn.Sequential(
            nn.Linear(fusion_dim * 2, fusion_dim),
            nn.GELU(), nn.Dropout(dropout),
            nn.Linear(fusion_dim, fusion_dim),
        )

    def forward(self, f_sar, f_opt):
        q = self.proj_sar(f_sar).unsqueeze(1)
        k = self.proj_opt(f_opt).unsqueeze(1)
        attn_out, _ = self.attn(q, k, k)
        attn_out = self.norm(attn_out.squeeze(1))
        fused = self.ffn(torch.cat([attn_out, self.proj_opt(f_opt)], dim=-1))
        return fused + attn_out


# ── CLASSIFIER HEAD ───────────────────────────────────────────────────────────

class ClassifierHead(nn.Module):
    def __init__(self, in_dim, hidden=[256, 128], num_classes=3, dropout=0.4):
        super().__init__()
        layers = []
        prev = in_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.GELU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, num_classes))
        self.net = nn.Sequential(*layers)
    def forward(self, x): return self.net(x)


# ── MAIN MODEL ───────────────────────────────────────────────────────────────

class CryoLunarNet(nn.Module):
    """
    CryoLunar AI Dual-Branch CNN with Attention Fusion.
    
    Inputs : sar (B, C_sar, P, P), optical (B, C_opt, P, P)
    Outputs: logits (B, 3), probs (B, 3), embeddings
    """
    def __init__(self, sar_in=8, optical_in=6,
                 stage_channels=[32, 64, 128, 256],
                 fusion_dim=512, num_classes=3,
                 dropout=0.3, classifier_dropout=0.4):
        super().__init__()
        self.sar_branch = CNNBranch(sar_in, stage_channels, dropout)
        self.opt_branch = CNNBranch(optical_in, stage_channels, dropout)
        self.fusion = AttentionFusion(stage_channels[-1], fusion_dim, dropout=dropout)
        self.head = ClassifierHead(fusion_dim, num_classes=num_classes,
                                   dropout=classifier_dropout)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None: nn.init.zeros_(m.bias)

    def forward(self, sar, optical):
        f_sar = self.sar_branch(sar)
        f_opt = self.opt_branch(optical)
        fused = self.fusion(f_sar, f_opt)
        logits = self.head(fused)
        return {"logits": logits, "probs": F.softmax(logits, -1),
                "sar_feat": f_sar, "optical_feat": f_opt, "fused_feat": fused}

    def predict_with_uncertainty(self, sar, optical, num_passes=50):
        """MC Dropout: keep dropout active, run num_passes forward passes."""
        self.train()
        all_probs = []
        with torch.no_grad():
            for _ in range(num_passes):
                all_probs.append(self.forward(sar, optical)["probs"])
        self.eval()
        stack = torch.stack(all_probs, 0)   # (T, B, C)
        mean_p = stack.mean(0)
        variance = stack.var(0)
        entropy = -(mean_p * torch.log(mean_p + 1e-10)).sum(-1)
        ice_prob = mean_p[:, 1] + mean_p[:, 2]
        return {"mean_probs": mean_p, "uncertainty": entropy,
                "variance": variance, "ice_prob": ice_prob}

    @staticmethod
    def from_config(cfg):
        m = cfg.get("model", {})
        return CryoLunarNet(
            sar_in=m.get("sar_branch", {}).get("in_channels", 8),
            optical_in=m.get("optical_branch", {}).get("in_channels", 6),
            stage_channels=m.get("sar_branch", {}).get("conv_layers", [32, 64, 128, 256]),
            fusion_dim=m.get("attention_fusion", {}).get("fusion_channels", 512),
            num_classes=m.get("classifier", {}).get("output_classes", 3),
            dropout=m.get("sar_branch", {}).get("dropout", 0.3),
            classifier_dropout=m.get("classifier", {}).get("dropout", 0.4),
        )

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ── FOCAL LOSS ────────────────────────────────────────────────────────────────

class FocalLoss(nn.Module):
    """FL(p) = -α(1-p)^γ log(p)  for imbalanced ice/no-ice classes."""
    def __init__(self, gamma=2.0, alpha=None, label_smoothing=0.05):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.ls = label_smoothing

    def forward(self, logits, targets):
        C = logits.size(-1)
        log_p = F.log_softmax(logits, -1)
        p = torch.exp(log_p)
        if self.ls > 0:
            smooth = torch.full_like(log_p, self.ls / (C - 1))
            smooth.scatter_(1, targets.unsqueeze(1), 1.0 - self.ls)
            loss = -(smooth * log_p).sum(-1)
            pt = (smooth * p).sum(-1)
        else:
            loss = F.nll_loss(log_p, targets, reduction="none")
            pt = p.gather(1, targets.unsqueeze(1)).squeeze(1)
        fw = (1 - pt) ** self.gamma
        if self.alpha is not None:
            at = torch.tensor(self.alpha, device=logits.device, dtype=logits.dtype)
            fw = fw * at[targets]
        return (fw * loss).mean()


# ── TEST ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from src.utils import load_config
    cfg = load_config("config.yaml")
    model = CryoLunarNet.from_config(cfg)
    model.eval()
    print(f"\nCryoLunarNet  |  params: {model.count_parameters():,}")
    sar = torch.randn(4, 8, 64, 64)
    opt = torch.randn(4, 6, 64, 64)
    out = model(sar, opt)
    print(f"  logits: {out['logits'].shape}  probs: {out['probs'].shape}")
    mc = model.predict_with_uncertainty(sar, opt, num_passes=5)
    print(f"  ice_prob: {mc['ice_prob'].shape}  uncertainty: {mc['uncertainty'].shape}")
    loss = FocalLoss(gamma=2.0, alpha=[0.6, 0.3, 0.1])
    print(f"  focal loss: {loss(out['logits'], torch.randint(0,3,(4,))).item():.4f}")
