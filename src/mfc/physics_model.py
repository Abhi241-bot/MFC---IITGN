"""Physics-constrained tabular neural networks and masked loss functions (Phase 5)."""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

_LN10 = math.log(10.0)
_LOG10_250 = math.log10(250.0)


def circuit_power_from_ocv_and_log_r(
    ocv_v: torch.Tensor,
    log_r_area: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute P_area = OCV^2 / (4 * R_area) [W/m^2] and log10(P_mW_m2).

    Note: 1 W/m^2 = 1000 mW/m^2, so P_mW_m2 = 250 * OCV^2 / R_area.
    """
    r_area = torch.exp(log_r_area)
    p_w_m2 = torch.square(ocv_v) / (4.0 * r_area)
    log10_p_mw_m2 = _LOG10_250 + 2.0 * torch.log10(ocv_v) - (log_r_area / _LN10)
    return p_w_m2, log10_p_mw_m2


class PlainMLPMFC(nn.Module):
    """Unconstrained tabular MLP mapping design conditions -> log10(Pmax_mW_m2_anode)."""

    def __init__(self, d_in: int, hidden_dim: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Predict log10(Pmax_mW_m2_anode)."""
        log10_p = self.net(x).squeeze(-1)
        return {"log10_pmax_mw_m2": log10_p}


class SoftConstraintMLP(nn.Module):
    """Tabular MLP with auxiliary OCV and log_R_area heads + masked circuit consistency."""

    def __init__(
        self,
        d_in: int,
        hidden_dim: int = 64,
        dropout: float = 0.1,
        ocv_range: tuple[float, float] = (0.3, 1.2),
    ) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(d_in, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.pmax_head = nn.Linear(hidden_dim, 1)
        self.ocv_head = nn.Linear(hidden_dim, 1)
        self.log_r_head = nn.Linear(hidden_dim, 1)
        self.ocv_lo, self.ocv_hi = ocv_range

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Predict log10(Pmax_mW_m2) plus latent OCV and log(R_area) for soft consistency."""
        h = self.body(x)
        log10_p = self.pmax_head(h).squeeze(-1)
        ocv = self.ocv_lo + (self.ocv_hi - self.ocv_lo) * torch.sigmoid(
            self.ocv_head(h).squeeze(-1)
        )
        log_r = self.log_r_head(h).squeeze(-1)
        p_phys_w_m2, log10_p_phys = circuit_power_from_ocv_and_log_r(ocv, log_r)
        return {
            "log10_pmax_mw_m2": log10_p,
            "ocv_v": ocv,
            "log_r_area": log_r,
            "p_phys_w_m2": p_phys_w_m2,
            "log10_p_phys_mw_m2": log10_p_phys,
        }


class GrayBoxMFC(nn.Module):
    """Physics-constrained tabular network predicting OCV and log(R_area) into a circuit layer.

    When `use_residual=True`, adds a learned residual delta in log10 space to capture
    non-linear activation/concentration losses beyond the linear polarization circuit law.
    """

    def __init__(
        self,
        d_in: int,
        hidden_dim: int = 64,
        dropout: float = 0.1,
        ocv_range: tuple[float, float] = (0.3, 1.2),
        use_residual: bool = False,
    ) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(d_in, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.ocv_head = nn.Linear(hidden_dim, 1)
        self.log_r_head = nn.Linear(hidden_dim, 1)
        self.use_residual = use_residual
        self.residual_head = nn.Linear(hidden_dim, 1) if use_residual else None
        self.ocv_lo, self.ocv_hi = ocv_range

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Predict latent OCV and R_area, then evaluate the matched-load circuit layer."""
        h = self.body(x)
        ocv = self.ocv_lo + (self.ocv_hi - self.ocv_lo) * torch.sigmoid(
            self.ocv_head(h).squeeze(-1)
        )
        log_r = self.log_r_head(h).squeeze(-1)
        p_phys_w_m2, log10_p_phys = circuit_power_from_ocv_and_log_r(ocv, log_r)

        if self.use_residual and self.residual_head is not None:
            residual = self.residual_head(h).squeeze(-1)
            log10_p = log10_p_phys + residual
        else:
            residual = torch.zeros_like(log10_p_phys)
            log10_p = log10_p_phys

        return {
            "log10_pmax_mw_m2": log10_p,
            "ocv_v": ocv,
            "log_r_area": log_r,
            "p_phys_w_m2": p_phys_w_m2,
            "log10_p_phys_mw_m2": log10_p_phys,
            "residual": residual,
        }


def compute_masked_physics_loss(
    preds: dict[str, torch.Tensor],
    target_log10_p: torch.Tensor,
    *,
    ocv_target: torch.Tensor | None = None,
    ocv_mask: torch.Tensor | None = None,
    log_r_target: torch.Tensor | None = None,
    log_r_mask: torch.Tensor | None = None,
    w_ocv: float = 0.3,
    w_r: float = 0.3,
    w_consistency: float = 0.2,
    w_residual_l2: float = 0.01,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute primary MSE plus strictly masked physics losses (unreported terms -> 0)."""
    loss_p = F.mse_loss(preds["log10_pmax_mw_m2"], target_log10_p)
    total = loss_p

    loss_ocv_val = 0.0
    if "ocv_v" in preds and ocv_target is not None and ocv_mask is not None:
        if ocv_mask.dtype != torch.bool:
            raise TypeError("ocv_mask must be a boolean tensor.")
        if ocv_mask.any():
            loss_ocv = F.mse_loss(preds["ocv_v"][ocv_mask], ocv_target[ocv_mask])
            total = total + w_ocv * loss_ocv
            loss_ocv_val = float(loss_ocv.detach().item())

    loss_r_val = 0.0
    if "log_r_area" in preds and log_r_target is not None and log_r_mask is not None:
        if log_r_mask.dtype != torch.bool:
            raise TypeError("log_r_mask must be a boolean tensor.")
        if log_r_mask.any():
            loss_r = F.mse_loss(preds["log_r_area"][log_r_mask], log_r_target[log_r_mask])
            total = total + w_r * loss_r
            loss_r_val = float(loss_r.detach().item())

    loss_cons_val = 0.0
    if "log10_p_phys_mw_m2" in preds and w_consistency > 0.0:
        # For SoftConstraintMLP, enforce consistency between head and circuit relation
        if "residual" not in preds:
            loss_cons = F.mse_loss(preds["log10_pmax_mw_m2"], preds["log10_p_phys_mw_m2"])
            total = total + w_consistency * loss_cons
            loss_cons_val = float(loss_cons.detach().item())

    loss_res_val = 0.0
    if "residual" in preds and w_residual_l2 > 0.0:
        loss_res = torch.mean(torch.square(preds["residual"]))
        total = total + w_residual_l2 * loss_res
        loss_res_val = float(loss_res.detach().item())

    return total, {
        "loss_total": float(total.detach().item()),
        "loss_p": float(loss_p.detach().item()),
        "loss_ocv": loss_ocv_val,
        "loss_r": loss_r_val,
        "loss_consistency": loss_cons_val,
        "loss_residual_l2": loss_res_val,
    }


ModelVariant = Literal["plain_mlp", "soft_constraint", "gray_box", "gray_box_residual"]


def build_physics_model(
    variant: ModelVariant,
    d_in: int,
    *,
    hidden_dim: int = 64,
    dropout: float = 0.1,
    ocv_range: tuple[float, float] = (0.3, 1.2),
) -> nn.Module:
    """Instantiate one of the four tabular NN architectures for MFC prediction."""
    if variant == "plain_mlp":
        return PlainMLPMFC(d_in=d_in, hidden_dim=hidden_dim, dropout=dropout)
    if variant == "soft_constraint":
        return SoftConstraintMLP(
            d_in=d_in, hidden_dim=hidden_dim, dropout=dropout, ocv_range=ocv_range
        )
    if variant == "gray_box":
        return GrayBoxMFC(
            d_in=d_in,
            hidden_dim=hidden_dim,
            dropout=dropout,
            ocv_range=ocv_range,
            use_residual=False,
        )
    if variant == "gray_box_residual":
        return GrayBoxMFC(
            d_in=d_in,
            hidden_dim=hidden_dim,
            dropout=dropout,
            ocv_range=ocv_range,
            use_residual=True,
        )
    raise ValueError(f"Unsupported model variant: {variant!r}")
