"""Phase 5 tests for physics-constrained neural networks, masks, and fold training."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
import torch

from mfc.baselines import PhysicsOnlyMFCBaseline
from mfc.physics_model import (
    GrayBoxMFC,
    build_physics_model,
    circuit_power_from_ocv_and_log_r,
    compute_masked_physics_loss,
)
from mfc.train import (
    fit_single_physics_model,
    predict_physics_bundle,
    set_seed,
    train_ensemble_on_fold,
)


def _make_toy_physics_df(n_papers: int = 8) -> pd.DataFrame:
    """In-memory fixture dataframe for unit-testing physics models and masks."""
    rng = np.random.default_rng(7)
    rows = []
    for p_idx in range(n_papers):
        for r_idx in range(3):
            area_m2 = 0.002 + 0.001 * r_idx
            ocv = 0.60 + 0.04 * (p_idx % 3)
            r_area = 0.4 + 0.1 * r_idx
            has_ocv = p_idx % 2 == 0
            has_r = p_idx % 3 != 1
            p_w_m2 = (ocv**2) / (4.0 * r_area)
            p_mw_m2 = p_w_m2 * 1000.0 + float(rng.normal(0.0, 2.0))
            rows.append(
                {
                    "experiment_id": f"p{p_idx}_r{r_idx}",
                    "paper_id": f"paper_{p_idx}",
                    "verification_status": "approved",
                    "lab_group": f"lab_{p_idx // 2}",
                    "reactor_configuration": "single_chamber" if p_idx % 2 == 0 else "dual_chamber",
                    "substrate": "acetate" if p_idx % 2 == 0 else "glucose",
                    "anode_material": "carbon_brush",
                    "cathode_material": "pt_carbon_cloth",
                    "pmax_measurement_method": "polarization_curve",
                    "anode_area_m2": area_m2,
                    "cathode_area_m2": area_m2,
                    "reactor_volume_m3": 0.00025,
                    "temperature_c": 25.0 + 5.0 * (p_idx % 2),
                    "ph": 7.0,
                    "conductivity_ms_cm": 5.0,
                    "external_resistance_ohm": 1000.0,
                    "COD_mg_L": 1000.0,
                    "ocv_v": ocv if has_ocv else np.nan,
                    "R_area_ohm_m2": r_area if has_r else np.nan,
                    "log_R_area_ohm_m2": float(np.log(r_area)) if has_r else np.nan,
                    "log10_Pmax_mW_m2_anode": float(np.log10(max(p_mw_m2, 1.0))),
                }
            )
    return pd.DataFrame(rows)


def test_circuit_layer_exact_value() -> None:
    """OCV = 0.6 V and R_area = 1.0 ohm*m2 gives exactly 0.09 W/m2 (90 mW/m2)."""
    ocv = torch.tensor([0.6], dtype=torch.float32)
    log_r = torch.tensor([0.0], dtype=torch.float32)  # ln(1.0) = 0
    p_w_m2, log10_p_mw_m2 = circuit_power_from_ocv_and_log_r(ocv, log_r)
    assert float(p_w_m2.item()) == pytest.approx(0.09, rel=1e-6)
    assert float(log10_p_mw_m2.item()) == pytest.approx(math.log10(90.0), rel=1e-6)

    # GrayBoxMFC forward output obeys circuit equation when residual is disabled
    model = GrayBoxMFC(d_in=4, hidden_dim=16, use_residual=False)
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(5, 4))
    p_recomp = torch.square(out["ocv_v"]) / (4.0 * torch.exp(out["log_r_area"]))
    assert torch.allclose(out["p_phys_w_m2"], p_recomp, atol=1e-6)
    assert torch.allclose(
        out["log10_pmax_mw_m2"], torch.log10(p_recomp * 1000.0), atol=1e-5
    )


def test_masked_rows_contribute_strictly_zero_to_constraint_loss() -> None:
    """Changing unreported OCV or log_R targets under False mask yields identical loss & grads."""
    set_seed(0)
    x = torch.randn(4, 6)
    target_p = torch.tensor([2.5, 2.7, 2.3, 2.9])
    ocv_mask = torch.tensor([True, False, True, False], dtype=torch.bool)
    r_mask = torch.tensor([False, True, False, True], dtype=torch.bool)

    ocv_a = torch.tensor([0.7, 0.0, 0.65, 0.0])
    ocv_b = torch.tensor([0.7, 999.0, 0.65, -500.0])
    r_a = torch.tensor([0.0, -0.5, 0.0, -1.0])
    r_b = torch.tensor([-999.0, -0.5, 1234.0, -1.0])

    m_a = build_physics_model("gray_box", d_in=6, hidden_dim=16, dropout=0.0)
    m_b = build_physics_model("gray_box", d_in=6, hidden_dim=16, dropout=0.0)
    m_b.load_state_dict(m_a.state_dict())

    loss_a, _ = compute_masked_physics_loss(
        m_a(x), target_p, ocv_target=ocv_a, ocv_mask=ocv_mask, log_r_target=r_a, log_r_mask=r_mask
    )
    loss_b, _ = compute_masked_physics_loss(
        m_b(x), target_p, ocv_target=ocv_b, ocv_mask=ocv_mask, log_r_target=r_b, log_r_mask=r_mask
    )
    assert float(loss_a.item()) == pytest.approx(float(loss_b.item()), abs=1e-7)

    loss_a.backward()
    loss_b.backward()
    for p_a, p_b in zip(m_a.parameters(), m_b.parameters(), strict=True):
        assert p_a.grad is not None and p_b.grad is not None
        assert torch.allclose(p_a.grad, p_b.grad, atol=1e-7)


def test_determinism_variants_and_physics_only_baseline_on_toy_dataset() -> None:
    """Same seed produces identical predictions across variants and computes physics baseline."""
    df = _make_toy_physics_df(n_papers=8)
    train_df = df.iloc[:18].reset_index(drop=True)
    test_df = df.iloc[18:].reset_index(drop=True)

    b1 = fit_single_physics_model(
        train_df, test_df, variant="gray_box", seed=123, overrides={"max_epochs": 15}
    )
    b2 = fit_single_physics_model(
        train_df, test_df, variant="gray_box", seed=123, overrides={"max_epochs": 15}
    )
    p1 = predict_physics_bundle(b1, test_df)["log10_pmax_mw_m2"]
    p2 = predict_physics_bundle(b2, test_df)["log10_pmax_mw_m2"]
    assert np.allclose(p1, p2, atol=1e-6)

    for variant in ("plain_mlp", "soft_constraint", "gray_box_residual"):
        ens = train_ensemble_on_fold(
            train_df,
            test_df,
            variant=variant,
            base_seed=10,
            n_ensemble=2,
            tune_inner_cv=(variant == "gray_box_residual"),
        )
        assert ens["pred_mean"].shape == (len(test_df),)
        assert np.isfinite(ens["pred_mean"]).all()

    phys_base = PhysicsOnlyMFCBaseline().fit(train_df, train_df["log10_Pmax_mW_m2_anode"])
    phys_preds = phys_base.predict(test_df)
    assert np.isfinite(phys_preds).any()
