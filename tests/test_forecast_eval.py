"""Tes cepat (tanpa Prophet/DB). Jalankan: python -m pytest -q"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from forecast_eval import bias_pct, compare_models, smape, validate_demand, wape  # noqa: E402

CTX = {"m": 12, "window": 3, "ann_epochs": 300, "ann_seeds": 1}


def _seasonal(n=30, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    return np.maximum(0, 1000 + 5 * t + 250 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 40, n))


def test_metrics_are_zero_safe():
    assert wape([0, 100], [50, 100]) == pytest.approx(50.0)
    assert np.isnan(wape([0, 0], [1, 1]))
    assert np.isnan(smape([0, 0], [0, 0])) or smape([0, 0], [0, 0]) == 0
    assert bias_pct([100, 100], [110, 110]) == pytest.approx(10.0)


def test_validate_demand_rejects_bad_input():
    errs, _ = validate_demand([1, 2, np.nan, 4, 5, 6, 7, 8], 3)
    assert any("kosong" in e for e in errs)
    errs, _ = validate_demand([1, 2, -3, 4, 5, 6, 7, 8], 3)
    assert any("negatif" in e for e in errs)
    errs, _ = validate_demand([5] * 10, 3)
    assert any("konstan" in e for e in errs)
    errs, _ = validate_demand([1, 5, 3, 8, 2, 9, 4, 7], 6)  # window terlalu besar
    assert any("Window" in e for e in errs)
    errs, warns = validate_demand(list(_seasonal(24)), 3)
    assert errs == [] and warns == []


def test_compare_models_basic_contract():
    y = _seasonal(30)
    res = compare_models(y, ["ETS", "Theta", "TSB"], CTX, h_forecast=6, h_bt=3, max_origins=4)
    lb = res["leaderboard"]
    assert {"Naive", "Seasonal Naive"} <= set(lb["Model"])          # baseline selalu ada
    assert res["best_model"] in res["all_forecasts"]
    assert len(res["all_forecasts"][res["best_model"]]) == 6
    assert all((v >= 0).all() for v in res["all_forecasts"].values())  # demand tidak negatif
    assert lb["WAPE (%)"].notna().all()


def test_no_leakage_train_never_includes_test_window(monkeypatch):
    """Spy: saat backtest, model tidak boleh melihat data pada/ setelah titik yang diuji."""
    from forecast_models import MODEL_FUNCS

    seen = []

    def spy(train, h, ctx):
        seen.append(len(train))
        return np.repeat(float(np.mean(train)), h)

    monkeypatch.setitem(MODEL_FUNCS, "Spy", spy)
    y = _seasonal(30)
    h_bt, n_origins = 3, 4
    compare_models(y, ["Spy"], CTX, h_forecast=6, h_bt=h_bt, max_origins=n_origins)

    backtest_calls, final_call = seen[:-1], seen[-1]
    assert final_call == len(y)                                  # fit penuh memakai semua data
    assert max(backtest_calls) <= len(y) - h_bt                  # backtest tidak melihat jendela uji
    assert backtest_calls == sorted(backtest_calls) and len(backtest_calls) == n_origins


def test_intermittent_data_ranked_by_rmse():
    rng = np.random.default_rng(3)
    y = np.where(rng.random(30) < 0.35, rng.gamma(4, 100, 30), 0.0)
    res = compare_models(y, ["TSB", "Croston-SBA"], CTX, 3, h_bt=3, max_origins=4)
    assert res["rank_metric"] == "RMSE"
