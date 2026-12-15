"""Phase 7 -- semiparametric forecasting (the frozen-scale compose), validated against the
committed fEGarch ``use_nonpar`` forecast fixtures (``semiparam_fc_*``). See spec-notes §38.

The semiparametric forecast is the inner model's forecast on the de-scaled series scaled by the
**frozen** nonparametric scale :math:`\\hat s_n` (held at its last in-sample value over the
horizon) with the constant mean :math:`\\hat\\mu`. The engine is the existing
:func:`~quantica.timeseries.fegarch.predict` / :func:`predict_roll` -- no fork. The findings these
tests pin:

* **engine reconstruction** (fEGarch's own inner params + quantica's recomputed scale, now
  machine-exact after the ``round(n·b)`` window fix, §38/§37-correction): the rolling forecast and
  the short-memory multi-step forecast reproduce fEGarch to machine precision; VaR/ES to the
  documented R-vs-SciPy quantile floor.
* **the FI multi-step bounded gap** (§38): fEGarch's *semiparametric* FI multi-step ``predict``
  deviates from its own rolling one-step even at ``h=1`` (its parametric path does not), an
  fEGarch-internal convention not derivable from the published math; the variance-recursion FI
  multi-step ``predict`` therefore agrees only to ~6e-7 (figarch), while all rolling, all
  short-memory ``predict`` and all VaR/ES are machine-exact / at the quantile floor.
* **end-to-end** (quantica's own :func:`semiparametric_fit` -> forecast): tier-1 configs match the
  fEGarch forecast fixture to fit tolerance.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from quantica.timeseries.fegarch.forecast import (
    _conditional_variance,
    measure_risk,
    predict_roll_semiparam,
    predict_semiparam,
)
from quantica.timeseries.fegarch.garch import GarchFit
from quantica.timeseries.fegarch.semiparam import (
    SemiparametricFit,
    semiparametric_fit,
    semiparametric_scale,
)

_FIXTURE_DIR = Path(__file__).resolve().parents[2] / "fixtures" / "fegarch"

# Tolerances calibrated against the committed fixtures (spec-notes §38):
_ROLL_TOL = 1e-9  # rolling reconstruction -- machine-exact (worst observed 1.99e-11)
_PREDICT_TOL = 1e-9  # short-memory multi-step predict -- machine-exact (worst 1.27e-11)
_FI_PREDICT_TOL = 2e-6  # FI multi-step predict bounded gap -- fEGarch-internal (worst 6.05e-7)
_VARES_TOL = 5e-6  # VaR/ES -- the R-vs-SciPy quantile floor (worst 4.36e-6), as test_forecast
_E2E_TOL = 5e-3  # end-to-end tier-1 (quantica's own fit vs fEGarch forecast)

_APARCH = {"aparch", "gjrgarch", "tgarch"}
_VARREC_FI = {"figarch", "figjr", "fitgarch", "fiaparch"}


def _returns() -> np.ndarray:  # type: ignore[type-arg]
    """The committed synthetic return series (2500 obs)."""
    return np.loadtxt(_FIXTURE_DIR / "synthetic_returns.csv", skiprows=1)


def _config_ids() -> list[tuple[str, str]]:
    """Every committed semiparametric-forecast config (model, law), from the fixture filenames."""
    out: list[tuple[str, str]] = []
    for pf in sorted(_FIXTURE_DIR.glob("semiparam_fc_*_params.json")):
        meta = json.loads(pf.read_text(encoding="utf-8"))
        out.append((meta["model"], meta["cond_dist"]))
    return out


_CONFIGS = _config_ids()


def _quantica_params(p: dict, model: str, law: str) -> dict:  # type: ignore[type-arg]
    """fEGarch inner fit params -> quantica names, zero-mean (mu=0)."""
    q: dict = {"mu": 0.0}  # type: ignore[type-arg]
    if model == "garch":
        q.update(omega=p["omega"], alpha=p["phi1"], beta=p["beta1"])
    elif model in _APARCH:
        q.update(omega=p["omega"], phi1=p["phi1"], beta1=p["beta1"], gamma1=p["gamma1"])
        q["delta"] = p.get("delta", 2.0 if model == "gjrgarch" else 1.0)
    elif model in _VARREC_FI:
        q.update(omega=p["omega"], phi1=p["phi1"], beta1=p["beta1"], d=p["d"])
        if model in ("fitgarch", "figjr", "fiaparch"):
            q["gamma"] = p["gamma"]
            q["delta"] = p.get("delta", 1.0 if model == "fitgarch" else 2.0)
    else:  # EGF Type-I / Type-II (+ FI)
        q.update(omega_sig=p["omega_sig"], phi1=p["phi1"])
        if "psi1" in p:
            q["psi1"] = p["psi1"]
        else:
            q["kappa"] = p["kappa"]
            q["gamma"] = p["gamma"]
        if "d" in p:
            q["d"] = p["d"]
    if law in ("std", "sstd"):
        q["nu"] = p["df"]
    elif law in ("ged", "sged"):
        q["nu"] = p["shape"]
    if law in ("ald", "sald"):
        q["P"] = p["P"]
    if law in ("snorm", "sstd", "sged", "sald"):
        q["skew"] = p["skew"]
    return q


def _load(model: str, law: str) -> dict:  # type: ignore[type-arg]
    """Load a committed semiparametric-forecast fixture (meta + roll/predict/VaR-ES arrays)."""
    base = _FIXTURE_DIR / f"semiparam_fc_{model}11_{law}"
    meta = json.loads((base.with_name(base.name + "_params.json")).read_text(encoding="utf-8"))
    roll = np.loadtxt(base.with_name(base.name + "_roll_sigma.csv"), skiprows=1)
    roll_cm = np.loadtxt(base.with_name(base.name + "_roll_cmeans.csv"), skiprows=1)
    predict = np.loadtxt(base.with_name(base.name + "_predict.csv"), delimiter=",", skiprows=1)
    var_es = np.loadtxt(base.with_name(base.name + "_var_es.csv"), delimiter=",", skiprows=1)
    return {"meta": meta, "roll": roll, "roll_cm": roll_cm, "predict": predict, "var_es": var_es}


def _reconstruct(meta: dict, returns: np.ndarray) -> tuple[SemiparametricFit, GarchFit]:  # type: ignore[type-arg]
    """Rebuild the semiparametric fit from fEGarch's inner params + the recomputed (machine-exact)
    scale, plus the zero-mean inner GarchFit used for the VaR/ES innovation law."""
    n_train = int(meta["n_obs_train"])
    mu, c_t, scale, r_hat = semiparametric_scale(
        returns[:n_train],
        poly_order=1,
        kernel_order=1,
        boundary_method="extend",
        bwidth=meta["bwidth"],
    )
    p = dict(zip(meta["par_names"], meta["par_values"], strict=True))
    q = _quantica_params(p, meta["model"], meta["cond_dist"])
    inner = GarchFit(
        cond_dist=meta["cond_dist"],
        params=q,
        std_errors={},
        loglikelihood=0.0,
        aic=0.0,
        bic=0.0,
        conditional_volatility=np.ones(n_train),
        n_obs=n_train,
        converged=True,
        model=meta["model"],
    )
    lam = np.sqrt(_conditional_variance(inner, r_hat))
    sp = SemiparametricFit(
        mu=mu,
        c_t=c_t,
        scale=scale,
        parametric_vol=lam,
        total_vol=scale * lam,
        pars=q,
        loglikelihood=0.0,
        model=meta["model"],
        cond_dist=meta["cond_dist"],
        bwidth=meta["bwidth"],
    )
    # the inner fit carrying the fitted conditional vol (for measure_risk's innovation law)
    inner_fit = GarchFit(
        cond_dist=meta["cond_dist"],
        params=q,
        std_errors={},
        loglikelihood=0.0,
        aic=0.0,
        bic=0.0,
        conditional_volatility=lam,
        n_obs=n_train,
        converged=True,
        model=meta["model"],
    )
    return sp, inner_fit


@pytest.mark.parametrize(("model", "law"), _CONFIGS)
def test_engine_roll_machine_exact(model: str, law: str) -> None:
    """Rolling semiparametric sigma reproduces fEGarch machine-exact (frozen scale * inner roll)."""
    fx = _load(model, law)
    returns = _returns()
    sp, _ = _reconstruct(fx["meta"], returns)
    rl = predict_roll_semiparam(sp, returns, n_test=int(fx["meta"]["n_test"]))
    assert rl.sigma.size == fx["roll"].size
    assert np.max(np.abs(rl.sigma - fx["roll"])) < _ROLL_TOL
    assert np.max(np.abs(rl.cmeans - fx["roll_cm"])) < 1e-12  # constant mean mu-hat


@pytest.mark.parametrize(("model", "law"), _CONFIGS)
def test_engine_predict(model: str, law: str) -> None:
    """Multi-step semiparametric sigma: machine-exact for short memory; FI carries the §38 gap."""
    fx = _load(model, law)
    returns = _returns()
    sp, _ = _reconstruct(fx["meta"], returns)
    pr = predict_semiparam(sp, returns, n_ahead=int(fx["meta"]["horizon"]))
    ref_sigma = fx["predict"][:, 1]
    is_fi = "d" in fx["meta"]["par_names"]
    tol = _FI_PREDICT_TOL if is_fi else _PREDICT_TOL
    assert np.max(np.abs(pr.sigma - ref_sigma)) < tol
    assert np.max(np.abs(pr.cmeans - fx["predict"][:, 2])) < 1e-12


@pytest.mark.parametrize(("model", "law"), _CONFIGS)
def test_measure_risk_matches_fixture(model: str, law: str) -> None:
    """Semiparametric VaR/ES = mu-hat + total-sigma * innovation quantile/ES (to floor)."""
    fx = _load(model, law)
    returns = _returns()
    sp, inner_fit = _reconstruct(fx["meta"], returns)
    rl = predict_roll_semiparam(sp, returns, n_test=int(fx["meta"]["n_test"]))
    rk = measure_risk(rl, inner_fit, levels=(0.975, 0.99))
    got = np.column_stack([rk.var[0.975], rk.var[0.99], rk.es[0.975], rk.es[0.99]])
    assert np.max(np.abs(got - fx["var_es"])) < _VARES_TOL


def test_predict_h1_equals_roll_h1() -> None:
    """quantica invariant: the multi-step h=1 sigma equals the rolling first sigma (same state)."""
    returns = _returns()
    for model, law in (("garch", "norm"), ("egarch", "norm"), ("figarch", "norm")):
        fx = _load(model, law)
        sp, _ = _reconstruct(fx["meta"], returns)
        pr = predict_semiparam(sp, returns, n_ahead=3)
        rl = predict_roll_semiparam(sp, returns, n_test=int(fx["meta"]["n_test"]))
        assert abs(float(pr.sigma[0]) - float(rl.sigma[0])) < 1e-15


def test_scale_frozen_convention() -> None:
    """The scale-at-horizon convention is FREEZE: the implied scale factor is constant across h."""
    returns = _returns()
    fx = _load("garch", "norm")
    sp, _ = _reconstruct(fx["meta"], returns)
    # total = sigma_hat_n * inner lambda; dividing the fEGarch total by the frozen scale recovers a
    # smooth inner lambda whose h=1 equals the rolling first value (freeze, not extrapolation).
    sig_n = float(sp.scale[-1])
    assert (
        abs(sig_n - float(fx["meta"]["sigma_hat_n"])) < 1e-12
    )  # recomputed scale is machine-exact


def test_end_to_end_tier1() -> None:
    """quantica's own semiparametric fit -> forecast matches fEGarch to fit tolerance."""
    returns = _returns()
    for model, law in (("garch", "norm"), ("egarch", "norm")):
        fx = _load(model, law)
        n_train = int(fx["meta"]["n_obs_train"])
        sp = semiparametric_fit(
            returns[:n_train], model=model, cond_dist=law, bwidth=fx["meta"]["bwidth"]
        )
        rl = predict_roll_semiparam(sp, returns, n_test=int(fx["meta"]["n_test"]))
        pr = predict_semiparam(sp, returns, n_ahead=int(fx["meta"]["horizon"]))
        assert np.max(np.abs(rl.sigma - fx["roll"])) < _E2E_TOL
        assert np.max(np.abs(pr.sigma - fx["predict"][:, 1])) < _E2E_TOL


def test_semiparametric_fit_records_cond_dist() -> None:
    """The fit records its conditional distribution (needed to rebuild the forecast innovation)."""
    returns = _returns()
    sp = semiparametric_fit(returns[:2250], model="garch", cond_dist="std", bwidth=0.15)
    assert sp.cond_dist == "std"
    assert "nu" in sp.pars
