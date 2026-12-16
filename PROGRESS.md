# PROGRESS

Running state file for `quantica`. Updated at the end of each working session
(see CLAUDE.md §"Session close-out"). Concise and factual.

**Current phase:** **All three pillars complete AND deployed — the originally-planned
scope of `quantica` is closed.** Derivatives-pricing track complete (Phase 1 core +
Phase 4 deepening). **Phase 3 (quant risk / model validation) complete** across five
families (market risk, derivatives P&L, FRTB PLA, credit/PD, ML under SR 11-7).
**Phase 2 (systematic portfolio management) complete** — construction + walk-forward
backtest + the backtest-validity layer (DSR / PBO / purged CV / MinTRL), built on the
factor track. The derivatives / risk / portfolio triad (CLAUDE.md §9) is closed, and the
deferred **thin Streamlit apps (step 8) are merged to `main` (PR #1) and LIVE** on
Streamlit Community Cloud at **https://quantica.streamlit.app/** (linked from the README
top matter). Everything the CLAUDE.md brief set out to build now exists, is validated,
and is demonstrable in one click. Beyond that scope, a **statistical-arbitrage track** is now
**complete end-to-end** (steps 14–16: cointegration → Kalman dynamic hedge ratio → pairs
strategy with an overfitting-aware backtest) — the signal→construction→validated-backtest arc
the portfolio pillar was missing. A **fourth pillar — rates / fixed income** is now
**complete end-to-end** (steps 17–19: yield-curve construction → short-rate models →
interest-rate products), the first non-equity asset class in the repo — curve → short-rate
models → swaps/caps/swaptions, with Hull–White vol calibration finally identifying the σ the
curve could not. A **fifth pillar — time series / econometrics** is now **complete end-to-end** (step 20:
GARCH-family volatility modelling + the forecast-evaluation layer, forecast-evaluation-first around
the Diebold–Mariano/HAC test; step 21: Markov regime-switching — hand-written Hamilton filter / Kim
smoother / EM, recovering planted regimes and detecting the 2008 crisis; step 22: multivariate —
VECM generalising pairwise cointegration and DCC-GARCH producing a time-varying covariance that
feeds the portfolio/risk pillars, the cross-pillar coherence payoff). Next: optional depth only —
see "Next".

Capital-markets roadmap: **multi-factor risk model — stage 1 ✓** (exposures +
decomposition + Σ = BFBᵀ + D) → **stage 2 ✓** (OOS estimator comparison: sample vs
Ledoit–Wolf vs factor; ill-conditioning demo; bias stats) → **portfolio construction +
backtest + validity layer ✓** → **statistical (PCA/RMT) factor model ✓** (completes the
observable-vs-statistical pair). **Capital-markets / portfolio track complete.**

Statistical-arbitrage roadmap (new track — the signal-research stage the portfolio pillar
was missing): **cointegration + spread ✓** (Engle–Granger + Johansen tests, OU half-life) →
**Kalman dynamic hedge ratio ✓** (time-varying β via a state-space filter) →
**mean-reversion strategy + DSR/PBO backtest ✓** (z-score pairs strategy, overfitting-aware
backtest reusing the portfolio validity layer). **Statistical-arbitrage arc complete** —
signal → construction → validated backtest.

Fixed-income / rates roadmap (**Pillar IV — the first non-equity asset class, COMPLETE**):
**yield-curve construction ✓** (discount curve + interpolation schemes + bootstrap from
deposits/par swaps — PR #9 merged `d8b5564`) → **short-rate models ✓** (Vasicek / CIR /
Hull–White: analytic bonds, exact-transition MC, curve calibration — PR #10 merged `b99b4d6`) →
**rates products ✓** (swaps, caps/floors, swaptions — Black-76 + Hull–White via bond-option /
Jamshidian, HW vol calibration — PR #11 merged `f430ac4`), where the volatility `σ` — only weakly
identified from the curve (convexity-only) — is finally pinned down from the vol surface.
**Pillar IV closes the curve → short-rate models → products arc.**

Time-series / econometrics roadmap (**Pillar V — forecast-evaluation-first, COMPLETE**): **GARCH
volatility + forecast evaluation ✓** (GARCH / GJR / EGARCH via `arch`, rolling OOS forecasts, and
the deliverable evaluation layer — Diebold–Mariano with HAC/Newey–West, QLIKE/MSE, Mincer–Zarnowitz
— PR #12 merged `7ce1dee`) → **regime-switching ✓** (Gaussian Markov-switching — hand-written
Hamilton filter / Kim smoother / EM, known-truth state recovery + real 2008-crisis detection —
PR #13 merged `b1d2348`) → **multivariate ✓** (VECM via Johansen reduced-rank generalising pairwise
cointegration; DCC-GARCH time-varying covariance feeding the portfolio/risk pillars — PR open). The
GARCH-step headline is *validate-the-validator* (the DM test is correctly sized only with HAC); the
regime-switching headline is *known-truth state recovery* (filter+EM recover planted regimes,
anchored to statsmodels' `MarkovRegression` at ~1e-15); the multivariate headline is the
**cross-pillar tie-back** (DCC's conditional covariance is exactly what the portfolio/risk pillars
consume — one pillar's output is another's validated input). **Pillar V closes the econometrics arc.**

Phase-4 roadmap: **American ✓** → **LSM ✓** → **exotics ✓** → **Heston pricer ✓**
→ **Heston calibration ✓** → **Merton jump-diffusion ✓** → **autocallable note ✓**.
**Derivatives-pricing deepening track complete.**

Phase-3 roadmap: **market-risk VaR/ES + backtesting ✓** → **derivatives-P&L
integration ✓** (option book revalued through the pricers as the risk P&L source)
→ **credit-risk / PD validation ✓** → **ML-model validation (SR 11-7) ✓** →
**FRTB P&L attribution ✓** (IMA-eligibility test reusing the derivatives-risk P&L).
**The risk pillar's planned model families are complete.**

**`fEGarch` clean-room port (sub-project within Pillar V — Phase 0 COMPLETE ✓, PR #15 merged
`89ff4e2`).** A Python reimplementation of the `fEGarch` R package's model family (Schulz, Feng et
al., Paderborn — v1.0.6, GPL-3): a broad EGARCH-type family with **long-memory /
fractionally-integrated** members (FIEGARCH / FILog-GARCH / FIMLog-GARCH) that no mainstream Python
library offers. **Phase 0 done + merged: `quantica/timeseries/fegarch/` — the conditional-distribution
layer + the QMLE engine, both validated against committed `fEGarch` fixtures** (see step below).
Full roadmap in [`docs/fegarch-port-roadmap.md`](docs/fegarch-port-roadmap.md); standing rules
in CLAUDE.md §12. **Decided (not open):** implement **clean-room from the mathematical
specifications** (reference manual + cited papers), **never** from `fEGarch`'s GPL-3 source
(`quantica` is MIT — a clean-room port keeps the license clean); validate each model against
**committed `fEGarch` output fixtures** generated once in R on seeded inputs (**no R in CI**), within
stated tolerances. **✅ Coauthor go-ahead OBTAINED (the prior blocking human gate is CLEARED).** The
port **proceeds solo — the coauthor (Dominik Schulz) is not contributing code.** The **four hard,
non-negotiable clean-room constraints in CLAUDE.md §12 are now the binding method** for every commit:
(1) permitted spec inputs are ONLY the `fEGarch` reference-manual equations + the cited papers — the
R/C++ **source is never read/opened/referenced/translated, not even to check a detail** (if not
derivable from published math, find the paper or leave it flagged; never consult the source);
(2) validation is against committed `fEGarch` **output** fixtures only (params / conditional-variance
series / forecasts), never by reading their code; (3) attribution is "independent clean-room
reimplementation of the models described in [refs], validated against the `fEGarch` package" — never
"a port of their code", never implying endorsement; (4) `quantica` stays **MIT** (original work from
specs → GPL-3 copyleft does not attach). **Phase 0 status — DONE:** (i) the R output-fixture pipeline
is stood up ✓ (`tests/fixtures/fegarch/`, fEGarch 1.0.6 / R 4.6.1, run from fEGarch's *public*
functions only, R never in CI) **and wired into the Python tests** ✓ — the layer now matches fEGarch;
(ii) **both `# RECONCILE` flags RESOLVED** ✓ against paper + fixture — the **ALD** is the **scaled
average-Laplace (Sargan)** density (App. C.1 Eqs. 31–33, 37; raw kurtosis `3 + 3/(P+1)`, `P` a fixed
integer construction param profiled over a grid, so `param_names = ()`), replacing the wrong
standardized-Laplace placeholder; the **Fernández–Steel** normalization is standardized per App. C.1
Eqs. 38–41 (equal to the Lambert–Laurent form) with `skew = ξ` **directly** (`skew<1` left-skew,
`>1` right-skew), confirmed against the fixtures; derivations recorded in
[`docs/fegarch-spec-notes.md`](docs/fegarch-spec-notes.md). **Known validation margin (recorded):**
the distribution fixtures are **1e6-draw Monte-Carlo estimates** from fEGarch's public *samplers*
(fEGarch exposes no public density/CDF/quantile functions under the clean-room rule), so the
density/quantile match is within **MC tolerance ~0.02** (worst realized deviation 0.0153, ≈1.3×
headroom; every asserted deviation is ≤2.8 sampling-SE — genuine noise, not a masked disagreement).
The lever, if the margin ever tightens, is **higher-N regeneration** (1e8 draws → noise ~1.5e-3,
atol ~3e-3). **Three load-bearing foundations everything reuses:** the conditional-distribution
layer ✓ (Phase 0), the QMLE engine ✓ (Phase 0), and the fractional-differencing `(1−L)^d` operator
(Phase 3). **Phase sequence:** **Phase 0 — foundations (conditional distributions + QMLE engine) ✓
COMPLETE (merged, fixture-validated)** → **Phase 1 short-memory foundation (GARCH / GJR / TGARCH /
APARCH through the unified QMLE interface, validated against fEGarch fits) ✓ COMPLETE + MERGED
(PR #16 → `main` `6710a5e`; all four fixture-validated at σ-rel ~1e-4–1e-5)** →
**Phase 2 EGARCH family (EGARCH / Log-GARCH / MEGARCH / MLog-GARCH — the Type-I/Type-II EGF split)
✓ COMPLETE + MERGED for (1,1)/norm (PR #17 → `main` `2178ecb`): all four EGF models fixture-validated
at σ-rel ~1e-5 — EGARCH/MEGARCH/MLog-GARCH as one generalized Type-I recursion, Log-GARCH Type-II** →
**Phase 3 fractional-differencing engine `(1−L)^d` ✓ COMPLETE + MERGED (PR #18 → `main` `24cde7a`):
validated analytically/cross-method (no fixture — internal filter)** →
**Phase 4 long-memory models ← COMPLETE + MERGED (PR #19 → `main` `5b5198b`, 14 commits): all eight
fractionally-integrated models — the Type-I FI family FIEGARCH / FIMEGARCH / FIMLog-GARCH(1,d,1)
(Steps 33-34) + the variance-recursion FI family FIGARCH / FIAPARCH / FITGARCH / FIGJR(1,d,1)
(Steps 35-37) + the Type-II FILog-GARCH(1,d,1) (Step 38), each fixture-validated (σ-series
machine-to-1e-5 tier), composing the Phase-3 `(1−L)^d` operator into the Phase-1/Phase-2 recursions.**
**Three effective-challenge findings (settled):** (1) fEGarch's **FIGJR uses the `(|ε|−γε)²` kernel**,
NOT the Glosten indicator (both Glosten forms miss at ~1.4e-3), carrying the Phase-1 GJR finding into
the FI form; (2) the **FIAPARCH presample seed is irreducible-from-output** — two fixtures at d≈0/d≈1
disconfirmed every closed form; built with `mean(news)` as a documented bounded limit (the 2nd such
after the APARCH σ₀ fork), the seam machine-exact and only the seed carrying a d-dependent σ-residual
(~1e-6 interior → ~1e-3 boundary); (3) fEGarch's **FILog-GARCH fixture is a strictly-dominated local
optimum** — the seam is machine-exact at its params (~1e-15), but every data-driven optimizer start
(data mean, randoms, even a start from fEGarch's own params) reaches a basin ~+120 log-likelihood
higher, so it is fEGarch's optimizer landing poorly, not the model; validated by strict domination,
not a param-match to the suboptimal fixture. **The port's core model machinery is now complete** — all
eight EGF/Type-I/Type-II + variance-recursion recursions and the fracdiff engine. What remains is
**breadth, not new recursions**: the other 7 conditional distributions on the FS-skew wrapper (the
deferred `abs_moment` / `mean_log_sq` / `mean_log_modulus` under skew + per-iteration moments for
jointly-estimated shape parameters), and the mean / dual-mean models. Next: Phase 5 dual mean (ARMA /
FARIMA mean +
GARCH-in-mean) → Phase 6 forecasting / risk / diagnostics (tie-back into the existing risk pillar's
VaR-ES + backtests) → *Phase 7 (optional)* semiparametric local-polynomial scale. Realistic size:
~7–12 PRs across many sessions; Phases 0 and 3 are the hard, load-bearing ones. Clean-room-from-specs
and fixture-based validation are **settled** and not for relitigation. **Phase-1 status: COMPLETE +
MERGED** (PR #16 → `main` `6710a5e`). All four short-memory models are wired live against committed
fixtures. **Key findings (settled):** (1) fEGarch's GJR uses the `(|ε|−γ₁ε)²` kernel, **not** the
Glosten indicator (which misses the fixture by ~1e-2); (2) the three asymmetric models are a **single
APARCH-power recursion** `σ^δ = ω + φ₁(|ε|−γ₁ε)^δ + β₁σ^δ` at `δ = 2` (GJR), `δ = 1` (TGARCH,
a σ-recursion — its `ω~2.3e-4` vs GJR's `~3e-6` is the σ-vs-σ² unit fingerprint) and free `δ≈2.41`
(APARCH); (3) the pre-sample news-impact seed is **reconciled-per-power** — variance-power
`Var(r)^{δ/2}` for the σ²/σ^δ recursions, first-absolute-moment `mean|ε|` for the TGARCH σ-recursion,
coinciding at `δ=2` and forking otherwise (TGARCH vs APARCH give opposite verdicts; documented in
`docs/fegarch-spec-notes.md` §4). **Phase-2 status:** EGARCH(1,1) is built and wired live
(`test_egarch11_norm_matches_fegarch_fixture` in `tests/timeseries/fegarch/test_egarch.py`,
reproducing `fit_egarch11_norm_*`); the egarch skip in `test_garch.py` is retired. **Key EGARCH
findings (settled):** it is the **Type-I** EGF log-variance model `ln σ²_t = ω + g(η_{t-1}) +
ϕ₁ ln σ²_{t-1}` with `g(η) = κη + γ(|η|−E|η|)` — **κ on the asymmetry term, γ on magnitude**
(WP171/WP173 orientation, confirmed by the fixture's κ=−0.0235 / γ=+0.1573 signs; **not** the WP175
letter-swap); fEGarch reports `omega_sig = ωσ = E[ln σ²]` (the recursion intercept is
`ω = ωσ(1−ϕ₁)`); presample `ln σ²[0] = ω + ϕ₁·ln(Var(r,ddof=1))` with zero news-impact history,
matching the whole σ-series to ~4e-17. **Log-GARCH(1,1) (Type-II)** is also built and wired live
(`test_loggarch11_norm_matches_fegarch_fixture`): an ARMA on `ln σ²` in the log-square innovation
`ξ = ln η² − E[ln η²]`, `ln σ²_t = ω + ϕ₁ ln σ²_{t-1} + (ψ₁+ϕ₁)ξ_{t-1}` — **no asymmetry** (Type-II);
the news-impact loading is the **combined `(ψ₁+ϕ₁)`**, and `ψ` runs to lag `q` (not `q−1`) so (1,1)
has a free `ψ₁` where EGARCH had none. New `mean_log_sq` distribution moment (norm = `−γ_E−ln2`).
Near-common-root ridge (`ϕ₁≈−ψ₁`) makes L-BFGS-B stall → engine gained a minimal `method`/`options`
arg (default unchanged), Log-GARCH uses Nelder-Mead; fEGarch's fixture is a *local* (not global)
optimum, so individual `ϕ₁`/`ψ₁` are weakly identified while σ/loglik/`(ψ₁+ϕ₁)` are pinned.
**MEGARCH(1,1) + MLog-GARCH(1,1) (Type-I)** complete the family via a **generalized Type-I refactor**:
EGARCH's `g` is now the `(M_asy,p_asy,M_mag,p_mag)` constant-set form (WP171 Eqs. 7–9), instances
EGARCH `(0,1,0,1)` / MEGARCH `(1,0,0,1)` / MLog-GARCH `(1,0,1,0)`; the modulus-log `ζ(η)=sgn(η)ln(|η|+1)`
(John–Draper 1980); new `mean_log_modulus` moment (E[ln(|η|+1)], norm≈0.5348223, numerical);
asymmetry centering 0 for symmetric. **EGARCH regression guard bit-for-bit** (the `(0,1,0,1)` instance
`np.array_equal`s the old recursion; EGARCH fixture test unchanged). Both well-identified (EGARCH-tier
tight); the **γ tell** confirms wiring: MEGARCH γ≈0.158 (`|η|` magnitude), MLog-GARCH γ≈0.284
(log-modulus). **Phase 2 status: COMPLETE + MERGED** (PR #17 → `main` `2178ecb`) — all four EGF
models for (1,1)/norm, fixture-validated at σ-rel ~1e-5. **New distribution moments** `mean_log_sq`
(E[ln η²]) and `mean_log_modulus` (E[ln(|η|+1)]) were added via the same closure seam as `abs_moment`;
Log-GARCH's near-common-root ridge is handled by matching fEGarch's *local-optimum* basin with
Nelder-Mead (a minimal `method`/`options` engine arg, default unchanged). **Deferred scope (settled,
documented):** only `norm` is validated — the other 7 conditional distributions need the new moments
(`abs_moment`/`mean_log_sq`/`mean_log_modulus`) added to the FS-skew wrapper, plus per-iteration
recomputation of the centering moments for jointly-estimated shape (`std`/`ged`), since the closure
currently captures them once at the start values. **Phase 3 (fractional differencing `(1−L)^d`) is
the next build step** — the load-bearing operator tested in isolation. **Phase 4 (long-memory models)
then follows:** FIEGARCH / FIMEGARCH / FIMLog-GARCH extend the **generalized Type-I seam** (the same
`g_asy`/`g_mag` transformation composed with `(1−L)^d`); FIGARCH / FIAPARCH / FITGARCH / FIGJR extend
the short-memory recursions; FILog-GARCH inherits Log-GARCH's near-common-root ridge.

**Phase 5 (dual mean) COMPLETE + MERGED** (ARMA-in-mean PR #21, FARIMA-in-mean; scope finding: fEGarch
has **no** GARCH-in-mean, so the dual mean is ARMA + FARIMA only — `docs/fegarch-spec-notes.md`
§23–§25). **Phase 6 (forecasting + VaR/ES + risk-pillar tie-back) — CORE COMPLETE + MERGED**
(PR #23 → `main` `a4c5629`, CI green on py3.11/3.12). The forecast→VaR/ES→backtest arc, validated
against the `forecast_garch11_norm_*` fixture: `predict_roll` (no-refit rolling one-step forecast) is
the existing `garch_recursion` continued past the training window — **σ̂ reconstruction machine-exact
6.939e-18, no bounded limit** (the long training window decays the pre-sample transient before the
test region; the seed is irrelevant); the new `ConditionalDistribution.expected_shortfall` (ES_η =
integral of the existing `ppf`, closed-form normal `−φ(Φ⁻¹(1−α))/(1−α)`, quadrature for the other 7 —
norm ES 0.975=−2.337803 / 0.99=−2.665214); `measure_risk` assembles VaR/ES (WP171 Eqs. 61–62,
`μ̂+σ̂·q_η` / `μ̂+σ̂·ES_η`) matching the fixture to **~1e-6** (NOT machine-exact — the residual is
`σ̂·(q_scipy−q_R)`, the R↔SciPy quantile-implementation difference, tol 3e-6, documented); and
`quantica/risk/backtest.py` gained `backtest_return_forecasts` — a **sign-map adapter** (losses=−r,
var=−VaR, es=−ES) feeding the *existing* Kupiec/Christoffersen/Basel/Acerbi-Székely (no new backtest
math; the exception count is asserted vs a hand computation to catch a sign flip). **Coherence
demonstration** (fEGarch forecasts through the risk pillar, 250 days): 0.99 → 1 exc, Kupiec p=0.278,
green Basel, AS Z2=−0.65; 0.975 → 3 exc, green. Spec: `docs/fegarch-spec-notes.md` §27.

**Phase 6 diagnostics — COMPLETE + MERGED** (PR #24 → `main` `d30c975`, CI green on py3.11/3.12). The
post-estimation residual fit-tests (`quantica/timeseries/fegarch/diagnostics.py`), validated against
the `diag_garch11_norm_*` fixtures, all on the standardized residuals `ẑ = (r−μ̂)/σ̂` and reproducing
fEGarch's p-values to **~1e-14** (machine-exact residuals → the match tests the null-distribution CDF,
which scipy computes identically to R — the anticipated R↔scipy tolerance never bit): (1)
`weighted_ljung_box` — the **weighted** portmanteau (Fisher-Gallagher 2012, linearly-decreasing
weights, **Gamma-approx null**, NOT classic χ²), on simple (level) + squared (volatility) residuals,
adj_df 0; (2) `sign_bias_test` — Engle-Ng (1993), regress `ẑ²` on `{1, S⁻, S⁻·ε̂, S⁺·ε̂}` where the
**size terms use the RAW residual ε̂** (not `ẑ`) and the **joint is the LM `m·R²`~χ²₃** (NOT the F-test
— the fixture distinguishes: LM 0.6232 vs F 0.6236); (3) `goodness_of_fit_test` — PIT Pearson χ² on
`u=F_η(ẑ)`, equal-prob bins, **df=n_bins−1** (params not subtracted); bundled by `fit_test_suite`.
Spec: `docs/fegarch-spec-notes.md` §28. **Clean-room note (the payoff):** fEGarch exposes only
p-values (+ lag / n_bins / df), never the raw statistics — so validation reproduces the p-values, and
because the residuals are machine-exact, doing so **pinned two conventions the raw statistics would
have hidden**, each locked by a discriminating test: the sign-bias size regressors use the RAW residual
ε̂ (not standardized `ẑ`), and the joint is an LM test (not F — 0.6232 vs 0.6236 discriminated it); the
weighted-LB fixture likewise rejected the classic χ² Ljung-Box form.

**Phase 6 multi-step `predict` — COMPLETE + MERGED** (PR #25 → `main` `5b3bf50`, CI green on
py3.11/3.12), **completing roadmap Phase 6**. `predict(fit, returns, n_ahead)` (`quantica/…/forecast.py`)
is the multi-step point forecast, distinct from `predict_roll` (one-step rolling): the **naive
iterated forecast** — iterate the fitted recursion forward with each future news term replaced by its
expectation. Validated against `predict_{garch,egarch}11_norm_h{10,50}`: **GARCH is unbiased** —
`σ̂²_{n+h}=ω+(α+β)σ̂²_{n+h-1}` (h≥2; h=1 uses realized ε_n), machine-exact **1.7e-18 (h10) / 6.9e-18
(h50)**, converging to `ω/(1−α−β)=1.531e-4` (σ_∞=0.012373, confirmed at h=2000); **EGARCH is
biased-by-construction** — iterate `ln σ²` with future `g(η)=0`, report `exp(ln σ̂²/2)`, machine-exact
**1.7e-17 / 1.9e-17**, converging to `exp(ω_σ/2)=0.011349 = exp(E[ln σ²]/2) ≠ E[σ]` (the Jensen gap).
**Clean-room choice:** we reproduce fEGarch's biased iterate and do NOT bias-correct (a correction
would be original work, not a port). Seam asserted: `predict` h=1 σ̂ == `predict_roll` first σ̂
bit-for-bit; a test locks the EGARCH biased limit. μ̂ constant (dual-mean multi-step mean deferred);
unsupported families raise `NotImplementedError`. Spec: `docs/fegarch-spec-notes.md` §29.

**ROADMAP PHASE 6 IS COMPLETE — and the fEGarch clean-room port is complete through the entire required
roadmap.** All fixture-validated: modelling (short-memory, EGF, fractional/long-memory), the full
eight-distribution breadth, the dual mean (ARMA/FARIMA), forecasting (`predict` + `predict_roll`),
VaR/ES + the risk-pillar backtest tie-back (Kupiec/Christoffersen/Basel/Acerbi-Székely), and the
residual diagnostics (weighted Ljung-Box / sign-bias / GoF). **What remains is explicitly OPTIONAL:**
(1) **Phase 7 — semiparametric local-polynomial scale** (an add-on, not required); (2) **deferred
forecasting breadth** — multi-step `predict` for the other distributions / the dual-mean (non-constant
μ̂) / the asymmetric-FI families: the pattern is proven and these are pure inheritance (reuse the same
iterate-forward-with-expected-news core), pending only their OUTPUT fixtures. Nothing required is open.

**Phase 7 (optional semiparametric scale) sub-build 1 — local-polynomial regression — BUILT on
`feat/fegarch-semiparam`** (pushed for CI; NOT merged). Recon confirmed feasibility: the papers
(Feng-Gries-Fritz 2020, Beran-Feng 2002 SEMIFAR, Letmathe-Beran-Feng esemifar + manual) are in
`literature/`, and smoots 1.1.4 / esemifar 2.0.1 / fEGarch's `locpol_spec`+`use_nonpar` path are all
installed. `quantica/timeseries/fegarch/semiparam.py::local_poly(y, p, mu, bandwidth, boundary)` — the
deterministic WLS local-polynomial trend estimator at a GIVEN bandwidth (the scale-estimation core;
fEGarch smooths `w̃_t = ln[(y−ȳ)²]` with it). Reproduces `smoots::gsmooth` **machine-exactly** across
all 16 (p∈{1,3} × mu∈{0,1,2,3} × bb∈{0,1}) fixtures — worst **2.0e-12** (p=3 boundary FP-summation
order; p=1 worst 1.6e-13; interior ~1e-14). Conventions pinned from the OUTPUT (incl. the returned
`ws` weight matrix, not source): kernels `(1−u²)^mu`, scale `s = max|offset|+1` (=m+1 interior),
boundary `fixed` (bb=0, truncate) vs `knn` (bb=1, keep 2m+1) — the `locpol_spec` extend/shorten ↔
fixed/knn mapping is deferred to sub-build 3. Spec: `docs/fegarch-spec-notes.md` §30.

**Phase 7 sub-build 2 (IPI bandwidth) — the machine-exact COMPONENTS are built; the auto-iterator is
BLOCKED** (on `feat/fegarch-semiparam`, pushed for CI; NOT merged). Built + tested machine-exact:
`local_poly(v=k)` (the AMISE integrand `m^(k)` = coeff·k!·**nᵏ**; reproduces `smoots::gsmooth(v=k)` to
~1.5e-9 (v2) / ~3.5e-3 (v4), rel ~1e-9, nᵏ FP-amplification documented) + `integrated_squared_derivative`
(trapezoidal over [0.05,0.95]); and `bartlett_variance_factor(res, window=M)` — the SM `c_f` Bartlett
lag-window `γ₀+2Σ(1−l/(M+1))γ_l`, which via GENUINE clean-room recon (our own trend→residuals→sum)
reproduces smoots' `cf0` **exactly (0.0)** given `M`. **BLOCKED (two refs absent from `literature/`):**
(1) the SM window `M` (`L0.opt`) is the nested **Bühlmann (1996)** spectral IPI (Eq.5 cited-not-reproduced)
— so `M` is a user-supplied param, auto-selection not implemented; (2) the AMISE kernel constants
(β,R(K),K(0),C_F) are tabulated in **Feng-Heiler (2009)** (cited-not-reproduced) — so the `b_opt`
iterator is not built. **Reclassified (correcting an earlier overclaim):** the LM `c_f` (FARIMA
fracdiff-MLE) is FIT-tolerance (~1e-6, the recon's "1e-16" was R-to-R; quantica's binomial `(1−B)^d`
filter reproduces `cf0` to only 4.1e-7 even given d), the port's established fit class, not machine-exact.
Paper-vs-impl Bartlett weight `(M+0.5)` vs `(M+1)` documented. Spec: `docs/fegarch-spec-notes.md` §31.
**Next:** sub-build 3's FIXTURE step (`fEGarch(use_nonpar=TRUE)`) resolves whether the end-to-end
semiparametric fit needs the blocked auto-selector at all (esemifar-LM default? `locpol_spec(bwidth=)`
fixed-bandwidth path? validate vs fEGarch's `Ω̂=ŝ·σ̃` output?). Clean-room (§12): from the papers,
validated against smoots/esemifar OUTPUT, never their source.

**Phase 7 sub-build 3 — the fixed-bandwidth semiparametric EGF fit — COMPLETE + MERGED** (PR #26 →
`main` `88c9d6e`, CI green on py3.11/3.12), **completing Phase 7's reproducible scope.**
`semiparametric_fit` / `semiparametric_scale` (`quantica/…/semiparam.py`) wire the 6-step WP171 §2.2.1
procedure, validated against `semiparam_{egarch,fiegarch}11_norm_*`: ȳ→w̃=ln((y−ȳ)²)→m̂ local-poly at a
FIXED bwidth→**empirical `Ĉ_T=−ln[n⁻¹Σexp(w̃−m̂)]`** (=−1.37547; corrects the earlier theoretical-C_μ
note)→ŝ=exp((m̂−Ĉ_T)/2)→r̂=(y−ȳ)/ŝ→**zero-mean** EGF fit→Ω̂=ŝ·σ̃ (sigt). **Scale steps 1–5 machine-exact
(~6e-16) and route-independent** (at fixed bwidth both egarch and fiegarch use smoots, same Ĉ_T; the
SM/LM selector only governs auto-bandwidth, bypassed); **step 6 at fit-tolerance** (EGARCH pars ~1e-5,
Ω̂ ~1e-8; FIEGARCH reproduces the committed basin to ~1e-6 from a basin start — the Phase-4
multimodality means the default start may land at d≈0). Pinned the deferred boundary mapping:
`locpol_spec` **extend=knn, shorten=fixed**. μ̂=ȳ exactly. `semiparametric_fit(bwidth=None)` raises
`NotImplementedError` (automatic bandwidth needs Bühlmann 1996 + Feng-Heiler 2009, unavailable). Spec:
`docs/fegarch-spec-notes.md` §32.

**PHASE 7 COMPLETE + MERGED — reproducible scope** (PR #26 → `main` `88c9d6e`). On `main`:
**sub-build 1** — `local_poly` (machine-exact local-polynomial regression; 4 kernels × 2 poly orders ×
2 boundaries); **sub-build 2** — derivative `local_poly(v=k)` / `I[m^(k)]` / SM-Bartlett `c_f`
machine-exact, with the IPI auto-iterator + LM-`c_f` (fit-tolerance) + SM auto-lag documented-blocked;
**sub-build 3** — fixed-bandwidth semiparametric EGF fit (6-step WP171 §2.2.1 — empirical `Ĉ_T`,
machine-exact scale ~6e-16 route-independent, fit-tolerance parametric). **The single documented limit
is AUTOMATIC data-driven bandwidth selection**, blocked on **Bühlmann (1996)** (the SM `L0.opt` lag
IPI) + **Feng-Heiler (2009)** (the AMISE kernel constants), both unavailable in `literature/` —
*irreducible-from-available-literature*. The semiparametric fit is **fully reproducible at a
USER-SPECIFIED bandwidth**; `semiparametric_fit(bwidth=None)` raises `NotImplementedError` pointing to
the gap.

**This completes the fEGarch roadmap through Phase 7** — every phase done to the extent reproducible
from available literature (modelling: short-memory + EGF + fractional/long-memory; the full eight-
distribution breadth; dual mean; forecasting `predict` + `predict_roll`; VaR/ES + the risk-pillar
backtest tie-back; residual diagnostics; and the semiparametric scale at a user-supplied bandwidth) —
with exactly **two precisely-attributed missing-paper gaps, both inside the auto-bandwidth selector**
(Bühlmann 1996 + Feng-Heiler 2009), each of which closes in an afternoon with library access. The
fEGarch clean-room port is DONE.

**Forecasting-fixture BREADTH — on `feat/fegarch-forecast-breadth`** (additive; forecast engine
UNCHANGED). Extended the Phase-6 forecast fixtures along the distribution axis of the two models the
engine reproduces: **GARCH(1,1) × 7 non-norm laws** (rolling `predict_roll` sigma/cmeans + VaR/ES,
and multi-step `predict` h=1..10) and **EGARCH(1,1) × 5 non-norm laws** (multi-step `predict`
h=1..10) — **19 fixture-sets across 12 (model, dist) triples**, generated once in R (fEGarch 1.0.6)
via `generate_fixtures.R` (extended with two canonical loops + 19 manifest entries; `manifest.json`
hand-edited to match, preserving the tracked top-level nesting). `test_forecast.py` /
`test_predict.py` gained parametrized reproduction tests reusing the existing helpers (66 tests pass).
**Findings:** (a) no refit was needed — fixture params + the deterministic recursions reproduce every
fixture, so the sigma paths are **seam-exact** (GARCH symmetric ~1e-17, skew ~7e-14 from the sigma_n
reconstruction gap compounding over the iterate; EGARCH symmetric ~1e-15, **FS-skew ~8e-13 — the
skew-wrapper E|η| is a touch looser** than the symmetric closed forms) and VaR/ES matches to ≤2.66e-6
(the documented R↔SciPy quantile gap, same scale as the normal). (b) **EGARCH covers 5 non-norm, not
7, by principled inheritance:** fEGarch's optimizer errors on egarch×std/sstd (continuous-df Type-I
EGF, §20), so there is no reference output to reproduce — the gap is inherited from the fit layer, not
introduced here. (c) EGARCH rolling is not generated (the engine's `predict_roll` is GARCH-only). The
other ~14 model families + dual-mean remain out of scope (the unchanged engine raises
`NotImplementedError` for them). PR open, not merged. **MERGED** (PR #28 → `main` `29499a3`).

**Forecast family 1 — APARCH multi-step + rolling (APARCH/GJR/TGARCH) — on `feat/fegarch-forecast-aparch`**
(an **engine build**, not fixture breadth: new forecast-recursion math, derived clean-room and gated
before any engine code). The APARCH-power multi-step forecast (spec-notes **§33**): by iterated
expectations on `σ^δ`, `m_h = E_t[σ_{t+h}^δ]` obeys the linear recursion `m_h = ω + (φ₁κ + β₁)m_{h-1}`
(h≥2) with the **asymmetry-corrected news moment** `κ = E[(|η|−γ₁η)^δ]` and reduced persistence
`φ₁κ+β₁`; `σ̂ = (m_h)^{1/δ}` is the Jensen-biased plug-in (reproduced-not-corrected, as the EGARCH bias).
GJR (δ=2) / TGARCH (δ=1) are the fixed-power specializations of **one** path. Engine: `distributions.py`
gained `news_moment(δ,γ)` (κ by full quadrature over the validated density); `asymmetric.py` now records
`delta` in the family's fit params (self-describing, forecast-ready); `forecast.py` `predict`/`predict_roll`
extended to the family. **48 fixture-sets** (3 models × 8 laws × {predict_roll, predict}, 144 files) in R;
`test_forecast.py`/`test_predict.py` gained parametrized tests (163 forecast+predict tests pass).
**Findings:** (a) **reconstruction gate** — the **proper asymmetry-corrected κ reproduces fEGarch to
1.7e-17 (machine-exact)**; dropping the γ-asymmetry misses by 4.2e-05 (rejected). (b) **fEGarch integrates
the full `(|η|−γ₁η)^δ` kernel numerically even at δ=1,2** — the analytic closed forms (δ=1: E|η|; δ=2:
(1+γ²)−2γE[η|η|]) *diverge* ~1e-13 from its integral, so the faithful engine uses **full quadrature
uniformly** (the "obvious" closed-form impl would be ~1e-13 wrong — an effective-challenge result).
(c) **GJR/TGARCH inherited cleanly** as δ=2/δ=1 specializations (machine-exact). (d) **no finding-3 gaps**
— all 24 (model,law) fit+forecast (variance-recursion, no continuous-df EGF fragility). (e) 23/24
reproduce to ~1e-16; **tgarch×sged is the one R↔SciPy κ-quadrature-floor case at ~8.7e-12** (still
machine-precision-class). predict_roll seam-exact (the §4 pre-sample seed decays by the test window);
VaR/ES ≤2.83e-6. PR open, not merged. **MERGED** (PR #29 → `main` `68a476a`).

**Forecast family 2 — FI long-memory multi-step + rolling (FIGARCH/FIEGARCH/FIGJR/FITGARCH/FIAPARCH) —
on `feat/fegarch-forecast-fi`** (engine build; the fractional versions of the bases forecastable on
main). Spec-notes **§34**: by iterated expectations through the `(1−L)^d` weights (reusing the validated
`fracdiff`/`figarch_coefficients`/`theta_coefficients`), two structures — the variance-recursion family
(`m_h = ω + Σ_{i<h}θ_iκm_{h-i} + Σ_{i≥h}θ_i·news_{n+h-i}`, reusing the §33 `κ` for future news) and the
EGF-FI FIEGARCH (`ln σ²_{n+h} = ω_σ + Σ_k θ_{h-1+k}g(η_{n-k})`, future g=0, no recursion). `σ̂=(m_h)^{1/δ}`
[FIEGARCH `exp(lnσ²/2)`], Jensen-biased plug-in reproduced-not-corrected. Engine: `fiaparch.py` records
`delta` in the FI-power params (FITGARCH δ=1 / FIGJR δ=2 distinguishable); `forecast.py` `predict`/`predict_roll`
extended (dispatch on `d`; FIEGARCH vs variance-recursion). **76 fixture-sets** (38 model×law × {predict_roll,
predict}, 228 files) in R. 315 forecast+predict tests pass.
**Findings:** (a) **truncation convention (gate headline)** — the forecast **extends the fractional weight
window with the horizon** (`L=n+h−1`) and conditions on the observed sample with **pre-sample 0**: FIGARCH's
in-sample 50-term `Var` warm-up is NOT re-applied (pre-sample 0 reproduces to 8.7e-18; the 50-Var seed
misses at 2e-6), and capping the window at the fit length misses (FIEGARCH 2.8e-4, the `θ_k~k^{d-1}` tail
barely decays). (b) **asymmetric-FI κ reuse confirmed** — FIAPARCH reuses the §33 `κ` (asymmetry-dropped
control off by 1.9e-5); FIGJR (δ=2) / FITGARCH (δ=1) are its fixed-power specializations. (c) **FIAPARCH
finding-5 seed does NOT enter the forecast** (the variance-recursion forecast uses observed news + ω + θ,
no σ feedback) → seam-exact (`h=1` at 1.9e-17; the ~2.4e-12 growth is the κ-floor via the recursive term).
(d) **one optimizer-name gap**: fEGarch's FIGJR function is `figjrgarch` (not `figjr`) — a naming fix, not
a model gap. (e) **finding-3 inherited**: FIEGARCH drops std/sstd (6 laws; the 4 variance-recursion models
fit all 8 → 38 triples). FIGARCH/FIEGARCH reproduce ~1e-16; FI-power skew/free-δ predict at the κ-floor
(max 9.3e-12, fitgarch×sged); FIEGARCH-skew roll at the abs_moment floor (max 2.55e-12, fiegarch×sald);
VaR/ES ≤ a few e-6. PR open, not merged. **MERGED** (PR #30 → `main` `0ed7a7f`).

**Forecast family 3 — EGF log-family siblings (MEGARCH/MLog-GARCH/Log-GARCH short + FI; EGARCH rolling) —
on `feat/fegarch-forecast-egf-siblings`** (engine build). Spec-notes **§35**: all are the *same*
log-variance forecast as EGARCH (§29.2) / FIEGARCH (§34) — iterate `ln σ²` with the future news centered
to 0 (short AR(1), FI the §34 weight convolution); only the **news link `g` and centering moment** differ
per model: EGARCH/MEGARCH mag=`abs_moment`, MLog mag=`mean_log_modulus`, asy=`mean_signed_log_modulus`
(Type-I); Log-GARCH/FILog `ξ=ln η²−E[ln η²]` `mean_log_sq` (Type-II). `σ̂=exp(ln σ̂²/2)` Jensen plug-in,
reproduced-not-corrected. Engine: added `GarchFit.model` (the Type-I trio share param keys — §33
GJR-vs-TGARCH pattern on the EGF axis), set in the EGF fits; `forecast.py` grew a single EGF path
(`_egf_multistep`/`_egf_variance`) covering EGARCH/MEGARCH/MLog/Log + 4 FI variants — no fork. **EGARCH
rolling added** (Phase 6 shipped EGARCH multi-step only; `predict_roll` previously `KeyError`-ed on it).
**80 fixture-sets** (37 sibling (model,law) × {roll,predict} + 6 EGARCH-rolling, 246 files) in R; 475
forecast+predict tests pass.
**Findings:** (a) **per-sibling link→centering-moment mapping** confirmed machine-exact by the gate
(MEGARCH 0.0, MLog 1.7e-18, Log 1.7e-17, FIMEGARCH 3.9e-16, FIMLog 2.8e-16, FILog 2.6e-15). (b) **two
structural subtleties the gate forced out:** short Log-GARCH loads `ξ` by **`ψ₁+φ₁`** (not `ψ₁`; `ψ₁`
misses at 5e-4), and FILog's `γ`-convolution is indexed at **`h+k`** (`γ_0=0`; the FIEGARCH `h-1+k` misses
at 2.8e-4). (c) **the siblings inherited the EGF path cleanly** (no new structure). (d) **finding-3 law
drops** follow the Type-I-fails/Type-II-converges split (§20/§21/§22.2): the Type-I log-variance trio
(EGARCH/MEGARCH/MLog + FI) drop std/sstd (6 laws); **Log-GARCH drops std only** (7); **FILog-GARCH
converges std/sstd on the full sample but ERRORS on the n_test=250 forecast-window fit** → forecasts cover
6 laws (a new §35.3 finding). Symmetric laws ~1e-16; FS-skew laws at the centering-moment quadrature floor
(max ~1.9e-10, loggarch×sstd, amplified by φ₁≈0.987). PR open, not merged. **MERGED** (PR #31 → `main` `55ecd9e`).

**Forecast family 4 — dual-mean (ARMA/FARIMA-in-mean) — on `feat/fegarch-forecast-dualmean`** (the LAST
engine family). Spec-notes **§36**: a pure **composition** — fEGarch has **no GARCH-in-mean**, so the mean
and variance forecasts couple only through the residuals. The mean forecast `μ̂_{n+h}` (ARMA(1,1) iterate
`μ̂_{n+1}=μ+β₁(y_n−μ)+α₁r_n`, `μ̂_{n+h}=μ+β₁(μ̂_{n+h-1}−μ)`; FARIMA inverts `(1−B)^D` on the ARMA-forecast of
the differenced series) composes with the variance forecast of the mean-**residuals** `r_t` (future
residual enters as `E[r²]=σ̂²`, i.e. 0 *as a residual*); `cmeans` is the h-varying conditional mean;
VaR/ES `= μ̂_{n+h} + σ̂_{n+h}q`. Engine: `forecast.py` grew `_mean_forecast` / `_mean_residuals` /
`_variance_subfit` + the extracted `_conditional_variance` dispatch; `predict`/`predict_roll` compose the
mean forecast with the existing variance engine run on the residuals — **no fork**. **14 fixture-sets** (a
representative cross of 7 (model,law) × {predict_roll, predict}, 42 files): ARMA+{GARCH,EGARCH,APARCH},
FARIMA+{FIGARCH,FIEGARCH}, + 2 skew (sged); the exhaustive mean×variance×law sweep is deferred optional
#28-style breadth. 503 forecast+predict tests pass.
**Findings:** (a) **the mean↔variance composition convention** (headline) — the gate confirmed both points
machine-exact: **future mean residuals enter the variance forecast as zero** (the single-mean variance
engine run on `r_t` reproduces σ̂ to ~1e-17), and **VaR/ES composes as `μ̂+σ̂q`** with fEGarch's quantile
convention (measure_risk fed the h-varying cmeans; ARMA+GARCH predict mean 0.0, FARIMA+FIEGARCH 4.2e-18).
(b) **both ARMA and FARIMA composed cleanly** with every variance family (GARCH/EGARCH/APARCH/FIGARCH/
FIEGARCH), predict/roll σ ≤4.9e-17, mean ≤2.9e-17. (c) **`d_mean`↔`d_var` — no interaction** (independent
operators); `D`≈0 on the synthetic series (no mean long-memory, §25), so the FARIMA mean ≈ the ARMA mean
numerically while structurally exercising the fractional-mean inversion. PR open, not merged.

**The forecast engine is complete** — `predict` / `predict_roll` now span every fitted fEGarch model with a
committed forecast fixture: GARCH, the full EGF family (EGARCH/MEGARCH/MLog/Log-GARCH + 4 FI variants), the
APARCH family (GJR/TGARCH/APARCH), the variance-recursion FI family (FIGARCH/FIGJR/FITGARCH/FIAPARCH), and
the dual mean (ARMA/FARIMA-in-mean) composed with any of them. Forecast families 1–4: spec-notes §33–§36.

**Exhaustive dual-mean fixture sweep — on `feat/fegarch-forecast-dualmean-sweep`** (breadth over the proven
#32 engine; **NO new derivation or engine change**). The #32 representative 7-config cross is extended to the
**full dual-mean product**: both means (ARMA/FARIMA) × all 16 variance models × each model's supported
forecast-law surface (finding-3 drops inherited: 8 laws for the variance-recursion family, 6 for the Type-I
EGF family + FILog-GARCH, 7 for Log-GARCH) × {`predict`, `predict_roll`} = **226 configs**, **219 new** beyond
#32. Fixtures generated once in R (fEGarch 1.0.6, same seed/synthetic_returns.csv convention) via a targeted
driver — `generate_fixtures.R`'s `fit_dual`/`dual_cross` generalised to the full product; `manifest.json`
hand-extended (+438 entries); the 7 committed configs reproduce byte-for-byte (regression check; only the
CRLF→LF and a pre-existing documentary `note` reword differ). Tests: the existing dual-mean helpers
(`_dual_params_from_json(_fc)`) generalised to all 16 variance models, `_DUAL_CROSS(_F)` parametrised over
the full product — **904 dual-mean cases pass** (within the existing 1e-9 floor). **Finding: uniform clean
inheritance — all 226 configs fit (0 optimizer-fragility gaps on the dual-mean axis), every cell seam-exact
or at the documented quadrature floor, no seam miss** (a miss would contradict #32's orthogonality claim).
PR open, not merged.

**Semiparametric extension — FAMILY-WIDE (Phase 7 breadth) — on `feat/fegarch-semiparam-family`**
(fit-only, fixed bandwidth; auto-bandwidth stays the one documented gap, §32.3). The §32 EGARCH/FIEGARCH
fixed-bw POC generalises to **all 16 inner models**: `semiparametric_fit` dispatches the step-6 inner fit
via a shared **zero-mean** toggle `fit_*(..., include_mean=False)` (`qmle.prepend_zero_mean` +
`garch.build_zero_mean_fit`; `include_mean=True` default → single-mean fits byte-identical, 88-test
regression green). **Recon (spec-notes §37):** fEGarch produces a fixed-bw nonparametric-scale fit for
every model; the scale is model- AND distribution-agnostic (empirical `Ĉ_T` → `scale_fun` byte-identical
across all models/laws), so fixtures are lean params.json only (no per-config scale.csv), scale validated
once. **Fixtures:** 115 configs (16 models × finding-3 fit-law surface), 113 new, generated in R with 0
errors. **Validation tiers:** TIER 1 = 80 configs reproduce fEGarch's semiparametric pars to fit-tolerance;
TIER 2 = 35 land in a different optimizer basin on the near-normal de-scaled residuals (floor = scale-exact
⊕ validated fitter) — 30 reach ll ≥ fEGarch's: flat-ridge dominations (continuous-df std/sstd → df→∞;
FIAPARCH multimodal δ) AND the FI Type-I d≈0 collapse (the nonparametric scale absorbs the long memory —
an identification finding, ξ̂ machine-identical to fEGarch's at 1.1e-13, §37.4, NOT a FILog-+120 domination);
5 honest worse-basin (figarch/figjr×ged, figarch/std).
Fix: MEGARCH zero-mean norm L-BFGS-B stall → Nelder-Mead (zero-mean EGF constant branch). Tests:
`test_semiparam.py` — per-push fast subset + scale-independence + guards (41 pass, 65s); full tier-1 (80) +
tier-2 (35) under `-m slow`. Full fegarch module green (1066 passed on this branch); slow tier 115 passed; ruff + mypy +
interrogate clean. PR #35 open, not merged (stacked on #34).

**Semiparametric FORECASTING — frozen-scale compose, all 16 inner models (Phase 7) — on
`feat/fegarch-semiparam-forecast`** (brings the family-wide semiparametric fit to forecast parity with the
parametric family; constant-mean, fixed bw). **Convention (spec-notes §38, headline):** the nonparametric scale
is FROZEN at σ̂(n) over the horizon — `σ_total(n+h)=σ̂(n)·λ_inner(n+h)`, `E[Y_{n+h}]=μ̂` — confirmed
MACHINE-EXACT (reconstructing conventions: FREEZE 1e-16 vs linear-extrap 4.6e-5). `forecast.py::predict_semiparam`
/ `predict_roll_semiparam` compose the existing `predict`/`predict_roll` on the de-scaled series × the scalar σ̂(n)
(no engine fork); `SemiparametricFit` gained a `cond_dist` field. **Scale-window fix (§37.6, corrects §37's
implicit full-sample-only claim):** the first consumer of the scale on a held-out TRAINING sub-window exposed
`local_poly`'s `m=⌊nb⌋` vs smoots' `m=round(nb)` (its `ws` is 2m+1: 375@n=2500, 338@n=2250); floor gave 337@2250 →
scale ~1e-3 off (σ̂(n) off 5.9e-6). Fixed `floor→round` → sub-window scale machine-exact (4.3e-16); a no-op at
n=2500 (nb=375 integral, why §37 passed) so **0 regression** (full gate 2743 passed). **Diagnostics:** WSL Linux
R 4.5.2 reproduces the committed Windows R 4.6.1 full-sample scale to 2.3e-16 (no smoots platform drift → the
sub-window gap was genuine). **Fixtures:** 112 configs = the 113 non-dual-mean parametric-forecast surface −
loggarch×sstd, whose n_test=250 training-window inner fit errors in fEGarch's optimizer (a forecast-surface drop).
**Validation (`test_semiparam_forecast.py`, 340 pass):** rolling machine-exact (≤1.99e-11), short-memory
multi-step predict machine-exact (≤1.27e-11), VaR/ES at the R↔SciPy quantile floor (≤4.36e-6); **FI multi-step
predict bounded gap** (~6e-7, figarch) — fEGarch's own semiparametric FI predict ≠ its roll even at h=1 (its
parametric path does not), an fEGarch-internal convention not derivable from the published math (CLAUDE.md §12),
characterized not chased (§38.4). Full fegarch module green; ruff+mypy+interrogate clean; docs/api regenerated.
Env: WSL Ubuntu 26.04 (Windows Smart App Control now blocks the native Windows toolchain; see memory). PR open,
not merged.

## Completed

- **Project skeleton** — packaging (`pyproject.toml`), ruff + mypy + pytest
  config, CI workflow, `.gitattributes` (LF), tracked `numerical-validation`
  skill under `.claude/skills/`.
- **Step 1 — core types / instrument / process** — `OptionType`,
  `EuropeanOption` (payoff + engine seam), `BlackScholesProcess` (frozen, with
  `with_*` bump helpers, `discount_factor`, `forward`).
- **Step 2 — analytic engine + Greeks** — `AnalyticEuropeanEngine`: Black–Scholes
  closed form + delta/gamma/vega/theta/rho, validated vs bump-and-reval and
  QuantLib (price + all Greeks to `rtol≈1e-10`).
- **Step 3 — implied volatility** — `implied_volatility`: safeguarded Newton
  (via vega) inside a Brent bracket; no-arbitrage-band error handling; round-trip
  + QuantLib-solver benchmark.
- **Step 4 — CRR binomial engine** — `BinomialEngine`: backward induction,
  continuous dividends; `O(1/N)` convergence verified by log-log slope (even-N
  subsequence, sawtooth handled); QuantLib CRR benchmark.
- **Step 5 — Monte Carlo engine** — `MonteCarloEngine`: exact GBM terminal
  simulation, injected seeded `Generator`, antithetic + control variates,
  `estimate()` exposes the standard error; within ~3 SE of analytic; variance
  reduction demonstrated (VRF ~2× antithetic, ~7× control).
- **Step 6 — Crank–Nicolson PDE engine** — `FiniteDifferenceEngine`: BS PDE on a
  log-price grid, CN scheme, tridiagonal solve; second-order `O(h²)` convergence
  verified by a log-log slope of ≈ −2; parity up to discretisation; QuantLib FD
  benchmark.
- **Step 7 — four-way cross-method convergence test** —
  `tests/pricing/test_cross_method.py`: prices the same option under all four
  engines across strikes / maturities / call-put with non-zero dividend, each
  anchored to analytic to a justified per-method tolerance (CRR `O(1/N)` < 2e-3
  at N=2000; PDE `O(h²)` < 1.5e-3 at 500×500; MC within 3 SE, seeded). Completes
  the derivatives-pricing core.
- **Convergence table** — `scripts/convergence_table.py` (seeded, reproducible),
  spans analytic / CRR / MC / PDE; embedded verbatim in the README, which frames
  it as the effective-challenge centrepiece.
- **Phase 4, step 1 — American options** — `ExerciseStyle` enum; `VanillaOption`
  base with `EuropeanOption` / `AmericanOption` subclasses (shared payoff + engine
  seam). `BinomialEngine` early exercise via `max(continuation, intrinsic)`;
  `FiniteDifferenceEngine` via the LCP (projected SOR on the CN tridiagonal
  system). Analytic + MC engines reject American. Validated by tree↔PDE
  cross-agreement, QuantLib American benchmarks, and exact theorems
  (no-dividend American call = European to machine precision; premium ≥ 0).
- **Phase 4, step 2 — Longstaff–Schwartz Monte Carlo** — `LongstaffSchwartzEngine`
  (`engines/lsm.py`): full-path exact log-GBM simulation on an exercise-date grid;
  backward induction regressing discounted continuation on a monomial basis
  (strike-scaled) using in-the-money paths only; value by realized cashflows.
  Configurable `exercise_dates` / `basis_degree` (default 50 / 3), seeded
  `Generator`, antithetic, `estimate()` exposes the SE. Reuses `MCResult`; the
  terminal-only `MonteCarloEngine` fast path is untouched. Validated against the
  tree/PDE American references within ~3 SE, with the low-bias/lower-bound
  signature confirmed (mean over seeds sits ~5e-3 below reference; richer basis
  recovers more value); no-dividend call recovers European; SE ~ 1/√n; seeded
  determinism.

- **Phase 4, step 3 — path-dependent exotics** — `GBMPathSimulator`
  (`engines/_paths.py`) extracted from LSM (shared full-path GBM + antithetic;
  LSM behaviour unchanged). **Asian** (`engines/asian.py`): `geometric_asian_price`
  closed form (QuantLib-exact with aligned dates); `AsianMonteCarloEngine` prices
  arithmetic/geometric, with the geometric payoff as a control variate for the
  arithmetic price (VRF ~880×). **Barrier** (`engines/barrier.py`): `barrier_price`
  Reiner–Rubinstein closed form (QuantLib-exact, all 8 types); `BarrierMonteCarloEngine`
  with discrete monitoring and an optional Brownian-bridge correction. Validated:
  geometric MC↔closed form (3 SE); discrete-monitoring bias direction + shrinkage;
  bridge recovers the continuous price and beats discrete at fixed step count;
  in-out parity exact.
- **Phase 4, step 4a — Heston process refactor** — factored a lightweight frozen
  `Market` carrier (spot, rate, div) out of the processes; `BlackScholesProcess`
  stays flat/backward-compatible and gains `.market`/`from_market`; new
  `HestonProcess` (v0, kappa, theta, xi, rho + `feller_satisfied`). Resolved the
  ignored-vol TODO: `implied_volatility` now takes a `Market` (no placeholder vol).
- **Phase 4, step 4b — Heston pricer** — `HestonFFTEngine` (`engines/heston.py`):
  Carr–Madan FFT of the characteristic function, with the branch-cut-stable
  "little Heston trap" CF from the start; strike placed on an exact FFT node
  (no interpolation); puts via parity; configurable alpha/n_fft/eta. Validated:
  reduces to Black–Scholes as xi→0 (~2e-7, the featured anchor); CF correct at
  t=0 / u=0; put–call parity; arbitrage-free monotonicity; alpha/grid stability;
  QuantLib AnalyticHestonEngine benchmark (~1e-7, integer-day maturities).
  Short-maturity diagnostic: an apparent ~1.9e-2 "error" at T=0.1 was a day-count
  artifact (round(365·0.1)=36 days ≈ 0.0986 yr); an independent scipy-quadrature
  truth confirmed our FFT is exact to ~1e-13 there, i.e. more accurate than
  QuantLib's *default* AnalyticHestonEngine at short expiry — so benchmarks use
  integer-day maturities to align conventions.
- **Phase 4, step 4c — Heston calibration** — `calibrate_heston`
  (`pricing/calibration.py`): fits `(v0, kappa, theta, xi, rho)` to a vanilla
  implied-vol surface by `scipy.optimize.least_squares` over `HestonFFTEngine`
  prices, reusing the step-3 `implied_volatility` solver to invert model prices on
  the **OTM** option (best-conditioned vega). **Vol space is the default** (doesn't
  overweight expensive ITM quotes); `space="price"` available. `HestonParams` /
  `VolQuote` / `ParamBounds` / `DEFAULT_BOUNDS` / `vol_surface_from_grid` supporting
  types; box bounds passed straight to the optimizer; non-finite pricer corners
  (CF overflow) penalised so the solver is repelled, not crashed. **Feller**
  reported via `feller_satisfied` by default, optional soft penalty (`feller_weight`).
  **Identifiability** surfaced two ways: `profile_objective` (pin one param,
  re-optimise the rest → valley-width read-out: κ valley ≈ 3× wider than ρ) and
  multi-start `param_spread`. Multi-start seeded (deterministic; default
  `default_rng(0)`). Validated (`tests/pricing/test_calibration.py`, 17 tests):
  noise-free synthetic recovery to solver tolerance (headline); tight fit quality
  (RMSE < 1e-5 vol); noisy recovery shows v0/θ tight (~3%) vs κ loose (~20%);
  κ-valley broader than ρ-valley; Feller flag + penalty both exercised; seeded
  determinism; weights applied. QuantLib benchmark: our fit and QuantLib's
  `HestonModelHelper` + Levenberg–Marquardt both recover the truth and agree.
  Report script `scripts/heston_calibration_report.py` (synthetic recovery,
  realistic non-Heston smile fit @0.245 vol-pt RMSE, identifiability) → embedded in
  the README.
- **Phase 4, step 5 — Merton jump-diffusion** — `MertonProcess` (`processes.py`:
  σ, λ, μ_J, σ_J composing the `Market` carrier; `.compensator` κ̄; forward
  unaffected by jumps via the drift compensator). Priced **two independent ways**
  (`engines/merton.py`): `MertonClosedFormEngine` (Poisson-weighted sum of BS prices
  — conditional on n jumps it's BS with inflated variance `σ_n²=σ²+nσ_J²/T` and an
  effective dividend `q_n` so each term's forward matches while the discount stays
  `e^{-rT}`; each BS term delegated to `AnalyticEuropeanEngine`; series truncated at
  a documented tol, tail bounded by max(S,K)); and `MertonFFTEngine` (Merton CF into
  the shared Carr–Madan transform). **Refactor:** extracted the Carr–Madan transform
  into `engines/_carr_madan.py` (`carr_madan_call_price` taking a CF callable) now
  that a second model needs it; `HestonFFTEngine` refactored onto it (behaviour +
  benchmarks unchanged). Validated (`tests/pricing/engines/test_merton.py`, 58
  tests): **closed-form vs FFT agree to ~2e-7 (headline, self-anchored)**; BS limit
  (λ→0); CF at known points; Poisson-series monotone convergence + truncation error
  below stated tol; parity; arbitrage-free monotonicity; α/grid stability; the
  negative-skew jump smile. **No QuantLib benchmark**: `Merton76Process` exists but
  the `JumpDiffusionEngine` is not exposed in the QuantLib Python wrapper, so the
  closed-form-vs-FFT agreement is the rigorous check (documented). Demo
  `scripts/jump_diffusion_smile.py`: Merton vs Heston smile at the same baseline vol
  — Merton's short-dated smile is ~5× steeper than its long-dated one (jumps), vs
  Heston's ~1.2× → embedded in the README.
- **Phase 3, step 1 — market-risk core + backtesting** — new `quantica/risk/`
  package. `Portfolio` (`portfolio.py`): weights × value → a P&L / loss *series*
  (deliberately a series, not the asset matrix, so an option book revalued through
  the pricers can later replace the linear portfolio without touching risk code).
  `measures.py`: `RiskEstimate`, `normal_var_es` (Gaussian closed form — the
  analytic anchor), `empirical_var_es` (Rockafellar–Uryasev tail-mean, stable).
  Four engines (`engines.py`, shared `VaREngine` protocol): `HistoricalSimulationVaR`,
  `ParametricVaR` (variance–covariance; normality caveat documented),
  `MonteCarloVaR` (MV-normal sim, seeded; converges to parametric — cross-check),
  `FilteredHistoricalSimulationVaR` (GARCH(1,1) via `arch`, lazy import; bootstraps
  standardised residuals scaled by the 1-step vol forecast). **Backtesting layer
  (the deliverable, `backtest.py`)**: `kupiec_pof` (unconditional coverage),
  `christoffersen_independence` + `christoffersen_cc`, `basel_traffic_light`
  (green/yellow/red + multiplier add-on), and — the highlight — `acerbi_szekely`
  (2014) Z1/Z2 **ES** backtest with a Monte-Carlo null (ES is not elicitable,
  Gneiting 2011, so naive ES backtests fail). `rolling_var_forecasts` for
  out-of-sample one-step backtests. Validated (`tests/risk/`, 46 tests): analytic
  anchors (parametric == closed form on sample moments; MC → parametric; HS →
  parametric on large normal); backtest correctness on hand-checkable cases; **and
  the meta-challenge — size & power of the backtests themselves**: Kupiec size ~4%
  / power ~1.0, Acerbi–Székely size ~4.6% / power ~1.0, Christoffersen independence
  *conservative* (~2%, honest finding for rare 99% exceptions) / power ~0.76 vs
  clustering. Deps: added `arch>=6.3` (runtime, lazy-imported) + mypy overrides for
  `arch.*`/`pandas.*`. Report `scripts/risk_backtest_report.py`: the size/power
  table + a GARCH-t worked backtest where parametric-normal hits the Basel **red**
  zone while filtered-HS stays **green** → embedded in the README.
- **Phase 3, step 2 — derivatives-P&L integration** — `quantica/risk/derivatives.py`
  ties the two pillars. `OptionBook` (positions = instrument + *its own pricing
  engine* + signed quantity, plus `underlying_quantity` for hedged books) +
  `MarketScenarios` (seeded instantaneous spot returns and optional additive vol
  shifts; theta drops out by design). Three P&L methods on the *same* scenario set
  (so divergence is approximation error, not noise): `full_revaluation_pnl`
  (reprice through the engines — the risk path IS the pricing path, no drift),
  `delta_normal_pnl` (Δ·δS + ν·δσ), `delta_gamma_pnl` (+ ½Γ·δS²). Book Greeks via
  central-difference bump-and-reval through each position's engine (consistent
  with the pricing numerics; matches analytic Greeks for European). `book_var_es`
  adapter → `empirical_var_es(-pnl)`; **risk/backtest layer untouched** (the
  P&L-series seam doing its job). Validated (`tests/risk/test_derivatives.py`, 16
  tests): no-drift consistency to the last bit; bump Greeks == analytic; small-move
  full == linear; delta-hedged book isolates ½Γ·δS²; **headline divergence** —
  short-gamma book: delta-normal VaR −41% vs full (underestimates, the omitted
  −½|Γ|δS² is pure loss), long-gamma: +197% (overestimates, gamma cushions),
  near-linear: agree to 4 decimals, delta-gamma repairs to ~1%; Kupiec reused
  unchanged rejects the delta-normal forecast (43 exceptions vs 7.5 expected) and
  passes delta-gamma/full (8, p=0.856); mixed analytic+binomial-American book;
  seeded determinism. Report `scripts/derivatives_var_report.py` → both tables
  embedded in the README. Scope note: BS-process books (scenario = spot/vol shock);
  Heston/Merton books would need a scenario model for their extra params.
- **Phase 3, step 3 — credit-risk / PD validation** — new `quantica/risk/credit/`
  subpackage, organised along the three regulatory validation dimensions.
  **Model-agnostic by design**: validators consume model outputs (y, PD scores),
  never a fitted model — package stays numpy/scipy-only; scikit-learn is a *dev*
  extra used only in scripts/tests (documented in pyproject). Modules:
  `discrimination.py` (AUC via Mann–Whitney rank identity with exact tie handling,
  Gini, KS, `roc_curve`, **stratified**-bootstrap CIs — stratification keeps
  low-default resamples non-degenerate); `calibration.py` (**the centerpiece**:
  exact `binomial_test` (one-sided prudential default), ECB `jeffreys_test`
  (Beta(d+½, n−d+½) posterior), `hosmer_lemeshow` with an exposed `dof` (G−2
  fitted-model convention vs χ²(G) for true/non-estimated PDs), `assign_grades` /
  `grade_calibration` per-grade table, `calibration_curve`); `stability.py` (PSI
  with expected-sample quantile bins + 0.10/0.25 convention bands, labelled as
  convention; `characteristic_stability` CSI); `data.py` (seeded synthetic
  portfolio with **known true PDs**, planted leverage×behavioural interaction +
  leverage² convexity so a linear logit is mis-specified, `leverage_shift` for
  drift). Validated (`tests/risk/credit/`, 40 tests): AUC **three independent
  ways** (rank ≡ trapezoid-ROC ≡ sklearn to machine precision, ties included) +
  binormal analytic anchors (AUC = Φ(δ/√2), KS = 2Φ(δ/2)−1); KS vs brute force +
  scipy; Jeffreys vs direct beta posterior; HL vs hand computation; PSI vs hand
  computation + known drifts; **the meta-challenge (size/power on known-truth
  grades)**: exact binomial **conservative** (size 3.7% at n=800, collapsing to
  1.7% at n=150 low-default) and paying in power (18% vs 35% at n=150) while
  **Jeffreys holds ~nominal size (5.6–5.8%) and ~doubles low-default power** —
  the measured reason ECB adopted it; HL has correct size with dof=G on true PDs
  (4.7%) while the G−2 convention over-rejects (11.5%) — dof is part of the
  validator. Champion/challenger (seed-robust): GBM out-discriminates logit by
  ~5 AUC pts (0.922 vs 0.869, ceiling 0.929) but **both flagged by calibration**
  (champion fails HL with χ²≈2307 — its *safest* grade defaults at ~30× the
  assigned PD via the planted convexity; challenger understates PDs in specific
  grades) → "promote only after recalibration", reported honestly. Report
  `scripts/pd_validation_report.py` (discrimination CIs, per-grade tables,
  PSI/CSI drift attribution, size/power table) → embedded in the README with
  ECB/Basel/SR 11-7 framing (factual).
- **Phase 3, step 4 — ML-model validation (SR 11-7)** — new
  `quantica/risk/ml_validation/` package (numpy/scipy-only; consumes SHAP
  matrices, PD scores, or a bare `predict` callable — never model internals;
  `shap` joins scikit-learn as a *dev* extra, verified working on Python 3.14).
  Modules: `explainability.py` (`check_local_accuracy` — SHAP's additivity axiom
  asserted; `global_importance` / `driver_recovery` vs a known DGP ranking;
  `rank_stability` (pairwise Spearman across replications);
  `attribution_direction`); `robustness.py` (`prediction_stability` — |ΔPD|
  under seeded feature-scaled noise; `performance_under_shift` — AUC + HL
  (dof=G, scores external to the eval samples) dev vs shifted);
  `fairness.py` (`disparate_impact` four-fifths (labelled EEOC convention),
  `group_calibration` two-sided Jeffreys within group; impossibility trade-off
  documented); `soundness.py` (`ConceptualSoundnessReview` — per-dimension
  verdicts + transparent aggregation rule → APPROVE / APPROVE_WITH_CONDITIONS /
  REJECT). **Data:** `CreditSample` gains a protected-`group` proxy +
  `group_effect` knob, drawn *after* all prior RNG consumption so every existing
  seeded result is bit-identical (verified). Validated
  (`tests/risk/ml_validation/`, 29 tests): **local accuracy 1e-14 on TreeSHAP /
  LinearSHAP and shown to FAIL (error ≈ 5.9) on the wrong output scale**
  (probability vs log-odds — the classic silent mistake); **SHAP recovers the
  planted driver order exactly** (both models) and the planted
  leverage×behavioural interaction as the top interaction pair (>3× margin);
  direction signs match the DGP with leverage attenuated by its U-shape (honest
  nuance, asserted); refit/subsample rank stability ≥ 0.9;
  **prediction-stability metric validated against the linear closed form**
  (E|Δf| = √(2/π)·σ_Δ); the honest robustness finding — **GBM tail |ΔPD| 0.28 vs
  champion 0.019 (15×) under 1% noise** (structural step-function jumps); the
  fairness impossibility on known truth — **even the TRUE PDs are calibrated
  within group yet fail four-fifths (ratio 0.76)** (base-rate fact, not model
  defect). Report `scripts/ml_validation_report.py`: full SR 11-7 review ending
  in **APPROVE WITH CONDITIONS** (calibration, robustness-tail, fairness-policy
  conditions; discrimination/explainability/drift PASS) → embedded in the README.
- **Phase 3, step 5 — FRTB P&L Attribution (PLA)** — `quantica/risk/frtb.py`, the
  IMA-eligibility test, ties the risk and derivatives pillars under a regulatory
  frame by *reusing* the derivatives-risk P&L machinery: **HPL** = the book's
  full-revaluation P&L (`OptionBook.full_revaluation_pnl`, the pricing path
  itself), **RTPL** = the risk model's sensitivities P&L (`delta_normal_pnl` /
  `delta_gamma_pnl`). PLA is literally the full-reval-vs-sensitivities comparison
  from step 2, elevated to a pass/fail capital test. Two Basel MAR33 metrics —
  `spearman_correlation` (rank; does the model *order* P&L right?) and
  `ks_distance` (two-sample KS; do the *distributions* agree?), both hand-rolled
  and anchored to `scipy.stats` — each mapped to green/amber/red at the published
  breakpoints (Spearman green ≥ 0.80 / red < 0.70; KS green ≤ 0.09 / red > 0.12;
  overall = worse of the two). `pla_test(rtpl, hpl)` and `book_pla_test(book,
  scenarios, rtpl_method=…)` → `PLAResult` (zones, `ima_eligible`,
  `capital_consequence`). Validated (`tests/risk/test_frtb.py`, 16 tests): Spearman
  & KS == scipy (ties included); the four published thresholds asserted verbatim;
  per-metric and boundary (≥/> conventions) zone logic; **known-truth books
  reusing the gamma divergence** — near-linear/deep-ITM delta-only → GREEN;
  short-gamma delta-**gamma** under large moves → GREEN (curvature spanned);
  short-gamma delta-**only** → RED on both metrics (IMA-ineligible → SA); the same
  desk at small moves → AMBER (Spearman green, KS amber); zone worsens
  monotonically with move size; no-drift (book HPL == full-reval path); constant
  RTPL → 0 correlation → red. Report `scripts/frtb_pla_report.py`: the three-desk
  green/green/red table → embedded in the README. Headline: **a short-gamma desk
  failing PLA is the delta-normal-vs-full-reval divergence, now with a capital
  consequence** — the regulator's eligibility test and the MV "when does the
  linear approximation break?" question are formally the same. **Scope (deliberate):
  FRTB is implemented as PLA only** — the rest of the framework (liquidity-horizon
  scaling, the ES capital charge and its regulatory aggregation, the standardised
  approach) is intentionally *out of scope*: it is regulatory-plumbing breadth that
  points away from the capital-markets direction the project is now taking. PLA was
  the high-signal slice because it *reuses* the derivatives-risk P&L and closes the
  pricing↔risk loop; going further into FRTB capital mechanics would add compliance
  surface without new modelling insight.
- **Capital-markets track, stage 1 — multi-factor risk model** — new **top-level**
  `quantica/factor/` package (placed at top level, NOT under `risk/`, because it is
  the shared foundation consumed by both market-risk decomposition and the future
  portfolio track). **Scope discipline held**: no hand-rolled estimators — loadings
  from `statsmodels` OLS (lazy import; gives t-stats/R²/residual variance),
  factor covariance from `numpy.cov`; the package's own code is the assembly +
  decomposition, with the OOS estimator-comparison layer deferred to stage 2 (the
  real deliverable). Modules: `exposures.py` (`estimate_exposures` — per-asset
  time-series OLS → `FactorExposures` with alpha/betas/t-stats/R²/specific var);
  `model.py` (`FactorRiskModel.fit` → B, alphas, F, D and per-asset exposures;
  `covariance()` = symmetrised B·F·Bᵀ + D; `systematic_covariance`;
  `variance_decomposition` per asset; `portfolio_variance` /
  `portfolio_risk_decomposition` / `portfolio_factor_exposure` = Bᵀw); `data.py`
  (`generate_factor_data` — synthetic panel with **planted** betas/alphas/specific
  var, seeded; the deterministic-test path so CI never needs a network fetch).
  Interface designed so a statistical-factor (PCA) variant can slot in later.
  Deps: `statsmodels>=0.14` made an explicit runtime dep (was already transitive
  via `arch`) + mypy override. Validated (`tests/factor/`, 16 tests): **betas ==
  independent `numpy.linalg.lstsq` to 1e-10** (anchors that we call statsmodels
  correctly) and == statsmodels directly; **single-factor reduces to the CAPM beta
  cov/var** to 1e-10; **known-truth recovery** — planted betas within 4 standard
  errors, specific variances within 10%; t-stats separate a real factor (|t|>20)
  from planted-zero factors (|t|<4); Σ symmetric + PD + equals its definition;
  variance/portfolio decompositions add up; seeded determinism; validation.
  Report `scripts/factor_model_report.py`: fetches FF–Carhart factors + 10 industry
  portfolios from Ken French (cached in OS temp, **never in CI**), fits the model —
  economically sane exposures (Utils market β 0.57, HiTec 1.16; Energy HML +1.16
  value vs HiTec −0.40 growth; R² 0.35–0.92); equal-weight portfolio 15.7% ann.
  vol, **93% systematic** → embedded in the README. **STOPPED for review after
  stage 1 (per the task); stage 2 = the OOS estimator comparison is next.**
- **Capital-markets track, stage 2 — OOS estimator comparison** (the factor step's
  headline). Two new modules in `quantica/factor/`. **Scope discipline held**: no
  estimators re-implemented — `estimators.py` wraps three behind one
  `CovarianceEstimator` protocol: `SampleCovariance` (`numpy.cov`),
  `LedoitWolfCovariance` (`sklearn.covariance.LedoitWolf`, lazy import),
  `FactorCovariance` (the stage-1 Σ=BFBᵀ+D); plus `condition_number` and
  `min_variance_weights` (GMV = Σ⁻¹1 renormalised). `evaluation.py` is the
  deliverable framework: `walk_forward_windows` (strictly non-overlapping,
  train_end==test_start — **no-lookahead is a tested property**), `compare_estimators`
  (per window: fit each estimator on train, score on the *next* test window via the
  **bias** = realized/forecast vol on shared random portfolios + each estimator's own
  **min-variance** portfolio), `BiasStats` (whole distribution, not just mean),
  `frobenius_error` + `min_variance_true_loss` (known-truth losses). Deps:
  `scikit-learn>=1.4` promoted from dev → runtime (lazy) + mypy `sklearn.*` override.
  Validated (`tests/factor/test_estimators.py` + `test_evaluation.py`, 20 tests):
  each estimator == its library directly; GMV weights == closed form (diagonal
  case) and are a true minimum; **no-lookahead**; **known-truth min-var ordering
  factor < LW < sample** on a factor DGP; **ill-conditioning** (sample cond ≫ LW,
  factor as n→T; factor best-conditioned); **the headline** — sample's min-var
  portfolio worst OOS with bias > 2, while random portfolios are indistinguishable
  across estimators; determinism. Report `scripts/covariance_comparison_report.py`
  (49-industry FF universe, 60-mo window, n/T≈0.8): sample min-var **23.0%** realized
  vol (forecast bias **6.0**) vs Ledoit–Wolf 11.8% vs factor 12.9%; condition number
  100→61,000 (sample) vs bounded (LW/factor) → embedded in README. **Honest finding:
  the factor model wins on the synthetic factor DGP (correctly specified) but
  Ledoit–Wolf wins on real industry data (4 factors don't fully span it); the
  universal result is only that sample covariance is worst under matrix inversion —
  "which estimator to trust *when*", not a single winner.** FF loader refactored to
  shared `scripts/_ff_data.py` (10- or 49-industry, missing-value handling).
- **Phase 2 — systematic portfolio management (the third pillar).** New
  `quantica/portfolio/` package (new runtime dep **`cvxpy>=1.5`**, lazy-imported, +
  mypy override; verified solving on Python 3.14 via CLARABEL/OSQP/SCS). Three layers,
  headline last, **scope discipline held** (no solvers or statistics re-implemented —
  cvxpy for the QP, numpy/scipy for the validity stats, factor-step estimators for Σ):
  - **Construction** (`construction.py`): `PortfolioConstraints` (long-only,
    per-name position limits, L1 **turnover budget** vs current holdings, full-investment)
    → linear cvxpy constraints. `minimum_variance_weights` (min wᵀΣw),
    `mean_variance_weights` (max μᵀw − ½γ wᵀΣw), `risk_parity_weights` (Spinu's convex
    log-barrier ERC, long-only by construction). All use `cp.psd_wrap` for solver
    robustness. **Validated against algebra** (`test_construction.py`, 12 tests):
    budget-only GMV == closed-form Σ⁻¹𝟙 to **7e-17** (the anchor); MV == its
    budget-constrained closed form; risk-parity == inverse-vol weights for diagonal Σ
    and equalises risk contributions; long-only/position-cap/turnover budgets each
    asserted respected; MV→GMV as γ→∞; MV tilts toward higher α.
  - **Backtest engine** (`backtest.py`): `walk_forward_backtest` reuses the tested
    `factor.evaluation.walk_forward_windows` (no-lookahead), holds target weights over
    each non-overlapping window while tracking **exact weight drift**, measures one-way
    turnover vs the drifted book, and charges `ProportionalCosts` as a first-period
    return drag. `Strategy` protocol + `strategy.py` bundlers
    (`MinimumVarianceStrategy` / `RiskParityStrategy` / `MeanVarianceStrategy`, the last
    taking a pluggable alpha `Signal`) bind a `CovarianceEstimator` to a constructor —
    the stage-2 comparison plugs straight in. `BacktestResult` exposes gross/net series,
    turnover, costs, weights, Sharpe, cumulative return. **Validated for exactness**
    (`test_backtest.py` 12, `test_strategy.py` 4): zero-cost net == gross to the last
    bit; gross − net reconciles to total cost to 1e-15; opening turnover from cash == 1;
    weight drift == analytic renormalisation; **no-lookahead proven** (a data-dependent
    strategy's past weights are bit-identical after corrupting the future); min-variance
    realises lower OOS vol than equal-weight; costs strictly reduce net return.
  - **Backtest-validity layer (THE deliverable)** — `overfitting.py`:
    `probabilistic_sharpe_ratio` (PSR, Bailey–LdP 2012), `expected_maximum_sharpe`
    (multiple-testing benchmark, Euler–Mascheroni closed form), `deflated_sharpe_ratio`
    (+ `_from_trials` picking the best column), `minimum_track_record_length`,
    `probability_of_backtest_overfitting` (PBO via CSCV: partition rows into S blocks,
    over all C(S,S/2) balanced splits record the logit of the IS-best's OOS rank; PBO =
    P(logit ≤ 0)). `cv.py`: `purged_kfold_indices` (two-sided purge of `label_horizon` +
    trailing `embargo`). `data.py`: `generate_trial_returns` (planted-signal known
    truth). **Validated** (`test_overfitting.py` 20, `test_cv.py` 8): PSR == Φ of the
    independent z-score, == 0.5 at benchmark, penalises skew/kurtosis; expected-max ==
    formula, grows with trials; DSR == PSR at the emax benchmark; **MinTRL exact
    round-trip through PSR**; PBO == 0.5 for noise (averaged), < 0.05 for a dominant
    signal; **the headline known-truth — a 100-noise overfit search is flagged spurious
    (DSR never significant, PBO ≈ 0.5) while a planted signal survives both (DSR ≈ 1,
    PBO = 0)**; **purging removes overlapping-label leakage** (nearest-neighbour "skill"
    0.77 unpurged → ≈ 0 purged). Added `IntArray` to `core/types.py`.
  - Report `scripts/portfolio_backtest_report.py` (synthetic known-truth table, no
    network; + real 49-industry FF backtest net of 10 bps costs). **Honest real-data
    finding — the DSR/PBO split verdict**: the best net strategy (`minvar/sample`, net
    Sharpe 0.65) is DSR-significant (0.998) yet high-PBO (0.85) — the six near-identical
    long-only configs make the *premium* real (low cross-trial variance → low emax
    benchmark → high DSR) but the *ranking* non-repeatable (high PBO). "Trust the
    premium, not the ranking." MinTRL for that Sharpe is 79 months. → embedded in README.
  - **Gate green**: 849 tests (55 new), ruff + mypy clean.
- **README as the cold-reviewer artifact + the Jagannathan–Ma cross-pillar investigation.**
  No new features; the README was restructured to lead with the **thesis** (validation-first:
  the deliverable is the evidence each model is correct, not the model), a **three-pillar**
  table with one-line signatures, a **Headline results** section (one artifact per pillar,
  chosen for what it *proves* — the four-way convergence table; the short-gamma book that
  breaks delta-normal VaR by −41% and fails FRTB PLA for the same reason; the sample
  covariance error-maximiser at 23.0% vol / 6× optimistic; DSR/PBO overfit detection), and a
  new **"What quantica ships that other tools don't"** section promoting the gaps log with
  its measured numbers. The old chronological "Status" blockquote is gone; the detail
  sections were regrouped under three `## Pillar` dividers (H2 section heads demoted to H3)
  so the accretion reads as structure. Every README number is script/test-reproducible
  (anchors verified). **Investigation (resolved):** the apparent tension — sample covariance
  *worst* under unconstrained inversion (factor stage 2) yet `minvar/sample` the *best*
  backtest config — is Jagannathan & Ma (2003): a no-short-sale constraint is **exactly**
  equivalent to solving the unconstrained problem with a shrunk covariance
  Σ̃ = Σ − (μ𝟙ᵀ + 𝟙μᵀ), μ the KKT multiplier on w≥0, and the shrunk assets are precisely the
  high-covariance ones the unconstrained GMV would short. Evidence: `tests/portfolio/
  test_jagannathan_ma.py` (4 tests — the GMV(Σ̃)==long-only-GMV equivalence to **1.6e-14**
  from the primal alone, KKT non-negativity + complementary slackness, shrunk-set ==
  bound-hitting-set, and a synthetic OOS-outcome test) + `scripts/shortsale_shrinkage_report.py`
  (49-industry FF: long-only collapses the sample GMV from **23.0% → 11.6%**, level with
  Ledoit–Wolf's 11.5%; condition number 61,123 → 36,082). Documented as a cross-pillar
  insight in **both** the factor and portfolio README sections. **Gate green**: 853 tests
  (4 new), ruff + mypy clean.
- **Step 8 — the thin apps (Streamlit + Plotly over all three pillars).** New `apps/`
  package + `app` optional extra (`streamlit>=1.30`, `plotly>=5.18`), kept out of the
  runtime *and* dev sets so the library/tests/CI never depend on a UI. **Architecture
  rule held (CLAUDE.md §2 — zero quant logic in `apps/`)**: every number is computed by
  `quantica`; the apps only orchestrate calls, cache, and draw. Structure enforces it —
  Streamlit-free **compute** modules (`_derivatives.py`, `_risk.py`, `_capital.py`, plus
  `_data.py` loading a committed 39 KB FF sample `apps/data/ff_sample.npz`, never fetched
  at runtime) hold all the orchestration; `quantica_app.py` is presentation only
  (widgets, `st.cache_data`, Plotly). One app, sidebar pillar selector (lazy per-pillar
  render, not `st.tabs`, so an interaction recomputes only one pillar). **Derivatives**:
  live price+Greeks, Greek profiles, the four-way convergence table, a rotatable Heston
  IV surface, Heston-vs-BS + Merton-jump smiles. **Risk**: the delta-normal/delta-gamma/
  full-reval VaR divergence + scenario-P&L histogram, the live FRTB PLA verdict (delta-
  only → RED/IMA-ineligible vs delta-gamma → GREEN), the four VaR/ES engines rolled OOS
  on the FF portfolio. **Capital markets**: the OOS covariance comparison (sample GMV
  23.0% / bias 6.0), the Jagannathan–Ma 2×2 + exact equivalence (1.6e-14), the DSR/PBO
  overfit detector with a planted-signal slider. Validated: `tests/apps/test_apps_smoke.py`
  (11 tests, Streamlit-free — imports + sane shapes/directions for every compute fn, runs
  in CI under `dev`); the whole app additionally verified error-free across all three
  pillars via Streamlit's `AppTest` harness locally. Added pytest `pythonpath=["."]` (so
  the uninstalled `apps` package imports in tests) and an `apps/**` RUF001/2/3 ignore
  (Greek / typographic symbols in UI labels). **Gate green**: 864 tests (11 new), ruff +
  mypy clean. **Delivered on branch `feat/apps` as [PR #1](https://github.com/dominikhanke98/quantica/pull/1)
  (first non-trunk change; opened via the REST API since `gh` is not installed here) —
  CI green on the branch, then MERGED to `main` via a merge commit (curated multi-commit
  history preserved), and `feat/apps` deleted.**
- **Step 8b — deploy to Streamlit Community Cloud.** The app is **live at
  https://quantica.streamlit.app/** (linked from the README top matter, above the
  three-pillar table). Getting there took a dependency-packaging fix: **streamlit +
  plotly were moved from an `[app]` optional extra into the main runtime `dependencies`,
  and the (ignored) `requirements.txt` deleted** — see the deploy gotcha under "Gaps".
  The `quantica` package code still never imports the UI stack (only `apps/` does), so
  the library stays usable without a UI (CLAUDE.md §1); the cost is a heavier
  `pip install -e .` footprint (§3), accepted since the repo isn't on PyPI. Verified in a
  clean venv that a main-group-only install (`pip install .`, no extras) makes
  `import plotly.graph_objects` and the full app import chain succeed.
- **Step 9 — auto-generated API reference manual (CRAN-style).** A complete, browsable
  reference generated **from the source docstrings** so it can never drift. (1) **Docstring
  audit**: filled every public-API gap (concrete `CovarianceEstimator` / `VaREngine` /
  `Strategy` / `TransactionCostModel` protocol implementations, the `exercise` properties,
  `BiasStats`/`PBOResult`/`FamaFrenchSample` properties, engine `npv`/`greeks` Parameters,
  the apps compute layer) — **100% public docstring coverage** across `quantica` + `apps`.
  (2) **Generator = pdoc** (chosen over Sphinx: renders the existing NumPy docstrings to
  clean cross-linked HTML with zero config and no LaTeX toolchain, so it regenerates
  trivially in CI; reasoning noted in `scripts/build_docs.py`). New `docs` optional extra
  (`pdoc`, `interrogate`). (3) **One-command build** `scripts/build_docs.py` → `docs/api/`
  (50 pages, organized by module = the three pillars; `--no-search` keeps it ~3 MB;
  committed so it's browsable via raw.githack). (4) **Anti-drift gate**: `interrogate`
  (`[tool.interrogate]`, `fail-under = 100`) in a new CI `docs` job that also rebuilds the
  reference (a docstring that fails to render breaks the build) — you cannot merge an
  undocumented public function. (5) **Standing procedure** added to CLAUDE.md §6
  (docstring = single source of truth; update it in the same commit; regenerate, never
  hand-edit `docs/api/`). README top matter links the reference; Development section
  documents the workflow. Gate green: 864 tests, ruff + mypy + interrogate(100%) clean.
- **Step 10 — PDE Greeks + Rannacher start-up (closes the finitediff.py L-stability loop).**
  `FiniteDifferenceEngine` now satisfies the `GreeksEngine` protocol. **Delta/gamma** come
  off the solved value surface almost for free — central differences of adjacent nodes,
  mapped from the log-grid by the chain rule (`Δ=V_x/S`, `Γ=(V_xx−V_x)/S²`); **theta** is a
  central difference in the time direction (one extra CN step past today); **vega/rho** are
  bump-and-reval re-solves reusing `process.with_vol`/`with_rate`. The engine was refactored
  to one shared `_solve` path (grid + theta-scheme step machinery). **Rannacher start-up**:
  a new `rannacher_steps` param (default **2**, `0`=pure CN) replaces the first CN steps
  nearest expiry with backward-Euler half-step pairs (L-stable) to damp the payoff-kink
  oscillation, then resumes CN. **Validated** (`test_finitediff.py`, +~12 tests): all five
  Greeks agree with the analytic BS Greeks to O(h²) (rel 1e-3 at 400×400) and converge at
  **second order** (log-log slope −2.00 each), calls & puts; American Greeks obey bounds
  (put delta∈[−1,0], gamma>0); **the headline — Rannacher damps the gamma oscillation:
  total variation of the gamma error 1.7e-2 (pure CN) → 1.9e-4 (Rannacher) = 89× smoother,
  max error 143× lower** on a coarse-in-time (200×25) grid. QuantLib FD benchmark
  (`test_benchmark_quantlib.py`, +2): our FD delta/gamma/theta match QuantLib's
  `FdBlackScholesVanillaEngine` to an O(h²) inter-library difference. Demo
  `scripts/rannacher_gamma_demo.py` (deterministic) prints the before/after metrics + the
  gamma-vs-spot profile (plot data) → embedded in the README PDE-Greeks section. Default
  Rannacher slightly shifted the FD prices, so the README convergence table's PDE rows were
  regenerated. **The L-stability caveat the engine carried as a comment is now implemented
  and demonstrated.** Gate green: 878 tests (14 new), ruff + mypy + interrogate(100%) clean.
  Delivered on branch `feat/pde-greeks` → PR #2, merged to `main` (merge commit `bcaf59d`).
- **Step 11 — HRP + Black–Litterman (the two most-asked-about systematic-PM methods).**
  Two new construction modules in `quantica/portfolio/`, both consuming the existing
  `CovarianceEstimator` and pluggable into the walk-forward backtest + validity layer, with
  `HRPStrategy` / `BlackLittermanStrategy` added to `strategy.py`. **Scope discipline held**:
  the construction *algorithms* are hand-implemented (the demonstrable skill); only the
  clustering plumbing is leaned on (`scipy.cluster.hierarchy`). **HRP** (`hrp.py`,
  `hrp_weights` + `quasi_diagonal_order`): the three López de Prado stages — correlation-
  distance tree linkage (scipy), quasi-diagonalisation by leaf order, recursive bisection
  splitting risk inversely to cluster variance — **never inverts the covariance**.
  Validated (`test_hrp.py`, 6): weights sum to 1 / long-only; two-asset case == inverse-
  variance closed form; equal-variance == equal weight; planted cluster blocks recovered;
  **the headline OOS-robustness tie-back — on an n/T≈0.94 universe HRP realises <0.5× the
  min-variance OOS vol with ~20× less leverage** (never inverts vs the error maximiser).
  **Black–Litterman** (`black_litterman.py`, `implied_equilibrium_returns` + `black_litterman`
  → `BlackLittermanResult`): reverse-optimise benchmark weights to equilibrium π=δΣw_mkt,
  He–Litterman default Ω=diag(PτΣPᵀ), the master formula → posterior (μ_BL, Σ_BL) → MV.
  Validated (`test_black_litterman.py`, 5): **reverse-opt round-trips to 1.8e-15**; **no
  views → posterior == equilibrium** (clean known-truth); a confident view moves the
  posterior toward it; **the headline stability contrast — a 1% return-estimate shock swings
  naive unconstrained MV ~7× more than BL** (BL shrinks toward equilibrium). Reports
  `scripts/hrp_robustness_report.py` (FF 49-industry: sample min-var 28.4% vs HRP 12.7% vs
  LW 11.1% OOS, no inversion; + net-of-cost backtest) and `scripts/black_litterman_report.py`
  (7× stability contrast; + net-of-cost backtest) → embedded in README. **Honest findings:**
  (i) on the constrained long-only backtest HRP/BL land in a similar Sharpe band to the
  others — the industry premium dominates and the long-only cap already regularises (the
  Jagannathan–Ma effect), so BL's advantage is specifically the *unconstrained* case; (ii)
  reported net-of-cost. Gate green: 889 tests (11 new), ruff + mypy + interrogate(100%) clean.
  Delivered on branch `feat/hrp-blacklitterman` (PR, per the apps/PDE-Greeks workflow).
- **Step 12 — Autocallable structured note (composing path / barrier / stochastic-vol
  machinery into a traded product).** New `AutocallableNote` instrument (`instruments.py`,
  a frozen dataclass — a note, not a `VanillaOption`: observation schedule, autocall
  barrier, accrued coupon, downside barrier, all as fractions of the initial fixing) +
  `AutocallableMonteCarloEngine` (`engines/autocallable.py`) pricing it by Monte Carlo
  under **Black–Scholes, Heston and Merton** (`estimate` → `AutocallableResult`: price, SE,
  per-date first-autocall probabilities, survival & loss probabilities). **Scope discipline
  held — the note payoff is the only new logic.** Since the Heston/Merton engines are
  transform-based (FFT/closed-form) and cannot price path-dependent products, two path
  simulators were added to `engines/_paths.py` alongside the reused `GBMPathSimulator`:
  `MertonPathSimulator` (GBM diffusion + exact compound-Poisson jump per step, compensated
  drift) and `HestonPathSimulator` (full-truncation Euler on the CIR variance, `n_substeps`
  sub-stepping). **Both anchored to the existing validated pricers** — the composition claim
  made rigorous. Discrete monitoring is *genuinely* discrete (contractual dates), so — unlike
  the continuous barrier — there is no continuous-limit bias to correct (exact BS/Merton
  marginals; only Euler bias under Heston, set by `heston_substeps`). Validated
  (`tests/pricing/engines/test_autocallable.py`, 10 tests): **Merton MC == closed form** and
  **Heston MC == FFT** for a European call (within ~4 SE, the simulator anchors); **payoff
  wiring pinned exactly** — a single-observation note == cash-or-nothing digitals +
  asset-or-nothing put in closed form under BS; structural limits (autocall→0 collapses to a
  one-period coupon-bond cashflow to machine precision; full protection → zero loss, price ≥
  principal PV; autocall+survival probabilities partition to 1 within 1e-12); **the headline —
  flat vol matched to Heston's ATM vol overprices the note by ~0.85% of notional and
  understates P(loss) 3.8%→4.9%** (the note is short the down-and-in put; steep negative skew
  makes it dearer), asserted at >8 combined SE; reproducibility (same seed bit-identical,
  seeds agree within SE). Report `scripts/autocallable_smile_report.py` (BS-vs-Heston/Merton
  mispricing table + Heston autocall-probability-by-date breakdown) → embedded in README.
  **Honest finding:** the Merton (jump) smile is roughly symmetric in the wings, so its net
  mispricing is small and opposite-signed — *skew*, not tail-fatness, is what an autocallable
  is structurally short, which is why the diffusive-skew (Heston) result is the clean, material
  one. Gate green: 899 tests (10 new), ruff + mypy + interrogate(100%) clean. Delivered on
  branch `feat/autocallable` (PR #4, merged to `main` via merge commit `dc6a574`).
- **Step 13 — Statistical (PCA / RMT) factor model — completes the observable-vs-statistical
  pair.** New `quantica/factor/statistical.py`. **Scope discipline held**: the
  eigendecomposition/SVD leans on `numpy.linalg`/`scipy.linalg`; the demonstrable skill is
  the factor-model construction, the component-selection reasoning, and the validation.
  **Shared-base refactor (CLAUDE.md §2, second consumer):** extracted `LinearFactorModel`
  (the Σ=BFBᵀ+D assembly + risk decomposition) from `FactorRiskModel`; both the observable
  model and the new `StatisticalFactorModel` inherit it (observable model behaviour
  unchanged — 36 factor tests still green). **`StatisticalFactorModel.fit`** does
  correlation-PCA: standardise → eigendecompose the correlation matrix (≡ SVD of the
  standardised returns) → keep `k` PCs → `B = diag(s)·V_k·√Λ_k`, `F = I_k`,
  `D = diag(s²·(1−communality))`, so `Σ = BBᵀ + D` **preserves the sample variances exactly**
  on the diagonal and only approximates the off-diagonal. **Component selection as a real
  modelling decision** — three rules: `variance_explained_rank`, `scree_elbow_rank` (geometric
  knee), and the headline **`marchenko_pastur_rank`** (RMT: count eigenvalues above
  `λ₊ = σ²(1+√(n/T))²`; optional single-pass bulk-variance refit for a dominant market mode,
  default off — the plain σ²=1 cutoff is stable/textbook). `subspace_similarity` (cos of the
  largest principal angle, via `scipy.linalg.subspace_angles`) checks span recovery.
  **`StatisticalFactorCovariance`** is a `CovarianceEstimator` (needs *no* observable factors)
  so it plugs into the stage-2 OOS comparison. Validated (`tests/factor/test_statistical.py`,
  22 tests): **known-truth — MP recovers the exact planted factor count (3/3 across seeds) and
  the loadings span the true subspace (similarity > 0.99); pure noise → 0 factors** (headline);
  anchors (Σ symmetric PSD; EVR sums to 1; diag == sample variances exactly; k=n reproduces the
  sample covariance; **eigh == independent SVD**); selection-rule behaviour (variance monotone,
  scree elbow on a two-block spectrum, MP edge formula; the bulk refit recovers weak factors
  σ²=1 misses under a dominant market); **tie-back — the PCA covariance beats sample OOS and on
  known-truth min-var loss, competing with the observable factor model.** Report
  `scripts/statistical_factor_report.py`: synthetic recovery (no network) + real 49-industry
  scree/RMT cutoff + statistical-vs-observable comparison. **Honest findings:** (i) on real
  data PC1 carries ~57% of variance (the market) and correlates **0.96** with observable
  Mkt-RF — PCA rediscovers the market; (ii) the *statistical* 4-factor model (11.3% OOS vol,
  = Ledoit–Wolf) **edges the *observable* 4-factor model** (12.3%) — the 4 FF factors don't
  fully span industry risk, while PCA targets the covariance directly; the trade-off is
  interpretability. Gate green: 921 tests (22 new), ruff + mypy + interrogate(100%) clean.
  Delivered on branch `feat/statistical-factors` as **PR #5 — merged to `main` via merge
  commit `f3187b8`.**
- **Step 14 — Statistical-arbitrage track opened: cointegration + spread foundation.** New
  top-level `quantica/statarb/` package — the signal-research stage the portfolio pillar was
  missing (construction/backtest/validity existed, but the *signal* was taken as given).
  This step ships the **cointegration + spread** foundation only (Kalman hedge ratio +
  strategy/backtest are later steps). **Scope discipline held**: `statsmodels` for the OLS /
  ADF primitives; the cointegration *logic* and OU estimation are hand-implemented — the
  demonstrable skill. Modules: `cointegration.py` — **`engle_granger`** (two-step residual
  test; the subtlety a naive version gets wrong: an *estimated* residual needs the
  **MacKinnon cointegration** critical values, not standard ADF — anchored to statsmodels
  `coint` to ~1e-8 on stat *and* p-value) and **`johansen`** (reduced-rank eigenvalue
  computation implemented from the moment matrices — matches `coint_johansen` eigenvalues /
  trace / max-eig to ~1e-8; embedded Osterwald–Lenum critical-value tables for det_order
  ∈ {-1,0,1}, n-r ≤ 12, guarded against statsmodels' own); `spread.py` — **`estimate_ou_process`**
  (exact OU↔AR(1) discretisation → κ, μ, σ, and **half-life = ln2/κ**); `data.py` —
  cointegrated-pair / spurious-random-walk / known-parameter-OU generators. Validated
  (`tests/statarb/`, 16 tests): **headline known-truth — both tests detect a genuinely
  cointegrated pair AND reject independent random walks (the spurious case that sinks naive
  pairs trading)**; **validate-the-validator size/power — EG well-sized (~6%), Johansen trace
  over-rejects (~14%, documented finite-sample bias), both ~100% power**; statsmodels anchors
  (EG stat+p, Johansen eig/trace/maxeig, crit-value tables); Johansen worked example (3 series,
  2 common trends → rank 1); OU recovers planted κ/μ/σ/half-life; a random walk gives an
  untradeable (huge) half-life. Report `scripts/statarb_cointegration_report.py`: known-truth
  detect/reject + size/power (no network) and a **real FF-industry pair — Soda vs Meals**
  (cumulative log-price indices), both tests agree (EG p=0.0004, Johansen rank 1), **5.5-month
  half-life**; honest aside that borderline pairs (Health–MedEq, Aero–Defense) clear EG but
  fail Johansen (why you run both). Gate green: 937 tests (16 new), ruff + mypy +
  interrogate(100%) clean. Delivered on branch `feat/statarb-cointegration` as **PR #6 —
  merged to `main` via merge commit `ab64e9a`.**
- **Step 15 — Statistical-arbitrage step 2: Kalman dynamic hedge ratio.** New
  `quantica/statarb/kalman.py`. **Scope discipline held**: the Kalman predict/update recursion
  and the state-space formulation are hand-implemented in **numpy only** (no filtering library)
  — that IS the demonstrable skill. **Motivation**: the static cointegrating coefficient (step
  1) assumes a constant hedge ratio, but real relationships drift; the filter estimates a
  *time-varying* hedge ratio as a latent random-walk state, updated as prices arrive.
  **`kalman_hedge_ratio(y, x, *, process_var, obs_var, fit_intercept=True, ...)`** → the pair
  as a linear state-space model (state = [hedge ratio, intercept] random walk; obs
  `y_t = [x_t,1]·β_t + ε_t`), running the standard predict/update loop under a diffuse prior.
  Returns `KalmanHedgeResult`: filtered hedge-ratio path, intercept path, the **dynamic spread**
  (one-step-ahead innovations), innovation variances, and the hedge-ratio uncertainty
  (`hedge_ratio_std`). **The tuning knob is exposed, not hard-coded**: `process_var`/`obs_var`
  — their ratio controls adaptation speed (documented; larger adapts faster, →0 reduces to
  RLS/OLS). New data generator `generate_time_varying_pair` (drift/step true ratio). Validated
  (`tests/statarb/test_kalman.py`, 6 tests): **headline known-truth — the filter tracks a
  drifting true ratio (RMSE 0.065 vs static OLS 0.809, ~13×) within its uncertainty band
  (100% ±3σ coverage), and recovers a step change**; **anchor — process_var→0 on a constant
  ratio converges to the OLS estimate** (β and intercept to ~1e-4, the RLS limit); **innovations
  are white** when well-specified (|lag-1 acf| < 0.1); the tuning knob adapts faster with larger
  process_var; input validation. Report `scripts/statarb_kalman_report.py`: known-truth tracking
  table (no network) + **real Soda vs Meals** — static hedge 0.85 vs Kalman drifting **0.59–1.80**,
  and the **dynamic spread mean-reverts faster (4.8 vs 5.5-month half-life)** because the drift is
  filtered into the state. Gate green: 943 tests (6 new), ruff + mypy + interrogate(100%) clean.
  Delivered on branch `feat/statarb-kalman` as **PR #7 — merged to `main` via merge commit
  `8171d64`.**
- **Step 16 — Statistical-arbitrage step 3 (final): pairs strategy + overfitting-aware backtest
  — the arc closes.** New `quantica/statarb/strategy.py`. **The tie-back is the deliverable**:
  the cointegration-derived, Kalman-hedged spread becomes a trading strategy, backtested
  walk-forward net of costs and **judged by the portfolio pillar's DSR/PBO validity layer**.
  Stat-arb is the strategy class most prone to overfitting (mining many pairs finds spurious
  winners), so the marriage is: **cointegration guards the signal, DSR/PBO guard the backtest.**
  **Scope discipline held**: reuses `ProportionalCosts`, the no-lookahead window machinery, and
  the whole `deflated_sharpe_ratio_from_trials` / `probability_of_backtest_overfitting` /
  `probabilistic_sharpe_ratio` layer from `quantica/portfolio/`; the new part is the strategy
  logic (signal → positions). **`pairs_backtest(y, x, config, *, method, train_window)`**: a
  z-score mean-reversion rule (`PairsStrategyConfig`: entry/exit/stop thresholds, cost) on the
  level spread `y − β·x` — `static` holds β fixed (EG on train), `kalman` lets it drift (causal
  filtered estimate); event-driven positions, dollar-neutral P&L `posₜ₋₁·(Δy − βₜ₋₁·Δx)`, costs
  on turnover; returns net/gross series + trade stats (round-trips, holding period, hit rate).
  `pairs_return_matrix` stacks many pairs' OOS returns for the DSR/PBO screen. **Note**: the
  pairs backtest is deliberately event-driven, so it does *not* use the portfolio
  weights-rebalance `walk_forward_backtest` engine directly (that holds weights over a
  schedule) — it reuses the cost model + validity layer, which operate on the return series.
  Validated (`tests/statarb/test_strategy.py`, 10 tests): **headline — mining 276 spurious
  (random-walk) pairs, the best in-sample ann. Sharpe ~1.5 looks tradeable but DSR is NOT
  significant + PBO ~0.48, while a genuine cointegrated pair (1 trial) clears PSR>0.95**;
  profitable on a real cointegrated pair (both methods); spurious single pairs significant only
  ~nominally; **no-lookahead pinned** (corrupting the future leaves earlier OOS returns
  bit-identical); costs reconcile (gross−net==total_cost to 1e-12); determinism; holding period
  a small multiple of the OU half-life; Kalman beats static on a drifting-β pair. Report
  `scripts/statarb_strategy_report.py`: the known-truth marriage + **honest real-data negative
  result** — best economically-motivated pair (Soda–Meals) only +0.24 ann. Sharpe net of 10bps
  and PSR 0.86 (not significant); mining all **1176** real industry pairs the best manages 0.63,
  not DSR-significant, PBO 61%, median negative. **Cointegration is necessary but not
  sufficient; the validity layer correctly declines to certify a non-edge — reported straight.**
  Gate green: 953 tests (10 new), ruff + mypy + interrogate(100%) clean. Delivered on branch
  `feat/statarb-strategy` as **PR #8 — merged to `main` via merge commit `fb45fd6`.**
- **Step 17 — Rates / fixed-income pillar opened: yield-curve construction.** New top-level
  `quantica/rates/` package — the **first non-equity asset class** in the repo. This step is
  curve construction only (short-rate models + products are later). **Scope discipline held**:
  the bootstrap and all interpolation schemes are hand-implemented; `scipy` is used only for the
  1-D root solve the swap pillar needs. Modules: `interpolation.py` — hand-rolled `Linear`,
  `NaturalCubic` (tridiagonal/Thomas solve) and `MonotoneCubic` (Fritsch–Carlson/PCHIP) schemes,
  each exposing value **and derivative** (the forward is a curve derivative); `curve.py` —
  `DiscountCurve` (discount factors, zero rates, simple + instantaneous forwards) with a
  `CurveInterpolation` strategy choosing *what* is interpolated (zeros vs log-discounts) and
  *how*; `instruments.py` — `Deposit` (closed-form pillar) + par `Swap`; `bootstrap.py` —
  sequential bootstrap with **iterative refinement** (non-local cubic interpolation breaks
  earlier pars when later pillars are added, so sweep to convergence). Validated
  (`tests/rates/`, 42 tests + 2 benchmark): **headline self-consistency — the curve reprices
  every input to par to ~1e-13 for all four schemes** (the known-truth bootstrap proof);
  hand-computed deposit+swap; interpolation anchors — Linear==`numpy.interp`,
  NaturalCubic==`scipy` natural CubicSpline, MonotoneCubic==`scipy` PCHIP (value+derivative);
  **the headline — interpolation changes forwards** (same inputs, all repriced, forwards diverge
  ~36 bps) and the **shape-preservation artifact** (cubic schemes go to negative forwards under
  a mild stress while log-linear stays positive; even *monotone zeros ≠ positive forwards* —
  Hagan–West); arbitrage sanity (DFs positive & decreasing, forwards finite); QuantLib benchmark
  (`-m benchmark`): log-linear vs `ql.DiscountCurve` and linear vs `ql.ZeroCurve` **exact to
  1e-13** with aligned time metrics. Report `scripts/rates_curve_report.py` (no network):
  bootstrap + reprice-to-par + the forward-divergence and negative-forward tables → embedded in
  README. Gate green: 995 tests (+42; +2 benchmark), ruff + mypy + interrogate(100%) clean.
  Delivered on branch `feat/rates-curve` as **PR #9 — open, CI-green (py3.11, py3.12, benchmark,
  docs all pass), awaiting review** (not yet merged; the merge is left to the author). **CI
  note:** the test jobs first went red not from the rates code but because CI floats
  `ruff>=0.6` and picked up ruff 0.16.0, which changed `docstring-code-format` output on
  *pre-existing* docstrings; fixed reproducibly by pinning `ruff<0.16` (see the standing
  follow-up in "Next") rather than churning unrelated files. **PR #9 merged to `main` via merge
  commit `d8b5564`** (and the ruff pin turned `main` green again — it had been red at `fb45fd6`).
- **Step 18 — Rates pillar step 2: one-factor short-rate models (Vasicek / CIR / Hull–White).**
  New `quantica/rates/short_rate.py` + `calibration.py`, building on the step-1 curve. **Scope
  discipline held**: the models, their analytic affine bond formulas, the exact-transition
  simulation, and the calibration are hand-implemented; `scipy.optimize` is used only for the
  calibration least-squares. Three models behind a `ShortRateModel` ABC, all affine
  (`P(t,T)=A·exp(-B·r)`): **`Vasicek`** (Gaussian OU, allows negative rates), **`CIR`**
  (square-root, non-negative under Feller `2ab≥σ²` surfaced via `feller_satisfied` — the same
  process as Heston's variance), **`HullWhite`** (time-dependent drift fitted to the curve via
  `from_curve`, using only the curve's `f(0,t)` — no explicit θ(t)/f' needed). Each exposes the
  analytic `zero_coupon_bond`/`discount_bond` and **exact-transition** `simulate` (Gaussian for
  Vasicek/HW, non-central χ² for CIR — no Euler bias), plus `monte_carlo_discount` for
  E[exp(-∫r)]. **Calibration** (`calibrate_vasicek`/`calibrate_cir`) fits `(a,b,σ,r0)` to the
  curve zero rates by least squares; HW needs none (exact by construction). Validated
  (`tests/rates/`, +21 incl. +2 benchmark): **headline exact-fit-vs-best-fit — HW reprices the
  curve to ~1e-16 while Vasicek/CIR leave a ~4 bps residual**; **known-truth — a Vasicek-generated
  curve is recovered by Vasicek calibration to <1e-6**; **analytic-vs-MC cross-check within SE for
  all three** (exact-transition sim); Vasicek exact-marginal (transition mean/var); ZCB limits
  (`P(T,T)=1`; σ→0 deterministic discount); CIR Feller flag + violation lets the rate touch zero;
  Vasicek goes negative / CIR does not; **QuantLib benchmark — Vasicek & CIR bond prices match
  `ql.Vasicek`/`ql.CoxIngersollRoss` to 1e-13** (`-m benchmark`). Report
  `scripts/rates_short_rate_report.py` (no network): the exact-fit-vs-residual table + the
  analytic-vs-MC table → embedded in README. Honest caveat surfaced: the *curve* barely identifies
  σ (enters only via a small convexity term) — vol needs caps/swaptions (next step). Gate green:
  1012 tests (+17; +2 benchmark), ruff + mypy + interrogate(100%) clean. Delivered on branch
  `feat/rates-short-rate` as **PR #10 — open, CI-green (py3.11, py3.12, benchmark, docs all
  pass), awaiting review** (not yet merged; the merge is left to the author).

- **Step 19 — Rates pillar step 3: interest-rate products (swaps, caps/floors, swaptions).**
  New `quantica/rates/products.py` + `hull_white_options.py`, closing the pillar
  **curve → short-rate models → products**. PR #10 merged first (`b99b4d6`; main synced, branch
  deleted). **Scope discipline held**: reuses the step-1 curve for discounting/forwards and the
  step-2 `HullWhite` for the vol-dependent pricing; `scipy` only for the Jamshidian root
  (`brentq`), the vol calibration (`least_squares`), and Black implied-vol inversion.
  **Linear:** `par_swap_rate` / `swap_value` price a vanilla swap curve-only — struck at par it
  values to ~0 (tie-back to the bootstrap), and a curve-input maturity's par rate reproduces its
  swap quote. **Optionality, two ways:** `Caplet`/`Cap` and `Swaption` priced with market-standard
  **Black-76** (`black76`) *and* analytically under **Hull–White** — caplet as `(1+Kτ)` puts on
  the payment-date bond (`hull_white_bond_option`), swaption by the **Jamshidian** decomposition
  into per-cashflow bond options (payer→puts, receiver→calls). **Vol calibration:**
  `calibrate_hull_white_volatility` fits σ to option prices — **the headline that closes step 2's
  loose end**: HW reprices the curve for *any* σ (curve carries no vol info) yet a known σ is
  recovered from three cap prices to |error|~8e-11, and two σ's an order of magnitude apart price a
  5y cap 3.2× apart. Validated (`tests/rates/`, +31 incl. +1 benchmark): swap-reprices-to-par
  (curve tie-back); **HW analytic vs exact-transition MC within SE** for caplet/floorlet/swaption;
  **HW↔Black-76 consistency through a single implied vol** (caplet ⇒ 36.6%, swaption ⇒ 28.7%);
  vol-identification (σ pinned by caps, curve blind to σ); `cap−floor=swap` and
  `payer−receiver=annuity·(S−K)` put-call parities (vol-independent); Jamshidian/schedule
  validation; **Black-76 vs `ql.blackFormula` to 1e-14** (`-m benchmark`). Report
  `scripts/rates_products_report.py` (no network): swap par table + HW-vs-Black-vs-MC table +
  vol-identification table → embedded in README. Gate green: 1043 tests (+31; +1 benchmark),
  ruff + mypy + interrogate(100%) clean. Delivered on branch `feat/rates-products` as **PR #11 —
  merged `f430ac4`** (main synced, branch deleted). **Pillar IV COMPLETE.**

- **Step 20 — Pillar V opened: GARCH-family volatility + the forecast-evaluation layer.** New
  `quantica/timeseries/` (`models.py`, `evaluation.py`, `data.py`), a fifth pillar and a
  deliberate change of emphasis. **Scope discipline held**: the GARCH *estimation* is leaned on
  (`arch`, an existing dep) — `fit_volatility_model` / `rolling_forecast` are thin, typed wrappers
  around GARCH(1,1) / GJR / EGARCH with a rolling/expanding OOS one-step forecaster — and the
  hand-built **deliverable is the forecast-evaluation layer** the libraries don't ship:
  **`diebold_mariano`** (equal-predictive-accuracy test with a **HAC / Newey–West** long-run
  variance — the piece most implementations get wrong), proxy-robust **`qlike_loss`** (Patton's
  QLIKE in ranking-equivalent form, finite for a zero squared-return proxy) and **`mse_loss`**, and
  **`mincer_zarnowitz`** (efficiency regression, joint `a=0,b=1` Wald with HAC covariance). Real
  data is the daily S&P 500 series **bundled with `arch`** (5030 obs, 1999–2018 — no network).
  Validated (`tests/timeseries/`, +16): **headline validate-the-validator — DM has correct size
  only with HAC** (φ=0.5 equal-accuracy: naive rejects 25% vs nominal 5%, HAC 9%; iid: both ~5%;
  power retained), via a Monte Carlo over `simulate_loss_differential`; **known-truth** — `arch`
  recovers simulated GARCH/GJR params, and the true-variance *oracle* beats a constant forecast on
  QLIKE by DM≈−7; **anchors** — DM statistic vs a hand Newey–West computation (1e-12), MZ vs a
  direct statsmodels OLS+Wald (1e-12), QLIKE/MSE vs their formulas; leverage models win in-sample
  (BIC). Report `scripts/timeseries_garch_report.py` (no network): in-sample-fit table, the OOS
  QLIKE/MSE/DM verdict, and the size/power table → embedded in README, with **the honest finding
  that the in-sample-significant leverage term does not beat plain GARCH OOS** (GJR-vs-GARCH DM
  p=0.29). Config: added `ignore-overloaded-functions` to `[tool.interrogate]` (the `@overload`
  stubs on `simulate_garch` are type-only). Gate green: 1059 tests (+16), ruff + mypy +
  interrogate(100%) clean. Delivered on branch `feat/timeseries-garch` as **PR #12 — merged
  `7ce1dee`** (main synced, branch deleted). **Pillar V OPENED.**

- **Step 21 — Pillar V step 2: Markov regime-switching (Hamilton filter, Kim smoother, EM).** New
  `quantica/timeseries/regime.py` + a `simulate_markov_switching` in `data.py`. **Scope discipline
  held**: the inference machinery is **hand-implemented** (it is a clean, self-contained algorithm)
  — `hamilton_filter` (forward recursion → filtered probs + log-lik), `kim_smoother` (backward pass
  → smoothed probs), and `fit_markov_switching` (EM / Baum–Welch for the regime means, variances,
  transition matrix and initial distribution). The Gaussian M-step is **closed form** (weighted
  means/variances + transition counts), so no inner optimiser is needed at all — cleaner than the
  brief's scipy suggestion; only numpy linear algebra is leaned on. A **free initial distribution**
  π₀ (updated to smoothed[0] each M-step, rather than tying it to the current P's stationary dist)
  makes the EM log-likelihood exactly non-decreasing. Multiple random starts + regimes sorted by
  variance (calm=0, crisis=K−1) handle local optima and label switching; `MarkovSwitchingResult`
  exposes filtered/smoothed probs, `most_likely_states`, `expected_durations`, stationary dist.
  Validated (`tests/timeseries/`, +9): **headline known-truth state recovery** — a planted 2-state
  process is recovered (variances/transition) with **~95% hidden-state classification**; **anchor**
  — filter/smoother/log-lik match statsmodels' `MarkovRegression` to ~1e-15 at identical params;
  **EM sanity** — log-likelihood monotone non-decreasing (asserted); label-switching resolved
  (start-independent variance order); valid probability distributions; durations = 1/(1−P_kk).
  Report `scripts/timeseries_regime_report.py` (no network — bundled `arch` S&P 500): known-truth
  recovery table + **real-data regime ID where the crisis state hits 0.84 in 2008, ~0 in 2006/2017**
  (calm ~11% vol / crisis ~29% vol, both persistent) → embedded in README, with the honest
  identification-fragility caveat. Gate green: 1068 tests (+9), ruff + mypy + interrogate(100%)
  clean. Delivered on branch `feat/timeseries-regime` as **PR #13 — merged `b1d2348`** (main synced,
  branch deleted).

- **Step 22 — Pillar V step 3: multivariate time series (VECM + DCC-GARCH), econometrics arc closed.**
  New `quantica/timeseries/vecm.py` + `dcc.py`, and `simulate_vecm`/`simulate_dcc` in `data.py`.
  **Scope discipline held**: the estimation logic is hand-implemented; statsmodels/numpy are the
  plumbing/anchor. **VECM** — the multivariate generalisation of the stat-arb pillar's pairwise
  cointegration: rank via the existing `johansen` (`select_cointegration_rank`), then a hand-written
  Johansen **reduced-rank regression** (concentrate out lagged diffs → moment matrices → eigenproblem
  → Phillips-normalised β, α = S01 β (β'S11β)⁻¹, short-run Γ + constant by OLS). **DCC-GARCH** —
  univariate GARCH per asset (reusing `fit_volatility_model`) → standardised residuals → Engle's
  dynamic-correlation recursion `Q_t=(1−a−b)Q̄+a z z'+b Q_{t-1}` with (a,b) by quasi-MLE (`scipy`
  Nelder–Mead), giving a time-varying `H_t=D_t R_t D_t` and a one-step-ahead covariance forecast.
  **The cross-pillar tie-back**: `DccCovariance` wraps that forecast as a factor-pillar
  `CovarianceEstimator`, so DCC feeds the *existing* stage-2 OOS comparison harness / min-variance
  machinery directly. Validated (`tests/timeseries/`, +11): **known-truth VECM recovery** (rank,
  β, α, Π), **α/β vs statsmodels VECM to 1e-8**, **n=2 reduces to the Engle–Granger hedge ratio**;
  **known-truth DCC** (a,b + correlation-path tracking, path-corr ~1.0), **positive-definiteness of
  every H_t asserted**, **CCC reduction** (a=b=0 ⇒ constant correlation), and the **tie-back runs
  through `compare_estimators`**. Report `scripts/timeseries_multivariate_report.py` (no network —
  committed FF sample): VECM recovery, DCC correlation, and the DCC-vs-static OOS table → embedded in
  README. **Honest finding reported straight**: on the monthly FF universe DCC does *not* beat
  Ledoit–Wolf shrinkage OOS — the extra parameters' estimation noise eats the benefit at small n/T
  (the factor-stage-2 estimation-error lesson); the *coherence* (one pillar's output = another's
  input) is the deliverable. Gate green: 1079 tests (+11), ruff + mypy + interrogate(100%) clean.
  Delivered on branch `feat/timeseries-multivariate` as **PR #14 — merged `3bfef2c`** (branch first
  updated by merging `main` in, to bring in the fEGarch port docs `5c9b614`; CI re-confirmed green;
  main synced, branch deleted). **Pillar V COMPLETE** (GARCH + forecast evaluation → regime-switching
  → multivariate).

- **Step 23 — fEGarch clean-room port, Phase 0: conditional distributions + QMLE engine.** New
  `quantica/timeseries/fegarch/` (`distributions.py`, `qmle.py`, `__init__.py`) — the port's home and
  the two foundations every later model reuses. **Clean-room guardrails held (CLAUDE.md §12):** no
  `fEGarch` source consulted; implemented purely from the reference-manual equations (in `docs/`) and
  standard published forms. **Distributions** — the eight fEGarch innovation distributions **each
  standardized to mean 0 / variance 1** (the QMLE convention): `norm`, `std` (standardized Student-t),
  `ged` (Nelson-1991 standardized GED; documented that scipy `gennorm`'s β = the GED shape ν, ν=2⇒
  normal), `ald` (average Laplace), and the four Fernández–Steel skewed variants `snorm`/`sstd`/`sged`/
  `sald` (density split + Lambert–Laurent mean-0/variance-1 re-standardization), each with
  `pdf`/`cdf`/`ppf` and a seeded inverse-CDF sampler; registry + `get_distribution`. **QMLE engine** —
  generic `quasi_max_likelihood(returns, variance_recursion, distribution, …)` maximizing
  `Σ[−ln σ_t + ln f_z(ε_t/σ_t)]` conditioned on presample values (documented convention:
  `initial_variance` = sample variance), scipy L-BFGS-B optimization with bounds, **vcov/SE from a
  numerical Hessian**; `QMLEResult`. Validated (`tests/timeseries/fegarch/`, +54 checkable now,
  **+11 skipped fEGarch-fixture stubs**): every density integrates to 1 / mean 0 / variance 1
  (numerical integration); `cdf`↔`ppf` round-trips; seeded sampler moments match + deterministic;
  **each skew reduces exactly to its symmetric base at ξ=1** (known-truth anchor) and genuinely skews
  otherwise; QMLE **recovers planted GARCH(1,1) params** + **log-likelihood matches a hand
  computation** + sane Hessian SEs. **Two `# RECONCILE` flags** (documented defaults behind a stable
  API): the exact ALD form (standardized Laplace default) and the exact Fernández–Steel normalization
  constants — to be locked against paper + fixture. **fEGarch-agreement checks deferred as
  clearly-named skipped stubs** so nothing silently passes as "matches fEGarch". README "fEGarch
  port — Phase 0" subsection under Pillar V; API reference rebuilt (docstring gate 100%). Gate green:
  1133 tests (+54; +11 skipped), ruff + mypy + interrogate(100%) clean. Delivered on branch
  `feat/fegarch-phase0`; the fixture reconciliation followed (steps 24–25) and the whole branch
  **merged to `main` as PR #15 (`89ff4e2`)**.

- **Step 24 — fEGarch output-fixture pipeline stood up (on the `feat/fegarch-phase0` branch).**
  `tests/fixtures/fegarch/generate_fixtures.R` — a deterministic R script that **runs fEGarch's
  PUBLIC functions and records their numeric OUTPUT only** (clean-room boundary held: no fEGarch
  source read/opened; the script calls public samplers/fitters/accessors). Uses **fEGarch 1.0.6 on
  R 4.6.1** (both recorded in the manifest); R is **NOT** added to CI — fixtures are generated once
  and committed, and the Python suite stays R-free. **Generated + committed fixtures:**
  (a) **distribution fixtures** — `distribution_moments.csv` + `distribution_quantiles.csv`: for 13
  parameter sets across the eight distributions (`norm`; `std` df∈{5,8}; `ged` shape∈{1,1.5,2};
  `ald` P∈{2,8}; and skewed `snorm`/`sstd`/`sged`/`sald`), 1,000,000 seeded samples each, recording
  empirical mean/variance/skewness/kurtosis and quantiles on a fixed 13-point probability grid.
  (b) **model-fit fixtures** — a committed **synthetic** GARCH(1,1) series `synthetic_returns.csv`
  (n=2500, seeded; **NOT** fEGarch's SP500 data, to avoid redistributing its GPL-3 dataset) fitted
  with fEGarch `garch(1,1)` and `egarch(1,1)` under `norm`, exporting params + log-likelihood + AIC/BIC
  (`fit_*_params.json`) and the conditional-SD series (`fit_*_sigma.csv`). `manifest.json` documents
  every fixture's exact settings/seeds/provenance and lists the pending later-phase fixtures.
  **Immediate findings the fixtures already give (before any Python wiring):** fEGarch's `ged`
  shape=2 is normal (kurtosis ≈ 3, matching our GED convention ✓); all eight distributions are
  standardized to mean 0 / variance 1 ✓; **fEGarch's `ald` at P=8 is near-normal (kurtosis ≈ 3.3),
  so our standardized-Laplace ALD default is wrong** (RECONCILE, needs the paper); and the fEGarch
  GARCH fit recovers the synthetic DGP (α≈0.083 vs 0.08, β≈0.897 vs 0.90). **Python gate unaffected
  (no Python changed): 54 passed / 11 skipped in the fEGarch tests, ruff + interrogate(100%) clean.**
  Next: wire these fixtures into the Python tests (fill the skipped `test_*_matches_fegarch_fixture`
  stubs within Monte-Carlo / exact tolerances) and resolve the ALD + Fernández–Steel RECONCILE flags.

- **Step 25 — fEGarch Phase 0 reconciliation + merge (PR #15 → `main` `89ff4e2`).** Locked the two
  RECONCILE flags against the committed fixtures, clean-room from the equations only (WP 2026-04
  App. C.1 + Fernández–Steel 1998; **no fEGarch source read**). **ALD rewritten** to the **scaled
  average-Laplace (Sargan)** density (Eqs. 31–33, 37): `AverageLaplace(P)` with `P` a fixed integer
  construction parameter (not estimated — fEGarch profiles `P` over a grid, Eq. 59 — so
  `param_names = ()`); logpdf via logsumexp, cdf via the regularized lower incomplete gamma, ppf by
  vectorized bisection, `abs_moment` a(K) via Eq. 37 — exact identities `a(0)=a(2)=1`,
  `a(4)=3+3/(P+1)` (P∈{1,2,8} → 4.5/4.0/3.3̄), matching fEGarch's `ald_P2`/`ald_P8` empirical kurtosis
  (decisively **not** the Laplace's 6). **Fernández–Steel verified, not rewritten** — the branch's
  `μ=M₁(ξ−1/ξ)`, `σ²=(1−M₁²)(ξ²+ξ⁻²)+2M₁²−1` equal App. C.1 Eqs. 39–40 (=Lambert–Laurent); `skew=ξ`
  directly, confirmed against the fixtures. **Wired the fixture-agreement tests** (removed the skips;
  `test_density_matches_fegarch_fixture` over the 13 fixture labels reading P/df/shape/skew from the
  fixture args; `test_ald_form_*`, `test_fernandez_steel_constants_*`) + added ALD moment-identity and
  FS ξ=1-neutral unit tests. **Validation is honest, not masked:** the distribution fixtures are
  1e6-draw MC estimates (fEGarch has no public d/p/q functions), realized quantile deviation ≤0.0153
  (atol 0.02), and **every asserted deviation is ≤2.8 sampling-SE** — genuine Monte-Carlo noise, not a
  systematic disagreement (verified by a z-score audit). `docs/fegarch-spec-notes.md` updated (ALD
  Sargan section; both flags RESOLVED); `.gitignore` excludes the `literature/` reference PDFs.
  Gate green on merged `main`: **1156 passed / 1 skipped** (the lone skip —
  `test_qmle_matches_fegarch_fixture` — is the Phase-1 hook), ruff + mypy + interrogate(100%) clean.
  **Phase 0 COMPLETE; Phase 1 (short-memory models) is the next build step.**

- **Step 26 — fEGarch Phase 1, part 1: GARCH(1,1) (branch `feat/fegarch-phase1`, PR #16, awaiting
  review — not merged).** Clean-room from the equations only (Bollerslev 1986 recursion; WP 2026-04
  App. C.3 conditioning; **no fEGarch source read**). New `quantica/timeseries/fegarch/garch.py`:
  `garch_recursion` (the σ²ₜ = ω + α·ε²ₜ₋₁ + β·σ²ₜ₋₁ variance path, a QMLE `VarianceRecursion`),
  `fit_garch` (constant-mean QMLE under any of the eight distributions, fit on internally rescaled
  returns — the MLE is scale-equivariant — for numerical conditioning of the small ω), `GarchFit`
  result, and `garch_sim` (seeded simulation with burn-in through the Phase-0 distribution layer).
  The engine was **extended, not rebuilt** — a backward-compatible `mean: bool = False` flag on
  `quasi_max_likelihood` puts a constant μ first among the variance params and standardizes
  `(rₜ−μ)/σₜ`. **Pre-sample convention nailed empirically against the σ-fixture:** `σ²₀ = ε²₀ =
  Var(r)` (unbiased, `ddof=1`) reproduces fEGarch's conditional-SD series to **~1e-17**; the biased
  `mean(ε²)` (~1e-4 rel) and unconditional `ω/(1−α−β)` (~1e-2 rel) do not; `presample=50` does not
  change the output. **Headline fixture match** (`test_garch11_norm_matches_fegarch_fixture`, live):
  `fit_garch(synthetic_returns, "norm")` reproduces fEGarch's fit — **params ≤3.4e-5 relative**
  (mu 8.2e-6, omega 3.4e-5, alpha 1.7e-5, beta 2.3e-6), **loglik 6.7e-9**, **AIC/BIC to 1e-7**, and
  the **full conditional-SD series to max 7.6e-6 relative** (these are exact fit fixtures — machine
  order, unlike the MC distribution fixtures). Plus known-truth recovery (planted α,β within a few
  SE), simulation invariants across all eight distributions, and an `arch` cross-check (persistence
  within 0.02, skipped where the local `numba`/`llvmlite` backend is app-control-blocked; CI runs
  it). The generic `test_qmle_matches_fegarch_fixture` skip is retired — the fit-match is now split
  per model in `test_garch.py`; `test_egarch11_matches_fegarch_fixture` stays skipped for Phase 2.
  `docs/fegarch-spec-notes.md` §3 records the recursion + the pre-sample reconciliation table.
  **GJR-GARCH / TGARCH / APARCH are the remaining Phase-1 models** (pending their fEGarch fit
  fixtures). Gate green (see the session note below for pass/skip counts).

- **Step 27 — fEGarch Phase 1, part 2: GJR/TGARCH/APARCH (branch `feat/fegarch-phase1`, PR #16,
  awaiting review — not merged).** First generated the fit fixtures by running `fEGarch`'s public
  `gjrgarch`/`tgarch`/`aparch` (data-first, confirmed via `args()` — no source read; committed as
  `fit_{gjrgarch,tgarch,aparch}11_norm_*`), then reimplemented clean-room from the original papers
  (Glosten-Jagannathan-Runkle 1993; Zakoïan 1994; Ding-Granger-Engle 1993). **Key reconciliation
  finding:** all three are the **single APARCH power recursion** `σ^δ = ω + φ₁(|ε|−γ₁ε)^δ + β₁σ^δ`
  at `δ = 2` (GJR — the `(|ε|−γε)²` kernel, *not* the Glosten indicator, which fails the fixture at
  `~1e-2`), `δ = 1` (TGARCH, a `σ`-recursion — its `ω~2.3e-4` vs GJR's `~3e-6` is the `σ`-vs-`σ²`
  unit fingerprint), and a **free estimated `δ≈2.41`** (APARCH, `fix_delta=NA`). New
  `quantica/timeseries/fegarch/asymmetric.py`: `gjr_recursion`/`tgarch_recursion`/`aparch_recursion`
  (all returning the variance the engine expects), `fit_gjr`/`fit_tgarch`/`fit_aparch` (constant-mean
  QMLE on the Phase-0 engine, scale-equivariant fit with `ω ~ scale^δ`, reusing `GarchFit`), and
  `gjr_sim`/`tgarch_sim`/`aparch_sim`. **Pre-sample (reconciled):** `σ₀^δ = Var(r,ddof=1)^{δ/2}`,
  `kernel₀ = E|ε|^δ = (1/n)Σ|ε|^δ`. Recursion **form is machine-exact** for all three (seeded from
  the fixture `σ₀`, `σ_{1:}` matches to `≤1e-15`). **Initial pre-sample:** `σ₀^δ = Var(r,ddof=1)^{δ/2}`,
  `kernel₀ = E|ε|^δ` — tight for GJR/TGARCH, but left APARCH's σ-series at `~7e-3` (a pre-sample-only
  residual; resolved in Step 28). Reduction anchors exact (γ₁=0 → GARCH; δ=2 → GJR). Known-truth
  recovery + sim invariants + a skip-safe `arch` GJR cross-check (conditional-vol corr >0.999, both
  detect leverage). **Phase 1 COMPLETE** (all four SM models). Gate green (see session note for
  counts).

- **Step 28 — close the APARCH σ₀ pre-sample gap (branch `feat/fegarch-phase1`, PR #16).** A
  read-only diagnostic (candidate-seed sweep across all four committed fixtures, no source read)
  proved the pre-sample seeding convention is **reconciled per recursion**: fEGarch seeds the
  news-impact `kernel₀` with the **variance-power** `Var(r,ddof=1)^{δ/2}` for the σ²/σ^δ recursions
  (GARCH/GJR/APARCH) and with the **first absolute sample moment** `mean|ε|` for TGARCH's `δ=1`
  σ-recursion — the two forms coincide at `δ=2` and **fork otherwise** (TGARCH and APARCH give
  opposite verdicts; each single form nails 3 of 4). Implemented as an explicit per-recursion seed
  choice (`_SEED_VARIANCE_POWER` / `_SEED_ABS_MOMENT`) in `asymmetric.py`. **Result:** APARCH σ-series
  `7.3e-3 → 9.8e-5` rel, loglik `6.4e-3 → 1.3e-5`, ω-rel `1.6e-2 → 1.4e-3` — now the **same tier** as
  GJR/TGARCH; GARCH/TGARCH unchanged; GJR moved `5.6e-8 → 2.0e-7` (the expected `ddof` effect from
  using the clean unbiased `Var₁`, far below tolerance). Corroborating evidence the pre-sample is
  genuinely per-model: a `ddof` split at `δ=2` (GARCH exact only with unbiased `Var₁`, GJR exact only
  with biased `Var₀`, `~2e-7`). **Epistemic status:** reconciliation against output to fixture
  tolerance — convention documented (`docs/fegarch-spec-notes.md` §4, "open reconcile item" language
  removed), source not consulted; it reproduces fEGarch's output rather than being a proven internal
  identity. `γ₁=0 → GARCH` reduction is now machine-exact (both seed `Var₁`).

- **Step 29 — fEGarch Phase 2, part 1: EGARCH(1,1) (branch `feat/fegarch-phase2`, PR #17, open —
  not merged).** Two-stage build: Stage 1 extracted the spec from the papers only (WP171 §2.1 +
  App. C.3, WP175, WP173, Nelson 1991; read via `pypdf` since `pymupdf`'s DLL is app-control-blocked
  — a local tooling install, not a repo dep) and reported it for review; Stage 2 built to the
  confirmed spec. New `quantica/timeseries/fegarch/egarch.py`: `egarch_recursion` (the Type-I
  log-variance path `ln σ²_t = ω + g(η_{t-1}) + ϕ₁ ln σ²_{t-1}`, returning the variance the engine
  expects), `fit_egarch` (constant-mean QMLE on the reused Phase-0 engine, reusing `GarchFit`), and
  `egarch_sim`. `g(η) = κη + γ(|η|−E|η|)` with **κ=asymmetry, γ=magnitude** (WP171/WP173 orientation;
  the fixture's κ<0/γ>0 signs confirm it — **not** WP175's letter-swap). Fits `ωσ` (=`omega_sig`,
  `E[ln σ²]`) directly and derives `ω = ωσ(1−ϕ₁)` internally. **Presample `ln σ²[0] = ω +
  ϕ₁·ln(Var(r,ddof=1))`** with zero news-impact history — reconstructs the whole σ-series to **~4e-17**
  (ddof=0 → ~2e-6). **E|η| seam:** sourced from the distribution layer's `abs_moment` (added to the
  `ConditionalDistribution` base, raising by default; norm → √(2/π)), passed in as a captured value,
  never hard-coded. **Realized fixture-match:** params ≤ **2.3e-5** rel, loglik **9e-8**, AIC/BIC
  **7e-11**, σ-series **1.8e-5** rel. Checks: κ=0 ⇒ symmetric `g` (machine-exact), known-truth
  recovery within a few SE, and the predicted **additive-`ωσ` scale behaviour** (`ωσ` shifts by
  `ln(c²)` under `r→cr`, μ scales, ϕ₁/κ/γ invariant — confirmed). **Deferred (documented):**
  skewed-EGARCH needs `abs_moment` on the FS-skew wrapper; jointly-estimated shape (std/ged) needs
  E|η| recomputed per-iteration. Docs: spec-notes §5, PROGRESS. Gate green (see session note).

- **Step 30 — fEGarch Phase 2, part 2: Log-GARCH(1,1) Type-II (branch `feat/fegarch-phase2`, PR #17
  alongside EGARCH — not merged).** Two-stage build (spec extraction → review → build). Generated the
  `fit_loggarch11_norm_*` fixture first (spec-first `loggarch_spec()` + `fEGarch()`, confirmed via
  `args()`; pars `{mu, omega_sig, phi1, psi1}` — the Type-II structure, no κ/γ). New
  `quantica/timeseries/fegarch/loggarch.py`: `loggarch_recursion` (the ARMA `ln σ²_t = ω +
  ϕ₁ ln σ²_{t-1} + (ψ₁+ϕ₁)ξ_{t-1}`, `ξ = ln η² − E[ln η²]`, returning the variance), `fit_loggarch`,
  `loggarch_sim`. **Key spec points (settled):** the news-impact loading is the **combined
  `(ψ₁+ϕ₁)`**; Type-II's `ψ` runs to lag `q` (not `q−1`), so (1,1) has a free `ψ₁`; no asymmetry
  (structurally symmetric). **New `mean_log_sq` distribution moment** (E[ln η²]; base raises,
  norm = `−γ_E−ln2 = −1.2703628`), fed via the same closure seam as EGARCH's E|η|; std/ged/skewed
  deferred (loggarch under non-norm raises). Presample `ln σ²[0] = ω + ϕ₁·ln(Var(r,ddof=1))`,
  ξ-history 0 → whole σ-series to ~9e-16. **Near-common-root ridge** (`ϕ₁=0.989 ≈ −ψ₁=0.954`): L-BFGS-B
  stalls, so the **engine gained a minimal backward-compatible `method`/`options` arg** (default
  L-BFGS-B unchanged) and Log-GARCH uses Nelder-Mead from a Log-GARCH-typical start (`ϕ₁=0.95,
  ψ₁=−0.9`) to land in fEGarch's basin. **fEGarch's fixture is a *local* (not global) optimum** — a
  different start finds a marginally higher-loglik point — so `ϕ₁`/`ψ₁` individually are weakly
  identified while σ/loglik/`(ψ₁+ϕ₁)` are pinned; **tolerances are structured by identification**
  (pinned quantities tight ~1e-5 EGARCH-tier, individual coeffs looser 5e-3, documented). **Realized
  match** (fEGarch-basin start): σ 5.8e-6 rel, loglik 2.3e-9, AIC/BIC 1.9e-12, `(ψ₁+ϕ₁)` 8.6e-7 rel,
  `ϕ₁`/`ψ₁` ~1e-7. Additive-`ωσ` scale behaviour confirmed. Docs: spec-notes §6, PROGRESS. Gate green
  (see session note).

- **Step 31 — fEGarch Phase 2, part 3: MEGARCH + MLog-GARCH via a generalized Type-I refactor
  (branch `feat/fegarch-phase2`, PR #17 — not merged). Phase 2 COMPLETE.** Two-stage build (spec
  extraction → review → build). Generated the `fit_{megarch,mloggarch}11_norm_*` fixtures first
  (spec-first `megarch_spec()`/`mloggarch_spec()` + `fEGarch()`, confirmed via `args()`; both report
  `{mu, omega_sig, phi1, kappa, gamma}` — EGARCH's Type-I structure). **Refactored `egarch.py` into a
  generalized Type-I engine:** `g(η) = κ{g_asy−E} + γ{g_mag−E}` with `g_asy`/`g_mag` the WP171
  Eqs. 7–9 forms parameterized by fixed constants `(M_asy,p_asy,M_mag,p_mag)` (not fitted). Instances:
  EGARCH `(0,1,0,1)` (`g_asy=η`, `g_mag=|η|`), MEGARCH `(1,0,0,1)` (`g_asy=ζ`, `g_mag=|η|`),
  MLog-GARCH `(1,0,1,0)` (`g_asy=ζ`, `g_mag=ln(|η|+1)`), where `ζ(η)=sgn(η)ln(|η|+1)` (John–Draper
  1980). `fit_egarch`/`fit_megarch`/`fit_mloggarch` + sims are thin wrappers over `_type1_variance`.
  **New `mean_log_modulus` distribution moment** (E[ln(|η|+1)]; base raises, norm numerical by
  quadrature ≈ 0.5348223), same closure seam; asymmetry centering **0 for symmetric** (skewed
  deferred). MEGARCH reuses `abs_moment` (no new moment); MLog-GARCH under non-norm raises.
  **EGARCH regression guard: bit-for-bit** — the `p=1` branch returns `|η|` exactly, so the
  `(0,1,0,1)` instance `np.array_equal`s the old hand-written recursion (asserted in a test) and the
  EGARCH fixture test is unchanged. **Both well-identified** (not a ridge): all params match tight
  (EGARCH-tier) — MEGARCH params ≤9e-5 rel / loglik 3.3e-8 / σ 1.6e-5 rel; MLog-GARCH ≤2.3e-5 rel /
  loglik 2.5e-8 / σ 1.3e-5 rel. **γ-magnitude tell** (parameterization guard): MEGARCH γ=0.1577
  (`|η|` magnitude ≈ EGARCH's), MLog-GARCH γ=0.2844 (log-modulus, ~1.8× — asserted `>0.22`, decisively
  not `|η|`'s ~0.16). Additive-`ωσ` scale behaviour confirmed. The generalized Type-I seam is what
  Phase 4's FI variants extend. Docs: spec-notes §7, PROGRESS. Gate green (see session note).

- **Step 32 — fEGarch Phase 3: fractional-differencing engine `(1−L)^d` (branch `feat/fegarch-phase3`,
  PR #18 → `main` `24cde7a`, MERGED).** Infrastructure for every Phase-4 long-memory model; an **internal
  filter, not a fitted model, so NO output fixture** — validation is analytic + cross-method (the
  numerical-validation skill), not fixture-matching. Clean-room from the binomial expansion + WP171
  App. C.3 (no fEGarch source). New `quantica/timeseries/fegarch/fracdiff.py`: `fracdiff_coeffs(d,
  length)` (the `b_0=1`, `b_i=b_{i-1}(i−1−d)/i = (−1)^i C(d,i)` coefficients via cumulative product)
  and `fracdiff(x, d, *, trunc, presample, method)` (the causal truncated filter, `direct` `O(nL)`
  and `fft` `O(n log n)` paths). **fEGarch truncation/presample policy (App. C.3, load-bearing —
  Phase 4 inherits it):** default `trunc = n−1`, pre-sample of the filtered quantity `= 0` for
  `t≤0`; stated explicitly in spec-notes §8. **Validation (all seeded, reproducible via
  `scripts/fracdiff_convergence.py`):** coefficients vs analytic `(−1)^i C(d,i)` ~1e-16; `d=0`
  identity / `d=1` first-difference exact; FFT-vs-direct cross-method ~1e-15; truncation error
  `‖y_L−y_full‖` decays monotonically with `L` (tail `|b_L|~L^{-d-1}`, exact at `L=n−1`); and
  `(1−L)^{-d}` white noise shows the hyperbolic long-memory ACF `ρ(k)~k^{2d-1}` (fitted slope loosely
  around `2d−1`, mid-lag ACF ~100× a white-noise control). Docs: spec-notes §8, PROGRESS. Gate green.
  **Phase 4 (long-memory FI models) is the next and final model-building step** — compose the model
  recursions with `(1−L)^d` under the App. C.3 convention: **FIGARCH / FIAPARCH / FITGARCH / FIGJR**
  extend the short-memory recursions (Phase 1); **FIEGARCH / FIMEGARCH / FIMLog-GARCH** extend the
  generalized Type-I `g`-transformation seam (Phase 2 §7); **FILog-GARCH** is Type-II and inherits
  Log-GARCH's near-common-root ridge.

- **Step 33 — fEGarch Phase 4, first long-memory model: FIEGARCH(1,d,1) (branch `feat/fegarch-phase4`,
  PR #19, NOT merged).** The first fractionally-integrated model, built purely by **composition** of
  existing engines — clean-room from WP171 §2.1 Eqs. 4–6 + App. C.3 Eq. 50 (no fEGarch source),
  validated against the new committed fixture `fit_fiegarch11_norm_*`. New
  `quantica/timeseries/fegarch/fiegarch.py`: `theta_coefficients(phi1, d, length)` (the θ(B) =
  (1−φ₁B)⁻¹(1−B)^{−d} coefficients — geometric φ⁻¹ series FFT-convolved with the Phase-3
  `fracdiff_coeffs(−d)` fractional-*integration* coefficients, θ_0=1), `fiegarch_recursion`
  (truncated MA(∞) `ln σ²_t = ωσ + Σ θ_i g(η_{t−1−i})` reusing the Phase-2 `type1_news_impact` at
  `EGARCH_CONSTANTS`), `fit_fiegarch` (scale-equivariant QMLE on the Phase-0 engine, param vector
  `(mu, omega_sig, phi1, kappa, gamma, d)`, `d` bound `(1e-6, 0.9999)` — **not** clamped at 0.5), and
  `fiegarch_sim` (`O(n log n)`, one FFT convolution). **Reuse seam added to `egarch.py`:** public
  `type1_news_impact` + `EGARCH/MEGARCH/MLOGGARCH_CONSTANTS`, with `_type1_variance`/`_sim_type1`
  refactored to call it (Phase-2 regression bit-identical, 27 tests pass). **The one divergence from
  EGARCH (fixture-pinned):** MA-form presample — intercept `ωσ` directly (not AR-form `ωσ(1−φ₁)`), no
  `ln Var` seed, so `σ_0 = exp(ωσ/2)` exactly. **Fixture match (EGARCH tier):** all six params to rel
  `≤3.4e-4` (`d` to `2.8e-5`), loglik `7e-7`, AIC/BIC `6e-10`, σ-series `1.8e-6` (rel `6.3e-5`);
  recursion-at-fixture-params reproduces σ to `1.4e-16`. **Checks (`test_fiegarch.py`, 11 tests):**
  fixture match, recursion reconstruction, `σ_0=exp(ωσ/2)` presample tell, **d→0 reduction** to
  EGARCH's geometric `θ_i=φ₁^i` (~1e-16), exact recursion-level scale-equivariance, known-truth
  recovery incl. `d`, sim invariants + edge cases; the fitted `d=0.744` (upper regime) with `φ₁=0.39`
  confirms the persistence reparameterizes into the θ tail. Docs: spec-notes §9, PROGRESS. Gate green.
  **Next Phase-4 models** reuse this pattern: FIMEGARCH / FIMLog-GARCH swap the Type-I constant-set;
  FIGARCH / FIAPARCH / FITGARCH / FIGJR compose `(1−L)^d` with the SM recursions; FILog-GARCH is
  Type-II.

- **Step 34 — fEGarch Phase 4, FIMEGARCH + FIMLog-GARCH(1,d,1) (branch `feat/fegarch-phase4`, PR #19,
  NOT merged).** The next two Phase-4 long-memory models — the fractionally-integrated MEGARCH and
  MLog-GARCH, built as **thin wrappers** over FIEGARCH's machinery (the *exact* long-memory analogue
  of the Phase-2 §7 EGARCH→MEGARCH/MLog-GARCH relationship). Clean-room from WP171 §2.1 + App. C.3 +
  the §7 constant-sets (no fEGarch source); validated against new committed fixtures
  `fit_fimegarch11_norm_*` / `fit_fimloggarch11_norm_*` (R spec fns `fimegarch_spec` /
  `fimloggarch_spec` confirmed via `ls`/`args`). **Compressed flow (no separate spec-extraction
  stage):** the build was gated on a **read-only reconstruction** — both fixtures reconstructed from
  their committed params using the existing `theta_coefficients` + `type1_news_impact` at the model's
  constant-set to **machine precision** (FIMEGARCH `1.28e-16`, FIMLog-GARCH `1.25e-16`), confirming
  the clean analogue before any model code. **Reuse seam:** `fiegarch.py` refactored to a private
  `_fiegarch_variance`/`_fit_fiegarch`/`_sim_fiegarch` (constants + `log_modulus_magnitude` params,
  mirroring `egarch.py`'s `_type1_*` seam); the six new public fns are one-liners; FIEGARCH's public
  path + 11 tests unchanged (bit-identical). Constant-sets: FIMEGARCH = `MEGARCH_CONSTANTS` (|η|
  magnitude, `abs_moment`), FIMLog-GARCH = `MLOGGARCH_CONSTANTS` (ln(|η|+1) magnitude,
  `mean_log_modulus`; non-norm deferred). **Fixture match (FIEGARCH tier):** all six params rel
  `≤2e-4`, loglik `≤2.4e-7`, AIC/BIC `≤2e-10`, σ-series `≤8.4e-7` (rel `≤8.2e-5`); recursion-at-params
  σ to `~1e-16`. **The γ-tell carries over:** FIMEGARCH γ=0.172 vs FIMLog-GARCH γ=0.321 (1.87× ratio,
  the log-modulus signature); both d≈0.74, φ₁≈0.39. **Checks (`test_fimegarch.py` +
  `test_fimloggarch.py`, 22 tests):** fixture match, recursion reconstruction, `σ_0=exp(ωσ/2)`
  presample tell, **d→0 reduction** to short-memory MEGARCH / MLog-GARCH (agreement `<1e-9` after
  t=100), exact scale-equivariance, known-truth recovery incl. d, sim invariants + edges, FIMLog-GARCH
  non-norm deferral. Docs: spec-notes §10, `__init__` Phase-3/4 sections, PROGRESS. Gate green.
  **The Type-I long-memory family (FIEGARCH / FIMEGARCH / FIMLog-GARCH) is complete.**

- **Step 35 — fEGarch Phase 4, FIGARCH(1,d,1): the variance-recursion seam (branch
  `feat/fegarch-phase4`, PR #19, NOT merged).** The first **non-EGF** long-memory model — a
  fundamentally new seam where the `(1−L)^d` operator enters the conditional-VARIANCE polynomial (not
  the log-variance θ(B)). Clean-room from BBM (1996) + Conrad-Haag (2006) + WP175 §2.1 Eqs. 2.3-2.4;
  the `presample=50`/`trunc="none"` convention was resolved by a read-only reconstruction gate to
  machine precision (4.86e-17) BEFORE building (a 4-message flow: fixture → structure spec-extraction
  → presample diagnostic → build). New `quantica/timeseries/fegarch/figarch.py`: `figarch_coefficients`
  (θ(B)=1−(1−φ₁B)(1−B)^d/(1−β₁B) via `fracdiff_coeffs(+d)` ⊛ ARMA, FFT-accelerated; θ_1=d+φ₁−β₁, θ_0=0),
  `figarch_variance_filter` (the ω-direct linear filter with the 50-term Var(ddof=1) pre-sample),
  `figarch_recursion` (news=ε², pure convolution — NO η/σ² feedback, unlike every prior model),
  `fit_figarch` (QMLE; ω scales multiplicatively by scale², d bound (0,1)), `figarch_sim` (coupled
  step-by-step, since innovations are drawn). **Key spec findings:** ω-direct intercept (WP175 ω*, NOT
  BBM/arch's (1−β)⁻¹ω); pre-sample = exactly 50 terms at Var(r, ddof=1) — both the count 50 and ddof=1
  decisive (49/51→8e-6, ddof=0→2.3e-6). **Fixture match:** recursion@params 4.86e-17 (5.9e-17 FFT
  path); fit all 5 params rel ≤3.6e-5, loglik 7.8e-9, AIC/BIC 6.3e-12, σ rel 7.3e-5. **Checks
  (`test_figarch.py`, 12 tests):** fixture match, recursion reconstruction, the 50-term/ddof=1
  uniqueness, θ composition (θ_1=d+φ₁−β₁), d→0 reduction to GARCH's (φ₁−β₁)β₁^{i−1}, exact scale-
  equivariance (ω→c²ω), known-truth incl. d, arch cross-check (documented ~2e-3 divergence, skip-safe),
  sim invariants + edges. **arch cross-check:** arch 8.0.0's FIGARCH uses (1−β)⁻¹ω + EWMA backcast →
  2.1e-3 (sanity anchor, not machine-precision). Docs: spec-notes §11, PROGRESS. Gate green.
  **The variance-recursion seam is factored (`figarch_coefficients` + `figarch_variance_filter`) so
  FIAPARCH / FITGARCH / FIGJR inherit it — they differ only in the news term (power/asymmetry
  transform of ε instead of ε²).**

- **Step 36 — fEGarch Phase 4, FIAPARCH(1,d,1): the δ-power seam + a documented bounded-limit seed
  (branch `feat/fegarch-phase4`, PR #19, NOT merged).** The fractionally-integrated APARCH — FIGARCH's
  variance-recursion seam with the APARCH power-asymmetry news. Clean-room from Tse (1998) + WP175
  Eqs. 2.9-2.10 (no fEGarch source); validated against TWO fixtures (boundary d≈1 + interior d≈0 on a
  new additive low-persistence series). New `quantica/timeseries/fegarch/fiaparch.py`: `fiaparch_news`
  ((|ε|−γε)^δ, reduces to ε² at γ=0,δ=2), `fiaparch_recursion` (reuses `figarch_coefficients` UNCHANGED
  + `figarch_variance_filter` with the news swapped, σ^δ→σ² mapping, NO feedback), `fit_fiaparch` (QMLE;
  ω scales by scale^δ; 7 params, d-bound (1e-7, 0.9999999) to permit the boundary), `fiaparch_sim`
  (coupled). **The δ-power seam is machine-exact:** recursion at each fixture's empirical seed
  reproduces σ to 1.1e-16 (boundary) / 2.3e-17 (interior) — proven separately from the seed. **The
  presample seed is the SECOND irreducible-from-output limit** (after APARCH σ₀): two fixtures at
  d≈0/d≈1 disconfirmed every closed form (candidate `Var^{δ/2}·E[(|z|−γz)^δ]` 1.6% at interior/44% at
  boundary; `mean(news)` 0.07% at interior with a d-dependent inflation 1.0→1.49 as d:0→1); the exact
  value is an internal fEGarch backcast. Built with `mean(news)` (FIGARCH's Var(ddof=1) rule
  generalized), the σ-residual documented at ~1e-6 (interior) → ~1e-3 (boundary). **The d≈1 boundary
  is forced by Conrad-Haag** (d ≥ β₁−φ₁, β₁=0.913 ⇒ d≈1) and weakly identified (flat ridge: the fit
  matches loglik to 0.06/7599 but ω/δ diverge). **Honest tests (`test_fiaparch.py`, 11):** seam-exact
  (both fixtures, parametrized), interior fixture-match (params ~1e-3, σ 3e-5), boundary
  as-good-but-weakly-identified (loglik <0.5, d/β₁ recover, σ bounded <5e-3 with comments — NOT
  tightened to hide the limit), mean-news bounded-residual, δ=2,γ=0→FIGARCH reduction (~6e-8),
  news transform, known-truth (shape params tight, ω seed-sensitive), sim + edges. Docs: spec-notes
  §12, PROGRESS. Gate green. **Two irreducible-from-output limits now recorded honestly (APARCH σ₀,
  FIAPARCH seed) rather than hidden by loose tolerances — the effective-challenge discipline. FITGARCH
  / FIGJR remain (same seam, power/indicator news).**

- **Step 37 — fEGarch Phase 4, FITGARCH + FIGJR(1,d,1): the δ-fixed FI variants, completing the
  variance-recursion family (branch `feat/fegarch-phase4`, PR #19, NOT merged).** The last two
  variance-recursion FI models, built as **thin wrappers** over the FIAPARCH machinery (the Phase-1
  `asymmetric.py` pattern where GJR/TGARCH/APARCH shared one power recursion). Clean-room from Zakoian
  (1994) / Glosten et al. (1993) + WP175 (no fEGarch source); fixtures `fit_fitgarch11_norm_*` /
  `fit_figjr11_norm_*`. **R fns confirmed via `ls`/`args`:** `fitgarch()` + `figjrgarch()` (the GJR fn
  is `figjrgarch`), **neither with `fix_delta`** — so δ is FIXED (FITGARCH δ=1 the Zakoian
  σ-recursion, FIGJR δ=2), params `{mu, omega, phi1, beta1, gamma, d}` (6, no delta). **Reconstruction
  gate (isolating the news term at the empirical seed):** FITGARCH `(|ε|−γε)^1` → 9.37e-17; **FIGJR
  kernel confirmed `(|ε|−γε)²` (4.16e-17) — NOT the Glosten indicator (both Glosten forms miss at
  1.4e-3)**, carrying the Phase-1 GJR finding into the FI form. `fiaparch.py` refactored: shared
  `_fit_fi_power(delta_fixed)` (FIAPARCH None / FITGARCH 1 / FIGJR 2); `fitgarch_recursion` ≡
  `fiaparch_recursion(δ=1)` and `figjr_recursion` ≡ `fiaparch_recursion(δ=2)` bit-for-bit; new
  `fit_fitgarch`/`fit_figjr`/`fitgarch_sim`/`figjr_sim`. **Fixture match (both recover tight — the
  fixed δ removes FIAPARCH's flat ridge):** FITGARCH d=1 (forced) but params ≤1e-2, σ 1.3e-6; FIGJR
  d=0.66 (interior), params ≤1.2e-3, σ 4.5e-5. **Tests (`test_fitgarch_figjr.py`, 11):** seam-exact
  (both, parametrized), fixture-match (both), the FIGJR-kernel-vs-Glosten finding, wrapper-equality
  (≡ FIAPARCH at fixed δ), d→0→SM TGARCH/GJR (with the φ₁=α+β param map, <1e-10 after t=200),
  known-truth (both, ω seed-sensitive), sim + edges. Docs: spec-notes §13, `__init__` Phase-4 section,
  PROGRESS. Gate green. **The variance-recursion FI family (FIGARCH / FIAPARCH / FITGARCH / FIGJR) is
  COMPLETE — only FILog-GARCH (Type-II) remains in Phase 4.**

- **Step 38 — fEGarch Phase 4, FILog-GARCH(1,d,1): the Type-II fractional model, COMPLETING PHASE 4
  (branch `feat/fegarch-phase4`, PR #19, NOT merged).** The last of the eight FI models — the Type-II
  counterpart of FIEGARCH (fractionally-integrated Log-GARCH). Clean-room from WP171 §2.1 Eqs. 10-13
  (no fEGarch source); `filoggarch_spec` confirmed spec-first via `ls`/`args`. New
  `quantica/timeseries/fegarch/filoggarch.py`: `filoggarch_gamma_coefficients` (γ(B)=(1−ϕ₁B)⁻¹(1−B)^{−d}
  (1+ψ₁B)−1 via FIEGARCH's `theta_coefficients` + the (1+ψ₁B) MA factor; γ_0=0, γ_1=d+ϕ₁+ψ₁),
  `filoggarch_recursion` (MA(∞) loading the log-square news ξ=ln(η²)−E[ln η²] with `mean_log_sq`
  centering + the FIEGARCH MA(∞) presample σ[0]=exp(ωσ/2); couples like FIEGARCH), `fit_filoggarch`
  (QMLE, scale-equivariant), `filoggarch_sim` (non-coupled, O(n log n)). Reuses the Phase-3 fracdiff
  engine, the Log-GARCH ξ machinery, and the FIEGARCH presample — the Type-II analogue of the FIEGARCH
  build. **Seam machine-exact:** recursion at fEGarch's params reproduces σ to 1.05e-15; d→0 collapses
  γ to Log-GARCH's (ψ₁+ϕ₁)ϕ₁^{i-1}. **Ridge relaxes:** ϕ₁=0.306, ψ₁=−0.556 (separated), d=0.289
  interior — the fractional d absorbs the persistence, so coefficients recover tight (no ridge/boundary
  handling). **Effective-challenge finding (user chose this validation):** fEGarch's committed fixture
  fit sits at a STRICTLY-DOMINATED LOCAL OPTIMUM (mu=−0.003, loglik=7436) — a multi-start check shows
  every data-driven start (data mean, randoms, and even a start from fEGarch's own params) escapes to
  a basin +101 to +123 loglik higher (mu near the data mean, loglik ~7556); only a start PLACED at
  mu=−0.003 stays there. The seam is machine-exact at those params (~1e-15), so it is fEGarch's
  optimizer, not the model. **Tests (`test_filoggarch.py`, 11):** seam-exact at fEGarch params,
  `test_fit_strictly_dominates_the_fegarch_local_optimum` (the data-mean fit + two random starts + a
  start from fEGarch's own params all beat the fixture by >100 loglik; μ near data mean, d interior,
  coefficients separated — does NOT assert a param-by-param match to the dominated fixture),
  σ[0]=exp(ωσ/2) tell, γ composition, d→0→Log-GARCH,
  scale-equivariance, known-truth incl. d, non-norm deferral (mean_log_sq norm-only), sim + edges.
  Docs: spec-notes §14, `__init__` Phase-4 section, PROGRESS. Gate green. **PHASE 4 IS COMPLETE + MERGED
  (PR #19 → `main` `5b5198b`) — all eight fractionally-integrated models built and validated; the
  clean-room reimplementation caught the reference package's optimizer landing in a strictly-dominated
  local optimum (the project's clearest effective-challenge result). Pre-merge, a multi-start check
  refined the claim from "non-converged" to "strictly-dominated local optimum" (commit `e4685b9`) and
  strengthened the test to assert domination from every sensible start.**

- **Step 39 — fEGarch distribution-breadth, part 1: the joint shape-parameter QMLE path, proven on
  GARCH×std (branch `feat/fegarch-distributions`, NOT merged).** The first non-normal conditional law
  fit end-to-end. Fixtures first: `generate_fixtures.R` extended to fit GARCH(1,1) under all seven
  non-norm dists (std/ged/ald/snorm/sstd/sged/sald), 14 files committed (`test(fegarch): add GARCH(1,1)
  fit fixtures under the 7 non-norm distributions`); all shape/skew params sit at their normal limits
  on the Gaussian data (std `df=341.89`, sstd `df=340.8, skew=0.986`; ald/sald `P=5` at the boundary).
  **The engine needed no change** — `quasi_max_likelihood` already appends `dist.param_start`/`bounds`
  to the fitted vector and splits var/dist params, so `fit_garch(cond_dist="std")` yields
  `(mu, omega, alpha, beta, nu)`. Two seams surfaced: (a) StudentT's `nu` upper bound raised to `1e6`
  (the MLE is `ν→∞` on near-normal data); (b) L-BFGS-B **stalls** on the flat `nu` ridge (stops below
  the fixture), so **shape-parameter fits switch to derivative-free Nelder-Mead** — the norm path keeps
  L-BFGS-B and stays **bit-identical** (`<1e-8`). **Seam machine-exact:** at fEGarch's params (incl.
  `df=341.89`) σ reproduces to ~1e-17 and the std loglik to ~1e-10. **Effective-challenge finding (same
  pattern as §14):** the std fixture (`df=341.89, loglik=7600.83`) is **strictly dominated** — 0.28
  below the GARCH×norm optimum `7601.11`, since std nests norm as `ν→∞`; fEGarch's optimizer stopped
  short of the `ν=∞` limit. Our Nelder-Mead fit climbs to the `nu` bound and reaches `7601.10996` (≥ the
  fixture, within ~1e-3 of the normal supremum). **Identification-structured validation:** var-params
  tight (`mu 0.09%`, `omega 0.66%`, `alpha 0.08%, beta 0.02%`); `nu` by regime only (`>100`, NOT
  param-exact against the dominated `df`; its SE is non-finite — flat likelihood — so only the
  well-identified SEs asserted finite); σ-vs-fixture at the ridge level (`~1.5e-5` abs, the df-wobble),
  the tight σ proof being the seam. Reduction anchor: `std.logpdf(z, ν=1e6)→norm.logpdf` (`<1e-3`).
  Known-truth: simulate GARCH×std `df=6` (identified) → `nu=6.01` (SE 0.36, `|dev|/SE=0.03`), sharply
  recovered — contrast the near-normal fixture. **Tests (`test_garch_std.py`, 6):** seam-exact,
  fixture-match (var tight / `nu` regime / σ ridge-level), `test_std_fit_dominates_the_sub_optimal_
  fegarch_optimum`, norm-path-unchanged, `df→∞`-recovers-norm, known-truth `df=6`. Docs: spec-notes §15.
  Gate green. **NOT merged — first commit of the distribution-breadth PR.**

- **Step 40 — fEGarch distribution-breadth, part 2: GARCH×ged (continuous shape) + GARCH×ald (the
  P-profiling fork) (branch `feat/fegarch-distributions`, NOT merged).** The two structurally-different
  follow-ups to GARCH×std. **GED reuses the §15 machinery verbatim — no code change** — but is the
  *contrast* regime: its shape is **sharply identified** (`shape=2.15`, SE 0.10, a genuine interior
  peak), so the whole fit incl. the shape reproduces the fixture to machine order (shape rel 2.8e-7,
  loglik 5e-10, σ 3.5e-8), like norm. No dominated-reference issue: GED nests norm at shape=2 and 2.15
  is a real finite-sample improvement, so the fixture loglik 7602.31 sits legitimately *above* norm
  7601.11 (just confirm we reach it). Reduction: `ged.logpdf(z,shape=2)→norm.logpdf` (3.5e-15).
  Known-truth shape=1.2 → `nu=1.21` (`|dev|/SE=0.48`). So std/ged bracket the two identification
  regimes of the same continuous path: flat ridge (std, nu-by-regime) vs sharp peak (ged, nu-exact).
  **ALD is the new mechanism — the discrete integer-grid P-profiling fork.** P is NOT a QMLE param
  (`AverageLaplace.param_names=()`, P a construction attribute); fEGarch profiles it over `Prange=c(1,5)`.
  `fit_garch(ald)` takes a new outer-grid-search branch (`_fit_garch_ald`): for each P∈{1..5} fit the 4
  continuous params at fixed P (L-BFGS-B, no ridge), pick the best loglik; the `(P,loglik)` grid is
  surfaced on `GarchFit.profile` (new field). **AIC/BIC count P (k=5)** though it's profiled — confirmed
  (k=5 gives aic −6.06632, k=4 doesn't). Profile monotone `P1 7547 → P5 7587.90`, peaks at the boundary
  P=5 = the fixture's selection (empirical confirmation of the profiling convention; source never read).
  **Honest misfit (documented):** even at P=5 the ALD is ~13 loglik below norm — fat-tailed family, wrong
  for Gaussian data, which is *why* it pins at the boundary. Seam machine-exact at P=5 (σ 7e-18, loglik
  0). Known-truth: in-grid P=2 (drawing ALD(2) innovations directly) → interior profile max, recovers
  P=2 + continuous (beta within 0.3%). Refactor: extracted `_garch_fit_from_result`; norm/std bit-identical.
  **Tests: `test_garch_ged.py` (5), `test_garch_ald.py` (7).** Docs: spec-notes §16. Gate green (1300+
  pass). **NOT merged — second commit of the distribution-breadth PR.**

- **Step 41 — fEGarch distribution-breadth, part 3: the four skewed dists snorm/sstd/sged/sald,
  COMPLETING THE GARCH SET (all 8) (branch `feat/fegarch-distributions`, NOT merged).** The
  Fernández–Steel `skew` param joins the joint fit. **`xi`↔`skew` reconcile:** the FS wrapper's math
  variable is ξ and `s=ξ` applied directly (Phase-2 finding), so the public param was **renamed
  `xi`→`skew`** (`param_names` boundary) to match fEGarch's argument + the fixtures; name-only, nothing
  depended on the old name (test_distributions uses positional tuples). **Mechanism reuse:** snorm/sstd/
  sged need NO new code (non-empty `param_names` → existing joint Nelder-Mead path). **sald is the
  compound case** — continuous skew INSIDE, profiled P grid OUTSIDE — so `_fit_garch_ald` generalized
  (`skewed=` flag): per P build `FernandezSteelSkew(AverageLaplace(p=P))`, fit `{…,skew}` jointly
  (Nelder-Mead), select best P; AIC/BIC count BOTH P and skew (`k=6`; snorm `k=5`) — confirmed to ~1e-13.
  **Identification: three sharp, one dominated.** snorm/sged/sald reproduce fixtures incl. skew to ~1e-6,
  each legitimately ≥ its symmetric base (snorm 7601.21>norm, sged 7602.35>ged, sald 7588.13>ald); skew<1
  (left). **sstd is dominated** (inherits std's flat nu ridge): fixture 7600.93 < norm 7601.11, our fit
  climbs nu→bound to snorm's 7601.21, beating it +0.28 (std pattern) — seam-exact at fixture params, nu by
  regime, skew still identified. **Reductions machine-exact (FS proof):** snorm@skew=1→norm, sstd→std,
  sged→ged, sald→ald all 0.0e+00. **Known-truth:** GARCH×sstd skew=0.85,df=6 → skew=0.847 (|dev|/SE=0.32),
  nu=5.8 — positive control. **Tests: `test_garch_skewed.py` (11).** Docs: spec-notes §17. Gate green.
  **The GARCH distribution set is COMPLETE — all 8 conditional laws fit + validated. NOT merged — third
  commit of the distribution-breadth PR.**

- **Step 42 — fEGarch distribution-breadth, part 4: GJR-GARCH/TGARCH/APARCH under the 7 non-norm
  distributions, the compressed inheritance build (branch `feat/fegarch-distributions`, NOT merged).**
  First the 21 R fixtures (committed `b8614f1`); then the compressed build — pure *composition* of two
  proven layers (the three recursions on norm §4 + the distribution machinery on GARCH×8), so **no spec
  extraction**. **Reconstruction gate first (go/no-go):** naive full-series reconstruction gives only
  ~1e-7 σ/~1e-5 loglik, but that is NOT a distribution interaction — it's identical for norm and is the
  asymmetric family's known presample-seed discrepancy (§4). Seeding σ[0] from the fixture (isolating the
  recursion FORM, as the Phase-1 norm test does) makes the gate **machine-exact for all 21**: σ[1:] worst
  1.73e-17, loglik worst 4.39e-10 → composition clean, no surprise interaction, GO. **Machinery reuse
  wholesale:** `_fit_aparch_family` got the same Nelder-Mead-shape branch + `_ALD_PRANGE` P-profiling
  (generalized to `_fit_aparch_ald` for ald AND compound sald) + `GarchFit.profile`; the one
  family-specific piece is the δ-dependent unscaling (`omega~scale^δ`, extracted to `_build_asym_fit`).
  GJR/TGARCH add gamma1; APARCH adds gamma1+delta — the 7-param (×std) and **8-param** (×sstd) compounds.
  **Identification-structured (same as GARCH×8):** identified ged/ald/snorm/sged/sald reproduce fixtures
  (loglik ~1e-5, σ ~2e-7 presample floor, shape/skew ~1e-6); **δ interior 2.24–2.47** co-estimated with
  the shape; **P=5** selected every model; **std/sstd dominated** (fixture below the norm/snorm sibling,
  our fit climbs df to reach the sibling optimum, +0.28). skew→1→base reductions <1e-9 per model×dist.
  **8-param known-truth (the key positive control):** APARCH×sstd simulated with δ=1.6, df=6, skew=0.85
  recovers ALL of δ (|dev|/SE 0.12–0.39), df (1.28–1.45), skew (0.19–0.35). **Tests:
  `test_asymmetric_distributions.py` (73).** Docs: spec-notes §18. Gate green. **Completes the
  short-memory variance-recursion family (GARCH/GJR/TGARCH/APARCH) under all 8 distributions. NOT
  merged — fifth commit of the distribution-breadth PR.**

- **Step 43 — fEGarch distribution-breadth, part 5: FIGARCH/FIAPARCH/FITGARCH/FIGJR under the 7
  non-norm distributions, the FI compressed build (branch `feat/fegarch-distributions`, NOT merged).**
  First the 28 R fixtures (committed `83adf13`); then the compressed build — composition of the FI
  recursions (proven on norm §11-13) + the distribution machinery (GARCH×8), so **no spec extraction**.
  **Reconstruction gate machine-exact for all 28** (σ[1:] worst 1.4e-16, loglik 1.4e-10): FIGARCH
  direct (exact 50-term presample), the δ-power family fixture-seeded (documented presample offset §12,
  same as norm). **Machinery reuse:** `fit_figarch` and `_fit_fi_power` got the Nelder-Mead-shape branch
  + `_ALD_PRANGE` P-profiling (extracted `_figarch_fit_from_result`/`_fit_figarch_ald` and
  `_build_fi_power_fit`/`_fit_fi_power_ald`); only unscaling differs (figarch omega~scale², δ-power
  omega~scale^δ). FIGARCH adds d; FIAPARCH adds gamma+delta+d (**9-param ×sstd**); FITGARCH/FIGJR
  gamma+d (δ fixed). **Headline — tail-absorbs-persistence d-shift:** Conrad-Haag floor d≥β₁−φ₁ pins
  d→1 under norm/ged/snorm/sged/ald/sald, but heavy tails (std/sstd) let β₁ drop → d interior (fiaparch
  0.72/0.71, fitgarch 0.91/0.64, figarch sstd 0.54); per-fixture d-tolerance (boundary vs interior).
  delta (fiaparch) ~1.5-1.7, below short-memory ~2.4 (d carries the persistence). **Seam-centric
  effective-challenge:** the d-boundary is a flat ridge; for std/sstd our fit STRICTLY DOMINATES every
  fixture (df→∞ AND d→boundary; fitgarch×sstd +3.83), a few ald/sald boundary cases land slightly lower
  (worst −0.31, our optimizer's weak-id). So the seam is the proof; the fit reaches-or-beats the fixture
  (std/sstd domination asserted; tight match only for interior-d figarch/figjr×ged). skew→1→base <1e-9.
  **9-param known-truth (widest joint fit in the port):** FIAPARCH×sstd δ=1.5,d=0.35,df=6,skew=0.85
  recovers ALL four substitutable params (|dev|/SE ≤1.5). **Tests: `test_fi_distributions.py` (83).**
  Docs: spec-notes §19. Gate green. **Completes the FI variance-recursion family under all 8
  distributions. NOT merged — sixth commit of the distribution-breadth PR.**

- **Step 44 — the EGF distribution infrastructure (skew-wrapper moments + per-iteration centering),
  proven on EGARCH (branch `feat/fegarch-distributions`, NOT merged).** Fixtures first: EGARCH under 5
  non-norm laws (std/sstd FAILED fEGarch's optimizer — committed `f93b8a6`). Then a two-stage build
  (spec-extraction reported + STOPped, then this build). Unlike the variance-recursion families, EGF
  breadth is NEW MECHANISM: `g(η)`'s centering `E[g(η)]` is distribution-dependent (`E|η|`
  EGARCH/MEGARCH, `E[ln(|η|+1)]` MLog-GARCH). **(1) Skew-wrapper moments** — `abs_moment`/`mean_log_sq`/
  `mean_log_modulus` on the FS wrapper (+ the missing base log-moments std/ged/ald) by adaptive
  quadrature over `f_skew` (`_moment_by_quadrature`, split at 0 for the ln z² singularity); anchor:
  skew=1→base moment `<1e-9` for all three, per skewed dist. **(2) Per-iteration centering** — new QMLE
  hook `recursion_uses_dist_params`: the recursion gets `dist_params` and re-computes `E[g(η)]` from
  the CURRENT shape each iteration (E|η|(df): df=3→0.637…∞→0.798). Shape fits use Nelder-Mead **+ a
  restart** (flat ridge collapses the simplex — snorm first landed 1.10 loglik below its fixture, one
  restart → 0.000); ald profiles P; norm keeps the constant + L-BFGS-B, bit-identical (megarch/mloggarch
  norm unchanged). Refactored `_fit_type1` (extracted `_type1_centered_recursion`/`_run_type1_fit`/
  `_build_type1_fit`/`_fit_type1_ald`). **Validation:** seam machine-exact (5 dists, ged/ald ~1e-15,
  skewed ~1e-13); all 5 fixtures match (loglik 3e-10–2e-5, σ ~1e-7, P=5). **κ/γ shift explained by E|η|:**
  ald/sald E|η|=0.781 (−2.1% vs norm) → largest κ/γ re-fit (κ −6%, γ +1%); ged/snorm E|η|≈norm → minimal.
  **Robustness finding:** fEGarch's optimizer FAILED egarch×std/sstd; ours (Nelder-Mead+restart+stable
  closed-form E|η|(df)) CONVERGES — known-truth df=6 recovers df (std) + df & skew (sstd). No fixture
  fabricated. **Tests: `test_egarch_distributions.py` (25).** Docs: spec-notes §20. Gate green. **The EGF
  distribution infrastructure is proven on EGARCH; MEGARCH/MLog-GARCH/Log-GARCH + all FI-EGF variants
  inherit it. NOT merged — seventh commit of the distribution-breadth PR.**

- **Step 45 — the 4th EGF moment + MEGARCH/MLog-GARCH/Log-GARCH under all 8 distributions, COMPLETING
  the short-memory EGF family (branch `feat/fegarch-distributions`, NOT merged).** Fixtures first: 21
  fits, 16 converged (5 continuous-df failed fEGarch — megarch/mloggarch std/sstd, loggarch std —
  committed `421e59b`). The compressed build's reconstruction gate CAUGHT a 4th EGF moment EGARCH could
  not exercise: the modulus-log **asymmetry** centering E[sgn(η)·ln(|η|+1)] (odd-function, 0 for
  symmetric, nonzero under skew) — megarch/mloggarch skewed missed at ~1e-6 while symmetric + Log-GARCH
  + EGARCH were exact. STOPped, reported, got go-ahead, then built the fix: `mean_signed_log_modulus`
  on the base (returns 0.0) + FS wrapper (quadrature), wired as `mean_asy` for the two
  modulus-log-asymmetry models (per-iteration for continuous shape, in fit AND sim). Odd-function
  anchor: →0 at skew=1, exactly 0 for symmetric bases. Also upgraded loggarch.py's fit path
  (per-iteration mean_log_sq + ald P-profiling + restart; it was still constant-centering, off by up to
  14 loglik). **Gate machine-exact for all 16** (megarch/mloggarch skewed now ~4e-17). **Validation:**
  megarch/mloggarch tight (loglik ~1e-10, σ ~1e-8, P=5); **γ tell holds under distributions**
  (MLog/MEGARCH γ ~1.80× every law); **Log-GARCH ridge** → fit reaches-or-beats fixture (ald +1.3,
  sstd +4.9 dominate; seam-centric like §14/§19). norm bit-identical. **5 known-truths all converge**
  (df=6 +skew=0.85) — robustness extended; the loggarch std-fails/sstd-converges split confirms
  flat-ridge starting-point solver-fragility. The full EGF centering-moment set is now 4 (abs, log-sq,
  log-modulus, signed-log-modulus). **Tests: `test_egf_family_distributions.py` (46).** Docs: spec-notes
  §21 (+ §20 framing correction). Gate green. **COMPLETES the short-memory EGF family under all 8
  distributions. NOT merged — eighth commit of the distribution-breadth PR.**

- **Step 46 — the long-memory EGF family (FIEGARCH/FIMEGARCH/FIMLog-GARCH/FILog-GARCH) under all 8
  distributions, COMPLETING THE ENTIRE DISTRIBUTION BREADTH (branch `feat/fegarch-distributions`, NOT
  merged).** Fixtures first: 28 fits, 22 converged (6 Type-I continuous-df failed fEGarch —
  fiegarch/fimegarch/fimloggarch std/sstd; committed `3614e8d`). **True inheritance:** the FI models
  reuse the four EGF centering moments + per-iteration centering *unchanged*, spliced into the Phase-4
  `θ(B)` recursion, so the **reconstruction gate is machine-exact for all 22 by composition** (worst
  `2.19e-10`; skewed Type-I `~1e-13` — the 4th moment flows through `θ(B)` with no FI-specific change).
  **Type-I-fails/Type-II-converges split:** fEGarch failed all 3 Type-I FI models on std/sstd but
  converged for the Type-II FILog-GARCH on the same laws → 3×5 + 7 = 22 fixtures. **Seam-centric
  validation** (§14/§19): tight param-match only for the 9 well-identified cases (`|loglik|<1e-4`,
  data-driven per-(model,dist) — fimloggarch ald dominates while sged is tight); dominate-or-tie for
  the rest (Type-I sged/sald +3.8/+4.1; FILog-GARCH ridge 6/7 dominate +6..+45, ald ties within 0.76;
  norm strictly-dominated fixture +120). **P-profiling discriminating test (the headline):**
  FILog-GARCH×sald is the port's only interior-P fixture (`P=3`). STOPped and verified read-only that
  P=4/P=5 are clean converged optima (scipy status=0, d interior, valid σ, loglik recomputed to 0.0),
  reported, got the Option-1 go-ahead: our profiling reproduces fEGarch's P=3 loglik (7550.13) exactly
  but selects **P=5** (the true monotone-concave max, 7556.80) and **dominates** the fixture — fEGarch's
  interior P=3 was an **optimizer stall on the flat ridge** (§14 pattern on the discrete P-axis),
  proving the P-profiling *compares* per-P likelihoods, not defaults to the boundary. **6 Type-I
  known-truths all converge** (df=6 +skew=0.85, long-memory d=0.3), recover df/skew within 3·SE. γ tell
  holds (FIMLog/FIMEGARCH γ ~1.85× every law); norm bit-identical for the 3 Type-I FI models. **Tests:
  `test_fi_egf_family_distributions.py`.** **CI tiering (new `slow` marker):** the FI fit recursion is
  O(n²) and each ald/sald fit 5× that via P-profiling (the sald P-profile alone ~20-40min, the full
  sweep ~2-3h), so per-push CI runs the correctness proof — all 22 seams + γ + norm + one representative
  fit per category (~5min) — while the exhaustive fit sweep + the P-profiling headline are `@pytest.mark.slow`
  and run in a weekly/manual `slow` CI job (all verified green). Also fixed pre-existing latent mypy
  drift (arg-type ignores displaced by ruff-format expansion) in egarch/loggarch/fiegarch/filoggarch —
  uncaught because the branch never hit CI (CI runs on main only). Docs: spec-notes §22; CLAUDE.md §7/§11
  + pyproject/ci.yml for the `slow` tier. Gate green (per-push tier + mypy + ruff + interrogate 100%).
  **COMPLETES THE ENTIRE DISTRIBUTION BREADTH — every fEGarch model under all 8 distributions. NOT
  merged — ninth commit of the distribution-breadth PR.**

- **Step 47 — fEGarch DISTRIBUTION BREADTH COMPLETE + MERGED to `main` (PR #20, merge commit
  `b80f997`).** The 13-commit `feat/fegarch-distributions` arc merged via merge commit (history
  preserved, not squashed) after the **first full Linux CI pass** (run #110, green on py3.11 **and**
  py3.12 — the first environment where mypy runs unblocked, since local Windows mypy DLLs are
  policy-blocked). Branch deleted (local + remote). **Every fEGarch model now runs and is validated
  under all 8 conditional distributions** — norm/std/ged/ald and their four Fernández–Steel skewed
  counterparts (snorm/sstd/sged/sald): the GARCH family (GARCH/GJR/TGARCH/APARCH), their FI variants
  (FIGARCH/FIAPARCH/FITGARCH/FIGJR), the full EGF family (EGARCH/MEGARCH/MLog-GARCH/Log-GARCH), and the
  long-memory FI-EGF family (FIEGARCH/FIMEGARCH/FIMLog-GARCH/FILog-GARCH). Clean-room throughout
  (CLAUDE.md §12): specified from the published maths + cited papers, validated against committed
  fEGarch OUTPUT fixtures, never the source; `quantica` stays MIT.
  - **Structure delivered.** *Joint shape-parameter QMLE* — a continuous shape (Student-t ν, GED
    shape) estimated jointly with the variance params via a per-iteration hook + Nelder-Mead/restart
    on the flat shape ridge; the Fernández–Steel `skew`; the ALD's discrete integer `P` by
    outer-grid profiling (`Prange=1..5`, counts in AIC/BIC); and their **compounds up to the 9-param
    FIAPARCH×sstd** (μ, ω, φ, β, γ, δ, d, ν, skew). *The four-moment EGF centering set* —
    `abs_moment` (E|η|), `mean_log_sq` (E[ln η²]), `mean_log_modulus` (E[ln(|η|+1)]), and
    `mean_signed_log_modulus` (E[sgn(η)ln(|η|+1)], the modulus-log **asymmetry**) — computed on the
    FS-skew wrapper by quadrature and **recomputed per optimizer iteration** from the current shape.
    *Two-tier CI gate* — per-push correctness proof (reconstruction seams + one representative fit per
    category) + a `slow` scheduled/dispatch tier for the O(n²) FI-EGF fit sweep + P-profiling.
  - **Effective-challenge findings (the model-validation narrative).** (1) **The interior-P was
    fEGarch's optimizer stall:** FILog-GARCH×sald is the port's only fixture where fEGarch picked an
    interior `P=3`; our per-P profiling reproduces that P=3 loglik exactly (7550.13) yet finds the
    true monotone-concave maximum at the boundary `P=5` (7556.80) — the §14 strictly-dominated pattern
    now on the **discrete P-axis**, proving our profiling compares per-P likelihoods rather than
    defaulting to the boundary. (2) **Our optimizer converges where fEGarch's failed:** the
    continuous-df Type-I EGF/FI-EGF fits (std/sstd) that fEGarch's solver could not fit are recovered
    by known-truth (df≈6 within 3·SE) — a Type-I-fails/Type-II-converges split. (3) **Tail-absorbs-
    persistence d-shift:** in the FI variants the fractional `d` absorbs the near-unit-root
    persistence (φ₁ drops, d rises), a reparameterization visible across the FI fixtures.
  - **Port status.** The fEGarch reimplementation is now **complete in core machinery (Phases 0–4:
    distributions + QMLE, GARCH family, EGARCH/EGF family, fractional differencing + FI/FI-EGF) plus
    the full distribution breadth.** What remains is **extension, not core**: Phase 5 — dual mean
    (ARMA/FARIMA-in-mean, GARCH-in-mean); Phase 6 — forecasting / risk / backtesting (tie-back to the
    risk pillar); optional Phase 7 — semiparametric. These are new capability, not gaps in the
    distribution matrix.

- **Step 48 — Phase 5 start: ARMA-in-mean × GARCH(1,1), the first non-constant-mean (dual
  mean+variance) fit (branch `feat/fegarch-dual-mean`, NOT merged).** Fixtures first (committed
  `2c9118a`): ARMA(1,0)/(0,1)/(1,1) × GARCH(1,1)/norm via `garch(returns, orders=c(1,1),
  meanspec=mean_spec(orders=c(P,Q)))` (data-first meanspec arg, confirmed via `args()`); joint pars
  `{mu, ar1[, ma1], omega, phi1, beta1}`, mean block first, μ present alongside the ARMA terms. Then
  the build: a new **mean-block** for the QMLE. Mean recursion (WP §2.2.2 Eq. 22, D=0): `μ_t = μ +
  ar1·(y_{t-1}−μ) + ma1·r_{t-1}`, `r_t = y_t−μ_t` (conditional 0 pre-sample), reproducing fEGarch's
  `r_t` machine-exactly. **Coupling reuses the existing GARCH variance recursion** (extracted
  `_garch_variance` core) fed the mean-residuals `r_t` — not a rebuild; `quasi_max_likelihood` gained
  a `mean_recursion` hook (residuals → variance recursion → z=r/σ). **σ₀² seed = bounded limit**
  (FIAPARCH §19 precedent): `ω+(α+β)·Var(r,ddof=1)` — fEGarch's exact seed is an internal
  preliminary-residual quantity (non-standard denominator ≈ n−1.4, no published-math form; §12
  forbids probing source), leaving a decaying seed transient (~1e-6 at t=0 → machine-zero by t≈200,
  bounded <1e-5). **Validation (seam-exact separate from the bounded fit):** seam machine-exact for
  all 3 (6.9e-18 at the fixture's own σ₀²); ARMA(1,0)/(0,1) identified → loglik/variance/ar1/ma1
  tight; **ARMA(1,1) near-common-root** (AR/MA roots cancel on mean-less data) → our fit **dominates**
  fEGarch's fixture by +0.063 loglik at a different (ar1,ma1), variance block tight, no param/SE
  assert (§14/§21 weak-id pattern on the mean); ARMA(0,0) reduces to `fit_garch` exactly (0.0);
  **known-truth** ar1=0.5/ma1=0.3 recovers within 1·SE (positive control). New: `mean.py`
  (`arma_mean_residuals`, `fit_arma_garch`), `MeanRecursion` protocol. **Tests:
  `test_arma_mean.py` (13).** Docs: spec-notes §23. Gate green. **Proves ARMA-in-mean; FARIMA-in-mean
  (fractional operator in the mean) and GARCH-in-mean (σ→mean) follow, reusing the mean-block hook.
  NOT merged.**

- **Step 49 — Phase 5: FARIMA-in-mean × GARCH(1,1), the D≠0 fractional mean (branch
  `feat/fegarch-dual-mean`, NOT merged).** Fixtures first (committed `b18421f`): FARIMA(0,d,0) and
  FARIMA(1,d,1) × GARCH(1,1)/norm via `mean_spec(orders=c(P,Q), long_memo=TRUE)` — `long_memo` is the
  fractional-D switch; the mean order is reported as `D` (capital, after the ARMA terms, before the
  variance block). The build: **ARMA-in-mean (§23) + the Phase-3 fracdiff operator in the mean** — the
  tightest pass yet, every other piece already proven. Fractional-mean recursion (WP §2.2.2 Eq. 21):
  `w=y−μ`, `x=(1−B)^D w` via `fracdiff_coeffs(+D)` at **full history L=n−1** (differencing; the same
  operator the variance FI models use at −d for integration), then the §23 ARMA recursion on `x`;
  reuses the `mean_recursion` hook + GARCH coupling. **Mean truncation = n−1 (App C.3), distinct from
  the variance's presample=50** — resolved empirically by farima0d0 (D=0.006: n−1 pins 1.4e-17,
  50/100 miss ~5-8e-6). σ₀² seed = the ARMA-in-mean bounded-limit (Var(r,ddof=1)). **New(`mean.py`):**
  `farima_mean_residuals`, `fit_farima_garch`, `_arma_from_innovations` (shared ARMA core). **Fit uses
  Nelder-Mead** (not L-BFGS-B): the fractional-D + near-common-root ARMA ridge is stiff/multimodal and
  L-BFGS-B stalls at a dominated point (−0.038); NM reaches the true optimum. **Validation:** seam
  machine-exact both (6.9e-18/1.4e-17 at the fixture's σ₀²); farima0d0's pure D **identified**
  (recovers fixture D=0.006045); **farima1d1's ARMA terms MATCH the fixture** (ar1=−0.107/ma1=+0.136,
  D≈0) — the corroboration that fEGarch's FARIMA optimizer reached the §23 dominating optimum its
  plain-ARMA optimizer missed; reductions exact (fracdiff(0)=identity → FARIMA(D=0)==ARMA to 0.0;
  FARIMA(0,d,0) D=0 → constant mean); known-truth D=0.3 recovers (1.25·SE). **Tests:
  `test_farima_mean.py` (9).** Docs: spec-notes §24. Gate green. **Completes FARIMA-in-mean; only
  GARCH-in-mean remains in Phase 5's mean models. NOT merged.**

- **Step 50 — Phase 5 DUAL MEAN COMPLETE + MERGED to `main` (PR #21, merge commit `ffc2ede`).** The
  6-commit `feat/fegarch-dual-mean` arc (ARMA fixtures→build, the positional-only mypy fix, FARIMA
  fixtures→build, the scope-finding doc) merged via merge commit (history preserved) after CI green on
  py3.11+py3.12 (run #119). Branch deleted (local+remote). **fEGarch's dual-mean modelling is
  ARMA-in-mean + FARIMA-in-mean — two mean models, both fixture-validated and CI-green.** The joint
  mean+variance QMLE runs via the `mean_recursion` hook on `quasi_max_likelihood` (a mean-block
  extension, not a rebuild): μ_t → r_t = y_t−μ_t → the existing GARCH variance recursion on r_t → the
  likelihood. Mean recursion `r_t = x_t − ar1·x_{t-1} − ma1·r_{t-1}` on `x = (1−B)^D(y−μ)` — the
  fractional mean uses **full n−1 truncation** (App C.3), distinct from the variance recursion's
  `presample=50`; the σ₀² seed is the **bounded-limit** (Var(r,ddof=1)), the FIAPARCH §19 precedent
  (fEGarch's exact dual seed is an internal preliminary-residual quantity, no published-math form).
  - **Scope finding (§25): fEGarch has NO GARCH-in-mean.** Reconnaissance for the planned "garchm"
    established `garchm_estim` is a general GARCH-type model *selector* (the "m"=Models; returns plain
    garch fits — `garchm_estim(returns)` = garch11_norm loglik 7601.11, constant cmeans, no λ),
    `mean_spec` is ARMA/FARIMA-only, and the export scan finds no in-mean function. Per §12 (port only
    what the reference contains, validate against its OUTPUT), there is no third mean model to build —
    **Phase 5 is complete at two mean models, not three.** Corrects the roadmap's "GARCH-in-mean
    (garchm)" line. (GARCH-M, Engle–Lilien–Robins 1987, could be an *original* known-truth-only
    extension later, out of the fEGarch-port scope.)
  - **ARMA(1,1) domination corroborated:** fEGarch's own FARIMA(1,d,1) optimizer (with the extra D
    dimension) independently reached `ar1=−0.108/ma1=+0.137` — the near-common-root dominating optimum
    our ARMA(1,1) build found and that beat the (dominated) `arma11` fixture by +0.063.
  - **Port status.** The fEGarch reimplementation is now **complete in all model machinery (Phases
    0–4) + the full distribution breadth (all 8 laws) + dual mean (ARMA/FARIMA-in-mean).** What remains
    is **Phase 6** — forecasting / risk / backtesting (largely a tie-back to the existing risk pillar:
    VaR/ES, Kupiec/Christoffersen/Acerbi–Székely) — and **optional Phase 7** — the semiparametric
    (nonparametric scale-function) extension. No core model machinery remains.

## Next — optional depth only (planned scope is done)

**All three pillars are complete, merged to `main`, and the app is live at
https://quantica.streamlit.app/.** The originally-planned scope of `quantica` (CLAUDE.md
§8–9 + the deferred apps) is fully delivered. Nothing remains on the critical path.

**Depth-encore build queue — essentially complete:**
- **(C1) PDE Greeks + Rannacher start-up** — **✓ (step 10, PR #2 merged).**
- **(A) HRP + Black–Litterman construction** — **✓ (step 11, PR #3 merged).**
- **(C2) Autocallable on the path machinery** — **✓ (step 12, PR #4 merged `dc6a574`):**
  composes the path/barrier/stochastic-vol machinery into a real traded product; headline
  BS-vs-Heston smile mispricing ~**0.85% of notional** (flat vol overprices — the note is
  short *skew*, not tail-fatness, hence Merton jumps net near-zero).
- **(D) Statistical PCA/RMT factor model** — **✓ (step 13, PR #5 open, CI-green, awaiting
  review):** correlation-PCA into Σ=BBᵀ+D, Marchenko–Pastur component selection (recovers
  the planted count 3/3, subspace >0.99), shared `factor/model.py` `LinearFactorModel` base
  extracted (§2 second consumer); tie-back — PC1↔market 0.96, statistical 4-factor 11.3% OOS
  vs observable 12.3% (observable wins on interpretability, not accuracy).

**New track opened — statistical arbitrage (the portfolio pillar's missing signal stage):**
- **(E1) Cointegration + spread foundation** — **✓ (step 14, PR #6 merged `ab64e9a`):**
  Engle–Granger + Johansen tests (hand-implemented, statsmodels-anchored), OU spread +
  half-life; headline known-truth "detect real cointegration AND reject spurious pairs."
- **(E2) Kalman dynamic hedge ratio** — **✓ (step 15, PR #7 merged `8171d64`):** numpy-only
  state-space predict/update filter for a time-varying β; headline — tracks a drifting ratio
  (13× lower RMSE than static OLS), reduces to OLS as process_var→0; real Soda–Meals hedge
  drifts 0.59–1.80, dynamic spread reverts faster (4.8 vs 5.5-month half-life).
- **(E3) Mean-reversion strategy + backtest** — **✓ (step 16, PR #8 open, CI-green, awaiting
  review):** z-score pairs strategy on the (static or Kalman) spread, backtested net of costs
  and judged by DSR/PBO — **the arc's tie-back**. Headline: mining 276 spurious pairs, the best
  (ann. Sharpe ~1.5) is flagged (DSR insignificant, PBO ~0.48) while a genuine pair passes
  PSR>0.95; honest real-data verdict — best industry pair 0.63 Sharpe, PBO 61%, not certified
  (cointegration necessary but not sufficient; the validity layer correctly declines to certify
  a non-edge). **Statistical-arbitrage arc COMPLETE — signal → construction → validated
  backtest, end-to-end.**

Remaining optional build items (none started, none blocking): **the rates pillar is now complete
(curve → short-rate models → products)** — possible further rates depth is a multi-factor / market
(LMM) model or two-curve OIS discounting; swap the American PSOR for Brennan–Schwartz (direct
tridiagonal LCP solve); the FRTB expected-shortfall capital charge at 97.5% (liquidity-horizon
scaling, regulatory ES aggregation); surfacing HRP/BL/PCA in the apps' capital-markets tab; a
thin rates tab in the app (curve/forwards, short-rate fits, a cap/swaption vol-calibration view).
**Pillar V (time series) is now COMPLETE** — GARCH+eval, regime-switching and multivariate
(VECM + DCC) are all done. The active build is the **`fEGarch` clean-room port** (sub-project within
Pillar V) — **Phase 0 (conditional distributions + QMLE engine) is COMPLETE and merged (PR #15,
`89ff4e2`)**, fixture-validated against fEGarch; **Phase 1 (short-memory models: GARCH / GJR / TGARCH
/ APARCH through the unified QMLE interface) is the next build step.** Full state above and in
[`docs/fegarch-port-roadmap.md`](docs/fegarch-port-roadmap.md); the port proceeds solo under the four
binding clean-room constraints in CLAUDE.md §12. Other optional depth (none blocking): BEKK/GO-GARCH
multivariate volatility, a higher-frequency DCC demonstration where the dynamic covariance actually
beats static OOS, or wiring DCC into the risk pillar's VaR engines as an explicit covariance source.

**Tool-gap logged (step 20) — no reference library for HAC-corrected forecast evaluation.** The
forecast-evaluation statistics (Diebold–Mariano with a Newey–West long-run variance, QLIKE, the
Mincer–Zarnowitz joint test) have no single QuantLib-style reference implementation to benchmark
against — `statsmodels` ships the OLS/Wald and HAC covariance primitives but not the DM test, and
`arch` ships the models but not the comparison layer. Resolution: anchor each statistic to a
**hand computation** (DM vs a manual Newey–West sum; MZ vs a direct `statsmodels` OLS+Wald; QLIKE/MSE
vs their formulas) and validate the *statistical properties* directly by Monte Carlo (correct DM
size/power). Two secondary notes: (i) `arch` now ships inline type hints, so `arch_model` must be
called with explicit literal kwargs rather than an unpacked `dict` (mypy rejects the widened dict);
(ii) the squared-return proxy is very noisy, so the Mincer–Zarnowitz slope is attenuated below 1 on
real data — a genuine, well-known proxy-error effect, surfaced honestly rather than hidden.

**Tool-gap logged (step 21) — regime-switching EM has no exact fitted-parameter benchmark.**
statsmodels' `MarkovRegression` is a clean **fixed-parameter** anchor — given identical
(means, variances, transition matrix) it produces filtered/smoothed probabilities and a
log-likelihood matching ours to ~1e-15, so the hand-written Hamilton filter / Kim smoother are
pinned exactly. But its `.fit()` runs a different optimisation path (EM start → quasi-Newton) and
regime models are riddled with local optima and label-switching, so comparing the *final fitted*
parameters is only meaningful to tolerance after aligning regime labels — not a machine-precision
check. Resolution: anchor the filter/smoother exactly at fixed params (statsmodels), and validate
the estimator by **known-truth recovery** (planted parameters + hidden states) plus the required EM
property (monotone log-likelihood), rather than chasing an exact fitted-parameter match. The honest
corollary — regime identification is fragile (start/regime-count sensitive) — is surfaced in the
report, not hidden.

**Tool-gap logged (step 22) — no reference library for DCC, and the VECM anchor is fixed-config.**
For **VECM**, statsmodels' `VECM` is a clean anchor: at the same `(rank, k_ar_diff, deterministic)`
its α/β match our hand-written reduced-rank estimator to ~1e-8 (same estimator, same normalisation),
so the coefficients are pinned — but the *rank-selection* decision and the deterministic-term
conventions differ across libraries, so the anchor is per-configuration, not turnkey. For **DCC**,
there is no standard Python reference implementation to benchmark against (the `arch` package fits
the univariate GARCH but ships no multivariate DCC), so the estimator is validated by **known-truth
recovery** (a simulated DCC with a known correlation path), the **CCC reduction** (a=b=0), and
**positive-definiteness at every step**, rather than against an external DCC. Two honest corollaries,
surfaced not hidden: (i) the two-stage GARCH pre-filter makes the DCC persistence `b` noisy in finite
samples (the a/b split is loosely identified; a+b and the correlation path are recovered cleanly);
(ii) on the monthly FF universe DCC does not beat Ledoit–Wolf shrinkage OOS — the extra parameters'
estimation noise dominates at small n/T, the same estimation-error lesson as factor stage 2.

**Tool-gap logged (step 23) — the fEGarch reference is deliberately absent from CI, so Phase-0
agreement is unverified until fixtures land.** By the clean-room method (CLAUDE.md §12) the only
permitted validation against `fEGarch` is via committed R *output* fixtures, which do not exist yet —
so **nothing currently claims agreement with `fEGarch`**. The Phase-0 tests validate what is
provable from the mathematics alone (standardization to mean-0/variance-1, `cdf`↔`ppf` inversion,
seeded-sampler moments, the ξ=1 skew→base reduction, known-truth GARCH QMLE recovery, hand-computed
log-likelihood); the "matches fEGarch" checks are **explicit skipped stubs** (`test_*_matches_fegarch_
fixture`) so the gap is loud, not silent. Two specific unknowns are `# RECONCILE`-flagged behind a
stable API: the exact **ALD** (average-Laplace) density — implemented as the standardized Laplace
default — and the exact **Fernández–Steel normalization** — implemented via the standard
Lambert–Laurent constants. Secondary notes: `scipy` supplies the GED (`gennorm`), Student-t and
Laplace bases (plumbing), but the average-Laplace and all four skewed variants are hand-built; and
QMLE standard errors use a **numerical** Hessian (no analytic gradients), adequate here and to be
revisited if a later model needs tighter inference. Resolution: stand up the R-fixture pipeline
(immediate follow-up) and fill the stubs, locking the two RECONCILE items.

**Tool-gap logged (step 24) — fEGarch exposes no public density/CDF/quantile functions, only
samplers, so the distribution fixtures are statistical, not exact-point.** fEGarch's public API has
the standardized *samplers* `r{norm,std,ged,ald,snorm,sstd,sged,sald}_s` but **no** public
`d*`/`p*`/`q*` density/CDF/quantile functions (`find_dist`/`distr_est` are *estimators* that take
data, not density-function factories). Under the clean-room rule we may only call public functions,
so the distribution fixtures capture **sampler output** — empirical moments + quantiles from 1e6
seeded draws — and the Python tests will match analytic values within **Monte-Carlo tolerance**
(~1e-2 on central quantiles) rather than to machine precision. The **model-fit** fixtures (params /
log-likelihood / conditional-SD series from `garch()`/`fEGarch()`) are exact, so the QMLE/model
validation stays tight; only the distribution-layer agreement is MC-bounded. (Reading a public
density function, were one exported, would have been permitted — evaluating a documented public
function is capturing output, not reading source.)

**Tool-gap logged (step 19) — Hull–White options are not benchmarked to QuantLib.** Black-76 is
benchmarked to `ql.blackFormula` to 1e-14, but QuantLib's `HullWhite` engines build θ(t) off a
`YieldTermStructure` handle whose interpolation convention differs from ours (QuantLib
`DiscountCurve` is log-linear; ours monotone-cubic), so the fitted drift — and every bond option
on it — carries a curve-convention residual (~6e-4 on a `discountBond(1,5)`) that swamps the
option value. Benchmarking to machine precision would require replicating QuantLib's exact curve
object, not the pricing math under test. Resolution: benchmark Black-76 (the vol-model-free
formula) against QuantLib, and validate the HW options by rich self-consistency instead
(analytic-vs-MC, HW↔Black through the implied vol, Jamshidian, put-call parity). Documented in
`tests/rates/test_benchmark_quantlib.py`'s module docstring.

**Standing follow-up — unpin ruff (deliberate deferral, step 17).** `ruff` is pinned `<0.16`
in the dev deps because ruff 0.16 changed `docstring-code-format` output (inline-comment
spacing in embedded examples); unpinned, CI (0.16.0) failed `ruff format --check` on
*pre-existing* docstrings while local (0.15.x) passed. Pinning kept the format gate
reproducible and avoided polluting the rates PR with an unrelated repo-wide reformat. **The
resolution is to unpin ruff and land the reformat as its own standalone `style:` commit when
convenient** — recorded here so the pin doesn't age silently.

## Presentation backlog (pending — the encore's write-up half)

The *building* is essentially done; the **presentation** half is the remaining work.
**~Fifteen blog posts are drafted or obvious, awaiting number-verification (re-run each source
script and check every figure against the current code) and publishing:**
1. Hosmer–Lemeshow degrees of freedom — why `dof = G−2` over-rejects on externally-supplied
   PDs (validate-the-validator size study).
2. SHAP output-scale trap — log-odds vs probability, and how `check_local_accuracy` catches
   the silent failure.
3. Gamma / Rannacher start-up — damping the Crank–Nicolson gamma oscillation at the payoff
   kink (89× smoother).
4. HRP without inversion — robustness exactly where the inverting min-variance portfolio
   blows up.
5. Autocallable skew — flat vol misprices a short-skew structured product (~0.85% of
   notional; skew, not tail-fatness).
6. MacKinnon critical values — why the naive Engle–Granger residual ADF over-rejects (an
   *estimated* residual needs cointegration, not standard-ADF, critical values).
7. Mine many pairs → DSR/PBO flags the spurious winner — the two-guards marriage
   (cointegration guards the signal, DSR/PBO the backtest); best-of-1176 industry pairs at
   0.63 Sharpe / PBO 61%, not certified.
8. Yield-curve interpolation is a modelling decision — identical market inputs (all repriced
   to par) imply forwards diverging ~36 bps, and cubic schemes go negative under stress where
   log-linear stays positive (Hagan–West; monotone *zeros* ≠ positive *forwards*).
9. Hull–White fits the curve exactly, Vasicek/CIR can't — calibrate all three to the same
   curve; HW reprices to ~1e-16 by construction while the constant-parameter models leave a
   ~4 bps residual (why HW is used where arbitrage-freeness to the current curve matters), and
   the curve only weakly identifies σ (convexity-only) — motivating the products/vol step.
10. Library convention mismatches bite silently — QuantLib's `CoxIngersollRoss(r0, theta, k,
    sigma)` swaps the speed/mean slots vs the usual `(a, b)` convention, a ~15% bond-price
    mismatch until aligned (both implementations individually correct); the same "read the
    reference's conventions" lesson as the day-count and Greek-scaling gaps.
11. The vol surface identifies what the curve cannot — Hull–White reprices the curve for *any* σ
    (curve carries zero volatility information), so caps/swaptions are what pin σ: calibrating to
    three cap prices recovers a known σ to ~1e-10 while two σ's an order of magnitude apart price
    a 5y cap 3.2× apart; the same instrument reconciles under Hull–White and Black-76 through one
    implied vol (36.6% caplet / 28.7% swaption), MC as referee — closing the identification loop
    the curve-only fit left open.
12. Validate the forecast-comparison test itself — the Diebold–Mariano test is correctly sized
    *only* with the HAC/Newey–West correction: on serially-correlated equal-accuracy loss
    differentials the naive-variance test over-rejects ~5× (25% vs nominal 5%) while HAC restores
    5%; the same subtlety most implementations miss. Pair it with the honest companion: on real
    S&P 500 returns the leverage term is decisive in-sample (BIC) yet does not beat plain GARCH
    out-of-sample by DM (p≈0.29) — in-sample significance ≠ out-of-sample value.
13. Markov regimes you can trust — the effective-challenge test for a regime model is *known
    truth*: plant a 2-state process and confirm the hand-written Hamilton filter + EM recover the
    parameters and classify ~95% of the hidden states (anchored to statsmodels at ~1e-15), then show
    the crisis regime lighting up at 0.84 through 2008 on real S&P 500 — with the honest caveat that
    regime identification is start/count-sensitive and can manufacture spurious regimes.
14. One pillar's output is another's input — the coherence payoff. VECM generalises the stat-arb
    pillar's pairwise cointegration (matching statsmodels to 1e-8; reducing to the exact pairwise
    hedge ratio for n=2), and DCC-GARCH produces the *same* conditional-covariance object the
    portfolio min-variance and risk VaR machinery consume — so it drops into the factor-stage-2 OOS
    harness as a drop-in estimator. The honest verdict: DCC doesn't beat Ledoit–Wolf shrinkage on
    the monthly universe (estimation noise at small n/T), which *is* the estimation-error thesis —
    the value is the validated coherence across pillars, not a horse-race win.
15. *(drafted, topic TBD-in-notes)* — plus the flagship narrative post tying the
    validation-first thesis across all pillars (now five: derivatives, risk, capital markets,
    rates, time series — with the cross-cutting stat-arb arc inside capital markets).

**Before publishing any figure, re-run its script and reconcile against the current code** —
the code has moved since some drafts (e.g. the FF-data reports, the Rannacher table, the
autocallable numbers) and the README embeds captured runs that are the source of truth.

## Gaps in existing tools (accumulating — portfolio-narrative material)

Findings where standard libraries are silently wrong, missing, or opaque — and
this repo's independent implementation surfaced it. Add to this list as they occur.

- **QuantLib's short-rate constructors disagree on parameter order — a silent-mismatch trap
  (step 18).** `ql.Vasicek(r0, a, b, sigma)` matches ours to 1e-13 out of the box, but
  `ql.CoxIngersollRoss(r0, theta, k, sigma)` orders its arguments as *(rate, long-run mean,
  mean-reversion speed, vol)* — the mean-reversion and long-run-mean slots are swapped versus
  the `(a=speed, b=mean)` convention everywhere else — so a naive `CoxIngersollRoss(r0, a, b,
  sigma)` benchmark disagrees by ~15% while *both* implementations are individually correct. A
  concrete "the reference is right but its API convention will bite you" finding: the CIR
  benchmark passes to 1e-13 only once the argument order is matched (documented in the test).
  Hull–White additionally can't be benchmarked without wrapping our curve in a QuantLib term
  structure, so its exact-fit-to-the-curve reproduction (~1e-16) is its own anchor instead.
- **QuantLib's curve *bootstrap* can't be cleanly benchmarked against a simplified model, and
  its "monotone cubic" is a different algorithm (step 17).** QuantLib exposes
  `PiecewiseYieldCurve` with `DepositRateHelper` / `SwapRateHelper`, but those helpers impose
  the full market-convention machinery — calendars, business-day adjustment, float-index day
  counts and fixings, settlement lags — so a single-curve model that deliberately abstracts
  conventions away (year fractions = plain time) cannot reproduce QuantLib's bootstrapped
  discount factors to machine precision; the mismatch is convention, not method. So the
  *bootstrap* is validated by exact self-consistency (reprice-to-par ~1e-13) + a hand
  computation, and only the *interpolation* is QuantLib-benchmarked — where, with the time
  metric aligned, our log-linear-discount matches `ql.DiscountCurve` and linear-zero matches
  `ql.ZeroCurve` to 1e-13. Second finding: QuantLib's `MonotonicCubicZeroCurve` is a
  Hyman-filtered cubic, a *different* monotone scheme from Fritsch–Carlson/PCHIP, so it does
  **not** agree with ours to machine precision — our PCHIP is validated against `scipy` instead.
  A concrete "the reference can't be matched because it bundles conventions / uses a different
  algorithm" finding, same family as the day-count and FD-vega gaps.

- **Open-source backtesters ship the engine, not the pairs-strategy overfitting verdict (step
  16).** The popular pairs-trading tutorials and backtesters (`backtrader`, `vectorbt`,
  `pandas`-based notebooks) will happily compute a z-score pairs strategy and print an
  in-sample Sharpe — but none pairs it with the multiple-testing correction that matters *most*
  for stat-arb, where mining hundreds of pairs guarantees a lucky in-sample winner. The
  Deflated Sharpe Ratio and PBO that deflate for the number of pairs screened are exactly the
  missing piece; here they were *reused* from the portfolio pillar (the "backtest-validity
  layer absent from mainstream backtesters" gap already logged in Phase 2), now applied to the
  field most in need of them. The measured payoff: a mined best-of-1176-pairs "edge" (ann.
  Sharpe 0.63) that the layer correctly refuses to certify (PBO 61%) — the tool that stops a
  tempting number from becoming a strategy.
- **No light time-varying-regression Kalman filter in the ecosystem (step 15).** numpy ships
  no Kalman filter; `statsmodels` has a full state-space framework (`KalmanFilter` /
  `MLEModel`), but it is heavy machinery aimed at SARIMAX / UnobservedComponents estimation —
  wiring a simple time-varying-hedge-ratio regression through it is far more ceremony than the
  ~10-line predict/update recursion it reduces to, and the once-standard dedicated library
  (`pykalman`) is effectively unmaintained. So the pairs-trading Kalman is one of those cases
  where hand-implementing the recursion is both *cleaner* than the library and the actual
  demonstrable skill — the same "the method is a handful of lines, but no tool packages it for
  this use" category as the OOS-covariance and HRP gaps. (A validation nicety falls out: the
  process-noise → 0 limit gives recursive least squares, so the filter is anchored to OLS.)
- **The naive Engle–Granger test uses the wrong critical values (step 14).** The textbook
  two-step is "regress, then ADF the residual" — but the residual is *estimated*, so its
  Dickey–Fuller statistic does **not** follow the standard ADF distribution; using
  `adfuller`'s own p-value (as many hand-rolled implementations do) is silently wrong and
  **over-rejects** the null of no cointegration — i.e. it manufactures spurious pairs, the
  exact failure statarb must avoid. The correct p-value comes from the MacKinnon
  cointegration distribution (which depends on the number of series). `engle_granger` applies
  it and is anchored to statsmodels `coint`; a "the naive approach is quietly wrong" finding
  in the same family as the Hosmer–Lemeshow-dof and ES-backtest gaps. Related: the Johansen
  trace test is *known* to over-reject in finite samples (measured ~14% size at nominal 5%,
  T=300), surfaced by the validate-the-validator size/power study — a reason to run both
  tests, not one.
- **The scientific stack ships PCA, not a PCA *risk model* with a principled factor count
  (step 13).** `sklearn.decomposition.PCA` and `numpy.linalg.eigh`/`svd` give the
  eigendecomposition, but neither ships (i) the reconstruction into a well-conditioned
  Σ = BBᵀ + D risk model consistent with an observable-factor interface, nor (ii) a
  *principled* component-selection rule — `PCA(n_components=…)` wants the count handed to it,
  and `n_components=0.9` (variance-explained) demonstrably over-keeps (22 of 49 industry PCs,
  mostly noise). The Marchenko–Pastur / random-matrix cutoff that separates signal
  eigenvalues from the noise bulk is the actual modelling decision, and it lives only in
  specialist RMT code — the same "the primitives exist, the method doesn't" category as the
  HRP/BL and OOS-covariance gaps. (Also a validation-flavoured finding: the naive
  bulk-variance fixed point *spirals* on finite-size stragglers near the edge, so the stable
  choice is the plain σ²=1 cutoff with a single optional refit — documented in the code.)
- **No autocallable — and no path generator to price one — in QuantLib's Python wrapper
  (step 12).** QuantLib ships vanilla/American/Asian/barrier instruments and both a Heston
  and a Merton *process*, but (i) there is no autocallable instrument, and (ii) the generic
  Monte Carlo path-generator machinery that would let you price a bespoke path-dependent
  payoff under those processes is not exposed in the Python wrapper (it lives in C++
  `MakeMC*` engine factories bound only for specific instruments). So there is no reference
  to benchmark an autocallable against, *and* the Heston/Merton MC paths had to be
  hand-written — which is why the two new path simulators are anchored to QuantLib-validated
  transform prices (`HestonFFTEngine`, `MertonClosedFormEngine`) instead. Same "the
  primitives exist, the product doesn't" category as the HRP/BL and OOS-covariance gaps.
- **The scientific stack ships the plumbing, not the PM construction methods (step 11).**
  `scipy.cluster.hierarchy` gives the linkage/leaf-order clustering and numpy/scipy the
  linear algebra, but neither ships **HRP** or **Black–Litterman** as a construction rule —
  those live only in dedicated portfolio libraries (PyPortfolioOpt, riskfolio-lib). Same
  "the primitives exist, the method doesn't" category as the OOS covariance-estimator gap;
  implementing the three HRP stages and the BL master formula on top of the scipy plumbing
  is exactly the demonstrable skill (and lets both plug into the repo's own backtest +
  validity layer, which those libraries do not ship).
- **QuantLib's FD engine exposes no vega/rho (step 10).** `FdBlackScholesVanillaEngine`
  provides `delta()`, `gamma()` and `theta()` off its grid but raises "vega not provided" /
  "rho not provided" — the volatility- and rate-sensitivities are simply not computed by
  the FD engine (they need re-solves, which QuantLib leaves to the caller). So the PDE
  vega/rho benchmark had to fall back to the analytic Greeks as the anchor (the delta/
  gamma/theta QuantLib cross-check still stands). A concrete "the reference is missing the
  quantity, not wrong" finding — the same category as the ES-backtest / FRTB-PLA gaps.
- **Streamlit Community Cloud dependency handling (step 8b, deploy).** Cloud installed
  from `pyproject.toml` **via Poetry's main dependency group only** — it **ignored
  `requirements.txt` entirely and did not install optional extras**, so the `[app]`
  extra's `plotly` was never present and the app crashed on `import plotly.graph_objects`.
  Fix was to declare the UI deps in the main `dependencies` (not an extra) and delete the
  dead `requirements.txt`. Second gotcha: after pushing the fix, the deploy **still failed
  from a stale build container caching the old dependency set** — a **manual reboot of the
  app from the Streamlit Cloud dashboard** was required to force a clean reinstall. Lesson
  for any future redeploy: declare deploy-required deps in the pyproject main group, and
  if a dep change doesn't take, reboot the app (not just re-push) to bust the cache.
- **Backtest-validity layer absent from mainstream backtesters (Phase 2).** The
  popular open-source backtesters (`backtrader`, `vectorbt`, `zipline`, `bt`) ship the
  *engine* — signal → weights → P&L curve — but not the layer that answers *is this
  curve real?*. The Deflated Sharpe Ratio, PBO/CSCV, purged-embargoed CV and MinTRL are
  López de Prado's, and the one library that bundled them (`mlfinlab`) went
  closed-source/commercial. So the exact deliverable a model-validation reviewer cares
  about — deflating a backtest for the number of trials and testing selection
  robustness — is the "missing, not wrong" gap this pillar fills, and its own
  correctness is proved on planted known-truth (noise flagged, signal survives).
- **DSR and PBO answer different questions, and can (correctly) disagree (Phase 2).** On
  the real FF grid, the best net strategy was DSR-significant (0.998) *and* high-PBO
  (0.85). Not a bug: DSR asks whether the Sharpe *magnitude* is real after multiple
  testing (here yes — an industry premium), PBO whether the *selection* among
  near-identical configs is repeatable (here no). A tool that reports only one metric
  hides half the verdict; reporting both is the point.
- **Hosmer–Lemeshow degrees of freedom (step 3).** Many implementations hardcode
  `dof = G − 2`. That convention is derived for a model *fitted on the same
  sample*; when validating externally-supplied PDs (true/regulatory/vendor PDs —
  the standard model-validation situation) the null is χ²(G), and the G−2
  convention **over-rejects** (measured 11.5% at nominal 5%). Our
  `hosmer_lemeshow` exposes `dof` and documents both nulls; the size study proves
  the difference.
- **ES backtesting (step 1).** ES is not elicitable (Gneiting 2011), so the naive
  count-based backtest used for VaR does not transfer; most risk libraries simply
  omit ES backtests. Acerbi–Székely with a Monte-Carlo null fills the gap, with
  its own size/power measured.
- **No QuantLib Merton engine in the Python wrapper (Phase 4, step 5).**
  `Merton76Process` exists but no jump-diffusion pricing engine is exposed, so
  there is no reference to benchmark against — the closed-form-vs-FFT
  self-validation (~2e-7) had to carry the effective challenge instead.
- **SHAP output-scale ambiguity (step 4).** `shap.TreeExplainer` explains the
  **log-odds margin** for `HistGradientBoostingClassifier` while users naturally
  compare against `predict_proba` — the additivity identity then fails silently
  (nothing errors; the attributions just don't sum to anything meaningful,
  max error ≈ 5.9 on our book). `check_local_accuracy` exists precisely to make
  this loud; the report demonstrates the failure mode explicitly.
- **QuantLib's default `AnalyticHestonEngine` at short expiry (Phase 4, step 4b).**
  An apparent ~1.9e-2 benchmark "error" at T=0.1 decomposed into (i) a day-count
  artifact (`round(365·0.1)` = 36 days ≈ 0.0986yr, not 0.1) and (ii) QuantLib's
  *default* integration being the less accurate side at short maturity: an
  independent scipy-quadrature truth confirmed our Carr–Madan FFT exact to ~1e-13
  there. Benchmarks therefore use integer-day maturities — and "the reference
  disagreed because the reference was coarser" is itself a validation finding.
- **FRTB PLA absent from open-source risk tooling (step 5).** The P&L-attribution
  test is a regulatory eligibility gate banks implement in-house; no mainstream
  open-source risk library ships it (same "missing, not wrong" category as the
  ES-backtest gap). Implementing it required only reusing the derivatives-risk
  full-reval-vs-sensitivities P&L already built — the plumbing was there; what was
  missing was the regulatory framing (metrics, published thresholds, zone
  aggregation), which is exactly the demonstrable skill.
- **No OOS covariance-estimator validation in mainstream libraries (factor
  stage 1/2).** `sklearn.covariance` ships the *estimators* (LedoitWolf, OAS) and
  `statsmodels` the regressions, but neither ships the layer that answers *which
  estimator forecasts realized risk better out of sample* — the actual
  model-validation question. That layer (stage 2) is the factor package's reason to
  exist; same "missing, not wrong" category.
- **Ken French CSV parsing quirks (factor stage 1, data plumbing).** The library's
  files are deceptively hostile to naive parsing: (i) multi-line prose preambles
  that *contain commas*, so "first comma line = header" grabs a sentence; the
  header is the last comma line *before* the first data row. (ii) A single file
  concatenates several monthly blocks with the *same* `YYYYMM` date format
  (value-weighted returns, then equal-weighted, then firm counts, then average
  dollar sizes) — a YYYYMM filter alone silently mixes returns with firm-size
  dollars and produces betas of ~100 and 36000% specific vols. Fix: take only the
  first contiguous monthly block. A concrete "real data is messy; validate the
  ingest by economic smell test" finding (the fixed betas are economically sane).

## Open design notes

- **No-short-sale is covariance shrinkage (cross-pillar, Jagannathan–Ma 2003).** The
  long-only minimum-variance portfolio on any Σ equals the *unconstrained* GMV of
  Σ̃ = Σ − (μ𝟙ᵀ + 𝟙μᵀ) (μ = the KKT multiplier on w≥0, recoverable from the primal via
  λ = wᵀΣw, μ = Σw − λ𝟙). Consequence: the sample covariance's error-maximiser failure is
  an *unconstrained* phenomenon; long-only regularises it (23.0% → 11.6% OOS vol on FF),
  so `minvar/sample` winning the long-only backtest does not contradict factor stage 2.
  Pinned by `tests/portfolio/test_jagannathan_ma.py`.
- **`LinearFactorModel` base extracted on the second consumer (step 13).** The Σ=BFBᵀ+D
  assembly and risk decomposition now live in a shared `LinearFactorModel` base;
  `FactorRiskModel` (observable, regression loadings) and `StatisticalFactorModel` (PCA
  loadings) differ only in their `fit` and their extra fields. Done per CLAUDE.md §2 (extract
  on the *second* use, not up front) — the statistical model was that second consumer. All
  construction is via `.fit()` with kwargs, so the dataclass-inheritance field reordering is
  invisible to callers; the 36 pre-existing factor tests pin the observable model unchanged.
- **`statarb` is a top-level package, and the Johansen critical values are embedded (step
  14).** Placed at top level (not under `portfolio`) because it is the signal-research stage
  *feeding* portfolio construction, the same "shared upstream" rationale as `factor/`. The
  Johansen eigenvalue procedure is hand-implemented (the statistical content), but the
  critical values are the published Osterwald–Lenum tables *embedded* as constants — the
  standard practice (statsmodels does the same); a test guards the embedded values against
  statsmodels' to ~0.02 so a transcription slip cannot pass. The OU estimator reports the raw
  fit even for a near-unit-root series (huge half-life) rather than forcing an arbitrary
  "not mean-reverting" cutoff — the enormous half-life is itself the screen.
- **Hull–White fits the curve without ever forming θ(t); short-rate MC integrates a
  discount-factor bias, not a marginal one (step 18).** HW's `from_curve` reproduces the term
  structure exactly using only the curve's `f(0,t)` (via `P^M(0,T)/P^M(0,t)` in the bond
  formula and `α(t)=f(0,t)+σ²/2a²(1-e^{-at})²` in the simulation) — the explicit drift
  `θ(t)=∂f/∂t + a f + …` is *never* computed, dodging the noisy `f'` an interpolated curve would
  give. All models simulate with the **exact transition law** (Gaussian / non-central χ²), so
  the marginals carry no time-stepping bias; the only Monte Carlo bias is in the **trapezoidal
  approximation of ∫r ds** for the discount factor, which shrinks with more steps (verified: the
  ~2-SE gap at 300 steps tightens toward 0 at 600) — so the analytic-vs-MC check uses a 4-SE
  tolerance and enough steps, and the *terminal-rate* marginal is checked separately against the
  closed-form mean/variance to pin the simulation exactly. Calibration fits `(a,b,σ,r0)` (r0
  free, not pinned to the interpolation-dependent `f(0,0)`), which is what lets a
  Vasicek-generated curve be recovered to <1e-6.
- **Iterative bootstrap for non-local interpolation, and monotone-zeros ≠ positive-forwards
  (step 17).** A *local* interpolation (linear, log-linear) lets a single sequential pass
  reprice every input exactly; a *non-local* cubic spline does not, because adding a later
  pillar shifts the interpolant at an earlier swap's intermediate coupon dates and knocks it off
  par. So the bootstrap does a sequential first pass then **sweeps** the swap pillars against the
  full curve until every instrument reprices to ~1e-13 (the standard iterative bootstrap; a
  no-op for local schemes). Separately, the curve interpolates a *quantity* (zeros or
  log-discounts) chosen by the scheme, and each scheme owns the value→discount→forward calculus.
  The honest headline caveat: a PCHIP-*monotone* interpolation on the **zero rates** preserves
  the monotonicity of the zeros but **not** the positivity of the **forwards** (which depend on
  `z + t·z'`), so it can still produce negative forwards — the reason Hagan–West interpolate the
  forwards directly. Robust (log-linear-discount) beats smooth for a curve that gets
  differentiated.
- **Pairs backtest is event-driven, not weights-rebalance (step 16).** The portfolio
  `walk_forward_backtest` holds target weights over a fixed rebalance schedule; a z-score pairs
  strategy flips position on signal *crossings*, so shoehorning it into the weights engine would
  misrepresent it. Instead the pairs backtest is its own event-driven loop but **reuses the
  parts that genuinely fit** — `ProportionalCosts` and, crucially, the DSR/PBO/PSR validity
  layer (which operate on the return series, not on weights). The Kalman `method` trades the
  *level* spread `y − βₜ·x` with the filtered (causal) βₜ, not the filter's raw innovation: the
  innovation is white by construction (no mean-reversion level to trade), whereas the level
  spread retains the deviation-from-equilibrium the z-score rule needs; the Kalman contribution
  is the *drifting* hedge ratio, which is what helps when the relationship moves.
- **Kalman hedge ratio: 2-D state with a diffuse prior, tuning knob exposed (step 15).** The
  latent state is `[hedge_ratio, intercept]` (a drifting intercept as well as slope, matching
  the EG `trend="c"` regression) following a random walk (transition = identity), so "predict"
  only inflates the covariance by the process noise. A large `initial_cov` (diffuse prior)
  makes the estimate lock on within a burn-in regardless of the zero starting guess (the real
  demo drops the first 36 months). `process_var`/`obs_var` are required parameters, not
  defaulted to a magic value — their ratio is the responsiveness knob and there is no
  universally correct setting, so the choice is the caller's and is documented. The reported
  `spread` is the one-step-ahead innovation `y_t − H_t β_{t−1}` (the tradeable dynamic spread),
  and `hedge_ratio_var` (= `P_t[0,0]`) gives the uncertainty band.
- **Correlation-PCA (not covariance-PCA) is the deliberate choice (step 13).** Standardising
  to unit variance before the eigendecomposition (i) makes the Marchenko–Pastur bulk edges
  clean (σ²=1 for i.i.d. noise), the whole point of the RMT cutoff, and (ii) makes the
  reconstruction preserve the sample variances exactly on the diagonal (kept + dropped
  communality = 1), so only the off-diagonal cross-correlations are approximated. `F = I_k`
  because the PCs are orthonormal with their variance folded into the loadings.
- **Portfolio validity layer operates on return *matrices*, decoupled from the
  backtester (Phase 2).** `overfitting.py` (DSR/PBO) takes a `(T, N)` trial-return
  matrix, not a backtest object — so it is testable on synthetic known-truth without
  running any construction, and the report can assemble the six strategy net-return
  series into the matrix and interrogate the *selection*. The return series is the seam,
  same posture as the risk pillar's P&L series.
- **Risk parity takes no general `PortfolioConstraints` (Phase 2).** Spinu's convex
  log-barrier ERC is solved unconstrained then renormalised (`w = y / 𝟙ᵀy`), which is
  intrinsic to the formulation — so position/turnover constraints can't be layered on
  without breaking the equal-risk property. Documented in the docstring; min-variance
  and mean-variance carry the full constraint set. Revisit only if a constrained-ERC
  variant is actually needed.
- **cvxpy typed as `Any` at the seam (Phase 2).** cvxpy ships no stubs (mypy override,
  ignore_missing_imports); the three private helpers that touch `cvxpy` objects
  (`_cvxpy`, `_linear_constraints`, `_solve`) annotate those params `Any` rather than
  scattering `# type: ignore`, keeping the public constructors fully typed.
- **Ignored-vol market carrier — RESOLVED (step 4a).** `implied_volatility` now
  takes a `Market` (spot, rate, div); there is no placeholder vol to ignore. The
  `Market` carrier is shared by `BlackScholesProcess` and `HestonProcess`.
- **Autocallable MC is plain (no antithetic/control variate), price-then-diagnostics (step
  12).** The engine runs plain seeded Monte Carlo and reports the SE, rather than reusing the
  antithetic/control-variate paths the BS-only engines have. Deliberate: the payoff and the
  path simulators must be *uniform* across BS/Heston/Merton, and antithetic pairing does not
  compose cleanly with the Poisson jumps (Merton) or the correlated variance draws (Heston),
  so keeping it plain keeps one code path across all three processes; the SE is small enough
  (~2e-4 at 400k paths) that the headline is >8 SE regardless. The `AutocallableResult`
  carries the autocall-probability breakdown alongside the price so the diagnostics come from
  the same simulation, not a second pass. **Heston Euler bias**: the full-truncation scheme
  has a small upward-converging discretisation bias in `heston_substeps` (0.989→0.992 over
  16→128 on the headline note); it only makes the "flat vol overprices" gap *more*
  conservative, so 64 sub-steps is used for the report and the direction is documented.
- **`estimate()` vs `npv` for MC stats.** The standard error is exposed via
  `MonteCarloEngine.estimate()` rather than threading a stats flag through the
  generic `npv`/`PricingEngine` seam. Deliberate; revisit only if other engines
  need to return stats.
- **mypy targets 3.12** (runtime is 3.11+) because current numpy stubs use the
  3.12 `type` statement; ruff `target-version = "py311"` guards 3.11 syntax.
- **Shared Carr–Madan transform (step 5).** `engines/_carr_madan.py` holds the
  model-agnostic `carr_madan_call_price(cf, ...)`; both `HestonFFTEngine` and
  `MertonFFTEngine` build a CF closure and call it. Extracted on the *second*
  consumer (CLAUDE.md §2), not up front.
- **No QuantLib Merton engine.** This QuantLib build exposes `Merton76Process` but
  not a wrapped jump-diffusion engine, so Merton has no QuantLib benchmark; the
  closed-form-vs-FFT agreement (~2e-7) is the effective challenge instead.

## How to resume

1. Run the full gate: `ruff format --check . && ruff check . && mypy quantica && pytest`
   (add `-m benchmark` for the QuantLib cross-checks; needs the `benchmark` extra).
2. Skim `git log --oneline` for the last coherent state.
3. Re-read `CLAUDE.md` (durable brief) and `.claude/skills/numerical-validation/SKILL.md`
   (the validation protocol every new numerical method must pass).
