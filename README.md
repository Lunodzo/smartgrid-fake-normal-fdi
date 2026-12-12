# Fake-normal and temporally consistent FDI attacks: IEEE 14-bus case study

A small, reproducible example of how false data injection (FDI) attacks can evade both classical and machine-learning detectors in power-system state estimation, and what happens physically when they do.

On the IEEE 14-bus system it shows:

- **(A)** a generative "fake-normal" attack that evades both a χ² bad-data detector and an autoencoder;
- **(B)** an attack consistent with both the measurement model **H** and the system dynamics **A**, which evades a Kalman-filter innovation test;
- **(C)** the physical line overload that follows when the operator dispatches generation using the manipulated estimate.

This code accompanies the paper *Adversarial Artificial Intelligence Threats in Smart Energy Grids: When Learning Systems Learn from the Attacker* (Ndibwile, Ntung and Mwinuka; submitted to **Energy Reports**, under review). It reproduces every number, figure and table in the paper's illustrative numerical example.

## Relation to the paper

The paper reviews how adversarial AI threatens learning-based monitoring and control in smart grids, and introduces "fake-normal" attacks: manipulated data built to look like normal operation. The code turns its main arguments into a worked example, using the same notation (z = Hx + e for measurements, x_(t+1) = A x_t + w_t for dynamics, a = Hc for stealth attacks).

| Idea in the paper | Where it appears in the code |
|---|---|
| Static and dynamic state estimation models | Measurement model **H** (all parts); Kalman filter with dynamics **A** (Part B) |
| Classical stealth false data injection, a = Hc, invisible to residual-based bad-data detection | Part A: classical stealth attack against the χ² detector |
| Learning-based detectors that model "normal" behaviour | Part A: the autoencoder detector |
| Generative (fake-normal) attacks that mimic normal data | Part A: Gaussian-mixture attacker, a = H(x_fake − x_true) |
| Detection envelope: detectability depends on attack magnitude for unstructured attacks, but not for stealth attacks | `figA2_detection_envelope` |
| Attacks that must satisfy both the measurement model and the system dynamics | Part B: temporally consistent attack, c_t = A c_(t−1) + δ |
| The cyber–physical feedback loop: corrupted data, wrong decision, physical consequence | Part C: dispatch on the manipulated estimate and the resulting line overload |

The numbers reported in the paper are exactly those written to `outputs/results_summary.json` and `outputs/tables/`.

## Quick start

```bash
git clone https://github.com/<user>/smartgrid-fake-normal-fdi.git
cd smartgrid-fake-normal-fdi
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python3 case_study.py outputs
```

It runs in about 25 seconds on a laptop. All randomness is seeded (seed 2026), so every run gives identical numbers. Tested with Python 3.13, NumPy 2.4, SciPy 1.18, scikit-learn 1.9, matplotlib 3.11 and pandapower 3.5.

## Repository contents

```
case_study.py          the whole experiment: model, attacks, detectors, figures, tables
requirements.txt       Python dependencies
outputs/
  figures/             PNG (300 dpi) and PDF (vector) versions of every figure
  tables/              each table as CSV and as LaTeX (booktabs)
  results_summary.json every reported number, plus all settings and thresholds
CITATION.cff           citation information
LICENSE                MIT licence
```

## The set-up in plain words

- **Grid:** the IEEE 14-bus test system, using the simplified "DC" power-flow model (real power and voltage angles only). The script checks itself against pandapower's own IEEE 14-bus model; the line flows agree to within 1e-13 MW.
- **Meters:** 34 measurements (all 20 line flows and all 14 bus injections), each with 1 MW of noise. The operator estimates 13 voltage angles from them by weighted least squares, using the linear model z = Hx + e.
- **Detectors:** both are tuned so that, with no attack, they raise a false alarm 1% of the time.
  - a classical χ² bad-data detector, which raises an alarm when the measurement residual is too large;
  - an autoencoder, a small neural network trained only on normal data that raises an alarm when it cannot rebuild a measurement well ("learned normality").
- **Attacker's goal:** hide flow on line 2–4, so the operator thinks the line has more spare capacity than it really has.

## What each part shows

| Part | Question | Outputs | Headline result |
|---|---|---|---|
| A | Can attack data that looks normal evade a learning-based detector? | `figA1_detection_rates`, `figA2_detection_envelope`, `tableA_static_detection` | The autoencoder catches every classical stealth attack (100%) that the χ² test misses, but **neither detector catches the fake-normal attack (1.4% and 1.2%, about the false-alarm level)**. |
| B | Can an attack satisfy both **H** and **A** and evade dynamic state estimation? | `figB_kalman_temporal_attack`, `figB2_impact_stealth_tradeoff`, `tableB_temporal_attacks` | Both attacks hide about 8 MW. The one-step attack sets off per-step Kalman alarms 79% of the time and windowed alarms 100% of the time. The **temporally consistent** attack sets off per-step alarms 3% of the time and windowed alarms 8.5% of the time. |
| C | What does a corrupted estimate do to the physical grid? | `figC_cyber_physical_impact`, `tableC_cyber_physical` | Dispatch based on the manipulated estimate loads line 2–4 to **113% of its limit**, while the operator sees 97% and **no alarm** is raised. |

### Part A: how the fake-normal attacker works
A classical stealth attack adds a = Hc to the measurements, so the residual test cannot see it. The fake-normal attacker goes further. It records normal load patterns and fits a generative model (a Gaussian mixture, a simple stand-in for GANs or diffusion models). It then draws synthetic load patterns that:
- are typical (above the 25th percentile of likelihood);
- have the same total load as reality;
- obey the power-flow equations.

It picks the pattern that hides the most flow and injects a = H(x_fake − x_true). Because the corrupted measurements are a genuine normal-looking grid state, the autoencoder cannot tell them apart from real data.

There is a trade-off. In a single snapshot, a fake-normal attack can hide only about 3 MW, because it has to stay inside normal variability; a classical stealth attack can hide 15 MW but gets caught by the autoencoder. Part B shows how an attacker gets round this limit.

### Part B: what "temporally consistent" means
The operator tracks the grid with a Kalman filter using the dynamic model x_(t+1) = A x_t + w_t and checks each prediction error (the innovation) against an alarm threshold. Each step, the attacker adds a small push δ and lets the earlier bias evolve with the same dynamics: c_t = A c_(t−1) + δ, with a_t = H c_t. Each push is load-shaped and smaller than the Kalman filter's own uncertainty, so every step looks like ordinary load fluctuation. The bias builds up to about 8 MW. `figB2_impact_stealth_tradeoff` sweeps the size of the push: at any amount of hidden flow, the consistent attack is far harder to detect than a one-step attack.

### Part C: closing the loop
At the end of Part B the operator runs an economic dispatch (DC optimal power flow) using the Kalman estimate. Line 2–4 is limited to 50 MW. Because the estimate under-reports the flow, the dispatch sends more power from the cheap generators near bus 1. The real flow then reaches 56.5 MW (113%), while the operator's screen shows 48.6 MW and no alarm is active.

## Settings

All settings are defined near the top of each part in `case_study.py`.

| Setting | Value | Why |
|---|---|---|
| Meter noise σ | 1 MW | Typical SCADA accuracy for this grid size |
| Load variability | 12% per bus around a system-wide level of 70–105% | Realistic spread for feeder-level loads |
| Load dynamics | ρ = 0.95, 3% per-step noise (about 10% stationary) | Gives A = ρI and a physically derived process-noise covariance Q |
| Detector thresholds | 1% false-alarm rate for all detectors | So the detectors are compared fairly |
| Windowed Kalman test | 20-step sliding sum of the NIS statistic | A stronger defender than a per-step test |
| Line 2–4 limit (Part C) | 50 MW | So the line is congested in normal operation |

Generator costs and line limits in Part C are illustrative values, because the IEEE 14-bus case has no line ratings.

## Limitations

This is an illustrative example, not a full benchmark. It uses a linear DC model, a simple Gaussian-mixture generator, and an attacker that knows H, A and the noise statistics. Stronger generative models or a nonlinear AC model would change the numbers but not the mechanisms shown.

## References

- Zimmerman, Murillo-Sánchez & Thomas (2011). MATPOWER. *IEEE Trans. Power Systems* 26(1). Source of the IEEE 14-bus data.
- Thurner et al. (2018). pandapower. *IEEE Trans. Power Systems* 33(6). Used to validate the DC model.
- Stott, Jardim & Alsaç (2009). DC power flow revisited. *IEEE Trans. Power Systems* 24(3).
- Abur & Gómez Expósito (2004). *Power System State Estimation: Theory and Implementation*. Marcel Dekker.
- Wang et al. (2020). Detection of FDI attacks using the autoencoder approach. *PMAPS 2020*.
- Kim, Tong & Thomas (2015). Subspace methods for data attack on state estimation. *IEEE Trans. Signal Processing* 63(5).
- Kwon, Liu & Hwang (2013). Stealthy deception attacks on cyber-physical systems. *ACC 2013*.
- Tunga, Murguia & Ruths (2018). Tuning windowed chi-squared detectors for sensor attacks. *ACC 2018*.
- Yuan, Li & Ren (2011). Modeling load redistribution attacks in power systems. *IEEE Trans. Smart Grid* 2(2).
- Liang, Sankar & Kosut (2016). Consequences of FDI attacks on power system state estimation. *IEEE Trans. Power Systems* 31(5).
- Pedregosa et al. (2011). Scikit-learn: machine learning in Python. *JMLR* 12. Autoencoder and Gaussian mixture.

## Licence and citation

Released under the MIT licence (see `LICENSE`). If you use this code, please cite the article; see `CITATION.cff`.
