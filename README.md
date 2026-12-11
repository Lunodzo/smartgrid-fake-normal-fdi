# Fake-normal and temporally consistent FDI attacks: IEEE 14-bus case study

Code accompanying the illustrative numerical example in:

> *Adversarial Artificial Intelligence Threats in Smart Energy Grids: When Learning Systems Learn from the Attacker*, submitted to **Energy Reports** (under review).

It shows, on the IEEE 14-bus system, (A) a generative "fake-normal" attack that evades both a χ² bad-data detector and an autoencoder, (B) an attack consistent with both the measurement model **H** and the dynamics **A** that evades a Kalman-filter innovation test, and (C) the resulting physical line overload after economic re-dispatch.

## Quick start

```bash
git clone https://github.com/<user>/smartgrid-fake-normal-fdi.git
cd smartgrid-fake-normal-fdi
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python3 case_study.py outputs
```

Runs in about 25 seconds on a laptop. All randomness is seeded (seed 2026), so the numbers match the paper exactly. Tested with Python 3.13, NumPy 2.4, SciPy 1.18, scikit-learn 1.9, matplotlib 3.11 and pandapower 3.5.

## The set-up in plain words

- **Grid:** the IEEE 14-bus test system, using the simplified "DC" power-flow model (real power and voltage angles only). The script checks itself against pandapower's own IEEE 14-bus model; the line flows agree to within 1e-13 MW.
- **Meters:** 34 measurements (all 20 line flows and all 14 bus injections), each with 1 MW of noise. The operator estimates 13 voltage angles from them.
- **Detectors:** both are tuned so that, with no attack, they raise a false alarm 1% of the time.
  - the classical χ² bad-data detector (Eq. 5);
  - an autoencoder, a small neural network trained only on normal data that raises an alarm when it cannot rebuild a measurement well (the "learned normality" the paper talks about).
- **Attacker's target:** hide flow on line 2–4, so the operator thinks the line has more spare capacity than it really has.

## What each part shows

| Part | Topic | Figures / tables | Headline result |
|---|---|---|---|
| A | Fake-normal example | Fig A1, Fig A2, Table A | The autoencoder catches every classical stealth attack (100%) that the χ² test misses, but **neither detector catches the fake-normal attack (1.4% and 1.2%, about the false-alarm level)**. |
| B | Attack consistent with both **H** and **A** | Fig B, Fig B2, Table B | Both attacks hide about 8 MW. The one-step attack sets off per-step Kalman alarms 79% of the time and windowed alarms 100% of the time. The **temporally consistent** attack sets off per-step alarms 3% of the time and windowed alarms 8.5% of the time. |
| C | Cyber–physical loop | Fig C, Table C | Dispatch based on the manipulated estimate loads line 2–4 to **113% of its limit**, while the operator sees 97% and **no alarm** is raised. |

### Part A: how the fake-normal attacker works
The attacker records normal load patterns and fits a generative model (a Gaussian mixture, a simple relative of the GANs and diffusion models in Section 5.4). It draws synthetic load patterns that:
- are typical (above the 25th percentile of likelihood);
- have the same total load as reality;
- obey the power-flow equations.

It then picks the pattern that hides the most flow and injects a = H(x_fake − x_true). Because the injected data is literally a "normal" grid state, the autoencoder cannot tell it apart.

There is a trade-off worth stating here. In a single snapshot, a fake-normal attack can hide only about 3 MW, because it has to stay inside normal variability; a classical stealth attack can hide 15 MW but gets caught by the autoencoder. Part B shows how an attacker gets round this limit.

### Part B: what "temporally consistent" means
Each step the attacker adds a small push δ and lets the earlier bias evolve with the grid dynamics: c_t = A c_(t−1) + δ, which is exactly the form of Eq. (3). Each push is load-shaped and smaller than the Kalman filter's own uncertainty, so every step looks like ordinary load fluctuation. The bias builds up to about 8 MW. Fig B2 sweeps the size of the push: at any amount of hidden flow, the consistent attack is far harder to detect than a one-step attack.

### Part C: closing the loop
At the end of Part B the operator runs an economic dispatch (DC optimal power flow) using the Kalman estimate. Line 2–4 is limited to 50 MW. Because the estimate under-reports the flow, the dispatch sends more power from the cheap generators near bus 1. The real flow then reaches 56.5 MW (113%), while the operator's screen shows 48.6 MW and no alarm is active.

## Settings to note

| Setting | Value | Why |
|---|---|---|
| Meter noise σ | 1 MW | Typical SCADA accuracy for this grid size |
| Load variability | 12% per bus around a system-wide level of 70–105% | Realistic spread for feeder-level loads |
| Load dynamics | ρ = 0.95, 3% per-step noise (about 10% stationary) | Gives A = ρI and a physically derived Q |
| Detector thresholds | 1% false-alarm rate for all detectors | So the detectors are compared fairly |
| Windowed Kalman test | 20-step sliding sum of the NIS statistic | A stronger defender than a per-step test |
| Line 2–4 limit (Part C) | 50 MW | So the line is congested in normal operation |

Generator costs and line limits in Part C are illustrative values (the IEEE 14-bus case has no line ratings);

## Licence and citation

Released under the MIT licence (see `LICENSE`). If you use this code, please cite the article; see `CITATION.cff`.
