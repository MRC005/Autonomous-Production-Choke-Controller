"""
identify_model.py

Runs the full identification pipeline:

  1. Open-loop staircase step test (identification data).
  2. Fit quadratic steady-state gain curves per variable (model.py).
  3. Estimate the shared time constant tau from a single isolated step
     (run separately from the staircase so the estimate isn't contaminated
     by whatever step sizes the staircase happens to use).
  4. Validate the fitted model against a held-out step sequence that was
     not part of the identification staircase, using a fresh simulator
     seed (different noise realization).

identify() is the single entry point used by app.py / main.py:

    model, data, step_data, tau = identify()
"""
import numpy as np

from simulator import WellSimulator
from step_tests import run_step_test, steady_state_points
from model import WellModel, VARS

# Identification staircase - ten steps across the full range, each held long
# enough to settle. The identified tau came out at ~1 hr, so 10 hr/step is
# comfortably more than 15x that, with margin to spare.
CHOKE_SEQUENCE = [5, 15, 25, 35, 45, 55, 65, 75, 85, 95]
HOURS_PER_STEP = [10] * len(CHOKE_SEQUENCE)

# Held-out validation sequence - deliberately not part of the staircase above.
VALIDATION_SEQUENCE = [20, 50, 80, 45]
VALIDATION_HOURS = [15] * len(VALIDATION_SEQUENCE)


def estimate_tau(seed=1):
    """
    Isolated step response (30% -> 60% choke) used only to estimate tau, kept
    separate from the identification staircase.
    """
    sim = WellSimulator(seed=seed)
    # settle at 30% first
    for _ in range(20):
        Q0, WHP0, FLP0, BHP0 = sim.step(30.0)
    x0 = dict(Q=Q0, WHP=WHP0, FLP=FLP0, BHP=BHP0)

    t, Q, WHP, FLP, BHP = [], [], [], [], []
    for h in range(1, 21):
        Qm, WHPm, FLPm, BHPm = sim.step(60.0)
        t.append(h)
        Q.append(Qm); WHP.append(WHPm); FLP.append(FLPm); BHP.append(BHPm)

    x_ss = dict(Q=np.mean(Q[-3:]), WHP=np.mean(WHP[-3:]), FLP=np.mean(FLP[-3:]), BHP=np.mean(BHP[-3:]))

    # Use the variable with the cleanest signal-to-noise (Q) to fit tau -
    # WHP/BHP/FLP give consistent estimates but Q settles most cleanly.
    m = WellModel()
    tau = m.fit_time_constant(t, Q, x0["Q"], x_ss["Q"])
    return tau, dict(t=np.array(t), Q=np.array(Q), WHP=np.array(WHP),
                      FLP=np.array(FLP), BHP=np.array(BHP), x0=x0, x_ss=x_ss)


def validate(model, seed=2):
    """
    Run the held-out validation sequence on a fresh simulator instance and
    compare the model's short-horizon predictions (re-anchored to the true
    state at the start of each block, exactly the way the controller uses
    the model) against what the simulator actually produced.
    """
    sim = WellSimulator(seed=seed)
    true_log = {k: [] for k in ["t"] + VARS}
    pred_log = {k: [] for k in VARS}

    t = 0
    Q, WHP, FLP, BHP = sim.step(0.0)  # start shut-in
    state = dict(Q=Q, WHP=WHP, FLP=FLP, BHP=BHP)

    for u, hold in zip(VALIDATION_SEQUENCE, VALIDATION_HOURS):
        anchor = dict(state)  # re-anchor at the start of this block
        for h in range(1, hold + 1):
            t += 1
            Q, WHP, FLP, BHP = sim.step(u)
            state = dict(Q=Q, WHP=WHP, FLP=FLP, BHP=BHP)
            true_log["t"].append(t)
            for var in VARS:
                true_log[var].append(state[var])

            pred = model.predict_trajectory(anchor, u, horizon_hours=h)
            for var in VARS:
                pred_log[var].append(pred[var])

    rmse = {var: float(np.sqrt(np.mean((np.array(true_log[var]) - np.array(pred_log[var])) ** 2)))
            for var in VARS}

    return {k: np.array(v) for k, v in true_log.items()}, {k: np.array(v) for k, v in pred_log.items()}, rmse


def identify(seed=0):
    """
    Full pipeline entry point.
    Returns (model, steady_state_data, step_data, tau).
    """
    step_data = run_step_test(CHOKE_SEQUENCE, HOURS_PER_STEP, seed=seed)
    ss_data = steady_state_points(step_data, CHOKE_SEQUENCE, HOURS_PER_STEP)

    model = WellModel()
    model.fit_steady_state(CHOKE_SEQUENCE, ss_data)

    tau, _ = estimate_tau(seed=seed + 1)
    model.tau = tau

    return model, ss_data, step_data, tau


if __name__ == "__main__":
    model, ss_data, step_data, tau = identify()
    print(f"Identified tau = {tau:.2f} hr")
    for var in VARS:
        c = model.coeffs[var].coefficients
        print(f"{var}_ss(u) = {c[0]:.4f}u^2 + {c[1]:.3f}u + {c[2]:.3f}")

    true_log, pred_log, rmse = validate(model)
    print("Validation RMSE:")
    for var in VARS:
        print(f"  {var}: {rmse[var]:.3f}")
