"""
scenarios.py

Closed-loop demonstration of the controller against the three scenarios
required by the problem statement:

  Scenario A - Startup to Target   : shut-in well -> single fixed target.
  Scenario B - Target Tracking     : target steps up partway through the run.
  Scenario C - Infeasible Target   : requested rate the well cannot reach
                                      safely - controller should settle at
                                      the maximum achievable safe rate.

run_scenario() loops read-measurement / compute-choke / step-simulator once
per hour and logs everything for plotting and summary reporting.
"""
import numpy as np
import matplotlib.pyplot as plt

from simulator import WellSimulator, SAFETY_LIMITS, CHOKE_LIMITS
from controller import ChokeMPC

SCENARIOS = {
    "A": dict(name="Startup to Target", target_schedule=[(0, 100)], total_hours=40),
    "B": dict(name="Target Tracking", target_schedule=[(0, 100), (30, 150)], total_hours=60),
    "C": dict(name="Infeasible Target", target_schedule=[(0, 220)], total_hours=40),
}


def _target_at(schedule, t):
    val = schedule[0][1]
    for start, tq in schedule:
        if t >= start:
            val = tq
    return val


def run_scenario(model, target_schedule, total_hours, u_start=0.0, seed=1,
                  horizon_hours=8):
    sim = WellSimulator(seed=seed)
    ctrl = ChokeMPC(model, SAFETY_LIMITS, CHOKE_LIMITS, horizon_hours=horizon_hours)
    u = u_start
    log = {k: [] for k in ["t", "u", "Q", "WHP", "FLP", "BHP", "target", "status"]}

    Q, WHP, FLP, BHP = sim.step(u)
    for t in range(1, total_hours + 1):
        target_Q = _target_at(target_schedule, t)
        measurement = dict(Q=Q, WHP=WHP, FLP=FLP, BHP=BHP)
        u, info = ctrl.next_choke(measurement, u, target_Q)
        Q, WHP, FLP, BHP = sim.step(u)

        log["t"].append(t); log["u"].append(u)
        log["Q"].append(Q); log["WHP"].append(WHP)
        log["FLP"].append(FLP); log["BHP"].append(BHP)
        log["target"].append(target_Q); log["status"].append(info["status"])

    return {k: (np.array(v) if k != "status" else v) for k, v in log.items()}


def summarize(name, log):
    final_Q = log["Q"][-5:].mean()
    target = log["target"][-1]
    max_move = np.max(np.abs(np.diff(log["u"])))
    violations = sum(
        np.sum((log[v] < SAFETY_LIMITS[f"{v}_min"]) | (log[v] > SAFETY_LIMITS[f"{v}_max"]))
        for v in ["WHP", "FLP", "BHP"]
    )
    line = (f"[{name}] target={target:.1f} final Q (avg last 5h)={final_Q:.2f} "
            f"max |choke move/step|={max_move:.2f}% constraint violations={int(violations)}")
    print(line)
    return dict(name=name, target=float(target), final_Q=float(final_Q),
                max_move=float(max_move), violations=int(violations))


def plot_scenario(log, title, save_path=None):
    L = SAFETY_LIMITS
    fig, axes = plt.subplots(6, 1, figsize=(9, 13), sharex=True)

    axes[0].plot(log["t"], log["target"], "k--", label="Target")
    axes[0].plot(log["t"], log["Q"], color="tab:blue", label="Actual Q")
    axes[0].set_ylabel("Oil Rate\n(bbl/hr)"); axes[0].legend(fontsize=8)

    axes[1].plot(log["t"], log["Q"], color="tab:blue")
    axes[1].set_ylabel("Oil Rate\n(zoom)")

    axes[2].plot(log["t"], log["WHP"], color="tab:green")
    axes[2].axhline(L["WHP_min"], color="r", ls=":"); axes[2].axhline(L["WHP_max"], color="r", ls=":")
    axes[2].set_ylabel("WHP (psi)")

    axes[3].plot(log["t"], log["FLP"], color="tab:orange")
    axes[3].axhline(L["FLP_min"], color="r", ls=":"); axes[3].axhline(L["FLP_max"], color="r", ls=":")
    axes[3].set_ylabel("FLP (psi)")

    axes[4].plot(log["t"], log["BHP"], color="tab:red")
    axes[4].axhline(L["BHP_min"], color="r", ls=":", label="Safety limit")
    axes[4].axhline(L["BHP_max"], color="r", ls=":")
    axes[4].set_ylabel("BHP (psi)"); axes[4].legend(fontsize=8)

    axes[5].step(log["t"], log["u"], where="post", color="tab:gray")
    axes[5].set_ylabel("Choke (%)"); axes[5].set_xlabel("Time (hr)")

    for ax in axes:
        ax.grid(alpha=0.3)
    fig.suptitle(title, fontsize=11)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=160, bbox_inches="tight")
    return fig


if __name__ == "__main__":
    from identify_model import identify
    model, _, _, tau = identify()
    print(f"Using identified tau = {tau:.2f} hr\n")

    for key, cfg in SCENARIOS.items():
        log = run_scenario(model, cfg["target_schedule"], cfg["total_hours"])
        summarize(f"Scenario {key}", log)
