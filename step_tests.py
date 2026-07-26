"""
step_tests.py

Open-loop step testing utilities. Before fitting any model, the well is
excited with a staircase of choke openings, each held long enough for the
response to settle, so the shape of the relationship between choke and each
measured variable can be seen directly rather than assumed.
"""
import numpy as np
import matplotlib.pyplot as plt

from simulator import WellSimulator


def run_step_test(choke_sequence, hours_per_step, seed=0, u_start=0.0):
    """
    Steps the simulator forward hour-by-hour through choke_sequence, holding
    each setpoint for the matching number of hours in hours_per_step.
    Logs t, u, Q, WHP, FLP, BHP.
    """
    sim = WellSimulator(seed=seed)
    log = {k: [] for k in ["t", "u", "Q", "WHP", "FLP", "BHP"]}

    t = 0
    u = u_start
    for setpoint, hold in zip(choke_sequence, hours_per_step):
        u = setpoint
        for _ in range(hold):
            t += 1
            Q, WHP, FLP, BHP = sim.step(u)
            log["t"].append(t)
            log["u"].append(u)
            log["Q"].append(Q)
            log["WHP"].append(WHP)
            log["FLP"].append(FLP)
            log["BHP"].append(BHP)

    return {k: np.array(v) for k, v in log.items()}


def steady_state_points(step_data, choke_sequence, hours_per_step, settle_frac=0.3):
    """
    Extract one steady-state sample per step (average over the last
    settle_frac of each hold window, so only the settled portion of the
    response is used for identification).
    """
    out = {var: [] for var in ["Q", "WHP", "FLP", "BHP"]}
    idx = 0
    for hold in hours_per_step:
        start = idx + int(hold * (1 - settle_frac))
        end = idx + hold
        for var in out:
            out[var].append(np.mean(step_data[var][start:end]))
        idx += hold
    return {var: np.array(vals) for var, vals in out.items()}


def plot_step_test(step_data, save_path=None):
    """Figure 1 - identification step test (staircase), 5 stacked panels."""
    fig, axes = plt.subplots(5, 1, figsize=(9, 11), sharex=True)
    panels = [
        ("u", "Choke Opening (%)", "tab:gray"),
        ("Q", "Oil Rate (bbl/hr)", "tab:blue"),
        ("WHP", "WHP (psi)", "tab:green"),
        ("FLP", "FLP (psi)", "tab:orange"),
        ("BHP", "BHP (psi)", "tab:red"),
    ]
    for ax, (var, label, color) in zip(axes, panels):
        ax.plot(step_data["t"], step_data[var], color=color, linewidth=1.2)
        ax.set_ylabel(label, fontsize=9)
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("Time (hr)")
    fig.suptitle("Identification Step Test (staircase)", fontsize=11)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=160, bbox_inches="tight")
    return fig
