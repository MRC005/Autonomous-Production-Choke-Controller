"""
plotting.py

Shared plotting helpers for figures that are not tied to a single scenario
run: fitted steady-state gain curves (Figure 2) and model validation
(Figure 3). Step-test and scenario plots live in step_tests.py / scenarios.py
respectively, next to the code that produces the data they plot.
"""
import numpy as np
import matplotlib.pyplot as plt

from model import VARS

LABELS = {
    "Q": "Oil Rate (bbl/hr)",
    "WHP": "WHP (psi)",
    "FLP": "FLP (psi)",
    "BHP": "BHP (psi)",
}
COLORS = {"Q": "tab:blue", "WHP": "tab:green", "FLP": "tab:orange", "BHP": "tab:red"}


def plot_steady_state_curves(model, choke_sequence, ss_data, save_path=None):
    """Figure 2 - fitted quadratic steady-state curves vs. step-test data."""
    u_fine = np.linspace(0, 100, 200)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, var in zip(axes.flat, VARS):
        ax.plot(choke_sequence, ss_data[var], "ko", markersize=5, label="Step-test steady state")
        ax.plot(u_fine, model.coeffs[var](u_fine), color=COLORS[var], label="Fitted quadratic")
        ax.set_xlabel("Choke Opening (%)")
        ax.set_ylabel(LABELS[var])
        ax.set_title(var)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Steady-State Gain Curves", fontsize=12)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=160, bbox_inches="tight")
    return fig


def plot_validation(true_log, pred_log, rmse, save_path=None):
    """Figure 3 - model validation on a held-out step sequence."""
    fig, axes = plt.subplots(4, 1, figsize=(9, 10), sharex=True)
    for ax, var in zip(axes, VARS):
        ax.plot(true_log["t"], true_log[var], color="black", linewidth=1.1, label="Simulator (true)")
        ax.plot(true_log["t"], pred_log[var], color=COLORS[var], linestyle="--",
                linewidth=1.3, label="Model prediction")
        ax.set_ylabel(LABELS[var])
        ax.set_title(f"{var} - RMSE = {rmse[var]:.3f}", fontsize=9)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[-1].set_xlabel("Time (hr)")
    fig.suptitle("Model Validation on Held-Out Step Sequence", fontsize=11)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=160, bbox_inches="tight")
    return fig
