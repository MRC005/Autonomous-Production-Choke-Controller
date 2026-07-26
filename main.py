"""
main.py

End-to-end pipeline runner: identification -> validation -> all three
closed-loop scenarios -> saves every figure to figures/ and a JSON summary
of numeric results to results/. This is what was actually run to produce
the numbers and figures quoted in the report - run it yourself to reproduce
them (subject to the fixed random seeds used throughout).

Usage:
    python main.py
"""
import os

from identify_model import identify, validate, CHOKE_SEQUENCE
from step_tests import plot_step_test
from plotting import plot_steady_state_curves, plot_validation
from scenarios import SCENARIOS, run_scenario, summarize, plot_scenario
from utils import ensure_dir, save_json

FIG_DIR = "figures"
RESULTS_DIR = "results"


def main():
    ensure_dir(FIG_DIR)
    ensure_dir(RESULTS_DIR)

    print("=" * 70)
    print("STEP 1: Identification (staircase step test + steady-state fit)")
    print("=" * 70)
    model, ss_data, step_data, tau = identify()
    print(f"Identified tau = {tau:.2f} hr")
    for var, poly in model.coeffs.items():
        c = poly.coefficients
        print(f"  {var}_ss(u) = {c[0]:.4f}u^2 + {c[1]:.3f}u + {c[2]:.3f}")

    plot_step_test(step_data, save_path=os.path.join(FIG_DIR, "fig1_identification_step_test.png"))
    plot_steady_state_curves(model, CHOKE_SEQUENCE, ss_data,
                              save_path=os.path.join(FIG_DIR, "fig2_steady_state_gain_curves.png"))

    print()
    print("=" * 70)
    print("STEP 2: Model validation (held-out step sequence)")
    print("=" * 70)
    true_log, pred_log, rmse = validate(model)
    for var, val in rmse.items():
        print(f"  {var} RMSE = {val:.3f}")
    plot_validation(true_log, pred_log, rmse, save_path=os.path.join(FIG_DIR, "fig3_model_validation.png"))

    print()
    print("=" * 70)
    print("STEP 3: Closed-loop scenarios (A, B, C)")
    print("=" * 70)
    all_summaries = []
    fig_names = {"A": "fig4_scenario_A.png", "B": "fig5_scenario_B.png", "C": "fig6_scenario_C.png"}
    for key, cfg in SCENARIOS.items():
        log = run_scenario(model, cfg["target_schedule"], cfg["total_hours"])
        summary = summarize(f"Scenario {key} - {cfg['name']}", log)
        all_summaries.append(summary)
        plot_scenario(log, f"Scenario {key} - {cfg['name']}",
                      save_path=os.path.join(FIG_DIR, fig_names[key]))

    save_json(
        {
            "tau_hr": tau,
            "steady_state_coefficients": {v: list(model.coeffs[v].coefficients) for v in model.coeffs},
            "validation_rmse": rmse,
            "scenarios": all_summaries,
        },
        os.path.join(RESULTS_DIR, "summary.json"),
    )
    print()
    print(f"All figures written to ./{FIG_DIR}/, summary written to ./{RESULTS_DIR}/summary.json")


if __name__ == "__main__":
    main()
