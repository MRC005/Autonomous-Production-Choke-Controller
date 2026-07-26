"""
model.py

Control-oriented model identified from step-test data only - it does not
re-derive or reuse the simulator's internal physics (the controller is not
supposed to have access to that, and in a real deployment it wouldn't).

Two independent pieces, per the report (Section 3):

1. Steady-state gain curve, one per output variable, fit as a quadratic in
   choke opening:
       coeff = np.polyfit(u_points, vals, deg=2)
       self.coeffs[var] = np.poly1d(coeff)

   A quadratic is used instead of a straight line because the step-test data
   itself shows diminishing-returns curvature (Section 2) - a quadratic is
   the simplest polynomial that can bend the right way.

2. Time constant, a single value shared by all four variables, estimated
   from an isolated step response as the time to reach 63.2% of the total
   change (the standard first-order-response definition).

Given (steady-state curve, tau), predictions are made with the exact
discrete solution to dx/dt = (x_ss(u) - x) / tau:

    x(t+1) = x_ss(u) + (x(t) - x_ss(u)) * exp(-Ts / tau)

used instead of a simple Euler step because Ts and tau end up the same order
of magnitude, so Euler integration would need a much smaller internal step to
stay stable, whereas the exact exponential update is unconditionally stable
regardless of the Ts/tau ratio.
"""
import numpy as np

VARS = ["Q", "WHP", "FLP", "BHP"]


class WellModel:
    def __init__(self):
        self.coeffs = {}   # var -> np.poly1d
        self.tau = None
        self.Ts = 1.0

    # ------------------------------------------------------------------
    def fit_steady_state(self, u_points, steady_state_data):
        """
        u_points: array of choke openings used in the identification staircase
        steady_state_data: dict var -> array of steady-state values at each u
        """
        u_points = np.asarray(u_points, dtype=float)
        for var in VARS:
            vals = np.asarray(steady_state_data[var], dtype=float)
            coeff = np.polyfit(u_points, vals, deg=2)
            self.coeffs[var] = np.poly1d(coeff)

    def fit_time_constant(self, t, x, x0, x_ss):
        """
        Estimate tau from a single isolated step response (t, x) as the time
        to reach 63.2% of the total change from x0 to x_ss.
        """
        t = np.asarray(t, dtype=float)
        x = np.asarray(x, dtype=float)
        frac = (x - x0) / (x_ss - x0)
        target = 1 - np.exp(-1)
        idx = np.argmax(frac >= target)
        tau = t[idx] - t[0]
        self.tau = max(tau, self.Ts)  # never let it fall below one sample interval
        return self.tau

    # ------------------------------------------------------------------
    def steady_state(self, u):
        """Return {var: x_ss(u)} for a single choke opening u."""
        return {var: float(self.coeffs[var](u)) for var in VARS}

    def predict_trajectory(self, measurement, u, horizon_hours=8):
        """
        Predict the state horizon_hours ahead, holding choke opening u fixed,
        starting from the given measurement (re-anchored to the true current
        state every time this is called - the model does not carry its own
        internal state between calls).
        """
        x_ss = self.steady_state(u)
        decay = np.exp(-horizon_hours / self.tau)
        return {var: x_ss[var] + (measurement[var] - x_ss[var]) * decay for var in VARS}

    def predict_series(self, measurement, u, hours):
        """Return the full predicted trajectory (list of dict per hour) - used for plotting/validation."""
        x_ss = self.steady_state(u)
        out = []
        x = dict(measurement)
        for h in range(1, hours + 1):
            decay = np.exp(-h / self.tau)
            out.append({var: x_ss[var] + (measurement[var] - x_ss[var]) * decay for var in VARS})
        return out
