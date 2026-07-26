"""
controller.py

ChokeMPC - a brute-force, receding-horizon (MPC-style) choke controller.

next_choke() runs once per control interval and:

  1. Reads the current measurement (Q, WHP, FLP, BHP) - the controller keeps
     no internal state between calls beyond what is passed in.
  2. Generates every choke candidate reachable in one interval given the
     ramp-rate limit, on a fine grid.
  3. Predicts the end-of-horizon state for each candidate using the
     identified model (model.predict_trajectory).
  4. Rejects any candidate whose predicted end-of-horizon state would fall
     outside a tightened safety band (a fixed margin inside SAFETY_LIMITS).
  5. Among the surviving candidates, picks the one whose predicted Q is
     closest to the target; if even the most-open feasible candidate falls
     short of the target, picks the feasible candidate that maximizes Q
     instead (settle at the maximum safe achievable rate).

Because this is re-run from scratch every hour from the latest actual
measurement (not the model's own previous prediction), any drift between the
model and the real process is corrected at the next interval rather than
accumulating - this receding-horizon property is what makes it reasonable to
call this MPC-style even though the search itself is brute force.

Note: the feasibility check in step 4 only evaluates the end of the
predicted horizon, not every intermediate point. This is valid for this well
because the model's approach to steady state is monotonic (see report,
Section 6/8) - it would not be a valid shortcut for a process with
non-monotonic transients.
"""
import numpy as np


class ChokeMPC:
    def __init__(self, model, safety_limits, choke_limits, horizon_hours=8,
                 candidate_step=0.25, margin_frac=0.02):
        self.model = model
        self.limits = safety_limits
        self.cl = choke_limits
        self.horizon_hours = horizon_hours
        self.candidate_step = candidate_step
        self.margin_frac = margin_frac

    def _candidates(self, u_prev):
        cl = self.cl
        lo = max(cl["u_min"], u_prev - cl["max_step"])
        hi = min(cl["u_max"], u_prev + cl["max_step"])
        return np.arange(lo, hi + 1e-9, self.candidate_step)

    def _feasible(self, ss):
        """Check predicted end-of-horizon state against a tightened safety band."""
        for var in ["WHP", "FLP", "BHP"]:
            lo = self.limits[f"{var}_min"]
            hi = self.limits[f"{var}_max"]
            margin = self.margin_frac * (hi - lo)
            val = ss[var]
            if not (lo + margin <= val <= hi - margin):
                return False
        return True

    def next_choke(self, measurement, u_prev, target_Q):
        candidates = self._candidates(u_prev)

        best_u = u_prev
        best_gap = None
        best_feasible_Q = -np.inf
        best_feasible_u = None
        any_feasible = False

        for u in candidates:
            ss = self.model.predict_trajectory(measurement, u, horizon_hours=self.horizon_hours)
            if not self._feasible(ss):
                continue
            any_feasible = True

            gap = abs(ss["Q"] - target_Q)
            if best_gap is None or gap < best_gap:
                best_gap = gap
                best_u = u

            if ss["Q"] > best_feasible_Q:
                best_feasible_Q = ss["Q"]
                best_feasible_u = u

        if not any_feasible:
            # Nothing in the candidate set is feasible (shouldn't happen in
            # practice for this well/envelope) - hold position as a fail-safe.
            return u_prev, {"status": "no_feasible_candidate"}

        # If the closest-to-target feasible candidate still can't reach the
        # target, settle at the candidate that maximizes Q instead.
        ss_best = self.model.predict_trajectory(measurement, best_u, horizon_hours=self.horizon_hours)
        if ss_best["Q"] < target_Q - 1e-6 and best_feasible_u is not None:
            u_final = best_feasible_u
            status = "infeasible_target_max_rate"
        else:
            u_final = best_u
            status = "on_target"

        return float(u_final), {"status": status}
