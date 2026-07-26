"""
simulator.py

Reference simulator for a single naturally flowing oil well.

The actual Honeywell Question 3 contest simulator was not supplied, so this
stand-in was written using standard production-engineering relationships so
the rest of the pipeline (step tests, model identification, control) could be
built and validated against something that behaves like a real well:

    1. Inflow Performance Relationship (IPR) - reservoir to bottom hole:
           Q = PI * (Pres - BHP)

    2. Wellbore lift performance (VLP) - bottom hole to wellhead
       (hydrostatic + friction):
           BHP = WHP + rho_term + f_tubing * Q**1.8

    3. Choke equation - wellhead to flowline (sub-critical orifice flow):
           Q = Cv * (u / 100) * sqrt(WHP - FLP)

    4. Flowline backpressure - flowline to separator (friction only):
           FLP = P_sep + f_line * Q**1.8

These four steady-state relationships are solved together for a given choke
opening u, and the result is approached dynamically through a single lumped
first-order lag (representing wellbore storage / fluid travel time) rather
than being applied instantaneously.

Interface (matches the challenge spec):
    Q, WHP, FLP, BHP = simulator.step(choke_position)

Everything downstream (step_tests.py, identify_model.py, model.py,
controller.py, scenarios.py) is written against this interface only, so it
should drop in against the real contest simulator with at most a re-check of
SAFETY_LIMITS and the identified time constant.
"""
import numpy as np
from scipy.optimize import brentq

# ---------------------------------------------------------------------------
# Safety envelope
# ---------------------------------------------------------------------------
# BHP is the constraint that actually binds on this well (see report Section
# 7/8) - the floor here represents a minimum-drawdown limit protecting
# against excessive drawdown / sand production. WHP and FLP limits are set
# wide on purpose; for this particular well they never bind, but they are
# still enforced end-to-end so the controller does not assume that in
# advance.
SAFETY_LIMITS = {
    "WHP_min": 200.0, "WHP_max": 3800.0,
    "FLP_min": 150.0, "FLP_max": 1000.0,
    "BHP_min": 2000.0, "BHP_max": 4050.0,   # 4050 = margin above shut-in BHP (~4000 psi)
}

# ---------------------------------------------------------------------------
# Choke constraints
# ---------------------------------------------------------------------------
CHOKE_LIMITS = {
    "u_min": 0.0,
    "u_max": 100.0,
    "max_step": 5.0,   # max choke movement per control interval (%), per spec
}


class WellSimulator:
    """
    Single naturally-flowing-well simulator.

    step(u) advances the well by one control interval (Ts = 1 hr) toward the
    steady state implied by choke opening u, and returns noisy measurements
    (Q, WHP, FLP, BHP) the way a SCADA/DCS system would.
    """

    Ts = 1.0  # control interval, hours (fixed by the problem statement)

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

        # Reservoir / IPR
        self.Pres = 4000.0      # psi, static reservoir pressure (shut-in BHP)
        self.PI = 0.075         # bbl/hr/psi, productivity index (drawdown-limited well)

        # Wellbore lift (VLP)
        self.rho_term = 500.0   # psi, hydrostatic lift term (lumped)
        self.f_tubing = 3.0e-4  # tubing friction coefficient

        # Choke equation
        self.Cv = 6.0           # choke discharge coefficient

        # Flowline backpressure
        self.P_sep = 260.0      # psi, separator pressure
        self.f_line = 2.5e-5    # flowline friction coefficient

        # Dynamics
        self.tau = 0.6          # hr, true lumped time constant (unknown to the controller)

        # Measurement noise (std dev), matched to the units of each variable
        self.noise_std = {"Q": 0.4, "WHP": 4.0, "FLP": 0.5, "BHP": 4.0}

        # State: start shut-in (u = 0 -> Q = 0)
        self.u = 0.0
        self.Q = 0.0
        self.WHP = self.Pres
        self.FLP = self.P_sep
        self.BHP = self.Pres

    # ------------------------------------------------------------------
    # Steady-state solve for a given choke opening
    # ------------------------------------------------------------------
    def _steady_state(self, u):
        """
        Solve the four coupled steady-state relationships for choke opening
        u (0-100). Returns (Q_ss, WHP_ss, FLP_ss, BHP_ss).

        Solved by reducing everything to a single equation in Q (monotonic
        in Q for this well), then back-substituting.
        """
        if u <= 1e-9:
            # Shut-in: no flow, wellbore pressures relax to reservoir static
            return 0.0, self.Pres, self.P_sep, self.Pres

        def residual(Q):
            BHP = self.Pres - Q / self.PI
            WHP = BHP - self.rho_term - self.f_tubing * Q ** 1.8
            FLP = self.P_sep + self.f_line * Q ** 1.8
            # Choke equation: Q = Cv * (u/100) * sqrt(WHP - FLP)
            dp = max(WHP - FLP, 0.0)
            Q_choke = self.Cv * (u / 100.0) * np.sqrt(dp)
            return Q - Q_choke

        # Bracket the root - Q must sit between 0 and the IPR-limited max
        Q_max = self.PI * self.Pres * 0.999
        try:
            Q_ss = brentq(residual, 1e-6, Q_max, xtol=1e-6)
        except ValueError:
            Q_ss = 0.0

        BHP_ss = self.Pres - Q_ss / self.PI
        WHP_ss = BHP_ss - self.rho_term - self.f_tubing * Q_ss ** 1.8
        FLP_ss = self.P_sep + self.f_line * Q_ss ** 1.8
        return Q_ss, WHP_ss, FLP_ss, BHP_ss

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------
    def step(self, u):
        """
        Advance the simulator by one control interval (Ts = 1 hr) using
        choke opening u (%). Returns noisy (Q, WHP, FLP, BHP).
        """
        u = float(np.clip(u, CHOKE_LIMITS["u_min"], CHOKE_LIMITS["u_max"]))
        self.u = u

        Q_ss, WHP_ss, FLP_ss, BHP_ss = self._steady_state(u)

        decay = np.exp(-self.Ts / self.tau)
        self.Q = Q_ss + (self.Q - Q_ss) * decay
        self.WHP = WHP_ss + (self.WHP - WHP_ss) * decay
        self.FLP = FLP_ss + (self.FLP - FLP_ss) * decay
        self.BHP = BHP_ss + (self.BHP - BHP_ss) * decay

        Q_meas = self.Q + self.rng.normal(0, self.noise_std["Q"])
        WHP_meas = self.WHP + self.rng.normal(0, self.noise_std["WHP"])
        FLP_meas = self.FLP + self.rng.normal(0, self.noise_std["FLP"])
        BHP_meas = self.BHP + self.rng.normal(0, self.noise_std["BHP"])

        return max(Q_meas, 0.0), WHP_meas, FLP_meas, BHP_meas
