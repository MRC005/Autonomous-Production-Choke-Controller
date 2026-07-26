"""
app.py

Simple Streamlit front end for the choke controller project. Reuses the
existing project modules (simulator.py, model.py, controller.py,
scenarios.py) without modification - this file only adds a UI on top of
run_scenario() / plot_scenario() logic that already exists in scenarios.py.

Run with:
    streamlit run app.py
"""
import pickle
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt

from simulator import WellSimulator, SAFETY_LIMITS, CHOKE_LIMITS
from controller import ChokeMPC
from identify_model import identify

st.set_page_config(page_title="Choke Controller", layout="wide")

st.title("Autonomous Production Choke Controller")
st.caption("Honeywell Hackathon — Question 3 — single naturally flowing well")


@st.cache_resource
def get_model():
    model, data, step_data, tau = identify()
    return model, tau


model, tau = get_model()

with st.sidebar:
    st.header("Scenario")
    scenario = st.selectbox("Choose a scenario", ["A: Startup to Target", "B: Target Tracking", "C: Infeasible Target", "Custom"])

    if scenario == "A: Startup to Target":
        target_schedule = [(0, 100)]
        total_hours = 40
    elif scenario == "B: Target Tracking":
        t1 = st.slider("First target (bbl/hr)", 50, 150, 100)
        t2 = st.slider("Second target (bbl/hr)", 100, 220, 150)
        switch = st.slider("Switch hour", 5, 50, 30)
        target_schedule = [(0, t1), (switch, t2)]
        total_hours = 60
    elif scenario == "C: Infeasible Target":
        req = st.slider("Requested target (bbl/hr)", 150, 400, 220)
        target_schedule = [(0, req)]
        total_hours = 40
    else:
        req = st.slider("Target (bbl/hr)", 0, 300, 130)
        total_hours = st.slider("Hours to simulate", 10, 80, 40)
        target_schedule = [(0, req)]

    run = st.button("Run simulation", type="primary")

    st.markdown("---")
    st.markdown("**Safety limits (SAFETY_LIMITS)**")
    for k, v in SAFETY_LIMITS.items():
        st.text(f"{k}: {v}")
    st.markdown(f"**tau (identified)**: {tau:.2f} hr")


def run_scenario(target_schedule, total_hours, u_start=0.0, seed=1):
    sim = WellSimulator(seed=seed)
    ctrl = ChokeMPC(model, SAFETY_LIMITS, CHOKE_LIMITS)
    u = u_start
    log = {k: [] for k in ['t', 'u', 'Q', 'WHP', 'FLP', 'BHP', 'target', 'status']}

    def target_at(t):
        val = target_schedule[0][1]
        for (start, tq) in target_schedule:
            if t >= start:
                val = tq
        return val

    Q, WHP, FLP, BHP = sim.step(u)
    for t in range(1, total_hours + 1):
        target_Q = target_at(t)
        measurement = dict(Q=Q, WHP=WHP, FLP=FLP, BHP=BHP)
        u, info = ctrl.next_choke(measurement, u, target_Q)
        Q, WHP, FLP, BHP = sim.step(u)
        log['t'].append(t); log['u'].append(u)
        log['Q'].append(Q); log['WHP'].append(WHP); log['FLP'].append(FLP); log['BHP'].append(BHP)
        log['target'].append(target_Q); log['status'].append(info['status'])
    return {k: (np.array(v) if k != 'status' else v) for k, v in log.items()}


if run or "log" not in st.session_state:
    st.session_state["log"] = run_scenario(target_schedule, total_hours)

log = st.session_state["log"]

final_Q = log['Q'][-5:].mean()
final_target = log['target'][-1]
max_move = np.max(np.abs(np.diff(log['u'])))
violations = sum(np.sum((log[v] < SAFETY_LIMITS[f'{v}_min']) | (log[v] > SAFETY_LIMITS[f'{v}_max']))
                  for v in ['WHP', 'FLP', 'BHP'])

col1, col2, col3, col4 = st.columns(4)
col1.metric("Target Q (bbl/hr)", f"{final_target:.1f}")
col2.metric("Achieved Q (bbl/hr, last 5h avg)", f"{final_Q:.1f}")
col3.metric("Max choke move/step", f"{max_move:.2f}%")
col4.metric("Constraint violations", int(violations))

L = SAFETY_LIMITS
fig, axes = plt.subplots(6, 1, figsize=(10, 15), sharex=True)
axes[0].plot(log['t'], log['target'], 'k--', label='Target')
axes[0].plot(log['t'], log['Q'], color='tab:blue', label='Actual Q')
axes[0].set_ylabel('Oil Rate (bbl/hr)'); axes[0].legend(fontsize=8)

axes[1].plot(log['t'], log['Q'], color='tab:blue')
axes[1].set_ylabel('Oil Rate\n(zoom)')

axes[2].plot(log['t'], log['WHP'], color='tab:green')
axes[2].axhline(L['WHP_min'], color='r', ls=':'); axes[2].axhline(L['WHP_max'], color='r', ls=':')
axes[2].set_ylabel('WHP (psi)')

axes[3].plot(log['t'], log['FLP'], color='tab:orange')
axes[3].axhline(L['FLP_min'], color='r', ls=':'); axes[3].axhline(L['FLP_max'], color='r', ls=':')
axes[3].set_ylabel('FLP (psi)')

axes[4].plot(log['t'], log['BHP'], color='tab:red')
axes[4].axhline(L['BHP_min'], color='r', ls=':', label='Safety limit'); axes[4].axhline(L['BHP_max'], color='r', ls=':')
axes[4].set_ylabel('BHP (psi)'); axes[4].legend(fontsize=8)

axes[5].step(log['t'], log['u'], where='post', color='tab:gray')
axes[5].set_ylabel('Choke (%)'); axes[5].set_xlabel('Time (hr)')

for ax in axes:
    ax.grid(alpha=0.3)
plt.tight_layout()
st.pyplot(fig)

with st.expander("Raw log (last 10 rows)"):
    import pandas as pd
    df = pd.DataFrame({k: v for k, v in log.items() if k != 'status'})
    df['status'] = log['status']
    st.dataframe(df.tail(10))
