"""
Thermodynamic model of nitrogen liquefaction cycles: Linde-Hampson and Claude.

Real-fluid properties come from CoolProp (no ideal-gas assumption).
Run:  pip install CoolProp matplotlib numpy
      python cryogenic_liquefaction.py

Assumptions (state these in any report or interview):
  * Steady state, fluid = pure nitrogen, no pressure drop in heat exchangers or lines.
  * Linde-Hampson: ideal (perfect-effectiveness) counterflow heat exchanger, no heat leak.
  * Claude: counterflow heat exchangers must keep a minimum approach DT_MIN everywhere
    (checked on composite curves, not assumed); no heat leak.
  * Compression is isothermal at ambient T1 (multistage with intercooling limit),
    divided by an isothermal efficiency to give real compressor work.
  * Make-up gas enters at T1, P1 and liquid leaves as saturated liquid at P1.
  * Claude cycle: one expander, isentropic efficiency eta_e, work recovered.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from CoolProp.CoolProp import PropsSI

FLUID = "Nitrogen"
T1 = 300.0        # K, ambient / compressor inlet
P1 = 101325.0     # Pa, low pressure (1 atm)
ETA_C = 0.70      # isothermal efficiency of the compressor train
ETA_E = 0.75      # expander isentropic efficiency
DT_MIN = 3.0      # K, minimum approach in Claude-cycle heat exchangers
T_SAT = PropsSI('T', 'P', P1, 'Q', 0, FLUID)
HG = PropsSI('H', 'P', P1, 'Q', 1, FLUID)  # saturated vapour at P1


def h(T, P):
    return PropsSI("H", "T", T, "P", P, FLUID)


def hv(T, P):
    """Vectorised enthalpy for an array of temperatures."""
    return PropsSI("H", "T", np.asarray(T, dtype=float), "P", P, FLUID)


def s(T, P):
    return PropsSI("S", "T", T, "P", P, FLUID)


H1 = h(T1, P1)
S1 = s(T1, P1)
HF = PropsSI("H", "P", P1, "Q", 0, FLUID)  # saturated liquid at P1


def compression_work(P2):
    """Reversible isothermal work per kg of gas compressed, J/kg."""
    return T1 * (S1 - s(T1, P2)) + (h(T1, P2) - H1)


def linde_hampson(P2):
    """Returns yield y (kg liquid / kg compressed) and specific work values."""
    y = (H1 - h(T1, P2)) / (H1 - HF)
    y = max(y, 0.0)
    w_ideal = compression_work(P2)
    w_real = w_ideal / ETA_C
    return {
        "P2_bar": P2 / 1e5,
        "yield": y,
        "w_per_kg_compressed_kJ": w_real / 1e3,
        "w_per_kg_liquid_kWh": (w_real / y) / 3.6e6 if y > 0 else np.inf,
    }


def pinch_ok(P2, T3, x, y, h_e):
    """
    Composite-curve check of the Claude-cycle heat exchangers.
    Hot side : 1 kg at P2 from T1 to T3, then (1-x) kg from T3 down to the JT-valve inlet.
    Cold side: return vapour (1-x-y) kg from saturation, joined by the expander
               exhaust (x kg) at its own temperature, then (1-y) kg up to T1.
    Heat released by the hot side and absorbed by the cold side are compared at the
    same cumulative duty Q (measured from the warm end); a minimum DT_MIN is required
    everywhere except the first 5 % of duty (warm-end idealisation, as in Linde-Hampson).
    """
    Te = PropsSI("T", "H", h_e, "P", P1, FLUID)
    # JT-valve inlet temperature from the first-law balance (1-x) h(T_JT,P2) = y hf + (1-x-y) hg
    h_jt = (y * HF + (1.0 - x - y) * HG) / (1.0 - x)
    try:
        T_jt = PropsSI("T", "H", h_jt, "P", P2, FLUID)
    except ValueError:
        return False
    if T_jt < T_SAT:
        return False

    Th = np.linspace(T1, T_jt, 40)
    Tc = np.linspace(T1, T_SAT + 0.1, 40)
    h1p2, h3p2 = h(T1, P2), h(T3, P2)
    hh = hv(Th, P2)
    qh = np.where(Th >= T3, h1p2 - hh, (h1p2 - h3p2) + (1.0 - x) * (h3p2 - hh))
    hc = hv(Tc, P1)
    hte = h(Te, P1)
    qc = np.where(Tc >= Te, (1.0 - y) * (H1 - hc),
                  (1.0 - y) * (H1 - hte) + (1.0 - x - y) * (hte - hc))
    q = np.linspace(0.0, min(qh[-1], qc[-1]), 80)
    th_q = np.interp(q, qh, Th)          # hot-side T at duty q (qh increasing)
    tc_q = np.interp(q, qc, Tc)
    gap = th_q - tc_q
    k = max(1, int(0.05 * len(q)))        # warm end is idealised (gap -> 0), as in Linde-Hampson
    return bool(np.min(gap[k:]) >= DT_MIN)


def claude(P2, T3, x):
    """
    Claude cycle. x = fraction of compressed flow sent to the expander,
    T3 = expander inlet temperature (after the first heat exchanger).
    Returns None if the expander exhaust would be too wet (quality < 0.9)
    or the yield is not positive.
    """
    h3 = h(T3, P2)
    s3 = s(T3, P2)
    h_es = PropsSI("H", "S", s3, "P", P1, FLUID)        # isentropic exit
    h_e = h3 - ETA_E * (h3 - h_es)                       # real exit
    # exhaust state must not be badly two-phase
    try:
        q = PropsSI("Q", "H", h_e, "P", P1, FLUID)
        if 0.0 <= q < 0.9:
            return None
    except ValueError:
        pass
    w_exp = x * (h3 - h_e)                               # J per kg compressed
    y = ((H1 - h(T1, P2)) + w_exp) / (H1 - HF)
    if y <= 0 or x > 1.0 - y - 1e-9:                     # return stream must carry the exhaust
        return None
    try:
        if not pinch_ok(P2, T3, x, y, h_e):
            return None
    except ValueError:                                   # state on the saturation line
        return None
    w_comp = compression_work(P2) / ETA_C
    w_net = w_comp - w_exp                               # expander work recovered
    return {
        "P2_bar": P2 / 1e5, "T3_K": T3, "x": x, "yield": y,
        "w_net_per_kg_compressed_kJ": w_net / 1e3,
        "w_per_kg_liquid_kWh": (w_net / y) / 3.6e6,
    }


def optimise_claude(P2):
    best = None
    for T3 in np.arange(120.0, 281.0, 5.0):
        for x in np.arange(0.10, 0.80, 0.02):
            r = claude(P2, T3, x)
            if r and (best is None or r["w_per_kg_liquid_kWh"] < best["w_per_kg_liquid_kWh"]):
                best = r
    return best


if __name__ == "__main__":
    print(f"Fluid: {FLUID} | T1 = {T1} K | P1 = {P1/1e5:.3f} bar | "
          f"eta_comp = {ETA_C} | eta_exp = {ETA_E}\n")

    # --- Linde-Hampson sweep
    pressures = np.arange(20, 301, 10) * 1e5
    lh = [linde_hampson(P) for P in pressures]
    print("Linde-Hampson (ideal heat exchanger)")
    for r in lh:
        if r["P2_bar"] in (50, 100, 150, 200, 250, 300):
            print(f"  P2 = {r['P2_bar']:5.0f} bar | yield = {r['yield']*100:5.2f} % | "
                  f"{r['w_per_kg_liquid_kWh']:5.2f} kWh/kg liquid")

    # --- Claude sweep (optimised per pressure)
    cl_pressures = np.arange(40, 101, 10) * 1e5   # supercritical (> 33.96 bar)
    cl = [optimise_claude(P) for P in cl_pressures]
    print("\nClaude cycle (optimised T3 and x for min kWh/kg)")
    for r in cl:
        if r:
            print(f"  P2 = {r['P2_bar']:5.0f} bar | T3 = {r['T3_K']:5.0f} K | x = {r['x']:.2f} | "
                  f"yield = {r['yield']*100:5.2f} % | {r['w_per_kg_liquid_kWh']:5.2f} kWh/kg liquid")

    # --- Headline comparison at 200 bar (Linde) vs best Claude
    ref = linde_hampson(200e5)
    valid = [r for r in cl if r]
    best = min(valid, key=lambda r: r["w_per_kg_liquid_kWh"])
    print("\nHEADLINE")
    print(f"  Linde-Hampson @ 200 bar : yield {ref['yield']*100:.1f} %, "
          f"{ref['w_per_kg_liquid_kWh']:.2f} kWh/kg")
    print(f"  Best Claude @ {best['P2_bar']:.0f} bar : yield {best['yield']*100:.1f} %, "
          f"{best['w_per_kg_liquid_kWh']:.2f} kWh/kg "
          f"(T3 = {best['T3_K']:.0f} K, x = {best['x']:.2f})")
    print(f"  Reference: minimum (ideal) work to liquefy N2 from 300 K = "
          f"{(T1*(S1-PropsSI('S','P',P1,'Q',0,FLUID)) + (HF-H1))/3.6e6:.3f} kWh/kg")

    # --- Plots
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    ax[0].plot([r["P2_bar"] for r in lh], [r["yield"] * 100 for r in lh], "-o", ms=3)
    ax[0].set(xlabel="High pressure P2 (bar)", ylabel="Liquid yield (%)",
              title="Linde-Hampson: yield vs pressure")
    ax[1].plot([r["P2_bar"] for r in lh if r["yield"] > 0],
               [r["w_per_kg_liquid_kWh"] for r in lh if r["yield"] > 0], "-o", ms=3, label="Linde-Hampson")
    ax[1].plot([r["P2_bar"] for r in valid], [r["w_per_kg_liquid_kWh"] for r in valid],
               "-s", ms=4, label="Claude (optimised)")
    ax[1].set(xlabel="High pressure P2 (bar)", ylabel="Work (kWh per kg liquid N2)",
              title="Specific work comparison", ylim=(0, 6))
    ax[1].legend()
    # Claude yield map at best pressure
    P2b = best["P2_bar"] * 1e5
    Ts = np.arange(120.0, 281.0, 8.0)
    xs = np.arange(0.10, 0.80, 0.05)
    Z = np.full((len(xs), len(Ts)), np.nan)
    for i, xv in enumerate(xs):
        for j, Tv in enumerate(Ts):
            r = claude(P2b, Tv, xv)
            if r:
                Z[i, j] = r["yield"] * 100
    cs = ax[2].contourf(Ts, xs, Z, levels=15)
    fig.colorbar(cs, ax=ax[2], label="Yield (%)")
    ax[2].plot(best["T3_K"], best["x"], "r*", ms=14)
    ax[2].set(xlabel="Expander inlet T3 (K)", ylabel="Expander fraction x",
              title=f"Claude yield map at {best['P2_bar']:.0f} bar")
    plt.tight_layout()
    plt.savefig("/mnt/user-data/outputs/cryogenic_liquefaction_results.png", dpi=150)
    print("\nSaved plot: cryogenic_liquefaction_results.png")
