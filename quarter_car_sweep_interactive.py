"""
Quarter-car frequency sweep — Python/scipy replica of the MATLAB Simulink study,
with a real-time animation and interactive controls.

MATLAB original swept f = 0..50 Hz for wheel masses [30, 40, 50] kg, ran a
Simulink model at each frequency, and recorded the steady-state maxima of body
acceleration and dynamic wheel force.  Here the model is integrated directly
with scipy.integrate.solve_ivp.

Equations of motion (z from static equilibrium, road input z_E):
    Body :  400 z_B'' + 1500 z_B' + 20000 z_B = 1500 z_W' + 20000 z_W
    Wheel:  m_W z_W'' + 1600 z_W' + 170000 z_W
                       = 1500 z_B' + 20000 z_B + 100 z_E' + 150000 z_E
    Road :  z_E(t) = 0.01 sin(2 pi f t)
    F_dyn = 100 (z_E' - z_W') + 150000 (z_E - z_W)

Left panel : animated quarter-car (scrolling road, tire + tire-spring, suspension
             spring/damper, body) with the tire force colour-coded green/yellow/red.
Right panel: the swept curves for all three wheel masses (log-log) with a moving
             dot on the active curve and resonance markers.

Controls   : toggle button (acceleration <-> wheel force), play/pause button,
             frequency slider, and wheel-mass radio buttons.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from matplotlib.widgets import Slider, Button, RadioButtons
from matplotlib.animation import FuncAnimation
from scipy.integrate import solve_ivp

# ----------------------------------------------------------------------
# Parameters
# ----------------------------------------------------------------------
m_B = 400.0        # body (sprung) mass        [kg]
d_B = 1500.0       # suspension damping        [Ns/m]
c_B = 20000.0      # suspension stiffness      [N/m]
c_W = 150000.0     # tire stiffness            [N/m]
d_W = 100.0        # tire damping              [Ns/m]
WHEEL_MASSES = [30.0, 40.0, 50.0]
A_ROAD = 0.01      # road amplitude            [m]
g = 9.81

D_SUM = d_B + d_W      # 1600  (wheel-eq damping)
C_SUM = c_B + c_W      # 170000 (wheel-eq stiffness)

FREQ = np.round(np.arange(0.1, 50.0 + 1e-9, 0.1), 4)   # sweep grid [Hz]
COLORS = {30.0: "tab:blue", 40.0: "tab:orange", 50.0: "tab:green"}

# resonance frequencies for markers
F_BODY = np.sqrt(c_B / m_B) / (2 * np.pi)                       # ~1.13 Hz
def f_wheel(m_W): return np.sqrt(C_SUM / m_W) / (2 * np.pi)     # ~9-12 Hz

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sweep_cache.npz")


# ----------------------------------------------------------------------
# Equations of motion + numerical sweep (solve_ivp)
# ----------------------------------------------------------------------
def deriv(t, x, f, m_W):
    z_B, v_B, z_W, v_W = x
    w = 2 * np.pi * f
    z_E = A_ROAD * np.sin(w * t)
    v_E = A_ROAD * w * np.cos(w * t)
    a_B = (d_B * v_W + c_B * z_W - d_B * v_B - c_B * z_B) / m_B
    a_W = (d_B * v_B + c_B * z_B + d_W * v_E + c_W * z_E
           - D_SUM * v_W - C_SUM * z_W) / m_W
    return [v_B, a_B, v_W, a_W]


def simulate(f, m_W):
    """Integrate one frequency and return steady-state max |acc_B|, max |F_dyn|."""
    w = 2 * np.pi * f
    settle = 3.0                                 # transients decay in ~3 s
    t_meas = min(max(1.5 / f, 0.4), 4.0)         # >= ~1.5 periods, capped
    t_end = settle + t_meas
    # no max_step: the RK45 interpolant is accurate at t_eval and far faster
    sol = solve_ivp(deriv, (0.0, t_end), [0, 0, 0, 0], args=(f, m_W),
                    t_eval=np.linspace(settle, t_end, 400),
                    rtol=1e-6, atol=1e-8)
    z_B, v_B, z_W, v_W = sol.y
    t = sol.t
    z_E = A_ROAD * np.sin(w * t)
    v_E = A_ROAD * w * np.cos(w * t)
    a_B = (d_B * v_W + c_B * z_W - d_B * v_B - c_B * z_B) / m_B
    F_dyn = d_W * (v_E - v_W) + c_W * (z_E - z_W)
    return np.max(np.abs(a_B)), np.max(np.abs(F_dyn))


def run_sweep():
    """Compute (or load cached) sweep arrays acc[h,i], F[h,i]."""
    if os.path.exists(CACHE):
        d = np.load(CACHE)
        if d["freq"].shape == FREQ.shape and np.allclose(d["freq"], FREQ):
            print("Loaded cached sweep.")
            return d["acc"], d["F"]
    print("Running frequency sweep with solve_ivp (cached after first run)...")
    acc = np.zeros((3, len(FREQ)))
    Fd = np.zeros((3, len(FREQ)))
    for h, m_W in enumerate(WHEEL_MASSES):
        for i, f in enumerate(FREQ):
            acc[h, i], Fd[h, i] = simulate(f, m_W)
        print(f"  m_W = {m_W:.0f} kg done")
    np.savez(CACHE, freq=FREQ, acc=acc, F=Fd)
    return acc, Fd


# ----------------------------------------------------------------------
# Analytical steady-state response (for smooth animation: amplitude + phase)
# ----------------------------------------------------------------------
def analytical(f, m_W):
    """Complex steady-state amplitudes Z_B, Z_W and dynamic force phasor."""
    w = 2 * np.pi * f
    s = 1j * w
    DB = m_B * s**2 + d_B * s + c_B
    G = d_B * s + c_B
    DW = m_W * s**2 + D_SUM * s + C_SUM
    H = d_W * s + c_W
    Z_W = H * A_ROAD / (DW - G**2 / DB)
    Z_B = (G / DB) * Z_W
    F_hat = H * (A_ROAD - Z_W)          # dynamic-force phasor
    return Z_B, Z_W, F_hat


# ----------------------------------------------------------------------
# Drawing geometry (left panel)
# ----------------------------------------------------------------------
X_CENTER = 3.0
ROAD_BASE = 1.6
TIRE_R = 0.8
TIRE_SPRING_REST = 1.3
TIRE_CENTER_REST = ROAD_BASE + TIRE_SPRING_REST + TIRE_R
SUSP_REST = 3.6
BODY_H, BODY_W = 1.4, 3.2
BODY_CENTER_REST = TIRE_CENTER_REST + TIRE_R + SUSP_REST + BODY_H / 2
SPRING_X = X_CENTER - 0.8
DAMPER_X = X_CENTER + 0.8
ROAD_X = np.linspace(0, 12, 700)
VIS = 14.0          # screen units per metre of displacement
DAMP_LEN = 1.5


def wavelength(f):
    return np.clip(4.0 / max(f, 0.05), 0.5, 24.0)


def spring_coords(cx, y_top, y_bottom, coils=8, width=0.5):
    total = y_top - y_bottom
    lead = 0.12 * total
    ys = np.linspace(y_top - lead, y_bottom + lead, 2 * coils + 1)
    xs = np.full_like(ys, cx)
    xs[1:-1:2] = cx - width / 2
    xs[2:-1:2] = cx + width / 2
    x = np.concatenate(([cx], xs, [cx]))
    y = np.concatenate(([y_top], ys, [y_bottom]))
    return x, y


def force_color(ratio):
    if ratio < 0.4:
        return "tab:green"
    if ratio < 0.7:
        return "gold"
    return "tab:red"


# ----------------------------------------------------------------------
# Build the interactive figure + animation
# ----------------------------------------------------------------------
def build():
    acc, Fd = run_sweep()

    FPS = 30
    SWEEP_FRAMES = 900                       # ~30 s per sweep
    F_MIN = FREQ[0]
    STEP = (50.0 / F_MIN) ** (1.0 / SWEEP_FRAMES)
    DT_VIS = 1.0 / FPS

    # mutable state
    state = dict(mode="acc", mass_idx=1, current_f=F_MIN,
                 phase=0.0, playing=True, updating_slider=False, dot=None)

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(14, 7.5))
    fig.suptitle("Quarter-Car Frequency Sweep — Wheel-Mass Variation",
                 fontsize=15, fontweight="bold")
    plt.subplots_adjust(left=0.06, right=0.97, top=0.9, bottom=0.24, wspace=0.22)

    # ---------------- left panel: animation ----------------
    axL.set_xlim(0, 12)
    axL.set_ylim(0, 12)
    axL.set_aspect("equal")
    axL.set_title("Quarter-Car Animation")
    axL.set_xlabel("Vehicle forward direction →")
    axL.set_yticks([])
    axL.grid(True, linestyle="--", linewidth=0.4, alpha=0.4)

    road_line, = axL.plot([], [], color="0.3", linewidth=2.5, zorder=2)
    ground = {"fill": None}
    tire_spring, = axL.plot([], [], linewidth=3, color="tab:green", zorder=3)
    tire = Circle((X_CENTER, TIRE_CENTER_REST), TIRE_R, facecolor="0.15",
                  edgecolor="black", linewidth=2, zorder=4)
    rim = Circle((X_CENTER, TIRE_CENTER_REST), TIRE_R * 0.4, facecolor="0.7",
                 edgecolor="black", linewidth=1.5, zorder=5)
    axL.add_patch(tire); axL.add_patch(rim)
    susp_spring, = axL.plot([], [], color="tab:blue", linewidth=2.5, zorder=3)
    damper_body = Rectangle((DAMPER_X - 0.28, 0), 0.56, DAMP_LEN, facecolor="0.85",
                            edgecolor="black", linewidth=1.8, zorder=3)
    axL.add_patch(damper_body)
    piston_rod, = axL.plot([], [], color="black", linewidth=2.5, zorder=4)
    piston_head, = axL.plot([], [], color="tab:red", linewidth=6, zorder=4)
    body = Rectangle((X_CENTER - BODY_W / 2, BODY_CENTER_REST - BODY_H / 2),
                     BODY_W, BODY_H, facecolor="tab:blue", edgecolor="black",
                     linewidth=2, zorder=5)
    axL.add_patch(body)
    body_label = axL.text(X_CENTER, BODY_CENTER_REST, "Body\n400 kg", color="white",
                          ha="center", va="center", fontsize=9, fontweight="bold", zorder=6)
    info = axL.text(0.3, 11.4, "", fontsize=11, fontweight="bold", va="top",
                    bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.9))

    # ---------------- right panel: swept curves ----------------
    def setup_right():
        axR.clear()
        data = acc if state["mode"] == "acc" else Fd
        for h, m in enumerate(WHEEL_MASSES):
            axR.loglog(FREQ, data[h], color=COLORS[m], linewidth=1.8, label=f"{m:.0f} kg")
        axR.axvline(F_BODY, color="gray", linestyle="--", linewidth=1.2,
                    label=f"Body res. ≈ {F_BODY:.2f} Hz")
        for m in WHEEL_MASSES:
            axR.axvline(f_wheel(m), color=COLORS[m], linestyle=":", linewidth=1.0)
        axR.set_xlim(F_MIN, 50)
        ymax = data.max() * 1.5
        axR.set_ylim(data[data > 0].min() * 0.5, ymax)
        axR.set_xlabel("Frequency [Hz]")
        if state["mode"] == "acc":
            axR.set_ylabel(r"Body acceleration  $\ddot{z}_B$  [m/s²]")
            axR.set_title("Body Acceleration vs Frequency")
        else:
            axR.set_ylabel(r"Dynamic wheel force  $F_{dyn}$  [N]")
            axR.set_title("Dynamic Wheel Force vs Frequency")
        axR.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.7)
        axR.legend(loc="lower center", ncol=2, fontsize=8)
        dot, = axR.loglog([], [], "o", color="red", markersize=13, zorder=6)
        state["dot"] = dot

    setup_right()

    # ---------------- widgets ----------------
    ax_slider = fig.add_axes([0.10, 0.12, 0.45, 0.03])
    slider = Slider(ax_slider, "Frequency [Hz]", F_MIN, 50.0,
                    valinit=F_MIN, valfmt="%.1f")
    ax_toggle = fig.add_axes([0.10, 0.04, 0.16, 0.05])
    btn_toggle = Button(ax_toggle, "Toggle Acc / Force")
    ax_play = fig.add_axes([0.28, 0.04, 0.12, 0.05])
    btn_play = Button(ax_play, "Pause")
    ax_radio = fig.add_axes([0.62, 0.02, 0.12, 0.13])
    radio = RadioButtons(ax_radio, ("30 kg", "40 kg", "50 kg"), active=1)
    ax_radio.set_title("Wheel mass", fontsize=9)

    def on_slider(val):
        if not state["updating_slider"]:
            state["current_f"] = val
            state["playing"] = False
            btn_play.label.set_text("Play")

    def on_toggle(event):
        state["mode"] = "force" if state["mode"] == "acc" else "acc"
        setup_right()

    def on_play(event):
        state["playing"] = not state["playing"]
        btn_play.label.set_text("Pause" if state["playing"] else "Play")

    def on_radio(label):
        state["mass_idx"] = {"30 kg": 0, "40 kg": 1, "50 kg": 2}[label]

    slider.on_changed(on_slider)
    btn_toggle.on_clicked(on_toggle)
    btn_play.on_clicked(on_play)
    radio.on_clicked(on_radio)

    # ---------------- animation update ----------------
    def update(frame):
        if state["playing"]:
            state["current_f"] *= STEP
            if state["current_f"] > 50.0:
                state["current_f"] = F_MIN
            state["updating_slider"] = True
            slider.set_val(state["current_f"])
            state["updating_slider"] = False

        f = float(np.clip(state["current_f"], F_MIN, 50.0))
        m_W = WHEEL_MASSES[state["mass_idx"]]
        Z_B, Z_W, F_hat = analytical(f, m_W)

        state["phase"] += 2 * np.pi * f * DT_VIS
        ph = state["phase"]
        e = np.exp(1j * ph)
        k_road = 2 * np.pi / wavelength(f)

        # scrolling road
        road_profile = ROAD_BASE + VIS * A_ROAD * np.cos(ph + k_road * (ROAD_X - X_CENTER))
        road_line.set_data(ROAD_X, road_profile)
        if ground["fill"] is not None:
            ground["fill"].remove()
        ground["fill"] = axL.fill_between(ROAD_X, road_profile, 0, color="0.82", zorder=1)
        road_contact = ROAD_BASE + VIS * A_ROAD * np.cos(ph)

        # displacements
        clamp = lambda v: float(np.clip(v, -1.3, 1.3))
        disp_W = clamp(VIS * np.real(Z_W * e))
        disp_B = clamp(VIS * np.real(Z_B * e))
        tire_cy = TIRE_CENTER_REST + disp_W
        body_cy = BODY_CENTER_REST + disp_B
        tire_bottom, tire_top = tire_cy - TIRE_R, tire_cy + TIRE_R
        body_bottom = body_cy - BODY_H / 2

        # dynamic force + colour
        F_amp = abs(F_hat)
        static_load = (m_B + m_W) * g
        ratio = F_amp / static_load
        col = force_color(ratio)
        F_inst = np.real(F_hat * e)

        tsx, tsy = spring_coords(X_CENTER, tire_bottom, road_contact, coils=6, width=0.45)
        tire_spring.set_data(tsx, tsy)
        tire_spring.set_color(col)
        tire.set_edgecolor(col)
        tire.center = (X_CENTER, tire_cy)
        rim.center = (X_CENTER, tire_cy)

        sx, sy = spring_coords(SPRING_X, body_bottom, tire_top)
        susp_spring.set_data(sx, sy)
        damper_body.set_y(body_bottom - DAMP_LEN)
        head_y = body_bottom - DAMP_LEN + 0.45
        piston_rod.set_data([DAMPER_X, DAMPER_X], [tire_top, head_y])
        piston_head.set_data([DAMPER_X - 0.22, DAMPER_X + 0.22], [head_y, head_y])
        body.set_y(body_bottom)
        body_label.set_position((X_CENTER, body_cy))

        level = "HIGH" if ratio >= 0.7 else ("MODERATE" if ratio >= 0.4 else "LOW")
        info.set_text(f"f = {f:5.2f} Hz\nwheel mass = {m_W:.0f} kg\n"
                      f"F_dyn = {F_inst:+7.0f} N  ({level})")

        # moving dot on the active curve
        data = acc if state["mode"] == "acc" else Fd
        yval = np.interp(f, FREQ, data[state["mass_idx"]])
        state["dot"].set_data([f], [yval])
        state["dot"].set_color(COLORS[m_W])

        return (road_line, tire_spring, tire, rim, susp_spring, damper_body,
                piston_rod, piston_head, body, body_label, info, state["dot"])

    anim = FuncAnimation(fig, update, frames=SWEEP_FRAMES, interval=1000 / FPS,
                         blit=False, repeat=True)
    fig._anim = anim                          # keep a reference alive
    # expose handles for headless testing
    fig._update = update
    fig._state = state
    return fig, anim


if __name__ == "__main__":
    fig, anim = build()
    plt.show()
