"""
Two-degree-of-freedom (2-DOF) quarter-car suspension — real-time animation.

Models BOTH masses, so the dynamic-wheel-load curve shows TWO resonance peaks:
    * sprung-mass (body bounce) resonance  ~1.13 Hz
    * unsprung-mass (wheel hop) resonance  ~9-10 Hz

Left panel (bottom -> top):
    scrolling road  ->  tire spring (k_tire)  ->  tire / wheel (unsprung mass)
    ->  suspension spring (k) + damper (c)  ->  car body (sprung mass).
The tire-spring colour shows the dynamic wheel load (green safe -> red near lift-off).

Right panel:
    theoretical dynamic-wheel-load curve |F_tire / X_road| (N/m), log-x,
    red in the dangerous zones near both peaks, dashed lines at both resonances,
    and a moving red dot at the current frequency.

Both panels update synchronously at 30 fps.

Equations of motion (z measured from static equilibrium, road input z_r):
    m_s z_s'' = -k(z_s - z_u) - c(z_s' - z_u')
    m_u z_u'' =  k(z_s - z_u) + c(z_s' - z_u') - k_tire(z_u - z_r)
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from matplotlib.animation import FuncAnimation

# ----------------------------------------------------------------------
# Parameters
# ----------------------------------------------------------------------
m_s = 400.0       # sprung mass (body)      [kg]
m_u = 50.0        # unsprung mass (wheel)   [kg]
c = 1500.0        # suspension damping      [Ns/m]
k = 20000.0       # suspension stiffness    [N/m]
k_tire = 150000.0 # tire stiffness          [N/m]
g = 9.81

STATIC_LOAD = (m_s + m_u) * g          # static wheel load [N] -> lift-off limit

F_MIN, F_MAX = 0.1, 10.0
FPS = 30
DURATION = 26.0
N_FRAMES = int(FPS * DURATION)
DT = 1.0 / FPS


# ----------------------------------------------------------------------
# Frequency-domain response (per unit road displacement, Z_r = 1)
# ----------------------------------------------------------------------
def responses(f_hz):
    """Return complex Z_s, Z_u (body & wheel disp ratio) and F_tire (N/m)."""
    w = 2.0 * np.pi * np.asarray(f_hz, dtype=float)
    s = 1j * w
    A = m_s * s**2 + c * s + k
    B = c * s + k
    Zu = k_tire / (m_u * s**2 + B + k_tire - B**2 / A)   # Z_u / Z_r
    Zs = (B / A) * Zu                                     # Z_s / Z_r
    Ft = k_tire * (Zu - 1.0)                              # dynamic tire force / Z_r [N/m]
    return Zs, Zu, Ft


# ---- theoretical curve + peak detection --------------------------------
f_curve = np.logspace(np.log10(F_MIN), np.log10(F_MAX), 2000)
_, _, Ft_curve = responses(f_curve)
load_curve = np.abs(Ft_curve)                       # N/m

lo = f_curve < 3.0
F_RES1 = f_curve[lo][np.argmax(load_curve[lo])]     # body-bounce resonance
F_RES2 = f_curve[~lo][np.argmax(load_curve[~lo])]   # wheel-hop resonance
peak1, peak2 = load_curve[lo].max(), load_curve[~lo].max()

# valley between the two peaks separates the two resonance regimes
mid = (f_curve > F_RES1) & (f_curve < F_RES2)
F_VALLEY = f_curve[mid][np.argmin(load_curve[mid])]

A_ROAD = 0.02         # assumed real road-bump amplitude [m] (20 mm) for load readout
DANGER = 0.80         # severity threshold for the red "danger" colour
VIS = 0.45            # visual scale: screen units per unit road-displacement ratio


def severity(f):
    """Dynamic load relative to the *local* resonance peak (1.0 = at a peak)."""
    l = abs(responses(f)[2])
    pk = peak1 if f <= F_VALLEY else peak2
    return float(np.clip(l / pk, 0, 1))


def dynamic_load_N(f):
    """Dynamic wheel-load amplitude in newtons for the assumed road bump."""
    return abs(responses(f)[2]) * A_ROAD


def freq_at(frame):
    return F_MIN * (F_MAX / F_MIN) ** (frame / (N_FRAMES - 1))


def load_color(r):
    if r < 0.5:
        return "tab:green"
    if r < DANGER:
        return "gold"
    return "tab:red"


# ----------------------------------------------------------------------
# Left-panel geometry (rest positions)
# ----------------------------------------------------------------------
X_CENTER = 3.0
ROAD_BASE = 1.6
ROAD_AMP = 0.30
TIRE_R = 0.8
TIRE_SPRING_REST = 1.3
TIRE_CENTER_REST = ROAD_BASE + TIRE_SPRING_REST + TIRE_R     # 3.7
SUSP_REST = 3.6
BODY_H, BODY_W = 1.4, 3.2
BODY_CENTER_REST = TIRE_CENTER_REST + TIRE_R + SUSP_REST + BODY_H / 2  # ~9.4
SPRING_X = X_CENTER - 0.8
DAMPER_X = X_CENTER + 0.8
ROAD_X = np.linspace(0, 12, 700)


def wavelength(f):
    return np.clip(4.0 / f, 0.5, 24.0)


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


# ----------------------------------------------------------------------
# Figure / axes
# ----------------------------------------------------------------------
fig, (axL, axR) = plt.subplots(1, 2, figsize=(13.5, 7))
fig.suptitle("2-DOF Quarter-Car — Body Bounce & Wheel Hop",
             fontsize=15, fontweight="bold")

# ---- left panel ---------------------------------------------------------
axL.set_xlim(0, 12)
axL.set_ylim(0, 12)
axL.set_aspect("equal")
axL.set_title("Animation  (m=400, m_u=50 kg, k=20000, c=1500, k_tire=150000)")
axL.set_xlabel("Vehicle forward direction →")
axL.set_yticks([])
axL.grid(True, linestyle="--", linewidth=0.4, alpha=0.4)

road_line, = axL.plot([], [], color="0.3", linewidth=2.5, zorder=2)
ground_fill = None

tire_spring, = axL.plot([], [], linewidth=3, color="tab:green", zorder=3)
tire = Circle((X_CENTER, TIRE_CENTER_REST), TIRE_R, facecolor="0.15",
              edgecolor="black", linewidth=2, zorder=4)
rim = Circle((X_CENTER, TIRE_CENTER_REST), TIRE_R * 0.4, facecolor="0.7",
             edgecolor="black", linewidth=1.5, zorder=5)
axL.add_patch(tire)
axL.add_patch(rim)

susp_spring, = axL.plot([], [], color="tab:blue", linewidth=2.5, zorder=3)
DAMP_LEN = 1.5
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

info_text = axL.text(0.3, 11.3, "", fontsize=11, fontweight="bold", va="top",
                     bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.9))

# ---- right panel --------------------------------------------------------
axR.semilogx(f_curve, load_curve, color="tab:blue", linewidth=2, label="Dynamic wheel load")
sev_curve = np.array([severity(f) for f in f_curve])
danger_curve = np.where(sev_curve >= DANGER, load_curve, np.nan)
axR.semilogx(f_curve, danger_curve, color="tab:red", linewidth=3.5, label="Danger zone")
axR.axvline(F_RES1, color="gray", linestyle="--", linewidth=1.4,
            label=f"Body bounce ≈ {F_RES1:.2f} Hz")
axR.axvline(F_RES2, color="dimgray", linestyle="-.", linewidth=1.4,
            label=f"Wheel hop ≈ {F_RES2:.2f} Hz")
axR.set_xlim(F_MIN, F_MAX)
axR.set_ylim(0, load_curve.max() * 1.1)
axR.set_xlabel("Frequency [Hz]")
axR.set_ylabel("Normalized dynamic wheel load  |F/X_road|  [N/m]")
axR.set_title("Dynamic Wheel Load — Frequency Response")
axR.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.7)
axR.legend(loc="upper left", fontsize=9)

moving_dot, = axR.plot([], [], "o", color="tab:red", markersize=13, zorder=5)

# ----------------------------------------------------------------------
# Animation
# ----------------------------------------------------------------------
phase = 0.0


def clamp(v, lim=1.2):
    return max(-lim, min(lim, v))


def init():
    for ln in (road_line, tire_spring, susp_spring, piston_rod, piston_head, moving_dot):
        ln.set_data([], [])
    info_text.set_text("")
    return road_line, tire_spring, susp_spring, piston_rod, piston_head, moving_dot, info_text


def update(frame):
    global phase, ground_fill

    f = freq_at(frame)
    Zs, Zu, Ft = responses(f)
    phase += 2.0 * np.pi * f * DT
    e = np.exp(1j * phase)
    k_road = 2.0 * np.pi / wavelength(f)

    # --- scrolling road + ground fill ---
    road_y = ROAD_BASE + VIS * np.real(e) * 1.0          # contact reference
    road_profile = ROAD_BASE + VIS * np.cos(phase + k_road * (ROAD_X - X_CENTER))
    road_line.set_data(ROAD_X, road_profile)
    if ground_fill is not None:
        ground_fill.remove()
    ground_fill = axL.fill_between(ROAD_X, road_profile, 0, color="0.82", zorder=1)
    road_contact_y = ROAD_BASE + VIS * np.cos(phase)

    # --- displacements (real parts of complex steady-state response) ---
    disp_u = clamp(VIS * np.real(Zu * e))
    disp_s = clamp(VIS * np.real(Zs * e))
    tire_cy = TIRE_CENTER_REST + disp_u
    body_cy = BODY_CENTER_REST + disp_s
    tire_bottom = tire_cy - TIRE_R
    tire_top = tire_cy + TIRE_R
    body_bottom = body_cy - BODY_H / 2

    # --- dynamic wheel load (real units) + colour ---
    r = severity(f)
    col = load_color(r)
    F_dyn = A_ROAD * np.real(Ft * e)                     # instantaneous dynamic load [N]

    # --- tire spring (colour-coded by load) ---
    tsx, tsy = spring_coords(X_CENTER, tire_bottom, road_contact_y, coils=6, width=0.45)
    tire_spring.set_data(tsx, tsy)
    tire_spring.set_color(col)
    tire.set_edgecolor(col)
    tire.set_linewidth(3)

    # --- tire / wheel ---
    tire.center = (X_CENTER, tire_cy)
    rim.center = (X_CENTER, tire_cy)

    # --- suspension spring + damper ---
    sx, sy = spring_coords(SPRING_X, body_bottom, tire_top)
    susp_spring.set_data(sx, sy)
    damper_body.set_y(body_bottom - DAMP_LEN)
    head_y = body_bottom - DAMP_LEN + 0.45
    piston_rod.set_data([DAMPER_X, DAMPER_X], [tire_top, head_y])
    piston_head.set_data([DAMPER_X - 0.22, DAMPER_X + 0.22], [head_y, head_y])

    # --- body ---
    body.set_y(body_bottom)
    body_label.set_position((X_CENTER, body_cy))

    # --- readout ---
    level = "HIGH" if r >= DANGER else ("MODERATE" if r >= 0.5 else "LOW")
    pct = abs(F_dyn) / STATIC_LOAD * 100
    info_text.set_text(
        f"f = {f:5.2f} Hz\n"
        f"dynamic load = {F_dyn:+7.0f} N\n"
        f"static load  = {STATIC_LOAD:7.0f} N  ({pct:3.0f}%)\n"
        f"severity: {level}")

    moving_dot.set_data([f], [abs(Ft)])
    moving_dot.set_color(col)

    return (road_line, ground_fill, tire_spring, tire, rim, susp_spring,
            damper_body, piston_rod, piston_head, body, body_label,
            moving_dot, info_text)


anim = FuncAnimation(fig, update, frames=N_FRAMES, init_func=init,
                     interval=1000 / FPS, blit=False, repeat=True)

plt.tight_layout(rect=[0, 0, 1, 0.95])

if __name__ == "__main__":
    print(f"Body-bounce resonance : {F_RES1:.2f} Hz")
    print(f"Wheel-hop resonance   : {F_RES2:.2f} Hz")
    print(f"Static wheel load     : {STATIC_LOAD:.0f} N")
    print(f"Assumed road amplitude: {A_ROAD*1000:.1f} mm")
    # anim.save("quarter_car_2dof.mp4", fps=FPS, dpi=150)
    plt.show()
