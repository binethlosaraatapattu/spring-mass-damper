"""
Quarter-car suspension model — real-time animation (matplotlib FuncAnimation).

Left panel (bottom -> top):
    * scrolling sinusoidal road surface (simulates the car driving forward)
    * tire (circle) that rides up/down on the road profile
    * spring (zigzag) + damper (cylinder) in parallel
    * car body (sprung mass, m = 400 kg) at the top

As the excitation frequency sweeps 0.1 -> 10 Hz, the road wavelength shortens
and the body responds according to:

    X(w) = F0 / sqrt((k - m*w^2)^2 + (c*w)^2)
    normalized:  X/X_static = k / sqrt((k - m*w^2)^2 + (c*w)^2)

The body oscillates with maximum amplitude at resonance (~1.13 Hz) and becomes
progressively isolated (still) above resonance.

Right panel:
    * pre-plotted theoretical normalized-displacement curve (log-x, 0.1-10 Hz)
    * red dot tracing the current frequency
    * dashed vertical line at the resonance frequency (1.13 Hz)

Both panels update synchronously at 30 fps.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from matplotlib.animation import FuncAnimation

# ----------------------------------------------------------------------
# System parameters
# ----------------------------------------------------------------------
m = 400.0      # sprung mass [kg]
c = 1500.0     # damping coefficient [Ns/m]
k = 20000.0    # stiffness [N/m]

F_MIN, F_MAX = 0.1, 10.0
F_RES = np.sqrt(k / m) / (2.0 * np.pi)      # ~1.13 Hz

FPS = 30
DURATION = 24.0
N_FRAMES = int(FPS * DURATION)
DT = 1.0 / FPS


def disp_ratio(f_hz):
    """Normalized displacement ratio X/X_static at frequency f [Hz]."""
    w = 2.0 * np.pi * f_hz
    return k / np.sqrt((k - m * w**2)**2 + (c * w)**2)


def freq_at(frame):
    """Logarithmic frequency sweep across all frames."""
    return F_MIN * (F_MAX / F_MIN) ** (frame / (N_FRAMES - 1))


# ----------------------------------------------------------------------
# Left-panel geometry
# ----------------------------------------------------------------------
X_CENTER = 3.0            # horizontal centre of tire / body
ROAD_BASE = 1.6          # mean road height
ROAD_AMP = 0.35          # road bump amplitude
TIRE_R = 0.85            # tire radius
BODY_W, BODY_H = 3.2, 1.3
BODY_Y0 = 9.2            # body centre at rest
BODY_AMP = 0.55          # visual amplitude per unit response ratio
SPRING_X = X_CENTER - 0.8
DAMPER_X = X_CENTER + 0.8
ROAD_X = np.linspace(0, 12, 600)   # road sample points


def wavelength(f):
    """Road wavelength shortens as frequency rises (clamped for display)."""
    return np.clip(4.0 / f, 0.5, 24.0)


def spring_coords(cx, y_top, y_bottom, coils=8, width=0.5):
    """x, y arrays for a vertical zigzag spring between y_bottom and y_top."""
    total = y_top - y_bottom
    lead = 0.12 * total
    z_top, z_bot = y_top - lead, y_bottom + lead
    ys = np.linspace(z_top, z_bot, 2 * coils + 1)
    xs = np.full_like(ys, cx)
    xs[1:-1:2] = cx - width / 2
    xs[2:-1:2] = cx + width / 2
    x = np.concatenate(([cx], xs, [cx]))
    y = np.concatenate(([y_top], ys, [y_bottom]))
    return x, y


# ----------------------------------------------------------------------
# Figure / axes
# ----------------------------------------------------------------------
fig, (axL, axR) = plt.subplots(1, 2, figsize=(13, 6.5))
fig.suptitle("Quarter-Car Suspension — Live Frequency Sweep",
             fontsize=15, fontweight="bold")

# ---- Left panel ---------------------------------------------------------
axL.set_xlim(0, 12)
axL.set_ylim(0, 12)
axL.set_aspect("equal")
axL.set_title("Animation  (m=400 kg, k=20000 N/m, c=1500 Ns/m)")
axL.set_xlabel("Vehicle forward direction →")
axL.set_yticks([])
axL.grid(True, linestyle="--", linewidth=0.4, alpha=0.4)

# road line + ground fill (ground fill is recreated each frame)
road_line, = axL.plot([], [], color="0.3", linewidth=2.5, zorder=2)
ground_fill = None

# tire
tire = Circle((X_CENTER, ROAD_BASE + TIRE_R), TIRE_R, facecolor="0.15",
              edgecolor="black", linewidth=2, zorder=4)
rim = Circle((X_CENTER, ROAD_BASE + TIRE_R), TIRE_R * 0.4, facecolor="0.7",
             edgecolor="black", linewidth=1.5, zorder=5)
axL.add_patch(tire)
axL.add_patch(rim)

# car body (sprung mass)
body = Rectangle((X_CENTER - BODY_W / 2, BODY_Y0 - BODY_H / 2), BODY_W, BODY_H,
                 facecolor="tab:blue", edgecolor="black", linewidth=2, zorder=5)
axL.add_patch(body)
body_label = axL.text(X_CENTER, BODY_Y0, "Car body\nm = 400 kg", color="white",
                      ha="center", va="center", fontsize=10, fontweight="bold",
                      zorder=6)

# spring (zigzag)
spring_line, = axL.plot([], [], color="tab:green", linewidth=2.5, zorder=3)

# damper: cylinder attached to body + piston rod down to tire
DAMP_LEN = 1.6
damper_body = Rectangle((DAMPER_X - 0.28, 0), 0.56, DAMP_LEN, facecolor="0.85",
                        edgecolor="black", linewidth=1.8, zorder=3)
axL.add_patch(damper_body)
piston_rod, = axL.plot([], [], color="black", linewidth=2.5, zorder=4)
piston_head, = axL.plot([], [], color="tab:red", linewidth=6, zorder=4)

freq_text = axL.text(0.4, 11.2, "", fontsize=12, fontweight="bold",
                     bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.85))

# ---- Right panel --------------------------------------------------------
f_curve = np.logspace(np.log10(F_MIN), np.log10(F_MAX), 1000)
axR.semilogx(f_curve, disp_ratio(f_curve), color="tab:blue", linewidth=2,
             label="Theoretical response")
axR.axvline(F_RES, color="gray", linestyle="--", linewidth=1.5,
            label=f"Resonance ≈ {F_RES:.2f} Hz")
axR.set_xlim(F_MIN, F_MAX)
axR.set_ylim(0, 2.5)
axR.set_xlabel("Frequency [Hz]")
axR.set_ylabel(r"Normalized displacement  $X/X_{static}$")
axR.set_title("Frequency Response")
axR.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.7)
axR.legend(loc="upper right")

moving_dot, = axR.plot([], [], "o", color="tab:red", markersize=13, zorder=5)

# ----------------------------------------------------------------------
# Animation
# ----------------------------------------------------------------------
phase = 0.0   # accumulated excitation phase (tire bob / road scroll)


def init():
    road_line.set_data([], [])
    spring_line.set_data([], [])
    piston_rod.set_data([], [])
    piston_head.set_data([], [])
    moving_dot.set_data([], [])
    freq_text.set_text("")
    return road_line, spring_line, piston_rod, piston_head, moving_dot, freq_text


def update(frame):
    global phase, ground_fill

    f = freq_at(frame)
    ratio = disp_ratio(f)

    # excitation phase advances at the current frequency
    phase += 2.0 * np.pi * f * DT
    k_road = 2.0 * np.pi / wavelength(f)

    # --- road: spatial sine that scrolls left as `phase` grows ---
    road_y = ROAD_BASE + ROAD_AMP * np.sin(phase + k_road * (ROAD_X - X_CENTER))
    road_line.set_data(ROAD_X, road_y)
    if ground_fill is not None:
        ground_fill.remove()
    ground_fill = axL.fill_between(ROAD_X, road_y, 0, color="0.82", zorder=1)

    # --- tire rides on the road profile under its contact point ---
    road_at_tire = ROAD_BASE + ROAD_AMP * np.sin(phase)
    tire_cy = road_at_tire + TIRE_R
    tire_top = tire_cy + TIRE_R
    tire.center = (X_CENTER, tire_cy)
    rim.center = (X_CENTER, tire_cy)

    # --- body responds with the transmissibility amplitude ---
    body_cy = BODY_Y0 + BODY_AMP * ratio * np.sin(phase)
    body_bottom = body_cy - BODY_H / 2
    body.set_y(body_cy - BODY_H / 2)
    body_label.set_position((X_CENTER, body_cy))

    # --- spring between tire top and body bottom ---
    sx, sy = spring_coords(SPRING_X, body_bottom, tire_top)
    spring_line.set_data(sx, sy)

    # --- damper: cylinder hangs from body, piston rod up from tire ---
    damper_body.set_y(body_bottom - DAMP_LEN)
    head_y = body_bottom - DAMP_LEN + 0.5      # piston plate inside the cylinder
    piston_rod.set_data([DAMPER_X, DAMPER_X], [tire_top, head_y])
    piston_head.set_data([DAMPER_X - 0.22, DAMPER_X + 0.22], [head_y, head_y])

    # --- readout + right-panel marker ---
    state = "RESONANCE!" if abs(f - F_RES) < 0.08 else ""
    freq_text.set_text(f"f = {f:5.2f} Hz\nX/Xstatic = {ratio:4.2f}  {state}")
    moving_dot.set_data([f], [ratio])

    return (road_line, ground_fill, tire, rim, body, body_label, spring_line,
            damper_body, piston_rod, piston_head, moving_dot, freq_text)


anim = FuncAnimation(fig, update, frames=N_FRAMES, init_func=init,
                     interval=1000 / FPS, blit=False, repeat=True)

plt.tight_layout(rect=[0, 0, 1, 0.95])

if __name__ == "__main__":
    # To export instead of showing:
    #   anim.save("quarter_car.mp4", fps=FPS, dpi=150)
    plt.show()
