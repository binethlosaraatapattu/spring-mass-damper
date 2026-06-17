"""
Real-time animation of a spring-mass-damper system (matplotlib FuncAnimation).

Left panel  : vertical spring-mass-damper, block oscillates as the excitation
              frequency sweeps from 0.1 Hz to 10 Hz. Spring drawn as a zigzag,
              damper as a cylinder + piston.
Right panel : theoretical normalized displacement curve with a moving dot
              marking the current frequency.

    X(w) / X_static = k / sqrt((k - m*w^2)^2 + (c*w)^2)
                    = 20000 / sqrt((20000 - 400*w^2)^2 + (1500*w)^2)

Both panels update simultaneously at 30 fps.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.animation import FuncAnimation

# ----------------------------------------------------------------------
# System parameters
# ----------------------------------------------------------------------
m = 400.0      # mass [kg]
c = 1500.0     # damping coefficient [Ns/m]
k = 20000.0    # stiffness [N/m]

F_MIN, F_MAX = 0.1, 10.0     # frequency sweep range [Hz]
FPS = 30
DURATION = 20.0              # seconds for a full sweep
N_FRAMES = int(FPS * DURATION)
DT = 1.0 / FPS


def disp_ratio(f_hz):
    """Normalized displacement ratio X/X_static at frequency f [Hz]."""
    w = 2.0 * np.pi * f_hz
    return k / np.sqrt((k - m * w**2)**2 + (c * w)**2)


# ----------------------------------------------------------------------
# Drawing helpers (left panel geometry)
# ----------------------------------------------------------------------
CEIL_Y = 11.0               # fixed support height
BLOCK_W, BLOCK_H = 2.2, 1.4
SPRING_X = -0.7             # spring horizontal position
DAMPER_X = 0.7             # damper horizontal position
BLOCK_Y0 = 3.0             # block centre at rest
AMP = 0.55                  # visual amplitude scaling (per unit ratio)


def spring_coords(cx, y_top, y_bottom, coils=9, width=0.5):
    """Return x, y arrays for a vertical zigzag spring."""
    total = y_top - y_bottom
    lead = 0.12 * total                      # straight ends
    z_top, z_bot = y_top - lead, y_bottom + lead
    ys = np.linspace(z_top, z_bot, 2 * coils + 1)
    xs = np.full_like(ys, cx)
    xs[1:-1:2] = cx - width / 2              # zigzag out and back
    xs[2:-1:2] = cx + width / 2
    # prepend/append the straight lead segments
    x = np.concatenate(([cx], xs, [cx]))
    y = np.concatenate(([y_top], ys, [y_bottom]))
    return x, y


# ----------------------------------------------------------------------
# Figure / axes
# ----------------------------------------------------------------------
fig, (axL, axR) = plt.subplots(1, 2, figsize=(12, 6))
fig.suptitle("Spring-Mass-Damper: Live Frequency Sweep", fontsize=14, fontweight="bold")

# ---- Left panel: the mechanism -----------------------------------------
axL.set_xlim(-3, 3)
axL.set_ylim(0, 12)
axL.set_aspect("equal")
axL.set_title("Animation (m=400 kg, k=20000 N/m, c=1500 Ns/m)")
axL.set_xlabel("Mechanical model")
axL.set_yticks([])
axL.grid(True, linestyle="--", linewidth=0.4, alpha=0.5)

# fixed ceiling (hatched bar)
axL.add_patch(Rectangle((-3, CEIL_Y), 6, 0.4, facecolor="0.7",
                        edgecolor="black", hatch="////"))
axL.plot([-3, 3], [CEIL_Y, CEIL_Y], color="black", linewidth=1.5)

# block (mass)
block = Rectangle((-BLOCK_W / 2, BLOCK_Y0 - BLOCK_H / 2), BLOCK_W, BLOCK_H,
                  facecolor="tab:blue", edgecolor="black", linewidth=1.5, zorder=5)
axL.add_patch(block)
mass_label = axL.text(0, BLOCK_Y0, "m", color="white", ha="center", va="center",
                      fontsize=14, fontweight="bold", zorder=6)

# spring (zigzag line)
spring_line, = axL.plot([], [], color="tab:green", linewidth=2, zorder=3)

# damper: outer cylinder body (fixed to ceiling) + piston rod (moves with block)
damper_body = Rectangle((DAMPER_X - 0.3, CEIL_Y - 2.0), 0.6, 2.0,
                        facecolor="0.85", edgecolor="black", linewidth=1.5, zorder=2)
axL.add_patch(damper_body)
piston_rod, = axL.plot([], [], color="black", linewidth=2.5, zorder=3)      # rod
piston_head, = axL.plot([], [], color="tab:red", linewidth=6, zorder=4)     # piston plate

freq_text = axL.text(-2.8, 0.6, "", fontsize=12, fontweight="bold",
                     bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8))

# ---- Right panel: theoretical curve ------------------------------------
f_curve = np.logspace(np.log10(F_MIN), np.log10(F_MAX), 1000)
axR.semilogx(f_curve, disp_ratio(f_curve), color="tab:blue", linewidth=2,
             label="Theoretical curve")
axR.set_xlim(F_MIN, F_MAX)
axR.set_ylim(0, 2.5)
axR.set_xlabel("Frequency [Hz]")
axR.set_ylabel(r"Normalized displacement  $X/X_{static}$")
axR.set_title("Frequency Response")
axR.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.7)
axR.legend(loc="upper right")

moving_dot, = axR.plot([], [], "o", color="tab:red", markersize=12, zorder=5)
vline = axR.axvline(F_MIN, color="tab:red", linestyle=":", linewidth=1, alpha=0.7)

# ----------------------------------------------------------------------
# Animation state
# ----------------------------------------------------------------------
phase = 0.0   # accumulated oscillation phase [rad]


def freq_at(frame):
    """Logarithmic sweep from F_MIN to F_MAX across all frames."""
    return F_MIN * (F_MAX / F_MIN) ** (frame / (N_FRAMES - 1))


def init():
    spring_line.set_data([], [])
    piston_rod.set_data([], [])
    piston_head.set_data([], [])
    moving_dot.set_data([], [])
    freq_text.set_text("")
    return (spring_line, piston_rod, piston_head, block, mass_label,
            moving_dot, vline, freq_text)


def update(frame):
    global phase

    f = freq_at(frame)
    ratio = disp_ratio(f)

    # accumulate phase using the instantaneous excitation frequency
    phase += 2.0 * np.pi * f * DT
    disp = AMP * ratio * np.sin(phase)

    block_cy = BLOCK_Y0 + disp
    block_top = block_cy + BLOCK_H / 2

    # block + mass label
    block.set_y(block_cy - BLOCK_H / 2)
    mass_label.set_position((0, block_cy))

    # spring from ceiling to block top
    sx, sy = spring_coords(SPRING_X, CEIL_Y, block_top)
    spring_line.set_data(sx, sy)

    # damper piston: rod from block top up into the cylinder, head inside body
    head_y = CEIL_Y - 1.0 + disp * 0.6      # piston plate slides inside the cylinder
    piston_rod.set_data([DAMPER_X, DAMPER_X], [block_top, head_y])
    piston_head.set_data([DAMPER_X - 0.22, DAMPER_X + 0.22], [head_y, head_y])

    # frequency readout
    freq_text.set_text(f"f = {f:5.2f} Hz\nX/Xstatic = {ratio:4.2f}")

    # right panel marker
    moving_dot.set_data([f], [ratio])
    vline.set_xdata([f, f])

    return (spring_line, piston_rod, piston_head, block, mass_label,
            moving_dot, vline, freq_text)


anim = FuncAnimation(fig, update, frames=N_FRAMES, init_func=init,
                     interval=1000 / FPS, blit=False, repeat=True)

plt.tight_layout(rect=[0, 0, 1, 0.96])

if __name__ == "__main__":
    # To save a video instead of showing:
    #   anim.save("spring_mass_damper.mp4", fps=FPS, dpi=150)
    plt.show()
