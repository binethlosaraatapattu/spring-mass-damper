"""
Normalized body displacement of a spring-mass-damper system.

Transmissibility / displacement ratio:

    X(w) / X_static = k / sqrt((k - m*w^2)^2 + (c*w)^2)

with k = 20000, m = 400, c = 1500 this gives:

    X(w) / X_static = 20000 / sqrt((20000 - 400*w^2)^2 + (1500*w)^2)
"""

import numpy as np
import matplotlib.pyplot as plt

# System parameters
m = 400.0     # mass [kg]
c = 1500.0    # damping coefficient [Ns/m]
k = 20000.0   # stiffness [N/m]

# Frequency range in Hz (log scale), 0.1 to 10 Hz
f = np.logspace(np.log10(0.1), np.log10(10.0), 1000)  # [Hz]
w = 2.0 * np.pi * f                                    # angular frequency [rad/s]

# Normalized displacement ratio
ratio = k / np.sqrt((k - m * w**2)**2 + (c * w)**2)

# Plot (log-linear: X logarithmic, Y linear)
fig, ax = plt.subplots(figsize=(8, 5))
ax.semilogx(f, ratio, color="tab:blue", linewidth=2)

ax.set_xlim(0.1, 10)
ax.set_ylim(0, 2.5)
ax.set_xlabel("Frequency [Hz]")
ax.set_ylabel(r"Normalized displacement  $X/X_{static}$")
ax.set_title("Spring-Mass-Damper System: Normalized Body Displacement")
ax.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.7)

plt.tight_layout()
plt.savefig("spring_mass_damper.png", dpi=150)
plt.show()
