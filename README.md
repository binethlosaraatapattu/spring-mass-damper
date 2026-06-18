# Spring-Mass-Damper / Quarter-Car Visualizations

Python (matplotlib) scripts modeling a spring-mass-damper suspension system.

**Parameters:** m = 400 kg, c = 1500 Ns/m, k = 20000 N/m
Resonance ≈ 1.13 Hz. Normalized response:

```
X(ω) / X_static = k / sqrt((k - m·ω²)² + (c·ω)²)
```

## Scripts

| File | Description |
|------|-------------|
| `spring_mass_damper.py` | Static plot of the normalized displacement vs. frequency (log-x). |
| `spring_mass_damper_animation.py` | Two-panel live animation: oscillating mass + moving dot on the response curve. |
| `quarter_car_animation.py` | Single-mass quarter-car model: scrolling road → tire → spring/damper → car body, synced with the live frequency-response graph. |
| `quarter_car_2dof_animation.py` | Full 2-DOF model (sprung + unsprung mass, `k_tire = 150000 N/m`, `m_u = 50 kg`). Shows **both** resonances — body bounce (~1.13 Hz) and wheel hop (~9.8 Hz) — with a color-coded dynamic-wheel-load (grip safety) curve. |

## Requirements

```bash
pip install numpy matplotlib
```

## Run

```bash
python3 quarter_car_animation.py
```
