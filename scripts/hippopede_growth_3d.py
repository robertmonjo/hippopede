"""Generate hippopede_growth_3d.png.

Visualises the nested hippopede hypersurfaces for t = 0.5, 1, 2, 3.
For fixed t and angle chi, the radius is rho(t, chi) = sqrt(sin^2(chi) + 4*t^2*cos^2(chi)).
The surface is a body of revolution around the u-axis:
  u      = rho(t, chi) * cos(chi)
  R_perp = rho(t, chi) * sin(chi)  (distance from u-axis)
Shown in 3D as (u, R_perp * cos(phi), R_perp * sin(phi)).
"""

from __future__ import annotations

import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
from pathlib import Path

from PIL import Image, ImageOps

FIGS = Path(__file__).resolve().parents[1] / "figs"
FIGS.mkdir(exist_ok=True)
OUT = FIGS / "hippopede_growth_3d.png"

# Innermost surface: darkest + most opaque.
# Outermost surface: lightest + most transparent (so inner surfaces remain visible).
# Drawn from outermost to innermost so the opaque dark cores appear on top.
T_VALUES   = [3.0,     2.0,     1.0,     0.5    ]  # draw order: outer first
COLORS     = ["#c6dbef", "#6baed6", "#2171b5", "#08306b"]
ALPHAS     = [0.18,    0.40,    0.65,    0.88   ]

CHI = np.linspace(0, np.pi, 300)
PHI = np.linspace(0, 2 * np.pi, 120)
CHI_GRID, PHI_GRID = np.meshgrid(CHI, PHI)

# Light direction: azimuth 225°, altitude 45° (upper-left rear)
_az  = math.radians(225)
_alt = math.radians(45)
LIGHT = np.array([math.cos(_alt) * math.cos(_az),
                  math.cos(_alt) * math.sin(_az),
                  math.sin(_alt)])
AMBIENT  = 0.30   # fraction of ambient light (prevents totally black facets)
DIFFUSE  = 0.70   # fraction of diffuse light


def hippopede_surface(t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rho    = np.sqrt(np.sin(CHI_GRID) ** 2 + 4 * t ** 2 * np.cos(CHI_GRID) ** 2)
    u      = rho * np.cos(CHI_GRID)
    r_perp = rho * np.sin(CHI_GRID)
    y_ax   = r_perp * np.cos(PHI_GRID)
    z_ax   = r_perp * np.sin(PHI_GRID)
    return u, y_ax, z_ax


def surface_normals(u, y, z) -> np.ndarray:
    """Per-vertex outward unit normals via finite differences of the parametric grid."""
    # Tangent along chi (axis=1) and phi (axis=0)
    tu = np.stack([np.gradient(u, axis=1),
                   np.gradient(y, axis=1),
                   np.gradient(z, axis=1)], axis=-1)
    tv = np.stack([np.gradient(u, axis=0),
                   np.gradient(y, axis=0),
                   np.gradient(z, axis=0)], axis=-1)
    # Normal = tu × tv
    n = np.cross(tu, tv)
    mag = np.linalg.norm(n, axis=-1, keepdims=True)
    mag = np.where(mag < 1e-12, 1.0, mag)
    return n / mag


def shaded_facecolors(u, y, z, base_color) -> np.ndarray:
    """RGBA array with Lambertian shading from the surface normals."""
    rgb    = np.array(mcolors.to_rgb(base_color))
    normals = surface_normals(u, y, z)
    # Lambertian: intensity = ambient + diffuse * max(0, dot(n, L))
    dot    = np.einsum("...i,i->...", normals, LIGHT)
    intensity = AMBIENT + DIFFUSE * np.clip(dot, 0, 1)
    fc = rgb[np.newaxis, np.newaxis, :] * intensity[:, :, np.newaxis]
    return np.clip(fc, 0, 1)


# Single-column figure: after cropping its width is close to the column width of the journal (3.31 in), so
# the fonts are printed at about the sizes set here, smaller than the 9 pt of the caption.
plt.rcParams.update({"font.size": 7, "xtick.labelsize": 6, "ytick.labelsize": 6, "axes.labelsize": 7,
                     "grid.linewidth": 0.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
fig = plt.figure(figsize=(3.7, 2.9))
ax = fig.add_subplot(111, projection="3d")
fig.subplots_adjust(left=-0.06, right=0.90, bottom=0.04, top=1.0)

for t_val, color, alpha in zip(T_VALUES, COLORS, ALPHAS):
    u, y_ax, z_ax = hippopede_surface(t_val)
    fc = shaded_facecolors(u, y_ax, z_ax, color)
    ax.plot_surface(u, y_ax, z_ax, facecolors=fc, alpha=alpha,
                    linewidth=0, antialiased=True)

# Legend in increasing-t order (T_VALUES is decreasing for draw order)
for t_val, color in sorted(zip(T_VALUES, COLORS)):
    ax.plot([], [], [], color=color, lw=2.5, label=f"$t={t_val:g}$")

ax.view_init(elev=20, azim=-60)

# Proportional limits: the t = 3 surface spans u in [-6, 6] and the orthogonal directions [-3, 3];
# the box aspect matches these ranges, so the surfaces are not distorted.
pad = 0.4
ax.set_xlim3d(-6 - pad, 6 + pad)
ax.set_ylim3d(-3 - pad, 3 + pad)
ax.set_zlim3d(-3 - pad, 3 + pad)
ax.set_box_aspect([12.8, 6.8, 6.8], zoom=1.0)
ax.tick_params(pad=0)
ax.set_yticks([-3, 0, 3])   # the orthogonal axis is foreshortened: fewer ticks keep the labels apart
ax.set_xlabel("$u$", labelpad=0)
ax.set_ylabel(r"$\sqrt{x_1^2+x_2^2}$", labelpad=-2)
ax.zaxis.set_rotate_label(False)
ax.set_zlabel("$x_3$", labelpad=-6)

ax.legend(loc="upper left", bbox_to_anchor=(0.08, 0.90), fontsize=6.5, frameon=False, handlelength=1.5, ncol=4,
          columnspacing=1.0, borderaxespad=0.0)

# The canvas is saved whole (a tight bounding box clips the labels of 3D axes) and the white margin
# is then cropped from the image.
fig.savefig(OUT, dpi=400, facecolor="white")
plt.close(fig)
img = Image.open(OUT).convert("RGB")
box = ImageOps.invert(img).getbbox()
m = 12   # margin in pixels
img.crop((max(box[0] - m, 0), max(box[1] - m, 0), min(box[2] + m, img.width), min(box[3] + m, img.height))).save(OUT)
print(f"Saved {OUT}; printed width {(box[2] - box[0] + 2 * m) / 400:.2f} in")
