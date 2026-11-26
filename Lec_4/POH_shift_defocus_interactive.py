# =============================================================================
# PHASE-ONLY HOLOGRAPHY: SHIFT AND DEFOCUS — INTERACTIVE VERSION
#                        (FRESNEL SINGLE-STEP PROPAGATION)
#
# Author: Marco Astarita
# Date: November 26, 2026
#
# Description:
# Interactive companion of POH_shift_defocus.py. A phase-only Fourier hologram
# H0 = exp(i*phi0) is displayed on the SLM and we ADD analytic phase terms:
#
#   LINEAR phase    phi_lin  = k (sin(theta_x) x + sin(theta_y) y)
#                   -> a prism: the image SHIFTS laterally by ~ z*sin(theta)
#
#   QUADRATIC phase phi_quad = -k (x^2 + y^2) / (2 f_lens)
#                   -> a lens: the image, normally at infinity, is FOCUSED at
#                      the finite distance z = f_lens
#
# The SLM field is propagated to a distance z with the single-step Fresnel
# method of Lecture 1 (valid for z >= z_c = N*dx^2/lam). Note: the output pixel
# is lam*z/(N*dx), so the observation window grows with z (axes in mm).
#
# HOW TO USE
#   Run as a script:  python POH_shift_defocus_interactive.py
#   A window opens with sliders:
#     - theta_x, theta_y   tilt of the linear phase [deg]
#     - f_lens             focal length of the lens phase [cm]
#     - z                  observation distance from the SLM [cm]
#   Each slider has a number box on its right: click it, type a value and
#   press Enter to set it exactly.
#   Check boxes switch the linear / quadratic terms ON and OFF.
#   "z = f" moves the observation plane to the focal plane of the lens.
#
#   Things to try:
#     1) Lens OFF: move z -> the image is always blurred (it lives at infinity).
#     2) Lens ON:  press "z = f" -> sharp image. Move z away -> defocus.
#     3) Change f_lens -> the focal plane moves: press "z = f" again.
#     4) Add a tilt -> the image slides across the window (blazed grating).
#     5) Push the tilt or 1/z - 1/f too far -> aliasing (warning in the box).
# =============================================================================

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, CheckButtons, TextBox
from numpy.fft import fftshift, ifftshift, fftfreq
from scipy.fft import fft2, ifft2   # multithreaded FFT: smooth sliders
from PIL import Image

# In a Jupyter / VS Code interactive window, sliders need a GUI backend
try:
    get_ipython().run_line_magic("matplotlib", "qt")  # type: ignore[name-defined]
except Exception:
    pass

# =============================================================================
# 1. PHYSICAL PARAMETERS
# =============================================================================
res = 1080            # SLM resolution (square region)
dx = 8e-6             # SLM pixel pitch [m]
lam = 532e-9          # Wavelength [m]
k = 2 * np.pi / lam

target_path = "m_big_centered.bmp"   # Centred object: shifts are easy to read

# Initial values of the controls
theta_x0_deg = 0.5
theta_y0_deg = 0.0
f_lens0 = 0.30        # [m]
z0 = 0.30             # [m]

# Sampling limits (Lecture 1)
z_c = res * dx**2 / lam                       # single-step valid for z >= z_c
theta_max_deg = np.degrees(np.arcsin(lam / (2 * dx)))   # 2-pixel grating
print(f"z_c = {z_c*1e2:.1f} cm,  max tilt = {theta_max_deg:.2f} deg")

# =============================================================================
# 2. FUNCTIONS
# =============================================================================
def fresnel_single_step(u1, r2, lam, z):
    """
    Single-step Fresnel propagation: quadratic phase on the SLM, then one FFT.
    r2 = x^2 + y^2 on the SLM. Output pixel = lam*z/(N*dx).
    """
    u1_ = u1 * np.exp(1j * (np.pi / (lam * z)) * r2)
    return fftshift(fft2(ifftshift(u1_), workers=-1)) / (lam * z)


def output_extent_mm(z):
    """Physical extent [mm] of the single-step output plane at distance z."""
    x2 = lam * z * fftshift(fftfreq(res, d=dx))
    return [x2[0]*1e3, x2[-1]*1e3, x2[-1]*1e3, x2[0]*1e3]


def load_intensity(path, res):
    """Grayscale image -> intensity normalized to 1, resized to res x res."""
    img = Image.open(path).convert("L").resize((res, res), Image.LANCZOS)
    intensity = np.asarray(img, dtype=np.float64)
    return intensity / intensity.max()


# =============================================================================
# 3. BASE PHASE-ONLY FOURIER HOLOGRAM H0 (image at infinity)
# =============================================================================
target_amp = np.sqrt(load_intensity(target_path, res))
rand_phase = 2 * np.pi * np.random.rand(res, res)
O = fftshift(ifft2(ifftshift(target_amp * np.exp(1j * rand_phase)), workers=-1))
phi0 = np.angle(O).astype(np.float32)
H0 = np.exp(1j * phi0)

# SLM coordinates (float32 / complex64 for speed)
x = ((np.arange(res) - res // 2) * dx).astype(np.float32)
X, Y = np.meshgrid(x, x)
R2 = X**2 + Y**2
slm_extent_mm = [x[0]*1e3, x[-1]*1e3, x[-1]*1e3, x[0]*1e3]

# The full SLM is ~1000 px but the screen panel only ~400 px: fine fringes would
# show a fake moire. The ADDED phase is therefore shown on a central zoom.
zoom = slice(res//2 - res//8, res//2 + res//8)
zoom_extent_mm = [x[zoom][0]*1e3, x[zoom][-1]*1e3, x[zoom][-1]*1e3, x[zoom][0]*1e3]


def bin2(I):
    """2x2 binning for display: 4x fewer pixels to draw, and less speckle."""
    return I.reshape(res // 2, 2, res // 2, 2).mean(axis=(1, 3))


def display_vmax(I):
    """99.9th percentile on a subsample: saturates the few speckle peaks, fast."""
    return np.percentile(I[::2, ::2], 99.9)

# =============================================================================
# 4. PHYSICS OF ONE FRAME
# =============================================================================
def added_phases(theta_x_deg, theta_y_deg, f_lens, lin_on, quad_on):
    """Linear and quadratic phase added on the SLM (0 when switched off)."""
    phi_lin = 0.0
    if lin_on:
        # float32 scalars keep the arrays in float32 / complex64 (NumPy 2 rules)
        sx = np.float32(np.sin(np.radians(theta_x_deg)))
        sy = np.float32(np.sin(np.radians(theta_y_deg)))
        phi_lin = np.float32(k) * (sx * X + sy * Y)
    phi_quad = np.float32(-k / (2 * f_lens)) * R2 if quad_on else 0.0
    return phi_lin, phi_quad


def reconstruct(H_slm, z):
    """Normalized intensity at distance z (single-step Fresnel)."""
    I_z = np.abs(fresnel_single_step(H_slm, R2, lam, z))**2
    return I_z / I_z.max()

# =============================================================================
# 5. FIGURE LAYOUT
# =============================================================================
fig = plt.figure(figsize=(16, 9.5))
fig.canvas.manager.set_window_title("POH shift & defocus — single-step Fresnel")
gs = fig.add_gridspec(2, 3, left=0.06, right=0.98, top=0.93, bottom=0.30,
                      height_ratios=[3, 1.4], hspace=0.35, wspace=0.25)

ax_add = fig.add_subplot(gs[0, 0])     # added phase (wrapped)
ax_holo = fig.add_subplot(gs[0, 1])    # total hologram phase
ax_rec = fig.add_subplot(gs[0, 2])     # reconstruction at z
ax_prof = fig.add_subplot(gs[1, 0:2])  # added phase profile along x
ax_info = fig.add_subplot(gs[1, 2])    # text box
ax_info.axis("off")

blank_half = np.zeros((res // 2, res // 2))
im_add = ax_add.imshow(np.zeros((res // 4, res // 4)), cmap="twilight",
                       vmin=-np.pi, vmax=np.pi, extent=zoom_extent_mm)
ax_add.set_title("ADDED phase φ_lin + φ_quad (mod 2π)\ncentral zoom of the SLM")
ax_add.set_xlabel("x on SLM [mm]"); ax_add.set_ylabel("y on SLM [mm]")
fig.colorbar(im_add, ax=ax_add, fraction=0.046, pad=0.03, label="[rad]")

im_holo = ax_holo.imshow(blank_half, cmap="twilight",
                         vmin=-np.pi, vmax=np.pi, extent=slm_extent_mm)
ax_holo.set_title("Hologram on SLM  φ0 + added (mod 2π)\nfull SLM")
ax_holo.set_xlabel("x on SLM [mm]"); ax_holo.set_ylabel("y on SLM [mm]")
fig.colorbar(im_holo, ax=ax_holo, fraction=0.046, pad=0.03, label="[rad]")

im_rec = ax_rec.imshow(blank_half, cmap="hot", extent=output_extent_mm(z0))
ax_rec.set_xlabel("x [mm]"); ax_rec.set_ylabel("y [mm]")
fig.colorbar(im_rec, ax=ax_rec, fraction=0.046, pad=0.03, label="Norm. intensity")

# Central cut (y = 0) of the UNWRAPPED added phase: linear = line, lens = parabola
x_mm = x * 1e3
row = res // 2
line_lin, = ax_prof.plot(x_mm, 0 * x_mm, "--", color="tab:blue", label="linear  φ_lin")
line_quad, = ax_prof.plot(x_mm, 0 * x_mm, "--", color="tab:orange", label="quadratic  φ_quad")
line_add, = ax_prof.plot(x_mm, 0 * x_mm, color="k", lw=2, label="total added")
ax_prof.set_title("Added phase along y = 0 (unwrapped)")
ax_prof.set_xlabel("x on SLM [mm]"); ax_prof.set_ylabel("phase [rad]")
ax_prof.grid(alpha=0.3); ax_prof.legend(loc="upper right")
ax_prof.set_xlim(x_mm[0], x_mm[-1])

info_text = ax_info.text(0.0, 1.0, "", va="top", family="monospace", fontsize=10,
                         transform=ax_info.transAxes)

# =============================================================================
# 6. CONTROLS: slider + editable number box (type a value and press Enter)
# =============================================================================
def add_control(y, label, vmin, vmax, vinit, fmt, color="tab:blue"):
    s = Slider(fig.add_axes([0.10, y, 0.47, 0.025]), label, vmin, vmax,
               valinit=vinit, color=color)
    s.valtext.set_visible(False)
    box = TextBox(fig.add_axes([0.59, y - 0.004, 0.06, 0.033]), "",
                  initial=fmt.format(vinit), textalignment="center")

    def on_submit(text):
        try:
            v = float(np.clip(float(text.replace(",", ".")), vmin, vmax))
        except ValueError:
            v = s.val
        if v != s.val:
            s.set_val(v)               # -> update() through the slider
        else:
            sync_box(v)                # just restore the formatted value

    def sync_box(v):
        with box._observers.blocked():  # avoid box -> slider -> box loop
            box.set_val(fmt.format(v))

    box.on_submit(on_submit)
    s.on_changed(sync_box)
    return s, box


z_min_cm = np.ceil(z_c * 1e2)
s_tx, box_tx = add_control(0.20, "θx [deg]", -theta_max_deg, theta_max_deg, theta_x0_deg, "{:.3f}")
s_ty, box_ty = add_control(0.16, "θy [deg]", -theta_max_deg, theta_max_deg, theta_y0_deg, "{:.3f}")
s_f, box_f = add_control(0.11, "f_lens [cm]", z_min_cm, 100, f_lens0 * 1e2, "{:.1f}")
s_z, box_z = add_control(0.06, "z [cm]", z_min_cm, 100, z0 * 1e2, "{:.1f}", color="tab:red")

chk = CheckButtons(fig.add_axes([0.69, 0.10, 0.13, 0.12]),
                   ["linear (shift)", "quadratic (lens)"], [True, True])
btn_zf = Button(fig.add_axes([0.84, 0.17, 0.12, 0.05]), "z = f")
btn_zero = Button(fig.add_axes([0.84, 0.11, 0.12, 0.05]), "tilt = 0")
btn_reset = Button(fig.add_axes([0.84, 0.05, 0.12, 0.05]), "Reset")

# =============================================================================
# 7. UPDATE: SLM panels are recomputed only when the added phase changes;
#    moving z alone costs just one propagation.
# =============================================================================
cache = {"key": None, "H_slm": None}
batch = {"on": False}


def update(_=None):
    if batch["on"]:
        return
    lin_on, quad_on = chk.get_status()
    tx, ty = s_tx.val, s_ty.val
    f = s_f.val * 1e-2
    z = s_z.val * 1e-2

    key = (tx if lin_on else 0, ty if lin_on else 0, f if quad_on else 0)
    if key != cache["key"]:
        phi_lin, phi_quad = added_phases(tx, ty, f, lin_on, quad_on)
        phi_add = phi_lin + phi_quad + np.zeros_like(X)
        cache["key"] = key
        cache["H_slm"] = H0 * np.exp(1j * phi_add)

        im_add.set_data(np.angle(np.exp(1j * phi_add[zoom, zoom])))
        im_holo.set_data(np.angle(cache["H_slm"][::2, ::2]))
        line_lin.set_ydata(phi_lin[row] if lin_on else 0 * x_mm)
        line_quad.set_ydata(phi_quad[row] if quad_on else 0 * x_mm)
        line_add.set_ydata(phi_add[row])
        ax_prof.relim(); ax_prof.autoscale_view(scalex=False)

    I_z = bin2(reconstruct(cache["H_slm"], z))
    ext = output_extent_mm(z)
    im_rec.set_data(I_z)
    im_rec.set_extent(ext)
    im_rec.set_clim(0, display_vmax(I_z))
    ax_rec.set_xlim(ext[0], ext[1]); ax_rec.set_ylim(ext[2], ext[3])

    # Expected image position / focus
    in_focus = quad_on and abs(z - f) < 0.005
    if quad_on:
        focus = "IN FOCUS" if in_focus else f"defocus z - f = {(z - f)*1e2:+.1f} cm"
    else:
        focus = "no lens → image at ∞"
    sx = np.sin(np.radians(tx)) if lin_on else 0.0
    sy = np.sin(np.radians(ty)) if lin_on else 0.0

    # Aliasing: local frequency of the total chirp at the SLM edge
    inv_f = 1 / f if quad_on else 0.0
    warn = "" if abs(1 / z - inv_f) <= 1 / z_c else "\n!! ALIASING: |1/z - 1/f| > 1/z_c"

    ax_rec.set_title(f"Reconstruction at z = {z*1e2:.1f} cm\n{focus}",
                     color="green" if in_focus else "black")
    info_text.set_text(
        f"λ = {lam*1e9:.0f} nm   Δx = {dx*1e6:.0f} µm   N = {res}\n"
        f"z_c = N·Δx²/λ      = {z_c*1e2:.1f} cm\n"
        f"output pixel λz/NΔx = {lam*z/(res*dx)*1e6:.1f} µm\n"
        f"window   λz/Δx      = {lam*z/dx*1e3:.1f} mm\n"
        f"expected shift z·sinθ:\n"
        f"   x = {z*sx*1e3:+.2f} mm,  y = {z*sy*1e3:+.2f} mm\n"
        f"lens: {'f = %.1f cm' % (f*1e2) if quad_on else 'OFF'}"
        f"{warn}"
    )
    info_text.set_color("red" if warn else "black")
    fig.canvas.draw_idle()


def batched(action):
    """Run several slider changes and redraw only once at the end."""
    batch["on"] = True
    try:
        action()
    finally:
        batch["on"] = False
    update()


def snap_z_to_f(_):
    s_z.set_val(s_f.val)


def zero_tilt(_):
    batched(lambda: (s_tx.set_val(0.0), s_ty.set_val(0.0)))


def reset(_):
    def action():
        for s in (s_tx, s_ty, s_f, s_z):
            s.reset()
        for i, status in enumerate(chk.get_status()):
            if not status:
                chk.set_active(i)
    batched(action)


for s in (s_tx, s_ty, s_f, s_z):
    s.on_changed(update)
chk.on_clicked(update)
btn_zf.on_clicked(snap_z_to_f)
btn_zero.on_clicked(zero_tilt)
btn_reset.on_clicked(reset)

update()
plt.show()
