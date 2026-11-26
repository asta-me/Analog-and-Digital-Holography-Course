#%%
# =============================================================================
# PHASE-ONLY HOLOGRAPHY: LINEAR AND QUADRATIC PHASE TERMS (SHIFT AND FOCUS)
#
# Author: Marco Astarita
# Date: October 29, 2026
#
# Description:
# Starting from a phase-only Fourier hologram H0 = exp(i*phi0) we ADD two
# analytic phase terms on the SLM and see what happens to the reconstruction:
#
#   LINEAR phase   phi_lin  = k (sin(theta_x) x + sin(theta_y) y)
#                  = a prism / blazed grating -> the image SHIFTS laterally
#                  (shift = f * sin(theta) in the Fourier plane)
#
#   QUADRATIC phase phi_quad = -k (x^2 + y^2) / (2 f_lens)
#                  = a lens of focal length f_lens -> the image is no longer at
#                  infinity (Fraunhofer) but at the finite distance z = f_lens
#
# The two terms are the building blocks of every CGH: they let us place the
# image anywhere in 3D without moving any optics. Theory: Kostuk 2.6.4 (Fourier
# transform property of a lens), 6.2 (Fourier and Fresnel CGH), Lecture 1
# (single-step Fresnel propagation: a lens on the SLM + propagation to z = f
# is EXACTLY the single-step Fresnel transform with the quadratic phases
# cancelling out).
#
# Sampling limits (same quantity z_c = N*dx^2/lam of Lecture 1):
#   - lens phase correctly sampled when  f_lens >= z_c
#   - single-step Fresnel valid when     z      >= z_c
#   - tilt correctly sampled when        sin(theta) <= lam / (2 dx)  (2-pixel grating)
#
# To run cells in VS Code, install the Microsoft Jupyter extension.
# Then use "Run Cell" above each cell marker, starting from the top.
# Alternatively, run this file as a regular Python script.
# =============================================================================

#%% 0. IMPORTS
import numpy as np
import matplotlib.pyplot as plt
from numpy.fft import fft2, ifft2, fftshift, ifftshift, fftfreq
from PIL import Image

#%% 1. PHYSICAL PARAMETERS
res = 1080            # SLM resolution (square region)
dx = 8 * 1e-6         # SLM pixel pitch (Δx) [m]
dy = dx
lam = 532 * 1e-9      # Wavelength (λ) [m]
k = 2 * np.pi / lam

f_lens = 0.30         # Focal length of the lens encoded on the SLM [m]
theta_x_deg = 0.5     # Tilt angles of the linear phase [deg]
theta_y_deg = 0.5

target_path = "A.bmp"   # Off-centre object: it stays clear of the residual zero order

# Sampling checks
# Fresnel critical distance (Lecture 1): quadratic phases with z or f >= z_c are sampled above Nyquist
z_c = res * dx**2 / lam
sin_theta_max = lam / (2 * dx)
print(f"z_c = {z_c*1e2:.1f} cm  ->  f_lens must be >= z_c (f_lens = {f_lens*1e2:.0f} cm)")
print(f"Max tilt before aliasing: {np.degrees(np.arcsin(sin_theta_max)):.2f} deg (theta = {theta_x_deg} deg)")

#%% 2. PROPAGATION ALGORITHM (single-step Fresnel, from Lecture 1)

def propagate_Fresnel_single_step(u1, x1, y1, lam, z):
    """
    Single-step Fresnel propagation: quadratic phase, then one FFT.
    The output plane is sampled at x2 = lam * z * fx (depends on z).
    """
    u1_ = u1 * np.exp(1j * (np.pi / (lam * z)) * (x1**2 + y1**2))
    u2 = fftshift(fft2(ifftshift(u1_))) / (lam * z)
    return u2


def output_extent_mm(z):
    """
    Physical extent [mm] of the single-step output plane at distance z.
    """
    x2 = lam * z * fftshift(fftfreq(res, d=dx))
    return [x2[0]*1e3, x2[-1]*1e3, x2[0]*1e3, x2[-1]*1e3]

#%% 3. TARGET AND BASE PHASE-ONLY FOURIER HOLOGRAM

def load_intensity(path, res):
    """
    Loads a grayscale image as the desired intensity, normalized to 1
    and resized to res x res.
    """
    img = Image.open(path).convert("L").resize((res, res), Image.LANCZOS)
    intensity = np.asarray(img, dtype=np.float64)
    return intensity / intensity.max()

target_int = load_intensity(target_path, res)
# Propagation acts on the complex field, whose intensity is I = |u|^2.
# Take the square root explicitly to obtain the desired field amplitude.
target_amp = np.sqrt(target_int)
N, M = target_amp.shape

rand_phase = 2 * np.pi * np.random.rand(N, M)
u_target = target_amp * np.exp(1j * rand_phase)

# SLM plane field and base phase-only hologram (Fourier geometry)
O = fftshift(ifft2(ifftshift(u_target)))
phi0 = np.angle(O)
H0 = np.exp(1j * phi0)

# SLM coordinates for the analytic phase masks
x_coords = (np.arange(M) - M // 2) * dx
y_coords = (np.arange(N) - N // 2) * dy
X, Y = np.meshgrid(x_coords, y_coords)

# Fourier plane (= focal plane of the lens) coordinates
extent_fourier = output_extent_mm(f_lens)

#%% 4. BASE RECONSTRUCTION (FOURIER PLANE)

I_far0 = np.abs(fftshift(fft2(ifftshift(H0))))**2
I_far0 /= I_far0.max()

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.imshow(phi0, cmap='twilight')
plt.title("Base phase-only hologram  phi0")
plt.axis('off')
plt.colorbar(fraction=0.046, pad=0.04, label="Phase [rad]")
plt.subplot(1, 2, 2)
plt.imshow(I_far0, cmap='hot', extent=extent_fourier)
plt.title("Reconstruction  |FFT{H0}|^2")
plt.xlabel("x [mm]")
plt.ylabel("y [mm]")
plt.colorbar(fraction=0.046, pad=0.04)
plt.tight_layout()
plt.show()

#%% 5. LINEAR PHASE: LATERAL SHIFT

theta_x = np.deg2rad(theta_x_deg)
theta_y = np.deg2rad(theta_y_deg)
phi_lin = k * (np.sin(theta_x) * X + np.sin(theta_y) * Y)
H_shift = H0 * np.exp(1j * phi_lin)

I_far_shift = np.abs(fftshift(fft2(ifftshift(H_shift))))**2
I_far_shift /= I_far_shift.max()

shift_mm = f_lens * np.sin(theta_x) * 1e3
shift_px = np.sin(theta_x) / lam * M * dx
print(f"Expected shift: {shift_mm:.2f} mm = {shift_px:.0f} pixels in the Fourier plane")

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.imshow(np.angle(H_shift), cmap='twilight')
plt.title(f"phi0 + linear phase ({theta_x_deg} deg)")
plt.axis('off')
plt.colorbar(fraction=0.046, pad=0.04, label="Phase [rad]")
plt.subplot(1, 2, 2)
plt.imshow(I_far_shift, cmap='hot', extent=extent_fourier)
plt.title(f"Reconstruction shifted by {shift_mm:.1f} mm")
plt.xlabel("x [mm]")
plt.ylabel("y [mm]")
plt.colorbar(fraction=0.046, pad=0.04)
plt.tight_layout()
plt.show()

# The linear phase alone (no hologram) is a blazed grating: a single shifted spot
plt.figure(figsize=(6, 6))
plt.imshow(np.angle(np.exp(1j * phi_lin))[:60, :60], cmap='twilight')
plt.title("Zoom on the linear phase: a blazed grating")
plt.axis('off')
plt.colorbar(label="Phase [rad]")
plt.show()

#%% 6. QUADRATIC PHASE: A LENS ON THE SLM

phi_quad = -(k / (2 * f_lens)) * (X**2 + Y**2)
H_focus = H0 * np.exp(1j * phi_quad)

# Fourier plane (infinity): the image is now defocused
I_far_focus = np.abs(fftshift(fft2(ifftshift(H_focus))))**2
I_far_focus /= I_far_focus.max()

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.imshow(np.angle(H_focus), cmap='twilight')
plt.title(f"phi0 + lens (f = {f_lens*1e2:.0f} cm)")
plt.axis('off')
plt.colorbar(fraction=0.046, pad=0.04, label="Phase [rad]")
plt.subplot(1, 2, 2)
plt.imshow(I_far_focus, cmap='hot', extent=extent_fourier)
plt.title("Reconstruction at infinity: defocused")
plt.xlabel("x [mm]")
plt.ylabel("y [mm]")
plt.colorbar(fraction=0.046, pad=0.04)
plt.tight_layout()
plt.show()

# The lens phase alone is a Fresnel zone plate (compare with Lecture 2)
plt.figure(figsize=(6, 6))
plt.imshow(np.angle(np.exp(1j * phi_quad)), cmap='twilight')
plt.title("Quadratic phase: a Fresnel lens / zone plate")
plt.axis('off')
plt.colorbar(label="Phase [rad]")
plt.show()

#%% 7. FINITE-DISTANCE RECONSTRUCTION: THE IMAGE FORMS AT z = f_lens
# No physical lens: we propagate the SLM field with the single-step Fresnel
# method. At z = f_lens the SLM lens phase cancels the propagation quadratic
# phase and the result is exactly the Fourier transform of H0.

for z in [0.7 * f_lens, f_lens, 1.3 * f_lens]:
    u_z = propagate_Fresnel_single_step(H_focus, X, Y, lam, z)
    I_z = np.abs(u_z)**2
    I_z /= I_z.max()

    plt.figure(figsize=(6, 6))
    plt.imshow(I_z, cmap='hot', extent=output_extent_mm(z))
    plt.title(f"Single-step Fresnel at z = {z*1e2:.0f} cm" + ("  (= f_lens)" if z == f_lens else ""))
    plt.xlabel("x [mm]")
    plt.ylabel("y [mm]")
    plt.colorbar(label="Normalized Intensity")
    plt.show()

#%% 8. BOTH TERMS: IMAGE SHIFTED AND FOCUSED AT z = f_lens

H_3d = H0 * np.exp(1j * (phi_lin + phi_quad))
u_3d = propagate_Fresnel_single_step(H_3d, X, Y, lam, f_lens)
I_3d = np.abs(u_3d)**2
I_3d /= I_3d.max()

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.imshow(np.angle(H_3d), cmap='twilight')
plt.title("phi0 + linear + quadratic phase")
plt.axis('off')
plt.colorbar(fraction=0.046, pad=0.04, label="Phase [rad]")
plt.subplot(1, 2, 2)
plt.imshow(I_3d, cmap='hot', extent=output_extent_mm(f_lens))
plt.title(f"z = {f_lens*1e2:.0f} cm: focused AND shifted by {shift_mm:.1f} mm")
plt.xlabel("x [mm]")
plt.ylabel("y [mm]")
plt.colorbar(fraction=0.046, pad=0.04)
plt.tight_layout()
plt.show()
# %%
