#%%
# =============================================================================
# PHASE-ONLY HOLOGRAPHY: MULTIPLANE HOLOGRAM BY RANDOM SUPERPOSITION
#                        (FRESNEL SINGLE-STEP PROPAGATION)
#
# Author: Marco Astarita
# Date: November 26, 2026
#
# Description:
# In Lecture 2 one analog hologram recorded TWO objects at different depths.
# The same can be computed: each target image, with its own random phase, is
# back-propagated from its depth z_i to the SLM plane; the complex fields are
# SUMMED and only the phase of the sum is kept (Random Superposition).
# Reconstructing at z_i brings plane i into focus while the other is blurred.
#
# Same algorithm as POH_multiplane.py, but propagation uses the single-step
# Fresnel method of Lecture 1 instead of the Transfer Function. The TF is
# valid only for z <= z_c, while single-step is valid for z >= z_c = N*dx^2/lam:
# the planes can be placed far from the SLM without aliasing.
#
# Single-step changes the image pixel with the distance: lam*z/(N*dx).
# Each plane has its own grid, so the farther plane is also the larger one.
#
# To run cells in VS Code, install the Microsoft Jupyter extension.
# Then use "Run Cell" above each cell marker, starting from the top.
# Alternatively, run this file as a regular Python script.
# =============================================================================

#%% 0. IMPORTS
import numpy as np
import matplotlib.pyplot as plt
import tifffile
from numpy.fft import fft2, ifft2, fftshift, ifftshift, fftfreq
from PIL import Image

#%% 1. PHYSICAL PARAMETERS
res = 1080            # SLM resolution (we use a square res x res region)
dx = 8 * 1e-6         # SLM pixel pitch (Δx) [m]
dy = dx
lam = 532 * 1e-9      # Wavelength (λ) [m]

# One image per plane and its distance from the SLM [m], both must be >= z_c
target_path_1 = "mandrill_TL.bmp"
target_path_2 = "mandrill_BR.bmp"
z_1 = 0.20
z_2 = 0.30

# Fresnel critical distance (Lecture 1): for z >= z_c the single-step chirp is sampled above Nyquist
z_c = res * dx**2 / lam
print(f"Single-step valid for z >= z_c = {z_c*1e2:.1f} cm "
      f"(z_1 = {z_1*1e2:.0f} cm, z_2 = {z_2*1e2:.0f} cm)")
if min(z_1, z_2) < z_c:
    print("WARNING: a plane is closer than z_c, the quadratic phase on the SLM is undersampled (aliasing)")

# SLM plane coordinates (needed by the quadratic phase of the single-step method)
x_slm = (np.arange(res) - res // 2) * dx
y_slm = (np.arange(res) - res // 2) * dy
X_slm, Y_slm = np.meshgrid(x_slm, y_slm)

#%% 2. PROPAGATION ALGORITHMS AND IMAGE LOADER

# Fresnel single-step propagator, the same function of Lecture 1.
# The single-step method needs the coordinates of ONE plane only, the one where
# the quadratic phase is applied: the SLM. The coordinates of the other plane
# are not an input, they come out of the FFT: x_img = lam * z * fx.
# Here x1, y1 = SLM coordinates = starting plane.

def fresnel_single_step(u1, x1, y1, lam, z):
    """
    Calculates Fresnel diffraction using the single-step FFT method.
    """
    # Multiplication by the pre-FFT quadratic phase factor
    u1_ = u1 * np.exp(1j * (np.pi / (lam * z)) * (x1**2 + y1**2))

    # Execution of the 2D Fourier Transform
    u2_ = fftshift(fft2(ifftshift(u1_)))

    # For intensity calculation, the phase terms are not needed, so a simpler scaling is often used.
    u2 = u2_ / (lam * z)

    return u2


def fresnel_single_step_inverse(u_img, x_slm, y_slm, lam, z):
    """
    Inverse of fresnel_single_step: from the image plane at distance z back to
    the SLM. The two steps of the forward method are undone in reverse order.
    x_slm, y_slm = SLM coordinates = ARRIVAL plane (the image needs none).
    """
    # Undo the 2D Fourier Transform (no amplitude scaling: O is normalized later)
    u_slm_ = fftshift(ifft2(ifftshift(u_img)))

    # Remove the quadratic phase that the forward method applies on the SLM
    u_slm = u_slm_ * np.exp(-1j * (np.pi / (lam * z)) * (x_slm**2 + y_slm**2))

    return u_slm


def load_intensity(path, res):
    """
    Loads a grayscale image as the desired intensity, normalized to 1
    and resized to res x res.
    """
    img = Image.open(path).convert("L").resize((res, res), Image.LANCZOS)
    intensity = np.asarray(img, dtype=np.float64)
    return intensity / intensity.max()

#%% 3. TARGETS

target_int_1 = load_intensity(target_path_1, res)
target_int_2 = load_intensity(target_path_2, res)
# Propagation acts on the complex field, whose intensity is I = |u|^2.
# Take the square root explicitly to obtain the desired field amplitudes.
target_amp_1 = np.sqrt(target_int_1)
target_amp_2 = np.sqrt(target_int_2)

# Image plane coordinates: x_img = lam * z * fx.
# The image pixel lam*z/(N*dx) grows with z: plane 2 is larger than plane 1.
fx = fftshift(fftfreq(res, d=dx))
fy = fftshift(fftfreq(res, d=dy))
extent_1 = [lam*z_1*fx[0]*1e3, lam*z_1*fx[-1]*1e3, lam*z_1*fy[0]*1e3, lam*z_1*fy[-1]*1e3]   # [mm]
extent_2 = [lam*z_2*fx[0]*1e3, lam*z_2*fx[-1]*1e3, lam*z_2*fy[0]*1e3, lam*z_2*fy[-1]*1e3]   # [mm]
print(f"Plane 1: pixel = {lam*z_1/(res*dx)*1e6:.2f} um, window = {lam*z_1/dx*1e3:.2f} mm")
print(f"Plane 2: pixel = {lam*z_2/(res*dx)*1e6:.2f} um, window = {lam*z_2/dx*1e3:.2f} mm")

plt.figure()
plt.imshow(target_int_1, cmap='gray', extent=extent_1)
plt.title(f"Target 1 @ z = {z_1*1e2:.0f} cm")
plt.xlabel("x [mm]")
plt.ylabel("y [mm]")
plt.show()

plt.figure()
plt.imshow(target_int_2, cmap='gray', extent=extent_2)
plt.title(f"Target 2 @ z = {z_2*1e2:.0f} cm")
plt.xlabel("x [mm]")
plt.ylabel("y [mm]")
plt.show()

#%% 4. RANDOM SUPERPOSITION HOLOGRAM

# Each target gets its own random phase (diffuser, Kostuk Eq. 6.39): it spreads
# the energy of the plane over the whole SLM, and makes the two planes
# uncorrelated, so that their fields add without systematic interference.
rand_phase_1 = 2 * np.pi * np.random.rand(res, res)
rand_phase_2 = 2 * np.pi * np.random.rand(res, res)
u_target_1 = target_amp_1 * np.exp(1j * rand_phase_1)
u_target_2 = target_amp_2 * np.exp(1j * rand_phase_2)

# Back-propagate each plane from its own distance to the SLM.
# Both calls take the SLM coordinates: they describe the ARRIVAL plane, the
# only plane with a fixed grid (pitch dx). The target is just N x N pixels,
# and z alone decides how large it is in space (pixel lam*z/(N*dx), cell 3):
# the same image at a larger z is a larger object.
O_1 = fresnel_single_step_inverse(u_target_1, X_slm, Y_slm, lam, z_1)
O_2 = fresnel_single_step_inverse(u_target_2, X_slm, Y_slm, lam, z_2)

# Balance the planes: set the MEAN AMPLITUDE of each field to 1, so that both
# planes carry the same power at the SLM (and therefore in reconstruction).
O_1 /= np.abs(O_1).mean()
O_2 /= np.abs(O_2).mean()

# Propagation is linear: the field that reconstructs BOTH planes is the sum
O = O_1 + O_2

# Phase-only hologram: keep arg(O), set the amplitude to 1 everywhere
H_phase = np.exp(1j * np.angle(O))

plt.figure()
plt.imshow(np.angle(H_phase), cmap='twilight')
plt.title("Multiplane phase-only hologram  arg(O_1 + O_2)")
plt.axis('off')
plt.colorbar(label="Phase [rad]")
plt.show()

#%% 5. RECONSTRUCTION AT EACH PLANE

# Illuminate the SLM with a unit plane wave and propagate to each plane.
u_rec_1 = fresnel_single_step(H_phase, X_slm, Y_slm, lam, z_1)
u_rec_2 = fresnel_single_step(H_phase, X_slm, Y_slm, lam, z_2)

# Intensity is the squared modulus of the field; normalize to its peak for display.
I_rec_1 = np.abs(u_rec_1)**2
I_rec_1 /= I_rec_1.max()
I_rec_2 = np.abs(u_rec_2)**2
I_rec_2 /= I_rec_2.max()

# At z_1 target 1 is in focus, while the light of target 2 (focused 10 cm
# farther) arrives as a blurred patch in its own region of the window.
# A few speckle peaks dominate the maximum: saturate the brightest 0.1% of
# pixels (display only, as in Fourier_POH_vs_Amplitude.py).
plt.figure()
plt.imshow(I_rec_1, cmap='hot', extent=extent_1, vmax=np.percentile(I_rec_1, 99.9))
plt.title(f"Reconstruction @ z_1 = {z_1*1e2:.0f} cm")
plt.xlabel("x [mm]")
plt.ylabel("y [mm]")
plt.colorbar(label="Normalized Intensity")
plt.show()

# At z_2 the roles are swapped: target 2 in focus, target 1 defocused.
plt.figure()
plt.imshow(I_rec_2, cmap='hot', extent=extent_2, vmax=np.percentile(I_rec_2, 99.9))
plt.title(f"Reconstruction @ z_2 = {z_2*1e2:.0f} cm")
plt.xlabel("x [mm]")
plt.ylabel("y [mm]")
plt.colorbar(label="Normalized Intensity")
plt.show()

#%% 6. OPTIONAL: FOCUS SWEEP STACK FOR IMAGEJ
# Moving between the two planes, target 1 comes into focus at z_1 and then
# target 2 at z_2. The image pixel lam*z/(N*dx) changes with z: it is written
# in each slice label.
margin = 0.05
depths = np.linspace(max(min(z_1, z_2) - margin, z_c), max(z_1, z_2) + margin, 31)
intensity_stack = []
labels = []

for z in depths:
    u_z = fresnel_single_step(H_phase, X_slm, Y_slm, lam, z)
    intensity_stack.append(np.abs(u_z)**2)
    labels.append(f"z = {z*1e2:.2f} cm, pixel = {lam*z/(res*dx)*1e6:.2f} um")

intensity_stack = np.asarray(intensity_stack, dtype=np.float32)
intensity_stack /= intensity_stack.max()

tifffile.imwrite(
    "POH_multiplane_single_step_sweep.tif",
    intensity_stack,
    imagej=True,
    metadata={"axes": "ZYX", "Labels": labels},
)
print("Saved POH_multiplane_single_step_sweep.tif")
# %%
