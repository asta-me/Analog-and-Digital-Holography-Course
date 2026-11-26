#%%
# =============================================================================
# PHASE-ONLY HOLOGRAPHY (FRESNEL GEOMETRY): AMPLITUDE vs PHASE-ONLY HOLOGRAM
#
# Author: Marco Astarita
# Date: November 26, 2026
#
# Description:
# Same comparison as Fourier_POH_vs_Amplitude.py but WITHOUT a lens: the image
# forms at a finite distance z_img in front of the SLM (Fresnel / near-field
# CGH, Kostuk 6.2.4). Free-space propagation is computed with the single-step
# Fresnel method of Lecture 1:
#
#   forward:   u_img(x2) ∝ FT{ u_slm(x1) exp(i*pi*x1^2/(lam*z)) },  x2 = lam*z*fx
#   backward:  u_slm(x1) ∝ exp(-i*pi*x1^2/(lam*z)) IFT{ u_img(x2) }
#
# It is the Fourier geometry with f_lens -> z plus a quadratic phase (the
# "lens" that is missing). The output quadratic phase exp(i*pi*x2^2/(lam*z))
# is dropped: the target carries a random phase anyway and we only look at
# intensities.
#
# Two ways of encoding O on a device:
#   A) AMPLITUDE hologram, as in Lecture 2:  H_amp = |O + R|^2   (R = 1)
#      -> at +z_img: image + defocused twin + zero order
#      -> at -z_img: twin image in focus
#   B) PHASE-ONLY hologram:  H_phase = exp(i*arg(O))
#      -> at +z_img: image only; at -z_img nothing comes into focus
#
# Sampling: the single-step method is valid for |z| >= z_c = N*dx^2/lam
# (Lecture 1). Then the chirp on the SLM is sampled above Nyquist and the
# image window lam*z/dx is larger than the SLM: no wrap-around aliasing.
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
z_img = 0.20          # Distance SLM -> image plane [m], must be >= z_c

target_path = "mandrill_TL.bmp"   # Off-centre object: the twin image is visible

# Fresnel critical distance (Lecture 1): for z >= z_c the single-step chirp is sampled above Nyquist
z_c = res * dx**2 / lam
print(f"Single-step valid for |z| >= z_c = {z_c*1e2:.1f} cm (z_img = {z_img*1e2:.1f} cm)")
if z_img < z_c:
    print("WARNING: z_img < z_c, the quadratic phase on the SLM is undersampled (aliasing)")

# SLM plane coordinates (needed by the quadratic phase of the single-step method)
x_slm = (np.arange(res) - res // 2) * dx
y_slm = (np.arange(res) - res // 2) * dy
X_slm, Y_slm = np.meshgrid(x_slm, y_slm)


def forward(u_slm, z):
    """SLM -> image plane at distance z: quadratic phase, then one FFT."""
    chirp = np.exp(1j * np.pi / (lam * z) * (X_slm**2 + Y_slm**2))
    return fftshift(fft2(ifftshift(u_slm * chirp)))


def backward(u_image, z):
    """Image plane at distance z -> SLM: inverse FFT, then remove the quadratic phase."""
    chirp = np.exp(1j * np.pi / (lam * z) * (X_slm**2 + Y_slm**2))
    return fftshift(ifft2(ifftshift(u_image))) / chirp

#%% 2. TARGET FIELD IN THE IMAGE PLANE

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

# Random phase (diffuser, Kostuk Eq. 6.39): spreads the object energy over the
# whole SLM, otherwise a smooth image would concentrate in a few SLM pixels.
rand_phase = 2 * np.pi * np.random.rand(N, M)
u_target = target_amp * np.exp(1j * rand_phase)

# Image plane coordinates: x_img = lam * z * fx
# Same mapping as the Fourier geometry with f_lens -> z_img: the image pixel
# lam*z/(N*dx) grows with the distance.
ux = fftshift(fftfreq(M, d=dx))
uy = fftshift(fftfreq(N, d=dy))
x_img = lam * z_img * ux
y_img = lam * z_img * uy
extent_img = [x_img[0]*1e3, x_img[-1]*1e3, y_img[0]*1e3, y_img[-1]*1e3]   # [mm]
print(f"Image plane: window = {M*(x_img[1]-x_img[0])*1e3:.2f} mm, "
      f"pixel = {(x_img[1]-x_img[0])*1e6:.2f} um (SLM size = {M*dx*1e3:.2f} mm)")

plt.figure()
plt.imshow(target_int, cmap='gray', extent=extent_img)
plt.title(f"Target Intensity (image plane at z = {z_img*1e2:.0f} cm)")
plt.xlabel("x [mm]")
plt.ylabel("y [mm]")
plt.show()

#%% 3. OBJECT FIELD AT THE SLM PLANE
# Free space maps SLM -> image with the single-step transform, so we go backwards.
O = backward(u_target, z_img)
# Set the MEAN AMPLITUDE |O| to 1 (not the mean complex field).
# This balances the typical object amplitude with the reference R = 1.
O /= np.abs(O).mean()

#%% 4. HOLOGRAM ENCODING

# A) Amplitude (Gabor-like) hologram with an on-axis plane reference R = 1
R = 1.0
H_amp = np.abs(O + R)**2
# Use the recorded pattern as an amplitude transmittance in [0, 1].
# This rescales the field without changing the normalized reconstruction,
# but it DOES set the transmitted power for a fixed incident illumination.
H_amp /= H_amp.max()

# B) Phase-only hologram: keep arg(O), set the amplitude to 1 everywhere
H_phase = np.exp(1j * np.angle(O))

plt.figure()
# A few very bright pixels dominate |O + R|^2: clip the display at the 99.5th percentile
plt.imshow(H_amp, cmap='gray', vmax=np.percentile(H_amp, 99.5))
plt.title("A) Amplitude hologram  |O + R|^2")
plt.axis('off')
plt.colorbar(fraction=0.046, pad=0.04, label="Transmittance")

plt.figure()
plt.imshow(np.angle(H_phase), cmap='twilight')
plt.title("B) Phase-only hologram  arg(O)")
plt.axis('off')
plt.colorbar(fraction=0.046, pad=0.04, label="Phase [rad]")
plt.show()

#%% 5. RECONSTRUCTION: FREE-SPACE PROPAGATION TO z_img

# Illuminate both holograms with the same unit-amplitude plane wave R = 1.
# Free space (single-step Fresnel) carries the transmitted SLM fields to z_img.
u_rec_amp = forward(H_amp * R, z_img)
u_rec_phase = forward(H_phase * R, z_img)

# Intensity is the squared modulus of the reconstructed complex field.
# Normalize each image to its own peak for display, not for comparing powers.
I_rec_amp = np.abs(u_rec_amp)**2
I_rec_amp /= I_rec_amp.max()
I_rec_phase = np.abs(u_rec_phase)**2
I_rec_phase /= I_rec_phase.max()

# No energy estimates here (see Fourier_POH_vs_Amplitude.py): without a lens
# the zero order and the defocused twin overlap the image, so the energy
# inside the target region is not a meaningful efficiency.

#%% 6. VISUALIZATION OF THE RECONSTRUCTIONS

# A) Amplitude hologram, linear scale. Without a lens the zero order (the
# undiffracted plane wave) is no longer a delta: it is the geometric shadow of
# the SLM, a bright square of the SLM size, and the twin image is defocused.
plt.figure(figsize=(6, 6))
plt.imshow(I_rec_amp, cmap='hot', extent=extent_img)
plt.title(f"A) Amplitude hologram, z = {z_img*1e2:.0f} cm (linear)")
plt.xlabel("x [mm]")
plt.ylabel("y [mm]")
plt.colorbar(label="Normalized Intensity")
plt.show()

# Same data, only the display changes: saturate the brightest 0.1% of pixels.
# Unlike the Fourier case the zero order is spread over the SLM shadow, so the
# image is already visible in linear scale: the colorbar only drops to ~0.5.
plt.figure(figsize=(6, 6))
plt.imshow(I_rec_amp, cmap='hot', extent=extent_img,
           vmax=np.percentile(I_rec_amp, 99.9))
plt.title(f"A) Amplitude hologram, z = {z_img*1e2:.0f} cm (percentile)")
plt.xlabel("x [mm]")
plt.ylabel("y [mm]")
plt.colorbar(label="Normalized Intensity")
plt.show()

# B) Phase-only hologram: no zero order, no twin image, only the (speckled) target
plt.figure(figsize=(6, 6))
plt.imshow(I_rec_phase, cmap='hot', extent=extent_img)
plt.title(f"B) Phase-only hologram, z = {z_img*1e2:.0f} cm")
plt.xlabel("x [mm]")
plt.ylabel("y [mm]")
plt.colorbar(label="Normalized Intensity")
plt.show()

#%% 7. OPTIONAL: FOCUS SWEEP STACKS FOR IMAGEJ
# Amplitude hologram: the image focuses at +z_img, the twin (O*) at -z_img,
# rotated by 180 deg because x_img = lam*z*fx changes sign with z.
# Phase-only hologram: only the image at +z_img, nothing focuses at -z_img.
# The single-step method holds only for |z| >= z_c, so the sweep has a negative
# and a positive branch. The image pixel lam*|z|/(N*dx) changes with z: it is
# written in each slice label.
z_far = 1.5 * z_img
depths = np.concatenate([np.linspace(-z_far, -z_c, 24), np.linspace(z_c, z_far, 24)])
stack_amp = []
stack_phase = []
labels = []

for z in depths:
    u_a = forward(H_amp * R, z)
    u_p = forward(H_phase * R, z)
    stack_amp.append(np.abs(u_a)**2)
    stack_phase.append(np.abs(u_p)**2)
    labels.append(f"z = {z*1e2:.2f} cm, pixel = {lam*abs(z)/(M*dx)*1e6:.2f} um")

stack_amp = np.asarray(stack_amp, dtype=np.float32)
stack_amp /= stack_amp.max()
stack_phase = np.asarray(stack_phase, dtype=np.float32)
stack_phase /= stack_phase.max()

tifffile.imwrite(
    "Fresnel_POH_amplitude_hologram_sweep.tif",
    stack_amp,
    imagej=True,
    metadata={"axes": "ZYX", "Labels": labels},
)
tifffile.imwrite(
    "Fresnel_POH_phase_hologram_sweep.tif",
    stack_phase,
    imagej=True,
    metadata={"axes": "ZYX", "Labels": labels},
)
print("Saved Fresnel_POH_amplitude_hologram_sweep.tif and Fresnel_POH_phase_hologram_sweep.tif")
# %%
