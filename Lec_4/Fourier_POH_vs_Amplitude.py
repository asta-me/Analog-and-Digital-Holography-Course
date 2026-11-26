#%%
# =============================================================================
# PHASE-ONLY HOLOGRAPHY (FOURIER GEOMETRY): AMPLITUDE vs PHASE-ONLY HOLOGRAM
#
# Author: Marco Astarita
# Date: October 29, 2026
#
# Description:
# From ANALOG to COMPUTER-GENERATED holograms (CGH). We no longer record an
# interference pattern: we COMPUTE the field that we want on a Spatial Light
# Modulator (SLM) and we display it. Theory: Kostuk Chapter 6 (6.2 Fourier
# transform holograms and sampling, 6.5 dynamic CGHs with SLMs).
#
# Fourier geometry: the SLM sits in the front focal plane of a lens, the image
# forms in the back focal plane. The lens performs a Fourier transform (Kostuk
# 2.6.4), so the SLM field that produces the target is O = IFFT{target}.
#
# Two ways of encoding O on a device:
#   A) AMPLITUDE hologram, as in Lecture 2:  H_amp = |O + R|^2   (R = 1)
#      -> reconstruction contains zero order + image + twin image
#   B) PHASE-ONLY hologram (what a phase SLM can display):  H_phase = exp(i*arg(O))
#      -> the amplitude of O is thrown away, only its phase is kept
#
# Both are reconstructed by the same lens (FFT) and compared.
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
res = 1080            # SLM resolution (we use a square res x res region)
dx = 8 * 1e-6         # SLM pixel pitch (Δx) [m]
dy = dx
lam = 532 * 1e-9      # Wavelength (λ) [m]
f_lens = 0.20         # Focal length of the Fourier lens [m]

target_path = "mandrill_TL.bmp"   # Off-centre object: the twin image is visible


def forward(u_slm):
    """SLM -> image plane: the lens performs a Fourier transform."""
    return fftshift(fft2(ifftshift(u_slm)))


def backward(u_image):
    """Image -> SLM plane: inverse of the lens Fourier transform."""
    return fftshift(ifft2(ifftshift(u_image)))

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

# Image plane coordinates: x_img = lam * f * fx
# (Fourier transform of a lens) maps the coordinates this way
# If we were at a distance approximately infinite, we sould map it as x_img = lam * z * fx
ux = fftshift(fftfreq(M, d=dx))
uy = fftshift(fftfreq(N, d=dy))
x_img = lam * f_lens * ux
y_img = lam * f_lens * uy
extent_img = [x_img[0]*1e3, x_img[-1]*1e3, y_img[0]*1e3, y_img[-1]*1e3]   # [mm]

plt.figure()
plt.imshow(target_int, cmap='gray', extent=extent_img)
plt.title("Target Intensity (image plane)")
plt.xlabel("x [mm]")
plt.ylabel("y [mm]")
plt.show()

#%% 3. OBJECT FIELD AT THE SLM PLANE
# The lens maps SLM -> image with a Fourier transform, so we go backwards.
O = backward(u_target)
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

#%% 5. RECONSTRUCTION: THE LENS PERFORMS THE FOURIER TRANSFORM

# Illuminate both holograms with the same unit-amplitude plane wave R = 1.
# The lens transforms the transmitted SLM fields into image-plane fields.
u_rec_amp = forward(H_amp * R)
u_rec_phase = forward(H_phase * R)

# Intensity is the squared modulus of the reconstructed complex field.
# Normalize each image to its own peak for display, not for comparing powers.
I_rec_amp = np.abs(u_rec_amp)**2
I_rec_amp /= I_rec_amp.max()
I_rec_phase = np.abs(u_rec_phase)**2
I_rec_phase /= I_rec_phase.max()

# Fraction of TRANSMITTED energy inside the target mask, including any
# background that overlaps it. Peak normalization cancels in these ratios.
target_mask = target_amp > 0.1
eta_amp = I_rec_amp[target_mask].sum() / I_rec_amp.sum()
eta_phase = I_rec_phase[target_mask].sum() / I_rec_phase.sum()
print(f"Target / transmitted energy: amplitude {eta_amp*100:.1f} %, phase-only {eta_phase*100:.1f} %")

# With uniform illumination, power transmission is mean(|H|^2), not the
# fraction of nonzero pixels: grayscale pixels partially absorb the light.
# An ideal phase-only device has |H_phase| = 1 and transmits all incident power.
transmission_amp = np.mean(np.abs(H_amp)**2)
transmission_phase = np.mean(np.abs(H_phase)**2)
# Multiply by transmission to express target energy relative to INCIDENT energy.
eta_incident_amp = transmission_amp * eta_amp
eta_incident_phase = transmission_phase * eta_phase
print(f"Transmitted / incident energy: amplitude {transmission_amp*100:.1f} %, phase-only {transmission_phase*100:.1f} %")
print(f"Target / incident energy: amplitude {eta_incident_amp*100:.1f} %, phase-only {eta_incident_phase*100:.1f} %")

#%% 6. VISUALIZATION OF THE RECONSTRUCTIONS

# A) Amplitude hologram, linear scale: the zero order (a delta at the centre)
# takes almost all the energy and saturates the colormap.
plt.figure(figsize=(6, 6))
plt.imshow(I_rec_amp, cmap='hot', extent=extent_img)
plt.title("A) Amplitude hologram: reconstruction (linear scale)")
plt.xlabel("x [mm]")
plt.ylabel("y [mm]")
plt.colorbar(label="Normalized Intensity")
plt.show()

# Same data, only the display changes: saturate the brightest 0.1% of pixels.
plt.figure(figsize=(6, 6))
plt.imshow(I_rec_amp, cmap='hot', extent=extent_img,
           vmax=np.percentile(I_rec_amp, 99.9))
plt.title("A) Amplitude hologram: reconstruction (percentile display)")
plt.xlabel("x [mm]")
plt.ylabel("y [mm]")
plt.colorbar(label="Normalized Intensity")
plt.show()

# B) Phase-only hologram: no zero order, no twin image, only the (speckled) target
plt.figure(figsize=(6, 6))
plt.imshow(I_rec_phase, cmap='hot', extent=extent_img)
plt.title("B) Phase-only hologram: reconstruction")
plt.xlabel("x [mm]")
plt.ylabel("y [mm]")
plt.colorbar(label="Normalized Intensity")
plt.show()
# %%
