#%%
# =============================================================================
# PHASE-ONLY HOLOGRAPHY: MULTIPLANE HOLOGRAM BY RANDOM SUPERPOSITION
#
# Author: Marco Astarita
# Date: October 29, 2026
#
# Description:
# In Lecture 2 one analog hologram recorded TWO objects at different depths.
# The same can be computed: each target image, with its own random phase, is
# back-propagated from its depth z_i to the SLM plane; the complex fields are
# SUMMED and only the phase of the sum is kept (Random Superposition, RS).
# Reconstructing at z_i brings plane i into focus while the others are blurred.
#
# Works with any number of planes: add images and distances to the lists.
# Sampling: the TF method is valid for z <= N*dx^2/lam (Lecture 1).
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
res = 1080            # SLM resolution (square region)
dx = 8 * 1e-6         # SLM pixel pitch (Δx) [m]
dy = dx
lam = 532 * 1e-9      # Wavelength (λ) [m]

# One image per plane and its distance from the SLM [m]
image_paths = [
    "mandrill_TL.bmp",
    "mandrill_BR.bmp",
    # "A.bmp",
    # "B.bmp",
]
z_list = [
    0.06,
    0.12,
    # 0.09,
    # 0.03,
]

# Fresnel critical distance z_c (Lecture 1): the TF chirp is sampled above Nyquist only for z <= z_c
z_max = res * dx**2 / lam
print(f"TF method valid up to z_max = {z_max*1e2:.1f} cm (planes at {[f'{z*1e2:.0f} cm' for z in z_list]})")

#%% 2. PROPAGATION ALGORITHM AND IMAGE LOADER

def propagate_Fresnel_TF(u1, dx, dy, lam, z):
    """
    Calculates diffraction using the Fresnel Transfer Function method.
    """
    N, M = u1.shape
    ux_coords = fftshift(fftfreq(M, d=dx))
    uy_coords = fftshift(fftfreq(N, d=dy))
    ux, uy = np.meshgrid(ux_coords, uy_coords)

    H = np.exp(-1j * np.pi * lam * z * (ux**2 + uy**2))

    U1 = fftshift(fft2(ifftshift(u1)))
    U2 = U1 * H
    u2 = fftshift(ifft2(ifftshift(U2)))
    return u2


def load_intensity(path, res):
    """
    Loads a grayscale image as the desired intensity, normalized to 1
    and resized to res x res.
    """
    img = Image.open(path).convert("L").resize((res, res), Image.LANCZOS)
    intensity = np.asarray(img, dtype=np.float64)
    return intensity / intensity.max()

#%% 3. TARGETS

# Load each target as intensity, then take the square root to obtain the
# field amplitude (propagation acts on the complex field, I = |u|^2).
targets = [np.sqrt(load_intensity(path, res)) for path in image_paths]

plt.figure(figsize=(5 * len(targets), 5))
for i, (amp, z) in enumerate(zip(targets, z_list)):
    plt.subplot(1, len(targets), i + 1)
    plt.imshow(amp**2, cmap='gray')
    plt.title(f"Target {i + 1} @ z = {z*1e2:.0f} cm")
    plt.axis('off')
plt.tight_layout()
plt.show()

#%% 4. RANDOM SUPERPOSITION HOLOGRAM
# Sum at the SLM of the back-propagated fields of all planes, then phase only.

O_sum = np.zeros((res, res), dtype=complex)

for i, (amp, z) in enumerate(zip(targets, z_list)):
    print(f"Back-propagating plane {i + 1} from z = {z*1e2:.0f} cm to the SLM")
    rand_phase = 2 * np.pi * np.random.rand(res, res)
    u_target = amp * np.exp(1j * rand_phase)
    O_sum += propagate_Fresnel_TF(u_target, dx, dy, lam, -z)

holo_phase = np.angle(O_sum)
H_phase = np.exp(1j * holo_phase)

plt.figure(figsize=(6, 6))
plt.imshow(holo_phase, cmap='twilight')
plt.title("Multiplane phase-only hologram")
plt.axis('off')
plt.colorbar(label="Phase [rad]")
plt.show()

#%% 5. RECONSTRUCTION AT EACH PLANE

plt.figure(figsize=(5 * len(z_list), 5))
for i, z in enumerate(z_list):
    u_z = propagate_Fresnel_TF(H_phase, dx, dy, lam, +z)
    I_z = np.abs(u_z)**2
    I_z /= np.percentile(I_z, 99.9)   # Speckle peaks would otherwise dominate the scale

    plt.subplot(1, len(z_list), i + 1)
    plt.imshow(I_z, cmap='hot', vmin=0, vmax=1)
    plt.title(f"Reconstruction @ z = {z*1e2:.0f} cm")
    plt.axis('off')
plt.tight_layout()
plt.show()

#%% 6. OPTIONAL: FOCUS SWEEP STACK FOR IMAGEJ
margin = 0.02
depths = np.linspace(min(z_list) - margin, max(z_list) + margin, 41)
intensity_stack = []
labels = []

for z in depths:
    u_z = propagate_Fresnel_TF(H_phase, dx, dy, lam, z)
    intensity_stack.append(np.abs(u_z)**2)
    labels.append(f"z = {z*1e2:.2f} cm")

intensity_stack = np.asarray(intensity_stack, dtype=np.float32)
intensity_stack /= intensity_stack.max()

tifffile.imwrite(
    "POH_multiplane_sweep.tif",
    intensity_stack,
    imagej=True,
    metadata={"axes": "ZYX", "Labels": labels},
)
print("Saved POH_multiplane_sweep.tif")
# %%
