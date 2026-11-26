#%%
# =============================================================================
# THE IMPORTANCE OF PHASE: SWAPPING FOURIER AMPLITUDE AND PHASE
#
# Author: Marco Astarita
# Date: November 26, 2026
#
# Description:
# Classic experiment (Oppenheim & Lim, "The importance of phase in signals",
# Proc. IEEE 69, 529 (1981)) used here to motivate phase-only holography.
#
# Take two images 1 and 2, go to the Fourier (SLM) plane
#       U1 = |U1| exp(i*phi1),   U2 = |U2| exp(i*phi2)
# then SWAP amplitude and phase and go back to the image plane:
#       |U1| exp(i*phi2)   -> looks like image 2
#       |U2| exp(i*phi1)   -> looks like image 1
# The reconstructed image is the one that provided the PHASE: the phase
# carries the position of edges and features, the amplitude mostly tells
# "how much energy at each spatial frequency" (similar for all natural
# images, roughly ~1/f).
#
# Optically: a lens performs the Fourier transform (Kostuk 2.6.4), so the
# Fourier plane is exactly where the SLM sits in a Fourier hologram. If the
# phase alone is enough to rebuild the image, a PHASE-ONLY SLM is enough to
# display a hologram -> Fourier_POH_vs_Amplitude.py.
#
# Images: folder images/ (grayscale PNG, 512 x 512).
#
# To run cells in VS Code, install the Microsoft Jupyter extension.
# Then use "Run Cell" above each cell marker, starting from the top.
# Alternatively, run this file as a regular Python script.
# =============================================================================

#%% 0. IMPORTS
import numpy as np
import matplotlib.pyplot as plt
from numpy.fft import fft2, ifft2, fftshift, ifftshift
from PIL import Image

#%% 1. FUNCTIONS

def forward(u_slm):
    # Forward propagation through the lens to the image plane.
    return fftshift(fft2(ifftshift(u_slm)))

def backward(u_image):
    # Backward propagation: the lens maps the SLM plane to the image plane
    # with a Fourier transform, so here we apply its inverse.
    return fftshift(ifft2(ifftshift(u_image)))

def load_gray(path):
    """
    Loads a grayscale image as a real-valued field amplitude normalized to [0, 1].
    """
    img = np.asarray(Image.open(path).convert("L"), dtype=np.float64)
    return img / img.max()



#%% 2. PARAMETERS AND PROPAGATION (Fourier geometry, as in POH_optimisation_GS.py)
image_1_path = "images/baboon.png"
image_2_path = "images/cameraman.png"
# image_1_path = "images/A.png"     
# image_2_path = "images/B.png"     

#%% 3. LOADING THE IMAGES
img_1 = load_gray(image_1_path)
img_2 = load_gray(image_2_path)

plt.figure()
plt.imshow(img_1, cmap='gray')
plt.title("Image 1")
plt.axis('off')
plt.show()

plt.figure()
plt.imshow(img_2, cmap='gray')
plt.title("Image 2")
plt.axis('off')
plt.show()

#%% 4. FOURIER (SLM) PLANE: AMPLITUDE AND PHASE
# Each image is represented in the SLM plane by a complex field U = |U| exp(i*phi).
U1 = backward(img_1)
U2 = backward(img_2)

# Separate the two independent parts of each complex field.
amp_1, phase_1 = np.abs(U1), np.angle(U1)
amp_2, phase_2 = np.abs(U2), np.angle(U2)

# Log scale for the amplitude: the spectrum spans many orders of magnitude
plt.figure(figsize=(6, 6))
plt.imshow(np.log10(amp_1 + 1e-6), cmap='inferno')
plt.title("log |U1|  (amplitude of image 1)")
plt.axis('off')
plt.colorbar(fraction=0.046, pad=0.04)
plt.show()

plt.figure(figsize=(6, 6))
plt.imshow(phase_1, cmap='twilight')
plt.title("arg U1  (phase of image 1)")
plt.axis('off')
plt.colorbar(fraction=0.046, pad=0.04, label="Phase [rad]")
plt.show()

plt.figure(figsize=(6, 6))
plt.imshow(np.log10(amp_2 + 1e-6), cmap='inferno')
plt.title("log |U2|  (amplitude of image 2)")
plt.axis('off')
plt.colorbar(fraction=0.046, pad=0.04)
plt.show()

plt.figure(figsize=(6, 6))
plt.imshow(phase_2, cmap='twilight')
plt.title("arg U2  (phase of image 2)")
plt.axis('off')
plt.colorbar(fraction=0.046, pad=0.04, label="Phase [rad]")
plt.show()

#%% 5. SWAP AMPLITUDE AND PHASE, BACK TO THE IMAGE PLANE
# Build two hybrid fields: each keeps the amplitude of one image and the phase
# of the other, then propagate them forward with the same lens transform.
rec_amp1_phase2 = forward(amp_1 * np.exp(1j * phase_2))
rec_amp2_phase1 = forward(amp_2 * np.exp(1j * phase_1))

# Display field magnitude.
abs_amp1_phase2 = np.abs(rec_amp1_phase2)
abs_amp2_phase1 = np.abs(rec_amp2_phase1)

plt.figure(figsize=(6, 6))
plt.imshow(abs_amp1_phase2, cmap='gray')
plt.title("Amplitude of image 1 + phase of image 2")
plt.axis('off')
plt.show()

plt.figure(figsize=(6, 6))
plt.imshow(abs_amp2_phase1, cmap='gray')
plt.title("Amplitude of image 2 + phase of image 1")
plt.axis('off')
plt.show()

#%% 6. AMPLITUDE ONLY vs PHASE ONLY
# Keep ONLY one of the two:
#   amplitude only: |U1|            (phase set to 0)
#   phase only:     exp(i*arg U1)   (amplitude set to 1) -> a phase-only hologram!
# The phase-only reconstruction keeps the edges (it looks "high-pass
# filtered"), the amplitude-only one is unrecognizable.
# Compare these reconstructions with image 1 to see what information each
# part of the Fourier-plane field contributes.
rec_amp_only = forward(amp_1)
rec_phase_only = forward(np.exp(1j * phase_1))

abs_amp_only = np.abs(rec_amp_only)
abs_phase_only = np.abs(rec_phase_only)

# Clip at the 99.9th percentile: the DC term concentrates in a few pixels
# Saturate 0.01% of the brightest pixels to improve visualization
plt.figure()
plt.imshow(abs_amp_only, cmap='gray', vmax=np.percentile(abs_amp_only, 99.9))
plt.title("Image 1 from amplitude only:  |U1|")
plt.axis('off')
plt.show()

plt.figure()
plt.imshow(abs_phase_only, cmap='gray', vmax=np.percentile(abs_phase_only, 99.9))
plt.title("Image 1 from phase only:  exp(i arg U1)")
plt.axis('off')
plt.show()
