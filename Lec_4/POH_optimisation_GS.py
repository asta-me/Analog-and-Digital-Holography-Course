#%%
# =============================================================================
# PHASE-ONLY HOLOGRAPHY: ZERO PHASE vs RANDOM PHASE vs GERCHBERG-SAXTON
#
# Author: Marco Astarita
# Date: October 29, 2026
#
# Description:
# A phase-only hologram throws away the amplitude of the SLM field O. How much
# we lose depends on how UNIFORM |O| is. Three ways of computing the hologram
# of the same target are compared:
#
#   1. ZERO PHASE:   target amplitude with flat phase -> |O| is very peaked
#                    (the FT of a smooth image is concentrated at the centre)
#                    -> the phase-only encoding destroys the image
#   2. RANDOM PHASE: diffuser -> |O| is spread over the SLM -> good image but
#                    strong SPECKLE (the random phase is also in the image)
#   3. GERCHBERG-SAXTON (GS): iterative optimisation of the image-plane phase so
#                    that |O| is as uniform as possible -> image with less noise
#                    Kostuk 6.6 (CGH design optimisation), 6.6.1 (GS example)
#
# GS loop:  image plane (impose target amplitude, keep phase)
#              -> propagate to SLM -> impose |O| = 1, keep phase
#              -> propagate back to image -> impose target amplitude ...
#
# The same code works for the Fourier geometry (lens) and for the Fresnel
# geometry (finite distance): choose the model below.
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
model = "fourier"     # "fourier" (SLM + lens / to infinity) or "fresnel" (free propagation to z_img)

res = 1080            # SLM resolution (square region)
dx = 8 * 1e-6         # SLM pixel pitch (Δx) [m]
dy = dx
lam = 532 * 1e-9      # Wavelength (λ) [m]
z_img = 0.20          # SLM -> image distance [m], used by the Fresnel model only

target_path = "baboon_pad.bmp"
num_iterations = 50

#%% 2. PROPAGATION MODEL: image plane <-> SLM plane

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


if model == "fourier":
    def backward(u_image):
        """Image plane -> SLM plane (inverse Fourier transform of the lens)."""
        return fftshift(ifft2(ifftshift(u_image)))

    def forward(u_slm):
        """SLM plane -> image plane (the lens performs the Fourier transform)."""
        return fftshift(fft2(ifftshift(u_slm)))

elif model == "fresnel":
    print(f"TF method valid up to z_max = {res * dx**2 / lam * 1e2:.1f} cm (z_img = {z_img*1e2:.1f} cm)")

    def backward(u_image):
        """Image plane (z = z_img) -> SLM plane (z = 0)."""
        return propagate_Fresnel_TF(u_image, dx, dy, lam, -z_img)

    def forward(u_slm):
        """SLM plane (z = 0) -> image plane (z = z_img)."""
        return propagate_Fresnel_TF(u_slm, dx, dy, lam, +z_img)

else:
    raise ValueError("model must be 'fourier' or 'fresnel'")

#%% 3. TARGET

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

plt.figure(figsize=(6, 6))
plt.imshow(target_int, cmap='gray')
plt.title("Target Intensity")
plt.axis('off')
plt.show()

#%% 4. METHOD 1: ZERO PHASE
# Flat phase in the image plane -> SLM -> keep the phase only.
O_zero = backward(target_amp * np.exp(1j * 0))
phase_zero = np.angle(O_zero)

# Reconstruction: display the phase on the SLM with unit amplitude (|H| = 1)
# and propagate to the image plane.
u_zero = forward(np.exp(1j * phase_zero))
I_zero = np.abs(u_zero)**2
# Scale to the same total energy as the target, so that I and target_int can be
# compared pixel by pixel (normalizing to the maximum would be dominated by a
# few speckle peaks).
I_zero *= target_int.sum() / I_zero.sum()

rmse_zero = np.sqrt(np.mean((I_zero - target_int)**2))
print(f"Zero phase:   RMSE = {rmse_zero:.4f}")

# Why it fails: the phase-only encoding replaces |O| with a constant, which is a
# small error only if |O| is already nearly uniform. |O| is shown relative to its mean.
plt.figure(figsize=(6, 6))
plt.imshow(np.abs(O_zero) / np.abs(O_zero).mean(), cmap='gray', vmin=0, vmax=3)
plt.title("|O| / mean|O| at the SLM (zero phase)")
plt.axis('off')
plt.colorbar(fraction=0.046, pad=0.04)
plt.show()

plt.figure(figsize=(6, 6))
plt.imshow(I_zero, cmap='gray', vmin=0, vmax=1)
plt.title("Reconstruction: zero phase")
plt.axis('off')
plt.show()

#%% 5. METHOD 2: RANDOM PHASE
# Random phase in the image plane (diffuser) -> SLM -> keep the phase only.
rand_phase = 2 * np.pi * np.random.rand(N, M)
O_rand = backward(target_amp * np.exp(1j * rand_phase))
phase_rand = np.angle(O_rand)

# Reconstruction and energy normalization, as for the zero phase.
u_rand = forward(np.exp(1j * phase_rand))
I_rand = np.abs(u_rand)**2
I_rand *= target_int.sum() / I_rand.sum()

rmse_rand = np.sqrt(np.mean((I_rand - target_int)**2))
print(f"Random phase: RMSE = {rmse_rand:.4f}")

plt.figure(figsize=(6, 6))
plt.imshow(np.abs(O_rand) / np.abs(O_rand).mean(), cmap='gray', vmin=0, vmax=3)
plt.title("|O| / mean|O| at the SLM (random phase)")
plt.axis('off')
plt.colorbar(fraction=0.046, pad=0.04)
plt.show()

plt.figure(figsize=(6, 6))
plt.imshow(I_rand, cmap='gray', vmin=0, vmax=1)
plt.title("Reconstruction: random phase")
plt.axis('off')
plt.show()

#%% 6. METHOD 3: GERCHBERG-SAXTON

def hologram_GS(target_amp, num_iterations):
    """
    Gerchberg-Saxton: alternate the two constraints
      - SLM plane:   |O| = 1 (phase-only device)
      - image plane: |u| = target amplitude
    Returns the SLM phase, |O| before the last constraint, and the RMSE history.
    """
    target_int = target_amp**2                                  # Target intensity, used to compute RMSE
    rand_phase = 2 * np.pi * np.random.rand(*target_amp.shape)  # Random initial phase
    u_img = target_amp * np.exp(1j * rand_phase)                # Initial field in the image plane with random phase
    rmse_history = []

    for it in range(num_iterations):
        O = backward(u_img)                               # Image -> SLM
        slm_phase = np.angle(O)                           # Extract the phase at the SLM plane
        slm_amp = 1                                       # Amplitude constraint on SLM (uniform in our case, could be gaussian or whatever)
        u_img = forward(slm_amp * np.exp(1j * slm_phase))           # Impose amplitude SLM = 1 then SLM -> image

        I = np.abs(u_img)**2
        I *= target_int.sum() / I.sum()                   # Impose energy conservation
        rmse_history.append(np.sqrt(np.mean((I - target_int)**2))) #Compute RMSE

        u_img = target_amp * np.exp(1j * np.angle(u_img))  # Amplitude constraint on the image plane
        
        if (it + 1) % 10 == 0:                             # Print RMSE every 10 iterations
            print(f"GS iteration {it + 1}/{num_iterations}, RMSE = {rmse_history[-1]:.4f}")

    return slm_phase, np.abs(O), rmse_history

phase_GS, absO_GS, rmse_GS = hologram_GS(target_amp, num_iterations)

# Reconstruction and energy normalization, as for the other two methods.
u_GS = forward(np.exp(1j * phase_GS))
I_GS = np.abs(u_GS)**2
I_GS *= target_int.sum() / I_GS.sum()

rmse_GS_final = np.sqrt(np.mean((I_GS - target_int)**2))
print(f"GS:           RMSE = {rmse_GS_final:.4f}")

plt.figure(figsize=(6, 6))
plt.imshow(absO_GS / absO_GS.mean(), cmap='gray', vmin=0, vmax=3)
plt.title("|O| / mean|O| at the SLM (GS)")
plt.axis('off')
plt.colorbar(fraction=0.046, pad=0.04)
plt.show()

plt.figure(figsize=(6, 6))
plt.imshow(I_GS, cmap='gray', vmin=0, vmax=1)
plt.title("Reconstruction: Gerchberg-Saxton")
plt.axis('off')
plt.show()

#%% 7. GS CONVERGENCE

plt.figure(figsize=(7, 4))
plt.plot(np.arange(1, num_iterations + 1), rmse_GS, '-o')
plt.title("Gerchberg-Saxton: RMSE vs iteration")
plt.xlabel("Iteration")
plt.ylabel("RMSE (normalized intensity)")
plt.grid(True)
plt.show()

#%% 8. ZOOM ON A DETAIL: SPECKLE vs GS
# Central 300 x 300 pixels (the upper index is excluded).
row_start, row_end = 200, 400
col_start, col_end = 390, 690

plt.figure()
plt.imshow(target_int[row_start:row_end, col_start:col_end], cmap='gray', vmin=0, vmax=1)
plt.title("Target (zoom)")
plt.show()

plt.figure()
plt.imshow(I_zero[row_start:row_end, col_start:col_end], cmap='gray', vmin=0, vmax=1)
plt.title("Zero phase (zoom)")
plt.show()

plt.figure()
plt.imshow(I_rand[row_start:row_end, col_start:col_end], cmap='gray', vmin=0, vmax=1)
plt.title("Random phase (zoom)")
plt.show()

plt.figure()
plt.imshow(I_GS[row_start:row_end, col_start:col_end], cmap='gray', vmin=0, vmax=1)
plt.title("Gerchberg-Saxton (zoom)")
plt.show()
# %%
