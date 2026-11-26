#%%
# =============================================================================
# PHASE-ONLY HOLOGRAPHY: 3D POINT CLOUD HOLOGRAM (RANDOM SUPERPOSITION)
#
# Author: Marco Astarita
# Date: November 26, 2026
#
# Description:
# The most "holographic" CGH: a 3D object is described as a cloud of point
# sources, each at its own (x, y, z). In Lecture 2 we saw that the hologram
# of a single point is a Fresnel zone plate (a spherical wave recorded on the
# plate). The RANDOM SUPERPOSITION method builds the SLM field as the SUM of
# the spherical waves CONVERGING to every point, each with a random piston
# phase, and keeps its phase only.
# Theory: Kostuk 4.3.1 (phase from a point source to the hologram plane),
# Lecture 2 (hologram of a point), Kostuk 6.2.4 (Fresnel CGH sampling).
#
# Converging spherical wave to the point P = (xp, yp, zp) seen from the SLM
# pixel (X, Y, 0):   exp(-i k r),   r = sqrt((X-xp)^2 + (Y-yp)^2 + zp^2)
# Propagating this field by +zp focuses it back into the point P.
#
# Reconstruction: single-step Fresnel propagation, the same function of
# Lecture 1 (fresnel_propagation_single_step.py). It is valid for
# z >= z_c = N*dx^2/lam: below z_c the spherical waves on the SLM are
# undersampled (aliasing).
#
# Dataset: the classic Utah teapot (teapot.obj, vertices only are used).
#
# To run cells in VS Code, install the Microsoft Jupyter extension.
# Then use "Run Cell" above each cell marker, starting from the top.
# Alternatively, run this file as a regular Python script.
# =============================================================================

#%% 0. IMPORTS
import numpy as np
import matplotlib.pyplot as plt
import tifffile
from numpy.fft import fft2, fftshift, ifftshift, fftfreq
from scipy.ndimage import maximum_filter

#%% 1. PHYSICAL PARAMETERS
res = 1080            # SLM resolution (we use a square res x res region)
dx = 8 * 1e-6         # SLM pixel pitch (Δx) [m]
dy = dx
lam = 532 * 1e-9      # Wavelength (λ) [m]
k = 2 * np.pi / lam

obj_path = "teapot.obj"
n_points = 250        # Number of vertices used as point sources
xy_extent = 4.0e-3    # Transverse size of the object [m]
z_offset = 0.20       # Distance of the object centre from the SLM [m], must be >= z_c

# Fresnel critical distance (Lecture 1): for z >= z_c the single-step chirp is sampled above Nyquist
z_c = res * dx**2 / lam
print(f"Single-step valid for z >= z_c = {z_c*1e2:.1f} cm (z_offset = {z_offset*1e2:.0f} cm)")
if z_offset < z_c:
    print("WARNING: z_offset < z_c, the spherical waves on the SLM are undersampled (aliasing)")

# SLM plane coordinates
x_slm = (np.arange(res) - res // 2) * dx
y_slm = (np.arange(res) - res // 2) * dy
X_slm, Y_slm = np.meshgrid(x_slm, y_slm)
extent_slm = [x_slm[0]*1e3, x_slm[-1]*1e3, y_slm[0]*1e3, y_slm[-1]*1e3]   # [mm]

# Fresnel single-step propagator, the same function of Lecture 1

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

#%% 2. POINT CLOUD

def load_vertices(path):
    """
    Reads the vertices ('v x y z' lines) of an OBJ file.
    Returns an array of shape (n_vertices, 3), in the units of the file.
    """
    vertices = []
    with open(path) as f:
        for line in f:
            if line.startswith("v "):
                vertices.append([float(v) for v in line.split()[1:4]])
    return np.asarray(vertices)

vertices = load_vertices(obj_path)
print(f"Loaded {len(vertices)} vertices from {obj_path}")

# Pick n_points vertices at random and centre the cloud on (0, 0, 0)
idx = np.random.choice(len(vertices), n_points, replace=False)
points = vertices[idx] - vertices[idx].mean(axis=0)

# Scale the cloud (same factor on x, y, z) so that its transverse size is
# xy_extent, then move it to a mean distance z_offset from the SLM.
span = max(np.ptp(points[:, 0]), np.ptp(points[:, 1]))
points *= xy_extent / span
xp = points[:, 0]
yp = points[:, 1]
zp = points[:, 2] + z_offset
print(f"Depth range: {zp.min()*1e2:.2f} cm to {zp.max()*1e2:.2f} cm")

fig = plt.figure()
ax = fig.add_subplot(projection='3d')
ax.scatter(xp * 1e3, zp * 1e2, yp * 1e3, s=15)
ax.set_xlabel("x [mm]")
ax.set_ylabel("z [cm]")
ax.set_zlabel("y [mm]")
ax.set_box_aspect((np.ptp(xp), np.ptp(zp), np.ptp(yp)))
ax.view_init(elev=15, azim=-80)
ax.set_title(f"Point cloud ({n_points} points), seen from the SLM side")
plt.show()

#%% 3. SPHERICAL PHASE OF A SINGLE POINT
# Start from ONE point P = (x0, y0, z0). Change these coordinates and rerun
# the cell to see how the phase on the SLM changes.
x0 = 1.0e-3           # [m]
y0 = -0.5e-3          # [m]
z0 = 0.50             # [m]
#
# On the SLM we want the field of a spherical wave CONVERGING to P: after
# propagating by z0 all its light meets in P. Its phase at the SLM pixel
# (X, Y) is set by the distance r between the pixel and the point:
#
#   O_P(X, Y) = exp(-i k r),   r = sqrt((X - x0)^2 + (Y - y0)^2 + z0^2)
#
# - k r counts how many wavelengths (x 2pi) separate the pixel from P;
# - the minus sign makes the wave converging (diverging would be +i k r);
# - paraxial expansion: r ≈ z0 + ((X - x0)^2 + (Y - y0)^2) / (2 z0), so the
#   phase is a quadratic chirp: a Fresnel lens (zone plate, Lecture 2)
#   - centred on (x0, y0): moving the point moves the centre of the rings;
#   - with focal length z0: a closer point gives denser rings.
r0 = np.sqrt((X_slm - x0)**2 + (Y_slm - y0)**2 + z0**2)
O_point = np.exp(-1j * k * r0)

plt.figure()
plt.imshow(np.angle(O_point), cmap='twilight', extent=extent_slm, origin='lower')
plt.title(f"Phase of ONE point: x = {x0*1e3:.1f} mm, y = {y0*1e3:.1f} mm, z = {z0*1e2:.0f} cm")
plt.xlabel("x [mm]")
plt.ylabel("y [mm]")
plt.colorbar(label="Phase [rad]")
plt.show()

#%% 4. RANDOM SUPERPOSITION HOLOGRAM
# Light propagation is linear: the field that focuses into ALL the points is
# the sum of the single-point fields (one zone plate per point, each with its
# own centre (xp, yp) and focal length zp).
#
# Each point also gets a random constant phase (piston) phi_i:
#
#   O(X, Y) = sum_i exp(-i (k r_i + phi_i))
#
# A piston does not change where point i focuses, but it randomizes the
# relative phases between points. Without it, all the zone plates would add
# up coherently in the same SLM regions, giving a strongly non-uniform |O|
# and interference between neighbouring spots. With random pistons |O| is
# speckle-like and the phase-only encoding below loses less information:
# it is the same role as the diffuser of Fresnel_POH_vs_Amplitude.py.
pistons = 2 * np.pi * np.random.rand(n_points)

O = np.zeros((res, res), dtype=complex)
for i in range(n_points):
    # Distance from every SLM pixel to point i
    r = np.sqrt((X_slm - xp[i])**2 + (Y_slm - yp[i])**2 + zp[i]**2)
    # Add the spherical wave converging to point i, with its random piston
    O += np.exp(-1j * (k * r + pistons[i]))

# The sum is a complex field: its amplitude is NOT uniform
plt.figure()
plt.imshow(np.abs(O) / np.abs(O).mean(), cmap='gray', extent=extent_slm, origin='lower')
plt.title("|O| / mean|O| at the SLM")
plt.xlabel("x [mm]")
plt.ylabel("y [mm]")
plt.colorbar()
plt.show()

# Phase-only hologram: keep arg(O), set the amplitude to 1 everywhere
H_phase = np.exp(1j * np.angle(O))

plt.figure()
plt.imshow(np.angle(H_phase), cmap='twilight', extent=extent_slm, origin='lower')
plt.title("Random superposition phase-only hologram  arg(O)")
plt.xlabel("x [mm]")
plt.ylabel("y [mm]")
plt.colorbar(label="Phase [rad]")
plt.show()

#%% 5. RECONSTRUCTION AT THE OBJECT CENTRE

# Illuminate the SLM with a unit plane wave and propagate to z_offset.
u_rec = fresnel_single_step(H_phase, X_slm, Y_slm, lam, z_offset)
# Intensity is the squared modulus of the field; normalize to its peak for display.
I_rec = np.abs(u_rec)**2
I_rec /= I_rec.max()

# Image plane coordinates: x_img = lam * z * fx (single-step Fresnel).
# The image pixel lam*z/(N*dx) is about the size of a diffraction-limited spot.
ux = fftshift(fftfreq(res, d=dx))
uy = fftshift(fftfreq(res, d=dy))
x_img = lam * z_offset * ux
y_img = lam * z_offset * uy
extent_img = [x_img[0]*1e3, x_img[-1]*1e3, y_img[0]*1e3, y_img[-1]*1e3]   # [mm]
print(f"Image plane: window = {res*(x_img[1]-x_img[0])*1e3:.2f} mm, "
      f"pixel = {(x_img[1]-x_img[0])*1e6:.2f} um")

zoom_mm = 0.6 * xy_extent * 1e3   # Half-width of the zoom window [mm]

# Plain reconstruction. The spots have different peak intensities (and points
# away from z_offset are defocused): vmax = 0.3 saturates the brightest ones
# so that the weaker ones are visible too.
# Each spot is only ~1 pixel wide in a 1080 x 1080 image, while the figure
# on screen has a few hundred pixels: when matplotlib downsamples the image
# most spots are simply skipped, and the object is hard to see.
plt.figure()
plt.imshow(I_rec, cmap='hot', vmax=0.3, extent=extent_img, origin='lower')
plt.title(f"Reconstruction @ z = {z_offset*1e2:.0f} cm")
plt.xlabel("x [mm]")
plt.ylabel("y [mm]")
plt.colorbar(label="Normalized Intensity")
plt.show()

# Zoom on the object: fewer pixels in the window, the spots become visible.
# Points at the depth z_offset are sharp, the others are defocused.
plt.figure()
plt.imshow(I_rec, cmap='hot', vmax=0.3, extent=extent_img, origin='lower')
plt.xlim(-zoom_mm, zoom_mm)
plt.ylim(-zoom_mm, zoom_mm)
plt.title(f"Reconstruction @ z = {z_offset*1e2:.0f} cm (zoom)")
plt.xlabel("x [mm]")
plt.ylabel("y [mm]")
plt.colorbar(label="Normalized Intensity")
plt.show()

# Maximum filter, for DISPLAY ONLY. A 5 x 5 window slides over EVERY pixel,
# and the pixel takes the largest value inside its window (no threshold, no
# peak detection). Consequences:
# - a bright 1-pixel spot is the maximum of all the windows that contain it,
#   so it spreads into a 5 x 5 square with the same peak value;
# - the dark background stays dark, since the maximum of dark pixels is dark;
# - if two spots are closer than 5 pixels, the brighter one wins where their
#   squares overlap.
# Positions and peak values are preserved, but it is NOT the physical
# intensity: never use I_display for energy or quality estimates.
I_display = maximum_filter(I_rec, size=5)

plt.figure()
plt.imshow(I_display, cmap='hot', vmax=0.3, extent=extent_img, origin='lower')
plt.title(f"Display @ z = {z_offset*1e2:.0f} cm (maximum filter 5x5)")
plt.xlabel("x [mm]")
plt.ylabel("y [mm]")
plt.colorbar(label="Normalized Intensity")
plt.show()

plt.figure()
plt.imshow(I_display, cmap='hot', vmax=0.3, extent=extent_img, origin='lower')
plt.xlim(-zoom_mm, zoom_mm)
plt.ylim(-zoom_mm, zoom_mm)
plt.title(f"Display @ z = {z_offset*1e2:.0f} cm (maximum filter 5x5, zoom)")
plt.xlabel("x [mm]")
plt.ylabel("y [mm]")
plt.colorbar(label="Normalized Intensity")
plt.show()

#%% 6. OPTIONAL: FOCUS SWEEP THROUGH THE OBJECT DEPTH FOR IMAGEJ
# Moving through the depth of the object, different points come into focus.
# The image pixel lam*z/(N*dx) changes slightly with z: it is written in each
# slice label.
half_range = 1.5 * (zp.max() - zp.min()) / 2
depths = np.linspace(z_offset - half_range, z_offset + half_range, 31)
intensity_stack = []
labels = []

for z in depths:
    u_z = fresnel_single_step(H_phase, X_slm, Y_slm, lam, z)
    intensity_stack.append(maximum_filter(np.abs(u_z)**2, size=3))   # Maximum filter, for visibility only
    labels.append(f"z = {z*1e3:.2f} mm, pixel = {lam*z/(res*dx)*1e6:.2f} um")

intensity_stack = np.asarray(intensity_stack, dtype=np.float32)
intensity_stack /= intensity_stack.max()

tifffile.imwrite(
    "POH_pointcloud_sweep.tif",
    intensity_stack,
    imagej=True,
    metadata={"axes": "ZYX", "Labels": labels},
)
print("Saved POH_pointcloud_sweep.tif")
# %%