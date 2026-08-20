import numpy as np
import pandas as pd
import trimesh
from scipy import interpolate, ndimage
from scipy.ndimage import median_filter
import matplotlib.pyplot as plt


out_baseline = "pipe_baseline.stl"
out_large = "pipe_large_92.stl"
out_small = "pipe_small_92.stl"


#centreline data
df = pd.read_csv("Faux_area_perimeter_Dh.csv")
centroids_raw = df[["x_value", "y_centroid", "z_centroid"]].values

#smooth centreline cause the tg is going crazy maybe for the moment just straight slice
tck, u = interpolate.splprep([centroids_raw[:, 0],
                              centroids_raw[:, 1],
                              centroids_raw[:, 2]], s=1.0, k=3)
u_new = np.linspace(0, 1, len(centroids_raw))
x_s, y_s, z_s = interpolate.splev(u_new, tck)
centroids_tortuous = np.column_stack([x_s, y_s, z_s])


#make it straight
x_vals = df["x_value"].values
centroids_straight = np.column_stack([x_vals,
                                      np.zeros_like(x_vals),
                                      np.zeros_like(x_vals)])

#here
def compute_tangents(centroids):
    tangents = np.zeros_like(centroids)
    for i in range(len(centroids)):
        if i == 0:
            t = centroids[1] - centroids[0]
        elif i == len(centroids) - 1:
            t = centroids[-1] - centroids[-2]
        else:
            t = centroids[i + 1] - centroids[i - 1]
        tangents[i] = t / np.linalg.norm(t)
    return tangents

def smooth_frames(centroids):
    tangents = compute_tangents(centroids)
    n = len(centroids)
    e1 = np.zeros_like(centroids)
    e2 = np.zeros_like(centroids)

    # initial frame
    t0 = tangents[0]
    tmp = np.array([0, 1, 0]) if abs(t0[1]) < 0.9 else np.array([1, 0, 0])
    e1[0] = np.cross(t0, tmp); e1[0] /= np.linalg.norm(e1[0])
    e2[0] = np.cross(t0, e1[0])

    # parallel transport frame
    for i in range(1, n):
        v = np.cross(tangents[i-1], tangents[i])
        if np.linalg.norm(v) < 1e-12:
            e1[i] = e1[i-1]
            e2[i] = e2[i-1]
            continue
        v /= np.linalg.norm(v)
        angle = np.arccos(np.clip(np.dot(tangents[i-1], tangents[i]), -1, 1))
        R = trimesh.transformations.rotation_matrix(angle, v)[:3, :3]
        e1[i] = R.dot(e1[i-1])
        e2[i] = np.cross(tangents[i], e1[i])
    return tangents, e1, e2

# compute smooth frames
tangents_tortuous, e1_tortuous, e2_tortuous = smooth_frames(centroids_tortuous)
tangents_straight, e1_straight, e2_straight = smooth_frames(centroids_straight)


#map
data = pd.read_csv("h_map_theta_x_local.csv", comment="#")
data.columns = ["x", "theta_deg", "h"]
pivot = data.pivot(index="x", columns="theta_deg", values="h")
pivot = pivot.sort_index().sort_index(axis=1)

theta_vals = np.linspace(0, 2*np.pi, pivot.shape[1], endpoint=False)
h_grid = pivot.values
nx, ntheta = h_grid.shape

#the smooth  can you remove it  
h_grid = median_filter(h_grid, size=(1, 9))


#rapain from the fft
theta_full = np.linspace(0, 180, ntheta, endpoint=False)
for i in range(nx):
    row = h_grid[i, :]
    if np.isnan(row).any():
        mask = ~np.isnan(row)
        h_grid[i, :] = np.interp(theta_full, theta_full[mask], row[mask])
    h_grid[i, :] = ndimage.gaussian_filter1d(h_grid[i, :], sigma=2)


A_mean = df["area"].mean()
R_ref = np.sqrt(A_mean / np.pi)


#fft along theta add detrenting not sure but look nicer
def adaptive_fft_split(h_grid, energy_frac=0.92, m_max=50):
    nx, ntheta = h_grid.shape
    h_large = np.zeros_like(h_grid)
    h_small = np.zeros_like(h_grid)
    m_used = np.zeros(nx, dtype=int)
    energy_used = np.zeros(nx)

    for i in range(nx):
        sig = h_grid[i, :]
        sig0 = sig - np.mean(sig)
        fftc = np.fft.rfft(sig0) / len(sig)
        power = np.abs(fftc)**2
        cumE = np.cumsum(power) / np.sum(power)
        m_cut_i = np.argmax(cumE >= energy_frac)
        m_cut_i = min(m_cut_i, m_max)
        m_used[i] = m_cut_i
        energy_used[i] = cumE[m_cut_i]

        fft_low = np.copy(fftc);  fft_low[m_cut_i+1:] = 0
        fft_high = np.copy(fftc); fft_high[:m_cut_i+1] = 0

        h_large[i, :] = np.fft.irfft(fft_low * len(sig)) + np.mean(sig)
        h_small[i, :] = np.fft.irfft(fft_high * len(sig))

    print(f"Average m_cut used: {np.mean(m_used):.2f} (min={m_used.min()}, max={m_used.max()})")
    print(f"Average captured energy: {np.mean(energy_used)*100:.2f}% "
          f"(min={energy_used.min()*100:.2f}%, max={energy_used.max()*100:.2f}%)")
    return h_large, h_small, m_used, energy_used


# Run adaptive FFT split
h_large, h_small, m_used, energy_used = adaptive_fft_split(h_grid, energy_frac=0.90, m_max=50)


#the filter in x is high so no problem is soft
def remove_spikes(h_field, z_thresh=2.5):

    h_clean = h_field.copy()
    nx, ntheta = h_field.shape
    for i in range(nx):
        row = h_field[i, :]
        mean = ndimage.uniform_filter1d(row, size=5, mode="wrap")
        std = ndimage.uniform_filter1d((row - mean)**2, size=5, mode="wrap")**0.5
        mask = np.abs(row - mean) > z_thresh * std
        h_clean[i, mask] = mean[mask]
    return h_clean


#h_large = ndimage.gaussian_filter(h_large, sigma=(2.0, 2.0), mode="wrap")
#h_small = remove_spikes(h_small, z_thresh=2.0)
#h_small = ndimage.gaussian_filter(h_small, sigma=(1.0, 2.0), mode="wrap")

def remove_spikes_soft(h_field, z_thresh=2.0, relax=0.3, win=5, report=False):
#change relax in case close 0 small 1 extreme smoothing
    h_clean = h_field.copy()
    nx, ntheta = h_field.shape
    total_flagged = 0

    for i in range(nx):
        row = h_field[i, :]
        mean = ndimage.uniform_filter1d(row, size=win, mode="wrap")
        std = ndimage.uniform_filter1d((row - mean)**2, size=win, mode="wrap")**0.5
        mask = np.abs(row - mean) > z_thresh * std
        total_flagged += mask.sum()

        # soft correction instead of full overwrite
        h_clean[i, mask] = relax * row[mask] + (1 - relax) * mean[mask]

    if report:
        frac = 100 * total_flagged / h_field.size
        print(f"[soft spike filter] adjusted {frac:.3f}% of points "
              f"| z_thresh={z_thresh}, relax={relax}, win={win}")
    return h_clean
h_small = remove_spikes_soft(h_small, z_thresh=2.0, relax=0.3, report=True)
h_small = ndimage.gaussian_filter(h_small, sigma=(1.0, 2.0), mode="wrap")#gaussinan
h_large = ndimage.gaussian_filter(h_large, sigma=(2.0, 2.0), mode="wrap") 


#check radius
d_baseline = np.full_like(h_grid, R_ref)
d_large = R_ref * (1 - h_large)
d_small = R_ref * (1 - h_small)
# Global mean preservation 
for name, d_grid in [("large", d_large), ("small", d_small)]:
    mean_r = np.mean(d_grid)
    scale = R_ref / mean_r
    d_grid *= scale
    print(f"[{name}] global mean radius rescaled by factor {scale:.6f} "
          f"({mean_r:.6f} → {np.mean(d_grid):.6f})")

#stl generation
def build_pipe(centroids, tangents, e1s, e2s, theta_vals, d_grid):
    verts = []
    faces = []
    nx, ntheta = d_grid.shape

    for i in range(nx):
        origin = centroids[i]
        e1 = e1s[i]
        e2 = e2s[i]

        for j, theta in enumerate(theta_vals):
            r = d_grid[i, j]
            p = origin + r * (np.cos(theta) * e1 + np.sin(theta) * e2)
            verts.append(p)

    verts = np.array(verts)

    for i in range(nx - 1):
        for j in range(ntheta):
            jp = (j + 1) % ntheta
            v0 = i * ntheta + j
            v1 = i * ntheta + jp
            v2 = (i + 1) * ntheta + j
            v3 = (i + 1) * ntheta + jp
            faces.append([v0, v2, v1])
            faces.append([v1, v2, v3])

    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)

#meshing
mesh_baseline = build_pipe(centroids_tortuous, tangents_tortuous,
                           e1_tortuous, e2_tortuous,
                           theta_vals, d_baseline)
mesh_baseline.export(out_baseline)

mesh_large = build_pipe(centroids_straight, tangents_straight,
                        e1_straight, e2_straight,
                        theta_vals, d_large)
mesh_large.export(out_large)

mesh_small = build_pipe(centroids_straight, tangents_straight,
                        e1_straight, e2_straight,
                        theta_vals, d_small)
mesh_small.export(out_small)

print("Exported:")
print(" -", out_baseline, "(tortuous smoothed, smooth radius)")
print(" -", out_large, "(straight, large-scale roughness)")
print(" -", out_small, "(straight, small-scale roughness)")
#just checking trasformation is cooreect
R_baseline_avg = np.mean(d_baseline)
R_large_avg = np.mean(d_large)
R_small_avg = np.mean(d_small)

print("\n=== Average radius ===")
print(f"Baseline: {R_baseline_avg:.6f}")
print(f"Large:    {R_large_avg:.6f}")
print(f"Small:    {R_small_avg:.6f}")

# x-extent for centreline
print("\n=== x extents ===")
for name, c in zip(["Baseline", "Large", "Small"],
                   [centroids_tortuous, centroids_straight, centroids_straight]):
    x_min, x_max = c[:,0].min(), c[:,0].max()
    print(f"{name}: x_min={x_min:.3f}, x_max={x_max:.3f}, Δx={x_max - x_min:.3f}")

extent = [df["x_value"].min(), df["x_value"].max(),
          np.rad2deg(theta_vals).min(), np.rad2deg(theta_vals).max()]


# maps
plt.figure(figsize=(10, 5))
plt.imshow(h_large.T, origin="lower", extent=extent,
           aspect="auto", cmap="coolwarm", vmin=-0.5, vmax=0.5)
plt.colorbar(label="")
plt.xticks(fontsize=11)
plt.yticks(fontsize=11)
plt.tight_layout()
plt.savefig("h_map_theta_x_large.pdf", dpi=300)
plt.show()


plt.figure(figsize=(10, 5))
plt.imshow(h_small.T, origin="lower", extent=extent,
           aspect="auto", cmap="viridis", vmin=-0.1, vmax=0.1)
plt.colorbar(label="")
plt.xticks(fontsize=11)
plt.yticks(fontsize=11)
plt.tight_layout()
plt.savefig("h_map_theta_x_small.pdf", dpi=300)
plt.show()

#where i have max and min
x_field = pivot.index.values  

#chenge for the box of nek
mask = (x_field >= 0.1) & (x_field <= 13.92)


x_sub = x_field[mask]
d_large_sub = d_large[mask, :]
d_small_sub = d_small[mask, :]



# Find indices of min/max
i_min_L, j_min_L = np.unravel_index(np.argmin(d_large_sub), d_large_sub.shape)
i_max_L, j_max_L = np.unravel_index(np.argmax(d_large_sub), d_large_sub.shape)
i_min_S, j_min_S = np.unravel_index(np.argmin(d_small_sub), d_small_sub.shape)
i_max_S, j_max_S = np.unravel_index(np.argmax(d_small_sub), d_small_sub.shape)

#angle
theta_deg = np.rad2deg(theta_vals)

print("=== Large-scale field ===")
print(f"Min radius = {d_large_sub[i_min_L, j_min_L]:.6f} at x = {x_sub[i_min_L]:.3f}, θ = {theta_deg[j_min_L]:.2f}°")
print(f"Max radius = {d_large_sub[i_max_L, j_max_L]:.6f} at x = {x_sub[i_max_L]:.3f}, θ = {theta_deg[j_max_L]:.2f}°")

print("\n=== Small-scale field ===")
print(f"Min radius = {d_small_sub[i_min_S, j_min_S]:.6f} at x = {x_sub[i_min_S]:.3f}, θ = {theta_deg[j_min_S]:.2f}°")
print(f"Max radius = {d_small_sub[i_max_S, j_max_S]:.6f} at x = {x_sub[i_max_S]:.3f}, θ = {theta_deg[j_max_S]:.2f}°")


#centreline smooth for the post-processing of the simulation
centroids_smooth_df = pd.DataFrame({
    "x_smooth": x_s,
    "y_smooth": y_s,
    "z_smooth": z_s
})
centroids_smooth_df.to_csv("centroid_smooth.csv", index=False, float_format="%.6f")
print("✅ Saved smoothed centreline to centroid_smooth.csv")



#roughness
def roughness_classification(kR):
    """Classiffication"""
    if kR < 1e-5:
        return "hydraulically smooth"
    elif kR < 1e-4:
        return "very smooth" 
    elif kR < 1e-3:
        return "smooth"
    elif kR < 1e-2:
        return "moderately rough"
    elif kR < 0.1:
        return "rough"
    else:
        return "very rough"

print("\n" + "="*50)
print("ROUGHNESS ANALYSIS")
print("="*50)


print("metrics:")

# 1. RMS
k_large_rms = np.std(h_large) * R_ref
k_small_rms = np.std(h_small) * R_ref

# 2. Average Roughness 
k_large_ra = np.mean(np.abs(h_large)) * R_ref
k_small_ra = np.mean(np.abs(h_small)) * R_ref

# 3. Peak-to-Valley 
k_large_pv = (np.max(h_large) - np.min(h_large)) * R_ref
k_small_pv = (np.max(h_small) - np.min(h_small)) * R_ref

# 4. Average Peak-to-Valley 
k_large_pv_avg = k_large_pv / 2
k_small_pv_avg = k_small_pv / 2

# 5. 95th percentile not sure the 95%
k_large_95 = np.percentile(np.abs(h_large), 95) * R_ref * 2  # *2 to approximate peak-to-valley
k_small_95 = np.percentile(np.abs(h_large), 95) * R_ref * 2

# Mean radii
R_large_mean = np.mean(d_large)
R_small_mean = np.mean(d_small)

print("\n--- Large-scale roughness ---")
print(f"RMs:              {k_large_rms:.6f} m")
print(f"Average :         {k_large_ra:.6f} m")
print(f"Peak-to-Valley:  {k_large_pv:.6f} m")
print(f"Avg Peak-Valley:      {k_large_pv_avg:.6f} m")
print(f"95th percentile:      {k_large_95:.6f} m")

print("\n--- Small-scale roughness ---")
print(f"RMS:              {k_small_rms:.6f} m")
print(f"Average:         {k_small_ra:.6f} m")
print(f"Peak-to-Valley:  {k_small_pv:.6f} m")
print(f"Avg Peak-Valley:      {k_small_pv_avg:.6f} m")
print(f"95th percentile:      {k_small_95:.6f} m")


print("\n" + "-"*50)
print("RECOMMENDATION ANALYSIS")
print("-"*50)


from scipy.stats import skew
skew_large = skew(h_large.ravel())
skew_small = skew(h_small.ravel())

print(f"Skewness - Large-scale: {skew_large:.3f}")
print(f"Skewness - Small-scale: {skew_small:.3f}")


def recommend_roughness_metric(skewness, roughness_type):
    if abs(skewness) < 0.5:
        return "RMS (normal distribution)"
    elif abs(skewness) < 1.0:
        return "Average (Ra) or 95th percentile (mild skew)"
    else:
        return "95th percentile (highly skewed - avoids outliers)"
    
rec_large = recommend_roughness_metric(skew_large, "large")
rec_small = recommend_roughness_metric(skew_small, "small")

print(f"\nRecommended for large-scale: {rec_large}")
print(f"Recommended for small-scale: {rec_small}")


if "RMS" in rec_large:
    k_large_final = k_large_rms
elif "Average" in rec_large:
    k_large_final = k_large_ra
else:
    k_large_final = k_large_95

if "RMS" in rec_small:
    k_small_final = k_small_rms
elif "Average" in rec_small:
    k_small_final = k_small_ra
else:
    k_small_final = k_small_95

print(f"\nSelected roughness values:")
print(f"Large-scale: k = {k_large_final:.6f} m")
print(f"Small-scale: k = {k_small_final:.6f} m")

# Calculate final relative roughness
rel_rough_large = k_large_final / R_large_mean
rel_rough_small = k_small_final / R_small_mean

print("\n" + "="*50)
print("FINAL RELATIVE ROUGHNESS")
print("="*50)

print("Large-scale rough pipe:")
print(f"  Roughness k = {k_large_final:.6f} m ({rec_large})")
print(f"  Mean radius R_mean = {R_large_mean:.6f} m")
print(f"  Relative roughness k/R = {rel_rough_large:.6f}")
print(f"  Relative roughness (%) = {rel_rough_large * 100:.4f}%")

print("\nSmall-scale rough pipe:")
print(f"  Roughness k = {k_small_final:.6f} m ({rec_small})")
print(f"  Mean radius R_mean = {R_small_mean:.6f} m")
print(f"  Relative roughness k/R = {rel_rough_small:.6f}")
print(f"  Relative roughness (%) = {rel_rough_small * 100:.4f}%")


print("\n" + "-"*40)
print("Additional Roughness Statistics")
print("-"*40)

# Spatial wavelengths 
dx = np.mean(np.diff(x_field))  
dtheta = 2 * np.pi / ntheta     

# Characteristic wavelengths
lambda_x_large = dx * nx  
lambda_theta_large = 2 * np.pi * R_large_mean  # circumferential wavelength

lambda_x_small = dx * 5   
lambda_theta_small = (2 * np.pi * R_small_mean) / 10  # smaller circumferential wavelength

print("Large-scale roughness:")
print(f"  Approx. x-wavelength: {lambda_x_large:.3f} m")
print(f"  Approx. circumferential wavelength: {lambda_theta_large:.3f} m")
print(f"  Aspect ratio (circumferential/x): {lambda_theta_large/lambda_x_large:.3f}")

print("\nSmall-scale roughness:")
print(f"  Approx. x-wavelength: {lambda_x_small:.3f} m") 
print(f"  Approx. circumferential wavelength: {lambda_theta_small:.3f} m")
print(f"  Aspect ratio (circumferential/x): {lambda_theta_small/lambda_x_small:.3f}")


roughness_df = pd.DataFrame({
    'pipe_type': ['large_scale', 'small_scale'],
    'k_rms': [k_large_rms, k_small_rms],
    'k_ra': [k_large_ra, k_small_ra],
    'k_pv': [k_large_pv, k_small_pv],
    'k_pv_avg': [k_large_pv_avg, k_small_pv_avg],
    'k_95percentile': [k_large_95, k_small_95],
    'k_recommended': [k_large_final, k_small_final],
    'recommendation_reason': [rec_large, rec_small],
    'skewness': [skew_large, skew_small],
    'R_mean': [R_large_mean, R_small_mean],
    'k_over_R': [rel_rough_large, rel_rough_small],
    'k_over_R_percent': [rel_rough_large * 100, rel_rough_small * 100],
    'wavelength_x': [lambda_x_large, lambda_x_small],
    'wavelength_theta': [lambda_theta_large, lambda_theta_small],
    'roughness_class': [roughness_classification(rel_rough_large), roughness_classification(rel_rough_small)]
})

#roughness_df.to_csv('roughness_parameters_comprehensive.csv', index=False)



print(f"Large-scale: k/R = {rel_rough_large:.6f} → {roughness_classification(rel_rough_large)}")
print(f"Small-scale: k/R = {rel_rough_small:.6f} → {roughness_classification(rel_rough_small)}")
    
    
    




