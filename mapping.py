import numpy as np
import pandas as pd
import trimesh
import matplotlib.pyplot as plt

# -------------------------------
# Load centroid + area data
# -------------------------------
df = pd.read_csv("Faux_area_perimeter_Dh.csv")


A_mean = df["area"].mean()
R_ref_global = np.sqrt(A_mean / np.pi) #Radius for the built of the roughness 
print("Global mean reference radius =", R_ref_global)


wall = trimesh.load("surface.stl")


theta_deg = np.arange(0, 360, 0.5) #720 deg
theta_rad = np.deg2rad(theta_deg)
radial_unit = np.c_[np.zeros_like(theta_rad),
                    np.cos(theta_rad),
                    np.sin(theta_rad)]
ntheta = len(theta_deg)


nx = len(df) #sclices
h_grid = np.full((nx, ntheta), np.nan) #map 

# -------------------------------
# Loop over all slices
# -------------------------------
for i, row in df.iterrows():
    x0, yc, zc = row["x_value"], row["y_centroid"], row["z_centroid"]

    
    A_local = row["area"]
    R_ref_local = np.sqrt(A_local / np.pi)


    ray_origins = np.tile([x0, yc, zc], (ntheta, 1))
    ray_directions = radial_unit


    locations, index_ray, index_tri = wall.ray.intersects_location(
        ray_origins=ray_origins,
        ray_directions=ray_directions,
        multiple_hits=False
    )

   #roughness
    radial_dist = np.full(ntheta, np.nan)
    for j, loc in zip(index_ray, locations):
        radial_dist[j] = np.linalg.norm(loc - ray_origins[j])


    h_grid[i, :] = (R_ref_local - radial_dist) / R_ref_local

    if i % 5 == 0 or i == nx - 1: #remeber to use them all
        print(f"Processed slice {i+1}/{nx}")


n_valid = np.sum(~np.all(np.isnan(h_grid), axis=1))
print(f"Any non-nan slices: {n_valid}/{nx}")

missing = df.loc[np.all(np.isnan(h_grid), axis=1), "x_value"]
if len(missing) > 0:
    print("  better to check here Missing intersections at x =", missing.values)

#just a visual check
ix0 = np.argmin(np.abs(df["x_value"].values - 7))
h_x0 = h_grid[ix0, :]

plt.figure(figsize=(7, 4))
plt.plot(theta_deg, h_x0, "-o", markersize=2, color="r")
plt.axhline(0, color="k", linestyle="--", linewidth=1)
plt.xlabel("theta [deg]")
plt.ylabel("k")
plt.grid(True)
plt.tight_layout()
#plt.savefig("h_vs_theta_x0_local.pdf", dpi=300)
plt.show()


# fig map
plt.figure(figsize=(10, 5))
extent = [df["x_value"].min(), df["x_value"].max(),
          theta_deg.min(), theta_deg.max()]

plt.imshow(h_grid.T, origin="lower", extent=extent,
           aspect="auto", cmap="RdBu_r")
plt.colorbar(label="")

plt.tight_layout()
plt.xticks(fontsize=11)
plt.yticks(fontsize=11)
plt.savefig("h_map_theta_x_local.pdf", dpi=300)
plt.show()


#another check why h print but not saved in the csv, check remeber 
valid = ~np.all(np.isnan(h_grid), axis=1)
df_valid = df.loc[valid].reset_index(drop=True)
h_grid_valid = h_grid[valid, :]
nx_valid = len(df_valid)

print(f" {nx_valid} valid slices out of {nx}")


x_vals = np.repeat(df_valid["x_value"].values, ntheta)
theta_vals = np.tile(theta_deg, nx_valid)
h_vals = h_grid_valid.ravel()

#any?
print("NaNs in h_vals:", np.isnan(h_vals).sum())


out = pd.DataFrame({
    "x": x_vals,
    "theta_deg": theta_vals,
    "h": h_vals
})
out.to_csv("h_map_theta_x_local.csv", index=False, float_format="%.6f")


from mpl_toolkits.mplot3d import Axes3D

#maybe add this figure for the presentation

# Use the global mean radius (constant for all slices)
A_mean = df["area"].mean()
R_ref_global = np.sqrt(A_mean / np.pi)
print("mean r =", R_ref_global)

# Select slices where you want circles (e.g. 15 evenly spaced positions)
x_positions = np.linspace(df["x_value"].min(), df["x_value"].max(), 15)
ix_slices = [np.argmin(np.abs(df["x_value"].values - x)) for x in x_positions]

fig = plt.figure(figsize=(6, 4))
ax = fig.add_subplot(111, projection='3d')

#too heavy this part also you cannot save in pdf
ax.plot_trisurf(wall.vertices[:, 0],
                wall.vertices[:, 1],
                wall.vertices[:, 2],
                triangles=wall.faces,
                color='lightgrey',
                alpha=0.4,
                linewidth=0)


ax.plot(df["x_value"], df["y_centroid"], df["z_centroid"],
        color='k', linewidth=1.5, label='Centreline')


theta = np.linspace(0, 2*np.pi, 200)
for ix in ix_slices:
    row = df.iloc[ix]
    x0, yc, zc = row["x_value"], row["y_centroid"], row["z_centroid"]
    y_circle = yc + R_ref_global * np.cos(theta)
    z_circle = zc + R_ref_global * np.sin(theta)
    x_circle = np.full_like(y_circle, x0)
    ax.plot(x_circle, y_circle, z_circle,
            color='tab:blue', linewidth=1)


ax.scatter(df.loc[ix_slices, "x_value"],
           df.loc[ix_slices, "y_centroid"],
           df.loc[ix_slices, "z_centroid"],
           color='b', s=10, label='')


ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_zlabel("z")
ax.set_box_aspect([2.5, 1, 1])

ax.legend()
plt.tight_layout()
plt.savefig("pipe_for_reference.png", dpi=300)
plt.show()



