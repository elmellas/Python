import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.path import Path
from scipy.spatial import ConvexHull
import warnings


CSV_FILE = 'Sorted_Surface_large.csv'
NUM_SLICES = 500
TOLERANCE  = 0.01
BOUNDARY_METHOD = 'hull'   # you can try alpha instead
ALPHA = 1.0
PROB_PIX_FRAC = 0.002      
FIG_OUT = 'representative_cross_section.pdf'
OUT_TABLE = 'large.csv' #remeber to change
REP_CONTOUR_CSV = 'representative_contour.csv'


df = pd.read_csv('surface.csv')
df_sorted = df.sort_values(by='Points:0')
df_sorted.to_csv('Sorted_furface.csv', index=False)

# ---------- geometry generator ----------
def slice_points(df, x_value, tol):
    f = df[(df['Points:0'] >= x_value - tol) & (df['Points:0'] <= x_value + tol)]
    pts = f[['Points:1', 'Points:2']].to_numpy()
    if pts.size == 0: return pts
    return np.unique(pts, axis=0)
def rectangle_points(center, area, aspect_ratio=2.0, R=np.eye(2)):
    """
    Build a rectangle
    - center: (cy, cz)
    - area: target area
    - aspect_ratio: width/height 2?
    - R: optional 2x2 rotation matrix
    """
    h = np.sqrt(area / aspect_ratio)   # height
    w = aspect_ratio * h               # width
    base = np.array([
        [-w/2, -h/2],
        [ w/2, -h/2],
        [ w/2,  h/2],
        [-w/2,  h/2],
        [-w/2, -h/2]
    ])
    rect = base @ R.T
    return rect + center

def polygon_area_centroid(poly):
    y, z = poly[:,0], poly[:,1]
    y2, z2 = np.roll(y, -1), np.roll(z, -1)
    cross = y*z2 - y2*z
    A2 = cross.sum()
    if np.isclose(A2, 0.0): return 0.0, np.nan, np.nan
    A = 0.5*abs(A2)
    cy = ((y + y2)*cross).sum()/(3*A2)
    cz = ((z + z2)*cross).sum()/(3*A2)
    return A, cy, cz

def polygon_perimeter(poly):
    P = np.vstack([poly, poly[0]])
    d = np.diff(P, axis=0)
    return float(np.hypot(d[:,0], d[:,1]).sum())

def hull_polygon(pts):
    if pts.shape[0] < 3: return None
    try:
        H = ConvexHull(pts)
        return pts[H.vertices]
    except Exception as e:
        #warnings.warn(f"ConvexHull failed: {e}")
        return None

def alpha_shape_polygon(pts, alpha=1.0):
    try:
        import alphashape
        from shapely.geometry import MultiPolygon
    except Exception:
        warnings.warn("alphashape/shapely not possible try convex hull")
        return None
    if pts.shape[0] < 4: return None
    shp = alphashape.alphashape(pts, alpha)
    if shp.is_empty: return None
    if shp.geom_type == 'MultiPolygon':
        shp = max(shp.geoms, key=lambda g: g.area)
    if shp.geom_type != 'Polygon': return None
    C = np.asarray(shp.exterior.coords)
    if C.shape[0] >= 2 and np.allclose(C[0], C[-1]): C = C[:-1]
    return C

def get_boundary(pts):
    if BOUNDARY_METHOD.lower() == 'alpha':
        poly = alpha_shape_polygon(pts, ALPHA)
        if poly is not None: return poly
    return hull_polygon(pts)


def rasterise_polygon(poly, grid_y, grid_z):
    Y, Z = np.meshgrid(grid_y, grid_z, indexing='ij')
    yz = np.c_[Y.ravel(), Z.ravel()]
    M = Path(poly).contains_points(yz)
    return M.reshape(Y.shape)

def contour_at_level(field, grid_y, grid_z, level):
    import matplotlib
    fig = matplotlib.figure.Figure()
    ax = fig.add_subplot(111)
    CS = ax.contour(grid_y, grid_z, field.T, levels=[level])
    segs = getattr(CS, 'allsegs', None)
    if not segs or len(segs[0]) == 0: return None
    cand = [(s.shape[0], s) for s in segs[0] if s.shape[0] >= 3]
    if not cand: return None
    _, seg = max(cand, key=lambda t: t[0])
    if not np.allclose(seg[0], seg[-1]): seg = np.vstack([seg, seg[0]])
    return seg[:, [0,1]]

def find_level_for_area(prob, grid_y, grid_z, target_A):
    dy = abs(grid_y[1]-grid_y[0]); dz = abs(grid_z[1]-grid_z[0])
    pixA = dy*dz
    p_vals = np.linspace(0.0, 1.0, 801)
    areas = np.array([(prob >= p).sum() * pixA for p in p_vals])
    if target_A <= areas[-1]: return float(p_vals[-1]), float(areas[-1])
    if target_A >= areas[0]:  return float(p_vals[0]),  float(areas[0])
    idx = np.searchsorted(areas[::-1], target_A)
    j = len(areas) - idx - 1
    j = np.clip(j, 0, len(p_vals)-2)
    A1, A2 = areas[j], areas[j+1]; p1, p2 = p_vals[j], p_vals[j+1]
    if np.isclose(A1, A2): p_star = p1
    else: p_star = p1 + (target_A - A1) * (p2 - p1) / (A2 - A1)
    A_star = (prob >= p_star).sum() * pixA
    return float(p_star), float(A_star)

# ---------- shapes  comparision what could be?----------
def circle_points(center, area, n=512):
    r = np.sqrt(area/np.pi)
    t = np.linspace(0, 2*np.pi, n, endpoint=False)
    C = np.c_[center[0] + r*np.cos(t), center[1] + r*np.sin(t)]
    return np.vstack([C, C[0]])

def moment_matched_ellipse_points(poly, area, n=1024):
    A, c_y, c_z = polygon_area_centroid(poly)
    pc = poly - np.array([c_y, c_z])
    y,z = pc[:,0], pc[:,1]
    y2,z2 = np.roll(y,-1), np.roll(z,-1)
    cross = y*z2 - y2*z
    A2 = cross.sum()
    if np.isclose(A2,0):
        C = np.cov(pc.T)
    else:
        Iy_o = (1/12)*np.sum((y*z2 - y2*z)*(z**2 + z*z2 + z2**2))
        Iz_o = (1/12)*np.sum((y*z2 - y2*z)*(y**2 + y*y2 + y2**2))
        Iyz_o= (1/24)*np.sum((y*z2 - y2*z)*(2*y*z + y*z2 + y2*z + 2*y2*z2))
        C = (1/abs(A))*np.array([[Iz_o, -Iyz_o], [-Iyz_o, Iy_o]])
    w, V = np.linalg.eigh(C)
    a0, b0 = 2*np.sqrt(max(w[1],0.0)), 2*np.sqrt(max(w[0],0.0))
    A0 = np.pi*a0*b0 if a0>0 and b0>0 else 0.0
    t = np.sqrt(area/max(A0,1e-16))
    a, b = t*a0, t*b0
    th = np.linspace(0, 2*np.pi, n, endpoint=False)
    E0 = np.c_[a*np.cos(th), b*np.sin(th)]
    E  = (E0 @ V.T) + np.array([c_y, c_z])
    return np.vstack([E, E[0]]), (a, b), V

#MAin part
df = pd.read_csv(CSV_FILE)
x_min, x_max = df['Points:0'].min(), df['Points:0'].max()
x_values = np.linspace(x_min, x_max, NUM_SLICES)

rows = []
global_polys = []
local_polys = []
for xv in x_values:
    pts = slice_points(df, xv, TOLERANCE)
    if pts.shape[0] < 3:
        rows.append([xv, 0.0, 0.0, np.nan, np.nan, np.nan, pts.shape[0]])
        continue
    poly = get_boundary(pts)
    if poly is None or poly.shape[0] < 3:
        rows.append([xv, 0.0, 0.0, np.nan, np.nan, np.nan, pts.shape[0]])
        continue
    area, cy, cz = polygon_area_centroid(poly)
    perim = polygon_perimeter(poly)
    Dh = 4.0*area/perim if perim > 0 else np.nan
    rows.append([xv, area, perim, Dh, cy, cz, pts.shape[0]])
    global_polys.append(poly)
    local_polys.append(poly - np.array([cy, cz]))

df_cs = pd.DataFrame(
    rows, columns=['x_value','area','perimeter','Dh','y_centroid','z_centroid','n_points']
)
df_cs.to_csv(OUT_TABLE, index=False)


valid = (df_cs['area'] > 0) & (df_cs['perimeter'] > 0) & np.isfinite(df_cs['Dh'])
mean_area_all   = df_cs['area'].mean()
mean_area_valid = df_cs.loc[valid, 'area'].mean()
Dh_mean         = df_cs.loc[valid, 'Dh'].mean()
Dh_eff          = 4.0 * df_cs.loc[valid, 'area'].sum() / df_cs.loc[valid, 'perimeter'].sum()

# --- Probability map ---
A_mean = float(mean_area_valid)
all_pts = np.vstack(local_polys)
y_min, z_min = all_pts.min(axis=0) - 0.1
y_max, z_max = all_pts.max(axis=0) + 0.1
Lc = np.sqrt(max(A_mean, 1e-9))
pix = PROB_PIX_FRAC * Lc
Ny = int(np.ceil((y_max-y_min)/pix)) + 1
Nz = int(np.ceil((z_max-z_min)/pix)) + 1
grid_y = np.linspace(y_min, y_max, Ny)
grid_z = np.linspace(z_min, z_max, Nz)

acc = np.zeros((Ny, Nz), dtype=float)
for poly in local_polys:
    mask = rasterise_polygon(poly, grid_y, grid_z)
    acc += mask.astype(float)
prob = acc / len(local_polys)

p_star, A_star = find_level_for_area(prob, grid_y, grid_z, A_mean)
rep_contour = contour_at_level(prob, grid_y, grid_z, p_star)

if rep_contour is not None:
    A_rep, cy_rep, cz_rep = polygon_area_centroid(rep_contour)
    centroid_rep = np.array([cy_rep, cz_rep])
    circle = circle_points(centroid_rep, A_rep)
    rectangle = rectangle_points(centroid_rep, A_rep, aspect_ratio=2.0)
    ellipse, (a_ell, b_ell), V_ell = moment_matched_ellipse_points(rep_contour, A_rep)

    plt.figure(figsize=(5,5))
    plt.imshow(
        prob.T, origin='lower',
        extent=[grid_y[0], grid_y[-1], grid_z[0], grid_z[-1]],
        aspect='equal',
        cmap='coolwarm'
    )
    plt.plot(rep_contour[:,0], rep_contour[:,1], color='k', lw=1, label='best geo wall')
    plt.plot(circle[:,0], circle[:,1], lw=1, color='white', label='')
    plt.plot(ellipse[:,1], ellipse[:,0], lw=1, label='')
    plt.plot(rectangle[:,0], rectangle[:,1], lw=1, label='')

    plt.scatter(cy_rep, cz_rep, s=40, color='k', marker='x', label='center centerline')
    plt.legend(loc='upper right', framealpha=0.9)
    plt.tight_layout()
    plt.show()
    plt.savefig(FIG_OUT, dpi=250)
    plt.close()

    np.savetxt(REP_CONTOUR_CSV, rep_contour, delimiter=',', header='y,z', comments='')


print("=== Cross-section & Dh summary (global) ===")
print(f"Mean area (all dunno including zero/invalid slices): {mean_area_all:.6f} m^2")
print(f"Mean area (valid slices only)            : {mean_area_valid:.6f} m^2")
print(f"Arithmetic mean Dh                       : {Dh_mean:.6f} m")
print(f"Effective Dh (4 ΣA / ΣP)                 : {Dh_eff:.6f} m")
print(f"Valid slices counted: {valid.sum()} / {len(df_cs)}")
print(f"Table saved to: {OUT_TABLE}")

if rep_contour is not None:
    print("\n=== Representative cross-section summary (local frame) ===")
    print(f"Target mean area (valid slices)          : {A_mean:.6f} m^2")
    print(f"Iso-probability level (p*) found         : {p_star:.4f}")
    print(f"Area of extracted representative         : {A_rep:.6f} m^2")
    print(f"Centroid of representative [y′,z′]       : ({cy_rep:.6f}, {cz_rep:.6f})")
    print(f"Circle radius                            : {np.sqrt(A_rep/np.pi):.6f} m")
    print(f"Ellipse semi-axes (a,b)                  : ({a_ell:.6f}, {b_ell:.6f}) m")
    print(f"Figure saved to: {FIG_OUT}")
    print(f"Representative contour saved to: {REP_CONTOUR_CSV}")

# ========= CENTRELINE =========
from scipy.interpolate import interp1d
try:
    from scipy.signal import savgol_filter
    _HAS_SAVGOL = True
except Exception:
    _HAS_SAVGOL = False

CENTRELINE_CSV = 'centreline_xyz.csv'
CENTRELINE_VTK = 'centreline_polyline.vtk'

cl = df_cs[['x_value','y_centroid','z_centroid']].copy().rename(
    columns={'x_value':'x','y_centroid':'y','z_centroid':'z'}
)

valid = np.isfinite(cl['y']) & np.isfinite(cl['z'])
xv = cl.loc[valid,'x'].to_numpy()
yv = cl.loc[valid,'y'].to_numpy()
zv = cl.loc[valid,'z'].to_numpy()
fy = interp1d(xv, yv, kind='linear', bounds_error=False, fill_value='extrapolate')
fz = interp1d(xv, zv, kind='linear', bounds_error=False, fill_value='extrapolate')
cl['y'] = fy(cl['x'])
cl['z'] = fz(cl['x'])

#if _HAS_SAVGOL and len(cl) >= 11:
#    win = min(len(cl) // 20 * 2 + 1, len(cl) if len(cl)%2==1 else len(cl)-1)
#    win = max(5, win)
#    try:
#        cl['y'] = savgol_filter(cl['y'].to_numpy(), window_length=win, polyorder=3, mode='interp')
#        cl['z'] = savgol_filter(cl['z'].to_numpy(), window_length=win, polyorder=3, mode='interp')
#    except Exception:
#        pass

cl.to_csv(CENTRELINE_CSV, index=False)

def write_legacy_vtk_polyline(filename, x, y, z):
    n = len(x)
    with open(filename, 'w') as f:
        f.write("# vtk DataFile Version 2.0\ncentreline\nASCII\nDATASET POLYDATA\n")
        f.write(f"POINTS {n} float\n")
        for xi, yi, zi in zip(x, y, z):
            f.write(f"{xi} {yi} {zi}\n")
        f.write(f"LINES 1 {n+1}\n{n} ")
        f.write(" ".join(str(i) for i in range(n)))
        f.write("\n")

write_legacy_vtk_polyline(CENTRELINE_VTK, cl['x'].to_numpy(), cl['y'].to_numpy(), cl['z'].to_numpy())

print(f"\n=== Centreline (global) ===")
print(f"Centreline (x,y,z) saved to: {CENTRELINE_CSV}")
print(f"VTK polyline saved to: {CENTRELINE_VTK}")
# ========= ORIENTED ELLIPSES (SAME DIMENSIONS) =========
ELLIPSES_PARAMS_CSV = "ellipses_params.csv"

ellipse_rows = []

if rep_contour is not None:
    # Semi-axes for ellipse not sure about rotation
    a, b = a_ell, b_ell  

    x_vals = cl['x'].to_numpy()
    y_vals = cl['y'].to_numpy()
    z_vals = cl['z'].to_numpy()

    for i in range(1, len(x_vals)-1):
        xc, yc, zc = x_vals[i], y_vals[i], z_vals[i]

        # tg vect
        dx = x_vals[i+1] - x_vals[i-1]
        dy = y_vals[i+1] - y_vals[i-1]
        dz = z_vals[i+1] - z_vals[i-1]
        t = np.array([dx, dy, dz])
        t /= np.linalg.norm(t)

        # Local basis in (y,z) plane
        tmp = np.array([0, 0, 1]) if abs(t[2]) < 0.9 else np.array([1, 0, 0])
        n1 = np.cross(t, tmp); n1 /= np.linalg.norm(n1)
        n2 = np.cross(t, n1)

        # Orientation angle for basin reference
        theta_angle = np.arctan2(n1[1], n1[0])  

        ellipse_rows.append([xc, yc, zc, a, b, theta_angle])

    df_params = pd.DataFrame(
        ellipse_rows, columns=['x','y','z','a','b','theta']
    )
    df_params.to_csv(ELLIPSES_PARAMS_CSV, index=False)

    print(f"\n=== Global ellipse parameters ===")
    print(f"Parameters saved to: {ELLIPSES_PARAMS_CSV}")

# ========= SURFACE POINT CLOUD ANALYSIS =========

print(f"\n=== Surface Point Cloud Analysis ===")

# Use the original point cloud data from Sorted_Surface_rescaled.csv
# Filter by x-range [0.1, 13.953]
surface_points = df[['Points:0', 'Points:1', 'Points:2']].values
mask = (surface_points[:, 0] >= 0.1) & (surface_points[:, 0] <= 13.953)
points_filtered = surface_points[mask]

if len(points_filtered) == 0:
    print("WARNING: No points found in the x-range [0.1, 13.953]") #just a check for the box of nek
else:

    radii = []
    min_point_info = []
    max_point_info = []
    
    for point in points_filtered:
        x_val = point[0]

        idx = np.argmin(np.abs(cl['x'] - x_val))
        centroid_y = cl.iloc[idx]['y']
        centroid_z = cl.iloc[idx]['z']
        

        radius = np.sqrt((point[1] - centroid_y)**2 + (point[2] - centroid_z)**2)
        radii.append(radius)
    
    radii = np.array(radii)
    

    rmin = np.min(radii)
    rmax = np.max(radii)
    

    min_idx = np.argmin(radii)
    max_idx = np.argmax(radii)
    
    min_point = points_filtered[min_idx]
    max_point = points_filtered[max_idx]
    

    x_min = min_point[0]
    x_max = max_point[0]
    idx_min = np.argmin(np.abs(cl['x'] - x_min))
    idx_max = np.argmin(np.abs(cl['x'] - x_max))
    centroid_min = np.array([cl.iloc[idx_min]['y'], cl.iloc[idx_min]['z']])
    centroid_max = np.array([cl.iloc[idx_max]['y'], cl.iloc[idx_max]['z']])
    

    theta_min = np.arctan2(min_point[2] - centroid_min[1], min_point[1] - centroid_min[0])
    theta_max = np.arctan2(max_point[2] - centroid_max[1], max_point[1] - centroid_max[0])
    
    print(f"Points analyzed in x-range [0.1, 13.953]: {len(points_filtered)}")
    print(f"Min radius = {rmin:.6f}")
    print(f"  at position: x={min_point[0]:.3f}, y={min_point[1]:.3f}, z={min_point[2]:.3f}")
    print(f"  local centroid: y={centroid_min[0]:.3f}, z={centroid_min[1]:.3f}")
    print(f"  theta = {np.rad2deg(theta_min):.2f}°")
    print(f"Max radius = {rmax:.6f}")
    print(f"  at position: x={max_point[0]:.3f}, y={max_point[1]:.3f}, z={max_point[2]:.3f}")
    print(f"  local centroid: y={centroid_max[0]:.3f}, z={centroid_max[1]:.3f}")
    print(f"  theta = {np.rad2deg(theta_max):.2f}°")
    print(f"Radius variation = {rmax - rmin:.6f}")
    print(f"Mean radius = {np.mean(radii):.6f}")
    print(f"Std dev radius = {np.std(radii):.6f}")
    

    x_full_range = [surface_points[:, 0].min(), surface_points[:, 0].max()]
    print(f"Full point cloud x-range: {x_full_range[0]:.3f} to {x_full_range[1]:.3f}")


