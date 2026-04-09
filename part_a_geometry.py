"""
=============================================================================
 PART A — Geometry Reconstruction & Parameterization
 Rotor 67 Blade DXF → DAT Pipeline + Camber/Thickness/Stagger Analysis
=============================================================================
 Responsibilities:
   1. Convert DXF blade sections → clean Selig-format DAT files
   2. Extract camberline, thickness distribution, LE/TE radii, stagger angle
   3. Export geometry params as CSV for Part B (meshing) and Part C (optimization)
   4. Accept optimization feedback (stagger/camber deltas) and regenerate profiles
   5. Generate SALOME-compatible blade geometry files

 Inputs:
   - DXF files (one per spanwise section) in input_folder/
   - (Optional) optimization_best.json from Part C for closed-loop

 Outputs:
   - DAT files:       output/dat/{span_name}.dat
   - Params CSV:      output/geometry_params.csv
   - Design JSON:     output/design_state.json
   - IGES profiles:   output/iges/{span_name}.igs  (for SALOME/Part B)
=============================================================================
"""

import os
import sys
import glob
import json
import numpy as np
from scipy.interpolate import splprep, splev
from scipy.spatial import cKDTree

try:
    import ezdxf
except ImportError:
    ezdxf = None  # Allow import without ezdxf for downstream-only use

# ─────────────────────── ROTOR 67 CONSTANTS (SHARED) ───────────────────────
ROTOR67 = {
    "n_blades":      22,
    "rpm":           16043,
    "tip_radius":    0.257,       # m
    "hub_tip_ratio": 0.375,
    "hub_radius":    0.096375,    # m (0.375 * 0.257)
    "design_PR":     1.63,
    "design_mdot":   33.25,       # kg/s
    "tip_mach_rel":  1.38,
    "gamma":         1.4,
    "Cp":            1005.0,
    "R_air":         287.0,
    "P_atm":         101325.0,
    "T_atm":         288.15,
    "tip_clearance": 0.0005,      # 0.5 mm
    "n_spans":       13,          # control profiles from thesis
    # Nominal span radii from thesis (m)
    "span_radii": [
        0.09700, 0.10500, 0.11500, 0.12650, 0.14000,
        0.15650, 0.17000, 0.18650, 0.20500, 0.22650,
        0.24000, 0.25000, 0.25600,
    ],
}

# ─────────────────────── CONFIG ───────────────────────
N_POINTS       = 300
JUMP_SIGMA     = 3.5
MIN_CURVE_PTS  = 8
SMOOTH_S       = 0.002
OUTPUT_DIR     = "output"


# ===========================================================================
# SECTION 1: DXF EXTRACTION
# ===========================================================================

def sample_entity(entity, n_seg=20):
    """Convert any DXF entity to numpy (N,2) point array."""
    t = entity.dxftype()
    if t == "LINE":
        s, e = entity.dxf.start, entity.dxf.end
        return np.array([[s.x, s.y], [e.x, e.y]])
    elif t == "LWPOLYLINE":
        pts = np.array([(p[0], p[1]) for p in entity.get_points()])
        return pts if len(pts) >= 2 else None
    elif t == "POLYLINE":
        pts = np.array([(v.dxf.location.x, v.dxf.location.y)
                        for v in entity.vertices])
        return pts if len(pts) >= 2 else None
    elif t == "SPLINE":
        try:
            pts = np.array(entity.control_points)[:, :2]
            if len(pts) < 2:
                return None
            t_vals = np.linspace(0, 1, max(n_seg * len(pts), 60))
            tck, _ = splprep([pts[:, 0], pts[:, 1]], s=0,
                             k=min(3, len(pts) - 1))
            x, y = splev(t_vals, tck)
            return np.column_stack([x, y])
        except Exception:
            return None
    elif t == "ARC":
        cx, cy = entity.dxf.center.x, entity.dxf.center.y
        r = entity.dxf.radius
        a1, a2 = np.radians(entity.dxf.start_angle), np.radians(entity.dxf.end_angle)
        if a2 <= a1:
            a2 += 2 * np.pi
        angles = np.linspace(a1, a2, n_seg)
        return np.column_stack([cx + r * np.cos(angles), cy + r * np.sin(angles)])
    elif t == "CIRCLE":
        cx, cy = entity.dxf.center.x, entity.dxf.center.y
        r = entity.dxf.radius
        angles = np.linspace(0, 2 * np.pi, n_seg, endpoint=False)
        return np.column_stack([cx + r * np.cos(angles), cy + r * np.sin(angles)])
    return None


def extract_all_points(dxf_path):
    """Load DXF, return list of (N_i, 2) segment arrays."""
    if ezdxf is None:
        raise ImportError("ezdxf required for DXF processing")
    doc = ezdxf.readfile(dxf_path)
    msp = doc.modelspace()
    segments = []
    for entity in msp:
        pts = sample_entity(entity)
        if pts is not None and len(pts) >= 2:
            segments.append(pts)
    if not segments:
        raise ValueError(f"No geometry in {dxf_path}")
    return segments


# ===========================================================================
# SECTION 2: CHAIN RECONSTRUCTION
# ===========================================================================

def chain_segments(segments, tol=None):
    """Greedy nearest-neighbor chaining of segments. Returns list of chains."""
    all_pts = np.vstack(segments)
    if tol is None:
        tol = np.ptp(all_pts[:, 0]) * 0.01

    chains = [seg.copy() for seg in segments]
    merged = True
    while merged:
        merged = False
        used = [False] * len(chains)
        new_chains = []
        for i in range(len(chains)):
            if used[i]:
                continue
            current = chains[i]
            used[i] = True
            extended = True
            while extended:
                extended = False
                tail = current[-1]
                best_j, best_d, best_flip = -1, np.inf, False
                for j, ch in enumerate(chains):
                    if used[j]:
                        continue
                    d_head = np.linalg.norm(ch[0] - tail)
                    d_tail = np.linalg.norm(ch[-1] - tail)
                    if d_head < best_d:
                        best_d, best_j, best_flip = d_head, j, False
                    if d_tail < best_d:
                        best_d, best_j, best_flip = d_tail, j, True
                if best_j >= 0 and best_d < tol:
                    seg = chains[best_j][::-1] if best_flip else chains[best_j]
                    skip = int(np.searchsorted(
                        np.cumsum(np.linalg.norm(np.diff(seg, axis=0), axis=1)),
                        tol))
                    current = np.vstack([current, seg[skip + 1:]])
                    used[best_j] = True
                    extended = True
                    merged = True
            new_chains.append(current)
        chains = new_chains
    chains.sort(key=lambda c: len(c), reverse=True)
    return chains


def remove_jumps(pts, sigma=JUMP_SIGMA):
    """Remove discontinuity-causing points (outlier gap filter)."""
    if len(pts) < 4:
        return pts
    dists = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    threshold = np.mean(dists) + sigma * np.std(dists)
    keep = np.ones(len(pts), dtype=bool)
    for i, d in enumerate(dists):
        if d > threshold:
            keep[i + 1] = False
    return pts[keep]


# ===========================================================================
# SECTION 3: AIRFOIL GEOMETRY ANALYSIS
# ===========================================================================

def find_le_te(pts):
    """LE = max curvature in leftmost 15%; TE = mean of 2 rightmost points."""
    x = pts[:, 0]
    right_idx = np.argsort(x)[-2:]
    te = pts[right_idx].mean(axis=0)
    le_approx_idx = np.argmin(x)
    chord = te[0] - pts[le_approx_idx, 0]
    window = x < (pts[le_approx_idx, 0] + 0.15 * chord)
    candidate_pts = pts[window]
    if len(candidate_pts) < 5:
        return pts[le_approx_idx], te
    dx = np.gradient(candidate_pts[:, 0])
    dy = np.gradient(candidate_pts[:, 1])
    ddx, ddy = np.gradient(dx), np.gradient(dy)
    denom = np.maximum((dx**2 + dy**2)**1.5, 1e-12)
    kappa = np.abs(ddx * dy - dx * ddy) / denom
    le = candidate_pts[np.argmax(kappa)]
    return le, te


def split_upper_lower(pts, le, te):
    """Split closed airfoil loop into upper (suction) / lower (pressure) arcs."""
    le_idx = np.argmin(np.linalg.norm(pts - le, axis=1))
    te_idx = np.argmin(np.linalg.norm(pts - te, axis=1))
    if te_idx > le_idx:
        arc1 = pts[le_idx:te_idx + 1]
        arc2 = np.vstack([pts[te_idx:], pts[:le_idx + 1]])
    else:
        arc1 = pts[te_idx:le_idx + 1]
        arc2 = np.vstack([pts[le_idx:], pts[:te_idx + 1]])
    if np.mean(arc1[:, 1]) >= np.mean(arc2[:, 1]):
        upper, lower = arc1, arc2
    else:
        upper, lower = arc2, arc1
    if upper[0, 0] < upper[-1, 0]:
        upper = upper[::-1]
    if lower[0, 0] > lower[-1, 0]:
        lower = lower[::-1]
    return upper, lower


def normalize(pts, le, te):
    """Translate LE→origin, rotate TE→(1,0), scale by chord."""
    chord_vec = te - le
    chord_len = np.linalg.norm(chord_vec)
    if chord_len < 1e-12:
        raise ValueError("LE/TE coincide")
    angle = -np.arctan2(chord_vec[1], chord_vec[0])
    rot = np.array([[np.cos(angle), -np.sin(angle)],
                    [np.sin(angle),  np.cos(angle)]])
    return (pts - le) @ rot.T / chord_len


def resample_arc(pts, n):
    """Arc-length cubic spline resampling."""
    dists = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    mask = np.hstack([[True], dists > 1e-10])
    pts = pts[mask]
    if len(pts) < 4:
        raise ValueError("Degenerate curve after dedup")
    k = min(3, len(pts) - 1)
    tck, _ = splprep([pts[:, 0], pts[:, 1]], s=SMOOTH_S, k=k)
    x, y = splev(np.linspace(0, 1, n), tck)
    return np.column_stack([x, y])


# ===========================================================================
# SECTION 4: CAMBERLINE / THICKNESS / STAGGER EXTRACTION
# ===========================================================================

def compute_camberline(upper_n, lower_n):
    """
    Camberline = midpoint between upper and lower surfaces at matching x.
    Returns (N, 2) camber points and thickness array.
    """
    x_upper = upper_n[:, 0]
    x_lower = lower_n[:, 0]
    # Resample both to common x distribution
    x_common = np.linspace(0, 1, 200)
    y_upper_interp = np.interp(x_common, np.sort(x_upper),
                               upper_n[np.argsort(x_upper), 1])
    y_lower_interp = np.interp(x_common, np.sort(x_lower),
                               lower_n[np.argsort(x_lower), 1])
    y_camber = 0.5 * (y_upper_interp + y_lower_interp)
    thickness = np.abs(y_upper_interp - y_lower_interp)
    camber_pts = np.column_stack([x_common, y_camber])
    return camber_pts, thickness, x_common


def compute_stagger_angle(camber_pts):
    """Stagger = angle of chord line (LE→TE) relative to axial direction."""
    le = camber_pts[0]
    te = camber_pts[-1]
    dx = te[0] - le[0]
    dy = te[1] - le[1]
    return np.degrees(np.arctan2(dy, dx))


def compute_metal_angles(camber_pts):
    """Inlet/outlet metal angles from camberline tangent at LE/TE."""
    dx = np.gradient(camber_pts[:, 0])
    dy = np.gradient(camber_pts[:, 1])
    angles = np.degrees(np.arctan2(dy, dx))
    beta_in = angles[0]
    beta_out = angles[-1]
    return beta_in, beta_out


def compute_le_te_radius(upper_n, lower_n):
    """Approximate LE/TE radius from local curvature."""
    def _local_radius(pts, n_pts=10):
        sub = pts[:n_pts] if len(pts) >= n_pts else pts
        if len(sub) < 4:
            return 0.0
        dx = np.gradient(sub[:, 0])
        dy = np.gradient(sub[:, 1])
        ddx, ddy = np.gradient(dx), np.gradient(dy)
        denom = np.maximum((dx**2 + dy**2)**1.5, 1e-15)
        kappa = np.abs(ddx * dy - dx * ddy) / denom
        max_k = np.max(kappa)
        return 1.0 / max_k if max_k > 1e-10 else 0.0

    # LE: near x=0; for upper, points go TE→LE so LE is at end
    r_le_u = _local_radius(upper_n[::-1], 15)
    r_le_l = _local_radius(lower_n, 15)
    r_le = 0.5 * (r_le_u + r_le_l)

    # TE: near x=1; upper starts at TE, lower ends at TE
    r_te_u = _local_radius(upper_n, 15)
    r_te_l = _local_radius(lower_n[::-1], 15)
    r_te = 0.5 * (r_te_u + r_te_l)
    return r_le, r_te


def extract_geometry_params(upper_n, lower_n, span_radius=None, span_idx=None):
    """
    Full geometry parameter extraction for one airfoil section.
    Returns dict with all params needed by Part B and Part C.
    """
    camber_pts, thickness, x_common = compute_camberline(upper_n, lower_n)
    stagger = compute_stagger_angle(camber_pts)
    beta_in, beta_out = compute_metal_angles(camber_pts)
    r_le, r_te = compute_le_te_radius(upper_n, lower_n)
    max_thickness = float(np.max(thickness))
    max_thickness_x = float(x_common[np.argmax(thickness)])
    max_camber = float(np.max(np.abs(camber_pts[:, 1])))

    return {
        "span_idx":       span_idx,
        "span_radius":    span_radius,
        "stagger_deg":    round(stagger, 4),
        "beta_in_deg":    round(beta_in, 4),
        "beta_out_deg":   round(beta_out, 4),
        "max_thickness":  round(max_thickness, 6),
        "max_thickness_x": round(max_thickness_x, 4),
        "max_camber":     round(max_camber, 6),
        "r_le":           round(r_le, 6),
        "r_te":           round(r_te, 6),
        "chord_normalized": 1.0,
    }


# ===========================================================================
# SECTION 5: OPTIMIZATION FEEDBACK (Part C → Part A)
# ===========================================================================

def apply_optimization_feedback(upper_n, lower_n, delta_stagger_deg=0.0,
                                camber_factor=1.0):
    """
    Apply stagger rotation and camber scaling to a normalized profile.
    Used in closed-loop: Part C best_params → Part A re-generation.

    Parameters
    ----------
    delta_stagger_deg : float  — stagger offset in degrees
    camber_factor     : float  — y-scaling (1.0 = no change)

    Returns
    -------
    upper_mod, lower_mod : modified (N,2) arrays, still normalized
    """
    # 1. Scale camber (y-coordinate)
    upper_mod = upper_n.copy()
    lower_mod = lower_n.copy()
    upper_mod[:, 1] *= camber_factor
    lower_mod[:, 1] *= camber_factor

    # 2. Rotate by delta_stagger about LE (0,0)
    theta = np.radians(delta_stagger_deg)
    rot = np.array([[np.cos(theta), -np.sin(theta)],
                    [np.sin(theta),  np.cos(theta)]])
    upper_mod = upper_mod @ rot.T
    lower_mod = lower_mod @ rot.T

    return upper_mod, lower_mod


def load_optimization_feedback(json_path):
    """
    Read optimization_best.json from Part C.
    Returns dict: {gamma_hub, gamma_mid, gamma_tip, camber}
    """
    if not os.path.exists(json_path):
        return None
    with open(json_path) as f:
        data = json.load(f)
    return data.get("best_params", None)


def interpolate_stagger_delta(span_radius, r_hub, r_tip, gamma_hub,
                              gamma_mid, gamma_tip):
    """
    Piecewise-linear interpolation of stagger delta for a given span radius.
    Matches Part C's apply_stagger() convention.
    """
    r_norm = (span_radius - r_hub) / (r_tip - r_hub)
    r_norm = np.clip(r_norm, 0.0, 1.0)
    if r_norm <= 0.5:
        return gamma_hub + (gamma_mid - gamma_hub) * (r_norm / 0.5)
    else:
        return gamma_mid + (gamma_tip - gamma_mid) * ((r_norm - 0.5) / 0.5)


# ===========================================================================
# SECTION 6: FILE I/O (DAT, CSV, JSON)
# ===========================================================================

def write_dat(pts, name, out_dir):
    """Write Selig-format DAT file."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name + ".dat")
    with open(path, "w") as f:
        f.write(f"{name}\n")
        for x, y in pts:
            f.write(f" {x:.6f}  {y:.6f}\n")
    return path


def write_geometry_csv(params_list, out_dir):
    """Write geometry_params.csv for Part B and Part C."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "geometry_params.csv")
    import csv
    if not params_list:
        return path
    keys = params_list[0].keys()
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(params_list)
    return path


def write_design_state(params_list, feedback, out_dir):
    """Write design_state.json — full state for reproducibility."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "design_state.json")
    state = {
        "rotor67": ROTOR67,
        "profiles": params_list,
        "optimization_feedback": feedback,
        "n_profiles": len(params_list),
    }
    # Convert numpy types for JSON serialization
    def convert(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    with open(path, "w") as f:
        json.dump(state, f, indent=2, default=convert)
    return path


# ===========================================================================
# SECTION 7: FULL DXF PROCESSING PIPELINE
# ===========================================================================

def process_single_dxf(dxf_path, span_idx=None, span_radius=None,
                       delta_stagger=0.0, camber_factor=1.0):
    """
    Full pipeline for one DXF file.
    Returns: (airfoil_pts, upper_n, lower_n, geometry_params)
    """
    segments = extract_all_points(dxf_path)

    # Filter junk
    all_flat = np.vstack(segments)
    chord_est = np.ptp(all_flat[:, 0])
    min_len = chord_est * 0.005
    segments = [s for s in segments
                if np.sum(np.linalg.norm(np.diff(s, axis=0), axis=1)) > min_len
                and len(s) >= 3]
    if not segments:
        raise ValueError("All segments filtered as junk")

    # Chain
    chains = chain_segments(segments, tol=chord_est * 0.015)
    total_arc = sum(np.sum(np.linalg.norm(np.diff(c, axis=0), axis=1))
                    for c in chains)
    good = [c for c in chains
            if np.sum(np.linalg.norm(np.diff(c, axis=0), axis=1)) > 0.05 * total_arc
            and len(c) >= MIN_CURVE_PTS]
    if not good:
        good = chains[:1]
    if len(good) == 1:
        merged = good[0]
    else:
        sub = chain_segments(good, tol=chord_est * 0.03)
        merged = sub[0]

    merged = remove_jumps(merged)
    if len(merged) < MIN_CURVE_PTS:
        raise ValueError("Insufficient points after cleaning")

    le, te = find_le_te(merged)
    if np.linalg.norm(merged[0] - merged[-1]) > chord_est * 0.02:
        merged = np.vstack([merged, merged[0]])

    upper, lower = split_upper_lower(merged, le, te)
    n_half = N_POINTS // 2
    upper_r = resample_arc(upper, n_half)
    lower_r = resample_arc(lower, n_half)
    upper_n = normalize(upper_r, le, te)
    lower_n = normalize(lower_r, le, te)

    if np.mean(upper_n[:, 1]) < 0:
        upper_n[:, 1] *= -1
        lower_n[:, 1] *= -1

    # Apply optimization feedback if provided
    if abs(delta_stagger) > 1e-6 or abs(camber_factor - 1.0) > 1e-6:
        upper_n, lower_n = apply_optimization_feedback(
            upper_n, lower_n, delta_stagger, camber_factor)

    # Fix endpoints
    upper_n[0] = [1.0, 0.0]
    upper_n[-1] = [0.0, 0.0]
    lower_n[0] = [0.0, 0.0]
    lower_n[-1] = [1.0, 0.0]

    airfoil = np.vstack([upper_n, lower_n[1:]])
    params = extract_geometry_params(upper_n, lower_n, span_radius, span_idx)

    return airfoil, upper_n, lower_n, params


# ===========================================================================
# SECTION 8: BATCH PROCESSING (ENTRY POINT)
# ===========================================================================

def run_part_a(input_folder, opt_feedback_path=None):
    """
    Main entry point for Part A.

    Parameters
    ----------
    input_folder : str — folder containing *.dxf files
    opt_feedback_path : str — path to optimization_best.json (optional)

    Returns
    -------
    dict with keys: dat_dir, params_csv, design_json, params_list
    """
    dxf_files = sorted(
        glob.glob(os.path.join(input_folder, "*.dxf")) +
        glob.glob(os.path.join(input_folder, "*.DXF"))
    )
    if not dxf_files:
        print(f"[Part A] No DXF files in {input_folder}")
        return None

    # Load optimization feedback if available
    feedback = None
    if opt_feedback_path and os.path.exists(opt_feedback_path):
        feedback = load_optimization_feedback(opt_feedback_path)
        print(f"[Part A] Loaded optimization feedback: {feedback}")

    out_base = os.path.join(input_folder, OUTPUT_DIR)
    dat_dir = os.path.join(out_base, "dat")
    os.makedirs(dat_dir, exist_ok=True)

    params_list = []
    r_hub = ROTOR67["hub_radius"]
    r_tip = ROTOR67["tip_radius"]

    for i, dxf_path in enumerate(dxf_files):
        name = os.path.splitext(os.path.basename(dxf_path))[0]
        span_r = ROTOR67["span_radii"][i] if i < len(ROTOR67["span_radii"]) else None

        # Compute per-section stagger/camber delta from optimization
        d_stagger = 0.0
        c_factor = 1.0
        if feedback and span_r is not None:
            d_stagger = interpolate_stagger_delta(
                span_r, r_hub, r_tip,
                feedback.get("gamma_hub", 0),
                feedback.get("gamma_mid", 0),
                feedback.get("gamma_tip", 0))
            c_factor = feedback.get("camber", 1.0)

        print(f"[Part A] {name} (span {i})", end=" ... ")
        try:
            airfoil, upper_n, lower_n, params = process_single_dxf(
                dxf_path, span_idx=i, span_radius=span_r,
                delta_stagger=d_stagger, camber_factor=c_factor)
            write_dat(airfoil, name, dat_dir)
            params_list.append(params)
            print(f"OK ({len(airfoil)} pts, stagger={params['stagger_deg']:.1f}°)")
        except Exception as e:
            print(f"FAILED: {e}")

    # Export geometry params
    csv_path = write_geometry_csv(params_list, out_base)
    json_path = write_design_state(params_list, feedback, out_base)

    print(f"\n[Part A] Complete: {len(params_list)} profiles processed")
    print(f"  DAT files:  {dat_dir}")
    print(f"  Params CSV: {csv_path}")
    print(f"  State JSON: {json_path}")

    return {
        "dat_dir":      dat_dir,
        "params_csv":   csv_path,
        "design_json":  json_path,
        "params_list":  params_list,
        "out_base":     out_base,
    }


# ===========================================================================
# CLI
# ===========================================================================

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python part_a_geometry.py <dxf_folder> [optimization_best.json]")
        sys.exit(1)
    folder = sys.argv[1]
    opt_path = sys.argv[2] if len(sys.argv) > 2 else None
    run_part_a(folder, opt_path)
