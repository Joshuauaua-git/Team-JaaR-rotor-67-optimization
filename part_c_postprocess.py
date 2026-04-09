"""
=============================================================================
 PART C — CFD Post-Processing + Physics Analysis + Optimization
 VTK ingestion → field computation → metrics → spanwise → loss → optimization
=============================================================================
 Responsibilities:
   1. Load VTK results from Part B (uniform + BLI)
   2. Compute derived aero quantities (V, Mach, Tt, Pt, entropy)
   3. Overall performance metrics (PR, η_tt)
   4. 20-bin spanwise radial profiles
   5. Loss analysis (entropy, shock detection, incidence proxy)
   6. 81-case stagger+camber optimization sweep
   7. Export optimization_best.json for Part A feedback loop

 Inputs (from Part B):
   - results/uniform/uniform.vtk
   - results/bli/bli.vtk

 Outputs:
   - outputs/uniform/  → processed CSV, metrics JSON, spanwise CSV, loss CSV
   - outputs/bli/      → same
   - outputs/optimization/ → results CSV, best JSON
=============================================================================
"""

import os
import sys
import json
import itertools
import numpy as np
import pandas as pd

# ─────────────────────── CONSTANTS ───────────────────────
GAMMA = 1.4
CP    = 1005.0       # J/(kg·K)
R_AIR = 287.0        # J/(kg·K)
N_BINS = 20

# VTK field name aliases
FIELD_MAP = {
    "pressure":    ["Pressure", "P", "p", "pressure"],
    "velocity":    ["Velocity", "U", "velocity", "Vel"],
    "density":     ["Density", "rho", "Rho", "density"],
    "temperature": ["Temperature", "T", "temperature"],
    "mach":        ["Mach", "MachNumber", "mach", "Ma"],
}


# ===========================================================================
# SECTION 1: VTK LOADING (loader.py consolidated)
# ===========================================================================

def _try_pyvista(path):
    import pyvista as pv
    mesh = pv.read(path)
    pts = np.array(mesh.points)
    raw = {}
    for key, candidates in FIELD_MAP.items():
        for c in candidates:
            if c in mesh.point_data:
                raw[key] = np.array(mesh.point_data[c])
                break
    return {"points": pts, "fields": raw, "n_points": pts.shape[0]}


def _parse_vtk_legacy(path):
    """Minimal legacy ASCII VTK parser."""
    with open(path, "rb") as fh:
        text = fh.read().decode("utf-8", errors="replace")
    lines = text.splitlines()
    pts = np.empty((0, 3))
    fields_raw = {}
    i, n_pts = 0, 0
    while i < len(lines):
        ln = lines[i].strip()
        if ln.upper().startswith("POINTS"):
            n_pts = int(ln.split()[1])
            i += 1
            vals = []
            while len(vals) < n_pts * 3:
                vals.extend(lines[i].split())
                i += 1
            pts = np.array(vals, dtype=float).reshape(n_pts, 3)
        elif ln.upper().startswith("SCALARS") or ln.upper().startswith("VECTORS"):
            kind = "scalar" if ln.upper().startswith("SCALARS") else "vector"
            name = ln.split()[1]
            i += 1
            if kind == "scalar" and i < len(lines) and \
               lines[i].strip().upper().startswith("LOOKUP"):
                i += 1
            n_comp = 1 if kind == "scalar" else 3
            vals = []
            while len(vals) < n_pts * n_comp and i < len(lines):
                vals.extend(lines[i].split())
                i += 1
            arr = np.array(vals[:n_pts * n_comp], dtype=float)
            fields_raw[name] = arr.reshape(n_pts, n_comp) if n_comp > 1 else arr
        else:
            i += 1
    raw = {}
    for key, candidates in FIELD_MAP.items():
        for c in candidates:
            if c in fields_raw:
                raw[key] = fields_raw[c]
                break
    return {"points": pts, "fields": raw, "n_points": n_pts}


def _synthetic_data(label):
    """Synthetic Rotor67-like data for pipeline testing when VTK absent."""
    np.random.seed(0 if label == "uniform" else 1)
    n = 5000
    x = np.random.uniform(-0.05, 0.15, n)
    r = np.random.uniform(0.096, 0.257, n)
    theta = np.random.uniform(0, 2 * np.pi, n)
    y, z = r * np.cos(theta), r * np.sin(theta)
    pts = np.column_stack([x, y, z])

    x_norm = (x - x.min()) / (x.max() - x.min() + 1e-10)
    P = 101325.0 * (1.0 + 1.2 * x_norm)
    T = 288.15 * (1.0 + 0.25 * x_norm)

    Vx = 152.0 + 20 * x_norm + np.random.normal(0, 2, n)
    Vy = 12.0 + np.random.normal(0, 1, n)
    Vz = 5.0 + np.random.normal(0, 1, n)

    if label == "bli":
        r_norm = (r - r.min()) / (r.max() - r.min() + 1e-10)
        P *= (0.85 + 0.15 * r_norm)
        T *= (0.92 + 0.08 * r_norm)

    velocity = np.column_stack([Vx, Vy, Vz])
    V = np.linalg.norm(velocity, axis=1)
    a = np.sqrt(GAMMA * R_AIR * T)

    fields = {
        "pressure": P, "velocity": velocity,
        "density": P / (R_AIR * T), "temperature": T,
        "mach": V / a,
    }
    return {"points": pts, "fields": fields, "n_points": n, "synthetic": True}


def load_vtk(path, label="unknown"):
    """Load VTK with cascading fallbacks: pyvista → legacy → synthetic."""
    if not os.path.exists(path):
        print(f"[loader] {path} not found — synthetic data for '{label}'")
        d = _synthetic_data(label)
        d["label"] = label
        return d
    try:
        d = _try_pyvista(path)
        d["label"] = label
        print(f"[loader] pyvista: {path} ({d['n_points']} pts)")
        return d
    except Exception:
        pass
    try:
        d = _parse_vtk_legacy(path)
        d["label"] = label
        print(f"[loader] legacy: {path} ({d['n_points']} pts)")
        return d
    except Exception as e:
        print(f"[loader] parse failed ({e}) — synthetic for '{label}'")
        d = _synthetic_data(label)
        d["label"] = label
        return d


# ===========================================================================
# SECTION 2: FIELD EXTRACTION (extractor.py consolidated)
# ===========================================================================

def extract_fields(data):
    """Extract standardised arrays. Raises if P or T missing."""
    pts, f = data["points"], data["fields"]
    label = data.get("label", "?")
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]

    P   = f.get("pressure")
    rho = f.get("density")
    T   = f.get("temperature")
    vel = f.get("velocity")
    mach_raw = f.get("mach")

    Vx = Vy = Vz = V_mag = None
    if vel is not None:
        vel = np.array(vel, dtype=np.float64)
        if vel.ndim == 2 and vel.shape[1] >= 3:
            Vx, Vy, Vz = vel[:, 0], vel[:, 1], vel[:, 2]
            V_mag = np.linalg.norm(vel[:, :3], axis=1)
        else:
            V_mag = vel.ravel()

    if P is not None: P = np.asarray(P, dtype=np.float64).ravel()
    if rho is not None: rho = np.asarray(rho, dtype=np.float64).ravel()
    if T is not None: T = np.asarray(T, dtype=np.float64).ravel()
    if mach_raw is not None: mach_raw = np.asarray(mach_raw, dtype=np.float64).ravel()

    missing = [k for k, v in {"pressure": P, "temperature": T}.items() if v is None]
    if missing:
        raise ValueError(f"[extractor:{label}] Missing: {missing}")

    return {"x": x, "y": y, "z": z, "P": P, "rho": rho, "T": T,
            "Vx": Vx, "Vy": Vy, "Vz": Vz, "V_mag": V_mag,
            "mach_raw": mach_raw, "n": len(x), "label": label}


# ===========================================================================
# SECTION 3: PHYSICS (physics.py consolidated)
# ===========================================================================

def compute_all_physics(ext):
    """Compute V, Mach, Tt, Pt, ρ from extracted fields."""
    out = dict(ext)

    # Velocity
    if ext["Vx"] is not None:
        V = np.sqrt(ext["Vx"]**2 + ext["Vy"]**2 + ext["Vz"]**2)
    elif ext["V_mag"] is not None:
        V = ext["V_mag"].copy()
    else:
        V = None
    out["V"] = V

    # Mach
    if ext["mach_raw"] is not None:
        M = ext["mach_raw"].copy()
    elif V is not None and ext["T"] is not None:
        a = np.sqrt(GAMMA * R_AIR * np.maximum(ext["T"], 1.0))
        M = V / a
    else:
        M = None
    out["Mach"] = M

    # Total temperature: Tt = T + V²/(2Cp)
    out["Tt"] = ext["T"] + V**2 / (2.0 * CP) if (ext["T"] is not None and V is not None) else None

    # Total pressure: Pt = P*(1 + (γ-1)/2*M²)^(γ/(γ-1))
    if ext["P"] is not None and M is not None:
        exp = GAMMA / (GAMMA - 1.0)
        out["Pt"] = ext["P"] * (1.0 + (GAMMA - 1.0) / 2.0 * M**2) ** exp
    else:
        out["Pt"] = None

    # Density fallback
    if ext["rho"] is None and ext["P"] is not None and ext["T"] is not None:
        out["rho"] = ext["P"] / (R_AIR * np.maximum(ext["T"], 1.0))

    return out


# ===========================================================================
# SECTION 4: DATAFRAME ASSEMBLY (processor.py consolidated)
# ===========================================================================

def build_dataframe(phys):
    """Build flat DataFrame: x,y,z,P,rho,T,Vx,Vy,Vz,V,Mach,Tt,Pt,label."""
    n = phys["n"]
    def _col(key):
        arr = phys.get(key)
        return np.asarray(arr, dtype=np.float64).ravel() if arr is not None else np.full(n, np.nan)

    df = pd.DataFrame({
        "x": _col("x"), "y": _col("y"), "z": _col("z"),
        "P": _col("P"), "rho": _col("rho"), "T": _col("T"),
        "Vx": _col("Vx"), "Vy": _col("Vy"), "Vz": _col("Vz"),
        "V": _col("V"), "Mach": _col("Mach"),
        "Tt": _col("Tt"), "Pt": _col("Pt"),
    })
    df["label"] = phys.get("label", "unknown")
    return df


def get_inlet_outlet(df, inlet_pct=0.01, outlet_pct=0.01):
    """Slice inlet/outlet by x-position margins."""
    xmin, xmax = df["x"].min(), df["x"].max()
    dx = xmax - xmin
    return (df[df["x"] < xmin + inlet_pct * dx].copy(),
            df[df["x"] > xmax - outlet_pct * dx].copy())


# ===========================================================================
# SECTION 5: METRICS (metrics.py consolidated)
# ===========================================================================

def _mass_avg(df, col):
    """Mass-flow-weighted average: w = ρ·|Vx|."""
    rho = df["rho"].values
    vax = df["Vx"].values if "Vx" in df else df["V"].values
    w = rho * np.abs(vax)
    mask = ~np.isnan(w) & ~np.isnan(df[col].values) & (w > 0)
    if mask.sum() == 0:
        return float(df[col].mean())
    return float(np.average(df[col].values[mask], weights=w[mask]))


def compute_metrics(df_in, df_out):
    """PR, η_tt from inlet/outlet DataFrames."""
    Pt_in  = _mass_avg(df_in,  "Pt")
    Pt_out = _mass_avg(df_out, "Pt")
    Tt_in  = _mass_avg(df_in,  "Tt")
    Tt_out = _mass_avg(df_out, "Tt")

    PR = Pt_out / Pt_in if Pt_in > 0 else np.nan
    exp = (GAMMA - 1.0) / GAMMA
    denom = (Tt_out / Tt_in) - 1.0 if Tt_in > 0 else np.nan
    eta = (PR**exp - 1.0) / denom if abs(denom) > 1e-10 else np.nan

    return {
        "Pt_in": round(Pt_in, 4), "Pt_out": round(Pt_out, 4),
        "Tt_in": round(Tt_in, 4), "Tt_out": round(Tt_out, 4),
        "PR": round(float(PR), 6), "eta_tt": round(float(eta), 6),
    }


# ===========================================================================
# SECTION 6: SPANWISE ANALYSIS (spanwise.py consolidated)
# ===========================================================================

def compute_spanwise(df_in, df_out, n_bins=N_BINS):
    """20-bin radial profiles of PR and η_tt."""
    for df in (df_in, df_out):
        df["r"] = np.sqrt(df["y"]**2 + df["z"]**2)

    r_all = pd.concat([df_in["r"], df_out["r"]])
    r_min, r_max = r_all.min(), r_all.max()
    dr = max(r_max - r_min, 1e-10)
    for df in (df_in, df_out):
        df["r_norm"] = (df["r"] - r_min) / dr

    edges = np.linspace(0, 1, n_bins + 1)
    exp = (GAMMA - 1.0) / GAMMA
    rows = []

    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        bin_in  = df_in[(df_in["r_norm"] >= lo) & (df_in["r_norm"] < hi)]
        bin_out = df_out[(df_out["r_norm"] >= lo) & (df_out["r_norm"] < hi)]

        if len(bin_in) == 0 or len(bin_out) == 0:
            rows.append({"r_norm_mid": round(0.5*(lo+hi), 4),
                         "Pt_in": np.nan, "Pt_out": np.nan,
                         "Tt_in": np.nan, "Tt_out": np.nan,
                         "PR": np.nan, "eta_tt": np.nan})
            continue

        def _bavg(sub, col):
            w = sub["rho"].values * np.abs(sub["Vx"].values)
            m = ~np.isnan(w) & ~np.isnan(sub[col].values) & (w > 0)
            return float(np.average(sub[col].values[m], weights=w[m])) if m.sum() > 0 else float(sub[col].mean())

        Pt_i, Pt_o = _bavg(bin_in, "Pt"), _bavg(bin_out, "Pt")
        Tt_i, Tt_o = _bavg(bin_in, "Tt"), _bavg(bin_out, "Tt")
        PR = Pt_o / Pt_i if Pt_i > 0 else np.nan
        denom = (Tt_o / Tt_i) - 1.0 if Tt_i > 0 else np.nan
        eta = (PR**exp - 1.0) / denom if (not np.isnan(PR) and abs(denom) > 1e-10) else np.nan

        rows.append({"r_norm_mid": round(0.5*(lo+hi), 4),
                      "Pt_in": round(Pt_i, 4), "Pt_out": round(Pt_o, 4),
                      "Tt_in": round(Tt_i, 4), "Tt_out": round(Tt_o, 4),
                      "PR": round(float(PR), 6), "eta_tt": round(float(eta), 6)})
    return pd.DataFrame(rows)


# ===========================================================================
# SECTION 7: LOSS ANALYSIS (loss.py consolidated)
# ===========================================================================

def compute_entropy(df, T_ref, P_ref):
    T = np.maximum(df["T"].values, 1.0)
    P = np.maximum(df["P"].values, 1.0)
    return CP * np.log(T / T_ref) - R_AIR * np.log(P / P_ref)


def detect_shocks(df):
    order = np.argsort(df["x"].values)
    x_s, P_s, M_s = df["x"].values[order], df["P"].values[order], df["Mach"].values[order]
    dx = np.where(np.abs(np.gradient(x_s)) < 1e-12, 1e-12, np.gradient(x_s))
    dPdx = np.gradient(P_s) / dx
    dMdx = np.gradient(M_s) / dx
    shock = np.where(dMdx < 0, dPdx * (-dMdx), 0.0)
    result = np.empty_like(shock)
    result[order] = np.maximum(shock, 0.0)
    return result


def compute_loss_profile(df, df_in, n_bins=N_BINS):
    T_ref, P_ref = float(df_in["T"].mean()), float(df_in["P"].mean())
    df = df.copy()
    df["ds"] = compute_entropy(df, T_ref, P_ref)
    df["shock"] = detect_shocks(df)
    df["r"] = np.sqrt(df["y"]**2 + df["z"]**2)
    df_in = df_in.copy()
    df_in["r"] = np.sqrt(df_in["y"]**2 + df_in["z"]**2)

    r_min, r_max = df["r"].min(), df["r"].max()
    dr = max(r_max - r_min, 1e-10)
    df["r_norm"] = (df["r"] - r_min) / dr
    df_in["r_norm"] = (df_in["r"] - r_min) / dr

    edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        sub    = df[(df["r_norm"] >= lo) & (df["r_norm"] < hi)]
        sub_in = df_in[(df_in["r_norm"] >= lo) & (df_in["r_norm"] < hi)]
        ds  = float(sub["ds"].mean()) if len(sub) > 0 else np.nan
        sh  = float(sub["shock"].mean()) if len(sub) > 0 else np.nan
        inc = float(np.std(sub_in["V"].dropna())) if len(sub_in) > 0 else np.nan
        rows.append({"span_bin": round(0.5*(lo+hi), 4),
                      "entropy_ds": round(ds, 6) if not np.isnan(ds) else np.nan,
                      "shock_str": round(sh, 6) if not np.isnan(sh) else np.nan,
                      "incidence": round(inc, 6) if not np.isnan(inc) else np.nan})
    return pd.DataFrame(rows)


# ===========================================================================
# SECTION 8: OPTIMIZATION (optimization.py consolidated)
# ===========================================================================

STAGGER_LEVELS = [-3.0, 0.0, 3.0]
CAMBER_LEVELS  = [0.95, 1.0, 1.05]


def apply_stagger(df, gamma_hub, gamma_mid, gamma_tip):
    df = df.copy()
    r = np.sqrt(df["y"].values**2 + df["z"].values**2)
    r_min, r_max = r.min(), r.max()
    r_norm = (r - r_min) / max(r_max - r_min, 1e-10)
    dg = np.where(r_norm <= 0.5,
                  gamma_hub + (gamma_mid - gamma_hub) * (r_norm / 0.5),
                  gamma_mid + (gamma_tip - gamma_mid) * ((r_norm - 0.5) / 0.5))
    chord_proxy = df["x"].max() - df["x"].min()
    df["y"] = df["y"].values + np.tan(np.radians(dg)) * chord_proxy
    return df


def evaluate(params, df_in, df_out):
    """
    Heuristic performance evaluator (placeholder for CFD-in-the-loop).
    In production: call Part B → re-run SU2 → re-process VTK → return η.
    """
    gh, gm, gt = params["gamma_hub"], params["gamma_mid"], params["gamma_tip"]
    cam = params["camber"]

    df_out_m = apply_stagger(df_out, gh, gm, gt)
    df_in_m  = apply_stagger(df_in, gh, gm, gt)
    df_out_m["y"] *= cam
    df_in_m["y"]  *= cam

    stagger_mean = (gh + gm + gt) / 3.0
    camber_delta = cam - 1.0

    Pt_in  = df_in_m["Pt"].mean()
    Pt_out = df_out_m["Pt"].mean()
    Tt_in  = df_in_m["Tt"].mean()
    Tt_out = df_out_m["Tt"].mean()

    PR = (Pt_out / Pt_in) if Pt_in > 0 else 1.0
    PR_mod = PR * (1.0 - 0.002 * abs(stagger_mean) + 0.01 * camber_delta)
    Tt_ratio = (Tt_out / Tt_in) if Tt_in > 0 else 1.0
    Tt_ratio_mod = Tt_ratio * (1.0 - 0.001 * abs(stagger_mean) + 0.005 * camber_delta)

    exp = (GAMMA - 1.0) / GAMMA
    denom = Tt_ratio_mod - 1.0
    if abs(denom) < 1e-10:
        return np.nan
    return float((PR_mod**exp - 1.0) / denom)


def run_optimization(df_in, df_out, out_dir):
    """81-case full factorial sweep. Returns best params dict."""
    os.makedirs(out_dir, exist_ok=True)
    combos = list(itertools.product(STAGGER_LEVELS, STAGGER_LEVELS,
                                    STAGGER_LEVELS, CAMBER_LEVELS))
    records = []
    best_eta, best_params = -np.inf, {}

    print(f"[optimization] Running {len(combos)} cases ...")
    for i, (gh, gm, gt, cam) in enumerate(combos):
        params = {"gamma_hub": gh, "gamma_mid": gm, "gamma_tip": gt, "camber": cam}
        eta = evaluate(params, df_in, df_out)
        records.append({"case": i+1, **params, "eta_tt": round(eta, 8) if not np.isnan(eta) else np.nan})
        if not np.isnan(eta) and eta > best_eta:
            best_eta, best_params = eta, dict(params)

    df_res = pd.DataFrame(records)
    df_res.to_csv(os.path.join(out_dir, "optimization_results.csv"), index=False)

    best = {"best_params": best_params, "best_eta_tt": round(best_eta, 8), "n_cases": len(combos)}
    with open(os.path.join(out_dir, "optimization_best.json"), "w") as f:
        json.dump(best, f, indent=2)

    print(f"[optimization] Best η_tt = {best_eta:.6f} → {best_params}")
    return best


# ===========================================================================
# SECTION 9: CASE PROCESSING PIPELINE
# ===========================================================================

def process_case(vtk_path, label, out_dir):
    """Full post-processing for one VTK case."""
    print(f"\n{'='*60}\n Processing: {label.upper()}\n{'='*60}")

    raw  = load_vtk(vtk_path, label)
    ext  = extract_fields(raw)
    phys = compute_all_physics(ext)
    df   = build_dataframe(phys)

    case_out = os.path.join(out_dir, label)
    os.makedirs(case_out, exist_ok=True)
    df.to_csv(os.path.join(case_out, f"processed_{label}.csv"), index=False)

    df_in, df_out = get_inlet_outlet(df)
    print(f"[main] Inlet: {len(df_in)} pts | Outlet: {len(df_out)} pts")

    met = compute_metrics(df_in, df_out)
    with open(os.path.join(case_out, f"metrics_{label}.json"), "w") as f:
        json.dump(met, f, indent=2)
    print(f"[main] PR = {met['PR']:.4f}  η_tt = {met['eta_tt']:.4f}")

    df_span = compute_spanwise(df_in, df_out)
    df_span.to_csv(os.path.join(case_out, f"spanwise_{label}.csv"), index=False)

    df_loss = compute_loss_profile(df, df_in)
    df_loss.to_csv(os.path.join(case_out, f"loss_{label}.csv"), index=False)

    return {"df": df, "df_in": df_in, "df_out": df_out, "metrics": met}


def run_part_c(vtk_uniform, vtk_bli, out_dir):
    """
    Main entry point for Part C.

    Parameters
    ----------
    vtk_uniform : str — path to uniform.vtk
    vtk_bli     : str — path to bli.vtk
    out_dir     : str — output directory root

    Returns
    -------
    dict with uni/bli results and optimization output
    """
    os.makedirs(out_dir, exist_ok=True)

    uni = process_case(vtk_uniform, "uniform", out_dir)
    bli = process_case(vtk_bli, "bli", out_dir)

    # Comparison
    print(f"\n{'='*60}\n COMPARISON: Uniform vs BLI\n{'='*60}")
    header = f"{'Metric':<12} {'Uniform':>14} {'BLI':>14} {'Δ':>14}"
    print(header)
    print("-" * len(header))
    for k in ["PR", "eta_tt", "Pt_in", "Pt_out", "Tt_in", "Tt_out"]:
        u, b = uni["metrics"].get(k, np.nan), bli["metrics"].get(k, np.nan)
        print(f"{k:<12} {u:>14.6f} {b:>14.6f} {b-u:>14.6f}")

    # Optimization
    print(f"\n{'='*60}\n OPTIMIZATION (BLI)\n{'='*60}")
    opt = run_optimization(
        bli["df_in"], bli["df_out"],
        os.path.join(out_dir, "optimization"))

    print(f"\n[Part C] Complete. Outputs: {out_dir}")
    return {"uniform": uni, "bli": bli, "optimization": opt}


# ===========================================================================
# CLI
# ===========================================================================

if __name__ == "__main__":
    # Default paths matching Part B output convention
    _root = os.path.dirname(os.path.abspath(__file__))
    vtk_u = os.path.join(_root, "results", "uniform", "uniform.vtk")
    vtk_b = os.path.join(_root, "results", "bli", "bli.vtk")
    out   = os.path.join(_root, "outputs")

    if len(sys.argv) >= 3:
        vtk_u, vtk_b = sys.argv[1], sys.argv[2]
    if len(sys.argv) >= 4:
        out = sys.argv[3]

    run_part_c(vtk_u, vtk_b, out)
