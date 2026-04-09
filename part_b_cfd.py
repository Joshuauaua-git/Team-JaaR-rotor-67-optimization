"""
=============================================================================
 PART B — 3D Blade Construction, Meshing & CFD Execution
 SALOME geometry → SU2 mesh → SU2 solver (uniform + BLI cases)
=============================================================================
 Responsibilities:
   1. Read DAT profiles + geometry_params.csv from Part A
   2. Stack 2D profiles into 3D blade (with stagger, span positions)
   3. Generate SU2-format mesh via SALOME scripting or structured grid
   4. Generate SU2 config files for uniform and BLI inflow
   5. Execute SU2 solver and export VTK results for Part C
   6. Provide BLI total-pressure profile based on thesis Chapter 7

 Inputs (from Part A):
   - output/dat/*.dat          — Selig-format airfoil profiles
   - output/geometry_params.csv — stagger, metal angles, thickness per span
   - output/design_state.json  — full Rotor 67 design constants

 Outputs (to Part C):
   - results/uniform/uniform.vtk
   - results/bli/bli.vtk
   - mesh/rotor67.su2
   - config/uniform.cfg, config/bli.cfg
=============================================================================
"""

import os
import sys
import json
import csv
import math
import subprocess
import numpy as np

# Import shared constants from Part A
try:
    from part_a_geometry import ROTOR67
except ImportError:
    ROTOR67 = {
        "n_blades": 22, "rpm": 16043, "tip_radius": 0.257,
        "hub_tip_ratio": 0.375, "hub_radius": 0.096375,
        "design_PR": 1.63, "design_mdot": 33.25,
        "tip_mach_rel": 1.38, "gamma": 1.4, "Cp": 1005.0,
        "R_air": 287.0, "P_atm": 101325.0, "T_atm": 288.15,
        "tip_clearance": 0.0005, "n_spans": 13,
        "span_radii": [
            0.09700, 0.10500, 0.11500, 0.12650, 0.14000,
            0.15650, 0.17000, 0.18650, 0.20500, 0.22650,
            0.24000, 0.25000, 0.25600,
        ],
    }

# ─────────────────────── CONFIG ───────────────────────
PROJECT_ROOT = os.getcwd()
MESH_DIR     = os.path.join(PROJECT_ROOT, "mesh")
CONFIG_DIR   = os.path.join(PROJECT_ROOT, "config")
RESULTS_DIR  = os.path.join(PROJECT_ROOT, "results")


# ===========================================================================
# SECTION 1: READ PART A OUTPUTS
# ===========================================================================

def read_dat_file(dat_path):
    """Read Selig-format DAT → (N,2) array."""
    pts = []
    with open(dat_path) as f:
        lines = f.readlines()
    for line in lines[1:]:  # skip header
        parts = line.strip().split()
        if len(parts) >= 2:
            pts.append([float(parts[0]), float(parts[1])])
    return np.array(pts)


def read_geometry_params(csv_path):
    """Read geometry_params.csv → list of dicts."""
    params = []
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            p = {}
            for k, v in row.items():
                try:
                    p[k] = float(v)
                except (ValueError, TypeError):
                    p[k] = v
            params.append(p)
    return params


def load_all_profiles(dat_dir, params_csv):
    """
    Load all DAT profiles and geometry params.
    Returns list of dicts: [{pts, params, span_radius, stagger_deg}, ...]
    """
    params_list = read_geometry_params(params_csv)
    dat_files = sorted([f for f in os.listdir(dat_dir) if f.endswith(".dat")])
    profiles = []
    for i, dat_file in enumerate(dat_files):
        pts = read_dat_file(os.path.join(dat_dir, dat_file))
        p = params_list[i] if i < len(params_list) else {}
        span_r = p.get("span_radius", ROTOR67["span_radii"][i]
                       if i < len(ROTOR67["span_radii"]) else None)
        profiles.append({
            "pts_2d":       pts,
            "params":       p,
            "span_radius":  float(span_r) if span_r else None,
            "stagger_deg":  float(p.get("stagger_deg", 0)),
            "name":         os.path.splitext(dat_file)[0],
        })
    return profiles


# ===========================================================================
# SECTION 2: 3D BLADE STACKING
# ===========================================================================

def stack_profile_3d(pts_2d, span_radius, stagger_deg, chord_m=None):
    """
    Convert normalized 2D profile → 3D coordinates at given span radius.

    Coordinate convention (SU2 turbomachinery):
      x = axial (streamwise)
      y = tangential (pitchwise)
      z = radial (spanwise)

    Parameters
    ----------
    pts_2d       : (N,2) normalized airfoil (x_norm, y_norm)
    span_radius  : radial position [m]
    stagger_deg  : stagger angle [degrees]
    chord_m      : chord length [m]; if None, estimated from thesis scaling
    """
    if chord_m is None:
        # Chord scales approximately linearly from hub to tip
        # Thesis: aspect ratio 1.56, tip chord ~0.066m, hub chord ~0.11m
        r_norm = (span_radius - ROTOR67["hub_radius"]) / \
                 (ROTOR67["tip_radius"] - ROTOR67["hub_radius"])
        r_norm = np.clip(r_norm, 0, 1)
        chord_m = 0.11 - 0.044 * r_norm  # linear hub→tip

    # Scale to physical size
    pts = pts_2d.copy() * chord_m

    # Apply stagger rotation about LE (in x-y plane)
    theta = np.radians(stagger_deg)
    rot = np.array([[np.cos(theta), -np.sin(theta)],
                    [np.sin(theta),  np.cos(theta)]])
    pts = pts @ rot.T

    # Embed in 3D: x=axial, y=tangential, z=radial
    n = len(pts)
    pts_3d = np.zeros((n, 3))
    pts_3d[:, 0] = pts[:, 0]           # axial
    pts_3d[:, 1] = pts[:, 1]           # tangential
    pts_3d[:, 2] = span_radius         # radial (constant per section)

    return pts_3d


def build_blade_3d(profiles):
    """
    Stack all profiles into a 3D blade point cloud.
    Returns list of (name, pts_3d) per section, and full blade array.
    """
    sections_3d = []
    for prof in profiles:
        if prof["span_radius"] is None:
            continue
        pts_3d = stack_profile_3d(
            prof["pts_2d"], prof["span_radius"], prof["stagger_deg"])
        sections_3d.append((prof["name"], pts_3d))
    return sections_3d


# ===========================================================================
# SECTION 3: BOUNDARY CONDITIONS
# ===========================================================================

def compute_2d_inlet_bc(span_radius):
    """
    Compute 2D inlet BCs at a given span radius per thesis Ch.5.
    Free vortex design rule: Cax=const, C_theta*R=const.
    Returns dict with P01_rel, T01_rel, beta_in, etc.
    """
    R = ROTOR67
    r_tip = R["tip_radius"]
    omega = R["rpm"] * 2 * math.pi / 60.0  # rad/s

    # Axial velocity (from mass flow)
    r_hub = R["hub_radius"]
    r_mean = 0.5 * (r_hub + r_tip)
    H = r_tip - r_hub
    area = 2 * math.pi * r_mean * H
    Cax = R["design_mdot"] / (R["T_atm"] / R["T_atm"] * 1.225 * area)
    # Simplified: use ~152 m/s from thesis Table 5.3 for consistency
    Cax = 152.0

    # At tip
    a_local = math.sqrt(R["gamma"] * R["R_air"] * R["T_atm"])
    V_rel_tip = R["tip_mach_rel"] * a_local
    W_theta_tip = math.sqrt(V_rel_tip**2 - Cax**2)
    U_tip = omega * r_tip
    C_theta_tip = W_theta_tip - U_tip
    lambda_fv = r_tip * C_theta_tip  # free vortex constant

    # At given radius
    U = omega * span_radius
    C_theta = lambda_fv / span_radius
    W_theta = C_theta + U
    W = math.sqrt(Cax**2 + W_theta**2)
    M_rel = W / a_local

    P01_rel = R["P_atm"] * (1 + (R["gamma"] - 1) / 2 * M_rel**2) ** \
              (R["gamma"] / (R["gamma"] - 1))
    T01_rel = R["T_atm"] * (1 + (R["gamma"] - 1) / 2 * M_rel**2)
    beta_in = math.degrees(math.acos(Cax / W))

    return {
        "P01_rel":   round(P01_rel, 2),
        "T01_rel":   round(T01_rel, 2),
        "beta_in":   round(beta_in, 3),
        "Cax":       round(Cax, 2),
        "U":         round(U, 2),
        "W":         round(W, 2),
        "M_rel":     round(M_rel, 4),
    }


def compute_bli_pressure_profile(n_radial=50):
    """
    Generate BLI total-pressure profile based on thesis Ch.7.
    Models circumferentially-averaged Pt deficit from boundary layer.

    Pt(r) = Pt_freestream * (1 - alpha * (1 - r_norm^n))

    where alpha ~ 0.15 (15% hub deficit), n ~ 2 (quadratic).
    Returns (r_array, Pt_array) in SI units.
    """
    r_hub = ROTOR67["hub_radius"]
    r_tip = ROTOR67["tip_radius"]
    r = np.linspace(r_hub, r_tip, n_radial)
    r_norm = (r - r_hub) / (r_tip - r_hub)

    # From thesis Table 7.3: ~23% total pressure deficit at outlet
    # Circumferential averaging reduces this; use 12% peak deficit
    alpha = 0.12
    n_exp = 2.0
    Pt_freestream = ROTOR67["P_atm"]  # sea-level; for cruise use Table 7.1
    Pt = Pt_freestream * (1.0 - alpha * (1.0 - r_norm**n_exp))

    return r, Pt


def compute_outlet_static_pressure():
    """
    Outlet static pressure from design PR and radial equilibrium.
    Thesis: total-to-static PR at mid-radius ≈ 1.2
    """
    return ROTOR67["P_atm"] * 1.2


# ===========================================================================
# SECTION 4: SU2 CONFIG GENERATION
# ===========================================================================

def generate_su2_config(case_name, mesh_file, is_bli=False, output_dir=None):
    """
    Generate SU2 configuration file for Rotor 67.
    Based on thesis Tables 5.6–5.8 and Chapter 7 settings.
    """
    if output_dir is None:
        output_dir = CONFIG_DIR
    os.makedirs(output_dir, exist_ok=True)

    R = ROTOR67
    omega = R["rpm"] * 2 * math.pi / 60.0

    # Inlet BCs at mean radius
    r_mean = 0.5 * (R["hub_radius"] + R["tip_radius"])
    inlet_bc = compute_2d_inlet_bc(r_mean)

    config = f"""% =============================================================================
% SU2 Configuration — Rotor 67 {case_name.upper()}
% Generated by Part B pipeline
% =============================================================================

% ---- PROBLEM DEFINITION ----
SOLVER= RANS
KIND_TURB_MODEL= SST
MATH_PROBLEM= DIRECT
RESTART_SOL= NO

% ---- COMPRESSIBLE FREE-STREAM ----
MACH_NUMBER= {inlet_bc['M_rel']:.4f}
AOA= {inlet_bc['beta_in']:.2f}
SIDESLIP_ANGLE= 0.0
FREESTREAM_PRESSURE= {R['P_atm']:.2f}
FREESTREAM_TEMPERATURE= {R['T_atm']:.2f}
REF_DIMENSIONALIZATION= DIMENSIONAL

% ---- FLUID MODEL ----
FLUID_MODEL= IDEAL_GAS
GAMMA_VALUE= {R['gamma']}
GAS_CONSTANT= {R['R_air']}
CP_VALUE= {R['Cp']}

% ---- BOUNDARY CONDITIONS ----
MARKER_INLET= ( inlet, {inlet_bc['T01_rel']:.2f}, {inlet_bc['P01_rel']:.2f}, 1.0, 0.0, 0.0 )
MARKER_OUTLET= ( outlet, {compute_outlet_static_pressure():.2f} )
MARKER_HEATFLUX= ( blade, 0.0 )
MARKER_SYM= ( hub, shroud )
MARKER_PERIODIC= ( periodic_1, periodic_2, 0.0, 0.0, 0.0, 0.0, 0.0, {360.0 / R['n_blades']:.4f} )

% ---- ROTATING FRAME ----
GRID_MOVEMENT= ROTATING_FRAME
MACH_MOTION= 0.0
MOTION_ORIGIN= 0.0 0.0 0.0
ROTATION_RATE= 0.0 0.0 {omega:.4f}

% ---- NUMERICAL METHODS (from thesis Table 5.6-5.8) ----
NUM_METHOD_GRAD= WEIGHTED_LEAST_SQUARES
CFL_NUMBER= 10.0
CFL_ADAPT= NO
ITER= 7500

CONV_NUM_METHOD_FLOW= ROE
MUSCL_FLOW= YES
SLOPE_LIMITER_FLOW= VENKATAKRISHNAN
TIME_DISCRE_FLOW= EULER_IMPLICIT

CONV_NUM_METHOD_TURB= SCALAR_UPWIND
MUSCL_TURB= YES
SLOPE_LIMITER_TURB= VENKATAKRISHNAN
TIME_DISCRE_TURB= EULER_IMPLICIT

% ---- CONVERGENCE ----
CONV_FIELD= RMS_DENSITY
CONV_RESIDUAL_MINVAL= -6.0
CONV_STARTITER= 100

% ---- I/O ----
MESH_FILENAME= {mesh_file}
MESH_FORMAT= SU2
SOLUTION_FILENAME= solution_{case_name}.dat
RESTART_FILENAME= restart_{case_name}.dat
OUTPUT_FILES= RESTART, PARAVIEW
VOLUME_OUTPUT= COORDINATES, SOLUTION, PRIMITIVE, RESIDUAL
OUTPUT_WRT_FREQ= 500
CONV_FILENAME= convergence_{case_name}

VOLUME_FILENAME= {case_name}
"""

    if is_bli:
        # BLI: spatially varying inlet total pressure
        r_arr, Pt_arr = compute_bli_pressure_profile()
        config += f"""
% ---- BLI INLET PROFILE ----
% Radial total-pressure profile applied at inlet
% Format: radius [m], total_pressure [Pa]
% To implement: use SU2 inlet data file or MARKER_INLET_PROFILE
SPECIFIED_INLET_PROFILE= YES
INLET_FILENAME= bli_inlet_profile.dat
"""
        # Write BLI profile data file
        profile_path = os.path.join(output_dir, "bli_inlet_profile.dat")
        with open(profile_path, "w") as f:
            f.write("% r [m]  Pt [Pa]  Tt [K]  nx  ny  nz\n")
            for r, Pt in zip(r_arr, Pt_arr):
                f.write(f"{r:.6f}  {Pt:.2f}  {R['T_atm']:.2f}  1.0  0.0  0.0\n")

    cfg_path = os.path.join(output_dir, f"{case_name}.cfg")
    with open(cfg_path, "w") as f:
        f.write(config)

    print(f"[Part B] Config written: {cfg_path}")
    return cfg_path


# ===========================================================================
# SECTION 5: SALOME MESH SCRIPT GENERATION
# ===========================================================================

def generate_salome_script(sections_3d, output_path=None):
    """
    Generate a SALOME Python script to build blade geometry and mesh.
    This creates a periodic single-passage domain.
    """
    if output_path is None:
        output_path = os.path.join(MESH_DIR, "salome_mesh_rotor67.py")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    R = ROTOR67
    pitch_angle = 360.0 / R["n_blades"]

    script = f'''#!/usr/bin/env python
"""
SALOME meshing script for NASA Rotor 67 — auto-generated by Part B
Run inside SALOME: File > Load Script
"""
import salome
salome.salome_init()

import GEOM
from salome.geom import geomBuilder
import SMESH
from salome.smesh import smeshBuilder
import math

geompy = geomBuilder.New()
smesh  = smeshBuilder.New()

# ── Constants ──
N_BLADES     = {R["n_blades"]}
R_HUB        = {R["hub_radius"]}
R_TIP        = {R["tip_radius"]}
TIP_CLEAR    = {R["tip_clearance"]}
PITCH_DEG    = {pitch_angle:.4f}
INLET_LEN    = 0.05    # 50mm upstream
OUTLET_LEN   = 0.05    # 50mm downstream

OX = geompy.MakeVectorDXDYDZ(1, 0, 0)
OZ = geompy.MakeVectorDXDYDZ(0, 0, 1)

# ── Build blade sections ──
sections = []
'''

    for name, pts_3d in sections_3d:
        # Write section points
        script += f'\n# Section: {name}\n'
        script += f'pts_{name} = [\n'
        for p in pts_3d[::5]:  # subsample for SALOME
            script += f'    geompy.MakeVertex({p[0]:.6f}, {p[1]:.6f}, {p[2]:.6f}),\n'
        script += f']\n'
        script += f'wire_{name} = geompy.MakeInterpol(pts_{name}, True)\n'
        script += f'geompy.addToStudy(wire_{name}, "{name}")\n'
        script += f'sections.append(wire_{name})\n'

    script += f'''
# ── Loft blade surface ──
blade = geompy.MakeThruSections(sections, False, False, 1e-6)
geompy.addToStudy(blade, "Blade")

# ── Create flow domain ──
# Hub cylinder
hub = geompy.MakeCylinder(
    geompy.MakeVertex(0, 0, 0), OX,
    R_HUB, INLET_LEN + OUTLET_LEN + 0.1)

# Shroud cylinder
shroud = geompy.MakeCylinder(
    geompy.MakeVertex(0, 0, 0), OX,
    R_TIP + TIP_CLEAR, INLET_LEN + OUTLET_LEN + 0.1)

# Periodic sector
sector = geompy.MakeRevolution(
    geompy.MakeFaceWires([geompy.MakeLineTwoPnt(
        geompy.MakeVertex(0, 0, R_HUB),
        geompy.MakeVertex(0, 0, R_TIP + TIP_CLEAR))], True),
    OX, math.radians(PITCH_DEG))

# ── Mesh ──
mesh = smesh.Mesh(blade, "Rotor67_Mesh")

# Global hypothesis
algo = mesh.Segment()
algo.LocalLength(0.002)  # 2mm base element size

# Quadrangle for boundary layer
algo2d = mesh.Quadrangle()
algo3d = mesh.Hexahedron()

# Boundary layer
viscous = mesh.ViscousLayers(0.0001, 28, 1.2)  # first layer, n_layers, growth

mesh.Compute()

# ── Export ──
mesh.ExportMED("{os.path.join(MESH_DIR, "rotor67.med")}")
print("[SALOME] Mesh exported successfully")
'''

    with open(output_path, "w") as f:
        f.write(script)
    print(f"[Part B] SALOME script written: {output_path}")
    return output_path


# ===========================================================================
# SECTION 6: SU2 EXECUTION
# ===========================================================================

def run_su2(cfg_path, n_procs=4):
    """
    Execute SU2_CFD. Returns True on success.
    Requires SU2 to be installed and on PATH.
    """
    cfg_dir = os.path.dirname(cfg_path)
    cfg_name = os.path.basename(cfg_path)

    cmd = ["mpirun", "-np", str(n_procs), "SU2_CFD", cfg_name]
    print(f"[Part B] Running: {' '.join(cmd)} in {cfg_dir}")

    try:
        result = subprocess.run(
            cmd, cwd=cfg_dir, capture_output=True, text=True, timeout=7200)
        if result.returncode == 0:
            print("[Part B] SU2 completed successfully")
            return True
        else:
            print(f"[Part B] SU2 failed (rc={result.returncode})")
            print(result.stderr[:500] if result.stderr else "No stderr")
            return False
    except FileNotFoundError:
        print("[Part B] SU2_CFD not found on PATH — skipping execution")
        print("[Part B] Install SU2 or run manually with generated configs")
        return False
    except subprocess.TimeoutExpired:
        print("[Part B] SU2 timed out (>2h)")
        return False


def ensure_vtk_outputs(case_name):
    """
    Check if VTK output exists. If SU2 produced .vtu, convert to legacy VTK.
    Part C expects: results/{case}/case.vtk
    """
    case_dir = os.path.join(RESULTS_DIR, case_name)
    vtk_path = os.path.join(case_dir, f"{case_name}.vtk")
    vtu_path = os.path.join(case_dir, f"{case_name}.vtu")

    if os.path.exists(vtk_path):
        print(f"[Part B] VTK exists: {vtk_path}")
        return vtk_path

    if os.path.exists(vtu_path):
        # Convert VTU → legacy VTK using meshio or similar
        try:
            import meshio
            mesh = meshio.read(vtu_path)
            meshio.write(vtk_path, mesh, file_format="vtk")
            print(f"[Part B] Converted VTU → VTK: {vtk_path}")
            return vtk_path
        except ImportError:
            print("[Part B] meshio not available for VTU→VTK conversion")
            return vtu_path

    print(f"[Part B] No VTK output found for {case_name}")
    return None


# ===========================================================================
# SECTION 7: MAIN PIPELINE
# ===========================================================================

def run_part_b(part_a_output, execute_su2=False, n_procs=4):
    """
    Main entry point for Part B.

    Parameters
    ----------
    part_a_output : dict from run_part_a() with dat_dir, params_csv, etc.
    execute_su2   : bool — actually run SU2 (requires installation)
    n_procs       : int — MPI processes for SU2

    Returns
    -------
    dict with mesh_path, config_paths, vtk_paths
    """
    dat_dir = part_a_output["dat_dir"]
    params_csv = part_a_output["params_csv"]

    print(f"\n{'='*60}")
    print(f" Part B: 3D Blade Construction + CFD Setup")
    print(f"{'='*60}")

    # 1. Load profiles
    profiles = load_all_profiles(dat_dir, params_csv)
    print(f"[Part B] Loaded {len(profiles)} profiles")

    # 2. Stack into 3D
    sections_3d = build_blade_3d(profiles)
    print(f"[Part B] Built {len(sections_3d)} 3D sections")

    # 3. Generate SALOME script
    salome_script = generate_salome_script(sections_3d)

    # 4. Generate SU2 configs
    mesh_file = os.path.join(MESH_DIR, "rotor67.su2")
    os.makedirs(MESH_DIR, exist_ok=True)

    cfg_uniform = generate_su2_config("uniform", mesh_file, is_bli=False)
    cfg_bli     = generate_su2_config("bli",     mesh_file, is_bli=True)

    # 5. Create results directories
    for case in ["uniform", "bli"]:
        os.makedirs(os.path.join(RESULTS_DIR, case), exist_ok=True)

    # 6. Execute SU2 if requested
    vtk_paths = {}
    if execute_su2:
        for case, cfg in [("uniform", cfg_uniform), ("bli", cfg_bli)]:
            success = run_su2(cfg, n_procs)
            if success:
                vtk_paths[case] = ensure_vtk_outputs(case)
    else:
        print("[Part B] SU2 execution skipped (execute_su2=False)")
        print("[Part B] Run manually:")
        print(f"  mpirun -np {n_procs} SU2_CFD {cfg_uniform}")
        print(f"  mpirun -np {n_procs} SU2_CFD {cfg_bli}")
        for case in ["uniform", "bli"]:
            vtk_paths[case] = os.path.join(RESULTS_DIR, case, f"{case}.vtk")

    result = {
        "mesh_path":      mesh_file,
        "salome_script":  salome_script,
        "config_uniform": cfg_uniform,
        "config_bli":     cfg_bli,
        "vtk_uniform":    vtk_paths.get("uniform"),
        "vtk_bli":        vtk_paths.get("bli"),
    }

    print(f"\n[Part B] Complete.")
    print(f"  SALOME script: {salome_script}")
    print(f"  Configs:       {cfg_uniform}, {cfg_bli}")
    print(f"  VTK targets:   {vtk_paths}")

    return result


# ===========================================================================
# CLI
# ===========================================================================

if __name__ == "__main__":
    # Standalone mode: read from default Part A output paths
    import argparse
    parser = argparse.ArgumentParser(description="Part B: 3D CFD Pipeline")
    parser.add_argument("--dat-dir", default="output/dat",
                        help="Directory with DAT files from Part A")
    parser.add_argument("--params-csv", default="output/geometry_params.csv",
                        help="Geometry params CSV from Part A")
    parser.add_argument("--run-su2", action="store_true",
                        help="Actually execute SU2 solver")
    parser.add_argument("--nprocs", type=int, default=4,
                        help="MPI processes for SU2")
    args = parser.parse_args()

    part_a_out = {
        "dat_dir":    args.dat_dir,
        "params_csv": args.params_csv,
    }

    if os.path.exists(args.dat_dir) and os.path.exists(args.params_csv):
        run_part_b(part_a_out, execute_su2=args.run_su2, n_procs=args.nprocs)
    else:
        print("[Part B] Part A outputs not found. Run Part A first or provide paths.")
        print(f"  Expected: {args.dat_dir}, {args.params_csv}")
