"""
=============================================================================
 RUN ENGINE — Rotor 67 Integrated Pipeline Orchestrator
=============================================================================
 Chains: Part A (Geometry) → Part B (CFD) → Part C (Post-Process + Optimize)
 Optional closed-loop: Part C optimization → Part A re-generation → repeat

 Usage:
   python run_engine.py --dxf-folder <path> [--run-su2] [--loop N] [--nprocs 4]

 If no DXF folder provided, runs Part C standalone with synthetic data.
=============================================================================
"""

import os
import sys
import json
import time
import argparse

# ── Ensure all parts are importable ──
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from part_a_geometry   import run_part_a, ROTOR67
from part_b_cfd        import run_part_b
from part_c_postprocess import run_part_c


# ===========================================================================
# PIPELINE CONFIGURATION
# ===========================================================================

DEFAULT_CONFIG = {
    "project_root":    os.getcwd(),
    "dxf_folder":      None,           # Part A input
    "execute_su2":     False,           # Part B: run solver?
    "n_procs":         4,              # MPI processes
    "optimization_loops": 1,           # Closed-loop iterations (1 = single pass)
    "convergence_tol":  0.001,         # η improvement threshold to stop
    "results_dir":     "results",
    "outputs_dir":     "outputs",
}


# ===========================================================================
# SINGLE PASS: A → B → C
# ===========================================================================

def run_single_pass(config, iteration=0, opt_feedback_path=None):
    """
    Execute one full pass of the pipeline.

    Parameters
    ----------
    config : dict — pipeline configuration
    iteration : int — current loop iteration (0-based)
    opt_feedback_path : str — path to optimization_best.json from previous pass

    Returns
    -------
    dict with results from all three parts
    """
    t0 = time.time()
    print(f"\n{'#'*70}")
    print(f"  PIPELINE PASS {iteration + 1}")
    print(f"{'#'*70}\n")

    results = {"iteration": iteration}

    # ── PART A: Geometry ──
    part_a_out = None
    if config["dxf_folder"] and os.path.isdir(config["dxf_folder"]):
        print(f"\n{'='*60}")
        print(f" PART A: Geometry Reconstruction (iteration {iteration})")
        print(f"{'='*60}")
        part_a_out = run_part_a(
            config["dxf_folder"],
            opt_feedback_path=opt_feedback_path)
        results["part_a"] = part_a_out
    else:
        print("[Engine] No DXF folder — skipping Part A")
        # Check if Part A outputs already exist
        if os.path.exists("output/dat") and os.path.exists("output/geometry_params.csv"):
            part_a_out = {
                "dat_dir": "output/dat",
                "params_csv": "output/geometry_params.csv",
                "design_json": "output/design_state.json",
                "params_list": [],
                "out_base": "output",
            }
            print("[Engine] Using existing Part A outputs")
        else:
            print("[Engine] No Part A outputs found — Part B/C will use defaults/synthetic")

    # ── PART B: CFD Setup + Execution ──
    part_b_out = None
    if part_a_out is not None:
        print(f"\n{'='*60}")
        print(f" PART B: 3D CFD Pipeline (iteration {iteration})")
        print(f"{'='*60}")
        part_b_out = run_part_b(
            part_a_out,
            execute_su2=config["execute_su2"],
            n_procs=config["n_procs"])
        results["part_b"] = part_b_out
    else:
        print("[Engine] Skipping Part B (no geometry)")

    # ── PART C: Post-Processing + Optimization ──
    vtk_u = os.path.join(config["results_dir"], "uniform", "uniform.vtk")
    vtk_b = os.path.join(config["results_dir"], "bli", "bli.vtk")

    if part_b_out:
        vtk_u = part_b_out.get("vtk_uniform", vtk_u)
        vtk_b = part_b_out.get("vtk_bli", vtk_b)

    print(f"\n{'='*60}")
    print(f" PART C: Post-Processing + Optimization (iteration {iteration})")
    print(f"{'='*60}")
    part_c_out = run_part_c(vtk_u, vtk_b, config["outputs_dir"])
    results["part_c"] = part_c_out

    elapsed = time.time() - t0
    results["elapsed_s"] = round(elapsed, 1)
    print(f"\n[Engine] Pass {iteration + 1} complete in {elapsed:.1f}s")

    return results


# ===========================================================================
# CLOSED-LOOP OPTIMIZATION
# ===========================================================================

def run_closed_loop(config):
    """
    Multi-pass optimization loop:
    1. Run A→B→C
    2. Read optimization_best.json
    3. Feed back to Part A as stagger/camber deltas
    4. Repeat until convergence or max iterations

    Returns list of per-iteration results.
    """
    n_loops = config["optimization_loops"]
    tol = config["convergence_tol"]
    all_results = []
    prev_eta = -1e10
    opt_path = None

    for i in range(n_loops):
        result = run_single_pass(config, iteration=i,
                                 opt_feedback_path=opt_path)
        all_results.append(result)

        # Check optimization output
        opt_json = os.path.join(config["outputs_dir"],
                                "optimization", "optimization_best.json")
        if os.path.exists(opt_json):
            with open(opt_json) as f:
                opt_data = json.load(f)
            current_eta = opt_data.get("best_eta_tt", -1e10)
            improvement = current_eta - prev_eta

            print(f"\n[Engine] Loop {i+1}: η_tt = {current_eta:.6f} "
                  f"(Δ = {improvement:.6f})")

            if i > 0 and improvement < tol:
                print(f"[Engine] Converged (Δη < {tol}). Stopping.")
                break

            prev_eta = current_eta
            opt_path = opt_json  # feed back to next iteration
        else:
            print("[Engine] No optimization output — single pass only")
            break

    return all_results


# ===========================================================================
# SUMMARY REPORT
# ===========================================================================

def print_summary(all_results):
    """Print final pipeline summary."""
    print(f"\n{'='*70}")
    print(f" PIPELINE SUMMARY")
    print(f"{'='*70}")

    for res in all_results:
        i = res["iteration"]
        t = res.get("elapsed_s", 0)
        pc = res.get("part_c", {})
        uni_met = pc.get("uniform", {}).get("metrics", {})
        bli_met = pc.get("bli", {}).get("metrics", {})
        opt     = pc.get("optimization", {})

        print(f"\n  Iteration {i + 1} ({t}s):")
        print(f"    Uniform:  PR={uni_met.get('PR','?'):.4f}  "
              f"η={uni_met.get('eta_tt','?'):.4f}")
        print(f"    BLI:      PR={bli_met.get('PR','?'):.4f}  "
              f"η={bli_met.get('eta_tt','?'):.4f}")
        if opt:
            print(f"    Best opt: η={opt.get('best_eta_tt','?'):.6f}  "
                  f"params={opt.get('best_params', {})}")

    # Final output locations
    print(f"\n  Output files:")
    print(f"    Geometry:     output/")
    print(f"    CFD configs:  config/")
    print(f"    Mesh:         mesh/")
    print(f"    Results:      results/")
    print(f"    Analysis:     outputs/")
    print(f"    Optimization: outputs/optimization/")


# ===========================================================================
# DATA FLOW DIAGRAM
# ===========================================================================

def print_architecture():
    """Print system architecture for reference."""
    arch = """
╔══════════════════════════════════════════════════════════════════════╗
║            NASA ROTOR 67 OPTIMIZATION PIPELINE                     ║
╠══════════════════════════════════════════════════════════════════════╣
║                                                                    ║
║  ┌──────────────────────┐                                          ║
║  │   DXF Blade Files    │  (13 spanwise sections)                  ║
║  └──────────┬───────────┘                                          ║
║             ▼                                                      ║
║  ┌──────────────────────┐    ┌─────────────────────┐               ║
║  │  PART A: Geometry    │───▶│  output/dat/*.dat    │               ║
║  │  • DXF → DAT         │    │  geometry_params.csv │               ║
║  │  • Camber/thickness   │    │  design_state.json   │               ║
║  │  • Stagger extraction │    └──────────┬──────────┘               ║
║  │  • Opt feedback apply │               │                          ║
║  └──────────────────────┘               ▼                          ║
║             ▲              ┌──────────────────────┐                ║
║             │              │  PART B: CFD          │                ║
║             │              │  • 3D blade stacking  │                ║
║             │              │  • SALOME mesh script │                ║
║             │              │  • SU2 config gen     │                ║
║             │              │  • BLI BC profile     │                ║
║             │              │  • SU2 execution      │                ║
║             │              └──────────┬───────────┘                ║
║             │                         │                            ║
║             │                         ▼                            ║
║             │              ┌──────────────────────┐                ║
║             │              │  results/             │                ║
║             │              │  ├── uniform.vtk      │                ║
║             │              │  └── bli.vtk          │                ║
║             │              └──────────┬───────────┘                ║
║             │                         │                            ║
║             │                         ▼                            ║
║             │              ┌──────────────────────┐                ║
║             │              │  PART C: Analysis     │                ║
║             │              │  • VTK → DataFrame    │                ║
║             │              │  • PR, η_tt metrics   │                ║
║             │              │  • 20-bin spanwise    │                ║
║             │              │  • Entropy/shock/loss │                ║
║             │              │  • 81-case optimizer  │                ║
║             │              └──────────┬───────────┘                ║
║             │                         │                            ║
║             │              ┌──────────▼───────────┐                ║
║             └──────────────│optimization_best.json│                ║
║              (closed loop) │  {γ_hub, γ_mid,      │                ║
║                            │   γ_tip, camber}     │                ║
║                            └──────────────────────┘                ║
╚══════════════════════════════════════════════════════════════════════╝

INTERFACE CONTRACTS:
  A→B: .dat files (Selig), geometry_params.csv, design_state.json
  B→C: uniform.vtk, bli.vtk (P, T, Velocity required; ρ, Mach optional)
  C→A: optimization_best.json (gamma_hub/mid/tip, camber)

AXIS CONVENTION: x=axial, y=tangential, z=radial (SI units throughout)
PHYSICS: γ=1.4, Cp=1005, R=287, SST k-ω, Roe scheme, CFL=10
"""
    print(arch)


# ===========================================================================
# MAIN
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Rotor 67 Integrated Pipeline: A→B→C with optimization loop",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Example:\n"
               "  python run_engine.py --dxf-folder ./dxf_sections --run-su2 --loop 3\n"
               "  python run_engine.py  (runs Part C only with synthetic data)")

    parser.add_argument("--dxf-folder", default=None,
                        help="Folder with DXF blade sections (enables Part A)")
    parser.add_argument("--run-su2", action="store_true",
                        help="Execute SU2 solver (requires installation)")
    parser.add_argument("--nprocs", type=int, default=4,
                        help="MPI processes for SU2")
    parser.add_argument("--loop", type=int, default=1,
                        help="Number of optimization loop iterations")
    parser.add_argument("--tol", type=float, default=0.001,
                        help="η convergence tolerance for loop termination")
    parser.add_argument("--arch", action="store_true",
                        help="Print system architecture diagram and exit")

    args = parser.parse_args()

    if args.arch:
        print_architecture()
        return

    config = dict(DEFAULT_CONFIG)
    config["dxf_folder"]          = args.dxf_folder
    config["execute_su2"]         = args.run_su2
    config["n_procs"]             = args.nprocs
    config["optimization_loops"]  = args.loop
    config["convergence_tol"]     = args.tol

    print_architecture()

    if config["optimization_loops"] > 1:
        all_results = run_closed_loop(config)
    else:
        result = run_single_pass(config)
        all_results = [result]

    print_summary(all_results)


if __name__ == "__main__":
    main()
