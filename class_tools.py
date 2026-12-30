"""Run the Boltzmann code CLASS at one parameter point and read its output."""
import glob, os, re, subprocess, sys, tempfile
import numpy as np
import common as cm

HERE = os.path.dirname(os.path.abspath(__file__))
CLASS_EXE = os.path.abspath(os.environ.get("CLASS_EXE", os.path.join(HERE, "class_cdedm/class")))


def need_class():
    if not os.path.exists(CLASS_EXE):
        sys.exit(f"CLASS not found at {CLASS_EXE}; compile it with: cd class_cdedm && make class")


def read_table(path):
    """CLASS text output -> {column name: array}.  Names are in the last comment line, as '1:z  2:H [1/Mpc]'."""
    header = [line for line in open(path) if line.startswith("#")][-1]
    names = re.split(r"\s*\d+:", header.lstrip("# "))[1:]
    return dict(zip([n.strip() for n in names], np.loadtxt(path).T))


def dark_energy(model, p, phi_ini):
    """CLASS input for the dark energy: 'lcdm', 'cpl', or the coupled model with potential 'exp' or 'pl'."""
    if model == "lcdm":
        return {}
    if model == "cpl":
        return {"Omega_Lambda": 0, "w0_fld": p.w0, "wa_fld": p.wa, "use_ppf": "yes"}
    return {"Omega_Lambda": 0, "Omega_fld": 0, "Omega_scf": -1,       # the scalar field only
            "scf_parameters": f"{phi_ini}, 0.0", "scf_tuning_index": 0, "attractor_ic_scf": "no",
            "beta_cde": p.B, "V0_cde": f"{p.V0 / cm.C_KM**2:.12e}",   # V0 in 1/Mpc^2
            ("alpha_cde" if model == "exp" else "n_cde"): p.A,
            "gauge": "newtonian"}          # the fifth force is implemented in this gauge only


def run_class(model, p, phi_ini=None, **options):
    """Run CLASS at the parameters p.  Returns the output tables that were written."""
    h, omega_nu = p.H0 / 100, p.sum_mnu / cm.MNU_93
    ini = {"h": h, "omega_b": p.wb, "omega_cdm": p.Om0 * h**2 - p.wb - omega_nu, "T_cmb": 2.7255,
           "ln10^{10}A_s": cm.LN10AS, "n_s": cm.NS, "tau_reio": 0.0544, "N_ur": 0}
    if omega_nu > 0:                       # three equal neutrinos; N_eff sets their temperature
        ini.update({"N_ncdm": 1, "deg_ncdm": 3, "omega_ncdm": omega_nu,
                    "T_ncdm": 0.71611 * (p.N_eff / 3.0396)**0.25})
    else:
        ini["YHe"] = 0.245                 # the BBN table has no entry for zero neutrinos
    ini.update(dark_energy(model, p, phi_ini))
    ini.update(options)
    with tempfile.TemporaryDirectory() as tmp:
        ini["root"] = f"{tmp}/out_"
        with open(f"{tmp}/run.ini", "w") as f:
            f.writelines(f"{key} = {value}\n" for key, value in ini.items())
        r = subprocess.run([CLASS_EXE, f"{tmp}/run.ini"], capture_output=True, text=True,
                           env={**os.environ, "OMP_NUM_THREADS": "1"})
        find = lambda end: sorted(glob.glob(f"{tmp}/out_*{end}"))
        out = {"background": find("background.dat"), "cl": find("cl_lensed.dat"), "pk_cb": find("pk_cb.dat"),
               "perturbations": find("_s.dat")}
        out = {name: [read_table(f) for f in files] for name, files in out.items() if files}
    if not out:
        raise RuntimeError("CLASS failed: " + (r.stdout + r.stderr)[-300:].strip())
    return out


def sigma8(pk):
    """sigma8 from a CLASS P(k) table (z = 0)."""
    k, P = pk["k (h/Mpc)"], pk["P (Mpc/h)^3"]
    return np.sqrt(np.trapezoid(k**3 * P * np.asarray(cm.tophat(8 * k))**2, np.log(k)) / (2 * np.pi**2))
