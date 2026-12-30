"""Replace the compressed CMB prior of a finished chain by the full Planck 2018 likelihood.

    python full_planck.py run --model cdedm --potential exp --sn DES --draws 2000
    python full_planck.py run --model cpl  --sn DES --draws 1000
    python full_planck.py run --model lcdm --sn DES --draws 1000
    python full_planck.py table                # Table V of the paper, from the finished runs

For each posterior draw of the chain:
  1. CLASS gives the lensed TT, TE, EE spectra and sigma8 of CDM+baryons.
  2. The model is compared with Planck TT,TE,EE (plik_lite, l >= 30, and two low-l TT bins), the
     lensing amplitude and the 18 RSD points.  ln A_s, n_s, tau and the Planck calibration are
     marginalised analytically: the prediction is linear in them to good accuracy.
     CLASS is then run a second time at their best-fit values.
  3. The draw gets the weight exp(-d/2), d = chi2(new) - chi2(compressed CMB + old growth term).
The supernova and BAO terms do not change.  The mean weight gives the change of the evidence.

A run can be stopped and started again; it continues with the missing draws.
Needs planck-lite-py (https://github.com/heatherprince/planck-lite-py); clone it into
this folder, or set PLANCK_LITE to where it is.
"""
import argparse, json, os, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import jax, jax.numpy as jnp
import common as cm, data, cdedm, cpl
from class_tools import need_class, run_class, sigma8

HERE = os.path.dirname(os.path.abspath(__file__))
PLANCK_LITE = os.environ.get("PLANCK_LITE", os.path.join(HERE, "planck-lite-py"))
OUT = os.path.join(HERE, "full_planck_results")

# ---------------- nuisance parameters: ln(10^10 A_s), n_s, tau, calibration ----------------
START = np.array([cm.LN10AS, cm.NS, 0.0544])
PRIOR = np.diag([0, 0, 1 / 0.0073**2, 1 / 0.0025**2])     # flat, flat, tau = 0.0544 +- 0.0073, cal = 1 +- 0.0025
DLNS8_DNS = 0.367                                        # d ln sigma8 / d n_s at fixed A_s, from CLASS
# sigma8 Om^0.25 overstates the coupled lensing amplitude by c alpha^2 (check 5 of class_check.py)
LENS_CORRECTION = {"exp": 0.2114, "pl": 0.2301, "cpl": 0.0, "lcdm": 0.0}


# ---------------- Planck ----------------
class Planck:
    def __init__(self):
        sys.path.insert(0, PLANCK_LITE)
        from planck_lite_py import PlanckLitePy
        self.L = PlanckLitePy(os.path.join(PLANCK_LITE, "data"), year=2018, spectra="TTTEEE", use_low_ell_bins=True)
        self.data, self.icov = self.L.X_data, self.L.fisher

    def bin(self, cl):
        """CLASS table (l(l+1)C_l/2pi, dimensionless, from l = 2) -> binned TT, TE, EE in muK^2."""
        L, l = self.L, cl["l"]
        def bins(name, n, lo, hi, w, lmin):
            C = cl[name] * 2.7255e6**2 * 2 * np.pi / (l * (l + 1))
            return [np.sum(C[a + lmin - 2:b + lmin - 1] * w[a:b + 1]) for a, b in zip(lo[:n], hi[:n])]
        return np.concatenate([bins("TT", L.nbintt, L.blmin_TT, L.blmax_TT, L.bin_w_TT, L.plmin_TT),
                               bins("TE", L.nbinte, L.blmin, L.blmax, L.bin_w, L.plmin),
                               bins("EE", L.nbinee, L.blmin, L.blmax, L.bin_w, L.plmin)])


def cmb_run(planck, model, p, phi, nu, **options):
    """CLASS at primordial parameters nu = (ln 10^10 A_s, n_s, tau): binned spectra and all tables."""
    r = run_class(model, p, phi, lensing="yes", l_max_scalars=2600,
                  **{"output": "tCl,pCl,lCl", "ln10^{10}A_s": nu[0], "n_s": nu[1], "tau_reio": nu[2], **options})
    return planck.bin(r["cl"][0]), r


def derivatives(planck):
    """d(binned spectra) / d(ln A_s, n_s, tau) at the Planck 2018 LCDM point (saved after the first call)."""
    file = os.path.join(OUT, "derivatives.npy")
    if not os.path.exists(file):
        p = cpl.Params(Om0=0.3158, H0=67.32, wb=0.022383, w0=-1.0, wa=0.0, sum_mnu=0.06, N_eff=3.044)
        step = np.diag([0.02, 0.005, 0.01])
        with ThreadPoolExecutor(3) as ex:
            up, down = (list(ex.map(lambda s: cmb_run(planck, "lcdm", p, None, START + sign * s)[0], step)) for sign in (1, -1))
        np.save(file, ((np.array(up) - down) / (2 * step.diagonal()[:, None])).T)
    return np.load(file)


def marginalise(resid, icov, A, nu):
    """-2 ln L integrated over the nuisance shifts x, for residual = resid - A x expanded about nu.
    Returns it with the best-fit shifts."""
    off = np.array([0, 0, START[2] - nu[2], 0])           # the tau prior is centred on START
    H = A.T @ icov @ A + PRIOR
    g = A.T @ icov @ resid + PRIOR @ off
    x = np.linalg.solve(H, g)
    return resid @ icov @ resid + off @ PRIOR @ off - g @ x + np.linalg.slogdet(H)[1], x


# ---------------- models ----------------
class Model:
    """What the chain likelihood used at one draw: compressed CMB and growth predictions."""
    def __init__(self, a):
        self.lik = cm.Likelihood(a.sn)
        if a.model == "cdedm":
            self.kind, self.name = a.potential, f"cdedm_{a.potential}_{a.sn}"
            self.m, self.names, self.eval = cdedm.CDEDM(a.potential, self.lik), cdedm.NAMES, jax.jit(self.coupled)
            self.chain = f"cdedm_{a.potential}_{a.sn}_dynesty_mnu"
        else:
            self.kind, ref = a.model, {"lcdm": "LambdaCDM", "cpl": "w0waCDM"}[a.model]
            self.m = cpl.CPL(self.lik, lcdm=a.model == "lcdm")
            self.name, self.names, self.eval = f"{ref}_{a.sn}", self.m.names, jax.jit(self.reference)
            self.chain = f"{ref}_dynesty_{a.sn}_mnu"

    def coupled(self, theta):
        pb = cdedm.Params(*theta, jnp.array(0.0))
        phi, V0 = self.m.solve_V0(pb)
        p = pb._replace(V0=V0)
        return p, phi, self.m.observables(phi, p)[2], *self.m.growth(phi, p)

    def reference(self, theta):
        p = self.m.params(theta)
        s8 = self.m.sigma8(theta)
        fs8 = self.m.fsigma8(p, s8 * cm.nu_factor(p, "c_cb") / cm.nu_factor(p, "c_m"))
        return p, jnp.array(0.0), self.m.observables(p)[2], s8 * p.Om0**0.25, fs8

    def __call__(self, theta):
        """p, phi_ini, chi2 of the compressed CMB, sigma8 Om^0.25, f sigma8, sigma8 of CDM+baryons."""
        p, phi, cmb, lens, fs8 = jax.device_get(self.eval(jnp.asarray(theta)))
        p = type(p)(*map(float, p))
        s8_cb = lens / p.Om0**0.25 * float(cm.nu_factor(p, "c_cb") / cm.nu_factor(p, "c_m"))
        r = cmb - data.CMB_MEAN
        return p, float(phi), r @ data.CMB_ICOV @ r, float(lens), fs8, s8_cb


# ---------------- one draw ----------------
KEYS = ["d", "S8", "ln10As", "ns"]


def reweight(planck, J, model, point):
    p, phi, chi2_cmb, lens, fs8, s8_cb = point
    # first pass: where is the best fit in (A_s, n_s, tau)?
    X, _ = cmb_run(planck, model.kind, p, phi, START)
    _, x = marginalise(planck.data - X, planck.icov, np.column_stack([J, -2 * X]), START)
    nu = START + x[:3]
    nu[2] = np.clip(nu[2], 0.02, 0.12)
    # second pass there, now with sigma8 from CLASS
    X, r = cmb_run(planck, model.kind, p, phi, nu, **{"output": "tCl,pCl,lCl,mPk", "P_k_max_h/Mpc": 5})
    amp = sigma8(r["pk_cb"][0]) / s8_cb                   # CLASS / chain
    lens_c = lens / (1 + LENS_CORRECTION[model.kind] * getattr(p, "B", 0.0)**2)
    growth = amp * np.concatenate([[lens_c], fs8])        # lensing amplitude and the 18 RSD points
    # one data vector: Planck bins, lensing, RSD.  Growth scales as sigma8 ~ A_s^(1/2)
    L, n = model.lik, len(X)
    icov = np.zeros((n + len(growth),) * 2)
    icov[:n, :n], icov[n, n], icov[n + 1:, n + 1:] = planck.icov, 1 / data.LENS_ERR**2, L.rsd_icov
    A = np.vstack([np.column_stack([J, -2 * X]), np.outer(growth, [0.5, DLNS8_DNS, 0, 0])])
    resid = np.concatenate([planck.data - X, [data.LENS_OBS], L.rsd_f]) - np.concatenate([np.zeros(n), growth])
    chi2_new, _ = marginalise(resid, icov, A, nu)
    chi2_old = chi2_cmb + float(L.chi2_lens_rsd(lens, fs8))
    return chi2_new - chi2_old, amp * lens / p.Om0**0.25 * np.sqrt(p.Om0 / 0.3), nu[0], nu[1]


def run(a):
    need_class()
    os.makedirs(OUT, exist_ok=True)
    planck, model = Planck(), Model(a)
    J = derivatives(planck)
    chain = np.load(a.chain or os.path.join(HERE, model.chain + ".npz"))
    X = np.column_stack([chain[n] for n in model.names])
    file = os.path.join(OUT, model.name + ".npz")
    done = {}                                             # draw number -> results
    if os.path.exists(file):
        old = np.load(file)
        done = {int(i): row for i, row in zip(old["draw"], np.column_stack([old[k] for k in KEYS]))}
    todo = [int(i) for i in np.random.default_rng(7).permutation(len(X))[:a.draws] if i not in done]
    print(f"{model.name}: {len(done)} draws done, {len(todo)} to do")

    def one(i):
        try:
            return i, reweight(planck, J, model, model(X[i]))
        except RuntimeError as e:
            print(f"draw {i} skipped: {e}")
            return i, None
    for start in range(0, len(todo), 20):                 # save after every 20 draws
        with ThreadPoolExecutor(a.jobs) as ex:
            done.update((i, r) for i, r in ex.map(one, todo[start:start + 20]) if r is not None)
        i = np.array(list(done))
        np.savez(file + ".tmp.npz", draw=i, theta=X[i], names=model.names, **dict(zip(KEYS, np.array(list(done.values())).T)))
        os.replace(file + ".tmp.npz", file)
        print(f"{model.name}: {len(done)} draws done", flush=True)


# ---------------- Table V ----------------
def quantiles(y, w):
    i = np.argsort(y)
    lo, mid, hi = np.interp([0.16, 0.5, 0.84], np.cumsum(w[i]), y[i])
    return f"{mid:7.3f} +{hi - mid:.3f} -{mid - lo:.3f}"


def interval95(y, w):
    i = np.argsort(y)
    lo, hi = np.interp([0.025, 0.975], np.cumsum(w[i]), y[i])
    return f"[{lo:.3f}, {hi:.3f}]".ljust(21)


def table(a):
    def load(name):
        """Results of one fit, its weights, and the change of ln Z."""
        r = dict(np.load(os.path.join(OUT, name + ".npz")))
        w = np.exp(-0.5 * (r["d"] - r["d"].min()))
        return r, w / w.sum(), np.log(w.mean()) - 0.5 * r["d"].min()
    lnZ = json.load(open(os.path.join(OUT, "lnZ_compressed.json")))      # evidences of the chains
    print("data      V    draws  eff.   dlnZ(LCDM)  dlnZ(CPL)  two-sided   alpha                  sum m_nu [eV], 95%"
          "     H0                      S8")
    for sn in ("DES", "Pantheon", "Union3"):
        ref = {}
        for name in ("LambdaCDM", "w0waCDM"):
            ref[name] = lnZ[f"{name}_{sn}"] + load(f"{name}_{sn}")[2]
        for pot in ("exp", "pl"):
            name = f"cdedm_{pot}_{sn}"
            r, w, shift = load(name)
            col = dict(zip(r["names"], r["theta"].T))
            Z, Z2 = lnZ[name] + shift, lnZ[name + "_twosided"] + shift
            print(f"{sn:9s} {pot:4s} {len(w):5d} {1 / (w**2).sum():5.0f} {Z - ref['LambdaCDM']:10.2f} {Z - ref['w0waCDM']:10.2f}"
                  f" {Z2 - ref['w0waCDM']:10.2f}   ", "  ".join([quantiles(col["B"], w), interval95(col["sum_mnu"], w), quantiles(col["H0"], w), quantiles(r["S8"], w)]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("run", "table"))
    ap.add_argument("--model", choices=("cdedm", "cpl", "lcdm"), default="cdedm")
    ap.add_argument("--potential", choices=("exp", "pl"), default="exp")
    ap.add_argument("--sn", choices=("DES", "Pantheon", "Union3"), default="DES")
    ap.add_argument("--chain", help="chain file (default: the output of run_chain.py in this folder)")
    ap.add_argument("--draws", type=int, default=1500)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1), help="CLASS runs at the same time")
    a = ap.parse_args()
    {"run": run, "table": table}[a.what](a)
