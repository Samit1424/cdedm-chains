"""Run one nested-sampling chain.

    python run_chain.py --model cdedm --potential exp --sn DES             # one-sided alpha in [0, 1]
    python run_chain.py --model cdedm --potential pl  --sn Union3 --twosided
    python run_chain.py --model cpl   --sn Pantheon
    python run_chain.py --model lcdm  --sn DES
    python run_chain.py --model cdedm --potential exp --sn DES --no-rsd --no-lensing   # leave out growth data

Writes the posterior (equal-weight samples) to <name>.npz and the summary
(ln Z, chi2_min, DIC, ...) to results/<name>_stats.json.
"""
import argparse, json, os, pathlib
import multiprocessing as mp
from multiprocessing.pool import ThreadPool
import numpy as np
import jax.numpy as jnp
import dynesty
import common as cm

ap = argparse.ArgumentParser()
ap.add_argument("--model", choices=["cdedm", "cpl", "lcdm"], required=True)
ap.add_argument("--potential", choices=["exp", "pl"], default="exp")
ap.add_argument("--sn", choices=["DES", "Pantheon", "Union3"], required=True)
ap.add_argument("--twosided", action="store_true", help="alpha in [-1, 1] instead of [0, 1]")
ap.add_argument("--no-rsd", action="store_true", help="leave out the RSD data")
ap.add_argument("--no-lensing", action="store_true", help="leave out the ACT DR6 lensing amplitude")
ap.add_argument("--test", action="store_true", help="tiny run to check that everything works")
a = ap.parse_args()

# ---------------- model and prior ----------------
lik = cm.Likelihood(a.sn, lensing=not a.no_lensing, rsd=not a.no_rsd)
common_prior = {"Om0": (0.20, 0.40), "H0": (60.0, 80.0), "wb": (0.010, 0.030),
                "sum_mnu": (0.06, 1.00), "N_eff": (2.00, 4.50)}
if a.model == "cdedm":
    import cdedm
    model = cdedm.CDEDM(a.potential, lik)
    names = cdedm.NAMES
    # lambda: the power law has no gauge/flatness solution above 1.5
    prior = dict(common_prior, A=(0.01, 9.00) if a.potential == "exp" else (0.01, 1.50),
                 B=(-1.0, 1.0) if a.twosided else (0.0, 1.0))
    name = f"cdedm_{a.potential}_{a.sn}_dynesty_mnu" + ("_twosided" if a.twosided else "")
else:
    import cpl
    model = cpl.CPL(lik, lcdm=a.model == "lcdm")
    names = model.names
    prior = dict(common_prior, w0=(-2.0, 0.0), wa=(-2.0, 2.0))
    name = ("LambdaCDM" if a.model == "lcdm" else "w0waCDM") + f"_dynesty_{a.sn}_mnu"
name += "_norsd" * a.no_rsd + "_nolens" * a.no_lensing
if a.test:
    name += "_TEST"
lo, hi = np.array([prior[n] for n in names]).T


def loglike(theta):
    h2 = (theta[names.index("H0")] / 100)**2
    # CDM density must stay positive
    if theta[0] - theta[names.index("wb")] / h2 - theta[names.index("sum_mnu")] / (cm.MNU_93 * h2) <= 1e-4:
        return -np.inf
    c2 = float(model.chi2(jnp.asarray(theta)))
    return -0.5 * c2 if np.isfinite(c2) else -np.inf


# ---------------- dynamic nested sampling ----------------
two = a.twosided
nlive, nbatch, maxbatch, n_eff = ((50, 25, 2, 200) if a.test else
                                  (2000, 500, 10, 10000) if two else (1000, 500, 6, 5000))
ncpu = int(os.environ.get("SLURM_CPUS_PER_TASK", max(1, mp.cpu_count() - 1)))
with ThreadPool(ncpu) as pool:
    s = dynesty.DynamicNestedSampler(loglike, lambda u: lo + (hi - lo) * np.asarray(u), len(names),
                                     bound="multi", sample="rwalk", walks=15 if a.test else 30,
                                     pool=pool, queue_size=ncpu)
    s.run_nested(nlive_init=nlive, nlive_batch=nbatch, maxbatch=maxbatch, n_effective=n_eff,
                 dlogz_init=1.0 if a.test else 0.01, wt_kwargs={"pfrac": 0.8}, print_progress=True)
res = s.results
lnZ, lnZerr = float(res.logz[-1]), float(res.logzerr[-1])

# ---------------- equal-weight posterior and derived quantities ----------------
w = np.exp(res.logwt - res.logz[-1]); w /= w.sum()
pick = np.random.default_rng(42).choice(len(w), size=len(w), p=w)
X, logl = np.asarray(res.samples)[pick], np.asarray(res.logl)[pick]
out = {n: X[:, i] for i, n in enumerate(names)}
if a.model == "cdedm":                                   # V0 (derived)
    with ThreadPool(ncpu) as pool:
        out["V0"] = np.array(pool.map(lambda t: float(model.solve_V0(
            cdedm.Params(*map(jnp.asarray, t), jnp.asarray(0.0)))[1]), X))
else:                                                    # sigma8 and S8 (derived)
    out["sigma8"] = np.array([float(model.sigma8(jnp.asarray(t))) for t in X])
    out["S8"] = out["sigma8"] * np.sqrt(X[:, 0] / 0.3)
np.savez(f"{name}.npz", **out)

# ---------------- summary ----------------
k = len(names)
chi2_min = -2 * float(logl.max())
D_bar = float(np.mean(-2 * logl))
dof = lik.n_data - k
stats = {"model": a.model, "potential": a.potential if a.model == "cdedm" else None, "dataset": a.sn,
         "twosided": two, "lensing": not a.no_lensing, "rsd": not a.no_rsd, "ln_Z": round(lnZ, 4), "ln_Z_err": round(lnZerr, 4),
         "N_data_eff": lik.n_data, "k_par": k, "dof": dof,
         "chi2_min": round(chi2_min, 4), "chi2_red": round(chi2_min / dof, 6),
         "AIC": round(2 * k + chi2_min, 4), "BIC": round(k * np.log(lik.n_data) + chi2_min, 4),
         "D_bar": round(D_bar, 4), "p_D": round(D_bar - chi2_min, 4), "DIC": round(2 * D_bar - chi2_min, 4),
         "best_fit": {n: {"median": float(np.median(v)), "sigma_lo": float(np.median(v) - np.percentile(v, 16)),
                          "sigma_hi": float(np.percentile(v, 84) - np.median(v))} for n, v in out.items()}}
pathlib.Path("results").mkdir(exist_ok=True)
json.dump(stats, open(f"results/{name}_stats.json", "w"), indent=2)
print(json.dumps({k_: stats[k_] for k_ in ["ln_Z", "ln_Z_err", "chi2_min", "chi2_red", "DIC"]}))
