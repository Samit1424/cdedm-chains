"""Check the coupled model against the Boltzmann code CLASS (modified for CDEDM).

    python class_check.py                                  # all five checks, DES, exponential
    python class_check.py --potential pl --sn Union3
    python class_check.py --draws 10                       # check 4 and 5 at 10 posterior draws
    python class_check.py --only constraint gauge          # some of the checks

  1 background   H(z) from CLASS against our own solver
  2 constraint   the Einstein energy constraint, which CLASS does not use to evolve the metric
  3 gauge        without coupling, Newtonian and synchronous gauge must give the same C_l^TT
  4 growth       how much the coupling raises sigma8 (CDM+baryons): CLASS against our growth solver
  5 lensing      how much the coupling raises C_L^phiphi, relative to sigma8^2

Checks 1-3 use the posterior median; 4 and 5 use random draws from the chain, and compare each
draw with alpha = 0 at otherwise the same parameters.
Compile CLASS first: cd class_cdedm && make class.  (CLASS_EXE can point to another build.)
"""
import argparse, os
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.interpolate import CubicSpline
import jax, jax.numpy as jnp
import common as cm
import cdedm
from class_tools import need_class, run_class, sigma8

HERE = os.path.dirname(os.path.abspath(__file__))


# ---------------- the five checks ----------------
def check_background(model, solve, theta):
    print("\n1 background: largest |H_CLASS / H_ours - 1|")
    for label, th in (("without neutrinos", theta._replace(sum_mnu=0.0)), ("with neutrinos", theta)):
        p, phi = solve(th)
        b = run_class(model.pot, p, phi, write_background="yes")["background"][0]
        N = -np.log1p(b["z"])
        s = np.argsort(N); s = s[N[s] > -np.log(1101.0)]
        p = jax.tree.map(jnp.asarray, p)
        y = model.background(phi, p, ts=jnp.asarray(N[s]))
        H = np.asarray(jax.vmap(lambda n, f, v: model.E(n, f, v, p))(jnp.asarray(N[s]), y[:, 0], y[:, 1])) * p.H0 / cm.C_KM
        d = np.abs(b["H [1/Mpc]"][s] / H - 1)
        low = b["z"][s] <= 100
        print(f"    {label:18s} z <= 100: {100 * d[low].max():.4f}%    z <= 1100: {100 * d.max():.4f}%")


def check_constraint(model, solve, theta):
    """k^2 phi = -(3/2) a^2 [ delta rho + 3 a H (rho + p) theta / k^2 ], summed over all species."""
    print("\n2 Einstein energy constraint: largest |left / right - 1| for a > 1e-4")
    ks = [1e-3, 5e-3]                      # 1/Mpc
    p, phi = solve(theta)
    r = run_class(model.pot, p, phi, output="mPk", k_output_values=",".join(map(str, ks)), write_background="yes")
    b = r["background"][0]
    N_bg = -np.log1p(b["z"]); order = np.argsort(N_bg)
    for k, y in zip(ks, r["perturbations"]):
        y = {name: col[y["a"] > 1e-4] for name, col in y.items()}
        a = y["a"]
        bg = lambda name: CubicSpline(N_bg[order], b[name][order])(np.log(a))
        d_rho = mom = 0.0                  # mom = sum of (rho + p) theta
        for s, pressure in (("g", bg("(.)rho_g") / 3), ("b", 0.0), ("cdm", 0.0),
                            ("ncdm[0]", bg("(.)p_ncdm[0]")), ("scf", bg("(.)p_scf"))):
            rho = bg("(.)rho_" + s)
            d_rho = d_rho + rho * y["delta_" + s]
            mom = mom + (rho + pressure) * y["theta_" + s]
        left = k**2 * y["phi"]
        right = -1.5 * a**2 * (d_rho + 3 * a * bg("H [1/Mpc]") * mom / k**2)
        print(f"    k = {k:g} / Mpc: {100 * np.abs(left / right - 1).max():.3f}%")


def check_gauge(model, solve, theta):
    print("\n3 gauge, at alpha = 0: largest |C_l^TT(Newtonian) / C_l^TT(synchronous) - 1|")
    p, phi = solve(theta._replace(B=0.0))
    run = lambda g: run_class(model.pot, p, phi, output="tCl,pCl,lCl", lensing="yes", l_max_scalars=2500, gauge=g)["cl"][0]
    with ThreadPoolExecutor(2) as ex:
        new, syn = ex.map(run, ("newtonian", "synchronous"))
    d = np.abs(new["TT"] / syn["TT"] - 1)
    for lo, hi in ((2, 30), (30, 2500)):
        print(f"    {lo} <= l < {hi}: {100 * d[(new['l'] >= lo) & (new['l'] < hi)].max():.3f}%")


def check_growth_lensing(model, solve, draws, jobs=4):
    print(f"\n4 growth and 5 lensing: effect of the coupling at {len(draws)} posterior draws")
    growth = jax.jit(lambda phi, p: model.growth(phi, p)[0])      # sigma8 Om^0.25; Om cancels in the ratio
    points, ours = [], []
    for th in draws:                       # each draw with its coupling, then with alpha = 0
        on, off = solve(th), solve(th._replace(B=0.0))
        points += [on, off]
        ours.append(float(growth(on[1], on[0]) / growth(off[1], off[0])))

    def run(point):
        p, phi = point
        try:
            r = run_class(model.pot, p, phi, output="tCl,pCl,lCl,mPk", lensing="yes", l_max_scalars=1000,
                          **{"P_k_max_h/Mpc": 5})
        except RuntimeError:
            return np.nan, np.nan          # the shooting inside CLASS can fail for the power law at alpha = 0
        cl = r["cl"][0]
        act = (cl["l"] >= 40) & (cl["l"] <= 763)                  # range of the ACT DR6 lensing data
        return sigma8(r["pk_cb"][0]), cl["phiphi"][act]
    with ThreadPoolExecutor(jobs) as ex:
        res = list(ex.map(run, points))
    alpha = np.array([th.B for th in draws])
    s8 = np.array([on[0] / off[0] for on, off in zip(res[::2], res[1::2])])
    lens = np.array([np.mean(on[1] / off[1]) for on, off in zip(res[::2], res[1::2])])
    ours, ok = np.array(ours), np.isfinite(s8)
    print("      alpha   sigma8 boost: CLASS    ours     ours/CLASS-1    C_L^phiphi boost")
    for i in np.where(ok)[0]:
        print(f"      {alpha[i]:.3f}           {100 * (s8[i] - 1):6.2f}%  {100 * (ours[i] - 1):6.2f}%"
              f"      {100 * (ours[i] / s8[i] - 1):+.3f}%         {100 * (lens[i] - 1):6.2f}%")
    if not ok.all():
        print(f"      ({(~ok).sum()} draws skipped: CLASS found no solution)")
    s8, ours, lens, alpha = s8[ok], ours[ok], lens[ok], alpha[ok]
    d = ours / s8 - 1
    print(f"    4 growth:  ours/CLASS - 1 = {100 * d.mean():+.2f}% on average (rms {100 * d.std():.2f}%)")
    # sigma8 Om^0.25 stands in for the lensing amplitude sqrt(C_L); the coupling raises the latter less
    c = np.sum((ours / np.sqrt(lens) - 1) * alpha**2) / np.sum(alpha**4)
    print(f"    5 lensing: the sigma8 proxy overstates the lensing amplitude by {c:.2f} alpha^2")


# ---------------- command line ----------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--potential", choices=("exp", "pl"), default="exp")
    ap.add_argument("--sn", choices=("DES", "Pantheon", "Union3"), default="DES", help="which chain to use")
    ap.add_argument("--chain", help="chain file (default: the output of run_chain.py in this folder)")
    ap.add_argument("--draws", type=int, default=4)
    ap.add_argument("--only", nargs="+", choices=("background", "constraint", "gauge", "growth"),
                    default=("background", "constraint", "gauge", "growth"), help="'growth' runs checks 4 and 5")
    a = ap.parse_args()
    need_class()

    chain = np.load(a.chain or os.path.join(HERE, f"cdedm_{a.potential}_{a.sn}_dynesty_mnu.npz"))
    X = np.column_stack([chain[n] for n in cdedm.NAMES])
    model = cdedm.CDEDM(a.potential, cm.Likelihood("Union3"))     # the supernova set plays no role here

    def solve(th):
        """Fill in V0 and return (parameters, phi_ini)."""
        phi, V0 = model.solve_V0(jax.tree.map(jnp.asarray, th))
        return th._replace(V0=float(V0)), float(phi)

    as_params = lambda x: cdedm.Params(*map(float, x), 0.0)
    median = as_params(np.median(X, axis=0))
    print(f"{a.potential} potential, {a.sn}: median alpha = {median.B:.3f}")
    if "background" in a.only: check_background(model, solve, median)
    if "constraint" in a.only: check_constraint(model, solve, median)
    if "gauge" in a.only: check_gauge(model, solve, median)
    if "growth" in a.only:
        rows = np.random.default_rng(7).permutation(len(X))[:a.draws]
        check_growth_lensing(model, solve, [as_params(X[i]) for i in rows])
