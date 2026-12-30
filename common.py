"""Pieces shared by every model: neutrinos, sound horizon, z_*, z_drag, linear P(k),
the reference LCDM growth, and the chi^2 of each data set.

Units: H0 in km/s/Mpc, N = ln a, distances in Mpc.  A model supplies E(N) = H/H0.
"""
import os, json
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("EQX_ON_ERROR", "nan")
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import diffrax as dfx
from cosmopower_jax.cosmopower_jax import CosmoPowerJAX
import data

C_KM = 299792.458
OGAMMA_H2 = 2.47e-5                       # photons
MNU_93 = 93.14                            # Omega_nu h^2 = sum m_nu / 93.14 eV
P_NU = 1.83                               # relativistic -> non-relativistic interpolation
NS, LN10AS = 0.9649, 3.044                # fixed primordial spectrum
FRAC_SYS = float(np.hypot(0.5 * 0.014, 0.9 * 0.0042))   # amplitude error from fixing A_s, n_s
Z_INI = 1100.0
N_INI = float(np.log(1.0 / (1.0 + Z_INI)))


# ---------------- density parameters today ----------------
def densities(p):
    """Omega_b, Omega_nu, Omega_cdm, Omega_gamma today (Om0 includes massive neutrinos)."""
    h2 = (p.H0 / 100.0)**2
    Ob, Onu = p.wb / h2, p.sum_mnu / (MNU_93 * h2)
    return Ob, Onu, p.Om0 - Ob - Onu, OGAMMA_H2 / h2


def _nu_y(N, p):
    h2 = (p.H0 / 100.0)**2
    Onu0 = p.sum_mnu / (MNU_93 * h2)
    Orel = (7 / 8) * (4 / 11)**(4 / 3) * p.N_eff * OGAMMA_H2 / h2
    return Onu0, jnp.where(Onu0 > 1e-12, Orel / Onu0 * jnp.exp(-N), 0.0)


def omega_nu(N, p):
    """Massive neutrinos: radiation-like early, matter-like late."""
    Onu0, y = _nu_y(N, p)
    return Onu0 * jnp.exp(-3 * N) * (1 + y**P_NU)**(1 / P_NU)


def domega_nu(N, p):
    Onu0, y = _nu_y(N, p)
    yp = y**P_NU
    return Onu0 * jnp.exp(-3 * N) * (1 + yp)**(1 / P_NU) * (-3 - yp / (1 + yp + 1e-30))


# ---------------- recombination and drag (Hu & Sugiyama; Eisenstein & Hu) ----------------
def z_star(wb, omh2):
    g1 = 0.0738 * wb**-0.238 / (1 + 39.5 * wb**0.763)
    g2 = 0.560 / (1 + 21.1 * wb**1.81)
    return 1048.0 * (1 + 0.00124 * wb**-0.738) * (1 + g1 * omh2**g2)


def z_drag(wb, omh2):
    b1 = 0.313 * omh2**-0.419 * (1 + 0.607 * omh2**0.674)
    b2 = 0.238 * omh2**0.223
    return 1291.0 * omh2**0.251 / (1 + 0.659 * omh2**0.828) * (1 + b1 * wb**b2)


def sound_speed_over_H(u, wb, H):
    """c_s/H (1+z), the integrand of r_s in u = ln(1+z)."""
    z = jnp.expm1(u)
    return C_KM / jnp.sqrt(3 * (1 + 3 * wb / (4 * OGAMMA_H2) / (1 + z))) / H * (1 + z)


# r_s and r_d are integrated with each model's own H(z) and then multiplied by these two
# constants, which make the same quadrature reproduce CAMB at the Planck 2018 LCDM point.
def _calibration():
    om, wb, m = 0.3158 * 0.6732**2 - 0.06 / MNU_93, 0.022383, 0.06 / MNU_93
    orel = (7 / 8) * (4 / 11)**(4 / 3) * 3.044 * OGAMMA_H2
    def rs(zlo):
        u = np.linspace(np.log1p(zlo), np.log1p(1e6), 2048); z = np.expm1(u)
        nu = m * (1 + z)**3 * (1 + (orel / m * (1 + z))**P_NU)**(1 / P_NU)
        H = 100 * np.sqrt(om * (1 + z)**3 + OGAMMA_H2 * (1 + z)**4 + nu)
        return np.trapezoid(np.asarray(sound_speed_over_H(u, wb, H)), u)
    return 144.411 / rs(float(z_star(wb, om))), 147.067 / rs(float(z_drag(wb, om)))
RS_CAL, RD_CAL = _calibration()


# ---------------- linear power spectrum (CosmoPower, LCDM-trained) ----------------
EMU = CosmoPowerJAX(probe="mpk_lin")
K_EMU = jnp.asarray(EMU.modes)                          # 1/Mpc
_NU_FIT = json.load(open(os.path.join(os.path.dirname(__file__), "nu_calib_fit.json")))


def nu_factor(p, which):
    """CLASS-calibrated sigma8 ratio with/without massive neutrinos: 'c_m' total matter, 'c_cb' CDM+baryons."""
    h, fnu = p.H0 / 100, p.sum_mnu / MNU_93 / (p.Om0 * (p.H0 / 100)**2)
    x = jnp.stack([1.0, p.Om0 - 0.3, h - 0.7, (p.wb - 0.0224) * 100, fnu, fnu**2,
                   fnu * (p.Om0 - 0.3), fnu * (h - 0.7)])
    return jnp.exp(x @ jnp.asarray(_NU_FIT[which]))


def pk_today(p, omega_cdm):
    """P(k, z=0) in (Mpc/h)^3 on k/h = K_EMU/h, total matter (neutrino factor F_m^2)."""
    h = p.H0 / 100
    Pk = EMU.predict(jnp.array([p.wb, omega_cdm, h, NS, LN10AS, 0.0])) * h**3
    return Pk * nu_factor(p, "c_m")**2


def tophat(x):
    xs = jnp.where(jnp.abs(x) > 1e-4, x, 1.0)
    return jnp.where(jnp.abs(x) > 1e-4, 3 * (jnp.sin(xs) - xs * jnp.cos(xs)) / xs**3, 1.0)


def sigma8_trapz(p, Pk):
    """sigma8 from P(k) on the 420 emulator modes."""
    kh = K_EMU / (p.H0 / 100)
    return jnp.sqrt(jnp.trapezoid(kh**2 * Pk * tophat(8 * kh)**2, x=kh) / (2 * jnp.pi**2))


def solve(rhs, y0, t0, t1, args=None, rtol=1e-6, atol=1e-8, dt0=1e-3, ts=None, steps=50000):
    """Tsit5 with an adaptive step; returns the state at t1, or at the times ts."""
    sol = dfx.diffeqsolve(dfx.ODETerm(rhs), dfx.Tsit5(), t0=t0, t1=t1, dt0=dt0, y0=y0, args=args,
                          stepsize_controller=dfx.PIDController(rtol=rtol, atol=atol),
                          saveat=dfx.SaveAt(ts=ts) if ts is not None else dfx.SaveAt(t1=True),
                          max_steps=steps, throw=False)
    return sol.ys if ts is not None else sol.ys[0]


def growth_lcdm(p, rho_de=None, drho_de=None):
    """Growth D(z=0)/a_ini of CDM+baryons with a smooth dark energy (Lambda by default).
    Neutrinos add to H but not to the source."""
    Ob, Onu, Oc, Og = densities(p)
    Od = jnp.maximum(1 - p.Om0 - Og, 0.0)
    rho_de = rho_de or (lambda N: Od)
    drho_de = drho_de or (lambda N: 0.0)
    def rhs(N, Y, _):
        rm, rr = (Oc + Ob) * jnp.exp(-3 * N), Og * jnp.exp(-4 * N)
        E2 = jnp.maximum(rm + rr + omega_nu(N, p) + rho_de(N), 1e-30)
        dE2 = -3 * rm - 4 * rr + domega_nu(N, p) + drho_de(N)
        return jnp.stack([Y[1], -(2 + dE2 / (2 * E2)) * Y[1] + 1.5 / E2 * rm * Y[0]])
    a = np.exp(N_INI)
    return solve(rhs, jnp.array([a, a]), N_INI, 0.0)[0] / a


# ---------------- data and chi^2 ----------------
class Likelihood:
    """SN (marginalised over M), BAO, compressed CMB, and lensing + RSD with one shared amplitude error.
    lensing=False or rsd=False leaves that data set out (zero inverse covariance)."""
    def __init__(self, sn, lensing=True, rsd=True):
        self.use_growth = lensing or rsd
        self.lens_icov = float(lensing) / data.LENS_ERR**2
        z, mu, cinv = data.load_sn(sn)
        self.n_sn = len(z)
        self.z_sn, self.mu_sn, self.cinv_sn = jnp.array(z), jnp.array(mu), jnp.array(cinv)
        self.sum_cinv = float(np.ones(len(z)) @ cinv @ np.ones(len(z)))
        zr, fr, icov, om, h0 = data.load_rsd()
        self.rsd_z, self.rsd_f, self.rsd_icov = jnp.array(zr), jnp.array(fr), jnp.array(icov) * float(rsd)
        # fiducial H and comoving distance of each RSD point, for the Alcock-Paczynski factor
        Ef = lambda zz, o: np.sqrt(o * (1 + zz)**3 + 1 - o)
        grid = [np.linspace(0, z, 256) for z in zr]
        self.rsd_Hfid = jnp.array(h0 * Ef(zr, om))
        self.rsd_chifid = jnp.array([np.trapezoid(1 / (h * Ef(g, o)), g) for g, o, h in zip(grid, om, h0)])
        self.n_data = (self.n_sn - 1) + len(data.BAO_OBS) + 5 + lensing + rsd * len(data.GOLD)

    def chi2_sn(self, mu):
        r = self.mu_sn - mu
        Cr = self.cinv_sn @ r
        return r @ Cr - jnp.sum(Cr)**2 / self.sum_cinv

    @staticmethod
    def chi2_bao_cmb(bao, cmb):
        rb, rc = data.BAO_OBS - bao, cmb - data.CMB_MEAN
        return rb @ data.BAO_ICOV @ rb + rc @ data.CMB_ICOV @ rc

    def chi2_lens_rsd(self, s8_lens, fs8_ap):
        """Lensing datum stacked on the 18 RSD points; the common amplitude error FRAC_SYS
        is a rank-1 term, inverted with Sherman-Morrison (plus its log-determinant)."""
        pl = s8_lens
        rl, rr = data.LENS_OBS - pl, self.rsd_f - fs8_ap
        il, f2 = self.lens_icov, FRAC_SYS**2
        Cir, Civ = self.rsd_icov @ rr, self.rsd_icov @ fs8_ap
        rCr = rl**2 * il + rr @ Cir
        rCv = rl * pl * il + fs8_ap @ Cir
        vCv = pl**2 * il + fs8_ap @ Civ
        den = 1 + f2 * vCv
        return rCr - f2 * rCv**2 / den + jnp.log(den)


# f sigma8 is evaluated on this uniform grid in N and interpolated to the data
RSD_N = jnp.linspace(-np.log(1 + 2.1), 0.0, 384)
RSD_Z = jnp.exp(-RSD_N) - 1


def at_rsd_z(L, x):
    return jnp.interp(L.rsd_z, RSD_Z[::-1], x[::-1])
