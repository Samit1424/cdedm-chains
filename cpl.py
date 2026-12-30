"""Reference models: w0waCDM (CPL, w = w0 + wa (1 - a)) and LCDM (w0 = -1, wa = 0).
Sampled: Om0, H0, omega_b, [w0, wa], sum m_nu, N_eff."""
from typing import NamedTuple
import numpy as np
import jax, jax.numpy as jnp
import common as cm
from common import C_KM, N_INI, densities


class Params(NamedTuple):
    Om0: float; H0: float; wb: float; w0: float; wa: float; sum_mnu: float; N_eff: float


class CPL:
    def __init__(self, lik, lcdm=False):
        self.L, self.lcdm = lik, lcdm
        self.names = ["Om0", "H0", "wb", "sum_mnu", "N_eff"] if lcdm else ["Om0", "H0", "wb", "w0", "wa", "sum_mnu", "N_eff"]
        zs = np.sort(np.unique(np.concatenate([np.asarray(lik.z_sn), cm.data.Z_BAO_DV, cm.data.Z_BAO_DMDH,
                                               [0.0, cm.Z_INI]])))[::-1]
        idx = lambda zq: np.array([np.where(np.isclose(zs, z, atol=1e-10))[0][0] for z in np.atleast_1d(zq)]) + 1
        self.z_grid, self.N_grid = jnp.asarray(zs), jnp.asarray(-np.log1p(zs))
        self.i_sn, self.i_dv, self.i_dmdh = idx(np.asarray(lik.z_sn)), idx(cm.data.Z_BAO_DV), idx(cm.data.Z_BAO_DMDH)
        self.i_0 = idx(0.0)[0]
        self.chi2 = jax.jit(self.chi2)
        self.sigma8 = jax.jit(self.sigma8)

    def params(self, theta):
        if self.lcdm:
            O, H, w, m, n = theta
            return Params(O, H, w, -1.0, 0.0, m, n)
        return Params(*theta)

    # ---------- background ----------
    def rho_de(self, N, p):
        """Omega_DE(N); flatness fixes today's value."""
        Od = jnp.maximum(1 - p.Om0 - densities(p)[3], 0.0)
        return Od * jnp.exp(jnp.clip(-3 * (1 + p.w0 + p.wa) * N - 3 * p.wa * (1 - jnp.exp(N)), -300, 300))

    def drho_de(self, N, p):
        return -3 * (1 + p.w0 + p.wa * (1 - jnp.exp(N))) * self.rho_de(N, p)

    def E(self, N, p):
        Ob, Onu, Oc, Og = densities(p)
        return jnp.sqrt(jnp.maximum((Oc + Ob) * jnp.exp(-3 * N) + Og * jnp.exp(-4 * N)
                                    + cm.omega_nu(N, p) + self.rho_de(N, p), 1e-30))

    def observables(self, p):
        Ob, Onu, Oc, Og = densities(p)
        h2 = (p.H0 / 100)**2
        omcb = (p.Om0 - Onu) * h2                                         # CDM + baryons
        zs = cm.z_star(p.wb, omcb)
        Ns = -jnp.log1p(zs)
        Nsv = jnp.maximum(Ns, self.N_grid[0] + 1e-7)                      # z_* above 1100: add the gap below
        Nf = jnp.concatenate([self.N_grid[:1], Nsv[None], self.N_grid[1:]])
        rhs = lambda N, Y, _: jnp.nan_to_num(jnp.stack([jnp.exp(-N) / (self.E(N, p) * p.H0)]),
                                             nan=0.0, posinf=1e5, neginf=-1e5)
        L = cm.solve(rhs, jnp.zeros(1), N_INI, 0.0, rtol=1e-7, atol=1e-9, ts=Nf, steps=30000)[:, 0]
        gx, gw = (jnp.asarray(a) for a in np.polynomial.legendre.leggauss(8))
        Nq = 0.5 * (Ns + Nsv) + 0.5 * (Nsv - Ns) * gx
        L = L.at[1].add(-0.5 * (Nsv - Ns) * jnp.sum(gw * jnp.exp(-Nq) / (self.E(Nq, p) * p.H0)))
        H = self.E(Nf, p) * p.H0
        DC = C_KM * (L[self.i_0] - L)
        mu = 5 * jnp.log10(jnp.maximum((1 + self.z_grid[self.i_sn - 1]) * DC[self.i_sn], 1e-30)) + 25
        def r_from(zlo):                                                  # int c_s/H dz, z_lo -> 1e6
            u = jnp.linspace(jnp.log1p(zlo), jnp.log1p(1e6), 384)
            return jnp.trapezoid(cm.sound_speed_over_H(u, p.wb, self.E(-u, p) * p.H0), u)
        rs, rd = cm.RS_CAL * r_from(zs), cm.RD_CAL * r_from(cm.z_drag(p.wb, omcb))
        DV = (self.z_grid[self.i_dv - 1] * DC[self.i_dv]**2 * C_KM / H[self.i_dv])**(1 / 3) / rd
        bao = jnp.concatenate([DV, DC[self.i_dmdh] / rd, C_KM / H[self.i_dmdh] / rd])
        cmb = jnp.stack([jnp.sqrt(p.Om0) * p.H0 / C_KM * DC[1], jnp.pi * DC[1] / rs, p.wb, Oc * h2, p.N_eff])
        return mu, bao, cmb

    # ---------- growth (scale independent) ----------
    def sigma8(self, theta):
        """Total-matter sigma8: CosmoPower LCDM P(k) times (D_CPL/D_LCDM)^2."""
        p = self.params(theta)
        Ob, Onu, Oc, Og = densities(p)
        Pk = cm.pk_today(p, jnp.maximum(p.Om0 * (p.H0 / 100)**2 - p.wb - p.sum_mnu / cm.MNU_93, 1e-6))
        if not self.lcdm:
            Pk = Pk * (cm.growth_lcdm(p, lambda N: self.rho_de(N, p), lambda N: self.drho_de(N, p))
                       / cm.growth_lcdm(p))**2
        return cm.sigma8_trapz(p, Pk)

    def fsigma8(self, p, s8):
        """AP-corrected f sigma8 at the RSD redshifts; s8 is the CDM+baryon sigma8 today."""
        Ob, Onu, Oc, Og = densities(p)
        dlnE = lambda N: (jnp.log(self.E(N + 1e-4, p)) - jnp.log(self.E(N - 1e-4, p))) / 2e-4
        def rhs(N, Y, _):
            E2 = jnp.maximum(self.E(N, p)**2, 1e-30)
            return jnp.stack([Y[1], -(2 + dlnE(N)) * Y[1] + 1.5 / E2 * (p.Om0 - Onu) * jnp.exp(-3 * N) * Y[0]])
        a = np.exp(N_INI)
        Y = cm.solve(rhs, jnp.array([a, a]), N_INI, 0.0, ts=cm.RSD_N)
        fs8 = cm.at_rsd_z(self.L, s8 * Y[:, 1] / jnp.maximum(Y[-1, 0], 1e-30))
        HN = jax.vmap(lambda n: self.E(n, p))(cm.RSD_N) * p.H0
        g = jnp.exp(-cm.RSD_N) / HN
        chi = C_KM * jnp.concatenate([jnp.zeros(1), jnp.cumsum(0.5 * (g[1:] + g[:-1]) * jnp.diff(cm.RSD_N))])
        q = cm.at_rsd_z(self.L, HN) * cm.at_rsd_z(self.L, chi[-1] - chi) / jnp.maximum(self.L.rsd_Hfid * self.L.rsd_chifid * C_KM, 1e-30)
        return fs8 * q

    def chi2(self, theta):
        p = self.params(theta)
        mu, bao, cmb = self.observables(p)
        c2 = self.L.chi2_sn(mu) + self.L.chi2_bao_cmb(bao, cmb)
        if self.L.use_growth:
            s8 = self.sigma8(theta)
            fs8 = self.fsigma8(p, s8 * cm.nu_factor(p, "c_cb") / cm.nu_factor(p, "c_m"))
            c2 = c2 + self.L.chi2_lens_rsd(s8 * p.Om0**0.25, fs8)
        return jnp.where(jnp.isfinite(c2), c2, 1e30)
