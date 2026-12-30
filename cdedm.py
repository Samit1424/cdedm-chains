"""Coupled dark matter - dark energy (CDEDM).

Scalar field phi with potential V(phi) (exponential or inverse power law); the CDM mass
runs as f(phi) = exp(beta phi), beta = alpha / sqrt(8 pi), units 8 pi G = 1.
Sampled: Om0, H0, omega_b, lambda (A), alpha (B), sum m_nu, N_eff.  V0 is solved for:
the gauge phi(z=0) = 1 and flatness fix (phi_ini, V0) at every point.
"""
from typing import NamedTuple
import numpy as np
import jax, jax.numpy as jnp
import common as cm
from common import C_KM, N_INI, densities

SQRT_8PI = jnp.sqrt(8.0 * jnp.pi)
Z_BG = 1.0e5                                  # background starts here (radiation era)
N_BG = float(np.log(1.0 / (1.0 + Z_BG)))
NAMES = ["Om0", "H0", "wb", "A", "B", "sum_mnu", "N_eff"]


class Params(NamedTuple):
    Om0: float; H0: float; wb: float; A: float; B: float; sum_mnu: float; N_eff: float; V0: float


class CDEDM:
    def __init__(self, potential, lik):
        self.pot, self.L = potential, lik
        # one ODE solve gives all distances: save at the SN and BAO redshifts, z = 0 and Z_BG
        zs = np.sort(np.unique(np.concatenate([np.asarray(lik.z_sn), data_z(), [0.0, Z_BG]])))[::-1]
        idx = lambda zq: np.array([np.where(np.isclose(zs, z, atol=1e-10))[0][0] for z in np.atleast_1d(zq)]) + 2
        self.z_grid, self.N_grid = jnp.asarray(zs), jnp.asarray(-np.log1p(zs))
        self.i_sn, self.i_dv, self.i_dmdh = idx(np.asarray(lik.z_sn)), idx(cm.data.Z_BAO_DV), idx(cm.data.Z_BAO_DMDH)
        self.i_0 = idx(0.0)[0]
        self.chi2 = jax.jit(self.chi2)
        self.solve_V0 = jax.jit(self.solve_V0)

    # ---------- potential and coupling ----------
    def V(self, phi, p):
        if self.pot == "exp":
            return p.V0 * jnp.exp(-p.A * phi / SQRT_8PI)
        return p.V0 * jnp.maximum(phi, 1e-10)**(-p.A)

    def dV(self, phi, V, p):
        return -(p.A / SQRT_8PI) * V if self.pot == "exp" else -(p.A / jnp.maximum(phi, 1e-10)) * V

    def d2V(self, phi, V, p):
        return (p.A / SQRT_8PI)**2 * V if self.pot == "exp" else p.A * (p.A + 1) * V / jnp.maximum(phi**2, 1e-20)

    @staticmethod
    def f_ratio(phi, p):                       # m_c(phi) / m_c(today)
        return jnp.exp(p.B * phi / SQRT_8PI) / jnp.exp(p.B / SQRT_8PI)

    # ---------- background ----------
    def E(self, N, phi, v, p):
        Ob, Onu, Oc, Og = densities(p)
        Od = (0.5 * v**2 + self.V(phi, p)) / (3 * p.H0**2)
        return jnp.sqrt(jnp.maximum((Oc * self.f_ratio(phi, p) + Ob) * jnp.exp(-3 * N)
                                    + Og * jnp.exp(-4 * N) + cm.omega_nu(N, p) + Od, 1e-30))

    def bg_rhs(self, N, Y, p):
        """Y = (phi, v = dphi/dt, L = int e^-N/H dN)."""
        phi, v, _ = Y
        H = self.E(N, phi, v, p) * p.H0
        Oc = densities(p)[2]
        src = 3 * p.H0**2 * Oc * jnp.exp(-3 * N) * (p.B / SQRT_8PI) * self.f_ratio(phi, p)
        out = jnp.stack([v / H, (-3 * H * v - self.dV(phi, self.V(phi, p), p) - src) / H, jnp.exp(-N) / H])
        return jnp.nan_to_num(out, nan=0.0, posinf=1e5, neginf=-1e5)

    def v_attractor(self, phi, p):
        """Initial velocity on the attractor d^2phi/dN^2 = 0:  v = -(V' + coupling)/(H (3 + dlnE/dN)).
        dlnE/dN contains v itself, so it is iterated (4 passes, converged to ~1e-12)."""
        Ob, Onu, Oc, Og = densities(p)
        a3, beta = (1 + Z_BG)**3, p.B / SQRT_8PI
        fr = self.f_ratio(phi, p)
        dV = self.dV(phi, self.V(phi, p), p)
        coup = 3 * p.H0**2 * Oc * a3 * beta * fr
        Oce, Obe, Oge = Oc * fr * a3, Ob * a3, Og * (1 + Z_BG)**4
        dnu = cm.domega_nu(N_BG, p)
        v, dlnE = 0.0, 0.0
        for _ in range(4):
            H = self.E(N_BG, phi, v, p) * p.H0
            dphi = v / H
            dE2 = Oce * (beta * dphi - 3) - 3 * Obe - 4 * Oge + (v * v * dlnE + dV * dphi) / (3 * p.H0**2) + dnu
            dlnE = dE2 / (2 * (H / p.H0)**2)
            v = -(dV + coup) / (H * (3 + dlnE))
        return v

    def background(self, phi_ini, p, t1=0.0, ts=None, rtol=1e-7, atol=1e-9, dt0=1e-3, steps=60000):
        y0 = jnp.stack([phi_ini, self.v_attractor(phi_ini, p), 0.0])
        return cm.solve(self.bg_rhs, y0, N_BG, t1, p, rtol, atol, dt0, ts, steps)

    # ---------- gauge phi(0) = 1 and flatness: find phi_ini and V0 ----------
    def shoot(self, phi_ini, p, coarse=False):
        """(phi(0) - 1, v(0))."""
        y = (self.background(phi_ini, p, rtol=1e-4, atol=1e-6, dt0=1e-2, steps=15000) if coarse
             else self.background(phi_ini, p, rtol=1e-6, atol=1e-8, steps=40000))
        return y[0] - 1.0, y[1]

    PHI_GRID = jnp.exp(jnp.linspace(np.log(0.02), np.log(8.0), 40))

    def bracket(self, p, grid=None):
        """Bracket of the physical root: the LAST sign change of phi(0)-1 on a log grid in phi_ini."""
        g = self.PHI_GRID if grid is None else grid
        r = jax.vmap(lambda x: self.shoot(x, p, coarse=True)[0])(g)
        ok = jnp.isfinite(r)
        s = jnp.sign(jnp.where(ok, r, 0.0))
        j = jnp.max(jnp.where((s[:-1] * s[1:] < 0) & ok[:-1] & ok[1:], jnp.arange(len(g) - 1), -1))
        i = jnp.clip(j, 0, len(g) - 2)
        return g[i], g[i + 1], j >= 0

    def bracket_fast(self, p):
        """Same bracket, but try phi_ini > 0.5 first (small phi_ini needs very stiff shots)."""
        hi = self.PHI_GRID[int(np.searchsorted(np.asarray(self.PHI_GRID), 0.5)):]
        lo, up, ok = self.bracket(p, hi)
        return jax.lax.cond(ok, lambda _: (lo, up, ok), lambda _: self.bracket(p), None)

    def bisect(self, p, lo, hi, coarse=False):
        r_lo = self.shoot(lo, p, coarse)[0]
        def body(s, _):
            a, b, ra = s
            m = 0.5 * (a + b)
            rm = self.shoot(m, p, coarse)[0]
            same = ra * rm > 0
            return (jnp.where(same, m, a), jnp.where(same, b, m), jnp.where(same, rm, ra)), None
        (a, b, _), _ = jax.lax.scan(body, (lo, hi, r_lo), length=12 if coarse else 24)
        return 0.5 * (a + b)

    def root(self, p):
        lo, hi, ok = self.bracket(p)
        return jnp.where(ok, self.bisect(p, lo, hi), jnp.nan)

    def solve_V0(self, pb):
        """Returns (phi_ini, V0), NaN if no solution.  Newton in (ln phi_ini, ln V0) on
        [phi(0) - 1 = 0, Omega_phi(0) = target]; if it fails, a slower fixed-point iteration."""
        Ob, Onu, Oc, Og = densities(pb)
        T = 3 * pb.H0**2 * (1 - pb.Om0 - Og)               # 3 H0^2 Omega_DE needed for flatness
        sh = self.V(jnp.array(1.0), pb._replace(V0=jnp.array(1.0)))   # V(phi = 1) / V0
        P = lambda V0: pb._replace(V0=V0)

        def F(x):
            V0 = jnp.exp(x[1]) * T / sh
            r, v = self.shoot(jnp.exp(x[0]), P(V0))
            return jnp.array([r, (0.5 * v**2 + V0 * sh) / T - 1])

        def newton(c):
            i, x, _ = c
            e = 1e-4
            Y = jax.vmap(F)(jnp.stack([x, x + jnp.array([e, 0.0]), x + jnp.array([0.0, e])]))
            d = jnp.clip(jnp.nan_to_num(jnp.linalg.solve(((Y[1:] - Y[0]) / e).T, -Y[0])), -0.3, 0.3)
            return i + 1, x + d, jnp.max(jnp.abs(d))

        lo, hi, ok = self.bracket_fast(P(T / sh))
        x0 = jnp.array([jnp.log(self.bisect(P(T / sh), lo, hi, coarse=True)), 0.0])
        _, x, d = jax.lax.while_loop(lambda c: (c[0] < 10) & (c[2] > 1e-8), newton, (0, x0, 1.0))
        res = F(x)
        phi, V0 = jnp.exp(x[0]), jnp.exp(x[1]) * T / sh
        lo2, hi2, ok2 = self.bracket_fast(P(V0))
        good = (ok & ok2 & (phi >= lo2 * (1 - 1e-9)) & (phi <= hi2 * (1 + 1e-9)) & (d < 1e-6)
                & (jnp.abs(res[0]) < 1e-6) & (jnp.abs(res[1]) < 1e-6))

        return jax.lax.cond(good, lambda _: (phi, V0), lambda _: self.solve_V0_slow(pb), None)

    def solve_V0_slow(self, pb):
        """Fallback: secant iteration on g(V0) = V0 - (T - v0^2/2)/sh = 0 (flatness), with
        phi_ini re-solved by bisection inside a bracket at each step.  If the bracket goes stale
        (the root moves out of it as V0 changes) it is rescanned; a last polish uses full roots."""
        H2 = 3 * pb.H0**2
        Om = 1 - pb.Om0 - densities(pb)[3]
        T = H2 * Om
        sh = self.V(jnp.array(1.0), pb._replace(V0=jnp.array(1.0)))
        P = lambda V0: pb._replace(V0=V0)
        ferr = lambda V0, v: jnp.abs((0.5 * v**2 + V0 * sh) / H2 - Om)
        g = lambda V0, v: V0 - (T - 0.5 * v**2) / sh

        def secant(V0s, v0s, lo, hi):
            def at(V0):                                   # coarse root in the fixed bracket
                ph = self.bisect(P(V0), lo, hi, coarse=True)
                r, v = self.shoot(ph, P(V0), coarse=True)
                return ph, v, r
            def body(c):
                i, Vp, gp, Vc, gc, ph, v, r, fe, stall = c
                den = gc - gp
                ok = jnp.abs(den) > 1e-30
                sec = -gc * (Vc - Vp) / jnp.where(ok, den, 1.0)
                step = jnp.clip(jnp.where(ok & jnp.isfinite(sec), sec, -gc), -0.5 * Vc, 0.5 * Vc)
                Vn = jnp.maximum(Vc + step, 1e-8)
                phn, vn, rn = at(Vn)
                fen = ferr(Vn, vn)
                return (i + 1, Vc, gc, Vn, g(Vn, vn), phn, vn, rn, fen, jnp.where(fen < 0.97 * fe, 0, stall + 1))
            gs = g(V0s, v0s)
            Vb = jnp.maximum(V0s - gs, 1e-8)
            phb, vb, rb = at(Vb)
            c = (0, V0s, gs, Vb, g(Vb, vb), phb, vb, rb, ferr(Vb, vb), 0)
            c = jax.lax.while_loop(lambda c: (c[0] < 30) & (c[8] > 1e-5) & (c[9] < 5), body, c)
            return c[3], c[5], c[6], c[8], jnp.abs(c[7])        # V0, phi, v0, flat err, gauge err

        lo0, hi0, _ = self.bracket(P(T / sh))
        ph0 = self.bisect(P(T / sh), lo0, hi0)
        s1 = secant(T / sh, self.shoot(ph0, P(T / sh))[1], lo0, hi0)

        def rescan(_):                                    # two more passes with a fresh bracket
            s = s1
            for _ in range(2):
                lo, hi, ok = self.bracket(P(s[0]))
                n = secant(s[0], s[2], jnp.where(ok, lo, lo0), jnp.where(ok, hi, hi0))
                better = (n[3] + n[4]) < (s[3] + s[4])
                s = tuple(jnp.where(better, a, b) for a, b in zip(n, s))
            return s
        s2 = jax.lax.cond((s1[3] > 1e-4) | (s1[4] > 1e-6), rescan, lambda _: s1, None)
        V0 = jnp.where((s2[3] + s2[4]) < (s1[3] + s1[4]), s2[0], s1[0])

        def check(V0):                                    # full root, exact shot
            ph = self.root(P(V0))
            r, v = self.shoot(ph, P(V0))
            return ph, v, ferr(V0, v), jnp.abs(r)
        ph, v, fe, ge = check(V0)

        def polish(st):                                   # undamped V0 updates, kept only if better
            V0, ph, fe, ge = st
            for _ in range(3):
                phn, vn, fen, gen = check(V0)
                ok = jnp.isfinite(phn) & (fen < fe)
                V0 = jnp.where(ok, jnp.maximum(V0 - g(V0, vn), 1e-8), V0)
                ph, fe, ge = jnp.where(ok, phn, ph), jnp.where(ok, fen, fe), jnp.where(ok, gen, ge)
            phn, _, fen, gen = check(V0)
            ok = jnp.isfinite(phn) & (fen < fe)
            return V0, jnp.where(ok, phn, ph), jnp.where(ok, fen, fe), jnp.where(ok, gen, ge)
        V0, ph, fe, ge = jax.lax.cond(fe > 1e-4, polish, lambda st: st, (V0, ph, fe, ge))
        valid = ~jnp.isnan(ph) & (V0 > 1e-8) & (fe < 1e-4) & (ge < 1e-3)
        return jnp.where(valid, ph, jnp.nan), jnp.where(valid, V0, jnp.nan)

    # ---------- distances, sound horizon, compressed CMB ----------
    def observables(self, phi_ini, p):
        Ob, Onu, Oc, Og = densities(p)
        h2 = (p.H0 / 100)**2
        zs0, zd0 = cm.z_star(p.wb, p.Om0 * h2), cm.z_drag(p.wb, p.Om0 * h2)
        Ns = -jnp.log1p(zs0)
        Nd = jnp.maximum(-jnp.log1p(zd0), Ns + 1e-7)
        Nf = jnp.concatenate([self.N_grid[:1], Ns[None], Nd[None], self.N_grid[1:]])
        ys = self.background(phi_ini, p, ts=Nf)
        H = self.E(Nf, ys[:, 0], ys[:, 1], p) * p.H0
        DC = C_KM * (ys[self.i_0, 2] - ys[:, 2])                       # comoving distance
        mu = 5 * jnp.log10(jnp.maximum((1 + self.z_grid[self.i_sn - 2]) * DC[self.i_sn], 1e-30)) + 25
        rs, rd = self.sound_horizons(phi_ini, p, zs0, zd0)
        DV = (self.z_grid[self.i_dv - 2] * DC[self.i_dv]**2 * C_KM / H[self.i_dv])**(1 / 3) / rd
        bao = jnp.concatenate([DV, DC[self.i_dmdh] / rd, C_KM / H[self.i_dmdh] / rd])
        x = self.f_ratio(ys[1, 0], p)                                  # CDM mass at z_*, relative to today
        R = jnp.sqrt(p.Om0 + Oc * (x - 1)) * p.H0 / C_KM * DC[1]
        cmb = jnp.stack([R, jnp.pi * DC[1] / rs, p.wb, Oc * h2 * x, p.N_eff])
        return mu, bao, cmb

    def sound_horizons(self, phi_ini, p, zs, zd):
        """r_s(z_*), r_d = int c_s/H dz with the model's H(z); phi frozen above Z_BG."""
        u_lo = jnp.linspace(jnp.log1p(zd), np.log1p(Z_BG), 384)
        u_hi = jnp.linspace(np.log1p(Z_BG), np.log1p(1e6), 129)[1:]
        ys = self.background(phi_ini, p, t1=-u_lo[0], ts=-u_lo[::-1], dt0=1e-4, steps=200000)[::-1]
        phi = jnp.concatenate([jnp.where(jnp.isfinite(ys[:, 0]), ys[:, 0], phi_ini), jnp.full(128, phi_ini)])
        v = jnp.concatenate([jnp.nan_to_num(ys[:, 1]), jnp.zeros(128)])
        u = jnp.concatenate([u_lo, u_hi])
        f = cm.sound_speed_over_H(u, p.wb, self.E(-u, phi, v, p) * p.H0)
        C = jnp.concatenate([jnp.zeros(1), jnp.cumsum(0.5 * (f[1:] + f[:-1]) * jnp.diff(u))])
        return cm.RS_CAL * (C[-1] - jnp.interp(jnp.log1p(zs), u, C)), cm.RD_CAL * C[-1]

    # ---------- growth: sigma8 for lensing, f sigma8 for RSD ----------
    def growth_rhs(self, N, Y, args):
        """Y = (phi, v, L, delta_c, delta_c', delta_b, delta_b'); ' = d/dN."""
        p, k = args
        phi, v, _, dc, Tc, db, Tb = Y
        Ob, Onu, Oc, Og = densities(p)
        beta = p.B / SQRT_8PI
        E = self.E(N, phi, v, p)
        H = E * p.H0
        Vv = self.V(phi, p)
        dV = self.dV(phi, Vv, p)
        dphi = v / H
        dv = (-3 * H * v - dV - 3 * p.H0**2 * Oc * jnp.exp(-3 * N) * beta * self.f_ratio(phi, p)) / H
        Oce, Obe = Oc * self.f_ratio(phi, p) * jnp.exp(-3 * N), Ob * jnp.exp(-3 * N)
        dE2 = (Oce * (beta * dphi - 3) - 3 * Obe - 4 * Og * jnp.exp(-4 * N)
               + (v * dv + dV * dphi) / (3 * p.H0**2) + cm.domega_nu(N, p))
        dlnE = dE2 / (2 * E**2)
        # fifth force 1 + 2 beta^2, screened below the field's Compton wavenumber
        kn = k * C_KM * (p.H0 / 100)
        G = 1 + 2 * beta**2 / (1 + jnp.exp(2 * N) * self.d2V(phi, Vv, p) / (kn**2 + 1e-30))
        ddc = -(2 + dlnE + beta * dphi) * Tc + 1.5 / E**2 * (Oce * G * dc + Obe * db)   # CDM: + beta phi' drag
        ddb = -(2 + dlnE) * Tb + 1.5 / E**2 * (Oce * dc + Obe * db)                    # baryons
        return jnp.nan_to_num(jnp.stack([dphi, dv, jnp.exp(-N) / H, Tc, ddc, Tb, ddb]),
                              nan=0.0, posinf=1e5, neginf=-1e5)

    def growth(self, phi_ini, p):
        """sigma8 Om^0.25 (total matter) and AP-corrected f sigma8 (CDM+baryons) at the RSD redshifts.
        The coupled growth is the CosmoPower LCDM P(k) times (D_CDEDM / D_LCDM)^2 at 12 k-nodes."""
        Ob, Onu, Oc, Og = densities(p)
        h, beta = p.H0 / 100, p.B / SQRT_8PI
        # field at z = 1100 from the background solve, then the joint CDM-baryon growing mode
        y = self.background(phi_ini, p, t1=N_INI)
        wc = Oc * self.f_ratio(y[0], p)
        r_cb = 1 + 2 * wc / jnp.maximum(wc + Ob, 1e-30) * beta**2      # delta_c / delta_b
        pg = (-1 + jnp.sqrt(1 + 24 * (1 + 2 * beta**2))) / 4
        a = jnp.exp(N_INI)**pg
        dm_ini = (wc * r_cb + Ob) * a / jnp.maximum(wc + Ob, 1e-30)
        y0 = jnp.stack([y[0], y[1], 0.0, r_cb * a, pg * r_cb * a, a, pg * a])
        KN, WN = np.polynomial.legendre.leggauss(12)                   # 12 nodes in ln k, k/h in [0.01, 2]
        lo, hi = np.log(0.01), np.log(2.0)
        kh, w = jnp.exp(0.5 * (lo + hi) + 0.5 * (hi - lo) * KN), jnp.asarray(0.5 * (hi - lo) * WN)
        YS = jax.vmap(lambda k: cm.solve(self.growth_rhs, y0, N_INI, 0.0, (p, k), ts=cm.RSD_N))(kh)
        wcN = Oc * self.f_ratio(YS[0, :, 0], p)
        D = (wcN * YS[:, :, 3] + Ob * YS[:, :, 5]) / jnp.maximum(wcN + Ob, 1e-30) / dm_ini
        D_lcdm = cm.growth_lcdm(p)
        # P(k) at equality-epoch omega_cdm (the CDM mass runs)
        zeq = (Oc + Ob) * h**2 / (cm.OGAMMA_H2 + (7 / 8) * (4 / 11)**(4 / 3) * p.N_eff * cm.OGAMMA_H2) - 1
        phi_eq = self.background(phi_ini, p, t1=-jnp.log1p(jnp.maximum(zeq, 1.0)), dt0=1e-4, steps=50000)[0]
        Pk = cm.pk_today(p, jnp.maximum(Oc * self.f_ratio(phi_eq, p) * h**2, 1e-6))
        Pk = Pk * (cm.nu_factor(p, "c_cb") / cm.nu_factor(p, "c_m"))**2      # CDM+baryon spectrum
        Pn = jnp.exp(jnp.interp(jnp.log(kh), jnp.log(cm.K_EMU / h), jnp.log(jnp.maximum(Pk, 1e-30))))
        g = jnp.where(D_lcdm > 1e-10, D / D_lcdm, 1.0)
        s8 = jnp.sqrt(jnp.sum(w[:, None] * (kh**3 * Pn * cm.tophat(8 * kh)**2)[:, None] * g**2, 0) / (2 * jnp.pi**2))
        fs8 = cm.at_rsd_z(self.L, jnp.gradient(s8, cm.RSD_N))
        # Alcock-Paczynski factor q = H chi / (H chi)_fid, from the same solve
        HN = jax.vmap(lambda n, ph, vv: self.E(n, ph, vv, p))(cm.RSD_N, YS[0, :, 0], YS[0, :, 1]) * p.H0
        chiN = C_KM * (YS[0, -1, 2] - YS[0, :, 2])
        q = cm.at_rsd_z(self.L, HN) * cm.at_rsd_z(self.L, chiN) / jnp.maximum(self.L.rsd_Hfid * self.L.rsd_chifid * C_KM, 1e-30)
        s8_m = s8[-1] * cm.nu_factor(p, "c_m") / cm.nu_factor(p, "c_cb")  # total-matter sigma8 today
        return s8_m * p.Om0**0.25, fs8 * q

    # ---------- total chi^2 ----------
    def chi2(self, theta):
        pb = Params(*theta, jnp.array(0.0))
        phi, V0 = self.solve_V0(pb)
        bad = jnp.isnan(phi) | jnp.isnan(V0)
        phi, p = jnp.where(bad, 1.0, phi), pb._replace(V0=jnp.where(bad, 1e4, V0))
        mu, bao, cmb = self.observables(phi, p)
        c2 = self.L.chi2_sn(mu) + self.L.chi2_bao_cmb(bao, cmb)
        if self.L.use_growth:
            c2 = c2 + self.L.chi2_lens_rsd(*self.growth(phi, p))
        return jnp.where(bad | ~jnp.isfinite(c2), 1e30, c2)


def data_z():
    return np.concatenate([cm.data.Z_BAO_DV, cm.data.Z_BAO_DMDH])
