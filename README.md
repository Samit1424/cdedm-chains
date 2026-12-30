# CDEDM chains

Likelihood and nested sampling for coupled dark matter and dark energy (CDEDM), w0waCDM and ΛCDM,
with checks against the Boltzmann code CLASS and the full Planck likelihood.

| File | What it holds |
|---|---|
| `data.py` | SN (DES-Dovekie, Pantheon+, Union3), DESI DR2 BAO, compressed CMB (Zhai et al. 2020), ACT DR6 lensing, Gold-2017 RSD |
| `fsigma8_data.md` | the fσ8 data |
| `common.py` | neutrinos, z\*, z_drag, sound-horizon calibration, CosmoPower P(k), ΛCDM growth, all χ² terms |
| `cdedm.py` | coupled model: potentials, background, gauge/V0 solver, distances, coupled growth |
| `cpl.py` | w0waCDM and ΛCDM |
| `run_chain.py` | one dynamic nested-sampling run |
| `class_tools.py` | runs CLASS at one parameter point (used by the next two) |
| `class_check.py` | comparison with the Boltzmann code CLASS |
| `full_planck.py` | full Planck likelihood in place of the compressed CMB prior; Table V |
| `full_planck_results/` | the finished full-Planck runs, and the evidences of the chains |
| `class_cdedm/` | CLASS v3.3.4 with the coupled model (see its `CDEDM.md`) |
| `nu_calib_fit.json` | CLASS calibration of the neutrino σ8 factor |

## Running

> **The posterior chains are not included in this repository. You must run each chain yourself.**
> One call of `run_chain.py` makes one chain, for one model and one supernova sample.
> `class_check.py` and `full_planck.py run` read a finished chain and stop with a file-not-found error without it.
> Only `full_planck.py table` works without any chain.

```bash
python run_chain.py --model cdedm --potential exp --sn DES
python run_chain.py --model cdedm --potential pl  --sn Union3 --twosided
python run_chain.py --model cpl  --sn Pantheon
python run_chain.py --model lcdm --sn DES
python run_chain.py --model lcdm --sn DES --test    # 2-minute check
```

Options: `--model` cdedm, cpl or lcdm; `--potential` exp or pl; `--sn` DES, Pantheon or Union3;
`--twosided` lets α be negative; `--no-rsd` and `--no-lensing` leave out the RSD data and the ACT DR6 lensing amplitude.

There are 18 main chains: 12 for CDEDM (2 potentials × 3 supernova samples × one- or two-sided α), 3 for w0waCDM
and 3 for ΛCDM. To run them all, one after another:

```bash
for sn in DES Pantheon Union3; do
  python run_chain.py --model lcdm --sn $sn
  python run_chain.py --model cpl  --sn $sn
  for pot in exp pl; do
    python run_chain.py --model cdedm --potential $pot --sn $sn
    python run_chain.py --model cdedm --potential $pot --sn $sn --twosided
  done
done
```

The appendix on the growth data needs six more, for DES-Dovekie with one-sided α:

```bash
for pot in exp pl; do
  python run_chain.py --model cdedm --potential $pot --sn DES --no-rsd
  python run_chain.py --model cdedm --potential $pot --sn DES --no-lensing
  python run_chain.py --model cdedm --potential $pot --sn DES --no-rsd --no-lensing
done
```

These chains get `_norsd` and/or `_nolens` in their names, so they do not overwrite the main ones.

| To run | First run this chain |
|---|---|
| `class_check.py --potential P --sn S` | `run_chain.py --model cdedm --potential P --sn S` |
| `full_planck.py run --model cdedm --potential P --sn S` | `run_chain.py --model cdedm --potential P --sn S` |
| `full_planck.py run --model cpl --sn S` | `run_chain.py --model cpl --sn S` |
| `full_planck.py run --model lcdm --sn S` | `run_chain.py --model lcdm --sn S` |

A `--test` chain is saved with `_TEST` in its name and is only a check of the installation, not a result.

Each run writes the equal-weight posterior to `<name>.npz` (keys: the sampled parameters plus `V0` for CDEDM, or `sigma8`, `S8` for the
reference models) and a summary to `results/<name>_stats.json`.

## Data

`data.py` downloads the supernova files from these GitHub links the first time they are needed
(DES 6 MB, Pantheon+ 34 MB, Union3 11 kB) and keeps them in `dataset/`. Each link is fixed to one commit.

| Data | Source | Saved as |
|---|---|---|
| DES-Dovekie distances | [DES-Dovekie_HD.csv](https://github.com/des-science/DES-SN5YR/blob/c9a4fcafc4cbd19bd750dee47fc76194a45c181f/4_DISTANCES_COVMAT/DES-Dovekie_HD.csv) | `DES-SN5YR.csv` |
| DES-Dovekie inverse covariance | [STAT+SYS.npz](https://github.com/des-science/DES-SN5YR/blob/c9a4fcafc4cbd19bd750dee47fc76194a45c181f/4_DISTANCES_COVMAT/STAT%2BSYS.npz) | `STAT+SYS_DES.npz` |
| Pantheon+ distances | [Pantheon+SH0ES.dat](https://github.com/PantheonPlusSH0ES/DataRelease/blob/82af1443540fa9e046c317545c9b93cbbad573f8/Pantheon%2B_Data/4_DISTANCES_AND_COVAR/Pantheon%2BSH0ES.dat) | `data.dat` |
| Pantheon+ covariance | [Pantheon+SH0ES_STAT+SYS.cov](https://github.com/PantheonPlusSH0ES/DataRelease/blob/82af1443540fa9e046c317545c9b93cbbad573f8/Pantheon%2B_Data/4_DISTANCES_AND_COVAR/Pantheon%2BSH0ES_STAT%2BSYS.cov) | `Pantheon.cov` |
| Union3 distances | [lcparam_full.txt](https://github.com/CobayaSampler/sn_data/blob/61d96434cafc2770928322c38e5a750e686368ae/Union3/lcparam_full.txt) | `Union3.txt` |
| Union3 covariance | [mag_covmat.txt](https://github.com/CobayaSampler/sn_data/blob/61d96434cafc2770928322c38e5a750e686368ae/Union3/mag_covmat.txt) | `Union3_COV.txt` |
| fσ8 (RSD) | the full table is in [`fsigma8_data.md`](fsigma8_data.md) | |
| DESI DR2 BAO | written in `data.py`, from the tables of [arXiv:2503.14738](https://arxiv.org/abs/2503.14738) and [arXiv:2503.14739](https://arxiv.org/abs/2503.14739) | |
| compressed CMB, ACT DR6 lensing | written in `data.py` | |

If you already have the files, put them in one folder under the names of the last column and set `COUPLING_DATA` to it:
`export COUPLING_DATA=/path/to/folder`.

## Checking against CLASS

`class_check.py` runs five checks of the coupled model against CLASS v3.3.4, extended
to CDEDM (Newtonian gauge). CLASS is in `class_cdedm/`. **Run the matching chain with `run_chain.py` first**
(default `cdedm_<potential>_<sn>_dynesty_mnu.npz` in this folder, or `--chain FILE`).

```bash
cd class_cdedm && make class && cd ..               # once
python class_check.py                               # all checks, DES, exponential
python class_check.py --potential pl --sn Union3
python class_check.py --only constraint gauge
```

If `make class` cannot find the compiler, `CC` or `CXX` may point to one that does not exist; use `env -u CC -u CXX make class`.

| Check | Question | Result (DES, exponential / power law) |
|---|---|---|
| 1 background | same H(z) as our solver? | 0.005% / 0.004% for z ≤ 100 |
| 2 constraint | is the Einstein energy constraint satisfied? | 0.06% / 0.07% (k = 10⁻³ /Mpc), 0.05% / 0.05% (5×10⁻³ /Mpc) |
| 3 gauge | at α = 0, same C_ℓ^TT in both gauges? | 0.04% / 0.03% for ℓ < 30 |
| 4 growth | same effect of the coupling on σ8? | ours larger by 0.4–0.5% on average, growing with α |
| 5 lensing | does σ8 Ωm^0.25 track the lensing amplitude? | overstates it by 0.21 α² / 0.23 α² |

Row 4 is the average of 60 draws (exponential) and 52 (power law); the default run uses 4 draws,
so its average scatters around that. At α = 0 with the power law, CLASS sometimes finds no
solution; those draws are skipped and counted.

The changes to CLASS are in `background.c`, `input.c` and `perturbations.c`. With
β = α/√(8π), CDM density and velocity gain `β (δφ)'` and `β (k² δφ − φ' θ)`, and the
scalar perturbation gains the source `−a² β ρ_c (δ_c + 2ψ)`.

## Full Planck likelihood (Table V)

`full_planck.py run` reweights a finished chain, so **run the matching chain with `run_chain.py` first**: at each posterior draw the compressed CMB prior is
replaced by Planck 2018 TT,TE,EE, with σ8 from CLASS and A_s, n_s, τ and the calibration marginalised.
The header of the script lists the steps.

```bash
python full_planck.py table                   # Table V, from full_planck_results/ (seconds, no CLASS needed)

git clone https://github.com/heatherprince/planck-lite-py       # into this folder, or set PLANCK_LITE
python full_planck.py run --model cdedm --potential exp --sn DES --draws 2000      # hours
python full_planck.py run --model lcdm --sn DES --draws 1000
```

A `run` continues from the draws already in `full_planck_results/`; to start afresh, move that model's file away.
If you use a new chain, also move its file away and update `lnZ_compressed.json` with the new evidences.
Draws used in the paper: 2000 (DES) or 1500 (Pantheon+, Union3) for CDEDM, 1000 (DES) or 500 for the reference models.

## Settings

| | |
|---|---|
| sampler | `dynesty.DynamicNestedSampler`, multi-ellipsoid bound, rwalk, 30 walks |
| one-sided α and reference models | 1000 initial live points, batches of 500, ≤6 batches, target ESS 5000 |
| two-sided α | 2000 initial live points, ≤10 batches, target ESS 10000 |
| stopping | Δln Z < 0.01 in the initial run, `pfrac = 0.8` |
| priors | Ωm [0.2, 0.4], H0 [60, 80], ωb [0.01, 0.03], Σmν [0.06, 1] eV, N_eff [2, 4.5], λ [0.01, 9] (exp) or [0.01, 1.5] (power law), α [0, 1] or [−1, 1], w0 [−2, 0], wa [−2, 2] |

## Requirements

`jax`, `diffrax`, `cosmopower-jax`, `dynesty`, `numpy` (2.0 or later), `scipy`; a C compiler for CLASS.

Tested with Python 3.10, jax and jaxlib 0.6.2, diffrax 0.7.0, equinox 0.13.6, cosmopower-jax 0.5.8, dynesty 3.0.0,
numpy 2.2.6 and scipy 1.15.2.

## License

The code in this folder is under the MIT License (see `LICENSE`). This does not cover `class_cdedm/`, a modified copy of
[CLASS](https://github.com/lesgourg/class_public), which keeps its own terms: it can be used freely, provided that
publications cite at least [CLASS II: Approximation schemes](http://arxiv.org/abs/1104.2933). Third-party code in
`class_cdedm/external/` keeps the terms of its authors. The data belong to their collaborations.
