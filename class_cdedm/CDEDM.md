# CLASS v3.3.4 with coupled dark energy and dark matter

This is CLASS (https://github.com/lesgourg/class_public) extended to the CDEDM model.
Please cite the CLASS papers listed in `README.md` when you use it.

    make class                       # if CC/CXX are set to a missing compiler: env -u CC -u CXX make class
    mkdir -p output
    ./class cdedm_exponential.ini    # or cdedm_power_law.ini

## Model

    m_c ~ exp(beta_cde phi / sqrt(8 pi))
    V = V0_cde exp(-alpha_cde phi / sqrt(8 pi))     exponential, or
    V = V0_cde phi^(-n_cde)                         inverse power law

| Input | Meaning | Symbol in the paper |
|---|---|---|
| `beta_cde` | coupling | α |
| `alpha_cde` or `n_cde` | slope of the potential | λ or n |
| `V0_cde` | amplitude of the potential, 1/Mpc² | V0 |
| `scf_parameters` | first guess of φ at the start, and φ' | |

Setting `beta_cde`, `V0_cde` and one slope switches the model on. CLASS then adjusts the initial φ until H(z=0) = H0.

**Always set `gauge = newtonian`.** The synchronous gauge (the CLASS default) omits the fifth force,
and gives wrong results without a warning when `beta_cde` is not zero.

## What was changed

| File | Change |
|---|---|
| `source/input.c` | reads the new parameters |
| `include/background.h`, `source/background.c` | potentials, coupled CDM density, Klein-Gordon source, search for the initial φ |
| `source/perturbations.c` | coupling in the CDM density and velocity equations and in the scalar-field equation |

Search for `cde` in these files to find the changes. The `RealSpaceInterface` and the Python wrapper of CLASS are not included.
