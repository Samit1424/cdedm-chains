# CLASS checks (class_check.py, 2026-12-23)

- Checks 2 and 3 at the DES-Dovekie exponential median: constraint 0.063% and 0.050%, gauge 0.035%.

# Full Planck likelihood (full_planck.py, 2026-12-24)

- `table` gives Table V of the paper from the production draws, within 0.01 in Δln Z.
- 22 production draws (all four models) recomputed from scratch: χ² agrees to 0.03 for 19 of them and to 0.14 for
  the other three; S8 to 0.0003. CLASS itself has this much numerical noise: changing H0 by 1 part in 10^13
  moves χ² by up to 0.13.
- The binning reproduces the planck-lite-py reference value -293.9558650.
