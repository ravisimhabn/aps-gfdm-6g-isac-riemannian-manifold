# Companion software package for the indexed IOP ERX  publication:
Adaptive subcarrier pulse shaping for GFDM-based 6G ISAC: Riemannian manifold PAPR reduction and power allocation
This repository accompanies the published paper on GFDM-based integrated sensing and communications (GFDM-ISAC). It provides the implementation, experiment scripts, selected filter-bank designs, and numerical reference data used in the study.
Python 3.13, NumPy 2.x, SciPy 1.18, Matplotlib 3.11. All random seeds are fixed in the scripts.

| Script | Purpose | Output (manuscript) |
|---|---|---|
| core.py, expected.py, opt.py, evo.py, waveforms.py, schemes.py | signal model, closed-form objectives and gradients, oblique-manifold RCG/RALM, SCA power step, GA/PSO/NSGA-II, baselines, PA models | — |
| design_guard.py, select.py | filter-bank design sweep (Q, lambda, 3 starts) and selection | designed_filters/ |
| e0_grad.py | finite-difference gradient check, closed-form accuracy | Table 2 |
| e1_papr.py | PAPR CCDF, sensing/link MI | Fig. 3, Table 4 |
| e2_ber.py | BER and post-MMSE SE (TDL-C, MMSE) | Fig. 5, Table 5 |
| e3_pa.py | EVM/ACLR/OBO with Rapp and Saleh PAs | Fig. 6, Table 6 |
| e4_opt.py, e4b_coef.py, e4c_table.py | optimiser comparison (RCG, RGD, row-mixing, GA, PSO, NSGA-II) | Fig. 2, Fig. 4(b), Table 3 |
| e5_sense.py | range-Doppler processing, OS-CFAR, Monte Carlo ROC (`equal 600 -32`, `peak 600 -27`) | Figs. 8-9, Table 7 |
| e6_power.py | SCA power allocation trade-off (`7 0 20`, `28 0 20`) | Fig. 10 |
| e7_psd.py | power spectral density | Fig. 7 |
| make_figs.py | regenerates all figures from stored outputs | Figs. 2-10 |


Scripts write to `out/`; create it before running. `designed_filters/` contains the selected filter banks (K x N arrays, rows = per-subcarrier prototype filters).
Quick Start

## Quick Start
Install dependencies:
pip install -r requirements.txt

Create the output directory:
python -c "from pathlib import Path; Path('out').mkdir(exist_ok=True)"

Run the experiment scripts in the order described in the manuscript. To regenerate the manuscript figures from stored outputs:
python make_figs.py

### Reproducibility and Reference Results
This repository provides the implementation, experiment scripts, and numerical reference data associated with the published paper.
Random seeds are fixed in the experiment scripts to support repeatable simulations.
designed_filters/ contains the selected optimised filter-bank matrices for the reported design configurations.
JSON and NumPy (.npy) files preserve relevant experiment metadata, optimised designs, and numerical results.
make_figs.py regenerates the manuscript figures from the stored experiment outputs.
The experiment scripts can be rerun to reproduce the numerical experiments and explore alternative configurations.
The deposited designs and numerical outputs serve as reference artefacts for verification, comparison, and further development. Small numerical differences may occur across software versions, numerical libraries, and execution environments.

## Citation
If you use this code or build upon this work, please cite the associated published paper:
N, Ravisimha B., S, Guruprasad, and Lingadevaru, Purushottama. (2026). Adaptive subcarrier pulse shaping for GFDM-based 6G ISAC: Riemannian manifold PAPR reduction and power allocation. Engineering Research Express, 8(22), 225333.

https://doi.org/10.1088/2631-8695/aec100

### BibTeX
@article{Ravisimha2026GFDMISAC,
  author    = {N, Ravisimha B and S, Guruprasad and Lingadevaru, Purushottama},
  title     = {Adaptive subcarrier pulse shaping for GFDM-based 6G ISAC: Riemannian manifold PAPR reduction and power allocation},
  journal   = {Engineering Research Express},
  year      = {2026},
  month     = nov,
  volume    = {8},
  number    = {22},
  pages     = {225333},
  publisher = {IOP Publishing},
  doi       = {10.1088/2631-8695/aec100},
  url       = {https://doi.org/10.1088/2631-8695/aec100}
}

## Licence
This project is licensed under the MIT License