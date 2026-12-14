# global-cbc-population-2D-rff

This repository holds code behind the paper **"Global Structure of the Compact Binary Population: The Twin and Mixed Sequences"** (arXiv: 2612:XXXXX).

Datasets themselves are hosted on [Zenodo](https://zenodo.org/records/24910907).
This includes necessary input data, our posterior samples, as well as grids of precomputed merger rates, mean & std. deviation of effective spins, and redshift evolution indices defined over the plane of compact binary masses.

## To download data

```bash
$ cd input/
$ . download_data_from_zenodo.sh
```

## To reproduce figures

Jupyter notebooks contained in `figures/` can be run to reproduce all figures and macros appearing in our paper.
