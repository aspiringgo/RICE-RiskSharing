# RICE-RiskSharing

This directory has been organized so source files stay easy to find and generated outputs are grouped by type.

## Layout

- `lsmc_s-rice.py`
  Main simulation / analysis script.
- `lsmc_s-rice_halfONvsOFF.py`
  Variant script for half-on vs off experiments.
- `results/runs/`
  Timestamped run folders produced by experiment runs.
- `results/plots/`
  Standalone `.png` figures that were previously mixed into `results/`.
- `results/tables/`
  Standalone `.csv` outputs that were previously mixed into `results/`.
- `results/controls/`
  Control-path CSV exports.
- `results/states/`
  State-path CSV exports.
- `results/archive/`
  Older manually grouped material such as the `30Jan/` snapshot.

## Notes

- The scripts still write into `results/`-relative paths, so this cleanup is safe for the current project structure.
- `__pycache__/` and `.DS_Store` are generated locally and can be ignored.

run command in the terminal: ./.venv/bin/python lsmc_s-rice_halfONvsOFF.py --lsmc --scenario damage --tau 0.04 --pool_half_off_on