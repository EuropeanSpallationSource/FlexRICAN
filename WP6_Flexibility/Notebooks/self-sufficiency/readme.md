# Self-Sufficiency Notebook

This folder contains assets for the self-sufficiency analysis notebook:

- `self_consumption_IBPSA.ipynb`: main notebook
- `data/`: input datasets
- `Figures/`: exported figures and plots
- `src/`: local helper modules used by the notebook

## Quick start

1. Create and activate a Python virtual environment.
2. Install dependencies from `requirments.txt`.
3. Open and run `self_consumption_IBPSA.ipynb`.

## Notes

- The notebook imports local modules from `src`, so run it from this folder context.
- If display helpers are missing, add:
  `from IPython.display import display, HTML`
