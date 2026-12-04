# AF3_ESM3
Code and data for evaluating AlphaFold3 and ESM3 structural predictions and ANM dynamics against crystal protein structures.

- [`data_summary.csv`](results/data_summary.csv): Combined input per pair metadata and structural and ANM analysis results for the 120 WT–mutant systems.
- [`bfactors_anm.pdf`](results/bfactors_anm.pdf): Summary PDF comparing experimental Cα B-factors with flexibility derived from the first 20 PDB based ANM modes.

### ANM analysis

`scripts/run_anm_overlap.py` runs ProDy ANM analysis and generates mode overlap results.

```bash
python scripts/run_anm_overlap.py

The script reads aligned structures from prediction_ready/