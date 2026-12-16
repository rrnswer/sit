# SIT

This repository contains the datasets, crystal structures, and analysis scripts supporting the study *Delayed Transport Response during the Superionic Transition of Lithium-Ion Conductors*.

## Repository structure

```text
sit/
├── README.md
├── LICENSE
└── data/
    ├── dataset-t.xyz
    ├── dataset-v.xyz
    ├── mp.cif
    ├── mp-trig.cif
    ├── sf_full.py
    └── sf_partial.py
```

## Files

| File | Description |
|---|---|
| `dataset-t.xyz` | Training dataset |
| `dataset-v.xyz` | Validation dataset |
| `mp.cif` | Monoclinic Li3InBr6 crystal structure |
| `mp-trig.cif` | Li3InBr6 structure in a trigonal cell |
| `sf_full.py` | Calculates the total static structure factor |
| `sf_partial.py` | Calculates the species-specific static structure factor |

## Structure factor calculations

Install the required Python packages.

```bash
pip install numpy matplotlib ase freud-analysis tqdm
```

Place your MD trajectory in the working directory as `traj`, then run

```bash
python data/sf_full.py
python data/sf_partial.py
```

The scripts save the calculated structure factors to `SF.txt`. Rename the output after each run to avoid overwriting it.

You can adjust the trajectory filename, sampling stride, and wavevector range directly in the scripts. For partial structure factors, you can also select the atomic species.

## Citation

If you use these materials, please cite

**Kaixin Zhang et al.**  
*Delayed Transport Response during the Superionic Transition of Lithium-Ion Conductors.*
*DOI: https://doi.org/10.1103/1mzx-tnjq.*

## License

This repository is distributed under the MIT License.
