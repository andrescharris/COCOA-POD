# COCOA-POD (Python)

**COrrelation COmparison Analysis for Peak Overlap Detection**: STOCSY on non-tilted
J-resolved (JRES) NMR spectra, to detect overlapped peaks in metabolomics.

Python version of the original MATLAB GUI.

## Features

- Load JRES data sets: MestReNova `.csv` exports or a MATLAB `.mat` file (3D array, f1, f2)
- Mean JRES contour plot and 2D peak picking
- 2D STOCSY: covariance contours coloured by correlation
- 1D STOCSY projection, peak picking and search in public databases (HMDB, GISSMO, COLMAR, BMRB)
- Save the 1D trace (`.csv`, for NMRMultiDB) and the 2D STOCSY (`.mat`)
- Save figures at a chosen size and resolution (PNG, TIFF, JPG, vector PDF)

## Installation

    pip install -r requirements.txt

## Usage

    python COCOA-POD_cl.py

## Citation

If you use COCOA-POD, please cite:

Charris-Molina, A.; Riquelme, G.; Burdisso, P.; Hoijemberg, P. A.
**Tackling the Peak Overlap Issue in NMR Metabolomics Studies: 1D Projected Correlation Traces
from Statistical Correlation Analysis on Nontilted 2D ¹H NMR J-Resolved Spectra.**
*J. Proteome Res.* **2019**, 18, 2241–2253.
DOI: [10.1021/acs.jproteome.9b00093](https://doi.org/10.1021/acs.jproteome.9b00093)

## License

MIT. See `LICENSE`.