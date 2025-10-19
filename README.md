# Gaussian Processes for Regression and Classification

This repository contains Python scripts for demonstrating Gaussian Process (GP) regression and classification with different kernel functions.

## Datasets
The scripts expect the following dataset files to be available in the project root:

| Dataset | Files | Source |
|----------|-------|--------|
| **SARCOS** | `sarcos_inv.mat`, `sarcos_inv_test.mat` | [https://gaussianprocess.org/gpml/data/](https://gaussianprocess.org/gpml/data/) |
| **USPS** | `usps_resampled.mat` | [https://gaussianprocess.org/gpml/data/](https://gaussianprocess.org/gpml/data/) |

Download these files and place them in the root directory before running the scripts.

## Python requirements
Python 3.12 or later is recommended.

Required modules:
- `numpy`
- `scipy`
- `matplotlib`
- `scikit-learn`

Install them with:
```bash
pip install numpy scipy matplotlib scikit-learn
```

## Running the scripts
Before execution, create an empty folder named assets/ in the project root. All generated figures and result files will be saved there.

Run each experiment as follows:
```bash
python toy-example.py
python sarcos_gp.py
python usps_gp.py
```

Each script prints optimized kernel parameters and evaluation metrics to the console and saves figures as .pdf or .png files inside the assets/ directory.