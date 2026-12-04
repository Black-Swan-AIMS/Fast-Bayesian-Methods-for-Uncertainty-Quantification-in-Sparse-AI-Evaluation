# Fast Bayesian Methods for Uncertainty Quantification in Sparse AI Evaluation

**NeurIPS 2026 · AIMS Workshop**

Dario Deniz Ergun¹, Haohua Wang¹, Brendon Tao¹, Jonah Kollenberg², Chen Ye Gan¹

¹ Institute of Data and Information, Tsinghua University  
² Delft Institute of Applied Mathematics, Delft University of Technology

**Paper:** [arXiv:2611.24159](https://arxiv.org/abs/2611.24159)

## Overview

This repository contains the accompanying implementation of our paper, *Fast Bayesian Methods for Uncertainty Quantification in Sparse AI Evaluation*, accepted at the NeurIPS 2026 AIMS Workshop.

Our work investigates Bayesian methods for uncertainty quantification in sparse AI evaluation, where only a limited number of evaluation labels are available.

We provide a lightweight implementation designed for computational efficiency, reproducibility, and ease of deployment, without external dependencies or specialized hardware.

## 1. Requirements

The implementation uses only the Python standard library.

- No external package installation
- No GPU requirements
- No network access or credentials
- No model prefetching

## 2. Implementation

The implementation uses the `original18` Bayesian model, incorporating:

- Global, length-based, and metadata-presence groups.
- Prior means of 0.25, 0.50, and 0.75.
- Prior strengths of 2 and 8.
- Exact predictive-likelihood posterior-odds updating before count updates.

Only acquired labels matching the complete supplied subject configuration and anonymous benchmark identifier are used.

## 3. Deployment

The submission package is compatible with the AIMS/Codabench evaluation platform.

1. Locate `aims_beta_modelprior_k2.zip`.
2. Upload the ZIP archive directly to AIMS/Codabench.
3. Ensure that `model.py` remains at the root of the archive.

The default random acquisition strategy is preserved by intentionally omitting `labeling.py`.

## 4. Experimental Results

The following results provide a reference for the research-stage evaluation.

| Metric | Value |
|---|---:|
| Brier ALC | **0.200249932** |
| Evaluation pairs | 79 |
| Benchmarks | 42 |
| Random seeds | 8 |

These results were obtained using a reused exploratory public evaluation panel with family-held-out priors.

**Important distinction:** The deployable prior is fitted once using all permitted source families, whereas the research evaluation used family-held-out priors. The reported Brier ALC is therefore a validation reference, not a directly measured score for the final all-source fit.

## 5. Reproducibility and Extensions

Researchers seeking to reproduce or extend this work should preserve the distinction between the research-stage evaluation protocol and the final deployment configuration.

Potential directions for further investigation include:

- Alternative prior distributions and strengths.
- Different grouping strategies for Bayesian estimation.
- Alternative acquisition strategies under limited evaluation budgets.
- Generalization across unseen benchmark and model families.
- Computational efficiency and uncertainty calibration under varying degrees of evaluation sparsity.

We encourage researchers to consult the accompanying paper for the methodological details and evaluation protocol.

## 6. Citation

If you find this work useful in your research, please cite:

Ergun, D. D., Wang, H., Tao, B., Kollenberg, J., & Gan, C. Y. (2026). *Fast Bayesian Methods for Uncertainty Quantification in Sparse AI Evaluation*. NeurIPS 2026 AIMS Workshop. arXiv:2611.24159.

## Acknowledgements

This work was accepted at the AIMS Workshop at NeurIPS 2026.

We welcome research discussions, extensions, and contributions through GitHub Issues and Pull Requests.
