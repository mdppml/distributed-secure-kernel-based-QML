# Distributed and Secure Kernel-Based Quantum Machine Learning

Official code for **[Distributed and Secure Kernel-Based Quantum Machine Learning](https://openreview.net/forum?id=3jdI0aEW3k)** (preprint: [arXiv 2408.10265](https://arxiv.org/abs/2408.10265)), by Arjhun Swaminathan and Mete Akgün, published in Transactions on Machine Learning Research (TMLR), April 2025, ISSN 2835-8856. Distributed and Secure Kernel-Based Quantum Machine Learning (TMLR 2025) securely computes polynomial, RBF and Laplacian kernels on data distributed across parties, using quantum feature maps. The protocol uses quantum teleportation for secure and distributed kernel learning, and the experiments run on IBM's Qiskit Aer simulator with several public datasets. This repository holds the code to reproduce them: dataset loading, the centralized and distributed computations, and the experiment results.

| | |
|---|---|
| Paper (TMLR, OpenReview) | https://openreview.net/forum?id=3jdI0aEW3k |
| Preprint (arXiv) | https://arxiv.org/abs/2408.10265 |
| Code archive, all versions (Zenodo concept DOI) | https://doi.org/10.5281/zenodo.18743936 |
| Code archive, v1.0 (Zenodo version DOI) | https://doi.org/10.5281/zenodo.18743937 |

## Repository Structure

- **`library.py`**: This file contains all the core functions required to implement both the centralized and the distributed and secure kernel-based quantum machine learning algorithm as described in the paper. It serves as the backbone of the implementation, handling tasks such as kernel computation, noise management, and distributed processing.

- **Datasets Folders**: Each folder in the repository corresponds to a specific dataset used in the experiments. The folders include:
  - **Data Loading Scripts**: Scripts to load and preprocess the respective datasets.
  - **Distributed QML Scripts**: Code to run the distributed kernel-based quantum machine learning algorithm on the dataset.
  - **Experimental Results**: Results obtained from running the algorithm on the dataset, including kernel matrices and performance metrics.

- **other_kernels**: This folder contains the code for implementing the polynomial, RBF, and Laplacian kernels as proposed in the paper.

## Citation

- **Paper**
```bibtex
@article{
swaminathan2025distributed,
title={Distributed and Secure Kernel-Based Quantum Machine Learning},
author={Arjhun Swaminathan and Mete Akg{\"u}n},
journal={Transactions on Machine Learning Research},
issn={2835-8856},
year={2025},
url={https://openreview.net/forum?id=3jdI0aEW3k},
note={}
}
```
- **Code, v1.0**
```bibtex
@software{Swaminathan2025QML,
  author    = {Swaminathan, A. and Akg{\"u}n, M.},
  title     = {Distributed and Secure Kernel-Based Quantum Machine Learning, code},
  version = {v1.0},
  year      = {2025},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.18743937},
  url       = {https://doi.org/10.5281/zenodo.18743937}
}
```

A `CITATION.cff` file in this repository gives the paper reference in machine-readable form.

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.

## Contact for Questions
`arjhun.swaminathan@uni-tuebingen.de`, `mete.akguen@uni-tuebingen.de`
