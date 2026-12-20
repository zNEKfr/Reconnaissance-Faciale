# Face Recognition with Eigenfaces: building the model

Team project, Bachelor's in Mathematics (Licence de mathématiques), Université Paris Cité.

This repository presents **the creation of the model**: the mathematical construction of a face recognition model based on **Eigenfaces**, that is, Principal Component Analysis (PCA) applied to face images.

📄 Full presentation: [`Presentation_ReconnaissanceFaciale.pdf`](Presentation_ReconnaissanceFaciale.pdf)

## How it works

1. **Image representation**: grayscale conversion, vectorization, and centering on the mean face.
2. **Covariance matrix**: computed through the reduced matrix $A^{\top}A$ to keep the cost manageable.
3. **Eigendecomposition**: the eigenvectors with the largest eigenvalues form the *eigenfaces*.
4. **Projection**: each face is represented by a small set of weights $\omega_k = e_k^{\top}(\Gamma - \Psi)$ and can be reconstructed from them.
5. **Classification**: a face is recognized by finding the nearest known weight vector (Euclidean, Mahalanobis or cosine distance) below a threshold.

The presentation also covers more recent approaches: LBP, SVM and CNNs.

**Key concepts:** linear algebra, spectral theorem, PCA, SVD, orthogonal projection.

## Team

Kenz (covariance matrix, eigendecomposition and dimension reduction), Thanus and Amazir.
