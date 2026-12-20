# Face Recognition with Eigenfaces: building the model

This repository presents **the creation of the model**: the step-by-step mathematical construction of a face recognition model based on **Eigenfaces**, that is, Principal Component Analysis (PCA) applied to face images.

Deep neural networks often work as black boxes. Eigenfaces offer a classical alternative that is **fast, elegant and interpretable**. The idea is to turn each image into a vector, extract the directions along which faces vary the most, and recognize (or reconstruct) a face from a compact set of weights.

The full presentation is available in [`Presentation_ReconnaissanceFaciale.pdf`](Presentation_ReconnaissanceFaciale.pdf).

## How the model is built

### 1. Representing images mathematically

- **Grayscale conversion.** A colour image of size $m \times n$ has three channels (R, G, B). Converting it to grayscale divides the amount of data by three:

$$I(i,j) = 0.299\,R(i,j) + 0.587\,G(i,j) + 0.114\,B(i,j)$$

- **Vectorization.** Each $m \times n$ image is reshaped into a column vector $\Gamma_i \in \mathbb{R}^{N}$, with $N = mn$, by stacking its columns. Each face becomes a point in a high-dimensional space, where projections and distances are easy to compute.
- **Centering.** We compute the mean face $\Psi = \frac{1}{M}\sum_{i=1}^{M} \Gamma_i$, which captures what all faces have in common. We then subtract it from every image: $\Phi_i = \Gamma_i - \Psi$. The centered vectors form the matrix $A = [\Phi_1, \dots, \Phi_M] \in \mathbb{R}^{N \times M}$. Only the individual variations remain.

### 2. Covariance matrix and computational cost

The covariance matrix measures how pixels vary together across the dataset:

$$C = \frac{1}{M} A A^{\top} \in \mathbb{R}^{N \times N}$$

$C$ is symmetric, so by the **spectral theorem** it can be diagonalized in an orthonormal basis of eigenvectors. Its eigenvectors with the largest eigenvalues are the directions of greatest variation: the **eigenfaces**.

The problem is size. For a 100×100 image, $N = 10\,000$, so $C$ has $10^8$ entries, and computing its eigenvectors directly is far too expensive. Since there are usually far fewer images than pixels ($M \ll N$), we work instead with the small matrix:

$$L = A^{\top} A \in \mathbb{R}^{M \times M}$$

### 3. Eigendecomposition and dimension reduction

If $L v_i = \lambda_i v_i$, multiplying both sides by $A$ gives:

$$A A^{\top} (A v_i) = \lambda_i (A v_i)$$

So $e_i = A v_i$ (once normalized) is an eigenvector of $C$, with the same eigenvalue up to the factor $\frac{1}{M}$. We solve an $M \times M$ problem instead of an $N \times N$ one. This is closely related to the **singular value decomposition** of $A$.

The eigenvalues are then sorted in decreasing order, and only the $K$ eigenvectors with the largest eigenvalues are kept. These carry the most information. They span the **face space**.

### 4. Projection and reconstruction

Any face $\Gamma$ is projected orthogonally onto the face space:

$$\omega_k = e_k^{\top} (\Gamma - \Psi), \quad k = 1, \dots, K$$

The weight vector $\Omega = (\omega_1, \dots, \omega_K)$ is a compact representation of the face: a few dozen numbers instead of thousands of pixels. The face can be approximately reconstructed as a weighted sum of eigenfaces:

$$\hat{\Gamma} = \Psi + \sum_{k=1}^{K} \omega_k\, e_k$$

### 5. Similarity and classification

To identify a new face, we compare its weight vector $\Omega$ with the weight vector $\Omega_k$ of each known person (class $k$):

$$\varepsilon_k = \lVert \Omega - \Omega_k \rVert$$

- If $\min_k \varepsilon_k \le \theta$, the face is assigned to the closest class.
- Otherwise, the face is considered **unknown** and can start a new class.

The threshold $\theta$ can be set from the statistical distribution of distances or by tuning the classifier's performance.

Several distances can be used:

| Distance | Strengths | Limitations |
|---|---|---|
| Euclidean | Fast and intuitive | Treats every eigenface as equally important |
| Mahalanobis | Weights each component by its variance ($1/\lambda_k$) | Sensitive to noise in low-variance directions |
| Cosine | Insensitive to global brightness and contrast | Ignores the magnitude of the weights |

## Beyond Eigenfaces

Eigenfaces are sensitive to lighting, pose and facial expression. More recent approaches address these limits:

- **LBP (Local Binary Patterns)**: compares each pixel with its neighbours to encode local texture. It is robust to changes in lighting.
- **SVM (Support Vector Machines)**: classifies the extracted features by drawing boundaries between people in feature space.
- **CNN (Convolutional Neural Networks)**: learn features directly from raw images. They are very accurate, but need large amounts of data and computing power.

## Team

| Member | Part |
|---|---|
| Kenz | Introduction; covariance matrix and computational complexity; eigendecomposition and dimension reduction |
| Thanus | Mathematical representation of images; new approaches; conclusion |
| Amazir | Orthogonal projection and reconstruction; similarity criteria and classification |
