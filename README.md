# Clustering & Dimensionality Reduction on Handwritten Digits

Early experiments for the first assignment of **IFT3700 – Data Science** (Université de Montréal, fall 2019), by Lenny Siemeni and Mehran Asadi.
The full assignment lives in [ift3700-data-science](https://github.com/len3158/ift3700-data-science). This repo holds the two prototypes we built first, to compare algorithms on digit images.

## What's inside

### 1. `kmeans.py`: k-means vs. k-NN on scikit-learn's 8×8 digits

The script compares unsupervised clustering with supervised classification on the same data:

- **k-NN** (k = 5, distance-weighted, Minkowski p = 2) on a 75/25 train/test split: per-digit precision and recall.
- **k-means** with three ways to initialize the centroids: `k-means++`, random, and the **PCA components**. Each is scored with the **V-measure** (agreement with the true labels) and the **silhouette** score (cluster cohesion).

Output on a current scikit-learn:

```
Performance de l'algorithme knn         accuracy 0.99 (450 test digits)

Algorithme   Temps   V-mesure   Score Silhouette
k-means++    0.07s   0.629      0.146
random       0.07s   0.626      0.147
PCA          0.01s   0.699      0.140
```

Takeaway: k-NN almost solves the task once it has labels. k-means only finds about 63–70% of the class structure without them, and seeding it with the PCA components is both faster and better than random starts.

### 2. `comparaison.ipynb`: Isomap vs. Metric MDS on MNIST

The notebook loads a 300-image sample of the real MNIST dataset (28×28 pixels, 784 dimensions) from the raw `idx` files in `Donnee/`, and projects it to 2D with:

| Isomap (275 neighbours) | Metric MDS |
|---|---|
| ![Isomap](docs/isomap.png) | ![Metric MDS](docs/metric-mds.png) |

Isomap keeps more of the class structure (the 0s, 6s, 7s/9s/4s and 1s form clear regions). MDS mixes the digits much more, because it only preserves straight-line Euclidean distances.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python kmeans.py                  # prints the k-NN report and the k-means benchmark
jupyter notebook comparaison.ipynb
```

The MNIST files are already in `Donnee/`, so nothing needs to be downloaded.

## 2026 revamp

- The notebook used `np.fromstring` and positional `Isomap` arguments. Both break on NumPy 2 and scikit-learn ≥ 1.2, so I updated them and re-ran it with saved outputs.
- Added `requirements.txt`, this README and the plots in `docs/`.
