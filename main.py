"""Unsupervised learning: PCA + K-Means clustering on the wine dataset, checked against the true classes."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

X, y = load_wine(return_X_y=True)
Xs = StandardScaler().fit_transform(X)
pca = PCA(2).fit(Xs); Z = pca.transform(Xs)
print(f"PCA: first 2 components explain {pca.explained_variance_ratio_.sum()*100:.1f}% of the variance")
ks = range(2, 9)
sil = [silhouette_score(Xs, KMeans(k, n_init=10, random_state=0).fit_predict(Xs)) for k in ks]
print("Silhouette by k:", {k: round(s, 3) for k, s in zip(ks, sil)})
lab = KMeans(3, n_init=10, random_state=0).fit_predict(Xs)
print(f"K-Means (k=3) adjusted Rand index vs true wine classes: {adjusted_rand_score(y, lab):.3f}")

fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
ax[0].plot(list(ks), sil, "o-", color="#0F2B33"); ax[0].set(xlabel="k", ylabel="Silhouette score", title="Choosing k")
ax[1].scatter(Z[:, 0], Z[:, 1], c=y, cmap="Set1", s=18); ax[1].set(xlabel="PC1", ylabel="PC2", title="True classes (PCA view)")
ax[2].scatter(Z[:, 0], Z[:, 1], c=lab, cmap="Set2", s=18); ax[2].set(xlabel="PC1", title="K-Means clusters (k=3)")
plt.tight_layout(); plt.savefig("results.png", dpi=120)
