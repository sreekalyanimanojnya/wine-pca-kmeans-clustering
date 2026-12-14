# 04 PCA and K-Means on wine data (Intermediate, Data science)

Unsupervised learning on the 178-sample wine dataset (13 chemical features). I standardise the data, reduce to 2 dimensions with PCA, and cluster with K-Means without using the labels. Then I compare the clusters with the true wine classes.

![results](results.png)

- The first 2 principal components explain 55.4% of the variance.
- Silhouette score peaks at **k = 3** (0.285), matching the 3 real wine classes.
- K-Means (k=3) gets an adjusted Rand index of **0.897** against the true classes, so it recovered them almost perfectly without seeing the labels.

**What I learned:** Feature scaling matters for distance-based methods, and the silhouette score is a useful way to choose k when labels are unavailable.

Run: `python main.py`

## Install
```bash
pip install -r requirements.txt
```

## Author
Sree Kalyani Manojnya, ECE with Data Science, SRM. See also [HeartGuard Edge](https://github.com/sreekalyanimanojnya/Heartguard-edge) and [modulation-classifier](https://github.com/sreekalyanimanojnya/modulation-classifier).
