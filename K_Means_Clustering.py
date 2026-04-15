from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# Create data
X, _ = make_blobs(n_samples=300, centers=3, random_state=42)

# Model
model = KMeans(n_clusters=3)
model.fit(X)

# Predict clusters
y_pred = model.predict(X)

# Plot
plt.scatter(X[:, 0], X[:, 1], c=y_pred)
plt.title("K-Means Clustering")
plt.show()