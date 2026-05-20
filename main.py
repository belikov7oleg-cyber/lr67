import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
import pandas as pd

dataset, classes = make_blobs(n_samples=200, n_features=2,
                              centers=4, cluster_std=0.5, random_state=0)
df = pd.DataFrame(dataset, columns=['var1', 'var2'])
print(df.head(2))

inertias = []
k_range = range(1, 12)
for k in k_range:
    model = KMeans(n_clusters=k, random_state=0)
    model.fit(df)
    inertias.append(model.inertia_)

plt.figure()
plt.plot(list(k_range), inertias, 'bo-')
plt.xlabel('k')
plt.ylabel('Inertia')
plt.title('Elbow Method')
plt.savefig('elbow_plot.png')
print("Elbow plot saved as elbow_plot.png")
