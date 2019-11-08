"""
===========================================================
A demo of K-Means clustering on the handwritten digits data
===========================================================

In this example we compare the various initialization strategies for
K-means in terms of runtime and quality of the results.

As the ground truth is known here, we also apply different cluster
quality metrics to judge the goodness of fit of the cluster labels to the
ground truth.

Cluster quality metrics evaluated (see :ref:`clustering_evaluation` for
definitions and discussions of the metrics):

=========== ========================================================
Shorthand    full name
=========== ========================================================
homo         homogeneity score
v-meas       V measure
silhouette   silhouette coefficient
=========== ========================================================

"""
#print(__doc__)

from time import time
import numpy as np
import matplotlib.pyplot as plt

from sklearn import metrics
from sklearn.cluster import KMeans
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.preprocessing import scale

np.random.seed(56) # a voir si on garde cette valeur la

digits = load_digits()
data = scale(digits.data)

n_samples, n_features = data.shape
n_digits = len(np.unique(digits.target))
labels = digits.target

sample_size = 300 # qu'est-ce que ça siginifie ? Le nombre de digits que l'on prends pour tester la perf ?

print("n_digits: %d, \t n_samples %d, \t n_features %d"
			% (n_digits, n_samples, n_features))


print(82 * '_')
#print('init\t\ttime\tinertia\thomo\tcompl\tv-meas\tARI\tAMI\tsilhouette')
print('Algorithme\tTemps\tV-mesure\tScore Silhouette') # on se concentre sur le temps pris par l'algo, la perf et ce que l'on a vu en demo
#score silhouette des donnees (demo), v-mesure (cours)

# Benchmark sur k-moyennes, en utilisant la distance euclidienne comme metrique de mesure de performance
# Bench de perf sur la taille des echantillons MNIST DEPUIS Scikitlearn (echantillon reduit)
def banc_essai(estimator, name, data, metric):
		t0 = time()
		estimator.fit(data)
		#    ('init\t\ttime\tinertia\thomo\tcompl\tv-meas\tARI\tAMI\tsilhouette')
		#     	   '%-9s\t%.2fs\t%.3f\t%.3f' -> ce que l'on va garder avec ce qui a ete dit plus haut
		print('%-9s\t%.2fs\t%.3f\t\t%.3f'
					% (name, (time() - t0),
						 metrics.v_measure_score(labels, estimator.labels_),
						 metrics.silhouette_score(data, estimator.labels_, metric=metric, sample_size=n_samples))) #sample_size=sample_size

# On connait deja le nombre de classes (les chiffres de 0 a 9), d'ou le n_init = 10
# On peut utiliser init=randmo pour k-means, mais on veut obtenir la meme seed pour comparer
# les performances de maniere consistente
banc_essai(KMeans(init='k-means++', n_clusters=n_digits, n_init=10),
							name="k-means++", data=data, metric='euclidean')

banc_essai(KMeans(init='random', n_clusters=n_digits, n_init=10),
							name="random", data=data, metric='euclidean')

# in this case the seeding of the centers is deterministic, hence we run the
# kmeans algorithm only once with n_init=1
pca = PCA(n_components=n_digits).fit(data)
banc_essai(KMeans(init=pca.components_, n_clusters=n_digits, n_init=1),
							name="PCA",
							data=data, metric='euclidean')
print(82 * '_')

# On va reprendre cette partie plus tard, c'est juste pour afficher les resultats
# sur un plot
# #############################################################################
# Visualize the results on PCA-reduced data

reduced_data = PCA(n_components=2).fit_transform(data)
kmeans = KMeans(init='k-means++', n_clusters=n_digits, n_init=10)
kmeans.fit(reduced_data)

# Step size of the mesh. Decrease to increase the quality of the VQ.
h = .02     # point in the mesh [x_min, x_max]x[y_min, y_max].

# Plot the decision boundary. For that, we will assign a color to each
x_min, x_max = reduced_data[:, 0].min() - 1, reduced_data[:, 0].max() + 1
y_min, y_max = reduced_data[:, 1].min() - 1, reduced_data[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))

# Obtain labels for each point in mesh. Use last trained model.
Z = kmeans.predict(np.c_[xx.ravel(), yy.ravel()])

# Put the result into a color plot
Z = Z.reshape(xx.shape)
plt.figure(1)
plt.clf()
plt.imshow(Z, interpolation='nearest',
					 extent=(xx.min(), xx.max(), yy.min(), yy.max()),
					 cmap=plt.cm.Paired,
					 aspect='auto', origin='lower')

plt.plot(reduced_data[:, 0], reduced_data[:, 1], 'k.', markersize=2)
# Plot the centroids as a white X
centroids = kmeans.cluster_centers_
plt.scatter(centroids[:, 0], centroids[:, 1],
						marker='x', s=169, linewidths=3,
						color='w', zorder=10)
plt.title('K-medoid appliqué sur le jeu MNIST (reduit avec PCA)\n')
plt.xlim(x_min, x_max)
plt.ylim(y_min, y_max)
plt.xticks(())
plt.yticks(())
plt.show()
