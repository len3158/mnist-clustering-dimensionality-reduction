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
from sklearn.metrics import silhouette_score
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.preprocessing import scale
from sklearn.neighbors import KNeighborsClassifier

seed = np.random.seed(56) # a voir si on garde cette valeur la

digits = load_digits()
data = scale(digits.data)

n_samples, n_features = data.shape
n_digits = len(np.unique(digits.target))
labels = digits.target

sample_size = 300 # qu'est-ce que ça siginifie ? Le nombre de digits que l'on prends pour tester la perf ?

#Pretraitement des donnees pour knn, on divise notre ensemble de validation et d'entrainement
# 75% pour l'entrainement et 25% pour le test
(trainData, testData, trainLabels, testLabels) = train_test_split(np.array(digits.data), digits.target, test_size=0.25, random_state=np.random.seed(56))

# Notre ensenble de validation, 10% restants
(trainData, valData, trainLabels, valLabels) = train_test_split(trainData, trainLabels, test_size=0.1, random_state=np.random.seed(84))

print("n_digits: %d, \t n_samples: %d, \t n_features: %d"
			% (n_digits, n_samples, n_features))

# Benchmark sur k-moyennes, en utilisant la distance euclidienne comme metrique de mesure de performance
# Bench de perf sur la taille des echantillons MNIST DEPUIS Scikitlearn (echantillon reduit)
def banc_essai_kmeans(modele, name, data, metric):
		t0 = time()
		modele.fit(data)
		print('%-9s\t%.2fs\t%.3f\t\t%.3f'
					% (name, (time() - t0),
						 metrics.v_measure_score(labels, modele.labels_),
						 metrics.silhouette_score(data, modele.labels_, metric=metric, sample_size=n_samples))) #sample_size=sample_size
						
def banc_essai_knn(estimator, name, data, metric):
		t0 = time()
		
		#On entraine le classificateur
		modele = estimator
		modele.fit(trainData, trainLabels)

		# Calcule les predictions de chaque chiffre
		predictions = modele.predict(testData)
		t1 = time() - t0
		# Affiche la precision de chaque chiffre determine
		print(classification_report(testLabels, predictions))
		print('Temps: %.2fs' % (t1))
		
# La performance des algorithmes knn et k-moyennes sans reduction de dimensionnalite
# On connait deja le nombre de classes (les chiffres de 0 a 9), d'ou le n_init = 10
# On peut utiliser init=random pour k-means, mais on veut obtenir la meme seed pour comparer
# les performances de maniere consistente

#Pour la performance de l'algorithme, on a determine que le nombre de voisins pouvait etre < 13 pour la meilleure precisione (scikit learn)
#La distance de Minkowski est quasi-equivalente a celle de la distance euclidienne
print(82 * '_')
print("Performance de l'algorithme knn")
banc_essai_knn(KNeighborsClassifier(algorithm='auto', leaf_size=10, metric='minkowski', metric_params=None, n_jobs=None, n_neighbors=5, p=2, weights='distance'), name="KNeighbors", data=data.shape, metric='euclidean')

print(82 * '_')

print('Algorithme\tTemps\tV-mesure\tScore Silhouette') # on se concentre sur le temps pris par l'algo, la perf et ce que l'on a vu en demo
#score silhouette des donnees (demo), v-mesure (cours)

#k-means a besoin d'une valeur initiale pour determiner la position des centroides
#Dans la documentation de scikit-lear, il y a quelques manieres de faire, notemment
#k-means++, ou une seed aleatoire qui placera les centroides de maniere aleatoire
banc_essai_kmeans(KMeans(init='k-means++', n_clusters=n_digits, n_init=10),
							name="k-means++", data=data, metric='euclidean')

banc_essai_kmeans(KMeans(init='random', n_clusters=n_digits, n_init=10),
							name="random", data=data, metric='euclidean')

# in this case the seeding of the centers is deterministic, hence we run the
# kmeans algorithm only once with n_init=1
# Mais avec PCA ici, on veut afficher les memes centroides obtenus que lorsque l'on a calcule kMeans precedemment
#On lance l'algorithme une fois avec une valeur determinee
pca = PCA(n_components=n_digits).fit(data)
banc_essai_kmeans(KMeans(init=pca.components_, n_clusters=n_digits, n_init=1),
							name="PCA",
							data=data, metric='euclidean')

print(82 * '_')

# On va reprendre cette partie plus tard, c'est juste pour afficher les resultats
# sur un plot
# #############################################################################
# Visualize the results on PCA-reduced data
#
#reduced_data = PCA(n_components=2).fit_transform(data)
#kmeans = KMeans(init='k-means++', n_clusters=n_digits, n_init=10)
#kmeans.fit(reduced_data)
#
## Step size of the mesh. Decrease to increase the quality of the VQ.
#h = .02     # point in the mesh [x_min, x_max]x[y_min, y_max].
#
## Plot the decision boundary. For that, we will assign a color to each
#x_min, x_max = reduced_data[:, 0].min() - 1, reduced_data[:, 0].max() + 1
#y_min, y_max = reduced_data[:, 1].min() - 1, reduced_data[:, 1].max() + 1
#xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
#
## Obtain labels for each point in mesh. Use last trained model.
#Z = kmeans.predict(np.c_[xx.ravel(), yy.ravel()])
#
## Put the result into a color plot
#Z = Z.reshape(xx.shape)
#plt.figure(1)
#plt.clf()
#plt.imshow(Z, interpolation='nearest',
#					 extent=(xx.min(), xx.max(), yy.min(), yy.max()),
#					 cmap=plt.cm.Paired,
#					 aspect='auto', origin='lower')
#
#plt.plot(reduced_data[:, 0], reduced_data[:, 1], 'k.', markersize=2)
## Plot the centroids as a white X
#centroids = kmeans.cluster_centers_
#plt.scatter(centroids[:, 0], centroids[:, 1],
#						marker='x', s=169, linewidths=3,
#						color='w', zorder=10)
#plt.title('K-medoid appliqué sur le jeu MNIST (reduit avec PCA)\n')
#plt.xlim(x_min, x_max)
#plt.ylim(y_min, y_max)
#plt.xticks(())
#plt.yticks(())
#plt.show()
