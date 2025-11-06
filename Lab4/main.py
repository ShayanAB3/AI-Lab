import warnings
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from module.get_classes import get_classes
from module.load_dataset_and_embedding import load_dataset_and_embeddings
from module.agglomerative_from_scratch import agglomerative_from_scratch
from module.map_clusters_to_labels import map_clusters_to_labels

from module.show import Show
from module.visualize import Visualize

from sklearn.cluster import AgglomerativeClustering

warnings.filterwarnings("ignore", category=FutureWarning)

DIR = "./foto"
MIN_PER_CLASS = 10
N_CLASSES = 3


classes = get_classes(DIR)

X_imgs, X_embs, y_true, classes, filenames = load_dataset_and_embeddings(classes,DIR,MIN_PER_CLASS)
print("Загружено изображений:", len(X_imgs), "Эмбеддинги shape:", X_embs.shape)

agg = AgglomerativeClustering(n_clusters=N_CLASSES, metric='cosine', linkage='average')  # создаем модель агломеративной кластеризации

labels_sklearn = agg.fit_predict(X_embs)
labels_custom = agglomerative_from_scratch(X_embs, n_clusters=N_CLASSES, linkage='average')

acc_sk, cm_sk, map_sk, y_sk_mapped = map_clusters_to_labels(y_true, labels_sklearn)
acc_cu, cm_cu, map_cu, y_cu_mapped = map_clusters_to_labels(y_true, labels_custom)

print(f"Confusion matrix (sklearn) acc={acc_sk:.3f}")
print(cm_sk)

print(f"Confusion matrix (custom) acc={acc_cu:.3f}")
print(cm_cu)

Visualize.tsne(X_embs, y_sk_mapped, "t-SNE (sklearn mapped)")
Visualize.tsne(X_embs, y_cu_mapped, "t-SNE (custom mapped)")

Visualize.pca(X_embs,y_sk_mapped)

print("Ошибки sklearn:")
Show.misclassified(X_imgs, y_true, y_sk_mapped, classes, filenames)
print("Ошибки custom:")
Show.misclassified(X_imgs, y_true, y_cu_mapped, classes, filenames)