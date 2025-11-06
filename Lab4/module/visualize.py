import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA

class Visualize:
    @staticmethod
    def tsne(embs, labels, title="t-SNE", perplexity=10):
        if len(embs) < 2: return
        emb2 = TSNE(n_components=2, random_state=42, perplexity=perplexity).fit_transform(embs)
        plt.figure(figsize=(8, 6))
        sc = plt.scatter(*emb2.T, c=labels, s=60)
        plt.title(title)
        plt.legend(*sc.legend_elements(), title="clusters")
        plt.show()

    @staticmethod
    def pca(embs, labels, title="PCA"):
        emb2 = PCA(n_components=2).fit_transform(embs)
        plt.figure(figsize=(7, 6))
        plt.scatter(*emb2.T, c=labels, s=60)
        plt.title(title)
        plt.show()