import os
import numpy as np
import matplotlib.pyplot as plt

class Show:
    @staticmethod
    def grid(imgs, titles=None, cols=5, figsize=(12, 8)):
        plt.figure(figsize=figsize)
        for i, img in enumerate(imgs, 1):
            plt.subplot(int(np.ceil(len(imgs) / cols)), cols, i)
            plt.imshow(img)
            if titles: plt.title(titles[i-1], fontsize=9)
            plt.axis('off')
        plt.tight_layout()
        plt.show()

    @staticmethod
    def misclassified(X_imgs, y_true, y_pred, classes, filenames, max_show=20):
        bad = np.where(y_true != y_pred)[0]
        if not len(bad): return print("Ошибок нет")

        sel = bad[:max_show]
        imgs = [X_imgs[i] for i in sel]
        titles = [f"true={classes[y_true[i]]}\npred={classes[y_pred[i]]}\n{os.path.basename(filenames[i])}" for i in sel]
        Show.grid(imgs, titles, cols=4, figsize=(12, 3 * int(np.ceil(len(imgs)/4))))
