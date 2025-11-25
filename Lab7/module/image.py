import matplotlib.pyplot as plt
from torchvision.utils import make_grid
from module.denorm import denorm

class Image:
    def __init__(self, stats):
        self.stats = stats
    def show(self,images, nmax=64):
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.set_xticks([]); ax.set_yticks([])
        ax.imshow(make_grid(denorm(images.detach()[:nmax],self.stats), nrow=8).permute(1, 2, 0))

    def show_batch(self,dl, nmax=64):
        for images, _ in dl:
            self.show(images, nmax)
            break