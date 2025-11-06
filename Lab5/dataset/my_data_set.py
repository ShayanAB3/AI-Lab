from torch.utils.data import Dataset
from torch import LongTensor
from PIL import Image
from numpy import uint8

class MyDataset(Dataset):
    def __init__(self, data, targets,transform=None):
        self.data = data
        self.targets = LongTensor(targets)
        self.transform = transform

    def __getitem__(self, index):
        x = self.data[index]
        y = self.targets[index]
        if self.transform:
            x = Image.fromarray(self.data[index].astype(uint8))
            x = self.transform(x)

        return x, y

    def __len__(self):
        return len(self.data)