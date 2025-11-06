from torch.utils.data import Dataset

class MyDataset(Dataset):
    def __init__(self, data, targets, transform):
        self.data = data
        self.targets = targets
        self.transforms = transform

    def __getitem__(self, index):
        x = self.data[index]
        y = self.targets[index]
        
        if self.transforms:
            x, y = self.transforms(x, y)
        return x, y

    def __len__(self):
        return len(self.data)