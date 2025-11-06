import torchvision.transforms.functional as F
from torchvision import transforms as T

class ToTensor:
    def __call__(self, image, mask):
        image = F.to_tensor(image)
        mask = F.to_tensor(mask)
        return image, mask

class Compose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, image, mask):
        for t in self.transforms:
            image, mask = t(image, mask)
        return image, mask

class Normalize:
    def __call__(self, image, mask):
        # Нормализация для ImageNet pretrained weights
        mean = [0.485, 0.456, 0.406]  # ImageNet mean
        std = [0.229, 0.224, 0.225]   # ImageNet std
        
        # Для grayscale повторяем значения по каналам
        if image.shape[0] == 1:
            mean = [mean[0]]  # для одного канала
            std = [std[0]]
        
        image = F.normalize(image, mean=mean, std=std)
        return image, mask

def get_transform(train):
    transforms_list = []
    
    if train:
        transforms_list.extend([
            ToTensor(),
            Normalize()
        ])
    return Compose(transforms_list)


def get_transform1(train):
    transforms_list = []
    transforms_list.append([ToTensor()])
    return Compose(transforms_list)