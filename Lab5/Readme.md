> Скачайте dataset(NA_Fish_Dataset)
> https://drive.google.com/drive/folders/1WJemKpDspMnvEU_4oyxkxAxgvVihuKr5?usp=sharing
# Обьяснение
## До:
```python
class MyConvNet(nn.Module):
    def __init__(self):
        # вызов конструктора предка
        super(MyConvNet, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=6, kernel_size=5)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(in_channels= #your code, out_channels=16, kernel_size=5)
        self.fc1 = nn.Linear(#your code, 120)  # !!!
        self.fc2 = nn.Linear(#your code, 84)
        self.fc3 = nn.Linear(84, #your code)
    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        #print(x.shape)
        x = x.view(-1, #your code)  # !!!
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x
```

## После:
```
import torch.nn as nn

class MyConvNet(nn.Module):
    def __init__(self):
        super(MyConvNet, self).__init__()

        self.conv1 = nn.Conv2d(in_channels=3, out_channels=6, kernel_size=5)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5)
        self.relu = nn.ReLU()

        self.fc1 = nn.Linear(16 * 61 * 61, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 3)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(-1, 16 * 61 * 61)
 
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x
```

> Чтобы обьяснить появление числа 61. Нам нужно понять, что такое Размер результирующий матрицы.
X - размер входящей матрицы.
F - размер фильтра
P - отступ
Формула: **R = X - F + P**;

1. После conv1 (5×5, без паддинга):
-> 256 - 5 + 1 = 252
2. После pool:
-> 252 / 2 = 126
3. После conv2 (5×5):
-> 126 - 5 + 1 = 122
4. После второго pool:
-> 122 / 2 = 61
Итого: 16 каналов × 61 × 61
