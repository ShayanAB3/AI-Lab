import torch
from torch.nn import MaxPool2d

x = torch.tensor([[
     [[1, 2, 3, 0],
     [4, 5, 6, 1],
     [7, 8, 9, 2],
     [0, 1, 2, 3]]
]], dtype=torch.float32)

print("Вход: ")
print(x)

pool = MaxPool2d(kernel_size=2, stride=2)
y = pool(x)

print("\nПосле MaxPool2d(kernel_size=2, stride=2):")
print(y)

#Берём окна 2×2:
#(верхний левый): [[1,2],[4,5]] → max = 5
#(верхний правый): [[3,0],[6,1]] → max = 6
#(нижний левый): [[7,8],[0,1]] → max = 8
#(нижний правый): [[9,2],[2,3]] → max = 9