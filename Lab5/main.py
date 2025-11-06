from module.make_data_frame import make_data_frame
from module.convert_img_resize import convert_img_resize
from module.convert_classes_index import convert_classes_index
from module.show_metrics import show_metrics

from dataset.my_data_set import MyDataset

from model.my_conv_net import MyConvNet

from sklearn.model_selection import train_test_split
from torchvision.transforms import Compose, ToTensor
from torch.utils.data import DataLoader
from torch.cuda import is_available
from torch import device, long, float32, no_grad
from torch.nn import CrossEntropyLoss
from torch.optim import Adam
from numpy import mean

import matplotlib.pyplot as plt

DIR = './NA_Fish_Dataset'
LIMIT_CLASSES = 3
SIZE = 256

classes = ['Sea Bass', 'Trout', 'Horse Mackerel']
class_to_idx = {cls_name: idx for idx, cls_name in enumerate(classes)}
idx_to_class = {v: k for k, v in class_to_idx.items()}

df = make_data_frame(DIR=DIR, limit=LIMIT_CLASSES)
img = convert_img_resize(df, size=SIZE)

CLASSES = df['target'].unique()

list_class_index = convert_classes_index(df,classes=CLASSES)

X_train, X_test, y_train, y_test = train_test_split(img, list_class_index, test_size=0.2, random_state=10)


transform = Compose([ToTensor()])
dataset = MyDataset(X_train,y_train, transform=transform)
trainloader = DataLoader(dataset, batch_size=4)

testset = MyDataset(X_test,y_test, transform=transform)
testloader = DataLoader(testset, batch_size=4)

net = MyConvNet().cuda() if is_available() else MyConvNet()

batch = []
batch = next(iter(trainloader))
print(batch[0].shape)

device = device('cuda' if is_available() else 'cpu')
loss_fn = CrossEntropyLoss()
optimizer = Adam(net.parameters(), lr=1e-4)

train_losses = []
test_losses = []
running_loss = 0

for epoch in (range(10)):
    train_loss = []
    test_loss = []
    for i, batch in enumerate(trainloader):
        X_batch, y_batch = batch
        X_batch = X_batch.to(device=device, dtype=float32)
        y_batch = y_batch.to(device = device, dtype = long)
        optimizer.zero_grad()
        y_pred = net(X_batch)
        loss = loss_fn(y_pred, y_batch)
        loss.backward()
        optimizer.step()
        train_loss.append(loss.item())
        net.train(False)

    with no_grad():
        for i, batch in enumerate(testloader):
            X_test_batch, y_pred_batch = batch
            X_test_batch = X_test_batch.to(device=device, dtype=float32)
            y_pred_batch = y_pred_batch.to(device=device, dtype=long)
            y_test_pred = net(X_test_batch)
            test_l = loss_fn(y_test_pred, y_pred_batch)
            test_loss.append(test_l.item())

    train_losses.append(mean(train_loss))
    test_losses.append(mean(test_loss))
    print('Epoch ',epoch, ' Train_loss ',mean(mean(train_loss)), ' Test_loss ',mean(test_loss))

plt.figure(figsize=(10,7))
plt.plot(range(len(train_losses)), train_losses, label='train')
plt.plot(range(len(test_losses)), test_losses, label='test')
plt.legend()
plt.show()

show_metrics(net,X_test,y_test,transform,device)