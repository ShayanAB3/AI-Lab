import os
import torch
import numpy as np
import time

from module.make_data_frame import make_data_frame
from module.prepare_train_test import prepare_train_test
from module.get_transform import get_transform
from module.dice_loss import dice_loss
from module.show_plot_training_and_validation import show_plot_trainning_and_validation
from module.one_mask_v2 import one_mask
from module.metrics import Metrics


from dataset.mydataset import MyDataset

from glob import glob
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm
from segmentation_models_pytorch import Unet
from torch.optim import SGD

lung_image_paths = glob(os.path.join("Lung Segmentation/CXR_png/*.png"))
mask_image_paths = glob(os.path.join("Lung Segmentation/masks/*.png"))

paths_df = make_data_frame(lung_image_paths, mask_image_paths)

xray_num = 5
img_path = paths_df["image_path"][xray_num]
mask_path = paths_df["mask_path"][xray_num]

img = Image.open(img_path)
mask = Image.open(mask_path)

img_array, mask_array = prepare_train_test(paths_df, resize_shape = (224,224), color_mode = "gray")

X_train, X_test = img_array[:105], img_array[105:]
y_train, y_test = mask_array[:105], mask_array[105:]

dataset = MyDataset(X_train,y_train, get_transform(True))
train_loader = DataLoader(dataset, batch_size=4)

testset = MyDataset(X_test,y_test, get_transform(True))
val_loader = DataLoader(testset, batch_size=4)


model = Unet(
    encoder_name="resnet50",
    encoder_weights="imagenet",  
    in_channels=1,
    classes=1
).cuda()

criterion = dice_loss
optimizer = SGD(model.parameters(), lr=1e-2, momentum=0.9, weight_decay=1e-4)

losses = []
vlosses = []

iter_num = 0
n_epoch = 50
start_time = time.time()

for epoch_num in range(n_epoch):
    loss_ = []
    vloss_ = []
    for i_batch, sampled_batch in enumerate(train_loader):
        image_batch, label_batch = sampled_batch
        image_batch = image_batch.float()
        image_batch, label_batch = image_batch.cuda(), label_batch.cuda()
        outputs = model(image_batch)
        outputs = torch.squeeze(outputs, 1)
        loss = criterion(outputs, label_batch.float())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        loss_.append(loss.item())
    losses.append(np.mean(loss_,axis = 0))
    print('train epoch ',epoch_num)
    print('-------- train dice ce total', np.mean(loss_,axis = 0))
    with torch.no_grad():
        for i_batch, sampled_batch1 in enumerate(val_loader):
            image_batch1, label_batch1 = sampled_batch1
            image_batch1 = image_batch1.float()
            image_batch1, label_batch1 = image_batch1.cuda(), label_batch1.cuda()
            outputs1 = model(image_batch1)
            outputs1 = torch.squeeze(outputs1, 1)
            vloss = criterion(outputs1, label_batch1.float())
      
            vloss_.append(vloss.item())
        vlosses.append(np.mean(vloss_,axis = 0))
        print('-------- test loss ', np.mean(vloss_,axis = 0))
end_time = time.time()

print(f"Train samples: {len(train_loader.dataset)}")
print(f"Val samples: {len(val_loader.dataset)}")

show_plot_trainning_and_validation(losses,vlosses)


dice = []
hd = []
prec = []
rec = []
iou = []

for ind, img in tqdm(enumerate(X_test)):
    _, mask_pred = one_mask(model, img)
    mask_true = y_test[ind]
    
    if mask_pred.ndim > 2:
        mask_pred = mask_pred.squeeze()
    
    dice.append(Metrics.calculate_dice_coefficient(mask_true, mask_pred))
    hd.append(Metrics.hausdorff_distance(mask_true, mask_pred))  # убрали [0][0]
    prec.append(Metrics.precision_score(mask_true, mask_pred))
    rec.append(Metrics.recall_score(mask_true, mask_pred))
    iou.append(Metrics.calculate_iou(mask_true, mask_pred))

print(f"Hausdorff Distance: {np.mean(hd):.3f}")
print(f"Dice Coefficient: {np.mean(dice):.3f}")
print(f"IoU: {np.mean(iou):.3f}")
print(f"Precision: {np.mean(prec):.3f}")
print(f"Recall: {np.mean(rec):.3f}")
