> Скачайте dataset(Lung Segmentation)
> https://drive.google.com/drive/folders/1i3XnD-JdcPHqGQjHSBw6uaq4V_IzuRNt

# Обьяснение dice_loss
## До:
```python
def dice_loss(pred, target):
    #Your code here

    return 1 - ((2. * intersection + 1e-5) / (pred_sum + target_sum + 1e-5))
```

## После:
```python
def dice_loss(pred, target):
    pred_flat = pred.contiguous().view(-1)
    target_flat = target.contiguous().view(-1)
    
    intersection = (pred_flat * target_flat).sum()
    pred_sum = pred_flat.sum()
    target_sum = target_flat.sum()

    dice = (2. * intersection + 1e-5) / (pred_sum + target_sum + 1e-5)
    return 1 - dice
```

### Пример:
pred = [[1, 0],
        [1, 1]]

target = [[1, 0],
        [1, 1]]

**Разверачиваем матрицу в массив:**
```python
    pred_flat = pred.contiguous().view(-1)
    target_flat = target.contiguous().view(-1)
```
**Подставим:**
```
    pred_flat = [1, 0, 1, 1]
    target_flat = [1, 0, 0, 1]
```
**Следующее нам нужно суммировать массивы**
```python
    intersection = (pred_flat * target_flat).sum()
    pred_sum = (pred_flat * pred_flat).sum()
    target_sum = (target_flat * target_flat).sum() 
```
**Подставим:**
```
    intersection = [1*1, 0*0, 1*0, 1*1] = [1, 0, 0, 1] = 2
    pred_flat = [1, 0, 1, 1] ** 2 = 1 + 0 + 1 + 1 = 3
    target_flat = [1, 0, 0, 1] ** 2 = 1 + 0 + 0 + 1 = 2
```
**Вычисление Dice коэффициента:**
```python
    dice = (2. * intersection + 1e-5) / (pred_sum + target_sum + 1e-5)
```
**Подставим:**
```
    D=(2×2)/(3+2)=4/5=0.8
```

# Обьяснение one_mask
## До:
```python
def one_mask(img):
    #your code here
    try:
        mask_pred = (outputs.cpu().detach().numpy())
    except:
        mask_pred = np.zeros([512,512])
    return img.cpu().detach().numpy(), mask_pred
```

## После:
```python
import torch
import numpy as np

def one_mask(model, img_input):
    model.eval()
    
    with torch.no_grad():
        try:
            if isinstance(img_input, np.ndarray):
                img_np = img_input
                img_tensor = torch.FloatTensor(img_np)
            else:
                img_tensor = img_input
                img_np = img_tensor.cpu().numpy() if hasattr(img_tensor, 'cpu') else img_tensor.numpy()
            
            if img_tensor.dim() == 2:
                img_tensor = img_tensor.unsqueeze(0).unsqueeze(0)
            elif img_tensor.dim() == 3 and img_tensor.shape[0] == 1:
                img_tensor = img_tensor.unsqueeze(0)
            
            if torch.cuda.is_available():
                img_tensor = img_tensor.cuda()
            
            outputs = model(img_tensor)
            mask_pred = torch.sigmoid(outputs).cpu().numpy().squeeze()
            mask_pred = (mask_pred > 0.5).astype(np.uint8)
            
        except Exception as e:
            print(f"Error: {e}")
            mask_pred = np.zeros(img_np.shape[-2:], dtype=np.uint8)
    
    return img_np.squeeze(), mask_pred
```

### Объеснение причины изменение и дополнение кода

```python
model.eval()
    torch.no_grad()
```
> Для экономия памяти и правильное поведение слоёв.

**Формирование переменных img_np - np.ndarray и img_tensor - FloatTensor**
```python
    if isinstance(img_input, np.ndarray):
        img_np = img_input
        img_tensor = torch.FloatTensor(img_np)
    else:
        img_tensor = img_input
        img_np = img_tensor.cpu().numpy() if hasattr(img_tensor, 'cpu') else img_tensor.numpy()
```
> Формирование необходимо для следуюшего шага

**Формирование корректной формы тензора([B, C, H, W])**
```python
    if img_tensor.dim() == 2:
        img_tensor = img_tensor.unsqueeze(0).unsqueeze(0)
    elif img_tensor.dim() == 3 and img_tensor.shape[0] == 1:
        img_tensor = img_tensor.unsqueeze(0)
```
> Наша модель ожидает [B, C, H, W]. 
> Если у img_tensor будет [H, W] или [C, H, W], 
> надо добавить batch и channel. Иначе модель упадёт.

**Перенос тензора CPU на cuda:**
```python
    if torch.cuda.is_available():
        img_tensor = img_tensor.cuda()
```
> Ускоряет вычисление.

**Прогон модели и преобразование в маску**
```python
    outputs = model(img_tensor)
    mask_pred = torch.sigmoid(outputs).cpu().numpy().squeeze()
    mask_pred = (mask_pred > 0.5).astype(np.uint8)
```

### Пример:
```
    outputs = tensor([[[[ 0.8, -1.2],
                        [ 0.0,  0.6 ]]]])

    sigmoid(0.8) ≈ 0.68997
    sigmoid(-1.2) ≈ 0.2315
    sigmoid(0.0) = 0.5
    sigmoid(0.6) ≈ 0.6457

    prob = [[0.69, 0.23],
    [0.5,  0.65]]
    prob = (prob > 0.5).astype(np.uint8)
```

**Результат:**
```
[[1, 0],
 [0, 1]]
```

