def dice_loss(pred, target):
    pred_flat = pred.contiguous().view(-1)
    target_flat = target.contiguous().view(-1)
    
    intersection = (pred_flat * target_flat).sum()

    pred_sum = (pred_flat * pred_flat).sum()
    target_sum = (target_flat * target_flat).sum()

    dice = (2. * intersection + 1e-5) / (pred_sum + target_sum + 1e-5)
    return 1 - dice