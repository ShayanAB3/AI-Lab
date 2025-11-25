def denorm(img_tensors, stats):
    return img_tensors * stats[1][0] + stats[0][0]