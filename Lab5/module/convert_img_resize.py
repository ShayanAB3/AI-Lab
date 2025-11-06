from tqdm import tqdm
from cv2 import imread, resize

def convert_img_resize(df:list, size:int):
    img = []
    for ind in tqdm(range(len(df['img']))):
        origImage = imread(df['img'][ind])
        origImage = resize(origImage, (size, size))
        img.append(origImage)
    df['img'] = img
    return img