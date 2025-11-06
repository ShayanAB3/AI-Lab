import torch
from PIL import Image
from numpy import stack
from facenet_pytorch import MTCNN, InceptionResnetV1

def face_and_embedding(img_path):
    device = torch.device('cpu')
    mtcnn = MTCNN(device=device)
    resnet = InceptionResnetV1(pretrained='vggface2').eval()

    img = Image.open(img_path)

    img_cropped = mtcnn(img)
    img_new = img_cropped.numpy()
    img_new = stack((img_new[0], img_new[1], img_new[2]), axis=2)

    img_embedding = resnet(img_cropped.unsqueeze(0)).detach().numpy()
    return img_new, img_embedding