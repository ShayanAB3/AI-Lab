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