import numpy as np
from pathlib import Path
from module.face_and_embeding import face_and_embedding

def load_dataset_and_embeddings(classes, dataset_dir, MIN_PER_CLASS):
    X_imgs, X_embs, y, filenames = [], [], [], []

    for label, cls in enumerate(classes):
        paths = sorted((Path(dataset_dir) / cls).iterdir())
        valid = 0
        for p in paths:
            try:
                img, emb = face_and_embedding(str(p))
                if emb is None: 
                    print("Лицо не найдено:", p); continue
                X_imgs.append(img)
                X_embs.append(emb[0] if emb.ndim > 1 else emb)
                y.append(label)
                filenames.append(str(p))
                valid += 1
            except Exception as e:
                print("Ошибка:", p, e)
        if valid < MIN_PER_CLASS:
            print(f"Мало изображений в {cls}: {valid} < {MIN_PER_CLASS}")

    return np.array(X_imgs), np.vstack(X_embs), np.array(y), classes, filenames
