import numpy as np

from pathlib import Path

def get_classes(dataset_dir):
    classes = sorted([d.name for d in Path(dataset_dir).iterdir()
                  if d.is_dir() and not d.name.startswith('.') and any(f.suffix.lower() in ['.jpg','.png','.jpeg'] for f in d.iterdir())])
    
    return classes