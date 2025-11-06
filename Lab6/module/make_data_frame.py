import re
from collections import defaultdict
from pandas import DataFrame

def make_data_frame(lung_image_paths,mask_image_paths):
    related_paths = defaultdict(list)

    for img_path in lung_image_paths:
        img_match = re.search(r"CXR_png/(.*)\.png$", img_path.replace("\\", "/"))

        if img_match:
            img_name = img_match.group(1)

            for mask_path in mask_image_paths:
                mask_match = re.search(img_name, mask_path)
                if mask_match:
                    related_paths["image_path"].append(img_path)
                    related_paths["mask_path"].append(mask_path)
    return DataFrame.from_dict(related_paths)