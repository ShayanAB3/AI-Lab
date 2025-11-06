from os import listdir, path
from pandas import DataFrame

def make_data_frame(DIR, limit) -> DataFrame:
    classes = listdir(DIR)
    classes = classes[:limit]

    train_files = []
    target_files = []

    for fish_type in classes:
        for file in listdir(path.join(DIR,fish_type)):
            train_files.append(path.join(DIR, fish_type, file))
            target_files.append(fish_type)

    df = DataFrame({'img' : train_files, 'target' : target_files})
    return df