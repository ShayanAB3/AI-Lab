def convert_classes_index(df,classes):
    y = []
    for i in range(len(df['target'])):
        for j in range(len(classes)):
            if df['target'][i] == classes[j]:
                y.append(j)
    return y