from sklearn.metrics import confusion_matrix, accuracy_score
from scipy.optimize import linear_sum_assignment
import numpy as np

def map_clusters_to_labels(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)       
    cost = cm.max() - cm                         
    row_ind, col_ind = linear_sum_assignment(cost)
    mapping = {col: row for row, col in zip(row_ind, col_ind)}
    y_pred_mapped = np.array([mapping.get(p, -1) for p in y_pred])
    acc = (y_pred_mapped == y_true).mean()
    cm_mapped = confusion_matrix(y_true, y_pred_mapped, labels=range(len(np.unique(y_true))))
    return acc, cm_mapped, mapping, y_pred_mapped