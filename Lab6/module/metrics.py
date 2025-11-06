import numpy as np
from scipy.spatial.distance import cdist

class Metrics:
    def calculate_dice_coefficient(mask_true, mask_pred):
        """
        Calculate Dice Coefficient: Разница двумя бинарными масками
        """
        mask_true = (mask_true > 0.5).astype(np.float32)
        mask_pred = (mask_pred > 0.5).astype(np.float32)

        mask_true_flat = mask_true.flatten()
        mask_pred_flat = mask_pred.flatten()

        intersection = np.sum(mask_true_flat * mask_pred_flat)
        total = np.sum(mask_true_flat) + np.sum(mask_pred_flat)

        if total == 0:
            return 1.0

        dice_coefficient = (2. * intersection) / total
        return dice_coefficient

    def precision_score(groundtruth_mask, pred_mask):
        """
        Calculate Precision between two binary masks
        """
        groundtruth_mask = (groundtruth_mask > 0.5).astype(bool)
        pred_mask = (pred_mask > 0.5).astype(bool)

        # True Positives (TP): correctly predicted foreground
        tp = np.sum(np.logical_and(pred_mask, groundtruth_mask))
        # False Positives (FP): incorrectly predicted foreground
        fp = np.sum(np.logical_and(pred_mask, np.logical_not(groundtruth_mask)))

        if tp + fp == 0:
            return 0.0

        precision = tp / (tp + fp)
        return round(precision, 3)

    def recall_score(groundtruth_mask, pred_mask):
        """
        Calculate Recall (Sensitivity) between two binary masks
        """
        groundtruth_mask = (groundtruth_mask > 0.5).astype(bool)
        pred_mask = (pred_mask > 0.5).astype(bool)

        # True Positives (TP): correctly predicted foreground
        tp = np.sum(np.logical_and(pred_mask, groundtruth_mask))
        # False Negatives (FN): missed foreground
        fn = np.sum(np.logical_and(np.logical_not(pred_mask), groundtruth_mask))

        if tp + fn == 0:
            return 0.0

        recall = tp / (tp + fn)
        return round(recall, 3)

    def calculate_iou(mask_true, mask_pred):
        """
        Calculate Intersection over Union (IoU/Jaccard Index) between two binary masks
        """
        mask_true = (mask_true > 0.5).astype(np.float32)
        mask_pred = (mask_pred > 0.5).astype(np.float32)

        intersection = np.sum(mask_true * mask_pred)
        union = np.sum(mask_true) + np.sum(mask_pred) - intersection

        # Avoid division by zero
        if union == 0:
            return 0.0

        iou = intersection / union
        return iou

    def hausdorff_distance(mask1, mask2):
        """
        Calculate Hausdorff Distance between two binary masks
        """
        mask1 = (mask1 > 0.5).astype(np.uint8)
        mask2 = (mask2 > 0.5).astype(np.uint8)

        coords1 = np.column_stack(np.where(mask1 > 0))
        coords2 = np.column_stack(np.where(mask2 > 0))

        if len(coords1) == 0 or len(coords2) == 0:
            return float('inf')

        distance_matrix = cdist(coords1, coords2, metric='euclidean')

        h1 = np.max(np.min(distance_matrix, axis=1))
        h2 = np.max(np.min(distance_matrix, axis=0))

        hausdorff_distance = max(h1, h2)
        return hausdorff_distance