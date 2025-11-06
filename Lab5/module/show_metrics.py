from torch import no_grad, float32, max, stack
from sklearn.metrics import confusion_matrix, classification_report

def show_metrics(net, X_test, y_test, transform, device):
    net.eval()
    with no_grad():
        X_test_tensor = stack([transform(x) for x in X_test]).to(device=device, dtype=float32)
        outputs = net(X_test_tensor)
        _, y_pred_tensor = max(outputs, 1)
        y_pred = y_pred_tensor.cpu().numpy()

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))