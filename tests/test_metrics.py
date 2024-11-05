from src.metrics import accuracy, confusion_matrix, precision_recall_f1


def test_metrics_basic():
    y_true = [1, 0, 1, 1, 0, 0]
    y_pred = [1, 0, 0, 1, 0, 1]
    assert abs(accuracy(y_true, y_pred) - 4 / 6) < 1e-9
    assert confusion_matrix(y_true, y_pred).tolist() == [[2, 1], [1, 2]]
    prf = precision_recall_f1(y_true, y_pred)
    assert abs(prf["precision"] - 2 / 3) < 1e-9
    assert abs(prf["recall"] - 2 / 3) < 1e-9
