import numpy as np

def accuracy_score(y_true, y_pred):

    # chuyển về numpy array
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    # đếm số dự đoán đúng
    correct = np.sum(y_true == y_pred)
    # tổng số mẫu
    total = len(y_true)
    # tính accuracy
    return correct / total
