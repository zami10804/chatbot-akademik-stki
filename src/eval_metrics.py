from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

def classification_metrics(y_true, y_pred):
    """
    Menghitung metrik evaluasi klasifikasi
    """
    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    cm = confusion_matrix(y_true, y_pred)

    return accuracy, macro_f1, cm
