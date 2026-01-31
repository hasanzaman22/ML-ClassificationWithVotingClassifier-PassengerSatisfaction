from sklearn.metrics import classification_report

def test_model(model, X_test, y_test):
    y_pred = model.predict(X_test)

    report = classification_report(y_test, y_pred, output_dict=True)

    test_report = {
        'Classification Report': report
    }

    return test_report