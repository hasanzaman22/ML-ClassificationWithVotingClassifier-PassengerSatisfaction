from sklearn.metrics import classification_report

def train_model(model, X_train, y_train):
    model.fit(X_train, y_train)

    y_pred = model.predict(X_train)

    report = classification_report(y_train, y_pred, output_dict=True)

    train_report = {
        'Classification Report': report
    }

    return train_report