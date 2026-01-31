import os
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import pandas as pd
import numpy as np
from src.eda import run_eda
from src.preprocess import preprocess_data
from src.train import train_model
from src.evaluate import test_model
from src.logger import save_run_summary

def main():
    load_dotenv()
    data_path = os.getenv("DATA_PATH")
    output_path = os.getenv("OUTPUT_PATH")
    target = os.getenv("TARGET")
    test_size = float(os.getenv("TEST_SIZE", "0.2"))
    random_state = int(os.getenv("RANDOM_STATE", "42"))
    voting_type = os.getenv("VOTING_TYPE")

    df = pd.read_csv(data_path)

    X = df.drop(target, axis=1)
    y = df[target].copy()

    if y.dtype == 'object':
        le = LabelEncoder()
        y = le.fit_transform(y)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

    eda = run_eda(data_path, output_path, target)
    full_pipeline = preprocess_data(random_state, voting_type, X_train)
    trainModel = train_model(full_pipeline, X_train, y_train)
    testModel = test_model(full_pipeline, X_test, y_test)

    save_run_summary(output_path, eda, trainModel, testModel)

if __name__ == "__main__":
    main()