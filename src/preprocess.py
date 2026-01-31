import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier

def preprocess_data(random_state: int, voting_type: str, X_train):
    cat_features = X_train.select_dtypes(exclude=[np.number]).columns
    num_features = X_train.select_dtypes(include=[np.number]).columns

    cat_pipeline = Pipeline([
        ('impute', SimpleImputer(strategy='most_frequent')),
        ('encode', OneHotEncoder(sparse_output=False, handle_unknown='ignore'))
    ])

    num_pipeline = Pipeline([
        ('impute', SimpleImputer(strategy='median')),
        ('scale', StandardScaler())
    ])

    transformer = ColumnTransformer([
        ('cat', cat_pipeline, cat_features),
        ('num', num_pipeline, num_features)
    ])

    full_pipeline_lr = Pipeline([
        ('preprocessor', transformer),
        ('estimator', LogisticRegression(random_state=random_state))
    ])

    full_pipeline_rfc = Pipeline([
        ('preprocessor', transformer),
        ('estimator', RandomForestClassifier(n_jobs=-1, random_state=random_state))
    ])

    full_pipeline_gb = Pipeline([
        ('preprocessor', transformer),
        ('estimator', GradientBoostingClassifier(random_state=random_state))
    ])

    voting_clf = VotingClassifier(
        estimators=[
            ('lr', full_pipeline_lr),
            ('rfc', full_pipeline_rfc),
            ('gb', full_pipeline_gb)
        ],
        voting=voting_type
    )

    return voting_clf










