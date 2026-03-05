from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

import joblib


def train_models(X, y):
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42
                                                        )
    lr = LogisticRegression(max_iter=1000)
    dt = DecisionTreeClassifier()
    
    lr.fit(X_train, y_train)
    dt.fit(X_train, y_train)
    
    joblib.dump(lr, 'LogisticRegressionModel.pkl')
    joblib.dump(dt, 'DecisionTreeModel.pkl')
    
    return lr, dt, X_test, y_test
    