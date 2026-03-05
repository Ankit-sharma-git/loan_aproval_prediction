from src.data_loader import load_data
from src.preprocessing import preprocess_data
from src.imbalance import balance_data
from src.train import train_models
from src.evaluate import evaluate

def main():
    
    df = load_data('data/raw/loan_approval_dataset.csv')
    
    X, y = preprocess_data(df)
    
    X_bal, y_bal = balance_data(X, y)
    
    lr, dt, X_test, y_test = train_models(X_bal, y_bal)
    
    print("Logistic Regression:")
    evaluate(lr, X_test, y_test)
    
    print("Decision Tree:")
    evaluate(dt, X_test, y_test)
    
if __name__ == "__main__":
    main()