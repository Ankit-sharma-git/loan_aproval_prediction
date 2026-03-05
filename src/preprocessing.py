import pandas as pd

from sklearn.preprocessing import LabelEncoder

def preprocess_data(df):
    
    print(df[' loan_status'].value_counts())
    
    
    df = df.drop(columns=['loan_id'])
    
    for col in df.columns:

        if df[col].dtype == "object":
            df[col] = df[col].fillna(df[col].mode()[0])
        else:
            df[col] = df[col].fillna(df[col].median())
            
    encoder = LabelEncoder()
    
    for col in df.select_dtypes(include='object').columns:
        df[col] = encoder.fit_transform(df[col])
        
    X = df.drop(columns=[" loan_status"])
    y = df[" loan_status"]
    
    return X, y
               