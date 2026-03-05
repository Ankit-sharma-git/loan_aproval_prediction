from imblearn.over_sampling import SMOTE 

def balance_data(X, y):
    smote =  SMOTE(random_state=42)
    
    X_resampled, y_resampled = smote.fit_resample(X, y)
    
    return X_resampled, y_resampled