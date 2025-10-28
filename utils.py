
import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

class OutlierCapper(BaseEstimator, TransformerMixin):
  
    def __init__(self, factor=1.5):
        self.factor = factor
        self.lower_caps_ = {}
        self.upper_caps_ = {}
        self.numeric_cols_ = None 

    def fit(self, X, y=None):
        X_df = pd.DataFrame(X) 
        self.numeric_cols_ = X_df.select_dtypes(include=np.number).columns
        for col in self.numeric_cols_:
            q1 = X_df[col].quantile(0.25)
            q3 = X_df[col].quantile(0.75)
            iqr = q3 - q1
            lower = q1 - self.factor * iqr
            upper = q3 + self.factor * iqr
            self.lower_caps_[col] = lower
            self.upper_caps_[col] = upper
        return self

    def transform(self, X, y=None):
        X_copy = pd.DataFrame(X).copy() 
       
        if isinstance(X, np.ndarray) and hasattr(self, 'numeric_cols_'):
             temp_cols = [f'col_{i}' for i in range(X.shape[1])]
             X_copy = pd.DataFrame(X, columns=temp_cols)
             # Map fitted numeric cols based on expected order or index
             # This assumes the order of columns in numpy array matches fit order
             fitted_cols_in_order = [temp_cols[i] for i, col_name in enumerate(X_df.columns) if col_name in self.numeric_cols_] # Example assuming X_df columns available or use indices
        elif hasattr(self, 'numeric_cols_'): # If X is DataFrame
            fitted_cols_in_order = [col for col in self.numeric_cols_ if col in X_copy.columns]
        else: # Fallback or error if fit wasn't called or numeric_cols_ not set
             return X_copy.values 

        for col in fitted_cols_in_order: # Only cap columns identified in fit
            if col in self.lower_caps_:
                 X_copy[col] = np.clip(
                     X_copy[col],
                     self.lower_caps_[col],
                     self.upper_caps_[col]
                 )
        # Return as numpy array for scikit-learn compatibility
        return X_copy.values # Return NumPy array