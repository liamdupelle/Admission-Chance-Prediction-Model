# import the pandas module
import pandas as pd
# import the log_decorator for error handling
from ..logger.log_decorator import log_decorator

@log_decorator
def create_dummy_vars(df):
    """
    Create dummy variables for categorical features
    Separate input features and target variable

    Args:
        df (DataFrame): Preprocessed dataset

    Returns:
        DataFrame: Input features,
        Series: Target variable
    """
    
    # raise error if the DataFrame is None
    if df is None:
        raise ValueError("DataFrame was not properly loaded")
    
    # raise error if required features are missing
    cols = ['Admit_Chance','Serial_No','University_Rating','Research']
    cols_missing = [col for col in cols if col not in df.columns]
    if cols_missing:
        raise ValueError(f"Required columns missing : {cols_missing}")
    
    # convert the target variable to integer data type
    df['Admit_Chance']=(df['Admit_Chance'] >=0.8).astype(int)
    
    # drop unnecessary identifier column
    df = df.drop(['Serial_No'], axis=1)
    
    # convert "University_Rating" and "Research" features to object data type
    df['University_Rating'] = df['University_Rating'].astype('object')
    df['Research'] = df['Research'].astype('object')
    
    # create dummy variables for all categorical features
    df_clean = pd.get_dummies(df, columns=['University_Rating','Research'],dtype='int')
    
    # separate input features from the target variable
    x = df_clean.drop('Admit_Chance', axis=1) 

    # store the target variable in y
    y = df['Admit_Chance']
    
    return x, y