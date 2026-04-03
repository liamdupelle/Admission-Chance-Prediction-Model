# import the pandas module for loading the raw dataset
import pandas as pd
# import the log_decorator for error handling
from ..logger.log_decorator import log_decorator

@log_decorator
def load_and_preprocess_data(file_path):
    """
    Load the raw data file "Admission.csv"
    Drop all duplicate rows

    Args:
        file_path (str): File path of the raw dataset

    Returns:
        DataFrame: Dataset with duplicate rows removed
    """
    
    # raise error if the file path is empty
    if not file_path:
        raise ValueError(f"File path is empty : {file_path}")
    
    # load the raw data from "Admission.csv" into a DataFramet    
    df = pd.read_csv(file_path)
    
    # remove duplicate rows from the DataFrame
    df.drop_duplicates(inplace = True)
    
    return df