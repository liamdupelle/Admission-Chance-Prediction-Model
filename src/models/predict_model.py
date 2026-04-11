# import metrics to calculate the performance of the model
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
# import the log_decorator for error handling
from ..logger.log_decorator import log_decorator

@log_decorator
def evaluate_model(model, x_test_scaled, y_test):
    """
    Predict the admission chances of the test set
    Calculate the accuracy and F1 score of the Neural Network
    Compute the confusion matrix of the test set

    Args:
        model (model): Trained MLP Classifier model
        x_test_scaled (DataFrame): Scaled input features of test set
        y_test (Series): Target variable of test set

    Returns:
        Series: Predicted admission chances,
        float: Accuracy of Neural Network,
        ndarray: Confusion matrix of test set,
        float: F1 score of Neural Network
    """
    
    # raise error if the model is None
    if model is None:
        raise ValueError("Error in model training")
    
    # prediction the likelihood of admission using the test set    
    y_pred = model.predict(x_test_scaled)
    
    # calculate the accuracy score of the model
    test_accuracy = accuracy_score(y_pred, y_test)
    
    # calculate the confusion matrix
    test_confusion = confusion_matrix(y_test, y_pred)
    
    # calculate the F1 score 
    test_f1_score = f1_score(y_test,y_pred)
    
    return y_pred, round(test_accuracy,2), test_confusion, round(test_f1_score,2)