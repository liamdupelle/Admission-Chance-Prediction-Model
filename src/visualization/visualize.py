# import all the plotting modules
import matplotlib.pyplot as plt
import seaborn as sns
# import the confusion matrix
from sklearn.metrics import confusion_matrix
# import numpy module
import numpy as np
# import log_decorator for error handling
from ..logger.log_decorator import log_decorator

@log_decorator 
def plot_loss_curve(model):
    """
    Plot the loss curve of the model

    Args:
        model (model): Neural Network model
    """
    
    # calculate the loss curve
    loss_values = model.loss_curve_

    # plot the loss curve
    plt.figure(figsize=(8, 5))
    plt.plot(loss_values, label='Loss', color='blue')
    plt.title('Loss Curve', fontsize=16)
    plt.xlabel('Iterations', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
    #plt.savefig("LossCurve.png",bbox_inches="tight")

@log_decorator     
def plot_correlation_heatmap(df):
    """
    Plot the correlation heatmap for the numeric features

    Args:
        df (DataFrame): Dataset
    """
    
    plt.figure(figsize=(12,8))
    sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
    plt.title("Correlation Heatmap", fontsize=16)
    plt.tight_layout()
    plt.show()

@log_decorator     
def plot_confusion_matrix(y_true, y_pred, classes, normalize=False,title="Confusion Matrix"):
    """
    Plot the confusion matrix

    Args:
        y_true (Series): Actual chance of admission
        y_pred (Series): Predicted chance of admission
        classes (list): Classes of chance of admission (0 or 1)
        normalize (bool, optional): Normalize the confusion matrix. Defaults to False.
        title (str, optional): Title of the confusion matrix. Defaults to "Confusion Matrix".
    """
    
    # compute the confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1) [:, np.newaxis]
            
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.xlabel('Predicted', fontsize=12)
    plt.ylabel('Actual', fontsize=12)
    plt.title(title, fontsize=16)
    plt.tight_layout()
    #plt.savefig("confusion_matrix.png",bbox_inches="tight")
    plt.show()