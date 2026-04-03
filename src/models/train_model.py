# import the neural network model
from sklearn.neural_network import MLPClassifier
# import module for splitting dataset
from sklearn.model_selection import train_test_split
# import the MinMaxScaler 
from sklearn.preprocessing import MinMaxScaler
# import pickle module
import pickle
# import the log_decorator for error handling
from ..logger.log_decorator import log_decorator

@log_decorator
def model_training(x,y):
    """
    Train the Neural Network model on the dataset

    Args:
        x (DataFrame): Input features
        y (Series): Target variable

    Returns:
        model: Trained Neural Network model,
        DataFrame: Scaled input features of the test set,
        Series: Target variable of the test set
    """
    
    # split the dataset into training and test sets
    x_train, x_test, y_train, y_test = train_test_split(x,y, test_size=0.2, stratify=y, random_state=123)

    # scale the data using the MinMaxScaler
    sc = MinMaxScaler()
    x_train_scaled = sc.fit_transform(x_train)
    x_test_scaled = sc.transform(x_test)
    
    # train the Neural Network model on the training set
    MLPmodel = MLPClassifier(hidden_layer_sizes=(3,4),
                             batch_size=16, 
                             max_iter=200, 
                             random_state=123, 
                             activation="tanh")
    MLPmodel.fit(x_train_scaled,y_train)
    
   # save the training model in the "models" folder
    with open("models/MLPmodel.pkl","wb") as file:
        pickle.dump(MLPmodel,file)
        
    # save the scaler in the "models" folder
    with open("models/sc.pkl","wb") as file:
        pickle.dump(sc,file)
        
    return MLPmodel, x_test_scaled, y_test