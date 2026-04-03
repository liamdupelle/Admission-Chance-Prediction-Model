# import all necessary modules
import pickle
import streamlit as st
import warnings
warnings.filterwarnings("ignore")
from src.logger.configure_logger import configure_logger
from src.logger.log_decorator import log_decorator
import logging

# configure the logger
configure_logger()

# retrieve the logger object
logger = logging.getLogger(__name__)

# show the title and a description of the application
st.title("Admission Chance Predictor")
st.write("""
This app predicts whether a student is likely to be admitted into
a Master's program at the University of California, Los Angeles (UCLA)
based on various academic performance metrics.
""")

# unpickle a file 
@log_decorator
def unpickle_file(file_path, message):
    
    logger.info("Unpickling " + message)

    # load the file
    file_pickle = open(file_path, "rb")
    file = pickle.load(file_pickle)
    file_pickle.close()
    
    logger.info(f"Successfully Unpickled {file_path}")
    
    return file

# load the pre-trained model
mlp_model = unpickle_file("models/MLPmodel.pkl", "Machine Learning Model")

# load the scaler used for training the model
sc = unpickle_file("models/sc.pkl", "Scaler")

# prepare the form to collect user inputs
with st.form("user_inputs"):
    st.subheader("Applicant Details")
    
    # GRE Score (out of 340)
    GREScore = st.number_input("GRE Score (out of 340)", 
                               min_value=0,
                               max_value=340,
                               step = 1)
    
    # TOEFL Score (out of 120)
    TOEFLScore = st.number_input("TOEFL Score (out of 120)", 
                               min_value=0,
                               max_value=120,
                               step = 1)
    
    # University Ranking (out of 5)
    UniversityRating = st.selectbox("Bachelor University Rating (out of 5)", 
                                    options=["1", "2", "3", "4", "5"])
    
    # Statement of Purpose strength (out of 5)
    SOP = st.number_input("Statement of Purpose Strength (out of 5)", 
                               min_value=0.0,
                               max_value=5.0,
                               step = 0.5)
    
    # Letter of Recommendation strength (out of 5)
    LOR = st.number_input("Letter of Recommendation Strength (out of 5)", 
                               min_value=0.0,
                               max_value=5.0,
                               step = 0.5)
    
    # Undergraduate GPA (out of 10)
    CGPA = st.number_input("Student's Undergraduate GPA (out of 10)", 
                               min_value=0.00,
                               max_value=10.00,
                               step = 0.01)
    
    # Research experience
    Research = st.selectbox("Research Experience", 
                              options=["Yes", "No"])
    
    # submit button
    submitted = st.form_submit_button("Predict Student's Chance of Admission into UCLA")


# handle the dummy variables to pass to the model
if submitted & (mlp_model is not None) & (sc is not None):

    # handle university ratings
    UniversityRating_1 = 1 if UniversityRating == "1" else 0
    UniversityRating_2 = 1 if UniversityRating == "2" else 0
    UniversityRating_3 = 1 if UniversityRating == "3" else 0
    UniversityRating_4 = 1 if UniversityRating == "4" else 0
    UniversityRating_5 = 1 if UniversityRating == "5" else 0

    Research_Yes = 1 if Research == "Yes" else 0
    Research_No = 1 if Research == "No" else 0

    # prepare the input for prediction, same order as training
    prediction_input = [[GREScore,TOEFLScore,SOP,LOR,CGPA,UniversityRating_1,
                         UniversityRating_2,UniversityRating_3, UniversityRating_4, 
                         UniversityRating_5,Research_No,Research_Yes
    ]]
    
    # scale the input features
    @log_decorator
    def transform_inputs(prediction_input):
        logger.info("Starting Transformation of Inputs")
        
        prediction_input = sc.transform(prediction_input)
        
        logger.info("Finished Transformations")
        return prediction_input
    
    prediction_input_scaled = transform_inputs(prediction_input)

    # perform prediction
    @log_decorator
    def predict_price(prediction_input):
        logger.info("Prediction Started")
        
        new_prediction = mlp_model.predict(prediction_input)
        
        logger.info("Prediction Finished")
        return new_prediction
    
    new_prediction = predict_price(prediction_input_scaled)
    
    if new_prediction is not None:
        
        # display the prediction result
        st.subheader("Prediction Result:")
        if new_prediction[0] == 1:
            st.write("You are likely to be admitted into UCLA!")
            logger.info("You are likely to be admitted into UCLA!")
        else:
            st.write("Sorry, you are not likely to be admitted.")
            logger.info("Sorry, you are not likely to be admitted.")
        
    else:
        
        # prediction not able to run
        st.write("The Prediction was not able to run!")

st.write(
    """We used a machine learning (Neural Network) model to predict your likelihood of admission into UCLA, 
    the Loss Curve for the model is shown below."""
)

# display the loss curve of the model
st.image("LossCurve.png")
