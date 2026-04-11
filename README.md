# Admission Chance Predictor
This application predicts the chance of a student being admitted into a Master's program at the University of California, Los Angeles (UCLA) based on inputs derived from the Admission dataset. The model aims to help users assess admission chance for UCLA by leveraging machine learning predictions. 

## Features
- User-friendly interface powered by Streamlit.
- Input form to enter details such as bachelor university ranking, undergraduate GPA, research experience, and other relevant features.
- Real-time prediction of admission chance based on the trained model.

## Dataset
The application includes features such as:
- GRE score
- TOEFL score
- University rating
- Undergraduate GPA
- Research experience
- And other factors affecting admission chance.

## Technologies Used
- **Streamlit**: For building the web application.
- **Scikit-learn**: For model training and evaluation.
- **Pandas** and **NumPy**: For data preprocessing and manipulation.
- **Matplotlib** and **Seaborn**: For exploratory data analysis and visualization.

## Model
A Neural Network (MLP Classifier) model is used to predict a student's likelihood of admission into UCLA.

## Instructions 
- Enter the applicant's academic performance metrics in the Applicant Details form
- Submit the form by pressing the "Predict Student's Chance of Admission into UCLA" button
- The predicted likelihood will be displayed in the "Prediction Result:" section
- The loss curve and confusion matrix of the model are displayed below the prediction result