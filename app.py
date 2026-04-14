import streamlit as st
import pandas as pd
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
import os

st.set_page_config(page_title="Sales Predictor", page_icon="📈", layout="centered")

@st.cache_resource
def load_and_train_model():
    """Load data and train a polynomial regression model.
    Cached so it only runs once per server start or file change.
    """
    # Assuming app.py is in the same directory as advertising.csv
    file_path = os.path.join(os.path.dirname(__file__), "advertising.csv")
    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        st.error(f"Dataset not found at {file_path}. Please ensure advertising.csv is in the correct directory.")
        return None, None
    
    # Features and Target
    X = df[['TV', 'Radio', 'Newspaper']]
    y = df['Sales']
    
    # Create Pipeline (Degree=2 as a reasonable baseline)
    degree = 2
    model = make_pipeline(PolynomialFeatures(degree), LinearRegression())
    
    # Train
    model.fit(X, y)
    
    return model, df

model, df = load_and_train_model()

# Header Area
st.title("📈 Advertising Sales Predictor")
st.markdown("Enter custom budget values for advertising campaigns to predict total sales using a Polynomial Regression model.")

if model is not None:
    # Sidebar for inputs (also works well in main body, let's put it in main for a cohesive form look)
    with st.container():
        st.subheader("Advertising Budgets")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            tv_budget = st.number_input("TV Budget ($)", min_value=0.0, max_value=500.0, value=150.0, step=10.0)
            
        with col2:
            radio_budget = st.number_input("Radio Budget ($)", min_value=0.0, max_value=500.0, value=50.0, step=10.0)
            
        with col3:
            news_budget = st.number_input("Newspaper Budget ($)", min_value=0.0, max_value=500.0, value=50.0, step=10.0)

    # Prediction Action
    st.markdown("---")
    if st.button("Predict Sales", type="primary", use_container_width=True):
        input_data = pd.DataFrame({
            'TV': [tv_budget],
            'Radio': [radio_budget],
            'Newspaper': [news_budget]
        })
        
        prediction = model.predict(input_data)[0]
        
        st.success(f"### Predicted Sales: **{prediction:.2f}** units")
        st.balloons()
        
    with st.expander("View Dataset Info"):
        st.write("Dataset Snapshot:")
        st.dataframe(df.head())
        st.write(f"Total records used for training: {len(df)}")
