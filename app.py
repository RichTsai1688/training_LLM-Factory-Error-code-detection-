
import streamlit as st
import pandas as pd
from datasets import load_from_disk

st.set_page_config(layout="wide")

st.title("Hugging Face Dataset Viewer")

try:
    # Load the dataset
    dataset = load_from_disk('llm_training_dataset')

    # Convert to pandas DataFrame for display
    df = dataset.to_pandas()
    
    st.header("Dataset Preview")
    st.dataframe(df)
    
    st.header("Dataset Details")
    st.write(f"Number of rows: {len(df)}")
    st.write(f"Number of columns: {len(df.columns)}")
    
    st.header("Column Information")
    st.write(df.columns.tolist())

except FileNotFoundError:
    st.error("Dataset not found. Please make sure you have saved the dataset using `process_data.py`.")
    st.info("To save the dataset, uncomment the line `dataset.save_to_disk('windows_error_codes_dataset')` in `process_data.py` and run it again.")

