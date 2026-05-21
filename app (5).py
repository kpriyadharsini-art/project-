!pip install streamlit
!pip install langchain_experimental
!pip install langchain-groq
!pip install langchain

import os
import pandas as pd
import streamlit as st

from langchain_experimental.agents import create_pandas_dataframe_agent
from langchain_groq import ChatGroq

# ---------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------

st.set_page_config(
    page_title="AI CSV Data Assistant",
    page_icon="📊",
    layout="wide"
)

# ---------------------------------------------------
# APPLICATION TITLE
# ---------------------------------------------------

st.title("📊 AI CSV Data Assistant")
st.markdown(
    """
    Upload your CSV dataset and ask questions in natural language.
    """
)

# ---------------------------------------------------
# SIDEBAR CONFIGURATION
# ---------------------------------------------------

st.sidebar.header("⚙️ Configuration")

groq_api_key = st.sidebar.text_input(
    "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",
    type="password"
)

model_name = st.sidebar.selectbox(
    "Select Groq Model",
    [
        "llama3-70b-8192",
        "mixtral-8x7b-32768",
        "gemma2-9b-it"
    ]
)

# ---------------------------------------------------
# FILE UPLOADER
# ---------------------------------------------------

uploaded_file = st.file_uploader(
    "/content/newgpa.csv",
    type=["csv"]
)

# ---------------------------------------------------
# PROCESS CSV
# ---------------------------------------------------

if uploaded_file is not None:

    try:
        # Read CSV
        df = pd.read_csv(uploaded_file)

        st.success("✅ CSV File Uploaded Successfully")

        # ---------------------------------------------
        # DATASET PREVIEW
        # ---------------------------------------------

        st.subheader("📄 Dataset Preview")
        st.dataframe(df.head())

        # ---------------------------------------------
        # DATASET INFORMATION
        # ---------------------------------------------

        st.subheader("📌 Dataset Information")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Rows", df.shape[0])

        with col2:
            st.metric("Columns", df.shape[1])

        with col3:
            st.metric(
                "Missing Values",
                int(df.isnull().sum().sum())
            )

        # ---------------------------------------------
        # COLUMN DETAILS
        # ---------------------------------------------

        st.subheader("🧾 Column Information")

        column_info = pd.DataFrame({
            "Column Name": df.columns,
            "Data Type": df.dtypes.astype(str)
        })

        st.dataframe(column_info)

        # ---------------------------------------------
        # CHECK API KEY
        # ---------------------------------------------

        if groq_api_key:

            # Initialize Groq LLM
            llm = ChatGroq(
                groq_api_key=groq_api_key,
                model_name=model_name,
                temperature=0
            )

            # Create Pandas DataFrame Agent
            agent = create_pandas_dataframe_agent(
                llm=llm,
                df=df,
                verbose=False,
                agent_type="zero-shot-react-description",
                allow_dangerous_code=True
            )

            # -----------------------------------------
            # USER QUERY SECTION
            # -----------------------------------------

            st.subheader("🤖 Ask Questions About Your Dataset")

            sample_queries = [
                "Show first 5 rows",
                "What are the missing values?",
                "Give summary statistics",
                "Find duplicate rows",
                "What is the average value of numerical columns?"
            ]

            selected_query = st.selectbox(
                "📌 Sample Queries",
                [""] + sample_queries
            )

            query = st.text_area(
                "✍️ Enter Your Query",
                value=selected_query,
                height=120,
                placeholder="Example: Which department has highest sales?"
            )

            # -----------------------------------------
            # GENERATE RESPONSE
            # -----------------------------------------

            if st.button("🚀 Generate Answer"):

                if query.strip() == "":
                    st.warning("⚠️ Please enter a valid query.")

                else:

                    with st.spinner("Analyzing dataset using AI..."):

                        try:
                            response = agent.run(query)

                            st.subheader("✅ AI Response")
                            st.write(response)

                        except Exception as e:
                            st.error(f"Error while processing query: {e}")

        else:
            st.info("🔑 Please enter your Groq API Key.")

    except Exception as e:
        st.error(f"CSV Processing Error: {e}")

else:
    st.info("📁 Please upload a CSV file to continue.")
