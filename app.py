# app.py
import streamlit as st
import os
import sys
import re
import io
from io import StringIO
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from dotenv import load_dotenv
from groq import Groq

# Load environment variables
load_dotenv()

# Streamlit Page Config
st.set_page_config(
    page_title="AnalystAI - Agentic Data Analyst",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium Styling (CSS)
st.markdown("""
<style>
    /* Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&family=Plus+Jakarta+Sans:wght@300;400;500;600&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    .app-title {
        font-family: 'Outfit', sans-serif;
        font-weight: 700;
        background: linear-gradient(135deg, #00F2FE 0%, #4FACFE 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem;
        margin-bottom: 0.2rem;
    }
    
    .app-subtitle {
        font-size: 1.15rem;
        color: #7A869A;
        margin-bottom: 1.5rem;
    }
    
    /* Styled divider line */
    .premium-divider {
        height: 2px;
        background: linear-gradient(90deg, rgba(0,242,254,0.2) 0%, rgba(79,172,254,0.2) 50%, rgba(0,0,0,0) 100%);
        margin: 1.2rem 0;
    }
    
    /* Execution logging boxes */
    .log-box {
        background-color: #0E1117;
        border: 1px solid #1E293B;
        border-radius: 8px;
        padding: 15px;
        font-family: 'Courier New', Courier, monospace;
        color: #38EF7D;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# Default configuration in backend (Hidden from UI)
DEFAULT_MODEL = "llama-3.3-70b-versatile"
api_key = os.getenv("GROQ_API_KEY", "")
PLOT_FILE = "temp_plot.png"

# ----------------- HELPER FUNCTIONS -----------------
def clean_previous_plot():
    """Remove any leftover plot file from previous runs."""
    if os.path.exists(PLOT_FILE):
        try:
            os.remove(PLOT_FILE)
        except Exception:
            pass

def execute_agent_code(code_string, dataframe):
    """Safely execute generated Python code against preloaded DataFrame df."""
    # Reset plotting settings
    plt.clf()
    plt.close('all')
    clean_previous_plot()
    
    # Redirect stdout
    old_stdout = sys.stdout
    redirected_output = sys.stdout = StringIO()
    
    # Inject variables into execution scope
    local_vars = {
        "df": dataframe,
        "pd": pd,
        "plt": plt,
        "sns": sns
    }
    
    exec_error = None
    try:
        # Execute the python code block
        exec(code_string, {}, local_vars)
    except Exception as e:
        exec_error = str(e)
    finally:
        # Restore stdout
        sys.stdout = old_stdout
        
    captured_stdout = redirected_output.getvalue()
    return captured_stdout, exec_error

def extract_code_block(llm_response):
    """Extract code blocks enclosed in ```python ... ``` using regex."""
    code_pattern = r"```python(.*?)```"
    match = re.search(code_pattern, llm_response, re.DOTALL)
    if match:
        return match.group(1).strip()
    return ""

def call_groq_api(system_prompt, user_content):
    """Interact with Groq API silently."""
    try:
        client = Groq(api_key=api_key)
        completion = client.chat.completions.create(
            model=DEFAULT_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content}
            ],
            temperature=0.1, # Keep it highly deterministic for coding accuracy
            max_tokens=2000
        )
        return completion.choices[0].message.content
    except Exception as e:
        st.error(f"Error communicating with the API: {e}")
        return ""

# ----------------- MAIN TITLE -----------------
st.markdown('<div class="app-title">AnalystAI</div>', unsafe_allow_html=True)
st.markdown('<div class="app-subtitle">Agentic Code-Interpreter Data Analyst: Upload data, ask questions, and execute real-time analysis</div>', unsafe_allow_html=True)
st.markdown('<div class="premium-divider"></div>', unsafe_allow_html=True)

# API Check Guard
if not api_key:
    st.error("⚠️ API configuration missing. Please ensure your environment settings (.env) are configured properly.")
    st.stop()

# Initialize session state for analysis results
if "df" not in st.session_state:
    st.session_state.df = None

# ----------------- SIDEBAR -----------------
st.sidebar.markdown("## 📁 Dataset Center")

uploaded_file = st.sidebar.file_uploader("Upload Data File (CSV or Excel):", type=["csv", "xlsx"])

if uploaded_file:
    # Read file based on extension
    try:
        if uploaded_file.name.endswith(".csv"):
            st.session_state.df = pd.read_csv(uploaded_file)
        else:
            st.session_state.df = pd.read_excel(uploaded_file)
        st.sidebar.success(f"✅ Loaded: {uploaded_file.name}")
    except Exception as e:
        st.sidebar.error(f"Error loading file: {e}")

# Display Dataset Statistics in Sidebar if Loaded
if st.session_state.df is not None:
    df = st.session_state.df
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📊 Dataset Summary")
    st.sidebar.markdown(f"**Rows:** {df.shape[0]} | **Columns:** {df.shape[1]}")
    
    # Render Schema Info
    schema_info = io.StringIO()
    df.info(buf=schema_info)
    
    st.sidebar.markdown("**Schema:**")
    st.sidebar.text(schema_info.getvalue())
    
    st.sidebar.markdown("**Data Preview:**")
    st.sidebar.dataframe(df.head(5))

# ----------------- MAIN PANEL -----------------
if st.session_state.df is None:
    st.markdown(
        """
        <div style="padding: 3rem; text-align: center; border: 2px dashed rgba(255,255,255,0.1); border-radius: 12px; margin-top: 1.5rem; color: #7A869A;">
            <h3>No Dataset Loaded</h3>
            <p>Please upload a CSV or Excel dataset file in the sidebar to begin analysis.</p>
        </div>
        """,
        unsafe_allow_html=True
    )
    st.stop()

# User Input Panel
user_query = st.text_input("Ask a question or request analysis for your dataset:", placeholder="e.g. Find the average sales by item category and plot a bar chart")

if user_query:
    df = st.session_state.df
    
    # 1. Compile Schema metadata to feed the Code-Generator Agent
    column_names = list(df.columns)
    column_types = df.dtypes.to_dict()
    schema_desc = "\n".join([f"- {col}: {col_type}" for col, col_type in column_types.items()])
    sample_rows = df.head(3).to_string()
    
    # 2. Step 1: Request Python Code Generation from Groq
    with st.spinner("AI Agent is writing analytical Python code..."):
        code_gen_system = (
            "You are an expert Agentic Data Analyst and Software Developer.\n"
            "Your task is to write executable Python code to answer the user's data question. "
            "The data is preloaded into a Pandas DataFrame named 'df'.\n\n"
            "--- PYTHON ENVIRONMENT RULES ---\n"
            "1. You have pre-imported libraries: 'pd' (pandas), 'plt' (matplotlib.pyplot), and 'sns' (seaborn).\n"
            "2. Refer to the dataframe only as 'df'. DO NOT write code to load the csv or excel file yourself.\n"
            "3. If the user request requires a chart, save the plot to a file named 'temp_plot.png' using plt.savefig('temp_plot.png') before ending. DO NOT call plt.show().\n"
            "4. Print tables, metrics, descriptions, or answers clearly using print() so the execution can capture them.\n"
            "5. Wrap your python code block in standard markdown ```python ... ``` enclosures.\n"
            "6. Keep your code block clean and self-contained. Do not write explanation text before or after the code block."
        )
        
        user_prompt = (
            f"DATAFRAME SCHEMA:\n{schema_desc}\n\n"
            f"SAMPLE ROWS:\n{sample_rows}\n\n"
            f"USER QUERY: {user_query}"
        )
        
        agent_response = call_groq_api(code_gen_system, user_prompt)
        python_code = extract_code_block(agent_response)
        
    if python_code:
        # 3. Step 2: Execute Code in Local Python Sandbox with Agentic Self-Correction Loop
        max_attempts = 3
        attempt = 1
        success = False
        captured_stdout = ""
        exec_error = None
        current_code = python_code
        correction_logs = []
        
        while attempt <= max_attempts:
            captured_stdout, exec_error = execute_agent_code(current_code, df)
            if not exec_error:
                success = True
                break
            else:
                correction_logs.append(f"Attempt {attempt} failed: {exec_error}")
                attempt += 1
                if attempt <= max_attempts:
                    with st.spinner(f"Code failed. AI Agent is self-correcting (Attempt {attempt}/{max_attempts})..."):
                        correction_system = (
                            "You are an expert Python developer and debugging agent.\n"
                            "The Python code you wrote failed with a runtime error. "
                            "Analyze the error, rewrite the Python code to correct it, "
                            "and output ONLY the corrected code block inside ```python ... ``` enclosures.\n\n"
                            "--- PYTHON ENVIRONMENT RULES ---\n"
                            "1. Pre-imported: 'pd', 'plt', 'sns'.\n"
                            "2. The dataframe is preloaded as 'df'. DO NOT write code to load the csv or excel file.\n"
                            "3. Save charts to 'temp_plot.png' using plt.savefig('temp_plot.png').\n"
                            "4. If calculating a single scalar value (e.g. mean, sum), wrap it in a list, dict, or series before trying to plot it. You cannot call plot() directly on a float/int scalar."
                        )
                        
                        correction_prompt = (
                            f"USER QUERY: {user_query}\n\n"
                            f"DATAFRAME SCHEMA:\n{schema_desc}\n\n"
                            f"FAILING CODE:\n{current_code}\n\n"
                            f"RUNTIME ERROR LOG:\n{exec_error}"
                        )
                        
                        correction_response = call_groq_api(correction_system, correction_prompt)
                        corrected_code = extract_code_block(correction_response)
                        if corrected_code:
                            current_code = corrected_code
                        else:
                            break
                            
        # Show Executed Code in expander
        with st.expander("🛠️ View Agent-Executed Code"):
            st.code(current_code, language="python")
            if correction_logs:
                st.markdown("**Self-Correction Attempts Log:**")
                for log in correction_logs:
                    st.warning(log)
            
        if not success:
            st.error("⚠️ Code Execution Failed after self-correction attempts.")
            st.markdown(f'<div class="log-box">Final Error: {exec_error}</div>', unsafe_allow_html=True)
        else:
            if correction_logs:
                st.success("✨ AI Agent successfully self-corrected the code on retry!")
                
            # Display Printed Output if present
            if captured_stdout:
                st.markdown("### 📋 Executive Summary Statistics")
                st.markdown(f'<div class="log-box">{captured_stdout}</div>', unsafe_allow_html=True)
                
            # Display Generated Chart if present
            if os.path.exists(PLOT_FILE):
                st.markdown("### 📈 Visual Analysis Chart")
                st.image(PLOT_FILE, use_container_width=True)
                
            # 4. Step 3: Synthesis & Plain English Explanation
            with st.spinner("AI Agent is summarizing insights..."):
                synthesis_system = (
                    "You are a Senior business analyst. "
                    "Read the user's original query, the executed code's printed console outputs, and formulate "
                    "a polished, plain-English summary of what the analysis reveals. "
                    "List key findings, trends, or notable statistics."
                )
                
                synthesis_user = (
                    f"USER QUERY: {user_query}\n"
                    f"EXECUTED PYTHON CODE:\n{current_code}\n\n"
                    f"PRINTED CONSOLE OUTPUT:\n{captured_stdout}"
                )
                
                final_explanation = call_groq_api(synthesis_system, synthesis_user)
                
                if final_explanation:
                    st.markdown("### 💡 AI Analyst Insights")
                    st.markdown(final_explanation)
    else:
        st.error("Failed to extract executable Python code from the AI response.")
