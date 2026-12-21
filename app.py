
import streamlit as st
from google import genai

# Page configuration
st.set_page_config(
    page_title="AI Research Agent",
    page_icon="🔬",
    layout="wide"
)

# Connect to Gemini securely
@st.cache_resource
def get_gemini_client():
    api_key = st.secrets["GEMINI_API_KEY"]
    return genai.Client(api_key=api_key)

# App interface
st.title("🔬 AI Research Agent")
st.subheader("Your AI-powered scientific research assistant")

st.write(
    "Discover scientific literature, evaluate research "
    "articles, and generate comprehensive research reports."
)

st.divider()

topic = st.text_input(
    "Enter your research topic",
    placeholder="e.g. Applications of AI in Drug Discovery"
)

if st.button("🚀 Start Research", type="primary"):
    if topic.strip():
        try:
            client = get_gemini_client()

            response = client.models.generate_content(
                model="gemini-2.5-flash-lite",
                contents=f"Create a short research plan for: {topic}"
            )

            st.success("Gemini connection successful!")
            st.subheader("Initial Research Plan")
            st.write(response.text)

        except Exception as e:
            st.error(f"Error: {e}")
    else:
        st.warning("Please enter a research topic.")
