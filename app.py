
import streamlit as st
from google import genai
import json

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


# Detect research domain
def detect_research_domain(client, topic):

    prompt = f"""
    Analyze this research topic and identify its domain.

    Topic: {topic}

    Choose exactly one domain:
    - biomedical
    - computer_science
    - general_academic
    - software_technical

    Recommend a research source:
    - biomedical: PubMed
    - computer_science: arXiv
    - general_academic: OpenAlex
    - software_technical: Official Documentation and GitHub

    Return ONLY valid JSON in this format:
    {{
        "domain": "domain_name",
        "source": "source_name",
        "reason": "short explanation"
    }}
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    result = response.text.strip()
    result = result.replace("```json", "").replace("```", "").strip()

    return json.loads(result)


# App interface
st.title("🔬 AI Research Agent")
st.subheader("Your AI-powered multidisciplinary research assistant")

st.write(
    "Discover research across multiple domains, "
    "evaluate sources, and generate comprehensive reports."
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

            with st.spinner("Identifying research domain..."):

                result = detect_research_domain(client, topic)

            st.success("Research domain identified!")

            st.subheader("Research Domain")
            st.write(result["domain"].replace("_", " ").title())

            st.subheader("Recommended Research Source")
            st.info(result["source"])

            st.subheader("Why this source?")
            st.write(result["reason"])

        except json.JSONDecodeError:
            st.error("Could not interpret the domain response. Please try again.")

        except Exception as e:
            st.error(f"Error: {e}")

    else:
        st.warning("Please enter a research topic.")
