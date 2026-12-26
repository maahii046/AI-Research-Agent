
import streamlit as st
from google import genai
import requests
import xml.etree.ElementTree as ET
import json

# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="AI Research Agent",
    page_icon="🔬",
    layout="wide"
)

# -----------------------------------
# GEMINI CONNECTION
# -----------------------------------

@st.cache_resource
def get_gemini_client():
    api_key = st.secrets["GEMINI_API_KEY"]
    return genai.Client(api_key=api_key)


# -----------------------------------
# RESEARCH DOMAIN DETECTION
# -----------------------------------

def detect_research_domain(client, topic):

    prompt = f"""
    Analyze this research topic and identify its domain.

    Topic: {topic}

    Choose exactly one domain:
    - biomedical
    - computer_science
    - general_academic
    - software_technical

    Recommend the appropriate research source:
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


# -----------------------------------
# ARXIV RESEARCH PAPER RETRIEVAL
# -----------------------------------

def search_arxiv(topic, max_results=5):

    url = "https://export.arxiv.org/api/query"

    params = {
        "search_query": f"all:{topic}",
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance",
        "sortOrder": "descending"
    }

    response = requests.get(
        url,
        params=params,
        timeout=30,
        headers={"User-Agent": "AI-Research-Agent/1.0"}
    )

    response.raise_for_status()

    root = ET.fromstring(response.content)

    namespace = {
        "atom": "http://www.w3.org/2005/Atom"
    }

    papers = []

    for entry in root.findall("atom:entry", namespace):

        title = entry.findtext(
            "atom:title",
            default="No title",
            namespaces=namespace
        )

        abstract = entry.findtext(
            "atom:summary",
            default="No abstract",
            namespaces=namespace
        )

        published = entry.findtext(
            "atom:published",
            default="Unknown",
            namespaces=namespace
        )

        paper_url = entry.findtext(
            "atom:id",
            default="",
            namespaces=namespace
        )

        authors = [
            author.findtext(
                "atom:name",
                default="Unknown",
                namespaces=namespace
            )
            for author in entry.findall("atom:author", namespace)
        ]

        papers.append({
            "title": " ".join(title.split()),
            "abstract": " ".join(abstract.split()),
            "published": published[:10],
            "url": paper_url,
            "authors": authors
        })

    return papers


# -----------------------------------
# STREAMLIT INTERFACE
# -----------------------------------

st.title("🔬 AI Research Agent")

st.subheader(
    "Your AI-powered multidisciplinary research assistant"
)

st.write(
    "Discover research across multiple domains, "
    "retrieve research papers, evaluate sources, "
    "and generate comprehensive research reports."
)

st.divider()

topic = st.text_input(
    "Enter your research topic",
    placeholder="e.g. Applications of AI in Drug Discovery"
)

if st.button("🚀 Start Research", type="primary"):

    if not topic.strip():

        st.warning("Please enter a research topic.")

    else:

        try:

            client = get_gemini_client()

            # STEP 1: DETECT DOMAIN

            with st.spinner("Identifying research domain..."):

                result = detect_research_domain(client, topic)

            domain = result["domain"].lower().strip()
            source = result["source"]
            reason = result["reason"]

            st.success("Research domain identified!")

            st.subheader("📌 Research Domain")

            st.write(domain.replace("_", " ").title())

            st.subheader("🔎 Recommended Research Source")

            st.info(source)

            st.write(reason)

            st.divider()

            # STEP 2: RETRIEVE PAPERS FROM ARXIV

            if domain == "computer_science":

                st.subheader("📚 Research Papers from arXiv")

                with st.spinner("Searching arXiv for research papers..."):

                    papers = search_arxiv(topic, max_results=5)

                if papers:

                    st.success(
                        f"Retrieved {len(papers)} research papers!"
                    )

                    for i, paper in enumerate(papers, 1):

                        with st.expander(
                            f"{i}. {paper['title']}"
                        ):

                            st.write(
                                "**Authors:** "
                                + ", ".join(paper["authors"])
                            )

                            st.write(
                                "**Published:** "
                                + paper["published"]
                            )

                            st.write("**Abstract:**")

                            st.write(paper["abstract"])

                            st.markdown(
                                f"[Read Research Paper]({paper['url']})"
                            )

                else:

                    st.warning(
                        "No research papers found for this topic."
                    )

            else:

                st.info(
                    f"Automatic paper retrieval from {source} "
                    "will be added in a future upgrade. "
                    "Currently, only arXiv retrieval is connected."
                )

        except json.JSONDecodeError:

            st.error(
                "Gemini returned an invalid response. "
                "Please try again."
            )

        except requests.exceptions.RequestException as e:

            st.error(
                f"Could not connect to arXiv: {e}"
            )

        except Exception as e:

            st.error(f"Something went wrong: {e}")
