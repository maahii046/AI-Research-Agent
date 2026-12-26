
import streamlit as st
from google import genai
import requests
import xml.etree.ElementTree as ET
import json

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Research Agent",
    page_icon="🔬",
    layout="wide"
)

# ==========================================
# 2. GEMINI CONNECTION
# ==========================================

@st.cache_resource
def get_gemini_client():
    api_key = st.secrets["GEMINI_API_KEY"]
    return genai.Client(api_key=api_key)


# ==========================================
# 3. RESEARCH DOMAIN DETECTION
# ==========================================

def detect_research_domain(client, topic):

    prompt = f"""
    Classify the MAIN SUBJECT of this research topic.

    Topic: {topic}

    Choose exactly one domain:

    1. biomedical
       Healthcare, medicine, diseases, clinical research,
       biology, biotechnology and drug discovery.

    2. computer_science
       Artificial intelligence, machine learning,
       computer science, algorithms, quantum computing
       and theoretical computing.

    3. software_technical
       Software libraries, frameworks, APIs,
       programming tools, migrations and technical
       implementation or version changes.

    4. general_academic
       Engineering, mathematics, economics,
       environmental science, education, social sciences
       and other academic subjects.

    IMPORTANT:
    - Healthcare applications should be biomedical
      even when they involve AI.
    - General AI methods should be computer_science.
    - Specific software framework migrations should be
      software_technical.
    - Choose the subject being investigated, not merely
      the technology mentioned.

    Recommended sources:
    biomedical: PubMed
    computer_science: arXiv
    software_technical: Official Documentation and GitHub
    general_academic: OpenAlex

    Return ONLY valid JSON:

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


# ==========================================
# 4. ARXIV RESEARCH RETRIEVAL
# ==========================================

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
            "atom:title", "No title", namespace
        )

        abstract = entry.findtext(
            "atom:summary", "No abstract", namespace
        )

        published = entry.findtext(
            "atom:published", "Unknown", namespace
        )

        paper_url = entry.findtext(
            "atom:id", "", namespace
        )

        authors = [
            author.findtext("atom:name", "Unknown", namespace)
            for author in entry.findall("atom:author", namespace)
        ]

        papers.append({
            "title": " ".join(title.split()),
            "abstract": " ".join(abstract.split()),
            "published": published[:10],
            "url": paper_url,
            "authors": authors,
            "source": "arXiv"
        })

    return papers


# ==========================================
# 5. PUBMED RESEARCH RETRIEVAL
# ==========================================

def search_pubmed(topic, max_results=5):

    base_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"

    search_response = requests.get(
        base_url + "esearch.fcgi",
        params={
            "db": "pubmed",
            "term": topic,
            "retmax": max_results,
            "retmode": "json",
            "sort": "relevance"
        },
        timeout=30
    )

    search_response.raise_for_status()

    pmids = search_response.json().get(
        "esearchresult", {}
    ).get("idlist", [])

    if not pmids:
        return []

    fetch_response = requests.get(
        base_url + "efetch.fcgi",
        params={
            "db": "pubmed",
            "id": ",".join(pmids),
            "retmode": "xml"
        },
        timeout=30
    )

    fetch_response.raise_for_status()

    root = ET.fromstring(fetch_response.content)

    papers = []

    for article in root.findall(".//PubmedArticle"):

        title_element = article.find(".//ArticleTitle")

        title = (
            "".join(title_element.itertext()).strip()
            if title_element is not None
            else "No title"
        )

        abstract_parts = []

        for part in article.findall(".//Abstract/AbstractText"):

            text = "".join(part.itertext()).strip()

            if text:
                label = part.attrib.get("Label", "")

                if label:
                    abstract_parts.append(f"{label}: {text}")
                else:
                    abstract_parts.append(text)

        abstract = " ".join(abstract_parts)

        pmid = article.findtext(".//PMID", default="")

        authors = []

        for author in article.findall(".//AuthorList/Author"):

            collective = author.findtext("CollectiveName")
            last = author.findtext("LastName", "")
            first = author.findtext("ForeName", "")

            name = collective or " ".join(
                part for part in [first, last] if part
            )

            if name:
                authors.append(name)

        pub_date = article.find(".//JournalIssue/PubDate")

        published = "Unknown"

        if pub_date is not None:

            year = pub_date.findtext("Year", "")
            month = pub_date.findtext("Month", "")

            published = " ".join(
                part for part in [year, month] if part
            ) or "Unknown"

        papers.append({
            "title": title,
            "abstract": abstract or "Abstract not available",
            "published": published,
            "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
            "authors": authors,
            "source": "PubMed"
        })

    return papers


# ==========================================
# 6. OPENALEX ABSTRACT RECONSTRUCTION
# ==========================================

def reconstruct_abstract(inverted_index):

    if not inverted_index:
        return "Abstract not available."

    words = {}

    for word, positions in inverted_index.items():

        for position in positions:
            words[position] = word

    return " ".join(
        words[position]
        for position in sorted(words)
    )


# ==========================================
# 7. OPENALEX RESEARCH RETRIEVAL
# ==========================================

def search_openalex(topic, max_results=5):

    url = "https://api.openalex.org/works"

    params = {
        "search": topic,
        "per-page": max_results,
        "select": (
            "id,doi,title,publication_year,"
            "authorships,abstract_inverted_index,"
            "primary_location"
        )
    }

    response = requests.get(
        url,
        params=params,
        timeout=30,
        headers={
            "User-Agent": "AI-Research-Agent/1.0"
        }
    )

    response.raise_for_status()

    data = response.json()

    papers = []

    for work in data.get("results", []):

        title = work.get("title") or "No title"

        abstract = reconstruct_abstract(
            work.get("abstract_inverted_index")
        )

        authors = []

        for authorship in work.get("authorships", []):

            author = authorship.get("author", {})
            name = author.get("display_name")

            if name:
                authors.append(name)

        primary_location = work.get("primary_location") or {}

        landing_page = primary_location.get(
            "landing_page_url"
        )

        paper_url = (
            landing_page
            or work.get("doi")
            or work.get("id")
            or ""
        )

        papers.append({
            "title": title,
            "abstract": abstract,
            "published": str(
                work.get("publication_year") or "Unknown"
            ),
            "url": paper_url,
            "authors": authors,
            "source": "OpenAlex"
        })

    return papers


# ==========================================
# 8. DISPLAY RESEARCH PAPERS
# ==========================================

def display_papers(papers):

    if not papers:

        st.warning("No research papers found.")
        return

    st.success(
        f"Successfully retrieved {len(papers)} research papers!"
    )

    for i, paper in enumerate(papers, 1):

        with st.expander(
            f"{i}. {paper['title']}"
        ):

            st.write("**Source:** " + paper["source"])

            st.write(
                "**Authors:** " +
                (", ".join(paper["authors"]) or "Not available")
            )

            st.write(
                "**Published:** " + paper["published"]
            )

            st.write("**Abstract:**")
            st.write(paper["abstract"])

            if paper["url"]:
                st.markdown(
                    f"[Read Research Paper]({paper['url']})"
                )


# ==========================================
# 9. MAIN STREAMLIT APPLICATION
# ==========================================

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

            # DOMAIN DETECTION

            with st.spinner("Identifying research domain..."):

                result = detect_research_domain(
                    client, topic
                )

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

            # AUTOMATIC SOURCE SELECTION

            if domain == "biomedical":

                st.subheader("📚 Research Papers from PubMed")

                with st.spinner("Searching PubMed..."):

                    papers = search_pubmed(topic)

                display_papers(papers)

            elif domain == "computer_science":

                st.subheader("📚 Research Papers from arXiv")

                with st.spinner("Searching arXiv..."):

                    papers = search_arxiv(topic)

                display_papers(papers)

            elif domain == "general_academic":

                st.subheader("📚 Research Papers from OpenAlex")

                with st.spinner("Searching OpenAlex..."):

                    papers = search_openalex(topic)

                display_papers(papers)

            elif domain == "software_technical":

                st.info(
                    "Official documentation and GitHub "
                    "integration will be added in the next upgrade."
                )

            else:

                st.warning(
                    "The detected research domain is not supported yet."
                )

        except json.JSONDecodeError:

            st.error(
                "Gemini returned an invalid response. Please try again."
            )

        except requests.exceptions.RequestException as e:

            st.error(
                f"Research source connection failed: {e}"
            )

        except Exception as e:

            st.error(f"Something went wrong: {e}")
