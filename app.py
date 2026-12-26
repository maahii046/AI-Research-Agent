
import streamlit as st
import requests
import xml.etree.ElementTree as ET
import json
import os
from ddgs import DDGS
from google import genai

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI Research Agent",
    page_icon="🔬",
    layout="wide"
)

st.title("🔬 AI Research Agent")
st.caption("Your AI-powered multidisciplinary research assistant")

# --------------------------------------------------
# GEMINI CONNECTION
# --------------------------------------------------

@st.cache_resource
def get_gemini_client():
    api_key = st.secrets.get(
        "GEMINI_API_KEY",
        os.getenv("GEMINI_API_KEY")
    )

    if not api_key:
        return None

    return genai.Client(api_key=api_key)


client = get_gemini_client()

if client:
    st.success("Gemini connection successful!")
else:
    st.error(
        "Gemini API key not found. Add GEMINI_API_KEY "
        "to your Streamlit secrets."
    )
    st.stop()


MODEL_NAME = "gemini-3.5-flash-lite"


# --------------------------------------------------
# 1. RESEARCH DOMAIN DETECTION
# --------------------------------------------------

def detect_research_domain(topic):

    prompt = f"""
You are an expert academic research domain classifier.

Classify the following research topic into exactly ONE category.

Research topic: {topic}

Available categories:

1. biomedical
   Use for healthcare, medicine, diseases, clinical research,
   diagnosis, medical imaging, drug discovery, and public health.

2. computer_science
   Use for computer science research, machine learning algorithms,
   artificial intelligence methods, quantum computing, data science,
   computer vision, and theoretical computing.

3. general_academic
   Use for other academic subjects such as economics, education,
   environmental science, physics, chemistry, and social sciences.

4. software_technical
   Use for software frameworks, libraries, APIs, programming tools,
   technical implementation, version changes, migrations,
   debugging, and software engineering documentation.

IMPORTANT CLASSIFICATION RULES:

- Healthcare and medical applications must be biomedical,
  even when the topic mentions AI or machine learning.
- A general AI or ML algorithm research topic is computer_science.
- A framework migration or API change is software_technical.
- Do not classify a topic as software_technical merely because
  it mentions software or technology.
- Choose the category based on the main research objective.

Return ONLY valid JSON in this format:

{{
    "domain": "one_category",
    "source": "recommended_source",
    "reason": "short explanation"
}}

Source mapping:
- biomedical: PubMed
- computer_science: arXiv
- general_academic: OpenAlex
- software_technical: GitHub and Documentation
"""

    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt
        )

        result_text = response.text.strip()
        result_text = result_text.replace("```json", "")
        result_text = result_text.replace("```", "").strip()

        result = json.loads(result_text)

        valid_domains = [
            "biomedical",
            "computer_science",
            "general_academic",
            "software_technical"
        ]

        if result.get("domain") not in valid_domains:
            raise ValueError("Invalid domain returned by Gemini")

        return result

    except Exception as e:
        st.error(f"Domain detection failed: {e}")
        return None


# --------------------------------------------------
# 2. ARXIV RESEARCH RETRIEVAL
# --------------------------------------------------

def search_arxiv(topic, max_results=5):

    url = "https://export.arxiv.org/api/query"

    params = {
        "search_query": f"all:{topic}",
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance",
        "sortOrder": "descending"
    }

    try:
        response = requests.get(
            url,
            params=params,
            timeout=30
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
            ).strip()

            abstract = entry.findtext(
                "atom:summary",
                default="No abstract available",
                namespaces=namespace
            ).strip()

            published = entry.findtext(
                "atom:published",
                default="Unknown",
                namespaces=namespace
            )

            link_element = entry.find(
                "atom:id",
                namespace
            )

            link = (
                link_element.text
                if link_element is not None
                else ""
            )

            authors = [
                author.findtext(
                    "atom:name",
                    default="",
                    namespaces=namespace
                )
                for author in entry.findall(
                    "atom:author",
                    namespace
                )
            ]

            papers.append({
                "title": title,
                "abstract": abstract,
                "date": published[:10],
                "authors": ", ".join(authors[:5]),
                "url": link,
                "source": "arXiv"
            })

        return papers

    except Exception as e:
        st.error(f"arXiv retrieval failed: {e}")
        return []


# --------------------------------------------------
# 3. PUBMED RESEARCH RETRIEVAL
# --------------------------------------------------

def search_pubmed(topic, max_results=5):

    try:
        search_url = (
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
        )

        search_params = {
            "db": "pubmed",
            "term": topic,
            "retmax": max_results,
            "retmode": "json"
        }

        search_response = requests.get(
            search_url,
            params=search_params,
            timeout=30
        )
        search_response.raise_for_status()

        pmids = search_response.json()[
            "esearchresult"
        ]["idlist"]

        if not pmids:
            return []

        fetch_url = (
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
        )

        fetch_params = {
            "db": "pubmed",
            "id": ",".join(pmids),
            "retmode": "xml"
        }

        fetch_response = requests.get(
            fetch_url,
            params=fetch_params,
            timeout=30
        )
        fetch_response.raise_for_status()

        root = ET.fromstring(fetch_response.content)

        papers = []

        for article in root.findall(".//PubmedArticle"):

            title_element = article.find(
                ".//ArticleTitle"
            )

            title = (
                "".join(title_element.itertext())
                if title_element is not None
                else "No title"
            )

            abstract_parts = []

            for abstract_element in article.findall(
                ".//Abstract/AbstractText"
            ):
                abstract_parts.append(
                    "".join(abstract_element.itertext())
                )

            abstract = " ".join(abstract_parts)

            pmid_element = article.find(
                ".//PMID"
            )

            pmid = (
                pmid_element.text
                if pmid_element is not None
                else ""
            )

            authors = []

            for author in article.findall(
                ".//Author"
            )[:5]:

                last = author.findtext("LastName", "")
                first = author.findtext("ForeName", "")

                author_name = f"{first} {last}".strip()

                if author_name:
                    authors.append(author_name)

            date_element = article.find(
                ".//PubDate/Year"
            )

            date = (
                date_element.text
                if date_element is not None
                else "Unknown"
            )

            papers.append({
                "title": title,
                "abstract": abstract or "No abstract available",
                "date": date,
                "authors": ", ".join(authors),
                "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                "source": "PubMed"
            })

        return papers

    except Exception as e:
        st.error(f"PubMed retrieval failed: {e}")
        return []


# --------------------------------------------------
# 4. OPENALEX RESEARCH RETRIEVAL
# --------------------------------------------------

def reconstruct_abstract(inverted_index):

    if not inverted_index:
        return "Abstract not available."

    try:
        words = {}

        for word, positions in inverted_index.items():
            for position in positions:
                words[position] = word

        return " ".join(
            words[position]
            for position in sorted(words)
        )

    except Exception:
        return "Abstract not available."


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

    try:
        response = requests.get(
            url,
            params=params,
            timeout=30
        )
        response.raise_for_status()

        results = response.json().get(
            "results",
            []
        )

        papers = []

        for item in results:

            authors = []

            for authorship in item.get(
                "authorships", []
            )[:5]:

                author = authorship.get(
                    "author", {}
                )

                if author.get("display_name"):
                    authors.append(
                        author["display_name"]
                    )

            abstract = reconstruct_abstract(
                item.get("abstract_inverted_index")
            )

            location = item.get(
                "primary_location"
            ) or {}

            source_landing_page = location.get(
                "landing_page_url"
            )

            doi = item.get("doi")

            paper_url = (
                source_landing_page
                or doi
                or item.get("id", "")
            )

            papers.append({
                "title": item.get(
                    "title",
                    "No title"
                ),
                "abstract": abstract,
                "date": str(
                    item.get(
                        "publication_year",
                        "Unknown"
                    )
                ),
                "authors": ", ".join(authors),
                "url": paper_url,
                "source": "OpenAlex"
            })

        return papers

    except Exception as e:
        st.error(f"OpenAlex retrieval failed: {e}")
        return []


# --------------------------------------------------
# 5. GITHUB REPOSITORY AND RELEASE RETRIEVAL
# --------------------------------------------------

def search_github(topic, max_results=5):

    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "AI-Research-Agent"
    }

    search_url = (
        "https://api.github.com/search/repositories"
    )

    params = {
        "q": topic,
        "sort": "stars",
        "order": "desc",
        "per_page": max_results
    }

    try:
        response = requests.get(
            search_url,
            params=params,
            headers=headers,
            timeout=30
        )

        if response.status_code == 403:
            st.warning(
                "GitHub API rate limit reached. "
                "Please try again later."
            )
            return []

        response.raise_for_status()

        repositories = response.json().get(
            "items",
            []
        )

        results = []

        for repo in repositories:

            full_name = repo.get(
                "full_name",
                ""
            )

            releases = []

            if full_name:
                releases_url = (
                    f"https://api.github.com/repos/"
                    f"{full_name}/releases"
                )

                try:
                    release_response = requests.get(
                        releases_url,
                        headers=headers,
                        params={"per_page": 2},
                        timeout=20
                    )

                    if release_response.ok:
                        releases = release_response.json()

                except requests.RequestException:
                    releases = []

            homepage = repo.get("homepage")

            results.append({
                "name": full_name,
                "description": repo.get(
                    "description"
                ) or "No description available.",
                "url": repo.get("html_url", ""),
                "stars": repo.get(
                    "stargazers_count",
                    0
                ),
                "updated": repo.get(
                    "updated_at",
                    "Unknown"
                ),
                "homepage": homepage,
                "releases": releases
            })

        return results

    except Exception as e:
        st.error(f"GitHub retrieval failed: {e}")
        return []


# --------------------------------------------------
# 6. DOCUMENTATION SEARCH
# --------------------------------------------------

def search_documentation(topic, max_results=5):

    query = (
        f"{topic} official documentation "
        "developer guide API reference"
    )

    try:
        with DDGS() as ddgs:
            results = list(
                ddgs.text(
                    query,
                    max_results=max_results
                )
            )

        documentation = []

        for result in results:

            documentation.append({
                "title": result.get(
                    "title",
                    "Documentation result"
                ),
                "url": result.get(
                    "href",
                    ""
                ),
                "description": result.get(
                    "body",
                    "No description available."
                )
            })

        return documentation

    except Exception as e:
        st.warning(
            f"Documentation search unavailable: {e}"
        )
        return []


# --------------------------------------------------
# 7. DISPLAY ACADEMIC PAPERS
# --------------------------------------------------

def display_papers(papers):

    if not papers:
        st.warning(
            "No research papers were found for this topic."
        )
        return

    st.subheader(
        f"📚 Research Results ({len(papers)})"
    )

    for index, paper in enumerate(papers, 1):

        with st.expander(
            f"{index}. {paper['title']}"
        ):

            st.write(
                f"**Source:** {paper['source']}"
            )

            st.write(
                f"**Authors:** {paper['authors'] or 'Not available'}"
            )

            st.write(
                f"**Publication date:** {paper['date']}"
            )

            st.write("**Abstract:**")

            st.write(paper["abstract"])

            if paper["url"]:
                st.markdown(
                    f"[Read source]({paper['url']})"
                )


# --------------------------------------------------
# 8. DISPLAY GITHUB RESULTS
# --------------------------------------------------

def display_github_results(repositories):

    if not repositories:
        st.warning(
            "No GitHub repositories were found."
        )
        return

    st.subheader(
        f"💻 GitHub Repositories ({len(repositories)})"
    )

    for index, repo in enumerate(
        repositories,
        1
    ):

        with st.expander(
            f"{index}. {repo['name']}"
        ):

            st.write(repo["description"])

            st.write(
                f"⭐ Stars: {repo['stars']:,}"
            )

            st.write(
                f"**Last updated:** {repo['updated']}"
            )

            st.markdown(
                f"[View GitHub Repository]({repo['url']})"
            )

            if repo["homepage"]:
                st.markdown(
                    f"[Project Homepage]({repo['homepage']})"
                )

            st.write("**Recent releases:**")

            if repo["releases"]:

                for release in repo["releases"]:

                    release_name = (
                        release.get("name")
                        or release.get("tag_name")
                        or "Unnamed release"
                    )

                    published = release.get(
                        "published_at",
                        "Unknown date"
                    )

                    release_url = release.get(
                        "html_url",
                        ""
                    )

                    st.markdown(
                        f"- **{release_name}** "
                        f"({published})"
                    )

                    if release_url:
                        st.markdown(
                            f"  [View release]({release_url})"
                        )

            else:
                st.caption(
                    "No public releases found for this repository."
                )


# --------------------------------------------------
# 9. DISPLAY DOCUMENTATION RESULTS
# --------------------------------------------------

def display_documentation(results):

    if not results:
        st.warning(
            "No documentation search results were found."
        )
        return

    st.subheader(
        f"📖 Documentation Search Results ({len(results)})"
    )

    for index, item in enumerate(results, 1):

        st.markdown(
            f"**{index}. [{item['title']}]({item['url']})**"
        )

        st.write(item["description"])

        st.divider()


# --------------------------------------------------
# 10. STREAMLIT USER INTERFACE
# --------------------------------------------------

st.divider()

st.subheader("🔎 Start Your Research")

topic = st.text_input(
    "Enter your research topic",
    placeholder=(
        "Example: Impact of Artificial Intelligence on Healthcare"
    )
)

if st.button(
    "🚀 Start Research",
    type="primary"
):

    if not topic.strip():

        st.warning(
            "Please enter a research topic."
        )

    else:

        # DOMAIN DETECTION

        with st.spinner(
            "Analyzing your research topic..."
        ):

            domain_result = detect_research_domain(
                topic
            )

        if domain_result:

            domain = domain_result["domain"]
            source = domain_result["source"]
            reason = domain_result["reason"]

            st.success(
                "Research domain identified successfully!"
            )

            st.subheader(
                "🧠 Research Domain Analysis"
            )

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Research Domain",
                    domain.replace("_", " ").title()
                )

            with col2:
                st.metric(
                    "Recommended Source",
                    source
                )

            st.info(reason)

            # SOURCE ROUTING

            if domain == "biomedical":

                st.subheader(
                    "🔬 Searching PubMed..."
                )

                with st.spinner(
                    "Retrieving biomedical research papers..."
                ):

                    papers = search_pubmed(
                        topic,
                        max_results=5
                    )

                display_papers(papers)

            elif domain == "computer_science":

                st.subheader(
                    "💻 Searching arXiv..."
                )

                with st.spinner(
                    "Retrieving computer science research papers..."
                ):

                    papers = search_arxiv(
                        topic,
                        max_results=5
                    )

                display_papers(papers)

            elif domain == "general_academic":

                st.subheader(
                    "📚 Searching OpenAlex..."
                )

                with st.spinner(
                    "Retrieving academic research papers..."
                ):

                    papers = search_openalex(
                        topic,
                        max_results=5
                    )

                display_papers(papers)

            elif domain == "software_technical":

                st.subheader(
                    "🛠️ Searching GitHub and Documentation..."
                )

                with st.spinner(
                    "Searching GitHub repositories and releases..."
                ):

                    repositories = search_github(
                        topic,
                        max_results=5
                    )

                display_github_results(
                    repositories
                )

                st.divider()

                with st.spinner(
                    "Searching technical documentation..."
                ):

                    documentation = search_documentation(
                        topic,
                        max_results=5
                    )

                display_documentation(
                    documentation
                )

            st.divider()

            st.caption(
                "Note: Search results are candidate sources. "
                "Check relevance, publication quality, and whether "
                "documentation is genuinely official before relying "
                "on them. This version retrieves sources but does not "
                "yet perform full relevance scoring or report synthesis."
            )

st.divider()

st.caption(
    "AI Research Agent | Multidisciplinary Research Assistant"
)
