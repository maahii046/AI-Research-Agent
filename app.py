
import streamlit as st
import requests
import xml.etree.ElementTree as ET
import json
import re
import time
from ddgs import DDGS
from google import genai

# =========================================================
# CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="AI Research Agent",
    page_icon="🔬",
    layout="wide"
)

MODEL_NAME = "gemini-3.5-flash-lite"

GITHUB_API = "https://api.github.com"
ARXIV_API = "https://export.arxiv.org/api/query"
PUBMED_SEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
PUBMED_FETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
OPENALEX_API = "https://api.openalex.org/works"

st.title("🔬 AI Research Agent")
st.caption("Your AI-powered multidisciplinary research assistant")

# =========================================================
# GEMINI CONNECTION
# =========================================================

@st.cache_resource
def get_gemini_client():
    api_key = st.secrets.get("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing from Streamlit Secrets.")

    return genai.Client(api_key=api_key)


try:
    client = get_gemini_client()
    st.success("Gemini connection successful!")
except Exception as e:
    st.error(f"Gemini connection failed: {e}")
    st.stop()


def gemini_response(prompt):
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )
    return response.text


def extract_json(text):
    text = text.strip()
    text = re.sub(r"^```json\s*", "", text)
    text = re.sub(r"^```\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return json.loads(text)


# =========================================================
# DOMAIN DETECTION
# =========================================================

def detect_research_domain(topic):

    prompt = f"""
Classify this research topic into exactly ONE domain.

Topic: {topic}

Available domains:

1. biomedical
   Healthcare, medicine, diseases, diagnosis, clinical research,
   drug discovery, biology and medical applications.

2. computer_science
   Artificial intelligence algorithms, machine learning,
   quantum computing, computer science and theoretical computing.

3. general_academic
   Academic subjects outside the previous categories,
   including economics, education, environment and social sciences.

4. software_technical
   Software frameworks, programming libraries, API changes,
   software migration, debugging, developer tools and implementation.

Important rules:
- Healthcare and medical topics must be biomedical,
  even when they involve AI or machine learning.
- Framework migration and API changes must be software_technical.
- General machine learning research belongs to computer_science.
- Do not classify a topic based only on the word AI.

Return ONLY valid JSON:

{{
  "domain": "one_domain",
  "source": "recommended source",
  "reason": "short explanation"
}}

Source mapping:
biomedical = PubMed
computer_science = arXiv
general_academic = OpenAlex
software_technical = GitHub and Documentation
"""

    try:
        result = gemini_response(prompt)
        data = extract_json(result)

        valid_domains = [
            "biomedical",
            "computer_science",
            "general_academic",
            "software_technical"
        ]

        if data.get("domain") not in valid_domains:
            raise ValueError("Invalid domain returned.")

        return data

    except Exception as e:
        st.error(f"Domain detection error: {e}")
        return None


# =========================================================
# ARXIV RETRIEVAL
# =========================================================

def search_arxiv(topic, max_results=5):

    params = {
        "search_query": f"all:{topic}",
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance"
    }

    response = requests.get(
        ARXIV_API,
        params=params,
        timeout=30
    )
    response.raise_for_status()

    root = ET.fromstring(response.text)

    namespace = {
        "atom": "http://www.w3.org/2005/Atom"
    }

    papers = []

    for entry in root.findall("atom:entry", namespace):

        title = entry.findtext(
            "atom:title", default="", namespaces=namespace
        ).strip()

        abstract = entry.findtext(
            "atom:summary", default="", namespaces=namespace
        ).strip()

        link = entry.find(
            "atom:id", namespace
        )

        published = entry.findtext(
            "atom:published", default="", namespaces=namespace
        )

        authors = [
            author.findtext("atom:name", default="", namespaces=namespace)
            for author in entry.findall("atom:author", namespace)
        ]

        papers.append({
            "title": title,
            "abstract": abstract,
            "url": link.text if link is not None else "",
            "authors": ", ".join(authors),
            "date": published,
            "source": "arXiv",
            "type": "Research Paper"
        })

    return papers


# =========================================================
# PUBMED RETRIEVAL
# =========================================================

def search_pubmed(topic, max_results=5):

    search_params = {
        "db": "pubmed",
        "term": topic,
        "retmax": max_results,
        "retmode": "json"
    }

    search_response = requests.get(
        PUBMED_SEARCH,
        params=search_params,
        timeout=30
    )
    search_response.raise_for_status()

    ids = search_response.json().get(
        "esearchresult", {}
    ).get("idlist", [])

    if not ids:
        return []

    fetch_params = {
        "db": "pubmed",
        "id": ",".join(ids),
        "retmode": "xml"
    }

    fetch_response = requests.get(
        PUBMED_FETCH,
        params=fetch_params,
        timeout=30
    )
    fetch_response.raise_for_status()

    root = ET.fromstring(fetch_response.text)

    papers = []

    for article in root.findall(".//PubmedArticle"):

        pmid = article.findtext(
            ".//PMID", default=""
        )

        title = "".join(
            article.find(".//ArticleTitle").itertext()
        ) if article.find(".//ArticleTitle") is not None else ""

        abstract_parts = []

        for item in article.findall(".//Abstract/AbstractText"):
            abstract_parts.append("".join(item.itertext()))

        abstract = " ".join(abstract_parts)

        authors = []

        for author in article.findall(".//Author"):
            last = author.findtext("LastName", default="")
            fore = author.findtext("ForeName", default="")

            name = f"{fore} {last}".strip()

            if name:
                authors.append(name)

        papers.append({
            "title": title,
            "abstract": abstract,
            "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
            "authors": ", ".join(authors),
            "date": "",
            "source": "PubMed",
            "type": "Scientific Research Paper"
        })

    return papers


# =========================================================
# OPENALEX RETRIEVAL
# =========================================================

def reconstruct_abstract(inverted_index):

    if not inverted_index:
        return ""

    words = {}

    for word, positions in inverted_index.items():
        for position in positions:
            words[position] = word

    return " ".join(
        words[position]
        for position in sorted(words)
    )


def search_openalex(topic, max_results=5):

    params = {
        "search": topic,
        "per-page": max_results,
        "select": (
            "id,doi,title,publication_year,authorships,"
            "abstract_inverted_index,primary_location"
        )
    }

    response = requests.get(
        OPENALEX_API,
        params=params,
        timeout=30
    )
    response.raise_for_status()

    results = response.json().get("results", [])

    papers = []

    for item in results:

        authors = []

        for authorship in item.get("authorships", []):
            author = authorship.get("author", {})
            name = author.get("display_name")

            if name:
                authors.append(name)

        abstract = reconstruct_abstract(
            item.get("abstract_inverted_index")
        )

        location = item.get("primary_location") or {}
        landing_page = location.get("landing_page_url")

        url = (
            item.get("doi")
            or landing_page
            or item.get("id", "")
        )

        if url.startswith("https://doi.org/"):
            pass
        elif url.startswith("10."):
            url = "https://doi.org/" + url

        papers.append({
            "title": item.get("title") or "Untitled",
            "abstract": abstract,
            "url": url,
            "authors": ", ".join(authors),
            "date": str(item.get("publication_year") or ""),
            "source": "OpenAlex",
            "type": "Academic Research"
        })

    return papers


# =========================================================
# GITHUB RETRIEVAL - IMPROVED
# =========================================================

def search_github(topic, max_results=5):

    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "AI-Research-Agent"
    }

    queries = [
        f"{topic} in:name,description",
        f"{topic} in:readme"
    ]

    repositories = {}

    for query in queries:

        try:
            response = requests.get(
                f"{GITHUB_API}/search/repositories",
                headers=headers,
                params={
                    "q": query,
                    "sort": "stars",
                    "order": "desc",
                    "per_page": max_results
                },
                timeout=20
            )

            if response.status_code == 403:
                st.warning(
                    "GitHub API rate limit reached. "
                    "Some repository results may be missing."
                )
                break

            response.raise_for_status()

            for repo in response.json().get("items", []):

                repositories[repo["full_name"]] = {
                    "title": repo["full_name"],
                    "abstract": repo.get("description") or "",
                    "url": repo["html_url"],
                    "authors": repo["owner"]["login"],
                    "date": repo.get("updated_at", ""),
                    "source": "GitHub",
                    "type": "Repository",
                    "stars": repo.get("stargazers_count", 0)
                }

            time.sleep(0.3)

        except requests.RequestException as e:
            st.warning(f"GitHub search issue: {e}")

    results = list(repositories.values())

    # Prioritize official LangGraph repository when relevant.
    if "langgraph" in topic.lower():

        official = [
            repo for repo in results
            if repo["title"].lower() == "langchain-ai/langgraph"
        ]

        others = [
            repo for repo in results
            if repo["title"].lower() != "langchain-ai/langgraph"
        ]

        results = official + others

    return results[:max_results]


# =========================================================
# DOCUMENTATION RETRIEVAL - IMPROVED
# =========================================================

def search_documentation(topic, max_results=5):

    queries = [
        f"{topic} official documentation",
        f"{topic} developer guide API reference",
        f"{topic} migration guide"
    ]

    results = {}

    trusted_domains = [
        "docs.langchain.com",
        "reference.langchain.com",
        "python.langchain.com",
        "github.com",
        "developers.google.com",
        "docs.python.org",
        "developer.mozilla.org"
    ]

    try:
        with DDGS() as ddgs:

            for query in queries:

                try:
                    search_results = ddgs.text(
                        query,
                        max_results=5
                    )

                    for item in search_results:

                        url = item.get("href", "")
                        title = item.get("title", "")
                        body = item.get("body", "")

                        if not url or not title:
                            continue

                        domain = re.sub(
                            r"^https?://",
                            "",
                            url
                        ).split("/")[0].lower()

                        is_trusted = any(
                            trusted in domain
                            for trusted in trusted_domains
                        )

                        results[url] = {
                            "title": title,
                            "abstract": body,
                            "url": url,
                            "authors": domain,
                            "date": "",
                            "source": "Official Documentation"
                            if is_trusted
                            else "Web Documentation Search",
                            "type": "Documentation",
                            "official_candidate": is_trusted
                        }

                    time.sleep(0.5)

                except Exception:
                    continue

    except Exception as e:
        st.warning(f"Documentation search issue: {e}")

    return list(results.values())[:max_results]


# =========================================================
# SOURCE QUALITY BASELINE
# =========================================================

def estimate_source_quality(source):

    source_name = source.get("source", "")
    url = source.get("url", "").lower()

    if source_name == "PubMed":
        return "Strong academic source", (
            "Indexed in PubMed. Individual article quality "
            "and study design still require review."
        )

    if source_name == "arXiv":
        return "Research preprint", (
            "Research paper hosted on arXiv. "
            "Peer-review status must be checked separately."
        )

    if source_name == "OpenAlex":
        return "Academic discovery source", (
            "Academic work indexed by OpenAlex. "
            "Check the original publication and venue."
        )

    if source_name == "GitHub":

        if "langchain-ai/langgraph" in url:
            return "Official project repository candidate", (
                "Matches the LangGraph project organization. "
                "Verify the repository and relevant release."
            )

        return "Community repository", (
            "A GitHub repository. Ownership, maintenance "
            "and technical accuracy need verification."
        )

    if source_name == "Official Documentation":
        return "Documentation candidate", (
            "The result appears to come from a recognized "
            "documentation domain. Verify the exact page."
        )

    return "Unverified web source", (
        "Check the publisher, authorship, accuracy and "
        "publication context before relying on it."
    )


# =========================================================
# GEMINI SOURCE EVALUATION
# =========================================================

def evaluate_sources(topic, sources):

    if not sources:
        return []

    compact_sources = []

    for index, source in enumerate(sources):

        compact_sources.append({
            "id": index,
            "title": source.get("title", ""),
            "description": source.get("abstract", "")[:1200],
            "source": source.get("source", ""),
            "type": source.get("type", ""),
            "url": source.get("url", "")
        })

    prompt = f"""
You are an academic and technical research source evaluator.

Research topic:
{topic}

Evaluate the following sources individually.

Sources:
{json.dumps(compact_sources, ensure_ascii=False)}

For every source return:

- id
- relevance_score: integer from 0 to 100
- relevance_reason: concise explanation
- reliability_assessment: one of High, Medium, Low
- reliability_reason: concise explanation
- decision: Keep or Reject

Evaluation rules:

1. Relevance must be based on the actual title and description.
2. Do not assume a source is relevant just because its title
   contains one keyword from the topic.
3. Official documentation can be highly reliable for API behavior.
4. GitHub community repositories must not automatically
   be treated as official.
5. arXiv papers may be preprints, not peer-reviewed.
6. PubMed indexing does not automatically guarantee
   high study quality.
7. Do not invent facts about authors, publication venues,
   peer review or source credibility.
8. Reject sources that are clearly unrelated.
9. Keep sources that meaningfully help answer the topic.

Return ONLY valid JSON in this format:

{{
  "evaluations": [
    {{
      "id": 0,
      "relevance_score": 90,
      "relevance_reason": "Explanation",
      "reliability_assessment": "Medium",
      "reliability_reason": "Explanation",
      "decision": "Keep"
    }}
  ]
}}
"""

    try:

        response = gemini_response(prompt)
        data = extract_json(response)

        evaluations = data.get("evaluations", [])

        evaluation_map = {
            item["id"]: item
            for item in evaluations
            if isinstance(item.get("id"), int)
        }

        final_results = []

        for index, source in enumerate(sources):

            evaluation = evaluation_map.get(index)

            if not evaluation:
                continue

            source["relevance_score"] = max(
                0, min(100, int(evaluation.get("relevance_score", 0)))
            )

            source["relevance_reason"] = evaluation.get(
                "relevance_reason", "No explanation provided."
            )

            source["reliability_assessment"] = evaluation.get(
                "reliability_assessment", "Unknown"
            )

            source["reliability_reason"] = evaluation.get(
                "reliability_reason", "No explanation provided."
            )

            source["decision"] = evaluation.get(
                "decision", "Reject"
            )

            quality, quality_reason = estimate_source_quality(source)

            source["source_quality"] = quality
            source["source_quality_reason"] = quality_reason

            final_results.append(source)

        return sorted(
            final_results,
            key=lambda x: x["relevance_score"],
            reverse=True
        )

    except Exception as e:
        st.error(f"Source evaluation failed: {e}")
        return []


# =========================================================
# DISPLAY RESULTS
# =========================================================

def display_sources(sources):

    if not sources:
        st.warning("No sources passed the evaluation.")
        return

    kept_sources = [
        source for source in sources
        if source.get("decision", "").lower() == "keep"
    ]

    rejected_sources = [
        source for source in sources
        if source.get("decision", "").lower() != "keep"
    ]

    st.subheader("📊 Source Evaluation Summary")

    col1, col2, col3 = st.columns(3)

    col1.metric("Sources Evaluated", len(sources))
    col2.metric("Sources Kept", len(kept_sources))
    col3.metric("Sources Rejected", len(rejected_sources))

    st.divider()

    st.subheader("✅ Relevant Sources")

    if not kept_sources:
        st.info("No sources were accepted by the evaluator.")

    for index, source in enumerate(kept_sources, 1):

        with st.expander(
            f"{index}. {source.get('title', 'Untitled')} "
            f"— {source.get('relevance_score', 0)}/100",
            expanded=index == 1
        ):

            st.write("**Source:**", source.get("source"))
            st.write("**Type:**", source.get("type"))
            st.write(
                "**Relevance score:**",
                f"{source.get('relevance_score', 0)}/100"
            )

            st.progress(
                source.get("relevance_score", 0) / 100
            )

            st.write(
                "**Why relevant:**",
                source.get("relevance_reason")
            )

            st.write(
                "**Reliability:**",
                source.get("reliability_assessment")
            )

            st.write(
                "**Reliability explanation:**",
                source.get("reliability_reason")
            )

            st.write(
                "**Source classification:**",
                source.get("source_quality")
            )

            st.caption(source.get("source_quality_reason"))

            if source.get("abstract"):
                st.write("**Description / Abstract:**")
                st.write(source["abstract"][:1500])

            st.markdown(
                f"[Open source]({source.get('url', '')})"
            )

    if rejected_sources:

        st.divider()
        st.subheader("❌ Rejected Sources")

        for source in rejected_sources:

            st.write(
                f"**{source.get('title', 'Untitled')}** "
                f"— {source.get('relevance_score', 0)}/100"
            )

            st.caption(
                source.get("relevance_reason", "")
            )


# =========================================================
# MAIN RESEARCH WORKFLOW
# =========================================================

st.divider()
st.header("🔎 Start Your Research")

topic = st.text_input(
    "Enter your research topic",
    placeholder="Example: LangGraph State Management Migration"
)

if st.button("🚀 Start Research", type="primary"):

    if not topic.strip():
        st.warning("Please enter a research topic.")

    else:

        with st.spinner("Identifying research domain..."):

            domain_info = detect_research_domain(topic)

        if domain_info:

            st.success("Research domain identified successfully!")

            st.subheader("🧠 Research Domain Analysis")

            col1, col2 = st.columns(2)

            col1.metric(
                "Research Domain",
                domain_info["domain"].replace("_", " ").title()
            )

            col2.metric(
                "Recommended Source",
                domain_info["source"]
            )

            st.write(domain_info["reason"])

            # ---------------------------------------------
            # RETRIEVAL
            # ---------------------------------------------

            sources = []

            try:

                if domain_info["domain"] == "biomedical":

                    st.subheader("🧬 Searching PubMed...")

                    with st.spinner("Retrieving PubMed articles..."):
                        sources = search_pubmed(topic, 5)

                elif domain_info["domain"] == "computer_science":

                    st.subheader("💻 Searching arXiv...")

                    with st.spinner("Retrieving research papers..."):
                        sources = search_arxiv(topic, 5)

                elif domain_info["domain"] == "general_academic":

                    st.subheader("📚 Searching OpenAlex...")

                    with st.spinner("Retrieving academic works..."):
                        sources = search_openalex(topic, 5)

                elif domain_info["domain"] == "software_technical":

                    st.subheader("🛠️ Searching GitHub and Documentation...")

                    with st.spinner("Searching GitHub repositories..."):
                        github_sources = search_github(topic, 5)

                    with st.spinner("Searching documentation..."):
                        documentation_sources = search_documentation(
                            topic, 5
                        )

                    sources = github_sources + documentation_sources

                    st.write(
                        f"GitHub repositories found: {len(github_sources)}"
                    )

                    st.write(
                        "Documentation results found: "
                        f"{len(documentation_sources)}"
                    )

                # -----------------------------------------
                # DEDUPLICATION
                # -----------------------------------------

                unique_sources = {}
                
                for source in sources:

                    key = (
                        source.get("url", "").strip().lower()
                        or source.get("title", "").strip().lower()
                    )

                    if key:
                        unique_sources[key] = source

                sources = list(unique_sources.values())

                st.write(f"Unique sources retrieved: {len(sources)}")

                if not sources:
                    st.warning(
                        "No sources were retrieved. "
                        "Try a broader or differently worded topic."
                    )

                else:

                    # -------------------------------------
                    # AI EVALUATION
                    # -------------------------------------

                    st.divider()
                    st.subheader("🧠 AI-Powered Source Evaluation")

                    with st.spinner(
                        "Gemini is evaluating relevance and reliability..."
                    ):

                        evaluated_sources = evaluate_sources(
                            topic,
                            sources
                        )

                    if evaluated_sources:
                        display_sources(evaluated_sources)

                        st.success(
                            "Source retrieval and AI evaluation completed!"
                        )

            except Exception as e:
                st.error(f"Research workflow error: {e}")


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "AI Research Agent | Multidisciplinary Research Assistant"
)

st.caption(
    "AI evaluations are preliminary assessments. "
    "Verify source relevance, publication quality and claims independently."
)
