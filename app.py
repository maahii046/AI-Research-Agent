
import streamlit as st
import requests
import xml.etree.ElementTree as ET
import json
import re
import time
from ddgs import DDGS
from google import genai

# =====================================================
# CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="AI Research Agent",
    page_icon="🔬",
    layout="wide"
)

MODEL_NAME = "gemini-3.5-flash-lite"

st.title("🔬 AI Research Agent")
st.caption("Your AI-powered multidisciplinary research assistant")


# =====================================================
# GEMINI
# =====================================================

@st.cache_resource
def get_client():
    key = st.secrets.get("GEMINI_API_KEY")
    if not key:
        raise ValueError("GEMINI_API_KEY missing from Streamlit Secrets.")
    return genai.Client(api_key=key)


try:
    client = get_client()
    st.success("Gemini connection successful!")
except Exception as e:
    st.error(f"Gemini connection failed: {e}")
    st.stop()


def ask_gemini(prompt):
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )
    return response.text


def parse_json(text):
    text = text.strip()
    text = re.sub(r"^```json\s*", "", text)
    text = re.sub(r"^```\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return json.loads(text)


# =====================================================
# DOMAIN DETECTION
# =====================================================

def detect_domain(topic):

    prompt = f"""
Classify this research topic into exactly one domain.

Topic: {topic}

Domains:

biomedical:
Healthcare, medicine, diseases, diagnosis, clinical research,
drug discovery and biology.

computer_science:
AI algorithms, machine learning, quantum computing,
computer science and theoretical computing.

general_academic:
Economics, education, environment and other academic subjects.

software_technical:
Software frameworks, programming libraries, APIs,
migration, debugging and developer tools.

Rules:
- Medical topics must be biomedical, even if they involve AI.
- Framework migration and API changes must be software_technical.
- General machine learning research is computer_science.
- Do not classify only by the word AI.

Return only JSON:
{{
  "domain": "one_domain",
  "source": "recommended source",
  "reason": "short explanation"
}}
"""

    try:
        data = parse_json(ask_gemini(prompt))

        valid = [
            "biomedical",
            "computer_science",
            "general_academic",
            "software_technical"
        ]

        if data.get("domain") not in valid:
            raise ValueError("Invalid domain.")

        return data

    except Exception as e:
        st.error(f"Domain detection failed: {e}")
        return None


# =====================================================
# ARXIV
# =====================================================

def search_arxiv(topic, limit=5):

    response = requests.get(
        "https://export.arxiv.org/api/query",
        params={
            "search_query": f"all:{topic}",
            "start": 0,
            "max_results": limit,
            "sortBy": "relevance"
        },
        timeout=30
    )
    response.raise_for_status()

    root = ET.fromstring(response.text)
    ns = {"a": "http://www.w3.org/2005/Atom"}

    papers = []

    for entry in root.findall("a:entry", ns):

        papers.append({
            "title": entry.findtext("a:title", "", ns).strip(),
            "abstract": entry.findtext("a:summary", "", ns).strip(),
            "url": entry.findtext("a:id", "", ns),
            "authors": ", ".join(
                a.findtext("a:name", "", ns)
                for a in entry.findall("a:author", ns)
            ),
            "date": entry.findtext("a:published", "", ns),
            "source": "arXiv",
            "type": "Research Paper"
        })

    return papers


# =====================================================
# PUBMED
# =====================================================

def search_pubmed(topic, limit=5):

    search = requests.get(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
        params={
            "db": "pubmed",
            "term": topic,
            "retmax": limit,
            "retmode": "json"
        },
        timeout=30
    )
    search.raise_for_status()

    ids = search.json().get(
        "esearchresult", {}
    ).get("idlist", [])

    if not ids:
        return []

    response = requests.get(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
        params={
            "db": "pubmed",
            "id": ",".join(ids),
            "retmode": "xml"
        },
        timeout=30
    )
    response.raise_for_status()

    root = ET.fromstring(response.text)
    papers = []

    for article in root.findall(".//PubmedArticle"):

        pmid = article.findtext(".//PMID", "")

        title_element = article.find(".//ArticleTitle")
        title = (
            "".join(title_element.itertext())
            if title_element is not None else ""
        )

        abstract = " ".join(
            "".join(item.itertext())
            for item in article.findall(".//Abstract/AbstractText")
        )

        authors = []

        for author in article.findall(".//Author"):
            name = (
                author.findtext("ForeName", "") + " " +
                author.findtext("LastName", "")
            ).strip()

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


# =====================================================
# OPENALEX
# =====================================================

def reconstruct_abstract(index):

    if not index:
        return ""

    words = {}

    for word, positions in index.items():
        for position in positions:
            words[position] = word

    return " ".join(words[p] for p in sorted(words))


def search_openalex(topic, limit=5):

    response = requests.get(
        "https://api.openalex.org/works",
        params={
            "search": topic,
            "per-page": limit,
            "select": (
                "id,doi,title,publication_year,authorships,"
                "abstract_inverted_index,primary_location"
            )
        },
        timeout=30
    )
    response.raise_for_status()

    papers = []

    for item in response.json().get("results", []):

        authors = [
            a.get("author", {}).get("display_name", "")
            for a in item.get("authorships", [])
        ]

        location = item.get("primary_location") or {}
        url = item.get("doi") or location.get("landing_page_url") or item.get("id", "")

        if url.startswith("10."):
            url = "https://doi.org/" + url

        papers.append({
            "title": item.get("title") or "Untitled",
            "abstract": reconstruct_abstract(
                item.get("abstract_inverted_index")
            ),
            "url": url,
            "authors": ", ".join(filter(None, authors)),
            "date": str(item.get("publication_year") or ""),
            "source": "OpenAlex",
            "type": "Academic Research"
        })

    return papers


# =====================================================
# GITHUB
# =====================================================

def search_github(topic, limit=5):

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
                "https://api.github.com/search/repositories",
                headers=headers,
                params={
                    "q": query,
                    "sort": "stars",
                    "order": "desc",
                    "per_page": limit
                },
                timeout=20
            )

            if response.status_code == 403:
                st.warning("GitHub API rate limit reached.")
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

    if "langgraph" in topic.lower():

        official = [
            r for r in results
            if r["title"].lower() == "langchain-ai/langgraph"
        ]

        others = [
            r for r in results
            if r["title"].lower() != "langchain-ai/langgraph"
        ]

        results = official + others

    return results[:limit]


# =====================================================
# DOCUMENTATION SEARCH
# =====================================================

def search_documentation(topic, limit=5):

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
                    items = ddgs.text(query, max_results=5)

                    for item in items:

                        url = item.get("href", "")
                        title = item.get("title", "")
                        description = item.get("body", "")

                        if not url or not title:
                            continue

                        domain = re.sub(
                            r"^https?://", "", url
                        ).split("/")[0].lower()

                        trusted = any(
                            d in domain for d in trusted_domains
                        )

                        results[url] = {
                            "title": title,
                            "abstract": description,
                            "url": url,
                            "authors": domain,
                            "date": "",
                            "source": (
                                "Official Documentation"
                                if trusted
                                else "Web Documentation Search"
                            ),
                            "type": "Documentation"
                        }

                    time.sleep(0.5)

                except Exception:
                    continue

    except Exception as e:
        st.warning(f"Documentation search issue: {e}")

    return list(results.values())[:limit]


# =====================================================
# SOURCE QUALITY
# =====================================================

def estimate_source_quality(source):

    name = source.get("source", "")
    url = source.get("url", "").lower()

    if name == "PubMed":
        return (
            "Strong academic discovery source",
            "Indexed in PubMed. Individual study quality "
            "and peer-review status should still be checked."
        )

    if name == "arXiv":
        return (
            "Research preprint",
            "Hosted on arXiv. Peer-review status must be checked."
        )

    if name == "OpenAlex":
        return (
            "Academic discovery source",
            "Verify the original publication and its venue."
        )

    if name == "GitHub":

        if "github.com/langchain-ai/langgraph" in url:
            return (
                "Official project repository candidate",
                "Repository belongs to the LangChain AI organization."
            )

        return (
            "Community repository",
            "Check ownership, maintenance and implementation quality."
        )

    if name == "Official Documentation":
        return (
            "Documentation candidate",
            "Recognized documentation domain. Verify the exact page."
        )

    return (
        "Unverified web source",
        "Publisher and technical accuracy require verification."
    )


# =====================================================
# GEMINI SOURCE EVALUATION
# =====================================================

def evaluate_sources(topic, sources):

    compact = []

    for i, source in enumerate(sources):
        compact.append({
            "id": i,
            "title": source.get("title", ""),
            "description": source.get("abstract", "")[:1200],
            "source": source.get("source", ""),
            "type": source.get("type", ""),
            "url": source.get("url", "")
        })

    prompt = f"""
Evaluate the following research sources.

Research topic: {topic}

Sources:
{json.dumps(compact, ensure_ascii=False)}

For each source return:
- id
- relevance_score: integer 0 to 100
- relevance_reason
- reliability_assessment: High, Medium or Low
- reliability_reason
- decision: Keep or Reject

Rules:
- Evaluate actual relevance, not just keyword overlap.
- Do not invent authors, peer review or publication quality.
- Official documentation can be authoritative for API behavior.
- Community GitHub projects are not automatically official.
- Reject clearly unrelated sources.

Return only JSON:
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
        data = parse_json(ask_gemini(prompt))
        evaluation_map = {
            item["id"]: item
            for item in data.get("evaluations", [])
            if isinstance(item.get("id"), int)
        }

        results = []

        for i, source in enumerate(sources):

            evaluation = evaluation_map.get(i)

            if not evaluation:
                continue

            score = int(evaluation.get("relevance_score", 0))

            source["relevance_score"] = max(0, min(100, score))
            source["relevance_reason"] = evaluation.get(
                "relevance_reason", ""
            )
            source["reliability_assessment"] = evaluation.get(
                "reliability_assessment", "Unknown"
            )
            source["reliability_reason"] = evaluation.get(
                "reliability_reason", ""
            )
            source["decision"] = evaluation.get("decision", "Reject")

            quality, explanation = estimate_source_quality(source)

            source["source_quality"] = quality
            source["source_quality_reason"] = explanation

            results.append(source)

        return sorted(
            results,
            key=lambda x: x["relevance_score"],
            reverse=True
        )

    except Exception as e:
        st.error(f"Source evaluation failed: {e}")
        return []


# =====================================================
# DISPLAY EVALUATED SOURCES
# =====================================================

def display_sources(sources):

    kept = [
        s for s in sources
        if s.get("decision", "").lower() == "keep"
    ]

    rejected = [
        s for s in sources
        if s.get("decision", "").lower() != "keep"
    ]

    st.subheader("📊 Source Evaluation Summary")

    c1, c2, c3 = st.columns(3)
    c1.metric("Evaluated", len(sources))
    c2.metric("Kept", len(kept))
    c3.metric("Rejected", len(rejected))

    st.subheader("✅ Relevant Sources")

    for i, source in enumerate(kept, 1):

        with st.expander(
            f"{i}. {source['title']} — {source['relevance_score']}/100",
            expanded=i == 1
        ):

            st.write("**Source:**", source["source"])
            st.write("**Type:**", source["type"])
            st.write("**Relevance:**", source["relevance_score"])
            st.progress(source["relevance_score"] / 100)

            st.write("**Why relevant:**", source["relevance_reason"])
            st.write("**Reliability:**", source["reliability_assessment"])
            st.write("**Reliability explanation:**", source["reliability_reason"])
            st.write("**Source classification:**", source["source_quality"])
            st.caption(source["source_quality_reason"])

            if source.get("abstract"):
                st.write("**Description / Abstract:**")
                st.write(source["abstract"][:1500])

            st.markdown(f"[Open source]({source['url']})")

    if rejected:

        st.subheader("❌ Rejected Sources")

        for source in rejected:
            st.write(
                f"**{source['title']}** — "
                f"{source['relevance_score']}/100"
            )
            st.caption(source["relevance_reason"])

    return kept


# =====================================================
# NEW: RESEARCH CATEGORIZATION ENGINE
# =====================================================

def categorize_research(topic, sources):

    if not sources:
        return None

    source_data = []

    for i, source in enumerate(sources):

        source_data.append({
            "source_id": i,
            "title": source.get("title", ""),
            "description": source.get("abstract", "")[:1200],
            "source_type": source.get("type", ""),
            "source_name": source.get("source", ""),
            "url": source.get("url", ""),
            "relevance_score": source.get("relevance_score", 0)
        })

    prompt = f"""
You are an expert multidisciplinary research analyst.

Research topic:
{topic}

These sources have already passed an initial relevance evaluation:

{json.dumps(source_data, ensure_ascii=False)}

Your task is to organize these sources into meaningful research categories.

Instructions:

1. Identify 3 to 6 categories based on the actual research topic.
2. Generate category names dynamically. Do not use fixed categories.
3. Every source must be assigned to at least one suitable category.
4. A source may belong to multiple categories if genuinely relevant.
5. Use only the supplied source IDs.
6. Do not invent information that is not present in the source descriptions.
7. Explain what each category covers.
8. Explain what each source contributes to its category.
9. Identify research gaps that cannot be adequately answered by the supplied sources.
10. Do not claim that the sources prove something unless their descriptions support it.

Return ONLY valid JSON in this structure:

{{
  "categories": [
    {{
      "category_name": "Category name",
      "description": "What this research category covers",
      "source_ids": [0, 1],
      "category_insight": "What the available sources contribute"
    }}
  ],
  "research_gaps": [
    "A research question or area not adequately covered"
  ],
  "overall_observation": "Short overview of the source collection"
}}
"""

    try:

        response = ask_gemini(prompt)
        data = parse_json(response)

        valid_ids = set(range(len(sources)))

        categories = []

        for category in data.get("categories", []):

            ids = category.get("source_ids", [])

            valid_source_ids = [
                source_id for source_id in ids
                if isinstance(source_id, int)
                and source_id in valid_ids
            ]

            categories.append({
                "category_name": category.get(
                    "category_name", "Unnamed Category"
                ),
                "description": category.get("description", ""),
                "source_ids": valid_source_ids,
                "category_insight": category.get(
                    "category_insight", ""
                )
            })

        return {
            "categories": categories,
            "research_gaps": data.get("research_gaps", []),
            "overall_observation": data.get(
                "overall_observation", ""
            )
        }

    except Exception as e:
        st.error(f"Research categorization failed: {e}")
        return None


# =====================================================
# DISPLAY RESEARCH CATEGORIES
# =====================================================

def display_categories(result, sources):

    if not result:
        st.warning("No research categories were generated.")
        return

    st.subheader("🗂️ Research Categories")

    categories = result.get("categories", [])

    st.write(
        f"Gemini identified **{len(categories)} research categories**."
    )

    for i, category in enumerate(categories, 1):

        with st.expander(
            f"{i}. {category['category_name']}",
            expanded=True
        ):

            st.write("**Category description:**")
            st.write(category["description"])

            st.write("**Category insight:**")
            st.write(category["category_insight"])

            st.write("**Sources contributing to this category:**")

            if not category["source_ids"]:
                st.info("No sources assigned.")
            else:

                for source_id in category["source_ids"]:

                    source = sources[source_id]

                    st.markdown(
                        f"- **{source['title']}** "
                        f"({source['source']})"
                    )

                    st.caption(
                        f"Relevance: {source.get('relevance_score', 0)}/100"
                    )

                    st.markdown(
                        f"[Open source]({source['url']})"
                    )

    st.divider()
    st.subheader("🔍 Research Gaps")

    gaps = result.get("research_gaps", [])

    if gaps:
        for gap in gaps:
            st.markdown(f"- {gap}")
    else:
        st.info("No research gaps were identified.")

    st.divider()
    st.subheader("🧠 Overall Research Observation")

    st.write(result.get("overall_observation", ""))


# =====================================================
# MAIN WORKFLOW
# =====================================================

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

        domain_info = detect_domain(topic)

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

            # -----------------------------------------
            # RETRIEVAL
            # -----------------------------------------

            sources = []

            try:

                if domain_info["domain"] == "biomedical":

                    st.subheader("🧬 Searching PubMed...")

                    sources = search_pubmed(topic, 5)

                elif domain_info["domain"] == "computer_science":

                    st.subheader("💻 Searching arXiv...")

                    sources = search_arxiv(topic, 5)

                elif domain_info["domain"] == "general_academic":

                    st.subheader("📚 Searching OpenAlex...")

                    sources = search_openalex(topic, 5)

                elif domain_info["domain"] == "software_technical":

                    st.subheader("🛠️ Searching GitHub and Documentation...")

                    with st.spinner("Searching GitHub..."):
                        github = search_github(topic, 5)

                    with st.spinner("Searching documentation..."):
                        docs = search_documentation(topic, 5)

                    sources = github + docs

                    st.write(f"GitHub repositories found: {len(github)}")
                    st.write(f"Documentation results found: {len(docs)}")

                # -------------------------------------
                # DEDUPLICATION
                # -------------------------------------

                unique = {}

                for source in sources:

                    key = (
                        source.get("url", "").strip().lower()
                        or source.get("title", "").strip().lower()
                    )

                    if key:
                        unique[key] = source

                sources = list(unique.values())

                st.write(f"Unique sources retrieved: {len(sources)}")

                if not sources:

                    st.warning("No sources found. Try another topic.")

                else:

                    # ---------------------------------
                    # SOURCE EVALUATION
                    # ---------------------------------

                    st.divider()
                    st.subheader("🧠 AI-Powered Source Evaluation")

                    with st.spinner("Gemini is evaluating the sources..."):

                        evaluated = evaluate_sources(topic, sources)

                    if evaluated:

                        accepted = display_sources(evaluated)

                        st.success("Source evaluation completed!")

                        # -----------------------------
                        # RESEARCH CATEGORIZATION
                        # -----------------------------

                        if accepted:

                            st.divider()

                            st.subheader(
                                "🗂️ AI-Powered Research Categorization"
                            )

                            with st.spinner(
                                "Gemini is organizing sources into research categories..."
                            ):

                                category_result = categorize_research(
                                    topic,
                                    accepted
                                )

                            if category_result:

                                display_categories(
                                    category_result,
                                    accepted
                                )

                                st.success(
                                    "Research categorization completed!"
                                )

            except Exception as e:

                st.error(f"Research workflow error: {e}")


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.caption(
    "AI Research Agent | Multidisciplinary Research Assistant"
)

st.caption(
    "AI-generated categorization and evaluations are preliminary. "
    "Verify source claims and research coverage independently."
)
