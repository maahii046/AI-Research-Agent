# AI Research Agent 🔬🤖

An AI-powered scientific research assistant that automates literature discovery, evaluates article relevance, organizes research topics, and generates comprehensive research reports.

## 🚀 Project Overview

The AI Research Agent uses Google's Gemini API and PubMed to collect and analyze scientific literature.

It was developed in Google Colab using Python.

## ✨ Features

- Automated scientific article retrieval from PubMed.
- AI-based article relevance evaluation.
- Research classification into five major areas.
- Scientific analysis based on article abstracts.
- PMID citation validation.
- Automated Markdown report generation.

## 🛠️ Technologies Used

- Python
- Google Gemini API
- Google Colab
- PubMed NCBI E-utilities API
- XML and JSON processing
- Requests
- BeautifulSoup
- DDGS

## 📚 Research Topic

**Impact of Artificial Intelligence on Healthcare**

The research covers:

1. AI in Diagnostics and Medical Imaging
2. Personalized Medicine and Predictive Analytics
3. Healthcare Operational Efficiency
4. Ethical, Legal and Regulatory Challenges
5. Future Scope of AI in Healthcare

## 📊 Research Results

- Scientific articles retrieved: 50
- Relevant articles selected: 46
- Research areas analyzed: 5
- Unsupported PMID citations detected: 0
- Uncited selected articles: 0
- Final report: 8,684 words

## ⚙️ Installation

Install the required packages:

```bash
pip install -r requirements.txt
```

## 🔑 API Configuration

This project requires a Gemini API key.

1. Obtain an API key from Google AI Studio.
2. In Google Colab, open Secrets.
3. Add a secret named `GEMINI_API_KEY`.
4. Enable notebook access to the secret.

Never upload your API key or other credentials to GitHub.

## ▶️ How to Run

1. Open `AI_Research_Agent.ipynb` in Google Colab.
2. Configure your Gemini API key.
3. Run the notebook cells in order.
4. Enter or update the research topic.
5. Generate the scientific research report.

## 📄 Project Files

- `AI_Research_Agent.ipynb` – Main project notebook.
- `AI_Research_Agent_Final_Report.md` – Generated scientific research report.
- `requirements.txt` – Python dependencies.
- `README.md` – Project documentation.

## ⚠️ Limitations

- Research selection and categorization use AI-generated evaluations and require human review.
- Analysis is primarily based on article abstracts, not necessarily full-text papers.
- Citation matching does not independently verify every scientific claim.
- PubMed retrieval may not include all relevant research.

## 👩‍💻 Author

**Maheen Tabassum**

AI & Machine Learning Undergraduate

---

*Developed as an AI research automation project using Python, Gemini API, and PubMed.*
