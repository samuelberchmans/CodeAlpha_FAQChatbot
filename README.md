# CodeAlpha_FAQChatbot
An NLP-powered FAQ artificial intelligence chatbot engineered using TF-IDF vectorization and cosine similarity models inside a modern Streamlit chat interface for the CodeAlpha AI Internship (Task 2).
# 💬 NLP FAQ Artificial Intelligence Chatbot

A production-ready Natural Language Processing (NLP) chatbot developed for the **CodeAlpha Artificial Intelligence Internship** (Task 2). 

Instead of using rigid, breakable conditional loops, this system utilizes statistical vector spaces to dynamically match real-time user query text variations against an embedded institutional knowledge base.

## 🧠 Core NLP Architecture
Rather than simple string matching, the app abstracts text inputs into numerical matrices:
* **TF-IDF Vectorization (`scikit-learn`):** Strips noise parameters (stop words like 'is', 'what', 'the') and weights critical search terms.
* **Cosine Similarity Metrics:** Computes the mathematical geometric cosine angle between user inputs and base coordinate sets to match phrases—even with typos or alternative phrasing.
* **Streamlit Session State Core:** Implements localized memory cache pipelines to retain chronological dialogue streams across asynchronous page refreshes.

## 🛠️ Tech Stack & Dependencies
* **Python** (Core Processing Backend)
* **Streamlit** (Stateful Chat UI Layout Framework)
* **Scikit-Learn** (Data Science & Machine Learning Vector Engine)

## 💻 Local Execution & Setup
To install dependencies and initialize the interactive chat interface locally, execute:
```bash
pip install scikit-learn streamlit
streamlit run app.py
