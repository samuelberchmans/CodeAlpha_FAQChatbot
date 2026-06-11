import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Configure clean browser page layout parameters
st.set_page_config(page_title="CodeAlpha FAQ AI Chatbot", page_icon="💬", layout="centered")

st.title("💬 NLP FAQ Artificial Intelligence Chatbot")
st.caption("Built for CodeAlpha Artificial Intelligence Internship (Task 2)")

# 1. Knowledge Base Dataset: Structured Question-Answer Pairs
FAQ_DATA = {
    "What is CodeAlpha?": "CodeAlpha is a premier technical training and software development platform offering intensive, hands-on industrial internship programs to bridge academic theory with real-world engineering.",
    "How many tasks do I need to submit to pass?": "According to the internship completion criteria, participants must complete and successfully submit a minimum of 2 tasks to be eligible for a verified certificate.",
    "What perks do interns receive?": "Interns receive an official Internship Offer Letter, a QR-verified Completion Certificate, a Unique ID Profile page, a Letter of Recommendation (LOR) based on performance, and long-term career support.",
    "Where do I submit my completed projects?": "A dedicated project submission form link will be shared directly inside your official internship WhatsApp communication groups near the end of your cohort cycle.",
    "What is the repository naming convention?": "All source code architectures must be uploaded to a public GitHub repository named exactly matching the task format: CodeAlpha_ProjectName.",
    "Can I get job placement support after this?": "Yes! CodeAlpha provides active corporate job updates and dedicated interview preparation tracks to top-performing interns based on their final task evaluations."
}

# Extract all keys into a standalone list for the matrix vectorizer
faq_questions = list(FAQ_DATA.keys())

# 2. Maintain Stateful Message History (Renders Chat History upon reload)
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello! I am your CodeAlpha automated assistant. Ask me anything about your internship tasks, timelines, submission parameters, or perks!"}
    ]

# Render historic message items sequentially using modern UI chat bubbles
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# 3. Handle Interactive Live Text Chat Input
if user_query := st.chat_input("Ask a question (e.g., 'What are the internship perks?')"):
    
    # Render what the user typed immediately
    with st.chat_message("user"):
        st.write(user_query)
    st.session_state.messages.append({"role": "user", "content": user_query})

    # 4. Math NLP Engine Processing (Vectorizing text inputs)
    # Combine FAQ bank with the fresh user query string
    all_texts = faq_questions + [user_query]
    
    # Extract structural textual terms by filtering out standard English stop words ('what', 'is', 'the')
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(all_texts)
    
    # Compute the Cosine Similarity metric between the user's vector array and the base questions
    similarity_scores = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1])[0]
    best_match_idx = similarity_scores.argmax()
    highest_score = similarity_scores[best_match_idx]

    # 5. Output Response Generation based on Confidence Thresholding (Minimum 20% vector alignment)
    with st.chat_message("assistant"):
        with st.spinner("Processing text vectors..."):
            if highest_score > 0.20:
                matched_question = faq_questions[best_match_idx]
                bot_response = FAQ_DATA[matched_question]
            else:
                bot_response = "I apologize, but I couldn't find an accurate match for that question in my database. Could you try rephrasing your question or asking about tasks, certificates, repository naming, or submission forms?"
            
            st.write(bot_response)
            
    # Append response directly to the memory state profile
    st.session_state.messages.append({"role": "assistant", "content": bot_response})