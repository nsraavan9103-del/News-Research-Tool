import streamlit as st
from newspaper import Article
from langchain.docstore.document import Document
from langchain.chains.question_answering import load_qa_chain
from langchain.chains.summarize import load_summarize_chain
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.llms import HuggingFacePipeline
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
from textblob import TextBlob
import matplotlib.pyplot as plt
from collections import Counter
import re
import docx
import fitz


# --- Page Configuration ---
st.set_page_config(page_title="📰 News Research Chatbot", layout="wide")
st.title("📰 News Research Chatbot + Analytics Dashboard")

# --- Session State Initialization ---
if "articles" not in st.session_state:
    st.session_state.articles = []
if "chunks" not in st.session_state:
    st.session_state.chunks = []
if "queries" not in st.session_state:
    st.session_state.queries = []
if "answers" not in st.session_state:
    st.session_state.answers = []
if "sentiments" not in st.session_state:
    st.session_state.sentiments = []
if "keywords" not in st.session_state:
    st.session_state.keywords = []

# --- Sidebar Navigation ---
menu = st.sidebar.radio(
    "Navigation",
    ["Article Ingestion", "Q&A and Summaries", "Analytics Dashboard"]
)

# --- Caching the Language Model ---
@st.cache_resource
def load_model_and_pipeline():
    """
    Loads the LLM and tokenizer only once.
    This is cached to prevent reloading on every interaction.
    """
    model_name = "google/flan-t5-large"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    hf_pipeline = pipeline(
        "text2text-generation",
        model=model,
        tokenizer=tokenizer,
        device=-1,  # Use -1 for CPU, or 0 for the first GPU
        max_length=600
    )
    llm = HuggingFacePipeline(pipeline=hf_pipeline)
    return llm

# --- File Processing Functions ---
def extract_pdf(file):
    pdf_text = ""
    doc = fitz.open(stream=file.read(), filetype="pdf")
    for page in doc:
        pdf_text += page.get_text()
    return pdf_text

def extract_docx(file):
    doc = docx.Document(file)
    full_text = [para.text for para in doc.paragraphs]
    return "\n".join(full_text)

# ==============================================================================
# --- PAGE 1: Article Ingestion ---
# ==============================================================================
if menu == "Article Ingestion":
    st.header("Step 1: Ingest Articles or Files")

    urls = st.text_area("Enter news URLs (one per line)").splitlines()
    uploaded_files = st.file_uploader(
        "Upload PDF/DOCX files",
        type=["pdf", "docx"],
        accept_multiple_files=True
    )

    if st.button("Fetch and Process Content"):
        if not urls and not uploaded_files:
            st.warning("Please enter URLs or upload files!")
        else:
            # Clear previous session data
            st.session_state.articles = []
            st.session_state.chunks = []
            st.session_state.sentiments = []
            st.session_state.keywords = []
            st.session_state.queries = []
            st.session_state.answers = []

            with st.spinner("Processing content... This may take a moment."):
                # Process URLs
                for url in urls:
                    if url:
                        try:
                            article = Article(url)
                            article.download()
                            article.parse()
                            content = article.text
                            st.session_state.articles.append(Document(page_content=content, metadata={"source": url}))
                            st.session_state.sentiments.append(TextBlob(content).sentiment.polarity)
                            words = re.findall(r"\b\w+\b", content.lower())
                            st.session_state.keywords.extend(words)
                            st.success(f"Fetched article: {url}")
                        except Exception as e:
                            st.error(f"Failed to fetch {url}: {e}")

                # Process Uploaded Files
                for file in uploaded_files:
                    try:
                        content = ""
                        if file.type == "application/pdf":
                            content = extract_pdf(file)
                        elif file.type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
                            content = extract_docx(file)
                        
                        if content:
                            st.session_state.articles.append(Document(page_content=content, metadata={"source": file.name}))
                            st.session_state.sentiments.append(TextBlob(content).sentiment.polarity)
                            words = re.findall(r"\b\w+\b", content.lower())
                            st.session_state.keywords.extend(words)
                            st.success(f"Processed file: {file.name}")
                    except Exception as e:
                        st.error(f"Failed to process {file.name}: {e}")
                
                # Split documents into chunks (optional for this implementation, but good practice)
                splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
                for doc in st.session_state.articles:
                    chunks = splitter.split_text(doc.page_content)
                    for chunk in chunks:
                        st.session_state.chunks.append(Document(page_content=chunk, metadata=doc.metadata))

            st.info("Processing complete! Navigate to 'Q&A and Summaries' to interact with the content.")

# ==============================================================================
# --- PAGE 2: Q&A and Summaries ---
# ==============================================================================
elif menu == "Q&A and Summaries":
    st.header("Step 2: Ask Questions or Get Summaries")

    if st.session_state.articles:
        # Load the cached LLM
        llm = load_model_and_pipeline()

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("❓ Ask a Specific Question")
            question = st.text_input("Enter your question (e.g., 'How many people were injured?')", key="qa_question")
            ask_button = st.button("Get Answer")

        with col2:
            st.subheader("📝 Get a Detailed Summary")
            summarize_button = st.button("Summarize All Articles", help="Generates a summary for each article individually.")

        # --- Logic for Question Answering ---
        if ask_button and question:
            st.session_state.queries.append(question)
            with st.spinner("Finding answers..."):
                qa_chain = load_qa_chain(llm, chain_type="stuff")
                answers = []
                for doc in st.session_state.articles:
                    answer = qa_chain.run(input_documents=[doc], question=question)
                    answers.append({"source": doc.metadata["source"], "answer": answer})
                st.session_state.answers.append({"question": question, "answers": answers})

        # --- Logic for Summarization ---
        if summarize_button:
            query_text = "Summary of each article"
            st.session_state.queries.append(query_text)
            with st.spinner("Generating summaries... This may take some time."):
                summary_chain = load_summarize_chain(llm, chain_type="stuff")
                summaries = []
                for doc in st.session_state.articles:
                    summary = summary_chain.run([doc])
                    summaries.append({"source": doc.metadata["source"], "answer": summary})
                st.session_state.answers.append({"question": query_text, "answers": summaries})
        
        # --- Display all results ---
        if st.session_state.answers:
            st.markdown("---")
            st.subheader("📜 Results")
            for result_block in st.session_state.answers[::-1]: # Show most recent first
                st.markdown(f"#### Query: {result_block['question']}")
                for item in result_block["answers"]:
                    with st.expander(f"**Source:** {item['source']}"):
                        st.write(item['answer'])
                st.markdown("---")
    else:
        st.warning("No articles or files loaded. Please go to 'Article Ingestion' first.")

# ==============================================================================
# --- PAGE 3: Analytics Dashboard ---
# ==============================================================================
elif menu == "Analytics Dashboard":
    st.header("📊 Analytics Dashboard")

    if not st.session_state.articles:
        st.warning("No data to display. Please ingest articles first.")
    else:
        st.metric("Articles Ingested", len(st.session_state.articles))
        st.metric("Queries Asked", len(st.session_state.queries))

        # Sentiment Analysis
        if st.session_state.sentiments:
            st.subheader("Sentiment Analysis Over Articles")
            fig, ax = plt.subplots()
            ax.plot(range(len(st.session_state.sentiments)), st.session_state.sentiments, marker="o", linestyle="--")
            ax.set_title("Sentiment Polarity Across Articles")
            ax.set_xlabel("Article Index")
            ax.set_ylabel("Polarity (-1 Negative to 1 Positive)")
            ax.grid(True)
            st.pyplot(fig)

        # Keyword Analysis
        if st.session_state.keywords:
            st.subheader("Top Keywords")
            # A basic list of English stop words
            stop_words = set(["the", "a", "an", "in", "is", "it", "of", "and", "to", "for", "on", "with", "that", "this", "was", "as", "by", "at"])
            filtered_keywords = [word for word in st.session_state.keywords if word not in stop_words and len(word) > 2]
            keyword_counts = Counter(filtered_keywords).most_common(15)
            
            if keyword_counts:
                words, counts = zip(*keyword_counts)
                fig, ax = plt.subplots(figsize=(10, 6))
                ax.barh(words, counts, color='skyblue')
                ax.set_title("Top 15 Keyword Frequency (excluding common stop words)")
                ax.set_xlabel("Count")
                ax.invert_yaxis() # To display the most common at the top
                st.pyplot(fig)
            else:
                st.info("No significant keywords found after filtering.")

        # User Queries
        if st.session_state.queries:
            st.subheader("User Queries")
            st.table({"Queries": st.session_state.queries})