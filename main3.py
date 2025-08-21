import streamlit as st
from sentence_transformers import SentenceTransformer, util
from pypdf import PdfReader
import docx  # Added for .docx support

# Load Sentence-BERT model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Function to extract text from PDF
def extract_text_from_pdf(uploaded_pdf):
    text = ""
    reader = PdfReader(uploaded_pdf)
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text

# Function to extract text from DOCX
def extract_text_from_docx(uploaded_docx):
    doc = docx.Document(uploaded_docx)
    return "\n".join([para.text for para in doc.paragraphs if para.text.strip()])

st.title("Document Plagiarism Checker")

uploaded_doc = st.file_uploader(
    "Upload Document", 
    type=["pdf", "txt", "docx"]
)

uploaded_refs = st.file_uploader(
    "Upload Reference Text Files", 
    type=["pdf", "txt", "docx"], 
    accept_multiple_files=True
)

if uploaded_doc and uploaded_refs:
    # Extract main document text
    if uploaded_doc.name.endswith(".pdf"):
        main_text = extract_text_from_pdf(uploaded_doc)
    elif uploaded_doc.name.endswith(".docx"):
        main_text = extract_text_from_docx(uploaded_doc)
    else:  # txt
        main_text = uploaded_doc.read().decode("utf-8")

    # Extract reference texts
    reference_texts = []
    for ref in uploaded_refs:
        if ref.name.endswith(".txt"):
            reference_texts.append(ref.read().decode("utf-8"))
        elif ref.name.endswith(".docx"):
            reference_texts.append(extract_text_from_docx(ref))

    main_lines = [line.strip() for line in main_text.split("\n") if line.strip()]

    st.subheader("Plagiarism Check Results")

    for i, line in enumerate(main_lines):
        line_embedding = model.encode(line, convert_to_tensor=True)
        max_score = 0
        best_match = ""

        for ref_text in reference_texts:
            for ref_line in ref_text.split("\n"):
                if ref_line.strip():
                    ref_embedding = model.encode(ref_line, convert_to_tensor=True)
                    score = util.cos_sim(line_embedding, ref_embedding).item()
                    if score > max_score:
                        max_score = score
                        best_match = ref_line

        if max_score > 0.75:  # Similarity threshold
            st.markdown(f"**Line {i+1}:** {line}")
            st.markdown(f"Matched with: `{best_match}`")
            st.markdown(f"Similarity: **{max_score:.2f}**\n")
