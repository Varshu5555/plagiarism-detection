import streamlit as st
import nltk
import docx
import tempfile
from sentence_transformers import SentenceTransformer, util
from docx.shared import RGBColor

nltk.download('punkt')

# Load SBERT model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Read .docx file
def read_docx(file):
    doc = docx.Document(file)
    return " ".join([para.text for para in doc.paragraphs]), doc

# Highlight plagiarism
def highlight_plagiarism(input_file, reference_texts, output_file, threshold=0.75):
    text, original_doc = read_docx(input_file)
    input_sentences = nltk.sent_tokenize(text)

    # Encode input & reference sentences
    input_embeddings = model.encode(input_sentences, convert_to_tensor=True)
    ref_embeddings = model.encode(reference_texts, convert_to_tensor=True)

    plagiarized_sentences = set()
    # Compare input sentences with reference corpus
    cosine_scores = util.cos_sim(input_embeddings, ref_embeddings)

    for i, sent in enumerate(input_sentences):
        for j, ref in enumerate(reference_texts):
            if cosine_scores[i][j] > threshold:
                plagiarized_sentences.add(sent)

    # Create new doc with highlighted plagiarism
    new_doc = docx.Document()
    for para in original_doc.paragraphs:
        p = new_doc.add_paragraph()
        for sentence in nltk.sent_tokenize(para.text):
            run = p.add_run(sentence + " ")
            if sentence in plagiarized_sentences:
                run.font.color.rgb = RGBColor(255, 0, 0)  # Red highlight
    new_doc.save(output_file)

    return plagiarized_sentences

# Streamlit UI
st.title("📄 AI-Powered Plagiarism Detection (with References)")
st.write("Upload a `.docx` file and a **reference document**. The system will detect plagiarized text copied from the reference.")

uploaded_file = st.file_uploader("Upload File to Check", type=["docx"])
reference_file = st.file_uploader("Upload Reference File", type=["docx"])

if uploaded_file and reference_file:
    if st.button("Check Plagiarism"):
        # Save uploaded files
        with tempfile.NamedTemporaryFile(delete=False, suffix=".docx") as temp_input:
            temp_input.write(uploaded_file.read())
            temp_input_path = temp_input.name

        with tempfile.NamedTemporaryFile(delete=False, suffix=".docx") as temp_ref:
            temp_ref.write(reference_file.read())
            temp_ref_path = temp_ref.name

        # Read reference doc
        ref_text, _ = read_docx(temp_ref_path)
        ref_sentences = nltk.sent_tokenize(ref_text)

        # Output path
        output_path = temp_input_path.replace(".docx", "_highlighted.docx")

        # Run plagiarism detection
        plagiarized = highlight_plagiarism(temp_input_path, ref_sentences, output_path)

        st.subheader("🔍 Detected Plagiarized Sentences")
        if plagiarized:
            for sent in plagiarized:
                st.markdown(f"<span style='color:red'>{sent}</span>", unsafe_allow_html=True)
        else:
            st.success("✅ No plagiarism detected!")

        # Download highlighted file
        with open(output_path, "rb") as f:
            st.download_button(
                "📥 Download Highlighted File",
                f,
                file_name="plagiarism_highlighted.docx"
            )
