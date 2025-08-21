import streamlit as st
import nltk
import docx
import tempfile
from sentence_transformers import SentenceTransformer, util
from docx.shared import RGBColor

import nltk
nltk.download('punkt')
nltk.download('punkt_tab')

# Load Sentence-BERT model (MiniLM is small & fast)
model = SentenceTransformer('all-MiniLM-L6-v2')

# Extract text from docx
def read_docx(file):
    doc = docx.Document(file)
    return " ".join([para.text for para in doc.paragraphs]), doc

# Highlight plagiarized sentences
def highlight_plagiarism(input_file, output_file, threshold=0.75):
    text, original_doc = read_docx(input_file)
    sentences = nltk.sent_tokenize(text)

    # Encode sentences into embeddings
    embeddings = model.encode(sentences, convert_to_tensor=True)

    # Compute cosine similarities
    similarity_matrix = util.cos_sim(embeddings, embeddings)

    plagiarized_sentences = set()
    for i in range(len(sentences)):
        for j in range(i+1, len(sentences)):
            if similarity_matrix[i][j] > threshold:
                plagiarized_sentences.add(sentences[i])
                plagiarized_sentences.add(sentences[j])

    # Create new doc with highlights
    new_doc = docx.Document()
    for para in original_doc.paragraphs:
        p = new_doc.add_paragraph()
        for sentence in nltk.sent_tokenize(para.text):
            run = p.add_run(sentence + " ")
            if sentence in plagiarized_sentences:
                run.font.color.rgb = RGBColor(255, 0, 0)  # Red
    new_doc.save(output_file)
    return plagiarized_sentences

# Streamlit UI
st.title("📄 AI-Powered Plagiarism Detection (SBERT)")
st.write("Upload a `.docx` file. The system will detect and highlight plagiarized text (even paraphrased).")

uploaded_file = st.file_uploader("Upload File", type=["docx"])

if uploaded_file:
    if st.button("Check Plagiarism"):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".docx") as temp_input:
            temp_input.write(uploaded_file.read())
            temp_input_path = temp_input.name

        output_path = temp_input_path.replace(".docx", "_highlighted.docx")

        plagiarized = highlight_plagiarism(temp_input_path, output_path)

        st.subheader("🔍 Detected Plagiarized Sentences")
        if plagiarized:
            for sent in plagiarized:
                st.markdown(f"<span style='color:red'>{sent}</span>", unsafe_allow_html=True)
        else:
            st.success("✅ No plagiarism detected! (but you can still download the processed file)")

        # ✅ Always show download button
        with open(output_path, "rb") as f:
            st.download_button(
                "📥 Download Highlighted File",
                f,
                file_name="plagiarism_highlighted.docx"
            )
