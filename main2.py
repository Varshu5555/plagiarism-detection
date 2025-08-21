import streamlit as st
import docx
from docx.shared import RGBColor
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer, util
import io

# Load model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Extract text functions
def extract_text_from_pdf(pdf_file):
    reader = PdfReader(pdf_file)
    return "\n".join([page.extract_text() for page in reader.pages if page.extract_text()])

def extract_text_from_docx(docx_file):
    doc = docx.Document(docx_file)
    return [para.text for para in doc.paragraphs if para.text.strip()]

# Function to create highlighted output DOCX
def create_highlighted_docx(lines, matches, output_name="Plagiarism_Result.docx"):
    doc = docx.Document()
    for i, line in enumerate(lines):
        p = doc.add_paragraph()
        run = p.add_run(line)
        if i in matches:
            run.font.color.rgb = RGBColor(255, 0, 0)  # Red color for plagiarized lines
    output = io.BytesIO()
    doc.save(output)
    output.seek(0)
    return output

# Streamlit UI
st.title("Plagiarism Checker with Highlighted Output (No Threshold)")

uploaded_doc = st.file_uploader("Upload Main Document", type=["pdf", "txt", "docx"])
uploaded_refs = st.file_uploader("Upload Reference Files", type=["txt", "docx", "pdf"], accept_multiple_files=True)

if uploaded_doc and uploaded_refs:
    # Extract main text
    if uploaded_doc.name.endswith(".pdf"):
        main_text = extract_text_from_pdf(uploaded_doc).split("\n")
    elif uploaded_doc.name.endswith(".docx"):
        main_text = extract_text_from_docx(uploaded_doc)
    else:
        main_text = uploaded_doc.read().decode("utf-8").split("\n")

    # Extract reference texts
    reference_lines = []
    for ref in uploaded_refs:
        if ref.name.endswith(".txt"):
            reference_lines += [line for line in ref.read().decode("utf-8").split("\n") if line.strip()]
        elif ref.name.endswith(".docx"):
            reference_lines += extract_text_from_docx(ref)
        elif ref.name.endswith(".pdf"):
            reference_lines += [line for line in extract_text_from_pdf(ref).split("\n") if line.strip()]

    # Plagiarism check (mark every line that has any match)
    plagiarized_indices = []
    for i, line in enumerate(main_text):
        if not line.strip():
            continue
        line_emb = model.encode(line, convert_to_tensor=True)
        for ref_line in reference_lines:
            if not ref_line.strip():
                continue
            ref_emb = model.encode(ref_line, convert_to_tensor=True)
            score = util.cos_sim(line_emb, ref_emb).item()
            if score > 0:  # Any similarity is considered plagiarized
                plagiarized_indices.append(i)
                break  # Stop after first match

    # Show results
    st.success(f"Found {len(plagiarized_indices)} potentially plagiarized lines!")

    # Create output docx
    output_file = create_highlighted_docx(main_text, plagiarized_indices)
    st.download_button("Download Highlighted DOCX", data=output_file, file_name="Plagiarism_Result.docx")
