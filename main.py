import streamlit as st
import os
import httpx
import tempfile

from pdfminer.high_level import extract_text

from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document

#TO create PDF from the output template  result
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from io import BytesIO



os.environ["TIKTOKEN_CACHE_DIR"] = "./token"
client = httpx.Client(verify=False)


st.set_page_config(page_title="Multi-Document Template RAG")
st.title("📄 Multi-Document RAG with Template Filling")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

llm = ChatOpenAI(
    base_url="https://api.groq.com/openai/v1",
    model="llama-3.1-8b-instant",
    api_key=GROQ_API_KEY,
    http_client=client
)

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

source_files = st.file_uploader(
    "Upload TWO source documents",
    type=["pdf"],
    accept_multiple_files=True
)

template_file = st.file_uploader(
    "Upload TEMPLATE document",
    type=["pdf"]
)


def save_temp_pdf(uploaded_file):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as f:
        f.write(uploaded_file.read())
        return f.name
    
if source_files and template_file and len(source_files) == 2:

    all_documents = []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    for idx, file in enumerate(source_files):
        pdf_path = save_temp_pdf(file)
        raw_text = extract_text(pdf_path)
        chunks = splitter.split_text(raw_text)

        for chunk in chunks:
            all_documents.append(
                Document(
                    page_content=chunk,
                    metadata={"source": f"doc_{idx+1}"}
                )
            )

    st.success("Source documents processed and chunked ✅")


    vectordb = Chroma.from_documents(
        documents=all_documents,
        embedding=embedding_model,
    )

    retriever = vectordb.as_retriever(search_kwargs={"k": 5})

    st.success("Vector database created ✅")


    template_path = save_temp_pdf(template_file)
    template_text = extract_text(template_path)


    
    template_sections = {
        "Company Overview": "company background, business, location, clients",
            "Project Understanding": "client requirements, project needs, goals",
            "Proposed Solution": "technical solution, system design, approach",
            "Timeline and Team": "timeline, duration, team size",
            "Conclusion": "overall summary and closing"
        }

    final_output = ""
    citations = {}



    for section, retrieval_query in template_sections.items():

            docs = retriever.invoke(retrieval_query)

            context = "\n\n".join(
                f"[{doc.metadata['source']}]\n{doc.page_content}"
                for doc in docs
            )

            prompt = f"""
    You are filling a document template section.

    RULES:
    - Use ONLY the provided context
    -Do not repeat the section title
    - Do NOT repeat the section title
    -Start directly with the content
    - If information is missing, write: Not provided
    - Do NOT infer technologies, tools, or timelines unless explicitly mentioned in the context
    - Do NOT hallucinate

    The section you are writing is: {section}

    CONTEXT:
    {context}

    TASK:
    Write content for this section.
    """

            response = llm.invoke(prompt)

            final_output += f"\n\n## {section}\n{response.content}\n"

            citations[section] = list(
                set(doc.metadata["source"] for doc in docs)
            )

    st.subheader("📄 Filled Template Output")
    st.markdown(final_output)

    st.subheader("📚 Citations")

    for section, sources in citations.items():
            st.write(f"**{section}** → {', '.join(sources)}")

            




    def generate_pdf(text: str):
            buffer = BytesIO()

            doc = SimpleDocTemplate(
                buffer,
                pagesize=A4,
                rightMargin=40,
                leftMargin=40,
                topMargin=40,
                bottomMargin=40
            )

            styles = getSampleStyleSheet()
            story = []

            for line in text.split("\n"):
                if line.strip().startswith("##"):
                    story.append(Spacer(1, 12))
                    story.append(
                        Paragraph(f"<b>{line.replace('##', '').strip()}</b>", styles["Heading2"])
                    )
                    story.append(Spacer(1, 10))
                elif line.strip():
                    story.append(Paragraph(line, styles["Normal"]))
                    story.append(Spacer(1, 6))

            doc.build(story)
            buffer.seek(0)
            return buffer


    pdf_buffer = generate_pdf(final_output)

    st.success("✅ Template successfully generated as PDF")

    st.download_button(
            label="📥 Download Filled Template as PDF",
            data=pdf_buffer,
            file_name="Filled_Template_Output.pdf",
            mime="application/pdf"
        )
