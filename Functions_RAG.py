## Let's code our first RAG as a school assistant based on our past reports

# The first thing we are going to do is to upload our ressources such as pdf ressources, texts, reports etc...

from docx import Document
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

# Function to extract text from docx document

def getTextDocx(filename):
    doc = Document(filename)
    fullText = []
    for para in doc.paragraphs:
        fullText.append(para.text)
    return '\n'.join(fullText)

# Function to extract text from a pdf document
def getTextPdf(filename):
    reader = PdfReader(filename)   
    text = []
    for page in reader.pages:
        text.append(page.extract_text())
    return '\n'.join(text)

# Now after we did create our two functions of text extraction, we are going to use the splits or chunks so
# We can after that use the embedding model of hugging face

def splitIntoChunks(text):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=100)
    texts = text_splitter.split_text(text)
    return texts

# Now since we did all those steps, now it's time to build a word embedding using HuggingFace library
def EmbedText(chunks):
    model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    embeddings = model.encode(chunks)
    return embeddings