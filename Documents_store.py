import chromadb
from Functions_RAG import getTextDocx, EmbedText, splitIntoChunks

path_db = r"C:\Users\Sofiane\Desktop\My learning\RAG\School-assistant\db_documents"
client = chromadb.PersistentClient(path=path_db)
# client = chromadb.PersistentClient()
collection = client.create_collection("school_documents")
print(f"Collection has been created successfully")

docs_paths = [
    "C:\\Users\\Sofiane\\Desktop\\My learning\\RAG\\School-assistant\\Reports\\Time series analysis.docx",
    "C:\\Users\\Sofiane\\Desktop\\My learning\\RAG\\School-assistant\\Reports\\Transformers.docx",
    "C:\\Users\\Sofiane\\Desktop\\My learning\\RAG\\School-assistant\\Reports\\umballenced data.docx"
]

def Embed_Docs(doc_paths, collection):
    all_chunks = []
    all_embeddings = []
    all_ids = []
    all_metadatas = []

    for doc_index, path in enumerate(doc_paths):

        text = getTextDocx(path)
        chunks = splitIntoChunks(text)

        # embed all chunks of this doc
        embeddings = EmbedText(chunks)

        for chunk_index, chunk in enumerate(chunks):
            chunk_id = f"doc{doc_index}_chunk{chunk_index}"

            all_chunks.append(chunk)
            all_embeddings.append(embeddings[chunk_index])
            all_ids.append(chunk_id)

            all_metadatas.append({
                "source": path,
                "doc_id": f"doc_{doc_index}",
                "chunk_index": chunk_index
            })

    collection.add(
        ids=all_ids,
        documents=all_chunks,
        embeddings=all_embeddings,
        metadatas=all_metadatas
    )

    print("Documents indexed successfully")        
        
            

print("Storing documents in vectore database .....")

Embed_Docs(docs_paths, collection=collection)


