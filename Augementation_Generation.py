import chromadb
from Functions_RAG import EmbedText

path_db = r"C:\Users\Sofiane\Desktop\My learning\RAG\School-assistant\db_documents"
client = chromadb.PersistentClient(path=path_db)
collection = client.get_collection(name="school_documents")
from transformers import AutoTokenizer, AutoModelForCausalLM


question = "what does stationarity in time series analysis mean ?"
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")

#-----------------------------------------------------------
#   AUGMENTATION PART : PROMPT ENGINEERING
#-----------------------------------------------------------
def AugmentationPrompt(user_question):
    messages = [
    {"role": "user", "content": None},
    ]
    docs = collection.query(
    query_texts=[user_question]
    )

    retrieved_chunks = " ".join(docs['documents'][0])
    prompt_augmented = f"""You are a study assistant.

    Answer using ONLY the provided context.m
    If the answer is not in the context, say: I don't know based on the documents.
    Context:
        {retrieved_chunks}

    Question:
        {user_question}
    """

    messages[0]['content'] = prompt_augmented
    return messages


#---------------------------------------------------------------------------
#   GENERATION PART : ANSWER USING LLM MODELS OF HUGGING FACE
#---------------------------------------------------------------------------
def GenerateResponse(question, tokenizer = tokenizer, model = model):
    messages = AugmentationPrompt(question)
    inputs = tokenizer.apply_chat_template(
	messages,
	add_generation_prompt=True,
	tokenize=True,
	return_dict=True,
	return_tensors="pt",).to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=40)
    print(tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:]))  

GenerateResponse(question = question)
# AugmentationPrompt(question)

