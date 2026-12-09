import os
import re
import glob
import pandas as pd
from datasets import load_dataset
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaLLM


def create_filtered_eval_csv(output_filename="eval_filtered.csv"):
    dataset = load_dataset("MexIvanov/RAG-v1-ruen", split="train").select(range(1000))

    files = glob.glob("docs/doc_*.txt")
    available_rows = set()
    for f in files:
        match = re.search(r"doc_(\d+)_\d+\.txt$", f.replace("\\", "/"))
        if match:
            available_rows.add(int(match.group(1)))

    data = []
    for i, item in enumerate(dataset):
        if i in available_rows and item["question_ru"]:
            data.append({
                "row_id": i,
                "question": item["question_ru"]
            })

    df = pd.DataFrame(data)
    df.to_csv(output_filename, index=False, encoding="utf-8")

def download_and_save_docs():
    os.makedirs("docs", exist_ok=True)
    dataset = load_dataset("MexIvanov/RAG-v1-ruen", split="train")

    subset = dataset.select(range(1000))
    for i, item in enumerate(subset):
        text = item["documents_ru"]
        if not text:
            continue
        parts = re.split(r'Документ:\s*\d+', text)

        for j, part in enumerate(parts):
            clean_text = part.strip()
            if len(clean_text) > 50:
                filename = f"docs/doc_{i}_{j}.txt"
                with open(filename, "w", encoding="utf-8") as f:
                    f.write(clean_text)

def load_and_split_docs(chunk_size=1000, chunk_overlap=200):
    loader = DirectoryLoader(
        path="./docs",
        glob="*.txt",  # все .txt файлы, не включая вложенные папки
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
        show_progress=True,
        silent_errors=True,
    )

    docs = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = text_splitter.split_documents(docs)

    return chunks

def ask_question(query, vectorstore, llm):
    results = vectorstore.similarity_search_with_score(query, k=3)

    context = ""
    if not results:
        return "Нет результатов", []
    else:
        sources = set()
        for answer in results:
            doc = answer[0]
            score = answer[1]
            if score < 0.35:
                context = f"{context}\n\n{doc.page_content}"
                sources.add(doc.metadata['source'])
            else:
                continue
    if context == "":
        return "У системы недостаточно информации", []

    response = llm.invoke(f"Ответь на вопрос, используя только этот контекст. Если ответа нет, скажи \"Я не знаю\". Вопрос: {query}, контекст: {context}")
    return response, sources

def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="intfloat/multilingual-e5-small",
        encode_kwargs={"normalize_embeddings": True, "prompt": "passage: "},
        query_encode_kwargs={"normalize_embeddings": True, "prompt": "query: "},
    )

def load_vectorstore(index_path="faiss_index"):
    return FAISS.load_local(
        folder_path=index_path,
        embeddings=get_embeddings(),
        allow_dangerous_deserialization=True,
    )

def get_row_id_from_source(source_path):
    match = re.search(r"doc_(\d+)_", source_path)
    if match: return int(match.group(1))
    else: return -1

if __name__ == '__main__':
    if not os.path.exists("docs"):
        download_and_save_docs()
    if not os.path.exists("eval_filtered.csv"):
        create_filtered_eval_csv()

    if not os.path.exists("faiss_index"):
        chunks = load_and_split_docs(chunk_size=2000, chunk_overlap=400)
        embeddings = get_embeddings()
        FAISS.from_documents(chunks, embeddings).save_local("faiss_index")

    llm = OllamaLLM(model="qwen2.5:1.5b")
    vectorstore = load_vectorstore(index_path="faiss_index")

    answer, sources = ask_question("Благодаря чему электромобили достигли успеха?", vectorstore, llm)
    print("Вопрос: Благодаря чему электромобили достигли успеха?")
    print("Ответ:", answer)
    print("Источники:", sources)

    answer, sources = ask_question("Сколько весит облако?", vectorstore, llm)
    print("Вопрос: Сколько весит облако?")
    print("Ответ:", answer)
    print("Источники:", sources)






