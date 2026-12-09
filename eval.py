import pandas as pd
from main import load_vectorstore, get_row_id_from_source

def evaluate_retrieval(vectorstore, df):
    hits_3 = 0
    mrr_sum = 0

    for row in df.itertuples(index=False):
        rank = 0
        documents = vectorstore.similarity_search(row.question, k=10)
        for i in range(10):
            if get_row_id_from_source(documents[i].metadata['source']) == row.row_id:
                rank = i + 1
                break
        if rank > 0:
            if rank <= 3:
                hits_3 += 1
            mrr_sum += 1.0 / rank
    return hits_3/len(df), mrr_sum/len(df)

if __name__ == "__main__":
    df = pd.read_csv("eval_filtered.csv")
    vectorstore = load_vectorstore("faiss_index")

    hit_rate, mrr = evaluate_retrieval(vectorstore, df)
    print(f"HitRate@3: {hit_rate:.3f}")
    print(f"MRR@10: {mrr:.3f}")






