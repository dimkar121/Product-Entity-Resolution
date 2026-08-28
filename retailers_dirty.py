import lib
import pandas as pd
import unicodedata
import re

BASE_PATH = "./data/"
df_a = pd.read_csv(f"{BASE_PATH}retailer_A_dirty.csv", sep=";", encoding='utf-8') #  or _clean.csv
df_b = pd.read_csv(f"{BASE_PATH}retailer_B_dirty.csv",  sep=";",encoding='utf-8')

if 'id' in df_a.columns:
    df_a = df_a.rename(columns={'id': 'idA'})
if 'id' in df_b.columns:
    df_b = df_b.rename(columns={'id': 'idB'})




def normalize_greek_text(text):
     if not isinstance(text, str):
         return ""

     # 1. Lowercase everything first
     text = text.lower()
     return text

     # 2. Strip Greek accents (Diacritics)
     # NFD separates the base letter from the accent mark, then we filter the marks out
     text = unicodedata.normalize('NFD', text)
     text = ''.join(c for c in text if unicodedata.category(c) != 'Mn')

     # 3. Normalize Final Sigma 'ς' to standard 'σ'
     # This prevents mismatches if a word gets cut off or joined
     text = text.replace('ς', 'σ')

     # 4. Homoglyph Translation (Replace Greek letters that look like English ones with English)
     # This is crucial for Brands (e.g. "MAC" vs "ΜΑC") and Model Numbers
     homoglyphs = {
         'α': 'a', 'β': 'b', 'ε': 'e', 'ζ': 'z', 'η': 'h',
         'ι': 'i', 'κ': 'k', 'μ': 'm', 'ν': 'n', 'ο': 'o',
         'ρ': 'p', 'τ': 't', 'υ': 'y', 'χ': 'x'
     }

     # Only translate homoglyphs if the text contains a mix of letters and numbers (Model IDs)
     # For pure Greek words, it's safe to leave them, but for strict BM25, mapping them helps.
     for greek_char, latin_char in homoglyphs.items():
         text = text.replace(greek_char, latin_char)

     # 5. Remove special characters but keep spaces and alphanumerics
     text = re.sub(r'[^a-z0-9α-ω\s]', ' ', text)

     # Remove extra whitespace
     return ' '.join(text.split())






#df_a['name'] = df_a['name'].apply(normalize_greek_text)
#df_b['name'] = df_b['name'].apply(normalize_greek_text)

truth_df = pd.read_csv(f"{BASE_PATH}truth_retailers_dirty.csv", sep=";", encoding="utf-8")

cross_model="cross-encoder/ms-marco-MiniLM-L6-v2"
#cross_model="cross-encoder/ms-marco-MiniLM-L12-v2"
cross_model="cross-encoder/ms-marco-electra-base"
cross_model='BAAI/bge-reranker-v2-m3'


ds="Retailers"
id_a="idA"
id_b="idB"

cols_a=["name"]
cols_b=["name"]

metrics = []


#lexical pipeline
eval_df, blocking_time, recall, precision, f1 =  lib.evaluate_bm25s_blocking(
    df_a,
    df_b,
    truth_df,
    id_a,
    id_b,
    cols_a,
    cols_b,
    5,
    ds,
    stem="greek"
)


eval_df.to_csv("RETAILERS_results_bm25.csv", index=False)

metrics.append({
    'Method': 'BM25 Blocking',
    'Precision': precision,
    'Recall': recall,
    'F1-Score': f1,
    'time' : blocking_time
})



eval_df, matching_time, recall, precision, f1  = lib.run_cross_encoder_evaluation(eval_df,
                             model_name=cross_model,
                             total_true_matches=len(truth_df),
                             batch_size=36,
                             decision_threshold=0.5
)

metrics.append({
     'Method': 'BM25 Cross Matching',
     'Precision': precision,
     'Recall': recall,
     'F1-Score': f1,
     'time' : matching_time
})


eval_df, matching_time, recall, precision, f1  = lib.run_colbert_evaluation(eval_df,
                               total_true_matches=len(truth_df),
)


metrics.append({
      'Method': 'BM25 Colbert Matching',
      'Precision': precision,
      'Recall': recall,
      'F1-Score': f1,
      'time' : matching_time
})




eval_df, blocking_time, recall, precision, f1  = lib.evaluate_biencoder_scoring(
    df_a = df_a,
    df_b = df_b,
    truth_df = truth_df,
    id_col_a = id_a,
    id_col_b = id_b,
    text_columns_a = cols_a, # We only compare names here for higher precision!
    text_columns_b = cols_b,
    model_name = 'BAAI/bge-small-en-v1.5', # Blazing fast sentence transformer
    dataset_name = ds
)

metrics.append({
     'Method': 'Bi-Encoder Blocking',
     'Precision': precision,
     'Recall': recall,
     'F1-Score': f1,
     'time' : blocking_time
})


eval_df.to_csv("RETAILERS_results_bienc.csv", index=False)


eval_df, matching_time, recall, precision, f1  = lib.run_cross_encoder_evaluation(eval_df,
                             model_name=cross_model,
                             total_true_matches=len(truth_df),
                             batch_size=36,
                             decision_threshold=0.5
)

metrics.append({
     'Method': 'Bi-Encoder Cross Matching',
     'Precision': precision,
     'Recall': recall,
     'F1-Score': f1,
     'time' : matching_time
})

eval_df, matching_time, recall, precision, f1  = lib.run_colbert_evaluation(eval_df,
                               total_true_matches=len(truth_df),
)


metrics.append({
      'Method': 'Bi-Encoder Colbert Matching',
      'Precision': precision,
      'Recall': recall,
      'F1-Score': f1,
      'time' : matching_time
})


eval_df, blocking_time, recall, precision, f1  =  lib.evaluate_hybrid_pipeline(
    df_a=df_a,
    df_b=df_b,
    truth_df=truth_df,
    id_col_a=id_a,          # The ID column in df_a
    id_col_b=id_b,          # The ID column in df_b
    text_columns_a=cols_a,             # Columns to embed from df_a
    text_columns_b=cols_b,     # Columns to combine and embed from df_b
    model_name="BAAI/bge-small-en-v1.5",
    fetch_k=40,                # Pull top 2 from BM25 and FAISS (kept small for mock data)
    final_k=5,                # Return the absolute top 2 fused results
    dataset_name=ds
)

metrics.append({
      'Method': 'Hybrid Blocking',
      'Precision': precision,
      'Recall': recall,
      'F1-Score': f1,
      'time' : blocking_time
})



eval_df.to_csv("RETAILERS_results_hybrid.csv", index=False)


eval_df, matching_time, recall, precision, f1  = lib.run_cross_encoder_evaluation(eval_df,
                             model_name=cross_model,
                             total_true_matches=len(truth_df),
                             batch_size=36,
                             decision_threshold=0.5
)

metrics.append({
      'Method': 'Hybrid Cross Matching',
      'Precision': precision,
      'Recall': recall,
      'F1-Score': f1,
      'time' : matching_time
})


eval_df, matching_time, recall, precision, f1  = lib.run_colbert_evaluation(eval_df,
                               total_true_matches=len(truth_df),
)


metrics.append({
      'Method': 'hybrid Colbert Matching',
      'Precision': precision,
      'Recall': recall,
      'F1-Score': f1,
      'time' : matching_time
})







results_df = pd.DataFrame(metrics)
results_df.to_csv('RETAILERS_dirty_metrics.csv', index=False)




