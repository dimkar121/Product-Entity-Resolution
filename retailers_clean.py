import lib
import pandas as pd
import unicodedata
import re


def main():
  BASE_PATH = "./data/"
  df_a = pd.read_csv(f"{BASE_PATH}retailer_A_clean.csv", sep=";", encoding='utf-8')
  df_b = pd.read_csv(f"{BASE_PATH}retailer_B_clean.csv",  sep=";",encoding='utf-8')

  if 'id' in df_a.columns:
     df_a = df_a.rename(columns={'id': 'idA'})
  if 'id' in df_b.columns:
    df_b = df_b.rename(columns={'id': 'idB'})


  truth_df = pd.read_csv(f"{BASE_PATH}truth_retailers_clean.csv", sep=";", encoding="utf-8")

  cross_model="cross-encoder/ms-marco-electra-base"
  #cross_model='BAAI/bge-reranker-v2-m3'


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
   
  eval_df, matching_time, recall, precision, f1 = lib.run_local_llm_evaluation(
      eval_df=eval_df,
      total_true_matches=len(truth_df),
      model_name="/models/Qwen3-32B",
  )

  metrics.append({
       'Method': 'BM25 Local LLM  Matching',
       'Precision': precision,
       'Recall': recall,
       'F1-Score': f1,
       'time' : matching_time
  })

  
  eval_df, matching_time, recall, precision, f1 = lib.run_remote_llm_evaluation(
       eval_df=eval_df,
       total_true_matches=len(truth_df),
       model_name="gemma-4-31b-it",
  )

  metrics.append({
        'Method': 'BM25 Remote LLM Matching',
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
  
  eval_df, matching_time, recall, precision, f1 = lib.run_local_llm_evaluation(
      eval_df=eval_df,
      total_true_matches=len(truth_df),
      model_name="/models/Qwen3-32B",
  )

  metrics.append({
       'Method': 'Bi-Encoder Local LLM  Matching',
       'Precision': precision,
       'Recall': recall,
       'F1-Score': f1,
       'time' : matching_time
  })
  
  
  eval_df, matching_time, recall, precision, f1 = lib.run_remote_llm_evaluation(
      eval_df=eval_df,
       total_true_matches=len(truth_df),
       model_name="gemma-4-31b-it",
  )

  metrics.append({
       'Method': 'Bi-Encoder Remote LLM Matching',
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
      'Method': 'Hybrid Colbert Matching',
      'Precision': precision,
      'Recall': recall,
      'F1-Score': f1,
      'time' : matching_time
  })

  
  eval_df, matching_time, recall, precision, f1 = lib.run_local_llm_evaluation(
      eval_df=eval_df,
      total_true_matches=len(truth_df),
      model_name="/models/Qwen3-32B",
  )

  metrics.append({
       'Method': 'Hybrid Local LLM  Matching',
       'Precision': precision,
       'Recall': recall,
       'F1-Score': f1,
       'time' : matching_time
  })
  
  
  eval_df, matching_time, recall, precision, f1 = lib.run_remote_llm_evaluation(
       eval_df=eval_df,
       total_true_matches=len(truth_df),
       model_name="gemma-4-31b-it",
  )

  metrics.append({
        'Method': 'Hybrid Remote LLM Matching',
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1,
        'time' : matching_time
  })
  

  results_df = pd.DataFrame(metrics)
  results_df.to_csv('RETAILERS_clean_metrics.csv', index=False)

if __name__ == "__main__":
      main()



