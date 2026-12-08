import lib
import pandas as pd

def main():
  BASE_PATH = "./data/"
  df_a = pd.read_csv(f"{BASE_PATH}WDC_tableA_normalized.csv", encoding='latin1', on_bad_lines='skip'  )
  df_b = pd.read_csv(f"{BASE_PATH}WDC_tableB_normalized.csv", encoding='latin1', on_bad_lines='skip')
  print(f"lines for A={len(df_a)} and B={len(df_b)}")

  #df_a_norm, df_b_norm = lib.canonicalize_with_llm(
  #         df_a=df_a,
  #         df_b=df_b,
  #         columns_to_canonicalize=["brand","title"],
  #         output_path_a=f"{BASE_PATH}WDC_tableA_normalized.csv",
  #         output_path_b=f"{BASE_PATH}WDC_tableB_normalized.csv",
  #         new_col_name="canonical_title_qwen",
  #         model_name="/models/Qwen3-32B"
  #)
  

  if 'id' in df_a.columns:
    df_a = df_a.rename(columns={'id': 'id1'})
  if 'id' in df_b.columns:
    df_b = df_b.rename(columns={'id': 'id2'})

  truth_df = pd.read_csv(f"{BASE_PATH}WDC_truth.csv")
  cross_model="cross-encoder/ms-marco-electra-base"


  ds="WDC-Products"
  id_a="id1"
  id_b="id2"

  cols=["brand","title"]
  metrics = []



  
  eval_df, blocking_time, recall, precision, f1 =  lib.evaluate_tantivy_blocking(
      df_a,
      df_b,
      truth_df,
      id_a,
      id_b,
      cols,
      cols,
      10,
      ds
  )

  eval_df.to_csv("WDC_products_results_bm25.csv", index=False)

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
  
  '''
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
  '''  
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
    text_columns_a = cols, # We only compare names here for higher precision!
    text_columns_b = cols,
    model_name = 'BAAI/bge-small-en-v1.5', # Blazing fast sentence transformer
    dataset_name = ds,
    top_k=10
  )

  metrics.append({
     'Method': 'Bi-Encoder Blocking',
     'Precision': precision,
     'Recall': recall,
     'F1-Score': f1,
     'time' : blocking_time
  })


  eval_df.to_csv("WDC_products_results_bienc.csv", index=False)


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

  ''' 
  eval_df, matching_time, recall, precision, f1 = lib.run_local_llm_evaluation(
       eval_df=eval_df,
       total_true_matches=len(truth_df),
       model_name="/models/Qwen3-32B",
       #max_workers=64
  )

  metrics.append({
        'Method': 'Bi-Encoder Local LLM  Matching',
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1,
        'time' : matching_time
  })
  '''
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
    text_columns_a=cols,             # Columns to embed from df_a
    text_columns_b=cols,     # Columns to combine and embed from df_b
    model_name="BAAI/bge-small-en-v1.5",
    fetch_k=40,                # Pull top 2 from BM25 and FAISS (kept small for mock data)
    final_k=10,                # Return the absolute top 2 fused results
    dataset_name=ds
  )

  metrics.append({
      'Method': 'Hybrid Blocking',
      'Precision': precision,
      'Recall': recall,
      'F1-Score': f1,
      'time' : blocking_time
  })



  eval_df.to_csv("WDC_products_results_hybrid.csv", index=False)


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
  '''
  eval_df, matching_time, recall, precision, f1 = lib.run_local_llm_evaluation(
       eval_df=eval_df,
       total_true_matches=len(truth_df),
       model_name="/models/Qwen3-32B",
       #max_workers=64
  )

  metrics.append({
        'Method': 'Hybrid Local LLM  Matching',
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1,
        'time' : matching_time
  })
  '''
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


  '''  

  eval_df, blocking_time, recall, precision, f1   =  lib.evaluate_bm25s_blocking(
      df_a,
      df_b,
      truth_df,
      id_a,
      id_b,
      ["canonical_title_qwen"],
      ["canonical_title_qwen"],
      10,
      ds
  )

  metrics.append({
        'Method': 'Canonical BM25 Blocking qwen',
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1,
        'time' : blocking_time
  })

  eval_df.to_csv("WDC_products_results_bm25_normal_qwen.csv", index=False)

  eval_df, matching_time, recall, precision, f1  = lib.run_cross_encoder_evaluation(eval_df,
                               model_name=cross_model,
                               total_true_matches=len(truth_df),
                               batch_size=36,
                               decision_threshold=0.5
  )

  metrics.append({
       'Method': 'BM25 Canonical Cross Matching qwen',
       'Precision': precision,
       'Recall': recall,
       'F1-Score': f1,
       'time' : matching_time
  })

  eval_df, matching_time, recall, precision, f1  = lib.run_colbert_evaluation(eval_df,
                                  total_true_matches=len(truth_df),
  )

  metrics.append({
        'Method': 'BM25 Canonical Colbert Matching qwen',
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1,
        'time' : matching_time
  })
 
  
  eval_df, blocking_time, recall, precision, f1   =  lib.evaluate_bm25s_blocking(
       df_a,
       df_b,
       truth_df,
       id_a,
       id_b,
       ["canonical_title_gemma"],
       ["canonical_title_gemma"],
       10,
       ds
  )

  metrics.append({
         'Method': 'Canonical BM25 Blocking gemma',
         'Precision': precision,
         'Recall': recall,
         'F1-Score': f1,
         'time' : blocking_time
  })

  eval_df.to_csv("WDC_products_results_bm25_normal_gemma.csv", index=False)
  eval_df, matching_time, recall, precision, f1  = lib.run_cross_encoder_evaluation(eval_df,
                                model_name=cross_model,
                                total_true_matches=len(truth_df),
                                batch_size=36,
                                decision_threshold=0.5
  )

  metrics.append({
        'Method': 'BM25 Canonical Cross Matching gemma',
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1,
        'time' : matching_time
  })

  eval_df, matching_time, recall, precision, f1  = lib.run_colbert_evaluation(eval_df,
                                   total_true_matches=len(truth_df),
  )

  metrics.append({
         'Method': 'BM25 Canonical Colbert Matching gemma',
         'Precision': precision,
         'Recall': recall,
         'F1-Score': f1,
         'time' : matching_time
  })
  '''



  results_df = pd.DataFrame(metrics)
  # 5. Export to CSV
  results_df.to_csv('WDC_products_large_metrics.csv', index=False)
  
if __name__ == "__main__":
    main()


