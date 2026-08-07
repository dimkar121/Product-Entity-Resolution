import numpy as np
import os
# 1. Stop JAX from instantly swallowing 75% of your VRAM
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
# 2. Stop TensorFlow from claiming all visible memory
os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'
#!pip install bm25s faiss-cpu Pystemmer jellyfish
import pandas as pd
import numpy as np
import time
import bm25s
import faiss
from sentence_transformers import SentenceTransformer, CrossEncoder, util
from tqdm.auto import tqdm  # Uses the clean, native Colab progress bar layout
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, pipeline, AutoTokenizer, AutoModelForSequenceClassification
import Stemmer
import re
#from google.colab import drive
#drive.mount('/content/drive')
import gc
import torch
import pandas as pd
import time
import jellyfish
from tqdm import tqdm
import unicodedata
import re

from bm25s.tokenization import Tokenizer  

# Enable tqdm's progress bar for Pandas .apply()
tqdm.pandas(desc="Calculating Jaro-Winkler Similarity")

def run_jaro_winkler_evaluation(eval_df, total_true_matches, decision_threshold=0.95):
    """
    Executes C-optimized Jaro-Winkler string similarity over candidate pairs.

    Args:
        eval_df (pd.DataFrame): Must contain canonicalized 'text_A', 'text_B', and 'is_actual_match'.
        total_true_matches (int): Total number of real-world matches in the dataset.
        decision_threshold (float): The Jaro-Winkler similarity threshold (0.0 to 1.0).

    Returns:
        pd.DataFrame: The original dataframe appended with 'jw_score' and 'jw_prediction'.
    """
    eval_df = eval_df.copy() # Prevent SettingWithCopyWarning

    total_pairs = len(eval_df)
    print(f"\nRunning Jaro-Winkler Inference on {total_pairs:,} canonical pairs...")
    start_time = time.time()

    # ----------------------------------------------------
    # Stage 1: CPU-Optimized Inference
    # ----------------------------------------------------
    # Jaro-Winkler returns a float between 0.0 (no similarity) and 1.0 (exact match)
    eval_df['jw_score'] = eval_df.progress_apply(
        lambda row: jellyfish.jaro_winkler_similarity(str(row['text_A']), str(row['text_B'])),
        axis=1
    )

    # Apply the deterministic threshold
    eval_df['jw_prediction'] = (eval_df['jw_score'] >= decision_threshold).astype(int)

    print(f"Inference complete in {time.time() - start_time:.2f} seconds.")

    # ----------------------------------------------------
    # Stage 2: Final Evaluation of the Cascade Pipeline
    # ----------------------------------------------------
    jw_positives = eval_df[eval_df['jw_prediction'] == 1]

    true_positives = eval_df[(eval_df['jw_prediction'] == 1) & (eval_df['is_actual_match'] == 1)].shape[0]
    false_positives = eval_df[(eval_df['jw_prediction'] == 1) & (eval_df['is_actual_match'] == 0)].shape[0]
    total_negatives = eval_df[eval_df['jw_prediction'] == 0].shape[0]
    true_negatives = eval_df[(eval_df['jw_prediction'] == 0) & (eval_df['is_actual_match'] == 0)].shape[0]

    final_precision = true_positives / len(jw_positives) if len(jw_positives) > 0 else 0
    final_recall = true_positives / total_true_matches if total_true_matches > 0 else 0
    final_f1 = 2 * (final_precision * final_recall) / (final_precision + final_recall) if (final_precision + final_recall) > 0 else 0

    # ----------------------------------------------------
    # Stage 3: Results Output
    # ----------------------------------------------------
    print("\n" + "="*20 + " FINAL CASCADE RESULTS " + "="*20)
    print(f"Total Database True Matches : {total_true_matches:,}")
    print(f"Total Candidates Evaluated  : {total_pairs:,}")
    print("="*63)
    print(f"Pipeline True Positives     : {true_positives:,}")
    print(f"Pipeline False Positives    : {false_positives:,}")
    print("="*63)
    print(f"Pipeline True Negatives     : {true_negatives:,}")
    print(f"Pipeline Total Negatives    : {total_negatives:,}")
    print("="*63)
    print(f"Final System Precision      : {final_precision * 100:.2f}%")
    print(f"Final System Recall         : {final_recall * 100:.2f}% (Capped by Blocking Recall)")
    print(f"Final System F1-Score       : {final_f1 * 100:.2f}%")
    print("="*63 + "\n")

    return eval_df


import re

def clean_query_text(text):
    if not isinstance(text, str):
        return ""
    # Keep ONLY letters, numbers, and spaces. Remove all punctuation and symbols.
    cleaned = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
    # Collapse multiple spaces into a single space
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    return cleaned



import json
import tantivy

def evaluate_tantivy_blocking(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    truth_df: pd.DataFrame,
    id_col_a: str,
    id_col_b: str,
    text_columns_a: list,
    text_columns_b: list,
    top_k: int = 5,
    dataset_name: str = "Dataset"
):
    print(f"\n{'='*50}")
    print(f"Executing Tantivy BM25 Blocking: {dataset_name} (Top-{top_k})")
    print(f"{'='*50}")

    start_time = time.time()

    # 1. Load Data with Pandas (limiting Dataset A to 20k rows to manage scope)
    #df_a = pd.read_csv(csv_path_a, on_bad_lines='skip')
    #df_b = pd.read_csv(csv_path_b, on_bad_lines='skip')
    

    # Standardize IDs
    df_a = df_a.rename(columns={id_col_a: 'id_A'}).copy()
    df_b = df_b.rename(columns={id_col_b: 'id_B'}).copy()
    truth_clean = truth_df.rename(columns={id_col_a: 'id_A', id_col_b: 'id_B'}).copy()

    df_a['id_A'] = df_a['id_A'].astype(str)
    df_b['id_B'] = df_b['id_B'].astype(str)
    truth_clean['id_A'] = truth_clean['id_A'].astype(str)
    truth_clean['id_B'] = truth_clean['id_B'].astype(str)

    # Combine text columns
    def combine_text(row, cols):
        return " ".join([str(row[c]).lower() if pd.notna(row[c]) else "" for c in cols])

    df_a['text_A'] = df_a.apply(lambda row: combine_text(row, text_columns_a), axis=1)
    df_b['text_B'] = df_b.apply(lambda row: combine_text(row, text_columns_b), axis=1)

    print(f"Loaded {len(df_a):,} rows from A and {len(df_b):,} rows from B in {time.time() - start_time:.2f} seconds.")

    # 2. Build Tantivy Inverted Index on Dataset B
    print("Building Tantivy Inverted Index on Dataset B...")
    start_time = time.time()

    schema_builder = tantivy.SchemaBuilder()
    schema_builder.add_text_field("id_B", stored=True)
    schema_builder.add_text_field("text_B", stored=True)
    schema = schema_builder.build()

    # Create in-memory index with a generous memory arena for the writer
    index = tantivy.Index(schema)
    writer = index.writer(heap_size=100_000_000)

    for _, row in df_b.iterrows():
        doc = tantivy.Document()
        doc.add_text("id_B", row['id_B'])
        doc.add_text("text_B", row['text_B'])
        writer.add_document(doc)

    writer.commit()
    print(f"Tantivy Index built in {time.time() - start_time:.2f} seconds.")
    index.reload()
    # 3. Batch Query Execution against Dataset A
    print(f"Executing Tantivy BM25 queries for Dataset A...")
    start_time = time.time()

    searcher = index.searcher()
    candidates = []
    ee=0
    for _, row in df_a.iterrows():
        id_a = row['id_A']
        raw_text_a = row['text_A']
        #print(f"Query: {id_a} {text_a}")a
        text_a = clean_query_text(raw_text_a)
        
        if not text_a:
            continue 
         
        try:
            # Parse text_A as a query string against the 'text_B' index field
            query = index.parse_query(text_a, ["text_B"])
            top_docs = searcher.search(query, top_k).hits

            #print(top_docs)           
            for score, doc_address in top_docs:
                retrieved_doc = searcher.doc(doc_address)
                #print(retrieved_doc)              
                id_b = retrieved_doc.get_first("id_B")
                text_b = retrieved_doc.get_first("text_B")           

                #doc_dict = json.loads(retrieved_doc.to_json())
                #print(doc_dict)
                # Extract fields safely from Tantivy's schema layout
                #id_b = doc_dict.get("id_B", [""])[0]
                #text_b = doc_dict.get("text_B", [""])[0]
                #print(" ----- ",id_b, text_b)
                candidates.append({
                    'id_A': id_a,
                    'id_B': id_b,
                    'text_A': text_a,
                    'text_B': text_b,
                    'bm25_score': score
                })
        except Exception as e:
            # Print the exact error message and the query string that caused it
            print(f"Query Error for text '{text_a}': {e}")
            ee+=1
            # Skip malformed/unparseable special character query strings gracefully            
            continue

    candidates_df = pd.DataFrame(candidates)
    blocking_time = time.time() - start_time
    print(f"Queries completed in {blocking_time:.2f} seconds. Exceptions={ee}")

    # 4. Evaluation Metrics
    total_possible = len(df_a) * len(df_b)
    total_candidates = len(candidates_df)
    reduction = 1 - (total_candidates / total_possible) if total_possible > 0 else 0

    print("\n--- Blocking Results ---")
    print(f"Search Space Reduced From: {total_possible:,} pairs")
    print(f"Candidate Pairs Generated: {total_candidates:,} pairs")
    print(f"Reduction Ratio:           {reduction * 100:.4f}%\n")

    truth_clean['is_actual_match'] = 1
    if not candidates_df.empty:
        eval_df = candidates_df.merge(
            truth_clean[['id_A', 'id_B', 'is_actual_match']], 
            on=['id_A', 'id_B'], 
            how='left'
        )
        eval_df['is_actual_match'] = eval_df['is_actual_match'].fillna(0)
    else:
        eval_df = pd.DataFrame(columns=['id_A', 'id_B', 'text_A', 'text_B', 'bm25_score', 'is_actual_match'])

    true_matches_found = eval_df['is_actual_match'].sum() if not eval_df.empty else 0
    
    # Restrict true matches to only the subset of Dataset A IDs actually queried
    loaded_ids_a = set(df_a['id_A'])
    sub_truth = truth_clean[truth_clean['id_A'].isin(loaded_ids_a)]
    total_true_matches = len(sub_truth)

    recall = true_matches_found / total_true_matches if total_true_matches > 0 else 0
    precision = true_matches_found / total_candidates if total_candidates > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

    print(f"Total True Matches in Truth File: {total_true_matches:,}")
    print(f"True Matches Captured by Blocker: {true_matches_found:,}")
    print(f"Blocking Recall:                  {recall * 100:.2f}%")
    print(f"Blocking Precision:               {precision * 100:.2f}%")
    print(f"Blocking F1-Score:                {f1_score * 100:.2f}%")
    print(f"{'='*50}\n")

    return eval_df, blocking_time, recall, precision, f1_score




import duckdb

def evaluate_duckdb_blocking(
    csv_path_a: str,
    csv_path_b: str,
    truth_df: pd.DataFrame,
    id_col_a: str,
    id_col_b: str,
    text_columns_a: list,
    text_columns_b: list,
    top_k: int = 5,
    dataset_name: str = "Dataset",
    stem: str = "english"
):
    print(f"\n{'='*50}")
    print(f"Executing DuckDB FTS (BM25) Blocking: {dataset_name} (Top-{top_k})")
    print(f"{'='*50}")

    con = duckdb.connect(database=':memory:')
    con.execute("INSTALL fts; LOAD fts;")
    
    # Configure generous memory and temp directory settings
    con.execute("SET memory_limit='16GB';")
    con.execute("SET temp_directory='/tmp/duckdb_temp';")
    con.execute("PRAGMA max_temp_directory_size='120GiB';")

    start_time = time.time()

    # Quote column names using double quotes to prevent syntax/binder issues
    concat_a = " || ' ' || ".join([f"COALESCE(CAST(\"{c}\" AS VARCHAR), '')" for c in text_columns_a])
    concat_b = " || ' ' || ".join([f"COALESCE(CAST(\"{c}\" AS VARCHAR), '')" for c in text_columns_b])

    # Load CSVs directly with error handling for messy web quotes
    con.execute(f"""
        CREATE TEMP TABLE tbl_a AS 
        SELECT 
            ROW_NUMBER() OVER () as row_idx,
            CAST(\"{id_col_a}\" AS VARCHAR) AS id_A,
            LOWER(TRIM({concat_a})) AS text_A
        FROM read_csv_auto('{csv_path_a}', strict_mode=false, ignore_errors=true) ;
    """)

    con.execute(f"""
        CREATE TEMP TABLE tbl_b AS 
        SELECT 
            CAST(\"{id_col_b}\" AS VARCHAR) AS id_B,
            LOWER(TRIM({concat_b})) AS text_B
        FROM read_csv_auto('{csv_path_b}', strict_mode=false, ignore_errors=true) ;
    """)

    truth_clean = truth_df.rename(columns={id_col_a: 'id_A', id_col_b: 'id_B'}).copy()
    truth_clean['id1'] = truth_clean['id1'].astype(str)
    truth_clean['id2'] = truth_clean['id2'].astype(str)
    con.register('truth_table', truth_clean)

    print(f"Data loaded into DuckDB in {time.time() - start_time:.2f} seconds.")

    print(f"Building DuckDB FTS BM25 Index on Dataset B...")
    start_time = time.time()
    
    con.execute(f"""
        PRAGMA create_fts_index('tbl_b', 'id_B', 'text_B', 
            stemmer='{stem}', 
            stopwords='english', 
            overwrite=1
        );
    """)
    print(f"FTS Index built in {time.time() - start_time:.2f} seconds.")

    print(f"Executing chunked vectorized FTS queries for Dataset A...")
    start_time = time.time()

    total_a = con.execute("SELECT COUNT(*) FROM tbl_a;").fetchone()[0]
    chunk_size = 5000
    all_candidates = []

    # Process Dataset A in chunks to prevent memory/temp space exhaustion
    for offset in range(0, total_a, chunk_size):
        chunk_query = f"""
            WITH chunk_a AS (
                SELECT id_A, text_A 
                FROM tbl_a 
                ORDER BY row_idx
                LIMIT {chunk_size} OFFSET {offset}
            ),
            scored_matches AS (
                SELECT 
                    a.id_A,
                    m.id_B,
                    a.text_A,
                    m.text_B,
                    m.score AS bm25_score
                FROM chunk_a AS a,
                LATERAL (
                    SELECT 
                        b.id_B, 
                        b.text_B, 
                        fts_main_tbl_b.match_bm25(b.id_B, a.text_A) AS score
                    FROM tbl_b AS b
                    WHERE a.text_A IS NOT NULL AND TRIM(a.text_A) != ''
                ) AS m
                WHERE m.score IS NOT NULL AND m.score > 0
                QUALIFY ROW_NUMBER() OVER (PARTITION BY a.id_A ORDER BY m.score DESC) <= {top_k}
            )
            SELECT id_A, id_B, text_A, text_B, bm25_score FROM scored_matches;
        """
        chunk_df = con.execute(chunk_query).fetchdf()
        if not chunk_df.empty:
            all_candidates.append(chunk_df)

    if all_candidates:
        candidates_df = pd.concat(all_candidates, ignore_index=True)
    else:
        candidates_df = pd.DataFrame(columns=['id_A', 'id_B', 'text_A', 'text_B', 'bm25_score'])

    blocking_time = time.time() - start_time
    print(f"Queries completed in {blocking_time:.2f} seconds.")

    total_b = con.execute("SELECT COUNT(*) FROM tbl_b;").fetchone()[0]
    total_possible = total_a * total_b
    total_candidates = len(candidates_df)
    reduction = 1 - (total_candidates / total_possible) if total_possible > 0 else 0

    print("\n--- Blocking Results ---")
    print(f"Search Space Reduced From: {total_possible:,} pairs")
    print(f"Candidate Pairs Generated: {total_candidates:,} pairs")
    print(f"Reduction Ratio:           {reduction * 100:.4f}%\n")

    truth_clean['is_actual_match'] = 1
    eval_df = candidates_df.merge(
        truth_clean[['id_A', 'id_B', 'is_actual_match']], 
        on=['id_A', 'id_B'], 
        how='left'
    )
    eval_df['is_actual_match'] = eval_df['is_actual_match'].fillna(0)

    true_matches_found = eval_df['is_actual_match'].sum()
    total_true_matches = len(truth_clean)

    recall = true_matches_found / total_true_matches if total_true_matches > 0 else 0
    precision = true_matches_found / total_candidates if total_candidates > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

    print(f"Total True Matches in Truth File: {total_true_matches:,}")
    print(f"True Matches Captured by Blocker: {true_matches_found:,}")
    print(f"Blocking Recall:                  {recall * 100:.2f}%")
    print(f"Blocking Precision:               {precision * 100:.2f}%")
    print(f"Blocking F1-Score:                {f1_score * 100:.2f}%")
    print(f"{'='*50}\n")

    con.close()

    return eval_df, blocking_time, recall, precision, f1_score











def evaluate_bm25s_blocking(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    truth_df: pd.DataFrame,
    id_col_a: str,
    id_col_b: str,
    text_columns_a: list,
    text_columns_b: list,
    top_k: int = 5,
    dataset_name: str = "Dataset",
    stem="english"
):
    print(f"\n{'='*50}")
    print(f"Executing Fast BM25s Blocking: {dataset_name} (Top-{top_k})")
    print(f"{'='*50}")

    # 1. Standardize IDs
    df_a = df_a.rename(columns={id_col_a: 'id_A'}).copy()
    df_b = df_b.rename(columns={id_col_b: 'id_B'}).copy()
    truth_df = truth_df.rename(columns={id_col_a: 'id_A', id_col_b: 'id_B'}).copy()

    # 2. Combine Text Columns
    def combine_text(row, cols):
        return " ".join([str(row[c].lower()) if pd.notna(row[c]) else "" for c in cols])


    df_a['text_A'] = df_a.apply(lambda row: combine_text(row, text_columns_a), axis=1)
    df_b['text_B'] = df_b.apply(lambda row: combine_text(row, text_columns_b), axis=1)



    # 3. Tokenization (Using bm25s built-in fast tokenizer)
    print("Tokenizing texts...")
    stemmer = Stemmer.Stemmer(stem)
    start_time = time.time()

    tokenizer = Tokenizer(stemmer)

    # 3. Tokenize the corpus (Product B)
    # The tokenizer builds its vocabulary dictionary here
    corpus_tokens = tokenizer.tokenize(df_b['text_B'].tolist(), show_progress=False)
    #print(corpus_tokens)

    #corpus_tokens = bm25s.tokenize(df_b['text_B'].tolist() ,   stemmer=stemmer, show_progress=False)
    #print(corpus_tokens)
    #query_tokens = bm25s.tokenize(df_a['text_A'].tolist()  , stemmer=stemmer, show_progress=False)
    #print(f"Tokenization finished in {time.time() - start_time:.2f} seconds.")

    # 4. Build the BM25s Index
    print(f"Building BM25s Index on Dataset B ({len(df_b):,} records)...")
    start_time = time.time()
    retriever = bm25s.BM25()
    retriever.index(corpus_tokens)
    print(f"Index built in {time.time() - start_time:.2f} seconds.")

    # 5. Execute Vectorized Batch Queries (The massive speedup)
    print(f"Executing batch queries for Dataset A ({len(df_a):,} records)...")
    
    query_tokens = tokenizer.tokenize(df_a['text_A'].tolist(), show_progress=False)

    #query_tokens = bm25s.tokenize(df_a['text_A'].tolist(),  stemmer=stemmer,   vocab=corpus_tokens.vocab,  show_progress=False )
     
    # results is an array of indices shape: (num_queries, top_k)
    # scores is an array of floats shape: (num_queries, top_k)
    results, scores = retriever.retrieve(query_tokens, k=top_k)
    blocking_time = time.time() - start_time
    print(f"Queries completed in {blocking_time:.2f} seconds.")

    # 6. Fast Matrix Unrolling to Candidate Pairs
    print("Formatting Candidate Pairs...")
    query_ids = df_a['id_A'].values
    query_texts = df_a['text_A'].values  # Extract text_A
    target_ids = df_b['id_B'].values
    target_texts = df_b['text_B'].values # Extract text_B

    # Repeat query IDs to match the shape of the results matrix
    q_ids_expanded = np.repeat(query_ids, top_k)
    q_texts_expanded = np.repeat(query_texts, top_k)     # Repeat text_A
    # Map the resulting indices back to the actual Dataset B IDs
    flat_indices = results.flatten()
    t_ids_expanded = target_ids[flat_indices]
    t_texts_expanded = target_texts[flat_indices]        # Map text_B
    scores_expanded = scores.flatten()

    # Filter out pairs that have a score of 0 (no words in common)
    valid_mask = scores_expanded > 0

    candidates_df = pd.DataFrame({
        'id_A': q_ids_expanded[valid_mask],
        'id_B': t_ids_expanded[valid_mask],
        'text_A': q_texts_expanded[valid_mask],
        'text_B': t_texts_expanded[valid_mask],
        'bm25_score': scores_expanded[valid_mask]
    })

    # 7. Evaluate Performance
    print("\n--- Blocking Results ---")
    total_possible = len(df_a) * len(df_b)
    total_candidates = len(candidates_df)
    reduction = 1 - (total_candidates / total_possible) if total_possible > 0 else 0

    print(f"Search Space Reduced From: {total_possible:,} pairs")
    print(f"Candidate Pairs Generated: {total_candidates:,} pairs")
    print(f"Reduction Ratio:           {reduction * 100:.4f}%\n")

    #truth_df['is_actual_match'] = True
    truth_df['is_actual_match'] = 1
    eval_df = candidates_df.merge(truth_df[['id_A', 'id_B', 'is_actual_match']], on=['id_A', 'id_B'], how='left')
    eval_df['is_actual_match'] = eval_df['is_actual_match'].fillna(0)

    true_matches_found = eval_df['is_actual_match'].sum()
    total_true_matches = len(truth_df)

    recall = true_matches_found / total_true_matches if total_true_matches > 0 else 0
    precision = true_matches_found / total_candidates if total_candidates > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

    print(f"Total True Matches in Truth File: {total_true_matches:,}")
    print(f"True Matches Captured by Blocker: {true_matches_found:,}")
    print(f"Blocking Recall:                  {recall * 100:.2f}%")
    print(f"Blocking Precision:               {precision * 100:.2f}%")
    print(f"Blocking F1-Score:                {f1_score * 100:.2f}%")
    print(f"{'='*50}\n")

    metrics = {
        'total_possible': total_possible,
        'candidates_generated': total_candidates,
        'reduction_ratio': reduction,
        'recall': recall,
        'precision': precision,
        'f1_score': f1_score
    }
    
    return  eval_df, blocking_time, recall, precision, f1_score 


def run_cross_encoder_evaluation(eval_df, model_name,  total_true_matches, batch_size=36, decision_threshold=0.5):
    """
    Executes Cross-Encoder inference over candidate pairs and calculates final cascade metrics.

    Args:
        eval_df (pd.DataFrame): Must contain 'text_A', 'text_B', and 'is_actual_match'.
        model: The initialized Cross-Encoder model.
        tokenizer: The corresponding tokenizer.
        total_true_matches (int): The total number of true matches in the entire dataset (for absolute recall).
        batch_size (int): Batch size for inference.
        decision_threshold (float): The probability threshold to classify a match.

    Returns:
        pd.DataFrame: The original dataframe appended with 'ce_probability' and 'ce_prediction'.
    """

    #model_name = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    #model_id = "cross-encoder/nli-deberta-v3-base"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        torch_dtype=torch.float16
    ).to("cuda")
    model.eval()
    predictions = []
    probabilities = []

    total_pairs = len(eval_df)
    print(f"\nRunning Cross-Encoder Inference on {total_pairs:,} candidate pairs...")
    start_time = time.time()

    # ----------------------------------------------------
    # Stage 1: Batched Inference
    # ----------------------------------------------------
    for start_idx in tqdm(range(0, total_pairs, batch_size), desc="Processing Batches"):
        batch_df = eval_df.iloc[start_idx:start_idx + batch_size]

        texts_A = batch_df['text_A'].tolist()
        texts_B = batch_df['text_B'].tolist()

        encoded_inputs = tokenizer(
            texts_A,
            texts_B,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        ).to("cuda")

        with torch.no_grad():
            outputs = model(**encoded_inputs)

            if model.config.num_labels == 1:
                batch_probs = torch.sigmoid(outputs.logits).squeeze(-1).tolist()
            else:
                batch_probs = torch.softmax(outputs.logits, dim=1)[:, 1].tolist()

            if isinstance(batch_probs, float):
                batch_probs = [batch_probs]

        for prob in batch_probs:
            probabilities.append(prob)
            if prob >= decision_threshold:
                predictions.append(1)
            else:
                predictions.append(0)

        del encoded_inputs
        del outputs
        gc.collect()
        torch.cuda.empty_cache() 

    matching_time = time.time() - start_time
    print(f"Inference complete in {matching_time:.2f} seconds.")

    # Append results to the DataFrame
    eval_df = eval_df.copy() # Avoid SettingWithCopyWarning
    eval_df['ce_probability'] = probabilities
    eval_df['ce_prediction'] = predictions

    # ----------------------------------------------------
    # Stage 2: Final Evaluation of the Cascade Pipeline
    # ----------------------------------------------------
    ce_positives = eval_df[eval_df['ce_prediction'] == 1]

    true_positives = eval_df[(eval_df['ce_prediction'] == 1) & (eval_df['is_actual_match'] == 1)].shape[0]
    false_positives = eval_df[(eval_df['ce_prediction'] == 1) & (eval_df['is_actual_match'] == 0)].shape[0]
    total_negatives = eval_df[eval_df['ce_prediction'] == 0].shape[0]
    true_negatives = eval_df[(eval_df['ce_prediction'] == 0) & (eval_df['is_actual_match'] == 0)].shape[0]

    final_precision = true_positives / len(ce_positives) if len(ce_positives) > 0 else 0
    final_recall = true_positives / total_true_matches if total_true_matches > 0 else 0
    final_f1 = 2 * (final_precision * final_recall) / (final_precision + final_recall) if (final_precision + final_recall) > 0 else 0

    # ----------------------------------------------------
    # Stage 3: Results Output
    # ----------------------------------------------------
    print("\n" + "="*20 + " FINAL CASCADE RESULTS " + "="*20)
    print(f"Total Database True Matches : {total_true_matches:,}")
    print(f"Total Candidates Evaluated  : {total_pairs:,}")
    print("="*63)
    print(f"Pipeline True Positives     : {true_positives:,}")
    print(f"Pipeline False Positives    : {false_positives:,}")
    print("="*63)
    print(f"Pipeline True Negatives     : {true_negatives:,}")
    print(f"Pipeline Total Negatives    : {total_negatives:,}")
    print("="*63)
    print(f"Final System Precision      : {final_precision * 100:.2f}%")
    print(f"Final System Recall         : {final_recall * 100:.2f}% (Capped by Blocking Recall)")
    print(f"Final System F1-Score       : {final_f1 * 100:.2f}%")
    print("="*63 + "\n")

    return eval_df, matching_time, final_recall, final_precision,  final_f1



def evaluate_biencoder_scoring(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    truth_df: pd.DataFrame,
    id_col_a: str,
    id_col_b: str,
    text_columns_a: list,
    text_columns_b: list,
    # 'all-MiniLM-L6-v2' is the gold standard lightweight Bi-Encoder
    model_name: str = 'BAAI/bge-small-en-v1.5',
    #semantic_weight: float = 0.5, # 50% AI / 50% Lexical
    dataset_name: str = "Dataset",
    top_k=5
):
    print(f"\n{'='*50}")
    print(f"Executing Bi-Encoder Ensemble Scoring: {dataset_name}")
    print(f"Model: {model_name}")
    #print(f"Weight: {semantic_weight*100:.0f}% Semantic | {(1-semantic_weight)*100:.0f}% Lexical")
    print(f"{'='*50}")
    start_time = time.time()


    df_a = df_a.rename(columns={id_col_a: 'id_A'}).copy()
    df_b = df_b.rename(columns={id_col_b: 'id_B'}).copy()
    truth_df = truth_df.rename(columns={id_col_a: 'id_A', id_col_b: 'id_B'}).copy()

    # 2. Combine Text Columns
    def combine_text(row, cols):
        return " ".join([str(row[c]) if pd.notna(row[c]) else "" for c in cols])

    df_a['text_A'] = df_a.apply(lambda row: combine_text(row, text_columns_a), axis=1)
    df_b['text_B'] = df_b.apply(lambda row: combine_text(row, text_columns_b), axis=1)

    # Extract the actual ID columns from your dataframes as arrays for fast lookups
    ids_a = df_a['id_A'].values
    ids_b = df_b['id_B'].values

    # 3. Calculate Semantic Score (Bi-Encoder)
    print("Running Bi-Encoder (Generating Vectors)...")
    model = SentenceTransformer(model_name)

    embeddings_a = model.encode(df_a['text_A'].tolist(), show_progress_bar=True)
    embeddings_b = model.encode(df_b['text_B'].tolist(), show_progress_bar=True)

    faiss.normalize_L2(embeddings_a )
    faiss.normalize_L2(embeddings_b )

    # 3. Define index parameters
    dimension = embeddings_b.shape[1] # The size of your embeddings (e.g., 384 or 768)
    M = 32                        # The number of spatial neighbors per node. 32 is a good default.

    # 4. Initialize the HNSW index using Inner Product
    index = faiss.IndexHNSWFlat(dimension, M, faiss.METRIC_INNER_PRODUCT)

    # 5. Add embeddings_b (your database) to the index
    print(f"Adding {embeddings_b.shape[0]} vectors to the HNSW index...")
    index.add(embeddings_b)

    # 6. Query the index with embeddings_a
    k = top_k # Number of top results you want to retrieve per query

    # Optional: Tweak search parameters (Higher = more accurate search, slower query. Must be >= k)
    index.hnsw.efSearch = 64

    print("Searching the index...")
    # distances will be cosine similarity scores (closer to 1.0 is better)
    # indices will be the row numbers corresponding to df_b
    texts_a = df_a['text_A'].values
    texts_b = df_b['text_B'].values
    distances, indices = index.search(embeddings_a, k)
    results_list = []
    # 2. Iterate through the FAISS queries
    # distances and indices are the arrays returned by index.search()
    for i, (row_distances, row_indices) in enumerate(zip(distances, indices)):
      # Get the true ID of the record from df_a that we just queried
      actual_id_A = ids_a[i]
      actual_text_A = texts_a[i]
      # Iterate through the top K results for this specific query
      for dist, idx in zip(row_distances, row_indices):
        # FAISS returns -1 if it somehow can't find enough neighbors
        if idx == -1:
            continue

        # Get the true ID of the retrieved record from df_b
        actual_id_B = ids_b[idx]
        actual_text_B = texts_b[idx]

        # 3. Apply the threshold to create the binary prediction
        #is_match = 1 if dist >= 0.45 else 0

        results_list.append({
            'id_A': actual_id_A,
            'id_B': actual_id_B,
            'text_A': actual_text_A,  # Add text_A to the dictionary
            'text_B': actual_text_B,  # Add text_B to the dictionary
            'score': dist,
            #'final_prediction': is_match
        })

    # 4. Build the dataframe
    scoring_df = pd.DataFrame(results_list)
    blocking_time = time.time() - start_time
    print(f"Scoring completed in {blocking_time:.2f} seconds.")

    truth_df['is_actual_match'] = 1
    eval_df = scoring_df.merge(truth_df[['id_A', 'id_B', 'is_actual_match']], on=['id_A', 'id_B'], how='left')
    eval_df['is_actual_match'] = eval_df['is_actual_match'].fillna(0)
    total_candidates = len(scoring_df)


    # Calculate metrics
    #true_positives = len(eval_df[(eval_df['final_prediction'] == 1) & (eval_df['is_actual_match'] == 1)])
    #false_positives = len(eval_df[(eval_df['final_prediction'] == 1) & (eval_df['is_actual_match'] == 0)])

    # IMPORTANT: End-to-End recall must be measured against the ORIGINAL truth dataframe,
    # not just what survived the BM25 blocker!
    total_true_matches = len(truth_df)
    true_matches_found = eval_df['is_actual_match'].sum()
    #true_matches_found = true_positives + false_positives

    recall = true_matches_found / total_true_matches if total_true_matches > 0 else 0
    precision = true_matches_found / total_candidates if total_candidates > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

    print(f"Total True Matches in Truth File: {total_true_matches:,}")
    print(f"True Matches Captured by Blocker: {true_matches_found:,}")
    print(f"Blocking Recall:                  {recall * 100:.2f}%")
    print(f"Blocking Precision:               {precision * 100:.2f}%")
    print(f"Blocking F1-Score:                {f1_score * 100:.2f}%")
    print(f"{'='*50}\n")


    return eval_df, blocking_time, recall, precision, f1_score



def evaluate_hybrid_pipeline(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    truth_df: pd.DataFrame,
    id_col_a: str,
    id_col_b: str,
    text_columns_a: list,
    text_columns_b: list,
    model_name: str = 'all-MiniLM-L6-v2',
    fetch_k: int = 50,  # How many to pull from each model for fusion
    final_k: int = 5,   # How many final fused candidates to evaluate
    rrf_k: int = 60,    # Smoothing constant for RRF
    dataset_name: str = "Dataset"
):
    print(f"\n{'='*60}")
    print(f"Executing Hybrid Retrieval & Fusion: {dataset_name}")
    print(f"Over-fetching top-{fetch_k} -> Fusing -> Returning top-{final_k}")
    print(f"{'='*60}")
    total_start_time = time.time()

    # 1. Standardize IDs & Setup
    df_a = df_a.rename(columns={id_col_a: 'id_A'}).copy()
    df_b = df_b.rename(columns={id_col_b: 'id_B'}).copy()
    truth_df = truth_df.rename(columns={id_col_a: 'id_A', id_col_b: 'id_B'}).copy()

    # Fast ID lookups
    ids_a = df_a['id_A'].values
    ids_b = df_b['id_B'].values

    # 2. Combine Text Columns
    def combine_text(row, cols):
        return " ".join([str(row[c]) if pd.notna(row[c]) else "" for c in cols])

    print("Combining text columns...")
    df_a['text_A'] = df_a.apply(lambda row: combine_text(row, text_columns_a), axis=1)
    df_b['text_B'] = df_b.apply(lambda row: combine_text(row, text_columns_b), axis=1)

    texts_a = df_a['text_A'].values
    texts_b = df_b['text_B'].values
    # =================================================================
    # PHASE 1: LEXICAL RETRIEVAL (BM25s)
    # =================================================================
    print(f"\n--- Phase 1: BM25s Lexical Search ---")
    start_time = time.time()
    corpus_tokens = bm25s.tokenize(df_b['text_B'].tolist(), show_progress=False)
    query_tokens = bm25s.tokenize(df_a['text_A'].tolist(), show_progress=False)

    retriever = bm25s.BM25()
    retriever.index(corpus_tokens)

    # Retrieve fetch_k results (we get both the indices AND the raw scores)
    bm25_results, bm25_scores = retriever.retrieve(query_tokens, k=fetch_k)
    print(f"BM25 Search completed in {time.time() - start_time:.2f} seconds.")

    # =================================================================
    # PHASE 2: SEMANTIC RETRIEVAL (Bi-Encoder + FAISS)
    # =================================================================
    print(f"\n--- Phase 2: Bi-Encoder Semantic Search ---")
    start_time = time.time()
    model = SentenceTransformer(model_name)

    embeddings_a = model.encode(df_a['text_A'].tolist(), batch_size=32, show_progress_bar=False)
    embeddings_b = model.encode(df_b['text_B'].tolist(), batch_size=32, show_progress_bar=False)

    faiss.normalize_L2(embeddings_a)
    faiss.normalize_L2(embeddings_b)

    dimension = embeddings_b.shape[1]
    index = faiss.IndexHNSWFlat(dimension, 32, faiss.METRIC_INNER_PRODUCT)
    index.add(embeddings_b)

    # Retrieve fetch_k results (we get both the distances/scores AND the indices)
    faiss_distances, faiss_indices = index.search(embeddings_a, fetch_k)
    print(f"Semantic Search completed in {time.time() - start_time:.2f} seconds.")

    # =================================================================
    # PHASE 3: RECIPROCAL RANK FUSION (RRF) & SCORE TRACKING
    # =================================================================
    print(f"\n--- Phase 3: Fusing Results (RRF) ---")
    start_time = time.time()
    fused_results_list = []

    # Iterate through every query
    for i, actual_id_A in enumerate(ids_a):
        rrf_scores = {}
        actual_text_A = texts_a[i]
        # Track raw scores locally for this specific query
        raw_bm25_tracker = {}
        raw_faiss_tracker = {}
        text_b_tracker = {}
        # 1. Add BM25 ranks and scores to our trackers
        # We zip the results with the scores so they stay aligned
        for rank, (target_idx, raw_score) in enumerate(zip(bm25_results[i], bm25_scores[i]), start=1):
            if target_idx < len(ids_b): # Safety check
                actual_id_B = ids_b[target_idx]
                text_b_tracker[actual_id_B] = texts_b[target_idx]
                rrf_scores[actual_id_B] = rrf_scores.get(actual_id_B, 0.0) + 1.0 / (rrf_k + rank)
                raw_bm25_tracker[actual_id_B] = float(raw_score)

        # 2. Add FAISS ranks and scores to our trackers
        for rank, (target_idx, raw_score) in enumerate(zip(faiss_indices[i], faiss_distances[i]), start=1):
            if target_idx != -1: # FAISS returns -1 for empty neighbors
                actual_id_B = ids_b[target_idx]
                text_b_tracker[actual_id_B] = texts_b[target_idx]
                rrf_scores[actual_id_B] = rrf_scores.get(actual_id_B, 0.0) + 1.0 / (rrf_k + rank)
                raw_faiss_tracker[actual_id_B] = float(raw_score)

        # 3. Sort by fused score and slice the top final_k
        sorted_candidates = sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)[:final_k]

        # 4. Append to final list with all three scores included
        for final_rank, (actual_id_B, score) in enumerate(sorted_candidates, start=1):
            final_text_B = text_b_tracker[actual_id_B]
            fused_results_list.append({
                'id_A': actual_id_A,
                'id_B': actual_id_B,
                'rrf_score': score,
                'fused_rank': final_rank,
                'text_A': actual_text_A,
                'text_B': final_text_B,
                # .get() safely returns 0.0 if the model completely missed this candidate
                'BM25 score': raw_bm25_tracker.get(actual_id_B, 0.0),
                'Inner product score': raw_faiss_tracker.get(actual_id_B, 0.0)
            })

    fused_df = pd.DataFrame(fused_results_list)
    blocking_time = time.time() - start_time
    print(f"Fusion completed in {blocking_time:.2f} seconds.")

    # =================================================================
    # PHASE 4: EVALUATION
    # =================================================================
    truth_df['is_actual_match'] = 1
    eval_df = fused_df.merge(truth_df[['id_A', 'id_B', 'is_actual_match']], on=['id_A', 'id_B'], how='left')
    eval_df['is_actual_match'] = eval_df['is_actual_match'].fillna(0)

    total_candidates = len(eval_df)
    total_true_matches = len(truth_df)
    true_matches_found = eval_df['is_actual_match'].sum()

    recall = true_matches_found / total_true_matches if total_true_matches > 0 else 0
    precision = true_matches_found / total_candidates if total_candidates > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

    print("\n" + "="*60)
    print("HYBRID PIPELINE RESULTS")
    print("="*60)
    print(f"Total True Matches in Truth File: {total_true_matches:,}")
    print(f"True Matches Captured by Hybrid:  {int(true_matches_found):,}")
    print("-" * 30)
    print(f"Hybrid Recall:                    {recall * 100:.2f}%")
    print(f"Hybrid Precision:                 {precision * 100:.2f}%")
    print(f"Hybrid F1-Score:                  {f1_score * 100:.2f}%")
    print(f"Total Execution Time:             {time.time() - total_start_time:.2f} seconds")
    print("="*60 + "\n")

    return eval_df, blocking_time, recall, precision, f1_score




def evaluate_custom_model(
    test_set_df: pd.DataFrame,
    model_name: str,
    precision_threshold: float = 0.50
):
    print(f"\n{'='*60}")
    print(f"Executing Custom Cross-Encoder Evaluation")
    print(f"Model: {model_name}")
    print(f"Applying strict Precision Threshold: >= {precision_threshold}")
    print(f"{'='*60}")

    gc.collect()
    torch.cuda.empty_cache()
    print("GPU Memory Cleared! Safe to load the Cross-Encoder.")

    start_time = time.time()

    # 1. Load the model
    print("Loading custom model...")
    cross_encoder = CrossEncoder(model_name, max_length=512)

    # 2. Format inputs for the Cross-Encoder
    # (test_set_df already has text_A and text_B from the master split!)
    print(f"Scoring {len(test_set_df):,} test candidate pairs...")
    sentence_pairs = test_set_df[['text_A', 'text_B']].values.tolist()

    # 3. Predict the scores
    # Because our custom model used num_labels=1, it natively outputs a 1D array.
    # We don't need slicing or softmax here!
    cross_scores = cross_encoder.predict(sentence_pairs, batch_size=16, show_progress_bar=True)

    # We make a copy to avoid SettingWithCopy warnings
    scored_df = test_set_df.copy()
    scored_df['cross_encoder_score'] = cross_scores

    # 4. Enforce Perfect Precision via Thresholding
    scored_df['final_prediction'] = (scored_df['cross_encoder_score'] >= precision_threshold).astype(int)

    # Filter down to ONLY the confident matches
    final_confident_matches = scored_df[scored_df['final_prediction'] == 1].copy()

    # Sort them so the absolute best matches are at the top
    final_confident_matches = final_confident_matches.sort_values(
        by=['id_A', 'cross_encoder_score'],
        ascending=[True, False]
    )

    print(f"Re-ranking completed in {time.time() - start_time:.2f} seconds.")

    # ==========================================
    # 5. EVALUATE FINAL METRICS
    # ==========================================
    total_true_matches_in_universe = test_set_df['is_actual_match'].sum()

    true_positives = len(final_confident_matches[final_confident_matches['is_actual_match'] == 1])
    false_positives = len(final_confident_matches[final_confident_matches['is_actual_match'] == 0])
    total_predicted = true_positives + false_positives

    final_recall = true_positives / total_true_matches_in_universe if total_true_matches_in_universe > 0 else 0
    final_precision = true_positives / total_predicted if total_predicted > 0 else 0
    final_f1 = 2 * (final_precision * final_recall) / (final_precision + final_recall) if (final_precision + final_recall) > 0 else 0

    print("\n--- Final Test Set Results (Global Threshold) ---")
    print(f"Total True Matches Hidden in Test Set: {total_true_matches_in_universe:,}")
    print(f"Confident Matches Guessed by Model:    {total_predicted:,}")
    print(f"Correct Guesses (True Positives):      {true_positives:,}")
    print(f"Mistakes (False Positives):            {false_positives:,}")
    print("-" * 35)
    print(f"Test Recall:                           {final_recall * 100:.2f}%")
    print(f"Test Precision:                        {final_precision * 100:.2f}%")
    print(f"Test F1-Score:                         {final_f1 * 100:.2f}%\n")

    # Return the filtered dataframe (and drop the bulky text so it's easy to read)
    return final_confident_matches.drop(columns=['text_A', 'text_B'])
