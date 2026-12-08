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
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, pipeline, AutoModelForSequenceClassification, AutoModel
import Stemmer
import re
import gc
import torch
import pandas as pd
import time
import jellyfish
from tqdm import tqdm
import unicodedata
import re
import json
import resource
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from bm25s.tokenization import Tokenizer  
import aiohttp
import asyncio
from vllm import LLM, SamplingParams
import tantivy
import psutil


try:
    from vllm.sampling_params import StructuredOutputsParams
    HAS_STRUCTURED_OUTPUTS = True
except ImportError:
    HAS_STRUCTURED_OUTPUTS = False



def canonicalize_with_llm(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    output_path_a: str,
    output_path_b: str,
    columns_to_canonicalize: list = None,
    columns_a: list = None,
    columns_b: list = None,
    new_col_name: str = "canonical_name",
    model_name: str = "/models/Qwen3-32B",
    records_per_prompt: int = 15,
    max_model_len: int = 32768,
    gpu_memory_utilization: float = 0.95,
    max_num_seqs: int = 512,
    max_num_batched_tokens: int = 32768,
    llm_instance: LLM = None
):
    """
    Normalizes long descriptions from specified columns in df_a and df_b into standardized
    canonical names using local vLLM without truncating input text, appends `new_col_name`
    to both DataFrames, and saves them to disk (.parquet or .csv).

    Pass `columns_to_canonicalize` when df_a and df_b share column names, OR pass
    `columns_a` and `columns_b` separately if their schemas differ.
    """
    cols_a = columns_a if columns_a is not None else columns_to_canonicalize
    cols_b = columns_b if columns_b is not None else columns_to_canonicalize

    if not cols_a or not cols_b:
        raise ValueError(
            "Provide either `columns_to_canonicalize` or both `columns_a` and `columns_b`."
        )

    missing_a = [c for c in cols_a if c not in df_a.columns]
    missing_b = [c for c in cols_b if c not in df_b.columns]
    if missing_a:
        raise KeyError(f"Columns not found in df_a: {missing_a}")
    if missing_b:
        raise KeyError(f"Columns not found in df_b: {missing_b}")

    start_time = time.time()
    df_a_out = df_a.copy()
    df_b_out = df_b.copy()

    def _combine_columns_full(df: pd.DataFrame, cols: list) -> list:
        # Preserve column labels when combining multiple fields so the LLM sees structure
        if len(cols) == 1:
            col = cols[0]
            return [
                str(val).strip() if pd.notna(val) and str(val).strip() else ""
                for val in df[col].tolist()
            ]
        combined = []
        for row in df[cols].itertuples(index=False, name=None):
            parts = [
                f"{col}: {str(val).strip()}"
                for col, val in zip(cols, row)
                if pd.notna(val) and str(val).strip()
            ]
            combined.append(" | ".join(parts))
        return combined

    raw_texts_a = _combine_columns_full(df_a_out, cols_a)
    raw_texts_b = _combine_columns_full(df_b_out, cols_b)

    # Deduplicate across both DataFrames so identical strings are normalized only once
    unique_texts = list(dict.fromkeys(t for t in (raw_texts_a + raw_texts_b) if t))
    print(f"\nCanonicalizing df_a cols={cols_a} ({len(df_a_out):,} rows) and "
          f"df_b cols={cols_b} ({len(df_b_out):,} rows) -> {len(unique_texts):,} unique texts...")

    system_prompt = (
        "You are an expert Entity Resolution data normalizer. "
        "Convert each noisy, verbose product or entity description into a clean, concise, standardized canonical name.\n"
        "Rules:\n"
        "1. Preserve core identifying attributes: Brand, Product Line/Title, Model/Part Number, Capacity/Size/Weight, and Pack Quantity.\n"
        "2. Standardize units (e.g., '500 ml', '128 GB', '2-pack') and expand obvious abbreviations.\n"
        "3. Strip promotional fluff, HTML artifacts, shipping notes, seller names, and redundant filler words.\n"
        "4. Use consistent Title Case and return ONLY valid JSON matching the requested schema."
    )

    chunks = [
        (i, min(i + records_per_prompt, len(unique_texts)))
        for i in range(0, len(unique_texts), records_per_prompt)
    ]

    conversations = []
    for start_idx, end_idx in chunks:
        lines = [
            f"id={local_i} | Description: {unique_texts[global_i]}"
            for local_i, global_i in enumerate(range(start_idx, end_idx))
        ]
        conversations.append([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "\n".join(lines)}
        ])

    llm = llm_instance or LLM(
        model=model_name,
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        enable_prefix_caching=True
    )

    json_schema = {
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "integer"},
                        "canonical": {"type": "string"}
                    },
                    "required": ["id", "canonical"]
                }
            }
        },
        "required": ["items"]
    }

    sp_kwargs = {
        "temperature": 0.0,
        "max_tokens": 64 * records_per_prompt + 128
    }
    if HAS_STRUCTURED_OUTPUTS:
        sp_kwargs["structured_outputs"] = StructuredOutputsParams(json=json_schema)

    sampling_params = SamplingParams(**sp_kwargs)

    outputs = llm.chat(
        conversations,
        sampling_params=sampling_params,
        chat_template_kwargs={"enable_thinking": False},
        use_tqdm=True
    )

    canonical_map = {"": ""}
    parse_failures = 0

    for (start_idx, end_idx), output in zip(chunks, outputs):
        content = output.outputs[0].text.strip()
        try:
            if content.startswith("```"):
                content = content.strip("`").removeprefix("json").strip()
            parsed = json.loads(content).get("items", [])
            id_to_canon = {
                int(entry["id"]): str(entry["canonical"]).strip()
                for entry in parsed
                if "id" in entry and "canonical" in entry
            }
            for local_i, global_i in enumerate(range(start_idx, end_idx)):
                orig = unique_texts[global_i]
                canon = id_to_canon.get(local_i, "")
                canonical_map[orig] = canon if canon else orig
        except Exception:
            parse_failures += 1
            for global_i in range(start_idx, end_idx):
                orig = unique_texts[global_i]
                canonical_map[orig] = orig

    df_a_out[new_col_name] = [canonical_map.get(t, t) for t in raw_texts_a]
    df_b_out[new_col_name] = [canonical_map.get(t, t) for t in raw_texts_b]

    def _save_df(df: pd.DataFrame, path: str):
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        if path.lower().endswith(".parquet"):
            df.to_parquet(path, index=False)
        else:
            df.to_csv(path, index=False)

    _save_df(df_a_out, output_path_a)
    _save_df(df_b_out, output_path_b)

    elapsed = time.time() - start_time
    print(f"Canonicalization complete in {elapsed:.2f}s | Parse failures: {parse_failures}/{len(chunks)}")
    print(f"Saved enriched DataFrames to:\n  - {output_path_a}\n  - {output_path_b}\n")

    return df_a_out, df_b_out







def run_local_llm_evaluation(
    eval_df: pd.DataFrame,
    total_true_matches: int,
    model_name: str = "/models/Qwen3-32B",
    pairs_per_prompt: int = 10,
    max_chars_per_record: int = 800,
    max_model_len: int = 16384,
    gpu_memory_utilization: float = 0.95,
    max_num_seqs: int = 512,
    max_num_batched_tokens: int = 16384
):
    eval_df = eval_df.copy()
    total_pairs = len(eval_df)
    start_time = time.time()

    system_prompt = (
        "You are an expert Product Entity Resolution classifier. "
        "For each numbered pair (id, Record A, Record B), decide whether Record A and Record B "
        "refer to the exact same product/entity (output 1) or different products/entities (output 0). "
        "Account for abbreviations, word reordering, and minor formatting differences, "
        "but treat different model numbers, capacities, pack quantities, or variants as 0.\n"
        'Return ONLY valid JSON: {"results": [{"id": 0, "match": 1}, {"id": 1, "match": 0}, ...]}'
    )

    texts_a = [str(t)[:max_chars_per_record] for t in eval_df['text_A'].tolist()]
    texts_b = [str(t)[:max_chars_per_record] for t in eval_df['text_B'].tolist()]
    chunks = [(i, min(i + pairs_per_prompt, total_pairs)) for i in range(0, total_pairs, pairs_per_prompt)]

    conversations = []
    for start_idx, end_idx in chunks:
        lines = [
            f"id={local_i} | Record A: {texts_a[global_i]} || Record B: {texts_b[global_i]}"
            for local_i, global_i in enumerate(range(start_idx, end_idx))
        ]
        conversations.append([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "\n".join(lines)}
        ])

    llm = LLM(
        model=model_name,
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        enable_prefix_caching=True
    )

    json_schema = {
        "type": "object",
        "properties": {
            "results": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "integer"},
                        "match": {"type": "integer", "enum": [0, 1]}
                    },
                    "required": ["id", "match"]
                }
            }
        },
        "required": ["results"]
    }

    sp_kwargs = {
        "temperature": 0.0,
        "max_tokens": 25 * pairs_per_prompt + 64
    }
    if HAS_STRUCTURED_OUTPUTS:
        sp_kwargs["structured_outputs"] = StructuredOutputsParams(json=json_schema)

    sampling_params = SamplingParams(**sp_kwargs)

    outputs = llm.chat(
        conversations,
        sampling_params=sampling_params,
        chat_template_kwargs={"enable_thinking": False},
        use_tqdm=True
    )

    predictions = [0] * total_pairs
    parse_failures = 0
    sample_raw = None

    for (start_idx, end_idx), output in zip(chunks, outputs):
        content = output.outputs[0].text.strip()
        try:
            if content.startswith("```"):
                content = content.strip("`").removeprefix("json").strip()
            data = json.loads(content)
            items = data.get("results", [])
            # Map explicitly by 'id' so skipped items never shift subsequent predictions
            id_to_match = {int(item["id"]): int(item["match"]) for item in items if "id" in item and "match" in item}
            for local_i, global_i in enumerate(range(start_idx, end_idx)):
                predictions[global_i] = id_to_match.get(local_i, 0)
        except Exception:
            parse_failures += 1
            if sample_raw is None:
                sample_raw = content[:300]

    matching_time = time.time() - start_time
    print(f"Offline vLLM complete in {matching_time:.2f} seconds ({total_pairs / max(matching_time, 1e-5):.1f} pairs/sec).")
    print(f"Chunk Parse Failures: {parse_failures} / {len(chunks)}")
    if sample_raw:
        print(f"Sample Unparsed Output: {sample_raw!r}")

    eval_df['llm_prediction'] = predictions

    llm_positives = eval_df[eval_df['llm_prediction'] == 1]
    true_positives = eval_df[(eval_df['llm_prediction'] == 1) & (eval_df['is_actual_match'] == 1)].shape[0]
    false_positives = eval_df[(eval_df['llm_prediction'] == 1) & (eval_df['is_actual_match'] == 0)].shape[0]
    total_negatives = eval_df[eval_df['llm_prediction'] == 0].shape[0]
    true_negatives = eval_df[(eval_df['llm_prediction'] == 0) & (eval_df['is_actual_match'] == 0)].shape[0]

    final_precision = true_positives / len(llm_positives) if len(llm_positives) > 0 else 0
    final_recall = true_positives / total_true_matches if total_true_matches > 0 else 0
    final_f1 = 2 * (final_precision * final_recall) / (final_precision + final_recall) if (final_precision + final_recall) > 0 else 0

    print("\n" + "="*20 + " FINAL VLLM CASCADE RESULTS " + "="*20)
    print(f"Total Database True Matches : {total_true_matches:,}")
    print(f"Total Candidates Evaluated  : {total_pairs:,}")
    print(f"Pipeline True Positives     : {true_positives:,}")
    print(f"Pipeline False Positives    : {false_positives:,}")
    print(f"Pipeline True Negatives     : {true_negatives:,}")
    print(f"Pipeline Total Negatives    : {total_negatives:,}")
    print(f"Final System Precision      : {final_precision * 100:.2f}%")
    print(f"Final System Recall         : {final_recall * 100:.2f}% (Capped by Blocking Recall)")
    print(f"Final System F1-Score       : {final_f1 * 100:.2f}%")
    print(f"Matching Time               : {matching_time:.2f} secs")
    print("="*68 + "\n")

    return eval_df, matching_time, final_recall, final_precision, final_f1





def run_remote_llm_evaluation(
    eval_df: pd.DataFrame,
    total_true_matches: int,
    api_url: str = "http://localhost:8000/v1/chat/completions",
    model_name: str = "Qwen3-32B", 
    max_workers: int = 64,
    temperature: float = 0.0,
    timeout: int = 60,
):
    """
    Executes Entity Resolution matching using a local OpenAI-compatible LLM server (e.g., Qwen on port 8000).
    Mirrors the signature, console reporting, and return tuple of run_cross_encoder_evaluation.

    Args:
        eval_df (pd.DataFrame): Candidate pairs from a blocker. Must contain 'text_A', 'text_B', and 'is_actual_match'.
        total_true_matches (int): Total ground-truth matches in the dataset (for absolute cascade recall).
        api_url (str): Local endpoint URL (default: http://localhost:8000/v1/chat/completions).
        model_name (str): Exact model name registered on your local server.
        max_workers (int): Concurrent requests to maximize H200 continuous batching throughput.
        temperature (float): Sampling temperature (0.0 for deterministic classification).
        timeout (int): HTTP request timeout in seconds.

    Returns:
        tuple: (eval_df, matching_time, final_recall, final_precision, final_f1)
    """
    eval_df = eval_df.copy()
    total_pairs = len(eval_df)

    print(f"\nRunning Local LLM Inference ({model_name}) on {total_pairs:,} candidate pairs...")
    print(f"Endpoint: {api_url} | Concurrency: {max_workers} workers")
    start_time = time.time()

    system_prompt = (
        "You are an expert Entity Resolution classifier. Determine whether Record A and Record B "
        "refer to the exact same real-world entity despite variations in formatting, abbreviations, "
        "typos, or missing fields.\n"
        "Respond ONLY with a valid JSON object in this exact format: "
        '{"match": 1, "confidence": 0.95} or {"match": 0, "confidence": 0.10}'
    )

    def _classify_pair(idx, text_a, text_b):
        user_prompt = f"Record A: {text_a}\nRecord B: {text_b}"
        payload = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}                 
            ],
            "temperature": temperature,
            "max_tokens": 32,
            # Forces structured JSON in vLLM / SGLang / Ollama
            "response_format": {"type": "json_object"},
            "chat_template_kwargs": {"enable_thinking": False}
        }

        req = urllib.request.Request(
            api_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}
        )

        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                result = json.loads(resp.read().decode("utf-8"))
                content = result["choices"][0]["message"]["content"].strip()
                parsed = json.loads(content)
                pred = int(parsed.get("match", 0))
                conf = float(parsed.get("confidence", float(pred)))
                return idx, pred, conf
        except Exception as e:
            # Fallback string check if response_format is unsupported by the server wrapper
            return idx, 0, 0.0

    predictions = [0] * total_pairs
    confidences = [0.0] * total_pairs

    texts_a = eval_df['text_A'].tolist()
    texts_b = eval_df['text_B'].tolist()

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(_classify_pair, i, texts_a[i], texts_b[i]): i
            for i in range(total_pairs)
        }
        for future in tqdm(as_completed(futures), total=total_pairs, desc="LLM Pairwise Matching"):
            idx, pred, conf = future.result()
            predictions[idx] = pred
            confidences[idx] = conf

    matching_time = time.time() - start_time
    print(f"Inference complete in {matching_time:.2f} seconds ({total_pairs / max(matching_time, 1e-5):.1f} pairs/sec).")

    eval_df['llm_confidence'] = confidences
    eval_df['llm_prediction'] = predictions

    # ----------------------------------------------------
    # Cascade Evaluation Metrics (Matches lib.py convention)
    # ----------------------------------------------------
    llm_positives = eval_df[eval_df['llm_prediction'] == 1]

    true_positives = eval_df[(eval_df['llm_prediction'] == 1) & (eval_df['is_actual_match'] == 1)].shape[0]
    false_positives = eval_df[(eval_df['llm_prediction'] == 1) & (eval_df['is_actual_match'] == 0)].shape[0]
    total_negatives = eval_df[eval_df['llm_prediction'] == 0].shape[0]
    true_negatives = eval_df[(eval_df['llm_prediction'] == 0) & (eval_df['is_actual_match'] == 0)].shape[0]

    final_precision = true_positives / len(llm_positives) if len(llm_positives) > 0 else 0
    final_recall = true_positives / total_true_matches if total_true_matches > 0 else 0
    final_f1 = 2 * (final_precision * final_recall) / (final_precision + final_recall) if (final_precision + final_recall) > 0 else 0

    peak_cpu_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2)
    print(f"Client Peak CPU Memory (Max RSS) : {peak_cpu_gb:.3f} GB")

    print("\n" + "="*20 + " FINAL LLM CASCADE RESULTS " + "="*20)
    print(f"Total Database True Matches : {total_true_matches:,}")
    print(f"Total Candidates Evaluated  : {total_pairs:,}")
    print("="*67)
    print(f"Pipeline True Positives     : {true_positives:,}")
    print(f"Pipeline False Positives    : {false_positives:,}")
    print("="*67)
    print(f"Pipeline True Negatives     : {true_negatives:,}")
    print(f"Pipeline Total Negatives    : {total_negatives:,}")
    print("="*67)
    print(f"Final System Precision      : {final_precision * 100:.2f}%")
    print(f"Final System Recall         : {final_recall * 100:.2f}% (Capped by Blocking Recall)")
    print(f"Final System F1-Score       : {final_f1 * 100:.2f}%")
    print(f"Matching Time               : {matching_time:.2f} secs")
    print("="*67 + "\n")

    return eval_df, matching_time, final_recall, final_precision, final_f1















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





def get_current_mem_gb():
    """Helper to get current RSS memory in GB."""
    return psutil.Process(os.getpid()).memory_info().rss / (1024 ** 3)


import shutil

def get_dir_size(path="."):
    total = 0
    for dirpath, _, filenames in os.walk(path):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            if not os.path.islink(fp):
                total += os.path.getsize(fp)
    return total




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

    # [MEMORY INJECTION 1: Baseline]
    mem_baseline = get_current_mem_gb()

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

    # [MEMORY INJECTION 2: Data Footprint]
    mem_after_data = get_current_mem_gb()
    data_gb = mem_after_data - mem_baseline

    print(f"Loaded {len(df_a):,} rows from A and {len(df_b):,} rows from B in {time.time() - start_time:.2f} seconds.")

    # 2. Build Tantivy Inverted Index on Dataset B
    print("Building Tantivy Inverted Index on Dataset B...")
    start_time1 = time.time()

    schema_builder = tantivy.SchemaBuilder()
    schema_builder.add_text_field("id_B", stored=True)
    schema_builder.add_text_field("text_B", stored=True)
    schema = schema_builder.build()

    index_path = "./temp_tantivy_index"
    if os.path.exists(index_path):
       shutil.rmtree(index_path)
    os.makedirs(index_path)


    # Create in-memory index with a generous memory arena for the writer
    index = tantivy.Index(schema)
    #index = tantivy.Index(schema, path=index_path)
    writer = index.writer(heap_size=100_000_000)

    for _, row in df_b.iterrows():
        doc = tantivy.Document()
        doc.add_text("id_B", row['id_B'])
        doc.add_text("text_B", row['text_B'])
        writer.add_document(doc)

    writer.commit()
    print(f"Tantivy Index built in {time.time() - start_time1:.2f} seconds.")
    index.reload()
    # 3. Batch Query Execution against Dataset A
    print(f"Executing Tantivy BM25 queries for Dataset A...")

    # [MEMORY INJECTION 3: Index Footprint]
    mem_after_index = get_current_mem_gb()
    index_gb = mem_after_index - mem_after_data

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

    # [MEMORY INJECTION 4: Absolute Peak via Linux OS]
    # Linux ru_maxrss is strictly in Kilobytes. Divide by 1024^2 for GB.
    peak_mem_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2)
    print(f"Tantivy Peak memory usage: {peak_mem_gb:3f} GB")
    index_size_mb = get_dir_size(index_path) / (1024 * 1024)
    print(f"Final Tantivy Index Size on Disk: {index_size_mb:.2f} MB")

    print(f"Total True Matches in Truth File: {total_true_matches:,}")
    print(f"True Matches Captured by Blocker: {true_matches_found:,}")
    print(f"Blocking Recall:                  {recall * 100:.2f}%")
    print(f"Blocking Precision:               {precision * 100:.2f}%")
    print(f"Blocking F1-Score:                {f1_score * 100:.2f}%")
    print(f"Blocking Time:                    {blocking_time:.2f} secs")  
    print(f"{'='*50}\n")

    return eval_df, blocking_time, recall, precision, f1_score




import torch.nn.functional as F

class ColBERTScorer:
    def __init__(self, model_name: str = "colbert-ir/colbertv2.0", device: str = "cuda"):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name, dtype=torch.float16).to(self.device)
        self.model.eval()

    def _encode(self, texts: list, is_query: bool = False, max_length: int = 256):
        prefix = "[Q] " if is_query else "[D] "
        prefixed_texts = [prefix + t for t in texts]

        encoded = self.tokenizer(
            prefixed_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**encoded)
            embeddings = outputs.last_hidden_state
            
            # Apply linear projection if present
            if hasattr(self.model, "linear"):
                embeddings = self.model.linear(embeddings)
                
            embeddings = F.normalize(embeddings, p=2, dim=2)
            mask = encoded["attention_mask"].unsqueeze(-1)
            embeddings = embeddings * mask

        return embeddings, encoded["attention_mask"]

    def score_pairs(self, queries: list, documents: list):
        """Batch-computes exact ColBERT MaxSim scores between paired queries and docs."""
        Q, Q_mask = self._encode(queries, is_query=True)
        D, D_mask = self._encode(documents, is_query=False)

        # Compute dot products between all token pairs in each sequence
        sim_matrix = torch.bmm(Q, D.transpose(1, 2))  # (batch, Q_len, D_len)

        # Mask out padded tokens in document length
        D_mask_expanded = D_mask.unsqueeze(1).expand(-1, Q.size(1), -1)
        sim_matrix[D_mask_expanded == 0] = -1e4

        # MaxSim: max over doc tokens, sum over query tokens
        max_sim, _ = torch.max(sim_matrix, dim=2)
        max_sim = max_sim * Q_mask
        scores = max_sim.sum(dim=1).cpu().tolist()

        return scores


def run_colbert_evaluation(eval_df, model_name="colbert-ir/colbertv2.0", total_true_matches=None, batch_size=36, decision_threshold=17):
    scorer = ColBERTScorer(model_name=model_name)
    scores, predictions = [], []
    total_pairs = len(eval_df)

    print(f"\nRunning ColBERT Inference on {total_pairs:,} candidate pairs...")
    start_time = time.time()

    # [MEMORY INJECTION 1: Reset GPU Peak Stats]
    # Isolate this phase's VRAM usage by resetting the high-water mark
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


    for start_idx in tqdm(range(0, total_pairs, batch_size), desc="Processing Batches"):
        batch_df = eval_df.iloc[start_idx:start_idx + batch_size]
        batch_scores = scorer.score_pairs(
            queries=batch_df['text_A'].tolist(),
            documents=batch_df['text_B'].tolist()
        )
        for score in batch_scores:
            scores.append(score)
            predictions.append(1 if score >= decision_threshold else 0)

    matching_time = time.time() - start_time
    print(f"Inference complete in {matching_time:.2f} seconds.")

    eval_df = eval_df.copy()
    eval_df['colbert_score'] = scores
    eval_df['colbert_prediction'] = predictions

    # Metrics
    colbert_positives = eval_df[eval_df['colbert_prediction'] == 1]
    true_positives = eval_df[(eval_df['colbert_prediction'] == 1) & (eval_df['is_actual_match'] == 1)].shape[0]
    false_positives = eval_df[(eval_df['colbert_prediction'] == 1) & (eval_df['is_actual_match'] == 0)].shape[0]
    total_negatives = eval_df[eval_df['colbert_prediction'] == 0].shape[0]
    true_negatives = eval_df[(eval_df['colbert_prediction'] == 0) & (eval_df['is_actual_match'] == 0)].shape[0]

    final_precision = true_positives / len(colbert_positives) if len(colbert_positives) > 0 else 0
    final_recall = true_positives / total_true_matches if total_true_matches > 0 else 0
    final_f1 = 2 * (final_precision * final_recall) / (final_precision + final_recall) if (final_precision + final_recall) > 0 else 0

    # [MEMORY INJECTION 2: Capture Peak RAM and VRAM]
    # CPU: Linux ru_maxrss is in KB. Divide by 1024^2 for GB.
    peak_cpu_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2)
    
    # GPU: max_memory_allocated is in Bytes. Divide by 1024^3 for GB.
    peak_gpu_gb = 0.0
    if torch.cuda.is_available():
        peak_gpu_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

    print(f"ColBERT Peak CPU Memory (Max RSS)   : {peak_cpu_gb:.3f} GB")
    print(f"ColBERT Peak GPU Memory (VRAM)      : {peak_gpu_gb:.3f} GB")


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
    print(f"Final System Recall         : {final_recall * 100:.2f}%")
    print(f"Final System F1-Score       : {final_f1 * 100:.2f}%")
    print(f"Matching Time:              : {matching_time:.2f} secs") 
    print("="*63 + "\n")

    return eval_df, matching_time, final_recall, final_precision, final_f1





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
    print(f"Blocking Time:                    {blocking_time:.2f} secs")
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

    # [MEMORY INJECTION 1: Reset GPU High-Water Mark]
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


    #model_name = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    #model_id = "cross-encoder/nli-deberta-v3-base"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        dtype=torch.float16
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
        #gc.collect()
        #torch.cuda.empty_cache() 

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

    # [MEMORY INJECTION 2: Capture Peak RAM and VRAM]
    # CPU Peak: ru_maxrss is in Kilobytes on Linux. Divide by 1024^2 for GB.
    peak_cpu_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2)
    
    # GPU Peak: max_memory_allocated is in Bytes. Divide by 1024^3 for GB.
    peak_gpu_gb = 0.0
    if torch.cuda.is_available():
        peak_gpu_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

    print(f"Cross-Encoder Peak CPU Memory (Max RSS)   : {peak_cpu_gb:.3f} GB")
    print(f"Cross-Encoder Peak GPU Memory (Allocated) : {peak_gpu_gb:.3f} GB")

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
    print(f"Matching Time               : {matching_time:.2f} secs")  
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
    # [MEMORY INJECTION 1: Reset GPU High-Water Mark]
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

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

    # [MEMORY INJECTION 2: Pre-FAISS CPU Baseline]
    mem_before_faiss = get_current_mem_gb()

    # 3. Define index parameters
    dimension = embeddings_b.shape[1] # The size of your embeddings (e.g., 384 or 768)
    M = 32                        # The number of spatial neighbors per node. 32 is a good default.

    # 4. Initialize the HNSW index using Inner Product
    index = faiss.IndexHNSWFlat(dimension, M, faiss.METRIC_INNER_PRODUCT)

    # 5. Add embeddings_b (your database) to the index
    print(f"Adding {embeddings_b.shape[0]} vectors to the HNSW index...")
    index.add(embeddings_b)

    # [MEMORY INJECTION 3: FAISS Overhead]
    mem_after_faiss = get_current_mem_gb()
    faiss_gb = mem_after_faiss - mem_before_faiss
    print(f"-> FAISS HNSW Index RAM Overhead: {faiss_gb:.3f} GB")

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
    print(f"Blocking completed in {blocking_time:.2f} seconds.")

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
 
    # [MEMORY INJECTION 4: Capture Absolute Peaks]
    peak_cpu_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2)
    peak_gpu_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
    
    print(f"\n--- Resource Utilization ---")
    print(f"Bi-Encoder Peak CPU Memory (Max RSS)   : {peak_cpu_gb:.3f} GB")
    print(f"Bi-Encoder Peak GPU Memory (Allocated) : {peak_gpu_gb:.3f} GB")
    print(f"Bi-Encoder FAISS HNSW Index Size       : {faiss_gb:.3f} GB")

    print(f"Total True Matches in Truth File: {total_true_matches:,}")
    print(f"True Matches Captured by Blocker: {true_matches_found:,}")
    print(f"Blocking Recall:                  {recall * 100:.2f}%")
    print(f"Blocking Precision:               {precision * 100:.2f}%")
    print(f"Blocking F1-Score:                {f1_score * 100:.2f}%")
    print(f"Blocking Time:                    {blocking_time:.2f} secs")  
    print(f"{'='*50}\n")


    return eval_df, blocking_time, recall, precision, f1_score



def get_current_mem_gb():
    return psutil.Process().memory_info().rss / (1024 ** 3)

def evaluate_hybrid_pipeline(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    truth_df: pd.DataFrame,
    id_col_a: str,
    id_col_b: str,
    text_columns_a: list,
    text_columns_b: list,
    model_name: str = 'all-MiniLM-L6-v2',
    fetch_k: int = 50,
    final_k: int = 5,
    rrf_k: int = 60,
    dataset_name: str = "Dataset"
):
    print(f"\n{'='*60}")
    print(f"Executing Hybrid Retrieval (Tantivy + FAISS HNSW): {dataset_name}")
    print(f"Over-fetching top-{fetch_k} -> Fusing -> Returning top-{final_k}")
    print(f"{'='*60}")
    total_start_time = time.time()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    mem_baseline = get_current_mem_gb()

    # 1. Standardize IDs & Text
    df_a = df_a.rename(columns={id_col_a: 'id_A'}).copy()
    df_b = df_b.rename(columns={id_col_b: 'id_B'}).copy()
    truth_df = truth_df.rename(columns={id_col_a: 'id_A', id_col_b: 'id_B'}).copy()

    df_a['id_A'] = df_a['id_A'].astype(str)
    df_b['id_B'] = df_b['id_B'].astype(str)
    truth_df['id_A'] = truth_df['id_A'].astype(str)
    truth_df['id_B'] = truth_df['id_B'].astype(str)

    def combine_text(row, cols):
        return " ".join([str(row[c]).lower() if pd.notna(row[c]) else "" for c in cols])

    df_a['text_A'] = df_a.apply(lambda row: combine_text(row, text_columns_a), axis=1)
    df_b['text_B'] = df_b.apply(lambda row: combine_text(row, text_columns_b), axis=1)

    ids_a = df_a['id_A'].values
    ids_b = df_b['id_B'].values
    texts_a = df_a['text_A'].values
    texts_b = df_b['text_B'].values

    mem_after_data = get_current_mem_gb()

    # =================================================================
    # PHASE 1: LEXICAL RETRIEVAL (Tantivy Inverted Index)
    # =================================================================
    print("\n--- Phase 1: Tantivy BM25 Indexing & Search ---")
    start_time = time.time()

    schema_builder = tantivy.SchemaBuilder()
    schema_builder.add_text_field("id_B", stored=True)
    schema_builder.add_text_field("text_B", stored=True)
    schema = schema_builder.build()

    tantivy_index = tantivy.Index(schema)
    writer = tantivy_index.writer(heap_size=100_000_000)

    for _, row in df_b.iterrows():
        doc = tantivy.Document()
        doc.add_text("id_B", row['id_B'])
        doc.add_text("text_B", row['text_B'])
        writer.add_document(doc)

    writer.commit()
    tantivy_index.reload()
    searcher = tantivy_index.searcher()

    mem_after_tantivy = get_current_mem_gb()
    tantivy_gb = mem_after_tantivy - mem_after_data
    print(f"Tantivy index built in {time.time() - start_time:.2f} seconds.")

    # =================================================================
    # PHASE 2: SEMANTIC RETRIEVAL (Bi-Encoder + FAISS HNSW)
    # =================================================================
    print("\n--- Phase 2: Bi-Encoder Semantic Search ---")
    start_time = time.time()
    model = SentenceTransformer(model_name)

    embeddings_a = model.encode(df_a['text_A'].tolist(), batch_size=32, show_progress_bar=False)
    embeddings_b = model.encode(df_b['text_B'].tolist(), batch_size=32, show_progress_bar=False)

    faiss.normalize_L2(embeddings_a)
    faiss.normalize_L2(embeddings_b)

    dimension = embeddings_b.shape[1]
    faiss_index = faiss.IndexHNSWFlat(dimension, 32, faiss.METRIC_INNER_PRODUCT)
    faiss_index.hnsw.efSearch = 64
    faiss_index.add(embeddings_b)

    # Batch search FAISS for all queries at once
    faiss_distances, faiss_indices = faiss_index.search(embeddings_a, fetch_k)

    mem_after_faiss = get_current_mem_gb()
    faiss_gb = mem_after_faiss - mem_after_tantivy
    print(f"FAISS HNSW built & queried in {time.time() - start_time:.2f} seconds.")

    # =================================================================
    # PHASE 3: RECIPROCAL RANK FUSION (RRF)
    # =================================================================
    print("\n--- Phase 3: Reciprocal Rank Fusion ---")
    start_time = time.time()
    fused_results_list = []

    for i, actual_id_A in enumerate(ids_a):
        actual_text_A = texts_a[i]
        rrf_scores = {}
        raw_bm25_tracker = {}
        raw_faiss_tracker = {}
        text_b_tracker = {}

        # 1. Retrieve Tantivy BM25 candidates for query i
        if actual_text_A.strip():
            try:
                query = tantivy_index.parse_query(actual_text_A, ["text_B"])
                top_docs = searcher.search(query, fetch_k).hits
                for rank, (score, doc_addr) in enumerate(top_docs, start=1):
                    doc = searcher.doc(doc_addr)
                    target_id_b = doc.get_first("id_B")
                    target_text_b = doc.get_first("text_B")

                    text_b_tracker[target_id_b] = target_text_b
                    rrf_scores[target_id_b] = rrf_scores.get(target_id_b, 0.0) + 1.0 / (rrf_k + rank)
                    raw_bm25_tracker[target_id_b] = float(score)
            except Exception:
                pass

        # 2. Add FAISS candidates for query i
        for rank, (target_idx, raw_score) in enumerate(zip(faiss_indices[i], faiss_distances[i]), start=1):
            if target_idx != -1:
                target_id_b = ids_b[target_idx]
                text_b_tracker[target_id_b] = texts_b[target_idx]
                rrf_scores[target_id_b] = rrf_scores.get(target_id_b, 0.0) + 1.0 / (rrf_k + rank)
                raw_faiss_tracker[target_id_b] = float(raw_score)

        # 3. Sort by fused score and select top final_k
        sorted_candidates = sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)[:final_k]

        for final_rank, (actual_id_B, score) in enumerate(sorted_candidates, start=1):
            fused_results_list.append({
                'id_A': actual_id_A,
                'id_B': actual_id_B,
                'rrf_score': score,
                'fused_rank': final_rank,
                'text_A': actual_text_A,
                'text_B': text_b_tracker.get(actual_id_B, ""),
                'BM25 score': raw_bm25_tracker.get(actual_id_B, 0.0),
                'Inner product score': raw_faiss_tracker.get(actual_id_B, 0.0)
            })

    fused_df = pd.DataFrame(fused_results_list)
    print(f"Fusion completed in {time.time() - start_time:.2f} seconds.")

    # =================================================================
    # PHASE 4: EVALUATION & METRICS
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
    exec_time = time.time() - total_start_time

    peak_cpu_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2)
    peak_gpu_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0

    print("\n" + "="*60)
    print("HYBRID PIPELINE RESULTS (TANTIVY + FAISS)")
    print("="*60)
    print(f"Data Prep Overhead:       {mem_after_data - mem_baseline:.3f} GB")
    print(f"Tantivy Index Overhead:   {tantivy_gb:.3f} GB")
    print(f"FAISS HNSW Size:          {faiss_gb:.3f} GB")
    print(f"Peak CPU RAM (Max RSS):   {peak_cpu_gb:.3f} GB")
    print(f"Peak GPU VRAM:            {peak_gpu_gb:.3f} GB")
    print("-" * 30)
    print(f"Total True Matches:       {total_true_matches:,}")
    print(f"Captured by Hybrid:       {int(true_matches_found):,}")
    print(f"Hybrid Recall:            {recall * 100:.2f}%")
    print(f"Hybrid Precision:         {precision * 100:.2f}%")
    print(f"Hybrid F1-Score:          {f1_score * 100:.2f}%")
    print(f"Total Execution Time:     {exec_time:.2f} seconds")
    print("="*60 + "\n")

    return eval_df, exec_time, recall, precision, f1_score


