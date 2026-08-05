import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import MaxNLocator
from sentence_transformers import SentenceTransformer, util
from sklearn.feature_extraction.text import TfidfVectorizer
import torch
from rank_bm25 import BM25Okapi

BASE_PATH = "./data/"

def plot_er_separability(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    truth_df: pd.DataFrame,
    id_col_a: str,
    id_col_b: str,
    text_features: list,
    exact_match_features: list = None,
    dataset_name: str = "Dataset",
    sbert_model_name: str = 'BAAI/bge-small-en-v1.5',
    ylim=11,
    top_k_negatives=5
):
    print(f"--- Processing {dataset_name} ---")
    exact_match_features = exact_match_features or []

    df_a = df_a.rename(columns={id_col_a: 'id_A'})
    df_b = df_b.rename(columns={id_col_b: 'id_B'})
    truth_df = truth_df.rename(columns={id_col_a: 'id_A', id_col_b: 'id_B'})
    truth_df['is_match'] = 1

    # Format text for embedding/BM25
    df_a['concat_text'] = ""
    df_b['concat_text'] = ""
    for col_a, col_b, _ in text_features + exact_match_features:
        df_a['concat_text'] += f"{col_a}: " + df_a[col_a].fillna("").astype(str) + " "
        df_b['concat_text'] += f"{col_b}: " + df_b[col_b].fillna("").astype(str) + " "

    print("Mining Hard Negatives...")
    
 
    # Sample 10% of Source A, capped at 5000 rows
    sample_size = min(5000, max(1, int(len(df_a) * 0.10)))
    sample_a = df_a.sample(sample_size, random_state=42).reset_index(drop=True)


    df_b_reset = df_b.reset_index(drop=True)

    # 1. Mine Semantic Hard Negatives
    print("Encoding for dense hard negatives...")
    model = SentenceTransformer(sbert_model_name)
    emb_a = model.encode(sample_a['concat_text'].tolist(), convert_to_tensor=True, show_progress_bar=True)
    emb_b = model.encode(df_b_reset['concat_text'].tolist(), convert_to_tensor=True, show_progress_bar=True)
    
    # Retrieve top-k semantic matches
    dense_results = util.semantic_search(emb_a, emb_b, top_k=top_k_negatives)
    
    hard_negatives = []
    for i, hits in enumerate(dense_results):
        id_A = sample_a.loc[i, 'id_A']
        for hit in hits:
            id_B = df_b_reset.loc[hit['corpus_id'], 'id_B']
            hard_negatives.append({'id_A': id_A, 'id_B': id_B})

    # 2. Mine Lexical Hard Negatives
    print("Calculating BM25 for lexical hard negatives...")
    tokenized_b = [text.lower().split() for text in df_b_reset['concat_text']]
    bm25 = BM25Okapi(tokenized_b)
    
    for i, row in sample_a.iterrows():
        tokenized_query = row['concat_text'].lower().split()
        scores = bm25.get_scores(tokenized_query)
        top_k_indices = np.argsort(scores)[::-1][:top_k_negatives]
        for idx in top_k_indices:
            hard_negatives.append({'id_A': row['id_A'], 'id_B': df_b_reset.loc[idx, 'id_B']})

    # Combine hard negatives and remove duplicates
    hard_neg_df = pd.DataFrame(hard_negatives).drop_duplicates()
    
    # Merge with truth table to remove accidental true matches from our hard negatives
    hard_neg_df = hard_neg_df.merge(truth_df[['id_A', 'id_B', 'is_match']], on=['id_A', 'id_B'], how='left')
    hard_neg_df = hard_neg_df[hard_neg_df['is_match'] != 1].drop(columns=['is_match'])
    hard_neg_df['is_match'] = 0

    # 3. Combine with Actual Matches
    actual_matches = truth_df[['id_A', 'id_B', 'is_match']]
    eval_pairs = pd.concat([hard_neg_df, actual_matches]).drop_duplicates(subset=['id_A', 'id_B']).reset_index(drop=True)

    # Bring in the actual text columns for scoring
    eval_df = eval_pairs.merge(df_a, on='id_A').merge(df_b, on='id_B')

    num_positives = (eval_df['is_match'] == 1).sum()
    num_negatives = (eval_df['is_match'] == 0).sum()
    print(f"Evaluation DataFrame ready: {num_positives} Positives | {num_negatives} Hard Negatives")

    # --- Rest of your script (Scoring and KDE plots) remains identical ---
    
    eval_df['lexical_similarity'] = 0.0
    eval_df['semantic_similarity'] = 0.0

    # 3. Process Semantic Features (Single Concatenated Vector, Unweighted)
    if text_features:
        print("Loading SBERT for Semantic component...")
        model = SentenceTransformer(sbert_model_name)

        # Build serialized strings for SBERT (e.g., "brand: Apple title: iPhone...")
        eval_df['concat_A'] = ""
        eval_df['concat_B'] = ""

        # Force string type during concatenation to prevent NaN floats from breaking it
        for col_a, col_b, _ in text_features:
            eval_df['concat_A'] += f"{col_a}: " + eval_df[f'{col_a}_x'].astype(str) + " "
            eval_df['concat_B'] += f"{col_b}: " + eval_df[f'{col_b}_y'].astype(str) + " "

        # We also feed exact match text into the semantic model for context
        for col_a, col_b, _ in exact_match_features:
            eval_df['concat_A'] += f"{col_a}: " + eval_df[f'{col_a}_x'].astype(str) + " "
            eval_df['concat_B'] += f"{col_b}: " + eval_df[f'{col_b}_y'].astype(str) + " "

        # Force string type again before tolist() to guarantee SBERT receives strings
        emb_a = model.encode(eval_df['concat_A'].astype(str).tolist(), convert_to_tensor=True, show_progress_bar=True)
        emb_b = model.encode(eval_df['concat_B'].astype(str).tolist(), convert_to_tensor=True, show_progress_bar=True)


        # Calculate raw cosine similarity [-1, 1]
        sem_sim = torch.nn.functional.cosine_similarity(emb_a, emb_b).cpu().numpy()

        # Scale from [-1, 1] to [0, 1] to preserve the full distribution
        eval_df['semantic_similarity'] = (sem_sim + 1.0) / 2.0

    # 4. Process Lexical Features (Column-by-Column, Weighted)
    if text_features:
        for col_a, col_b, weight in text_features:
            print(f"Calculating lexical similarities for: {col_a} <-> {col_b} (Weight: {weight})")
            text_a = eval_df[f'{col_a}_x'].tolist()
            text_b = eval_df[f'{col_b}_y'].tolist()

            # 1. Tokenize the text safely
            tokenized_b = [str(doc).lower().split() for doc in text_b]
            tokenized_a = [str(query).lower().split() for query in text_a]

            # 2. Fit BM25 to get global Corpus Statistics (IDF, avgdl)
            bm25 = BM25Okapi(tokenized_b)
            
            # 3. Calculate 1-to-1 BM25 dynamically (O(N) instead of O(N^2))
            # 3. Calculate 1-to-1 BM25 dynamically (O(N) instead of O(N^2))
            raw_bm25 = []
            for i, q in enumerate(tokenized_a):
                score = 0.0
                doc = tokenized_b[i]
                doc_len = len(doc)
                
                # Get term frequencies for this specific document
                frequencies = {}
                for word in doc:
                    frequencies[word] = frequencies.get(word, 0) + 1
                    
                # Apply BM25 formula just for this pair
                for word in q:
                    # Fix: Check the idf dictionary, as 'nd' is not exposed
                    if word not in bm25.idf:
                        continue
                        
                    word_freq = frequencies.get(word, 0)
                    if word_freq > 0:
                        numerator = bm25.idf[word] * word_freq * (bm25.k1 + 1)
                        denominator = word_freq + bm25.k1 * (1 - bm25.b + bm25.b * doc_len / bm25.avgdl)
                        score += (numerator / denominator)
                        
                raw_bm25.append(score)

                
            raw_bm25 = np.array(raw_bm25)

            # 4. Normalize and Apply Weights
            if raw_bm25.max() > 0:
                norm_bm25 = raw_bm25 / raw_bm25.max()
            else:
                norm_bm25 = raw_bm25

            eval_df['lexical_similarity'] += (norm_bm25 * weight)



    # 5. Visualization Generation
    print("Generating Plots...")
    #sns.set_theme(style="darkgrid", rc={"axes.facecolor": "#1e1e2f", "figure.facecolor":"#1e1e2f",
    #                                    "text.color":"white", "axes.labelcolor":"white",
    #                                    "xtick.color":"white", "ytick.color":"white"})

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    # Set global axes labels (optional, but good for consistency)
    

    # Plot 1: Semantic
    sns.kdeplot(data=eval_df[eval_df['is_match'] == 1], x='semantic_similarity', fill=True,
                color='green', label='Matches', ax=axes[0], alpha=0.5, bw_adjust=.9, clip=(0.0, 1.0))
    sns.kdeplot(data=eval_df[eval_df['is_match'] == 0], x='semantic_similarity', fill=True,
                color='red', label='Non-Matches', ax=axes[0], alpha=0.5, bw_adjust=.9,  clip=(0.0, 1.0))
    axes[0].set_title('Semantic Similarity', fontsize=23)
    #axes[0].set_xlabel('Weighted Similarity Score', fontsize=23)
    axes[0].set_ylabel('Density', fontsize=24)
    axes[0].set_xlim(0, 1.1)
    axes[0].set_ylim(0, ylim) # Adjust '10' up or down depending on your dataa
         
    axes[0].tick_params(axis='both', which='major', labelsize=23)
    axes[0].yaxis.set_major_locator(MaxNLocator(nbins=6, prune='lower'))
    #axes[0].legend(facecolor='#2d2d44', edgecolor='white', labelcolor='white', fontsize=19)

    # Plot 2: Lexical
    sns.kdeplot(data=eval_df[eval_df['is_match'] == 1], x='lexical_similarity', fill=True,
                color='green', label='Matches', ax=axes[1], alpha=0.5, bw_adjust=.9, clip=(0.0, 1.0))
    sns.kdeplot(data=eval_df[eval_df['is_match'] == 0], x='lexical_similarity', fill=True,
                color='red', label='Non-Matches', ax=axes[1], alpha=0.5, bw_adjust=.9,  clip=(0.0, 1.0))
    axes[1].set_title('Lexical Similarity', fontsize=23)
    #axes[1].set_xlabel('Weighted Similarity Score', fontsize=23)
    axes[1].set_ylabel('Density', fontsize=23)
    axes[1].set_xlim(0, 1.1)
    axes[1].set_ylim(0, ylim) # Adjust '10' up or down depending on your dataa
    axes[0].set(xlabel=None)
    axes[1].set(xlabel=None)
    fig.supxlabel('Normalized Similarity Scores', fontsize=24, y=0.08)
    axes[1].tick_params(axis='both', which='major', labelsize=23)
    axes[1].legend(  fontsize=20)

    # Dynamic Title
    weight_str = " | ".join([f"{a}-{b}: {w}" for a, b, w in text_features + exact_match_features])
    #plt.suptitle(f"{dataset_name} Separability Analysis",
     #             fontweight='bold', color='white', y=1.05, fontsize=23)

    plt.tight_layout()
    #plt.show()
    plt.savefig(
      f"{dataset_name}.pdf",
      dpi=600,
      bbox_inches="tight",
      format="pdf"
    )
    
    # Print stats
    print("\n--- SEPARATION STATISTICS ---")
    mean_sem_match = eval_df[eval_df['is_match']==1]['semantic_similarity'].mean()
    mean_sem_non = eval_df[eval_df['is_match']==0]['semantic_similarity'].mean()
    print(f"Semantic Gap (Higher is better): {mean_sem_match - mean_sem_non:.3f}")

    mean_lex_match = eval_df[eval_df['is_match']==1]['lexical_similarity'].mean()
    mean_lex_non = eval_df[eval_df['is_match']==0]['lexical_similarity'].mean()
    print(f"Lexical Gap (Higher is better): {mean_lex_match - mean_lex_non:.3f}\n")

    return eval_df


'''
wdc1_df = pd.read_csv(f"{BASE_PATH}WDC_tableA_filtered.csv", encoding='latin1')
wdc2_df = pd.read_csv(f"{BASE_PATH}WDC_tableB_filtered.csv", encoding='latin1')
if 'id' in wdc1_df.columns:
     wdc1_df = wdc1_df.rename(columns={'id': 'id1'})
if 'id' in wdc2_df.columns:
     wdc2_df = wdc2_df.rename(columns={'id': 'id2'})

truth_df = pd.read_csv(f"{BASE_PATH}WDC_truth.csv")

wdc_eval_results = plot_er_separability(
     df_a=wdc1_df,
     df_b=wdc2_df,
     truth_df=truth_df,
     id_col_a='id1',
     id_col_b='id2',
     dataset_name="WDC-Products Benchmark",
     # Text features get vectorized and embedded
     text_features=[
         ('brand', 'brand', 0.1),
         ('title', 'title', 0.9)
     ],
     ylim=18
     # Exact features bypass text modeling and do direct comparison
     #exact_match_features=[
     #    ('price', 'price', 0.1)
     #]
)








abt_df = pd.read_csv(f"{BASE_PATH}Abt.csv", encoding='latin1')
buy_df = pd.read_csv(f"{BASE_PATH}Buy.csv", encoding='latin1')
if 'id' in abt_df.columns:
    abt_df = abt_df.rename(columns={'id': 'idAbt'})
if 'id' in buy_df.columns:
    buy_df = buy_df.rename(columns={'id': 'idBuy'})

truth_df = pd.read_csv(f"{BASE_PATH}truth_abt_buy.csv")

abt_eval_results = plot_er_separability(
    df_a=abt_df,
    df_b=buy_df,
    truth_df=truth_df,
    id_col_a='idAbt',
    id_col_b='idBuy',
    dataset_name="Abt-Buy Benchmark",
    # Text features get vectorized and embedded
    text_features=[
        ('name', 'name', 0.9),
        ('description', 'description', 0.1)
    ],
    ylim=19
    # Exact features bypass text modeling and do direct comparison
    #exact_match_features=[
    #    ('price', 'price', 0.1)
    #]
)



amazon_df = pd.read_csv(f"{BASE_PATH}Amazon.csv", encoding='latin1')
google_df = pd.read_csv(f"{BASE_PATH}GoogleProducts.csv", encoding='latin1')
if 'id' in amazon_df.columns:
    amazon_df = amazon_df.rename(columns={'id': 'idAmazon'})
if 'id' in google_df.columns:
    google_df = google_df.rename(columns={'id': 'idGoogle'})

truth_df = pd.read_csv(f"{BASE_PATH}truth_amazon_google.csv")
amazon_google_results = plot_er_separability(
    df_a=amazon_df,
    df_b=google_df,
    truth_df=truth_df,
    id_col_a='idAmazon', # Replace with actual Scholar ID col
    id_col_b='idGoogle',    # Replace with actual DBLP ID col
    dataset_name="Amazon-Google Benchmark",
    text_features=[
        ('name', 'name', 0.9),           # E.g., if both are named 'title'
        ('description','description', 0.1)
    ],
    ylim=12
)


amazon_df = pd.read_csv(f"{BASE_PATH}amazon_products.csv", encoding='latin1')
walmart_df = pd.read_csv(f"{BASE_PATH}walmart_products.csv", encoding='latin1')
if 'id' in amazon_df.columns:
    amazon_df = amazon_df.rename(columns={'id': 'id1'})
if 'id' in walmart_df.columns:
    walmart_df = walmart_df.rename(columns={'id': 'id2'})
truth_df = pd.read_csv(f"{BASE_PATH}truth_amazon_walmart.tsv", sep="\t", encoding="unicode_escape", keep_default_na=False)

amazon_df['id1'] = pd.to_numeric(amazon_df['id1'], errors='coerce')
amazon_df.dropna(subset=['id1'], inplace=True)
amazon_df['id1'] = amazon_df['id1'].astype(int)
walmart_df['id2'] = pd.to_numeric(walmart_df['id2'], errors='coerce')
walmart_df.dropna(subset=['id2'], inplace=True)
walmart_df['id2'] = walmart_df['id2'].astype(int)

amazon_df.reset_index(drop=True, inplace=True)
walmart_df.reset_index(drop=True, inplace=True)


truth_df.dropna(subset=["id1", "id2"], inplace=True)
truth_df["id1"] = truth_df["id1"].astype(int)
truth_df["id2"] = truth_df["id2"].astype(int)
valid_ids_a = set(amazon_df['id1'].values)
valid_ids_b = set(walmart_df['id2'].values)
truth_df = truth_df[truth_df["id2"].isin(valid_ids_b) & truth_df["id1"].isin(valid_ids_a)]
#amazon_df.set_index('id1', inplace=True)
#walmart_df.set_index('id2', inplace=True)



amazon_walmart_results = plot_er_separability(
    df_a=amazon_df,
    df_b=walmart_df,
    truth_df=truth_df,
    id_col_a='id1',
    id_col_b='id2',
    dataset_name="Amazon-Walmart Benchmark",
    text_features=[
        ('title', 'title', 0.6),           # E.g., if both are named 'title'
        ('shortdescr','shortdescr', 0.3),
        ('longdescr','longdescr', 0.1),
    ],
    ylim=17
)
'''



reta_df = pd.read_csv(f"{BASE_PATH}retailer_A.csv", encoding='utf-8')
retb_df = pd.read_csv(f"{BASE_PATH}retailer_B.csv", encoding='utf-8')
if 'id' in reta_df.columns:
     reta_df = reta_df.rename(columns={'id': 'idA'})
if 'id' in retb_df.columns:
     retb_df = retb_df.rename(columns={'id': 'idB'})

truth_df = pd.read_csv(f"{BASE_PATH}truth_retailers.csv")

abt_eval_results = plot_er_separability(
     df_a=reta_df,
     df_b=retb_df,
     truth_df=truth_df,
     id_col_a='idA',
     id_col_b='idB',
     dataset_name="Retailers Benchmark",
     # Text features get vectorized and embedded
     text_features=[
         ('name', 'name', 1.0)
     ],
     ylim=22
     # Exact features bypass text modeling and do direct comparison
     #exact_match_features=[
     #    ('price', 'price', 0.1)
     #]
)


