"""RETECO Track 1a pipeline exported from the Kaggle notebook.

Run in an environment with internet access and the dependencies in requirements.txt.
The notebook is the canonical, documented workflow. This script preserves code-cell order.
"""
from IPython.display import display


# ===== Original notebook code cell 2 =====
# Kaggle settings: Internet ON; GPU accelerator recommended.
RUN_SCOPE = "smoke"       # CHANGE TO "all" FOR THE FINAL 13-DOMAIN EXPERIMENT
RUN_OFFICIAL_BASELINE = True  # requires Java 21 + Pyserini; see baseline cell

SEED = 42
DATASET_ID = "DataScience-UIBK/RETECO-SemEval2027"
DATA_REVISION = "main"  # current v1.1 release
DATA_ROOT = "/kaggle/working/reteco_data"
OUTPUT_ROOT = "/kaggle/working/reteco_v3_outputs"

TRACK1_DOMAINS = [
    "bitcoin", "cardano", "economics", "genealogy", "history", "hsm",
    "iota", "law", "monero", "politics", "quant", "travel", "workplace"
]
DOMAINS = ["iota"] if RUN_SCOPE == "smoke" else TRACK1_DOMAINS

BASE_ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
MAX_LENGTH = 256
MAX_DOC_CHARS = 5000
TRAIN_EPOCHS = 4
TRAIN_BATCH_SIZE = 16
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
VALIDATION_FRACTION = 0.15
EARLY_STOPPING_PATIENCE = 2

CANDIDATE_K = 200
TOP_K = 100
RRF_K = 60
TEMPORAL_ALPHA = 0.003
EVAL_BATCH_SIZE = 64
MAX_CORPUS_DOCS = None       # keep None for final experiment; only use a cap for debugging
CACHE_DOCUMENT_EMBEDDINGS = True

import os, sys, json, re, gc, time, math, random, shutil, subprocess, platform, warnings
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATA_ROOT = Path(DATA_ROOT); OUTPUT_ROOT = Path(OUTPUT_ROOT)
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
print("Device:", DEVICE)
if DEVICE == "cuda": print("GPU:", torch.cuda.get_device_name(0))
print("Domains:", DOMAINS)


# ===== Original notebook code cell 4 =====
packages = [
    "huggingface_hub", "sentence-transformers", "transformers", "accelerate",
    "bm25s", "PyStemmer", "faiss-cpu", "pandas", "numpy",
    "matplotlib", "tqdm", "scikit-learn"
]
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *packages])
print("Core packages installed. Restart the Kaggle session only if the runtime asks you to.")


# ===== Original notebook code cell 6 =====
from huggingface_hub import snapshot_download
DATA_ROOT.mkdir(parents=True, exist_ok=True)

snapshot_download(
    repo_id=DATASET_ID,
    repo_type="dataset",
    revision=DATA_REVISION,
    local_dir=str(DATA_ROOT),
    allow_patterns=["track1_tempo/**", "split_manifest.json"],
    resume_download=True,
)

TRACK_ROOT = DATA_ROOT / "track1_tempo"
missing_domains = [d for d in DOMAINS if not (TRACK_ROOT / d / "documents.jsonl").exists()]
if missing_domains:
    raise FileNotFoundError(f"Missing Track 1 domains/files after download: {missing_domains}")
print("Verified domains:", len(DOMAINS))
print("Data root:", DATA_ROOT)


# ===== Original notebook code cell 8 =====
def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip(): continue
            try: rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSON at {path}:{line_no}: {exc}")
    return rows

def clean_text(value):
    if not isinstance(value, str): return ""
    return re.sub(r"\s+", " ", value).strip()

def load_qrels(path):
    qrels = defaultdict(dict)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) == 4:
                qid, _, did, rel = p
                qrels[str(qid)][str(did)] = int(rel)
    return dict(qrels)

# Per-domain metadata and query counts. Avoid loading every large corpus at once.
domain_stats = []
all_train_records = []
for domain in DOMAINS:
    ddir = TRACK_ROOT / domain
    tr = read_jsonl(ddir / "examples_train.jsonl")
    dv = read_jsonl(ddir / "examples_dev.jsonl")
    qr_tr = load_qrels(ddir / "qrels_train.txt")
    qr_dv = load_qrels(ddir / "qrels_dev.txt")
    doc_count = sum(1 for ln in open(ddir / "documents.jsonl", encoding="utf-8") if ln.strip())
    domain_stats.append({
        "domain": domain, "documents": doc_count,
        "train_queries": len(tr), "dev_queries": len(dv),
        "train_qrels_topics": len(qr_tr), "dev_qrels_topics": len(qr_dv),
        "train_positive_judgments": sum(sum(v > 0 for v in x.values()) for x in qr_tr.values()),
        "dev_positive_judgments": sum(sum(v > 0 for v in x.values()) for x in qr_dv.values()),
    })
    all_train_records.append({"domain": domain, "examples": tr, "qrels": qr_tr})

domain_stats_df = pd.DataFrame(domain_stats)
display(domain_stats_df)
print("Total Track 1 documents:", f"{domain_stats_df.documents.sum():,}")
print("Total train/dev queries:", int(domain_stats_df.train_queries.sum()), "/", int(domain_stats_df.dev_queries.sum()))


# ===== Original notebook code cell 10 =====
fig, ax = plt.subplots(figsize=(11, 4))
domain_stats_df.sort_values("documents").plot(x="domain", y="documents", kind="bar", ax=ax, legend=False)
ax.set_title("Track 1 corpus size by domain"); ax.set_ylabel("Documents"); ax.set_xlabel("Domain")
plt.xticks(rotation=45, ha="right"); plt.tight_layout(); plt.show()

fig, ax = plt.subplots(figsize=(11, 4))
domain_stats_df.set_index("domain")[["train_queries", "dev_queries"]].plot(kind="bar", ax=ax)
ax.set_title("Train/dev query counts by domain"); ax.set_ylabel("Queries")
plt.xticks(rotation=45, ha="right"); plt.tight_layout(); plt.show()

assert set(DOMAINS).issubset(set(domain_stats_df.domain))
assert (domain_stats_df.documents > 0).all()


# ===== Original notebook code cell 12 =====
train_groups = []
for item in all_train_records:
    domain = item["domain"]
    ddir = TRACK_ROOT / domain
    query_map = {str(x["id"]): clean_text(x.get("query", "")) for x in item["examples"]}
    qrels = item["qrels"]
    wanted = {did for rels in qrels.values() for did, rel in rels.items() if rel > 0}
    docs_by_qid = defaultdict(list)
    for qid, rels in qrels.items():
        if qid in query_map and query_map[qid]:
            docs_by_qid[qid] = [did for did, rel in rels.items() if rel > 0]
    # Read the corpus once and retain only gold-positive text for training.
    found_text = {}
    with open(ddir / "documents.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            row = json.loads(line)
            did = str(row.get("id", row.get("doc_id", "")))
            if did in wanted:
                txt = clean_text(row.get("content", row.get("text", "")))
                if txt: found_text[did] = txt[:MAX_DOC_CHARS]
    for qid, positives in docs_by_qid.items():
        usable = [found_text[d] for d in positives if d in found_text]
        if usable:
            train_groups.append({
                "key": f"{domain}::{qid}",
                "query": query_map[qid],
                "positive_docs": usable,
                "domain": domain,
            })
    del found_text
    gc.collect()

print("Train query groups:", len(train_groups))
print("Positive query-document pairs available:", sum(len(x["positive_docs"]) for x in train_groups))
assert len(train_groups) >= 2, "Need at least two train query groups for contrastive training."


# ===== Original notebook code cell 14 =====
from sentence_transformers import SentenceTransformer
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
import torch.nn.functional as F

random.shuffle(train_groups)
keys = [x["key"] for x in train_groups]
if len(keys) >= 20:
    n_val = max(2, int(len(keys) * VALIDATION_FRACTION))
else:
    n_val = 0  # smoke-test domains may be too small for a meaningful query-level validation split
val_keys = set(keys[:n_val])
train_records = [x for x in train_groups if x["key"] not in val_keys]
val_records = [x for x in train_groups if x["key"] in val_keys]
print(f"Train queries: {len(train_records)} | Validation queries: {len(val_records)}")

class QueryPositiveDataset(Dataset):
    def __init__(self, records): self.records = records
    def __len__(self): return len(self.records)
    def __getitem__(self, idx):
        r = self.records[idx]
        return r["query"], random.choice(r["positive_docs"])

def collate_pairs(batch):
    return [x[0] for x in batch], [x[1] for x in batch]

train_ds = QueryPositiveDataset(train_records)
train_loader = DataLoader(train_ds, batch_size=min(TRAIN_BATCH_SIZE, len(train_ds)),
                          shuffle=True, drop_last=False, num_workers=0, collate_fn=collate_pairs)
val_loader = None
if len(val_records) >= 2:
    val_ds = QueryPositiveDataset(val_records)
    val_loader = DataLoader(val_ds, batch_size=min(TRAIN_BATCH_SIZE, len(val_ds)),
                            shuffle=False, drop_last=False, num_workers=0, collate_fn=collate_pairs)

dense_model = SentenceTransformer(BASE_ENCODER, device=DEVICE)
dense_model.max_seq_length = MAX_LENGTH
optimizer = AdamW(dense_model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

def tensor_features(texts):
    # Recent Sentence Transformers versions may include non-tensor metadata (e.g. raw text).
    # Only model input tensors should be moved to the device and passed through the encoder.
    raw = dense_model.tokenize(list(texts))
    return {k: v.to(DEVICE) for k, v in raw.items() if torch.is_tensor(v)}

def contrastive_batch_loss(queries, documents, train_mode=False):
    qf = tensor_features(queries)
    df = tensor_features(documents)
    qe = F.normalize(dense_model(qf)["sentence_embedding"], p=2, dim=1)
    de = F.normalize(dense_model(df)["sentence_embedding"], p=2, dim=1)
    logits = (qe @ de.T) * 20.0
    labels = torch.arange(len(queries), device=DEVICE)
    return F.cross_entropy(logits, labels)

history = []
best_val = float("inf")
best_state = None
bad_epochs = 0
start_train = time.time()
for epoch in range(TRAIN_EPOCHS):
    dense_model.train(); train_losses = []
    for qs, ds in tqdm(train_loader, desc=f"Train epoch {epoch+1}/{TRAIN_EPOCHS}"):
        if len(qs) < 2: continue
        optimizer.zero_grad(set_to_none=True)
        loss = contrastive_batch_loss(qs, ds, train_mode=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(dense_model.parameters(), 1.0)
        optimizer.step()
        train_losses.append(float(loss.detach().cpu()))
    train_loss = float(np.mean(train_losses)) if train_losses else float("nan")

    val_loss = None
    if val_loader is not None:
        dense_model.eval(); vals = []
        with torch.no_grad():
            for qs, ds in val_loader:
                if len(qs) < 2: continue
                vals.append(float(contrastive_batch_loss(qs, ds).cpu()))
        val_loss = float(np.mean(vals)) if vals else None
    monitor = val_loss if val_loss is not None else train_loss
    history.append({"epoch": epoch+1, "train_loss": train_loss, "validation_loss": val_loss})
    print(f"Epoch {epoch+1}: train={train_loss:.4f} | validation={val_loss if val_loss is not None else 'N/A'}")

    if monitor < best_val:
        best_val = monitor
        best_state = {k: v.detach().cpu().clone() for k, v in dense_model.state_dict().items()}
        bad_epochs = 0
    else:
        bad_epochs += 1
        if bad_epochs >= EARLY_STOPPING_PATIENCE:
            print("Early stopping triggered."); break

if best_state is not None:
    dense_model.load_state_dict(best_state)
TRAINING_SECONDS = time.time() - start_train
MODEL_DIR = OUTPUT_ROOT / "dense_encoder_best"
dense_model.save(str(MODEL_DIR))
history_df = pd.DataFrame(history)
display(history_df)
history_df.to_csv(OUTPUT_ROOT / "training_history.csv", index=False)

plt.figure(figsize=(7,4))
plt.plot(history_df.epoch, history_df.train_loss, marker="o", label="Train loss")
if history_df.validation_loss.notna().any():
    plt.plot(history_df.epoch, history_df.validation_loss, marker="o", label="Validation loss")
plt.xlabel("Epoch"); plt.ylabel("Contrastive cross-entropy loss")
plt.title("Dense bi-encoder training curve"); plt.legend(); plt.grid(alpha=.25); plt.show()
print(f"Training time: {TRAINING_SECONDS/60:.2f} minutes")


# ===== Original notebook code cell 16 =====
RETECO_REPO = Path("/kaggle/working/RETECO")
if not RETECO_REPO.exists():
    subprocess.run(["git", "clone", "https://github.com/DataScienceUIBK/RETECO.git", str(RETECO_REPO)], check=True)
STARTER = RETECO_REPO / "starter_kit"
SCORER_SCRIPT = STARTER / "scorer.py"
assert SCORER_SCRIPT.exists(), "Could not locate official RETECO scorer.py"
print("Starter kit:", STARTER)


# ===== Original notebook code cell 18 =====
YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")

def years_in(text):
    return sorted({int(x) for x in YEAR_RE.findall(text or "")})

def temporal_match_score(query, doc_years):
    q = (query or "").lower()
    qyears = years_in(q)
    if not qyears or not doc_years: return 0.0
    if len(qyears) >= 2 and ("between" in q or "from" in q):
        lo, hi = min(qyears), max(qyears)
        return float(any(lo <= y <= hi for y in doc_years))
    anchor = qyears[0]
    if "before" in q or "prior to" in q or "until" in q:
        return float(any(y <= anchor for y in doc_years))
    if "after" in q or "since" in q or "following" in q:
        return float(any(y >= anchor for y in doc_years))
    if "during" in q or "in " + str(anchor) in q or "by " + str(anchor) in q:
        return float(anchor in doc_years)
    return len(set(qyears) & set(doc_years)) / max(1, len(set(qyears)))

def rrf_fuse(rank_lists, rrf_k=RRF_K, top_k=TOP_K):
    scores = defaultdict(float)
    for ranked in rank_lists:
        for rank, (doc_id, _) in enumerate(ranked, 1):
            scores[doc_id] += 1.0 / (rrf_k + rank)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:top_k]

def temporal_rerank(query, candidates, doc_year_map, alpha=TEMPORAL_ALPHA, top_k=TOP_K):
    rescored = []
    for did, base in candidates:
        feature = temporal_match_score(query, doc_year_map.get(did, []))
        rescored.append((did, float(base) + alpha * feature))
    return sorted(rescored, key=lambda x: (-x[1], x[0]))[:top_k]

def write_trec_run(predictions, path, tag):
    with open(path, "w", encoding="utf-8") as f:
        for qid, ranked in predictions.items():
            seen = set(); rank = 0
            for did, score in ranked:
                if did in seen: continue
                seen.add(did); rank += 1
                f.write(f"{qid} Q0 {did} {rank} {float(score):.8f} {tag}\n")


# ===== Original notebook code cell 20 =====
import bm25s
import Stemmer
import faiss

all_domain_metrics = []
all_domain_runs = {}
all_error_records = []

for domain in DOMAINS:
    print("\n" + "="*90 + f"\nDOMAIN: {domain}\n" + "="*90)
    ddir = TRACK_ROOT / domain
    out_dir = OUTPUT_ROOT / domain
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load full domain corpus (the same complete corpus is used for train and dev retrieval).
    doc_ids, doc_texts, doc_year_map = [], [], {}
    with open(ddir / "documents.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            row = json.loads(line)
            did = str(row.get("id", row.get("doc_id", "")))
            txt = clean_text(row.get("content", row.get("text", "")))
            if not did or not txt: continue
            if MAX_CORPUS_DOCS is not None and len(doc_ids) >= MAX_CORPUS_DOCS: break
            doc_ids.append(did); doc_texts.append(txt)
            doc_year_map[did] = years_in(txt)
    if len(doc_ids) == 0: raise ValueError(f"No documents loaded for {domain}")
    if len(set(doc_ids)) != len(doc_ids): raise ValueError(f"Duplicate document IDs in {domain}")
    doc_id_to_idx = {d:i for i,d in enumerate(doc_ids)}
    print(f"Corpus loaded: {len(doc_ids):,} docs")

    dev_examples = read_jsonl(ddir / "examples_dev.jsonl")
    dev_queries = [{"id": str(x["id"]), "query": clean_text(x["query"])}
                   for x in dev_examples if clean_text(x.get("query", ""))]
    qrels_dev = load_qrels(ddir / "qrels_dev.txt")
    # Include all judged topics; absent predictions are handled as zero by the official scorer.
    dev_queries = [q for q in dev_queries if q["id"] in qrels_dev]
    print("Dev queries:", len(dev_queries), "| qrels topics:", len(qrels_dev))

    # 8.1 Local lexical BM25 baseline (bm25s; not the organizers' Lucene reference).
    t0 = time.time()
    bm25_tokens = bm25s.tokenize(doc_texts, stopwords="en", stemmer=Stemmer.Stemmer("english"))
    bm25_index = bm25s.BM25(method="lucene")
    bm25_index.index(bm25_tokens, show_progress=True)
    bm25_run = {}
    q_tokens = bm25s.tokenize([q["query"] for q in dev_queries], stopwords="en", stemmer=Stemmer.Stemmer("english"))
    bm_results, bm_scores = bm25_index.retrieve(q_tokens, k=min(CANDIDATE_K, len(doc_ids)))
    for qi, q in enumerate(dev_queries):
        pairs = []
        for ix, sc in zip(bm_results[qi], bm_scores[qi]):
            ix = int(ix)
            if ix >= 0: pairs.append((doc_ids[ix], float(sc)))
        bm25_run[q["id"]] = pairs[:TOP_K]
    bm25_seconds = time.time() - t0
    del bm25_tokens, bm25_index, bm_results, bm_scores, q_tokens
    gc.collect()

    # 8.2 Dense FAISS retrieval. Embeddings are cached per domain for resumability.
    emb_path = out_dir / "doc_embeddings.npy"
    ids_path = out_dir / "doc_ids.json"
    use_cache = False
    if CACHE_DOCUMENT_EMBEDDINGS and emb_path.exists() and ids_path.exists():
        try:
            cached_ids = json.load(open(ids_path, "r", encoding="utf-8"))
            use_cache = cached_ids == doc_ids
        except Exception: use_cache = False
    if use_cache:
        doc_embeddings = np.load(emb_path, mmap_mode="r")
        print("Loaded cached embeddings:", doc_embeddings.shape)
    else:
        doc_embeddings = dense_model.encode(
            [x[:MAX_DOC_CHARS] for x in doc_texts], batch_size=EVAL_BATCH_SIZE,
            show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=True
        ).astype("float32")
        if CACHE_DOCUMENT_EMBEDDINGS:
            np.save(emb_path, doc_embeddings)
            json.dump(doc_ids, open(ids_path, "w", encoding="utf-8"))
    dense_index = faiss.IndexFlatIP(int(doc_embeddings.shape[1]))
    dense_index.add(np.asarray(doc_embeddings, dtype="float32"))
    q_emb = dense_model.encode([q["query"] for q in dev_queries], batch_size=EVAL_BATCH_SIZE,
                               show_progress_bar=True, convert_to_numpy=True,
                               normalize_embeddings=True).astype("float32")
    de_scores, de_indices = dense_index.search(q_emb, min(CANDIDATE_K, len(doc_ids)))
    dense_run = {}
    for qi, q in enumerate(dev_queries):
        dense_run[q["id"]] = [(doc_ids[int(ix)], float(sc)) for ix, sc in zip(de_indices[qi], de_scores[qi]) if int(ix) >= 0][:CANDIDATE_K]

    # 8.3 Controlled variants: BM25, Dense, Hybrid, Hybrid + temporal feature.
    hybrid_run, temporal_run = {}, {}
    qmap = {q["id"]: q["query"] for q in dev_queries}
    for qid in qmap:
        fused = rrf_fuse([bm25_run.get(qid, []), dense_run.get(qid, [])], top_k=CANDIDATE_K)
        hybrid_run[qid] = fused[:TOP_K]
        temporal_run[qid] = temporal_rerank(qmap[qid], fused, doc_year_map, alpha=TEMPORAL_ALPHA, top_k=TOP_K)

    runs = {"bm25s": bm25_run, "dense_finetuned": dense_run,
            "hybrid_rrf": hybrid_run, "hybrid_temporal": temporal_run}
    all_domain_runs[domain] = runs
    timing = {"bm25s_seconds": bm25_seconds}

    for method, predictions in runs.items():
        run_path = out_dir / f"run_1a_dev_{method}.trec"
        write_trec_run(predictions, run_path, method)
        timing[method + "_queries"] = len(predictions)
    json.dump(timing, open(out_dir / "timing.json", "w"), indent=2)

    # Keep per-domain IDs and query text for error inspection; no document corpus retained.
    del doc_texts, doc_embeddings, dense_index, q_emb, de_scores, de_indices, doc_id_to_idx
    gc.collect()
    if DEVICE == "cuda": torch.cuda.empty_cache()

print("Finished retrieval for domains:", list(all_domain_runs))


# ===== Original notebook code cell 22 =====
import subprocess, json

def score_with_official_scorer(run_path, qrels_path, steps_path):
    cmd = [sys.executable, str(SCORER_SCRIPT), "--track", "1",
           "--run", str(run_path), "--qrels", str(qrels_path),
           "--steps", str(steps_path), "--json"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Official scorer failed:\n{proc.stderr}\n{proc.stdout}")
    return json.loads(proc.stdout)

metric_records = []
for domain in DOMAINS:
    ddir = TRACK_ROOT / domain
    out_dir = OUTPUT_ROOT / domain
    for method in ["bm25s", "dense_finetuned", "hybrid_rrf", "hybrid_temporal"]:
        run_path = out_dir / f"run_1a_dev_{method}.trec"
        scores = score_with_official_scorer(run_path, ddir / "qrels_dev.txt", ddir / "steps_dev.jsonl")
        metric_records.append({"domain": domain, "system": method, **scores})

metrics_df = pd.DataFrame(metric_records)
display(metrics_df[["domain", "system", "nDCG@10", "TP@10", "TR@10", "TC@10", "NDCG|FC@10", "num_topics", "missing_topics"]])
metrics_df.to_csv(OUTPUT_ROOT / "per_domain_official_metrics.csv", index=False)

macro_df = (metrics_df.groupby("system")[["nDCG@10", "TP@10", "TR@10", "TC@10", "NDCG|FC@10"]]
            .mean().reset_index())
macro_df["domains_evaluated"] = len(DOMAINS)
macro_df = macro_df.sort_values("nDCG@10", ascending=False)
display(macro_df)
macro_df.to_csv(OUTPUT_ROOT / "macro_official_metrics.csv", index=False)


# ===== Original notebook code cell 24 =====
official_baseline_status = {"requested": bool(RUN_OFFICIAL_BASELINE), "success": False, "message": "Skipped by configuration"}
if RUN_OFFICIAL_BASELINE:
    try:
        java = subprocess.run(["java", "-version"], capture_output=True, text=True)
        print(java.stderr or java.stdout)
        if java.returncode != 0 or "21." not in (java.stderr + java.stdout):
            raise RuntimeError("A Java 21 JDK is required by the organizers' Pyserini/Lucene reference baseline. Install JDK 21 and set JAVA_HOME/JVM_PATH, then rerun this cell.")
        # Install the exact starter-kit dependencies only after confirming Java.
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-r", str(STARTER / "requirements.txt")])
        env = os.environ.copy()
        java_bin = shutil.which("java")
        java_home = str(Path(os.path.realpath(java_bin)).parent.parent)
        env["JAVA_HOME"] = java_home
        env["PATH"] = str(Path(java_home) / "bin") + os.pathsep + env.get("PATH", "")
        jvm_candidates = [Path(java_home) / "lib/server/libjvm.so", Path(java_home) / "lib/server/libjvm.dylib"]
        for candidate in jvm_candidates:
            if candidate.exists(): env["JVM_PATH"] = str(candidate); break
        cmd = [sys.executable, str(STARTER / "official_baseline.py"),
               "--data", str(DATA_ROOT), "--out", str(OUTPUT_ROOT / "official_baseline"),
               "--track1", *DOMAINS, "--splits", "dev"]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        print(proc.stdout[-12000:])
        if proc.returncode != 0: raise RuntimeError(proc.stderr[-6000:])
        official_baseline_status = {"requested": True, "success": True, "message": "Organizers' Lucene/Pyserini baseline completed."}
    except Exception as exc:
        official_baseline_status = {"requested": True, "success": False, "message": str(exc)}
        print("OFFICIAL BASELINE NOT COMPLETED:", exc)
else:
    print("RUN_OFFICIAL_BASELINE=False. Set it to True and rerun this cell when Java 21 is available.")

json.dump(official_baseline_status, open(OUTPUT_ROOT / "official_baseline_status.json", "w"), indent=2)
print(official_baseline_status)


# ===== Original notebook code cell 26 =====
if official_baseline_status.get("success"):
    official_rows = []
    official_root = OUTPUT_ROOT / "official_baseline" / "track1_tempo"
    for domain in DOMAINS:
        run_path = official_root / domain / "run_1a_dev.trec"
        if not run_path.exists():
            print("Missing official baseline run:", run_path); continue
        ddir = TRACK_ROOT / domain
        s = score_with_official_scorer(run_path, ddir / "qrels_dev.txt", ddir / "steps_dev.jsonl")
        official_rows.append({"domain": domain, "system": "official_lucene_bm25", **s})
    if official_rows:
        official_df = pd.DataFrame(official_rows)
        official_macro = official_df[["nDCG@10", "TP@10", "TR@10", "TC@10", "NDCG|FC@10"]].mean().to_dict()
        official_macro["system"] = "official_lucene_bm25"
        comparison = pd.concat([macro_df, pd.DataFrame([official_macro])], ignore_index=True)
        comparison = comparison.sort_values("nDCG@10", ascending=False)
        display(comparison)
        comparison.to_csv(OUTPUT_ROOT / "comparison_with_official_baseline.csv", index=False)
else:
    print("No official Lucene baseline scores available. The bm25s baseline remains a local baseline only.")


# ===== Original notebook code cell 28 =====
# Ablation table already computed with the official scorer.
ablations = macro_df.copy()
ablations["delta_vs_bm25s"] = ablations["nDCG@10"] - float(
    ablations.loc[ablations.system == "bm25s", "nDCG@10"].iloc[0]
)
display(ablations)
ablations.to_csv(OUTPUT_ROOT / "ablation_summary.csv", index=False)

plt.figure(figsize=(9,4))
plt.bar(ablations.system, ablations["nDCG@10"])
plt.ylabel("Macro nDCG@10"); plt.title("RETECO Track 1a — Ablation comparison across domains")
plt.xticks(rotation=20, ha="right"); plt.tight_layout(); plt.show()


# ===== Original notebook code cell 30 =====
def read_trec_run(path):
    run = defaultdict(list)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) == 6:
                qid, _, did, rank, score, _ = p
                run[qid].append((int(rank), float(score), did))
    for qid in run:
        rows = sorted(run[qid], key=lambda z: z[2], reverse=True)
        rows = sorted(rows, key=lambda z: -z[1])
        run[qid] = [x[2] for x in rows]
    return dict(run)

def binary_ndcg_at_10(ranked_ids, relevant_ids, k=10):
    rel = set(relevant_ids)
    dcg = sum((1.0 / math.log2(i + 2)) for i, did in enumerate(ranked_ids[:k]) if did in rel)
    ideal_n = min(len(rel), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_n))
    return dcg / idcg if idcg else 0.0

error_summary = []
for domain in DOMAINS:
    ddir = TRACK_ROOT / domain
    qrels = load_qrels(ddir / "qrels_dev.txt")
    examples = {str(x["id"]): x for x in read_jsonl(ddir / "examples_dev.jsonl")}
    best_method = macro_df.iloc[0]["system"]
    # If official baseline wins, inspect our best developed system instead; official runs are separately comparable.
    if best_method == "official_lucene_bm25": best_method = "hybrid_temporal"
    run_path = OUTPUT_ROOT / domain / f"run_1a_dev_{best_method}.trec"
    if not run_path.exists(): continue
    ranked = read_trec_run(run_path)
    for qid, rels in qrels.items():
        score = binary_ndcg_at_10(ranked.get(qid, []), [d for d,r in rels.items() if r > 0])
        error_summary.append({"domain": domain, "query_id": qid, "system": best_method,
                              "nDCG@10": score, "query": examples.get(qid, {}).get("query", ""),
                              "retrieved": ranked.get(qid, [])[:10],
                              "gold": [d for d,r in rels.items() if r > 0]})

error_df = pd.DataFrame(error_summary).sort_values("nDCG@10")
display(error_df[["domain", "query_id", "nDCG@10", "query"]].head(20))
error_df.head(100).drop(columns=["retrieved", "gold"]).to_csv(OUTPUT_ROOT / "lowest_scoring_queries.csv", index=False)

# Show a few concrete examples with document previews. Only fetch IDs needed for these examples.
for _, row in error_df.head(3).iterrows():
    print("\n" + "="*90)
    print("DOMAIN:", row.domain, "| QUERY:", row.query_id, "| nDCG@10:", round(row["nDCG@10"], 4))
    print("QUERY:", row["query"])
    needed = set(row["gold"][:3]) | set(row["retrieved"][:5])
    previews = {}
    with open(TRACK_ROOT / row.domain / "documents.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            rec = json.loads(line); did = str(rec.get("id", rec.get("doc_id", "")))
            if did in needed:
                previews[did] = clean_text(rec.get("content", rec.get("text", "")))[:500]
                if len(previews) == len(needed): break
    print("GOLD EVIDENCE:")
    for did in row["gold"][:3]: print("\n[GOLD]", did, "\n", previews.get(did, "[not found in loaded corpus]"))
    print("RETRIEVED EVIDENCE:")
    for did in row["retrieved"][:5]: print("\n[RETRIEVED]", did, "\n", previews.get(did, "[not found in loaded corpus]"))


# ===== Original notebook code cell 32 =====
# Lightweight format validation (the official format_checker.py is also available in starter_kit).
format_checks = []
for domain in DOMAINS:
    ddir = TRACK_ROOT / domain
    valid_qids = set(load_qrels(ddir / "qrels_dev.txt"))
    valid_docs = set()
    with open(ddir / "documents.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line); valid_docs.add(str(row.get("id", row.get("doc_id", ""))))
    for method in ["bm25s", "dense_finetuned", "hybrid_rrf", "hybrid_temporal"]:
        path = OUTPUT_ROOT / domain / f"run_1a_dev_{method}.trec"
        seen = defaultdict(set); errors = []
        with open(path, "r", encoding="utf-8") as f:
            for ln, line in enumerate(f, 1):
                p = line.split()
                if len(p) != 6: errors.append(f"line {ln}: expected 6 columns"); continue
                qid, _, did, rank, score, tag = p
                if qid not in valid_qids: errors.append(f"line {ln}: unknown qid {qid}")
                if did not in valid_docs: errors.append(f"line {ln}: unknown docid {did}")
                if did in seen[qid]: errors.append(f"line {ln}: duplicate doc {did}")
                seen[qid].add(did)
                if int(rank) < 1 or not math.isfinite(float(score)): errors.append(f"line {ln}: invalid rank/score")
        format_checks.append({"domain": domain, "system": method, "valid": len(errors)==0,
                              "errors": "; ".join(errors[:3])})
format_df = pd.DataFrame(format_checks)
display(format_df)
assert format_df.valid.all(), "One or more TREC run files failed validation."


# ===== Original notebook code cell 34 =====
config = {
    "task": "RETECO SemEval-2027 Track 1 Sub-track 1a",
    "dataset_id": DATASET_ID, "dataset_revision": DATA_REVISION,
    "domains": DOMAINS, "run_scope": RUN_SCOPE,
    "encoder": BASE_ENCODER, "max_length": MAX_LENGTH,
    "train_epochs_max": TRAIN_EPOCHS, "train_batch_size": TRAIN_BATCH_SIZE,
    "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY,
    "validation_fraction": VALIDATION_FRACTION, "early_stopping_patience": EARLY_STOPPING_PATIENCE,
    "candidate_k": CANDIDATE_K, "top_k": TOP_K, "rrf_k": RRF_K,
    "temporal_alpha": TEMPORAL_ALPHA, "seed": SEED, "device": DEVICE,
    "training_seconds": TRAINING_SECONDS, "official_baseline": official_baseline_status,
    "corpus_cap": MAX_CORPUS_DOCS,
}
json.dump(config, open(OUTPUT_ROOT / "experiment_config.json", "w", encoding="utf-8"), indent=2)
with open(OUTPUT_ROOT / "environment.txt", "w", encoding="utf-8") as f:
    f.write(subprocess.getoutput(f"{sys.executable} -m pip freeze"))

readme = f"""# RETECO Track 1a — Reproduction Notes\n\n## Task\nRETECO SemEval-2027, Track 1, Sub-track 1a (Temporal Retrieval).\n\n## Data\nDataset: {DATASET_ID} (revision {DATA_REVISION}); Track 1 domains: {', '.join(DOMAINS)}.\nThe corpus is searched in full for both train and dev queries. Public release contains train/dev only; hidden test predictions must be produced only when organizers release the test inputs.\n\n## System variants\n1. BM25s lexical baseline (local baseline; not the official Lucene baseline).\n2. Fine-tuned Sentence Transformers bi-encoder with in-batch negatives.\n3. RRF hybrid of BM25s and dense retrieval.\n4. Hybrid plus interpretable temporal-year feature reranking.\n\n## Evaluation\nOfficial RETECO scorer.py; official ranking metric nDCG@10. Temporal precision, relevance, coverage, and NDCG|FC are diagnostic. Per-domain and macro averages are saved in CSV files.\n\n## Reproduce\n1. Enable Internet and a GPU in Kaggle.\n2. Set RUN_SCOPE='all'.\n3. Run notebook cells from top to bottom.\n4. For the organizers' Lucene/Pyserini baseline, enable RUN_OFFICIAL_BASELINE and provide Java 21.\n5. Inspect `macro_official_metrics.csv`, `comparison_with_official_baseline.csv` (if available), and `ablation_summary.csv`.\n\n## Important limitations\n- The temporal reranker is a heuristic feature ablation and must be described as such.\n- The public dev set is a held-out check, not the hidden SemEval test set.\n- No score is claimed until the notebook is actually executed.\n- Dataset text is CC BY-SA 4.0; RETECO annotations are CC BY 4.0. Preserve attribution and license notices.\n\n## AI-use disclosure\nAI assistance was used to help draft and debug parts of the notebook. The team must verify, understand, test, and disclose the final implementation in accordance with the course and shared-task rules.\n"""
open(OUTPUT_ROOT / "README_reproduction.md", "w", encoding="utf-8").write(readme)

# Zip reproducibility artifacts but omit per-document embedding caches (they can be very large).
import zipfile
zip_path = str(OUTPUT_ROOT) + ".zip"
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as zf:
    for file_path in OUTPUT_ROOT.rglob("*"):
        if file_path.is_file() and file_path.name != "doc_embeddings.npy":
            zf.write(file_path, file_path.relative_to(OUTPUT_ROOT))
print("Output folder:", OUTPUT_ROOT)
print("ZIP archive:", zip_path)
print("Key outputs:", [p.name for p in OUTPUT_ROOT.glob("*.csv")])
