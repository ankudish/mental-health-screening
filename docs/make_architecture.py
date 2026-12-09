"""Draws docs/architecture.png (run: python docs/make_architecture.py)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

C = {"src": "#E8F1FB", "proc": "#FFF4E0", "store": "#E9F7EF", "ml": "#F3E8FB", "serve": "#FDECEC", "mon": "#EEF0F2"}
E = {"src": "#4C78A8", "proc": "#E8A33D", "store": "#3B9B5E", "ml": "#8E5CC2", "serve": "#D45050", "mon": "#6B7280"}

fig, ax = plt.subplots(figsize=(17, 10.5))
ax.set_xlim(0, 170); ax.set_ylim(0, 105); ax.axis("off")


def group(x, y, w, h, title, kind):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.5",
                                fc=C[kind], ec=E[kind], lw=1.4, alpha=0.6, zorder=0))
    ax.text(x + 1, y + h - 1.2, title, fontsize=11, fontweight="bold", color=E[kind], va="top")


def box(x, y, w, h, title, sub="", kind="proc"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1",
                                fc="white", ec=E[kind], lw=1.5, zorder=2))
    ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=9.2, fontweight="bold", zorder=3)
    if sub:
        ax.text(x + w / 2, y + h - 4.3, sub, ha="center", va="top", fontsize=7.4, color="#333", zorder=3,
                linespacing=1.25)
    return (x, y, w, h)


def arrow(a, b, label="", side="r2l", color="#555", ls="-", rad=0.0):
    ax_, ay, aw, ah = a; bx, by, bw, bh = b
    if side == "r2l":
        p1, p2 = (ax_ + aw, ay + ah / 2), (bx, by + bh / 2)
    elif side == "b2t":
        p1, p2 = (ax_ + aw / 2, ay), (bx + bw / 2, by + bh)
    elif side == "t2b":
        p1, p2 = (ax_ + aw / 2, ay + ah), (bx + bw / 2, by)
    else:  # l2r
        p1, p2 = (ax_, ay + ah / 2), (bx + bw, by + bh / 2)
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=12, color=color, lw=1.3, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", zorder=1))
    if label:
        ax.text((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2 + 1.0, label, fontsize=7, ha="center", color=color,
                bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.5), zorder=4)


ax.text(85, 103, "Mental-health screening: architecture of the ML system", ha="center", fontsize=15, fontweight="bold")

# --- sources
group(1, 52, 25, 47, "1. Data sources", "src")
csv = box(3, 80, 21, 14, "Kaggle CSV", "Mental Health Text\nClassification (49.6k + 992)\nhistorical training data", "src")
intake = box(3, 55, 21, 20, "New requests", "new anamnesis texts\nfrom EHR / MIS,\nintake forms, chat\nJSON: text, patient_id\n(real-time)", "src")

# --- processing
group(30, 52, 30, 47, "2. Ingestion & processing", "proc")
etl = box(32, 83.5, 26, 11, "ETL pipeline (Python)", "load -> clean -> dedup ->\nleakage removal -> features", "proc")
lexb = box(32, 69, 26, 12, "Enrichment: lexicon builder", "web scraping NIMH + MedlinePlus\n(public domain) -> 3 x 80 terms\nJSON with version + sha256;\nrebuilt quarterly / on demand", "proc")
prod = box(32, 54, 26, 12.5, "Kafka producer (API)", "POST /anamnesis -> 202;\ncontent routing: priority /\nstandard, key = entity_id,\nidempotent, retries, async", "proc")

# --- streaming
group(30, 3, 30, 45, "3. Streaming (Kafka, KRaft)", "proc")
topics = box(32, 28, 26, 15, "Topics (3 partitions)", "anamnesis.incoming.priority\nanamnesis.incoming.standard\nanamnesis.dlq", "proc")
cons = box(32, 6, 26, 17, "Consumer group", "2 instances of ONE group,\npartitions split between them;\nmanual commit AFTER DB write,\nrewind on failure, DLQ,\nidempotent sink", "serve")

# --- storage
group(64, 3, 38, 96, "4. Storage (PostgreSQL + Redis)", "store")
raw = box(66, 85, 34, 9, "raw.mental_health_posts", "data as in files", "store")
cl = box(66, 74, 34, 9, "cleaned.posts", "normalised text, labels, event_ts", "store")
en = box(66, 63, 34, 9, "enriched.posts", "20 psycholinguistic + lexicon features", "store")
fe = box(66, 52, 34, 9, "features.post_features", "13 selected features + split", "store")
fso = box(66, 38, 34, 10, "Feature store OFFLINE", "text_features_offline, backfill\nSQL functions, point-in-time", "store")
fsr = box(66, 25, 34, 9, "Feature store ONLINE (Redis)", "fs:text_features:<id>", "store")
pred = box(66, 6, 34, 15, "ml.predictions / model_registry\nmonitoring.drift_reports", "\n\nprobabilities, latency, features,\nclinician feedback (true_label)", "store")
for a, b in [(raw, cl), (cl, en), (en, fe)]:
    arrow(a, b, side="b2t", color=E["store"])
arrow(fe, fso, "backfill SQL fn", side="b2t", color=E["store"])
arrow(fso, fsr, "materialize", side="b2t", color=E["store"])

# --- ML
group(106, 52, 30, 47, "5. ML training & evaluation", "ml")
train = box(108, 80, 26, 14, "Training", "LogReg (baseline) / SVM /\nLightGBM / MLP,\nRandomizedSearch + 3-fold CV", "ml")
evalb = box(108, 64, 26, 12, "Evaluation", "threshold on val, bootstrap CI,\nhypotheses, A/B design", "ml")
art = box(108, 54, 26, 8, "Model artifacts", "joblib + model_card\n(sha256, lexicon version)", "ml")
arrow(train, evalb, side="b2t", color=E["ml"]); arrow(evalb, art, side="b2t", color=E["ml"])

# --- serving
group(106, 3, 30, 45, "6. Serving", "serve")
api = box(108, 25, 26, 18, "FastAPI (2 workers)", "sync: POST /predict, /predict/batch\nasync: POST /anamnesis,\nGET /anamnesis/{key}\n/model/reload, /model/info\nAPI key, pydantic validation", "serve")
client = box(108, 6, 26, 14, "Clinician / EHR", "screening result +\nrisk level + condition", "serve")

# --- monitoring
group(140, 3, 29, 96, "7. Monitoring", "mon")
prom = box(142, 70, 25, 18, "Prometheus", "latency histogram, RPS,\n5xx, positive rate,\nprobability distribution", "mon")
alerts = box(142, 50, 25, 14, "Alert rules", "p95 > 300 ms\npositive-rate shift\nerror rate > 1%", "mon")
drift = box(142, 28, 25, 16, "Drift monitor (PSI)", "train vs recent features\nfrom ml.predictions\nok / warning / alert", "mon")
retrain = box(142, 6, 25, 14, "Feedback loop", "true labels -> live recall/FPR\n-> retraining & A/B", "mon")

arrow(csv, etl, "CSV")
arrow(lexb, etl, side="t2b", color=E["proc"])
arrow(intake, prod, "POST /anamnesis")
arrow(etl, raw, "SQLAlchemy")
arrow(fe, prod, "replay", side="l2r", color=E["proc"], ls="--")
arrow(prod, topics, side="b2t", color=E["proc"])
arrow(topics, cons, side="b2t", color=E["proc"])
arrow(cons, pred, "batch txn", color=E["serve"])
arrow(fe, train, "train/val/test", color=E["ml"])
arrow(art, api, "load + verify", side="b2t", color=E["ml"])
arrow(fsr, api, "online features", color=E["store"])
arrow(api, pred, "log", side="l2r", color=E["serve"], rad=0.2)
arrow(client, api, "HTTPS", side="t2b", color=E["serve"])
arrow(api, prom, "/metrics", color=E["mon"])
arrow(prom, alerts, side="b2t", color=E["mon"])
arrow(drift, retrain, side="b2t", color=E["mon"])

out = Path(__file__).parent / "architecture.png"
fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
print(out)
