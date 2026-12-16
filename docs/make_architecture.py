"""Draws docs/architecture.png for the report (run: python docs/make_architecture.py) and, with --slides,
docs/architecture_slides.png for the presentation: the same layout with box titles only, in a larger font, plus
blue badges with the docker-compose service names on the groups that run in containers.

Labels are in Russian; file, table, topic and endpoint names stay as they are in the code. After drawing, every
label is checked to lie inside its box / group and no arrow label may cover a box: the script fails otherwise."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402

C = {"src": "#E8F1FB", "live": "#FDEFE7", "proc": "#FFF4E0", "kafka": "#FFF4E0", "store": "#E9F7EF", "ml": "#F3E8FB",
     "serve": "#FDECEC", "mon": "#EEF0F2"}
E = {"src": "#4C78A8", "live": "#C2410C", "proc": "#B7791F", "kafka": "#E8A33D", "store": "#3B9B5E", "ml": "#8E5CC2",
     "serve": "#D45050", "mon": "#6B7280"}
# arrows: training / model preparation (offline) vs production (online)
TRAIN = "#2F6DB5"
REST, KAFKA, PROD = "#D62728", "#F28E00", "#9B2C8A"
BATCH = TRAIN
DOCKER = "#1D63ED"
SLIDES = "--slides" in sys.argv
CARD = json.loads((Path(__file__).parents[1] / "models" / "model_card.json").read_text(encoding="utf-8"))
P_SUICIDAL = f"{CARD['routing']['priority_threshold']:.2f}".replace(".", ",")
P95 = f"{CARD['latency_ms']['p95_ms']:.0f}"
FS_TITLE = 13.5 if SLIDES else 10.2
FS_GROUP = 10.5
# titles that need a line break at the larger slide font
SLIDE_WRAP = {"Kaggle: исторические данные": "Kaggle:\nисторические данные",
              "Сборщик лексикона (обогащение)": "Сборщик лексикона\n(обогащение)",
              "Consumer group: 2 экземпляра": "Consumer group:\n2 экземпляра",
              "Портал пациента,\nчат-бот": "Портал\nпациента,\nчат-бот",
              "FastAPI: приём анамнеза": "FastAPI:\nприём анамнеза",
              "Топики Kafka (по 3 партиции)": "Топики Kafka\n(по 3 партиции)",
              "Feature Store online (Redis)": "Feature Store online\n(Redis)",
              "Монитор дрейфа (PSI)": "Монитор дрейфа\n(PSI)",
              "ml.predictions\nml.model_registry · monitoring.*": "ml.predictions\nml.model_registry\nmonitoring.*"}
FS_ARROW = 9.6 if SLIDES else 7.6

fig, ax = plt.subplots(figsize=(23.4, 12.6))
ax.set_xlim(0, 234)
ax.set_ylim(0, 126)
ax.axis("off")

FITS = []    # (text artist, (x, y, w, h)) - the text must stay inside the rectangle
BOXES = []   # rectangles of boxes: arrow labels must not cover them
LABELS = []  # arrow labels
BADGES = []  # Docker badges (slides only): must not cover boxes, arrow labels or other text
GROUP_TITLES = []  # group titles sit on the frame edge: checked with the minimal padding


def group(x, y, w, h, title, kind):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.5",
                                fc=C[kind], ec=E[kind], lw=1.4, alpha=0.6, zorder=0))
    t = ax.text(x + 1.2, y + h - 1.2, title, fontsize=FS_GROUP, fontweight="bold", color=E[kind], va="top")
    FITS.append((t, (x, y, w, h)))
    GROUP_TITLES.append(t)


def monitor_icon(x, y, color):
    ax.add_patch(Rectangle((x, y + 1.2), 4.2, 2.8, fc="white", ec=color, lw=1.3, zorder=3))
    ax.add_patch(Rectangle((x + 1.7, y + 0.5), 0.8, 0.7, fc=color, ec=color, zorder=3))
    ax.add_patch(Rectangle((x + 1.0, y + 0.2), 2.2, 0.35, fc=color, ec=color, zorder=3))


def chat_icon(x, y, color):
    ax.add_patch(FancyBboxPatch((x, y + 1.2), 4.2, 2.6, boxstyle="round,pad=0.1,rounding_size=0.6",
                                fc="white", ec=color, lw=1.3, zorder=3))
    ax.add_patch(Polygon([(x + 0.8, y + 1.25), (x + 0.6, y + 0.1), (x + 2.0, y + 1.25)], closed=True,
                         fc="white", ec=color, lw=1.3, zorder=3))
    for dx in (1.2, 2.1, 3.0):
        ax.add_patch(Rectangle((x + dx - 0.2, y + 2.3), 0.4, 0.4, fc=color, ec=color, zorder=4))


def box(x, y, w, h, title, sub="", kind="proc", icon=None, dashed=False, slide_sub=""):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1",
                                fc="white", ec=E[kind], lw=1.5, ls="--" if dashed else "-", zorder=2))
    BOXES.append((x, y, w, h))
    if SLIDES:  # titles only, plus slide_sub where the title alone would mislead
        title = SLIDE_WRAP.get(title, title)
        ty = y + h / 2 if not icon else y + h - 6.0
        if slide_sub:
            ty += 2.6
            s = ax.text(x + w / 2, ty - 3.3, slide_sub, ha="center", va="top", fontsize=10.5, color="#333", zorder=3,
                        linespacing=1.25)
            FITS.append((s, (x, y, w, h)))
        if icon:
            icon(x + 1.2, ty - 2.2, E[kind])
            t = ax.text(x + 6.8, ty, title, ha="left", va="center", fontsize=FS_TITLE, fontweight="bold",
                        zorder=3, linespacing=1.15)
        else:
            t = ax.text(x + w / 2, ty, title, ha="center", va="center", fontsize=FS_TITLE, fontweight="bold",
                        zorder=3, linespacing=1.15)
        FITS.append((t, (x, y, w, h)))
        return (x, y, w, h)
    n_title = title.count("\n") + 1
    if icon:
        icon(x + 1.2, y + h - 5.0, E[kind])
        tx, ha = x + 6.8, "left"
        sx = x + 1.4
    else:
        tx, ha, sx = x + w / 2, "center", x + w / 2
    t = ax.text(tx, y + h - 1.5, title, ha=ha, va="top", fontsize=FS_TITLE, fontweight="bold", zorder=3,
                linespacing=1.15)
    FITS.append((t, (x, y, w, h)))
    if sub:
        top = y + h - 1.5 - max(n_title * 2.05, 4.6 if icon else 0) - 0.8
        s = ax.text(sx, top, sub, ha=ha, va="top", fontsize=7.9, color="#333", zorder=3, linespacing=1.3)
        FITS.append((s, (x, y, w, h)))
    return (x, y, w, h)


def containers_icon(x, y, color, s=0.62):
    """A small stack of containers, 3 wide and 2 high; (x, y) is the bottom left corner."""
    for i, j in [(0, 0), (1, 0), (2, 0), (0.5, 1), (1.5, 1)]:
        ax.add_patch(Rectangle((x + i * s * 1.25, y + j * s * 1.25), s, s, fc=color, ec="none", zorder=7))


def docker_badge(x, y, text, align="center", fs=10.5):
    """Badge with the compose service names, centred on the group's bottom edge y; x is its centre or left side."""
    t = ax.text(0, y, text, fontsize=fs, fontweight="bold", color="white", va="center", zorder=7)
    w, h = _width(t) + 5.4, 2.9
    x0 = x - w / 2 if align == "center" else x
    ax.add_patch(FancyBboxPatch((x0, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.9",
                                fc=DOCKER, ec="white", lw=1.2, zorder=6))
    containers_icon(x0 + 1.1, y - 0.7, "white")
    t.set_x(x0 + 4.2)
    BADGES.append((x0, y - h / 2, w, h))


def _anchor(b, side, k=0.5):
    x, y, w, h = b
    return {"r": (x + w, y + h * k), "l": (x, y + h * k), "t": (x + w * k, y + h), "b": (x + w * k, y)}[side]


def arrow(a, b, label="", color=BATCH, src="r", dst="l", ka=0.5, kb=0.5, ls="-", lw=1.4, rad=0.0, both=False,
          loff=(0, 1.1), fs=None):
    p1, p2 = _anchor(a, src, ka), _anchor(b, dst, kb)
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="<|-|>" if both else "-|>", mutation_scale=13, color=color,
                                 lw=lw, ls=ls, connectionstyle=f"arc3,rad={rad}", zorder=1))
    if label:
        t = ax.text((p1[0] + p2[0]) / 2 + loff[0], (p1[1] + p2[1]) / 2 + loff[1], label, fontsize=fs or FS_ARROW,
                    ha="center", va="center", color=color, fontweight="bold", linespacing=1.15,
                    bbox=dict(fc="white", ec="none", alpha=0.95, pad=0.6), zorder=4)
        LABELS.append(t)


# ------------------------------------------------------------------ title + legend
ax.text(117, 124.5, "Система оценки наличия расстройств по анамнезу: архитектура ML-системы",
        ha="center", va="top", fontsize=15, fontweight="bold")
LEGEND = [
    (119.0, "Обучение и подготовка модели (офлайн):",
     [(TRAIN, "-", "загрузка данных, ETL, лексикон, Feature Store, обучение, выкладка модели")]),
    (115.3, "Прод (онлайн):",
     [(REST, "-", "REST API (HTTPS, JSON): запрос → ответ"),
      (KAFKA, "-", "Kafka: асинхронная очередь (JSON)"),
      (PROD, "-", "внутренние потоки: Redis, журнал, метрики"),
      (E["live"], "--", "на стороне МИС (не входит в проект)")]),
]
fig.canvas.draw()
_inv = ax.transData.inverted()


def _width(t):
    bb = _inv.transform(t.get_window_extent(fig.canvas.get_renderer()))
    return bb[1][0] - bb[0][0]


rows = []
for y, head, entries in LEGEND:
    h = ax.text(0, y, head, va="center", fontsize=10 if SLIDES else 9.2, fontweight="bold")
    items = [(c, ls, ax.text(0, y, txt, va="center", fontsize=9.8 if SLIDES else 9)) for c, ls, txt in entries]
    rows.append((y, h, _width(h), [(c, ls, t, _width(t)) for c, ls, t in items]))
row_w = [hw + 3 + sum(6 + w for *_, w in it) + 4 * (len(it) - 1) for _, _, hw, it in rows]
lx0 = 117 - max(row_w) / 2
for y, h, hw, items in rows:
    h.set_x(lx0)
    lx = lx0 + hw + 3
    for color, ls, t, wdt in items:
        ax.plot([lx, lx + 5], [y, y], color=color, lw=2.6 if ls == "-" else 1.8, ls=ls)
        t.set_x(lx + 6)
        lx += 6 + wdt + 4
    if SLIDES and y == LEGEND[0][0]:
        t = ax.text(0, y, "в контейнере Docker (имя сервиса)", va="center", fontsize=9.8)
        ax.add_patch(FancyBboxPatch((lx, y - 1.1), 4.6, 2.2, boxstyle="round,pad=0,rounding_size=0.7", fc=DOCKER,
                                    ec="none", zorder=6))
        containers_icon(lx + 1.2, y - 0.7, "white")
        t.set_x(lx + 5.6)

# columns: x of the group, x and width of its boxes
G1, G2, G4, G5, G7 = 1, 50, 103, 156, 199
B1, W1 = G1 + 2, 34
B2, W2 = G2 + 2, 38
B4, W4 = G4 + 2, 38
B5, W5 = G5 + 2, 32
B7, W7 = G7 + 2, 29

# ------------------------------------------------------------------ 1. sources
group(G1, 62, 38, 50, "1а. Данные для обучения", "src")
kaggle = box(B1, 93, W1, 14, "Kaggle: исторические данные",
             "Mental Health Text Classification\n49 612 + 992 размеченных текстов\nформат: CSV", "src")
nimh = box(B1, 79.5, W1, 10.5, "NIMH (nimh.nih.gov)",
           "11 страниц: депрессия, тревога, суицид\nформат: HTML", "src")
medline = box(B1, 65, W1, 11.5, "MedlinePlus (NLM)",
              "4 темы через веб-сервис\nwsearch.nlm.nih.gov\nформат: XML (внутри — HTML)", "src")
group(G1, 6, 38, 52, "1б. Источники в проде", "live")
portal = box(B1, 37, W1, 16, "Портал пациента,\nчат-бот",
             "анкеты при записи, сообщения\nформат: JSON\n{patient_id, text, source}", "live",
             icon=chat_icon)
mis = box(B1, 9, W1, 24, "МИС клиники",
          "рабочее место врача, ЭМК\nисходный текст: TXT / RTF /\nHL7 FHIR (зависит от МИС)", "live",
          icon=monitor_icon)
adp = (B1 + 1.5, 10.3, W1 - 3, 7.6)
ax.add_patch(FancyBboxPatch(adp[:2], adp[2], adp[3], boxstyle="round,pad=0.2,rounding_size=0.8",
                            fc="white", ec=E["live"], lw=1.1, ls="--", zorder=3))
FITS.append((ax.text(adp[0] + adp[2] / 2, adp[1] + adp[3] / 2 if SLIDES else adp[1] + adp[3] - 1.0, "адаптер интеграции МИС" if SLIDES else "адаптер интеграции МИС\n→ JSON {patient_id, text, source}",
                     ha="center", va="center" if SLIDES else "top", fontsize=11 if SLIDES else 7.9, color="#333", zorder=4, linespacing=1.3), adp))

# ------------------------------------------------------------------ 2. batch processing
group(G2, 62, 42, 50, "2. Пакетная обработка, обогащение", "proc")
etl = box(B2, 88, W2, 19, "ETL-пайплайн (Python)",
          "CSV → pandas: загрузка → очистка →\nдедупликация → удаление утечки →\n"
          "признаки (+ лексикон из JSON)\n→ SQLAlchemy → таблицы PostgreSQL", "proc")
lexb = box(B2, 65, W2, 19, "Сборщик лексикона (обогащение)",
           "requests + BeautifulSoup: HTML → текст\nElementTree: XML → текст\n"
           "log-odds → 3 × 80 термов на состояние\n→ condition_lexicon.json\n(версия + sha256), раз в квартал", "proc")

# ------------------------------------------------------------------ 3. intake + Kafka
group(G2, 6, 42, 52, "3. Приём анамнеза и Kafka", "kafka")
intake = box(B2, 37, W2, 15, "FastAPI: приём анамнеза",
             "POST /anamnesis (JSON) → 202 + ключ\nмодель выбирает топик до записи в Kafka:\n"
             f"расстройство и P(Suicidal) ≥ {P_SUICIDAL} → priority,\nиначе → standard", "kafka",
             slide_sub=f"модель: расстройство и\nP(Suicidal) ≥ {P_SUICIDAL} → priority")
topics = box(B2, 22, W2, 12, "Топики Kafka (по 3 партиции)",
             "anamnesis.incoming.priority / .standard\nanamnesis.dlq — сообщения с ошибкой", "kafka")
cons = box(B2, 8.5, W2, 11, "Consumer group: 2 экземпляра",
           "партиции делятся между экземплярами;\ncommit только после записи в БД", "kafka")

# ------------------------------------------------------------------ 4. storage
group(G4, 6, 42, 106, "4. Хранилище (PostgreSQL + Redis)", "store")
raw = box(B4, 97, W4, 9, "raw.mental_health_posts", "данные как в CSV + источник, хеш строки", "store")
cln = box(B4, 85, W4, 9, "cleaned.posts", "очищенный текст, метка, event_ts", "store")
enr = box(B4, 73, W4, 9, "enriched.posts", "20 признаков: психолингвистика + лексикон", "store")
fea = box(B4 + 4, 61, W4 - 4, 9, "features.post_features", "13 признаков модели + текст + сплит", "store")
fso = box(B4, 45, W4, 11, "Feature Store offline",
          "text_features_offline: история признаков,\nbackfill по месяцам, point-in-time", "store")
fsr = box(B4, 32, W4, 9, "Feature Store online (Redis)", "fs:text_features:<id>, TTL 30 дней", "store")
pred = box(B4, 8.5, W4, 19, "ml.predictions\nml.model_registry · monitoring.*",
           "вероятность, решение, тип состояния;\nтекста нет, ID — псевдоним (HMAC);\n"
           "очередь специалиста; true_label", "store")
for a, b in [(raw, cln), (cln, enr)]:
    arrow(a, b, color=TRAIN, src="b", dst="t")
arrow(enr, fea, color=TRAIN, src="b", dst="t", ka=(W4 / 2 + 2) / W4)
# the backfill reads enriched.posts (dates come from cleaned.posts), so its arrow passes features.post_features by
arrow(enr, fso, "backfill", color=TRAIN, src="b", dst="t", ka=2 / W4, kb=2 / W4, loff=(5.5, -6.0))
arrow(fso, fsr, "материализация", color=TRAIN, src="b", dst="t", loff=(9, 0))

# ------------------------------------------------------------------ 5. training
group(G5, 62, 36, 50, "5. Обучение и оценка", "ml")
train = box(B5, 92, W5, 15, "Обучение",
            "LogReg (baseline), Linear SVM,\nLightGBM, MLP; 3-fold CV;\nвыбор: одна модель на 4 класса", "ml")
evalb = box(B5, 77, W5, 11.5, "Оценка", "порог на val, bootstrap-ДИ,\nгипотезы H1–H6, дизайн A/B", "ml")
art = box(B5, 64.5, W5, 9.5, "Модель (4 класса)", "classifier.joblib + model_card\n(sha256, версия лексикона)", "ml")
arrow(train, evalb, color=TRAIN, src="b", dst="t")
arrow(evalb, art, color=TRAIN, src="b", dst="t")

# ------------------------------------------------------------------ 6. serving
group(G5, 6, 36, 52, "6. Обслуживание", "serve")
api = box(B5, 9, W5, 42, "FastAPI: скоринг\n(2 воркера)",
          "синхронно:\nPOST /predict, /predict/batch\nпризнаки считаются из текста\n→ вероятность, уровень риска,\n"
          f"тип состояния, объяснение\n(p95 расчёта {P95} мс)\n\n"
          "результат из очереди:\nGET /anamnesis/{key}\n\n"
          "служебные: /model/reload,\n/model/info, /features/{id},\n/health, /metrics\n"
          "ключ X-API-Key, валидация pydantic", "serve",
          slide_sub="признаки считаются\nиз текста на лету")

# ------------------------------------------------------------------ 7. monitoring
group(G7, 6, 33, 106, "7. Мониторинг", "mon")
prom = box(B7, 86, W7, 19, "Prometheus",
           "гистограмма задержки, RPS,\nошибки 5xx, доля\nположительных, распределение\nвероятностей", "mon")
alerts = box(B7, 64, W7, 15, "Правила алертов", "p95 > 300 мс\nсдвиг доли положительных\nошибки > 1 %", "mon")
drift = box(B7, 38, W7, 18, "Монитор дрейфа (PSI)",
            "признаки обучения против\nсвежих из ml.predictions\nok / warning / alert", "mon")
fb = box(B7, 9, W7, 21, "Обратная связь",
         "подтверждённые диагнозы\n(true_label) → живые\nRecall / FPR → переобучение\nи A/B-тест", "mon")
arrow(prom, alerts, color=PROD, src="b", dst="t")
arrow(alerts, drift, color=PROD, src="b", dst="t")
arrow(drift, fb, color=PROD, src="b", dst="t")

# ------------------------------------------------------------------ data flows (labels sit in the gaps)
arrow(kaggle, etl, "CSV", color=BATCH, kb=0.62, loff=(0, 0))
arrow(nimh, lexb, "HTML", color=BATCH, kb=0.62, loff=(0, 0))
arrow(medline, lexb, "XML", color=BATCH, kb=0.3, loff=(0, 0))
arrow(lexb, etl, "JSON", color=BATCH, src="t", dst="b", loff=(3.4, 0))
arrow(etl, raw, "SQL", color=BATCH, ka=0.75, kb=0.5, loff=(0, 0))
arrow(fea, train, "train/val/test", color=TRAIN, ka=0.8, kb=0.3, loff=(0, 0))
arrow(art, api, "выкладка модели", color=TRAIN, src="b", dst="t", ka=0.88, kb=0.88, loff=(-8.5, 2.4))
arrow(fsr, api, "GET\n/features", color=PROD, kb=0.66, loff=(0, 0))  # /predict does not read Redis

# REST into the queue: portal / chat-bot and batch exports from the MIS (not the doctor at the appointment)
arrow(portal, intake, "REST\nPOST\n/anamnesis", color=REST, ka=0.45, kb=0.75, lw=2.0, loff=(0, 0))
arrow(mis, intake, "пакетные\nвыгрузки:\nREST\n/anamnesis", color=REST, ka=0.75, kb=0.22, lw=2.0,
      loff=(0, 0))
# Kafka path
arrow(intake, topics, "Kafka", color=KAFKA, src="b", dst="t", lw=2.4, loff=(4.0, 0))
arrow(topics, cons, color=KAFKA, src="b", dst="t", lw=2.4)
arrow(cons, pred, "запись\nбез текста", color=PROD, ka=0.5, kb=0.4, lw=2.0, loff=(0, 0))
arrow(api, pred, "журнал\n(с согласия)", color=PROD, src="l", dst="r", ka=0.18, kb=0.15, loff=(0, 0))
arrow(api, prom, "/metrics", color=PROD, src="r", dst="l", ka=0.85, kb=0.3, loff=(0, 0))

# REST, synchronous: the doctor at the appointment - routed under all groups
y_bus = 2.4
mx, apx = mis[0] + mis[2] / 2, api[0] + api[2] / 2
ax.plot([mx, mx, apx], [mis[1], y_bus, y_bus], color=REST, lw=3.0, zorder=1)
ax.add_patch(FancyArrowPatch((apx, y_bus), (apx, api[1]), arrowstyle="-|>", mutation_scale=16, color=REST,
                             lw=3.0, zorder=1))
ax.add_patch(FancyArrowPatch((mx, y_bus + 0.01), (mx, mis[1]), arrowstyle="-|>", mutation_scale=16,
                             color=REST, lw=3.0, zorder=1))
t = ax.text((mx + apx) / 2, y_bus,
            f"врач на приёме: REST POST /predict, синхронно, без Kafka → p95 расчёта {P95} мс",
            ha="center", va="center", fontsize=10 if SLIDES else 9, color=REST, fontweight="bold",
            bbox=dict(fc="white", ec="none", pad=0.6), zorder=4)
LABELS.append(t)

# ------------------------------------------------------------------ Docker: services from docker-compose.yml
# Training runs outside the containers: the image only gets the finished model (COPY models in deployment/Dockerfile).
if SLIDES:
    docker_badge(G2 + 21, 61.6, "etl · lexicon")
    docker_badge(G2 + 21, 5.6, "api · kafka · consumer ×2")
    docker_badge(G4 + 21, 5.6, "postgres · redis")
    docker_badge(G5 + 3, 5.6, "api", align="left")
    docker_badge(G7 + 16.5, 5.6, "prometheus · drift-monitor", fs=9.3)


# ------------------------------------------------------------------ layout check
def check_layout(box_pad=0.3):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    errs = []
    for t, (x, y, w, h) in FITS:
        bb = Bbox(inv.transform(t.get_window_extent(r)))
        pad = 0.3 if t in GROUP_TITLES else box_pad
        if bb.x0 < x + pad or bb.x1 > x + w - pad or bb.y0 < y + pad - 0.6 or bb.y1 > y + h:
            errs.append(f"out of box: {t.get_text()[:40]!r} {bb.bounds} vs {(x, y, w, h)}")
    for t in LABELS:
        bb = Bbox(inv.transform(t.get_bbox_patch().get_window_extent(r)))
        for (x, y, w, h) in BOXES:
            if bb.overlaps(Bbox.from_bounds(x, y, w, h)):
                errs.append(f"label covers a box: {t.get_text()[:30]!r} vs {(x, y, w, h)}")
        for other, _ in FITS:
            if bb.overlaps(Bbox(inv.transform(other.get_window_extent(r)))):
                errs.append(f"label covers text: {t.get_text()[:30]!r} vs {other.get_text()[:30]!r}")
    for b in BADGES:
        bb = Bbox.from_bounds(*b)
        errs += [f"badge covers a box: {b} vs {o}" for o in BOXES if bb.overlaps(Bbox.from_bounds(*o))]
        errs += [f"badge covers text: {b} vs {t.get_text()[:30]!r}" for t in LABELS + [f[0] for f in FITS]
                 if bb.overlaps(Bbox(inv.transform(t.get_window_extent(r))))]
    if errs:
        raise SystemExit("\n".join(errs))


check_layout(box_pad=1.0 if SLIDES else 0.3)
out = Path(__file__).parent / ("architecture_slides.png" if SLIDES else "architecture.png")
fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
print(out)
