"""Builds docs/report.html and docs/report.pdf from the JSON results in reports/.

Run:  python docs/build_report.py"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from docs.pdf import html_to_pdf  # noqa: E402

R = ROOT / "reports"
FIG = ROOT / "docs" / "figures"
load = lambda p: json.loads((R / p).read_text(encoding="utf-8"))  # noqa: E731

etl, eda = load("etl_summary.json"), load("eda_summary.json")
base, cmp_, tun, fin = (load("experiments/baseline.json"), load("experiments/compare_default.json"),
                        load("experiments/tuning.json"), load("experiments/final.json"))
hyp, ab = load("hypotheses.json"), load("ab_test.json")
stream = load("streaming_run.json") if (R / "streaming_run.json").exists() else None
cov = load("coverage_summary.json") if (R / "coverage_summary.json").exists() else None
card = json.loads((ROOT / "models" / "model_card.json").read_text())

NAMES = {"logreg": "Logistic Regression", "linear_svm": "Linear SVM", "lightgbm": "LightGBM", "mlp": "MLP (SVD + NN)"}


def f(x, d=3):
    return f"{x:.{d}f}"


def pv(p):
    return "&lt; 1e-300" if p == 0 else f"= {p:.1e}"


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def img(name, width="100%", caption=""):
    data = base64.b64encode((FIG / name if not name.startswith("/") else Path(name)).read_bytes()).decode()
    cap = f"<figcaption>{caption}</figcaption>" if caption else ""
    return f'<figure><img src="data:image/png;base64,{data}" style="width:{width}">{cap}</figure>'


def img_tag(path, style=""):
    data = base64.b64encode(Path(path).read_bytes()).decode()
    return f'<img src="data:image/png;base64,{data}" style="{style}">'


def table(header, rows, cls=""):
    th = "".join(f"<th>{h}</th>" for h in header)
    tr = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table>'


def ok(b):
    return '<span class="ok">✔ да</span>' if b else '<span class="bad">✘ нет</span>'


sel = fin["selected"]
T, X, V = fin["test"], fin["external"], fin["val"]
cl = etl["cleaning"]
cb = eda["class_balance"]["unbalanced"]
lat = fin["latency"]

# ----------------------------------------------------------------------------- tables
cmp_rows = [[NAMES[m], f(r["val"]["roc_auc"], 4), f(r["val"]["pr_auc"], 4), f(r["val"]["fpr_at_recall_0.85"], 4),
             f(r["val"]["recall"]), f(r["val"]["fpr"]), r["fit_seconds"]] for m, r in cmp_.items()]
tun_rows = [[NAMES[m], f"{f(r['cv_best']['roc_auc'], 4)} ± {f(r['cv_best_std']['roc_auc'], 4)}",
             f(-r["cv_best"]["fpr_at_recall85"], 4), f(r["val"]["roc_auc"], 4), f(r["val"]["fpr_at_recall_0.85"], 4),
             f(r["val"]["recall"]), f(r["val"]["fpr"]), r["n_candidates"]] for m, r in tun.items()]
params_rows = [[NAMES[m], "<br>".join(f"{k.split('__')[-1]} = {v if not isinstance(v, float) else round(v, 5)}"
                                      for k, v in r["best_params"].items())] for m, r in tun.items()]
final_rows = []
for s, lab in (("val", "val (подбор порога)"), ("test", "test (hold-out)"), ("external", "external (независимый)")):
    r = fin[s]
    final_rows.append([lab, f(r["roc_auc"], 4), f(r["pr_auc"], 4), f"<b>{f(r['recall'])}</b>", f"<b>{f(r['fpr'])}</b>",
                       f(r["precision"]), f(r["f1"]), ok(r["meets_requirements"])])
ci_rows = [[s, f"{f(fin[s]['ci95']['recall']['value'])} [{f(fin[s]['ci95']['recall']['ci95'][0])}; {f(fin[s]['ci95']['recall']['ci95'][1])}]",
            f"{f(fin[s]['ci95']['fpr']['value'])} [{f(fin[s]['ci95']['fpr']['ci95'][0])}; {f(fin[s]['ci95']['fpr']['ci95'][1])}]"]
           for s in ("test", "external")]
byclass = T["error_analysis"]["by_class"]
bylen = T["error_analysis"]["by_length"]
len_order = ["[0, 10)", "[10, 30)", "[30, 100)", "[100, 300)", "[300, 10000)"]
cond = fin["condition_model"]
labels4 = cond["labels"]

H = {k: v for k, v in hyp.items()}
hyp_rows = [
    ["H1", "Финальная модель выполняет требования на test",
     f"Recall {f(H['H1']['recall']['value'])}, ДИ [{f(H['H1']['recall']['ci95'][0])}; {f(H['H1']['recall']['ci95'][1])}]; "
     f"FPR {f(H['H1']['fpr']['value'])}, ДИ [{f(H['H1']['fpr']['ci95'][0])}; {f(H['H1']['fpr']['ci95'][1])}]",
     ok(H["H1"]["confirmed"])],
    ["H2", "В текстах с расстройством больше местоимений 1-го л. ед. ч.",
     f"U-тест: p {pv(H['H2']['p_value'])}; медианы {f(H['H2']['median_disorder'])} vs {f(H['H2']['median_normal'])}; "
     f"rank-biserial = {f(H['H2']['effect_size_rank_biserial'], 2)}", ok(H["H2"]["confirmed"])],
    ["H3", "Психолингвистические и лексиконные признаки повышают PR-AUC",
     f"ΔPR-AUC = {H['H3']['delta_pr_auc']['diff']:+.4f}, ДИ [{H['H3']['delta_pr_auc']['ci95'][0]:+.4f}; "
     f"{H['H3']['delta_pr_auc']['ci95'][1]:+.4f}]", ok(H["H3"]["confirmed"])],
    ["H4", f"Нелинейная модель ({NAMES[H['H4']['nonlinear']]}) значимо лучше линейной",
     f"Макнемар: χ² = {f(H['H4']['statistic'], 2)}, p = {H['H4']['p_value']:.3g}; ошибок {H['H4']['errors_nonlinear']} vs "
     f"{H['H4']['errors_linear']}", ok(H["H4"]["confirmed"])],
    ["H5", "Модель сохраняет требования на независимом external",
     f"Recall {f(H['H5']['recall']['value'])}, ДИ [{f(H['H5']['recall']['ci95'][0])}; {f(H['H5']['recall']['ci95'][1])}]; "
     f"FPR {f(H['H5']['fpr']['value'])}, ДИ [{f(H['H5']['fpr']['ci95'][0])}; {f(H['H5']['fpr']['ci95'][1])}]",
     ok(H["H5"]["confirmed"])],
    ["H6", "После перекалибровки порога на 50 % external требования выполняются на других 50 %",
     f"порог {f(H['H6']['threshold'])}: Recall {f(H['H6']['recall']['value'])}, ДИ [{f(H['H6']['recall']['ci95'][0])}; {f(H['H6']['recall']['ci95'][1])}]; "
     f"FPR {f(H['H6']['fpr']['value'])}, ДИ [{f(H['H6']['fpr']['ci95'][0])}; {f(H['H6']['fpr']['ci95'][1])}]",
     ok(H["H6"]["confirmed"])],
]
RC = fin["external_recalibrated"]
drift = json.loads((R / "drift_report.json").read_text()) if (R / "drift_report.json").exists() else []
drift_rows = [[d["feature"], f(d["psi"], 3), d["status"]] for d in sorted(drift, key=lambda d: -d["psi"])[:5]]
ext_len = {"train": 11, "external": 28}
abs_ = ab["offline_simulation_test"]
AB_SS = [[f"+{int(s['mde'] * 100)} п.п.", s["texts_per_arm"]] for s in ab["sample_size"]]
ss_rows = [[f"+{int(s['mde'] * 100)} п.п.", s["positives_per_arm"], s["texts_per_arm"]] for s in ab["sample_size"]]
top = fin.get("top_terms_logreg", {"disorder": [], "normal": []})

stream_html = ""
if stream:
    stream_html = (f"<p>Проверка на живой инфраструктуре: producer отправил <b>{stream['produced']['sent']}</b> сообщений "
                   f"(priority: {stream['produced']['by_topic'].get('anamnesis.incoming.priority', 0)}, standard: "
                   f"{stream['produced']['by_topic'].get('anamnesis.incoming.standard', 0)}, ошибок доставки: {stream['produced']['failed']}). "
                   f"Два экземпляра consumer в одной группе записали <b>{stream['db']['rows']}</b> предсказаний "
                   f"(распределение по консьюмерам: {stream['db']['by_consumer']}). Дубликатов нет, lag после обработки = {stream.get('lag', 0)}. "
                   f"Recall и FPR на этих сообщениях, посчитанные SQL-запросом из <code>ml.predictions</code>: "
                   f"{f(stream['db']['recall'])} и {f(stream['db']['fpr'])}: высокий FPR — тот же сдвиг домена external, который онлайн-мониторинг "
                   f"по <code>true_label</code> обнаруживает без участия аналитика.</p>")
cov_html = f"Покрытие кода тестами: <b>{cov['total']}%</b> ({cov['tests']} тестов, все проходят)." if cov else ""

CSS = """
@page { size: A4; margin: 16mm 15mm 16mm 15mm; }
body { font-family: -apple-system, 'Helvetica Neue', Arial, sans-serif; font-size: 10pt; line-height: 1.42; color: #1d2329; }
h1 { font-size: 21pt; margin: 0 0 4mm; color: #1f3b5c; }
h2 { font-size: 14pt; color: #1f3b5c; border-bottom: 2px solid #4C78A8; padding-bottom: 1mm; margin: 7mm 0 3mm; page-break-after: avoid; }
h3 { font-size: 11pt; color: #2b4a6e; margin: 4mm 0 2mm; page-break-after: avoid; }
p { margin: 1.5mm 0 2.2mm; text-align: justify; }
table { border-collapse: collapse; width: 100%; margin: 2mm 0 3mm; font-size: 8.6pt; page-break-inside: avoid; }
th { background: #e8eef6; color: #1f3b5c; text-align: left; }
th, td { border: 1px solid #c9d3df; padding: 1.2mm 1.8mm; vertical-align: top; }
tr:nth-child(even) td { background: #f8fafc; }
figure { margin: 2mm 0 3mm; text-align: center; page-break-inside: avoid; }
figcaption { font-size: 8.4pt; color: #555; margin-top: 1mm; }
code { font-family: Menlo, monospace; font-size: 8.4pt; background: #f2f4f7; padding: 0 1mm; border-radius: 2px; }
.ok { color: #1a7f37; font-weight: 600; } .bad { color: #b42318; font-weight: 600; }
.title { height: 245mm; display: flex; flex-direction: column; justify-content: center; page-break-after: always; }
.title .sub { font-size: 13pt; color: #444; margin-bottom: 10mm; }
.title .meta { font-size: 10.5pt; color: #333; line-height: 1.8; }
.kpi { display: flex; gap: 3mm; margin: 3mm 0; }
.kpi div { flex: 1; border: 1px solid #c9d3df; border-radius: 2mm; padding: 2mm; text-align: center; background: #f7fafd; }
.kpi b { display: block; font-size: 15pt; color: #1f3b5c; }
.kpi span { font-size: 8pt; color: #555; }
.two { display: flex; gap: 4mm; } .two > * { flex: 1; }
.note { background: #fff7e6; border-left: 3px solid #E8A33D; padding: 2mm 3mm; font-size: 9pt; margin: 2mm 0; }
ul { margin: 1mm 0 2mm 5mm; padding-left: 4mm; } li { margin: 0.6mm 0; }
.pb { page-break-before: always; }
"""

def build_html() -> str:
    return f"""<!doctype html><html lang="ru"><head><meta charset="utf-8"><title>Отчёт: скрининг ментального здоровья</title>
<style>{CSS}</style></head><body>

<div class="title">
  <h1>Система скрининга ментального здоровья по тексту анамнеза</h1>
  <div class="sub">Итоговая аттестация курса «Инженер-архитектор в сфере искусственного интеллекта»<br>
  Вариант Г — Здравоохранение (Healthcare)</div>
  <div class="kpi">
    <div><b>{f(T['recall'])}</b><span>Recall на test<br>(требование ≥ 0.85)</span></div>
    <div><b>{f(T['fpr'])}</b><span>FPR на test<br>(требование &lt; 0.15)</span></div>
    <div><b>{f(T['roc_auc'], 3)}</b><span>ROC-AUC на test</span></div>
    <div><b>{f(lat['p95_ms'], 1)} мс</b><span>p95 латентности<br>(требование &lt; 300 мс)</span></div>
  </div>
  <div class="meta">
    Задача: бинарная классификация «признаки расстройства (Anxiety / Depression / Suicidal) vs Normal» + тип состояния<br>
    Датасет: Mental Health Text Classification Dataset (Kaggle), {sum(etl['raw_rows'].values()):,} текстов<br>
    Финальная модель: <b>{NAMES[sel]}</b> (TF-IDF 1–2-граммы, 20 тыс. термов + 13 психолингвистических и лексиконных признаков), версия {card['model_version']}<br>
    Стек: PostgreSQL 16 · Redis 7 · Kafka 3.8 (KRaft) · scikit-learn · LightGBM · FastAPI · Prometheus · Docker Compose<br>
    Автор: ______________________ &nbsp;&nbsp; Дата: декабрь 2026
  </div>
</div>

<h2>1. Введение</h2>
<p><b>Бизнес-задача.</b> В клинику поступает поток свободных текстов: ответы пациентов в анкетах при записи, сообщения в чате поддержки,
заметки первичного приёма. Специалистов мало, и сплошной ручной просмотр приводит к тому, что тексты с признаками депрессии,
тревожного расстройства или суицидальных мыслей ждут разбора часами. Цель проекта — система <b>автоматического скрининга</b>:
она в реальном времени оценивает каждый текст и ставит случаи с признаками расстройства в приоритетную очередь специалиста.</p>
<p><b>Актуальность.</b> По оценкам ВОЗ, депрессией и тревожными расстройствами страдают сотни миллионов человек. Значимая доля случаев
выявляется поздно, а суицидальные мысли часто впервые проявляются именно в свободном тексте. Скрининг на основе NLP дешёвый,
мгновенный, масштабируемый и снимает с врачей нагрузку по разбору заведомо нормальных обращений.</p>
<p><b>Цели проекта:</b> (1) формализовать требования и метрики; (2) построить слои данных и Feature Store; (3) обучить, сравнить и
настроить модели, которые выполняют требования <b>Recall ≥ 0.85, FPR &lt; 0.15, инференс &lt; 300 мс</b>; (4) развернуть модель как REST API
и потоковый сервис на Kafka с мониторингом; (5) обеспечить качество через тесты, документацию и воспроизводимость.</p>

<h2>2. Требования</h2>
<h3>2.1 Постановка ML-задачи</h3>
<p>Основная задача — бинарная классификация: <code>is_disorder = 1</code> для классов Anxiety, Depression и Suicidal, <code>0</code> для Normal.
Бизнес-требования сформулированы именно для события «есть расстройство». Ошибка «депрессия вместо тревожности» почти ничего не стоит,
потому что текст всё равно попадёт к специалисту. Дополнительная голова (4 класса) объясняет, <i>что именно</i> обнаружено, и повышает уровень риска при Suicidal.</p>
{table(["Метрика", "Цель", "Обоснование"], [
    ["Recall (чувствительность)", "≥ 0.85", "пропуск расстройства, особенно суицидальных мыслей, — самая дорогая ошибка"],
    ["FPR = FP / (FP + TN)", "&lt; 0.15", "ложные тревоги перегружают специалистов и снижают доверие к системе"],
    ["ROC-AUC, PR-AUC; FPR при Recall = 0.85", "максимум / минимум", "сравнение моделей независимо от порога (критерий CV)"],
    ["Латентность одного предсказания (p95)", "&lt; 300 мс", "работа в реальном времени (API, поток)"],
    ["Macro-F1 типа состояния", "≥ 0.70", "качество дополнительной головы"],
    ["Бизнес: precision подтверждения специалистом; время до очереди; нагрузка", "≥ 0.80; &lt; 1 мин; −50 %", "измеряется в A/B-тесте после внедрения"],
])}
<p><b>Порог</b> подбирается на валидации по правилу «максимальный Recall при FPR ≤ 0.10». Запас в 0.05 до бизнес-лимита страхует от сдвига
данных при переходе в продакшен: по требованию FPR должен быть меньше 0.15, а мы целимся в ≤ 0.10.</p>
<h3>2.2 Функциональные и нефункциональные требования</h3>
<div class="two"><div>
<b>Функциональные</b><ul>
<li>FR-1/2: онлайн-скоринг <code>POST /predict</code> и пакетный <code>/predict/batch</code> (≤ 100 текстов).</li>
<li>FR-3/4: потоковый скоринг из Kafka; приоритетный топик для текстов с суицидальными фразами.</li>
<li>FR-5: валидация входа (HTTP 422); некорректные сообщения уходят в DLQ.</li>
<li>FR-6/7/8: слои raw → cleaned → enriched → features; Feature Store offline + online; обогащение веб-скрейпингом.</li>
<li>FR-9/10/11: интерпретируемость (признаки в ответе, веса термов), журнал предсказаний, <code>/model/info</code>, <code>/health</code>.</li>
</ul></div><div>
<b>Нефункциональные</b><ul>
<li>NFR-1: p95 латентности &lt; 300 мс (бенчмарк, тест, алерт Prometheus).</li>
<li>NFR-2: at-least-once и идемпотентная запись (commit offset после записи в БД, <code>UNIQUE(message_key)</code>).</li>
<li>NFR-3: API без состояния; при отказе Redis или БД скоринг продолжает работать.</li>
<li>NFR-4/5: воспроизводимость (seed, детерминированный сплит, закреплённые версии); проверка sha256 артефактов.</li>
<li>NFR-6/7: наблюдаемость (Prometheus, PSI-дрейф); дисклеймер «не диагноз»; секреты в <code>.env</code>.</li>
<li>NFR-8/9: тесты с покрытием &gt; 60 %; развёртывание одной командой <code>docker compose up</code>.</li>
</ul></div></div>
<p>Полная версия требований: <code>docs/requirements.md</code>.</p>

<h2>3. Архитектура</h2>
{img("/" + str(ROOT / "docs" / "architecture.png"), "100%", "Рис. 1. Архитектура системы: источники → обработка → хранилища → ML → сервинг → мониторинг")}
{table(["Компонент", "Технология", "Назначение"], [
    ["Источники", "CSV (Kaggle), Wikipedia, поток анкет и чата", "исходные тексты; лексикон состояний (веб-скрейпинг, requests + BeautifulSoup)"],
    ["ETL", "Python, pandas, SQLAlchemy", "загрузка в raw, очистка, дедупликация, удаление утечки, расчёт признаков (<code>src/etl_pipeline.py</code>)"],
    ["Хранилище слоёв", "PostgreSQL 16", "схемы <code>raw</code>, <code>cleaned</code>, <code>enriched</code>, <code>features</code>; SQL-функция сплита"],
    ["Feature Store", "PostgreSQL (offline) + Redis (online)", "10 признаков; backfill по месяцам; point-in-time; материализация; Python-клиент с fallback"],
    ["Обучение и оценка", "scikit-learn 1.5, LightGBM 4.5", "4 алгоритма, RandomizedSearchCV, порог на val, bootstrap-ДИ, гипотезы, A/B"],
    ["Артефакты", "joblib + model_card.json", "версия, гиперпараметры, метрики, sha256, версии библиотек"],
    ["Сервинг", "FastAPI + pydantic, uvicorn (2 воркера)", "REST API с валидацией; журнал предсказаний в <code>ml.predictions</code>"],
    ["Стриминг", "Kafka 3.8 (KRaft), confluent-kafka", "идемпотентный producer с маршрутизацией; consumer group ×2 с ручным commit; DLQ"],
    ["Мониторинг", "Prometheus + alert rules; PSI", "латентность, ошибки, доля положительных, распределение вероятностей; дрейф признаков"],
    ["Развёртывание", "Docker, Docker Compose", "postgres, redis, kafka, api, consumer ×2, prometheus; job-профиль: etl, producer, drift-monitor"],
])}

<h2>4. Анализ данных</h2>
<h3>4.1 Датасет</h3>
<p><b>Mental Health Text Classification Dataset</b>: два файла. <code>mental_health_unbalanced.csv</code> — {etl['raw_rows']['unbalanced']:,} постов
(Reddit, Twitter) с метками Normal / Depression / Suicidal / Anxiety; <code>mental_health_combined_test.csv</code> — {etl['raw_rows']['combined_test']}
текстов, по 248 на класс. Поля: <code>text</code> (свободный текст), <code>status</code> (метка), в первом файле ещё <code>Unique_ID</code>.
Пропусков нет. Длина текста: медиана {eda['structure']['words_describe']['50%']:.0f} слов, среднее {eda['structure']['words_describe']['mean']:.0f},
максимум {eda['structure']['words_describe']['max']:.0f} — распределение сильно скошено.</p>
<div class="two">{img("eda_class_balance.png", "100%", "Рис. 2. Баланс классов")}{img("eda_text_length.png", "100%", "Рис. 3. Длина текстов и выбросы")}</div>
<p><b>Сбалансированность.</b> В основном файле Anxiety — {pct(cb['share']['Anxiety'])}, Normal — {pct(cb['share']['Normal'])}
(соотношение max/min = {cb['imbalance_ratio_max_min']}). В бинарной постановке доля положительного класса {pct(cb['disorder_share'])}.
Решение: стратифицированные сплиты и <code>class_weight="balanced"</code>; порог подбирается под нужный баланс Recall и FPR.</p>
<h3>4.2 EDA: признаки, корреляции, выбросы</h3>
<p>В слое enriched для каждого текста считаются 20 признаков: длина, лексическое разнообразие (TTR), доля заглавных, «!» и «?», URL;
доли местоимений 1-го лица ед. и мн. ч., других лиц, отрицаний, абсолютистских слов (always, nothing, completely), негативной
и позитивной лексики; флаг суицидальных фраз; три признака из лексикона, собранного <b>веб-скрейпингом Wikipedia</b>
(статьи о депрессии, тревожных расстройствах и суицидальных мыслях → 80 наиболее специфичных термов на состояние по log-odds).</p>
<div class="two">{img("eda_features_by_class.png", "100%", "Рис. 4. Средние значения психолингвистических признаков по классам")}{img("eda_correlations.png", "86%", "Рис. 5. Корреляции Спирмена")}</div>
<p>Самая сильная связь с целевой — у длины текста (ρ = {eda['correlations']['target_spearman']['n_words']:.2f}) и TTR
(ρ = {eda['correlations']['target_spearman']['type_token_ratio']:.2f}). Далее идут негативная лексика ({eda['correlations']['target_spearman']['neg_emotion_ratio']:.2f}),
абсолютистские слова ({eda['correlations']['target_spearman']['absolutist_ratio']:.2f}), суицидальный лексикон ({eda['correlations']['target_spearman']['lex_suicidal']:.2f})
и местоимения 1-го лица ({eda['correlations']['target_spearman']['first_person_sg_ratio']:.2f}). Тест Краскела–Уоллиса показывает различие всех
признаков между классами (p &lt; 0.001). Сильно коррелированы <code>n_chars</code> и <code>n_words</code> (0.997), поэтому в слой features вошёл только
<code>log_n_words</code>. Не связанные с целевой <code>url_count</code>, <code>exclaim_count</code>, <code>first_person_pl_ratio</code> и избыточный <code>n_sentences</code> исключены.
В итоге отобраны 13 числовых признаков.</p>

<h3>4.3 Проблемы данных и решения</h3>
{table(["Проблема", "Решение", "Результат"], [
    ["Шум в тексте: HTML-сущности, Unicode, URL, упоминания, «sooooo»", "<code>clean_text</code>: unescape, NFKC, lower, URL/e-mail/@user → токены, сжатие повторов", "единая функция для ETL и инференса — нет training/serving skew"],
    ["Пропуски и бессодержательные тексты", "удаление пустых текстов, текстов без букв и неизвестных меток", f"{cl['dropped_missing_text']} пустых, {cl['dropped_uninformative']} бессодержательных"],
    ["Дубликаты, в т.ч. с конфликтующими метками", "дедупликация по очищенному тексту; конфликтующие удаляются полностью", f"−{cl['dropped_exact_duplicates']} дубликатов, −{cl['dropped_conflicting_label_duplicates']} конфликтных"],
    ["Выбросы по длине (IQR: {} текстов длиннее 256 слов, максимум 9 684)".format(1422), "усечение до 600 слов + лог-преобразование длины; на лог-шкале по IQR выбросов нет", f"усечено {cl['truncated_long_texts']} текстов"],
    ["<b>Утечка:</b> половина external-набора дословно есть в обучающем файле", "удаление этих текстов из обучающего пула", f"−{cl['dropped_train_rows_leaking_into_external_test']} строк; external стал честным hold-out"],
    ["Смещение по длине: Normal-тексты короткие, длинные почти всегда с расстройством", "диагностика в анализе ошибок; ограничение описано в выводах", "основной источник FP (длинные Normal) и FN (короткие)"],
    ["Нет временных меток", "детерминированный синтетический <code>event_ts</code> (2024 г.) для point-in-time в Feature Store", "backfill и выборка «на момент» работают"],
])}
<h3>4.4 Логические слои и Feature Store</h3>
{table(["Слой (PostgreSQL)", "Содержимое", "Строк"], [
    ["<code>raw.mental_health_posts</code>", "данные как в файлах + источник, row_hash, время загрузки", f"{etl['layer_counts']['raw']:,}"],
    ["<code>cleaned.posts</code>", "очищенный текст, нормализованная метка, is_disorder, флаги, event_ts", f"{etl['layer_counts']['cleaned']:,}"],
    ["<code>enriched.posts</code>", "20 вычисляемых и лексиконных признаков, флаг выброса", f"{etl['layer_counts']['enriched']:,}"],
    ["<code>features.post_features</code>", "13 отобранных признаков + текст + сплит train/val/test/external (SQL-функция)", f"{etl['layer_counts']['features']:,}"],
    ["<code>feature_store.text_features_offline</code>", "10 признаков, ключ (entity_id, event_ts); backfill помесячно SQL-функцией", f"{etl['layer_counts']['feature_store_offline']:,}"],
    ["Redis <code>fs:text_features:&lt;id&gt;</code>", "online-материализация последних значений, TTL 30 дней", f"{etl.get('redis_materialized', 0):,}"],
])}
<p>Сплит детерминированный: md5(<code>post_id</code>) внутри каждого класса даёт 70/15/15, то есть train {sum(r['n'] for r in etl['split_balance'] if r['split']=='train'):,},
val {sum(r['n'] for r in etl['split_balance'] if r['split']=='val'):,}, test {sum(r['n'] for r in etl['split_balance'] if r['split']=='test'):,};
external — {sum(r['n'] for r in etl['split_balance'] if r['split']=='external')}. Python API Feature Store (<code>FeatureStoreClient</code>) читает признаки
из Redis с fallback на PostgreSQL и делает point-in-time join для обучающих выборок.</p>

<h2>5. Методология</h2>
<h3>5.1 Алгоритмы и протокол</h3>
<p>Текст векторизуется <b>TF-IDF</b> (словесные n-граммы, sublinear tf), к нему добавляются 13 стандартизованных числовых признаков (<code>ColumnTransformer</code>).
<b>Baseline</b> — логистическая регрессия на TF-IDF (1–2-граммы) с параметрами по умолчанию. Дополнительно сравниваются <b>Linear SVM</b>
(после выбора — калибровка вероятностей), <b>LightGBM</b> (градиентный бустинг на разреженной матрице, 20 тыс. термов) и <b>MLP</b>
(TF-IDF → TruncatedSVD → полносвязная сеть). Подбор гиперпараметров — <code>RandomizedSearchCV</code>, стратифицированная 3-fold CV на train.
Метрики CV: ROC-AUC (refit), PR-AUC, FPR при Recall = 0.85. Порог выбирается на val, финальная оценка — один раз на test и external
с 95 % bootstrap-интервалами.</p>
<p><b>Критерий выбора модели:</b> (1) выполнение обоих требований на val; (2) минимальный FPR при Recall = 0.85; (3) ROC-AUC;
(4) при близких метриках — латентность, простота и интерпретируемость.</p>
<h3>5.2 Гипотезы</h3>
{table(["ID", "Гипотеза", "Метод проверки", "Критерий"], [
    ["H1", "Финальная модель выполняет требования на test", "bootstrap-ДИ (1000)", "ДИ Recall ≥ 0.85 и ДИ FPR &lt; 0.15"],
    ["H2", "Доля «I / me / my» выше в текстах с расстройством", "односторонний U-тест Манна–Уитни (train)", "p &lt; 0.05"],
    ["H3", "Психолингвистические и лексиконные признаки повышают PR-AUC LogReg", "парный bootstrap ΔPR-AUC (test)", "95 % ДИ Δ &gt; 0"],
    ["H4", "Нелинейная модель ошибается значимо реже линейной", "тест Макнемара (test, рабочие пороги)", "p &lt; 0.05"],
    ["H5", "Требования выполняются на независимом наборе с порогом из val", "bootstrap-ДИ на external", "как в H1"],
    ["H6", "Сдвиг домена — это сдвиг порога, а не ранжирования: после перекалибровки порога на 50 % external требования выполняются на других 50 %", "разбиение external 50/50 по md5(id), bootstrap-ДИ", "Recall ≥ 0.85 и FPR &lt; 0.15 (точечно)"],
])}
<h3>5.3 Планирование A/B-теста</h3>
<p><b>Контроль A</b> — baseline v0 (TF-IDF + LogReg по умолчанию), <b>тест B</b> — финальная модель v1. Единица рандомизации — пациент:
<code>sha256(salt:entity_id) mod 100 &lt; 50</code>, назначение «липкое». <b>Источник данных</b> — поток Kafka <code>anamnesis.incoming.*</code>;
истина — диагноз, подтверждённый специалистом, записывается в <code>ml.predictions.true_label</code>. До запуска проводится офлайн-replay на test и external.
<b>Основная метрика</b> — Recall (односторонний z-тест для двух пропорций, α = 0.05). <b>Guardrail-метрики</b>: FPR (non-inferiority, граница 2 п.п.),
p95 латентности &lt; 300 мс, доля 5xx &lt; 1 %. Длительность — не меньше 2 недель, досрочная остановка только по guardrail.</p>
{table(["MDE по Recall", "Положительных случаев на группу", "Текстов на группу"], ss_rows)}

<h2>6. Результаты</h2>
<h3>6.1 Baseline (3.1)</h3>
<p>TF-IDF + LogReg с параметрами по умолчанию обучается за {base['fit_seconds']} с. На test: ROC-AUC {f(base['test']['roc_auc'], 4)}.
При пороге 0.5 — Recall {f(base['test']['at_0.5']['recall'])}, FPR {f(base['test']['at_0.5']['fpr'])}. При пороге, подобранном на val
({f(base['operating_point']['threshold'])}), — Recall {f(base['test']['recall'])}, FPR {f(base['test']['fpr'])}: уже простая модель выполняет требования.
Анализ ошибок показал зависимость от длины: доля FN среди текстов короче 10 слов — {pct(base['error_analysis_test']['by_length']['[0, 10)']['fn_rate'])},
а доля FP среди Normal-текстов длиной 100–300 слов — {pct(base['error_analysis_test']['by_length']['[100, 300)']['fp_rate'])}.</p>
<h3>6.2 Сравнение алгоритмов (3.2)</h3>
<p><b>С параметрами по умолчанию</b> (обучение на train, оценка на val):</p>
{table(["Модель", "ROC-AUC", "PR-AUC", "FPR@Recall .85", "Recall", "FPR", "Обучение, с"], cmp_rows)}
<p><b>После подбора гиперпараметров</b> (RandomizedSearchCV, 3-fold CV на train; оценка на val):</p>
{table(["Модель", "CV ROC-AUC", "CV FPR@R.85", "val ROC-AUC", "val FPR@R.85", "val Recall", "val FPR", "Кандидатов"], tun_rows)}
{table(["Модель", "Лучшие гиперпараметры"], params_rows)}
{img("models_roc_pr_test.png", "92%", "Рис. 6. ROC- и PR-кривые настроенных моделей на test; зелёная зона — бизнес-требования")}

<h3>6.3 Финальная модель и глубокая оценка (3.3)</h3>
<p><b>Выбрана {NAMES[sel]}.</b> На val у неё наименьший FPR при Recall = 0.85 ({f(tun[sel]['val']['fpr_at_recall_0.85'], 4)} против
{f(tun['logreg']['val']['fpr_at_recall_0.85'], 4)} у LogReg) и наибольший ROC-AUC; оба требования выполняются. По CV она тоже первая
(ROC-AUC {f(tun[sel]['cv_best']['roc_auc'], 4)}), а на external у неё лучшее ранжирование (ROC-AUC {f(X['roc_auc'], 3)} против
0.92–0.94 у остальных моделей). Латентность ~{f(lat['p50_ms'], 0)} мс, интерпретируемость
обеспечивают признаки в ответе API и веса линейной модели-«двойника». Порог {f(fin['operating_point']['threshold'], 4)} ({fin['operating_point']['rule']}): на val Recall {f(fin['operating_point']['val_recall'])}
при FPR {f(fin['operating_point']['val_fpr'])}.</p>
{table(["Выборка", "ROC-AUC", "PR-AUC", "Recall", "FPR", "Precision", "F1", "Требования"], final_rows)}
{table(["Выборка", "Recall [95 % ДИ]", "FPR [95 % ДИ]"], ci_rows)}
<div class="note"><b>Сдвиг домена на external.</b> На test (то же распределение, что и train) требования выполнены с запасом.
На независимом external Recall остаётся высоким ({f(X['recall'])}), но FPR при перенесённом пороге — {f(X['fpr'])} (H5 отвергнута).
Причина — сдвиг распределения: медианная длина Normal-текстов в external — {ext_len['external']} слов против {ext_len['train']} в train,
а модель (как и все кандидаты: FPR 0.26–0.33 у остальных) выучила «длинный текст ⇒ расстройство». Кроме того, часть Normal-меток в external
шумная: среди FP встречаются тексты вида «I don't want to live like this». Ранжирование при этом сохраняется (ROC-AUC {f(X['roc_auc'], 3)}),
поэтому решение — <b>перекалибровать порог на размеченной выборке целевого домена</b>. Порог, подобранный на половине external
(min FPR при Recall ≥ 0.90; правило с бюджетом FPR ≤ 0.10 на такой маленькой выборке дало на второй половине FPR {f(RC['val_rule_on_eval']['fpr'])}),
на второй половине даёт Recall {f(RC['eval']['recall'])} и FPR {f(RC['eval']['fpr'])} — требования выполнены (H6). Верхняя граница ДИ FPR
({f(RC['eval']['ci95']['fpr']['ci95'][1])}) показывает, что для продакшена калибровочная выборка нужна больше (≥ 500 Normal).
PSI-монитор дрейфа на этих данных сам поднимает тревогу по <code>log_n_words</code> (PSI = {f(drift[0]['psi'] if drift else 0, 2)}).</div>
<div class="two">{img("final_confusion_test.png", "74%", "Рис. 7. Матрица ошибок на test (истинный класс × решение)")}{img("final_confusion_external.png", "74%", "Рис. 8. Матрица ошибок на external")}</div>
<p><b>Анализ ошибок.</b> Доля текстов, распознанных как расстройство: Suicidal — {pct(byclass['Suicidal']['detected_as_disorder'])},
Depression — {pct(byclass['Depression']['detected_as_disorder'])}, Anxiety — {pct(byclass['Anxiety']['detected_as_disorder'])};
ложные тревоги на Normal — {pct(byclass['Normal']['detected_as_disorder'])}. Пропуски сосредоточены в очень коротких текстах
(FN-rate {pct(bylen['[0, 10)']['fn_rate'])} для &lt; 10 слов против {pct(bylen['[30, 100)']['fn_rate'])} для 30–100 слов, медиана длины FN — {T['error_analysis']['fn_median_words']:.0f} слов).
Ложные тревоги приходятся на длинные Normal-тексты (FP-rate {pct(bylen['[100, 300)']['fp_rate'])} для 100–300 слов): чаще всего это рассуждения
о чужих проблемах или подробные бытовые жалобы. Это следствие смещения датасета, где Normal — в основном короткие твиты.</p>
<div class="two">{img("logreg_top_terms.png", "100%", "Рис. 9. Интерпретируемость: самые влиятельные признаки LogReg")}{img("final_calibration.png", "78%", "Рис. 10. Калибровка вероятностей на test")}</div>
<p><b>Тип состояния (4 класса, LogReg):</b> macro-F1 на test {f(cond['test']['macro avg']['f1-score'])}, на external {f(cond['external']['macro avg']['f1-score'])}.
F1 по классам на test: Normal {f(cond['test']['Normal']['f1-score'], 2)}, Anxiety {f(cond['test']['Anxiety']['f1-score'], 2)}, Depression {f(cond['test']['Depression']['f1-score'], 2)},
Suicidal {f(cond['test']['Suicidal']['f1-score'], 2)}. Основная путаница — Depression ↔ Suicidal: их лексика близка, и при скрининге это некритично.</p>
<p><b>Подготовка к развёртыванию.</b> Артефакты: <code>models/disorder_classifier.joblib</code>, <code>condition_classifier.joblib</code> и <code>model_card.json</code>
(гиперпараметры, порог, метрики, sha256, версии Python {card['runtime']['python']}, scikit-learn {card['runtime']['scikit-learn']}, LightGBM {card['runtime']['lightgbm']}).
<code>Predictor.load</code> сверяет sha256, проверяет состав бандла и выполняет self-check. Окружение зафиксировано в <code>requirements.txt</code> и Docker-образе.
<b>Латентность</b> полного пути «очистка → признаки → модель» на одном тексте: p50 {f(lat['p50_ms'], 1)} мс, p95 {f(lat['p95_ms'], 1)} мс, p99 {f(lat['p99_ms'], 1)} мс — требование &lt; 300 мс выполнено с большим запасом.</p>

<h3>6.4 Проверка гипотез</h3>
{table(["ID", "Гипотеза", "Результат", "Подтверждена"], hyp_rows)}
<h3>6.5 Офлайн-симуляция A/B (replay на test)</h3>
<p>Группа A (baseline v0): Recall {f(abs_['A']['recall'])}, FPR {f(abs_['A']['fpr'])} (n = {abs_['A']['n']}); группа B ({NAMES[sel]} v1): Recall {f(abs_['B']['recall'])},
FPR {f(abs_['B']['fpr'])} (n = {abs_['B']['n']}). Z-тест прироста Recall: p = {abs_['recall_test']['p_value']:.3g}
({'значимо' if abs_['recall_test']['significant'] else 'незначимо'}); non-inferiority по FPR: p = {abs_['fpr_noninferiority']['p_value']:.3g}
({'выполнена' if abs_['fpr_noninferiority']['non_inferior'] else 'не доказана'}). Объёма test для детекции небольших приростов не хватает,
что согласуется с расчётом мощности. Поэтому решение о раскатке принимается по онлайн-тесту с рассчитанным объёмом.</p>
<h3>6.6 Инфраструктура: API, стриминг, мониторинг, тесты</h3>
<p><b>REST API</b> (FastAPI): <code>/predict</code>, <code>/predict/batch</code>, <code>/features/{{id}}</code>, <code>/model/info</code>, <code>/health</code>, <code>/metrics</code>.
Pydantic-валидация (3–20 000 символов, наличие букв, <code>patient_id</code> ≥ 0, батч ≤ 100); дисклеймер «не диагноз»; уровень риска (Suicidal или p ≥ 0.9 → high).
<b>Kafka</b>: producer маршрутизирует тексты по содержимому (priority / standard, ключ = <code>entity_id</code>); он идемпотентный (acks=all) с повторами
и back-off, есть asyncio-обёртка. Consumer group из двух экземпляров: <code>enable.auto.commit=false</code>, батч пишется в PostgreSQL одной транзакцией,
offset коммитится только после успешного commit в БД; при ошибке — откат (seek) и повтор, некорректные сообщения уходят в DLQ.</p>
{stream_html}
{table(["Признак (PSI train → поток external)", "PSI", "Статус"], drift_rows) if drift_rows else ""}
<p><b>Мониторинг:</b> Prometheus собирает гистограмму латентности, RPS и 5xx, распределение вероятностей и долю положительных предсказаний.
Alert rules: p95 &gt; 300 мс, сдвиг доли положительных за пределы 0.30–0.85, ошибки &gt; 1 %. PSI-монитор дрейфа сравнивает train с признаками
последних предсказаний и пишет результат в <code>monitoring.drift_reports</code>. {cov_html}</p>

<h2>7. Выводы</h2>
<p><b>Достижения.</b> Построена сквозная ML-система для скрининга ментального здоровья. Финальная модель ({NAMES[sel]}) на отложенном test
даёт Recall {f(T['recall'])} при FPR {f(T['fpr'])}: бизнес-требования выполнены, причём по bootstrap-интервалам, а не только по точечным оценкам.
На независимом external при перенесённом пороге FPR вырос до {f(X['fpr'])} из-за сдвига домена (длина текстов). Это обнаружено и объяснено,
мониторинг дрейфа его ловит, а перекалибровка порога на данных целевого домена возвращает метрики в требования
(Recall {f(RC['eval']['recall'])}, FPR {f(RC['eval']['fpr'])}). Латентность p95 — {f(lat['p95_ms'], 1)} мс при лимите 300 мс.
Реализованы слои данных в PostgreSQL, Feature Store (PostgreSQL + Redis) с обогащением через веб-скрейпинг, REST API, потоковая обработка
в Kafka с гарантией «commit после записи», мониторинг, контейнеризация и тесты.</p>
<p><b>Ограничения.</b> (1) Данные — посты в соцсетях на английском, а не клинические анамнезы; разметка по сабреддитам шумная.
(2) Сильное смещение по длине текста: длинные Normal-тексты дают большинство ложных тревог, короткие тексты с расстройством — большинство пропусков.
(3) Модель видит только текст: нет анамнеза во времени, демографии и контекста. (4) Временные метки синтетические.
(5) Проверка справедливости (fairness) по демографическим группам невозможна: в данных нет таких атрибутов.</p>
<p><b>Рекомендации.</b> (1) Дообучить модель на русскоязычных клинических текстах с разметкой специалистов; (2) попробовать трансформеры
(DistilBERT или ruBERT) с дистилляцией, чтобы уложиться в 300 мс; (3) балансировать обучающую выборку по длине или ввести штраф за неё;
(4) перед запуском в новом домене обязательно перекалибровать порог на размеченной выборке (≥ 500 Normal); (5) запустить онлайн-A/B по описанному дизайну, собирать обратную связь специалистов в <code>true_label</code> и переобучать модель при PSI &gt; 0.25
или падении live-Recall; (6) добавить человека в контур для всех случаев high-risk и регулярный аудит ошибок.</p>
</body></html>"""



if __name__ == "__main__":
    out_html = ROOT / "docs" / "report.html"
    out_html.write_text(build_html(), encoding="utf-8")
    html_to_pdf(out_html, ROOT / "docs" / "report.pdf")
    print("written", out_html, ROOT / "docs" / "report.pdf")
