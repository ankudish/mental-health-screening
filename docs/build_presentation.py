"""Builds docs/presentation.html and docs/presentation.pdf (16:9 slides) from reports/*.json.

Run:  python docs/build_presentation.py"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from docs.build_report import (AB_SS, NAMES, RC, drift, pv, ab, base, card, cl, cmp_, cond, cov, etl, f, fin, hyp, img_tag,  # noqa: E402
                               lat, latx, pct, rt, sel, best, single, stream, tun)
from docs.pdf import html_to_pdf  # noqa: E402

T, X = fin["test"], fin["external"]
H = hyp


def slide(title, body, num):
    return f'<section><h2>{title}</h2><div class="body">{body}</div><div class="foot">Скрининг ментального здоровья · вариант Г<span>{num}</span></div></section>'


def tbl(header, rows):
    th = "".join(f"<th>{h}</th>" for h in header)
    tr = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table>"


def yes(b):
    return '<b class="ok">✔</b>' if b else '<b class="bad">✘</b>'


slides = []
add = lambda t, b: slides.append(slide(t, b, len(slides) + 2))  # noqa: E731

title = f"""<section class="title"><div>
<div class="tag">Итоговая аттестация · «Инженер-архитектор в сфере ИИ»</div>
<h1>Система оценки наличия расстройств<br>по анамнезу</h1>
<p class="lead">Здравоохранение</p>
<p class="author">Ирина Анкудинова</p></div></section>"""

add("Бизнес-задача и требования", f"""
<div class="cols"><div>
<p>В клинику поступает поток текстов: анкеты, чат, заметки приёма. Специалисты не успевают разобрать всё вручную,
поэтому случаи с признаками <b>депрессии, тревожности и суицидальных мыслей</b> ждут разбора часами.</p>
<p><b>Решение:</b> автоматический скрининг каждого текста в реальном времени и приоритетная очередь для специалиста.</p>
<p><b>ML-постановка:</b> одна модель на 4 класса (Normal / Anxiety / Depression / Suicidal). Решение «есть признаки расстройства» — 1 − P(Normal) ≥ порога; из той же модели — тип состояния и P(Suicidal) для очереди.</p>
</div><div>
{tbl(["Требование", "Цель", "Почему"], [["Recall", "≥ 0.85", "пропуск расстройства — самая дорогая ошибка"],
     ["FPR", "&lt; 0.15", "ложные тревоги перегружают врачей"], ["Латентность", "&lt; 300 мс", "работа в реальном времени"],
     ["Режим работы", "Real Time", "API + поток Kafka"]])}
<p class="small">Дополнительно (наши): ROC-AUC, PR-AUC, FPR при Recall = 0.85; бизнес-KPI в A/B — precision подтверждения ≥ 0.8, время до очереди &lt; 1 мин, нагрузка −50 %.
Порог подбирается на val: максимальный Recall при FPR ≤ 0.10 — запас 0.05 до лимита.</p>
<p class="small"><b>Система не ставит диагноз</b> — это инструмент поддержки решений специалиста.</p>
</div></div>""")

add("Проектные требования и их реализация", f"""
{tbl(["Требование", "Реализация"], [
    ["Объяснение результатов (FR-08)", "топ-5 признаков с вкладом (TreeSHAP) в каждом ответе API"],
    ["Защита персональных и медицинских данных", "ключ <code>X-API-Key</code>; в БД — без текста, ID псевдонимизирован (HMAC-SHA256); всё внутри контура. Исходное сообщение с текстом и ID хранится в Kafka 7 дней (срок топика по умолчанию)"],
    ["Повторное обучение (FR-10)", "ETL → обучение → реестр <code>ml.model_registry</code> → <code>POST /model/reload</code> без перезапуска"],
    ["Сохранение результатов (FR-09)", "<code>/predict</code>: только при <code>consent_to_store = true</code>; <code>/anamnesis</code>: всегда (очередь специалиста); без текста, с псевдонимом"],
    ["Интеграция с ИС здравоохранения", "REST API (OpenAPI) и Kafka-топики; Docker Compose"],
    ["Производительность", f"p95 = {f(latx['p95_ms'], 1)} мс вместе с объяснением (лимит 300 мс)"],
])}
<p class="small">Ограничения: англоязычные посты соцсетей вместо клинических анамнезов, шумная разметка, только 3 состояния, синтетические временные метки.</p>""")

add("Архитектура решения", img_tag(ROOT / "docs" / "architecture_slides.png", "max-height:132mm"))

add("Данные и EDA", f"""<div class="cols"><div>
<ul><li><b>{etl['raw_rows']['unbalanced']:,}</b> постов + <b>{etl['raw_rows']['combined_test']}</b> в сбалансированном наборе</li>
<li>Классы: Normal 37 %, Depression 29 %, Suicidal 23 %, Anxiety 11 %; расстройство — 63 %</li>
<li>Длина: медиана 48 слов, максимум 9 684 → усечение до 600 слов и log-преобразование</li>
<li>Сильнейшие сигналы: длина (ρ = 0.66), TTR (−0.64), негативная лексика (0.45), абсолютистские слова (0.41)</li>
<li>Тест Краскела–Уоллиса: все признаки различаются между классами (p &lt; 0.001)</li></ul>
{img_tag(ROOT / "docs/figures/eda_class_balance.png", "width:100%")}
</div><div>{img_tag(ROOT / "docs/figures/eda_features_by_class.png", "width:100%")}
{img_tag(ROOT / "docs/figures/eda_text_length.png", "width:100%")}</div></div>""")

add("Очистка и логические слои (PostgreSQL)", f"""<div class="cols"><div>
{tbl(["Шаг очистки", "Эффект"], [["HTML, Unicode, lower, URL / @user → токены, сжатие повторов", "единая функция для ETL и API"],
     ["Пустые и бессодержательные тексты", f"−{cl['dropped_missing_text'] + cl['dropped_uninformative']}"],
     ["Дубликаты / конфликтующие метки", f"−{cl['dropped_exact_duplicates']} / −{cl['dropped_conflicting_label_duplicates']}"],
     ["Выбросы длины (&gt; 600 слов)", f"усечено {cl['truncated_long_texts']}"],
     ["<b>Утечка</b>: external-тексты в обучающем файле", f"−{cl['dropped_train_rows_leaking_into_external_test']}"]])}
</div><div>
{tbl(["Слой", "Строк"], [["raw.mental_health_posts", f"{etl['layer_counts']['raw']:,}"], ["cleaned.posts", f"{etl['layer_counts']['cleaned']:,}"],
     ["enriched.posts (20 признаков)", f"{etl['layer_counts']['enriched']:,}"], ["features.post_features (13 + split)", f"{etl['layer_counts']['features']:,}"],
     ["feature_store offline", f"{etl['layer_counts']['feature_store_offline']:,}"], ["Redis online", f"{etl.get('redis_materialized', 0):,}"]])}
<p class="small">Сплит 70/15/15 — детерминированный (md5 от id внутри класса), SQL-функция <code>features.build_post_features()</code>.</p>
</div></div>""")

add("Feature Store и обогащение через веб-скрейпинг", """<div class="cols"><div>
<h3>Offline (PostgreSQL)</h3><ul>
<li><code>text_features_offline</code>: 13 признаков (как у модели), ключ <code>(entity_id, event_ts)</code></li>
<li>ETL: raw → feature engineering → запись в хранилище</li>
<li>SQL-функции <code>backfill_text_features</code> и <code>backfill_range_monthly</code> — заполнение истории</li>
<li><code>get_features_as_of</code> и point-in-time join для обучающих выборок</li></ul>
<h3>Online (Redis)</h3><ul><li>Материализация последних значений: <code>fs:text_features:&lt;id&gt;</code>, TTL 30 дней</li>
<li>Python API <code>FeatureStoreClient</code>: Redis → fallback на PostgreSQL; эндпоинт <code>GET /features/{id}</code></li></ul>
</div><div><h3>Веб-скрейпинг</h3><ul>
<li>15 страниц NIMH и MedlinePlus (гос. источники США, общественное достояние) о депрессии, тревоге и суициде: requests + BeautifulSoup, веб-сервис NLM</li>
<li>Log-odds специфичности → 80 термов на состояние → <code>data/external/condition_lexicon.json</code> (версия + sha256)</li>
<li>Пересборка раз в квартал / по требованию → ETL → переобучение; API проверяет версию лексикона в model card</li>
<li>Признаки <code>lex_depression</code>, <code>lex_anxiety</code>, <code>lex_suicidal</code> — доля токенов из лексикона</li>
<li>Психолингвистика: доля «I / me / my», абсолютистские слова, отрицания, негативные и позитивные эмоции, суицидальные фразы</li></ul></div></div>""")

add("Методология экспериментов", f"""<div class="cols"><div><ul>
<li><b>Baseline v0</b>: TF-IDF (1–2-граммы) + LogReg с параметрами по умолчанию</li>
<li><b>Кандидаты</b>: LogReg, Linear SVM и LightGBM — TF-IDF + 13 числовых признаков; MLP — TF-IDF → SVD → NN</li>
<li><b>Подбор</b>: RandomizedSearchCV, стратифицированная 3-fold CV на train; ROC-AUC (refit), PR-AUC, FPR@Recall .85</li>
<li><b>Порог</b> — на val; финальная оценка — test и external с bootstrap-ДИ</li>
<li><b>Выбор</b>: требования → min FPR@Recall .85 → ROC-AUC → латентность и интерпретируемость</li></ul></div><div>
{tbl(["", "Гипотеза", "Метод"], [["H1", "требования на test", "bootstrap-ДИ"], ["H2", "больше «I / me / my» при расстройстве", "U-тест Манна–Уитни"],
     ["H3", "признаки + лексикон повышают PR-AUC", "парный bootstrap"], ["H4", "нелинейная модель лучше линейной", "тест Макнемара"],
     ["H5", "перенос на внешний набор", "bootstrap-ДИ"], ["H6", "сдвиг домена лечится перекалибровкой порога", "50/50 по external"]])}</div></div>""")

cmp_rows = [[NAMES[m], f(cmp_[m]["val"]["roc_auc"], 4), f(tun[m]["val"]["roc_auc"], 4), f(cmp_[m]["val"]["fpr_at_recall_0.85"], 4),
             f(tun[m]["val"]["fpr_at_recall_0.85"], 4), f(tun[m]["cv_best"]["roc_auc"], 4)] for m in tun]
add("Сравнение алгоритмов: до и после подбора", f"""<div class="cols"><div>
{tbl(["Модель", "ROC-AUC<br>default", "ROC-AUC<br>tuned", "FPR@R.85<br>default", "FPR@R.85<br>tuned", "CV<br>ROC-AUC"], cmp_rows)}
<p class="small">Baseline v0 на test: ROC-AUC {f(base['test']['roc_auc'], 4)}, Recall {f(base['test']['recall'])}, FPR {f(base['test']['fpr'])}.<br>
Лучшие параметры {NAMES[best]}: {', '.join(f"{k.split('__')[-1]}={(round(v, 4) if isinstance(v, float) else v)}" for k, v in tun[best]['best_params'].items())}</p>
</div><div>{img_tag(ROOT / "docs/figures/models_roc_pr_test.png", "width:100%")}</div></div>""")

add(f"Финальная модель: {NAMES[sel]}", f"""<div class="cols"><div>
{tbl(["Выборка", "Recall [95 % ДИ]", "FPR [95 % ДИ]", "ROC-AUC", "OK"], [
    ["test", f"{f(T['recall'])}<br><small>[{f(T['ci95']['recall']['ci95'][0])}; {f(T['ci95']['recall']['ci95'][1])}]</small>",
     f"{f(T['fpr'])}<br><small>[{f(T['ci95']['fpr']['ci95'][0])}; {f(T['ci95']['fpr']['ci95'][1])}]</small>", f(T['roc_auc'], 4), yes(T['meets_requirements'])],
    ["external", f"{f(X['recall'])}<br><small>[{f(X['ci95']['recall']['ci95'][0])}; {f(X['ci95']['recall']['ci95'][1])}]</small>",
     f"{f(X['fpr'])}<br><small>[{f(X['ci95']['fpr']['ci95'][0])}; {f(X['ci95']['fpr']['ci95'][1])}]</small>", f(X['roc_auc'], 4), yes(X['meets_requirements'])]])}
<ul><li>Одна модель вместо двух: не хуже бинарной LightGBM (val FPR@R.85 {f(single['single']['val']['fpr_at_recall_085'], 4)} против {f(single['binary']['val']['fpr_at_recall_085'], 4)}) и сразу даёт тип состояния</li>
<li>Порог {f(fin['operating_point']['threshold'], 3)} на 1 − P(Normal): максимальный Recall при FPR ≤ 0.10 на val</li>
<li>Латентность p50 / p95: {f(lat['p50_ms'], 1)} / {f(lat['p95_ms'], 1)} мс</li>
<li>Тип состояния (та же модель): macro-F1 {f(cond['test']['macro avg']['f1-score'])} (test), {f(cond['external']['macro avg']['f1-score'])} (external)</li>
<li>Артефакты: joblib + model_card (sha256, версии), загрузка с проверкой и self-check</li></ul>
<p class="disclaimer"><b>Сдвиг домена на external:</b> Normal-тексты там длиннее (медиана 28 слов против 11) → FPR {f(X['fpr'])} при пороге из val.
Ранжирование сохранилось (ROC-AUC {f(X['roc_auc'])}). После перекалибровки порога на 50 % external: Recall {f(RC['eval']['recall'])}, FPR {f(RC['eval']['fpr'])} ✔.
PSI-монитор: log_n_words = {f(next((d['psi'] for d in drift if d['feature'] == 'log_n_words'), 0), 2) if drift else '—'} (alert).</p>
</div><div class="stack">{img_tag(ROOT / "docs/figures/final_confusion_test.png", "height:62mm")}{img_tag(ROOT / "docs/figures/final_confusion_external.png", "height:62mm")}</div></div>""")

ea = T["error_analysis"]
add("Анализ ошибок и интерпретируемость", f"""<div class="cols"><div>
<ul><li>Обнаружено: Suicidal {pct(ea['by_class']['Suicidal']['detected_as_disorder'])}, Depression {pct(ea['by_class']['Depression']['detected_as_disorder'])},
Anxiety {pct(ea['by_class']['Anxiety']['detected_as_disorder'])}</li>
<li><b>FN</b> — короткие тексты: FN-rate {pct(ea['by_length']['[0, 10)']['fn_rate'])} при &lt; 10 слов (медиана FN — {ea['fn_median_words']:.0f} слов)</li>
<li><b>FP</b> — длинные Normal-тексты: FP-rate {pct(ea['by_length']['[100, 300)']['fp_rate'])} при 100–300 словах</li>
<li>Причина — смещение датасета: Normal ≈ короткие твиты</li>
<li>Калибровка вероятностей на test близка к диагонали, поэтому вероятность можно показывать врачу</li></ul>
{img_tag(ROOT / "docs/figures/final_calibration.png", "height:58mm")}
</div><div>{img_tag(ROOT / "docs/figures/final_shap_global.png", "width:100%")}</div></div>""")

abs_ = ab["offline_simulation_test"]
add("Гипотезы и A/B-тест", f"""<div class="cols"><div>
{tbl(["", "Результат", ""], [
    ["H1", f"Recall-ДИ ≥ {f(H['H1']['recall']['ci95'][0])}, FPR-ДИ ≤ {f(H['H1']['fpr']['ci95'][1])}", yes(H['H1']['confirmed'])],
    ["H2", f"p {pv(H['H2']['p_value'])}, медианы {f(H['H2']['median_disorder'], 3)} vs {f(H['H2']['median_normal'], 3)}", yes(H['H2']['confirmed'])],
    ["H3", f"ΔPR-AUC = {H['H3']['delta_pr_auc']['diff']:+.4f} [{H['H3']['delta_pr_auc']['ci95'][0]:+.4f}; {H['H3']['delta_pr_auc']['ci95'][1]:+.4f}]", yes(H['H3']['confirmed'])],
    ["H4", f"Макнемар p = {H['H4']['p_value']:.3g}; ошибок {H['H4']['errors_nonlinear']} vs {H['H4']['errors_linear']}", yes(H['H4']['confirmed'])],
    ["H5", f"external, порог из val: Recall {f(H['H5']['recall']['value'])}, FPR {f(H['H5']['fpr']['value'])}", yes(H['H5']['confirmed'])],
    ["H6", f"external после перекалибровки порога: Recall {f(H['H6']['recall']['value'])}, FPR {f(H['H6']['fpr']['value'])}", yes(H['H6']['confirmed'])]])}
</div><div>
<ul><li><b>A</b>: baseline v0 · <b>B</b>: {NAMES[sel]} v2 · 50/50 по sha256(entity_id)</li>
<li>Данные: поток Kafka + подтверждённые диагнозы (<code>true_label</code>)</li>
<li>Основная метрика: Recall (z-тест, α = 0.05); guardrails: FPR (non-inferiority 2 п.п.), p95 &lt; 300 мс, 5xx &lt; 1 %</li></ul>
{tbl(["MDE", "Текстов на группу"], AB_SS)}
<p class="small">Офлайн-replay на test: Recall A {f(abs_['A']['recall'])} → B {f(abs_['B']['recall'])}, FPR A {f(abs_['A']['fpr'])} → B {f(abs_['B']['fpr'])} (p = {abs_['recall_test']['p_value']:.2g}).</p>
</div></div>""")

stream_li = ""
if stream:
    stream_li = (f"<li>Живой прогон: {stream['produced']['sent']} сообщений → 2 консьюмера → {stream['db']['rows']} строк в БД без дублей; "
                 f"live Recall {f(stream['db']['recall'])}, FPR {f(stream['db']['fpr'])}</li>")
add("Развёртывание: API, Kafka, мониторинг", f"""<div class="cols"><div>
<h3>FastAPI</h3><ul><li>Синхронно: <code>/predict</code>, <code>/predict/batch</code>; асинхронно: <code>POST /anamnesis</code> → Kafka, <code>GET /anamnesis/{{key}}</code></li>
<li>Сервис: <code>/model/reload</code>, <code>/model/info</code>, <code>/features/{{id}}</code>, <code>/health</code>, <code>/metrics</code></li>
<li>Pydantic-валидация, дисклеймер, уровень риска, журнал предсказаний в <code>ml.predictions</code></li></ul>
<h3>Kafka</h3><ul><li>Producer: priority / standard решает модель (P(расстройство) ≥ порога и P(Suicidal) ≥ {rt['priority_threshold']}, подобрано на val; без модели — ключевые слова), key = entity_id, idempotence, retries</li>
<li>Одна consumer group из 2 экземпляров: ручной commit <b>после</b> транзакции в PostgreSQL, rewind при сбое, DLQ, идемпотентный sink</li>{stream_li}</ul>
</div><div><h3>Мониторинг</h3><ul><li>Prometheus: латентность, RPS, 5xx, доля положительных, распределение вероятностей</li>
<li>Alert rules: p95 &gt; 300 мс, сдвиг доли положительных, ошибки &gt; 1 %</li><li>PSI-дрейф признаков → <code>monitoring.drift_reports</code></li></ul>
<h3>Docker Compose и качество</h3><ul><li>postgres, redis, kafka, api, consumer (2 экземпляра), prometheus + jobs: etl / lexicon / producer / drift-monitor; Kafka UI (tools)</li>
<li>{('Тесты: ' + str(cov['tests']) + ' unit + integration, покрытие ' + str(cov['total']) + ' %') if cov else 'Unit- и интеграционные тесты'}</li>
<li>README, docs, отдельные коммиты Git под каждую задачу</li></ul></div></div>""")

add("Выводы", f"""<div class="cols"><div><h3>Достигнуто</h3><ul>
<li>Требования выполнены на test: Recall {f(T['recall'])} / FPR {f(T['fpr'])}; p95 — {f(lat['p95_ms'], 1)} мс</li>
<li>Найден сдвиг домена на external (FPR {f(X['fpr'])}); он виден в мониторинге (PSI), а после перекалибровки порога метрики возвращаются в требования ({f(RC['eval']['recall'])} / {f(RC['eval']['fpr'])})</li>
<li>Слои данных, Feature Store (PostgreSQL + Redis), скрейпинг, API, Kafka, мониторинг, Docker, тесты</li>
<li>Найдена и устранена утечка: {cl['dropped_train_rows_leaking_into_external_test']} external-текстов были в обучающем файле</li></ul>
<h3>Ограничения</h3><ul><li>Соцсети вместо клинических анамнезов, английский язык</li><li>Смещение по длине текста (FP и FN)</li>
<li>Нет демографии — fairness проверить нельзя; синтетические временные метки</li></ul></div><div>
<h3>Рекомендации</h3><ul><li>Дообучить модель на русскоязычных клинических текстах с разметкой врачей</li>
<li>Трансформеры (ruBERT / DistilBERT) + дистилляция в рамках 300 мс</li><li>Балансировка по длине текста</li>
<li>Перекалибровка порога на данных нового домена (≥ 500 Normal) перед запуском</li><li>Онлайн-A/B по описанному дизайну; обратная связь врачей → переобучение при PSI &gt; 0.25</li>
<li>Человек в контуре для всех high-risk случаев</li></ul>
<p class="disclaimer">Система поддерживает решение, но не ставит диагноз: каждый положительный результат проверяет специалист.</p></div></div>""")

CSS = """
@page { size: 297mm 167mm; margin: 0; }
* { box-sizing: border-box; }
body { margin: 0; font-family: -apple-system, 'Helvetica Neue', Arial, sans-serif; color: #1d2329; }
section { width: 297mm; height: 167mm; padding: 11mm 14mm 12mm; position: relative; page-break-after: always; overflow: hidden; }
section h2 { margin: 0 0 5mm; font-size: 20pt; color: #1f3b5c; border-bottom: 3px solid #4C78A8; padding-bottom: 2mm; }
.body { font-size: 11pt; line-height: 1.38; }
.cols { display: flex; gap: 8mm; } .cols > div { flex: 1; min-width: 0; }
.stack { display: flex; flex-direction: column; align-items: center; gap: 2mm; }
ul { margin: 0 0 3mm; padding-left: 5mm; } li { margin: 1.1mm 0; }
h3 { margin: 1mm 0 1.5mm; font-size: 12.5pt; color: #2b4a6e; }
table { border-collapse: collapse; width: 100%; font-size: 9.6pt; margin-bottom: 3mm; }
th { background: #e8eef6; color: #1f3b5c; text-align: left; } th, td { border: 1px solid #c9d3df; padding: 1.3mm 2mm; vertical-align: top; }
img { display: block; margin: 0 auto 2mm; max-width: 100%; }
.small { font-size: 9pt; color: #444; } code { font-family: Menlo, monospace; font-size: 8.6pt; background: #f2f4f7; padding: 0 1mm; }
.ok { color: #1a7f37; } .bad { color: #b42318; }
.foot { position: absolute; bottom: 4mm; left: 14mm; right: 14mm; font-size: 8pt; color: #888; display: flex; justify-content: space-between; }
.title { background: linear-gradient(135deg, #1f3b5c 0%, #4C78A8 100%); color: white; display: flex; align-items: center; }
.title h1 { font-size: 32pt; margin: 4mm 0 4mm; line-height: 1.15; } .title .lead { font-size: 14pt; opacity: 0.92; }
.title .tag { font-size: 11pt; opacity: 0.85; } .title .author { margin-top: 10mm; font-size: 11pt; opacity: 0.9; }
.kpis { display: flex; gap: 5mm; margin-top: 8mm; } .kpis div { background: rgba(255,255,255,0.14); border-radius: 3mm; padding: 3mm 6mm; font-size: 10pt; min-width: 48mm; }
.kpis b { display: block; font-size: 22pt; } .kpis small { opacity: 0.8; }
.disclaimer { background: #fff7e6; border-left: 4px solid #E8A33D; padding: 2mm 3mm; font-size: 10pt; }
"""

html = f"""<!doctype html><html lang="ru"><head><meta charset="utf-8"><title>Презентация: скрининг ментального здоровья</title>
<style>{CSS}</style></head><body>{title}{''.join(slides)}</body></html>"""
out = ROOT / "docs" / "presentation.html"
out.write_text(html, encoding="utf-8")
html_to_pdf(out, ROOT / "docs" / "presentation.pdf")
print("slides:", len(slides) + 1, "->", ROOT / "docs" / "presentation.pdf")
