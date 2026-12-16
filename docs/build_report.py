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
wiq = eda["structure"]["words_iqr"]


def sp(n) -> str:
    """Integer with a non-breaking space as the thousands separator: 9684 -> '9 684'."""
    return f"{int(n):,}".replace(",", "&nbsp;")
base, cmp_, tun, fin = (load("experiments/baseline.json"), load("experiments/compare_default.json"),
                        load("experiments/tuning.json"), load("experiments/final.json"))
hyp, ab = load("hypotheses.json"), load("ab_test.json")
stream = load("streaming_run.json") if (R / "streaming_run.json").exists() else None
cov = load("coverage_summary.json") if (R / "coverage_summary.json").exists() else None
ccmp, single = load("experiments/condition_compare.json"), load("experiments/single_model.json")
kwf = load("experiments/keyword_flag.json")
shapg = load("experiments/shap_global.json")
# Kafka routing of the 1.x two-model design (binary LightGBM + LogReg condition), reports/routing.json at commit 21dd229
ROUTING_V1 = {"test": {"recall_suicidal": 0.8246, "precision_suicidal": 0.6318, "normal_in_priority": 0.0275},
              "external": {"recall_suicidal": 0.7298, "precision_suicidal": 0.6487, "normal_in_priority": 0.0573}}
abl = load("experiments/ablation_upper_ratio.json") if (R / "experiments" / "ablation_upper_ratio.json").exists() else None
card = json.loads((ROOT / "models" / "model_card.json").read_text())
rt = card["routing"]  # Kafka priority routing (src.models.routing)

NAMES = {"logreg": "Logistic Regression", "linear_svm": "Linear SVM", "lightgbm": "LightGBM", "mlp": "MLP (SVD + NN)",
         "lightgbm_multiclass": "LightGBM (4 класса)"}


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
best = fin.get("best_binary", sel)  # winner of the binary comparison (algorithm family)
T, X, V = fin["test"], fin["external"], fin["val"]
cl = etl["cleaning"]
cb = eda["class_balance"]["unbalanced"]
lat = fin["latency"]
latx = fin.get("latency_with_explanation", lat)

# ----------------------------------------------------------------------------- tables
cmp_rows = [[NAMES[m], f(r["val"]["roc_auc"], 4), f(r["val"]["pr_auc"], 4), f(r["val"]["fpr_at_recall_0.85"], 4),
             f(r["val"]["recall"]), f(r["val"]["fpr"]), r["fit_seconds"]] for m, r in cmp_.items()]
tun_rows = [[NAMES[m], f"{f(r['cv_best']['roc_auc'], 4)} ± {f(r['cv_best_std']['roc_auc'], 4)}",
             f(-r["cv_best"]["fpr_at_recall85"], 4), f(r["val"]["roc_auc"], 4), f(r["val"]["fpr_at_recall_0.85"], 4),
             f(r["val"]["recall"]), f(r["val"]["fpr"]), r["n_candidates"]] for m, r in tun.items()]
params_rows = [[NAMES[m], "; ".join(f"{k.split('__')[-1]} = {v if not isinstance(v, float) else round(v, 5)}"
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
psi_len = next((d["psi"] for d in drift if d["feature"] == "log_n_words"), 0)
drift_rows = [[d["feature"], f(d["psi"], 3), d["status"]] for d in sorted(drift, key=lambda d: -d["psi"])[:5]]
ext_len = {"train": 11, "external": 28}
abs_ = ab["offline_simulation_test"]
abx = ab["offline_simulation_external"]
AB_SS = [[f"+{int(s['mde'] * 100)} п.п.", s["texts_per_arm"]] for s in ab["sample_size"]]
ss_rows = [[f"+{int(s['mde'] * 100)} п.п.", s["positives_per_arm"], s["texts_per_arm"]] for s in ab["sample_size"]]
top = fin.get("top_terms_logreg", {"disorder": [], "normal": []})

upper_html = ""
if abl:
    dd = abl["diff_ablated_minus_full"]
    upper_html = (f" Признак <code>upper_ratio</code> оставлен, хотя его связь с целевой слабая (ρ = {eda['correlations']['target_spearman']['upper_ratio']:.2f}): "
                  f"эксперимент с его удалением (<code>src/experiments/ablation.py</code>, та же 4-классовая модель) снижает ROC-AUC на test на "
                  f"{abs(dd['test']['roc_auc']['diff']):.3f}, а на external — на {abs(dd['external']['roc_auc']['diff']):.3f} (95 % ДИ не включает 0); "
                  f"после перекалибровки порога на external без него FPR = {f(abl['ablated']['external_recalibrated']['fpr'])} — требования не выполняются.")
stream_html = ""
if stream:
    stream_html = (f"<p>Проверка на живой инфраструктуре: producer отправил <b>{stream['produced']['sent']}</b> сообщений из external, тему выбирала модель "
                   f"(priority: {stream['produced']['by_topic'].get('anamnesis.incoming.priority', 0)}, standard: "
                   f"{stream['produced']['by_topic'].get('anamnesis.incoming.standard', 0)}, ошибок доставки: {stream['produced']['failed']}). "
                   f"Два экземпляра consumer в одной группе записали <b>{stream['db']['rows']}</b> предсказаний "
                   f"(по экземплярам: {' и '.join(str(v) for v in stream['db']['by_consumer'].values())}; каждый получил 3 из 6 партиций). Дубликатов нет, lag после обработки = {stream.get('lag', 0)}. "
                   f"Recall и FPR на этих сообщениях, посчитанные SQL-запросом из <code>ml.predictions</code>: "
                   f"{f(stream['db']['recall'])} и {f(stream['db']['fpr'])}: высокий FPR — тот же сдвиг домена external, который онлайн-мониторинг "
                   f"по <code>true_label</code> обнаруживает без участия аналитика.</p>")
cov_html = (f"Покрытие тестами: <b>{cov['total']}%</b> ({cov['passed']} тестов проходят; не покрыты в основном скрипты экспериментов).") if cov else ""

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
.title { align-items: center; text-align: center; }
.title h1 { font-size: 26pt; }
.title .sub { font-size: 16pt; color: #444; margin: 6mm 0 40mm; }
.title .author { font-size: 14pt; color: #1d2329; }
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
  <h1>Система оценки наличия расстройств по анамнезу</h1>
  <div class="sub">Здравоохранение</div>
  <div class="author">Ирина Анкудинова</div>
  <div class="meta" style="margin-top: 6mm">Код проекта: <a href="https://github.com/ankudish/mental-health-screening">github.com/ankudish/mental-health-screening</a></div>
</div>

<h2>1. Введение</h2>
<p>В сфере здравоохранения одной из важных задач является своевременное выявление признаков нарушений ментального здоровья.
Первичная оценка состояния пациента часто основывается на анализе анамнеза, жалоб, описаний эмоционального состояния и других
текстовых сведений, полученных в процессе взаимодействия с пациентом.</p>
<p>Обработка большого объема текстовой информации вручную может занимать значительное время. Кроме того, при высокой нагрузке
на медицинский персонал существует риск пропуска важных симптомов или признаков возможных расстройств.</p>
<p>Предлагаемое решение — разработка интеллектуальной системы на основе методов машинного обучения и обработки естественного
языка (NLP), которая анализирует текстовые сведения об анамнезе пациента и определяет вероятность наличия признаков расстройства
ментального здоровья.</p>
<p>Система должна помогать медицинским специалистам проводить предварительную оценку состояния пациента, выделять потенциально
значимые случаи и определять приоритетность дальнейшего рассмотрения.</p>
<div class="note"><b>Важно:</b> система не предназначена для самостоятельной постановки медицинского диагноза, назначения лечения
или замены консультации психиатра. Она выступает исключительно в качестве инструмента поддержки принятия решений.</div>

<h2>2. Описание проекта</h2>
{table(["Параметр", "Описание"], [
    ["Задача машинного обучения", "Классификация текстовых данных для выявления признаков возможных расстройств ментального здоровья. "
     "Одна модель относит текст к одному из 4 классов: Normal, Anxiety, Depression, Suicidal. Главное решение — <b>бинарное</b>: "
     "признаки расстройства есть или нет; его вероятность равна 1 − P(Normal) и сравнивается с порогом. По нему проверяются "
     "бизнес-требования. Вероятности классов дают предполагаемый тип состояния и P(Suicidal) для приоритета в очереди."],
    ["Датасет", "Mental Health Text Classification Dataset"],
    ["Тип задачи", "Supervised Learning — обучение с учителем, классификация текстовых данных (NLP)"],
    ["Основной результат", "ML-модель, анализирующая текст анамнеза и оценивающая вероятность наличия признаков психического расстройства"],
])}

<h2 style="page-break-before: always">3. Требования</h2>
<h3>3.1 Бизнес-требования</h3>
<p>В соответствии с исходной задачей установлены следующие обязательные бизнес-требования.</p>
{table(["Требование", "Целевое значение", "Обоснование"], [
    ["Recall (чувствительность)", "≥ 0.85", "пропуск расстройства, особенно суицидальных мыслей, — самая дорогая ошибка"],
    ["FPR = FP / (FP + TN)", "&lt; 0.15", "ложные тревоги перегружают специалистов и снижают доверие к системе"],
    ["Режим работы", "Real Time", "оценка каждого текста в момент поступления (REST API и поток сообщений)"],
    ["Время инференса", "&lt; 300 мс", "обработка одного текста в реальном времени"],
])}
<p><b>Дополнительные метрики, выставленные нами</b> (в исходной задаче не заданы):</p>
{table(["Метрика", "Цель", "Назначение"], [
    ["ROC-AUC, PR-AUC", "максимизировать", "качество ранжирования, не зависящее от порога"],
    ["FPR при Recall = 0.85", "минимизировать", "основной критерий сравнения моделей при подборе гиперпараметров"],
    ["Бизнес: precision подтверждения специалистом", "≥ 0.80", "доля подтверждённых случаев среди отмеченных моделью; измеряется в A/B-тесте после внедрения"],
    ["Бизнес: время до попадания в очередь специалиста", "&lt; 1 мин", "измеряется в A/B-тесте после внедрения"],
    ["Бизнес: нагрузка на специалистов", "−50 % текстов на ручной разбор", "измеряется в A/B-тесте после внедрения"],
])}
<p>Дополнительно предлагается установить следующие проектные требования (в правой колонке — как они выполнены в решении):</p>
{table(["Проектное требование", "Реализация в решении"], [
    ["Возможность объяснения результатов классификации", "в каждом ответе API — топ-5 признаков с вкладом в решение (TreeSHAP для LightGBM); значения психолингвистических признаков; глобальная важность термов"],
    ["Защита персональных и медицинских данных", "текст анамнеза не сохраняется; доступ по ключу <code>X-API-Key</code>; идентификатор пациента псевдонимизируется (HMAC-SHA256); обработка только внутри контура — без внешних сервисов"],
    ["Возможность повторного обучения модели при поступлении новых данных", "воспроизводимый пайплайн ETL → обучение → реестр моделей <code>ml.model_registry</code> → горячая замена модели <code>POST /model/reload</code>"],
    ["Сохранение результатов обработки для последующего анализа при наличии соответствующего разрешения", "синхронный канал (<code>/predict</code>): результат записывается в <code>ml.predictions</code> только при <code>consent_to_store = true</code> (по умолчанию — не сохраняется); асинхронный канал (<code>/anamnesis</code>): результат сохраняется всегда — это очередь специалиста; в обоих случаях без текста и с псевдонимом пациента"],
    ["Возможность интеграции с внешними информационными системами здравоохранения", "REST API (OpenAPI/Swagger) для МИС и ЭМК; асинхронная интеграция через Kafka-топики; контейнеры Docker"],
])}

<h3>3.2 Функциональные требования</h3>
<p>Система должна обеспечивать следующие функции:</p>
{table(["ID", "Функциональное требование", "Реализация"], [
    ["FR&#8209;01", "Принимать текстовые данные анамнеза пациента", "<code>POST /predict</code>, <code>POST /predict/batch</code> (до 100 текстов) — синхронно; <code>POST /anamnesis</code> → Kafka — асинхронно"],
    ["FR&#8209;02", "Проверять корректность и полноту входных данных", "pydantic: 3–20 000 символов, наличие букв, <code>patient_id</code> ≥ 0 → HTTP 422; некорректные сообщения Kafka → DLQ"],
    ["FR&#8209;03", "Выполнять предварительную обработку текста", "<code>clean_text</code>: нормализация Unicode/HTML, нижний регистр, замена URL, e-mail, упоминаний; одна функция для обучения и инференса"],
    ["FR&#8209;04", "Преобразовывать текст в признаки для ML-модели", "TF-IDF + 13 психолингвистических и лексиконных признаков; Feature Store (PostgreSQL + Redis)"],
    ["FR&#8209;05", "Выполнять классификацию входного текста", "решение «признаки есть / нет» по порогу, уровень риска, предполагаемый тип состояния"],
    ["FR&#8209;06", "Рассчитывать вероятность принадлежности к целевому классу", "<code>disorder_probability</code> (калибровка проверена на test)"],
    ["FR&#8209;07", "Возвращать результат классификации через API", "JSON-ответ FastAPI; для асинхронного канала — <code>GET /anamnesis/{key}</code> (результат из <code>ml.predictions</code>)"],
    ["FR&#8209;08", "Предоставлять объяснение наиболее значимых признаков предсказания", "поле <code>explanation</code>: признак, вклад, направление"],
    ["FR&#8209;09", "Сохранять техническую информацию о запросах и результатах при соблюдении требований конфиденциальности", "метрики Prometheus (без содержимого); результаты <code>/predict</code> — только с согласия, результаты <code>/anamnesis</code> — как очередь специалиста; без текста, с псевдонимом пациента"],
    ["FR&#8209;10", "Обеспечивать возможность обновления и повторного обучения модели", "<code>src.etl_pipeline</code> → <code>src.models.train</code> → <code>ml.model_registry</code> → <code>POST /model/reload</code>"],
])}

<h3>3.3 Нефункциональные требования</h3>
{table(["Категория", "Требование", "Реализация"], [
    ["Производительность", "Время инференса менее 300 мс", f"p95 = {f(latx['p95_ms'], 1)} мс вместе с объяснением; алерт Prometheus при p95 &gt; 300 мс"],
    ["Надежность", "Корректная обработка ошибок и некорректных запросов", "HTTP 422/401/503 вместо сбоев; при недоступности Redis или БД скоринг продолжает работать; в Kafka — commit смещения только после записи, повтор, DLQ"],
    ["Масштабируемость", "Возможность увеличения количества обрабатываемых запросов", "API без состояния (несколько воркеров и реплик); consumer group с партициями Kafka"],
    ["Безопасность", "Защита медицинских данных и ограничение доступа", "ключ <code>X-API-Key</code>; секреты в <code>.env</code> (не в git); порты БД и Kafka открыты только для разработки"],
    ["Конфиденциальность", "Минимизация хранения персональной информации, обезличивание данных", "текст не хранится; псевдонимизация ID; результаты <code>/predict</code> — только с согласия, <code>/anamnesis</code> — только оценка для очереди специалиста"],
    ["Поддерживаемость", "Модульная архитектура, возможность замены ML-модели", "модули data / features / models / api / streaming; единый интерфейс <code>Predictor</code>; горячая замена модели"],
    ["Интерпретируемость", "Возможность объяснения предсказаний", "вклады признаков в каждом ответе (FR-08)"],
    ["Воспроизводимость", "Фиксация версий данных, библиотек и обученных моделей", "закреплённые версии в <code>requirements.txt</code>; seed и детерминированный сплит; <code>model_card.json</code> с sha256 и версиями; реестр моделей"],
])}
<p>Особое внимание уделяется безопасности. Текст анамнеза может содержать персональные сведения, поэтому необходимо исключить
передачу конфиденциальных данных в сторонние сервисы без соответствующих правовых оснований. В решении вся обработка выполняется
внутри контура: модель, хранилища и брокер сообщений разворачиваются локально, внешние API для обработки текстов не используются.
Веб-скрейпинг обращается только к публичным страницам NIMH и MedlinePlus при сборке лексикона и не передаёт туда данные пациентов.</p>

<h3>3.4 Ограничения и допущения</h3>
<div class="two" style="font-size: 9pt"><div>
<b>Ограничения</b><ul>
<li>Датасет состоит из англоязычных пользовательских постов, а не из клинических анамнезов; модель работает только с английским языком.</li>
<li>Разметка датасета шумная: метки не подтверждены клиническим диагнозом специалиста.</li>
<li>Распознаются только признаки трёх состояний (тревожность, депрессия, суицидальные мысли); другие расстройства не покрыты.</li>
<li>Модель видит только текст: нет истории наблюдений, демографии и клинического контекста.</li>
<li>Проверить справедливость (fairness) по демографическим группам нельзя: в данных нет таких атрибутов.</li>
<li>Результат — вероятность для скрининга, а не диагноз.</li>
</ul></div><div>
<b>Допущения</b><ul>
<li>Тексты постов достаточно близки по содержанию к жалобам и описаниям состояния из анамнеза, чтобы использоваться для обучения прототипа.</li>
<li>Метка Normal означает отсутствие признаков расстройства; Anxiety, Depression и Suicidal объединены в класс «признаки есть».</li>
<li>В датасете нет временных меток, поэтому для демонстрации Feature Store время события синтезировано детерминированно (2024 год).</li>
<li>Пациент даёт согласие на обработку данных. В синхронном канале результат сохраняется только при отдельном разрешении; в асинхронном канале сохранение оценки (без текста, с псевдонимом) — часть самой услуги: без него нет очереди специалиста.</li>
<li>Перед внедрением в новом учреждении будет размеченная выборка для перекалибровки порога и A/B-теста.</li>
</ul></div></div>

<h2>4. Архитектура</h2>
{img("/" + str(ROOT / "docs" / "architecture.png"), "100%", "Рис. 1. Архитектура системы: источники → пакетная обработка и приём запросов → хранилище → обучение → обслуживание → мониторинг. Источники разделены на данные для обучения (1а) и источники в проде (1б). Синие стрелки — обучение и подготовка модели (офлайн); в проде: красные — REST API, оранжевые — Kafka, фиолетовые — внутренние потоки")}
{table(["Компонент", "Технология", "Назначение"], [
    ["Источники", "CSV (Kaggle); МИС; портал пациента и чат-бот; NIMH и MedlinePlus", "размеченные тексты для обучения; новые анамнезы (JSON) для оценки; тексты для лексикона"],
    ["ETL", "Python, pandas, SQLAlchemy", "загрузка в raw, очистка, дедупликация, удаление утечки, расчёт признаков (<code>src/etl_pipeline.py</code>); лексикон ETL не собирает, а берёт готовый файл — его собирает отдельная задача <code>lexicon</code>"],
    ["Хранилище слоёв", "PostgreSQL 16", "схемы <code>raw</code>, <code>cleaned</code>, <code>enriched</code>, <code>features</code>; SQL-функция сплита"],
    ["Feature Store", "PostgreSQL (offline) + Redis (online)", "те же 13 числовых признаков, что у модели; backfill по месяцам; point-in-time; материализация; Python-клиент с fallback"],
    ["Обучение и оценка", "scikit-learn 1.5, LightGBM 4.5", "4 алгоритма, RandomizedSearchCV, порог на val, bootstrap-ДИ, гипотезы, A/B"],
    ["Сервинг", "FastAPI + pydantic, uvicorn (2 воркера)", "REST API с валидацией, ключом доступа и объяснением; журнал предсказаний в <code>ml.predictions</code> (только с согласия, без текста)"],
    ["Артефакты и реестр", "joblib, model_card.json, <code>ml.model_registry</code>", "версии, метрики, sha256 и версии библиотек; активная версия; горячая замена через <code>POST /model/reload</code>"],
    ["Стриминг", "Kafka 3.8 (KRaft), confluent-kafka", "идемпотентный producer с маршрутизацией; одна consumer group из 2 экземпляров с ручным commit; DLQ"],
    ["Мониторинг", "Prometheus + alert rules; PSI", "латентность, ошибки, доля положительных, распределение вероятностей; дрейф признаков"],
    ["Развёртывание", "Docker, Docker Compose", "postgres, redis, kafka, api, consumer (2 экземпляра), prometheus; профиль jobs: etl, lexicon, producer, drift-monitor; профиль tools: Kafka UI (только чтение); профиль demo: страница врача, вызывающая <code>/predict</code>"],
])}
<p><b>Два канала приёма анамнеза.</b> Они решают разные задачи и работают на одной модели.</p>
{table(["", "Синхронный: REST API", "Асинхронный: Kafka"], [
    ["Сценарий", "врач на приёме вводит анамнез в МИС и сразу видит оценку", "поток анкет при записи, сообщений чата, выгрузок из МИС"],
    ["Вход", "<code>POST /predict</code>, <code>/predict/batch</code>", "<code>POST /anamnesis</code> → топик priority или standard (решает модель)"],
    ["Ответ", f"сразу, в ответе на запрос: p95 расчёта {f(latx['p95_ms'], 1)} мс, всего сервиса на ноутбуке (4 ядра) — около 95 мс при одном запросе и до 235 мс при 4 одновременных; при 8 и более p95 может превысить 300 мс, тогда нужны дополнительные реплики API", "HTTP 202 и ключ сообщения; результат — <code>GET /anamnesis/{key}</code>"],
    ["Сильные стороны", "простота, минимальная задержка", "буфер при пиках, тексты не теряются при сбоях, приоритет, масштабирование"],
    ["Хранение результата", "только при <code>consent_to_store = true</code>", "результат (без текста, с псевдонимом пациента) — это и есть очередь специалиста"],
])}

<p><b>Форматы входных данных и их преобразование.</b> Адаптер интеграции с МИС в проект не входит: API принимает готовый JSON.</p>
{table(["Источник", "Формат на входе", "Преобразование", "Результат"], [
    ["Kaggle", "CSV", "pandas → очистка, дедупликация, признаки (ETL)", "таблицы <code>raw</code> → <code>features</code> в PostgreSQL"],
    ["NIMH", "HTML-страницы", "requests + BeautifulSoup → текст → log-odds", "<code>condition_lexicon.json</code> (версия + sha256)"],
    ["MedlinePlus", "XML веб-сервиса NLM (внутри — HTML)", "ElementTree + BeautifulSoup → текст → log-odds", "тот же лексикон"],
    ["МИС", "текст ЭМК: TXT / RTF / HL7 FHIR — зависит от МИС", "адаптер на стороне МИС → JSON <code>{patient_id, text, source}</code> → проверка pydantic", "ответ <code>/predict</code> или сообщение Kafka"],
    ["Портал пациента, чат-бот", "JSON <code>{patient_id, text, source}</code>", "проверка pydantic → сообщение Kafka (JSON, UTF-8)", "строка в <code>ml.predictions</code> без текста"],
])}

<h2>5. Анализ данных</h2>
<h3>5.1 Датасет</h3>
<p><b>Mental Health Text Classification Dataset</b>: два файла. <code>mental_health_unbalanced.csv</code> — {etl['raw_rows']['unbalanced']:,} постов
с метками Normal / Depression / Suicidal / Anxiety; <code>mental_health_combined_test.csv</code> — {etl['raw_rows']['combined_test']}
текстов, по 248 на класс. Поля: <code>text</code> (свободный текст), <code>status</code> (метка), в первом файле ещё <code>Unique_ID</code>.
Пропусков нет. Длина текста: медиана {eda['structure']['words_describe']['50%']:.0f} слов, среднее {eda['structure']['words_describe']['mean']:.0f},
максимум {eda['structure']['words_describe']['max']:.0f} — распределение сильно скошено.</p>
<div class="two">{img("eda_class_balance.png", "100%", "Рис. 2. Баланс классов")}{img("eda_text_length.png", "100%", "Рис. 3. Длина текстов и выбросы")}</div>
<p><b>Сбалансированность.</b> В основном файле Anxiety — {pct(cb['share']['Anxiety'])}, Normal — {pct(cb['share']['Normal'])}
(соотношение max/min = {cb['imbalance_ratio_max_min']}). В бинарной постановке доля положительного класса {pct(cb['disorder_share'])}.
Решение: стратифицированные сплиты и <code>class_weight="balanced"</code>; порог подбирается под нужный баланс Recall и FPR.</p>
<h3>5.2 EDA: признаки, корреляции, выбросы</h3>
<p>В слое enriched для каждого текста считаются 20 признаков: длина, лексическое разнообразие (TTR), доля заглавных, «!» и «?», URL;
доли местоимений 1-го лица ед. и мн. ч., других лиц, отрицаний, абсолютистских слов (always, nothing, completely), негативной
и позитивной лексики; флаг суицидальных фраз; три признака из лексикона, собранного <b>веб-скрейпингом</b> страниц для пациентов NIMH (Национальный институт психического здоровья США)
и MedlinePlus (Национальная медицинская библиотека США, официальный веб-сервис). Это государственные источники в общественном достоянии,
написанные простым языком, близким к языку пациентов: 15 страниц о депрессии, тревожных расстройствах и суициде → 80 наиболее
специфичных термов на состояние по log-odds. Лексикон версионируется (дата + sha256), версия записывается в карточку модели, и API
не загрузит модель, обученную с другим лексиконом. Пересборка — раз в квартал или при изменении источников, затем ETL, переобучение и сравнение моделей.</p>
<div class="two">{img("eda_features_by_class.png", "100%", "Рис. 4. Средние значения психолингвистических признаков и лексиконного признака lex_suicidal по классам")}{img("eda_correlations.png", "86%", "Рис. 5. Корреляции Спирмена")}</div>
<p>Самая сильная связь с целевой — у длины текста (ρ = {eda['correlations']['target_spearman']['n_words']:.2f}) и TTR
(ρ = {eda['correlations']['target_spearman']['type_token_ratio']:.2f}). Далее идут негативная лексика ({eda['correlations']['target_spearman']['neg_emotion_ratio']:.2f}),
абсолютистские слова ({eda['correlations']['target_spearman']['absolutist_ratio']:.2f}), суицидальный лексикон ({eda['correlations']['target_spearman']['lex_suicidal']:.2f})
и местоимения 1-го лица ({eda['correlations']['target_spearman']['first_person_sg_ratio']:.2f}). Тест Краскела–Уоллиса показывает различие всех
признаков между классами (p &lt; 0.001). Сильно коррелированы <code>n_chars</code> и <code>n_words</code> (0.997), поэтому в слой features вошёл только
<code>log_n_words</code>. Слабо связанные с целевой <code>url_count</code>, <code>exclaim_count</code>, <code>question_count</code>, <code>first_person_pl_ratio</code>,
<code>other_person_ratio</code> и избыточный <code>n_sentences</code> исключены. В итоге отобраны 13 числовых признаков.{upper_html}</p>

<h3>5.3 Проблемы данных и решения</h3>
{table(["Проблема", "Решение", "Результат"], [
    ["Шум в тексте: HTML-сущности, Unicode, URL, упоминания, «sooooo»", "<code>clean_text</code>: unescape, NFKC, lower, URL/e-mail/@user → токены, сжатие повторов", "единая функция для ETL и инференса — нет training/serving skew"],
    ["Пропуски и бессодержательные тексты", "удаление пустых текстов, текстов без букв и неизвестных меток", f"{cl['dropped_missing_text']} пустых, {cl['dropped_uninformative']} бессодержательных"],
    ["Дубликаты, в т.ч. с конфликтующими метками", "дедупликация по очищенному тексту; конфликтующие удаляются полностью", f"−{cl['dropped_exact_duplicates']} дубликатов, −{cl['dropped_conflicting_label_duplicates']} конфликтных"],
    [f"Выбросы по длине в исходных данных (правило IQR: длиннее Q3 + 1,5·IQR = {wiq['upper_fence']:.0f} слов — {sp(wiq['n_above'])} текстов, максимум {sp(eda['structure']['words_describe']['max'])})", "усечение до 600 слов + лог-преобразование длины; в очищенных данных на лог-шкале выбросов по IQR нет", f"усечено {cl['truncated_long_texts']} текстов"],
    ["<b>Утечка:</b> половина external-набора дословно есть в обучающем файле", "удаление этих текстов из обучающего пула", f"−{cl['dropped_train_rows_leaking_into_external_test']} строк; external стал честным hold-out"],
    ["Смещение по длине: Normal-тексты короткие, длинные почти всегда с расстройством", "диагностика в анализе ошибок; ограничение описано в выводах", "основной источник FP (длинные Normal) и FN (короткие)"],
    ["Нет временных меток", "детерминированный синтетический <code>event_ts</code> (2024 г.) для point-in-time в Feature Store", "backfill и выборка «на момент» работают"],
])}
<h3>5.4 Логические слои и Feature Store</h3>
{table(["Слой (PostgreSQL)", "Содержимое", "Строк"], [
    ["<code>raw.mental_health_posts</code>", "данные как в файлах + источник, row_hash, время загрузки", f"{etl['layer_counts']['raw']:,}"],
    ["<code>cleaned.posts</code>", "очищенный текст, нормализованная метка, is_disorder, флаги, event_ts", f"{etl['layer_counts']['cleaned']:,}"],
    ["<code>enriched.posts</code>", "20 вычисляемых и лексиконных признаков, флаг выброса", f"{etl['layer_counts']['enriched']:,}"],
    ["<code>features.post_features</code>", "13 отобранных признаков + текст + сплит train/val/test/external (SQL-функция)", f"{etl['layer_counts']['features']:,}"],
    ["<code>feature_store.text_features_offline</code>", "13 признаков (те же, что в <code>features.post_features</code>), ключ (entity_id, event_ts); backfill помесячно SQL-функцией", f"{etl['layer_counts']['feature_store_offline']:,}"],
    ["Redis <code>fs:text_features:&lt;id&gt;</code>", "online-материализация последних значений, TTL 30 дней", f"{etl.get('redis_materialized', 0):,}"],
])}
<p>Сплит детерминированный: md5(<code>post_id</code>) внутри каждого класса даёт 70/15/15, то есть train {sum(r['n'] for r in etl['split_balance'] if r['split']=='train'):,},
val {sum(r['n'] for r in etl['split_balance'] if r['split']=='val'):,}, test {sum(r['n'] for r in etl['split_balance'] if r['split']=='test'):,};
external — {sum(r['n'] for r in etl['split_balance'] if r['split']=='external')}. Python API Feature Store (<code>FeatureStoreClient</code>) читает признаки
из Redis с fallback на PostgreSQL и делает point-in-time join для обучающих выборок.</p>

<h2>6. Методология</h2>
<h3>6.1 Алгоритмы и протокол</h3>
<p>Текст векторизуется <b>TF-IDF</b> (словесные n-граммы, sublinear tf), к нему добавляются 13 стандартизованных числовых признаков (<code>ColumnTransformer</code>).
<b>Baseline</b> — логистическая регрессия на TF-IDF (1–2-граммы) с параметрами по умолчанию. Дополнительно сравниваются <b>Linear SVM</b>
(после выбора — калибровка вероятностей), <b>LightGBM</b> (градиентный бустинг на разреженной матрице, 20 тыс. термов) и <b>MLP</b>
(TF-IDF → TruncatedSVD → полносвязная сеть). Подбор гиперпараметров — <code>RandomizedSearchCV</code>, стратифицированная 3-fold CV на train
(бинарные модели); для 4-классовых — сетка из 2–3 вариантов на алгоритм, лучший по macro-F1 на val.
Метрики CV: ROC-AUC (refit), PR-AUC, FPR при Recall = 0.85. Порог выбирается на val. Для подбора гиперпараметров и рабочего порога test и external
не использовались; на них с 95 % bootstrap-интервалами оценены обе версии системы — с бинарной моделью и с 4-классовой (раздел 7.3).</p>
<p><b>Критерий выбора модели:</b> (1) выполнение обоих требований на val; (2) минимальный FPR при Recall = 0.85; (3) ROC-AUC;
(4) при близких метриках — латентность, простота и интерпретируемость.</p>
<h3>6.2 Гипотезы</h3>
{table(["ID", "Гипотеза", "Метод проверки", "Критерий"], [
    ["H1", "Финальная модель выполняет требования на test", "bootstrap-ДИ (1000)", "ДИ Recall ≥ 0.85 и ДИ FPR &lt; 0.15"],
    ["H2", "Доля «I / me / my» выше в текстах с расстройством", "односторонний U-тест Манна–Уитни (train)", "p &lt; 0.05"],
    ["H3", "Психолингвистические и лексиконные признаки повышают PR-AUC LogReg", "парный bootstrap ΔPR-AUC (test)", "95 % ДИ Δ &gt; 0"],
    ["H4", "Нелинейная модель ошибается значимо реже линейной", "тест Макнемара (test, рабочие пороги)", "p &lt; 0.05"],
    ["H5", "Требования выполняются на независимом наборе с порогом из val", "bootstrap-ДИ на external", "как в H1"],
    ["H6", "Сдвиг домена — это сдвиг порога, а не ранжирования: после перекалибровки порога на 50 % external требования выполняются на других 50 %", "разбиение external 50/50 по md5(id), bootstrap-ДИ", "Recall ≥ 0.85 и FPR &lt; 0.15 (точечно)"],
])}
<h3>6.3 Планирование A/B-теста</h3>
<p><b>Контроль A</b> — baseline v0 (TF-IDF + LogReg по умолчанию), <b>тест B</b> — финальная модель v2 (одна 4-классовая LightGBM). Единица рандомизации — пациент:
<code>sha256(salt:entity_id) mod 100 &lt; 50</code>, назначение «липкое». <b>Источник данных</b> — поток Kafka <code>anamnesis.incoming.*</code>;
истина — диагноз, подтверждённый специалистом, записывается в <code>ml.predictions.true_label</code>. До запуска проводится офлайн-replay на test и external.
<b>Основная метрика</b> — Recall (односторонний z-тест для двух пропорций, α = 0.05). <b>Guardrail-метрики</b>: FPR (non-inferiority, граница 2 п.п.),
p95 латентности &lt; 300 мс, доля 5xx &lt; 1 %. Длительность — не меньше 2 недель, досрочная остановка только по guardrail.</p>
{table(["MDE по Recall", "Положительных случаев на группу", "Текстов на группу"], ss_rows)}

<h2>7. Результаты</h2>
<h3>7.1 Baseline (3.1)</h3>
<p>TF-IDF + LogReg с параметрами по умолчанию обучается за {base['fit_seconds']} с. На test: ROC-AUC {f(base['test']['roc_auc'], 4)}.
При пороге 0.5 — Recall {f(base['test']['at_0.5']['recall'])}, FPR {f(base['test']['at_0.5']['fpr'])}. При пороге, подобранном на val
({f(base['operating_point']['threshold'])}), — Recall {f(base['test']['recall'])}, FPR {f(base['test']['fpr'])}: уже простая модель выполняет требования.
Анализ ошибок показал зависимость от длины: доля FN среди текстов короче 10 слов — {pct(base['error_analysis_test']['by_length']['[0, 10)']['fn_rate'])},
а доля FP среди Normal-текстов длиной 100–300 слов — {pct(base['error_analysis_test']['by_length']['[100, 300)']['fp_rate'])}.</p>
<h3>7.2 Сравнение алгоритмов (3.2)</h3>
<p><b>С параметрами по умолчанию</b> (обучение на train, оценка на val):</p>
{table(["Модель", "ROC-AUC", "PR-AUC", "FPR@Recall .85", "Recall", "FPR", "Обучение, с"], cmp_rows)}
<p><b>После подбора гиперпараметров</b> (RandomizedSearchCV, 3-fold CV на train; оценка на val):</p>
{table(["Модель", "CV ROC-AUC", "CV FPR@R.85", "val ROC-AUC", "val FPR@R.85", "val Recall", "val FPR", "Кандидатов"], tun_rows)}
{img("models_roc_pr_test.png", "92%", "Рис. 6. ROC- и PR-кривые настроенных моделей на test; зелёная зона — бизнес-требования")}

<h3>7.3 Финальная модель и глубокая оценка (3.3)</h3>
<p><b>Семейство алгоритмов.</b> В бинарном сравнении лучшим стал {NAMES[best]}: на val у него наименьший FPR при Recall = 0.85
({f(tun[best]['val']['fpr_at_recall_0.85'], 4)} против {f(tun['logreg']['val']['fpr_at_recall_0.85'], 4)} у LogReg) и наибольший ROC-AUC; по CV он тоже первый
(ROC-AUC {f(tun[best]['cv_best']['roc_auc'], 4)}), а на external ранжирует лучше остальных.</p>
<p><b>Одна модель вместо двух.</b> Системе нужны ещё тип состояния и P(Suicidal) для очереди, поэтому те же 4 алгоритма сравнивались
в 4-классовой постановке (выбор по macro-F1 на val):</p>
{table(["Модель (4 класса)", "val macro-F1", "test macro-F1", "external macro-F1"],
       [[NAMES[m], f(r["val_macro_f1"]), f(r["test"]["macro_f1"]), f(r["external"]["macro_f1"])] for m, r in ccmp["results"].items()])}
<p>LightGBM лучше LogReg на test на {ccmp['results']['lightgbm']['vs_logreg']['test']['diff']:+.3f}
(95 % ДИ [{ccmp['results']['lightgbm']['vs_logreg']['test']['ci95'][0]:+.3f}; {ccmp['results']['lightgbm']['vs_logreg']['test']['ci95'][1]:+.3f}]),
на external — на {ccmp['results']['lightgbm']['vs_logreg']['external']['diff']:+.3f}
([{ccmp['results']['lightgbm']['vs_logreg']['external']['ci95'][0]:+.3f}; {ccmp['results']['lightgbm']['vs_logreg']['external']['ci95'][1]:+.3f}]).
Затем проверено, может ли эта модель заменить бинарную: её вероятность расстройства 1 − P(Normal) прошла ту же процедуру (порог на val,
одна оценка на test и external, перекалибровка на external, <code>src/experiments/single_model.py</code>):</p>
{table(["", "val FPR@R.85", "test Recall", "test FPR", "external ROC-AUC", "external после перекалибровки"],
       [[lab, f(single[k]['val']['fpr_at_recall_085'], 4), f(single[k]['test']['recall']), f(single[k]['test']['fpr']),
         f(single[k]['external']['roc_auc'], 3),
         f"{f(single[k]['external_recalibrated']['recall'])} / {f(single[k]['external_recalibrated']['fpr'])}"]
        for k, lab in (("binary", "бинарная LightGBM"), ("single", "4-классовая LightGBM"))])}
<p>4-классовая модель не уступает бинарной (на test ΔROC-AUC {single['single_vs_binary']['test']['roc_auc']['diff']:+.4f},
95 % ДИ [{single['single_vs_binary']['test']['roc_auc']['ci95'][0]:+.4f}; {single['single_vs_binary']['test']['roc_auc']['ci95'][1]:+.4f}]; на external
разница незначима) и одновременно определяет тип состояния. <b>Поэтому в продакшене работает одна модель — {NAMES[sel]}</b>: один артефакт и один
вызов на текст, а решения «есть ли расстройство» и «какое» не могут противоречить друг другу. Гиперпараметры: {', '.join(f'{k} = {v}' for k, v in card['best_params'].items())}.
Порог {f(fin['operating_point']['threshold'], 4)} ({fin['operating_point']['rule']}): на val Recall {f(fin['operating_point']['val_recall'])}
при FPR {f(fin['operating_point']['val_fpr'])}.</p>
{table(["Выборка", "ROC-AUC", "PR-AUC", "Recall", "FPR", "Precision", "F1", "Требования"], final_rows)}
{table(["Выборка", "Recall [95 % ДИ]", "FPR [95 % ДИ]"], ci_rows)}
<div class="note"><b>Сдвиг домена на external.</b> На test (то же распределение, что и train) требования выполнены с запасом.
На независимом external Recall остаётся высоким ({f(X['recall'])}), но FPR при перенесённом пороге — {f(X['fpr'])} (H5 отвергнута).
Причина — сдвиг распределения: медианная длина Normal-текстов в external — {ext_len['external']} слов против {ext_len['train']} в train,
а модель (как и все кандидаты) выучила «длинный текст ⇒ расстройство»; часть Normal-меток в external к тому же шумная.
Ранжирование сохраняется (ROC-AUC {f(X['roc_auc'], 3)}), поэтому решение — <b>перекалибровать порог на размеченной выборке целевого домена</b>:
порог, подобранный на половине external (min FPR при Recall ≥ 0.90), на второй половине даёт Recall {f(RC['eval']['recall'])} и FPR {f(RC['eval']['fpr'])} (H6).
Верхняя граница ДИ FPR ({f(RC['eval']['ci95']['fpr']['ci95'][1])}) показывает, что для продакшена калибровочная выборка нужна больше (≥ 500 Normal).
PSI-монитор дрейфа на этих данных сам поднимает тревогу по <code>log_n_words</code> (PSI = {f(psi_len, 2)}).</div>
<div class="two">{img("final_confusion_test.png", "62%", "Рис. 7. Матрица ошибок на test (истинный класс × решение)")}{img("final_confusion_external.png", "62%", "Рис. 8. Матрица ошибок на external")}</div>
<p><b>Анализ ошибок.</b> Доля текстов, распознанных как расстройство: Suicidal — {pct(byclass['Suicidal']['detected_as_disorder'])},
Depression — {pct(byclass['Depression']['detected_as_disorder'])}, Anxiety — {pct(byclass['Anxiety']['detected_as_disorder'])};
ложные тревоги на Normal — {pct(byclass['Normal']['detected_as_disorder'])}. Пропуски сосредоточены в очень коротких текстах
(FN-rate {pct(bylen['[0, 10)']['fn_rate'])} для &lt; 10 слов против {pct(bylen['[30, 100)']['fn_rate'])} для 30–100 слов, медиана длины FN — {T['error_analysis']['fn_median_words']:.0f} слов).
Ложные тревоги приходятся на длинные Normal-тексты (FP-rate {pct(bylen['[100, 300)']['fp_rate'])} для 100–300 слов): чаще всего это рассуждения
о чужих проблемах или подробные бытовые жалобы. Это следствие смещения датасета, где Normal — в основном короткие посты.</p>

<p><b>Тип состояния (та же модель).</b> Сервис отвечает Normal, если 1 − P(Normal) ниже порога, иначе — самый вероятный класс расстройства.
При таком правиле macro-F1 на test {f(cond['test']['macro avg']['f1-score'])}, на external {f(cond['external']['macro avg']['f1-score'])}.
F1 по классам на test: Normal {f(cond['test']['Normal']['f1-score'], 2)}, Anxiety {f(cond['test']['Anxiety']['f1-score'], 2)}, Depression {f(cond['test']['Depression']['f1-score'], 2)},
Suicidal {f(cond['test']['Suicidal']['f1-score'], 2)}. Основная путаница — Depression ↔ Suicidal: их лексика близка, и при скрининге это некритично.</p>
<p><b>Приоритетная очередь: одна модель против прежних двух.</b> Порог P(Suicidal) заново подобран на val тем же правилом (не более
{pct(rt['max_priority_share'])} потока в priority).</p>
{table(["Выборка (две модели → одна)", "Найдено Suicidal", "Доля Suicidal в очереди", "Доля Normal в очереди"],
       [[s] + [f"{pct(ROUTING_V1[s][k])} → <b>{pct(rt['eval'][s]['model'][k])}</b>"
               for k in ("recall_suicidal", "precision_suicidal", "normal_in_priority")] for s in ("test", "external")])}
<p>Очередь стала полнее и точнее; цена — больше Normal-текстов в ней. Это бытовые идиомы со словом «die» («my phone battery is about to die»):
из {kwf['full']['probes']['harmless_total']} проверочных фраз срочными помечены {kwf['full']['probes']['harmless_urgent']}. Без признака
<code>has_suicidal_kw</code> результат тот же ({kwf['without_flag']['probes']['harmless_urgent']} из {kwf['without_flag']['probes']['harmless_total']},
<code>src/experiments/keyword_flag.py</code>): связь модель берёт из лексики датасета. Исправлять это нужно данными — разметкой идиом из потока.</p>
<p><b>Подготовка к развёртыванию.</b> Артефакты: <code>models/classifier.joblib</code> (одна модель, версия {card['model_version']}) и <code>model_card.json</code>
(гиперпараметры, порог, метрики, sha256, версии Python {card['runtime']['python']}, scikit-learn {card['runtime']['scikit-learn']}, LightGBM {card['runtime']['lightgbm']}).
<code>Predictor.load</code> сверяет sha256, проверяет состав бандла и выполняет self-check. Окружение зафиксировано в <code>requirements.txt</code> и Docker-образе.
<b>Латентность</b> полного пути «очистка → признаки → модель → объяснение (TreeSHAP)» на одном тексте: p50 {f(lat['p50_ms'], 1)} мс, p95 {f(lat['p95_ms'], 1)} мс, p99 {f(lat['p99_ms'], 1)} мс (300 текстов test). Требование &lt; 300 мс выполнено с большим запасом.</p>
<p><b>Объяснение предсказания (FR-08).</b> Вклады признаков считаются методом TreeSHAP (<code>pred_contrib</code>). У 4-классовой модели берутся вклады в класс Normal с обратным знаком: всё, что снижает P(Normal), повышает вероятность расстройства 1 − P(Normal). В ответ API попадают 5 признаков с наибольшим по модулю вкладом (терм TF-IDF или психолингвистический признак, величина и направление вклада): специалист видит, что повлияло на оценку. В среднем по test сильнее всего на решение влияют {", ".join(f"<code>{t['feature']}</code>" for t in shapg['top'][:5])}
(средний |SHAP|, <code>src/experiments/shap_global.py</code>); вероятности хорошо откалиброваны (<code>docs/figures/final_calibration.png</code>), поэтому их можно показывать врачу.</p>
<p><b>Повторное обучение (FR-10).</b> Новые размеченные данные проходят тот же ETL, затем <code>python -m src.models.train --stage final</code> обучает модель, записывает артефакты с sha256 и регистрирует версию в <code>ml.model_registry</code>. API подхватывает новую модель без перезапуска через <code>POST /model/reload</code> — сразу во всех процессах; если она не прошла проверку целостности, продолжает работать прежняя. Консьюмеры Kafka читают модель при старте, поэтому их нужно перезапустить; сообщения в это время ждут в очереди.</p>

<h3>7.4 Проверка гипотез</h3>
{table(["ID", "Гипотеза", "Результат", "Подтверждена"], hyp_rows)}
<h3>7.5 Офлайн-симуляция A/B (replay на test и external)</h3>
<p><b>Test.</b> Группа A (baseline v0): Recall {f(abs_['A']['recall'])}, FPR {f(abs_['A']['fpr'])} (n = {abs_['A']['n']}); группа B ({NAMES[sel]}, v2): Recall {f(abs_['B']['recall'])},
FPR {f(abs_['B']['fpr'])} (n = {abs_['B']['n']}). Z-тест прироста Recall: p = {abs_['recall_test']['p_value']:.3g}
({'значимо' if abs_['recall_test']['significant'] else 'незначимо'}); non-inferiority по FPR: p = {abs_['fpr_noninferiority']['p_value']:.3g}
({'выполнена' if abs_['fpr_noninferiority']['non_inferior'] else 'не доказана'}). Объёма test для детекции небольших приростов не хватает,
что согласуется с расчётом мощности. <b>External.</b> Recall вырос с {f(abx['A']['recall'])} до {f(abx['B']['recall'])} (p = {abx['recall_test']['p_value']:.2g}), но FPR — с {f(abx['A']['fpr'])} до {f(abx['B']['fpr'])}:
non-inferiority {'выполнена' if abx['fpr_noninferiority']['non_inferior'] else 'не доказана'} (p = {abx['fpr_noninferiority']['p_value']:.2g}), без перекалибровки порога обе версии нарушают FPR &lt; 0.15. Поэтому перед запуском порог
калибруется на данных клиники, а решение о раскатке принимается по онлайн-тесту с рассчитанным объёмом.</p>
<h3>7.6 Инфраструктура: API, стриминг, мониторинг, тесты</h3>
<p><b>REST API</b> (FastAPI): <code>/predict</code>, <code>/predict/batch</code>, <code>/features/{{id}}</code>, <code>/model/info</code>, <code>/model/reload</code>, <code>/anamnesis</code> (приём в Kafka) и <code>/anamnesis/{{key}}</code> (результат), <code>/health</code>, <code>/metrics</code>. Доступ ко всем эндпоинтам, кроме <code>/health</code> и <code>/metrics</code>, — по заголовку <code>X-API-Key</code>. Текст анамнеза не сохраняется. Результат <code>/predict</code> пишется в журнал только при <code>consent_to_store = true</code>; результат <code>/anamnesis</code> сохраняется всегда, потому что это очередь специалиста. Идентификатор пациента заменяется псевдонимом (HMAC-SHA256 с секретной солью).
Pydantic-валидация (3–20 000 символов, наличие букв, <code>patient_id</code> ≥ 0, батч ≤ 100); дисклеймер «не диагноз»; уровень риска (Suicidal или p ≥ 0.9 → high).
<b>Kafka</b>: тему (priority / standard) выбирает модель: priority, если есть сигнал расстройства и P(Suicidal) ≥ {rt['priority_threshold']:.2f}
(порог подобран на val так, чтобы в priority попадало не более {pct(rt['max_priority_share'])} потока). На test это находит {pct(rt['eval']['test']['model']['recall_suicidal'])}
суицидальных текстов против {pct(rt['eval']['test']['keywords']['recall_suicidal'])} у прежнего правила по ключевым фразам (external: {pct(rt['eval']['external']['model']['recall_suicidal'])} против
{pct(rt['eval']['external']['keywords']['recall_suicidal'])}); без модели работает запасное правило по ключевым фразам. Ключ сообщения = <code>entity_id</code>; producer идемпотентный (acks=all) с повторами
и back-off. Consumer group из двух экземпляров: <code>enable.auto.commit=false</code>, батч пишется в PostgreSQL одной транзакцией,
offset коммитится только после успешного commit в БД; при ошибке — откат (seek) и повтор, некорректные сообщения уходят в DLQ.</p>
{stream_html}
<p><b>Мониторинг:</b> Prometheus собирает гистограмму латентности, RPS и 5xx, распределение вероятностей и долю положительных предсказаний.
Alert rules: p95 &gt; 300 мс, сдвиг доли положительных за пределы 0.30–0.85, ошибки &gt; 1 %. PSI-монитор дрейфа сравнивает train с признаками
последних предсказаний и пишет результат в <code>monitoring.drift_reports</code>; на потоке external сильнее всего сдвинулись
{", ".join(f"<code>{r[0]}</code> (PSI {r[1]}, {r[2]})" for r in drift_rows[:3])}. {cov_html}</p>

<h2>8. Выводы</h2>
<p><b>Достижения.</b> Построена сквозная ML-система для скрининга ментального здоровья. Финальная модель ({NAMES[sel]}) на отложенном test
даёт Recall {f(T['recall'])} при FPR {f(T['fpr'])}: бизнес-требования выполнены, причём по bootstrap-интервалам, а не только по точечным оценкам.
На независимом external при перенесённом пороге FPR вырос до {f(X['fpr'])} из-за сдвига домена (длина текстов). Это обнаружено и объяснено,
мониторинг дрейфа его ловит, а перекалибровка порога на данных целевого домена возвращает метрики в требования
(Recall {f(RC['eval']['recall'])}, FPR {f(RC['eval']['fpr'])}). Латентность расчёта p95 — {f(lat['p95_ms'], 1)} мс при лимите 300 мс.
Выполнены проектные требования: объяснение каждого предсказания, защита данных (ключ доступа, псевдонимизация, текст не хранится; результаты синхронного канала — только с согласия), повторное обучение с реестром моделей и горячей заменой, интеграция через REST API и Kafka. Реализованы слои данных в PostgreSQL, Feature Store (PostgreSQL + Redis) с обогащением через веб-скрейпинг, REST API, потоковая обработка
в Kafka с гарантией «commit после записи», мониторинг, контейнеризация и тесты.</p>
<p><b>Ограничения.</b> Перечислены в разделе 3.4. Главные из них: данные — англоязычные посты в соцсетях, а не клинические анамнезы; разметка шумная; сильное смещение по длине текста (длинные Normal-тексты дают большинство ложных тревог, короткие тексты с расстройством — большинство пропусков).</p>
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
