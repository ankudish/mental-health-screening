"""Generates the four project notebooks (then execute them with nbconvert, see README)."""
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).parent
SETUP = """import sys, json, os
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
import pandas as pd, numpy as np
from IPython.display import Image, display, Markdown
pd.set_option('display.max_columns', 30); pd.set_option('display.width', 160)
def show(name, width=820): display(Image(filename=str(ROOT / 'docs' / 'figures' / name), width=width))
def load(name): return json.loads((ROOT / 'reports' / name).read_text())"""


def nb(cells):
    book = nbf.v4.new_notebook()
    book.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    book.cells = [nbf.v4.new_markdown_cell(c[1]) if c[0] == "md" else nbf.v4.new_code_cell(c[1]) for c in cells]
    return book


notebooks = {
"01_data_preparation.ipynb": [
("md", "# 01. Загрузка, EDA и очистка данных\n**Вариант Г — анализ ментального здоровья.** Датасет *Mental Health Text Classification* "
       "(Kaggle): `mental_health_unbalanced.csv` (49 612 текстов) и сбалансированный `mental_health_combined_test.csv` (992 текста), "
       "классы: Normal, Anxiety, Depression, Suicidal.\n\nПайплайн: CSV → **raw** → **cleaned** → **enriched** → **features** "
       "(PostgreSQL) → Feature Store (PostgreSQL offline + Redis online). Запуск всего ETL: `python -m src.etl_pipeline`."),
("code", SETUP),
("md", "## 1. Загрузка данных в PostgreSQL (raw layer)\nETL уже был выполнен командой `python -m src.etl_pipeline`; здесь читаем результат из БД."),
("code", "from sqlalchemy import text\nfrom src.db import get_engine\nengine = get_engine()\n"
         "raw = pd.read_sql('SELECT * FROM raw.mental_health_posts', engine)\nraw.info()\nraw.head()"),
("code", "pd.read_sql('SELECT * FROM monitoring.v_layer_counts', engine)"),
("md", "## 2. EDA\n### 2.1 Структура и пропуски"),
("code", "eda = load('eda_summary.json')\nprint('shape:', eda['structure']['shape'])\nprint('missing:', eda['structure']['missing'])\n"
         "print('duplicated texts (raw):', eda['structure']['duplicated_texts'])\npd.DataFrame(eda['structure']['status_counts'])"),
("code", "pd.Series(eda['structure']['words_describe'], name='words per text (raw)').to_frame().T"),
("md", "### 2.2 Целевая переменная и её сбалансированность"),
("code", "pd.DataFrame({ds: v['counts'] for ds, v in eda['class_balance'].items()})"),
("code", "print({ds: (v['disorder_share'], v['imbalance_ratio_max_min']) for ds, v in eda['class_balance'].items()})\nshow('eda_class_balance.png')"),
("md", "Основной датасет несбалансирован (Anxiety ≈ 11%, соотношение max/min ≈ 3.4), но в бинарной постановке "
       "(расстройство vs Normal) доля положительного класса ≈ 63%. Используем `class_weight='balanced'` и стратифицированные сплиты."),
("md", "### 2.3 Статистика числовых признаков (вычисленных в enriched-слое)"),
("code", "pd.DataFrame(eda['numeric_stats']).T[['mean','std','min','50%','max','skew']]"),
("code", "pd.read_sql('''SELECT c.label, round(avg(e.n_words)::numeric,1) avg_words,\n  round(avg(e.first_person_sg_ratio)::numeric,4) fp_sg,"
         " round(avg(e.absolutist_ratio)::numeric,4) absolutist,\n  round(avg(e.neg_emotion_ratio)::numeric,4) neg_emo, round(avg(e.lex_suicidal)::numeric,4) lex_suicidal\n"
         "FROM cleaned.posts c JOIN enriched.posts e USING (post_id) GROUP BY c.label ORDER BY 1''', engine)"),
("code", "show('eda_features_by_class.png')"),
("md", "### 2.4 Категориальные признаки\nЕдинственный исходный категориальный признак — метка `status`; производный бинарный — `has_suicidal_kw`."),
("code", "pd.DataFrame(eda['categorical']['has_suicidal_kw_by_label'])"),
("md", "### 2.5 Корреляции"),
("code", "pd.Series(eda['correlations']['target_spearman'], name='spearman с is_disorder').to_frame()"),
("code", "print('Сильно коррелирующие пары (|r|>0.8):', eda['correlations']['highly_correlated_pairs'])\nshow('eda_correlations.png', 700)"),
("md", "Выводы: длина текста — самый сильный (и потенциально «ложный») сигнал: Normal-тексты в датасете в основном короткие. "
       "`n_chars`≈`n_words` (r=0.997) — оставляем только `log_n_words`; `n_sentences`, `url_count`, `exclaim_count`, "
       "`first_person_pl_ratio` почти не связаны с целевой и исключены из features-слоя."),
("md", "### 2.6 Выбросы"),
("code", "print(eda['outliers'])\nshow('eda_text_length.png')"),
("code", "pd.DataFrame(eda['kruskal_by_class']).T.sort_values('H', ascending=False).head(10)"),
("code", "pd.DataFrame(eda['top_words'])"),
("md", "## 3. Очистка данных (cleaned layer)\nШаги (`src/data/cleaning.py`): пропуски → нормализация текста (HTML, Unicode, lower, URL/e-mail/упоминания → токены, "
       "сжатие повторов символов) → удаление неинформативных текстов → нормализация меток → дубликаты (в т.ч. с конфликтующими метками) → "
       "обрезка выбросов по длине (>600 слов) → удаление утечки (тексты внешнего теста, присутствующие в обучающем пуле)."),
("code", "etl = load('etl_summary.json')\npd.Series(etl['cleaning'])"),
("code", "from src.data.cleaning import clean_text\nclean_text('Heyyyyy @bob I’m sooo TIRED!!! see https://x.com &amp; you')"),
("md", "## 4. Enriched и Features слои\nEnriched: 20 вычисляемых признаков (психолингвистика + лексикон, собранный веб-скрейпингом NIMH и MedlinePlus). "
       "Features: отобранные 13 числовых признаков + очищенный текст + детерминированный стратифицированный сплит 70/15/15 "
       "(SQL-функция `features.build_post_features`) + внешний hold-out."),
("code", "pd.read_sql('SELECT * FROM enriched.posts LIMIT 3', engine).T"),
("code", "pd.read_sql('SELECT * FROM features.v_split_balance', engine).pivot(index='label', columns='split', values='n')"),
("code", "pd.read_sql('SELECT * FROM features.post_features LIMIT 3', engine).T"),
("md", "## 5. Feature Store\nOffline-хранилище: `feature_store.text_features_offline` (13 признаков, те же, что у модели, point-in-time ключ `entity_id, event_ts`), "
       "заполняется SQL-функцией `feature_store.backfill_range_monthly`. Online: Redis (`fs:text_features:<id>`)."),
("code", "pd.read_sql('SELECT * FROM feature_store.materialization_log ORDER BY run_id DESC LIMIT 5', engine)"),
("code", "from src.feature_store.client import FeatureStoreClient\nfs = FeatureStoreClient(engine)\nfs.get_online_features(int(raw.raw_id.iloc[10]))"),
],
"02_baseline_model.ipynb": [
("md", "# 02. Baseline: TF-IDF + Logistic Regression\nБинарная задача: **есть признаки расстройства (Anxiety/Depression/Suicidal) vs Normal**. "
       "Требования: Recall ≥ 0.85, FPR < 0.15, инференс < 300 мс. Train/val/test = 70/15/15 (стратифицировано), "
       "порог выбирается на val, финальная оценка — на test."),
("code", SETUP),
("code", "from src.models.train import load_splits, X, scores_of, evaluate_on\nfrom src.models import pipelines as pl\n"
         "splits = load_splits()\n{k: len(v) for k, v in splits.items()}"),
("code", "import time\nt = time.time()\nbaseline = pl.baseline_logreg().fit(X(splits['train']), splits['train']['is_disorder'])\n"
         "print(f'fit: {time.time()-t:.1f}s'); baseline"),
("code", "res = evaluate_on(baseline, splits)\nprint('operating point (val):', res['operating_point'])\n"
         "pd.DataFrame({'test @0.5': res['test']['at_0.5'], 'test @business threshold': {k: v for k, v in res['test'].items() if k != 'at_0.5'}}).T"
         "[['threshold','roc_auc','pr_auc','recall','fpr','precision','f1','meets_requirements']]"),
("md", "## Анализ ошибок"),
("code", "from src.models.evaluation import error_analysis\ns = scores_of(baseline, splits['test'])\n"
         "ea = error_analysis(splits['test'], s, res['operating_point']['threshold'])\npd.DataFrame(ea['by_class']).T"),
("code", "pd.DataFrame(ea['by_length']).T"),
("code", "print('FN (пропущенные расстройства):')\nfor e in ea['fn_examples']: print(' -', e)\nprint('\\nFP (ложные тревоги):')\nfor e in ea['fp_examples']: print(' -', e)"),
("md", "**Выводы по baseline.** Уже простая модель проходит бизнес-требования на test. Ошибки сильно зависят от длины: "
       "пропуски (FN) — в основном очень короткие тексты (< 10 слов), ложные тревоги (FP) — длинные Normal-тексты "
       "(в обучающей выборке длинный текст почти всегда означает расстройство). Это смещение данных, а не только модели."),
],
"03_model_experiments.ipynb": [
("md", "# 03. Эксперименты: LogReg, Linear SVM, LightGBM, MLP\n**Часть 1** — сравнение с параметрами по умолчанию (val). "
       "**Часть 2** — подбор гиперпараметров `RandomizedSearchCV`, стратифицированная 3-fold CV на train, метрики CV: ROC-AUC (refit), "
       "PR-AUC, FPR@Recall=0.85.\n\nПолный перезапуск: `python -m src.models.train --stage compare` и `--stage tune` (≈ 30–60 мин). "
       "Здесь загружаем сохранённые результаты (`reports/experiments/*.json`)."),
("code", SETUP),
("code", "from src.models import pipelines as pl\nfor name, f in pl.MODEL_FACTORIES.items(): print(name, '->', f().steps[-1][1])"),
("md", "## Часть 1. Параметры по умолчанию"),
("code", "cmp = load('experiments/compare_default.json')\n"
         "pd.DataFrame({m: {'val_roc_auc': r['val']['roc_auc'], 'val_pr_auc': r['val']['pr_auc'], 'val_fpr@rec0.85': r['val']['fpr_at_recall_0.85'],"
         " 'val_recall': r['val']['recall'], 'val_fpr': r['val']['fpr'], 'fit_s': r['fit_seconds']} for m, r in cmp.items()}).T.round(4)"),
("md", "## Часть 2. Подбор гиперпараметров"),
("code", "for m, space in pl.SEARCH_SPACES.items(): print(m, {k: (v if isinstance(v, list) else str(v.dist.name)+str(v.args)) for k, v in space.items()})"),
("code", "tun = load('experiments/tuning.json')\n"
         "pd.DataFrame({m: {'cv_roc_auc': r['cv_best']['roc_auc'], 'cv_std': r['cv_best_std']['roc_auc'], 'cv_pr_auc': r['cv_best']['pr_auc'],"
         " 'cv_fpr@rec0.85': -r['cv_best']['fpr_at_recall85'], 'val_roc_auc': r['val']['roc_auc'], 'val_fpr@rec0.85': r['val']['fpr_at_recall_0.85'],"
         " 'val_recall': r['val']['recall'], 'val_fpr': r['val']['fpr'], 'candidates': r['n_candidates'], 'search_s': r['search_seconds']}"
         " for m, r in tun.items()}).T.round(4)"),
("code", "for m, r in tun.items(): print(f'{m:11s}', r['best_params'])"),
("code", "for m, r in tun.items():\n    display(Markdown(f'**{m}** — top-5 кандидатов CV'))\n"
         "    display(pd.DataFrame([{**{k.split('__')[-1]: str(v) for k, v in c['params'].items()}, 'roc_auc': c['roc_auc'], 'fpr@rec85': c['fpr_at_recall85']} for c in r['cv_top5']]).round(4))"),
("code", "delta = pd.DataFrame({m: {'default_val_roc_auc': cmp[m]['val']['roc_auc'], 'tuned_val_roc_auc': tun[m]['val']['roc_auc']} for m in tun}).T\n"
         "delta['gain'] = delta.tuned_val_roc_auc - delta.default_val_roc_auc\ndelta.round(4)"),
("code", "show('models_roc_pr_test.png')"),
],
"04_final_model.ipynb": [
("md", "# 04. Финальная модель, глубокая оценка, гипотезы и A/B-тест\nКритерии выбора (на val): (1) выполнение требований Recall ≥ 0.85 и FPR < 0.15; "
       "(2) минимальный FPR при Recall = 0.85; (3) ROC-AUC; (4) задержка < 300 мс и интерпретируемость."),
("code", SETUP),
("code", "fin = load('experiments/final.json')\nprint('Семейство (бинарное сравнение):', fin.get('best_binary'), '| финальная модель:', fin['selected'])\npd.DataFrame(fin['selection_table']).round(4)"),
("md", "## Одна модель вместо двух\nСравнение алгоритмов на 4 классах (macro-F1) и проверка, что 4-классовая LightGBM с P(расстройство) = 1 − P(Normal) "
       "не уступает бинарной LightGBM по требованиям."),
("code", "cc = load('experiments/condition_compare.json')['results']\n"
         "display(pd.DataFrame({m: {'val': r['val_macro_f1'], 'test': r['test']['macro_f1'], 'external': r['external']['macro_f1']} for m, r in cc.items()}).T.round(3))\n"
         "sm = load('experiments/single_model.json')\n"
         "pd.DataFrame({k: {'val FPR@R.85': sm[k]['val']['fpr_at_recall_085'], 'test recall': sm[k]['test']['recall'], 'test fpr': sm[k]['test']['fpr'],"
         " 'external roc_auc': sm[k]['external']['roc_auc']} for k in ('binary', 'single')}).T.round(4)"),
("md", "## Метрики финальной модели (порог выбран на val)"),
("code", "print(fin['operating_point'])\ncols = ['roc_auc','pr_auc','recall','fpr','precision','f1','tp','fp','tn','fn','meets_requirements']\n"
         "pd.DataFrame({s: {c: fin[s][c] for c in cols} for s in ('val','test','external')}).T"),
("code", "pd.DataFrame({s: {'recall': fin[s]['ci95']['recall']['value'], 'recall_ci95': fin[s]['ci95']['recall']['ci95'],"
         " 'fpr': fin[s]['ci95']['fpr']['value'], 'fpr_ci95': fin[s]['ci95']['fpr']['ci95']} for s in ('test','external')}).T"),
("code", "show('final_confusion_test.png', 420); show('final_confusion_external.png', 420)"),
("code", "show('final_calibration.png', 420)"),
("md", "## Анализ ошибок"),
("code", "ea = fin['test']['error_analysis']\ndisplay(pd.DataFrame(ea['by_class']).T)\ndisplay(pd.DataFrame(ea['by_length']).T)"),
("code", "for e in ea['fn_examples'][:3] + ea['fp_examples'][:3]: print(e)"),
("md", "## Интерпретируемость: глобальная важность признаков финальной модели (TreeSHAP)"),
("code", "show('final_shap_global.png', 640)"),
("md", "## Известное ограничение: идиомы со словом «die»"),
("code", "kf = load('experiments/keyword_flag.json')\n"
         "pd.DataFrame({k: {'harmless→urgent': f\"{kf[k]['probes']['harmless_urgent']}/{kf[k]['probes']['harmless_total']}\", **kf[k]['routing']['external']} for k in ('full', 'without_flag')}).T"),
("md", "## Тип состояния (та же 4-классовая модель)"),
("code", "cm = fin['condition_model']\npd.DataFrame({s: {k: cm[s][k]['f1-score'] for k in cm['labels'] + ['macro avg']} for s in ('test','external')}).round(3)"),
("code", "show('condition_confusion_test.png', 460)"),
("md", "## Подготовка к развёртыванию: загрузка с проверкой и задержка"),
("code", "from src.models.predictor import Predictor\np = Predictor.load('models')   # sha256 из model_card.json + self-check\n"
         "print(json.dumps(json.loads(Path('models/model_card.json').read_text())['runtime'], indent=1))\n"
         "p.predict('I have not slept for days, everything feels pointless and I am so tired of living').to_dict()"),
("code", "pd.Series(fin['latency'])"),
("md", "## Проверка гипотез"),
("code", "hyp = load('hypotheses.json')\nfor k, v in hyp.items(): print(k, 'ПОДТВЕРЖДЕНА' if v['confirmed'] else 'ОТВЕРГНУТА')\nhyp"),
("md", "## A/B-тест: дизайн, размер выборки, офлайн-симуляция"),
("code", "ab = load('ab_test.json')\nprint(json.dumps(ab['design'], indent=1, ensure_ascii=False))\npd.DataFrame(ab['sample_size'])"),
("code", "{k: ab['offline_simulation_test'][k] for k in ('A','B','recall_test','fpr_noninferiority')}"),
],
}

for name, cells in notebooks.items():
    nbf.write(nb(cells), HERE / name)
    print("written", name)
