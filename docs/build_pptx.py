"""Builds docs/presentation.pptx: an editable 16:9 deck (native text, tables and charts) from reports/*.json.

Opens in Keynote and PowerPoint; only the architecture diagram and the confusion matrices are pictures.
Run:  python docs/build_pptx.py"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from docs.build_report import (AB_SS, NAMES, RC, ab, base, cl, cmp_, cond, cov, drift, eda, etl, fin, hyp,  # noqa: E402
                               lat, latx, rt, sel, stream, tun)

FIG = ROOT / "docs" / "figures"
OUT = ROOT / "docs" / "presentation.pptx"
SHAP = json.loads((ROOT / "reports" / "experiments" / "shap_global.json").read_text(encoding="utf-8"))
T, X, H = fin["test"], fin["external"], hyp

# ---------------------------------------------------------------- style
FONT = "Arial"
INK, MUTED, WHITE = "1D2329", "5B6770", "FFFFFF"
DARK = "0F3D4C"        # deep teal: title / closing slides, headings
TEAL = "1A8C8C"        # main accent: charts, table headers
TINT = "E8F3F3"        # card background
LINE = "C9D8DA"
CORAL = "D9623B"       # alerts / not met
GREEN = "2E7D4F"       # met
AMBER_BG = "FDF1E7"
THEME_COLORS = {"dk1": INK, "lt1": WHITE, "dk2": DARK, "lt2": TINT, "accent1": TEAL, "accent2": CORAL,
                "accent3": "6BAED6", "accent4": GREEN, "accent5": "8C6BB1", "accent6": "E8A33D",
                "hlink": TEAL, "folHlink": "5B6770"}
W, HGT = Inches(13.333), Inches(7.5)
MX = Inches(0.6)                       # side margin
CW = W - 2 * MX                        # content width
TOP = Inches(1.35)                     # content top under the title


def rgb(h):
    return RGBColor.from_string(h)


def sp(n) -> str:
    return f"{int(n):,}".replace(",", " ")


def f(x, d=3):
    return f"{x:.{d}f}"


def pct(x, d=1):
    return f"{100 * x:.{d}f} %"


# ---------------------------------------------------------------- primitives
def style_run(run, size, color=INK, bold=False, italic=False, mono=False):
    fnt = run.font
    fnt.name, fnt.size, fnt.bold, fnt.italic = ("Courier New" if mono else FONT), Pt(size), bold, italic
    fnt.color.rgb = rgb(color)


def add_runs(par, parts, size, color):
    """parts: str or list of (text, {'b':..,'i':..,'c':..,'m':..}); `code` segments use a mono font."""
    if isinstance(parts, str):
        parts = [(parts, {})]
    for text, o in parts:
        r = par.add_run()
        r.text = text
        style_run(r, size, o.get("c", color), o.get("b", False), o.get("i", False), o.get("m", False))


def set_bullet(par, level=0, char="•", color=TEAL):
    pPr = par._p.get_or_add_pPr()
    indent = Emu(Inches(0.22))
    pPr.set("marL", str(int(indent * (level + 1))))
    pPr.set("indent", str(-int(indent)))
    for tag in ("a:buClr", "a:buFont", "a:buChar", "a:buNone"):
        for el in pPr.findall(qn(tag)):
            pPr.remove(el)
    clr = etree.SubElement(pPr, qn("a:buClr"))
    etree.SubElement(clr, qn("a:srgbClr")).set("val", color)
    etree.SubElement(pPr, qn("a:buFont")).set("typeface", FONT)
    etree.SubElement(pPr, qn("a:buChar")).set("char", char)


def textbox(slide, x, y, w, h, items, size=14, color=INK, bullets=False, space=6, name=None, anchor=MSO_ANCHOR.TOP,
            align=PP_ALIGN.LEFT, margin=0.0):
    """items: list of paragraphs; a paragraph is str | list[(text, opts)] | ('h', text) for a small heading."""
    tb = slide.shapes.add_textbox(x, y, w, h)
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for side in ("left", "right", "top", "bottom"):
        setattr(tf, f"margin_{side}", Inches(margin))
    first = True
    for it in items:
        par = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        par.alignment = align
        par.space_after = Pt(space)
        if isinstance(it, tuple) and it[0] == "h":
            add_runs(par, [(it[1], {"b": True, "c": DARK})], size + 2, DARK)
            par.space_before = Pt(4)
            continue
        add_runs(par, it, size, color)
        if bullets:
            set_bullet(par)
    return tb


def card(slide, x, y, w, h, fill=TINT, name=None):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h)
    shp.adjustments[0] = 0.06
    shp.fill.solid()
    shp.fill.fore_color.rgb = rgb(fill)
    shp.line.fill.background()
    shp.shadow.inherit = False
    if name:
        shp.name = name
    return shp


def table(slide, x, y, w, header, rows, col_w=None, size=12, row_h=0.36, name=None, head_fill=TEAL):
    nr, nc = len(rows) + 1, len(header)
    gt = slide.shapes.add_table(nr, nc, x, y, w, Inches(row_h * nr))
    if name:
        gt.name = name
    tbl = gt.table
    tblPr = tbl._tbl.tblPr
    tblPr.set("bandRow", "0")
    tblPr.set("firstRow", "1")
    if col_w:
        tot = sum(col_w)
        for i, cw in enumerate(col_w):
            tbl.columns[i].width = Emu(int(w * cw / tot))
    for r in range(nr):
        tbl.rows[r].height = Inches(row_h)
        for c in range(nc):
            cell = tbl.cell(r, c)
            val = header[c] if r == 0 else rows[r - 1][c]
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(head_fill if r == 0 else (WHITE if r % 2 else "F4F8F8"))
            for side in ("left", "right"):
                setattr(cell, f"margin_{side}", Inches(0.08))
            cell.margin_top = cell.margin_bottom = Inches(0.04)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            par = tf.paragraphs[0]
            if r == 0:
                add_runs(par, [(val, {"b": True, "c": WHITE})], size, WHITE)
            else:
                add_runs(par, val, size, INK)
    return gt


def picture(slide, path, x, y, w=None, h=None, name=None):
    iw, ih = Image.open(path).size
    if w and h:  # fit inside the box, keep aspect, centre
        k = min(w / iw, h / ih)
        pw, ph = int(iw * k), int(ih * k)
        x, y = x + (w - pw) // 2, y + (h - ph) // 2
    elif w:
        pw, ph = w, int(w * ih / iw)
    else:
        pw, ph = int(h * iw / ih), h
    pic = slide.shapes.add_picture(str(path), x, y, pw, ph)
    if name:
        pic.name = name
    return pic


def style_chart(chart, size=11, legend=False):
    chart.font.name, chart.font.size = FONT, Pt(size)
    chart.font.color.rgb = rgb(MUTED)
    chart.has_legend = legend
    if legend:
        chart.legend.position = XL_LEGEND_POSITION.BOTTOM
        chart.legend.include_in_layout = False
        chart.legend.font.size = Pt(size)
    va = chart.value_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = rgb("E3E8EA")
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(size - 1)
    ca = chart.category_axis
    ca.format.line.color.rgb = rgb(LINE)
    ca.tick_labels.font.size = Pt(size)
    ca.has_major_gridlines = False


def bar_chart(slide, x, y, w, h, cats, series, kind=XL_CHART_TYPE.COLUMN_CLUSTERED, colors=(TEAL,), fmt="0.00",
              title=None, legend=False, size=11, point_colors=None, name=None):
    data = CategoryChartData()
    data.categories = cats
    for nm, vals in series:
        data.add_series(nm, vals)
    gf = slide.shapes.add_chart(kind, x, y, w, h, data)
    if name:
        gf.name = name
    ch = gf.chart
    style_chart(ch, size, legend)
    if title:
        ch.has_title = True
        tf = ch.chart_title.text_frame
        tf.text = title
        style_run(tf.paragraphs[0].runs[0], size + 1, DARK, bold=True)
    else:
        ch.has_title = False
    plot = ch.plots[0]
    plot.gap_width = 60
    plot.overlap = -10 if len(series) > 1 else 0
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format, dl.number_format_is_linked = fmt, False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size, dl.font.color.rgb = Pt(size), rgb(INK)
    for i, s in enumerate(plot.series):
        s.format.fill.solid()
        s.format.fill.fore_color.rgb = rgb(colors[i % len(colors)])
        s.invert_if_negative = False
    if point_colors:
        for j, c in enumerate(point_colors):
            pt = plot.series[0].points[j]
            pt.format.fill.solid()
            pt.format.fill.fore_color.rgb = rgb(c)
    return ch


def stat(slide, x, y, w, value, label, sub, good=True, dark=False):
    card(slide, x, y, w, Inches(1.45), fill=("1F5566" if dark else TINT))
    textbox(slide, x + Inches(0.2), y + Inches(0.12), w - Inches(0.4), Inches(0.75),
            [[(value, {"b": True, "c": (WHITE if dark else (GREEN if good else CORAL))})]], size=32, space=0)
    textbox(slide, x + Inches(0.2), y + Inches(0.82), w - Inches(0.4), Inches(0.6),
            [[(label, {"b": True, "c": (WHITE if dark else INK)})],
             [(sub, {"c": ("D5E6E8" if dark else MUTED)})]], size=12, space=0)


# ---------------------------------------------------------------- deck
prs = Presentation()
prs.slide_width, prs.slide_height = W, HGT
L_TITLE, L_ONLY, L_BLANK = prs.slide_layouts[0], prs.slide_layouts[5], prs.slide_layouts[6]
FOOT = "Система оценки наличия расстройств по анамнезу · Ирина Анкудинова"
slides_done = []


def new_slide(title, dark=False):
    s = prs.slides.add_slide(L_ONLY)
    n = len(prs.slides)
    if dark:
        bg = s.background.fill
        bg.solid()
        bg.fore_color.rgb = rgb(DARK)
    t = s.shapes.title
    t.left, t.top, t.width, t.height = MX, Inches(0.38), CW, Inches(0.8)
    tf = t.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for side in ("left", "right", "top", "bottom"):
        setattr(tf, f"margin_{side}", 0)
    tf.text = title
    par = tf.paragraphs[0]
    par.alignment = PP_ALIGN.LEFT
    style_run(par.runs[0], 30, WHITE if dark else DARK, bold=True)
    textbox(s, MX, HGT - Inches(0.42), Inches(10), Inches(0.3), [FOOT], size=10,
            color=("A9C4C9" if dark else MUTED), name="Footer")
    textbox(s, W - MX - Inches(1), HGT - Inches(0.42), Inches(1), Inches(0.3), [str(n)], size=10,
            color=("A9C4C9" if dark else MUTED), align=PP_ALIGN.RIGHT, name="Slide number")
    return s


def ok(b):
    return [("✔ да", {"b": True, "c": GREEN})] if b else [("✘ нет", {"b": True, "c": CORAL})]


C = lambda t: (t, {"m": True})  # noqa: E731  inline code
B = lambda t: (t, {"b": True})  # noqa: E731

# 1 ---- title
s = prs.slides.add_slide(L_BLANK)
s.background.fill.solid()
s.background.fill.fore_color.rgb = rgb(DARK)
textbox(s, MX, Inches(0.9), CW, Inches(0.4), ["Итоговая аттестация · «Инженер-архитектор в сфере ИИ» · вариант Г"],
        size=14, color="A9C4C9")
tb = textbox(s, MX, Inches(1.45), Inches(11), Inches(1.9),
             [[("Система оценки наличия расстройств по анамнезу", {"b": True, "c": WHITE})]], size=44, space=0,
             name="Title")
textbox(s, MX, Inches(3.35), CW, Inches(0.5), ["Здравоохранение"], size=20, color="D5E6E8")
kw = Inches(3.2)
for i, (v, lbl, sub) in enumerate([(f(T["recall"]), "Recall на test", "цель ≥ 0.85"),
                                    (f(T["fpr"]), "FPR на test", "цель < 0.15"),
                                    (f"{latx['p95_ms']:.1f} мс", "p95 латентности", "цель < 300 мс")]):
    stat(s, MX + i * (kw + Inches(0.3)), Inches(4.35), kw, v, lbl, sub, dark=True)
textbox(s, MX, Inches(6.45), CW, Inches(0.4), [[("Ирина Анкудинова", {"b": True})]], size=16, color=WHITE)

# 2 ---- business task
s = new_slide("Бизнес-задача и требования")
textbox(s, MX, TOP, Inches(5.7), Inches(4.4), [
    [B("Проблема. "), ("В клинику идёт поток текстов: анкеты, чат, заметки приёма. Специалисты не успевают "
                      "разобрать всё вручную, и случаи депрессии, тревожности и суицидальных мыслей ждут часами.", {})],
    [B("Решение. "), ("Скрининг каждого текста в реальном времени и приоритетная очередь для специалиста.", {})],
    [B("ML-постановка. "), ("Бинарная классификация «расстройство (Anxiety / Depression / Suicidal) или Normal» "
                           "плюс вторая модель на 4 класса: какое именно состояние.", {})],
], size=15, space=12)
table(s, Inches(6.75), TOP, Inches(5.98), ["Требование", "Цель", "Почему"], [
    ["Recall", "≥ 0.85", "пропуск расстройства — самая дорогая ошибка"],
    ["FPR", "< 0.15", "ложные тревоги перегружают врачей"],
    ["Латентность", "< 300 мс", "работа в реальном времени"],
    ["Режим", "Real Time", "REST API и поток Kafka"]], col_w=[1.3, 1.1, 3.2], size=13, row_h=0.5)
textbox(s, Inches(6.75), Inches(4.05), Inches(5.98), Inches(1.4), [
    "Дополнительно: ROC-AUC, PR-AUC, FPR при Recall = 0.85.",
    "Порог выбирается на val: максимальный Recall при FPR ≤ 0.10 (запас 0.05 до лимита)."],
    size=13, color=MUTED, space=6)
card(s, MX, Inches(5.75), CW, Inches(0.8), fill=AMBER_BG)
textbox(s, MX + Inches(0.25), Inches(5.75), CW - Inches(0.5), Inches(0.8),
        [[B("Система не ставит диагноз: "), ("это инструмент поддержки решений, каждый положительный результат "
                                              "проверяет специалист.", {})]], size=14, anchor=MSO_ANCHOR.MIDDLE)

# 3 ---- project requirements
s = new_slide("Проектные требования и их реализация")
table(s, MX, TOP, CW, ["Требование", "Реализация"], [
    ["Объяснение результатов (FR-08)", "топ-5 признаков с вкладом TreeSHAP в каждом ответе /predict"],
    ["Защита персональных и медицинских данных",
     [("Ключ ", {}), C("X-API-Key"), ("; в БД — без текста, ID псевдонимизирован (HMAC-SHA256); всё внутри контура. "
                                     "Исходное сообщение с текстом и ID хранится в Kafka 7 дней (срок топика по умолчанию)", {})]],
    ["Повторное обучение (FR-10)", [("ETL → обучение → реестр ", {}), C("ml.model_registry"), (" → ", {}),
                                    C("POST /model/reload"), (" без перезапуска", {})]],
    ["Сохранение результатов (FR-09)", [C("/predict"), (": только при ", {}), C("consent_to_store = true"),
                                        ("; ", {}), C("/anamnesis"), (": всегда — это очередь специалиста", {})]],
    ["Интеграция с ИС здравоохранения", "REST API (OpenAPI) и Kafka-топики; Docker Compose"],
    ["Производительность", f"p95 = {f(latx['p95_ms'], 1)} мс вместе с объяснением (лимит 300 мс)"],
], col_w=[3.2, 8.9], size=13, row_h=0.62)
textbox(s, MX, Inches(6.15), CW, Inches(0.6), [[B("Ограничения: "), (
    "англоязычные посты из соцсетей вместо клинических анамнезов, шумная разметка, только 3 состояния, "
    "синтетические временные метки.", {})]], size=13, color=MUTED)

# 4 ---- architecture
s = new_slide("Архитектура решения")
picture(s, ROOT / "docs" / "architecture.png", MX, Inches(1.25), CW, Inches(5.7), name="Architecture diagram")

# 5 ---- data & EDA
s = new_slide("Данные и EDA")
cb = eda["class_balance"]["unbalanced"]
textbox(s, MX, TOP, Inches(5.0), Inches(5.0), [
    [B(sp(etl["raw_rows"]["unbalanced"])), (" постов в основном файле и ", {}), B(str(etl["raw_rows"]["combined_test"])),
     (" в независимом сбалансированном наборе (external)", {})],
    f"Расстройство — {pct(cb['disorder_share'], 0)} текстов; дисбаланс классов до {cb['imbalance_ratio_max_min']:.1f} раза",
    "Длина: медиана 48 слов, максимум 9 684 → усечение до 600 слов и логарифм",
    "Тест Краскела–Уоллиса: все признаки различаются между классами (p < 0.001)",
    "Самый сильный сигнал — длина текста; это особенность датасета, а не клиники",
], size=15, bullets=True, space=10)
order = ["Normal", "Depression", "Suicidal", "Anxiety"]
bar_chart(s, Inches(5.85), TOP - Inches(0.1), Inches(2.95), Inches(4.9), order,
          [("Доля", [cb["share"][k] for k in order])], fmt="0%", title="Классы (после очистки)",
          point_colors=["6BAED6", TEAL, CORAL, "E8A33D"], name="Class balance chart")
corr = eda["correlations"]["target_spearman"]
ck = ["n_words", "type_token_ratio", "lex_suicidal", "neg_emotion_ratio", "absolutist_ratio", "first_person_sg_ratio"]
cl_ = [k + (" (−)" if corr[k] < 0 else "") for k in ck]  # Keynote keeps axis labels at 0, so plot |rho|
bar_chart(s, Inches(9.75), TOP - Inches(0.1), Inches(3.0), Inches(4.9), cl_[::-1],
          [("|ρ|", [round(abs(corr[k]), 2) for k in ck[::-1]])], kind=XL_CHART_TYPE.BAR_CLUSTERED, fmt="0.00",
          title="Сила связи с меткой, |ρ| Спирмена", size=10,
          point_colors=[TEAL if corr[k] > 0 else CORAL for k in ck[::-1]], name="Correlation chart")
textbox(s, Inches(9.75), Inches(6.2), Inches(3.0), Inches(0.5), [[("(−) — обратная связь: больше значение, реже расстройство", {})]],
        size=10, color=MUTED)

# 6 ---- cleaning & layers
s = new_slide("Очистка и логические слои в PostgreSQL")
table(s, MX, TOP, Inches(6.2), ["Шаг очистки", "Эффект"], [
    ["HTML, Unicode, нижний регистр, URL и @user → токены, сжатие повторов", "одна функция для ETL и API"],
    ["Пустые и бессодержательные тексты", f"−{cl['dropped_missing_text'] + cl['dropped_uninformative']}"],
    ["Точные дубликаты / дубликаты с разными метками",
     f"−{cl['dropped_exact_duplicates']} / −{cl['dropped_conflicting_label_duplicates']}"],
    ["Выбросы длины (> 600 слов)", f"усечено {cl['truncated_long_texts']}"],
    [[B("Утечка: "), ("тексты external в обучающем файле", {})],
     f"−{cl['dropped_train_rows_leaking_into_external_test']}"]], col_w=[4.3, 1.9], size=13, row_h=0.55)
lc = etl["layer_counts"]
table(s, Inches(7.1), TOP, Inches(5.63), ["Слой", "Что хранит", "Строк"], [
    [[C("raw")], "как в файлах + источник, хеш", sp(lc["raw"])],
    [[C("cleaned")], "очищенный текст, метка, event_ts", sp(lc["cleaned"])],
    [[C("enriched")], "20 признаков", sp(lc["enriched"])],
    [[C("features")], "13 признаков + текст + сплит", sp(lc["features"])],
    [[C("feature_store")], "offline: история признаков", sp(lc["feature_store_offline"])],
    [[("Redis", {})], "online: последние значения", sp(etl.get("redis_materialized", 0))]],
    col_w=[1.6, 2.9, 1.1], size=13, row_h=0.47)
textbox(s, Inches(7.1), Inches(4.85), Inches(5.63), Inches(1.2), [[
    ("Сплит 70/15/15 детерминированный (md5 от id внутри класса), SQL-функция ", {}),
    C("features.build_post_features()")]], size=13, color=MUTED)

# 7 ---- feature store & scraping
s = new_slide("Feature Store и обогащение через веб-скрейпинг")
cw3, gap = Inches(3.85), Inches(0.3)
blocks = [
    ("Offline · PostgreSQL", [
        [C("text_features_offline"), (": 13 признаков, те же, что у модели", {})],
        [("Ключ ", {}), C("(entity_id, event_ts)")],
        "Backfill по месяцам SQL-функцией",
        "Point-in-time: значения «на момент» для обучающих выборок"]),
    ("Online · Redis", [
        [("Последние значения: ", {}), C("fs:text_features:<id>"), (", TTL 30 дней", {})],
        [("Клиент ", {}), C("FeatureStoreClient"), (": Redis, при промахе — PostgreSQL", {})],
        [("Эндпоинт ", {}), C("GET /features/{id}")]]),
    ("Веб-скрейпинг", [
        "15 страниц NIMH и MedlinePlus (общественное достояние): requests + BeautifulSoup, веб-сервис NLM",
        "Log-odds специфичности → 80 термов на состояние, версия + sha256",
        [C("lex_depression"), (", ", {}), C("lex_anxiety"), (", ", {}), C("lex_suicidal"), (" — доля слов из лексикона", {})],
        "API отказывается загружать модель с другим лексиконом"]),
]
for i, (hdr, items) in enumerate(blocks):
    x = MX + i * (cw3 + gap)
    card(s, x, TOP, cw3, Inches(4.75))
    textbox(s, x + Inches(0.25), TOP + Inches(0.2), cw3 - Inches(0.5), Inches(4.4),
            [("h", hdr)] + items, size=14, space=9)
    tf = s.shapes[-1].text_frame
    for par in list(tf.paragraphs)[1:]:
        set_bullet(par)
textbox(s, MX, Inches(6.3), CW, Inches(0.5), [
    "Психолингвистика по упрощённым словарям в стиле LIWC: «I / me / my», отрицания, абсолютистские слова, эмоции, "
    "суицидальные фразы"], size=13, color=MUTED)

# 8 ---- methodology
s = new_slide("Методология экспериментов")
textbox(s, MX, TOP, Inches(5.9), Inches(5.0), [
    [B("Baseline v0: "), ("TF-IDF (1–2-граммы) + LogReg с параметрами по умолчанию", {})],
    [B("Кандидаты: "), ("LogReg, Linear SVM и LightGBM — TF-IDF + 13 числовых признаков; MLP — TF-IDF → SVD → нейросеть", {})],
    [B("Подбор: "), ("RandomizedSearchCV, стратифицированная 3-fold CV на train; ROC-AUC, PR-AUC, FPR при Recall 0.85", {})],
    [B("Порог: "), ("на val; финальная оценка — один раз на test и external с bootstrap-ДИ", {})],
    [B("Выбор: "), ("требования → min FPR при Recall 0.85 → ROC-AUC → латентность и интерпретируемость", {})],
], size=15, bullets=True, space=10)
table(s, Inches(6.85), TOP, Inches(5.88), ["", "Гипотеза", "Метод проверки"], [
    ["H1", "требования выполняются на test", "bootstrap-ДИ"],
    ["H2", "при расстройстве больше «I / me / my»", "U-тест Манна–Уитни"],
    ["H3", "признаки и лексикон повышают PR-AUC", "парный bootstrap"],
    ["H4", "нелинейная модель ошибается реже", "тест Макнемара"],
    ["H5", "требования на external с порогом из val", "bootstrap-ДИ"],
    ["H6", "сдвиг домена лечится перекалибровкой порога", "50/50 по external"]],
    col_w=[0.5, 3.2, 2.0], size=13, row_h=0.52)

# 9 ---- algorithm comparison
s = new_slide("Сравнение алгоритмов: до и после подбора")
order_m = list(tun)
table(s, MX, TOP, Inches(6.6), ["Модель", "AUC до", "AUC после", "FPR до", "FPR после"], [
    [[B(NAMES[m])] if m == sel else NAMES[m], f(cmp_[m]["val"]["roc_auc"], 4), f(tun[m]["val"]["roc_auc"], 4),
     f(cmp_[m]["val"]["fpr_at_recall_0.85"], 4), f(tun[m]["val"]["fpr_at_recall_0.85"], 4)] for m in order_m],
    col_w=[2.2, 1.1, 1.1, 1.1, 1.1], size=13, row_h=0.55)
textbox(s, MX, Inches(4.75), Inches(6.6), Inches(1.9), [
    "Метрики на val: ROC-AUC и FPR при Recall 0.85 (доля ложных тревог, меньше — лучше), до и после подбора гиперпараметров.",
    f"Baseline v0 на test: ROC-AUC {f(base['test']['roc_auc'], 4)}, Recall {f(base['test']['recall'])}, "
    f"FPR {f(base['test']['fpr'])}.",
    "Лучшие параметры LightGBM: " + ", ".join(f"{k.split('__')[-1]}={v}" for k, v in tun[sel]["best_params"].items())],
    size=12, color=MUTED, space=6)
bar_chart(s, Inches(7.5), TOP - Inches(0.1), Inches(5.23), Inches(5.2), [NAMES[m].replace(" (SVD + NN)", "") for m in order_m],
          [("Исходные параметры", [cmp_[m]["val"]["fpr_at_recall_0.85"] for m in order_m]),
           ("После подбора", [tun[m]["val"]["fpr_at_recall_0.85"] for m in order_m])],
          colors=("B7D7D9", TEAL), fmt="0.000", title="FPR при Recall 0.85 (val), меньше — лучше",
          legend=True, size=11, name="FPR comparison chart")

# 10 ---- final model
s = new_slide(f"Финальная модель: {NAMES[sel]}")
sw = Inches(2.85)
for i, (v, lbl, sub, good) in enumerate([
        (f(T["recall"]), "Recall (test)", f"95 % ДИ {f(T['ci95']['recall']['ci95'][0])}–{f(T['ci95']['recall']['ci95'][1])}", True),
        (f(T["fpr"]), "FPR (test)", f"95 % ДИ {f(T['ci95']['fpr']['ci95'][0])}–{f(T['ci95']['fpr']['ci95'][1])}", True),
        (f(T["roc_auc"]), "ROC-AUC (test)", "качество ранжирования", True),
        (f"{latx['p95_ms']:.1f} мс", "p95 латентности", "вместе с TreeSHAP", True)]):
    stat(s, MX + i * (sw + Inches(0.3)), TOP, sw, v, lbl, sub, good)
textbox(s, MX, Inches(3.15), Inches(7.4), Inches(3.4), [
    f"Порог {f(fin['operating_point']['threshold'], 3)}: максимальный Recall при FPR ≤ 0.10 на val",
    f"Пропущено {T['fn']} текстов с расстройством из {sp(T['fn'] + T['tp'])}, ложных тревог {T['fp']} из {sp(T['fp'] + T['tn'])}",
    f"Вторая модель (тип состояния): macro-F1 {f(cond['test']['macro avg']['f1-score'])} на test, "
    f"{f(cond['external']['macro avg']['f1-score'])} на external",
    "Артефакты: joblib + model card (sha256, версии библиотек и лексикона), проверка при загрузке",
    "На external требования без перекалибровки не выполнены — см. следующий слайд"],
    size=15, bullets=True, space=10)
picture(s, FIG / "final_confusion_test.png", Inches(8.3), Inches(3.0), Inches(4.43), Inches(3.75), name="Confusion test")

# 11 ---- domain shift
s = new_slide("Сдвиг домена на независимом наборе (external)")
table(s, MX, TOP, Inches(7.2), ["", "Recall", "FPR", "Требования"], [
    ["test, порог из val", f(T["recall"]), f(T["fpr"]), ok(T["meets_requirements"])],
    ["external, порог из val", f(X["recall"]), [(f(X["fpr"]), {"b": True, "c": CORAL})], ok(X["meets_requirements"])],
    ["external, порог перекалиброван на 50 %", f(RC["eval"]["recall"]), f(RC["eval"]["fpr"]),
     ok(RC["eval"]["meets_requirements"])]], col_w=[3.7, 1.0, 1.0, 1.4], size=13, row_h=0.55)
psi = next((d["psi"] for d in drift if d["feature"] == "log_n_words"), None)
textbox(s, MX, Inches(3.75), Inches(7.2), Inches(3.0), [
    "Normal-тексты в external длиннее: медиана 28 слов против 11 в обучающих данных, и модель принимает их за расстройство",
    f"Ранжирование сохранилось (ROC-AUC {f(X['roc_auc'])}), сдвинулся только порог",
    f"Мониторинг это видит: PSI длины текста = {f(psi, 2)} (тревога при > 0.25)" if psi is not None else
    "Мониторинг PSI фиксирует сдвиг длины текста",
    "Вывод: перед запуском в новой клинике порог перекалибровывается на размеченной выборке (≥ 500 Normal)"],
    size=15, bullets=True, space=10)
picture(s, FIG / "final_confusion_external.png", Inches(8.1), TOP, Inches(4.63), Inches(5.3), name="Confusion external")

# 12 ---- errors & interpretability
s = new_slide("Анализ ошибок и интерпретируемость")
ea = T["error_analysis"]
textbox(s, MX, TOP, Inches(5.9), Inches(5.2), [
    f"Обнаружено: Suicidal {pct(ea['by_class']['Suicidal']['detected_as_disorder'])}, "
    f"Depression {pct(ea['by_class']['Depression']['detected_as_disorder'])}, "
    f"Anxiety {pct(ea['by_class']['Anxiety']['detected_as_disorder'])}",
    [B("Пропуски — короткие тексты: "), (f"{pct(ea['by_length']['[0, 10)']['fn_rate'])} пропусков среди текстов "
                                         f"короче 10 слов (медиана пропущенных — {ea['fn_median_words']:.0f} слов)", {})],
    [B("Ложные тревоги — длинные Normal: "), (f"{pct(ea['by_length']['[100, 300)']['fp_rate'])} при 100–300 словах", {})],
    "Причина — смещение датасета: Normal в основном короткие твиты",
    "Калибровка на test близка к диагонали: вероятность можно показывать врачу",
    [("Справа — глобальная важность финальной модели: среднее |TreeSHAP| по 3 000 текстам test. "
      "Те же вклады API возвращает для каждого ответа", {"c": MUTED})]],
    size=14, bullets=True, space=9)
top = SHAP["top"][:12]
labels = [(r["feature"] if r["kind"] == "num" else f"«{r['feature']}»") for r in top][::-1]
bar_chart(s, Inches(6.85), TOP - Inches(0.1), Inches(5.88), Inches(5.3), labels,
          [("mean |SHAP|", [r["mean_abs_shap"] for r in top][::-1])], kind=XL_CHART_TYPE.BAR_CLUSTERED, fmt="0.00",
          title="Что влияет на решение LightGBM (среднее |SHAP|)", size=10,
          point_colors=[(TEAL if r["kind"] == "num" else "6BAED6") for r in top][::-1], name="SHAP importance chart")
textbox(s, Inches(6.85), Inches(6.55), Inches(5.88), Inches(0.35), [[
    ("■ ", {"c": TEAL}), ("числовые признаки   ", {}), ("■ ", {"c": "6BAED6"}), ("слова и пары слов (TF-IDF)", {})]],
    size=11, color=MUTED)

# 13 ---- hypotheses & A/B
s = new_slide("Гипотезы и A/B-тест")
table(s, MX, TOP, Inches(6.9), ["", "Результат", "Подтв."], [
    ["H1", f"нижняя граница ДИ Recall {f(H['H1']['recall']['ci95'][0])}, верхняя ДИ FPR {f(H['H1']['fpr']['ci95'][1])}",
     ok(H["H1"]["confirmed"])],
    ["H2", f"p < 1e-300; медианы {f(H['H2']['median_disorder'], 3)} и {f(H['H2']['median_normal'], 3)}", ok(H["H2"]["confirmed"])],
    ["H3", f"ΔPR-AUC = {H['H3']['delta_pr_auc']['diff']:+.4f}, ДИ включает 0", ok(H["H3"]["confirmed"])],
    ["H4", f"Макнемар p = {H['H4']['p_value']:.1e}; ошибок {H['H4']['errors_nonlinear']} против {H['H4']['errors_linear']}",
     ok(H["H4"]["confirmed"])],
    ["H5", f"external, порог из val: Recall {f(H['H5']['recall']['value'])}, FPR {f(H['H5']['fpr']['value'])}",
     ok(H["H5"]["confirmed"])],
    ["H6", f"после перекалибровки: Recall {f(H['H6']['recall']['value'])}, FPR {f(H['H6']['fpr']['value'])}",
     ok(H["H6"]["confirmed"])]], col_w=[0.5, 5.0, 1.0], size=12, row_h=0.5)
abs_ = ab["offline_simulation_test"]
textbox(s, Inches(7.8), TOP, Inches(4.93), Inches(2.9), [
    [B("A: "), ("baseline v0, ", {}), B("B: "), (f"{NAMES[sel]} v1; 50/50 по sha256(entity_id)", {})],
    [("Данные: поток Kafka + подтверждённые диагнозы (", {}), C("true_label"), (")", {})],
    "Основная метрика — Recall (z-тест, α = 0.05); ограничители: FPR не хуже на 2 п.п., p95 < 300 мс, 5xx < 1 %"],
    size=13, bullets=True, space=8)
table(s, Inches(7.8), Inches(4.3), Inches(4.93), ["Минимальный эффект", "Текстов на группу"],
      [[a, sp(b)] for a, b in AB_SS], col_w=[1, 1], size=12, row_h=0.38)
textbox(s, Inches(7.8), Inches(5.95), Inches(4.93), Inches(0.8), [
    f"Офлайн-прогон на test: Recall A {f(abs_['A']['recall'])} → B {f(abs_['B']['recall'])}, "
    f"FPR A {f(abs_['A']['fpr'])} → B {f(abs_['B']['fpr'])} (p = {abs_['recall_test']['p_value']:.1e})"],
    size=12, color=MUTED)

# 14 ---- deployment
s = new_slide("Развёртывание: API, Kafka, мониторинг")
cw2, ch2 = Inches(5.92), Inches(2.35)
quads = [
    ("FastAPI", [
        [("Синхронно: ", {}), C("/predict"), (", ", {}), C("/predict/batch")],
        [("Асинхронно: ", {}), C("POST /anamnesis"), (" → Kafka → очередь", {})],
        [("Результат: ", {}), C("GET /anamnesis/{key}")],
        [("Сервис: ", {}), C("/model/reload"), (", ", {}), C("/model/info"), (", ", {}), C("/features/{id}"), (", ", {}),
         C("/health"), (", ", {}), C("/metrics")]]),
    ("Kafka (KRaft)", [
        f"Приоритет решает модель: P(расстройство) ≥ порога и P(Suicidal) ≥ {rt['priority_threshold']}; без модели — по ключевым словам",
        "Одна consumer group из 2 экземпляров; commit после записи в PostgreSQL, DLQ, без дублей"]),
    ("Мониторинг", [
        "Prometheus: латентность, RPS, 5xx, доля положительных",
        "Алерты: p95 > 300 мс, сдвиг доли положительных, ошибки > 1 %",
        [("PSI-дрейф признаков → ", {}), C("monitoring.drift_reports")]]),
    ("Docker Compose и качество", [
        "postgres, redis, kafka, api, consumer ×2, prometheus; задания etl / lexicon / producer / drift; Kafka UI",
        (f"Тесты: {cov['tests']} unit + integration, покрытие {cov['total']} %" if cov else "Unit- и интеграционные тесты")]),
]
for i, (hdr, items) in enumerate(quads):
    x, y = MX + (i % 2) * (cw2 + Inches(0.3)), TOP + (i // 2) * (ch2 + Inches(0.25))
    card(s, x, y, cw2, ch2)
    textbox(s, x + Inches(0.25), y + Inches(0.15), cw2 - Inches(0.5), ch2 - Inches(0.25), [("h", hdr)] + items,
            size=13, space=6)
    for par in list(s.shapes[-1].text_frame.paragraphs)[1:]:
        set_bullet(par)
if stream:
    textbox(s, MX, Inches(6.55), CW, Inches(0.4), [
        f"Живой прогон: {stream['produced']['sent']} сообщений → 2 консьюмера → {stream['db']['rows']} строк в БД без дублей; "
        f"Recall {f(stream['db']['recall'])}, FPR {f(stream['db']['fpr'])} (тексты из external)"], size=12, color=MUTED)

# 15 ---- conclusions
s = new_slide("Выводы", dark=True)
cols = [
    ("Достигнуто", [
        f"Требования выполнены на test: Recall {f(T['recall'])}, FPR {f(T['fpr'])}, p95 {f(latx['p95_ms'], 1)} мс",
        f"Сдвиг домена на external найден и виден в мониторинге; после перекалибровки порога — "
        f"{f(RC['eval']['recall'])} / {f(RC['eval']['fpr'])}",
        "Слои данных, Feature Store, скрейпинг, API, Kafka, мониторинг, Docker, тесты",
        f"Найдена и устранена утечка: {cl['dropped_train_rows_leaking_into_external_test']} текстов external были в обучении"]),
    ("Ограничения", [
        "Соцсети вместо клинических анамнезов, английский язык",
        "Смещение по длине текста (ложные тревоги и пропуски)",
        "Нет демографии — справедливость не проверить",
        "Синтетические временные метки"]),
    ("Рекомендации", [
        "Дообучить на русскоязычных клинических текстах с разметкой врачей",
        "Трансформеры (ruBERT) с дистилляцией в рамках 300 мс",
        "Перекалибровка порога перед запуском в новой клинике",
        "Онлайн-A/B; обратная связь врачей → переобучение при PSI > 0.25",
        "Человек в контуре для всех случаев высокого риска"]),
]
cw3 = Inches(3.85)
for i, (hdr, items) in enumerate(cols):
    x = MX + i * (cw3 + Inches(0.3))
    card(s, x, TOP, cw3, Inches(4.6), fill="1F5566")
    textbox(s, x + Inches(0.25), TOP + Inches(0.2), cw3 - Inches(0.5), Inches(4.3),
            [[(hdr, {"b": True, "c": WHITE})]] + items, size=14, color="E6F0F1", space=8)
    for par in list(s.shapes[-1].text_frame.paragraphs)[1:]:
        set_bullet(par, color="7FC8C8")
textbox(s, MX, Inches(6.15), CW, Inches(0.5), [
    "Система поддерживает решение, но не ставит диагноз: каждый положительный результат проверяет специалист."],
    size=14, color="F3C9A8")


# ---------------------------------------------------------------- theme: fonts + palette for further editing
def retheme(prs):
    part = prs.slide_master.part.part_related_by(RT.THEME)
    root = etree.fromstring(part.blob)
    ns = {"a": "http://schemas.openxmlformats.org/drawingml/2006/main"}
    for tag in ("majorFont", "minorFont"):
        root.find(f".//a:fontScheme/a:{tag}/a:latin", ns).set("typeface", FONT)
    scheme = root.find(".//a:clrScheme", ns)
    scheme.set("name", "Screening")
    for key, val in THEME_COLORS.items():
        el = scheme.find(f"a:{key}", ns)
        for child in list(el):
            el.remove(child)
        etree.SubElement(el, qn("a:srgbClr")).set("val", val)
    part._blob = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)


retheme(prs)
prs.core_properties.title = "Система оценки наличия расстройств по анамнезу"
prs.core_properties.author = "Ирина Анкудинова"
prs.save(OUT)
print("slides:", len(prs.slides), "->", OUT)
