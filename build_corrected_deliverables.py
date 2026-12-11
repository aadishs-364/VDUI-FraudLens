"""Build the submission bundle from the saved model reports on main.

Every model number comes from cloud/cache/history_benchmark.json or
cloud/cache/experiments.json, so the slides, handout and demo script follow
whichever model the deployed application serves.
"""
import json
import shutil
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

ROOT = Path(__file__).resolve().parent
SOURCE = Path.home() / 'Downloads/VDUI_Fraud_Project'
OUT = ROOT / 'deliverables'
OUT.mkdir(exist_ok=True)

sampling = json.loads((ROOT / 'cloud/cache/experiments.json').read_text())
history = json.loads((ROOT / 'cloud/cache/history_benchmark.json').read_text())
candidates = {c['key']: c for c in history['candidates']}
best = candidates[history['best']]
basic, activity = candidates['boosted_basic'], candidates['boosted_history']
forests = {m['key']: m for m in sampling['models']}

pct = lambda x: f'{100 * x:.2f}%'
num = lambda x: f'{x:,}'
default = best['test']['operating_point']
half = best['test_at_half']
AP = best['test']['average_precision']
CUTOFF = default['threshold']
TEST_ROWS, TEST_FRAUD = history['test_rows'], history['test_fraud']
accuracy = (default['tp'] + default['tn']) / TEST_ROWS
all_legitimate = 1 - TEST_FRAUD / TEST_ROWS
N_FEATURES = len(history['features'])
SCHEMA = history['model_schema']
MODEL = 'XGBoost with recipient amount history'
headline = (f"precision {pct(default['precision'])}, recall {pct(default['recall'])}, "
            f"F1 {pct(default['f1'])}, AP {pct(AP)}")

NAVY, TEAL, RED = '14213D', '12897B', 'D62839'
INK, GREY, TINT, WHITE = '1F2937', '5C677D', 'EEF4F8', 'FFFFFF'
HEAD, BODY = 'Cambria', 'Calibri'
TOTAL = 24
rgb = RGBColor.from_string


def text(slide, x, y, w, h, value, size=16, color=INK, bold=False, font=BODY,
         align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    """Add a text box. `value` is a string or a list of paragraph strings."""
    frame = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
    frame.word_wrap = True
    frame.vertical_anchor = anchor
    frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
    for i, line in enumerate([value] if isinstance(value, str) else value):
        paragraph = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        paragraph.alignment = align
        paragraph.space_after = Pt(6)
        run = paragraph.add_run()
        run.text = line
        run.font.size, run.font.bold, run.font.name = Pt(size), bold, font
        run.font.color.rgb = rgb(color)
    return frame


def card(slide, x, y, w, h, fill=TINT):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.adjustments[0] = .06
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(fill)
    shape.line.fill.background()
    shape.shadow.inherit = False
    return shape


def stat(slide, x, y, w, value, label, color=NAVY, h=1.45):
    card(slide, x, y, w, h)
    text(slide, x + .25, y + .18, w - .5, .7, value, 30, color, True, HEAD)
    text(slide, x + .25, y + .9, w - .5, .45, label, 13, GREY)


def table(slide, x, y, widths, rows, row_h=.5, size=14, highlight=None):
    shape = slide.shapes.add_table(len(rows), len(widths), Inches(x), Inches(y),
                                   Inches(sum(widths)), Inches(row_h * len(rows)))
    grid = shape.table
    for j, width in enumerate(widths):
        grid.columns[j].width = Inches(width)
    for i, row in enumerate(rows):
        grid.rows[i].height = Inches(row_h)
        for j, value in enumerate(row):
            cell = grid.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(NAVY if i == 0 else 'DDF1EE' if i == highlight else TINT if i % 2 else WHITE)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = cell.margin_right = Inches(.12)
            paragraph = cell.text_frame.paragraphs[0]
            paragraph.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            run = paragraph.add_run()
            run.text = str(value)
            run.font.size, run.font.name = Pt(size), BODY
            run.font.bold = i == 0 or i == highlight
            run.font.color.rgb = rgb(WHITE if i == 0 else INK)
    return grid


def start(deck, number, title, subtitle, notes):
    """Clear a slide and draw the deck's standard title, subtitle and page number."""
    slide = deck.slides[number - 1]
    for shape in list(slide.shapes):
        shape._element.getparent().remove(shape._element)
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = rgb(WHITE)
    text(slide, .72, .55, 11.9, .7, title, 28, NAVY, True, HEAD)
    text(slide, .72, 1.3, 11.9, .4, subtitle, 14, GREY)
    text(slide, 11.6, 7.0, 1.0, .3, f'{number} / {TOTAL}', 9, GREY, align=PP_ALIGN.RIGHT)
    text(slide, .72, 7.0, 10, .3, f'Final model: {SCHEMA} · synthetic PaySim · unchanged test population', 9, GREY)
    slide.notes_slide.notes_text_frame.text = notes
    return slide


def steps(slide, items, y=2.05, h=3.9):
    """Numbered cards in a row: [(heading, body, colour), ...]."""
    gap, w = .3, (11.9 - .3 * (len(items) - 1)) / len(items)
    for i, (heading, body, color) in enumerate(items):
        x = .72 + i * (w + gap)
        card(slide, x, y, w, h)
        dot = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x + .25), Inches(y + .25), Inches(.5), Inches(.5))
        dot.fill.solid()
        dot.fill.fore_color.rgb = rgb(color)
        dot.line.fill.background()
        text(slide, x + .25, y + .25, .5, .5, str(i + 1), 16, WHITE, True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        text(slide, x + .25, y + .95, w - .5, .8, heading, 18, color, True, HEAD)
        text(slide, x + .25, y + 1.75, w - .5, h - 1.9, body, 16)


deck = Presentation(SOURCE / 'VDUI_FraudLens_Final_Presentation.pptx')
deck.slides.add_slide(deck.slide_layouts[6])

s = start(deck, 5, 'From data to investigation', 'Four stages, each with its own view in the application.',
          'Aadish (30 seconds). Walk through the four stages. The XGBoost score and the Isolation Forest anomaly flag '
          'are separate outputs. Do not call scores calibrated confidence.')
steps(s, [
    ('Explore', [f'All 6,362,620 synthetic transactions and 8,213 fraud labels.', 'Type, time and amount patterns.'], NAVY),
    ('Score', [f'XGBoost on type, amount, hour and activity from strictly earlier hours.', 'No balances.'], TEAL),
    ('Compare', ['Earlier XGBoost versions and three Random Forest sampling baselines.', 'Same test period.'], NAVY),
    ('Explain', ['TreeSHAP for any transaction.', 'Review false alarms, missed fraud and the cutoff trade-off.'], RED),
])

s = start(deck, 8, 'FraudLens: final interactive workspace', f'Default model: {MODEL}.',
          'Aadish (30 seconds). Open https://vdui-fraudlens.onrender.com and confirm the default model before the demo. '
          'Demonstrate a transaction-type filter and reset. The embedded Power BI preview is static until a secure '
          'reportEmbed URL is supplied. Source: cloud/cache/history_benchmark.json.')
stat(s, .72, 2.05, 2.75, pct(AP), 'Average precision', TEAL)
stat(s, 3.67, 2.05, 2.75, pct(default['precision']), 'Precision at default cutoff')
stat(s, .72, 3.7, 2.75, pct(default['recall']), 'Recall at default cutoff', RED)
stat(s, 3.67, 3.7, 2.75, f'{100 * CUTOFF:.2f}/100', 'Validation-selected cutoff')
text(s, .72, 5.5, 5.7, .5, 'https://vdui-fraudlens.onrender.com', 16, TEAL, True)
card(s, 6.8, 2.05, 5.82, 4.6)
text(s, 7.1, 2.25, 5.2, .4, 'WHAT EACH VIEW SHOWS', 13, TEAL, True)
text(s, 7.1, 2.75, 5.2, 3.8, [
    'Overview: fraud over time and by transaction type, with linked filters.',
    'Explain predictions: one transaction, its score and its SHAP contributions.',
    'Browse transactions: flagged cases, false alarms and missed fraud.',
    'Sampling results: the Random Forest sampling baselines.',
    'Model performance: cutoff trade-offs on the held-out period.'], 17)

s = start(deck, 9, 'Power BI report and evaluation populations', 'Three different row counts. They must not be mixed.',
          'Aadish (30 seconds). Open the PBIX for live Power BI controls. The website has a static exported preview, '
          'not a live embed, and web filters do not synchronize with Power BI slicers.')
stat(s, .72, 2.05, 3.77, '6,362,620', 'Full population · 8,213 fraud · all five types')
stat(s, 4.79, 2.05, 3.77, num(TEST_ROWS), f'Future test period · {num(TEST_FRAUD)} fraud · TRANSFER + CASH_OUT', TEAL)
stat(s, 8.86, 2.05, 3.77, '80,000', 'Power BI sample · all test fraud + sampled legitimate rows', RED)
text(s, .72, 3.95, 11.9, 2.6, [
    'Use the Power BI report for report interactions and the web application for complete held-out metrics.',
    'The Power BI sample has a different class mixture, so its counts are not complete test-set results.',
    'Balance associations in the report describe the dataset. Balance fields are excluded from every scoring model.'], 18)

s = start(deck, 12, 'What the final model can use', f'{N_FEATURES} inputs. Everything comes from the transaction or from strictly earlier hours.',
          'Aadish hands over to Sharath (45 seconds). Explain the three input groups, then what is excluded and why: '
          'balance fields let an earlier model reach near-perfect scores through a simulator shortcut. Account IDs only join records.')
card(s, .72, 2.05, 7.3, 4.6)
text(s, 1.0, 2.25, 6.8, .4, 'USED', 13, TEAL, True)
text(s, 1.0, 2.75, 6.8, 3.8, [
    '3 transaction inputs: type, amount, simulated hour of day.',
    '20 account-activity inputs: counts, last-24-hour counts, recency and earlier transfer / cash-out counts, for sender and recipient.',
    '3 recipient amount ratios: this amount against the typical, largest and most recent amount of the same type sent to that recipient.'], 18)
card(s, 8.32, 2.05, 4.3, 4.6, 'FCEDEE')
text(s, 8.6, 2.25, 3.8, .4, 'EXCLUDED', 13, RED, True)
text(s, 8.6, 2.75, 3.8, 3.8, ['Current and past balances', 'Balance discrepancies', 'Same-hour events',
                              'Raw account IDs', "The simulator's fraud flag", 'Fraud labels'], 18)

top = sorted(history['global_shap'], key=lambda row: row['mean_abs_shap'], reverse=True)[:6]
s = start(deck, 13, 'Explain the XGBoost decision', 'Local explanation for one transaction; global summary across many.',
          'Sharath (45 seconds). Aadish opens Explain predictions and selects a flagged case. The reference value plus the '
          'signed contributions equals the model output. The website computes a new explanation for each selected case. '
          f"The global chart uses {history['shap_sample_rows']} sampled test transactions. SHAP explains a prediction, not causality.")
text(s, .72, 2.05, 5.6, 4.5, [
    'Select a transaction. Compare its score, the cutoff and its known simulation label.',
    'TreeSHAP starts from a reference value and adds signed contributions on the probability scale.',
    'Inspect false alarms and missed fraud as well as correct flags.',
    'An explanation describes model behaviour. It is not causal evidence.'], 17)
data = CategoryChartData()
data.categories = [row['feature'] for row in reversed(top)]
data.add_series('Mean |SHAP|', [round(row['mean_abs_shap'], 4) for row in reversed(top)])
frame = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(6.6), Inches(2.0), Inches(6.0), Inches(4.6), data)
chart = frame.chart
chart.has_legend = False
chart.has_title = True
chart.chart_title.text_frame.text = f"Global importance · mean |SHAP| · {history['shap_sample_rows']} test rows"
chart.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(12)
plot = chart.plots[0]
plot.gap_width = 60
plot.has_data_labels = True
plot.data_labels.font.size = Pt(11)
plot.data_labels.number_format, plot.data_labels.number_format_is_linked = '0.0000', False
plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
plot.series[0].format.fill.solid()
plot.series[0].format.fill.fore_color.rgb = rgb(TEAL)
chart.category_axis.tick_labels.font.size = Pt(11)
chart.value_axis.visible = False
chart.value_axis.has_major_gridlines = False

model_row = lambda label, cutoff, point, ap: [label, cutoff, pct(point['precision']), pct(point['recall']), pct(point['f1']), pct(ap)]
forest_row = lambda key, label: model_row(label, '0.50', forests[key]['at_half'], forests[key]['average_precision'])
xgb_row = lambda c, label: model_row(label, f"{c['test']['operating_point']['threshold']:.2f}",
                                     c['test']['operating_point'], c['test']['average_precision'])
s = start(deck, 14, 'Model comparison on the same future period',
          f'{num(TEST_ROWS)} test transactions · {num(TEST_FRAUD)} labelled fraud cases · no balance inputs.',
          'Aadish hands over to Kruthik (40 seconds). Explain precision, recall and average precision. Forest rows use cutoff 0.50; '
          'XGBoost rows use each model\'s validation-selected cutoff, so compare models on average precision. '
          'Sources: cloud/cache/experiments.json and cloud/cache/history_benchmark.json.')
table(s, .72, 2.0, [4.7, 1.2, 1.5, 1.5, 1.5, 1.5], [
    ['Model', 'Cutoff', 'Precision', 'Recall', 'F1', 'Avg. precision'],
    forest_row('weighted', 'Random Forest, class-weighted'),
    forest_row('upsampling', 'Random Forest, random oversampling'),
    forest_row('smote', 'Random Forest, SMOTE-NC'),
    xgb_row(basic, 'XGBoost, three inputs'),
    xgb_row(activity, 'XGBoost + account activity'),
    xgb_row(best, 'XGBoost + recipient amount history'),
], row_h=.56, highlight=6)
text(s, .72, 6.15, 11.9, .7, f'Accuracy is misleading here: predicting every test transaction legitimate already scores {pct(all_legitimate)}.', 15, TEAL, True)


def matrix(slide, x, title, point, color):
    card(slide, x, 2.05, 5.8, 3.55)
    text(slide, x + .3, 2.2, 5.2, .4, title, 13, color, True)
    text(slide, x + .3, 2.65, 2.6, .7, pct(point['precision']), 32, NAVY, True, HEAD)
    text(slide, x + .3, 3.4, 2.6, .4, 'precision', 13, GREY)
    text(slide, x + 3.0, 2.65, 2.6, .7, pct(point['recall']), 32, NAVY, True, HEAD)
    text(slide, x + 3.0, 3.4, 2.6, .4, 'recall', 13, GREY)
    text(slide, x + .3, 4.0, 5.2, 1.4, [f"{num(point['tp'])} fraud caught · {num(point['fn'])} missed",
                                        f"{num(point['fp'])} false alarms · {num(point['tn'])} legitimate cleared"], 15)


s = start(deck, 15, 'Final model: two operating points', f'{MODEL} · average precision {pct(AP)} at every cutoff.',
          'Kruthik (45 seconds). Aadish moves the cutoff slider from the default to 0.50 and back. The default was chosen on '
          'validation data before the test period was scored. Other cutoffs shown on test data are exploratory examples. '
          'Source: cloud/cache/history_benchmark.json.')
matrix(s, .72, f'DEFAULT CUTOFF {100 * CUTOFF:.2f}/100 · chosen on validation', default, TEAL)
matrix(s, 6.82, 'CUTOFF 50/100 · fewer alerts', half, RED)
text(s, .72, 5.85, 11.9, .9, [
    f"Raising the cutoff removes {num(default['fp'] - half['fp'])} false alarms and misses {num(half['fn'] - default['fn'])} more fraud cases.",
    f'Accuracy is {pct(accuracy)}, close to the {pct(all_legitimate)} all-legitimate baseline, so we report precision and recall.'], 15)

smote, oversampled = forests['smote'], forests['upsampling']
s = start(deck, 16, 'Training-only sampling: what was measured', 'Three Random Forest baselines. Validation and test data are never resampled.',
          'Aadish opens Sampling results and invites Kruthik (60 seconds). Train steps up to 260, validation 261-323, test 324-743. '
          'All three forests share the same 160,000-row training sample. Sampling raised recall for SMOTE-NC but tripled false alarms. '
          'Source: cloud/cache/experiments.json.')
steps(s, [
    ('Class weights', ['Keep the 160,000 training rows (298 fraud).', 'Rare fraud rows get a larger weight.',
                       f"Recall {pct(forests['weighted']['at_half']['recall'])} · {num(forests['weighted']['at_half']['fp'])} false alarms."], NAVY),
    ('Random oversampling', ['Repeat fraud rows up to a 1:10 ratio.', '175,672 rows, 15,970 fraud.',
                             f"Recall {pct(oversampled['at_half']['recall'])} · {num(oversampled['at_half']['fp'])} false alarms."], TEAL),
    ('SMOTE-NC', ['Synthesize fraud rows; type and hour stay categorical.', '175,672 rows, 15,970 fraud.',
                  f"Recall {pct(smote['at_half']['recall'])} · {num(smote['at_half']['fp'])} false alarms."], RED),
], h=4.3)

s = start(deck, 18, 'Conclusion: better ranking, substantial missed fraud', 'What improved, what did not, and what the result does not show.',
          'Aadish (30 seconds). Summarize scope and limits. Results on one synthetic dataset do not establish real-world or '
          'pre-transfer performance. SHAP identifies model contributions, not factual causes.')
steps(s, [
    ('Ranking improved', [f"Average precision {pct(forests['weighted']['average_precision'])} → {pct(basic['test']['average_precision'])} → "
                          f"{pct(activity['test']['average_precision'])} → {pct(AP)}."], TEAL),
    ('Most fraud is still missed', [f"At the default cutoff, {num(default['tp'])} cases are caught and {num(default['fn'])} are missed."], RED),
    ('No shortcuts', ['Only strictly earlier hours feed history inputs.', 'No balances or same-hour events.'], NAVY),
    ('Limits', ['One synthetic dataset and one time split.', 'This does not establish real-bank performance.'], NAVY),
])

by_half = lambda c: [f"{100 * v:.2f}%" for v in c['validation_ap_by_half']]
rows = [['Candidate', 'Validation AP, window 1', 'Validation AP, window 2', 'Lower of the two']]
for candidate in history['candidates']:
    first, second = by_half(candidate)
    rows.append([candidate['label'], first, second, f"{100 * min(candidate['validation_ap_by_half']):.2f}%"])
s = start(deck, 24, 'How the final model was selected', 'Selection uses validation data only. The test period is scored once, afterwards.',
          'Appendix. Use if asked how the model was chosen. Each candidate is trained on steps up to 260 '
          f"({num(history['train_rows'])} rows, {num(history['train_fraud'])} fraud). The winner has the highest lower-window "
          'average precision, which favours a model that is stable across both halves of validation. '
          'The review cutoff then maximizes F1 on the complete validation period.')
table(s, .72, 2.0, [5.6, 2.1, 2.1, 2.1], rows, row_h=.56, size=13,
      highlight=1 + [c['key'] for c in history['candidates']].index(history['best']))
text(s, .72, 5.6, 11.9, 1.2, [
    f"Then the cutoff is set to {100 * CUTOFF:.2f}/100 by maximizing F1 on validation.",
    f'On the test period: {headline}.'], 15)

# Retained slides: keep page numbers and model wording current.
for i, slide in enumerate(deck.slides):
    for shape in slide.shapes:
        if not shape.has_text_frame:
            continue
        if shape.text.strip() == f'{i + 1} / 23':
            shape.text_frame.paragraphs[0].runs[0].text = f'{i + 1} / {TOTAL}'
        for paragraph in shape.text_frame.paragraphs:
            for run in paragraph.runs:
                run.text = run.text.replace('TreeSHAP on trained forests', 'TreeSHAP on the trained tree models')

deck.save(OUT / 'VDUI_FraudLens_Final_Presentation.pptx')
shutil.copy2(OUT / 'VDUI_FraudLens_Final_Presentation.pptx', ROOT / 'cloud/source/VDUI_Fraud_Final_Deck.pptx')

for name, keep in [('Aadish', [6, 23]), ('Aditya', [9, 10]), ('Kruthik', [13, 15]), ('Sharath', [11, 12])]:
    extract = Presentation(OUT / 'VDUI_FraudLens_Final_Presentation.pptx')
    ids = extract.slides._sldIdLst
    for index in reversed(range(len(extract.slides))):
        if index not in keep:
            extract.part.drop_rel(ids[index].rId)
            ids.remove(ids[index])
    extract.save(OUT / f'{name}_2_Slides_Corrected.pptx')

styles = getSampleStyleSheet()


def pdf(path, sections):
    content = []
    for title, paragraphs in sections:
        if content:
            content.append(PageBreak())
        content += [Paragraph(title, styles['Title']), Spacer(1, 20)]
        for paragraph in paragraphs:
            content += [Paragraph(paragraph, styles['BodyText']), Spacer(1, 14)]
    SimpleDocTemplate(str(path), leftMargin=45, rightMargin=45, topMargin=45, bottomMargin=45).build(content)


counts = (f"{num(default['tp'])} fraud cases caught, {num(default['fn'])} missed and {num(default['fp'])} false alarms")
pdf(OUT / 'VDUI_Demo_Script.pdf', [
    ('Aadish: frame the investigation (2 minutes)', [
        'Open Overview. Say: We study synthetic PaySim transactions. There are 6,362,620 transactions and 8,213 labelled fraud cases. Full-data prevalence is 0.129%.',
        'Filter to TRANSFER, explain linked views, then reset. Explain browser to FastAPI to cached analytics or Neon review notes. Health checks report service status, not model quality.',
        'Handover: Aditya will explain the observed patterns and visual choices.']),
    ('Aditya and Kruthik: evidence and evaluation (3 minutes)', [
        'Aditya: show the timeline and transaction-type view. Explain position, length, consistent colours and simulated time. Amounts are unspecified PaySim units. Descriptive correlations are not causal explanations.',
        f"Kruthik: show the default model's results. At the default cutoff of {100 * CUTOFF:.2f}/100: {counts}. That is {headline}.",
        f"Move the cutoff to 50/100: precision rises to {pct(half['precision'])} and recall falls to {pct(half['recall'])}. Explain the review-workload trade-off.",
        f"Show Sampling results. SMOTE-NC reaches recall {pct(smote['at_half']['recall'])} but precision {pct(smote['at_half']['precision'])}, with {num(smote['at_half']['fp'])} false alarms. More detections can mean much more review work."]),
    ('Sharath: explanations and limits (2 minutes)', [
        'In Explain predictions, compare a correctly flagged fraud with a false alarm. Read the model score, the cutoff and the known label.',
        f'Explain the {N_FEATURES} inputs: type, amount, hour, earlier account activity and recipient amount ratios. The SHAP reference plus positive and negative contributions reconstructs the output.',
        'Show a missed fraud as well. A faithful explanation can explain a wrong prediction. Global importance describes an aggregate of model behaviour.',
        'Return to Aadish: show Project details and actual reviewer evidence. End with health monitoring and the limitations of one synthetic dataset.']),
    ('Questions to expect', [
        'Why did scores drop from 99%? We removed simulator balance shortcuts. The earlier and current runs also differ in training setup, so this is not a controlled feature ablation.',
        f"Are these scores valid? Yes. Saved predictions and counts were re-checked. Average precision is {pct(AP)} against a test fraud prevalence of {pct(TEST_FRAUD / TEST_ROWS)}.",
        f"What improved it? Activity from strictly earlier hours, then recipient amount history. Average precision went from {pct(forests['weighted']['average_precision'])} (weighted forest) to {pct(basic['test']['average_precision'])}, {pct(activity['test']['average_precision'])} and {pct(AP)}.",
        f"Why is recall low? Type, amount, hour and earlier activity carry limited signal without balances. We report the full trade-off instead of a single headline number.",
        f'Why is accuracy high? Only {pct(TEST_FRAUD / TEST_ROWS)} of the test set is fraud. Predicting every case legitimate already reaches {pct(all_legitimate)} accuracy.',
        'Can you alter synthetic data? A separate simulation experiment is valid if disclosed. Changing this benchmark to obtain attractive scores would invalidate comparison.'])])

benchmark = f'''# Final model: {MODEL}

Schema `{SCHEMA}`, {N_FEATURES} inputs: transaction type, amount, simulated hour, 20 account-activity counts and recency values, and 3 recipient amount ratios. Each historical input uses only hours strictly earlier than the scoring hour. No balances, raw account IDs, same-hour events or fraud flags are inputs.

Test period: {num(TEST_ROWS)} rows, {num(TEST_FRAUD)} fraud. Training {num(history['train_rows'])} rows; validation {num(history['validation_rows'])} rows.

| Cutoff | Precision | Recall | F1 | TP | FP | FN | TN |
|---|---:|---:|---:|---:|---:|---:|---:|
| {CUTOFF:.4f} (validation-selected) | {pct(default['precision'])} | {pct(default['recall'])} | {pct(default['f1'])} | {num(default['tp'])} | {num(default['fp'])} | {num(default['fn'])} | {num(default['tn'])} |
| 0.5000 | {pct(half['precision'])} | {pct(half['recall'])} | {pct(half['f1'])} | {num(half['tp'])} | {num(half['fp'])} | {num(half['fn'])} | {num(half['tn'])} |

Average precision {pct(AP)}; ROC-AUC {pct(best['test']['roc_auc'])}. Accuracy at the default cutoff {pct(accuracy)}; all-legitimate baseline {pct(all_legitimate)}.

Average precision of earlier models on the same test period: class-weighted Random Forest {pct(forests['weighted']['average_precision'])}; XGBoost with three inputs {pct(basic['test']['average_precision'])}; XGBoost with account activity {pct(activity['test']['average_precision'])}.

Source: `cloud/cache/history_benchmark.json` and `cloud/cache/experiments.json`.
'''
(ROOT / 'docs/MODEL_BENCHMARK.md').write_text(benchmark, encoding='utf-8')
shutil.copy2(ROOT / 'docs/MODEL_BENCHMARK.md', OUT / 'MODEL_BENCHMARK.md')
pdf(OUT / 'Model_Benchmark_Explained.pdf', [('Final model benchmark', [
    f'All labels and test transactions are unchanged. The final model is {MODEL} ({SCHEMA}), with {N_FEATURES} inputs and no balance fields.',
    f"Candidates were trained on {num(history['train_rows'])} earlier rows and compared on two validation windows. The winner has the highest lower-window average precision.",
    f"Cutoff {CUTOFF:.4f} was selected on validation. Test counts: TP {num(default['tp'])}; FP {num(default['fp'])}; FN {num(default['fn'])}; TN {num(default['tn'])}.",
    f'On the test period: {headline}.',
    f"At cutoff 0.50: precision {pct(half['precision'])}, recall {pct(half['recall'])}.",
    f'Accuracy {pct(accuracy)}; all-legitimate baseline {pct(all_legitimate)}. Test fraud prevalence {pct(TEST_FRAUD / TEST_ROWS)}.',
    'The three Random Forest sampling models remain as comparative baselines.'])])
(OUT / 'README.md').write_text(f'''# Submission bundle

- `VDUI_FraudLens_Final_Presentation.pptx`: final deck ({TOTAL} slides). Member extracts are the four `*_2_Slides_Corrected.pptx` files.
- `VDUI_Demo_Script.pdf`: who says what in the live demo.
- `Model_Benchmark_Explained.pdf` and `MODEL_BENCHMARK.md`: the final model's measured results.
- `paper/`: IEEE draft (`main.tex`, `references.bib`, compiled `main.pdf`).

The application defaults to {MODEL} ({SCHEMA}). Every model number in this folder is read from
`cloud/cache/history_benchmark.json` and `cloud/cache/experiments.json`; data labels were not changed.
Rebuild with `python build_corrected_deliverables.py` and `python build_corrected_paper.py`.
Older copies in Downloads should not be submitted as current results.
''', encoding='utf-8')
print('Built deck, member extracts, demo script and benchmark handout in', OUT)
