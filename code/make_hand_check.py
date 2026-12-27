"""
Added in v1.22, extended in v1.23: builds docs/hand_check_v1.29.xlsx, a workbook in which a co-author repeats the key steps of the paper by hand,
starting from the raw price file, with ordinary spreadsheet formulas. After v1.29 the section numbers follow that draft, every input names its row
in the file, and the policy rate is read from the stored file: no new price or bank file may be downloaded before the prices of January 2027 are out
(OSF registrations of December 2026). The nine checks and their numbers are those of docs/hand_check_v1.23.xlsx.

Yellow cells are for the co-author. Until a yellow cell is filled the sheet calculates with the paper's own input, and the check
says "to do". The paper's values are written next to each result, so the sheet says OK or DIFFERENT by itself.
Sheets: the two-point example of Section 5.4; the two decisions of Section 6.3 (Multan 2024 and 2025); one decision in which both
kinds of advice agree (Karachi 2022); the value of one later month under the full distribution; the season table behind H1 and the
direct comparison; the shortfalls behind Section S36; the two sales of 2025 that carry most of the direct comparison, and the one
shortfall that both descriptions of risk avoid under every version of the safety-first rule (v1.23).
Usage: python code/make_hand_check.py [output file]
"""
import csv
import gzip
import json
import sys

import numpy as np
from openpyxl import Workbook
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

import second_chain as SC
from paths import COMPILED, RESULTS

OUT = sys.argv[1] if len(sys.argv) > 1 else RESULTS + '../docs/hand_check_v1.29.xlsx'
F = 'Arial'
YEL, HEAD, LIGHT = PatternFill('solid', fgColor='FFFF99'), PatternFill('solid', fgColor='D9E1EC'), PatternFill('solid', fgColor='F3F5F8')
THIN = Side(style='thin', color='BFC5CE'); BOX = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
RAW = 'wfp_food_prices_pak.csv'                       # data/raw in the repository; next to the workbook in the folder for the co-author
ROWS = list(csv.reader(open(RESULTS + '../data/raw/' + RAW, encoding='utf-8')))
# Policy_Rate.csv is the State Bank's file with the checksum in data/README.md (not in the repository). It lists the months of each decision, as fractions.
RATE = {2022: 'Policy_Rate.csv, row 38 (May 2022)', 2024: 'Policy_Rate.csv, row 23 (April 2024; the next change came in June 2024)', 2025: 'Policy_Rate.csv, row 15 (May 2025)'}


def find(market, ym):
    """The row of a price in the raw file, as a spreadsheet program numbers it, and what to do with it."""
    hit = [i for i, q in enumerate(ROWS, 1) if q[0] == f'{ym}-15' and q[3] == market and q[8] == 'Wheat' and q[10] == 'KG' and q[12] == 'Retail']; assert len(hit) == 1
    return f'{RAW}, row {hit[0]}: market {market}, commodity Wheat, unit KG, Retail, date {ym}-15. Multiply the price by 40.'


line = lambda name, start: [i for i, q in enumerate(open(COMPILED + name, encoding='utf-8'), 1) if q.startswith(start)][0]      # row of a compiled file
policy_rate = lambda season: f'{RATE[season]}. The file gives fractions: type 0.05 as 5.'
wb = Workbook()


def sheet(name, title, widths):
    ws = wb.create_sheet(name); ws.sheet_view.showGridLines = False
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    ws['A1'] = title; ws['A1'].font = Font(name=F, size=14, bold=True, color='1F3552'); ws.row_dimensions[1].height = 24
    ws.page_setup.orientation = 'landscape'; ws.page_setup.fitToWidth = 1; ws.page_setup.fitToHeight = 0; ws.sheet_properties.pageSetUpPr.fitToPage = True
    return ws


def text(ws, cell, s, span=None, bold=False, height=None, italic=False):
    ws[cell] = s; ws[cell].font = Font(name=F, size=10, bold=bold, italic=italic); ws[cell].alignment = Alignment(wrap_text=True, vertical='top')
    if span:
        ws.merge_cells(f'{cell}:{span}')
    if height:
        ws.row_dimensions[ws[cell].row].height = height


def put(ws, cell, v, kind='formula', fmt=None, center=False):
    """kind: paper (blue, taken from the paper or its result files), you (yellow, to type), formula (black), label, head."""
    c = ws[cell]; c.value = v; c.border = BOX
    c.font = Font(name=F, size=10, bold=kind == 'head', color={'paper': '0000FF'}.get(kind, '000000'))
    c.alignment = Alignment(wrap_text=True, vertical='center', horizontal='center' if (center or kind == 'head') else None)
    if kind == 'you':
        c.fill = YEL
    if kind == 'head':
        c.fill = HEAD
    if fmt:
        c.number_format = fmt


def heads(ws, row, names, col=1):
    for i, n in enumerate(names):
        put(ws, f'{get_column_letter(col + i)}{row}', n, 'head')


def flag(ws, rng):
    ws.conditional_formatting.add(rng, FormulaRule(formula=[f'{rng.split(":")[0]}="OK"'], font=Font(name=F, color='1B7A3D', bold=True)))
    ws.conditional_formatting.add(rng, FormulaRule(formula=[f'{rng.split(":")[0]}="DIFFERENT"'], font=Font(name=F, color='C00000', bold=True)))


RS, RS1, PT, PCT1 = '#,##0.0', '#,##0.0;-#,##0.0', '+0.00;-0.00;0.00', '0.00'
N = json.load(open(RESULTS + 'paper_numbers.json')); WD = {c['season']: c for c in N['worked_decisions']}
MON = ['May', 'June', 'July', 'August', 'September', 'October', 'November', 'December', 'January']
RESULT = {}                                            # sheet name -> cell with its overall result


def inputs(ws, top, items):
    """Rows of raw inputs: label, where to find it, your value (yellow), the paper's value (blue), the value used, match."""
    heads(ws, top, ['Input', 'Where to find it', 'Your value', 'Paper', 'Value used', 'Match'])
    for i, (lab, where, paper, fmt, tol) in enumerate(items, top + 1):
        put(ws, f'A{i}', lab, 'label'); put(ws, f'B{i}', where, 'label'); put(ws, f'C{i}', None, 'you', fmt); put(ws, f'D{i}', paper, 'paper', fmt)
        put(ws, f'E{i}', f'=IF(ISNUMBER(C{i}),C{i},D{i})', 'formula', fmt); put(ws, f'F{i}', f'=IF(ISNUMBER(C{i}),IF(ABS(C{i}-D{i})<={tol},"OK","DIFFERENT"),"to do")', 'formula', center=True)
        ws.row_dimensions[i].height = 40
    flag(ws, f'F{top + 1}:F{top + len(items)}')
    return top + 1, top + len(items)


def decision(name, title, story, market, season, k0, later, followed, tail):
    """One decision month: sell now or wait, by the median and by the distribution; then what followed."""
    ws = sheet(name, title, [30, 40, 15, 15, 17, 15, 17]); text(ws, 'A2', story, 'G2', height=62)
    may, now = SC.month(f'{season}-05'), SC.month(f'{season}-05') + k0; ym = lambda t: f'{t // 12}-{t % 12 + 1:02d}'
    where = lambda t: find(market, ym(t))
    items = [(f'Price in May {season} (Rs per 40 kg)', where(may), round(SC.price[(market, may)], 4), RS, 0.05)]
    if k0:
        items.append((f'Price in {MON[k0]} {season} (Rs per 40 kg)', where(now), round(SC.price[(market, now)], 4), RS, 0.05))
    items.append((f'Policy rate in May {season} (percent a year)', policy_rate(season), round(100 * SC.policy[may], 4), PCT1, 0.005))
    if followed:
        items.append((f'Price in {MON[followed]} {season + 1 if followed == 8 else season} (Rs per 40 kg)', where(may + followed), round(SC.price[(market, may + followed)], 4), RS, 0.05))
    a, z = inputs(ws, 4, items); pmay = f'$E${a}'; pnow = f'$E${a + 1}' if k0 else pmay; rate = f'$E${a + (2 if k0 else 1)}'; pend = f'$E${z}'
    r = z + 2; text(ws, f'A{r}', 'Fixed settings of the paper', f'B{r}', bold=True)
    for i, (lab, v, fmt) in enumerate((('Credit spread over the policy rate (points)', 5, '0.0'), ('Loss in store per month', 0.003, '0.0%'), ('Storage fee per month, share of the May price', 0.003, '0.0%')), r + 1):
        put(ws, f'A{i}', lab, 'label'); put(ws, f'B{i}', v, 'paper', fmt)
    sp, lo, fe = f'$B${r + 1}', f'$B${r + 2}', f'$B${r + 3}'
    text(ws, f'C{r + 1}', 'Net value of a sale k months after May  =  [ price × (1 − loss)^k  −  fee × k × May price ] / (1 + r)^(k/12),  with r = policy rate + credit spread.', f'G{r + 3}')
    net = lambda price, k: f'=({price}*(1-{lo})^{k}-{fe}*{k}*{pmay})/(1+({rate}+{sp})/100)^({k}/12)'
    t = r + 5; text(ws, f'A{t}', f'The decision at the end of {MON[k0]} {season}', f'G{t}', bold=True)
    heads(ws, t + 1, ['Option', 'Price used', 'Months after May (k)', 'Price (Rs per 40 kg)', 'Net value by the median (you)', 'Net value by the median (paper)', 'Net value by the distribution (paper)'])
    ws.row_dimensions[t + 1].height = 42
    v_now = float(SC.net(SC.price[(market, now)] / SC.price[(market, may)], k0, SC.policy[may] + 0.05)) * SC.price[(market, may)]
    rows = [(f'Sell in {MON[k0]}', 'the price of that month', k0, None, v_now, None)] + [(f'Wait until {MON[k0 + i + 1]}', 'median forecast made at this time', k0 + i + 1, m, vm, vd) for i, (m, vm, vd) in enumerate(later)]
    for i, (lab, src, k, price, vm, vd) in enumerate(rows, t + 2):
        put(ws, f'A{i}', lab, 'label'); put(ws, f'B{i}', src, 'label'); put(ws, f'C{i}', k, 'paper', '0', True)
        put(ws, f'D{i}', f'={pnow}' if price is None else round(price, 3), 'formula' if price is None else 'paper', RS)
        put(ws, f'E{i}', net(f'D{i}', f'C{i}'), 'formula', RS); put(ws, f'F{i}', round(vm, 3), 'paper', RS)
        put(ws, f'G{i}', f'=E{i}' if vd is None else round(vd, 3), 'formula' if vd is None else 'paper', RS)
    i0, i1, i2 = t + 2, t + 3, t + 1 + len(rows)
    c = i2 + 2; heads(ws, c, ['Conclusion', '', 'You', 'Paper', 'Match'])
    says = lambda col: f'=IF(MAX({col}{i1}:{col}{i2})>{col}{i0},"wait","sell")'
    paper_says = lambda j: 'wait' if max(x[j] for x in later) > v_now else 'sell'
    lines = [('The median forecast says', says('E'), paper_says(1), None), ('The full distribution says', says('G'), paper_says(2), None),
             ('Largest difference between your net values and the paper’s (Rs)', f'=SUMPRODUCT(MAX(ABS(E{i0}:E{i2}-F{i0}:F{i2})))', 0, 0.1)]
    if followed:
        v_end = float(SC.net(SC.price[(market, may + followed)] / SC.price[(market, may)], followed, SC.policy[may] + 0.05)) * SC.price[(market, may)]
        lines += [(f'The farmer who waited sold in {MON[followed]}: net value (Rs)', net(pend, followed), round(v_end, 3), 0.1), (tail, f'=E{i0}-C{c + 4}', round(v_now - v_end, 3), 0.1)]
    for i, (lab, f_, paper, tol) in enumerate(lines, c + 1):
        put(ws, f'A{i}', lab, 'label'); ws.merge_cells(f'A{i}:B{i}'); put(ws, f'C{i}', f_, 'formula', RS1 if tol else None, True); put(ws, f'D{i}', paper, 'paper', RS1 if tol else None, True)
        put(ws, f'E{i}', f'=IF(COUNTIF($F${a}:$F${z},"to do")>0,"to do",IF({f"ABS(C{i}-D{i})<={tol}" if tol else f"C{i}=D{i}"},"OK","DIFFERENT"))', 'formula', center=True); ws.row_dimensions[i].height = 28
    last = c + len(lines); flag(ws, f'E{c + 1}:E{last}')
    RESULT[name] = f"=IF(COUNTIF('{name}'!F{a}:F{z},\"to do\")+COUNTIF('{name}'!E{c + 1}:E{last},\"to do\")>0,\"to do\",IF(COUNTIF('{name}'!F{a}:F{z},\"DIFFERENT\")+COUNTIF('{name}'!E{c + 1}:E{last},\"DIFFERENT\")>0,\"DIFFERENT\",\"OK\"))"


# ---- 1 the two-point example
ws = sheet('1 Two-point example', 'A forecast with two outcomes (Section 5.4)', [54, 16, 16, 14])
text(ws, 'A2', 'Selling now is worth 1.00. Waiting brings 0.80 with a chance of 60 percent and 2.00 otherwise. Risk aversion is γ = 2, so the certainty equivalent of waiting is 1 / (0.60/0.80 + 0.40/2.00). Work it out with a calculator and type your answers.', 'D2', height=48)
heads(ws, 4, ['Question', 'Your answer', 'Paper', 'Match'])
qs = [('Median payoff of waiting', 0.80, '0.00', 0.005), ('Certainty equivalent of waiting (two decimals or more)', 1 / (0.6 / 0.8 + 0.4 / 2.0), '0.0000', 0.005), ('What does the median say: sell or wait?', 'sell', None, None), ('What does the distribution say: sell or wait?', 'wait', None, None)]
for i, (q, p, fmt, tol) in enumerate(qs, 5):
    put(ws, f'A{i}', q, 'label'); put(ws, f'B{i}', None, 'you', fmt, True); put(ws, f'C{i}', p if isinstance(p, str) else f'={"0.8" if i == 5 else "1/(0.6/0.8+0.4/2)"}', 'paper', fmt, True)
    put(ws, f'D{i}', f'=IF(ISBLANK(B{i}),"to do",IF({f"ABS(B{i}-C{i})<={tol}" if tol else f"LOWER(TRIM(B{i}))=C{i}"},"OK","DIFFERENT"))', 'formula', center=True)
flag(ws, 'D5:D8'); RESULT['1 Two-point example'] = "=IF(COUNTIF('1 Two-point example'!D5:D8,\"to do\")>0,\"to do\",IF(COUNTIF('1 Two-point example'!D5:D8,\"DIFFERENT\")>0,\"DIFFERENT\",\"OK\"))"

# ---- 2-4 three decisions
for nm, s, k0, end, story, tail in (
        ('2 Multan 2024', 2024, 2, 8, 'The two kinds of advice split at the end of July 2024: the median waited, the distribution sold. Prices then fell. Type the raw prices and the policy rate in the yellow cells; the sheet does the rest.', 'Gain of the early sale, distribution minus median (Rs)'),
        ('3 Multan 2025', 2025, 0, 6, 'The same split in May 2025, but this time prices rose. The median waited and, with new forecasts every month, sold in November.', 'Loss of the early sale, distribution minus median (Rs)')):
    decision(nm, f'Multan, {s} harvest: advice that split (Section 6.3)', story, 'Multan', s, k0, [(q['median_price'], q['median_value'], q['distribution_value']) for q in WD[s]['later']], end, tail)
kt = SC.month('2022-10'); pk = SC.price[('Karachi', kt)]; pm = SC.price[('Karachi', SC.month('2022-05'))]; rk = SC.policy[SC.month('2022-05')] + 0.05; lat = []
for j in (6, 7, 8):
    md = pk * float(SC.ratios('median', 'Karachi', kt, j - 5)[0]); lat.append((md, float(SC.net(md / pm, j, rk)) * pm, pm / float(np.mean(1 / SC.net(pk / pm * SC.ratios('recal', 'Karachi', kt, j - 5), j, rk)))))
decision('4 Karachi 2022', 'Karachi, 2022 harvest: advice that agreed', 'A decision in which both kinds of advice did the same thing: both had waited until October 2022 and both sold then.', 'Karachi', 2022, 5, lat, None, None)

# ---- 5 the value of one later month under the distribution
nm = '5 Full distribution'; ws = sheet(nm, 'The value of waiting until August 2024 in Multan, under the full distribution', [12, 14, 14, 14, 14, 14, 4, 34, 16])
text(ws, 'A2', 'The 19 quantiles are the recalibrated ensemble’s forecast of the log price change from July to August 2024. They are turned into 100 equally likely outcomes with straight lines. The certainty equivalent for γ = 2 is one over the average of 1/V. Sheet 2 uses the result.', 'I2', height=48)
q19 = None
with gzip.open(RESULTS + 'decision_quantiles.csv.gz', 'rt') as f:
    for r in csv.DictReader(f):
        if r['model'] == 'ens+R' and r['unique_id'] == 'wfp_wheat_Multan' and r['o'] == '2024-07' and r['h'] == '1':
            q19 = [float(r[f'q{p:.2f}']) for p in SC.LEVELS]
heads(ws, 4, ['Outcome', 'Level', 'Log change', 'Price / May price', 'Net payoff V', '1 / V']); heads(ws, 4, ['Level of the quantile', 'Quantile (paper)'], 8)
for i, (p, q) in enumerate(zip(SC.LEVELS, q19), 5):
    put(ws, f'H{i}', p, 'paper', '0.00', True); put(ws, f'I{i}', q, 'paper', '0.00000')
pars = [('Price in July / price in May', "='2 Multan 2024'!E6/'2 Multan 2024'!E5", '0.0000'), ('Interest rate a year', "=('2 Multan 2024'!E7+5)/100", '0.0%'), ('Months after May', 3, '0')]
for i, (lab, v, fmt) in enumerate(pars, 26):
    put(ws, f'H{i}', lab, 'label'); put(ws, f'I{i}', v, 'formula' if isinstance(v, str) else 'paper', fmt)
for n in range(1, 101):
    i = 4 + n; put(ws, f'A{i}', n, 'label', '0', True); put(ws, f'B{i}', f'=(A{i}-0.5)/100', 'formula', '0.000')
    j = f'MAX(1,MIN(18,INT((B{i}-0.05)/0.05+0.000001)+1))'
    put(ws, f'C{i}', f'=INDEX($I$5:$I$23,{j})+(B{i}-INDEX($H$5:$H$23,{j}))*(INDEX($I$5:$I$23,{j}+1)-INDEX($I$5:$I$23,{j}))/0.05', 'formula', '0.0000')
    put(ws, f'D{i}', f'=$I$26*EXP(C{i})', 'formula', '0.0000'); put(ws, f'E{i}', f'=(D{i}*0.997^$I$28-0.003*$I$28)/(1+$I$27)^($I$28/12)', 'formula', '0.0000'); put(ws, f'F{i}', f'=1/E{i}', 'formula', '0.0000')
put(ws, 'H31', 'Certainty equivalent (share of the May price)', 'label'); put(ws, 'I31', '=1/AVERAGE(F5:F104)', 'formula', '0.0000')
put(ws, 'H32', 'In rupees per 40 kg', 'label'); put(ws, 'I32', "=I31*'2 Multan 2024'!E5", 'formula', RS); put(ws, 'H33', 'Paper', 'label'); put(ws, 'I33', round(WD[2024]['later'][0]['distribution_value'], 3), 'paper', RS)
put(ws, 'H34', 'Type “yes” after you have followed one row by hand', 'label'); put(ws, 'I34', None, 'you', None, True)
put(ws, 'H35', 'Match', 'label'); put(ws, 'I35', '=IF(LOWER(TRIM(I34))<>"yes","to do",IF(ABS(I32-I33)<=0.1,"OK","DIFFERENT"))', 'formula', center=True); flag(ws, 'I35:I35'); ws.freeze_panes = 'A5'
for i in (31, 34):
    ws.row_dimensions[i].height = 28
RESULT[nm] = f"='{nm}'!I35"

# ---- 6 the season table
nm = '6 Season table'; ws = sheet(nm, 'From 60 sales to the two main estimates (Tables 3 and 4)', [12, 9, 13, 13, 13, 3, 10, 13, 13, 13, 15, 15, 3, 9, 9, 9, 9, 9, 11])
text(ws, 'A2', 'Columns A–E: the value of each sale (1 = selling in May), by the median, the distribution and the recent errors (paper’s result files). Columns G–L average them by season and take differences in points. Average the 2024 values with a calculator and type your three answers in the yellow cells.', 'S2', height=48)
rows_ = {(r['way'], r['unique_id'].replace('wfp_wheat_', ''), int(r['season'])): float(r['V_B']) for r in SC.rows(RESULTS + 'risk_information_rows.csv.gz')}
cells = [(m, s) for s in range(2013, 2026) for m in SC.MARKETS if ('median', m, s) in rows_]; heads(ws, 4, ['Market', 'Season', 'Median', 'Distribution', 'Recent errors'])
for i, (m, s) in enumerate(cells, 5):
    put(ws, f'A{i}', m, 'label'); put(ws, f'B{i}', s, 'label', '0', True)
    for col, w in zip('CDE', ('median', 'recal', 'pr36')):
        put(ws, f'{col}{i}', rows_[(w, m, s)], 'paper', '0.0000')
end = 4 + len(cells); heads(ws, 4, ['Season', 'Median', 'Distribution', 'Recent errors', 'Distribution − median (points)', 'Recent errors − distribution (points)'], 7); ws.row_dimensions[4].height = 44
for i, s in enumerate(range(2013, 2026), 5):
    put(ws, f'G{i}', s, 'label', '0', True)
    for col, src in zip('HIJ', 'CDE'):
        put(ws, f'{col}{i}', f'=AVERAGEIFS(${src}$5:${src}${end},$B$5:$B${end},$G{i})', 'formula', '0.0000')
    put(ws, f'K{i}', f'=ROUND(100*(I{i}-H{i}),6)', 'formula', PT); put(ws, f'L{i}', f'=ROUND(100*(J{i}-I{i}),6)', 'formula', PT)
P36 = N['risk_pair']['pr36 - recal']['mean']; H1 = json.load(open(RESULTS + 'second_chain.json'))['contrasts']['recal - median']
put(ws, 'G18', 'Mean', 'head'); put(ws, 'G19', 'Paper', 'head'); put(ws, 'G20', 'Up / down', 'head')
for col, p, u, d in (('K', H1['mean'], H1['seasons_up'], H1['seasons_down']), ('L', P36['mean'], P36['positive'], P36['negative'])):
    put(ws, f'{col}18', f'=AVERAGE({col}5:{col}17)', 'formula', PT); put(ws, f'{col}19', round(p, 4), 'paper', PT); put(ws, f'{col}20', f'=COUNTIF({col}5:{col}17,">0")&" / "&COUNTIF({col}5:{col}17,"<0")&" (paper {u} / {d})"', 'formula', center=True)
ws.row_dimensions[20].height = 30
heads(ws, 22, ['2024 by hand', 'Your average', 'From column', 'Match'], 7)
for i, (lab, c_) in enumerate((('Median', 'H16'), ('Distribution', 'I16'), ('Difference, points', 'K16')), 23):
    put(ws, f'G{i}', lab, 'label'); put(ws, f'H{i}', None, 'you', '0.0000'); put(ws, f'I{i}', f'={c_}', 'formula', '0.0000'); put(ws, f'J{i}', f'=IF(ISNUMBER(H{i}),IF(ABS(H{i}-I{i})<={"0.05" if "points" in lab else "0.0006"},"OK","DIFFERENT"),"to do")', 'formula', center=True); ws.row_dimensions[i].height = 26
put(ws, 'G27', 'Both means equal the paper’s', 'label'); ws.merge_cells('G27:I27'); put(ws, 'J27', '=IF(AND(ABS(K18-K19)<0.005,ABS(L18-L19)<0.005),"OK","DIFFERENT")', 'formula', center=True)
flag(ws, 'J23:J27')
text(ws, 'G29', 'The sign-flip test of H1. Only five seasons differ from zero. The table on the right changes their signs in all 32 ways. The p-value is the share of ways whose sum is at least the observed sum.', 'L32')
heads(ws, 4, ['2020', '2022', '2023', '2024', '2025', 'Sum'], 14); five = [12, 14, 15, 16, 17]
for n in range(32):
    i = 5 + n
    for b in range(5):
        put(ws, f'{"NOPQR"[b]}{i}', f'={"-" if (n >> (4 - b)) & 1 else ""}$K${five[b]}', 'formula', PT)
    put(ws, f'S{i}', f'=SUM(N{i}:R{i})', 'formula', PT)
put(ws, 'G34', 'p-value (one-sided)', 'label'); ws.merge_cells('G34:I34'); put(ws, 'J34', '=COUNTIF(S5:S36,">="&(S5-0.000001))/32', 'formula', '0.000'); put(ws, 'K34', 0.625, 'paper', '0.000'); put(ws, 'L34', '=IF(ABS(J34-K34)<0.0005,"OK","DIFFERENT")', 'formula', center=True); flag(ws, 'L34:L34'); ws.freeze_panes = 'A5'
RESULT[nm] = f"=IF(COUNTIF('{nm}'!J23:J25,\"to do\")>0,\"to do\",IF(COUNTIF('{nm}'!J23:J27,\"DIFFERENT\")+COUNTIF('{nm}'!L34,\"DIFFERENT\")>0,\"DIFFERENT\",\"OK\"))"

# ---- 7 the shortfall behind the price guarantee
nm = '7 Price guarantee'; ws = sheet(nm, 'What a guarantee at the support price would have paid (Section S36, Table S49)', [12, 11, 16, 16, 14, 16, 18, 16, 14])
text(ws, 'A2', 'Hypothetical shortfall = support price − May price, if positive; otherwise zero. Punjab did not buy in 2024, so nobody received it. Type the two May 2024 prices from the raw file and the 2024 support price from support_prices.csv, row ' + str(line('support_prices.csv', '2024,')) + ', column support_price_rs40. The rows of the two prices in wfp_food_prices_pak.csv: Lahore ' + find('Lahore', '2024-05').split('row ')[1].split(':')[0] + ', Multan ' + find('Multan', '2024-05').split('row ')[1].split(':')[0] + ' (multiply by 40).', 'I2', height=48)
heads(ws, 4, ['City', 'Harvest', 'Support price (Rs per 40 kg)', 'May price: your value', 'May price: paper', 'May price used', 'Shortfall (Rs per 40 kg)', 'Shortfall squared', 'Match']); ws.row_dimensions[4].height = 42
sup = {int(r['harvest_year']): float(r['support_price_rs40']) for r in SC.rows(COMPILED + 'support_prices.csv') if r['support_price_rs40']}
i = 5; first = i
for s in [y for y in range(2013, 2027) if y in sup]:
    for m in ('Lahore', 'Multan'):
        hot = s == 2024
        put(ws, f'A{i}', m, 'label'); put(ws, f'B{i}', s, 'label', '0', True); put(ws, f'C{i}', '=$C$35' if hot else sup[s], 'formula' if hot else 'paper', RS); put(ws, f'D{i}', None, 'you' if hot else 'label', RS)
        put(ws, f'E{i}', round(SC.price[(m, SC.month(f'{s}-05'))], 4), 'paper', RS); put(ws, f'F{i}', f'=IF(ISNUMBER(D{i}),D{i},E{i})', 'formula', RS); put(ws, f'G{i}', f'=MAX(C{i}-F{i},0)', 'formula', RS); put(ws, f'H{i}', f'=G{i}^2', 'formula', '#,##0')
        put(ws, f'I{i}', f'=IF(ISNUMBER(D{i}),IF(ABS(D{i}-E{i})<=0.05,"OK","DIFFERENT"),"to do")' if hot else None, 'formula', center=True); i += 1
last = i - 1; assert last - first + 1 == 26 and last <= 31
G = N['guarantee_diagnostics']['final|aug']['zero']
put(ws, 'A33', 'Your value of the 2024 support price', 'label'); ws.merge_cells('A33:B33'); put(ws, 'C33', None, 'you', RS); put(ws, 'A34', 'Paper', 'label'); ws.merge_cells('A34:B34'); put(ws, 'C34', sup[2024], 'paper', RS)
put(ws, 'A35', 'Value used', 'label'); ws.merge_cells('A35:B35'); put(ws, 'C35', '=IF(ISNUMBER(C33),C33,C34)', 'formula', RS); put(ws, 'D33', '=IF(ISNUMBER(C33),IF(ABS(C33-C34)<=0.5,"OK","DIFFERENT"),"to do")', 'formula', center=True)
heads(ws, 37, ['Result', '', 'You', 'Paper', 'Match'])
for r, (lab, f_, p, fmt, tol) in enumerate((('Mean shortfall (Rs)', f'=AVERAGE(G{first}:G{last})', -G['bias'], RS, 0.1), ('Root mean squared error of forecasting no payment (Rs)', f'=SQRT(AVERAGE(H{first}:H{last}))', G['rmse'], RS, 0.1),
                                             ('Share of 2024 in the squared error (percent)', f'=100*SUMIFS(H{first}:H{last},B{first}:B{last},2024)/SUM(H{first}:H{last})', G['top_harvests']['2024'], '0.0', 0.1)), 38):
    put(ws, f'A{r}', lab, 'label'); ws.merge_cells(f'A{r}:B{r}'); put(ws, f'C{r}', f_, 'formula', fmt); put(ws, f'D{r}', round(p, 4), 'paper', fmt); put(ws, f'E{r}', f'=IF(OR(D33="to do",COUNTIF(I{first}:I{last},"to do")>0),"to do",IF(ABS(C{r}-D{r})<={tol},"OK","DIFFERENT"))', 'formula', center=True); ws.row_dimensions[r].height = 40
flag(ws, f'I{first}:I{last}'); flag(ws, 'D33:D33'); flag(ws, 'E38:E40'); ws.freeze_panes = 'A5'
RESULT[nm] = f"=IF(COUNTIF('{nm}'!E38:E40,\"to do\")>0,\"to do\",IF(COUNTIF('{nm}'!E38:E40,\"DIFFERENT\")+COUNTIF('{nm}'!I{first}:I{last},\"DIFFERENT\")+COUNTIF('{nm}'!D33,\"DIFFERENT\")>0,\"DIFFERENT\",\"OK\"))"

# ---- 8 and 9: two sales of 2025, one avoided shortfall (v1.23)
def sales(name, title, story, items, settings_row, blocks, extra):
    """Raw inputs, then net values of one sale each, then results that combine them. blocks: label, price cell row, May price row, k, paper value in points or rupees."""
    ws = sheet(name, title, [46, 44, 16, 16, 17, 15]); text(ws, 'A2', story, 'F2', height=62); a, z = inputs(ws, 4, items)
    r0 = z + 2; text(ws, f'A{r0}', 'Fixed settings of the paper', f'B{r0}', bold=True)
    for i, (lab, v, fmt) in enumerate((('Credit spread over the policy rate (points)', 5, '0.0'), ('Loss in store per month', 0.003, '0.0%'), ('Storage fee per month, share of the May price', 0.003, '0.0%')), r0 + 1):
        put(ws, f'A{i}', lab, 'label'); put(ws, f'B{i}', v, 'paper', fmt)
    text(ws, f'C{r0 + 1}', 'Net value k months after May  =  [ price × (1 − loss)^k  −  fee × k × May price ] / (1 + r)^(k/12),  with r = policy rate + credit spread.', f'F{r0 + 3}')
    t = r0 + 5; heads(ws, t, ['Result', 'How', 'You', 'Paper', 'Match']); E = lambda n: f'$E${a + n}'
    net = lambda price, may, rate, k: f'({E(price)}*(1-$B${r0 + 2})^{k}-$B${r0 + 3}*{k}*{E(may)})/(1+({E(rate)}+$B${r0 + 1})/100)^({k}/12)'
    rows = blocks(E, net, t)
    for i, (lab, how, f_, paper, fmt, tol) in enumerate(rows, t + 1):
        put(ws, f'A{i}', lab, 'label'); put(ws, f'B{i}', how, 'label'); put(ws, f'C{i}', f_, 'formula', fmt, True); put(ws, f'D{i}', paper, 'paper', fmt, True)
        put(ws, f'E{i}', f'=IF(COUNTIF($F${a}:$F${z},"to do")>0,"to do",IF(ABS(C{i}-D{i})<={tol},"OK","DIFFERENT"))', 'formula', center=True); ws.row_dimensions[i].height = 40
    last = t + len(rows); flag(ws, f'E{t + 1}:E{last}'); text(ws, f'A{last + 2}', extra, f'F{last + 2}', height=48)
    RESULT[name] = f"=IF(COUNTIF('{name}'!F{a}:F{z},\"to do\")>0,\"to do\",IF(COUNTIF('{name}'!F{a}:F{z},\"DIFFERENT\")+COUNTIF('{name}'!E{t + 1}:E{last},\"DIFFERENT\")>0,\"DIFFERENT\",\"OK\"))"


wfp = find
prc = lambda m, ym: round(SC.price[(m, SC.month(ym))], 4)
A25 = N['accounting']['2025']; two = A25['contribution']['Lahore'] + A25['contribution']['Multan']
sales('8 Two sales of 2025', 'The two sales that carry most of the difference between recent errors and distribution (Section 6.4)',
      'In 2025 the distribution sold in May in all five markets. The recent errors did the same in three and held until January 2026 in Lahore and Multan. Selling in May is worth 1.00 by definition. In the mean over 13 harvests with five markets in 2025, each of these sales has the weight 1/13/5.',
      [('Lahore, price in May 2025 (Rs per 40 kg)', wfp('Lahore', '2025-05'), prc('Lahore', '2025-05'), RS, 0.05), ('Lahore, price in January 2026 (Rs per 40 kg)', wfp('Lahore', '2026-01'), prc('Lahore', '2026-01'), RS, 0.05),
       ('Multan, price in May 2025 (Rs per 40 kg)', wfp('Multan', '2025-05'), prc('Multan', '2025-05'), RS, 0.05), ('Multan, price in January 2026 (Rs per 40 kg)', wfp('Multan', '2026-01'), prc('Multan', '2026-01'), RS, 0.05),
       ('Policy rate in May 2025 (percent a year)', policy_rate(2025), round(100 * SC.policy[SC.month('2025-05')], 4), PCT1, 0.005)], None,
      lambda E, net, t: [('Lahore: gain of waiting until January (points)', '100 × (net value in January / May price − 1)', f'=100*({net(1, 0, 4, 8)}/{E(0)}-1)', round(A25['difference']['Lahore'], 4), PT, 0.02),
                         ('Multan: gain of waiting until January (points)', 'the same for Multan', f'=100*({net(3, 2, 4, 8)}/{E(2)}-1)', round(A25['difference']['Multan'], 4), PT, 0.02),
                         ('Contribution of the two sales to the mean (points)', '(sum of the two) / 13 / 5', f'=(C{t + 1}+C{t + 2})/13/5', round(two, 4), PT, 0.005),
                         ('Share of the mean difference (percent)', 'contribution / mean of sheet 6, column L', f"=100*C{t + 3}/'6 Season table'!L18", round(100 * A25['share_of_net_mean'], 4), '0.0', 0.1)],
      'Reading: without these two sales the difference of 2.24 points would be about 0.5. The sheet checks the arithmetic, not whether January prices could have been foreseen.')
C24 = [r for r in N['safety_cases'] if r['season'] == 2024 and r['market'] == 'Lahore'][0]
sales('9 One avoided shortfall', 'Lahore 2024: the shortfall that both descriptions of risk avoid in every version (Sections 6.5 and S37)',
      'The farmer who puts safety first wants above all to avoid a sale below the cost of production. With the median as his only guide he held until January 2025; with either description of risk he sold in May 2024, with the rule’s own fallback and with the shared one, and this case remains when 2025 is left out.',
      [('Lahore, price in May 2024 (Rs per 40 kg)', wfp('Lahore', '2024-05'), prc('Lahore', '2024-05'), RS, 0.05), ('Lahore, price in January 2025 (Rs per 40 kg)', wfp('Lahore', '2025-01'), prc('Lahore', '2025-01'), RS, 0.05),
       ('Policy rate in May 2024 (percent a year)', policy_rate(2024), round(100 * SC.policy[SC.month('2024-05')], 4), PCT1, 0.005),
       ('Cost of production 2023-24, with land rent (Rs per 40 kg)', f'wheat_cost_of_production.csv, row {line("wheat_cost_of_production.csv", "2023-24,")} (2023-24), column cost_market_with_rent_rs40kg. Its source is Agriculture Policy Institute, Series 287, Table 12; the link is in the same row.', round(C24['cost'], 4), RS, 0.05)], None,
      lambda E, net, t: [('Sale in May: shortfall below the cost (Rs)', 'cost − May price, if positive', f'=MAX({E(3)}-{E(0)},0)', 0, RS, 0.05),
                         ('Sale in January: net value (Rs)', 'the formula above with k = 8', f'={net(1, 0, 2, 8)}', round(C24['median_value'], 4), RS, 0.1),
                         ('Sale in January: shortfall below the cost (Rs)', 'cost − net value, if positive', f'=MAX({E(3)}-C{t + 2},0)', round(C24['median_shortfall'], 4), RS, 0.1)],
      'Reading: the sale in May covers the cost and the sale in January misses it by about Rs711 per 40 kg. Whether a month counts as safe is decided by the forecasts, which this sheet does not check.')

# ---- first sheet
ws = wb['Sheet']; ws.title = 'Start here'; ws.sheet_view.showGridLines = False
for c, w in zip('ABCDEF', (44, 24, 16, 24, 14, 48)):
    ws.column_dimensions[c].width = w
ws['A1'] = 'Hand check of the Pakistani results, draft v1.29'; ws['A1'].font = Font(name=F, size=14, bold=True, color='1F3552'); ws.row_dimensions[1].height = 24
text(ws, 'A2', 'All numbers in the paper come from programs. Here a co-author repeats the key steps by hand, from the raw price file to the main results. It takes about an hour.', 'F2', height=30)
steps = ['Use only the files in this folder. wfp_food_prices_pak.csv is the World Food Programme’s own file; prices are in rupees per kg. Do NOT download newer files from the World Food Programme or the State Bank: on OSF we promised not to do this until the prices of January 2027 are out.',
         'Go through sheets 1 to 9. Type only in the yellow cells. For a price, go to the row named in the sheet, check market, commodity and date, multiply the price by 40 and type the result.',
         'Each sheet compares your result with the paper’s and says OK or DIFFERENT. “To do” means that a yellow cell is still empty.',
         'If something says DIFFERENT, check your entry once. If it stays different, do not change anything: write what you found in the last column below and tell the others.',
         'When a sheet is done, fill in your name and the date. If you can, two people should do it: one sheets 1 to 5, another sheets 6 to 9. If an AI tool typed numbers for you, say so under Remarks, and compare every yellow cell with the file yourself before you sign.']
for i, s in enumerate(steps, 4):
    text(ws, f'A{i}', f'{i - 3}.  {s}', f'F{i}', height=32)
text(ws, 'A10', 'Colors', bold=True); put(ws, 'A11', 'Yellow: type here', 'you'); put(ws, 'A12', 'Blue text: taken from the paper or its result files', 'paper'); put(ws, 'A13', 'Black text: formula, do not change', 'formula')
heads(ws, 15, ['Check', 'Sheet', 'Result', 'Checked by', 'Date', 'Remarks'])
put(ws, 'A16', 'Example of a finished line', 'label'); put(ws, 'B16', '–', 'label'); put(ws, 'C16', 'OK', 'label', center=True); put(ws, 'D16', 'Name of the co-author', 'label'); put(ws, 'E16', '2026-12-28', 'label'); put(ws, 'F16', 'All typed prices agree with the WFP file.', 'label')
for c in 'ABCDEF':
    ws[f'{c}16'].font = Font(name=F, size=10, italic=True, color='7F7F7F')
what = {'1 Two-point example': 'A distribution and its median can give opposite advice', '2 Multan 2024': 'An early sale that paid', '3 Multan 2025': 'An early sale that cost money', '4 Karachi 2022': 'A decision on which both agree',
        '5 Full distribution': 'The value of one later month under the distribution', '6 Season table': 'The two main estimates, −0.36 and +2.24, and the p-value of H1', '7 Price guarantee': 'A support price, the payments and the error of forecasting none',
        '8 Two sales of 2025': 'The two sales that carry most of the difference', '9 One avoided shortfall': 'The one shortfall avoided in every version'}
for i, (nm, lab) in enumerate(what.items(), 17):
    put(ws, f'A{i}', lab, 'label'); put(ws, f'B{i}', nm, 'label'); ws[f'B{i}'].hyperlink = f"#'{nm}'!A1"; ws[f'B{i}'].font = Font(name=F, size=10, color='0563C1', underline='single')
    put(ws, f'C{i}', RESULT[nm], 'formula', center=True)
    for c in 'DEF':
        put(ws, f'{c}{i}', None, 'you')
    ws.row_dimensions[i].height = 30
flag(ws, 'C17:C25')
text(ws, 'A27', 'The checks cover the arithmetic of the decisions and of the averages. They take the forecasts from the paper’s files, so they do not check the forecasting models.', 'F27', height=30, italic=True)
ws.page_setup.orientation = 'landscape'; ws.page_setup.fitToWidth = 1; ws.page_setup.fitToHeight = 0; ws.sheet_properties.pageSetUpPr.fitToPage = True
wb.save(OUT); print('written', OUT)
