"""
Added in v1.28: builds docs/hand_check_us_v1.28.xlsx, a small workbook in which a co-author repeats three steps of the U.S. test by hand, from
the downloaded price files to the number in Table 9, with ordinary spreadsheet formulas.

  1 Three sales      one gain, one loss and one unchanged sale of the main comparison (recent errors minus distribution). The co-author types
                     the prices from external_us/data/nass_prices_received_*.csv and the interest rate from external_us/data/fedfunds.csv
  2 One harvest      from the differences of all states of one harvest to its yearly number
  3 All harvests     from the 42 yearly numbers to the estimate of Table 9
Yellow cells are for the co-author. Until a yellow cell is filled the sheet calculates with the paper's own input, and the check says "to do".
The three sales are chosen by rule, not by hand, among those of winter wheat, the crop of the paper: the gain and the loss in the middle of all
gains and of all losses, and the middle one of the unchanged sales that waited at least two months. Recalculate the workbook once in a spreadsheet program.
Usage: python code/make_hand_check_us.py [output file]
"""
import csv
import gzip
import os
import sys

from openpyxl import Workbook
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

HERE = os.path.dirname(os.path.abspath(__file__)); US = os.path.join(HERE, '..', 'external_us')
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'docs', 'hand_check_us_v1.28.xlsx')
sys.path.insert(0, US)
import us_config as CF  # noqa: E402

F, YEL, HEAD = 'Arial', PatternFill('solid', fgColor='FFFF99'), PatternFill('solid', fgColor='D9E1EC')
THIN = Side(style='thin', color='BFC5CE'); BOX = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December']; CROPS = ('wheat', 'corn', 'soybeans')
wb = Workbook()


def sheet(name, title, widths):
    ws = wb.create_sheet(name); ws.sheet_view.showGridLines = False
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    ws['A1'] = title; ws['A1'].font = Font(name=F, size=14, bold=True, color='1F3552'); ws.row_dimensions[1].height = 24
    ws.page_setup.orientation = 'landscape'; ws.page_setup.fitToWidth = 1; ws.page_setup.fitToHeight = 0; ws.sheet_properties.pageSetUpPr.fitToPage = True
    return ws


def text(ws, cell, s, span=None, bold=False, height=None):
    ws[cell] = s; ws[cell].font = Font(name=F, size=10, bold=bold); ws[cell].alignment = Alignment(wrap_text=True, vertical='top')
    if span:
        ws.merge_cells(f'{cell}:{span}')
    if height:
        ws.row_dimensions[ws[cell].row].height = height


def put(ws, cell, v, kind='formula', fmt=None):
    """kind: paper (blue: input or result of the paper), you (yellow, to type), formula (black), label, head."""
    c = ws[cell]; c.value = v; c.border = BOX; c.font = Font(name=F, size=10, bold=kind == 'head', color='0000FF' if kind == 'paper' else '000000')
    c.alignment = Alignment(wrap_text=True, vertical='center', horizontal='center' if kind == 'head' else None)
    if kind in ('you', 'head'):
        c.fill = YEL if kind == 'you' else HEAD
    if fmt:
        c.number_format = fmt


def flag(ws, cell):
    for word, color in (('OK', '1B7A3D'), ('DIFFERENT', 'C00000')):
        ws.conditional_formatting.add(cell, FormulaRule(formula=[f'{cell}="{word}"'], font=Font(name=F, color=color, bold=True)))


def rows():
    with gzip.open(os.path.join(US, 'results', 'us_rows.csv.gz'), 'rt', newline='') as f:
        for r in csv.DictReader(f):
            if r['forecaster'] == 'ens' and r['rule'] == 'B' and r['variant'] == 'base' and float(r['gamma']) == 2 and r['way'] in ('pr36', 'recal'):
                yield r['way'], (r['crop'], r['unique_id'], int(r['season'])), int(float(r['k'])), float(r['V'])


S = {}
for way, key, k, v in rows():
    S.setdefault(key, {})[way] = (k, v)
assert len(S) == 1768
D = {key: 100 * (x['pr36'][1] - x['recal'][1]) if x['pr36'][0] != x['recal'][0] else 0.0 for key, x in S.items()}
W = [key for key in S if key[0] == 'wheat']; gains, losses = [sorted((key for key in W if s * D[key] > 0), key=lambda q: (D[q], q)) for s in (1, -1)]; same = sorted(key for key in W if S[key]['pr36'][0] == S[key]['recal'][0] >= 2)
cases = [('A gain', gains[len(gains) // 2]), ('A loss', losses[len(losses) // 2]), ('An unchanged sale', same[len(same) // 2])]
assert all(key[0] == 'wheat' for _, key in cases)                                        # the instructions name the wheat file
PRICE = {}
for crop in CROPS:
    with open(os.path.join(US, 'data', f'nass_prices_received_{crop}.csv'), encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            if r['Data Item'] == CF.ITEMS[crop] and r['Period'][:3].title() in [m[:3] for m in MONTHS] and r['Value'].strip().replace('.', '', 1).isdigit():
                PRICE[crop, r['State'].lower().replace(' ', '_'), int(r['Year']), [m[:3] for m in MONTHS].index(r['Period'][:3].title())] = float(r['Value'])
RATE = {r['observation_date'][:7]: float(r['FEDFUNDS']) for r in csv.DictReader(open(os.path.join(US, 'data', 'fedfunds.csv')))}
END = {(crop, s.lower().replace(' ', '_')): m - 1 for crop in CROPS for s, m in CF.HARVEST_END[crop].items()}

# ---------------------------------------------------------------- 1 three sales
w1 = sheet('1 Three sales', '1  Three sales of the main comparison', [30, 24, 20, 20, 20, 20, 16])
text(w1, 'A2', 'For each sale, open nass_prices_received_wheat.csv (folder external_us/data of the repository), filter State, Year and Period (JUL for July), and type the price (column Value, dollars per bushel) into the yellow cells. The interest rate is in fedfunds.csv in the same folder (2000-07-01 for July 2000). '
     'Value of a sale after k months: V = (price in the month of sale / price in the harvest month x 0.997^k - 0.003 k) / (1 + r)^(k/12), with r = federal funds rate + 5 points (Section 6.1, Equation 3).', 'G2', height=58)
top, first = 4, {}
for name, key in cases:
    crop, uid, s = key; st = uid[len(crop) + 1:]; m0 = END[crop, st]; at = lambda k: (s + (m0 + k) // 12, (m0 + k) % 12); kr, kd = S[key]['pr36'][0], S[key]['recal'][0]; label = lambda k: f'{MONTHS[at(k)[1]]} {at(k)[0]}'
    text(w1, f'A{top}', f"{name}: {crop}, {st.replace('_', ' ').title()}, harvest {s}", f'G{top}', bold=True)
    for i, h in enumerate(['', 'Month', 'Months after the harvest, k', "Paper's input", 'You type', 'Used', 'Check'], 1):
        put(w1, f'{get_column_letter(i)}{top + 1}', h, 'head')
    items = [('Price in the harvest month', 0), ('Price at the sale, recent errors', kr), ('Price at the sale, distribution', kd)]
    for j, (lab, k) in enumerate(items):
        r = top + 2 + j; put(w1, f'A{r}', lab, 'label'); put(w1, f'B{r}', label(k), 'label'); put(w1, f'C{r}', k, 'paper'); put(w1, f'D{r}', PRICE[(crop, st, *at(k))], 'paper', '0.00'); put(w1, f'E{r}', None, 'you', '0.00')
        put(w1, f'F{r}', f'=IF(ISNUMBER(E{r}),E{r},D{r})', fmt='0.00'); put(w1, f'G{r}', f'=IF(ISNUMBER(E{r}),IF(ABS(E{r}-D{r})<0.005,"OK","DIFFERENT"),"to do")'); flag(w1, f'G{r}')
    r = top + 5; put(w1, f'A{r}', 'Federal funds rate, harvest month (%)', 'label'); put(w1, f'B{r}', label(0), 'label'); put(w1, f'C{r}', None, 'label'); put(w1, f'D{r}', RATE[f'{at(0)[0]}-{at(0)[1] + 1:02d}'], 'paper', '0.00'); put(w1, f'E{r}', None, 'you', '0.00')
    put(w1, f'F{r}', f'=IF(ISNUMBER(E{r}),E{r},D{r})', fmt='0.00'); put(w1, f'G{r}', f'=IF(ISNUMBER(E{r}),IF(ABS(E{r}-D{r})<0.005,"OK","DIFFERENT"),"to do")'); flag(w1, f'G{r}')
    for i, h in enumerate(['', 'Calculated here', "Paper's value", 'Check'], 1):
        put(w1, f'{get_column_letter(i)}{top + 6}', h, 'head')
    done = f'COUNT(E{top + 2}:E{top + 5})=4'
    for j, (lab, src, val) in enumerate((('Value V, recent errors', top + 3, S[key]['pr36'][1]), ('Value V, distribution', top + 4, S[key]['recal'][1]))):
        r = top + 7 + j; put(w1, f'A{r}', lab, 'label'); put(w1, f'B{r}', f'=(F{src}/F{top + 2}*(1-0.003)^C{src}-0.003*C{src})/(1+F{top + 5}/100+0.05)^(C{src}/12)', fmt='0.00000'); put(w1, f'C{r}', val, 'paper', '0.00000')
        put(w1, f'D{r}', f'=IF({done},IF(ABS(B{r}-C{r})<0.00002,"OK","DIFFERENT"),"to do")'); flag(w1, f'D{r}')
    r = top + 9; put(w1, f'A{r}', 'Difference, points of the harvest price', 'label'); put(w1, f'B{r}', f'=100*(B{top + 7}-B{top + 8})', fmt='+0.00;-0.00;0.00'); put(w1, f'C{r}', D[key], 'paper', '+0.00;-0.00;0.00'); put(w1, f'D{r}', f'=IF({done},IF(ABS(B{r}-C{r})<0.005,"OK","DIFFERENT"),"to do")'); flag(w1, f'D{r}')
    first[name] = r; top += 12

# ---------------------------------------------------------------- 2 one harvest, 3 all harvests
year = cases[0][1][2]; Y = list(csv.DictReader(open(os.path.join(US, 'results', 'us_years.csv')))); yr = {int(r['harvest']): r for r in Y}
w2 = sheet('2 One harvest', f'2  From the states to the yearly number: harvest {year}', [14, 26, 24, 24, 24, 16])
text(w2, 'A2', f"The difference of every state of the harvest {year} (recent errors minus distribution, points; from external_us/results/us_rows.csv.gz). The yearly number is the average over the states of a crop and then over the three crops. Type the number of {year} from the supplement's table of the 42 yearly numbers (column Main).", 'F2', height=44)
for i, h in enumerate(['Crop', 'State', 'Difference'], 1):
    put(w2, f'{get_column_letter(i)}4', h, 'head')
L = sorted((key for key in S if key[2] == year), key=lambda q: (CROPS.index(q[0]), q[1]))
for i, key in enumerate(L):
    r = 5 + i; put(w2, f'A{r}', key[0], 'label'); put(w2, f'B{r}', key[1][len(key[0]) + 1:].replace('_', ' ').title(), 'label'); put(w2, f'C{r}', round(D[key], 6), 'paper', '+0.00;-0.00;0.00')
last = 4 + len(L); put(w2, 'D4', 'Average over the states', 'head'); put(w2, 'E4', 'Yearly number, calculated', 'head')
for i, c in enumerate(CROPS):
    put(w2, f'D{5 + i}', f'=AVERAGEIF(A5:A{last},"{c}",C5:C{last})', fmt=f'"{c}: "+0.000;"{c}: "-0.000;"{c}: "0.000')
put(w2, 'E5', '=AVERAGE(D5:D7)', fmt='+0.000;-0.000;0.000'); put(w2, 'D9', 'You type (two decimals)', 'head'); put(w2, 'E9', 'Check', 'head'); put(w2, 'D10', None, 'you', '+0.00;-0.00;0.00'); put(w2, 'E10', '=IF(ISNUMBER(D10),IF(ABS(D10-E5)<0.0051,"OK","DIFFERENT"),"to do")'); flag(w2, 'E10')
w3 = sheet('3 All harvests', '3  From the 42 yearly numbers to Table 9', [14, 24, 34, 22, 22, 16])
text(w3, 'A2', 'The 42 yearly numbers of the main comparison (external_us/results/us_years.csv). Type the numbers of the first row of Table 9.', 'F2', height=30); put(w3, 'A4', 'Harvest', 'head'); put(w3, 'B4', 'Yearly number, points', 'head')
for i, r_ in enumerate(Y):
    put(w3, f'A{5 + i}', r_['harvest'], 'label'); put(w3, f'B{5 + i}', float(r_['main']), 'paper', '+0.00;-0.00;0.00')
for i, h in enumerate(['', 'Calculated here', 'You type (Table 9)', 'Check'], 3):
    put(w3, f'{get_column_letter(i)}4', h, 'head')
for i, (lab, fm, fmt, tol) in enumerate((('Mean of the 42 numbers', '=AVERAGE(B5:B46)', '+0.00;-0.00;0.00', 0.0051), ('Harvests with a gain', '=COUNTIF(B5:B46,">0")', '0', 0.5), ('Harvests with a loss', '=COUNTIF(B5:B46,"<0")', '0', 0.5))):
    r = 5 + i; put(w3, f'C{r}', lab, 'label'); put(w3, f'D{r}', fm, fmt=fmt); put(w3, f'E{r}', None, 'you', fmt); put(w3, f'F{r}', f'=IF(ISNUMBER(E{r}),IF(ABS(E{r}-D{r})<{tol},"OK","DIFFERENT"),"to do")'); flag(w3, f'F{r}')

# ---------------------------------------------------------------- start here
ws = wb['Sheet']; ws.title = 'Start here'; ws.sheet_view.showGridLines = False
ws.page_setup.orientation = 'landscape'; ws.page_setup.fitToWidth = 1; ws.page_setup.fitToHeight = 0; ws.sheet_properties.pageSetUpPr.fitToPage = True
for c, w in zip('ABC', (40, 60, 18)):
    ws.column_dimensions[c].width = w
ws['A1'] = 'Hand check of the U.S. test (draft v1.28)'; ws['A1'].font = Font(name=F, size=14, bold=True, color='1F3552')
text(ws, 'A2', 'Three checks for a co-author who did not run the analysis. Type into the yellow cells only; blue numbers come from the paper or its result files, black ones are formulas. A check says "to do" until its yellow cells are filled. If one says DIFFERENT, do not change anything: note it below and tell the first author.', 'C2', height=62)
for i, h in enumerate(['Check', 'What you do', 'Status'], 1):
    put(ws, f'{get_column_letter(i)}4', h, 'head')
status = lambda cells: '=IF(COUNTIF({0},"DIFFERENT")>0,"DIFFERENT",IF(COUNTIF({0},"to do")>0,"to do","OK"))'.format(cells)
for i, (a, b, c) in enumerate((('1 Three sales', 'Type 12 numbers from the downloaded files; the sheet values the two sales of each case', status("'1 Three sales'!D4:G40")), (f'2 One harvest ({year})', 'Type one yearly number from the supplement', status("'2 One harvest'!E10:E10")), ('3 All harvests', 'Type three numbers from Table 9', status("'3 All harvests'!F5:F7")))):
    put(ws, f'A{5 + i}', a, 'label'); put(ws, f'B{5 + i}', b, 'label'); put(ws, f'C{5 + i}', c); flag(ws, f'C{5 + i}')
for i, lab in enumerate(('Checked by', 'Date', 'Remarks')):
    put(ws, f'A{10 + i}', lab, 'label'); put(ws, f'B{10 + i}', None, 'you')
ws.row_dimensions[12].height = 60; wb.save(OUT); print(OUT, 'written;', '; '.join(f'{n}: {k}, {D[k]:+.2f}' for n, k in cases))
