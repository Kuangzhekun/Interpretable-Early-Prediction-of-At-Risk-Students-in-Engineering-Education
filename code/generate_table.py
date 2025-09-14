import pandas as pd
from pathlib import Path
csv_path = Path('results.csv')
if not csv_path.exists():
    print('ERROR: results.csv 不存在')
    raise SystemExit(1)
df = pd.read_csv(csv_path, encoding='utf-8')

# 使用 longtable 支持跨页表格，列格式：首列左对齐，其余右对齐
num_cols = len(df.columns)
col_format = 'l' + 'r' * (num_cols - 1)
try:
    latex = df.to_latex(index=False, escape=True, longtable=True, column_format=col_format)
except TypeError:
    latex = df.to_latex(index=False, longtable=True, column_format=col_format)

# Supplementary 中使用紧凑行距与较小字号；外层不再使用浮动体，交由 longtable 自身分页
block = (
    "\\begingroup\n"
    "\\scriptsize\n"
    "\\setlength{\\tabcolsep}{2pt}\\renewcommand{\\arraystretch}{0.92}\n"
    "\\captionof{table}{Overall performance comparison across all evaluation timepoints. Values are mean $\\pm$ std. dev. over 5 runs.}\n"
    + latex +
    "\n\\endgroup\n"
)
Path('table1_block.tex').write_text(block, encoding='utf-8')
print('OK wrote table1_block.tex, bytes=', len(block))
