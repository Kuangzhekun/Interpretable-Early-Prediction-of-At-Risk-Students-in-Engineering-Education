import pandas as pd
from pathlib import Path

CSV_PATH = Path('results.csv')
OUT_PATH = Path('table1_keypoints.tex')

if not CSV_PATH.exists():
    # 写出带错误提示的最小表，避免直接退出
    OUT_PATH.write_text(
        '\n'.join([
            r"% results.csv missing",
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{Key timepoints table could not be generated (results.csv missing).}",
            r"\begin{tabular}{ll}",
            r"\toprule",
            r"Message & results.csv missing \\",
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ]),
        encoding='utf-8'
    )
    print(f"OK wrote {OUT_PATH} with placeholder due to missing results.csv")
    raise SystemExit(0)

# 读取并仅使用包含随机种子的记录用于统计（避免混入NaN聚合行）
df = pd.read_csv(CSV_PATH)
if 'random_seed' not in df.columns or df['random_seed'].isna().all():
    OUT_PATH.write_text(
        '\n'.join([
            r"% insufficient data for key table",
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{Key timepoints table could not be generated (insufficient runs).}",
            r"\begin{tabular}{ll}",
            r"\toprule",
            r"Message & insufficient runs for key timepoints \\",
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ]),
        encoding='utf-8'
    )
    print(f"OK wrote {OUT_PATH} placeholder due to insufficient runs")
    raise SystemExit(0)

df = df[df['random_seed'].notna()].copy()

# 仅保留关键信息
necessary_cols = ['model_name', 'week_cutoff', 'f1_score', 'auc', 'random_seed']
missing_cols = [c for c in necessary_cols if c not in df.columns]
if missing_cols:
    OUT_PATH.write_text(
        '\n'.join([
            r"% missing required columns",
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{Key timepoints table could not be generated (missing columns).}",
            r"\begin{tabular}{ll}",
            r"\toprule",
            f"Missing & {'; '.join(missing_cols)} \\",
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ]),
        encoding='utf-8'
    )
    print(f"OK wrote {OUT_PATH} placeholder due to missing columns: {missing_cols}")
    raise SystemExit(0)

# 选择关键时间点
key_weeks = [8, 20, 36]
sub = df[df['week_cutoff'].isin(key_weeks)].copy()
if sub.empty:
    OUT_PATH.write_text(
        '\n'.join([
            r"% no key weeks present",
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{Key timepoints table could not be generated (no key weeks in results).}",
            r"\begin{tabular}{ll}",
            r"\toprule",
            r"Message & no rows for weeks 8/20/36 \\",
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ]),
        encoding='utf-8'
    )
    print(f"OK wrote {OUT_PATH} placeholder due to absent key weeks")
    raise SystemExit(0)

# 友好名称映射（加入可断行连字符）
name_map = {
    'LogisticRegression': 'Logistic\\-Regression',
    'RandomForest': 'Random\\-Forest',
    'SequenceOnlyModel': 'GRU-Only (Ablation)',
    'NoAttentionModel': 'Concat-Fusion (Ablation)',
    'MultimodalAttentionNet': 'Multimodal\\-Attention\\-Net',
}

sub['pretty_name'] = sub['model_name'].map(name_map).fillna(sub['model_name'])

# 计算均值和标准差（按 模型×周）
agg = (
    sub.groupby(['pretty_name', 'week_cutoff'])
       .agg(auc_mean=('auc', 'mean'), auc_std=('auc', 'std'),
            f1_mean=('f1_score', 'mean'), f1_std=('f1_score', 'std'))
       .reset_index()
)

# 保持展示顺序
model_order = [
    'Logistic\\-Regression',
    'Random\\-Forest',
    'GRU-Only (Ablation)',
    'Concat-Fusion (Ablation)',
    'Multimodal\\-Attention\\-Net',
]
agg['order'] = agg['pretty_name'].apply(lambda x: model_order.index(x) if x in model_order else 999)
agg = agg.sort_values(['order', 'pretty_name', 'week_cutoff'])

# 数字格式化（数学模式）
def fmt(mu, sd):
    if pd.isna(mu):
        return ''
    if pd.isna(sd) or sd == 0:
        return f"${mu:.3f}$"
    return f"${mu:.3f} \\pm {sd:.3f}$"

# 生成每个模型的两行（AUC / F1）
rows = []
for model in model_order:
    g = agg[agg['pretty_name'] == model]
    if g.empty:
        continue
    aucs = {wk: (float('nan'), float('nan')) for wk in key_weeks}
    f1s = {wk: (float('nan'), float('nan')) for wk in key_weeks}
    for _, r in g.iterrows():
        wk = int(r['week_cutoff'])
        aucs[wk] = (r['auc_mean'], r['auc_std'])
        f1s[wk] = (r['f1_mean'], r['f1_std'])
    auc_vals = " & ".join(fmt(*aucs[w]) for w in key_weeks)
    f1_vals  = " & ".join(fmt(*f1s[w]) for w in key_weeks)
    model_cell = model
    metric_auc = 'AUC'
    metric_f1  = 'F1-Score'
    if 'Multimodal' in model:
        model_cell = "\\textbf{" + model + "}"
        metric_auc = "\\textbf{AUC}"
        metric_f1  = "\\textbf{F1-Score}"
    auc_line = f"{model_cell} & {metric_auc} & {auc_vals} \\\\"  # row end
    f1_line  = f" & {metric_f1} & {f1_vals} \\\\"  # empty first column
    rows.append((model, auc_line, f1_line))

# 组装LaTeX表格（单栏、居中、限定列宽）：X（模型） + l（指标） + 3个固定宽度数值列
header = (
    r"\begin{table}[t]" "\n"
    r"\centering" "\n"
    r"\caption{Performance comparison of all models at key timepoints (Early, Mid-course, and Final). The full results for all nine evaluation timepoints are provided in the Supplementary Material, Table S1.}\label{tab:key_timepoints}" "\n"
    r"\setlength{\tabcolsep}{2pt}\renewcommand{\arraystretch}{0.92}" "\n"
    r"\begin{tabularx}{\linewidth}{@{} >{\raggedright\arraybackslash}X l >{\centering\arraybackslash}p{0.18\linewidth} >{\centering\arraybackslash}p{0.18\linewidth} >{\centering\arraybackslash}p{0.18\linewidth} @{} }" "\n"
    r"\toprule" "\n"
    r"\textbf{Model} & \textbf{Metric} & \textbf{Week 8 (Early)} & \textbf{Week 20 (Mid-course)} & \textbf{Week 36 (Final)} \\" "\n"
    r"\midrule" "\n"
)

body_lines = []
for model, auc_line, f1_line in rows:
    if 'Multimodal' in model:
        body_lines.append(r"\midrule")
    body_lines.append(auc_line)
    body_lines.append(f1_line)
    body_lines.append(r"\addlinespace")

footer = (
    r"\bottomrule" "\n"
    r"\end{tabularx}" "\n"
    r"\end{table}" "\n"
)

latex = header + "\n".join(body_lines) + "\n" + footer
OUT_PATH.write_text(latex, encoding='utf-8')
print(f"OK wrote {OUT_PATH} with {len(body_lines)} content lines")
