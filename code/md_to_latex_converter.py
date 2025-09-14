import re
import os
import pandas as pd
import glob

# ==============================================================================
# 新增：数据和图表处理函数
# ==============================================================================

def generate_latex_table_from_csv(csv_path):
    """
    读取CSV文件，将其转换为一个适合学术出版的LaTeX表格字符串。
    
    Args:
        csv_path (str): results_summary_publication.csv 文件的路径。
        
    Returns:
        str: 包含完整\\begin{table}...\\end{table}环境的LaTeX字符串。
    """
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"Error: Results CSV file not found at '{csv_path}'")
        return "\\textbf{Error: results_summary_publication.csv not found.}"

    # 使用 to_latex() 方法，并利用 booktabs 包获得更美观的表格
    # df.to_latex() 需要 `pip install tabulate`
    try:
        # 尝试使用 booktabs (适用于新版pandas)
        latex_table_str = df.to_latex(index=False, booktabs=True, caption="Overall performance comparison of all models at multiple timepoints. Values are reported as mean ± std. dev. over 5 runs.", label="tab:overall_performance")
    except TypeError:
        # 如果pandas版本较旧，不支持booktabs，则不使用该参数
        print("Warning: Older pandas version detected. Generating table without 'booktabs' style.")
        latex_table_str = df.to_latex(index=False, caption="Overall performance comparison of all models at multiple timepoints. Values are reported as mean ± std. dev. over 5 runs.", label="tab:overall_performance")

    # to_latex() 生成的是一个完整的浮动环境，但我们可以自定义
    # 这里我们只取 tabular 环境，然后在外面包装我们自己的 table 环境
    
    # 简单的实现是直接返回 to_latex 结果，并做一些字符串替换来调整
    latex_table_str = latex_table_str.replace("\\begin{table}", "\\begin{table}[h]")
    
    return latex_table_str

def find_figure_path(keyword, figures_dir="paper_figures"):
    """
    在指定目录中查找包含特定关键词的图片文件。
    
    Args:
        keyword (str): 要搜索的图片文件名中的关键词 (例如 "auc_over_time_q2").
        figures_dir (str): 存放图片的目录。
        
    Returns:
        str or None: 找到的图片的相对路径，如果找不到则返回None。
    """
    search_pattern = os.path.join(figures_dir, f"*{keyword}*")
    results = glob.glob(search_pattern)
    if results:
        # 返回相对路径以便LaTeX查找
        return results[0].replace("\\", "/") # 兼容Windows和LaTeX的路径
    print(f"Warning: Could not find figure with keyword: {keyword}")
    return None

# ==============================================================================
# 核心解析与转换函数 (已升级)
# ==============================================================================

def parse_markdown(md_content):
    """
    将Markdown内容解析为结构化的Python字典。
    """
    parsed_content = {'title': '', 'abstract': '', 'keywords': '', 'sections': {}, 'references': ''}
    
    # 1. 提取标题、摘要、关键词 (使用更稳健的正则表达式)
    title_match = re.search(r'#\s*\**\s*(.*?)\s*\**\n', md_content)
    if title_match: parsed_content['title'] = title_match.group(1).strip()

    abstract_match = re.search(r'##\s*\**\s*Abstract\s*\**\n(.*?)\n(##|---)', md_content, re.DOTALL)
    if abstract_match: parsed_content['abstract'] = abstract_match.group(1).strip()

    keywords_match = re.search(r'\*\*Keywords:\*\*\s*(.*?)\n(##|---)', md_content, re.DOTALL)
    if keywords_match: parsed_content['keywords'] = keywords_match.group(1).strip()
        
    references_match = re.search(r'\n\*\*References\*\*\n(.*?)$', md_content, re.DOTALL)
    if references_match:
        parsed_content['references'] = references_match.group(1).strip()
        main_content_match = re.search(r'(.*?)\n\*\*References\*\*', md_content, re.DOTALL)
        if main_content_match:
            main_content = main_content_match.group(1).strip()
        else:
            main_content = "" # 如果没有主要内容，则设为空字符串
    else:
        main_content_match = re.search(r'(.*?)\n##\s*\**\s*\d', md_content, re.DOTALL)
        if main_content_match:
            main_content = main_content_match.group(1).strip()
        else:
            main_content = "" # 如果没有主要内容，则设为空字符串
    
    # 2. 在分割章节前，先替换掉所有图表占位符
    main_content = re.sub(r'\[请在此处插入.*?汇总表.*?\]', '%%% TABLE 1 PLACEHOLDER %%%', main_content, flags=re.DOTALL)
    main_content = re.sub(r'\[请在此处插入.*?auc_over_time.*?\]', '%%% FIGURE 1 PLACEHOLDER %%%', main_content, flags=re.DOTALL)
    main_content = re.sub(r'\[请在此处插入.*?attention_aggregated.*?\]', '%%% FIGURE 2 PLACEHOLDER %%%', main_content, flags=re.DOTALL)
    main_content = re.sub(r'\[请在此处插入.*?attention_case_studies.*?\]', '%%% FIGURE 3 PLACEHOLDER %%%', main_content, flags=re.DOTALL)

    # 3. 根据标题 (##, ###, ####) 分割主要内容
    sections = re.split(r'(\n##+\s*.*?\n)', main_content)
    
    # sections 列表现在是 [content_before_first_title, title1, content1, title2, content2, ...] 的形式
    # 我们需要将它们重新组合
    
    parsed_content['sections'] = {}
    
    # 跳过第一个元素，因为它是在第一个标题之前的内容 (通常是空的)
    i = 1
    while i < len(sections):
        title_line = sections[i].strip()
        # content_block现在是标题和下一个标题之间的所有内容
        content_block = sections[i+1].strip() if (i+1) < len(sections) else ""
        
        # 移除内容块末尾的 --- 分隔符
        content_block = re.sub(r'\n---\s*$', '', content_block).strip()
        
        parsed_content['sections'][title_line] = content_block
        i += 2

    return parsed_content

def escape_latex_special_chars(text):
    """
    转义LaTeX中的特殊字符，特别是下划线_。
    """
    # 注意顺序，先替换反斜杠
    text = text.replace('\\', r'\\')
    # 定义需要转义的字符
    chars = {
        '&': r'\&',
        '%': r'\%',
        '$': r'\$',
        '#': r'\#',
        '_': r'\_',
        '{': r'\{',
        '}': r'\}',
        '~': r'\textasciitilde{}',
        '^': r'\textasciicircum{}',
    }
    for char, escaped in chars.items():
        text = text.replace(char, escaped)
    return text

def markdown_to_latex_semi_auto(text, latex_table):
    """
    (新方案) 将Markdown转换为LaTeX，但只插入标记而不是完整的图表代码。
    """
    # 基础格式转换
    text = re.sub(r'\*\*(.*?)\*\*', r'\\textbf{\1}', text)
    text = re.sub(r'\*(.*?)\*', r'\\textit{\1}', text)
    
    # 转义LaTeX特殊字符
    text = escape_latex_special_chars(text)

    # --- 智能图表替换 (新方案：插入标记) ---

    # 替换 Table 1
    text = re.sub(r'%%% TABLE 1 PLACEHOLDER %%%', lambda m: latex_table, text)

    # 替换 Figure 占位符为粘贴标记
    text = re.sub(r'%%% FIGURE 1 PLACEHOLDER %%%', '%%% PASTE FIGURE 1 (AUC OVER TIME) CODE HERE %%%', text)
    text = re.sub(r'%%% FIGURE 2 PLACEHOLDER %%%', '%%% PASTE FIGURE 2 (AGGREGATED ATTENTION) CODE HERE %%%', text)
    text = re.sub(r'%%% FIGURE 3 PLACEHOLDER %%%', '%%% PASTE FIGURE 3 (CASE STUDIES) CODE HERE %%%', text)

    return text

def generate_figure_codes_file(output_path="figure_codes.txt"):
    """
    (新方案) 生成一个包含所有图表LaTeX代码的独立文件。
    """
    codes = []
    
    # Figure 1 Code
    fig_path_auc = find_figure_path("auc_over_time_q2")
    if fig_path_auc:
        caption_auc = "AUC performance of all models as a function of the prediction timepoint. Shaded areas represent the 95\\% confidence interval over 5 runs."
        codes.append(f"""
%%% FIGURE 1 (AUC OVER TIME) %%%
\\begin{{figure}}[h]
\\centering
\\includegraphics[width=0.9\\textwidth]{{{fig_path_auc}}}%
\\caption{{{caption_auc}}}\\label{{fig:auc_over_time}}
\\end{{figure}}
""")

    # Figure 2 Code
    fig_path_agg = find_figure_path("attention_aggregated")
    if fig_path_agg:
        caption_agg = "Aggregated mean attention weights per week, grouped by the students' final outcome. Shaded areas represent the standard deviation."
        codes.append(f"""
%%% FIGURE 2 (AGGREGATED ATTENTION) %%%
\\begin{{figure}}[h]
\\centering
\\includegraphics[width=0.9\\textwidth]{{{fig_path_agg}}}%
\\caption{{{caption_agg}}}\\label{{fig:attention_aggregated}}
\\end{{figure}}
""")

    # Figure 3 Code
    tp_path = find_figure_path("attention_TP_student")
    tn_path = find_figure_path("attention_TN_student")
    fn_path = find_figure_path("attention_FN_student")
    if tp_path and tn_path and fn_path:
        caption_cases = "Attention heatmaps for three representative students from the test set: (a) True Positive, (b) True Negative, and (c) False Negative."
        codes.append(f"""
%%% FIGURE 3 (CASE STUDIES) %%%
\\begin{{figure*}}[h]
\\centering
\\includegraphics[width=0.32\\textwidth]{{{tp_path}}}
\\hfill
\\includegraphics[width=0.32\\textwidth]{{{tn_path}}}
\\hfill
\\includegraphics[width=0.32\\textwidth]{{{fn_path}}}
\\caption{{{caption_cases}}}\\label{{fig:case_studies}}
\\end{{figure*}}
""")
    
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n\n".join(codes))
    print(f"Generated ready-to-use figure codes in: {output_path}")


def main():
    """
    主函数，执行整个转换流程。
    """
    # ==========================================================================
    # 文件路径定义
    # ==========================================================================
    md_input_path = "Manuscript_Q2_Full_Draft.md"
    latex_template_path = os.path.join("sn-article-template", "sn-article.tex")
    csv_input_path = "results.csv" # 您的文件名是这个
    final_latex_output_path = "final_manuscript.tex"
    references_output_path = "references_for_bibtex.txt"
    figure_codes_output_path = "figure_codes.txt"

    # ==========================================================================
    # (新方案) 生成独立的图表代码文件
    # ==========================================================================
    generate_figure_codes_file(figure_codes_output_path)

    # ==========================================================================
    # 预处理步骤：生成LaTeX表格
    # ==========================================================================
    print(f"Generating LaTeX table from: {csv_input_path}")
    latex_table = generate_latex_table_from_csv(csv_input_path)

    # ==========================================================================
    # 读取输入文件
    # ==========================================================================
    print(f"Reading Markdown file: {md_input_path}")
    try:
        with open(md_input_path, "r", encoding="utf-8") as f:
            md_content = f.read()
    except FileNotFoundError:
        print(f"Error: Markdown file not found at '{md_input_path}'"); return

    print(f"Reading LaTeX template file: {latex_template_path}")
    try:
        with open(latex_template_path, "r", encoding="latin-1") as f: # 直接用latin-1避免编码问题
            latex_template = f.read()
    except FileNotFoundError:
        print(f"Error: LaTeX template not found at '{latex_template_path}'"); return

    # ==========================================================================
    # 解析、转换、填充
    # ==========================================================================
    print("Parsing Markdown content with improved logic...")
    parsed_data = parse_markdown(md_content)
    
    print("Converting and populating LaTeX template...")
    final_latex = latex_template

    # 替换 Title, Abstract, Keywords
    final_latex = re.sub(r'\\title\[.*?\]\{.*?\}', r'\\title[]{' + parsed_data['title'] + '}', final_latex, count=1)
    clean_abstract = re.sub(r'\*\*(.*?):\*\*', '', parsed_data['abstract']).replace('\n', ' ')
    final_latex = re.sub(r'\\abstract\{.*?\}', r'\\abstract{' + clean_abstract + '}', final_latex, re.DOTALL)
    final_latex = re.sub(r'\\keywords\{.*?\}', r'\\keywords{' + parsed_data['keywords'] + '}', final_latex, re.DOTALL)

    # 构建并替换正文
    body_content = ""
    figure_counter = {'count': 0}
    table_counter = {'count': 0}
    
    # 改进的章节处理逻辑
    for full_title_md, content in parsed_data['sections'].items():
        title_match = re.match(r'(#+)\s*\**\s*([\d\.]*)\s*(.*?)\s*\**', full_title_md)
        if not title_match: continue
        
        level = len(title_match.group(1))
        title = title_match.group(3).strip()
        
        # 应用转换规则 (新方案)
        converted_content = markdown_to_latex_semi_auto(content, latex_table)
        
        if title: # 确保标题不为空
            # 转义标题中的特殊字符
            safe_title = escape_latex_special_chars(title)
            if level == 2: # ## -> \section
                body_content += f"\\section{{{safe_title}}}\\label{{sec:{title.replace(' ', '_')}}}\n\n"
            elif level == 3: # ### -> \subsection
                body_content += f"\\subsection{{{safe_title}}}\\label{{subsec:{title.replace(' ', '_')}}}\n\n"
            elif level == 4: # #### -> \subsubsection
                body_content += f"\\subsubsection{{{safe_title}}}\\label{{subsubsec:{title.replace(' ', '_')}}}\n\n"

        body_content += converted_content + "\n\n"

    # 替换模板中的正文
    declarations_section_match = re.search(r'\\section\*\{Declarations\}', final_latex, re.DOTALL)
    if declarations_section_match:
        first_section_match = re.search(r'\\maketitle', final_latex, re.DOTALL)
        if first_section_match:
            start_pos = first_section_match.end()
            end_pos = declarations_section_match.start()
            final_latex = final_latex[:start_pos] + "\n" + body_content + "\n" + final_latex[end_pos:]
        else:
            print("Warning: Could not find '\\maketitle' in template.")
    else:
        print("Warning: Could not find '\\section*{Declarations}' in template.")

    # ==========================================================================
    # 写入输出文件
    # ==========================================================================
    print(f"Writing final LaTeX file to: {final_latex_output_path}")
    with open(final_latex_output_path, "w", encoding="utf-8") as f:
        f.write(final_latex)

    if parsed_data['references']:
        print(f"Writing references to: {references_output_path}")
        with open(references_output_path, "w", encoding="utf-8") as f:
            f.write("# Please convert the following references to BibTeX format...\n\n")
            clean_references = re.sub(r'^\*\s*', '', parsed_data['references'], flags=re.MULTILINE)
            clean_references = re.sub(r'\n\s*\(Note:.*?\)', '', clean_references, flags=re.DOTALL)
            f.write(clean_references.strip())

    print("\nConversion complete! All tables and figures have been automatically embedded.")
    print(f"Please check '{final_latex_output_path}'.")
    print(f"IMPORTANT: Manually copy and paste the figure codes from '{figure_codes_output_path}' into the main .tex file.")

if __name__ == "__main__":
    main()
