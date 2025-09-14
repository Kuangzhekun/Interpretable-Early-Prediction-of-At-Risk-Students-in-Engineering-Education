# summarize_results.py
# 读取原始的results.csv，计算均值和标准差，并生成最终的汇总表

import pandas as pd
import numpy as np

def summarize(results_df):
    """
    对多次运行的结果进行分组，计算均值和标准差。
    
    Args:
        results_df (pd.DataFrame): 包含多次随机种子运行结果的DataFrame。
        
    Returns:
        pd.DataFrame: 包含均值和标准差的汇总DataFrame。
    """
    # 定义需要聚合的指标列
    metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'auc', 'duration_seconds']
    
    # 分组计算均值和标准差
    summary_mean = results_df.groupby(['model_name', 'week_cutoff'])[metrics].mean()
    summary_std = results_df.groupby(['model_name', 'week_cutoff'])[metrics].std()
    
    # 将均值和标准差合并到一个DataFrame中
    summary_df = pd.DataFrame()
    for metric in metrics:
        # 格式化为 "均值 ± 标准差" 的字符串格式
        summary_df[f'{metric}_mean_std'] = summary_mean[metric].round(4).astype(str) + ' ± ' + summary_std[metric].round(4).astype(str)
        
    return summary_df.reset_index()

def main():
    """
    主函数：加载数据，生成汇总表，并保存到新的CSV文件。
    """
    try:
        df = pd.read_csv('results.csv')
    except FileNotFoundError:
        print("错误: 未找到 'results.csv'。请先运行 train.py。")
        return
        
    print("原始结果 (前5行):")
    print(df.head())
    
    summary_table = summarize(df)
    
    print("\n生成的汇总表:")
    print(summary_table)
    
    # 保存汇总表
    summary_filename = 'results_summary.csv'
    summary_table.to_csv(summary_filename, index=False)
    print(f"\n汇总表已保存到: {summary_filename}")

if __name__ == '__main__':
    main()

