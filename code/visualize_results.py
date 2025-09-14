import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# 导入更新后的config
import config

def plot_performance_over_time_q2(results_df, metric, title, filename):
    """
    绘制指定性能指标随时间变化的曲线图 (Q2标准)。
    - 包含所有模型，包括消融研究的模型。
    - 自动绘制95%置信区间的误差带。
    """
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(14, 8))

    # 定义模型的顺序和样式以便于阅读
    model_order = [
        'MultimodalAttentionNet', 
        'NoAttentionModel', 
        'SequenceOnlyModel',
        'RandomForest',
        'LogisticRegression'
    ]
    
    # 使用seaborn绘制线图，它会自动处理重复运行的数据并计算置信区间
    sns.lineplot(
        data=results_df,
        x='week_cutoff',
        y=metric,
        hue='model_name',
        hue_order=model_order,
        style='model_name',
        style_order=model_order,
        markers=True,
        dashes=False,
        linewidth=2.5,
        markersize=8,
        ax=ax
    )

    # --- 美化图表 ---
    ax.set_title(title, fontsize=20, pad=20, weight='bold')
    ax.set_xlabel('Prediction Timepoint (Week Cutoff)', fontsize=15, labelpad=15)
    ax.set_ylabel(metric.replace('_', ' ').title(), fontsize=15, labelpad=15)
    ax.tick_params(axis='both', which='major', labelsize=13)
    max_week = results_df['week_cutoff'].max()
    ax.set_xticks(range(4, max_week + 1, 4))
    
    if metric == 'auc':
        ax.set_ylim(0.70, 1.0)
    else:
        ax.set_ylim(0.65, 1.0)

    legend = ax.legend(title='Model', fontsize=12, title_fontsize=14, shadow=True)
    legend.get_frame().set_alpha(0.9)
    ax.grid(True, which='both', linestyle='--', linewidth=0.6)
    sns.despine(ax=ax)

    # 保存图像到Q2标准的文件夹
    save_path = config.FIGURES_PATH / filename
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"Q2标准性能图表已保存到: {save_path}")
    plt.close(fig)


def main():
    """
    主函数：加载所有运行数据并生成所有Q2标准图表。
    """
    try:
        df = pd.read_csv(config.RESULTS_FILE)
    except FileNotFoundError:
        print(f"错误: 未找到结果文件 '{config.RESULTS_FILE}'。请先运行 train.py。")
        return
        
    config.FIGURES_PATH.mkdir(exist_ok=True)

    # 绘制AUC曲线图 (Q2标准)
    plot_performance_over_time_q2(
        results_df=df,
        metric='auc',
        title='Model AUC Performance vs. Prediction Timepoint (with 95% CI)',
        filename='auc_over_time_q2.png'
    )

    # 绘制F1分数曲线图 (Q2标准)
    plot_performance_over_time_q2(
        results_df=df,
        metric='f1_score',
        title='Model F1-Score vs. Prediction Timepoint (with 95% CI)',
        filename='f1_score_over_time_q2.png'
    )

if __name__ == '__main__':
    main()
