# analyze_attention.py
# Responsible for extracting, visualizing, and analyzing model attention weights for case studies.

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Import modules from our project
import config
from data_loader import prepare_data_for_models
from models import MultimodalAttentionNet
from train import train_pytorch_model, set_seed

def get_predictions_and_attention(model, data_loader, device):
    """
    Run the model on the test set and return true labels, predicted probabilities, and attention weights for all samples.
    """
    model.eval()
    model.to(device)
    
    all_y_true = []
    all_y_proba = []
    all_attentions = []

    with torch.no_grad():
        for static_batch, seq_batch, y_batch in data_loader:
            static_batch, seq_batch = static_batch.to(device), seq_batch.to(device)
            
            logits, attention_weights = model(static_batch, seq_batch)
            probabilities = torch.sigmoid(logits).squeeze()

            all_y_true.extend(y_batch.cpu().numpy())
            all_y_proba.extend(probabilities.cpu().numpy())
            all_attentions.extend(attention_weights.cpu().numpy())
            
    return np.array(all_y_true), np.array(all_y_proba), np.array(all_attentions)


def plot_attention_heatmap(attention_weights, student_info, title, filename):
    """
    Plot a heatmap for a single student's attention weights.
    """
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(14, 2.5))
    
    heatmap_data = attention_weights.reshape(1, -1)
    
    sns.heatmap(
        heatmap_data,
        ax=ax,
        cmap="viridis",
        cbar_kws={'label': 'Attention Weight'},
        annot=True,
        fmt=".2f",
        linewidths=.5
    )
    
    student_id = student_info['id_student']
    ax.set_title(title, fontsize=16, pad=20, weight='bold')
    ax.set_xlabel('Week of Course', fontsize=12)
    ax.set_ylabel(f"Student ID: {student_id}", fontsize=12, rotation=0, labelpad=80)
    
    ax.set_xticks(np.arange(len(attention_weights)) + 0.5)
    ax.set_xticklabels(np.arange(len(attention_weights)))
    ax.set_yticks([])

    # Use the path from config
    config.FIGURES_PATH.mkdir(exist_ok=True)
    save_path = config.FIGURES_PATH / filename
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"Attention heatmap saved to: {save_path}")
    plt.close(fig)

def plot_aggregated_attention(df, title, filename):
    """
    Calculate and plot the average attention curves for "at-risk" and "not at-risk" student groups.
    """
    at_risk_df = df[df['true_label'] == 1]
    not_at_risk_df = df[df['true_label'] == 0]

    if at_risk_df.empty or not_at_risk_df.empty:
        print("Warning: Could not generate aggregated attention plot because one class is missing in the test set.")
        return

    mean_risk_attention = np.mean(np.vstack(at_risk_df['attention_weights'].values), axis=0)
    mean_no_risk_attention = np.mean(np.vstack(not_at_risk_df['attention_weights'].values), axis=0)
    
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(14, 7))
    
    weeks = np.arange(len(mean_risk_attention))
    
    sns.lineplot(x=weeks, y=mean_risk_attention, ax=ax, label=f'At-Risk Students (N={len(at_risk_df)})', linewidth=2.5, marker='o')
    sns.lineplot(x=weeks, y=mean_no_risk_attention, ax=ax, label=f'Not At-Risk Students (N={len(not_at_risk_df)})', linewidth=2.5, marker='o')

    ax.set_title(title, fontsize=20, pad=20, weight='bold')
    ax.set_xlabel('Week of Course', fontsize=15, labelpad=15)
    ax.set_ylabel('Average Attention Weight', fontsize=15, labelpad=15)
    ax.tick_params(axis='both', which='major', labelsize=13)
    ax.legend(title='Student Group', fontsize=12, title_fontsize=14)
    ax.grid(True, which='both', linestyle='--', linewidth=0.6)
    sns.despine(ax=ax)
    
    ax.set_xlim(0, len(weeks) - 1)
    
    config.FIGURES_PATH.mkdir(exist_ok=True)
    save_path = config.FIGURES_PATH / filename
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"Aggregated attention plot saved to: {save_path}")
    plt.close(fig)

def main():
    """
    Main execution function
    """
    set_seed(config.RANDOM_SEEDS[0])
    
    WEEK_FOR_ANALYSIS = 36
    MODEL_NAME = 'MultimodalAttentionNet'
    
    print(f"Starting attention analysis based on data from week {WEEK_FOR_ANALYSIS}...")

    data = prepare_data_for_models(WEEK_FOR_ANALYSIS, seed=config.RANDOM_SEEDS[0])
    model_config = config.EXPERIMENTS[MODEL_NAME]
    
    model_params = model_config['params'].copy()
    model_params['static_input_dim'] = data['metadata']['static_input_dim']
    model = MultimodalAttentionNet(**model_params).to(config.DEVICE)
    
    print("Training model for analysis...")
    trained_model = train_pytorch_model(
        model, 
        data['pytorch']['train'], 
        data['pytorch']['val'],
        MODEL_NAME,
        WEEK_FOR_ANALYSIS
    )

    print("Getting predictions and attention weights from the test set...")
    test_loader = data['pytorch']['test']
    y_true, y_proba, attentions = get_predictions_and_attention(trained_model, test_loader, config.DEVICE)
    y_pred = (y_proba > 0.5).astype(int)

    test_student_info_df = data['test_student_ids'].copy().reset_index(drop=True)
    test_student_info_df['true_label'] = y_true
    test_student_info_df['predicted_label'] = y_pred
    test_student_info_df['predicted_proba'] = y_proba
    test_student_info_df['attention_weights'] = list(attentions)

    # --- 6. Generate aggregated attention plot (macro-level analysis) ---
    print("\nGenerating aggregated attention plot...")
    plot_aggregated_attention(
        df=test_student_info_df,
        title=f'Aggregated Attention Patterns (Analysis at Week {WEEK_FOR_ANALYSIS})',
        filename='attention_aggregated.png'
    )

    # --- 7. Select cases for analysis and visualization (micro-level analysis) ---
    print("\nSelecting cases and generating visualizations...")
    
    tp_cases = test_student_info_df[(test_student_info_df['true_label'] == 1) & (test_student_info_df['predicted_label'] == 1)]
    if not tp_cases.empty:
        tp_case = tp_cases.iloc[0]
        plot_attention_heatmap(
            attention_weights=tp_case['attention_weights'],
            student_info=tp_case,
            title=f"Attention Analysis (True Positive)\nActual: At-Risk, Predicted: At-Risk (Prob: {tp_case['predicted_proba']:.2f})",
            filename=f"attention_TP_student_{tp_case['id_student']}.png"
        )
    
    tn_cases = test_student_info_df[(test_student_info_df['true_label'] == 0) & (test_student_info_df['predicted_label'] == 0)]
    if not tn_cases.empty:
        tn_case = tn_cases.iloc[0]
        plot_attention_heatmap(
            attention_weights=tn_case['attention_weights'],
            student_info=tn_case,
            title=f"Attention Analysis (True Negative)\nActual: Not At-Risk, Predicted: Not At-Risk (Prob: {tn_case['predicted_proba']:.2f})",
            filename=f"attention_TN_student_{tn_case['id_student']}.png"
        )

    fn_cases = test_student_info_df[(test_student_info_df['true_label'] == 1) & (test_student_info_df['predicted_label'] == 0)]
    if not fn_cases.empty:
        fn_case = fn_cases.iloc[0]
        plot_attention_heatmap(
            attention_weights=fn_case['attention_weights'],
            student_info=fn_case,
            title=f"Attention Analysis (False Negative)\nActual: At-Risk, Predicted: Not At-Risk (Prob: {fn_case['predicted_proba']:.2f})",
            filename=f"attention_FN_student_{fn_case['id_student']}.png"
        )

    print("\nAttention analysis complete!")

if __name__ == '__main__':
    main()
