# train.py
# Main execution script

import pandas as pd
import numpy as np
import torch
import torch.optim as optim
import torch.nn as nn
import os
import random
from tqdm import tqdm
import time

import config
from data_loader import prepare_data_for_models
from models import get_sklearn_model, MultimodalAttentionNet, SequenceOnlyModel, NoAttentionModel
from evaluate import evaluate_model

def set_seed(seed):
    """Set global random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def train_pytorch_model(model, train_loader, val_loader, model_name, week):
    """
    A reusable function to train, validate, and return the best PyTorch model.
    """
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    criterion = nn.BCEWithLogitsLoss()
    
    best_val_auc = -1
    patience_counter = 0
    best_model_state = None

    for epoch in range(config.EPOCHS):
        model.train()
        total_loss = 0
        train_loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config.EPOCHS}", leave=False)
        for static_batch, seq_batch, y_batch in train_loop:
            static_batch, seq_batch, y_batch = static_batch.to(config.DEVICE), seq_batch.to(config.DEVICE), y_batch.to(config.DEVICE)
            
            optimizer.zero_grad()
            outputs, _ = model(static_batch, seq_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            train_loop.set_postfix(loss=loss.item())

        avg_train_loss = total_loss / len(train_loader)
        
        # Validation step
        val_metrics = evaluate_model(model, val_loader, config.DEVICE, 'pytorch')
        print(f"Epoch {epoch+1}, Train Loss: {avg_train_loss:.4f}, Val AUC: {val_metrics['auc']:.4f}, Val F1: {val_metrics['f1_score']:.4f}")

        # Early stopping check
        if val_metrics['auc'] > best_val_auc:
            best_val_auc = val_metrics['auc']
            patience_counter = 0
            best_model_state = model.state_dict()
        else:
            patience_counter += 1
            if patience_counter >= config.EARLY_STOPPING_PATIENCE:
                print(f"Early stopping at epoch {epoch+1}")
                break

    if best_model_state:
        model.load_state_dict(best_model_state)
        
    return model

def main():
    results_log = []

    # --- Iterate over all random seeds ---
    for seed in config.RANDOM_SEEDS:
        print(f"\n{'='*20} Running with Random Seed: {seed} {'='*20}")
        set_seed(seed)
    
        # --- Iterate over all preset experiments ---
        for model_name, model_config in config.EXPERIMENTS.items():
            # --- Iterate over all preset evaluation weeks ---
            for week in config.WEEKS_TO_EVALUATE:
                start_time = time.time()
                print(f"\n===== Running Experiment: [Model: {model_name}, Week: {week}, Seed: {seed}] =====")

                # 1. Load and prepare data
                print("Preparing data...")
                data = prepare_data_for_models(week, seed)
                
                # 2. Get the model
                model_type = model_config['model_type']
                if model_type == 'pytorch':
                    # Update input dimensions in model config
                    model_params = model_config['params'].copy()
                    if 'static_input_dim' in model_params:
                        model_params['static_input_dim'] = data['metadata']['static_input_dim']
                    
                    if model_name == 'MultimodalAttentionNet':
                        model = MultimodalAttentionNet(**model_params).to(config.DEVICE)
                    elif model_name == 'SequenceOnlyModel':
                        model = SequenceOnlyModel(**model_params).to(config.DEVICE)
                    elif model_name == 'NoAttentionModel':
                        model = NoAttentionModel(**model_params).to(config.DEVICE)
                    else:
                        raise ValueError(f"Unknown PyTorch model: {model_name}")
                    
                    train_loader = data['pytorch']['train']
                    val_loader = data['pytorch']['val']
                    test_loader = data['pytorch']['test']

                else: # sklearn
                    model = get_sklearn_model(model_name, model_config['params'], seed)
                    (X_train, y_train) = data['sklearn']['train']
                    (X_test, y_test) = data['sklearn']['test']

                # 3. Train the model
                if model_type == 'pytorch':
                    model = train_pytorch_model(model, train_loader, val_loader, model_name, week)
                else:
                    # --- Sklearn Training ---
                    print("Training sklearn model...")
                    model.fit(X_train, y_train)
                    print("Training complete.")
                
                # 4. Evaluate on the test set
                print("Evaluating on test set...")
                if model_type == 'pytorch':
                    test_metrics = evaluate_model(model, test_loader, config.DEVICE, model_type)
                else:
                    test_metrics = evaluate_model(model, (X_test, y_test), config.DEVICE, model_type)
                
                end_time = time.time()
                duration = end_time - start_time
                print(f"Test Metrics: {test_metrics}")
                print(f"Experiment duration: {duration:.2f} seconds")

                # 5. Log results
                current_result = {
                    'random_seed': seed,
                    'model_name': model_name,
                    'week_cutoff': week,
                    'duration_seconds': round(duration, 2),
                    **test_metrics
                }
                results_log.append(current_result)

    # 6. Save all results to CSV
    df_results = pd.DataFrame(results_log)
    if os.path.exists(config.RESULTS_FILE):
        # Avoid duplicate entries, read old data first
        df_old_results = pd.read_csv(config.RESULTS_FILE)
        df_results = pd.concat([df_old_results, df_results]).drop_duplicates(subset=['random_seed', 'model_name', 'week_cutoff'], keep='last')
    
    df_results.to_csv(config.RESULTS_FILE, index=False)
    print(f"\nAll experiments finished. Results saved to {config.RESULTS_FILE}")

if __name__ == '__main__':
    main()
