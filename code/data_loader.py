# data_loader.py
# Handles data loading, preprocessing, and slicing by week

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import TensorDataset, DataLoader
import torch
import config

def prepare_data_for_models(week_cutoff, seed):
    """
    Loads, slices, and prepares data for all models.
    Returns a dictionary containing data for sklearn and pytorch, along with feature dimensions.
    """
    # 1. Load the full dataset
    df = pd.read_pickle(config.DATA_PATH)

    # 2. Identify static and sequential feature columns
    all_cols = df.columns
    static_cols = [c for c in all_cols if not c.startswith('clicks_week_') and not c.startswith('score_week_') and c not in config.IDENTIFIER_COLS + [config.TARGET_VARIABLE]]
    
    # 3. Split into train, validation, and test sets by student ID to prevent leakage
    unique_students = df[config.IDENTIFIER_COLS].drop_duplicates().reset_index(drop=True)
    
    train_val_students, test_students = train_test_split(
        unique_students, 
        test_size=config.TEST_SIZE, 
        random_state=seed
    )
    train_students, val_students = train_test_split(
        train_val_students, 
        test_size=config.VAL_SIZE / (1 - config.TEST_SIZE), 
        random_state=seed
    )

    # 4. Helper function to create datasets
    def _create_dataset(student_group, scaler_static=None, scaler_seq=None):
        # Merge to get all records for this student group
        df_subset = pd.merge(student_group, df, on=config.IDENTIFIER_COLS, how='inner')
        
        y = df_subset[config.TARGET_VARIABLE].values
        X_static = df_subset[static_cols].values

        # Prepare sequential data
        seq_len = week_cutoff + 1
        X_seq = np.zeros((len(df_subset), seq_len, 2), dtype=np.float32)
        for week in range(seq_len):
            clicks_col = f'clicks_week_{week}'
            score_col = f'score_week_{week}'
            if clicks_col in df.columns:
                X_seq[:, week, 0] = df_subset[clicks_col].values
            if score_col in df.columns:
                X_seq[:, week, 1] = df_subset[score_col].values

        # Feature scaling
        if scaler_static is None: # Training set
            scaler_static = StandardScaler().fit(X_static)
            scaler_seq = StandardScaler().fit(X_seq.reshape(-1, X_seq.shape[-1]))
        
        X_static_scaled = scaler_static.transform(X_static)
        X_seq_scaled = scaler_seq.transform(X_seq.reshape(-1, X_seq.shape[-1])).reshape(X_seq.shape)
        
        return X_static_scaled, X_seq_scaled, y, scaler_static, scaler_seq

    # 5. Generate training, validation, and test set data
    X_static_train, X_seq_train, y_train, scaler_static, scaler_seq = _create_dataset(train_students)
    X_static_val, X_seq_val, y_val, _, _ = _create_dataset(val_students, scaler_static, scaler_seq)
    X_static_test, X_seq_test, y_test, _, _ = _create_dataset(test_students, scaler_static, scaler_seq)
    
    # 6. Prepare flattened data for Sklearn
    def _flatten_features(X_static, X_seq):
        # Simply sum sequential features as an aggregation method
        X_seq_agg = X_seq.sum(axis=1)
        return np.concatenate([X_static, X_seq_agg], axis=1)

    X_train_flat = _flatten_features(X_static_train, X_seq_train)
    X_val_flat = _flatten_features(X_static_val, X_seq_val)
    X_test_flat = _flatten_features(X_static_test, X_seq_test)
    
    # 7. Create DataLoaders for PyTorch
    def _create_dataloader(X_static, X_seq, y, shuffle=False):
        dataset = TensorDataset(
            torch.tensor(X_static, dtype=torch.float32),
            torch.tensor(X_seq, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32)
        )
        return DataLoader(dataset, batch_size=config.BATCH_SIZE, shuffle=shuffle)

    train_loader = _create_dataloader(X_static_train, X_seq_train, y_train, shuffle=True)
    val_loader = _create_dataloader(X_static_val, X_seq_val, y_val)
    test_loader = _create_dataloader(X_static_test, X_seq_test, y_test)
    
    # 8. Prepare the final dictionary to return
    data_dict = {
        'pytorch': {
            'train': train_loader,
            'val': val_loader,
            'test': test_loader
        },
        'sklearn': {
            'train': (X_train_flat, y_train),
            'val': (X_val_flat, y_val),
            'test': (X_test_flat, y_test)
        },
        'metadata': {
            'static_input_dim': X_static_train.shape[1],
            'seq_feature_dim': X_seq_train.shape[2]
        },
        # Add test student IDs for analysis
        'test_student_ids': test_students
    }
    
    return data_dict
