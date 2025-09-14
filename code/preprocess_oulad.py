import pandas as pd
import numpy as np
from pathlib import Path
import pickle


def _load_with_fallback(file_path: Path, expected_cols: list[str]) -> pd.DataFrame:
    """Try to read with header; if it fails or columns don't match, read without header and assign column names."""
    try:
        df_try = pd.read_csv(file_path)
        # If the first column name is not one of our expected ones (or is an integer index), treat as headerless
        first_col = df_try.columns[0]
        if isinstance(first_col, int) or (str(first_col).lower() not in {c.lower() for c in expected_cols}):
            df = pd.read_csv(file_path, header=None, names=expected_cols)
        else:
            # Also fall back if the number of columns is incorrect
            if len(df_try.columns) != len(expected_cols):
                df = pd.read_csv(file_path, header=None, names=expected_cols)
            else:
                df = df_try
    except Exception:
        df = pd.read_csv(file_path, header=None, names=expected_cols)
    return df


def process_data(data_path: Path, output_path: Path):
    """
    Load and process the OULAD dataset, perform feature engineering, and save the results.
    """
    print("Starting to load raw data...")
    # 1. Load all necessary CSV files (compatible with headerless CSVs)
    student_info_cols = [
        'code_module', 'code_presentation', 'id_student', 'gender', 'region',
        'highest_education', 'imd_band', 'age_band', 'num_of_prev_attempts',
        'studied_credits', 'disability', 'final_result'
    ]
    student_vle_cols = [
        'code_module', 'code_presentation', 'id_student', 'id_site', 'date', 'sum_click'
    ]
    assessments_cols = [
        'code_module', 'code_presentation', 'id_assessment', 'assessment_type', 'date', 'weight'
    ]
    student_assessment_cols = [
        'id_assessment', 'id_student', 'date_submitted', 'is_banked', 'score'
    ]

    student_info = _load_with_fallback(data_path / 'studentInfo.csv', student_info_cols)
    student_vle = _load_with_fallback(data_path / 'studentVle.csv', student_vle_cols)
    assessments = _load_with_fallback(data_path / 'assessments.csv', assessments_cols)
    student_assessment = _load_with_fallback(data_path / 'studentAssessment.csv', student_assessment_cols)

    print("Data loading complete. Starting preprocessing...")

    # Standardize date columns (OULAD uses integer days)
    for df_, col in [
        (student_vle, 'date'),
        (assessments, 'date'),
        (student_assessment, 'date_submitted'),
    ]:
        if col in df_.columns:
            df_[col] = pd.to_numeric(df_[col], errors='coerce').astype('Int64')

    # 2. Define target variable 'at_risk': Fail/Withdrawn -> 1, otherwise -> 0
    student_info['at_risk'] = student_info['final_result'].isin(['Fail', 'Withdrawn']).astype(int)
    student_info = student_info.drop(columns=['final_result'])

    # 3. Process static features (one-hot encoding)
    static_features = student_info.copy()
    categorical_cols = ['gender', 'region', 'highest_education', 'imd_band', 'age_band', 'disability']
    existing_cats = [c for c in categorical_cols if c in static_features.columns]
    static_features = pd.get_dummies(static_features, columns=existing_cats, dummy_na=True)

    # 4. Engineer time-series features
    # 4.1 VLE clickstream data, aggregated weekly (OULAD 'date' is relative days, 7 days = 1 week)
    student_vle = student_vle.copy()
    if 'date' in student_vle.columns:
        student_vle['week'] = (student_vle['date'].astype('float') // 7).astype('Int64').fillna(0).astype(int)
    else:
        student_vle['week'] = 0

    if len(student_vle) > 0:
        weekly_clicks = (
            student_vle
            .groupby(['id_student', 'code_module', 'code_presentation', 'week'], as_index=False)['sum_click']
            .sum()
            .pivot_table(index=['id_student', 'code_module', 'code_presentation'],
                         columns='week', values='sum_click', fill_value=0)
        )
        weekly_clicks = pd.DataFrame(weekly_clicks)
        weekly_clicks.columns = [f'clicks_week_{col}' for col in weekly_clicks.columns]
        weekly_clicks = weekly_clicks.reset_index()
    else:
        weekly_clicks = student_vle[['id_student', 'code_module', 'code_presentation']].drop_duplicates()

    # 4.2 Assessment score data, aggregated weekly (using assessment weights to calculate a weighted score)
    # Safely merge weights and submission dates
    # Assessment metadata needs module and presentation to aggregate by student-module-presentation
    assess_meta = assessments[['id_assessment', 'weight', 'code_module', 'code_presentation']].copy()
    sa = student_assessment.merge(assess_meta, on='id_assessment', how='left')

    # Treat missing weights as 0 (rare cases)
    sa['weight'] = sa['weight'].fillna(0)
    # Calculate submission week
    if 'date_submitted' in sa.columns:
        sa['week_submitted'] = (pd.to_numeric(sa['date_submitted'], errors='coerce').fillna(0).astype(float) // 7).astype(int)
    else:
        sa['week_submitted'] = 0
    # Calculate weighted score
    sa['weighted_score'] = sa['score'].fillna(0) * (sa['weight'] / 100.0)

    if len(sa) > 0:
        weekly_scores = (
            sa
            .groupby(['id_student', 'code_module', 'code_presentation', 'week_submitted'], as_index=False)['weighted_score']
            .sum()
            .pivot_table(index=['id_student', 'code_module', 'code_presentation'],
                         columns='week_submitted', values='weighted_score', fill_value=0)
        )
        weekly_scores = pd.DataFrame(weekly_scores)
        weekly_scores.columns = [f'score_week_{col}' for col in weekly_scores.columns]
        weekly_scores = weekly_scores.reset_index()
    else:
        weekly_scores = sa[['id_student', 'code_module', 'code_presentation']].drop_duplicates()

    print("Feature engineering complete. Merging data...")
    # 5. Merge all data: combine static and time-series features
    df = static_features.merge(weekly_clicks, on=['id_student', 'code_module', 'code_presentation'], how='left')
    df = df.merge(weekly_scores, on=['id_student', 'code_module', 'code_presentation'], how='left')

    # Fill NaNs that may have resulted from merges
    df = df.fillna(0)

    print(f"Data merging complete. Final dataset shape: {df.shape}")

    # 6. Save the results
    with open(output_path, 'wb') as f:
        pickle.dump(df, f)
    print(f"Processed data saved to: {output_path}")


if __name__ == '__main__':
    # By default, read from the anonymisedData directory in the current repository
    DATA_PATH = Path('./anonymisedData')
    # And output to the ./data directory
    OUTPUT_PATH = Path('./data/processed_oulad.pkl')

    # Ensure the output directory exists
    OUTPUT_PATH.parent.mkdir(exist_ok=True, parents=True)

    process_data(DATA_PATH, OUTPUT_PATH)



