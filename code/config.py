from pathlib import Path
import os
import torch

# 路径配置（从仓库根运行）
DATA_PATH = Path('data/processed_oulad.pkl')
RESULTS_FILE = Path('results.csv')
FIGURES_PATH = Path('paper_figures')

# 数据字段与标识列
IDENTIFIER_COLS = ['id_student', 'code_module', 'code_presentation']
TARGET_VARIABLE = 'at_risk'

# 数据集切分与批大小
TEST_SIZE = 0.2
VAL_SIZE = 0.1
BATCH_SIZE = 256

# 训练超参数
LEARNING_RATE = 1e-3
EPOCHS = 30
EARLY_STOPPING_PATIENCE = 5
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 评估周次（与论文一致的九个时间点）
WEEKS_TO_EVALUATE = [4, 8, 12, 16, 20, 24, 28, 32, 36]

# 随机种子集合（默认5次以统计均值±标准差）
RANDOM_SEEDS = [42, 43, 44, 45, 46]

# 实验配置：深度模型与基线模型
EXPERIMENTS = {
    'MultimodalAttentionNet': {
        'model_type': 'pytorch',
        'params': {
            'static_input_dim': 0,  # 训练时由 data_loader 动态填充
            'seq_feature_dim': 2,
            'seq_hidden_dim': 64,
            'static_hidden_dim': 128,
            'dropout': 0.5,
        }
    },
    'NoAttentionModel': {
        'model_type': 'pytorch',
        'params': {
            'static_input_dim': 0,
            'seq_feature_dim': 2,
            'seq_hidden_dim': 64,
            'static_hidden_dim': 128,
            'dropout': 0.5,
        }
    },
    'SequenceOnlyModel': {
        'model_type': 'pytorch',
        'params': {
            'seq_feature_dim': 2,
            'seq_hidden_dim': 64,
            'dropout': 0.5,
        }
    },
    'LogisticRegression': {
        'model_type': 'sklearn',
        'params': {
            'max_iter': 1000,
        }
    },
    'RandomForest': {
        'model_type': 'sklearn',
        'params': {
            'n_estimators': 300,
            'max_depth': None,
            'random_state': 42,
        }
    },
}

# 快速模式：默认开启（可通过设置 FAST_RUN=0 关闭）。仅运行轻量级基线并减少迭代以尽快产出产物。
FAST_RUN = os.getenv('FAST_RUN', '1') == '1'
if FAST_RUN:
    # 快速模式：包含关键时间点以生成有意义的表格
    WEEKS_TO_EVALUATE = [8, 20, 36]  # 早期、中期、后期
    RANDOM_SEEDS = [42, 43]  # 两个种子以显示均值±标准差
    # 仅保留最稳定的基线模型
    EXPERIMENTS = {
        'LogisticRegression': EXPERIMENTS['LogisticRegression'],
    }


