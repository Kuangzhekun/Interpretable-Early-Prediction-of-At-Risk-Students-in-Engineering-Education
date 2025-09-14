# models.py
# 定义所有模型架构

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import config

# --- PyTorch 模型 ---

class AttentionFusion(nn.Module):
    """
    加性注意力融合层
    """
    def __init__(self, static_dim, sequence_dim):
        super().__init__()
        self.query_proj = nn.Linear(static_dim, sequence_dim)
        self.tanh = nn.Tanh()
        self.scorer = nn.Linear(sequence_dim, 1)

    def forward(self, static_query, seq_keys):
        # static_query: [batch, static_dim]
        # seq_keys: [batch, seq_len, sequence_dim]

        # 1. 将静态查询投影到与序列键相同的维度
        projected_query = self.query_proj(static_query).unsqueeze(1)  # [batch, 1, sequence_dim]

        # 2. 计算注意力分数（加性注意力）
        sum_vector = self.tanh(projected_query + seq_keys)  # [batch, seq_len, sequence_dim]
        attention_scores = self.scorer(sum_vector).squeeze(-1)  # [batch, seq_len]

        # 3. 计算注意力权重
        attention_weights = F.softmax(attention_scores, dim=1)  # [batch, seq_len]

        # 4. 计算上下文向量
        context_vector = torch.sum(attention_weights.unsqueeze(-1) * seq_keys, dim=1)  # [batch, sequence_dim]

        return context_vector, attention_weights


class MultimodalAttentionNet(nn.Module):
    def __init__(self, static_input_dim, seq_feature_dim, seq_hidden_dim=64, static_hidden_dim=128, dropout=0.5):
        super().__init__()
        # 1. 静态编码器 (MLP)
        self.static_encoder = nn.Sequential(
            nn.Linear(static_input_dim, static_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(static_hidden_dim, static_hidden_dim),
        )

        # 2. 序列编码器 (GRU)
        self.sequence_encoder = nn.GRU(
            input_size=seq_feature_dim,
            hidden_size=seq_hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )

        # 注意力融合层输入维度（双向）
        gru_output_dim = seq_hidden_dim * 2

        # 3. 基于注意力的融合
        self.attention_fusion = AttentionFusion(static_hidden_dim, gru_output_dim)

        # 4. 分类器
        self.classifier = nn.Sequential(
            nn.Linear(gru_output_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),  # 输出一个logit
        )

    def forward(self, static_features, sequence_features):
        # 1. 编码静态特征
        static_embedding = self.static_encoder(static_features)

        # 2. 编码序列特征
        # sequence_features: [batch, seq_len, num_features]
        seq_outputs, _ = self.sequence_encoder(sequence_features)

        # 3. 融合
        context_vector, attention_weights = self.attention_fusion(static_embedding, seq_outputs)

        # 4. 分类
        logits = self.classifier(context_vector)

        return logits.squeeze(-1), attention_weights


# --- 消融研究模型 ---

class SequenceOnlyModel(nn.Module):
    """一个只使用序列数据的基准GRU模型"""
    def __init__(self, seq_feature_dim, seq_hidden_dim=64, dropout=0.5):
        super().__init__()
        self.sequence_encoder = nn.GRU(
            input_size=seq_feature_dim,
            hidden_size=seq_hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        gru_output_dim = seq_hidden_dim * 2
        self.classifier = nn.Sequential(
            nn.Linear(gru_output_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, static_features, sequence_features):
        # 静态特征在此模型中被忽略
        _, last_hidden = self.sequence_encoder(sequence_features)
        # last_hidden 的形状是 (num_layers*num_directions, batch, hidden_size)
        # 我们需要拼接两个方向的最后隐藏状态
        forward_last = last_hidden[-2,:,:] # 前向GRU的最后一个隐藏状态
        backward_last = last_hidden[-1,:,:] # 后向GRU的最后一个隐藏状态
        final_hidden_state = torch.cat((forward_last, backward_last), dim=1)
        
        logits = self.classifier(final_hidden_state)
        # 返回与主模型一致的输出格式 (logits, attention_weights)
        return logits.squeeze(-1), None

class NoAttentionModel(nn.Module):
    """一个没有注意力机制，简单拼接特征的模型"""
    def __init__(self, static_input_dim, seq_feature_dim, seq_hidden_dim=64, static_hidden_dim=128, dropout=0.5):
        super().__init__()
        self.static_encoder = nn.Sequential(
            nn.Linear(static_input_dim, static_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.sequence_encoder = nn.GRU(
            input_size=seq_feature_dim,
            hidden_size=seq_hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        gru_output_dim = seq_hidden_dim * 2
        combined_dim = static_hidden_dim + gru_output_dim
        
        self.classifier = nn.Sequential(
            nn.Linear(combined_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, static_features, sequence_features):
        static_embedding = self.static_encoder(static_features)
        _, last_hidden = self.sequence_encoder(sequence_features)
        forward_last = last_hidden[-2,:,:]
        backward_last = last_hidden[-1,:,:]
        sequence_embedding = torch.cat((forward_last, backward_last), dim=1)
        
        combined_features = torch.cat((static_embedding, sequence_embedding), dim=1)
        logits = self.classifier(combined_features)
        return logits.squeeze(-1), None

# --- Scikit-learn 基线模型 ---
def get_sklearn_model(model_name, params, seed):
    """根据名称和参数返回一个Sklearn模型实例"""
    if model_name == 'LogisticRegression':
        return LogisticRegression(**params, random_state=seed)
    elif model_name == 'RandomForest':
        return RandomForestClassifier(**params, random_state=seed)
    else:
        raise ValueError(f"Unknown sklearn model: {model_name}")



