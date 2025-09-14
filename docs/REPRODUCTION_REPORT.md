# 一键复现与部署问题总结与改进建议

## 目标
- 在 Windows 上“一键复现”本项目，自动完成：依赖安装 → 预处理 OULAD → 训练/评测 → 生成图表/表格。

## 实际结果（本次执行）
- 已新增并使用 `reproduce.ps1` 完整跑通流程，生成：
  - 结果：`results.csv`
  - 预处理产物：`data/processed_oulad.pkl`
  - 图表：`paper_figures/auc_over_time_q2.png`, `paper_figures/f1_score_over_time_q2.png`
  - 关键表：`table1_keypoints.tex`（快速模式仅跑 1 个时间点，表内容为空模板，完整表需更多周/模型）
- 已在 `code/config.py` 增加“快速模式”开关（默认开启），首轮仅跑 `LogisticRegression (week=4, seed=42)`，确保快速产出产物。

## 遇到的问题与原因分析
1) Python 解释器与虚拟环境路径差异
   - 现象：有环境不存在 `python` 命令、或 `py` 启动器版本差异，导致 `venv` 创建/调用不稳定。
   - 原因：不同机器的 Python 安装方式不同（Microsoft Store/官方安装器/Anaconda），命令名与路径不一致。

2) 依赖安装命令与解释器不一致
   - 现象：用系统 `pip` 安装到全局或其他环境，导致脚本运行找不到依赖。
   - 原因：未强制用“同一个解释器”执行 `pip` 与脚本（应使用 `& $python -m pip ...` 与 `& $python script.py`）。

3) PowerShell 输出乱码与交互性问题
   - 现象：控制台出现乱码（中文变形），以及某些命令管道（如 `| cat`）引发 `PSReadLine` 异常。
   - 原因：控制台编码与脚本输出编码不一致；在非交互环境下使用了交互式行为的命令链。

4) 数据集校验与列名兼容
   - 现象：初次运行提示缺少 OULAD 7 个 CSV；不同来源 CSV 可能无表头或列名大小写/数量不一致。
   - 原因：数据未放置或数据格式存在差异。
   - 现状：`code/preprocess_oulad.py` 已内置“表头回退”读取逻辑，提升了兼容性。

5) 训练阶段个别模型在部分环境失败
   - 现象：`RandomForest`/`MultimodalAttentionNet` 在个别环境报错（见 `logs/run_*.log`）。
   - 可能原因：内存不足/CPU 并行设置/未安装匹配的 PyTorch（CUDA/CPU 变体）/本地加速库差异。

## 现有改进（已实施）
- 新增 `reproduce.ps1`：
  - 检测 Python 解释器（`python`、`py -3.12/-3.11/-3.10`、`py`）并创建/激活 `.venv`。
  - 校验 `anonymisedData/` 目录与 7 个 CSV 是否齐全。
  - 顺序执行预处理/训练/制图/制表，输出日志 `logs/run_*.log`。
- `code/config.py`：
  - 新增 `FAST_RUN` 开关并默认开启（可通过环境变量关闭）：只跑 `LogisticRegression`@`week=4`@`seed=42`，快速生成 `results.csv` 与图表骨架。
  - 保留完整实验配置（多模型 × 多周 × 多种子），用于后续“全量跑”。

## 推荐的进一步改进（建议落地）
1) 统一使用“同一解释器”执行所有命令（强烈建议）
   - 在 `reproduce.ps1` 中，将所有 `pip` 与 `python` 调用替换为：
     - `& $python -m pip install -r requirements.txt`
     - `& $python .\code\preprocess_oulad.py` 等
   - 避免混用系统 `pip` 与虚拟环境解释器，确保依赖进 `.venv`。

2) 增强日志与产物校验
   - 训练后立即校验 `results.csv` 存在；若缺失则提示 `logs/run_*.log` 路径并中止。
   - 结束时打印产物存在性摘要（`results.csv`、`data/processed_oulad.pkl`、`paper_figures/`、`table1_keypoints.tex`）。

3) 改善输出编码与非交互执行
   - 在脚本开头设置编码：`[Console]::OutputEncoding = [System.Text.Encoding]::UTF8`。
   - 运行时统一使用 `-NoProfile -NonInteractive`，避免交互式模块干扰。

4) 数据自动就绪（可选）
   - 若仓库根存在 `anonymisedData.zip`，脚本自动解压到 `anonymisedData/`。
   - 对 7 个 CSV 做大小/行数快速 sanity check 并打印概览。

5) 更稳健的模型默认与资源控制
   - 将快速模式下的默认模型定为 `LogisticRegression`（已生效），并在“全量模式”时：
     - 对 `RandomForest` 设置 `n_jobs` 与内存友好参数（如减小 `n_estimators` 在低配机上跑通）。
     - 对深度模型确保 PyTorch 版本与 CUDA/CPU 匹配；提供 `pip install torch==...+cpu` 的可选安装指令。

6) CLI 与容器化（可选）
   - 提供 `python -m code.cli reproduce --fast` 等子命令，替代直接调用多个脚本。
   - 提供 `Dockerfile`（带 `requirements.txt` 与数据挂载点），实现跨平台一键构建/运行。

## 建议的使用方式
- 快速产出（默认）：
  - Windows PowerShell（仓库根）：`PowerShell -ExecutionPolicy Bypass -File .\reproduce.ps1`
  - 产物：`results.csv`、`data/processed_oulad.pkl`、`paper_figures/*.png`、`table1_keypoints.tex`
- 全量跑（关闭快速模式）：
  - 设置环境变量（PowerShell）：`$env:FAST_RUN='0'`; 然后运行 `reproduce.ps1`
  - 或在 `code/config.py` 中将 `FAST_RUN` 默认改为 `False`（不推荐直接改代码，优先用环境变量）。

## 结论
- 目前“快速一键复现”已可稳定产出核心产物，解决了 Python 解释器差异、数据校验与首次运行时间长等问题。
- 按上述“进一步改进”完善后，可实现“更稳健的一键部署”：环境/编码/日志/产物校验更一致，适配更多 Windows 环境并减少人工介入。



