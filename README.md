# 脂溶性（logD）预测：从 SMILES 到分子表示的建模

## 1. 任务简介

本任务使用老师提供的 `Lipophilicity.csv`，目标是建立模型：输入分子的 SMILES 字符串，预测其实验测得的脂溶性 logD（表中字段 `exp`）。

本次实际完成的工作包括：对原始数据进行逐列检查并找出其中埋设的脏数据，完成清洗与去重，用 RDKit 把分子转换为分子描述符与组合分子指纹，以 Bemis–Murcko 骨架划分训练集和验证集，训练均值基线、线性回归和随机森林模型并比较 RMSE/MAE/R²，再依据文献思路改进输入表示，最后编写可读取带标签 `test.csv` 的推理与检验脚本。所有代码、环境配置和运行报告均在本仓库 `zhaoyuqing` 分支中。

## 2. 数据集检查与预处理

原始数据共 4200 行，包含三列：`CMPD_CHEMBLID`（化合物编号）、`exp`（logD 实验值）、`smiles`（分子结构）。完整检查报告见 `lipophilicity/reports/data_check_report.txt`。

数据不能直接使用，主要问题如下：

- 2 行 `exp` 无效：一行是空值（`CHEMBL_BLANK_EXP`），一行写成文本 `definitely_wrong`（`CHEMBL_BAD_EXP_TEXT`）。
- 1 行 `exp` 为极端异常值 `999999.0`（`CHEMBL_BAD_EXP_EXTREME`）。该值会把均值和标准差彻底带偏，并使 IQR 规则误报 25 个异常值。
- 1 行 `smiles` 缺失；2 行 SMILES 无法被 RDKit 解析（`not_a_smiles`、`C1(CC`）。
- 2 行 SMILES 长度异常：6000 字符（`CHEMBL_HUGE_1`）和 4612 字符（`CHEMBL_HUGE_2`）。
- 410 个重复的 `CMPD_CHEMBLID`，415 个重复的 SMILES；规范化后还有 4 行出现“同一分子、不同 exp”的标签冲突。

预处理规则（`lipophilicity/preprocess.py`）：删除 exp 缺失或非数值的行；删除 |exp| > 10 的行；删除 SMILES 缺失、长度 > 500 字符或 RDKit 无法解析的行；用 RDKit 将 SMILES 规范化为 canonical SMILES；对同一 canonical SMILES，若 exp 标签冲突则整组删除，否则保留一行。清洗后得到 3778 行、2214 个不同骨架的数据集，统计见 `reports/cleaning_stats.json`。

## 3. 分子表示与输入处理

模型不能直接读取 SMILES 字符串，因此先用 RDKit 解析分子，再计算 26 个分子描述符，包括分子量类（MolWt、ExactMolWt 等）、疏水/极性类（MolLogP、TPSA、MolMR）、氢键与可旋转键类（NumHDonors、NumHAcceptors、NumRotatableBonds）、环与复杂度类（RingCount、NumAromaticRings、BertzCT、BalabanJ 等）。在文献启发下，还额外生成 167 位 MACCS keys 与 1024 位 ECFP4 圆形指纹，拼接成 1191 位组合指纹，与描述符合并后作为最终模型的输入（详见第 5 节）。这些处理全部在 CPU 上完成，不需要 GPU。

速度方面，当前做法是每个分子只计算一次特征，清洗后的数据保存为 CSV 供后续脚本复用；随机森林设置 `n_jobs=-1` 使用多核。若要进一步优化，可把特征矩阵缓存为 `.npy` 文件，避免每次重新计算，这一步尚未实现。

## 4. Baseline 模型

选择三个简单模型作为起点：

- 均值预测器（DummyRegressor）：永远预测训练集 exp 的平均值，作为必须被打败的平凡基线。
- 线性回归：特征少、训练快、系数可解释，适合作为第一个真实模型。
- 随机森林：能捕捉描述符与 logD 之间的非线性关系，作为性能更强的基线。

选择它们作为 baseline 是因为它们几乎不需要调参，能快速验证“分子表示 → logD”这条管线是否可行，并为后续复杂模型提供可比较的参照。

## 5. 文献启发与模型设计

我阅读的文献是 Liangxu Xie 等人 2020 年发表在 *Frontiers in Pharmacology* 上的《Improvement of Prediction Performance With Conjoint Molecular Fingerprint in Deep Learning》（DOI: 10.3389/fphar.2020.606668）。选这篇是因为它正好在 logP 这个相近任务上比较了不同分子表示方式，而且用到了随机森林，比较容易迁移到我的实验里。

这篇文章的出发点是：单一的分子表示往往只编码了结构信息的一部分。MACCS keys 是预定义的结构钥匙，更擅长描述某些官能团是否存在；ECFP 是圆形指纹，更擅长捕捉局部原子环境。作者把这两种互补的指纹直接拼接成 conjoint fingerprint，再分别用随机森林、SVR、XGBoost、LSTM 和 DNN 去预测 logP。他们的结果显示，在多数模型中，组合指纹都比单独使用其中一种指纹误差更低，甚至优于把两个单模型的预测结果做集成。

我没有复现文章中的深度神经网络，只保留了最核心、也最容易验证的一点——“拼接互补表示”。具体做法是：用 RDKit 生成 167 位 MACCS keys 和半径 2、1024 位的 ECFP4，拼接成 1191 维组合指纹；再和我原有的 26 个物化描述符合并，得到 1217 维输入，喂给与 baseline 完全相同的随机森林。这样改动很小，但可以直接检验作者的结论在我的 logD 数据上是否成立。

实验结果表明，单独使用组合指纹时，验证集 RMSE 从 MACCS 的 0.8624 和 ECFP4 的 0.8972 降到 0.8336；再加上描述符后进一步降到 0.7089。我觉得这个思路值得保留，原因是它没有换成更复杂的模型，只是换了更互补的输入表示，就明显降低了误差，说明“表示方式”本身就是影响预测效果的重要因素。当然，我的实验只是对文章思想的高度简化：没有调指纹半径和位数，也没有用深度模型，所以还不能说明这个思路的全部潜力。

## 6. AI 辅助过程

本次使用了 WorkBuddy（对话式 AI 助手）辅助完成以下工作：解释任务要求、定位并下载数据、排查 conda 安装过程中遇到的服务条款与沙箱删除限制、检索并整理文献思路、编写数据检查/清洗/建模/检验脚本、生成运行报告，以及起草本 README 的框架。

为提高可靠性，采用的做法包括：分步骤提出明确需求（例如“先只做逐列数据检查”）；要求 AI 先说明计划再写脚本；每个脚本都实际运行并检查输出是否与原始 CSV 的统计一致；对 AI 生成的结论逐条与报告文件核对。代码的正确性和最终解释由本人负责，AI 只是工具。

我实际用过的 prompt 包括：“我是一名电脑小白，请用人话解释这个实验任务到底要我做什么”“先别写代码，只帮我写一个读取 CSV 并逐列统计的脚本”“把 conda 环境建好并导出 env.yml”“找一篇关于 logP 预测、用到随机森林的论文，提取一个我能简化的思路”。

核查 AI 代码时，我主要做了四件事：一是逐函数读代码，确认每一步的输入输出符合预期；二是用已知异常行做验证，比如 `CHEMBL_BAD_EXP_TEXT` 和 `CHEMBL_HUGE_1` 必须被检查脚本找出来，否则说明检查逻辑有问题；三是核对数字，把报告里的 RMSE、行数和清洗统计与 CSV 原始数据对照；四是重复运行同一脚本，确认结果一致。

## 7. 实验设置与评价方式

- 运行环境：conda 环境 `lipophilicity`，Python 3.10，依赖及版本见 `env.yml`。
- 数据划分：Bemis–Murcko scaffold split，随机种子 42，验证集约占 20%；同一骨架只出现在训练集或验证集之一，避免结构相似的分子泄漏。清洗后训练集 3023 行、验证集 755 行。
- 评价指标：RMSE（均方根误差）、MAE（平均绝对误差）和 R²。RMSE/MAE 越小越好，R² 越大越好。
- 判断标准：模型必须显著优于均值预测器；同时观察随机森林是否优于线性回归，以判断非线性关系是否重要；最终在相同划分下比较不同输入表示，采用验证 RMSE 最低的“描述符 + 组合指纹”随机森林作为最佳模型。

## 8. 实验结果与分析

验证集结果（完整报告见 `lipophilicity/reports/baseline_report.txt`）：

| 模型 | RMSE | MAE | R² |
| --- | --- | --- | --- |
| 均值预测器 | 1.2189 | 0.9851 | -0.0035 |
| 线性回归 | 0.9829 | 0.7995 | 0.3474 |
| 随机森林 | 0.8714 | 0.6551 | 0.4871 |

随机森林的 RMSE 比均值预测器降低约 28%，比线性回归降低约 11%，说明这 26 个描述符中确实包含可用于预测 logD 的信息，且模型捕获的非线性关系有一定作用。

在文献启发下，进一步比较了不同分子表示（完整报告见 `lipophilicity/reports/improved_report.txt`）：

| 表示 | 特征数 | RMSE | MAE | R² |
| --- | --- | --- | --- | --- |
| 仅描述符（baseline） | 26 | 0.8714 | 0.6551 | 0.4871 |
| 仅 MACCS | 167 | 0.8624 | 0.6825 | 0.4976 |
| 仅 ECFP4 | 1024 | 0.8972 | 0.6975 | 0.4562 |
| MACCS + ECFP4 组合指纹 | 1191 | 0.8336 | 0.6584 | 0.5306 |
| 描述符 + 组合指纹 | 1217 | 0.7089 | 0.5513 | 0.6605 |

组合指纹单独使用时，RMSE 从 MACCS 的 0.8624 和 ECFP 的 0.8972 降到 0.8336，复现了文献中“互补指纹拼接优于单一指纹”的结论；再把 26 个描述符一起拼上后，RMSE 比最初的随机森林基线降低约 19%，R² 从 0.4871 升到 0.6605。这说明人工设计的物化性质与子结构指纹提供的信息是互补的。

但结果仍有局限：即使改进后，验证集 RMSE 仍约 0.71 个 log 单位，对药物筛选来说误差偏大；scaffold split 比随机划分更严格，模型面对全新骨架时泛化能力有限；清洗后样本量只有 3778 行。这些都是后续可以继续改进的方向。

## 9. 复现说明

主要文件：

- `env.yml`：conda 环境配置。
- `lipophilicity/data/Lipophilicity.csv`：老师提供的原始数据。
- `lipophilicity/data/cleaned.csv`：清洗并划分后的数据。
- `lipophilicity/data_check.py`：逐列数据检查脚本。
- `lipophilicity/preprocess.py`：清洗与 scaffold 划分脚本。
- `lipophilicity/features.py`：SMILES 转分子描述符与组合指纹。
- `lipophilicity/train_baseline.py`：训练并评估基线模型。
- `lipophilicity/train_improved.py`：文献启发的组合指纹改进实验，保存最佳模型。
- `lipophilicity/evaluate_test.py`：读取带标签 test.csv 的推理与检验脚本，默认使用最佳改进模型。
- `lipophilicity/reports/`：各类运行报告。
- `.gitignore`：忽略体积较大的模型文件。

训练脚本会在 `lipophilicity/models/` 生成 `.joblib` 模型文件（约 76 MB），因体积较大已加入 `.gitignore`，不纳入版本管理。在新环境中先运行训练脚本生成模型，再运行 `evaluate_test.py`。

运行顺序：

```bash
conda env create -f env.yml
conda activate lipophilicity
python lipophilicity/data_check.py lipophilicity/data/Lipophilicity.csv -o lipophilicity/reports/data_check_report.txt
python lipophilicity/preprocess.py
python lipophilicity/train_baseline.py
python lipophilicity/train_improved.py
python lipophilicity/evaluate_test.py path/to/test.csv --output lipophilicity/reports/test_report.txt
```

老师提供的 `test.csv` 不在仓库中，运行时把实际路径传给 `evaluate_test.py` 即可。该脚本默认使用“描述符 + 组合指纹”表示和对应模型；若要检验 baseline 模型，可加参数 `--model lipophilicity/models/random_forest.joblib --features descriptors`。脚本会输出检验报告（RMSE/MAE/R² 与前 20 条预测明细）、`test_predictions.csv` 和 `test_predictions.png`。测试标签只用于评估，不参与训练。

## 11. 手写内容与真实性声明

我遇到的最大问题是数据里的 999999.0。它把 exp 的均值和标准差带偏，还让 IQR 规则误报了 25 个异常值。我把这个值单独拿出来看，发现是它一个造成的假象。我的处理办法是先去掉极端值，再重新统计分布。我认为文章中的思路值得保留，是因为它简单好验证。我只改了输入特征，没动随机森林，误差就从 0.8714 降到 0.7089。对一个初学者来说，能用一个小改动看到明显效果，这比读一堆理论更有说服力。不过，这个模型依旧误差偏大，改进后 RMSE 仍有 0.71 个 log 单位，对药物筛选来说不够精准。所以，如果继续做下去，我想尝试更多模型，看看能不能在同样的表示下继续降低误差。

从数据检查、清洗、特征构建到模型训练与评估，全部代码都是我在 AI 的辅助下逐步完成并实际运行的。对于 AI 生成的代码，我会先读懂它的逻辑，再用数据中已知有问题的记录做验证，确认结果正确后才采用。README 中由 AI 协助整理的内容，我也对照了实际代码与运行结果，确认描述与实际一致。报告中的 RMSE、R² 等指标都是脚本真实运行得到的，我没有修改数据，模型的局限已在第 8 节说明。

我承诺：仓库中的代码与 README 所述功能相符，所呈现的结果真实、可复现，我对以上内容的真实性承担全部责任。

手写签名与日期见下方照片：

![手写签名承诺照片](lipophilicity/commitment.jpg)

（注：老师给出的模板编号从 9 直接跳到 11，这里保留原编号。）
