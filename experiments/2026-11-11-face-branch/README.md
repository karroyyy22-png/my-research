# 人脸分支

## 冻结版本（中期发表，分数融合）

本目录冻结 T12 前的模型外部分数融合，供将人脸分支接入 ASAP 图像编码器时作对照。

### 数据、训练和推理

从 DGM4 元数据读取 MTCNN 框。框与图像篡改真值框完全匹配时标为假，按篡改类别区分 FS 和 FA。其余框标为真。按 split 内图像和框坐标去重。有效人脸共 552,104 张，train、val、test 分别为 377,800、53,535、120,769。来源为 `results/step2_face_counts.csv` 和服务器快照的 `step2_records.log` 第 1 行。

分类器为 EfficientNet-B4 NS，输出一个二分类 logit，采用二元交叉熵损失。训练以有放回加权采样平衡真假，每 epoch 120,000 张。两次训练的 batch size 均为 64，初始学习率为 0.0001。主模型将框四周各外扩 30%，截断到图像边界，按 val 逐脸 AUC 选中第 7 个 epoch。0% 模型选中第 8 个 epoch。文件名中的 m0 指 0% 边距版本。来源为快照中两个 run 的 `args.json`、`history.jsonl` 和 `scripts/train_face.py`。R1 使用 RetinaFace 检测框，主模型按同样的 30% 边距裁剪，分类器输入为 224×224。

### 分数与输出框

令 \(p_A=\max(p_{FS},p_{FA})\)，取 ASAP 多标签 cls 头的图像侧分数。令 \(p_F=\max_i p_i\)，取候选脸中最高的篡改分数。融合用 \(z=w\operatorname{logit}(p_A)+(1-w)\operatorname{logit}(p_F)\)。无候选脸时用 \(z=\operatorname{logit}(p_A)\)。

在 val 上按分层五折平均图像 AUC 选出 ASAP 权重 \(w=0.25\)，R1 的 CV AUC 为 97.69%。旧 MTCNN 记录的 97.88% 来自独立的评估。阈值 \(\tau=1.0544\)（保存值 1.0543657364200971），由 ASAP 在 val 上以 \(\max(FS,FA)\ge0.5\) 得到的图像召回率 0.89316 确定。test 沿用该决策。文字侧继续使用 ASAP 的 TS、TA 判定，任一侧判假即判该图文对为篡改。

官方 mean IoU 的最终换框规则是，当 \(z\ge\tau\) 且有候选脸时用最高分人脸框，并列取第一个，其余保留 ASAP 框。端到端定位的分母为照片被改的样本，要求图像侧判假且所选框与真值 IoU ≥ 0.5。具体实现见 `eval_unified.py`、`poster_v8_data.py`、`poster_v10_data.py`。

### 已核实结果

| test 指标 | ASAP | +人脸分支 R1 | 来源（results 下） |
|---|---:|---:|---|
| 真实对误报率 | 22.9% | 12.4% | unified/R1_unified.csv |
| 图像侧误报率 | 17.0% | 5.5% | unified/R1_unified.csv |
| 图像篡改 AUC | 93.2% | 97.8% | unified/R1_unified.csv |
| 端到端定位 | 80.9% | 87.7% | poster_v8/q1_end_to_end_loc.csv |
| 官方 mean IoU | 74.4% | 79.6% | poster_v10/t1_mean_iou.csv |
| 只改文字的篡改对召回 | 82.4% | 78.3% | poster_v8/q2_pair_recall.csv |

| 逐脸 AUC | 30% | 0% | 来源（results 下） |
|---|---:|---:|---|
| MTCNN train 子集（5,000 张脸） | 99.75% | 99.50% | 两份 step4_1_face_auc.csv |
| MTCNN val | 98.37% | 97.95% | 同上 |
| MTCNN test | 98.41% | 97.85% | 同上 |
| RetinaFace test | 98.42% | 97.83% | poster_v10/t2_face_auc_retina.csv |

RetinaFace 30% → 0% 的 test 融合图像 AUC 为 97.79% → 97.49%，真实对图像侧误报率为 5.48% → 6.23%。0% 版本独立在 val 选出 \(w=0.3\)、\(\tau=0.8995\)。来源为两份 R1 汇总和决策文件。按最大脸尺寸分桶时，ASAP 图像侧误报率在 <32 px 为 18.2%，在 128–256 px 为 8.6%（`poster_v10/t3_size_bins.csv`）。

### 评估口径和已知局限

92.06% 对应 ASAP 的 itm 真伪二分类头 AUC，海报的 93.2% 对应多标签 cls 头的 \(\max(FS,FA)\) 图像篡改 AUC。旧 `test.py` 默认记录的 `val_AUC_cls` 来自 OmniFD 融合后的返回值。该旧流程读取 GT 类别决定样本是否参与融合，因此本存档采用导出的 ASAP 分数按本节口径计算。

训练用 MTCNN、R1 推理用 RetinaFace，检测器存在分布差异。只改文字的篡改对召回随融合下降。ASAP 和人脸分类器均存在训练集记忆问题，程度待核实。

### 代码和快照

ASAP_face 代码备份以 `5b3d29029098bef4e90134aaa8929942321ea1eb` 为 HEAD 保存全部引用。该提交包含 R1 CPU 评分入口。实验目录另有后续汇总脚本，缺少运行时提交记录的产物标为待核实。ASAP 预测基于 `5a59424` 和原始 UtilsC 补丁，使用 0602 run `log20260602_134300_train_4gpu_batch16/checkpoint_best.pth`。版本记录见 failure analysis README 的代码版本和方法章节。

路径已替换为占位符，原始版本在服务器快照中。Python 中的路径占位符是字符串，使用前需替换成环境中的实际路径。Shell 脚本的占位符对应运行环境变量，原有引号和检查保留。

| 快照相对位置 | 用途 |
|---|---|
| `$FACE_ARCHIVE/face_branch_data/runs/` | 两种边距的 checkpoint、训练记录和 MTCNN 逐脸分数 |
| `$FACE_ARCHIVE/face_branch_data/retina*/` | RetinaFace 人脸分数、候选框及检测记录 |
| `$FACE_ARCHIVE/failure_analysis/` | ASAP val/test 预测和导出日志 |
| `$FACE_ARCHIVE/my-research/experiments/2026-11-11-face-branch/` | 数据构造输入、数值输出及运行日志 |
| `$FACE_ARCHIVE/code/` | 原始脚本、ASAP_face Git bundle 和原始 UtilsC 补丁 |
| `$FACE_ARCHIVE/SOURCES.txt` | 服务器端文件来源和代码版本 |

`MANIFEST.sha256` 记录快照相对文件名与 SHA-256。下面列出本目录的脚本和汇总文件及其校验值。

| 文件 | 用途 | 字节 | SHA-256 |
|---|---|---:|---|
| `MANIFEST.sha256` | 快照文件校验值 | 16529 | `cc1a27849935783b7508154d013f3f360219f9cf0649b0db78ff9da5f7f0b26b` |
| `results/ablation_m0/step4_1_face_auc.csv` | 已核实指标或验证集决策 | 1123 | `047977ccaaa48b30bf38c2cdc8e237731fc3986c13db2b98ab52bd2b2b2f24f1` |
| `results/poster_v10/t1_mean_iou.csv` | 已核实指标或验证集决策 | 231 | `8e47367f88e7b793d52ac5da5d33bd2d422f6fd3f6a0ac61e9e40f0f149842df` |
| `results/poster_v10/t2_face_auc_retina.csv` | 已核实指标或验证集决策 | 309 | `d6a789d0b5d419180e9357f2c8e5c624cbca1f3004c22c378146948db7917945` |
| `results/poster_v10/t3_size_bins.csv` | 已核实指标或验证集决策 | 262 | `465712fbdb6606d356f757670a871b89af6f20314c61f785839c5aeb7b572297` |
| `results/poster_v8/q1_end_to_end_loc.csv` | 已核实指标或验证集决策 | 345 | `4e98a822214362570f10f0425e77cbfbadf6c3781bb390edc0530083262a40e2` |
| `results/poster_v8/q2_pair_recall.csv` | 已核实指标或验证集决策 | 1087 | `5106e7eea2051a44ec6cdedc79d849971ce37a1968bc70bf6b04776a51c5a714` |
| `results/poster_v8/r1_m0/R1_m0_unified.csv` | 已核实指标或验证集决策 | 1117 | `8c1903cc61a6409c3ddedc56fdfd785520409899bb3cf64039a307f45c3a1fbc` |
| `results/poster_v8/r1_m0/R1_m0_val_decisions.json` | 已核实指标或验证集决策 | 365 | `7d612cbab35ed54c43246b8f818fb994f70eb41f227830cb94a60c3bee142837` |
| `results/step2_face_counts.csv` | 已核实指标或验证集决策 | 496 | `88325050db833ce9e7488c0fc822c0d9fe40a2af91892c0aac615b76f0c4627c` |
| `results/step4_1_face_auc.csv` | 已核实指标或验证集决策 | 1135 | `0fdcd4dd50acbc19a5bdecf1edb5158efbf9bea3e8a9823eda96e1574899f1e6` |
| `results/unified/R1_diagnostics.txt` | 已核实指标或验证集决策 | 589 | `170f096a1443d4d775b5894f2c4b883efc05a9a9072d0436b815922487d3d755` |
| `results/unified/R1_unified.csv` | 已核实指标或验证集决策 | 1106 | `0b5091a55310f15dc0adbd7f63f166b72e74ee291759e1fa3dd79ebc16a036f4` |
| `results/unified/R1_val_decisions.json` | 已核实指标或验证集决策 | 354 | `094b3cf613a4f6129e25be2cd4d383fff0e2b4ef144c9c0e2e9dceb68bd9712f` |
| `scripts/eval_unified.py` | 计算或复核汇总指标 | 11546 | `e8002190d244f847113621fb50694c4748956fe9040dea3366c5a0b61b65d857` |
| `scripts/eval_unified_m0.py` | 计算或复核汇总指标 | 1288 | `0352f1f16b0b57d52b4d6705fb61574963d6124ec4af75c6879adb447dfa9d00` |
| `scripts/loc_protocol_check.py` | 计算或复核汇总指标 | 6493 | `6964254845765e2d9db1205f1cca210414951058c520b1ee0c7743df3485d351` |
| `scripts/poster_v10_data.py` | 计算或复核汇总指标 | 8337 | `2cc18a652180d66f39642d2b7e4d5797cf90bdc6dd24eca0c744ca1b4e92fa77` |
| `scripts/poster_v8_data.py` | 计算或复核汇总指标 | 6116 | `e6c23c7e38f6d0e944b79b5bd5508693a0c22e4a02bb97aedbdc580d8f71f70d` |
| `scripts/r1_m0_prep.py` | 检测、裁剪或逐脸评分 | 975 | `7e700d83583925cf2db81a926d370b4067d19f60a99250d74df0ea3370492e45` |
| `scripts/retina_build.py` | 检测、裁剪或逐脸评分 | 6310 | `8e3bddbd49824171dd316154a02aa7edf3500c2d2fad2c458cb4c10105a6f92e` |
| `scripts/retina_detect.py` | 检测、裁剪或逐脸评分 | 3825 | `80b5ae75091bef1021248c6ac13bffda530d13928ee39fe24f89ea473bf3df1f` |
| `scripts/retina_score.py` | 检测、裁剪或逐脸评分 | 2714 | `1331733f25a5f0dc71a0bcafc6ec6088546f19af42a26d3b77544af279de62a2` |
| `scripts/run_full.sh` | 运行入口 | 1137 | `38c4871662d1e28ef691ef8ee95f04941acc7fe086d4c2859dc2f85bf7ef6f00` |
| `scripts/run_full_m0.sh` | 运行入口 | 1231 | `a64367b87db32d7aedf90b8b5beed70dee300950869459af87c05c582839fa70` |
| `scripts/run_r1.sh` | 运行入口 | 1932 | `499d5434fa3c6fd273772f7a6cbd6b3ccd474d6b16f27b3b95cd16cf07686579` |
| `scripts/run_r1_cpu.sh` | 运行入口 | 1131 | `5062e7c3a0e12529a72f47eaa479069a6e99d343df043bbb7f0a3c0dad0742e4` |
| `scripts/run_r1_m0_cpu.sh` | 运行入口 | 1173 | `0eb967c76f082bc3e316f3886bd5ac97363d8775104b00aeca423ca08c724d22` |
| `scripts/run_score.sh` | 运行入口 | 1264 | `fd3f42526c1f51c3c85f802d233aa0a6343ce70ece1d266966d4521ea4642ca7` |
| `scripts/run_score_m0.sh` | 运行入口 | 1274 | `9c96673b50ea5c3d1bb85a8a355d08cb4953e0881488d9188c6b8a940b481afe` |
| `scripts/score_faces.py` | 检测、裁剪或逐脸评分 | 1682 | `78d2d897fa50b97af125d4d8e6bfe362d143d54aba0d1cc666c0a04ab31b973e` |
| `scripts/step0_baseline.py` | 计算或复核汇总指标 | 7929 | `866481067a184392c4368595d5a858fc1a0fd607101eb6f1c6767eacdc96d6fb` |
| `scripts/step1_resolution.py` | 计算或复核汇总指标 | 7147 | `5eac3bbcdf14a66effcf4d5e91452932ea200a839b390dd605669101edee7537` |
| `scripts/step2_build_dataset.py` | 训练或构造逐脸数据 | 12412 | `ba15cc4743437196c43d5c446947822b6642eded1db3cf7bca5d82c6fcd1fef6` |
| `scripts/step4_eval.py` | 计算或复核汇总指标 | 16684 | `3c559dd9c26dc71c09bed5614501f2e7857c658c1c2178f31f477429f6292df2` |
| `scripts/train_face.py` | 训练或构造逐脸数据 | 13010 | `a503ced43eb4f62a5eff220fb224810ef9354eb05658eab40c8677fd10922323` |
| `scripts/w_criterion_check.py` | 计算或复核汇总指标 | 3351 | `b48faef42b82d05ea7fd31eb830842ae0a53bb7de2902a925b7ad7f615e7bbfb` |
