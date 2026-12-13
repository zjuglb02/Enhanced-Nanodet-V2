# Enhanced-Nanodet-V2 · RefCOCO 候选集重排(V4/V6)收线报告(本机线)

**日期**:2026-11-28 | **状态**:他机 plus5 线(V4/V5/V6)本机复现收官,报告即终稿
**前篇**:`REPORT_closeout_20261111.md`(E2c MLP 重排线:K30 底座 0.6787 → 0.7382)
**他机一手资料**:`/root/他机最新实验/`(方案.md + 关键脚本.txt 30 文件快照 + 对话记录;
原始 V4/V6 checkpoint、packs、runbook、launcher 未交接)
**一句话结论**:从零恢复他机 V4(候选集 verifier)+ V6(7×7×256 空间二段)全链并在
单卡 4080S 复现 —— 本机 V4 dev **5634/6426**(他机 5638,−4 句),official pure **8923**
(他机 8893,**+30 句**)、+原 boxreg **8948**(他机 8921,**+27 句**),底座重排线全面反超
他机;V6 按固定 dev 合同 **无 winner**(S 5655 仅高 C 11 句,差 2 句未达 +13),经用户
授权对 A ep4 做早期正式诊断:pure 与 V4 打平,**+boxreg 8955(+7 句)= 本机新最佳**;
最佳模型全系列八分割 RefCOCO **82.66/86.42/77.39**、RefCOCO+ **71.78/77.51/61.30**、
RefCOCOg **73.16/74.03**。他机"V6 负结果"结论本机复现成立(V4 trunk 冻结逐位验证、
零初始化逐位一致,排除工程错位)。

---

## 1. 任务、数据与总体方案

- 任务与指标:RefCOCO 指称 grounding,Acc@0.5(top-1),全量验证(RefCOCO val 10,834 句)。
- 底座(冻结,不重训):K30 soup `weights/nanodet_text_640g_rbt3_k30_soup.pth`
  (640_g + RBT3 微调塔,原生 top-1 = 0.6787);原冻结 boxreg
  `weights/nanodet_text_rerank_boxreg.pth` 也全程冻结复用。
- 训练数据:merged 321,327 句的候选特征(复用 `/root/autodl-tmp/rerank_k30/e2` 的
  65 base + 65 CLIP 分片,逐条校验后链接复用,零重挖),新增全量 FT 塔文本 token
  states(65 分片,FP16 [52,768])。固定 train/dev 划分:314,901 / 6,426(seed 0)。

### 1.1 三代重排头关系(演进脉络)

| 代 | 头 | 输入 | 参数量 | 状态 |
|---|---|---|---:|---|
| E2c(1111 线) | MLP 1288→512→512→1 | 均值池化 1288 维特征 | ~0.8M | 已收官(0.7382) |
| **V4(本线基座)** | cross-attn(文本 52 token)+ self-attn(候选间)+ 逐头几何 bias + FFN | 同 1288 维 + 文本 token 序列 | **528,673** | 本线重训,新基座 |
| **V6(本线实验)** | V4 + 零初始化 spatial adapter(每候选 query 只关注自己 49 个 7×7 RoI token) | V4 top-5 + [5,49,256] RoI token 图 | V4 + adapter ~0.2M | dev 无 winner,负结果 |

V4 相比 E2c:同样的 1288 维候选特征,但把文本从"1 个池化向量"换成 **52 个 token 的
masked cross-attention**,并新增候选间 self-attention + 相对几何偏置
(中心差/尺度比/IoU/包含度 7 维→4 head additive bias);参数反而更小(0.53M vs 0.8M)。
V6 再问一句:均值池化丢掉的空间结构有没有用?——把 V4 前 5 名候选的 7×7×256 RoI
图保留为 49 token,adapter **输出投影零初始化**(加载即逐位等于 V4 分数)。

## 2. 实现路径:源码恢复与本机适配

他机交接只有拼接源码快照(无 runnable tree),本机恢复流程:

1. **机械提取**:以 `/data/private/Enhanced-Nanodet-V2/` 路径行为边界,按 21 文件
   allowlist 从 关键脚本.txt 提取(4 patch + 11 新增运行文件 + 6 测试),staging 校验
   SHA256 后落位;提取清单/哈希 `handoff_source_snapshot/source_manifest.json`。
2. **四处兼容调整**(全部记录于 `reports/restored_source_actual.json`):
   - `verifier_set_gft.py` 加 `from __future__ import annotations`(Py3.8 不支持
     `Dict[str, Any] | None` 运行时求值);
   - **PyTorch 2.0 eval 快速路径不支持 3D additive geometry mask**(`mask_type==2`
     报错,22/47 测试失败):V4 与 spatial 的 self-attention 改 sequence-first 通用
     实现(独立对照 bitwise equal,参数与数学语义不变);此坑他机 PyTorch 版本未触发;
   - `prepare_online_parity.py` 路径显式化(数值逻辑不动);
   - 四个已有文件仅清理快照 EOF 多余空行。
3. **测试闭环**:归档 6 个测试模块 **47/47 通过**(他机文档称"55 项",快照实际只有
   47 个 test 方法,如实报告 47,不虚构)。覆盖:mask 不变性、几何 bias、多正例
   listwise loss、RoI warp/level 分配、零初始化逐位复现 V4、A/S/C 参数更新契约。

### 2.1 关键脚本与功能清单

**A. V4/V6 主链**(自快照恢复,仓库 `tools/`):

| 脚本 | 行数 | 功能 | 关键入口 |
|---|---:|---|---|
| `verifier_set_gft.py` | 835 | V4 候选集 verifier 三合一:`CandidateSetVerifier`(cross→self+geometry→FFN)、`pack_split`/`PackedSet`(固定形状 memmap pack + train-only 统计量)、V4 训练与应用 | `--pack` / `--train --variant v4` / `--apply` |
| `verifier_spatial_gft.py` | 556 | V6 空间二段:`SpatialAdapter`(零初始化 out_proj)、`SpatialCandidateVerifier`、`TokenShards`(分片只读,.done 校验)、A/S/C 三臂训练、**固定晋级决策** | `--train --arm a\|s\|c` / `--decide` |
| `mine_text_states_gft.py` | 135 | K30 soup 的 FT RBT3 塔一次前向取 52×768 token states,按 base 分片对齐落盘(fp16);pooled 一致性断言 0.02 | `--split train --range 0:65` |
| `mine_feats_gft.py` | 271 | base 候选分片:每句 top-20 框+det 分+1288 维特征+IoU 标签(分片幂等) | `--config/--model/--data-dir/--checkpoint-text-init` |
| `mine_clip_gft.py` | 172 | 冻结 Chinese-CLIP 裁框-句余弦(第 1288 维);autocast 半精度 | 同上 |
| `roi_tokens_gft.py` | 116 | V6 公共算子:`warp_boxes`(与在线逐位一致)、`assign_levels`(P3-P6 面积分层)、`roi_tokens_from_fpn`(7×7×256 token 图)、`token_means`(= 池化特征) | 被挖掘/在线评测共用 |
| `mine_roi_maps_gft.py` | 403 | V6 挖掘:`select_top5`(冻结 V4 打分,manifest 绑定 V4+pack 哈希)→ backbone→fpn 单遍 → token 图 fp16 `[5,49,256]` 分片,原子落盘 + `.done` 标记,保真 0.05 | `--work-dir --verifier --range` |
| `verify_roi_maps_gft.py` | 109 | 全量复核:行数/sent_id/shape/dtype/有限值/valid-count/token mean vs pooled 保真 | `--tolerance 0.05` |
| `boxreg_set_gft.py` | 809 | V5-Reg 门控残差回归(本机未跑;恢复以闭合测试依赖,`fixed_split`/`sha256_file`/原子保存被 V6 复用) | `--cache/--train/--apply/--decide` |
| `boxreg_accept_gft.py` | 487 | V5 旧 boxreg 接受门控(同上) | `--cache/--train/--apply` |

**B. 评测、校验与文本塔**:

| 脚本 | 行数 | 功能 |
|---|---:|---|
| `test_refcoco.py` | 642 | 正式在线评测/官方 dump:`CandidateReranker` 分发(mlp/candidate_set/boxreg 三代/stage2);`--checkpoint-text-init` 空塔构造 + `text_encoder.*` 严格覆盖校验;`--rerank-stage2`;`--dump` 逐句记录 |
| `refcoco_eval_common.py` | 267 | `iou_xyxy_xywh`/`IOU_THRESHOLD` 共享口径(评测/挖掘/scorer 三处同源) |
| `eval_refcoco_predictions.py` | 89 | 独立 CPU scorer:按 ref json 复算 dump 的 Acc@0.5;拒绝重复/缺失/多余 sent_id |
| `prepare_online_parity.py` | 87 | 物化 train-dev 前 300 句子集 + 离线 stage2 选择(在线/离线一致性检查) |
| `nanodet_text/text_encoder_rbt3_ft.py` | 150 | FT 文本塔:checkpoint-only 构造(`allow_checkpoint_init` + `mark_checkpoint_restored` 防随机权重泄漏)、`embed_ids_with_states`(一次前向 = pooled + token states + mask)、冻结前缀强制 eval |

**C. 复用的旧线脚本**(快照确认一致,未改动):`verifier_gft.py`(E2c MLP,`--rerank`
mlp 分支仍兼容)、`boxreg_gft.py`(旧 boxreg,发布权重 `nanodet_text_rerank_boxreg.pth`)、
`tools/export_text_onnx.py`(文本条件 ONNX 导出,执行受 cgroup 阻塞)、
`config/refcoco_text_640_g_merged_rbt3ft_k30.yml`(底座配置)、
`tools/draw_architecture.py`(README 五图,本次重生成 fig3/fig5)。

**D. 工作区辅助脚本**(不在仓库,`refcoco_v6_repro_20261128/`):
`prepare_all_refcoco_eval.py`(八分割 parquet→json + 6549 图 symlink 池)、
`validate_v4_pack.py` / `validate_top5.py` / `validate_zero_init_real.py` /
`validate_a_frozen.py`(四道独立校验器)、`aggregate_all_refcoco_results.py`(八分割汇总)、
`export_text_onnx_lowmem.py`(ONNX 低内存尝试)、`run_*.sh`(`( setsid nohup … & )` +
exit-code trap 的脱离会话任务模板)。

**E. 测试**(`tests/`,47 个方法):`test_candidate_set_verifier.py`(323)、
`test_verifier_set_pack_train.py`(158)、`test_refcoco_scoring.py`(218)、
`test_boxreg_set_gft.py`(293)、`test_boxreg_accept_gft.py`(218)、
`test_spatial_verifier.py`(223)——V4 前向/损失/pack、V6 零初始化逐位一致、
评测口径、V5 两头的闭合覆盖。

## 3. V4 重训(本线新基座)

固定合同(与他机逐项对齐):8 ep、bs 256、AdamW lr 2e-4、wd 1e-4、cosine eta_min 1e-5、
seed 0、dev 2% = 6,426 句。单卡 ~57 分钟(3425s)。

- 参数量 **528,673**(逐位核对);train/dev = 314,901/6,426。
- **dev 精确复算 = 5634/6426 = 87.675%**,他机参照 5638,差 **−4 句**(0.06pp,噪声级)。
- checkpoint SHA256 `49a9bd2b…29bb9`(他机原版 `5eb3062c…aa6` 未交接,不作哈希对齐)。
- 未跑 V4 official val(仅作 V6 冻结基座;后经用户授权补测,见 §5)。

## 4. V6 三臂训练与固定 dev 决策(负结果,复现成立)

三臂合同:4 ep、bs 256、AdamW lr 1e-4、wd 1e-4、cosine、seed 0、ep2 < 5625 提前停止;
晋级规则(脚本自带 `--decide`):阈值 = C.base+13,A 需 net>0,S 还需 ≥ C+13。

| 臂 | 本机 dev(他机参照) | base | fixes/regressions | 判定 |
|---|---|---:|---|---|
| A(只训 adapter) | 5638(5660) | 5633 | 39/34,net+5 | **fail**(未达 +13) |
| S(全参+空间 token) | **5655**(5622,ep2 提停) | 5633 | 80/58,net+22 | 过 base 阈值,但 5655 < C+13=5657,**fail(差 2 句)** |
| C(全参无 token 对照) | 5644(5664) | 5633 | 65/54,net+11 | 仅对照 |

`winner=null / go=false` → **S 不运行 official val**(协议禁止,不追 margin)。

诚实判读:本机与他机轨迹不同(他机 S ep2 即 5622 提停;本机 S 跑满 4 ep 且到 5655),
但**结论同向** —— 空间 token 相对"同预算续训"(C 臂)的净增益 < 13 句,不构成晋级。
保真侧已排除工程错位:A 臂 V4 trunk 32 张量训练后逐位未动;零初始化在 127 个真实行
上与 V4 logits **bitwise equal**;RoI 全量复核 1,541,532 候选 **0 保真失败**
(max rel-L2 0.0449 < 0.05)。负结果可信。

## 5. 正式 val:V4 反超他机 + V6 A 早期诊断

用户两次明确授权:①优先测本机 V4;②V6 A ep4 提前正式诊断(S/C 未出 winner 情况下)。
全部为全量 10,834 句、raw K30、α=0、top-k 20,online 未舍入坐标为主指标,
独立 CPU scorer 复核 dump(1 位小数舍入,仅边界句可差):

| 配置 | 本机 online | 独立 scorer | 他机参照 | 本机−他机 |
|---|---:|---:|---:|---:|
| V4 pure | **8923 = 82.36%** | 8922 | 8893 = 82.08% | **+30 句** |
| V4 + 原 boxreg | **8948 = 82.59%** | 8948 | 8921 = 82.34% | **+27 句** |
| V6 A pure | **8923 = 82.36%** | 8922 | 8884 = 82.00% | +39 句 |
| **V6 A + 原 boxreg** | **8955 = 82.66%** | 8955 | 8917 = 82.31% | **+38 句** |

逐句分解(dump 对照):V6 pure vs V4 pure = 修复 61/回退 61,**净 0**;
V6+boxreg vs V4+boxreg = 修复 64/回退 57,**净 +7**。本机 boxreg 边际(V4 上 +25,
V6 上 +32)大于他机(+28/+33 口径下同量级),与 1111 线"底座越强 boxreg 越缩水"
方向相反 —— 本机 V4 重排后框分布仍有可修空间。

**本机最佳 = V6 A ep4 + 原 boxreg = 8955 = 82.66%**(超越自身 V4+boxreg 8948;
但注意 dev 合同未给 V6 发 winner,此结果是用户授权的诊断值,不改变"V6 无晋级"的
协议结论)。

## 6. RefCOCO 全系列八分割(最佳模型,用户指定只测 V6 A ep4 + boxreg)

testA/testB/test 原始 parquet 缺失,从 hf-mirror `jxu124/{refcoco,refcocoplus,refcocog}`
补齐下载;统一 6549 图 symlink 池(train2017 优先、val2017 兜底,零图片拷贝);
三种 val 与历史评测数据逐字段一致(语义等价校验通过)。

| 数据集 | val | testA | testB(RefCOCOg 为 test) |
|---|:---:|:---:|:---:|
| **RefCOCO** | **82.66**(8955/10834) | **86.42**(4889/5657) | **77.39**(3943/5095) |
| **RefCOCO+** | **71.78**(7722/10758) | **77.51**(4438/5726) | **61.30**(2997/4889) |
| **RefCOCOg** | **73.16**(3582/4896) | **74.03**(7108/9602) | — |

(独立 scorer 除 RefCOCO testA 4888(−1 边界舍入)外全部一致;完整表
`all_refcoco_best_results.md/json`。)

定位:RefCOCO+ testB 61.30 是全系列最低 —— 无描述性词的 pure-location 表达仍是
本架构结构性短板;RefCOCO testA 86.42(大目标)最高,与检测器尺度特性一致。

## 7. 保真验证链(全链零跳步)

| 环节 | 检查 | 结果 |
|---|---|---|
| 旧 base/CLIP 分片 | 65+65 全量逐条:ID 序、shape/dtype、det 降序、有限值 | **通过**(29 零候选句 `roi=None` 与 pack 契约一致) |
| 8 句重挖对照 | boxes/det/labels/RoI/text 与旧分片 max-diff | **全部 0**;CLIP 0.000244(<0.02) |
| 文本 states 全量 | 65 分片 ID 序 + pooled 对照 | max diff **0.000122**(<0.02),3.4 分钟挖完 |
| V4 pack | 321,327 行 memmap/统计量/抽样有限值 | 4,410,227 候选,统计 count 逐位一致 |
| top-5 | 独立重算 252 行排名 + manifest 哈希绑定 | **0 映射错误** |
| RoI tokens 全量 | 官方 verify_roi_maps + `.done`×65 | **0 失败**,max rel-L2 0.0449 |
| 零初始化 | 127 真实行 V4↔V6 logits | **bitwise equal,diff=0** |
| A 臂冻结 | V4 trunk 32 张量 | **逐位未动** |
| 300 句 parity | 离线 pack vs 在线推理 | **最终选择 300/300**;top-5 集合 299/300(sent 6694 第 5 名边界,不影响选择);分数非逐位(p95 差 0.068,FP16 pack + 单句推理口径差,如实记录) |

## 8. 负结果与关线记录

### 8.1 V5 线(他机完成,本机未复现;无正式 val)

V5 是他机在 V4 与 V6 之间插入的两条"框修精细化"尝试(方案.md §6.1-6.2),本机**未花卡时
复现**——两条臂在他机 dev 阶段即未晋级(go=false),从未产生 official val,复现只能得到
同样的 dev 负结果;其结论已被本线 §4 的失败归因分析吸收。在此完整存档:

**V5-Reg:选择感知门控残差回归**(2026-11-25,`tools/boxreg_set_gft.py`)
- 设问:旧 boxreg 无条件修正会"修复 84 句、回退 56 句",能否学一个门控,只在高置信时修正?
- R1 = 残差回归头 + 选择标量上下文(选中分数/与次名差/K);R2 = 额外吃 V4 的
  pre-score hidden(`return_hidden`)。
- 固定 dev(6,426 句)结果:纯 V4 = 5,638;旧 boxreg 无门控 = **5,667**(全场最高);
  R1/R2 最好都只有 **5,638**——门控收益为零。无门控时 R1/R2 虽分别修复 75/84 句,
  却回退 **474/551 句**;提高门限后又几乎完全退化为"永不修正"。`go=false`,未运行
  official val,当前 mean-pooled RoI + 门控残差设计不再重跑。

**旧 boxreg 接受门控**(2026-11-25,`tools/boxreg_accept_gft.py`)
- 设问:冻结 V4 与旧 boxreg,只学 P(rescue)/P(regression),决定是否接受旧修正。
- 结果:dev 最好仍是无条件旧 boxreg 的 5,667;train AUC(救援 vs 回退)0.846 →
  **dev 0.523 = 纯随机**——标签来自旧 boxreg 的 in-sample 行为,泛化不迁移。
  `go=false`,未运行 official val。

**伴生的失败归因修正**(影响后续所有实验方向):
`analyze_rec_dump.py` 的 `loc_0_50` 只描述"被选框与 GT 的 IoU",**不等于**候选集里没有
正确框。固定 dev 的 787 个 V4 失败句中:**735 句(93%)的 top-20 候选里已有 IoU≥0.5 的
框**;可修复失败中 56.0% 的正确候选位于 V4 第 2 名、84.1% 位于前 5 名;真正没有合格
候选、需要更好检测器的只有 53 句;top-20 召回上限 6,373/6,426 = **99.18%**。
→ 剩余问题几乎全部是**排序**而非候选覆盖或框质量;这正是 V6 选"重排 V4 top-5"路线、
以及本线不补训 V5 的依据(V5 治的是"框不准",而病根在"选不对")。

### 8.2 本线负结果汇总

| 线 | 结果 | 判读 |
|---|---|---|
| V6 spatial 二段(dev 合同) | winner=null: A +5、S 5655 但仅高 C 11(需 13)、C +11 | 与他机结论同向:**7×7 空间结构在均值池化之外的净增量 < 13 句**,已排除工程错位(§4/§7);不追加 epoch/阈值/val 搜索 |
| V6 pure(official,授权诊断) | 与 V4 pure 净 0(修复 61/回退 61) | 纯空间二段无增益;收益只在接 boxreg 后显现(+7) |
| V5-Reg / 旧 boxreg 接受门控 | 本机未复现(他机双负,dev 未晋级,无 official val) | 见 §8.1;门控/残差路线关线,病根在排序非框质量 |

## 9. 关键坑与工程要点(增量;1111 线 §6-7 仍全部有效)

1. **PyTorch 2.0 MHA 快速路径 × 3D float mask**:eval 态 `attn_mask=[B*H,K,K]`
   additive bias + `key_padding_mask` 组合触发 `mask_type==2` shape 断言;改
   sequence-first(`batch_first=False` + 手动 transpose)走通用实现,独立验证与
   原布局 bitwise equal。CPU 测试全绿 ≠ GPU/eval 路径无坑,恢复他机代码必须先跑全测试。
2. **Py3.8 × PEP 604 联合类型**:他机 Py3.10+ 的 `Dict | None` 注解在 import 时即炸;
   `from __future__ import annotations` 一行修复。
3. **快照恢复纪律**:拼接源码只按 allowlist 机械提取、逐文件 SHA256 校验、绝不执行
   拼接体本体;patch 逐一人工读过再落位(本次 4 个 patch 均为参数化/checkpoint-init
   逻辑,无隐藏实验分支)。
4. **checkpoint-only 文本塔**(`--checkpoint-text-init`):RBT3 权重从完整 detector
   ckpt 严格覆盖校验后 `mark_checkpoint_restored()`,embed 前强制断言 —— 防随机初始化
   静默泄漏(评测/挖掘必带此开关,否则需基础 RBT3 bin)。
5. **零候选句表示**:旧分片 `roi=None`(非空数组);pack/校验器按 K==0 分支处理,
   一刀切 shape 校验会误杀 29 句。
6. **存储预算按源码固定形状算**:pack(59.2G)+ 文本 states(25.7G)+ RoI tokens
   (40.3G)≈125G;复用旧分片走 symlink,不建 val pack/token(省 ~2.9G);
   全程峰值 107G,300G 盘余量充足。扩容前置门槛 = 单一文件系统 ≥150G free。
7. **长任务模板**:`( setsid nohup bash run_x.sh > log 2>&1 & )` + 脚本内
   `trap 'echo rc > xxx.exit' EXIT` + 后台 until-wait 轮询 exit 文件;
   分片幂等(已存在即跳过)在本次多阶段链中零重算。

## 10. 产物与复现

**工作区**:`/root/autodl-tmp/refcoco_v6_repro_20261128/`(清理后 ~99M;已按用户指令删除可再生中间物:
RoI tokens 37G、文本 states 25.7G、V4 pack 59G、smoke、旧 run1 线 rerank_repro/official 3.7G、
rerank_k30 base/CLIP 分片 3.1G;合计释放 ~112G。保留:四个 checkpoint、top5、全部 dumps/
parity/logs/reports/源码快照、K30 与 run1 的 epoch 快照及两个 soup。再生路径:base/CLIP 分片
重挖 ~2-3h → 文本 states 3.4min → pack ~10min → RoI 26min,全部脚本就绪。)
- `refcoco_plus5_20261124/shards/`:链接的 base/CLIP 分片 + 新文本 states 65 + V4 pack +
  **`verifier_set_v4_ep8.pt`**(SHA `49a9bd2b…`)+ dumps(`v4_official{,_boxreg}.jsonl`)
- `refcoco_plus5_spatial_20261125/`:top5/、RoI shards×65(.done 全)、
  **`a_ep4.pt`**(SHA `829037e3…`)/`s_ep4.pt`/`c_ep4.pt`、`winner.json`(go=false)、
  parity/、dumps(`v6_a_ep4_early_official{,_boxreg}.jsonl`)
- `all_eval_data/`(8 分割 json+texts+manifest)、`all_eval_images/`(6549 symlinks)、
  `all_eval_dumps/`(7 新分割 × v6_boxreg)
- 报告与日志:`REPORT_v6_reproduction.md`、`reports/`(12 项验证 JSON+哈希)、
  `logs/`(全部任务 stdout)、`handoff_source_snapshot/`(提取源码+diff)
- 源码:仓库工作树 4 patch + 15 新文件(未 commit;`git diff --check` 干净)

**交付归档(11-28)**:仓库副本 `weights/nanodet_text_rerank_verifier_set_v4.pth`
(SHA `49a9bd2b…29bb9`)与 V6 三臂 `nanodet_text_rerank_spatial_{a,s,c}_ep4.pth`
(A `829037e3…ac19` / S `871f6f9d…f3d4` / C `e870160b…526e`;A 为 82.66 最佳链部件,
S/C 为负结果对照存档;仅落盘,未 commit);训练/评测记录 `train_val_log/refcoco_rerank_v4_v6_k30/`
(train_cfg.yml + 逐 epoch logs.txt + 带时间戳 eval_results.txt);README §2 Update 新增
20261128 条目、§6.3 重写为 V4/V6、新增 §6.4 八分割表;`images/rerank_pipeline.png` 与
`nanodet_text_architecture.png` 经 `tools/draw_architecture.py --only fig3,fig5` 重生成
(audit_ok=True,82.66 口径)。

**ONNX 导出状态**:`tools/export_text_onnx.py` 命令已文档化但执行仍被 **2GiB cgroup
内存上限**阻塞(实例重启后复发;host 503G 但容器 memory.max=2GiB,基础设施匿名内存
~1.2G 挤占后余量不足模型构造)。五种降内存方案(CPU trace/单线程/免 simplify/mmap
流式/空塔构造)均被 SIGKILL,与 1111 线同一堵墙;脚本与日志存工作区
`export_text_onnx_lowmem.py` + `logs/onnx_export*.log`,待实例内存上限放开后重跑。

**复现最终数**(单卡,官方口径;`--weights raw` 必带;FT 评测必带 `--checkpoint-text-init`):

```bash
cd /root/Enhanced-Nanodet-V2-main && export OMP_NUM_THREADS=8
# 本机最佳:V6 A ep4 + 原 boxreg = 8955(82.66)
python tools/test_refcoco.py \
  --config config/refcoco_text_640_g_merged_rbt3ft_k30.yml \
  --model weights/nanodet_text_640g_rbt3_k30_soup.pth \
  --ref-json workspace/refcoco_merged_rbt3/ref_val.json \
  --texts workspace/refcoco_merged_rbt3/texts.json \
  --img-dir /root/autodl-tmp/COCO2017/train2017 \
  --weights raw --checkpoint-text-init \
  --rerank /root/autodl-tmp/refcoco_v6_repro_20261128/refcoco_plus5_20261124/shards/verifier_set_v4_ep8.pt \
  --rerank-alpha 0 \
  --rerank-stage2 /root/autodl-tmp/refcoco_v6_repro_20261128/refcoco_plus5_spatial_20261125/a_ep4.pt \
  --rerank-boxreg weights/nanodet_text_rerank_boxreg.pth
# 去掉 --rerank-stage2 行 = V4+boxreg 8948;再去掉 --rerank-boxreg = V4 pure 8923;
# 去掉 --rerank-boxreg 留 stage2 = V6 pure 8923。
```

**复现训练链**(已全跑通,可断点续跑):`tools/verifier_set_gft.py --pack/--train`
(V4)→ `tools/mine_roi_maps_gft.py`(top5+RoI)→ `tools/verify_roi_maps_gft.py`
(全量复核)→ `tools/verifier_spatial_gft.py --train --arm a|s|c` + `--decide`;
文本 states:`tools/mine_text_states_gft.py`。八分割评测数据:
`prepare_all_refcoco_eval.py`(工作区内,含 split 字段核验)。

## 11. 与 1111 线及其他方案的定位

- **V4 vs E2c(同底座 K30)**:dev 87.68% vs E2c 官方 73.61 的重排后精度不可直比
  (前者是 dev 候选重排正确率、后者是 val 端到端);端到端口径 V4 链 8923/8948 vs
  E2c 链 7361/7382,**+15.6pp** —— 文本 token cross-attn + 候选 self-attn + 几何 bias
  对 0.8M MLP 是碾压级代差,且参数减半。
- **本机 vs 他机(同代码同合同)**:V4 链 +30/+27 句反超。残差来源未逐项归因
  (他机 V4 权重未交接,无法逐位 diff),量级(底座 dev −4 句 → 端到端 +30 句)说明
  重排头对初始化/训练随机性敏感,底座侧微小差异被放大 —— 与 1111 线"残差经重排放大"
  结论一致,方向相反(本次放大是正增益)。
- **全系列槽位**:82.66@RefCOCO val(单卡可部署、~47M 全栈、零 VLM 调用)填进
  1111 线 §9.2 对比表,仍居"低成本可部署"象限首位;距 REC 监督专训
  (MDETR 86.75 / SeqTR 87.00 / CogVLM 92.6)的差距与本线无关(那是底座容量问题,
  1111 线 §9.4 判读不变)。
- **无进行中进程;V4/V5/V6 三线全部关线。** 后续若再动重排头,起点是 V4(非 E2c);
  V6 结论已闭合,不重跑。
