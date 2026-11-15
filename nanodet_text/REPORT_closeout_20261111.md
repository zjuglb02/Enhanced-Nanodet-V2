# Enhanced-Nanodet-V2 · RefCOCO 指称理解 收线报告(本机线)

**日期**:2026-11-11 | **状态**:本机 RefCOCO 线 §1-26 全部收官,报告即终稿
**姊妹篇**:`REPORT_closeout_20261027.md`(他机线:ft12 soup 0.6889 + E2c 重排 → 0.7449)
**一句话结论**:从他机九件套方案出发,本机单卡环境复现并基本追平全链 —— 底座
NanoDet-Text(640_g + RBT3 微调塔)K30 重训 soup **0.6787**,进二段重排官方口径
**0.7361**(+boxreg **0.7382**),距他机 0.7449 仅 **0.67pp**;重排增益 +5.74pp 追平他机
+5.6pp,证明他机报告所称"verifier 侧独立差距"并不存在、残差全部来自底座,归因链闭合。
另交付两项通用资产:PL 1.8 续训 lr 锚点漂移修复(11/11 epoch 逐位验证)、RBT3 小塔
(−62% 文本塔参数,四基准平均 −0.9pp)。

---

## 1. 任务、数据与总体方案

- 任务:RefCOCO 指称表达 grounding —— 给定句子在图中框出被指称物;指标 Acc@0.5(top-1)。
- 数据:合并版 RefCOCO/RefCOCO+/RefCOCOg train 共 **321,327 句**、val 10,834 句;
  标注取自 hf-mirror parquet(~40MB,零图片下载),图像复用本地 COCO2017 train2017
  (文件名 100% 命中);bbox xyxy→xywh 经 100/100 分割外包盒比对确认。
- **两阶段方案**(最终形态):
  1. 阶段一 · 文本条件检测器 NanoDet-Text:句向量逐样本注入检测头,单次前向输出框;
  2. 阶段二 · 候选二段重排:冻结检测器,每句 top-20 候选用 1288 维特征 + 0.8M MLP
     校验头重排(+可选框回归微调)。

### 1.1 模型结构(最终旗舰:640_g + RBT3,K30)

| 部件 | 配置 |
|---|---|
| 视觉主干 | MobileNeXt 2.0(`mobilenext_2_0`)@640,out_stages 5/12/16,SPP,COCO 45.1 预训练热启动 |
| 颈 | GhostPAN(ghost2former):[384,768,1152]→256,P3–P6 四尺度(stride 8/16/32/64) |
| 检测头 | NanoDetTextHead(QFL 1.0 + DFL 0.25 + GIoU 2.0,reg_max 7,embed_dim 1024);logits = exp(logit_scale)·T@F |
| 辅助分支 | aux FPN(deepcopy)+ SimpleConvTextHead,仅 ep1 回传,之后 detach(detach_epoch: 1) |
| 文本塔 | **RBT3**(Chinese-CLIP 最小中文塔:3 层,38.7M,1024-d,cn-clip-rn50 官方搭档) |
| 图内负例 | 每图词表 = 自身句 + 同 batch 其余句,循环移位注入双头;**K=30**(fp32,3×32G DDP b10/卡) |

## 2. 训练侧探索过程(416_s 时代,09-21~09-27)

路线:冷启动 v1 → 热启动 v2 → 池化对齐 v3 → 逐格 InfoNCE v4 → 同 batch 干扰句 v5 →
同图硬负例 v6 → v5L 续训。**09-22 重大更正:此前 v1-v6 的"失败"全部是 EMA 评测污染**
(PL 在 build 时把随机初始化模型 deepcopy 成 avg_model,热启动权重只进 task.model,
全链路评测评的是混 ~20% 随机参数的 EMA)。RAW 重评真值表(300 句):

| 版本 | 旧判定(EMA) | RAW 真值 |
|---|---|---|
| v1 冷启动 ep6 | 0.7% 持平 | **47.7%** |
| v2 COCO 热启动 ep2 | 1.7% 持平 | **44.0%** |
| v3 池化对齐 ep4 | 0.33% | **56.7%** |
| v4 逐格跨图 InfoNCE ep1 | 1.0% | 46.7% |
| v5 同 batch 干扰句 ep3 | 0.67% | **58.3%** |
| 随机基线 | 1-2% | 1-2% |

- **v5L(v5 自 ep3 raw 续训 12ep)**:ep12 = 64.67%(300 句),错句对照文本净贡献
  **+16.3pp** 且随训练单边放大(+6.3→+12.0→+16.3→+17.7)—— K=1 逐样本文本条件
  架构路线确认可行。
- **容量证伪(640_l,§14-15)**:12.8M/640 输入 vs 416_s 的 4.9M/416,终点 64.33 vs
  64.67 统计打平;容量买来的是检测先验(错句基线 +3.3pp)而非文本对齐(贡献反被稀释
  至 +12.7pp)。**结论:120k 句规模下瓶颈在数据/目标函数,不在骨架。**
- **merged 321k + ep12fin(§16-17)**:数据 2.7× 后 300 片统计打平(唯 RefCOCO+
  full 口径定向 +1.9pp);ep12fin(退火尾巴补 1ep,lr 2e-5)四基准 **58.57 / 57.33 /
  56.03 / 41.92**,ep11→fin 全量 +1.6~+2.2pp —— "lr≈0 收敛 epoch 免费拿 ~2pp",
  RefCOCOg 长句反超 YOLOE,整句域三连压制零样本 YOLOE。
- **混合域互扰证伪(§18)**: sentences+短语 混合 88.7 万样本 8ep,两域一起单调下行
  (ep4 RefCOCO 21.3 / Flickr 29.7),确诊"混合 × 持续高 lr"互扰;ep1 双超基线后
  应见好就收。Flickr 短语域 −32pp 短板保留给单域训(未再启动)。
- **RBT3 小塔(§19)**:102M 12 层塔 → 38.7M 3 层塔,唯一变量替换,四基准
  57.76 / 55.91 / 56.03 / 40.47 vs zh 58.57 / 57.33 / 56.03 / 41.92 —— **平均 −0.92pp、
  RefCOCOg 打平,文本塔 −62% 几乎无代价**(部署净省 ~64M 参数),RB​T3 定为标配。

## 3. 底座升级与修复(11-01~11-09)

### 3.1 640_g + RBT3 文本塔微调(§20,soup 0.6752)

`NanoDetTextFT`:文本塔**末 2 层 transformer + text_projection** 解冻(可训 ~15M,
lr_mult 0.1 → 1e-4),句子在线编码带梯度;视觉侧升 640_g;12ep DDP。全量 val 轨迹
ep11 峰值 66.70,**soup ep10-12 = 0.6752**(对照:416_s 冻结塔 57.76,+9.8pp;
同构先例他机 ft12 68.89,−1.37pp)。尾段两次 GPU 事故续训留下 lr 反弹隐患 → §24。

### 3.2 续训 lr 锚点漂移:根因与修复(§24,通用资产)

- 现象:每次崩溃续训后 cosine 锚点 +1(如 ep5 应 7.625e-4 实跑 6.479e-4);极端时
  步进越过 T_max 进入上升支,lr 从 5e-5 反弹至 1.1e-4。
- 根因(CPU 复现逐位吻合):PL 1.8 的 `training_epoch_end` 保存 ckpt 发生在调度器
  epoch-end step **之前**,resume 后多补一步 → 锚点 +1。
- 修复:`schedule.lr_schedule.explicit_epoch_lr: true` —— 每 epoch 开始按
  current_epoch 显式设定 lr(纯函数,n 钳 T_max 防周期反弹,逐组保留 base_lrs
  分组语义);stepped 调度器照常存在但被覆盖。真实 TrainingTask(613 参数组)集成
  验证与原生逐步 step 逐位一致(累计偏差 7.6e-19)。

### 3.3 K=30 fp32 干净重训(§25,soup 0.6787)

3×32G fp32 b10/卡,11-08 起跑 28.3h **零崩溃零重试**;ExplicitEpochLR 日志 11/11
epoch 与理论 cos 值逐位命中(修复实弹验证通过)。干净 ep12 = 0.6685 **越过 run1
峰值 0.6670**(run1 ep12 被三次崩溃重入撕碎至 0.6562);**soup ep10-12 = 0.6787,
+0.35 over run1**,距他机 0.6889 余 1.02pp。诚实判读:漂移损伤集中在 ep12(~1.2pp),
run1 中段曲线因"提前退火"虚高,净收益比预想小;K=30 增益集中前期(+2~4pp,ep1-6)。

## 4. E 线二段重排:复现与反超(§21-22、§26)

冻结检测器,每句 top-20 候选(NMS 后按 det 分)各算特征向量,MLP 打分重排:

**特征 1288 维** = [FPN 分层 RoI 256(P3-P6 RoIAlign)| 检测器 FT 塔 1024 |
geom 6 | det 分 1 | 冻结 CLIP 裁框余弦 1]

- 头:MLP 1288→512→512→1(~0.8M 参数,Dropout 0.1);损失 = listwise CE
  (句内 softmax)+ 0.3×BCE,标签 = IoU≥0.5(与评测同口径);AdamW 2e-4,bs 256。
- 训练数据:全量 321k 句候选挖掘(train 99.0% 句含正例)+ CLIP 裁框分 65 分片;
  α 融合系数在训练内部即定为 0(纯 verifier 分)—— 全程零 val 选择。
- 挖掘口径锚点校验:纯 det 0.6752 = soup 官方评测逐位复现;挖掘 vs 官方互差 ≤0.06pp
  (run1:70.67/70.65;K30:0.7366/0.7361)—— 双口径自洽,链路保真成立。

### 本机演进与最终对照(官方口径,test_refcoco.py 全量 10,834 句)

| 配置 | run1 底座(0.6752) | **K30 底座(0.6787)** | 他机(0.6889) |
|---|---|---|---|
| 底座原生 top-1 | 0.6752 | 0.6787 | 0.6889 |
| + E2b verifier(1287 维,4ep) | 0.6900(α=0.15) | — | 0.7116 |
| + E2c(+CLIP 维,8ep,α=0) | 0.7065 | **0.7361** | 0.7449 |
| + E2c + boxreg(最终) | 0.7120 | **0.7382** | — |

- boxreg:正例(67.1 万行)SmoothL1 训 Δxywh,选框微调;边际 +0.55pp(run1)→
  **+0.21pp(K30)**—— 底座越强框越准,可修空间越小。
- **归因链闭合(§26)**:K30 重排增益 +5.74pp ≈ 他机 +5.6pp → §21 复现时观察到的
  "verifier 侧独立 ~−2.5pp 差距"被证伪,系弱底座(K=24、两次续训、lr 反弹)候选
  质量衍生;剩余 −0.67pp = 纯底座残差(0.6787 vs 0.6889)经重排放大。
- 剩余失败形态(run1 口径 3,180 错句归因):定位类 53.3%、理解类 43.6%
  (cross_match 34.8%)、弱检 3.1% —— 与他机诊断"排序问题为主"一致。

## 5. 负结果与关线记录(本机;他机五条 R1/A/B/C2/D 见其报告 §6)

| 线 | 内容 | 结果 |
|---|---|---|
| §22③ | E2b×E2c 集成 + ep 快照融合 | dev/val 双确认纯 E2c 最优,融合单调劣化 |
| §22④ | 候选 top-20 → 32 | oracle 仅 +0.33pp,verifier 选框一位不差 —— K=20 精确饱和 |
| §22⑤ | CLIP 文本塔末层 InfoNCE 自适应 | 纯 CLIP 选框仅 51.3%,融合 dev +0.14 不迁移 val;CLIP 信号已被第 1290 维吃干 |
| §23 | IoU 连续监督 conf 头(双头 A/B) | 全量 3ep 0.6687/0.6601,仍低二值标签 ~4pp;二值 listwise CE 直接优化评测判据的分离间隔 |
| §18 | 句子+短语混合训练 | 两域齐沉(非拉锯),ep1 后每 epoch 净损失 |
| §14 | 容量扩展(12.8M/640) | 终点统计打平,容量买先验不买对齐 |
| §16 | 推理侧 CLIP 重排 | 全线为负(与检测器文本塔同源,无增量信息);翻转 TTA 仅 +0.73pp |

方法论注记(与他机五条负结果共同指向):该任务上,**继续增强检测器主干的文本-视觉
融合(或候选分数侧继续加头)的收益,远小于在候选之上做显式二段校验**;而校验头自身
在 K=20/1288 维/二值 listwise CE 这套规格下已饱和。预注册判定(§16,"总精度>70% 且
文本贡献≥20pp"才立住)在底座路线未达成;重排后 73.82 越过 70%,但那是校验头的功劳,
判据归属不混淆。

## 6. 关键更正与方法论(避坑最高优先级)

1. **EMA 评测污染(09-22)**:v1-v6 全部"失败"判定作废的根源。凡配 weight_averager
   的 run,标准链路评测评的是 EMA;热启动场景 EMA 从未吃到热启动权重。**评测必须
   `--weights raw`;新配置一律不配 weight_averager。**
2. **PL 1.8 续训 lr 锚点漂移(§24)**:任何崩溃-续训都会让 cosine +1 档;已修复
   (explicit_epoch_lr),修复后 lr 是 epoch 的纯函数,续训与不崩 run 逐位一致。
3. **"深退火出台阶"**:ep10-12(lr <2e-4)反复出现 +3~7pp 跳台阶;退火尾巴(lr≈0
   的收敛 epoch)免费 ~2pp —— 所有训练都应留足尾巴,中途叫停前先补 fin。
4. **300 片抽评噪声 ±3-6pp,只能看趋势;全量(6.5 min/次)才是可靠仪表。**

## 7. 工程要点(避坑记录)

1. **OMP_NUM_THREADS=0(容器默认)是非法值**:libgomp 128 核互踩,评测慢 50×;
   链内显式 `export OMP_NUM_THREADS=8`。
2. **cn_clip 两个坑**:`model.half()` 触发 LayerNorm 硬编码报错(前向走 autocast,
   权重保 fp32);cuda 默认 half 在反传时 NaN(训练须 `.float()`)。
3. **下载**:hf-mirror 对 cn-clip-rn50 仅 37KB/s → ModelScope 镜像 5MB/s;OSS 直链
   403 → hf-mirror 8 分块并行。
4. **进程看护**:顶层即脱离 `( setsid nohup ... & )` 并验证 ppid==1(会话清扫杀
   整个进程组,nohup 不够);**守护完成判定必须 = trainer rc=0 且 total_epochs 满 +
   ep 快照落盘**(rc=0 单判据曾在 ep12 完赛后 30s 内误判崩溃重拉)。
5. **`/root/untitled.txt` 陷阱**:base.py:77 读该文件首行 float(),必须存在且可解析。
6. **workspace 大文件会被外部清理**:组合/中间数据集可由脚本重建,核心单源数据集
   未动过;任何配置引用大文件前先 ls 确认。
7. **GPU 脱落 + cgroup 2GB 成对事件**共 3 次(09-21/09-27/10-04 级),判据只信
   `nvidia-smi -L`;恢复后先验证 cgroup 回 90GB 再重启训练。K30 全程 28.3h 零崩溃
   为修复后首次全程干净 run。
8. **长链幂等**:挖掘/训练按分片落盘、续跑自动跳过已完成分片(§21-26 会话清扫连杀
   链 3 次,分片幂等零重算);监控续挂用 `tail -n 0` 防历史行回放。

## 8. 产物与复现

**底座**(K30,12 ep 快照全保留):`/root/autodl-tmp/refcoco_text_640_g_rbt3ft_k30/
epoch_snapshots/model_epoch{1..12}.ckpt + model_soup_ep10_12.ckpt`;仓库发布副本
`weights/nanodet_text_640g_rbt3_k30_soup.pth`(295MB,含 text_encoder 键)。
配置:`config/refcoco_text_640_g_merged_rbt3ft_k30.yml`(+ `_resume`/`_fin`)。
run1 底座:`workspace/refcoco_text_640_g_rbt3ft/model_soup_ep10_12.ckpt`(0.6752,勿动)。

**重排**:K30 线 `/root/autodl-tmp/rerank_k30/e2/`(verifier_e2c_ep8.pt、boxreg.pt、
official_k30_e2c_a0.jsonl、official_k30_e2c_boxreg_a0.jsonl、train 分片 65+3);
仓库副本 `weights/nanodet_text_rerank_verifier_e2c.pth` / `..._boxreg.pth`。
run1 线:/root/autodl-tmp/rerank_repro/e2/ + /root/autodl-tmp/rerank_official/。

**复现最终数**(单卡,官方口径;`--weights raw` 必带):

```bash
python tools/test_refcoco.py \
  --config config/refcoco_text_640_g_merged_rbt3ft_k30.yml \
  --model weights/nanodet_text_640g_rbt3_k30_soup.pth \
  --ref-json workspace/refcoco_merged_rbt3/ref_val.json \
  --texts workspace/refcoco_merged_rbt3/texts.json \
  --img-dir /root/autodl-tmp/COCO2017/train2017 \
  --weights raw \
  --rerank weights/nanodet_text_rerank_verifier_e2c.pth --rerank-alpha 0 \
  --rerank-boxreg weights/nanodet_text_rerank_boxreg.pth
```

(注:去掉 `--rerank-boxreg` 行即 E2c-only 0.7361。)

**复现训练/挖掘**:底座 `python tools/train.py config/refcoco_text_640_g_merged_rbt3ft_k30.yml`
(3×32G,~28h);重排链 `tools/mine_feats_gft.py`(已参数化 --config/--model)→
`tools/mine_clip_gft.py` → `tools/verifier_gft.py --train` → `tools/boxreg_gft.py --e2`;
日志 workspace/{refcoco_train_k30,refcoco_eval_k30,e2k30*}.log。

## 9. 四基准定位与其他方案对比

### 9.1 本机各阶段四基准(发布口径,README §6 / §6.3)

| 阶段 | RefCOCO val | RefCOCO+ val | RefCOCOg val | Flickr test |
|---|:---:|:---:|:---:|:---:|
| 416_s RBT3 ep12(冻结塔,单次前向) | 57.76 | 55.91 | 56.03 | 40.47 |
| zh 102M 塔 merged ep12fin(对照) | 58.57 | 57.33 | 56.03 | 41.92 |
| 640_g K30 soup(仅评 RefCOCO) | 67.87 | — | — | — |
| + E2c 重排 | 73.61 | — | — | — |
| **+ boxreg(最终)** | **73.82** | — | — | — |
| YOLOE 零样本(本地同协议实测) | 43.47 | 42.42 | 55.68 | 74.19 |

短语域(Flickr,−33pp)为结构性短板(单域训未启动,混合训 §18 已证伪);
整句域三连(RefCOCO/+/g)单次前向即压制零样本 YOLOE。

### 9.2 与文献方案对比总表

数字 = ACC@0.5;多值单元格格式 **val / testA / testB**(RefCOCOg 为 **val / test**,
u = umd split);"—" = 原文未报或未测;加粗 = 各阵营最优。

| 阵营 | 方案 | 训练方式 | 参数量 | RefCOCO | RefCOCO+ | RefCOCOg |
|---|---|---|---|:---:|:---:|:---:|
| **本机** | NanoDet-Text 416_s+RBT3(单次前向) | 321k 句(RefCOCO/+/g train)监督 12ep,塔冻结 | 检测 1.55M 部署 + 塔 38.7M 冻结 | 57.76 | 55.91 | 56.03 |
| **本机** | + 升级 640_g K30 soup(底座) | 同上,塔末 2 层+投影微调(可训 15.0M,lr_mult 0.1) | 检测 ~7M 部署(训练态 28M 含 aux)+ 塔 38.7M | **67.87** | — | — |
| **本机** | + verifier 重排(+boxreg,最终) | 冻结底座;train 挖掘候选 listwise 训练,**零 val 选择** | + MLP 0.8M(+ boxreg ~0.8M) | **73.61 / 73.82** | — | — |
| 免训练 | YOLOE-v8s(名词短语接口,本地实测) | 零 REC 训练 | ≈13M(v8s 级,估) | 43.47 | 42.42 | 55.68 |
| 免训练 | GroundingDINO(Swin-T/B)zero-shot | 零 REC 训练 | 172M / 233M | 50.4 / 57.2 / 43.2 | 51.4 / 57.6 / 45.8 | 60.4 / 59.5 |
| 免训练·VLM 工作流 | YOLO-World(COCO-clean)+ LLaVA-13B 逐框验证 | 零 REC 训练;每候选 1 次 VLM 调用 | 检测器规模未注明 + 13B | 44.6 | 42.3 | 50.7 |
| 免训练·VLM 工作流 | YOLO-World + GPT-5 单次选择 | 零 REC 训练;单次选择式提示 | 同上 + 闭源 | 70.1 / 73.5 / 65.4 | 66.7 / 68.3 / 60.2 | 69.7 / 68.4 |
| 免训练·VLM 工作流 | YOLO-World + GPT-5 逐框 True/False 验证 | 零 REC 训练;每候选 1 次验证 + 决选 | 同上 + 闭源 | **79.3 / 85.6 / 70.4** | **74.2 / 80.4 / 65.2** | **72.4 / 71.5** |
| 免训练·VLM | GPT-5 直接出框(vanilla) | 零任何训练 | 闭源 | 11.7 | 10.1 | 12.5 |
| REC 监督 | GroundingDINO REC 微调 | RefCOCO 式监督微调(仅报 test split) | 172M / 233M | — / 77.3 / 72.5 | — / 72.0 / 59.3 | — / 66.3(test) |
| REC 监督+工作流 | GroundingDINO + CRG(REC 训练底座重排) | 底座 REC 监督;CRG 重排免训练 | — | — / 81.6 / 73.2 | — / 77.0 / 60.0 | — / 69.6(test) |
| REC 监督专训 | MDETR(RN101) | 200K 图多数据集语料调制检测预训练 + 逐数据集微调 | transformer 17.36M(RN101 骨干另计) | 86.75 / 89.58 / 81.41 | 79.52 / 84.09 / 70.62 | 81.64 / 80.89(u) |
| REC 监督专训 | SeqTR(DN53,单任务) | 单任务 60ep,无外部语料 | transformer 7.90M(DN53 骨干另计) | 81.23 / 85.00 / 76.08 | 68.82 / 75.37 / 58.78 | 71.35 / 71.58(u) |
| REC 监督专训 | SeqTR(174K 图语料预训练) | 语料预训练 15ep + 微调 5ep | 同上 | **87.00 / 90.15 / 83.59** | 78.69 / 84.51 / 71.87 | 82.69 / 83.37(u) |
| REC 监督 VLM | CogVLM-17B(grounding 微调) | REC 式监督微调 | 17B | **92.6 / 94.3 / 91.5** | **85.2 / 89.6 / 79.8** | **88.7 / 89.4** |

**数字来源**:
- MDETR / SeqTR 行(含双方 transformer 参数与语料规模)转引自 SeqTR 论文(ECCV 2022)Table 1/4
  ([arXiv 2203.16265](https://arxiv.org/abs/2203.16265);MDETR 原文
  [arXiv 2104.12763](https://arxiv.org/abs/2104.12763),其 EfficientNet-L 大版本 RefCOCO val 87.14 /
  RefCOCO+ val 80.45, SeqTR 表所引为 RN101 版);
- GroundingDINO(zero-shot / REC 微调 / +CRG)、CogVLM、YOLO-World+VLM 各工作流、GPT-5 直接出框
  行转引自 Zero-Shot REC via Vision-Language True/False Verification (v3) Table II
  ([arXiv 2509.09958](https://arxiv.org/abs/2509.09958);GroundingDINO 原文
  [arXiv 2303.05499](https://arxiv.org/abs/2303.05499),CogVLM 原文
  [arXiv 2311.03079](https://arxiv.org/abs/2311.03079));
- YOLOE 行为本机同协议(同四基准、同 IoU≥0.5 top-1)实测,非文献引用。

### 9.3 口径差异(不可直比清单)

1. **split**:本机全部为 val 全量(RefCOCO 10,834 / RefCOCO+ 10,758 / RefCOCOg 4,896 句);
   文献行 val/testA/testB 标注于格内。GroundingDINO REC 微调仅报 test split,与本机 val 行
   隔 1-3pp 系统差,只作量级参照。
2. **监督阵营**:本机(321k 句监督 + train 挖掘候选训练重排头)、MDETR / SeqTR / CogVLM /
   GroundingDINO-REC 均消费了 RefCOCO 风格训练标注;零样本行(GroundingDINO zero-shot、
   YOLO-World+VLM、GPT-5、YOLOE)零 REC 训练。跨阵营只比"单位参数/单位调用的产出",
   不比绝对值。
3. **推理形态**:本机单次前向(重排版另加 top-20 特征组装 + MLP 打分,无 VLM/LLM 调用);
   VLM 工作流每句 ≥候选数次 LLM 调用;YOLOE/GroundingDINO 的文本接口是**名词短语**,
   整句直入是本机独有 —— 该接口差异同时解释了整句域(RefCOCO/+/g)的压制与
   Flickr 短语域(40.47 vs YOLOE 74.19)的被反超。
4. **参数口径**:SeqTR/MDETR 官方参数只计 transformer(骨干另计,DN53/RN101 各 ~40M 级);
   本机 ~47M 为全栈部署估计(检测部署 ~7M + RBT3 塔 38.7M + 重排两小头 ~1.6M)。
5. **语料**:MDETR/SeqTR 有 174K-200K 图多数据集语料预训练(VG+RefCOCO 系+ReferIt+Flickr);
   本机仅 RefCOCO/+/g train 321k 句、12ep,无外部语料、无图文对比预训练。

### 9.4 定位判读

- **本机约束槽位**(无 VLM、单前向(+轻量重排)、全栈 <50M、整句接口):73.82 高于一切
  免训练对手(GroundingDINO zero-shot 50.4、YOLOE 43.47)与开源 VLM 工作流
  (YOLO-World+LLaVA 44.6);距 GPT-5 工作流上限(79.3,val)5.5pp —— 对方每句数十次
  闭源大模型调用。文献中未见同槽位(单前向零 VLM + 监督训练 + 整句)的直接对手,
  最近邻是名词短语接口的 YOLOE。
- **与 REC 监督专训的差距**(73.82 vs MDETR 86.75 / SeqTR 87.00 / CogVLM 92.6,RefCOCO val)
  ≈13-19pp:主要来自 transformer 检测范式 + 多数据集语料预训练 + 全模型容量,而本机视觉端
  是 7M 级 nano 检测器 —— 这是该参数量级在指称任务上的现实水位;二段重排在 416_s→640_g
  底座上已兑现 57.76→67.87→73.82(+16.1pp),继续追该差距只剩底座升级一条路(§10)。
- **单位参数产出**:73.82 / ~47M,与 GPT-5 逐框验证 79.3 / 每句数十次闭源 LLM 调用相比,
  在"低成本可部署"象限内占位;与 SeqTR(7.9M transformer + DN53)相比,差距集中在
  检测范式与预训练语料,而非任务适配方法(两者同为监督训练)。

## 10. 边界与可能的后续(未立项)

- **−0.67pp 残差** = 纯底座(0.6787 vs 0.6889):他机 K=32 与数据管线差异仍未知;
  §22④ 已证 K=20 候选饱和,残差不在候选覆盖而在框质量/排序特征本身。
- 重排分数侧已饱和(③④⑤ + IoU 头四连负):再往上只剩底座升级一条路,或引入
  异源强模型(oracle5 = 90.7 的上限需要异源判别器才能吃到)。
- Flickr 短语域 −33pp:单域专家模型是既定方向,未启动;混合训已证伪(§18)。
- ONNX 导出命令已文档化(README §6.3,文本嵌入作图输入、塔在图外),导出执行
  受 2GiB cgroup 事件阻塞未跑。
- 当前无进行中或待看护进程;全部实验线关线。
