# NanoDet-Text:基于 Chinese-CLIP 的文本条件开放词汇检测器

在 Enhanced NanoDet(V2)上增加的检测器变体:**分类权重不再是固定的 80 类卷积核,
而是"区域嵌入 @ 文本嵌入"的相似度 logits**。文本嵌入来自冻结的
[Chinese-CLIP](https://github.com/OFA-Sys/Chinese-CLIP)(OFA-Sys,ViT-B/16,
文本塔 RoBERTa-wwm-ext-base-chinese,embed_dim=512)。训练仍走 COCO 常规监督
(QFL + DFL + GIoU,DynamicSoftLabelAssigner,aux 头引导标签分配),
只是分类目标从固定卷积核换成中文词表嵌入的对比相似度。

**推理时换词表 = 换分类权重,无需重训**(开放词汇);词表也可以来自一张参考图
(CLIP 视觉塔嵌入,图例查图)。

## 本目录新增内容(未改动任何已有文件)

| 文件 | 作用 |
|---|---|
| `nanodet_text/__init__.py` | 导入即把 `NanoDetText` 注册进 `nanodet.model.arch.build_model`(monkey-patch) |
| `nanodet_text/text_encoder.py` | 冻结 Chinese-CLIP 文本塔,`embed_class_names(词表) -> [K,512]` |
| `nanodet_text/visual_encoder.py` | Chinese-CLIP 视觉塔,图例查图的 query 嵌入 |
| `nanodet_text/head.py` | `NanoDetTextHead`(主头)+ `SimpleConvTextHead`(辅助头) |
| `nanodet_text/arch.py` | `NanoDetText`(结构同 NanoDet-Plus,双文本头) |
| `config/enhanced_nanodet_cnclip_416_s.yml` | s 规模起步配置(COCO 80 类中文词表) |
| `tools/prepare_chinese_clip.py` | 下载 + 自检 Chinese-CLIP 权重 |
| `tools/train_text.py` / `tools/test_text.py` | 训练 / COCO 评测入口 |
| `tools/text_detect.py` | 开放词汇 demo(`--text` 或 `--exemplar`) |

注册采用导入期补丁:**先 `import nanodet_text`,之后 `build_model` 对
`arch.name: NanoDetText` 返回新模型;不导入时原仓库行为分毫不差。**

## 安装与准备(一次性)

```bash
pip install cn-clip lmdb==1.3.0 timm easydict
python tools/prepare_chinese_clip.py     # 下载 ~753MB 到 weights/chinese_clip_vitb16_full.bin 并自检
# 网络不通时可手动下载后放到该路径:
# https://hf-mirror.com/OFA-Sys/chinese-clip-vit-base-patch16/resolve/main/clip_cn_vit-b-16.pt
```

## 训练 / 评测(仓库根目录执行)

```bash
python tools/train_text.py config/enhanced_nanodet_cnclip_416_s.yml
python tools/test_text.py --config config/enhanced_nanodet_cnclip_416_s.yml \
    --model workspace/enhanced_nanodet_cnclip_416_s/model_best/model_best.ckpt
```

- 训练配置里 `arch.class_names` 是 **COCO 80 类中文名**(词表),构建模型时
  离线编码成 `text_emb[80,512]` 写入双头后即释放编码器——训练零 CLIP 开销。
- 顶层 `class_names`(英文)只用于 COCO 评测命名,顺序与中文词表一一对应。
- checkpoint 会随权重保存 `text_emb`(state_dict buffer),加载即恢复词表。

## 开放词汇 demo

```bash
# 文本查图:任意中文词表
python tools/text_detect.py \
    --config config/enhanced_nanodet_cnclip_416_s.yml \
    --model  workspace/enhanced_nanodet_cnclip_416_s/model_best/model_best.ckpt \
    --image  demo.jpg --text "狗,猫,遥控器" --out det.jpg --score_thr 0.35

# 图例查图:一张参考图作为 query(同一 512 维空间)
python tools/text_detect.py ... --image scene.jpg --exemplar crop.jpg --names "目标物"
```

注意:
- Chinese-CLIP 对英文文本编码弱,词表请用**中文**(成语/口语词亦可)。
- 可视化标签由 OpenCV Hershey 字体绘制,不支持中文;demo 控制台会输出
  `词表名 + 分数 + 坐标` 的完整图例。
- 未训练词表(如"遥控器")的召回依赖 CLIP 零样本对齐质量,首版以"可用"为目标。

## 设计要点

```
cls_convs -> AsymmetricDecoupleConv(feat, 512, 4*(reg_max+1))
cls_feat  = L2Normalize(cls_feat)                    # 区域嵌入
text_emb  = ChineseCLIP("一张{}的照片") -> [K,512]   # 冻结,离线
logits    = logit_scale * text_emb @ cls_feat        # 相似度分类
损失      = QFL(logits) + DFL + GIoU                 # 回归支路不变
```

- QFL 背景类下标 = `pred.size(1)` = 词表行数,DSL assigner one-hot 宽度 =
  `pred_scores.shape[-1]`——两者均动态取宽,因此**词表大小在推理时可任意**
  (`set_vocabulary` 换任意 K,`num_prompts` 取自 `text_emb.shape[0]`)。
- `logit_scale` 可学习,初始 `ln(1/0.07)`,clamp 到 `[0, ln100]`(同 CLIP 惯例)。
- 主/辅头共享同一份词表嵌入,保证 aux 引导的标签分配与主头一致。

## 无标签自训练(伪标注 + 软标签)

只有图片、没有标注时:用冻结 Chinese-CLIP 给图片打伪标签,再正常训练。
类别体系 = 你给的中文词表,流程两步:

```bash
# 1) 伪标注:稠密候选框 -> CLIP 逐框打分 -> 词表 softmax + 自适应阈值 + NMS
#    产出 COCO 格式 json,每条 ann 带 score(CLIP 置信度)
python tools/auto_annotate.py \
    --img-dir /path/to/images \
    --out-json workspace/auto_annotated/pseudo_train.json \
    --vocab "安全帽,吊车,反光衣"

# 2) 训练:配置指向上面的伪 json(config/enhanced_nanodet_cnclip_autolabel_416_s.yml)
python tools/train_text.py config/enhanced_nanodet_cnclip_autolabel_416_s.yml
```

质量评测(不训练,直接量化伪标注好坏;把伪框当 detections、人工 GT 当 GT):

```bash
python tools/auto_annotate.py ... --eval-gt /path/to/instances_val2017.json
# 词表 = COCO 80 中文类时类别自动对齐;自定义词表需 --eval-categories "helmet,crane,..."
```

工作方式:

| 组件 | 说明 |
| --- | --- |
| `nanodet_text/proposals.py` | 多尺度滑窗候选框(≤640 工作分辨率,~3500 框/图) |
| `nanodet_text/pseudo_label.py` | `PseudoLabeler`:CLIP fp16 批量编码裁块,概率+类内分位数双重过滤,per-class NMS |
| `nanodet_text/dataset.py` | `PseudoCocoDataset`:读 `ann.score` → meta `gt_scores` |
| `nanodet_text/head.py` | 软标签 QFL:目标 = `IoU × CLIP 置信度`;无 `gt_scores` 时行为与监督训练完全一致 |

调参指南(默认值 = COCO val2017 80 类扫描后的推荐:prob-thr 0.10 /
sim-quantile 0.90 / nms-thr 0.6 / topk 40):

- 打分缓存:CLIP 打分按图存 `scores_cache/*.npz`;改阈值后用 `--from-cache`
  秒级重建 json,**无需重跑 CLIP**;
- 召回不足 → 降 `--prob-thr`(默认 0.10)或降 `--sim-quantile`(默认 0.90);
- 误框太多 → 升 `--prob-thr`、降 `--topk-per-class`(默认 40)、降 `--nms-thr`(默认 0.6);
- 注意 `--prob-thr` 是词表 softmax 后的概率,**词表越小该值应越高**
  (3 类词表建议 0.4+;分位数阈值与词表大小无关);
- 小目标 → 升 `--max-boxes` 并降 `--work-max`(更细的工作分辨率,更慢);
- 已知局限:整框 CLIP 打分偏爱"包含判别区域"的裁块而非紧贴目标的框,
  高瘦/密集类(如人群中的"人")伪框 IoU 偏低——这类目标建议配合少量人工
  标注或框精修;大而分离的目标(典型工业场景)效果最好;
- 训练建议:先跑 `--eval-gt` 看 mAP,目标类 AP 明显高于随机再投入训练;
  可选课程学习——在配置里取消 `schedule.load_model` 注释,从 COCO 监督预训练
  权重热启动(仅同词表有效)。
- 量级参考(COCO val2017,80 类中文词表,500 图):伪标注 mAP≈0.014 /
  mAP50≈0.05;AR(large)≈0.27;单图速度 fp16 ≈0.2-0.4 张/秒(vGPU-32G)。
- 注意:伪标签训练的 eval 是自参照(拿伪 GT 评伪模型),真实精度须另用
  `--eval-gt` 式离线评测或少量人工标注校验。

## RefCOCO 逐样本文本条件训练(box + 自由文本对)

已有"图片 + box + 文本描述"标注(描述不限于固定词表)时的监督训练路线,
以 RefCOCO 为模板:每条样本 = 一图 + 一句指称 + 该句唯一 GT 框,
句嵌入离线预编码,训练时经 `meta["text_emb"]` 以 `[B,1,512]` 词表注入双头
(见 `NanoDetText.forward_train` 与 `_TextHeadMixin._similarity_from_embedding`
的 3-D einsum 分支)。全局词表此时只是 K=1 占位,推理换词表不受影响。

```bash
# 1) 数据(图片零下载:RefCOCO 的 2014 图与本地 COCO2017 同批)
#    parquet 来自 hf-mirror.com/datasets/jxu124/refcoco
python tools/prepare_refcoco.py \
    --parquet train /tmp/refcoco_train.parquet --parquet val /tmp/refcoco_val.parquet \
    --out-dir workspace/refcoco

# 2) 训练(正式 10 epoch / 冒烟 400 iter 两份配置)
python tools/train_text.py config/refcoco_text_416_s.yml

# 3) REC 评测:每句取 top-1 框,IoU>=0.5 记对
python tools/test_refcoco.py --config config/refcoco_text_416_s.yml \
    --model workspace/refcoco_text_416_s/model_last.ckpt \
    --ref-json workspace/refcoco/ref_val.json --texts workspace/refcoco/texts.json
```

自定义 box-文本对数据:按 `prepare_refcoco.py` 的产出格式组织
(json 每句一条样本 + 句嵌入 npy),或归并成固定词表走标准 CocoDataset
配置(见上文"训练 / 评测"节)。注意 Chinese-CLIP 文本塔对英文编码偏弱
(RefCOCO 为英文句,靠可学习的 512 维投影补偿);中文描述效果更佳。

### ⚠️ 硬性策略:text-prompt 检测一律不用 EMA(2026-09-22 起)

新写的训练配置**一律不要配置 `model.weight_averager`**,原因(实现时序缺陷):

1. `TrainingTask.__init__` 构建时即把**随机初始化**模型 deepcopy 成 `avg_model`;
2. `schedule.load_model` 热启动权重其后才装入 `task.model`(tools/train.py:121)
   —— EMA 从未见过热启动权重,decay 0.9998 下 ep1 末仍含 ~37% 随机参数;
3. `validation`/`predict` 在配置了 weight_averager 时全走 EMA,且
   `load_model_weight` 会用 `avg_model.*` 覆盖裸键 → 训练日志、离线评测、
   ckpt 复用三条路全部评到被污染模型。

实测:v5 ep3 REC 真值 58.3%,EMA 版测得 0.67%;同一 ckpt 正确类命中 44/96
(raw) vs 0/96(EMA)。v1-v6 的全部"失败"判定皆因此作废。

评测旧 checkpoint(含 avg_model 键的)必须:
- REC:`tools/test_refcoco.py ... --weights raw`(现已默认 raw)
- COCO mAP:`tools/test_text_raw.py`(强制 raw)

若某天确需 EMA,必须在 load_model 之后重新 seed EMA——那要改
`nanodet/trainer/task.py`(被"只新增文件"硬约束禁止),所以现实做法就是不用。

## 文本编码器可选:中文 (Chinese-CLIP) / 英文 (OpenAI CLIP)

`build_text_encoder(cfg)`(`nanodet_text/text_encoder.py`)是训练配置与评测脚本共用的
唯一编码器分发点,按 `text_encoder.name` 分发:

```yaml
# 训练/评测配置里(默认缺省 = chinese_clip,既有配置零变化):
model:
  arch:
    text_encoder:
      name: clip_en                     # chinese_clip | clip_en
      ckpt_path: weights/clip_vitb16_en_text.bin   # 英文权重(tools/prepare_english_clip.py 产出)
```

| | `chinese_clip`(默认) | `clip_en` |
|---|---|---|
| 模型 | OFA-Sys Chinese-CLIP ViT-B/16 文本塔 | OpenAI CLIP ViT-B/16 文本塔 |
| 权重 | weights/chinese_clip_vitb16_full.bin | weights/clip_vitb16_en_text.bin(仅文本侧,fp16) |
| tokenizer | cn_clip 中文 | OpenAI BPE(`truncate=True`,77 ctx) |
| 嵌入维度 | 512(L2 归一化) | 512(L2 归一化) |
| 原生语言 | 中文 | 英文 |

**关键约束:两种编码器的嵌入空间互不相通。** 切换 `name` 之后必须:
1. 用同一编码器**重新生成句嵌入**(`sent_emb.npy`;`tools/prepare_refcoco.py` 等数据
   构建脚本目前内置 Chinese-CLIP,英文路线需改用 build_text_encoder 重新出嵌入);
2. **重新训练**(或至少重新对齐检测头)——不能在中文 CLIP 空间训练出的模型
   (如 merged ep12fin)上直接换英文嵌入评测,那等于喂入随机方向的文本条件。

权重点位:英文文本塔抽取 `python tools/prepare_english_clip.py`(读官方 jit 缓存
~/.cache/clip/ViT-B-16.pt,峰值内存 ~1GB,2GB cgroup 下不可运行)。
评测链路(tools/test_refcoco.py)与训练构建(nanodet_text/arch.py set_vocabulary)
均已走 build_text_encoder 分发。
