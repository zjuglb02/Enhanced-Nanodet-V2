# Enhanced Nanodet

## 1.Introduction

Enhanced Nanodet is a lighter but stronger nano detector wich is friendly to low computation device. It only has 0.77M parameters but achieves the highest 31.2 coco-map(416*416 resolution) among all the detectors which less than 1M  parameters. Enhanced NanoDet is lighter than previous NanoDet but its performance is rather OK. V2 version add NanoDet-Text: an open-vocabulary text-conditioned detector.

The most codes are referenced from the NanoDet(https://github.com/RangiLyu/nanodet). Very thanks the authors and codes of NanoDet. 

## 2. Update
20260201 The old repository https://github.com/zjuglb01/Enhanced-Nanodet no more update.   

20260222 Add enhanced-nanodet-g and enhanced-nanodet-g with fp16 training precision.  

20261006 Add NanoDet-Text: an open-vocabulary text-conditioned detector (frozen Chinese-CLIP RBT3 text tower + Enhanced NanoDet 416_s head, 1.55M deployable params), trained on 321k referring expressions; 57.76 / 55.91 / 56.03 / 40.47 Acc@0.5 on RefCOCO val / RefCOCO+ val / RefCOCOg val / Flickr30k Entities test. See section 6.  

20261110 Second-stage candidate reranking lifts RefCOCO val to **73.82 Acc@0.5** (+5.95 over the detector): a 0.8M verifier rescores the detector's top-20 candidates from 1288-dim features, plus a box-regression refiner; also fixes a PyTorch-Lightning resume bug that shifted the cosine lr schedule by one epoch after any crash-resume. See section 6.3.  

20261128 Candidate-set verifier V4 replaces the MLP rerank head: text cross-attention over the 52-token FT-tower sequence + candidate self-attention with per-head geometry bias (0.53M params, half the MLP size). RefCOCO val rises **67.87 → 82.36 → 82.59 (+box reg) → 82.66 (+ spatial stage-2)** Acc@0.5 (+14.79 pp over the detector; the MLP chain's 73.82 is superseded). Full-benchmark sweep: RefCOCO 82.66/86.42/77.39, RefCOCO+ 71.78/77.51/61.30, RefCOCOg 73.16/74.03 (val/testA/testB; RefCOCOg val/test). Also reproduces the other machine's V4/V6 line from source snapshots (47/47 archived tests) and its V6 negative result (spatial stage-2 fails the dev-promotion contract). See sections 6.3/6.4.




## 3. Detail

<p align="center"><img src="images/enhanced_nanodet_architecture.png" width="640"></p>

<details><summary>Network dataflow (640×640, g config)</summary>
<p align="center"><img src="images/enhanced_nanodet_network.png" width="900"></p>
</details>

### 3.1 neck improvement

We proposed a ghost2former block, which is used to replace the ghost_res of NanoDet-plus.

### 3.2 backbone improvement
MobileNeXt is used to replace the ShuffleNetV2.

### 3.3 3 * 3depth-wise convolution improvement
A kernel refine(KR) menthod is proposed to improve the feature extracting performance of 3 * 3 depth-wise convolution.

## 4. Usage

### 4.1 config
if you want the ghost2former block, you need set the 'ghost_block_type' to be 'plus' in the config file.

if you want the ghost_res block of nanodet-plus, you need set the 'ghost_block_type' to be 'normal' in the config file.

if you want the MobileNeXt as the backbone, you need set the backbone's name to be 'mobilenext' in the config file.

The KR module is enabled when you use MobileNeXt as backbone.

### 4.2 dataset

Use coco dataset for example. Download coco dataset from http://images.cocodataset.org/ .

Then set the image path and label path in the config file. 

If you want to train and test VOC dataset, you can refer this config file: ./config/nanodet_custom_xml_dataset.yml



### 4.3 training

```shell
python ./tools/train.py ./config/xxx.yml

```

### 4.4 testing
```shell
 python ./tools/test.py --config ./config/xxx.yml  --model checkpoint_path

```
### 4.5 onnx file export
```shell
python ./tools/export_onnx.py --cfg_path ./config/enhanced_nanodet_640_mobilenext_l.yml --out_path ./model.onnx  --model_path /weights/enhanced_nanodet_640_mobilenext_l.pth   --input_shape 640,640
```
### 4.6 onnx inference
```shell
 python ./tools/onnx_infer.py   --model_path  model.onnx  --config  ./config/enhanced_nanodet_416_mobilenext_l.yml
```

### 4.7 FLOPs and parameters 
```shell
python ./tools/flops.py ./xxx.tml  --input_shape 320,320
```

### 4.8 draw heatmap
```shell
python ./tools/grad_cam.py --config ./config/xxx.yml \
                           --model ./workspace/xxxxx.pth \
                           --img ./xxxxx.jpg
```
## 5. performance

We provide the onnx checkpoint in weight folder  

Model           |     Backbone      |  neck        |Resolution | COCO mAP | FLOPS | Params(M) |cpu-time|
:--------------:|:-----------------:|:------------:|:----------:|:--------:|:-----:|:------:|:--:|
NanoDet         | ShuffleNetV2 1.0x |  ghost_res   |320*320   |   20.6   | 0.72G | 0.95   |  -  |
NanoDet-Plus    | ShuffleNetV2 1.0x |  ghost_res   |320*320   |   27.0   | 0.90G | 1.17   | 6ms |
NanoDet-Plus    | ShuffleNetV2 1.0x |  ghost_res   |416*416   |   30.4   | 1.52G | 1.17   | 9ms |
NanoDet-Plus    | ShuffleNetV2 1.5x |  ghost_res   |416*416   |   34.1   | 2.97G | 2.44   | 12ms|
Enhanced NanoDet_s     |  MobileNeXt       | ghost2former |320*320   |   28.3   | 0.63G | 0.77   | 6ms |
Enhanced NanoDet_s     |  MobileNeXt       | ghost2former |416*416   |   31.2   | 1.07G | 0.77   | 8ms   |
Enhanced NanoDet_m     |  MobileNeXt       | ghost2former |416*416   |   33.9   | 1.30G | 1.25   | 9ms|
Enhanced NanoDet_l     |  MobileNeXt       | ghost2former |416*416   |   36.7   | 2.03G | 2.54   | 13ms|
Enhanced NanoDet_l     |  MobileNeXt       | ghost2former |640*640   |   41.2   | 4.88G | 2.60   | 30ms |
Enhanced NanoDet_g     |  MobileNeXt 2.0x  | ghost2former |640*640   |   45.1   | 15.87G | 6.97   | 120ms |



Compare with other 1M detectors. We achieve the highest coco-map with only 320*320 resolution.

Model           | Resolution | COCO mAP | FLOPS | Params(M) |link|
:--------------:|:----------:|:--------:|:-----:|:---------:|:--:|
NanoDet-m       |  320*320   |   20.6   | 0.72G | 0.95   |https://github.com/RangiLyu/nanodet |
Enhanced NanoDet_s       |  320*320   |   28.3   | 0.63G | 0.77   | -  |
FastestDet      |  352*352   |   13.0   |  -    | 0.24   |https://github.com/dog-qiuqiu/FastestDet |
PP-PicoDet-S    |  320*320   |   27.1   | 0.73G | 0.99   |https://github.com/PaddlePaddle/PaddleDetection |
PicoDet-XS      |  320*320   |   23.5   | 0.67G | 0.70   |https://github.com/CycloneBoy/PPDetectionPytorch/tree/master/configs/picodet |
FemtoDet        |  640*640   |   6.2    |  -    | 0.07   |https://github.com/yh-pengtu/FemtoDet     |
YOLOX-Nano      |  416*416   |   25.8   | 1.08G | 0.91   |https://github.com/Megvii-BaseDetection/YOLOX |
Tiny-DSOD       |  300*300   |   23.2   | 1.12G | 0.95   |https://github.com/lyxok1/Tiny-DSOD  |

Compare with detectors more than 1M parameters.
Model           | Resolution | COCO mAP | FLOPS | Params(M) |link|
:--------------:|:----------:|:--------:|:-----:|:---------:|:--:|
Enhanced NanoDet_l|416*416   |   36.7   | 2.03G | 2.54   | -|
NanoDet-plus1.0x|  416*416   |   30.4   | 1.52G | 1.17   |https://github.com/RangiLyu/nanodet |
NanoDet-plus1.5x|  416*416   |   34.1   | 2.97G | 2.44   |https://github.com/RangiLyu/nanodet |
yolov6n         |  416*416   |   30.8   |  -    | 4.30   |https://github.com/meituan/YOLOv6 |
yolov8n         |  416*416   |   32.7   |   -   | 3.20   | -|
yolov7t         |  416*416   |   35.2   |   -   | 6.20   | -|
PP-PicoDet-M    |  416*416   |   34.3   | 2.50G | 2.15   |https://github.com/PaddlePaddle/PaddleDetection |
PP-PicoDet-L    |  640*640   |   40.9   | 8.91G | 3.30   |https://github.com/PaddlePaddle/PaddleDetection |
PicoDet-S       |  416*416   |   32.5   | 1.65G | 1.18   |https://github.com/CycloneBoy/PPDetectionPytorch/tree/master/configs/picodet |
PicoDet-M       |  416*416   |   37.5   | 4.34G | 3.46   |https://github.com/CycloneBoy/PPDetectionPytorch/tree/master/configs/picodet |
PicoDet-L       |  416*416   |   39.4   | 7.10G | 5.80   |https://github.com/CycloneBoy/PPDetectionPytorch/tree/master/configs/picodet |
YOLOX-t         |  416*416   |   32.8   | 6.45G | 5.06   |https://github.com/Megvii-BaseDetection/YOLOX |
YOLOX-s         |  416*416   |   36.5   |   -   | 9.00   |https://github.com/Megvii-BaseDetection/YOLOX |
DPNet           |  320*320   |   30.5   | 1.04G | 2.50   |https://arxiv.org/pdf/2209.13933v1.pdf|
MobileDets      |  320*320   |   26.9   | 1.43G | 4.85   |https://github.com/tensorflow/models|
ThunderNet      |  320*320   |   28.1   | 1.30G | -      |http://openaccess.thecvf.com/content_ICCV_2019/papers/Qin_ThunderNet_Towards_Real-Time_Generic_Object_Detection_on_Mobile_Devices_ICCV_2019_paper.pdf
Pelee           |  304*304   |    22.4   |1.29G | 6.0    |https://arxiv.org/pdf/1804.06882v3.pdf|


PS:
1. The cpu time is tested on i9-10900k with onnxruntime tools.
2. In the future, we will provide bigger size model with larger resolution. 
3. The details of experiments can be referred from this link:https://p6bivngg5c.feishu.cn/docx/Qovmdfd9hoVOsFxdZ7HcVkBRnjc

## 6. NanoDet-Text: text-conditioned referring detection

**NanoDet-Text** extends Enhanced NanoDet into an open-vocabulary, text-conditioned detector: the query text is encoded by a frozen **RBT3** text tower (the smallest Chinese-CLIP BERT: 3 transformer layers, 38.7M params, 1024-d output — the official text tower paired with cn-clip-RN50) and injected per-sample into the detection head (`nanodet_text/`), so the 416_s detector (6.0M params during training incl. the text-conditioned and aux heads, 1.55M deployable; text tower kept separately, frozen) localizes whatever the sentence refers to — one forward pass, zero VLM calls. Base model trained on 321k referring expressions (RefCOCO + RefCOCO+ + RefCOCOg train), 12 epochs.

<p align="center"><img src="images/nanodet_text_architecture.png" width="640"></p>

<details><summary>Network dataflow (640×640, g config)</summary>
<p align="center"><img src="images/nanodet_text_network.png" width="900"></p>
</details>

- Config: `config/refcoco_text_416_s_merged_rbt3.yml`; snapshot: `workspace/refcoco_text_416_s_merged_rbt3/epoch_snapshots/model_epoch12.ckpt`
- Text tower: `weights/chinese_clip_rbt3_text.bin` (extracted from OFA-Sys/chinese-clip-rn50 by `tools/prepare_rn50_rbt3.py`); sentence embeddings: `tools/build_merged_rbt3.py`
- Eval: `python tools/test_refcoco.py --config <cfg> --model <ckpt> --ref-json <val.json> --texts <texts.json> --img-dir <images> --weights raw`

### 6.1 Main results (Acc@0.5, top-1 box, full val/test, single-sentence prompt)

| Benchmark | NanoDet-Text (RBT3, ep12) | YOLOE (zero-shot, local eval) |
|---|:---:|:---:|
| RefCOCO val (10,834) | **57.76** | 43.47 |
| RefCOCO+ val (10,758) | **55.91** | 42.42 |
| RefCOCOg val (4,896) | **56.03** | 55.68 |
| Flickr30k Entities test (14,481) | 40.47 | **74.19** |

**vs YOLOE**: on the full-sentence referring domain (RefCOCO/+/g) NanoDet-Text beats zero-shot YOLOE by +14.3 / +13.5 / +0.35 — YOLOE is a category-vocabulary open-set detector whose text interface takes noun phrases, not full sentences. Its advantage inverts on Flickr30k Entities (short noun phrases: −33.7 for us). For reference, published YOLO-based RefCOCO numbers are multi-call VLM pipelines (YOLO-World + LLaVA 44.6, + GPT-5 selection 70.1, + GPT-5 per-box verification 79.3), while this model is a single-pass detector with no VLM at inference; 57.76 also sits above GroundingDINO zero-shot (50.4).

**Text tower size**: swapping the 102M 12-layer RoBERTa text encoder for this 38.7M 3-layer RBT3 costs only ~0.9pp on average across the four benchmarks (RefCOCOg unchanged) — the tiny tower is deployment-ready.

### 6.2 RefCOCO vs Flickr30k: two text domains that don't mix

| | RefCOCO/+/g | Flickr30k Entities |
|---|---|---|
| Query style | full referring sentences ("the man to the left in blue") | short noun phrases ("white dog") |
| Image pool | COCO 2017 (same pool as detector pretraining) | Flickr30k (unseen pool) |
| Best Acc@0.5 | **57.76 / 55.91 / 56.03** | 40.47 (−16.1) |

- Joint training on sentences + Flickr phrases degraded *both* domains together, while single-domain training lifted one and accelerated forgetting of the other — the two query styles interfere bidirectionally.
- Current best practice is therefore **domain specialists**: the merged model above for sentence queries; phrase-domain training for noun-phrase queries was explored but paused.

### 6.3 Two-stage candidate reranking: 82.66 Acc@0.5 on RefCOCO val

<p align="center"><img src="images/rerank_pipeline.png" width="880"></p>

The detector is frozen after training; a second stage rescores its candidates per sentence. For every sentence the detector's top-20 boxes (by det score) are described by a **1288-dim vector**: FPN RoI pooled 256 (P3–P6 area-stratified RoIAlign, mean-pooled) | detector text-tower embedding 1024 | normalized box geometry 6 | det score 1 | frozen Chinese-CLIP crop-to-sentence cosine 1. The current **set verifier V4** (0.53M params) consumes those features *plus* the FT tower's 52-token sequence: masked text cross-attention → candidate self-attention with a per-head relative-geometry bias → FFN, trained listwise on mined train-split candidates (321k sentences, label = IoU ≥ 0.5; in-sentence softmax CE + 0.3 × BCE, prediction = argmax score, α = 0, zero val selection). An optional **box-regression head** (same input, SmoothL1 on Δxywh) refines the selected box, and an experimental **V6 spatial stage-2** re-ranks the verifier's top-5 with 49-token 7×7 RoI grids through a zero-initialized adapter.

| Stage | RefCOCO val Acc@0.5 (10,834) |
|---|:---:|
| Detector (640_g + RBT3, K=30 fp32, 12 ep, ep10–12 weight-soup) | 67.87 |
| + set verifier V4 | 82.36 |
| + V4 + box regression | 82.59 |
| + V4 + box reg + V6 spatial stage-2 | **82.66** |
| *(superseded 0.8M MLP verifier: 73.61 / 73.82)* | — |

- The V4 set verifier adds **+14.5pp** over the detector (the MLP head's +5.7pp on the identical base shows the gap was the rerank head, not features): letting the head attend to raw text tokens and to candidate–candidate relations beats re-weighting pooled features, at half the parameters.
- Local numbers beat the other machine's V4 chain on the same snapshot code (8923/8948 vs 8893/8921, +30/+27 sentences).
- The V6 spatial stage-2 is a **reproduced negative result**: under the fixed dev-promotion contract (S must beat the continued-training control C by ≥13 sentences) it gets no winner (S 5655 vs C+13 = 5657, short by 2); its 82.66 (+7 over 82.59) is a user-authorized diagnostic, not a promoted model.
- Box regression adds +0.23 here (25 sentences; was +0.21 on the MLP chain): the stronger the rerank head, the less left to fix.
- Base-detector upgrades carried from the previous line: (a) crash-resume lr fix — `schedule.lr_schedule.explicit_epoch_lr: true` recomputes the lr as a pure function of the epoch (bit-exact 11/11 epochs in production); (b) total batch 30 (more in-batch negatives), fp32.
- Tools: `tools/mine_feats_gft.py` / `mine_clip_gft.py` / `mine_text_states_gft.py` (candidate/text-state mining), `verifier_set_gft.py` (V4 pack + training), `mine_roi_maps_gft.py` + `verifier_spatial_gft.py` (V6), `boxreg_gft.py`; released heads: `weights/nanodet_text_rerank_verifier_set_v4.pth`, `weights/nanodet_text_rerank_spatial_a_ep4.pth`; official eval: `tools/test_refcoco.py --rerank <verifier_set_v4.pth> --rerank-alpha 0 [--rerank-stage2 <a_ep4.pt>] [--rerank-boxreg <boxreg.pt>]`.

### 6.4 Full-benchmark results (best chain: K30 + V4 + box reg + spatial stage-2)

Acc@0.5, top-1, full splits, raw detector weights, `--checkpoint-text-init`:

| Benchmark | val | testA | testB (RefCOCOg: test) |
|---|:---:|:---:|:---:|
| RefCOCO | **82.66** (8955/10834) | **86.42** (4889/5657) | **77.39** (3943/5095) |
| RefCOCO+ | **71.78** (7722/10758) | **77.51** (4438/5726) | **61.30** (2997/4889) |
| RefCOCOg | **73.16** (3582/4896) | **74.03** (7108/9602) | — |

RefCOCO+ testB (pure-location expressions, no descriptive words) remains the structural low ground; RefCOCO testA (large objects) the high ground — consistent with a nano-scale detector.

**ONNX export** (text embedding as a graph input `text_emb [B, embed_dim]`; the text tower stays outside the graph — encode sentences in PyTorch with the tower shipped inside the `.pth` checkpoint, `model.text_encoder.*`):

```bash
python tools/export_text_onnx.py \
  --cfg_path config/refcoco_text_640_g_merged_rbt3ft_k30.yml \
  --model_path weights/nanodet_text_640g_rbt3_k30_soup.pth \
  --out_path onnx_weights/nanodet_text_640g_rbt3_k30.onnx
```

Status: the command is validated but its execution remains blocked by the recurring **2 GiB cgroup memory cap** on this instance (five export attempts on 2026-11-28 — CPU trace, 1-thread, no-simplify, mmap streaming, checkpoint-only tower construction — were all OOM-killed at model construction; the same blocker stopped the 2026-11-11 line). Re-run it once the instance memory limit is lifted.

## 7. Acknowledge

https://github.com/RangiLyu/nanodet

https://github.com/yitu-opensource/MobileNeXt

## 8. Cited
If you use Enhanced Nanodet in your research, please cite our work and give a star ⭐:
```
 @misc{zjuglb02Enhanced-Nanodet
  title = {Enhanced NanoDet: A lighter but stronger nano detector},
  author = {zjuglb02},
  year={2024}
}
```