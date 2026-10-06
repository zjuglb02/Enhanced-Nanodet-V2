# -*- coding: utf-8 -*-
"""无标注图片 -> 冻结 Chinese-CLIP 伪标注(COCO json),附带伪标注质量评测。

标注模式:
    python tools/auto_annotate.py \
        --img-dir /root/autodl-tmp/COCO2017/val2017 \
        --out-json workspace/auto_annotated/pseudo_val.json \
        --vocab "人,汽车,狗" --max-images 500

质量评测模式(伪框当 detections、真实人工标注当 GT,直接出伪标注 mAP):
    python tools/auto_annotate.py \
        --img-dir /root/autodl-tmp/COCO2017/val2017 \
        --out-json workspace/auto_annotated/pseudo_val.json \
        --vocab "人,汽车,狗" --max-images 500 \
        --eval-gt /root/autodl-tmp/COCO2017/annotations/instances_val2017.json

词表顺序 = COCO 类别顺序时(如 80 类全词表)类别自动对齐;
自定义词表用 --eval-categories "person,car,dog" 给出等长的真实类别名。
"""

import argparse
import json
import os
import sys
import time

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(TOOLS_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import cv2  # noqa: E402

from nanodet_text.pseudo_label import PseudoLabeler, write_coco_json  # noqa: E402
from nanodet_text.proposals import generate_proposals  # noqa: E402

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def parse_args():
    p = argparse.ArgumentParser(description="Chinese-CLIP pseudo labeling")
    p.add_argument("--img-dir", type=str, required=True)
    p.add_argument("--out-json", type=str, required=True)
    p.add_argument("--vocab", type=str, required=True, help="逗号分隔中文词表(顺序=类别)")
    p.add_argument("--ckpt", type=str,
                   default=os.path.join(REPO_ROOT, "weights", "chinese_clip_vitb16_full.bin"))
    p.add_argument("--max-images", type=int, default=0, help="0 = 全部")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--no-fp16", action="store_true")
    # 候选框参数
    p.add_argument("--max-boxes", type=int, default=6000)
    p.add_argument("--work-max", type=int, default=640)
    # 打分/过滤参数
    p.add_argument("--prob-thr", type=float, default=0.10)
    p.add_argument("--sim-quantile", type=float, default=0.90)
    p.add_argument("--nms-thr", type=float, default=0.6)
    p.add_argument("--topk-per-class", type=int, default=40)
    # 断点续跑
    p.add_argument("--save-interval", type=int, default=200)
    p.add_argument("--resume", action="store_true", help="从已存在的 out-json 续跑")
    # 打分缓存:CLIP 打分结果按图存 npz;改阈值参数用 --from-cache 秒级重建 json
    p.add_argument("--scores-dir", type=str, default=None,
                   help="打分缓存目录(默认 <out-json 同目录>/scores_cache)")
    p.add_argument("--from-cache", action="store_true",
                   help="跳过 CLIP,仅从打分缓存重建伪标注 json(用于调阈值)")
    # 质量评测
    p.add_argument("--eval-gt", type=str, default=None,
                   help="真实 COCO 标注 json;提供时标注完成后评测伪标注质量")
    p.add_argument("--eval-categories", type=str, default=None,
                   help="与词表等长、顺序一致的真实类别名(词表非 COCO 80 类时必须)")
    return p.parse_args()


def list_images(img_dir):
    files = sorted(
        f for f in os.listdir(img_dir) if f.lower().endswith(IMG_EXTS)
    )
    return files


def img_id_of(fname):
    """val2017 式文件名 -> 数字 id;非纯数字文件名用稳定哈希。"""
    stem = os.path.splitext(fname)[0]
    return int(stem) if stem.isdigit() else abs(hash(stem)) % (10 ** 9)


def scores_dir_of(args):
    return args.scores_dir or os.path.join(
        os.path.dirname(os.path.abspath(args.out_json)), "scores_cache"
    )


def postprocess(args, vocab):
    """从打分缓存重建伪标注 json(不加载 CLIP,调阈值秒级完成)。"""
    import numpy as np

    from nanodet_text.pseudo_label import boxes_to_anns

    sdir = scores_dir_of(args)
    caches = sorted(f for f in os.listdir(sdir) if f.endswith(".npz"))
    assert caches, "打分缓存为空: {}".format(sdir)
    print("[auto] from-cache: {} images, thr={:.2f} q={:.3f} nms={:.2f} topk={}".format(
        len(caches), args.prob_thr, args.sim_quantile, args.nms_thr, args.topk_per_class))
    images, anns_by_image = [], {}
    for f in caches:
        z = np.load(os.path.join(sdir, f))
        iid = int(os.path.splitext(f)[0])
        w, h = (int(v) for v in z["wh"])
        images.append(dict(id=iid, file_name=str(z["fname"]), width=w, height=h))
        anns_by_image[iid] = boxes_to_anns(
            z["boxes"], z["probs"], z["sims"], len(vocab),
            prob_thr=args.prob_thr, sim_quantile=args.sim_quantile,
            nms_thr=args.nms_thr, topk_per_class=args.topk_per_class,
        )
    n = write_coco_json(images, anns_by_image, vocab, args.out_json)
    print("[auto] DONE(cache): {} images -> {} anns -> {}".format(len(images), n, args.out_json))
    return images, n


def annotate(args, vocab):
    import numpy as np

    from nanodet_text.pseudo_label import boxes_to_anns

    labeler = None
    sdir = scores_dir_of(args)
    os.makedirs(sdir, exist_ok=True)
    if not args.from_cache:
        labeler = PseudoLabeler(
            args.ckpt, vocab,
            device=args.device, batch_size=args.batch_size,
            use_fp16=not args.no_fp16,
        )
        print("[auto] logit_scale = {:.2f}".format(labeler.logit_scale))

    files = list_images(args.img_dir)
    if args.max_images > 0:
        files = files[: args.max_images]
    print("[auto] {} images to annotate".format(len(files)))

    # 断点续跑:读入已有结果
    images, anns_by_image = [], {}
    done = set()
    if args.resume and os.path.isfile(args.out_json):
        with open(args.out_json) as f:
            prev = json.load(f)
        images = prev.get("images", [])
        for a in prev.get("annotations", []):
            anns_by_image.setdefault(a["image_id"], []).append(a)
        done = {im["file_name"] for im in images}
        print("[auto] resume: {} images already done".format(len(done)))

    prop_kwargs = dict(work_max=args.work_max, max_boxes=args.max_boxes)
    score_kwargs = dict(
        prob_thr=args.prob_thr, sim_quantile=args.sim_quantile,
        nms_thr=args.nms_thr, topk_per_class=args.topk_per_class,
    )

    t0, total_anns = time.time(), 0
    for i, fname in enumerate(files):
        if fname in done:
            continue
        iid = img_id_of(fname)
        cache_path = os.path.join(sdir, "{}.npz".format(iid))
        if os.path.isfile(cache_path):
            z = np.load(cache_path)
            boxes, probs, sims = z["boxes"], z["probs"], z["sims"]
            w, h = (int(v) for v in z["wh"])
        else:
            img = cv2.imread(os.path.join(args.img_dir, fname))
            if img is None:
                print("[auto] WARN: cannot read {}".format(fname))
                continue
            h, w = img.shape[:2]
            boxes = generate_proposals(w, h, **prop_kwargs)
            probs, sims = labeler.score(img, boxes)
            np.savez_compressed(
                cache_path, boxes=boxes, probs=probs.numpy(), sims=sims.numpy(),
                wh=np.array([w, h]), fname=np.array(fname),
            )
        anns = boxes_to_anns(boxes, probs, sims, len(vocab), **score_kwargs)
        anns_by_image[iid] = anns
        images.append(dict(id=iid, file_name=fname, width=w, height=h))
        total_anns += len(anns)

        if (i + 1) % 50 == 0:
            dt = time.time() - t0
            print("[auto] {}/{} | {:.2f} img/s | {} anns".format(
                i + 1, len(files), (i + 1 - len(done)) / max(dt, 1e-9), total_anns))
        if (i + 1) % args.save_interval == 0:
            n = write_coco_json(images, anns_by_image, vocab, args.out_json)
            print("[auto] checkpoint saved: {} images, {} anns".format(len(images), n))

    n = write_coco_json(images, anns_by_image, vocab, args.out_json)
    print("[auto] DONE: {} images -> {} anns -> {}".format(len(images), n, args.out_json))
    return images, n


def evaluate(args, vocab, images):
    """伪标注当 detections、真实标注当 GT 的 COCO 评测。"""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    import numpy as np

    gt = COCO(args.eval_gt)
    real_ids = sorted(gt.getCatIds())
    real_names = [c["name"] for c in gt.loadCats(real_ids)]
    if args.eval_categories:
        # 词表可为任意语言,按位置对齐到 GT 英文类别名
        wanted = [w.strip() for w in args.eval_categories.split(",")]
    elif len(vocab) == len(real_ids) and all(v in real_names for v in vocab):
        wanted = list(vocab)  # 词表本身就是 GT 类别名(按序)
    else:
        raise SystemExit(
            "词表长度({})与 GT 类别数({})不同,请用 --eval-categories 给出与词表"
            "等长且顺序一致的英文类别名".format(len(vocab), len(real_ids))
        )
    assert len(wanted) == len(vocab), "--eval-categories 与词表长度不一致"
    name2id = dict(zip(real_names, real_ids))
    try:
        cat_map = {k + 1: name2id[wanted[k]] for k in range(len(vocab))}
    except KeyError as e:
        raise SystemExit("GT 中找不到类别 {}: 检查 --eval-categories / 词表".format(e))

    with open(args.out_json) as f:
        pred = json.load(f)
    dets = []
    for det_id, a in enumerate(pred["annotations"], start=1):
        x, y, w, h = a["bbox"]
        dets.append(dict(
            id=det_id, image_id=a["image_id"], category_id=cat_map[a["category_id"]],
            bbox=[x, y, w, h], area=float(w) * float(h), score=a["score"],
        ))
    if not dets:
        raise SystemExit("没有伪标注可评测;尝试降低 --prob-thr")

    # 评测范围 = 伪标注覆盖且在 GT 中存在的图
    gt_file2id = {im["file_name"]: im["id"] for im in gt.dataset["images"]}
    img_ids = sorted({gt_file2id[im["file_name"]] for im in pred["images"]
                      if im["file_name"] in gt_file2id})
    dummy = {"images": gt.dataset["images"], "annotations": dets,
             "categories": gt.dataset["categories"]}
    import tempfile
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(dummy, f)
        tmp_path = f.name
    pred_coco = COCO(tmp_path)
    os.unlink(tmp_path)

    e = COCOeval(gt, pred_coco, iouType="bbox")
    e.params.imgIds = img_ids
    e.params.catIds = sorted(set(cat_map.values()))
    e.evaluate()
    e.accumulate()
    e.summarize()
    print("[eval] pseudo-label mAP@0.5:0.95 = {:.4f}  mAP@0.5 = {:.4f}".format(
        e.stats[0], e.stats[1]))

    # per-class AP
    id2name = {rid: wanted[k - 1] for k, rid in cat_map.items()}  # real_id -> 词表名
    print("[eval] per-class AP@0.5:0.95 (词表名):")
    for ci, rid in enumerate(sorted(set(cat_map.values()))):
        s = e.eval["precision"][0, :, ci, 0, 2]
        s = s[s > -1]
        ap = float(np.mean(s)) if s.size else float("nan")
        print("  {:<8s} AP = {:.3f}  n_gt = {}".format(
            id2name[rid], ap, len(gt.getAnnIds(imgIds=img_ids, catIds=[rid]))))


def main():
    args = parse_args()
    vocab = [w.strip() for w in args.vocab.split(",") if w.strip()]
    assert vocab, "empty vocab"
    print("[auto] vocab ({}): {}".format(len(vocab), vocab))

    if args.from_cache:
        postprocess(args, vocab)
    elif not (args.resume and os.path.isfile(args.out_json)):
        annotate(args, vocab)
    else:
        print("[auto] resume: {} exists, skip annotation".format(args.out_json))
    if args.eval_gt:
        evaluate(args, vocab, None)


if __name__ == "__main__":
    main()
