# -*- coding: utf-8 -*-
"""Flickr30k Entities 官方 test 划分 -> 中性短语定位评测集(方案C)。

背景:RefCOCO 系全部来自 COCO 图池,与我们的训练图有重叠;Flickr30k
Entities 图像独立于 COCO,是最干净的中性对比场。协议 = 标准短语定位:
每句中标注的 visual 短语(有 chain 框)作为查询,预测 top-1 框,
IoU>=0.5 且命中该 chain 的任意一个 GT 框记对(Recall@1,entities
论文/GroundeR 一脉口径)。

格式实测(BryanPlummer/flickr30k_entities 的 annotations.zip):
    Sentences/<id>.txt  每行一句,短语标作 [/EN#N/type phrase text](N=chain id)
    Annotations/<id>.xml <object><name>N</name>...<bndbox>xmin..ymax</bndbox>
                         一个 object 可有多个 <name>(同框属多条 chain)
    test.txt            官方 test 的 1000 个图像 id(裸数字)

样本 id:int64 = imgid*1000 + sent_idx*100 + phrase_idx;每 chain 框一条 ann。

产物(workspace/flickr30k_eval/):
    flickr_test.json          images/annotations(categories id 1 目标,bbox xywh)
    texts_flickr_test.json    {str(sample_id): phrase_text}

用法(仓库根目录):
    python tools/prepare_flickr_entities.py \
        --ann-root /tmp/flickr_annotations --split /tmp/flickr_test.txt \
        --img-dir /root/autodl-tmp/flickr30k/flickr30k-images
"""

import argparse
import json
import os
import re
import xml.etree.ElementTree as ET

EN_RE = re.compile(r"EN#(\d+)")


def parse_args():
    p = argparse.ArgumentParser(description="Flickr30k Entities -> phrase grounding eval json")
    p.add_argument("--ann-root", required=True, help="含 Sentences/ 与 Annotations/ 的目录")
    p.add_argument("--split", required=True, help="test.txt(每行一个图像 id)")
    p.add_argument("--img-dir", required=True, help="flickr30k-images 目录(存在性核验)")
    p.add_argument("--out-dir", default="workspace/flickr30k_eval")
    return p.parse_args()


def parse_sentence_line(line):
    """一行 -> {'sentence':..., 'phrases':[{'chain':int,'text':str}]}(实测格式)。"""
    words = []
    phrases = []
    cur = None  # [chain, [tokens]]
    for tok in line.split():
        if cur is not None:
            if tok.endswith("]"):
                cur[1].append(tok[:-1])
                phrases.append(dict(chain=cur[0], text=" ".join(cur[1])))
                cur = None
            else:
                cur[1].append(tok)
            words.append(tok.lstrip("[").rstrip("]"))
            continue
        if "[" in tok:
            m = EN_RE.search(tok)
            if m is None:
                words.append(tok.strip("[]"))
                continue
            in_phrase_tail = tok.split("]", 1)
            head = in_phrase_tail[0]  # 例: [/EN#1/people
            segs = head.lstrip("[").split("/")
            chain = int(m.group(1))
            # segs = ['', 'EN#N', type, ...];短语正文从 type 之后开始
            text_segs = segs[3:]
            if len(in_phrase_tail) == 2:  # 同一 token 内即闭合
                text_segs.append(in_phrase_tail[1])
                phrases.append(dict(chain=chain, text=" ".join(t for t in text_segs if t)))
            else:
                cur = [chain, [t for t in text_segs if t]]
            words.append(" ".join(text_segs))
        else:
            words.append(tok)
    return dict(sentence=" ".join(words), phrases=phrases)


def parse_xml(path):
    """Annotations xml -> [(chain_id, [x1,y1,x2,y2]), ...](一框可属多 chain)。"""
    root = ET.parse(path).getroot()
    boxes = []
    for obj in root.iter("object"):
        names = [int(n.text) for n in obj.iter("name")]
        bb = obj.find("bndbox")
        if bb is None or not names:
            continue
        xyxy = [float(bb.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax")]
        for n in names:
            boxes.append((n, xyxy))
    return boxes


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    with open(args.split) as f:
        img_ids = [l.strip() for l in f if l.strip()]

    images, annotations, texts = [], [], []
    ann_id = 1
    sample_id = 1
    n_sent = n_phrase = n_skip_chain = n_miss_img = 0
    for imgid in img_ids:
        fname = imgid + ".jpg"
        if not os.path.isfile(os.path.join(args.img_dir, fname)):
            n_miss_img += 1
            continue
        sent_path = os.path.join(args.ann_root, "Sentences", imgid + ".txt")
        xml_path = os.path.join(args.ann_root, "Annotations", imgid + ".xml")
        chain_boxes = {}
        for chain, xyxy in parse_xml(xml_path):
            chain_boxes.setdefault(chain, []).append(xyxy)
        with open(sent_path, encoding="utf-8") as f:
            lines = [l for l in f.read().split("\n") if l.strip()]
        for si, line in enumerate(lines):
            sent = parse_sentence_line(line)
            n_sent += 1
            for pi, ph in enumerate(sent["phrases"]):
                boxes = chain_boxes.get(ph["chain"], [])
                if not boxes:
                    n_skip_chain += 1  # 非视觉短语(无框 chain)
                    continue
                sid = int(imgid) * 1000 + si * 100 + pi
                images.append(dict(id=sid, file_name=fname, width=0, height=0))
                texts.append((sid, ph["text"]))
                for x1, y1, x2, y2 in boxes:
                    w, h = x2 - x1, y2 - y1
                    if w < 1 or h < 1:
                        continue
                    annotations.append(dict(id=ann_id, image_id=sid, category_id=1,
                                            bbox=[round(x1, 2), round(y1, 2),
                                                  round(w, 2), round(h, 2)],
                                            area=round(w * h, 2), iscrowd=0))
                    ann_id += 1
                n_phrase += 1
                sample_id += 1

    coco = dict(
        info=dict(description="Flickr30k Entities phrase grounding eval"),
        licenses=[], images=images, annotations=annotations,
        categories=[dict(id=1, name="目标")])
    tag = os.path.splitext(os.path.basename(args.split))[0]  # test / val
    out_json_path = os.path.join(args.out_dir, "flickr_{}.json".format(tag))
    with open(out_json_path, "w") as f:
        json.dump(coco, f)
    with open(os.path.join(args.out_dir, "texts_flickr_{}.json".format(tag)), "w") as f:
        json.dump({str(sid): t for sid, t in texts}, f, ensure_ascii=False)
    print("[flickr] 图 {} 缺 {} | 句 {} | 视觉短语 {}(跳过无框 chain {})"
          .format(len(img_ids) - n_miss_img, n_miss_img, n_sent, n_phrase, n_skip_chain))
    print("[flickr] -> {}".format(out_json_path))


if __name__ == "__main__":
    main()
