# -*- coding: utf-8 -*-
"""NanoDet-Text COCO 评测入口(复用 tools/test.py 全部逻辑,只注册 NanoDetText)。

用法(必须在仓库根目录执行):
    python tools/test_text.py --config config/enhanced_nanodet_cnclip_416_s.yml \
        --model workspace/enhanced_nanodet_cnclip_416_s/model_best/model_best.ckpt
"""

import os
import sys

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(TOOLS_DIR)
for p in (REPO_ROOT, TOOLS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import nanodet_text  # noqa: F401  注册 NanoDetText(build_model 补丁,必须先导入)

from test import main, parse_args  # noqa: E402  复用 tools/test.py


if __name__ == "__main__":
    args = parse_args()
    main(args)
