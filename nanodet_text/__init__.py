# -*- coding: utf-8 -*-
# NanoDet-Text: Chinese-CLIP 文本条件开放词汇检测器
#
# 本包不修改任何已有文件:通过在导入期包装 `nanodet.model.arch.build_model`
# 完成 NanoDetText 的注册。用法:
#
#     import nanodet_text                      # 应用注册补丁(必须先于 build_model 导入方)
#     from nanodet.model.arch import build_model
#     model = build_model(cfg.model)           # cfg.model.arch.name == "NanoDetText"
#
# 不导入本包时,现有训练 / 测试 / 推理行为完全不变。

import copy

import nanodet.model.arch as _arch

_ARCH_NAME = "NanoDetText"


def _install_patch():
    _orig_build_model = _arch.build_model

    def build_model(model_cfg):
        # 不改动调用方传入的 cfg;仅按名字分发
        if model_cfg.get("arch", {}).get("name") == _ARCH_NAME:
            arch_cfg = copy.deepcopy(model_cfg.arch)
            arch_cfg.pop("name")
            from .arch import NanoDetText

            return NanoDetText(**arch_cfg)
        if model_cfg.get("arch", {}).get("name") == "NanoDetTextFT":
            arch_cfg = copy.deepcopy(model_cfg.arch)
            arch_cfg.pop("name")
            from .arch_ft import NanoDetTextFT

            return NanoDetTextFT(**arch_cfg)
        return _orig_build_model(model_cfg)

    _arch.build_model = build_model
    return build_model


build_model = _install_patch()


def _install_dataset_patch():
    """注册 PseudoCocoDataset(伪标注数据集,读 ann.score 作软标签)。"""
    import nanodet.data.dataset as _ds

    _orig_build_dataset = _ds.build_dataset

    def build_dataset(cfg, mode):
        if cfg.get("name") == "PseudoCocoDataset":
            dataset_cfg = copy.deepcopy(cfg)
            dataset_cfg.pop("name")
            from .dataset import PseudoCocoDataset

            return PseudoCocoDataset(mode=mode, **dataset_cfg)
        if cfg.get("name") == "RefCocoDataset":
            dataset_cfg = copy.deepcopy(cfg)
            dataset_cfg.pop("name")
            from .dataset import RefCocoDataset

            return RefCocoDataset(mode=mode, **dataset_cfg)
        if cfg.get("name") == "RefCocoDatasetFT":
            dataset_cfg = copy.deepcopy(cfg)
            dataset_cfg.pop("name")
            from .dataset_ft import RefCocoDatasetFT

            return RefCocoDatasetFT(mode=mode, **dataset_cfg)
        return _orig_build_dataset(cfg, mode)

    _ds.build_dataset = build_dataset
    return build_dataset


build_dataset = _install_dataset_patch()


def __getattr__(name):
    # 惰性再导出,避免 `import nanodet_text` 时立即加载 cn_clip(下载/显存都无必要)
    if name in ("ChineseCLIPTextEncoder", "ChineseCLIPVisualEncoder"):
        import importlib

        module = importlib.import_module(
            ".text_encoder" if name == "ChineseCLIPTextEncoder" else ".visual_encoder",
            __name__,
        )
        return getattr(module, name)
    if name in ("NanoDetText", "NanoDetTextHead", "SimpleConvTextHead", "NanoDetTextFT"):
        import importlib

        module_name = {".arch": ("NanoDetText",), ".head": ("NanoDetTextHead", "SimpleConvTextHead"),
                       ".arch_ft": ("NanoDetTextFT",)}
        for mod, names in module_name.items():
            if name in names:
                module = importlib.import_module(mod, __name__)
                return getattr(module, name)
    if name == "PseudoCocoDataset":
        from .dataset import PseudoCocoDataset

        return PseudoCocoDataset
    if name == "RefCocoDataset":
        from .dataset import RefCocoDataset

        return RefCocoDataset
    if name == "RefCocoDatasetFT":
        from .dataset_ft import RefCocoDatasetFT

        return RefCocoDatasetFT
    raise AttributeError(name)


__all__ = [
    "build_model",
    "build_dataset",
    "ChineseCLIPTextEncoder",
    "ChineseCLIPVisualEncoder",
    "NanoDetText",
    "NanoDetTextFT",
    "NanoDetTextHead",
    "PseudoCocoDataset",
    "RefCocoDataset",
    "RefCocoDatasetFT",
    "SimpleConvTextHead",
]
