
python ./tools/export_onnx.py --cfg_path config/enhanced_nanodet_320_mobilenext_s.yml \
                                --out_path weights/enhanced_nanodet_320_mobilenext_s.onnx  \
                                --model_path  weights/enhanced_nanodet_320_mobilenext_s.pth \
                                --input_shape 320,320