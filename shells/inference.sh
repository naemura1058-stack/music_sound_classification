#!/bin/bash
#推論スクリプト

models="DNN+Norm+Drop" #使用モデル
pt_path="$(pwd)/result" #重みディレクトリ

python3 inference.py \
    --pt_path ${pt_path}/best_model_${pt_file}.pt \
    --models ${models}    