#!/bin/bash

#学習スクリプト

result_path="$(pwd)/result" #重みファイルがここに保存されます
csv_path="$(pwd)/data/csv"
models="DNN+Norm+Drop" #DNN:線形層のみ, DNN+Norm+Drop:平滑化とドロップアウト

ep=10
bs=32

python3 train.py \
    --epochs ${ep} \
    --batch_size ${bs} \
    --result_path ${result_path} \
    --csv_path ${csv_path} \
    --models ${models}
