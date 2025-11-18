#!/bin/bash

#データ準備スクリプト

data_path="$(pwd)/data" #dataディレクトリまでのパスを入力
csv_path="$(pwd)/data/csv" #CSVファイルのディレクトリはdata/csvへの作成を推奨

for mode in train valid test
do
    echo "Running mode: ${mode}"

    python utils/wav2spe.py \
        --data_path ${data_path} \
        --mode ${mode}

    python utils/make_csv.py \
        --data_path ${data_path} \
        --csv_path ${csv_path} \
        --mode ${mode}

done
