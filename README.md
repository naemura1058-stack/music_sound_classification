<<<<<<< HEAD
# 11種類の楽器音分類モデル

# 概要
このプログラムはMagenta (Google Magenta)が提供しているNSynthデータセットを用いた楽器音分類モデルです．
作成者自身が深層学習モデルの構築とPyTorchの理解を深めるために作成したプログラムです

# データセットの準備
dataディレクトリ内に学習・検証・評価データセットをダウンロードの上，解凍してください
```
wget http://download.magenta.tensorflow.org/datasets/nsynth/nsynth-train.jsonwav.tar.gz

wget http://download.magenta.tensorflow.org/datasets/nsynth/nsynth-valid.jsonwav.tar.gz

wget http://download.magenta.tensorflow.org/datasets/nsynth/nsynth-test.jsonwav.tar.gz
```

次に，ダウンロードしたデータからスペクトルを作成・保存します
```
bash shells/create_data.sh
```

# モデルの学習
本プログラムでは単純な線形層のみ使用したモデル(DNN)と線形層に平滑化とドロップアウトを追加したモデル(DNN+Norm+Drop)を用意してます．
```
bash shells/train.sh
```

# モデルの推論
推論ではAccuracy，F1 Score, Confusion Matrixを用いて分類制度を評価します．
```
bash shells/inference.sh
```

=======
# music_sound_classification
>>>>>>> df31b7a9005c4a6d0e985084bc37f95cf5a20f71
