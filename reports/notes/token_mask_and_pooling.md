# 作業ノート: 系列の空きを表すマスクの運び方と、まとめ方の事例

長さの違う系列の空き（パディング）を表すマスクを、ネットワークの層の間でどう運ぶかと、空きを除いて 1 本のベクトルへどうまとめるかの、公開実装の事例。RFD0227 のグリルで、マスクの運び方とまとめ方の案を比べるために調べた。

## 1. Keras は、マスクを Tensor に付けて運び、層に次のマスクを答えさせる

- 確かめた日: 2026-12-15
- 確かめた手段: 公開リポジトリの `master` のソースを web 取得で読み、該当の行を原文で照合した。公式のガイド（`keras.io/guides/understanding_masking_and_padding/`）は 404 で読めていない。
- 分かったこと:
  - マスクは、Tensor に付けた値（`get_keras_mask`・`set_keras_mask`）で次の層へ渡る。層の呼び出しは、入力に付いたマスクを、層の `mask` の引数へ入れる。
  - 次の層へ渡すマスクは、層の `compute_mask(inputs, previous_mask)` が答える。基底の既定は、受けたマスクをそのまま返す。
  - マスクを扱えるか（`supports_masking`）の既定は、`compute_mask` を上書きした層だけが真になる。扱えない層にマスクの付いた入力が来ると、止めずに警告し、マスクを捨てる。
  - `GlobalAveragePooling1D` は、マスクがあれば、有効な位置だけの平均を取る。分母は有効な位置の数で、下限を置かない。全部の位置が空きの行では 0 を 0 で割る（コードからの読み）。`compute_mask` は `None` を返し、まとめたあとへマスクを渡さない。
  - `Flatten` のソースにはマスクを扱う記述が無い。`supports_masking` の既定により、マスクの付いた入力には警告を出し、空きの位置の値もそのまま並べる（コードからの読み）。
- 出典:
  - Keras `keras/src/layers/layer.py`（`Layer.__init__`、`compute_mask`、`__call__`）. https://github.com/keras-team/keras/blob/master/keras/src/layers/layer.py
  - Keras `keras/src/layers/pooling/global_average_pooling1d.py`. https://github.com/keras-team/keras/blob/master/keras/src/layers/pooling/global_average_pooling1d.py
  - Keras `keras/src/layers/reshaping/flatten.py`. https://github.com/keras-team/keras/blob/master/keras/src/layers/reshaping/flatten.py

## 2. 数の変わる物体を観測に持つ強化学習の方策は、マスクを関数の引数で渡す

- 確かめた日: 2026-12-15
- 確かめた手段: 公開リポジトリの `master` のソースを web 取得で読み、該当の行を原文で照合した。
- 分かったこと:
  - 隠れんぼの環境の方策（`ma_policy`）は、物体ごとの有無のマスクを、self-attention とまとめの関数の引数で渡す。self-attention の入口で、マスクと入力の先頭 3 軸が同じかを確かめ、違えば止める。
  - 注意では、外す key の点から大きな値を引いたうえで、指数を取ったあとにもマスクを掛ける。全部が空きの行では、分母に足した小さな値により、重みがすべて 0 になる（コードからの読み）。
  - 平均のまとめ（`entity_avg_pooling_masked`）は、マスクを掛けた和を、有効な数に 1e-5 を足した値で割る。全部が空きの行は 0 のベクトルになる（コードからの読み）。有効な数が 1 以上の行でも、値はわずかに小さくなる。
  - 最大値のまとめ（`entity_max_pooling_masked`）は、有効な物体が 1 つも無い行を 0 にする。
- 出典: OpenAI multi-agent-emergence-environments `ma_policy/layers.py`（`entity_avg_pooling_masked`、`entity_max_pooling_masked`、`self_attention`、`stable_masked_softmax`）. https://github.com/openai/multi-agent-emergence-environments/blob/master/ma_policy/layers.py

## 3. sentence-transformers は、まとめ方を複数選べ、結果を末尾でつなぐ

- 確かめた日: 2026-12-15
- 確かめた手段: 公開リポジトリの `master` のソースを web 取得で読み、該当の行を原文で照合した。以前の置き場（`sentence_transformers/models/Pooling.py`）は 404 で、移った先を読んだ。
- 分かったこと:
  - まとめ方は、先頭の token、最大値、平均、長さの平方根で割る平均、重み付き平均、最後の token の 6 つで、複数を指定できる。複数を指定すると、結果を特徴の軸でつなぐ。
  - 平均の分母は、有効な数の下限を 1e-9 に切り上げる。全部が空きの行は 0 のベクトルになる（コードからの読み）。
- 出典: sentence-transformers `sentence_transformers/sentence_transformer/modules/pooling.py`（`Pooling.POOLING_MODES`、`forward`、`_forward_padded`）. https://github.com/UKPLab/sentence-transformers/blob/master/sentence_transformers/sentence_transformer/modules/pooling.py
