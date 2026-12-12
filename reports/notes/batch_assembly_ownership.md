# 作業ノート: 学習用のバッチを作る手順を誰が束ねるかの事例

学習用のバッチを作る手順（番号を引く、データを取り出す、まとめる、device へ移す、NN の入力へ加工する）を、外のライブラリがどの部品に持たせ、学習の側には何を見せているかの事例。RFD0142 のグリルで、Replay の Sample が系列の取り出しまでを受け持つ形と、Learner が部品を順に呼ぶ形を比べるために調べた。

## 1. PyTorch の DataLoader は、別々に渡した部品を、反復子 1 つの後ろで順に呼ぶ

- 確かめた日: 2026-12-09
- 確かめた手段: 公式文書（`torch.utils.data`。2.15 版、2026-05-07 更新）を web 取得で読んだ。`pytorch.org/docs/stable/data.html` は `docs.pytorch.org` へ転送され、2.15 版のページを読んだ。
- 分かったこと:
  - DataLoader は、データの置き場（`dataset`）、番号の引き方（`sampler` または `batch_sampler`）、まとめ方（`collate_fn`）を、別々の部品として受け取る。ワーカーは部品ではなく、数（`num_workers`）で指定する。
  - 1 つのバッチは、番号を引く、番号ごとにデータを取り出す、まとめる、の順で作る。文書は、この順を `collate_fn([dataset[i] for i in indices])` とほぼ同じと書く。学習ループは、反復子からまとめ終えたバッチを受け取る（3 つの手順が反復子の後ろに隠れる、と明記する文は無い。読んだ側の読み）。
  - ワーカーを使うとき、番号を引くのはメインプロセスで、データの取り出し・変換・まとめはワーカーが行う。
  - ワーカーから CUDA の tensor を返すことは、一般に勧めないと書く。代わりに pinned memory を使う。
  - モデルの実行と GPU への転送を、ローダーの中と学習ループのどちらで行うかは、このページには書かれていない。pinned memory がワーカーのどこで働くかも書かれていない。
- 出典: PyTorch "torch.utils.data"（"Data Loading Order and Sampler"、"Automatic batching (default)"、"Multi-process data loading"、"Memory Pinning" の節）. https://docs.pytorch.org/docs/2.15/data.html

## 2. 手元の資料で確かめてある事例

- 確かめた日: 2026-12-09
- 確かめた手段: リポジトリのサーベイと作業ノートを読んだ（新しい web 取得はしていない）。
- 分かったこと:
  - TorchRL の ReplayBuffer は、storage・sampler・writer・collate_fn・transform・prefetch を差し替える構成である。付けた Transform は、読み出し（`sample`）で順変換が呼ばれる。uint8 の画像を保存し、取り出しのときに device 上で変換する使い方が、論文の例にある。環境の側と Replay の側のどちらに置くかの一般原則は、公式の文書に無い。
  - RLlib の新しい API は、Replay がエピソードを返し、Learner の側の並び（Learner connector）が重ねた観測を作る。Learner は、部品を 1 つずつではなく、並びを 1 つ呼ぶ。
  - MuZero の公開擬似コードは、Replay の batch 作り（`sample_batch`）の中で、入力を作る関数を呼ぶ。rlpyt と Tianshou の Replay は、抽出のときに重ねた観測を組み立てる。
- 出典:
  - [TorchRL のサーベイ](../survey/torchrl_survey_2026-11-20.md)（§3.5、§4.2）
  - [行動選択の側の直近の履歴と Replay の保存の持ち方の事例](recent_history_and_replay_storage.md)（1・3・4・6）

## 3. 確かめていないもの

- 確かめた日: 2026-12-09
- 確かめた手段: なし（取得できなかった、または記憶による）。
- 分かったこと:
  - Keras の前処理レイヤーのガイド（前処理を、モデルの中に置くか、入力の並びに置くかを比べる節がある、という記憶による）は、`keras.io/guides/preprocessing_layers/` が 404 で読めていない。
  - 設計の一般論（口が小さく中身が大きいモジュールを良しとする考え方、Facade と Mediator、1 つの関数には同じ抽象の高さの手順だけを並べる考え方）は、書籍の記憶によるもので、原典に当たっていない。
  - Acme の dataset と learner の分け方、Sample Factory、CleanRL は調べていない。
- 出典: なし
