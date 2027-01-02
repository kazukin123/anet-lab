---
title: ニューラルネットワーク
page_kind: サマリ
material: "[[docs/design/130_neural_networks.jp.md|130_neural_networks.jp]]"
material_kind: 設計文書
concepts:
  - "[[docs/wiki/concepts/framework/315_nn.md|315 ニューラルネットワーク]]"
  - "[[docs/wiki/concepts/framework/314_tensor.md|314 テンソル処理]]"
  - "[[docs/wiki/concepts/framework/321_agent_core.md|321 Agent 共通基盤]]"
  - "[[docs/wiki/concepts/framework/326_ppo.md|326 Agent個別実装 PPO系列]]"
  - "[[docs/wiki/concepts/methods/noisynet.md|NoisyNetの観測]]"
updated: 2026-12-30
---
# ニューラルネットワーク

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#設計文書)

## 元の材料

[ニューラルネットワーク](../../../design/130_neural_networks.jp.md) blob:40b71661f190e60df41a58cac8e570460196284f

## 要点

- Network は離散値を one-hot にし、下限が −1 のときは未行動の −1 を全ゼロにする。bind に `(raw)` を付けて `Embedding` に渡せば、整数のまま表を引く。DefaultDQN は行動選択と Sample の出力を可視化用の spec と照合する。
- Network は TensorDict の各キーを TensorSpec に照らし、設定で組み立てた Body と Head に渡す。
- Body は分岐を含む計算グラフを実行して特徴を作り、Head が用途別の出力を返す。1 つの Network から複数の出力（PPO の方策の logits と value など）を取るときは、複数の Head を `CompositeHeadFactory` で並べる。
- フレームを重ねる軸と入力の形は構築時の契約に含まれ、Forward への入力がその仕様に合う必要がある。
- clone とモデル同期では複製先の所有・更新のタイミングを扱う。dtype と device は呼び出す側の実行条件にも依存する。
- 中間出力の取得や部分 Forward、Noisy Linear の実行状態は、通常の学習・評価から区別して指定する。
- bind の参照先として入力と branch が同名なら、入力を優先する。Body の出力として公開するときは同名の branch が優先される。

## 内容

### 2. 基本概念と外部contract

- Networkの入力と出力は、文字列キーからTensorへのmapである`TensorDict`で受け渡す。
- stack 軸を持つ入力が branch に届く場合、先頭 module が軸を扱う宣言を持たなければ、構築時に branch・module・キー・形を WARN に出す。`Flatten`・`StackMerge`・`Permute`・`Reshape` と、DropMerge の2つの Embedder は stack 軸を扱う。
- Network Head は Agent 固有の出力（DQN の Q 値・分位数、ImageCls の class logits、PPO の方策の logits と value など）へ変換する。複数の出力は `CompositeHeadFactory` で Head を並べ、中の Head ごとに受け取る Body の出力のキーを決める（115 の Head の合成）。
- structureに現れないblockは実体化せず、Runではそのスキーマを検証しない。既存blockのtypeだけを別の種類へ書き換えると、元の種類の設定キーが残り、使ったときに未読キーとして止まる。別名のblockを定義し、structureの側で選び直す。

### 3. コンポーネント定義

- `NetworkConfig` — block catalog、branch、出力key、config profileを保持するimmutableな構築情報。
- `NetworkBuilder` — Config、入力spec、HeadFactory、deviceから完成したNetworkを構築する入口。
- `NetworkModuleRepository` — type名からNetworkModuleFactoryを解決するprocess registry。
- `NetworkHeadFactory` は dummy feature から Agent 固有の Head を構築する。`CanUseNoisyBody()` の既定は true。状態価値のように false を返す場合、Body に Noisy 層があると `NetworkBuilder` は Head の構築前に止まる。
- `CompositeHeadFactory` — 名前・受け取るキー・factoryの組から、複数のHeadを1つのHeadにまとめる。
- `NetworkForwardExecutor` — 対象Networkの寿命と用途別の準備済み処理を保持する公開実行器。

### 4. コードマップ

- `InitNN()` が登録する活性化の module は `ReLU`・`GELU`・`SiLU`・`Mish`・`LeakyReLU`・`Tanh` である（§4.1）。
- 出力の大きさで指定する max pooling（`AdaptiveMaxPool2d`）は登録していない。Atari の `AtariPool6` は `MaxPool2d`（kernel 2・stride 2・padding 1）で代える（§4.1）。

### 5. 静的構造

- Repositoryが管理するのはfactoryであり、学習中のmodule instanceやparameterではない。実体のNetworkとparameterはAgent側のResourceとして所有される。

### 6. 処理フロー

- DefaultDQNのHead設定はAgent配下の `head.init.*` / `head.projection.*` / `head.use_dueling` が読み口である。skipは `skip.head.init.*` / `skip.head.projection.*` と `skip.head.use_dueling`（bool）・`skip.network_mode` を使う。Bodyの配線は `net.*` / `skip.net.*` が所有し、Head設定をNetworkConfigへ混在させない。
- dummy forwardにより、設定で省略可能な入出力次元を実Tensor shapeから確定し、Headの入力shapeを構築時に検証する。
- capture で `nn_trace/` を要求すると、branch の入力と描画できる block の出力を収集できる。要求しない forward では作らない。

### 7. 設定・lifetime・エラー・性能特性

- input specと実入力TensorDictのshape/dtypeが一致しない場合はNetwork境界で検出する。
- `spectral`はzero-init weightを構築時に拒否する。zero-initを維持する残差blockには`init2.mode=he`等を指定するか、`spectral_cap`を使う。
- `Clone(device)`は同じ構築情報とparameterを持つ別Network instanceを作る。
- Observationの`uint8`から浮動小数への変換などはBoundaryPreprocessorのcontractとして扱う。
- `MakeGraphViz`はNetworkのbranch、factorごとの依存edge、block、shape、parameter情報を構築情報から出力する。branch設定詳細を有効にした場合は`bind_concat_dim`も表示する。
- `ForwardUpTo` は指定 branch とその依存先までを実行する。状態価値の推論などで Body の公開出力だけが必要なときは `Network::ForwardOutputs(input, keys)` を使う（§7.6）。入力を一度整形し、複数の出力が共有する branch も 1 回だけ実行する。Head を通さず、指定した公開名の値だけを返す。
- `ForwardOutputs` は未公開の名前を拒む。直接公開した入力は one-hot 変換などを施した値で取得できる。入力だけの名前は公開していても `ForwardUpTo` の branch 名には使えない。

### 8. テストと拡張時の確認事項

- Configからの正常構築と不正設定のfail-fastをtestする。
- dummy forwardと実forwardでshape/dtype/deviceが一致する。
- train/eval modeでDropout、Normalization、DropPathの意味が正しい。
- AMP/BF16とFP32の両経路を、対応するAgent testから確認する。
- bindを拡張する場合はparse、依存順、循環、実行shape、ToJson、GraphViz、未使用入力WARNを同じterm/factor契約で確認する。
- 主なunit testはnn_test.cppにあり、Agentとの結合はDQN/ImageClsのtestでも検証する。

### その後の変更

- 重み初期化の `mode` と `weight_norm.mode` の説明を、値ごとに何が起きるかの書き方へ改めた。
- 整数の表引き `Embedding` を足した（§2.2・§4.1）。入力は rank 2 か 3 で、末尾に必須の `embed.dim` を足した float32 を返す。−1 は出力も勾配もゼロ。初期化は bias 無しの Linear の重みを転置したものと同じだが、Linear の checkpoint はそのまま読めない。
- 表の行数は、structure の先頭で bind が離散入力を直接指し、全入力のクラス数が同じなら宣言から決まる。それ以外は `embed.num_classes` が必須である。番号の範囲は CPU と、assert が有効なビルドの CUDA で検査する。
- token のマスクを足した（§2.4・§6.3）。`net.branch.[名前].token_mask_key` と `net.block.[名前].token_mask_key` で空きを示す鍵を指し、整数は −1 以外、bool は真が有効になる。両方省けばマスク無しで、branch の指定が無くても block の指定は効く。
- `TransformerEncoder` は全層で空きの key を除き、有効な token が無い行の注意の項をゼロにして NaN を出さない。`ClsAppend` は先頭に真を足す。`GAP1D` は有効な位置だけを平均し、`Flatten` は空きをゼロで埋め、`ClsExtract` は先頭が空きならゼロを返す。この 3 つでマスクは終わり、終わらない branch は `<branch 名>/token_mask` で後ろへ出す。
- マスクのある MultiheadAttention の経路は AMP の外で float32 で計算し、SDPA の経路は AMP の型を保つ（§7.3）。
- 構築時に、空の指定・未知の鍵・循環・マスクを読まない block への指定・実数の鍵を拒む。下限が −1 より大きい整数の鍵、扱いを宣言しない block、使い道の無いマスクは WARN にする（§7.1）。
- 連続範囲を切り出す `Slice` を足した（§4.1・§6.3）。`slice.dim`・`slice.start`・`slice.length` の 3 キーが必須で、軸は 0 始まり、負は末尾から数え、バッチ軸は選べない。長さが 0 や 1 でも軸を残し、勾配は元の位置でほかの経路と加算する。
- Slice はマスクも切る。切る前にデータの先頭 2 軸とマスクの形を照合し、軸 1 なら同じ範囲に切り、特徴の軸ならマスクを保つ。Block でマスクを差し替えるときは、Branch 入り口の並びのマスクに、途中の `ClsAppend` と `Slice` を通った順に当てる。
- 通常の DQN と QR-DQN で Body が `dueling_value`・`dueling_advantage` を公開すると、Dueling Head が FP32 で直接合成する。Network の同名の出力は元の型のままである（§6 末尾）。
- 規則的な反復の行対応表は、元の行数・反復順と回数・転送先の種類と番号が一致すれば、検査済みの表を共有できる。任意の行番号を受け取る入口は各値の検査を続け、表はノイズや実行状態を持たない。

## 主要な概念

- [315 ニューラルネットワーク](../../concepts/framework/315_nn.md)
- [314 テンソル処理](../../concepts/framework/314_tensor.md)
- [321 Agent 共通基盤](../../concepts/framework/321_agent_core.md)
- [326 Agent個別実装 PPO系列](../../concepts/framework/326_ppo.md)
- [NoisyNetの観測](../../concepts/methods/noisynet.md)
