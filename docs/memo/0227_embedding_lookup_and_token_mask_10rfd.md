# RFD0227: 整数の番号で表の行を引く埋め込みの block と、空きの token を外すマスクと、空きを除くまとめを足す

> 2026-12-15 起票（暫定）。質疑を省いた。確定した決定は持たず、AI が置いた既定と決めきれない点を §4 の未決表に置いた。§5〜§7 は §4 の暫定の既定を前提に書き、前提にした行の番号を名指す。
> 起点: 2026-12-15 の会話。開発者が、足したい 3 つの仕組みと、それを使う構成（§9 の 1）を一般の言い方で示し、課題に起こして 1 本の暫定 RFD にまとめるよう指示した。
> 課題: 3 件（§8 の対応表）。どれも機能追加で、空きを除くまとめは、Transformer の空きのマスクに依存する。

## 1. 目的と問題

### 1.1 問題

観測に、長さ N の離散の Vector の鍵を持たせる構成を作る（P25）。要素はカテゴリの番号で、クラスは約 1,000 ある。要素の数は観測ごとに変わり、残りの要素は空き（−1）にする。鍵の下限は −1 と宣言する。要素ごとに同じ表で埋め込み、要素ごとの数値の特徴と `bind_concat_dim = -1` でつないで [B, N, d] の token にし、TransformerEncoder に通す。空きを除いて 1 つのベクトルにまとめ、価値・方策の head へ渡す。DQN のほか、探索を使う Agent（1 回の判断でネットを何十〜何百回呼ぶ）でも、同じ形のネットを使う見込みである。

今の NN の部品で組むと、次の 3 つが足りない。

- **整数の番号で表の行を引く block が無い**（[issue-20261215-e10f31](../management/issues/issue-20261215-e10f31.md)）。NN の入口は、離散の鍵を one-hot の float に広げる（P1）。bias 無しの Linear を続ければ表引きと同じ値になるが、途中で int64 と float の [B, N, C] を毎回作る（P2）。
- **TransformerEncoder が、空きの token を外せない**（[issue-20261215-e658dc](../management/issues/issue-20261215-e658dc.md)）。注意にマスクを渡す口が無く、空きの token も注意に加わる（P13）。block へマスクを運ぶ口も無い（P9）。
- **token の並びをまとめる block が、空きを除けない**（[issue-20261215-18de18](../management/issues/issue-20261215-18de18.md)）。GAP1D は全部の位置の平均を取る（P17）。

### 1.2 ゴール

- 題材の課題 3 件がすべて片付く。
- 整数の番号の鍵を、one-hot に広げずに、表の行として埋め込める。−1 の要素は 0 のベクトルになり、同じ重みなら、今の one-hot と bias 無し Linear の組と同じ値になる。
- branch の設定で、token の並びのどれが空きかを示せ、TransformerEncoder（SDPA の経路と、MultiheadAttention の経路の両方）が、空きの token を注意から外す。
- 空きを除いた平均と、先頭に足した token の、どちらでもまとめられる。どちらも、空きの token の中身を変えても、まとめた値が変わらない。全部が空きの行でも NaN を出さない。
- マスクを使う構成で、attention エントロピーの診断が、有効な token だけで計算される。
- マスクを使わない構成（今あるすべての設定）は、結果が前後で同じである。

### 1.3 非ゴール（退けた案と、本当の制約か）

- **位置の符号化**（token の並びの位置を表す仕組み）を、範囲に入れない。本当の制約ではない。別の関心で、開発者が論点の見込みに「この RFD で扱うか」として挙げた（§9 の 1）。要素ごとの数値の特徴に位置を入れることもできる（U17）。作る条件: 並びの位置に意味がある構成で、位置の符号化の効き目を確かめるとき。
- **長さの変わる一覧の項目ごとに点をつける head** を、範囲に入れない。本当の制約ではない。開発者が範囲の外に置いた（§9 の 1）。本書は、マスクの運び方を、その head でも使える形にする（U18）。作る条件: その head を使う Agent を作るとき。
- **NN の入口の整形に、整数のまま通すモードを足すこと**は、しない。本当の制約ではない。`(raw)` で整形を外せる（P5。U1）。入口の整形を観測の加工の並びへ移す形は、RFD0161 が範囲の外に置いた（P4）。
- **今ある one-hot の変換を、埋め込みの block に置き換えること**（既存の設定の移行）は、しない。本当の制約である。既存の設定の Run を変えない（§9 の 1）。組み方を替えるかは、設定を書く側が Run ごとに選ぶ。
- **学習するまとめ**（Set Transformer の PMA のように、学習する query で並びを要約する形）を、範囲に入れない。本当の制約ではない。開発者が挙げたまとめの形は、空きを除いた平均と先頭の token である（§9 の 1）。作る条件: 平均と先頭の token で足りないと、Run の比較で分かったとき。
- **成績の比較**を、範囲に入れない。本当の制約ではない。本書は仕組みを足すまでで、空きの token を外すことの効き目は測っていない（P26）。作る条件: 本書の実装のあと、題材の構成で Run を比べるとき。

### 1.4 機構とゴールの対応

| 足すもの・変えるもの | ゴールへの寄与 | 課題 |
|---|---|---|
| 埋め込みの block `Embedding`（U1〜U6） | 整数の番号の鍵を、one-hot に広げずに表の行として引ける | e10f31 |
| branch の設定キー `token_mask` と、forward の呼び出し情報が運ぶマスク（U7・U8・U10） | branch の中の block が、どの token が空きかを知れる | e658dc |
| block が答える、token の軸への効き目（U9） | マスクを扱えない block があれば、構築で止まる。ClsAppend とまとめの block が、マスクを伸ばし、消費する | e658dc・18de18 |
| TransformerEncoder の 2 つの経路へのマスク（U11・U12） | 空きの token が注意に加わらない。全部が空きの行でも NaN を出さない | e658dc |
| ClsAppend のマスクの延長（U13） | 先頭の token を足しても、マスクの位置がずれない | e658dc |
| GAP1D の、空きを除く平均（U14） | 空きを除いた平均でまとめられる | 18de18 |
| attention エントロピーの、空きを除く計算（U16） | 診断の値が、空きの数で動かない | e658dc |

### 1.5 成功の測り方

- §7 のビルド・テスト・検索の受入を満たす。
- 同じ重みで、埋め込みの block と、one-hot と bias 無し Linear の組の出力と勾配が一致する（受入 A2）。
- 空きの token の中身を変えても、有効な token の出力と、まとめた値が変わらない。SDPA の経路と MultiheadAttention の経路の両方で確かめる（受入 A5・A7・A8）。
- マスクを使わない出荷の 4 環境で、変更の前後の scalar と trace の全レコードが一致する（受入 A11）。
- 埋め込みの block と one-hot の組の、メモリと時間を測って記録する（受入 A13）。

## 2. 前提

| 番号 | 種類 | 内容 | 出典 | 確かめ |
|---|---|---|---|---|
| P1 | 事実 | NN の入口（`NetworkBoundaryPreprocessor::Format`）は、離散の鍵を `torch::one_hot` で [..., C] の float32 に広げる。spec の下限の最小が −1 の鍵は、−1 の要素を全 0 にする。下限が −1 でも 0 以上でもない離散の鍵は、構築で止める | [nn_impl.cpp](../../src/core/base/src/nn_impl.cpp) の 1168〜1219 行、[設計 130](../design/130_neural_networks.jp.md) の 59 行 | 対象外 |
| P2 | 事実 | one-hot は、int64 の [..., C] を作ってから float32 に変える。B = 1,024、N = 36、C = 983 のとき、int64 が約 290 MB、float32 が約 145 MB になる（計算。測っていない） | [nn_impl.cpp](../../src/core/base/src/nn_impl.cpp) の 1210〜1218 行 | 対象外 |
| P3 | 過去の判断 | 下限 −1 の離散の鍵は、NN の入口で −1 を全 0 にする（未行動を表す）。未行動専用のクラスを増やす形は退けた。下限を −1 に指定していない離散の入力では、今の one-hot の変換を保つ | [RFD0142](0142_agent_prev_action_obs_10rfd.md) の D25・D26、[315 のトピック別まとめ](../wiki/concepts/framework/315_nn.md) の 138・172 行、[CONTEXT.md](../../CONTEXT.md) の 379 行 | 対象外 |
| P4 | 過去の判断 | NN の入口の整形（byte から float、離散の one-hot）を、観測の加工の並びへ移す形は、範囲の外に置いた | [RFD0161](0161_observation_pipeline_10rfd.md)、[315 のトピック別まとめ](../wiki/concepts/framework/315_nn.md) の 129 行 | 対象外 |
| P5 | 事実 | bind の factor に `(raw)` を付けた鍵は、入口の整形を通らずに block へ届く。`(raw)` は key-global で、同じ鍵を別の branch が参照しても raw になる。`auto_format = false` の branch は、すべての factor を raw にする | [設計 130](../design/130_neural_networks.jp.md) の 109 行、[nn_impl.cpp](../../src/core/base/src/nn_impl.cpp) の 947〜962・993〜1004・1194〜1197 行 | 対象外 |
| P6 | 事実 | 登録済みの embedding は `CosineEmbedding`・`HybridSpatialEmbedder`・`SpatialEmbedder`・`SpatialPositionalEmbedding2D` の 4 つで、番号で表の行を引くものは無い。src に、libtorch の Embedding を使う所は無い（表の下の検索「表引き」で 0 行） | [設計 130](../design/130_neural_networks.jp.md) の 154 行、[nn_modules.cpp](../../src/core/base/src/nn_modules.cpp) の 3397〜3400 行 | 対象外 |
| P7 | 事実 | `Linear` は、最初の forward で、入力の末尾の大きさから入力の次元を決めて層を作り、`init.*` の設定で初期化する。NoisyNet の射影と spectral normalization も、ここで結ぶ | [nn_modules.cpp](../../src/core/base/src/nn_modules.cpp) の 603〜627 行 | 対象外 |
| P8 | 事実 | block を作るときに渡る情報（`ModuleContext`）は、乱数源だけである。入力の鍵の spec（クラス数など）は渡らない | [nn_impl.hpp](../../src/core/base/src/nn_impl.hpp) の 294〜296 行 | 対象外 |
| P9 | 事実 | block の forward（`NetworkModule::Forward`）は、Tensor を 1 つ受けて 1 つ返す。forward の呼び出し情報（`NetworkForwardContext`）は、時計・エピソードの開始・行の対応・capture を持ち、マスクの口は無い。どちらも公開ヘッダにある。block は、stack 軸を扱うかを `HandlesStackAxis` で答える | [nn_head.hpp](../../src/core/base/include/anet/nn_head.hpp) の 109〜138・152〜172 行 | 対象外 |
| P10 | 事実 | 1 本の branch の structure（`NetworkStruct::Forward`）は、block を順に呼び、どの block にも同じ呼び出し情報を渡す（capture のときだけ block の名前を添える） | [nn_impl.cpp](../../src/core/base/src/nn_impl.cpp) の 1131〜1160 行 | 対象外 |
| P11 | 事実 | Body の forward は、入口の整形のあと branch を順に実行し、各 branch の出力を自分の名前の鍵で置く。head へ渡す出力の対応は、branch の出力の鍵か、入口の鍵を引ける | [nn_impl.cpp](../../src/core/base/src/nn_impl.cpp) の 1442〜1478 行 | 対象外 |
| P12 | 過去の判断 | bind の項の参照元は、構築のときに決める。名前が Network の入力にあれば入力、無ければ同じ名前の branch の出力にする | [ADR 0031](../adr/0031-plasticity-metrics-out-of-band-partial-forward.md)、[RFD0214](0214_core_tools_viewer_audit_fixes_10rfd.md) の U6 | 対象外 |
| P13 | 事実 | TransformerEncoder には、位置の符号化もマスクも無い。SDPA の経路は `attn_mask` に空を渡し、`use_sdpa = false` の経路は MultiheadAttention の forward に `key_padding_mask` を渡さない。`tf.use_sdpa` の既定は true である | [nn_modules.cpp](../../src/core/base/src/nn_modules.cpp) の 2465〜2466・2538〜2539・2573〜2574・2677 行 | 対象外 |
| P14 | 過去の判断 | SDPA は ATen の関数で呼ぶ。backend が違うと演算の順が変わり、従来の経路とビット単位では一致しない。`use_sdpa = false` で従来の経路に戻せる。self_attn の登録名とパラメータ名を保ち、既存の checkpoint を読めるようにする | [ADR 0004](../adr/0004-sdpa-attention-via-aten.md)、[RFD0012](done/0012_sdpa_attention_10rfd.md)、[315 のトピック別まとめ](../wiki/concepts/framework/315_nn.md) の 145・164 行 | 対象外 |
| P15 | 過去の判断 | SDPA の mem-efficient の backward は非決定的で、決定性の設定で扱う | [ADR 0006](../adr/0006-deterministic-algorithms.md) | 対象外 |
| P16 | 事実 | GAP1D は全部の位置の平均を取る。ClsAppend は、学習する token を並びの先頭に 1 つ足す。ClsExtract は、先頭の位置を取り出す | [nn_modules.cpp](../../src/core/base/src/nn_modules.cpp) の 2846〜2852・2995〜3015・3044〜3051 行 | 対象外 |
| P17 | 事実 | 空きの要素の token も、注意とまとめに加わる。GAP1D の平均の分母には、空きの token が入る | P13・P16 | 対象外 |
| P18 | 事実 | attention エントロピーの診断は、すべての token を数え、ln（token の数）で割る。token が 2 未満なら NaN を返す。用語集は、n を系列長と定める | [nn_modules.cpp](../../src/core/base/src/nn_modules.cpp) の 2531・2608〜2623 行、[nn_util.cpp](../../src/core/base/src/nn_util.cpp) の 22〜48 行、[CONTEXT.md](../../CONTEXT.md) の 799〜801 行 | 対象外 |
| P19 | 過去の判断 | attention エントロピーの決め方。capture の無い forward は変えない | [RFD0093](done/0093_attention_entropy_diagnostics_10rfd.md)、[315 のトピック別まとめ](../wiki/concepts/framework/315_nn.md) の 150 行 | 対象外 |
| P20 | 事実 | libtorch 2.11 の口。MultiheadAttention の forward は `key_padding_mask` と `attn_mask` を受ける。`at::scaled_dot_product_attention` は `attn_mask` を受ける。Embedding の options の `padding_idx` の行は、勾配で更新されない | libtorch 2.11 のヘッダ（`torch/nn/modules/activation.h` の 834・836 行、`ATen/ops/scaled_dot_product_attention.h` の 27 行、`torch/nn/options/embedding.h` の 24〜27 行） | 対象外 |
| P21 | 過去の判断 | stack 軸を持つ入力が branch に届くとき、先頭の module が軸を扱う宣言を持たなければ、構築で WARN を出す | [ADR 0086](../adr/0086-perception-stack-target-keys-always-carry-stack-axis.md)、[設計 130](../design/130_neural_networks.jp.md) の 56 行 | 対象外 |
| P22 | 過去の判断 | NN の forward は、呼び先を準備してから呼ぶ（準備済みの実行器）。準備済みの実行器も、同じ呼び出し情報を受ける | [ADR 0051](../adr/0051-nn-forward-prepares-concrete-calls-and-purpose-owned-execution.md)、[nn_head.hpp](../../src/core/base/include/anet/nn_head.hpp) の 147 行 | 対象外 |
| P23 | 事実 | 出荷の設定で TransformerEncoder・GAP1D・ClsAppend・ClsExtract を使う所。どれもマスクを持たない | [Atari.txt](../../apps/runner/config/Atari.txt) の 1202・1215 行、[DropMerge.txt](../../apps/runner/config/DropMerge.txt) の 981・990・997・1009・1035〜1040・1153・1270 行、[ImageCls.txt](../../apps/runner/config/ImageCls.txt) の 434・445・479〜488 行、[nn.txt](../../apps/runner/config/nn.txt) の 210・224・226〜227・268・272 行 | 対象外 |
| P24 | 守る線 | 現行契約として認識した入力が不正なら止める。構築で分かる違反を実行時へ先送りしない。エラーの文には、対象の識別子、指定値、期待値を入れる | [AGENTS.md](../../AGENTS.md) の「Fail-Fast 原則」（430〜458 行） | 対象外 |
| P25 | 過去の判断 | 開発者が示した 3 つの仕組み、使う構成、今の組み方で分かっていること、論点の見込み | 開発者の発言（2026-12-15）。§9 の 1 | 対象外 |
| P26 | 欠け | 空きの token が注意とまとめに加わることの、成績への効き目 | 欠け | 対象外 |
| P27 | 欠け | one-hot の組の、メモリと時間の実測（P2 は計算だけ） | 欠け | 対象外 |
| P28 | 欠け | SDPA にマスクを渡したときに選ばれる backend と、その速さと決定性。bool のマスクの真偽の意味（SDPA は真が注意する、MultiheadAttention の `key_padding_mask` は真が外す）は、記憶によるもので、確かめていない | 欠け | 対象外 |
| P29 | 欠け | 表引きの backward が CUDA で決定的か。今の one-hot が、CUDA で値の範囲を確かめるか | 欠け | 対象外 |

検索（どれも出力を切らずに引いた。2026-12-15）:

```text
表引き      git grep -n -E "nn::Embedding|torch::embedding|F::embedding|functional::embedding" -- src
マスク      git grep -n -i -E "key_padding_mask|attn_mask" -- src     （当たるのは nn_modules.cpp 2466 行の、空を渡す呼び出しの注記だけ）
名前        git grep -n -E "\"Embedding\"|token_mask|TokenMaskEffect|emb\.num_classes" -- src apps docs/design CONTEXT.md     （0 行）
```

## 3. 現状（2026-12-15 に確かめた）

行番号は `ae07746c` の作業ツリーのものである（§2 が挙げる src のファイルに、未コミットの変更は無い）。

### 3.1 離散の鍵の入口

- 離散の鍵は、入口で one-hot の float32 になる（P1）。題材の構成では、one-hot のあとに bias 無しの Linear を置けば、表引きと同じ値になる。−1 の要素は全 0 なので、Linear の出力も 0 のベクトルになる。
- 途中の Tensor は、int64 と float32 の [B, N, C] である（P2）。Linear の重みは [d, C] で、表として見ると転置である。
- `(raw)` を付ければ、整数のまま block へ届く（P5）。ただ、整数を受けて表を引く block が無い（P6）。
- block は、作るときに入力の spec を知らない（P8）。`Linear` は、入力の末尾の大きさから入力の次元を決める（P7）が、整数の番号の鍵では、末尾の大きさはクラス数でなく N である。

### 3.2 Transformer と token の block

- TransformerEncoder の 2 つの経路は、どちらもマスクを渡さない（P13）。空きの token にも注意が向き、空きの token の値（0 のベクトルと、要素ごとの数値の特徴）が出力に入る（P17）。
- ClsAppend は、並びを 1 つ伸ばす。ClsExtract は、先頭を取り出す（P16）。
- 出荷の設定は、ViT 風の構成（画像の位置を token にする）で、これらを使う（P23）。空きの token は無い。

### 3.3 forward の口

- block の口は Tensor 1 本で、マスクを並べて渡す場所が無い。呼び出し情報にもマスクの欄は無い（P9）。
- 呼び出し情報は、branch の中の全部の block に同じものが渡る（P10）。準備済みの実行器も同じ情報を受ける（P22）。
- Body の出力の対応は、入口の鍵も head へ渡せる（P11）。マスクを鍵で指せば、将来の head でも引ける。

### 3.4 診断

- attention エントロピーは、全 token で計算し、ln（token の数）で割る（P18）。空きの token にマスクを掛けても、診断がそのままだと、空きの数で値が動く。

### 3.5 外の事例

libtorch の口（P20）は、注意のマスクを、MultiheadAttention では key ごとの `key_padding_mask` と、query と key の組ごとの `attn_mask` の 2 つで、SDPA では `attn_mask` で受ける。表引きの `padding_idx` は、その行を勾配で更新しない。本書の暫定の既定は、この 2 つの口を TransformerEncoder の 2 つの経路に当て（U11）、−1 を学習しない 0 のベクトルにする（U3）。

## 4. 未決表

どの行も、グリルで開き直す。「暫定の既定」は AI が置いたもので、起点の会話の方向（§9 の 1）を理由に引く行も、確定した決定ではない。

| 番号 | 論点 | 暫定の既定 | 理由と依存 |
|---|---|---|---|
| U1 | 埋め込みの block の名前と入力の受け方 | type の名前は `Embedding`。bind の `(raw)` で、整数の鍵を受ける。入力の形は [B, N]（stack 軸があれば [B, S, N]）で、末尾に表の次元を足した [..., `emb.dim`] の float32 を返す。整数でない入力は止める。stack 軸を扱う宣言は持たない（軸を保つだけで、まとめないため） | `(raw)` は今ある口で、入口の整形にモードを足さずに済む（P5）。`(raw)` は key-global なので、同じ鍵を one-hot でも使う branch とは両立しない。題材の構成は両方を要しない（§9 の 1）。stack 軸の扱いは、軸を保つ `Linear` と同じにした（P21） |
| U2 | 表の大きさの決め方 | 設定の値キー `emb.num_classes`（クラス数）と `emb.dim`（表の次元）を、どちらも必須にする。鍵の spec のクラス数との照合は、構築ではしない。値の範囲は、forward で確かめる（U4） | block は、作るときに spec を知らない（P8）。spec を block へ渡す形は、`ModuleContext` の直しと、branch の入力の spec を求める仕組みが要る（§9 の 2）。依存: U4 |
| U3 | −1 の扱い | −1 の要素は 0 のベクトルにする。学習しない（勾配も 0）。−1 より小さい値は止める（U4）。表の形は [`emb.num_classes`, `emb.dim`] で、−1 の行は持たない。下限の宣言は block が読まない（spec を知らない。P8）ので、下限 0 の鍵に −1 が来ても、ここでは 0 のベクトルにする | RFD0142 の決め方（−1 を全 0。未行動専用のクラスを増やす形は退けた。P3）とそろえる。この形なら、同じ重みで、今の one-hot と bias 無し Linear の組と同じ値になる（受入 A2）。学習する専用の行を置く形は §9 の 2 |
| U4 | 値の範囲の検査 | forward ごとに、入力の最小と最大を確かめる。−1〜`emb.num_classes` − 1 の外なら `ANET_SYSTEM_ERROR` で止める。文に、block の名前、`emb.num_classes` の完全キーと値、外れた値、期待の範囲を入れる。device では、値を読むので同期が 1 回増える。重さは受入 A13 で測る | Fail-Fast（P24）。CUDA で範囲の外の行を引いたときの止まり方は確かめていない（P29）。重ければ、グリルで、検査を Debug だけにするか、観測を受け入れる側で確かめる形にするかを決める |
| U5 | 初期化と、ほかの重みの仕組み | `init.*` の設定を `Linear` と同じに読む。`init.mode = default` のときは、`Linear` の既定と同じ分布（入力の次元を `emb.num_classes` とした一様分布）にする。精度は float32 で持つ。`weight_norm.*` と NoisyNet の対象にしない（その設定キーは、読まれない設定キーとして構築で止まる） | one-hot と Linear の組から移っても、初めの値の大きさが変わらない（P7）。libtorch の Embedding の既定（標準正規分布）は、`Linear` の既定より桁が大きい。spectral normalization と NoisyNet は、需要が出たときに足す |
| U6 | checkpoint | パラメータの名前は `weight`、形は [`emb.num_classes`, `emb.dim`]。組み方を one-hot の組から替えた Run は、前の checkpoint を読めない。変換の道具は作らない | `Linear` の重みは [d, C] で、名前も違う（P7）。組み方の切り替えは新しい Run で行う前提にする（§9 の 1） |
| U7 | マスクの作り方 | branch の設定キー `token_mask` に、TensorDict の鍵を 1 つ書く。参照元は bind の項と同じ規則で決める（P12）。forward で、その鍵の Tensor が整数なら −1 でない要素、bool なら真の要素を、有効な token とする。形は [B, N] で、bool [B, N] のマスクにする。指す鍵が、`(raw)` の無い離散の入力の鍵なら、入口で one-hot に広がるので、構築で止めて `(raw)` を求める | 題材の構成では、埋め込みに使う鍵がそのままマスクの元になる（§9 の 1）。鍵で指すので、別の branch の出力（bool）からも作れる。空きを値から見つける形（0 のベクトルを空きとみなす）は、本物の 0 と区別できないので退ける（§9 の 2）。依存: U8 |
| U8 | マスクの運び方 | `NetworkForwardContext` に、token のマスクの欄（無ければ未定義）を足す。`token_mask` を持つ branch だけが、その branch の block に、マスクを入れた呼び出し情報を渡す。公開ヘッダ（nn_head.hpp）の変更になるので、グリルでヘッダの草案を示して決める | block の口は Tensor 1 本で（P9）、全部の block の口を変えずに済む。呼び出し情報は、branch の全部の block と、準備済みの実行器に届く（P10・P22）。別の形（block の口を変える、Tensor にマスクを混ぜる）は §9 の 2 |
| U9 | block が答える、token の軸への効き目 | `NetworkModule` に、token の軸への効き目を答える仮想関数（暫定の名前 `TokenMaskEffect`）を足す。答えは「素通し」「先頭に 1 つ足す」「まとめて消す」「扱えない」の 4 つで、既定は「扱えない」。`token_mask` を持つ branch で、マスクが生きている間に「扱えない」block があれば、構築で止める。§5.2 の表のとおりに答えさせる | 構築した block に聞くので、block を足すたびに表を直さずに済む。stack 軸の宣言（P21）と同じ形である。既定を「扱えない」にするのは、マスクを黙って捨てる block を作らないためである（P24）。依存: U8 |
| U10 | マスクの形の検査 | マスクを使う block（TransformerEncoder・GAP1D・ClsAppend）の forward の入口で、マスクが bool の [B, N] で、B と N が入力の 0・1 軸と同じかを確かめ、違えば止める。stack 軸を持つ入力（4 次元以上）は、マスクの対象にせず止める | 形の違いは、ClsAppend の前と後で鍵を取り違えたときに起きる。止めずに放すと、libtorch の broadcast で黙って通るおそれがある。stack 軸の入力でのマスクは、題材の構成が要しない（§9 の 1） |
| U11 | TransformerEncoder での効かせ方 | SDPA の経路は bool の `attn_mask`（[B, 1, 1, N]、真が注意する）、MultiheadAttention の経路は `key_padding_mask`（[B, N]、真が外す）を渡す。外すのは key の側だけで、空きの位置の query の出力も計算するが、値は決めない（まとめで除く）。マスクが未定義なら、今の呼び出しのまま（空の `attn_mask`）にする | libtorch の口（P20）。真偽の意味は確かめていない（P28）ので、受入 A5 で、空きの中身を変えても出力が変わらないことを、両方の経路で確かめる。マスクが無いときの呼び出しを変えないので、今の Run は変わらない（P14）。依存: U8 |
| U12 | 全部が空きの行 | NaN を出さない。その行の注意の出力を 0 にし、残差の経路だけが通る | 全部の key を外すと softmax の分母が 0 になる（§9 の 1）。先頭に外さない token を置けば起きない（U13）が、ClsAppend の無い構成でも止めずに通したい。0 は、注意が何も見なかったことを表す自然な値である。別の形（その行は全部の key を見る）は §9 の 2 |
| U13 | ClsAppend のマスク | マスクの先頭に、真を 1 つ足す。ClsAppend を通ったあとは、全部が空きの行は無くなる | ClsAppend は並びを 1 つ伸ばす（P16）。足した token は、学習する token で空きではない |
| U14 | まとめの形 | GAP1D は、マスクがあれば、有効な token だけの平均を取る。全部が空きの行は 0 のベクトルにする。マスクが無ければ、今の全部の位置の平均のままにする。ClsExtract の出力は変えない（先頭を取り出し、マスクはそこで消える。変えるのは、U9 の効き目を答えることだけ）。新しい block は足さない。平均と先頭の token の両方をつなぐ形は、本書では組めるようにしない | 開発者が挙げた 3 つの形（空きを除いた平均、先頭の token、両方）のうち、前の 2 つは今の block の延長で組める。両方をつなぐには、ClsAppend を通した並びを 2 本の branch で読み、片方で、伸ばしたマスクを要る。伸ばしたマスクを branch の外へ出す口が要るので、グリルで決める（§9 の 2）。別名の block（空きを除く平均だけの block）を足す形は §9 の 2 |
| U15 | マスクの消え方 | 「まとめて消す」block（GAP1D・ClsExtract）のあとの block には、マスクを渡さない。branch の終わりまでマスクが生きていれば（並びのまま branch の出力になるとき）、何もしない。後ろの branch は、自分の `token_mask` で指し直す | branch の出力は鍵 1 つで、マスクを一緒に出す口は無い（P11）。指し直す形なら、ClsAppend のあとの長さの違いは U10 の検査で止まる |
| U16 | attention エントロピーの診断 | マスクがあれば、外した key を分布から除き、外した位置の query を平均から除き、各 query を ln（有効な token の数）で割る。有効な token が 2 未満の行は平均から除く。全部除かれたら NaN（今の 2 未満のときと同じ）。マスクが無ければ今のまま。公開ヘッダ（nn_util.hpp）の `ComputeAttentionEntropy` には、既定が未定義のマスクの引数を足す。用語集の定義の n を「有効な token の数（マスクが無ければ系列長）」に直す | 空きの数で値が動かないようにする（§3.4）。マスクの無い計算は変えない（P19） |
| U17 | 位置の符号化 | 本書では足さない（§1.3） | 要素ごとの数値の特徴に位置を入れられる。並びの位置に意味があるかは構成による |
| U18 | 将来の、項目ごとに点をつける head | 範囲の外。マスクは鍵で指すので（U7）、Body の出力の対応で、同じ鍵を head へ渡せる（P11）。head の側の口は、その head を作るときに決める | 開発者が、同じ運び方を使える形を望んだ（§9 の 1） |
| U19 | 名前と用語 | block は `Embedding`、設定キーは `emb.num_classes`・`emb.dim`、branch の設定キーは `token_mask`、block の仮想関数は `TokenMaskEffect`（どれも暫定）。用語は「空きの要素」（−1 の要素）と「有効な token」。用語集（CONTEXT.md）には、グリルで名前が決まってから足す | 今の src・apps・設計文書・用語集に、同じ名前は無い（§2 の検索「名前」）。「action_mask」（合法手マスク）とは別の概念なので、`mask` だけの名前にしない（[CONTEXT.md](../../CONTEXT.md) の 672 行） |
| U20 | ADR | 暫定の起票では起こさない。グリルで決定が確定したら、「token のマスクを、branch の設定で鍵を指し、forward の呼び出し情報で運び、block が token の軸への効き目を答える」判断の ADR を起こすかを決める | 確定した決定が無い（暫定）。公開ヘッダを変える判断で、確定すれば、戻しにくい見込みである |
| U21 | 足すテストの置き場とタグ | どれも [nn_test.cpp](../../src/core/base/src/nn_test.cpp) に置く。タグは `[nn][rfd0227]` に、`[embedding]`・`[token_mask]`・`[transformer]`・`[pooling]`・`[attention]` を足す。CUDA を要るもの（受入 A12・A13）は既定のスイートから外し、CUDA の無い環境では飛ばす | 今あるテストのタグの形（`[nn][attention][rfd0093]` など）にそろえた。CPU のテストは小さな Network で、すぐ終わる |
| U22 | 実装の分け目の案（開発者は求めていない） | 本文は、分けずに書く。案: ステージ 1 は埋め込みの block（課題 e10f31。U1〜U6、受入 A2〜A4・A12・A13 の前半）。ステージ 2 は、マスクと、TransformerEncoder・ClsAppend・GAP1D・診断（課題 e658dc・18de18。U7〜U16）。分ける理由は、ステージ 1 がほかの課題に依存せず、公開ヘッダを変えないこと | 課題 18de18 は e658dc に依存する（§8）。e10f31 は独立している。分けるかは、グリルで聞く |
| U23 | 速さとメモリの受入 | 合否の線は、埋め込みの block の forward と backward のピークメモリが、one-hot と Linear の組より小さいことだけにする。時間と、マスクを渡したときの TransformerEncoder の時間は、測って記録する（線は置かない） | P2 の計算では、one-hot の組のほうが 1 桁以上大きい。時間は backend と device によるので、線を決める根拠が無い（P27・P28）。グリルで、探索の構成の形で測るかを決める |
| U24 | 文書の追随 | 設計 130 の §2.2（離散の鍵と `(raw)` と `Embedding`）、§2.4（branch の `token_mask`）、§4.1 の表（embedding の行と、pooling・token の行の説明）、§7（マスクの検査とエラー）を直す。[nn.txt](../../apps/runner/config/nn.txt) のカタログの注記（41〜57 行）に `Embedding` と `token_mask` を書き、見本の block を足す。用語集の attention エントロピーの定義（800 行）を直す。英訳と wiki のトピック別まとめは、道具と別の工程が作り直すので、本書の実装では直さない | 新しい block と設定キーの追加で、設計文書の新設は要らない |

## 5. 仕様（§4 の暫定の既定を前提にした形）

### 5.1 埋め込みの block（U1〜U6）

- type の名前は `Embedding` で、設定キーは次のとおりである。読まれない設定キーは、今の閉じたスキーマの検査で止まる。

| 設定キー | 意味 | 既定 |
|---|---|---|
| `emb.num_classes` | クラス数（表の行の数）。1 以上 | 無し（必須） |
| `emb.dim` | 表の次元。1 以上 | 無し（必須） |
| `init.*` | `Linear` と同じ初期化の設定 | `Linear` と同じ |

- 入力は、bind の `(raw)` で受けた整数の Tensor で、形は [B, N] か [B, S, N] である。出力は、末尾に `emb.dim` を足した float32 で、値は、各要素の番号の行である。−1 の要素は 0 のベクトルで、勾配も 0 である。
- 入力が整数でなければ止める。値が −1〜`emb.num_classes` − 1 の外なら止める（U4）。
- パラメータは `weight`（[`emb.num_classes`, `emb.dim`]）だけである。`init.mode = default` の分布は、入力の次元を `emb.num_classes` とした `Linear` の既定と同じである。
- token の軸への効き目は「素通し」と答える（§5.2）。stack 軸を扱う宣言は持たない。

### 5.2 token のマスク（U7〜U10・U15）

- branch の設定キー `token_mask` に、TensorDict の鍵を 1 つ書く。参照元は bind の項と同じ規則で決める（P12）。書かない branch は、今と同じに動く。
- 構築で、次を確かめる。表は、上から順に当て、最初に当たった行の文で止める。

| 条件 | 扱い |
|---|---|
| `token_mask` の鍵が、Network の入力にも、それより前の branch の出力にも無い | 止める。文に branch の名前、`token_mask` の完全キーと値を入れる |
| 鍵が、`(raw)` の無い離散の入力の鍵である | 止める。文に鍵と、`(raw)` が要ることを入れる |
| マスクが生きている間に、効き目が「扱えない」block がある | 止める。文に branch の名前、block の名前と type を入れる |
| 上のどれでもない | 構築を続ける |

- forward で、指す鍵の Tensor からマスクを作る。整数なら −1 でない要素、bool なら真の要素を有効とする。ほかの dtype か、形が 2 次元でなければ止める。
- branch は、マスクを入れた呼び出し情報を、structure の block に順に渡す。各 block の効き目で、マスクを次のように変える。

| 効き目 | マスクの扱い | 答える block |
|---|---|---|
| 素通し | そのまま次へ渡す | `Embedding`、`Linear`、活性化（ReLU・GELU・SiLU・Mish・LeakyReLU・Tanh）、`LayerNorm`、`Dropout`、`TransformerEncoder` |
| 先頭に 1 つ足す | 先頭に真を 1 つ足して次へ渡す | `ClsAppend` |
| まとめて消す | この block に渡し、あとの block には渡さない | `GAP1D`、`ClsExtract` |
| 扱えない | マスクが生きている間に現れたら、構築で止める | ほかの全部（既定） |

- マスクを使う block（`TransformerEncoder`・`GAP1D`・`ClsAppend`）は、forward の入口で、マスクの形が入力の 0・1 軸と同じ [B, N] かを確かめ、違えば止める。入力が 4 次元以上なら止める。文に block の名前、マスクの形、入力の形を入れる。

### 5.3 TransformerEncoder（U11・U12）

- マスクがあれば、SDPA の経路は bool の `attn_mask`（[B, 1, 1, N]、真が注意する）を、MultiheadAttention の経路は `key_padding_mask`（[B, N]、真が外す）を渡す。全部の層に同じマスクを渡す。
- 空きの位置の query の出力は計算するが、値は決めない。
- 全部が空きの行は、その行の注意の出力を 0 にする。残差の経路と FFN は、今のとおり通る。NaN と inf を出さない。
- マスクが無ければ、今の呼び出しのままである（空の `attn_mask`、`key_padding_mask` 無し）。

### 5.4 ClsAppend（U13）

- マスクがあれば、先頭に真を 1 つ足したマスクを次へ渡す。ClsAppend の出力は、マスクの有無で変わらない。

### 5.5 まとめ（U14）

| block | マスクがあるとき | マスクが無いとき |
|---|---|---|
| `GAP1D` | 有効な token だけの平均。全部が空きの行は 0 のベクトル | 今のまま（全部の位置の平均） |
| `ClsExtract` | 今のまま（先頭の位置）。マスクはここで消える | 今のまま |

### 5.6 attention エントロピー（U16）

マスクがあるとき、各層の値は次のように計算する。マスクが無いときは今のままである。

- 外した key を、各 query の分布から除く（確率 0）。
- 各 query のエントロピーを、その行の有効な token の数 n の ln で割る。
- 外した位置の query と、n が 2 未満の行を除き、head・query・sample で平均する。除いた結果、何も残らなければ NaN を返す。

### 5.7 設定の例

題材の構成（§1.1）を、暫定の名前で書くと次のようになる。鍵の名前（`items`・`item_features`）と block の名前は、例のためのものである。

```properties
net.block.[ItemEmbed].type = Embedding
net.block.[ItemEmbed].emb.num_classes = 983
net.block.[ItemEmbed].emb.dim = 32

net.branch.[item_emb].bind = items(raw)
net.branch.[item_emb].structure = ItemEmbed

net.branch.[item_tokens].bind = item_emb, item_features
net.branch.[item_tokens].bind_concat_dim = -1
net.branch.[item_tokens].token_mask = items
net.branch.[item_tokens].structure = TokenProj > TransEnc > GAP1D
```

先頭の token でまとめるときは、structure を `TokenProj > ClsAppend > TransEnc > ClsExtract` にする。

### 5.8 増える処理の見積もり

- `Embedding` の出力は [B, N, `emb.dim`] で、B = 1,024、N = 36、`emb.dim` = 32 なら float32 で約 4.7 MB である（計算）。one-hot の組の途中の Tensor（P2 の int64 と float32 の合計で約 435 MB。同時に持つかは測っていない）が無くなる。値の範囲の検査で、device では forward ごとに同期が 1 回増える（U4）。
- マスクの無い構成では、増えるのは、呼び出し情報のマスクの欄が未定義かを見ることだけで、Tensor の演算も同期も増えない。
- マスクのある構成では、注意の計算にマスクが加わる。SDPA の backend が替わるかと、その速さは確かめていない（P28）。受入 A13 で測る。

## 6. 実装契約

### 6.1 変えるもの

§5 のとおり。触るのは、NN の基盤（公開ヘッダ nn_head.hpp の `NetworkForwardContext` と `NetworkModule`、nn_impl の branch の設定と実行、nn_modules の block と登録、nn_util の attention エントロピー）、そのテスト、設計文書 130、nn.txt の注記と見本、用語集である。

### 6.2 変えないもの（本当の制約か）

- マスクを使わない構成の振る舞い（出力、乱数を引く順、checkpoint の名前、メトリクス、ログの文）。本当の制約である。今あるすべての設定がこの構成で、既存の Run を変えない（§9 の 1）。受入 A11 で確かめる。
- NN の入口の one-hot の変換。本当の制約である。下限 −1 の鍵を全 0 にする決め方は RFD0142 の決定で（P3）、既存の設定が使う。
- TransformerEncoder の self_attn の登録名とパラメータ名。本当の制約である（P14）。マスクは重みを持たない。
- `NetworkModule::Forward` の引数と戻り値の形。本当の制約ではない。マスクを呼び出し情報で運ぶ（U8）ので、変える必要が無い。
- 出荷の Run の設定（`apps/runner/config` の Atari・DropMerge・ImageCls ほか）。本当の制約ではない。マスクを使う構成が無いので、直す行が無い。nn.txt には、注記と見本の block を足す（U24）。見本の block は structure に現れないので、実体化しない。

### 6.3 クラス一覧

> 従えない事情があれば、実装する側が理由を実装計画に書いて変えてよい（質問しない）。ただし、一覧に無い機能グループを新しく立てるときは、作る前に開発者に確かめる。

| 名前 | 区分 | 責務 | 置き場（機能グループ） |
|---|---|---|---|
| Embedding の block と、その factory | 新規 | 整数の番号で表の行を引く。値の範囲を確かめる | NN（nn_modules） |
| NetworkForwardContext | 変更 | token のマスクを運ぶ | NN（公開ヘッダ nn_head） |
| NetworkModule | 変更 | token の軸への効き目を答える | NN（公開ヘッダ nn_head） |
| NetworkBranch と branch の設定 | 変更 | `token_mask` を読み、構築で確かめ、forward でマスクを作る | NN（nn_impl） |
| NetworkStruct | 変更 | block の効き目に従って、マスクを伸ばし、消す | NN（nn_impl） |
| TransformerEncoder の block（層と SdpaSelfAttention を含む） | 変更 | マスクを 2 つの経路へ渡す。全部が空きの行を扱う | NN（nn_modules） |
| ClsAppend・ClsExtract・GAP1D の block | 変更 | 効き目を答え、マスクを伸ばす・平均から除く | NN（nn_modules） |
| ComputeAttentionEntropy | 変更 | マスクを受けて、空きを除いて計算する | NN（公開ヘッダ nn_util） |

新しい機能グループは立てない。

### 6.4 移行対象

経路の検索は、Git が追跡する `src`・`apps`・`docs/design` に、出力を切らずにかけた（2026-12-15）。

- `NetworkModule` を継ぐ block（検索「block」で 46 行、6 ファイル。本体は nn_modules.cpp と nn_head.hpp で、残りの 4 ファイルはテストの差し替え）: 全部に効き目の既定（扱えない）が当たる。§5.2 の表の「素通し」「先頭に 1 つ足す」「まとめて消す」の block だけ、答えを書く。ほかの block とテストの差し替えは直さない（`token_mask` を書く構成に現れない）。
- `NetworkModule::Forward` と準備済みの実行器の呼び出し: 口の形を変えないので、直さない。
- 呼び出し情報を作る所: マスクの欄の既定は未定義なので、今の作り方のまま通る。直すのは、`token_mask` を持つ branch がマスクを入れる所だけである。
- attention エントロピーの関数と呼び出し（検索「エントロピー」で 13 行、7 ファイル）: `ComputeAttentionEntropy` は公開ヘッダ（nn_util.hpp）の関数なので、マスクの引数を、既定が未定義の形で足し、今の呼び出しをそのまま通す。マスクが無ければ、今の値を返す。nn_modules.cpp の呼び出しと nn_test.cpp のテストは、この形に合わせる。[testdata/rfd0093](../../src/core/base/testdata/rfd0093/README.md) の測りの道具（profile_run.py とそのテスト、README）は、2 つの関数の名前を profile の範囲の名前として引くので、関数の名前を変えない。直さない。
- 振る舞いが変わる今のテストと設定: 無い。今のテストと設定は、`token_mask` を書かない。
- 設計文書: [130](../design/130_neural_networks.jp.md) の §2.2・§2.4・§4.1・§7（U24）。
- 設定の注記: [nn.txt](../../apps/runner/config/nn.txt) の 41〜57 行のカタログと、見本の block（U24）。
- 用語集: attention エントロピーの定義（[CONTEXT.md](../../CONTEXT.md) の 800 行）を直す。「空きの要素」と「有効な token」は、グリルで名前が決まってから足す（U19）。暫定の起票では足していない。

```text
block           git grep -n -E "public (anet::nn::)?NetworkModule\b" -- 'src/*.cpp' 'src/*.hpp'
エントロピー     git grep -n -E "ComputeAttentionEntropy|MeasureAttentionEntropy" -- src
```

### 6.5 ほかの RFD との順序

同じ箇所を触る、まだ片付いていない RFD（その RFD を指す課題に、解決でないものがある RFD。`docs/memo` を `nn_modules.cpp`・`nn_head.hpp`・`NetworkModule`・`NetworkForwardContext`・`TransformerEncoder`・`GAP1D`・`ClsAppend` で引いた）:

- [RFD0165](0165_nn_head_projection_separation_10rfd.md)（NN の head の最終射影の分離）。公開ヘッダ nn_head.hpp を、本書と別の所で触る。どちらが先でもよい。あとに入れる側は、先に入った側のヘッダに対して書く。
- [RFD0088](0088_nn_adaptive_max_pool_10rfd.md)（暫定。max pooling の block）。登録の並びに block を足す。どちらが先でもよい。後に入る block は、token の軸への効き目の既定（扱えない）を受ける。
- [RFD0135](0135_nn_block_metrics_10rfd.md)（暫定。NN の block ごとの勾配のメトリクス）、[RFD0134](0134_network_lock_audit_10rfd.md)（Network の排他の監査）。本書は、パラメータの名前の決め方と排他の形を変えない。どちらが先でもよい。

RFD の無い課題では、NN の呼び出し情報に残るエピソードの開始の名前を直す課題（§11）が、同じ公開ヘッダの呼び出し情報を触る。本書は、マスクを、1 回の呼び出しで変わらない情報（`NetworkForwardCallInfo`）でなく、branch ごとに写しを作る `NetworkForwardContext` の側に置く（capture の branch の名前も、ここで添えている。[nn_impl.cpp](../../src/core/base/src/nn_impl.cpp) の 1418 行）ので、その課題が直す欄とは重ならない。どちらが先でもよい。

## 7. 受入

| 番号 | 確かめること | 確かめ方 | 未決表 |
|---|---|---|---|
| A1 | ビルドとテスト | Debug の全ビルドが通る。`anet-core-base-test` の既定のスイートが通る。今あるテストの期待値を変えない | — |
| A2 | 埋め込みと one-hot の組の一致 | 足したテスト（`[nn][rfd0227][embedding]`）が通る。CPU・float32 で、`emb.num_classes` 7、`emb.dim` 4 の `Embedding` と、bias 無しの `Linear`（出力 4）を作り、`Embedding` の `weight` に `Linear` の重みの転置を写す。−1 を含む [3, 5] の整数の入力について、(a) `Embedding` の出力と、同じ入力を P1 の入口と同じ規則で one-hot にして `Linear` に通した出力が、`torch::equal` で一致する。(b) 出力の和を backward した勾配が、`Embedding` の `weight` と `Linear` の重みの転置で一致する。(c) −1 の要素の行の出力は 0 のベクトルである。(d) [2, 3, 5] の入力で、出力の形が [2, 3, 5, 4] で、(a) と同じ規則で一致する | U1・U3・U6 |
| A3 | 埋め込みの検査 | 同じテストで、(a) 値 7（`emb.num_classes` と同じ）を含む入力、(b) 値 −2 を含む入力で、例外で止まり、文に block の名前、`emb.num_classes` の完全キーと値、外れた値を含む。(c) float32 の入力で止まる。(d) `emb.num_classes` か `emb.dim` を書かない設定で、構築で止まる。(e) `weight_norm.mode` を書いた設定で、構築で止まる（読まれない設定キー） | U2・U4・U5 |
| A4 | 初期化 | 同じテストで、(a) `init.mode = default` の `Embedding`（`emb.num_classes` 983、`emb.dim` 64）の `weight` の値が、すべて ±1/√983 の内にあり、絶対値の最大が 1/(2√983) より大きい。(b) `init.mode = constant`、`init.constant_val = 0.5` の `weight` の値が、すべて 0.5 である | U5 |
| A5 | 空きの中身による不変性 | 足したテスト（`[nn][rfd0227][token_mask][transformer]`）が通る。CPU・float32・eval で、d_model 8、nhead 2、num_layers 2 の `TransformerEncoder` を、`tf.use_sdpa` を true と false でそれぞれ作る。[2, 6] のマスクで、行 0 は位置 0〜3、行 1 は位置 0〜1 を有効にする。(a) 空きの位置の入力を別の乱数に替えても、有効な位置の出力の差の最大が 1e-6 以下である。(b) 全部真のマスクを渡した出力と、マスクを渡さない出力の差の最大が 1e-6 以下である（マスクを渡すと backend が替わりうるので、ビット単位の一致は求めない。P14）。(c) 同じ重みで、2 つの経路の有効な位置の出力の差の最大が 1e-5 以下である | U8・U11 |
| A6 | 全部が空きの行 | 同じテストで、行 1 のマスクを全部偽にする。両方の経路で、(a) 出力と、出力の和を backward した勾配に、NaN と inf が無い。(b) 行 1 の出力が、同じ重みから全部の層の注意の出力の射影（`out_proj`）の重みと bias を 0 にした encoder の、マスクを渡さない行 1 の出力と、差の最大 1e-6 以下で一致する | U12 |
| A7 | ClsAppend と先頭の token | 足したテスト（`[nn][rfd0227][token_mask][pooling]`）が通る。structure `ClsAppend > TransEnc > ClsExtract`、`token_mask` 付きの branch で、(a) A5 の (a) と同じく、空きの位置の入力を替えても出力が変わらない（差の最大 1e-6 以下）。(b) 全部が空きの行の出力に NaN が無い。両方の経路で確かめる | U13・U14 |
| A8 | GAP1D の平均 | 同じテストで、structure `GAP1D`、`token_mask` 付きの branch に [2, 4, 3] の入力を渡す。(a) 出力が、有効な位置だけを手で平均した値と、差の最大 1e-6 以下で一致する。(b) 全部が空きの行の出力が 0 のベクトルである。(c) マスクの無い branch の出力が、今の全部の位置の平均と `torch::equal` で一致する | U14 |
| A9 | 構築と forward の検査 | 足したテスト（`[nn][rfd0227][token_mask]`）で、次のそれぞれが例外で止まり、文に §5.2 の表の「扱い」に書いたものを含む。(a) `token_mask` の鍵が無い。(b) 鍵が `(raw)` の無い離散の入力の鍵である。(c) マスクが生きている間に `Flatten` がある。`Conv1d` がある（それぞれ）。(d) ClsAppend を通した branch の出力を、ClsAppend の前の長さのマスクで、次の branch の `TransformerEncoder` に通す（形の違い）。(e) [B, S, N, d] の入力。同じ構成で、`GAP1D` のあとに `Linear` を置いた branch は、構築が通る | U7・U9・U10・U15 |
| A10 | attention エントロピー | 足したテスト（`[nn][rfd0227][attention]`）が通る。`ComputeAttentionEntropy` に、(a) マスクを渡すと、有効な key と query だけで計算し、ln（有効な数）で割った、手で計算した値と、差の最大 1e-6 以下で一致する。(b) 全部真のマスクの値と、マスクを渡さない値の差が 1e-6 以下である。(c) 有効な数が 1 の行は平均から除かれ、全部の行がそうなら NaN を返す | U16 |
| A11 | 等価性 | マスクを使わない出荷の 4 環境で、変更の前後の scalar と trace の全レコードが一致する。比べ方は [RFD0142](0142_agent_prev_action_obs_10rfd.md) の「等価性の比べ方」（同書 809〜816 行）に、そのまま従う。環境（LunarLander・GridMaze・DropMerge・Atari の `E1.game=qbert`）、起動時の `backend.$=backend.@deterministic` と実効値の確かめ、learn の step 1,000 までの長さと、件数の条件を満たさないときに step 10,000 まで伸ばして取り直す規則、`src/core/base/testdata/rfd0097/compare_metrics.py` の `exact_match`、付けないオプション（`--allow-lives-values`・`--allow-migrated-edges`）を含む。除くのは `90_perf/`・`91_resource/`・`92_resource/` で始まる tag だけで、どれも実時間と資源の計測で Run ごとに変わる。seed は各環境の出荷の設定の値で、各環境 1 本ずつ比べる。変更の前の exe は、本書の実装を始める時点のコミットから作る | U8・U11・U14・U16 |
| A12 | 決定性（CUDA） | 足したテスト（`[nn][rfd0227][embedding][cuda]`。既定のスイートの外）が、CUDA のある環境で通る。決定性の設定を有効にし、`Embedding` と `token_mask` 付きの `TransformerEncoder` を含む小さな Network を、同じ seed・同じ入力で 2 回、10 step 学習させると、重みが `torch::equal` で一致する。CUDA が無い環境では飛ばす | U4・U11・U21 |
| A13 | メモリと時間 | 測りの道具（テストの `[cuda][!benchmark]` か、実装計画で決める小さな exe）で、CUDA の上で、B = 1,024、N = 36、C = 983、`emb.dim` = 32 の入力について、(a) `Embedding` と、one-hot と bias 無し `Linear` の組の、forward と backward のピークメモリと時間を、それぞれ 3 回ずつ測り、中央値を実装記録に書く。`Embedding` のピークメモリが、one-hot の組より小さい。(b) 同じ形の token で、`TransformerEncoder` の forward と backward の時間を、マスクの有無で測り、中央値を実装記録に書く（線は置かない） | U4・U23 |
| A14 | 文書と設定の注記 | (a) ``git grep -n -F '`Embedding`' -- docs/design/130_neural_networks.jp.md``（逆引用符を含めて引く。`CosineEmbedding` などには当たらない）が、§4.1 の表の embedding の行を含めて 1 行以上当たる（今は 0 行）。(b) `git grep -n -F "token_mask" -- docs/design/130_neural_networks.jp.md apps/runner/config/nn.txt` が、2 つのファイルのそれぞれで 1 行以上当たる（今は、どちらも 0 行）。(c) `git grep -n -F "有効な token" -- CONTEXT.md` が、attention エントロピーの定義の行に当たる（今は 0 行）。グリルで用語の名前が変われば、その名前で引く | U24 |

## 8. issue の対応表

| issue | 題 | area | 根拠の位置 | 直す | 受入 |
|---|---|---|---|---|---|
| [issue-20261215-e10f31](../management/issues/issue-20261215-e10f31.md) | 整数の番号で表の行を引く埋め込みの block が無く、離散の観測を毎回 one-hot に広げて Linear にかける | 315_nn | nn_impl.cpp 1168〜1219 行、nn_impl.hpp 294〜296 行、nn_modules.cpp 603〜627・3397〜3400 行、設計 130 の 59・109・154 行 | U1〜U6・U19・U21〜U24 | A1〜A4・A11〜A14 |
| [issue-20261215-e658dc](../management/issues/issue-20261215-e658dc.md) | TransformerEncoder が空きの token を外すマスクを受け取れず、空きの token も注意に加わる | 315_nn | nn_modules.cpp 2465〜2466・2531・2538〜2539・2573〜2574・2608〜2623・2995〜3015 行、nn_head.hpp 109〜138・152〜172 行、nn_impl.cpp 1131〜1160 行、nn_util.cpp 22〜48 行 | U7〜U13・U15〜U22・U24 | A1・A5〜A7・A9〜A12・A14 |
| [issue-20261215-18de18](../management/issues/issue-20261215-18de18.md) | token の並びを 1 つのベクトルにまとめる block（GAP1D・ClsExtract）が、空きの token を除けない | 315_nn | nn_modules.cpp 2846〜2852・3044〜3051 行 | U14・U15・U19・U21・U22・U24 | A1・A7〜A9・A11・A14 |

## 9. グリルの材料

決定として扱わない。

### 1. 開発者の発言（2026-12-15。起票の指示の要旨）

1. 次の 3 つを課題に起こし、1 本の暫定 RFD にまとめる。課題の分け方は anet-lab の決まりで決める。グリルはあとで指示する。実装はしない。
   1. 整数の番号で、表の行を引く埋め込みの block。
   2. TransformerEncoder が、空きの token を外すマスク。
   3. マスクを使うまとめ（空きを除いて、token の並びを 1 つのベクトルにする）。
2. 用途。観測に、長さ N の離散の Vector の鍵を持たせる。要素はカテゴリの番号で、クラスは約 1,000、空きは −1、下限は −1 と宣言する。要素ごとに同じ表で埋め込み、要素ごとの数値の特徴と `bind_concat_dim = -1` でつないで [B, N, d] の token にし、TransformerEncoder に通す。空きを除いて 1 つのベクトルにまとめ、価値・方策の head へ渡す。DQN のほか、探索を使う Agent（1 回の判断でネットを何十〜何百回呼ぶ）でも、同じ形のネットを使う見込みである。
3. 今の組み方で分かっていること（commit ae07746c）。入口が one-hot に広げ、bias 無しの Linear で表引きと同じ計算になるが、one-hot の float と途中の int64 を毎回作る（計算で約 145 MB と約 290 MB。測っていない）。表引きの embedding は無い。`(raw)` の鍵は加工を通らない。TransformerEncoder には位置の符号化もマスクも無く、SDPA の経路は `attn_mask` を渡さない。GAP1D は全部の位置の平均。ClsAppend・ClsExtract にもマスクが無い。forward の呼び出し情報にマスクの口は無い。空きの要素は 0 の token のまま注意とまとめに加わり、成績への効き目は測っていない。
4. 論点の見込み（決定ではない）。埋め込みの block の口（one-hot に広げずに受ける、`(raw)` で受けられるか、表の大きさを鍵のクラス数から決めるか設定で書くか）。−1 の扱い（0 の行か、学習する専用の行か、下限との関係）。マスクの作り方と運び方（block の出力に載せる、鍵から作る、別の branch の出力、forward の呼び出し情報。SDPA と非 SDPA の両方で効くこと）。全部が空きの行で softmax が NaN になること（先頭に外さない token を置けば避けられる）。ClsAppend で位置が 1 つずれるので、マスクも 1 つ伸ばすこと。まとめの形（空きを除いた平均、先頭の token、両方。GAP1D・ClsExtract を変えるか、別の block にするか）。位置の符号化をこの RFD で扱うか。将来の、長さの変わる一覧の項目ごとに点をつける head（範囲外）でも、同じマスクの運び方を使える形が望ましいこと。
5. 互換。今の one-hot と Linear、GAP1D、ClsAppend・ClsExtract の振る舞いは残し、既存の設定の Run は変えない。組み方を替えた Run は、前の checkpoint を読めない見込み（Linear の重みは [out, C]、表は [C, out]）。

### 2. AI の案（起票の時点で既定を置いた所と、退けた形）

- **U2（表の大きさ）**: 既定は、設定に書き、forward で値の範囲を確かめる形。別の形は、`ModuleContext` に入力の spec を渡し、クラス数を spec から決める形である。書き忘れと食い違いが起きない利点があるが、branch の入力は bind の項をつないだもので、block ごとの入力の spec を求める仕組みが要る。structure の先頭の block で、bind が `(raw)` の鍵 1 つのときだけ spec を渡す、という狭い形もありうる。
- **U3（−1 の扱い）**: 既定は、学習しない 0 のベクトル。別の形は、−1 に学習する専用の行を置く形（表は [C + 1, d]）である。空きを「何も無い」でなく「空きという状態」として学べるが、RFD0142 が退けた「未行動専用のクラスを増やす形」と同じ向きで（P3）、one-hot の組とも値が合わなくなる。マスクで空きを外すなら、空きの token の値は注意とまとめに入らないので、差は小さい見込みである。
- **U4（値の範囲の検査）**: 既定は、forward ごとに確かめる形。探索で何百回も呼ぶ構成では、同期が効くかもしれない。別の形は、Debug のビルドだけで確かめる形と、観測を受け入れる側（Env の spec の検査）に任せる形である。
- **U7・U8（マスクの作り方と運び方）**: 既定は、branch の設定で鍵を指し、呼び出し情報で運ぶ形。退けた形は 3 つある。(a) block の出力にマスクを載せる形（Tensor の口を、Tensor とマスクの組にする）。全部の block の口が変わり、公開ヘッダの変更が大きい。(b) Tensor にマスクを混ぜる形（特徴の末尾の 1 つをマスクにする、など）。block ごとに、混ぜたものを外す処理が要り、取り違えが黙って通る。(c) 空きを値から見つける形（0 のベクトルを空きとみなす）。本物の 0 の token と区別できない。別の branch の出力でマスクを作る形は、既定の形の中で使える（鍵が branch の出力でもよい）。
- **U9（効き目の答え）**: 既定は、block が答える形。別の形は、branch の側に、マスクを扱える block の type の一覧を持つ形である。block を足すたびに一覧を直すことになる。
- **U12（全部が空きの行）**: 既定は、注意の出力を 0 にする形。別の形は、その行だけ全部の key を見る形（マスクが無いのと同じ）で、計算は単純だが、空きの token の値が出力に入る。
- **U14（まとめの形）**: 既定は、GAP1D をマスクで平均する形。別の形は、空きを除く平均の別の block（例: 暫定の名前 `MaskedGAP1D`）を足し、GAP1D を変えない形である。GAP1D の振る舞いがマスクの有無で変わることを避けられるが、同じ役の block が 2 つになる。平均と先頭の token の両方をつなぐには、伸ばしたマスクを branch の外へ出す口（branch の設定でマスクの鍵を出す、など）が要る。
- **U22（分け目）**: 課題ごとの 2 ステージの案を、未決表に置いた。
- 外の事例は、libtorch の口（P20）だけを確かめた。強化学習で、長さの変わる一覧を token にしてマスクで扱う実装の事例は、確かめていない。

## 10. 用語

- **空きの要素**（暫定）: 長さ N の離散の Vector の鍵のうち、値が −1 の要素。要素の数が観測ごとに変わるとき、残りを埋める。下限 −1 の離散の鍵の −1（RFD0142 の「未行動」）と同じ値の決め方である。用語集には、グリルで名前が決まってから足す（U19）。
- **有効な token**（暫定）: token の並びのうち、空きでない token。マスクの真の位置である。ClsAppend が足した token は、有効な token である。
- **token のマスク**（暫定）: branch の中で、token の並びのどれが有効かを表す、bool の [B, N]。合法手マスク（`action_mask`。[CONTEXT.md](../../CONTEXT.md) の 672 行）とは別の概念である。
- 設定キー `emb.num_classes` の `num_classes` は、`TensorSpec` の `num_classes`（離散の鍵のクラス数）と同じ意味である。用語集の `class_names`（画像分類のクラス名の対応。`classes` を避ける語に挙げる。[CONTEXT.md](../../CONTEXT.md) の 733〜735 行）とは別で、クラス名を表さない。

## 11. 関連

- 課題 [issue-20261215-e10f31](../management/issues/issue-20261215-e10f31.md)・[issue-20261215-e658dc](../management/issues/issue-20261215-e658dc.md)・[issue-20261215-18de18](../management/issues/issue-20261215-18de18.md)、[issue-20261124-f9f964](../management/issues/issue-20261124-f9f964.md)（NN の呼び出し情報に残るエピソードの開始の名前。§6.5）
- 設計 [130 ニューラルネットワーク](../design/130_neural_networks.jp.md) §2.2・§2.4・§4.1・§7
- ADR [0004](../adr/0004-sdpa-attention-via-aten.md)・[0006](../adr/0006-deterministic-algorithms.md)・[0031](../adr/0031-plasticity-metrics-out-of-band-partial-forward.md)・[0051](../adr/0051-nn-forward-prepares-concrete-calls-and-purpose-owned-execution.md)・[0086](../adr/0086-perception-stack-target-keys-always-carry-stack-axis.md)
- [RFD0012](done/0012_sdpa_attention_10rfd.md)、[RFD0093](done/0093_attention_entropy_diagnostics_10rfd.md)、[RFD0142](0142_agent_prev_action_obs_10rfd.md)（−1 の扱いと等価性の比べ方）、[RFD0161](0161_observation_pipeline_10rfd.md)、[RFD0214](0214_core_tools_viewer_audit_fixes_10rfd.md)
- トピック別まとめ [315 ニューラルネットワーク](../wiki/concepts/framework/315_nn.md)
