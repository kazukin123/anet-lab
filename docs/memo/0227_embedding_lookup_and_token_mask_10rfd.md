# RFD0227: 整数の番号で表の行を引く埋め込みの block と、空きの token を外すマスクと、空きを除くまとめを足す

> 2026-12-15 起票（暫定）。質疑を省いた。確定した決定は持たず、AI が置いた既定と決めきれない点を §4 の未決表に置いた。§5〜§7 は §4 の暫定の既定を前提に書き、前提にした行の番号を名指す。
> 2026-12-15 改訂: グリルを行って暫定の印を外した。§4 を確定事項（D1〜D27）にし、未決表を §4.2 に残した。前提（P29〜P63）、試作の結果（§3.6）、外の事例（§3.5）、公開ヘッダの草案（§9 の 3）を足し、§5〜§8 を決定に合わせて書き直した。ADR 0111 と用語集の語を足した。別モデルの検討を受けて、ClsExtract の扱い（D18）、AMP の下の MultiheadAttention の経路（D15）、宣言の型の検査（D5・§5.2）、範囲の検査をするビルド（D4）を直し、block の差し替え（D8）は残した。レビューを受けて、設定キーの名前を `token_mask_key` にし（D22）、空きの中身が入らない保証の範囲（§5.3）と、attention エントロピーの平均の重み（D20）を定めた。
> 起点: 2026-12-15 の会話。開発者が、足したい 3 つの仕組みと、それを使う構成（§9 の 1）を一般の言い方で示し、課題に起こして 1 本の暫定 RFD にまとめるよう指示した。
> 課題: 3 件（§8 の対応表）。どれも機能追加で、空きを除くまとめは、Transformer の空きのマスクに依存する。

## 1. 目的と問題

### 1.1 問題

観測に、長さ N の離散の Vector の鍵を持たせる構成を作る（P25）。要素はカテゴリの番号で、クラスは約 1,000 ある。要素の数は観測ごとに変わり、残りの要素は空き（−1）にする。鍵の下限は −1 と宣言する。要素ごとに同じ表で埋め込み、要素ごとの数値の特徴と `bind_concat_dim = -1` でつないで [B, N, d] の token にし、TransformerEncoder に通す。空きを除いて 1 つのベクトルにまとめ、価値・方策の head へ渡す。DQN のほか、探索を使う Agent（1 回の判断でネットを何十〜何百回呼ぶ）でも、同じ形のネットを使う見込みである。

今の NN の部品で組むと、次の 3 つが足りない。

- **整数の番号で表の行を引く block が無い**（[issue-20261215-e10f31](../management/issues/issue-20261215-e10f31.md)）。NN の入口は、離散の鍵を one-hot の float に広げる（P1）。bias 無しの Linear を続ければ表引きと同じ値になるが、途中で int64 と float の [B, N, C] を毎回作る（P2）。
- **TransformerEncoder が、空きの token を外せない**（[issue-20261215-e658dc](../management/issues/issue-20261215-e658dc.md)）。注意にマスクを渡す口が無く、空きの token も注意に加わる（P13）。block へマスクを運ぶ口も無い（P9）。
- **token の並びをまとめる block が、空きを除けない**（[issue-20261215-18de18](../management/issues/issue-20261215-18de18.md)）。GAP1D は全部の位置の平均を取る（P16）。

### 1.2 ゴール

2026-12-15 に開発者と合意した。

- 題材の課題 3 件がすべて片付く。
- 整数の番号の鍵を、one-hot に広げずに、表の行として埋め込める。−1 の要素は 0 のベクトルになり、同じ重みなら、今の one-hot と bias 無し Linear の組と同じ値になる。
- branch の設定で、token の並びのどれが空きかを示せ、TransformerEncoder（SDPA の経路と、MultiheadAttention の経路の両方）が、空きの token を注意から外す。
- 空きを除いた平均と、先頭に足した token の、どちらでもまとめられる。どちらも、空きの token の中身を変えても、まとめた値が変わらない（マスクの扱いを宣言した block だけで組み、途中でマスクを差し替えない構成で保証する。差し替えた構成での範囲は §5.3。D12）。全部が空きの行でも NaN を出さない。
- マスクを使う構成で、attention エントロピーの診断が、有効な token だけで計算される。
- マスクを使わない構成（今あるすべての設定）は、結果が前後で同じである。

### 1.3 非ゴール（退けた案と、本当の制約か）

- **位置の符号化**（token の並びの位置を表す仕組み）を、範囲に入れない。本当の制約ではない。別の関心である。要素ごとの数値の特徴に位置を入れることもできる。作る条件: 並びの位置に意味がある構成で、位置の符号化の効き目を確かめるとき（[issue-20261215-9e3ba1](../management/issues/issue-20261215-9e3ba1.md)）。
- **長さの変わる一覧の項目ごとに点をつける head** を、範囲に入れない。本当の制約ではない。開発者が範囲の外に置いた（§9 の 1）別の関心である。本書は、マスクの運び方を、その head でも使える形にする（D19）。作る条件: その head を使う Agent を作るとき（[issue-20261215-550c5a](../management/issues/issue-20261215-550c5a.md)）。
- **NN の入口の整形に、整数のまま通すモードを足すこと**は、しない。本当の制約ではない。`(raw)` で整形を外せる（P5）ので、足すものが無い。入口の整形を観測の加工の並びへ移す形は、RFD0161 が範囲の外に置いた（P4）。
- **今ある one-hot の変換を、埋め込みの block に置き換えること**（既存の設定の移行）は、しない。本当の制約である。既存の設定の Run を変えない（§9 の 1）。組み方を替えるかは、設定を書く側が Run ごとに選ぶ。
- **学習するまとめ**（Set Transformer の PMA のように、学習する query で並びを要約する形）を、範囲に入れない。本当の制約ではない。平均と先頭の token で足りるかは、実験の結果が要る。作る条件: 平均と先頭の token で足りないと、Run の比較で分かったとき（[issue-20261215-bcc177](../management/issues/issue-20261215-bcc177.md)）。
- **成績の比較**を、範囲に入れない。本当の制約ではない。本書は仕組みを作るところまでである（D1）。空きの token を外すことの効き目は測っていない（P26）。作る条件: 本書の実装のあと、題材の構成で Run を比べるとき（[issue-20261215-6da261](../management/issues/issue-20261215-6da261.md)）。
- **速さとメモリの比較**を、範囲に入れない。本当の制約ではない。理由は成績の比較と同じである（D1）。作る条件: 題材の構成の Run で、速さかメモリが問題になったとき（U25）。

### 1.4 機構とゴールの対応

| 足すもの・変えるもの | ゴールへの寄与 | 課題 |
|---|---|---|
| 埋め込みの block `Embedding`（D2〜D7） | 整数の番号の鍵を、one-hot に広げずに表の行として引ける | e10f31 |
| branch と block の設定キー `token_mask_key` と、forward の呼び出し情報が運ぶマスク（D8〜D10・D13・D14） | branch の中の block が、どの token が空きかを知れる | e658dc |
| block が答える、マスクの扱い（D11・D12） | 実行する側が、block を作り変えずに、マスクを渡す・伸ばす・終える所を決められる。扱いが分からない block を知らせる | e658dc・18de18 |
| TransformerEncoder の 2 つの経路へのマスク（D15・D16） | 空きの token が注意に加わらない。全部が空きの行でも NaN を出さない | e658dc |
| ClsAppend のマスクの延長（D17） | 先頭の token を足しても、マスクの位置がずれない | e658dc |
| GAP1D の空きを除く平均と、Flatten と ClsExtract の空きの 0 埋め（D18） | 空きの中身が、まとめた値に入らない | 18de18 |
| 伸ばしたマスクを branch の外へ出す鍵（D19） | 平均と先頭の token の両方を組める。将来の head でも同じマスクを使える | 18de18 |
| attention エントロピーの、空きを除く計算（D20） | 診断の値が、空きの数で動かない | e658dc |

### 1.5 成功の測り方

- §7 のビルド・テスト・検索の受入を満たす。
- 同じ重みで、埋め込みの block と、one-hot と bias 無し Linear の組の出力と勾配が一致する（受入 A2）。
- 空きの token の中身を変えても、有効な token の出力と、まとめた値が変わらない（保証の範囲は §5.3）。SDPA の経路と MultiheadAttention の経路の両方で確かめる（受入 A5・A7・A12）。
- マスクを使わない出荷の 4 環境で、変更の前後の scalar と trace の全レコードが一致する（受入 A11）。

## 2. 前提

P1〜P34 は、グリルの最初に共通の前提として示した（説明が要る番号は挙がらなかった）。P35〜P54 は、1 つの問いに添えた前提で、会話の中の番号を振り直した。P55〜P63 は、起草と別モデルの検討で足した。

| 番号 | 種類 | 内容 | 出典 | 確かめ |
|---|---|---|---|---|
| P1 | 事実 | NN の入口（`NetworkBoundaryPreprocessor::Format`）は、離散の鍵を `torch::one_hot` で [..., C] の float32 に広げる。spec の下限の最小が −1 の鍵は、−1 の要素を全 0 にする。下限が −1 でも 0 以上でもない離散の鍵は、`(raw)` の鍵も含めて、構築で止める | [nn_impl.cpp](../../src/core/base/src/nn_impl.cpp) の 1168〜1219 行、[設計 130](../design/130_neural_networks.jp.md) の 59 行 | 済み |
| P2 | 事実 | one-hot は、int64 の [..., C] を作ってから float32 に変える。B = 1,024、N = 36、C = 983 のとき、int64 が約 290 MB、float32 が約 145 MB になる（計算。測っていない） | [nn_impl.cpp](../../src/core/base/src/nn_impl.cpp) の 1210〜1218 行 | 済み |
| P3 | 過去の判断 | 下限 −1 の離散の鍵は、NN の入口で −1 を全 0 にする（未行動を表す）。未行動専用のクラスを増やす形は退けた。下限を −1 に指定していない離散の入力では、今の one-hot の変換を保つ | [RFD0142](0142_agent_prev_action_obs_10rfd.md) の D25・D26、[315 のトピック別まとめ](../wiki/concepts/framework/315_nn.md) の 138・172 行、[CONTEXT.md](../../CONTEXT.md) の 379 行 | 済み |
| P4 | 過去の判断 | NN の入口の整形（byte から float、離散の one-hot）を、観測の加工の並びへ移す形は、範囲の外に置いた | [RFD0161](0161_observation_pipeline_10rfd.md)、[315 のトピック別まとめ](../wiki/concepts/framework/315_nn.md) の 129 行 | 済み |
| P5 | 事実 | bind の factor に `(raw)` を付けた鍵は、入口の整形を通らずに block へ届く。`(raw)` は key-global で、同じ鍵を別の branch が参照しても raw になる。`auto_format = false` の branch は、すべての factor を raw にする | [設計 130](../design/130_neural_networks.jp.md) の 109 行、[nn_impl.cpp](../../src/core/base/src/nn_impl.cpp) の 947〜962・993〜1004・1194〜1197 行 | 済み |
| P6 | 事実 | 登録済みの embedding は `CosineEmbedding`・`HybridSpatialEmbedder`・`SpatialEmbedder`・`SpatialPositionalEmbedding2D` の 4 つで、番号で表の行を引くものは無い。src に、libtorch の Embedding を使う所は無い（表の下の検索「表引き」で 0 行） | [設計 130](../design/130_neural_networks.jp.md) の 154 行、[nn_modules.cpp](../../src/core/base/src/nn_modules.cpp) の 3397〜3400 行 | 済み |
| P7 | 事実 | `Linear` は、最初の forward で、入力の末尾の大きさから入力の次元を決めて層を作り、`init.*` の設定で初期化する。NoisyNet の射影と spectral normalization も、ここで結ぶ | [nn_modules.cpp](../../src/core/base/src/nn_modules.cpp) の 603〜627 行 | 済み |
| P8 | 事実 | block を作るときに渡る情報（`ModuleContext`）は、乱数源だけである。入力の鍵の spec（クラス数など）は渡らない。この型は内部のヘッダにある | [nn_impl.hpp](../../src/core/base/src/nn_impl.hpp) の 294〜296 行 | 済み |
| P9 | 事実 | block の forward（`NetworkModule::Forward`）は、Tensor を 1 つ受けて 1 つ返す。forward の呼び出し情報（`NetworkForwardContext`）は、時計・エピソードの開始・行の対応・capture を持ち、マスクの口は無い。どちらも公開ヘッダにある。block は、stack 軸を扱うかを `HandlesStackAxis` で答える | [nn_head.hpp](../../src/core/base/include/anet/nn_head.hpp) の 107〜138・152〜172 行 | 済み |
| P10 | 事実 | 1 本の branch の structure（`NetworkStruct::Forward`）は、block を順に呼び、どの block にも同じ呼び出し情報を渡す（capture のときだけ block の名前を添える） | [nn_impl.cpp](../../src/core/base/src/nn_impl.cpp) の 1131〜1160 行 | 済み |
| P11 | 事実 | Body の forward は、入口の整形のあと branch を順に実行し、各 branch の出力を自分の名前の鍵で置く。head へ渡す出力の対応は、branch の出力の鍵か、入口の鍵を引ける | [nn_impl.cpp](../../src/core/base/src/nn_impl.cpp) の 1442〜1478 行 | 済み |
| P12 | 過去の判断 | bind の項の参照元は、構築のときに決める。名前が Network の入力にあれば入力、無ければ同じ名前の branch の出力にする | [ADR 0031](../adr/0031-plasticity-metrics-out-of-band-partial-forward.md)、[RFD0214](0214_core_tools_viewer_audit_fixes_10rfd.md) の U6 | 済み |
| P13 | 事実 | TransformerEncoder には、位置の符号化もマスクも無い。SDPA の経路は `attn_mask` に空を渡し、`use_sdpa = false` の経路は MultiheadAttention の forward に `key_padding_mask` を渡さない。`tf.use_sdpa` の既定は true である | [nn_modules.cpp](../../src/core/base/src/nn_modules.cpp) の 2465〜2466・2538〜2539・2573〜2574・2677 行 | 済み |
| P14 | 過去の判断 | SDPA は ATen の関数で呼ぶ。backend が違うと演算の順が変わり、従来の経路とビット単位では一致しない。`use_sdpa = false` で従来の経路に戻せる。self_attn の登録名とパラメータ名を保ち、既存の checkpoint を読めるようにする | [ADR 0004](../adr/0004-sdpa-attention-via-aten.md)、[RFD0012](done/0012_sdpa_attention_10rfd.md)、[315 のトピック別まとめ](../wiki/concepts/framework/315_nn.md) の 145・164 行 | 済み |
| P15 | 過去の判断 | SDPA の mem-efficient の backward は非決定的で、決定性の設定で扱う | [ADR 0006](../adr/0006-deterministic-algorithms.md) | 済み |
| P16 | 事実 | GAP1D は全部の位置の平均を取る。ClsAppend は、学習する token を並びの先頭に 1 つ足す。ClsExtract は、先頭の位置を取り出す | [nn_modules.cpp](../../src/core/base/src/nn_modules.cpp) の 2846〜2852・2995〜3015・3044〜3051 行 | 済み |
| P17 | 事実 | 空きの要素の token も、注意とまとめに加わる。GAP1D の平均の分母には、空きの token が入る | P13・P16 の出典と同じ行 | 済み |
| P18 | 事実 | attention エントロピーの診断は、すべての token を数え、ln（token の数）で割り、全部の head・query・sample を同じ重みで平均する。token が 2 未満なら NaN を返す。用語集は、n を系列長と定めていた（本書で直した。D22） | [nn_modules.cpp](../../src/core/base/src/nn_modules.cpp) の 2531・2608〜2623 行、[nn_util.cpp](../../src/core/base/src/nn_util.cpp) の 22〜48 行 | 済み |
| P19 | 過去の判断 | attention エントロピーの決め方。capture の無い forward は変えない | [RFD0093](done/0093_attention_entropy_diagnostics_10rfd.md)、[315 のトピック別まとめ](../wiki/concepts/framework/315_nn.md) の 150 行 | 済み |
| P20 | 事実 | libtorch 2.11 の口。MultiheadAttention の forward は `key_padding_mask` と `attn_mask` を受ける。`at::scaled_dot_product_attention` は `attn_mask` を受ける。Embedding の options の `padding_idx` の行は、勾配で更新されない | libtorch 2.11 のヘッダ（`torch/nn/modules/activation.h` の 834・836 行、`ATen/ops/scaled_dot_product_attention.h` の 27 行、`torch/nn/options/embedding.h` の 24〜27 行。2026-12-15 に確認） | 済み |
| P21 | 過去の判断 | stack 軸を持つ入力が branch に届くとき、先頭の module が軸を扱う宣言を持たなければ、構築で WARN を出す | [ADR 0086](../adr/0086-perception-stack-target-keys-always-carry-stack-axis.md)、[設計 130](../design/130_neural_networks.jp.md) の 57 行 | 済み |
| P22 | 過去の判断 | NN の forward は、呼び先を準備してから呼ぶ（準備済みの実行器）。準備済みの実行器も、同じ呼び出し情報を受ける | [ADR 0051](../adr/0051-nn-forward-prepares-concrete-calls-and-purpose-owned-execution.md)、[nn_head.hpp](../../src/core/base/include/anet/nn_head.hpp) の 145〜149 行 | 済み |
| P23 | 事実 | 出荷の設定で TransformerEncoder・GAP1D・ClsAppend・ClsExtract を使う所。どれもマスクを持たない | [Atari.txt](../../apps/runner/config/Atari.txt) の 1202・1215 行、[DropMerge.txt](../../apps/runner/config/DropMerge.txt) の 981・990・997・1009・1035〜1040・1153・1270 行、[ImageCls.txt](../../apps/runner/config/ImageCls.txt) の 434・445・479〜488 行、[nn.txt](../../apps/runner/config/nn.txt) の 210・224・226〜227・268・272 行 | 済み |
| P24 | 守る線 | 現行契約として認識した入力が不正なら止める。構築で分かる違反を実行時へ先送りしない。エラーの文には、対象の識別子、指定値、期待値を入れる | [AGENTS.md](../../AGENTS.md) の「Fail-Fast 原則」（430〜458 行） | 済み |
| P25 | 過去の判断 | 開発者が示した 3 つの仕組み、使う構成、今の組み方で分かっていること、論点の見込み | 開発者の発言（2026-12-15）。§9 の 1 | 済み |
| P26 | 欠け | 空きの token が注意とまとめに加わることの、成績への効き目 | 欠け。前提なしで決めた（マスクは `token_mask_key` を書いた構成でだけ効くので、どの決定の推奨も変わらない） | 済み |
| P27 | 欠け | one-hot の組の、メモリと時間の実測（P2 は計算だけ） | 欠け。分かれ方で決めた（U25） | 済み |
| P28 | 欠け | SDPA にマスクを渡したときの速さ。選ばれる backend は試作で分かった（§3.6） | 欠け。分かれ方で決めた（U25） | 済み |
| P29 | 事実 | CUDA で、番号が表の範囲の外にあると、表引きも one-hot も、その場では例外にならず、あとの呼び出しで「device-side assert」のエラーになる。鍵も値も出ない。CPU では、どちらもその場で止まる | §3.6 | 済み |
| P30 | 事実 | 真偽の意味。SDPA の bool の `attn_mask` は、真が注意に加わる。MultiheadAttention の `key_padding_mask` は、真の位置を外す | §3.6、libtorch 2.11 のヘッダ（`torch/nn/functional/activation.h` の 890〜903 行。2026-12-15 に確認） | 済み |
| P31 | 事実 | 表引きの backward は、CUDA で決定的に動く。anet の `backend.deterministic_algorithms` の既定は true である | §3.6、[init.hpp](../../src/core/base/include/anet/init.hpp) の 46 行、[init.cpp](../../src/core/base/src/init.cpp) の 156 行 | 済み |
| P32 | 事実 | MultiheadAttention の経路では、行の key を全部外すと NaN になる | §3.6 | 済み |
| P33 | 事実 | SDPA の経路では、行の key を全部外すと、その行の出力が 0 になり、勾配も有限である。CPU と CUDA の、使える backend のどれでも同じである | §3.6 | 済み |
| P34 | 欠け | 埋め込みの block が forward のたびに値の範囲を確かめるとき、CUDA で、値を読む同期で増える時間 | 欠け。前提なしで決めた（D4 で、Release の CUDA では値を読まないと決めたので、結果で変わる決定が無くなった） | 済み |
| P35 | 既存部品の働き | 呼び出し情報は、今も branch と block ごとに写しを作って渡している | [nn_impl.cpp](../../src/core/base/src/nn_impl.cpp) の 1153・1418 行 | 対象外 |
| P36 | 事実 | Tensor を受ける `Forward` の宣言と定義は、テストを含めて 58 行、8 ファイルにある（表の下の検索「口」） | 表の下の検索「口」 | 対象外 |
| P37 | 過去の判断 | 汎用の forward に、固有の目的の引数を付けないことを優先した | [ADR 0055](../adr/0055-forward-capture-request-keyed-carries-module-diagnostics.md) | 対象外 |
| P38 | 既存部品の働き | block が受け取るのは Tensor 1 本と呼び出し情報だけで、TensorDict は見えない。1 つの block の定義は、複数の branch から使い回せる | [nn_impl.cpp](../../src/core/base/src/nn_impl.cpp) の 1153〜1154 行、[DropMerge.txt](../../apps/runner/config/DropMerge.txt) の 990〜995 行（定義の例） | 対象外 |
| P39 | 既存部品の働き | branch は、別の branch の出力を読める | [CartPole.txt](../../apps/runner/config/CartPole.txt) の 39〜42 行（例） | 対象外 |
| P40 | 事実 | 登録済みの block は 30 種類である（表の下の検索「登録」）。token ごとに計算するか token を扱うと分かっていて、扱いを宣言できるものが 14、宣言しないものが 16 である（§5.3 の表） | [nn_modules.cpp](../../src/core/base/src/nn_modules.cpp) の 3368〜3416 行 | 対象外 |
| P41 | 事実 | 出荷の設定で、TransformerEncoder を置く structure は 33 行（注釈の行を除く）で、直後の block は、Flatten が 22、ClsExtract が 6、GAP1D が 5 である。1 つの structure に 2 つ以上置くものは無い。どれもマスクを使わない | `apps/runner/config` の追跡しているファイルの `structure` の行を、block の type と突き合わせて数えた（2026-12-15） | 対象外 |
| P42 | 過去の判断 | 似た宣言に stack 軸の `HandlesStackAxis` があり、宣言の無い block には WARN を出して続ける | [ADR 0086](../adr/0086-perception-stack-target-keys-always-carry-stack-axis.md)、[nn_impl.cpp](../../src/core/base/src/nn_impl.cpp) の 1777〜1784 行 | 対象外 |
| P43 | 守る線 | 構築で分かる、明示した要求への非対応は止める。効き目が無くなるか、支えない組み合わせかを部品では判定できない構成は、WARN を Run ごとに対象につき 1 回出す | [AGENTS.md](../../AGENTS.md) の 443・445 行 | 対象外 |
| P44 | 既存部品の働き | ClsAppend のあとの並びは N + 1 で、入力の鍵（長さ N）から作り直したマスクとは合わない | [nn_modules.cpp](../../src/core/base/src/nn_modules.cpp) の 2995〜3015 行 | 対象外 |
| P45 | 既存部品の働き | branch の名前に `/` は使えない | [nn_impl.cpp](../../src/core/base/src/nn_impl.cpp) の 1294〜1296 行 | 対象外 |
| P46 | 既存部品の働き | 空きの位置の出力は、注意から外しても 0 にならない。空きの位置も query として計算され、有効な token の情報と、空きの位置にある値が混じる | [nn_modules.cpp](../../src/core/base/src/nn_modules.cpp) の 2510〜2590 行、D15 | 対象外 |
| P47 | 既存部品の働き | Flatten は、並びを 1 本のベクトルに並べるだけで、どの位置が空きかを、後ろの Linear は知らない | [nn_modules.cpp](../../src/core/base/src/nn_modules.cpp) の 953〜977 行 | 対象外 |
| P48 | 既存部品の働き | branch を組み立てる側は、bind の鍵とその宣言（spec）を知っていて、先頭の block を stack 軸の検査で見ている | [nn_impl.cpp](../../src/core/base/src/nn_impl.cpp) の 1764〜1786 行 | 対象外 |
| P49 | 事実 | 設定にクラス数を書く今の block（`HybridSpatialEmbedder` の `embed.num_classes`）は、宣言と照らさない | [nn_modules.cpp](../../src/core/base/src/nn_modules.cpp) の 2229・2296・3270 行 | 対象外 |
| P50 | 事実 | 今の観測の検査は、`ANET_ENABLE_ASSERT` が有効なビルド（P60）で、Env の Reset のときだけ動く。範囲を見るのは浮動小数の鍵だけで、整数の鍵は見ない | [trainer.cpp](../../src/core/base/src/trainer.cpp) の 584・727 行、[rl.cpp](../../src/core/base/src/rl.cpp) の 224〜275 行 | 対象外 |
| P51 | 過去の判断 | 探索を使う Agent は、Trainer を通らずに、自分で進めた局面でもネットを呼ぶ見込みである | 開発者の発言（2026-12-15）。§9 の 1 の 2 からの読み | 対象外 |
| P52 | 既存部品の働き | 省略できる設定キーは、書かれていなければ、値が無いまま読み手に残る。0 や −1 に別の意味を持たせずに「書いていない」を表せる | [config.hpp](../../src/core/base/include/anet/config.hpp) の 383〜402 行 | 対象外 |
| P53 | 守る線 | 特定の値に別の意味を持たせる設定（0 を「自動」と読むなど）を足さない | [AGENTS.md](../../AGENTS.md) の「設定値の扱い」 | 対象外 |
| P54 | 事実 | 公開実装での、マスクの運び方、まとめ方、扱えない層の扱い | §3.5 | 対象外 |
| P55 | 既存部品の働き | 構築の最後に、0 で埋めた入力で Body を 1 回 forward する。離散の鍵は、宣言の型によらず int64 で、ほかの鍵は宣言の型（uint8 は int64）で作る。形の違反と、`(raw)` の付け忘れは、ここで止まる。離散の鍵の実際の型の違反は、ここでは分からない | [nn_impl.cpp](../../src/core/base/src/nn_impl.cpp) の 2533〜2558 行 | 対象外 |
| P56 | 既存部品の働き | Body の出力は、head へ渡す分の全部の鍵が float32 に変わる。bool のマスクは 1 と 0 になる。Network の出力には、Body の出力が、元の型のまま足される | [nn_impl.cpp](../../src/core/base/src/nn_impl.cpp) の 1871〜1882 行 | 対象外 |
| P57 | 既存部品の働き | Network の設定が引く入力の鍵を、bind と body の出力の対応から集める所が、構築の外に 2 か所ある。合法手マスクを入力から落とすかを決める所と、スキップの方策の Network の入力を決める所である | [agent.cpp](../../src/core/base/src/agent.cpp) の 12〜26 行、[dqn_network_model.cpp](../../src/algo/dqn/src/dqn_network_model.cpp) の 94〜111 行 | 対象外 |
| P58 | 既存部品の働き | block の実効の設定（`GetCurrentConfigData`）は、Network の構造図に出る。Run の設定の記録（`net.body` の JSON）は、Network を作る前の設定の値を出し、spec から決まる値は持たない | [nn_impl.cpp](../../src/core/base/src/nn_impl.cpp) の 1035〜1095・2294〜2299 行、[default_dqn_agent.cpp](../../src/algo/dqn/src/default_dqn_agent.cpp) の 561 行 | 対象外 |
| P59 | 既存部品の働き | 入口の整形は、離散でない鍵のうち、float32 でないもの（bool を含む）を float32 に変える。離散の Vector の鍵で、並びの長さが 1 のものは、one-hot のあと、長さ 1 の軸を落として [B, C] にする | [nn_impl.cpp](../../src/core/base/src/nn_impl.cpp) の 1243〜1259 行 | 対象外 |
| P60 | 事実 | `ANET_ENABLE_ASSERT` は、Debug と RelWithDebInfo のビルドで有効で、Release では無効である | [diag.hpp](../../src/core/base/include/anet/diag.hpp) の 8〜20 行、[CMakeLists.txt](../../CMakeLists.txt) の 78〜80 行 | 対象外 |
| P61 | 事実 | libtorch の MultiheadAttention の `key_padding_mask` は、float32 と float64 でしか動かない。AMP（bf16）の下では例外で止まる。anet の AMP は、学習と行動選択のそれぞれで、設定で有効にできる | §3.6、libtorch 2.11 のヘッダ（`torch/nn/functional/activation.h` の 890〜903 行。2026-12-15 に確認）、[agent.txt](../../apps/runner/config/agent.txt) の 156〜165 行 | 対象外 |
| P62 | 事実 | 決定性のモードで、マスクを渡した注意の backward は、例外を出さず、繰り返しても値が一致する。SDPA の経路（float32 と bf16）と、MultiheadAttention の経路（float32）で、CPU と CUDA とも同じである | §3.6 | 対象外 |
| P63 | 既存部品の働き | Env の観測の宣言では、離散の鍵に実数の型を使えない（Env の構築で止まる）。Agent が足す鍵は、この検査を通らない | [rl.cpp](../../src/core/base/src/rl.cpp) の 194〜216 行、[env.cpp](../../src/core/base/src/env.cpp) の 582 行 | 対象外 |

検索（どれも出力を切らずに引いた。2026-12-15）:

```text
表引き      git grep -n -E "nn::Embedding|torch::embedding|F::embedding|functional::embedding" -- src
マスク      git grep -n -i -E "key_padding_mask|attn_mask" -- src     （当たるのは nn_modules.cpp 2466 行の、空を渡す呼び出しの注記だけ）
名前        git grep -n -E "\"Embedding\"|token_mask|TokenMask|embed\.dim" -- src apps docs/design     （0 行）
口          git grep -n "torch::Tensor Forward(torch::Tensor" -- src     （58 行、8 ファイル）
登録        grep -c 'repo.Register("' src/core/base/src/nn_modules.cpp     （30）
```

## 3. 現状（2026-12-15 に確かめた）

行番号は `ae07746c` の作業ツリーのものである（§2 が挙げる src のファイルに、未コミットの変更は無い）。

### 3.1 離散の鍵の入口

- 離散の鍵は、入口で one-hot の float32 になる（P1）。題材の構成では、one-hot のあとに bias 無しの Linear を置けば、表引きと同じ値になる。−1 の要素は全 0 なので、Linear の出力も 0 のベクトルになる。
- 途中の Tensor は、int64 と float32 の [B, N, C] である（P2）。Linear の重みは [d, C] で、表として見ると転置である。
- `(raw)` を付ければ、整数のまま block へ届く（P5）。ただ、整数を受けて表を引く block が無い（P6）。
- block は、作るときに入力の spec を知らない（P8）。branch を組み立てる側は知っている（P48）。

### 3.2 Transformer と token の block

- TransformerEncoder の 2 つの経路は、どちらもマスクを渡さない（P13）。空きの token にも注意が向き、空きの token の値（0 のベクトルと、要素ごとの数値の特徴）が出力に入る（P17）。
- ClsAppend は、並びを 1 つ伸ばす。ClsExtract は、先頭を取り出す（P16）。
- 出荷の設定は、ViT 風の構成（画像の位置を token にする）で、これらを使う（P23・P41）。空きの token は無い。

### 3.3 forward の口

- block の口は Tensor 1 本で、マスクを並べて渡す場所が無い。呼び出し情報にもマスクの欄は無い（P9）。
- 呼び出し情報は、branch の中の全部の block に同じものが渡る（P10）。準備済みの実行器も同じ情報を受ける（P22）。
- Body の出力の対応は、入口の鍵も head へ渡せる（P11）。

### 3.4 診断

- attention エントロピーは、全 token で計算し、ln（token の数）で割る（P18）。空きの token にマスクを掛けても、診断がそのままだと、空きの数で値が動く。

### 3.5 外の事例

[作業ノート](../../reports/notes/token_mask_and_pooling.md)にまとめた。どれも公開の実装のソースで確かめた（2026-12-15）。要点は次のとおりである。

- **Keras**: マスクを Tensor に付けて運び、次の層へ渡すマスクを層が答える。扱えない層にマスクの付いた入力が来ると、止めずに警告し、マスクを捨てる。平均のまとめは、有効な位置だけの平均を取る。Flatten は、空きの位置の値もそのまま並べる。
- **OpenAI の隠れんぼの環境の方策**: マスクを、注意とまとめの関数の引数で渡す。入口で形を確かめ、違えば止める。平均は、全部が空きの行で 0 のベクトルになる。
- **sentence-transformers**: まとめ方を複数選べ、結果を末尾でつなぐ。全部が空きの行の平均は 0 のベクトルになる。
- **libtorch**（P20）: 注意のマスクを、MultiheadAttention では key ごとの `key_padding_mask` と、query と key の組ごとの `attn_mask` の 2 つで、SDPA では `attn_mask` で受ける。

### 3.6 試作の結果（2026-12-15）

libtorch 2.11、CPU と CUDA（RTX 5090）で、libtorch の関数だけを呼ぶ小さな exe で確かめた。anet のコードは使っていない。

| 確かめたこと | 結果 |
|---|---|
| クラス数以上の番号を、表引きと one-hot に渡す（CPU） | どちらもその場で例外になる。文は「index out of range in self」と「Class values must be smaller than num_classes.」で、鍵も値も出ない |
| 同じ（CUDA） | 関数は戻り、あとの呼び出しで「CUDA error: device-side assert triggered」になる。鍵も値も出ない |
| SDPA で、行の key を全部外す | その行の出力は 0 で、勾配は有限である。CPU と CUDA の、使える backend のどれでも同じである |
| MultiheadAttention で、行の key を全部外す | その行の出力が NaN になる |
| 真偽の意味 | SDPA の bool の `attn_mask` は真が注意に加わる。`key_padding_mask` は真が外れる |
| bool のマスクを渡した SDPA の、既定で選ばれる backend | CUDA では mem_efficient、CPU では flash。速さは測っていない |
| 表引きの backward を 5 回繰り返す（CUDA、決定性のモード） | 勾配が 5 回とも一致する |
| マスクを渡した注意の forward と backward を 8 回繰り返す（決定性のモード。[256, 37, 64]、4 head、全部が空きの行を含む） | SDPA の経路は、float32 と AMP の bf16 の両方で、例外が無く、出力と勾配が 8 回とも一致し、有限である。MultiheadAttention の経路は、float32 では同じで、bf16 では例外になる（`masked_fill` が BFloat16 に無い）。CPU と CUDA で同じである |

## 4. 確定事項と未決表

### 4.1 確定事項

「開発者の選択」は、案を並べて開発者が選んだもの、「帰結」は、合意したゴール・規約・今のコード・ほかの決定から一意に決まり、一覧で示したもの、「細部」は、推奨の既定の一覧を開発者がまとめて選んだものである。

| 番号 | 決定 | 理由 | 決まり方（元の論点） |
|---|---|---|---|
| D1 | 本書は仕組みを作るところまでとする。成績への効き目と、実時間の性能（速さとメモリの比較）は扱わず、受入にも線を置かない | 開発者が範囲を定めた（2026-12-15） | 開発者の選択（U23） |
| D2 | 表の行を引く block `Embedding` を足す。番号の行を返す。−1 の要素は、学習しない 0 のベクトルにし、勾配も 0 にする | ゴールの「今の one-hot の組と同じ値」と、RFD0142 の −1 の決め方（P3）から決まる。学習する専用の行を置く形は、値が合わなくなる | 帰結（U1・U3） |
| D3 | 表の行の数は、`embed.num_classes` を書けばその数、書かなければ鍵の宣言のクラス数にする。書いた数が宣言より小さければ、構築で止める。宣言から決められない所で書いていなければ、構築で止める。判定は §5.1 の表による | 自動の設定と、設定での上書きを両立させる。branch を組み立てる側は宣言を知っている（P48）。「書いていない」はキーの省略だけで表し、0 や −1 を「自動」と読む値も、モードの設定キーも足さない（P52・P53） | 開発者の選択（U2） |
| D4 | 番号の範囲は、`Embedding` の forward で、CPU では毎回、CUDA では `ANET_ENABLE_ASSERT` が有効なビルド（Debug と RelWithDebInfo。P60）だけで確かめ、block・外れた値・期待の範囲を名指す文で止める。Release の CUDA では確かめない。期待の範囲は §5.1 による | Release の CUDA で、forward ごとの同期を足さない。代わりに、Release の CUDA では、表の外の番号は原因の分からないエラー（P29）になり、表の中で宣言の外の番号は止まらない。観測を受け取る側で確かめる形は、探索が自分で進めた局面を通らない（P51）。期待の範囲は、D3 で余りの行を許すので、宣言が分かる所では宣言で決める | 開発者の選択（U4）と帰結 |
| D5 | `Embedding` は、整数の [B, N] か [B, S, N] を受け、末尾に表の次元を足した float32 を返す。ほかの型と rank は止め、宣言が分かる所では、宣言の型を構築で確かめる。鍵は bind の `(raw)` で受ける | `(raw)` は今ある口で、入口の整形にモードを足さずに済む（P5）。stack 軸は、軸を保つ `Linear` と同じ扱いにする（P21） | 細部（U1） |
| D6 | 初期化は、`init.*` を `Linear` と同じに読み、同じ設定・同じ乱数での bias 無しの `Linear` の重みを転置したものと同じ値にする。`weight_norm.*` と NoisyNet の対象にしない | one-hot の組から替えても、初めの値の大きさが変わらない（P7）。spectral normalization と NoisyNet は、使う構成に無い。それらの設定キーは、読まれない設定キーとして、今の検査で構築のときに止まる | 細部（U5） |
| D7 | パラメータの名前は `weight`、形は［行の数, `embed.dim`］とする。組み方を one-hot の組から替えた Run は、前の checkpoint を読めない。変換の道具は作らない | `Linear` の重みは [d, C] で、名前も違う（P7）。組み方の切り替えは新しい Run で行う（§9 の 1） | 細部（U6） |
| D8 | 空きを示す鍵を、branch の設定キー `token_mask_key` に書く。block の設定キー `token_mask_key` で、その block に渡すマスクだけを差し替えられる。どちらも書かなければマスク無しで、既定の鍵は置かない | branch の指定は、1 行で並びを使う block の全部に効き、まとめの block での書き忘れが起きず、block の定義をマスクの鍵ごとに複製せずに済む（P38）。block の指定は、並びを分けずに、層ごとにマスクを変えられる。branch を分ける書き方では、後ろのまとめの block のマスクまで一緒に変わり、ClsAppend のあとでは長さ N の鍵を使えない（P44）。今の出荷の設定に、層ごとに変える構成は無い（P41）が、開発者が使い方として挙げた（§9 の 1 の 7）。既定の鍵は、鍵が無いときに黙ってマスク無しになり、省けるのは 1 行だけである | 開発者の選択（U7・U8） |
| D9 | 鍵の参照元は、bind と同じ規則で決める（入力にあれば入力、無ければ branch の出力。P12）。入力の鍵は、one-hot に広げる前の値を読む。整数なら −1 でない要素、bool なら真の要素を有効とする。実数と、[B, N] でない形は止める | マスクのために `(raw)` を書かずに済み、今の one-hot の組でもマスクを使える。bool の入力も、入口の整形を通ると float32 になる（P59）ので、広げる前に読む | 帰結と細部（U7） |
| D10 | 鍵を引き、マスクを作り、伸ばし、block へ渡すのは、branch を実行する側とする。block へは、forward の呼び出し情報 `NetworkForwardContext` に足す欄で渡す。branch の外と head へは、この欄では渡さない | block の口を変えずに済み（P36）、準備済みの実行器にも届く（P22）。呼び出し情報は、今も block ごとに写しを作っている（P35）。汎用の forward に固有の引数を付けない判断（P37）とも合う | 開発者の選択（U8） |
| D11 | block は、マスクの扱いを `TokenMaskHandling` の 5 つ（宣言しない、読まない、使う、先頭に足す、まとめる）のどれかで答える。既定は「宣言しない」とする。どの block が何を答えるかは §5.3 の表による | 実行する側が、マスクを渡す・伸ばす・終える所と、構築での検査を、この答えだけで決められる。並びの長さを変えない block とまとめる block は、答えを選ぶだけで足せる。先頭に 1 つ足すのと違う形で長さを変える block を足すときは、列挙と実行する側を直す | 開発者の選択（U9） |
| D12 | マスクが生きている間に「宣言しない」block があれば、構築で WARN を 1 回出し、マスクはそのまま次へ渡す | 宣言が無いだけでは、token を混ぜる block かを部品が判定できない（P43 の WARN の側）。stack 軸の宣言と同じ扱いである（P42）。ゴールの「空きの中身が入らない」を保証する範囲は、§5.3 に定める | 開発者の選択（U9） |
| D13 | 構築で、`token_mask_key` の指定を §5.2 の表のとおりに確かめ、止めるか WARN を出す | 未知の鍵と、読まれない上書きは、止める決まりである（P24・P43）。効き目の無い指定は WARN の決まりである（P43） | 帰結（U7・U9・U14） |
| D14 | マスクを使う・先頭に足す・まとめる block へ渡す前に、マスクと入力の形が合うかを確かめ、違えば止める。入力は [B, N, d] だけを受ける | 長さの違うマスクが、broadcast で黙って通るのを防ぐ。長さを変える「宣言しない」block（D12）と、鍵の取り違え（P44）は、ここで止まる。stack 軸の並びは、使う構成に無い | 帰結（U10） |
| D15 | TransformerEncoder は、SDPA の経路へは真が注意に加わる向きで、MultiheadAttention の経路へは真が外れる向きで、マスクを渡す。外すのは key の側だけで、空きの位置の出力の値は決めない。MultiheadAttention の経路は、マスクがあるとき、AMP の下でも float32 で計算する。マスクが無ければ、2 つの経路とも今の呼び出しのままにする | 2 つの経路で真偽の向きが逆である（P30）。MultiheadAttention の経路のマスクは、bf16 では動かない（P61）。マスクが無いときの呼び出しを変えないので、今の Run は変わらない（P14） | 帰結（U11） |
| D16 | 全部が空きの行では、その行の注意の項（射影の bias を含む）を 0 にし、残差の経路だけを通す。2 つの経路で同じにする | MultiheadAttention の経路は NaN になる（P32）。SDPA の経路は、注意の重み付きの和だけが 0 になる（P33）ので、射影の bias が残り、経路で値が分かれる | 帰結（U12） |
| D17 | ClsAppend を通るとき、マスクの先頭に真を 1 つ足す | 足した token は、学習する token で、空きではない。並びとマスクの長さをそろえる（P44） | 帰結（U13） |
| D18 | マスクが届いたとき、GAP1D は有効な token だけの平均を取り（全部が空きの行は 0 のベクトル）、Flatten は空きの位置を 0 で埋めてから平らにし、ClsExtract は先頭が空きの行を 0 のベクトルにする。どれも、そこでマスクを終える。マスクが届かなければ、3 つとも今のままにする | 空きの位置の出力は 0 にならず（P46）、後ろの Linear は空きの位置を知らない（P47）。Flatten は、TransformerEncoder の直後に最も多く置く block である（P41）。ClsExtract は、前に ClsAppend が無い構成では先頭が空きになりえて、そのまま取り出すと空きの中身が出る。ClsAppend のあとでは先頭が必ず有効なので、値は変わらない。別名の block を足す形は、同じ役の block が 2 つになる | 帰結と開発者の選択（U14・U15） |
| D19 | マスクが生きたまま終わる branch は、伸ばしたマスクを、鍵「branch 名/token_mask」で出す。後ろの branch と block の `token_mask_key`、body の出力の対応から指せる。まとめの block は足さない | 平均と先頭の token の両方をつなぐには、伸ばしたマスクが branch の外で要る（P44）。このとき、平均は先頭の token を含む（§5.4）。分けて置いた TransformerEncoder と、将来の head（§9 の 1 の 4）にも使える。`/` は branch の名前に使えないので、ほかの branch の出力とぶつからない（P45） | 開発者の選択（U14・U18） |
| D20 | attention エントロピーは、マスクがあるとき、有効な token だけで計算し、ln（有効な token の数）で割り、有効な query の全部を同じ重みで平均する（有効な token が 2 つ未満の行は除く。§5.6）。公開の関数 `ComputeAttentionEntropy` に、省略できるマスクの引数を足す。マスクが無ければ今のままにする | 空きの数で値が動かないようにする（§3.4）。平均の重みは、マスクが無いときの、全部の head・query・sample を同じ重みで平均する形（P18）を、有効な query に当てたものである。今の呼び出しを変えない（P19） | 帰結と細部（U16） |
| D21 | `token_mask_key` の指定は、Run の設定の記録（`net.body` の JSON）と Network の構造図に出す。表の実際の行の数は、block の実効の設定に入れて、構造図に出す | 省略したときに、何行の表かを確かめられるようにする。設定の記録は、Network を作る前の値しか持たない（P58）ので、行の数は構造図の側に出す | 細部（U19） |
| D22 | 名前は、block が `Embedding`、設定キーが `embed.num_classes`・`embed.dim`・`token_mask_key`、列挙が `TokenMaskHandling`、外へ出す鍵が「branch 名/token_mask」とする。用語集に「空きの要素」「有効な token」「token のマスク」を足し、attention エントロピーの定義を直す | `embed.num_classes` は、同じ意味の今のキー（P49）とそろえる。合法手マスク（`action_mask`）と区別するため、`mask` だけの名前にしない。鍵を指す設定キーの名前は `<もの>_key` とする決まり（[実装のレビュー観点](../quality/impl.md)の「名前の付け方」の 3）で、今の `learner.final_feature_branch_key` と同じ形にする。マスクそのものを置く鍵「branch 名/token_mask」とも見分けられる | 細部（U19）。`_key` は、決まりに合わせてレビューのあとで付けた |
| D23 | [ADR 0111](../adr/0111-token-mask-is-named-by-branch-key-carried-in-forward-context-and-blocks-declare-handling.md) を起こす。D8・D10・D11・D12 の判断を記す | 公開ヘッダに関わり戻しにくい。Tensor に付ける形や引数で渡す形（§3.5）と違う。ほかの形との選択があった（§9 の 2） | 細部（U20） |
| D24 | 足すテストは、NN のテスト（[nn_test.cpp](../../src/core/base/src/nn_test.cpp)）に置き、タグは `[nn][rfd0227]` に、題材のタグを足す。鍵を集める所（P57）のテストだけは、その部品のテストに置く。CUDA を要るテストは、既定のスイートから外す | 今あるテストの置き場とタグの形（`[nn][attention][rfd0093]` など）にそろえる | 細部（U21） |
| D25 | 設計 130、attention エントロピーを説明する設計 030 と 200、nn.txt の注記・見本を直す。設計文書は新設しない | 新しい block と設定キーの追加で、今の節に入る。エントロピーの割る数、平均を取る query、値が成り立たない条件が変わる（D20） | 細部（U24） |
| D26 | 位置の符号化と、項目ごとに点をつける head は、足さない | 非ゴールとして合意した（§1.3） | 開発者の選択（U17・U18） |
| D27 | 実装は、ステージに分けずに 1 回で行う | 使う構成（§1.1）では、埋め込み・マスク・まとめがそろって初めて要る。分けると、実装のレビューと、等価性の確かめ（A11）が 2 回になる | 開発者の選択（U22） |

### 4.2 未決表

| 番号 | 論点 | 扱い |
|---|---|---|
| U25 | 題材の構成での、速さとメモリ（P27・P28） | 確かめ方: 題材の構成で Run を流し、速さかメモリが問題になったら、`Embedding` と one-hot の組の、forward と backward の時間とピークメモリ、TransformerEncoder のマスクの有無の時間を測る。分かれ方: マスクを渡した SDPA が、マスク無しより遅い計算の仕方に落ちていれば、課題にする。`Embedding` が one-hot の組より重ければ、課題にする。どちらでもなければ、ほかの所を調べる |

## 5. 仕様

### 5.1 埋め込みの block（D2〜D7）

type の名前は `Embedding` で、設定キーは次のとおりである。読まれない設定キーは、今の閉じたスキーマの検査で止まる。

| 設定キー | 意味 | 値域 | 既定 |
|---|---|---|---|
| `embed.dim` | 表の次元 | 1 以上の整数 | 無し（必須） |
| `embed.num_classes` | 表の行の数 | 1 以上の整数 | 省略できる（次の表） |
| `init.*` | 初期化 | `Linear` と同じ | `Linear` と同じ |

整数として読めない値は、今の設定の読み取りが止める。値域の外の値は、完全キーと値と期待を入れた文で、構築で止める。

**宣言が分かる所**とは、次の全部を満たす所をいう。block が branch の structure の先頭にある。bind の項が 1 つ以上あり、どの項も 1 つの鍵だけ（`*` の積でない）である。どの鍵も Network の入力である。どの鍵も、離散の鍵としてクラス数を宣言している。

行の数は、次の表に上から当て、最初に当たった行で決める。

| 条件 | 行の数 |
|---|---|
| 書いた数があり、宣言が分かる所で、宣言のクラス数がそれより大きい鍵がある | 構築で止める。文に、block、完全キーと値、鍵とその宣言のクラス数を入れる |
| 書いた数がある | 書いた数。宣言より大きければ、余りの行を持つ |
| 書いた数が無く、宣言が分かる所で、どの鍵のクラス数も同じ | 宣言のクラス数 |
| 書いた数が無い（上の行以外） | 構築で止める。文に、block と、`embed.num_classes` を書くよう求めることを入れる |

入力と出力は、次のとおりである。

- 入力は、整数の rank 2（[B, N]）か rank 3（[B, S, N] など）である。rank だけを見て、軸の意味は問わない。ほかの型と、ほかの rank は止める。`(raw)` の無い離散の鍵は、one-hot の float32 で届くので、型の検査で止まる。文に `(raw)` が要ることを入れる。rank と `(raw)` の付け忘れは、構築の最後の試しの forward（P55）で分かる。
- 宣言が分かる所では、鍵の宣言の型が整数でなければ、構築で止める。文に、block と鍵と宣言の型を入れる。試しの forward では、離散の鍵の実際の型が分からないためである（P55）。
- 出力は、末尾に `embed.dim` を足した float32 で、値は、各要素の番号の行である。−1 の要素は 0 のベクトルで、表への勾配も 0 である。並びの長さが 1 の鍵でも、並びの軸を落とさない（one-hot の組は落とす。P59）。
- 番号の期待の範囲は、宣言が分かる所では、下限が、−1 を宣言した鍵（P1 と同じく、宣言の下限の最小で見る）があれば −1、無ければ 0、上限が、宣言のクラス数の最大 − 1 である。鍵が 2 つ以上で宣言が違うときは、鍵ごとでなく、合わせた範囲で確かめる。宣言が分からない所では、−1〜行の数 − 1 である。
- 範囲は、CPU では forward ごとに確かめ、CUDA では `ANET_ENABLE_ASSERT` が有効なビルド（Debug と RelWithDebInfo）でだけ確かめる（D4）。外れたら止め、文に、block の名前、外れた値、期待の範囲を入れる。CUDA で確かめるときは、最小と最大を 1 回の同期でまとめて読む。
- パラメータは `weight`（［行の数, `embed.dim`］、float32）だけである。初期化の既定（`init.mode` が default）では、`Linear` と同じく、値の幅が行の数の平方根に反比例して小さくなる（983 行なら約 0.03）。要素ごとの数値の特徴と大きさをそろえたいときは、`init.*` で指定する。
- stack 軸を扱う宣言は持たない。

### 5.2 マスクの指定（D8〜D10・D13・D19）

| 設定キー | 意味 | 既定 |
|---|---|---|
| `net.branch.[名前].token_mask_key` | branch の入力の並びの、空きを示す鍵を 1 つ書く | 無し（マスク無し） |
| `net.block.[名前].token_mask_key` | その block に渡すマスクだけを、この鍵のものに差し替える | 無し（branch のマスクのまま） |

スキップの方策など、`net` のほかの接頭辞を持つ Network でも、同じ形で書く。指せる鍵は、Network の入力、branch の出力、branch が外へ出したマスク（「branch 名/token_mask」。§5.5）である。

`token_mask_key` の指定の 1 つずつに、構築で次の表を上から当て、最初に当たった行で扱う。文には、branch の名前、block の指定なら block の名前、完全キーと値を入れる。

| 条件 | 扱い |
|---|---|
| 値が空である | 止める |
| block の指定で、その block の扱い（§5.3）が「使う」「まとめる」のどちらでもない | 止める。その block はマスクを読まない |
| Network の入力にも、branch の名前にも、外へ出したマスクの鍵にも無い | 止める。「branch 名/token_mask」の形で、その branch がマスクを出さないときは、そのことを文に入れる |
| Network の入力の鍵で、宣言の型が、整数でも bool でもない | 止める。文に、鍵と宣言の型を入れる |
| Network の入力の鍵で、宣言の型が整数であり、下限の宣言が無いか、宣言の下限の最小が −1 より大きい | WARN を 1 回出して続ける。空きの −1 が来ると宣言していないので、効き目が無いか、宣言の書き忘れである |
| 上のどれでもない | 続ける |

鍵の参照は、bind と同じに、branch の依存に数える。branch の実行の順、循環の検査、ある branch の出力までだけを計算する部分 forward、入力の鍵が使われていないという WARN の、どれにも含める。自分の出すマスクを自分で指す指定は、循環の検査で止まる。

宣言の型が bool の鍵は、クラス数を宣言していても、上の WARN の行に当たらない。偽で空きを表せるためである。

forward では、指す鍵の Tensor からマスクを作る。入力の鍵は、one-hot に広げる前の値を読む。bind も body の出力の対応も指さず、`token_mask_key` だけが指す入力の鍵は、one-hot に広げない（誰も読まない [B, N, C] を作らないため。P2）。当てはめは、次の表に上から当てる。

| 届いた Tensor | 扱い |
|---|---|
| 形が 2 次元でない | 止める |
| bool | 真の要素を有効とする |
| 整数 | −1 でない要素を有効とする |
| 上のどれでもない（実数など） | 止める |

止めるときの文には、branch の名前、block の指定なら block の名前、完全キーと値、届いた Tensor の型と形を入れる。

branch ごとに、次も確かめる。`token_mask_key` を書いた branch で、そのマスクを受け取る「使う」「まとめる」block が 1 つも無く（block の指定で差し替えたものは、受け取るに数えない）、外へ出すマスクを、どの `token_mask_key` も body の出力の対応も指していなければ、WARN を 1 回出す。文に、branch の名前と完全キーと値を入れる。

### 5.3 block の扱いの宣言（D11・D12・D14・D17）

`NetworkModule` は、マスクの扱いを 1 つ答える。実行する側は、答えに従って次のとおりにする。「届く」は、その block に渡すマスク（差し替えを含む）があることをいう。

| 扱い | 列挙の値 | マスクの扱い | 答える block |
|---|---|---|---|
| 宣言しない（既定） | `kUndeclared` | branch のマスクが生きていれば、構築で WARN を、branch と block の名前の組ごとに 1 回出す。文に、branch と block の名前と、branch の `token_mask_key` の完全キーを入れる。マスクは次へそのまま渡す | ほかの全部（登録済みの 16 種類） |
| 読まない | `kIgnore` | 次へそのまま渡す | `Embedding`、`Linear`、`ReLU`・`GELU`・`SiLU`・`Mish`・`LeakyReLU`・`Tanh`、`LayerNorm`、`Dropout` |
| 使う | `kApply` | 形を確かめて渡す。次へもそのまま渡す | `TransformerEncoder` |
| 先頭に足す | `kPrepend` | 形を確かめ、次へは、先頭に真を 1 つ足して渡す | `ClsAppend` |
| まとめる | `kPool` | 形を確かめて渡す。branch のマスクは、ここで終わる | `GAP1D`、`Flatten`、`ClsExtract` |

- 形の検査は、マスクが届く「使う」「先頭に足す」「まとめる」の block で、forward ごとに行う。入力が 3 次元で、入力の 0 軸と 1 軸の大きさが、マスクの形と同じでなければ止める。文に、branch と block の名前、マスクの鍵、マスクと入力の形を入れる。大きさを比べるだけで、device の値は読まない。
- block の指定で差し替えたマスクは、その block にだけ渡す。あとの block には、branch のマスクを渡す。差し替えたマスクも、branch の入力の並びに対するものとして扱い、その block までに ClsAppend が足した数だけ、先頭に真を足してから渡す。マスクを終える block（まとめる）を通ったあとは、数を 0 から数え直す。
- branch に `token_mask_key` が無くても、block の指定はその block に効く。同じ block の定義を複数の branch や structure の中で使い回すとき（P38）は、使う所の全部に効く。
- マスクは bool の [B, N] で、真が有効な token を表す。

**空きの中身が入らない保証の範囲**: 並びが、まとめの block を通るか、並びのまま body の外へ出るまで（branch をまたぐときも含む）に、次の全部が成り立つ位置の中身は、まとめた値にも、ほかの位置の出力にも入らない。

1. 通る block に、「宣言しない」が無い。
2. 通る「使う」「まとめる」の block の全部に、マスクが届く。
3. その位置が、2 で届いたどのマスクでも空きである。位置は、ClsAppend や token の軸の連結でずれたあとも、同じ token として追う。

block の指定で差し替えて、あるマスクでは空き、別のマスクでは有効になった位置の中身は、有効とした block を通して結果に入りうる。差し替えを書いた構成の意図した結果なので、止めも WARN もしない。

### 5.4 マスクを使う計算（D15・D16・D18）

**TransformerEncoder**

- マスクが届けば、全部の層で、空きの位置を key から外す。SDPA の経路と MultiheadAttention の経路の両方で効かせる。
- 空きの位置の query の出力は計算するが、値は決めない。
- MultiheadAttention の経路は、マスクが届いたときだけ、その注意を float32 で計算する（AMP の外に出す）。SDPA の経路は、AMP の型のまま計算する。
- 有効な token が 1 つも無い行では、その行の注意の項を、射影の bias も含めて 0 にする。残差の経路と FFN は、今のとおり通る。NaN と inf を出さない。
- マスクが届かなければ、今の呼び出しのままである。

**まとめの block**

| block | マスクが届いたとき | 届かないとき |
|---|---|---|
| `GAP1D` | 有効な token だけの平均。有効な token が 1 つも無い行は 0 のベクトル | 今のまま（全部の位置の平均） |
| `Flatten` | 空きの位置を 0 で埋めてから、平らにする | 今のまま |
| `ClsExtract` | 先頭の位置。先頭が空きの行は 0 のベクトル | 今のまま |

ClsAppend のあとで平均を取ると、先頭の token も有効な token として数える（D17 と D18 の帰結）。有効な token が 1 つも無い行では、平均は、先頭の token そのものになる。先頭の token を平均に入れたくなければ、ClsAppend を使わない branch で平均を取る。1 つの encoder から、先頭の token を除いた平均も取る形は、先送りする。要るかは、Run の比較の結果が要るためである。作る条件: 先頭の token を含む平均では足りないと、Run の比較で分かったとき（課題は §1.3 の「学習するまとめ」と同じ）。

### 5.5 外へ出すマスク（D19）

- branch の最後の block を通ったあとも branch のマスクが生きていれば、その時点のマスク（ClsAppend が足した分を含む）を、鍵「branch 名/token_mask」で、branch の出力と並べて置く。structure が空の branch も同じである。
- 後ろの branch と block は、`token_mask_key` にこの鍵を書く。body の出力の対応に書けば、head へ渡せる。head へは、ほかの出力と同じく float32 で届き、真が 1、偽が 0 になる。Network の出力には、真偽のまま出る（P56）。
- 1 つの鍵だけでは空きを示せない並び（番号の鍵を 2 つ、token の軸でつなぐなど）では、番号の鍵を `(raw)` でつなぐだけの branch（structure は空）を作り、その branch の名前を `token_mask_key` に書く。

### 5.6 attention エントロピー（D20）

マスクが届いたとき、各層の値は次のように計算する。届かないときは今のままである。

- 空きの key を、各 query の分布から除く（確率 0）。
- 各 query のエントロピーを、その行の有効な token の数 n の ln で割る。
- 空きの位置の query と、n が 2 未満の行を除き、残った query の全部を、head と sample をまたいで同じ重みで平均する。sample ごとに平均してから平均する形は取らないので、有効な token の多い sample ほど重みが大きい。除いた結果、何も残らなければ NaN を返す。

### 5.7 設定の例

題材の構成（§1.1）を書くと、次のようになる。鍵の名前（`items`・`item_features`）と block・branch の名前は、例のためのものである。`items` は、クラス数 983、下限 −1 と宣言した鍵とする。

```properties
net.block.[ItemEmbed].type = Embedding
net.block.[ItemEmbed].embed.dim = 32        # 行の数は items の宣言から 983 になる

net.branch.[item_emb].bind = items(raw)
net.branch.[item_emb].structure = ItemEmbed

net.branch.[item_tokens].bind = item_emb, item_features
net.branch.[item_tokens].bind_concat_dim = -1
net.branch.[item_tokens].token_mask_key = items
net.branch.[item_tokens].structure = TokenProj > TransEnc > GAP1D
```

先頭の token でまとめるときは、structure を `TokenProj > ClsAppend > TransEnc > ClsExtract` にする。両方を使うときは、並びのまま出して、後ろの branch でまとめる。

```properties
net.branch.[item_tokens].structure = TokenProj > ClsAppend > TransEnc

net.branch.[item_cls].bind = item_tokens
net.branch.[item_cls].structure = ClsExtract

net.branch.[item_mean].bind = item_tokens
net.branch.[item_mean].token_mask_key = item_tokens/token_mask
net.branch.[item_mean].structure = GAP1D
```

1 つの層だけ、別の鍵のマスクにするときは、block に書く。

```properties
net.block.[TransEncB].token_mask_key = items_b
```

### 5.8 増える処理の見積もり

- `Embedding` の出力は [B, N, `embed.dim`] で、B = 1,024、N = 36、`embed.dim` = 32 なら float32 で約 4.7 MB である（計算）。one-hot の組の途中の Tensor（P2 の int64 と float32 の合計で約 435 MB。同時に持つかは測っていない）が無くなる。
- 値の範囲の検査は、CPU では forward ごとに最小と最大を求め、Debug と RelWithDebInfo の CUDA では forward ごとに同期が 1 回増える。Release の CUDA では増えない（D4）。
- マスクの無い構成では、増えるのは、マスクがあるかを見ることだけで、Tensor の演算も同期も増えない。
- マスクのある構成では、マスクを作る比較と、注意の計算に渡すマスクが加わる。AMP の下の MultiheadAttention の経路は、注意が float32 になる分、遅くなる（既定の SDPA の経路は変わらない）。形の検査は大きさを比べるだけで、同期は増えない。速さは測っていない（U25）。

## 6. 実装契約

### 6.1 変えるもの

§5 のとおり。触るのは、NN の基盤（公開ヘッダ nn_head.hpp の `NetworkForwardContext` と `NetworkModule`、nn.hpp の branch の設定、nn_util.hpp の attention エントロピー、nn_impl の設定・構築・実行・構造図、nn_modules の block と登録）、Network が引く鍵を集める 2 か所（P57）、そのテスト、設計文書 130・030・200、nn.txt の注記と見本である。公開ヘッダの草案は §9 の 3 にある。

### 6.2 変えないもの（本当の制約か）

- マスクを使わない構成の振る舞い（出力、乱数を引く順、checkpoint に入るパラメータとバッファの名前、メトリクス。本書で足す WARN も出さない）。本当の制約である。今あるすべての設定がこの構成で、既存の Run を変えない（§9 の 1）。受入 A11 で確かめる。
- bind か body の出力の対応が指す鍵の、NN の入口の one-hot の変換。本当の制約である。下限 −1 の鍵を全 0 にする決め方は RFD0142 の決定で（P3）、既存の設定が使う。one-hot の経路に範囲の検査は足さない。
- TransformerEncoder の self_attn の登録名とパラメータ名。本当の制約である（P14）。マスクは重みを持たない。
- `NetworkModule::Forward` の引数と戻り値の形。本当の制約ではない。マスクを呼び出し情報で運ぶ（D10）ので、変える必要が無い。
- 出荷の Run の設定（`apps/runner/config` の Atari・DropMerge・ImageCls ほか）。本当の制約ではない。マスクを使う構成が無いので、直す行が無い。nn.txt には、注記と見本の block を足す（D25）。見本の block は structure に現れないので、実体化しない。

### 6.3 クラス一覧

> 従えない事情があれば、実装する側が理由を実装計画に書いて変えてよい（質問しない）。ただし、一覧に無い機能グループを新しく立てるときは、作る前に開発者に確かめる。

| 名前 | 区分 | 責務 | 置き場（機能グループ） |
|---|---|---|---|
| EmbeddingModule と EmbeddingModuleFactory | 新規 | 整数の番号で表の行を引く。行の数と番号の範囲を確かめる | NN（nn_modules） |
| TokenMaskHandling | 新規 | block が答えるマスクの扱いを表す | NN（公開ヘッダ nn_head） |
| NetworkForwardContext | 変更 | block へ渡す token のマスクを運ぶ | NN（公開ヘッダ nn_head） |
| NetworkModule | 変更 | マスクの扱いを答える | NN（公開ヘッダ nn_head） |
| NetworkBranchConfig・NetworkConfig | 変更 | branch の `token_mask_key` を保持し、設定の記録に出す | NN（公開ヘッダ nn） |
| NetworkBranch | 変更 | 鍵からマスクを作って structure へ渡し、生きているマスクを branch の出力と並べて置く | NN（nn_impl） |
| NetworkStruct | 変更 | block の扱いに従って、マスクを渡す・伸ばす・終える。形を確かめる | NN（nn_impl） |
| NetworkStructBuilder・ModuleContext | 変更 | block の `token_mask_key` を読む。先頭の block へ、入力の鍵の宣言を渡す | NN（nn_impl） |
| NetworkBodyBuilder・NetworkBody | 変更 | `token_mask_key` の指定を確かめ、参照を branch の依存に数える | NN（nn_impl） |
| Network | 変更 | 構造図に、マスクの参照を出す | NN（nn_impl） |
| TransformerEncoder の block（層と SdpaSelfAttention を含む） | 変更 | 空きの位置を 2 つの経路で key から外す。全部が空きの行を扱う | NN（nn_modules） |
| ClsAppend・ClsExtract・GAP1D・Flatten の block | 変更 | 扱いを答える。GAP1D は空きを除いて平均し、Flatten と ClsExtract は空きを 0 で埋める | NN（nn_modules） |
| Linear・活性化・LayerNorm・Dropout の block | 変更 | 「読まない」と答える | NN（nn_modules） |
| ComputeAttentionEntropy | 変更 | マスクを受けて、空きを除いて計算する | NN（公開ヘッダ nn_util） |
| MakeNetworkObservationSpecs | 変更 | 合法手マスクを入力に残すかの判断に、`token_mask_key` の参照を数える | Agent の共通（agent） |
| NetworkModel（スキップの方策の Network の入力を決める所） | 変更 | 入力に含める鍵に、`token_mask_key` の参照を数える | DQN（dqn_network_model） |

新しい機能グループは立てない。

### 6.4 移行対象

経路の検索は、Git が追跡する `src`・`apps`・`docs/design` に、出力を切らずにかけた（2026-12-15）。

- `NetworkModule` を継ぐ block（検索「block」で 46 行、6 ファイル。本体は nn_modules.cpp と nn_head.hpp で、残りの 4 ファイルはテストの差し替え）: 全部に既定（宣言しない）が当たる。§5.3 の表の block だけ、答えを書く。ほかの block とテストの差し替えは直さない（`token_mask_key` を書く構成に現れない）。
- `NetworkModule::Forward` と準備済みの実行器の呼び出し: 口の形を変えないので、直さない。
- 呼び出し情報を作る所: マスクの欄の既定は「無し」なので、今の作り方のまま通る。直すのは、マスクを渡す branch と structure の実行だけである。
- bind の項から鍵を集める所（検索「鍵集め」）: 構築の中では、実行の順、循環の検査、部分 forward の依存、使われていない入力の WARN、構造図、JSON を直す（設計 130 の 400 行の一覧と同じ所）。構築の外では、[agent.cpp](../../src/core/base/src/agent.cpp) の 12〜26 行と、[dqn_network_model.cpp](../../src/algo/dqn/src/dqn_network_model.cpp) の 94〜111 行を直す。[default_dqn_agent.cpp](../../src/algo/dqn/src/default_dqn_agent.cpp) の 1272〜1285 行は直さない（実数の鍵 `taus` を探す検査で、実数の鍵はマスクに指せない）。
- `NetworkBranch` と `NetworkStructBuilder` を直接作るテスト（nn_test.cpp）と、テスト用の組み立て（[src_testing/nn.cpp](../../src/core/base/src_testing/nn.cpp)）: マスクを書かないので、振る舞いは変わらない。
- attention エントロピーの関数と呼び出し（検索「エントロピー」で 13 行、7 ファイル）: 今の呼び出しは、マスクの引数を省いて通る。nn_modules.cpp の呼び出しは、マスクを渡す形に直す。[testdata/rfd0093](../../src/core/base/testdata/rfd0093/README.md) の測りの道具（profile_run.py とそのテスト、README）は、2 つの関数の名前を profile の範囲の名前として引くので、関数の名前を変えない。直さない。
- 振る舞いが変わる今のテストと設定: 無い。今のテストと設定は、`token_mask_key` を書かない。
- 設計文書: [130](../design/130_neural_networks.jp.md) の §2.2（離散の鍵と `(raw)` と `Embedding`。Release の CUDA で表の外の番号を引いたときのエラーの文と、CPU か Debug のビルドで動かせば block と値が分かること）、§2.4（branch と block の `token_mask_key`）、§4.1 の表（embedding の行と、pooling・token の行の説明）、§6.3（マスクの流れ）、§7.1（構築での検査）、§7.3（マスクがあるときの MultiheadAttention の経路の型）、§7.6（部分 forward の依存と、361 行の attention エントロピーの割る数、平均を取る query、NaN の条件）、§8 の 400 行の一覧。[030](../design/030_user_guide_analysis.jp.md) の §4.10 と [200](../design/200_dqn_agents.jp.md) の §9.9（attention エントロピーの割る数、平均を取る query、値が成り立たない条件。token のマスクがある構成では、有効な token の数で見る）。英訳は、道具で作り直すので、本書の実装では直さない。
- 設定の注記: [nn.txt](../../apps/runner/config/nn.txt) の 41〜57 行のカタログに `Embedding` と `token_mask_key` を書き、見本の block を足す。
- 用語集: 本書の起草で、3 つの語を足し、attention エントロピーの定義を直した（[CONTEXT.md](../../CONTEXT.md)）。実装では直さない。

```text
block           git grep -n -E "public (anet::nn::)?NetworkModule\b" -- 'src/*.cpp' 'src/*.hpp'
エントロピー     git grep -n -E "ComputeAttentionEntropy|MeasureAttentionEntropy" -- src
鍵集め          git grep -n -E "bind_terms|GetBindTerms" -- src     （12 ファイル。うち 6 ファイルは、テストとテスト用の組み立て）
```

### 6.5 ほかの RFD との順序

同じ箇所を触る、まだ片付いていない RFD（その RFD を指す課題に、解決でないものがある RFD。`docs/memo` を `nn_modules.cpp`・`nn_head.hpp`・`NetworkModule`・`NetworkForwardContext`・`TransformerEncoder`・`GAP1D`・`ClsAppend`・`nn_impl`・`nn_util.hpp` で引いた）:

- [RFD0165](0165_nn_head_projection_separation_10rfd.md)（NN の head の最終射影の分離）。公開ヘッダ nn_head.hpp を、本書と別の所で触る。どちらが先でもよい。あとに入れる側は、先に入った側のヘッダに対して書く。
- [RFD0088](0088_nn_adaptive_max_pool_10rfd.md)（暫定。max pooling の block）。登録の並びに block を足す。どちらが先でもよい。後に入る block は、マスクの扱いの既定（宣言しない）を受ける。
- [RFD0135](0135_nn_block_metrics_10rfd.md)（暫定。NN の block ごとの勾配のメトリクス）、[RFD0134](0134_network_lock_audit_10rfd.md)（Network の排他の監査）。本書は、パラメータの名前の決め方と排他の形を変えない。どちらが先でもよい。

RFD の無い課題では、NN の呼び出し情報に残るエピソードの開始の名前を直す課題（§11）が、同じ公開ヘッダの呼び出し情報を触る。本書は、マスクを、1 回の呼び出しで変わらない情報（`NetworkForwardCallInfo`）でなく、branch と block ごとに写しを作る `NetworkForwardContext` の側に置く（P35）ので、その課題が直す欄とは重ならない。どちらが先でもよい。

## 7. 受入

CPU のテストは float32 で、ことわりが無ければ eval で行う。「差の最大」は、要素ごとの差の絶対値の最大をいう。「止まる」は例外で止まることをいう。

| 番号 | 確かめること | 確かめ方 | 決定 |
|---|---|---|---|
| A1 | ビルドとテスト | Debug の全ビルドが通る。`anet-core-base-test` と `anet-algo-dqn-test` の既定のスイートが通る。今あるテストの期待値を変えない | — |
| A2 | 埋め込みと one-hot の組の一致 | 足したテスト（`[nn][rfd0227][embedding]`）が通る。行の数 7、`embed.dim` 4 の `Embedding` と、bias 無しの `Linear`（出力 4）を作り、`Embedding` の `weight` に `Linear` の重みの転置を写す。−1 と 0 と 6 を含む [3, 5] の整数の入力について、(a) `Embedding` の出力と、同じ入力を P1 の入口と同じ規則で one-hot にして `Linear` に通した出力が、`torch::equal` で一致する。(b) 要素ごとに違う係数を掛けた和を backward した勾配が、`Embedding` の `weight` と `Linear` の重みの転置で一致する。(c) −1 の要素の出力は 0 のベクトルである。(d) [2, 3, 5] の入力で、出力の形が [2, 3, 5, 4] で、(a) と同じに一致する | D2・D5・D7 |
| A3 | 行の数 | 同じテストで、離散の鍵を入力に持つ Network を設定から作る。(a) クラス数 7 の宣言で `embed.num_classes` を省くと、`weight` が 7 行になる。(b) 9 と書くと 9 行になる。(c) 5 と書くと止まり、文に鍵の名前・5・7 を含む。(d) クラス数 7 の鍵を 2 つつないだ bind で、省くと 7 行になる。(e) クラス数 7 と 9 の鍵をつないだ bind で、省くと止まり、9 と書くと 9 行、8 と書くと止まる。(f) `Embedding` を structure の 2 番目に置いた構成と、branch の出力を bind する構成で、省くと止まり、書くと通る。(g) `embed.dim` を省く、`embed.dim` を 0、`embed.num_classes` を 0、`weight_norm.mode` を書く、のそれぞれで止まる | D3・D6 |
| A4 | 番号と入力の検査 | 同じテストで（CPU）、(a) クラス数 7、下限 −1 の鍵で、7 と −2 のそれぞれが forward で止まり、文に block の名前と外れた値と期待の範囲（−1〜6）を含む。−1 と 6 は通る。(b) 下限を宣言しない鍵で、−1 が止まる。(c) 行の数を 9 と書いた構成で、7 が止まる。(d) 宣言が分からない所（branch の出力を受ける）で、行の数 9 のとき、−1 と 8 が通り、9 が止まる。クラス数 7 と 9 の鍵をつないだ bind で、行の数を 9 と書くと、どちらの鍵の 8 も通り、9 が止まる。(e) `(raw)` の無い離散の鍵と、実数の鍵と、rank 4 の整数の入力と、クラス数を宣言した bool の型の鍵が、構築で止まる。`(raw)` の無いときの文は `(raw)` を含む。CUDA を要るテスト（タグに `[.cuda]` を付け、既定のスイートから外す）で、Debug のビルドで動かしたとき、(a) の 7 が、同じ文で止まる。Release の CUDA で表の外の番号を引く場合は、そのプロセスの CUDA が使えなくなるので、受入では確かめない | D4・D5 |
| A5 | 空きの中身による不変性 | 足したテスト（`[nn][rfd0227][token_mask][transformer]`）が通る。d_model 8、nhead 2、num_layers 2 の `TransformerEncoder` を、`tf.use_sdpa` を true と false、`tf.norm_first` を true と false の 4 通りで作り、`token_mask_key` 付きの branch に置く。[2, 6] のマスクで、行 0 は位置 0〜3、行 1 は位置 0〜1 を有効にする。(a) 空きの位置の入力を別の乱数に替えても、有効な位置の出力の差の最大が 1e-6 以下である。マスクを渡さない同じ構成では、差の最大が 1e-3 より大きい。(b) 全部真のマスクを渡した出力と、マスクを渡さない出力の差の最大が 1e-6 以下である。(c) 同じ重みで、2 つの経路の有効な位置の出力の差の最大が 1e-5 以下である | D8・D10・D15 |
| A6 | 全部が空きの行 | 同じテストで、行 1 のマスクを全部偽にし、全部の層の注意の射影の bias を 0 でない値にする。両方の経路で、(a) 出力と、出力の和を backward した勾配に、NaN と inf が無い。(b) 行 1 の出力が、同じ重みから全部の層の注意の射影（`out_proj`）の重みと bias を 0 にした encoder の、マスクを渡さない行 1 の出力と、差の最大 1e-6 以下で一致する | D16 |
| A7 | まとめた値の不変性 | 足したテスト（`[nn][rfd0227][token_mask][pooling]`）が通る。`token_mask_key` 付きの branch で、structure を `ClsAppend > TransEnc > ClsExtract`、`TransEnc > GAP1D`、`TransEnc > Flatten` の 3 つにし、それぞれ両方の経路について、(a) 空きの位置の入力を替えても、出力の差の最大が 1e-6 以下である。(b) 有効な位置の入力を替えると、出力の差の最大が 1e-3 より大きい。(c) 全部が空きの行の出力に NaN が無い | D12・D17・D18 |
| A8 | まとめの値 | 同じテストで、`token_mask_key` 付きの branch に [2, 4, 3] の入力を渡す。行 0 は位置 0〜2 を有効、行 1 は全部空きにする。(a) `GAP1D` の行 0 が、有効な位置だけを手で平均した値と、差の最大 1e-6 以下で一致し、行 1 が 0 のベクトルである。(b) `Flatten` の出力が、空きの位置を 0 にした入力を平らにしたものと `torch::equal` で一致する。(c) `token_mask_key` の無い branch の `GAP1D` と `Flatten` の出力が、全部の位置の平均、そのまま平らにした値と `torch::equal` で一致する。(d) `ClsAppend > GAP1D` の行 1 が、先頭の token と差の最大 1e-6 以下で一致する。(e) `ClsExtract` だけの branch の行 0 が、先頭の位置の値と `torch::equal` で一致し、行 1 が 0 のベクトルである | D17・D18 |
| A9 | 指定の検査 | 足したテスト（`[nn][rfd0227][token_mask]`）で、次が構築で止まり、文に branch の名前と `token_mask_key` の完全キーを含む。(a) 未知の鍵。(b) 空の値。(c) マスクを出さない branch の「branch 名/token_mask」。(d) `Linear`・`ClsAppend`・`Conv1d` の block の `token_mask_key`（それぞれ）。(e) 自分の「branch 名/token_mask」（循環の検査の文でよい）。(f) 実数の鍵、3 次元の整数の鍵（それぞれ）。次は構築が通り、WARN が 1 回だけ出る。(g) 下限を宣言しない整数の鍵と、下限 0 を宣言した整数の鍵（それぞれ）。(h) マスクが生きている間に「宣言しない」block（軸を入れ替える `Permute` の、同じ定義を 2 つ続けて、並びを元へ戻す）がある構成。後ろの `TransformerEncoder` に A5 の (a) が成り立つ。(i) `Linear` だけの branch に `token_mask_key` を書き、外へ出すマスクを誰も指さない。次は WARN が出ない。(j) (i) の外へ出すマスクを、後ろの branch が指す。(k) `GAP1D` のあとに「宣言しない」`Reshape` がある。(l) クラス数を宣言した bool の鍵を指す。(m) 下限 −5 を宣言した、離散でない整数の鍵を指す | D9・D11・D12・D13 |
| A10 | 形の検査 | 同じテストで、次が構築で止まり、文に block の名前と 2 つの形を含む。(a) ClsAppend を通した branch の出力を、入力の鍵（長さ N）のマスクで、次の branch の `TransformerEncoder` に通す。(b) `TransformerEncoder` の代わりに `GAP1D`・`Flatten`・`ClsAppend` を置く（それぞれ）。(c) [B, S, N, d] の入力を `Flatten` に通す | D14 |
| A11 | 等価性 | (a) マスクを使わない出荷の 4 環境で、変更の前後の scalar と trace の全レコードが一致する。比べ方は [RFD0142](0142_agent_prev_action_obs_10rfd.md) の「等価性の比べ方」（同書 809〜816 行）に、そのまま従う。環境（LunarLander・GridMaze・DropMerge・Atari の `E1.game=qbert`）、起動時の `backend.$=backend.@deterministic` と実効値の確かめ、learn の step 1,000 までの長さと、件数の条件を満たさないときに step 10,000 まで伸ばして取り直す規則、`src/core/base/testdata/rfd0097/compare_metrics.py` の `exact_match`、付けないオプション（`--allow-lives-values`・`--allow-migrated-edges`）を含む。除くのは `90_perf/`・`91_resource/`・`92_resource/` で始まる tag だけで、どれも実時間と資源の計測で Run ごとに変わる。seed は各環境の出荷の設定の値で、各環境 1 本ずつ比べる。変更の前の exe は、本書の実装を始める時点のコミットから作る。(b) 足したテスト（`[nn][rfd0227][token_mask]`）で、`Linear`・`TransformerEncoder`・`ClsAppend`・`GAP1D` を含み、`token_mask_key` を書かない Network の、パラメータとバッファの名前の一覧が、テストに書いた、変更の前の一覧と一致する。(c) (a) の 4 環境の、変更の後の Run のログ（Run のディレクトリの `<Run 名>.log`）を `token_mask_key` で検索して 0 行である（本書で足す WARN の文は、どれもこの名前を含む。§5.2・§5.3） | D10・D15・D18・D20 |
| A12 | 差し替えと外へ出すマスク | 同じテストで確かめる。2 つの構成を比べるときは、対応する block の重みを写してそろえる。(a) structure `TransEncA > TransEncB` の branch に `token_mask_key = m1`、`TransEncB` に `token_mask_key = m2` を書いた出力が、A だけの branch（m1）と B だけの branch（m2）を 2 本つないだ出力と `torch::equal` で一致し、そのあとの `GAP1D` は m1 で平均する。(b) `ClsAppend > TransEncB` で、`TransEncB` に長さ N の m2 を書いても止まらず、先頭が有効で残りが m2 のマスクを外へ出した branch から指した結果と一致する。(c) §5.7 の両方を使う構成で、`item_cls` が、1 本の branch `TokenProj > ClsAppend > TransEnc > ClsExtract` の出力と一致し、`item_mean` が、有効な位置と先頭の token の平均を手で計算した値と、差の最大 1e-6 以下で一致する。(d) body の出力の対応に「branch 名/token_mask」を書くと、head に、1 と 0 の float32 の [B, N + 1] が届き、先頭が 1、残りが、元の鍵が −1 でない位置で 1、−1 の位置で 0 である。(e) マスクの元になる branch を、名前の順であとに来る名前にしても、正しい順に実行される。ある branch の出力までの部分 forward が、マスクの元になる branch も計算する。(f) `token_mask_key` だけが指す入力の鍵に、使われていないという WARN が出ない。その鍵が離散でも、部分 forward の結果に、one-hot に広げない整数のまま入る。(g) 準備済みの実行器（NoisyNet の `Linear` を含む Network）でも、A5 の (a) が成り立つ。(h) 長さ 3 の並びで、(a) の structure のあとに `GAP1D` を置き、m1 は位置 0 だけ、m2 は位置 0 と 1 を有効にする。どちらでも空きの位置 2 の入力を替えても、出力の差の最大が 1e-6 以下で、m2 だけで有効な位置 1 の入力を替えると、出力の差の最大が 1e-3 より大きい | D8・D10・D12・D19 |
| A13 | 初期化 | 足したテスト（`[nn][rfd0227][embedding]`）で、`init.mode` を省いた場合と、default・xavier・he・orthogonal・constant・trunc_normal・variance_scaling のそれぞれで、乱数の種をそろえて作った `Embedding`（行の数 37、`embed.dim` 8）の `weight` が、bias 無しの `Linear`（入力 37、出力 8）の重みの転置と `torch::equal` で一致する | D6 |
| A14 | attention エントロピー | 足したテスト（`[nn][rfd0227][attention]`）が通る。`ComputeAttentionEntropy` に、(a) 有効な数が 2 の行と 4 の行を持つマスクを渡すと、有効な key と query だけで計算し、ln（有効な数）で割り、有効な query の全部を同じ重みで平均した、手で計算した値と、差の最大 1e-6 以下で一致する。入力は、行ごとに平均してから平均した値が、この値と 1e-3 より大きく違うものを使う。(b) 全部真のマスクの値と、マスクを渡さない値の差が 1e-6 以下である。(c) 有効な数が 1 の行は平均から除かれ、全部の行がそうなら NaN を返す。(d) `token_mask_key` 付きの branch の `TransformerEncoder` の capture の値が、空きの位置の入力を替えても、差 1e-6 以下で変わらない | D20 |
| A15 | 決定性（CUDA） | 足したテスト（`[nn][rfd0227][.cuda]`。既定のスイートから外す）が、CUDA のある環境で通る。決定性の設定を有効にし、`Embedding` と `token_mask_key` 付きの `TransformerEncoder` を含む小さな Network を、同じ seed・同じ入力で 2 回、それぞれパラメータの更新を 10 回行うと、重みが `torch::equal` で一致する。`tf.use_sdpa` の true と false、AMP の無しと bf16 の、4 通りで確かめる。入力は全部が空きの行を含み、どれも例外が無く、重みに NaN と inf が無い。CUDA が無い環境では飛ばす | D2・D15・D16・D24 |
| A16 | 鍵を集める所と記録 | (a) `MakeNetworkObservationSpecs` に、合法手マスクを `token_mask_key` だけで指す設定を渡すと、その鍵が残る。どこからも指さない設定では、今と同じに外れる。(b) スキップの方策の Network で、`token_mask_key` だけが指す鍵が、その Network の入力に入り、構築が通る。(c) 設定の記録の JSON の、branch の項に `token_mask_key` の値が入る。書かない branch には、この項が無い。block の `token_mask_key` の値は、その block の項に入る。(d) 構造図の、`Embedding` の block に実際の行の数が出て、マスクの参照の線が出る | D21・D24 |
| A17 | 文書と設定の注記 | (a) ``git grep -n -F '`Embedding`' -- docs/design/130_neural_networks.jp.md``（逆引用符を含めて引く。`CosineEmbedding` などには当たらない）が、§4.1 の表の embedding の行を含めて 1 行以上当たる（今は 0 行）。(b) `git grep -n -F "token_mask_key" -- docs/design/130_neural_networks.jp.md apps/runner/config/nn.txt` が、2 つのファイルのそれぞれで 1 行以上当たる（今は、どちらも 0 行）。(c) `git grep -n -F "device-side assert" -- docs/design/130_neural_networks.jp.md` が 1 行以上当たる（今は 0 行）。(d) `git grep -c -F "有効な token" -- docs/design/030_user_guide_analysis.jp.md docs/design/130_neural_networks.jp.md docs/design/200_dqn_agents.jp.md` が、3 つのファイルの全部で 1 以上を返す（今は、どれも当たらない） | D25 |

## 8. issue の対応表

| issue | 題 | area | 根拠の位置 | 直す | 受入 |
|---|---|---|---|---|---|
| [issue-20261215-e10f31](../management/issues/issue-20261215-e10f31.md) | 整数の番号で表の行を引く埋め込みの block が無く、離散の観測を毎回 one-hot に広げて Linear にかける | 315_nn | nn_impl.cpp 1168〜1219 行、nn_impl.hpp 294〜296 行、nn_modules.cpp 603〜627・3397〜3400 行、設計 130 の 59・109・154 行 | D2〜D7・D21・D22・D24・D25 | A1〜A4・A11・A13・A15〜A17 |
| [issue-20261215-e658dc](../management/issues/issue-20261215-e658dc.md) | TransformerEncoder が空きの token を外すマスクを受け取れず、空きの token も注意に加わる | 315_nn | nn_modules.cpp 2465〜2466・2531・2538〜2539・2573〜2574・2608〜2623・2995〜3015 行、nn_head.hpp 107〜138・152〜172 行、nn_impl.cpp 1131〜1160 行、nn_util.cpp 22〜48 行 | D8〜D17・D20〜D25 | A1・A5〜A7・A9〜A12・A14〜A17 |
| [issue-20261215-18de18](../management/issues/issue-20261215-18de18.md) | token の並びを 1 つのベクトルにまとめる block（GAP1D・ClsExtract）が、空きの token を除けない | 315_nn | nn_modules.cpp 953〜977・2846〜2852・3044〜3051 行 | D11・D18・D19・D22・D24・D25 | A1・A7〜A9・A11・A12・A17 |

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

グリルの中の発言（2026-12-15）:

6. 仕組みを作るところまでで、効果や実時間性能はゴール対象外。
7. 複数の TransformerEncoder が 1 つのネットワークにあり、別のマスクを使いたくなったら、層ごとに鍵を変えられるようにしたい。実際に使うのは block 単位なのに、branch にも設定を置く利点は何か。既定の鍵は置かず、明示の指定が無ければマスク無し、のほうが単純でよいのではないか。
8. 表の行の数は、設定での上書きと、宣言による自動の設定を両立させたい。設定していなければ宣言に従い、設定したらそちらを優先する。

### 2. 退けた形

- **表の大きさ（D3）**: 宣言だけで決める形（先頭でない所で使えず、余りの行も持てない）。設定に必ず書き、宣言と照らす形（宣言と同じ数を、設定にもう一度書く）。
- **−1 の扱い（D2）**: −1 に学習する専用の行を置く形。空きを「空きという状態」として学べるが、RFD0142 が退けた「未行動専用のクラスを増やす形」と同じ向きで（P3）、one-hot の組とも値が合わなくなる。マスクで空きを外すなら、空きの token の値は注意とまとめに入らない。
- **範囲の検査（D4）**: forward で毎回確かめる形（Release の CUDA でも止まるが、forward ごとに同期が増える）。観測を受け取る側で確かめる形（探索の局面と直接の呼び出しを通らず、今の Run の step にも検査が加わる）。
- **マスクの運び方（D8・D10）**: (a) block の口を、Tensor とマスクの組にする形。全部の block の口が変わる（P36）。(b) Tensor の特徴にマスクを混ぜる形。取り違えが黙って通る。(c) 0 のベクトルを空きとみなす形。本物の 0 の token と区別できない。(d) block の設定だけに鍵を書く形。まとめの block での書き忘れが、黙って今の平均になり、別の鍵を使う分だけ定義の複製が要る。(e) 既定の鍵を置く形。鍵が無いときに黙ってマスク無しになる。(f) branch の指定だけにして、block の差し替えを無くす形（別モデルの検討の案）。仕組みと受入は減り、あとから足しても今の設定は壊れないが、層ごとに変えるには branch を分けることになる。(g) 差し替えたマスクを、ClsAppend のあとで自動で伸ばさない形。伸ばす規則が無くなるが、ClsAppend のあとの層で別の鍵を使えない。
- **扱いの宣言（D11・D12）**: 宣言の無い block で止める形。token を混ぜない block でも、宣言を書くまで使えない。宣言の無い block でマスクを捨てる形（Keras）。後ろの TransformerEncoder に空きが戻る。branch の側に、扱える type の一覧を持つ形。block を足すたびに一覧を直す。block が、次へ渡すマスクも自分で作って返す形（Keras）。長さを変える block が block だけで閉じるが、マスクがどこまで届くかが forward するまで分からず、構築での検査（D13）ができない。今、長さを変えてマスクを続ける block は ClsAppend だけである。
- **全部が空きの行（D16）**: その行だけ全部の key を見る形。計算は単純だが、空きの token の値が出力に入る。
- **まとめ（D18・D19）**: 空きを除く平均の別の block を足す形。同じ役の block が 2 つになる。平均と先頭の token を 1 つでまとめる block を足す形。伸びたマスクが外から見えない問題が、まとめ以外に残る。Flatten で空きの中身をそのまま並べる形（Keras）。ClsExtract の計算を変えず、前に ClsAppend が無い構成に WARN を出す形。空きの中身が出る構成が残り、ゴールを満たさない。
- **実装の分け目（D27）**: 埋め込みの block を先に作り、マスク・まとめ・診断を後に作る形。公開ヘッダを変えずに先に使い始められるが、レビューと等価性の確かめが 2 回になる。

### 3. 公開ヘッダの草案

名前空間は `anet::nn`（nn_util.hpp は `anet`）。コメントは要点だけを書く。

nn_head.hpp:

```cpp
/// block が、届いた token のマスクをどう扱うか。
enum class TokenMaskHandling {
    kUndeclared, ///< 宣言しない。token を混ぜるかは分からない。
    kIgnore,     ///< token ごとに計算し、マスクを読まない。
    kApply,      ///< マスクを読んで計算する。token の数は変えない。
    kPrepend,    ///< 並びの先頭に、有効な token を 1 つ足す。
    kPool,       ///< マスクを読んで、並びを 1 つのベクトルにまとめる。
};

class NetworkForwardContext {
public:
    /// 有効な token が真の、bool の [B,N]。マスクが届かない block では未定義。
    const torch::Tensor& GetTokenMask() const;
    NetworkForwardContext WithTokenMask(torch::Tensor mask) const;
    // ほかの口は変えない。
};

class NetworkModule {
public:
    virtual TokenMaskHandling GetTokenMaskHandling() const { return TokenMaskHandling::kUndeclared; }
    // ほかの口は変えない。
};
```

`TokenMaskHandling` は block が構築の後に変えない答え、`GetTokenMask` は forward 1 回ごとの値である。「使う」「まとめる」と答えた block だけが、`GetTokenMask` を読む。

nn.hpp:

```cpp
struct NetworkBranchConfig {
    std::optional<std::string> token_mask_key; ///< 空きの token を示すキー。書かなければマスクを使わない。
    // ほかの欄は変えない。
};
```

nn_util.hpp:

```cpp
/// token_mask は有効な token が真の [B,n]。未定義なら全部の token で計算する。
torch::Tensor ComputeAttentionEntropy(const torch::Tensor& input, const torch::Tensor& qk_weight,
    const torch::Tensor& qk_bias, int64_t num_heads, const torch::Tensor& token_mask = {});
```

### 4. 暫定の未決表の行き先

| 行き先 | 番号 |
|---|---|
| 確定事項 | U1（D2・D5）、U2（D3）、U3（D2）、U4（D4）、U5（D6）、U6（D7）、U7（D8・D9・D13）、U8（D8・D10）、U9（D11〜D13）、U10（D14）、U11（D15）、U12（D16）、U13（D17）、U14（D18・D19）、U15（D18）、U16（D20）、U17・U18（D26）、U19（D21・D22）、U20（D23）、U21（D24）、U22（D27）、U23（D1）、U24（D25） |
| 足した | U25（P27・P28 の分かれ方） |

## 10. 用語

用語集（[CONTEXT.md](../../CONTEXT.md)）に足した語は、「空きの要素」「有効な token」「token のマスク」の 3 つである。定義は用語集に置き、ここには写さない。今の語では言い換えられない。「未行動」は直前の行動だけの語で、「合法手マスク」は行動の軸のマスクである。

設定キー `embed.num_classes` の `num_classes` は、`TensorSpec` の `num_classes`（離散の鍵のクラス数）と同じ意味である。用語集の `class_names`（画像分類のクラス名の対応。`classes` を避ける語に挙げる）とは別で、クラス名を表さない。

## 11. 関連

- 課題 [issue-20261215-e10f31](../management/issues/issue-20261215-e10f31.md)・[issue-20261215-e658dc](../management/issues/issue-20261215-e658dc.md)・[issue-20261215-18de18](../management/issues/issue-20261215-18de18.md)、[issue-20261124-f9f964](../management/issues/issue-20261124-f9f964.md)（NN の呼び出し情報に残るエピソードの開始の名前。§6.5）
- 範囲の外に置いたものの課題 [issue-20261215-9e3ba1](../management/issues/issue-20261215-9e3ba1.md)（位置の符号化）・[issue-20261215-550c5a](../management/issues/issue-20261215-550c5a.md)（項目ごとに点をつける head）・[issue-20261215-bcc177](../management/issues/issue-20261215-bcc177.md)（まとめ方の追加）・[issue-20261215-6da261](../management/issues/issue-20261215-6da261.md)（成績の比較）
- 設計 [130 ニューラルネットワーク](../design/130_neural_networks.jp.md) §2.2・§2.4・§4.1・§6.3・§7・§8
- ADR [0111](../adr/0111-token-mask-is-named-by-branch-key-carried-in-forward-context-and-blocks-declare-handling.md)（本書で起こした）、[0004](../adr/0004-sdpa-attention-via-aten.md)・[0006](../adr/0006-deterministic-algorithms.md)・[0031](../adr/0031-plasticity-metrics-out-of-band-partial-forward.md)・[0051](../adr/0051-nn-forward-prepares-concrete-calls-and-purpose-owned-execution.md)・[0055](../adr/0055-forward-capture-request-keyed-carries-module-diagnostics.md)・[0086](../adr/0086-perception-stack-target-keys-always-carry-stack-axis.md)
- [RFD0012](done/0012_sdpa_attention_10rfd.md)、[RFD0093](done/0093_attention_entropy_diagnostics_10rfd.md)、[RFD0142](0142_agent_prev_action_obs_10rfd.md)（−1 の扱いと等価性の比べ方）、[RFD0161](0161_observation_pipeline_10rfd.md)、[RFD0214](0214_core_tools_viewer_audit_fixes_10rfd.md)
- [作業ノート: 系列の空きを表すマスクの運び方と、まとめ方の事例](../../reports/notes/token_mask_and_pooling.md)
- トピック別まとめ [315 ニューラルネットワーク](../wiki/concepts/framework/315_nn.md)
