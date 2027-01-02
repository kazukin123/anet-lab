# RFD0211: NN と設定の部品・Env 個別の、挙動を変えない整理と、道具のテストの追加（Network の走査、SN の式、重みの写し、ProfiledValue の有無、報酬の変換と clip、DropMerge の Step と統計、BTR 変換・Optuna・Viewer のテスト）

> 2026-11-30 起票（暫定）。質疑を省いた。確定した決定は持たず、AI が置いた既定と決めきれない点を §4 の未決表に置いた。§5〜§7 は §4 の暫定の既定を前提に書き、前提にした行の番号を名指す。
> 起点: 2026-11-30 の会話。開発者は、SIL（RFD0201）のあとに別の枠へ渡す実装待ちの RFD を用意したいと述べ、続けて、確かめる余裕が無いので、質問の要らない、危うさの小さいリファクタリングを先にしたいと述べた（§9）。AI が、未着手で RFD を持たない課題から、挙動を変えずに直せて判断の残らないものを選び、置き場ごとに 3 本（RFD0210 は Runner・メトリクスの宣言・Env の基盤、本 RFD、RFD0212 は DQN の Actor・Learner・Replay・RND）に分けた。
> 課題: 10 件（§8 の対応表）。
> 2026-11-30 改訂。入口レビューを受け、行動方式別の入力、設定の接頭辞、LunarLander の所有方法、Viewer の Reload、性能の測定区間を受入に明記した。
> 2026-12-01 改訂。§6.3 に BtrToMetricsTest、§6.6 に特性テストの記録支援・基準値・再現手順を追記した。名前を引く順とコピー失敗時の検証、特性テストの参照先、Atari 比較の実効設定を明記した。
> 2026-12-01 改訂。即時コピーの対象、Atari の速度測定で確認する実効キー、設計文書の翻訳元の確認と翻訳待ちの記録を明記した。

## 1. 目的と問題

### 1.1 問題

NN・設定・Env 個別・道具に、方針まで課題に書かれた整理とテストの穴が 10 件たまっている。4 種類に分かれる。

- **NN の部品の写し（3 件）。** Network の branch・block・module をたどる入れ子が 6 か所に写され、null の検査が場所ごとに違う（[issue-20261111-a5370c](../management/issues/issue-20261111-a5370c.md)）。spectral norm（SN）の行列化・実効の分母・無効の判定・単位化が 3〜5 か所ずつ写されている（[issue-20261111-c5c9a7](../management/issues/issue-20261111-c5c9a7.md)）。`CopyTo` と `SoftCopyTo` が parameter と buffer を名前で対にする処理を別々に持つ（[issue-20261111-7c926a](../management/issues/issue-20261111-7c926a.md)）。
- **設定と変換の写し（2 件）。** 「ProfiledValue の設定キー自体か配下が書かれているか」の判定が DefaultDQN の設定の中に 3 通りの書き方である（[issue-20261123-55c396](../management/issues/issue-20261123-55c396.md)）。clip と範囲の外の割合を測る数行が 4 か所、報酬の変換の式が 2 回ずつ書かれている（[issue-20261111-5f695d](../management/issues/issue-20261111-5f695d.md)）。
- **DropMerge の Env の作り（2 件）。** `DropMergeEnv::Step` が 267 行で、行動の解釈・DROP の位置・果物の走査・盤面の受け渡しにも写しがある（[issue-20261111-269a9f](../management/issues/issue-20261111-269a9f.md)）。エピソード統計を 1 つ足すと 5 か所を直す（[issue-20261111-c68178](../management/issues/issue-20261111-c68178.md)）。
- **道具のテストの穴（3 件）。** BTR の結果の変換（[issue-20261128-c7d223](../management/issues/issue-20261128-c7d223.md)）、Optuna の複数 seed の途中失敗（[issue-20261128-f0f3b8](../management/issues/issue-20261128-f0f3b8.md)）、Viewer の容量を超えたときの解放・Copy Name の代わりの経路・分割した数列の復号（[issue-20261125-fd5a4a](../management/issues/issue-20261125-fd5a4a.md)）を通すテストが無い。

### 1.2 ゴール

- G1. 題材の課題 10 件の対応方針の直しが済む。対応方針が「別に決める」「測ってから決める」とした点は本 RFD で扱わず、起票の候補に残す（U16）。
- G2. 挙動を変えない。正しい設定の Run で、時間と資源を除く全 scalar、設定の記録、ログ・WARN・ERROR の文言と順と回数、乱数の消費の順、checkpoint の形式、Env の aux の鍵・形・型・値、演算の順と回数を保つ。外から見える違いは、`shared_ptr` で持たない `LunarLanderEnv` の Reset と Step が止まらなくなることだけである（今は `bad_weak_ptr` で止まる。出荷のコードとテストにその使い方は無い。§3.6）。
- G3. 道具の 3 件は、テストを足すだけで、道具の本体を変えない。

### 1.3 非ゴール（退けた案と、本当の制約か）

| 退けた案 | 理由 | 本当の制約か |
|---|---|---|
| `SoftCopyTo` の対の列を持っておき、毎回作り直さない案（7c926a の対応方針の後半） | 性能のための新しい形を足すことになり、課題が「測ってから決める」とする。parameter をあとから登録する層があると成り立たない | 制約ではない。測定の結果が要る（U16） |
| clip が無効のときの clip 率の書き方（Constant は 0 を書き、RunningStd は書かない）と初期値（NaN と 0）をそろえる（5f695d） | メトリクスに残る値が変わる。課題が「別に決める」とする | 制約ではない。値の意味を選ぶ判断が要る（U16） |
| 4 つの scaler の `GetScalar` の比較の並びを表にする（5f695d の事象の 4 つ目） | 課題の対応方針に無く、クラスごとに返す値が違うので、表の形を選ぶ判断が要る | 制約ではない（U16） |
| 観測の正規化の Factory が設定を位置引数にばらす件と、定数がキー共通の 1 組である件（5f695d の 2026-11-22 の追記） | RFD0161 の NG4 が置いた着手の条件（形の違う float のキーが複数ある構成で、統計つきか定数の正規化を使うとき）がまだそろっていない | 制約ではない。条件がそろったら行う |
| DQN と ImageCls の SN の見張り（sentinel）が持つ無効の判定の写しを 1 つにする | 見張りを 1 つの関数にまとめる直しは、可塑性のキーを表にする別の課題の方針にある。本 RFD は `nn_impl.cpp` の中の写しを寄せる | 制約ではない。別の課題で行う |
| 走査の null の検査を消し、構築する側が null を渡さない前提だけをコメントに書く（a5370c の 2 案の片方） | 検査を消すと、作られない形とはいえ落ち方が変わる。1 か所に寄せる側が挙動を保つ | 制約ではない |
| optional の ProfiledValue を読む口を作り、3 か所がそれで読む（55c396 の 2 案の片方） | 3 か所は読む前に置く既定がそれぞれ違う（`sync_interval` は constant の 400 と下限 1、`skip.max_length` は下限 1 と上限）。「既定値が無ければ読まない」今の optional の読み口の形に載らない | 制約ではない |
| DropMerge の範囲の外の action の扱い（Direct では DROP の判定が真だが、列の解読は -1 を返す）をそろえる | 課題が「今の扱いは保つ」とする。そろえると統計と行動の結果が変わる | 制約（G2） |
| 道具の本体に試験用の口を足して、容量やコピーの経路を作る | 課題が退けた。テスト用の口に製品の処理を置かない（P18） | 制約ではない |

### 1.4 機構とゴールの対応

新しい機構と概念は足さない。変えるものとゴールの対応は次のとおり。

| 変えるもの | ゴール | 課題 |
|---|---|---|
| Body の module を branch・block つきで順に渡す内部の関数 | G1・G2 | a5370c |
| SN の行列化・分母・無効の判定・単位化の内部の関数と、1 つの `kEps` | G1・G2 | c5c9a7 |
| parameter と buffer を名前で対にする内部の関数 | G1・G2 | 7c926a |
| `Config` の「設定キー自体か配下が書かれているか」の口 | G1・G2 | 55c396 |
| clip と範囲の外の割合の関数、報酬の変換の関数 | G1・G2 | 5f695d |
| DropMerge の Step の分割、行動の 1 回の解釈、果物の走査の関数、エピソード統計のまとまり | G1・G2 | 269a9f・c68178 |
| 道具の 3 つのテスト | G1・G3 | c7d223・f0f3b8・fd5a4a |

### 1.5 成功の測り方

- §7 の受入がすべて通り、題材の 10 件の AI の判定が「残件無し」になる。5f695d と 7c926a は、U16 の起票の候補を開発者が選べば、残る点が別の課題へ移り、残件無しにできる。
- 写しが消えたことを、§7 の検索の受入（件数）で確かめる。
- 前後比較（A13）で、時間と資源を除く全 scalar の点が一致する。

## 2. 前提

| 番号 | 種類 | 内容 | 出典 | 確かめ |
|---|---|---|---|---|
| P1 | 守る線 | 読み口と配線の整理では、metrics の出力・定義レコード・WARN・fail-fast の文言と時機を変えない。同 seed・決定的モードの短い Run で比べる | [314 のトピック別まとめ](../wiki/concepts/framework/314_tensor.md) の 109 行（RFD0094 §4.1 D3・§8 1） | 対象外 |
| P2 | 既存部品の働き | RFD0103 の検証資材は、8 lane・batch 16・warmup 256・容量 4096・RR1・seed 1・8704 experience・FP32・決定論的 backend・評価停止の短い Run を、保存した変更前の実行体と今の実行体で走らせ、`90_perf/`・`91_resource/`・`92_resource/` を除く全 scalar を比べる。構成は GridMaze・LunarLander の skip 無効と有効、Atari（qbert と BTR）・DropMerge（nzrep）の skip 無効の 6 つ。小さなリファクタリングの前後でこの形の比較を行う決まりがある | [RFD0103 の検証資材の README](../../src/core/base/testdata/rfd0103/README.md) の 9〜11 行、[314 のトピック別まとめ](../wiki/concepts/framework/314_tensor.md) の 110 行（RFD0122 §4 D8・§6 A7） | 対象外 |
| P3 | 守る線 | NN の比較の相手は、実装の前に保存した基準の実行体・依存 DLL・出力とする。Head と SN の FP32 の保護を保つ | [315 のトピック別まとめ](../wiki/concepts/framework/315_nn.md) の 143 行（RFD0084） | 対象外 |
| P4 | 既存部品の働き | 学習器の更新の速さは、Release で、着手前に保存した実行体と直した後の実行体を交互に 3 巡以上流し、更新 1 回あたりの実時間の中央値が、直す前の最大値を超えないことで確かめる | [321 のトピック別まとめ](../wiki/concepts/framework/321_agent_core.md) の 233 行（RFD0125 §4 D16） | 対象外 |
| P5 | 既存部品の働き | Env の実時間は、新旧を交互に 3 組、ばらつきが大きければ 5 組流して、性能の低下を確かめる | [322 のトピック別まとめ](../wiki/concepts/framework/322_env_individual.md) の 113 行（RFD0097） | 対象外 |
| P6 | 守る線 | DQN 系の挙動を変えない直しでは、設定キー、メトリクスの名前、checkpoint の形式、ログと WARN・ERROR の文言・順・回数、乱数の消費の順、Agent が記録する設定を変えない | [324 のトピック別まとめ](../wiki/concepts/framework/324_dqn.md) の 278 行 | 対象外 |
| P7 | 守る線 | 読んだ設定キーの記録は構築時にだけ起きる。完全キーを引くことは、項目を読んだことにしない | [316 のトピック別まとめ](../wiki/concepts/framework/316_config.md) の 101・102 行（RFD0117・RFD0194） | 対象外 |
| P8 | 過去の判断 | 上書きの接頭辞が空の読み口が、root 直下の相対キーを読むことを、意図した読み方として残す形は退けた | [316 のトピック別まとめ](../wiki/concepts/framework/316_config.md) の 80 行（RFD0194 §5 D18） | 対象外 |
| P9 | 事実 | SN を持つ構成は出荷の既定に無く、Atari の `run.@btrsn`（spectral）と `run.@capall`（spectral_cap）で入る。soft update の τ の既定は 0.001 で、`model.hard_update_interval` が 0 以下（既定は -1）なら、`SoftCopyTo` は DQN のネットワークの持ち主から学習の更新ごとに呼ばれる | [Atari.txt](../../apps/runner/config/Atari.txt) の 694・718・823 行、[agent.txt](../../apps/runner/config/agent.txt) の 183 行、[dqn_config.hpp](../../src/algo/dqn/src/dqn_config.hpp) の 20 行、[dqn_network_model.cpp](../../src/algo/dqn/src/dqn_network_model.cpp) の 226〜242 行 | 対象外 |
| P10 | 事実 | `DefaultDQNAgentConfig` は 2 引数の `Config` の構築子だけで作られ、上書きの接頭辞は常に空である | [default_dqn_agent.hpp](../../src/algo/dqn/src/default_dqn_agent.hpp) の 102・103 行、[config.cpp](../../src/core/base/src/config.cpp) の 906〜909 行 | 対象外 |
| P11 | 事実 | `ConfigData::Has` と `Map` は表を引くだけで、読んだ記録を付けない。`Config::HasConfigValue` は既定の接頭辞のキーを引き、上書きの接頭辞が空でないときだけ上書きのキーも引く（protected） | [config.hpp](../../src/core/base/include/anet/config.hpp) の 101〜109・242・315〜322 行 | 対象外 |
| P12 | 事実 | `ReturnStdRewardScaler` は `RunningStdRewardScaler` を継ぎ、統計の更新（`UpdateStatistics`）だけを差し替える | [scaler_impl.hpp](../../src/core/base/src/scaler_impl.hpp) の 208〜248 行 | 対象外 |
| P13 | 事実 | `LunarLanderEnv` の結果の 2 つの構築子は `shared_ptr` を受け、`shared_from_this` を呼ぶのはその 2 か所だけである。`DropMergeEnv` の結果は Env の参照を受ける。2 つの Env はどちらも `enable_shared_from_this` を継ぐ。検索語 `shared_from_this`、範囲 `src/env` で、当たるのはこの 4 行だけ（範囲 `src` ではほかに Agent・Runner・View・Network などが当たるが、本 RFD は触らない） | [LunarLanderEnv.cpp](../../src/env/lunarlander/src/LunarLanderEnv.cpp) の 197・204・682・937 行、[LunarLanderEnv.hpp](../../src/env/lunarlander/src/LunarLanderEnv.hpp) の 103 行、[DropMergeEnv.hpp](../../src/env/dropmerge/src/DropMergeEnv.hpp) の 203 行 | 対象外 |
| P14 | 事実 | DropMerge の結果は、`makeState` が書いた float の盤面の写し（`grid_cache_`）を複製して持ち、aux の `grid` を float32 の [rows, cols] の CPU の Tensor で返す。`GetScalar("grid")` は盤面が 1 要素のときだけ値を返す | [DropMergeEnv.cpp](../../src/env/dropmerge/src/DropMergeEnv.cpp) の 1461・1524・1548・1549・1569 行 | 対象外 |
| P15 | 事実 | DropMerge の観測の Tensor を、Env の外の受け手（BatchEnv、Replay、Forwarder、可視化）がその場で書き換えないか | 欠け | 対象外 |
| P16 | 事実 | Python の補助ツールのテストは、`.venv` の python で 1 ファイルずつ unittest として回す。`.venv` に numpy と optuna がある | [AGENTS.md](../../AGENTS.md) の 589〜595 行、`.venv/Lib/site-packages` の一覧（2026-11-30 に確かめた） | 対象外 |
| P17 | 事実 | Viewer のテストは `src/apps/metrics-viewer` で `mvn -B test` を回す。Playwright のテストは Edge が無いと skip する | [設計 210](../design/210_metrics_viewer.jp.md) の 1100・1129 行 | 対象外 |
| P18 | 守る線 | テスト用の口の中身は、組み立ての補助と読むだけの口に限り、製品の処理を置かない | [311 のトピック別まとめ](../wiki/concepts/framework/311_dev_tools.md) の 268 行（RFD0182 §4.1 D13） | 対象外 |
| P19 | 守る線 | `.cpp` の中の補助は、関数を static、定数を修飾なし、型を無名の namespace に置く | [実装 レビュー観点](../quality/impl.md) の 243 行（[RFD0079](0079_cpp_internal_linkage_convention_10rfd.md) の D1〜D4） | 対象外 |
| P20 | 既存部品の働き | RFD0194 の集計の道具は、診断へ設定キーを渡す呼び出しを数え、読み取りの呼び出し（`READ_CALLS`。`HasConfigValue(` を含む）の行を部分の文字列の一致で数えから外す。期待の一覧は default_dqn_agent.hpp の `learner.intrinsic.gamma` を渡す呼び出しの組を持つ。期待を変えるときは、置き場の README の決まりに従い、根拠を実装記録に残す | [audit_config_messages.py](../../src/core/base/testdata/rfd0194/audit_config_messages.py) の 23〜28・90 行、[expected.jsonl](../../src/core/base/testdata/rfd0194/expected.jsonl) の 6 行、[README](../../src/core/base/testdata/rfd0194/README.md) の 9 行 | 対象外 |

## 3. 現状（2026-11-30 に確かめた）

行番号は 2026-11-30 の作業ツリー（HEAD `96b82055`。SIL のコミット `bbe72a51` と PPO のマージのあと）による。課題の記録の行番号は、RFD0182 の配置の移動の前のもので、ここが新しい。

### 3.1 Network の走査（a5370c）

- branch → struct → block → module の入れ子を手で書く箇所は [nn_impl.cpp](../../src/core/base/src/nn_impl.cpp) の 6 か所である（検索語 `GetBlocks()`、範囲 `nn_impl.cpp`。当たる 7 行のうち、残る 1 行は Body の構築の 1692 行）。
  - `Network::ValidateForwardReuse`（188 行から。struct と module の null を飛ばす）
  - `NetworkForwardExecutor::Impl` の構築子（1848〜1858 行。branch と struct の null を飛ばし、branch ごとに空の枠を残す。module は検査せずに呼ぶ）
  - `Network::GetNoisyParameterEntries`（1911 行から）
  - `Network::ComputeParameterNormSplit`（2066〜2085 行。branch ごとの norm を足したあと、SN の entry を集める）
  - `Network::GetSpectralNormEntries`（2135 行から）
  - `Network::MakeGraphViz`（2212 行から。branch の節点と辺を作ってから block を回し、module が null でも block の節点を描く）
- block の module は、Body の構築で、Factory が作った module を渡して作る（1636〜1655 行）。`NetworkStructBuilder::Build` は空の構造でも struct を作る（1617 行）。null の struct や module を渡す構築は見当たらない（課題の「事象」と同じ）。

### 3.2 SN の式（c5c9a7）

- 行列化（検索語 `size(0), -1`、範囲 `nn_impl.cpp`）は 303・343・1967・2041・2125 行の 5 か所。DQN の見張り（[dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp) の 3476 行）と ImageCls の見張り（[image_cls_agent.hpp](../../src/algo/imagecls/src/image_cls_agent.hpp) の 230 行）にもある。
- 実効の分母（`clamp_min(1.0)`）は 347・1968・2047 行の 3 か所。
- 無効の判定は、`MakeSpectralNormState` の中（320・321 行。double で）、`ComputeParameterNormSplit`（2058〜2061 行）、`ComputeSpectralNormValidity`（2126〜2129 行）の 3 か所。DQN と ImageCls の見張りに、float で同じ判定がある。
- 無効の数を返す口は 2 つあり、DQN は online に `ComputeParameterNormSplit` の `invalid_count`、target に `ComputeSpectralNormValidity` を使う（dqn_learner.cpp の 1907〜1909 行）。
- `constexpr double kEps = 1.0e-12;` は 262・287・302・2427 行の 4 か所にあり、単位化 `x / x.norm().clamp_min(kEps)` は 291・292・311・312・2430・2431 行にある。`PowerIterationStep`（260 行から）は、候補の大きさが kEps 以下なら前の値を保つ別の形である。

### 3.3 重みの写し（7c926a）

- `Network::CopyTo`（2349〜2369 行）と `Network::SoftCopyTo`（2371〜2434 行）が、どちらも src と dst の `named_parameters(true)` と `named_buffers(true)` を作り、src のキーで dst を引く。個数の検査は 2357・2365・2391・2407 行の 4 か所。
- `SoftCopyTo` は parameter をまとめて lerp し、浮動小数の buffer は lerp、それ以外の buffer は複製する。SN を持つ target では、最後に u・v を単位化する（2425〜2433 行）。

### 3.4 ProfiledValue の有無（55c396）

- [default_dqn_agent.hpp](../../src/algo/dqn/src/default_dqn_agent.hpp) の 3 か所が、それぞれの書き方で調べる。
  - `ReadValueDecomposition`（239 行から）の 245〜254 行: 全体の設定を回し、既定と上書きの接頭辞のキーに「一致するか、`.` を足した形で始まるか」を当てる。
  - `ReadActors`（405 行から）の 421〜428 行: Actor の配下の相対キーを回し、`sync_interval` か `sync_interval.` で始まるかを当て、constant の 400・下限 1 を置いてから読む。
  - `FinalizeActors`（672 行から）の 701〜713 行: Actor の読み取り範囲を回し、既定と上書きの接頭辞のキーに同じ式を当て、下限 1 と（skip が有効なら）上限を置いてから読む。
- 上書きの接頭辞の分岐（250・706 行）は、P10 により通らない。検索語 `GetOverridePrefix` と `MakeOverrideConfigKey`、範囲 `src` のテストの外で、`algo` に当たるのは default_dqn_agent.hpp の 246・250・703・706 行と ppo_config.cpp の 73・74 行である。
- 3 つの設定キーを書くテストの行は、`src/algo/dqn/src/*_test.cpp` で `sync_interval` が 38 行、`learner.intrinsic.gamma` が 11 行、`skip.max_length.` が 5 行。

### 3.5 報酬の変換と clip（5f695d）

- 「範囲の外の割合を測ってから clamp する」数行は [scaler_impl.cpp](../../src/core/base/src/scaler_impl.cpp) の 4 か所: `ConstantSingleTensorNormalizer::normalizeInternal`（289〜297 行）、`RunningStdSingleTensorNormalizer::normalizeInternal`（437〜447 行）、`ConstantRewardScaler::Scale`（784〜803 行）、`RunningStdRewardScaler::Scale`（843〜884 行）。観測の正規化の 2 つは、割合を測るかを引数で選ぶ。`torch::clamp(` は 6 行（ほかに 2 つの `ScaleWithoutUpdate` の 810・893 行）。
- 報酬の変換は、`Scale` と `ScaleWithoutUpdate`（805〜811・886〜894 行）で 2 回ずつ書かれている。RunningStd の `Scale` は、統計を更新してから std を取り、診断用の std（`diagnostic_std_`）に書いてから割る。`ScaleWithoutUpdate` は診断用の std で割る。
- 食い違い: clip が無効のとき、Constant は割合に 0 を書き（801 行）、RunningStd は書かない。割合の初期値は Constant が NaN（779 行）、RunningStd が 0（scaler_impl.hpp の 231 行）。
- `GetScalar` の比較の並びは 318・593・813・896 行から。

### 3.6 DropMerge の Step（269a9f）

- `DropMergeEnv::Step`（[DropMergeEnv.cpp](../../src/env/dropmerge/src/DropMergeEnv.cpp) の 1005 行から約 270 行）に、行動の分類、DROP 列の連続の統計、NoLegal の候補の記録、物理の反復、安定待ちの継続の判定、統計、NoLegal の裁定、時間切れ、エピソード終了時の記録が並ぶ。
- `calcReward`（1479 行から）は、合体スコアが正ならそれを報酬と生の報酬の両方へ入れて返すだけで、残りはコメントにした罰の行である。物理の反復の中で 1 frame ごとに呼ばれ、和を積む（1105〜1110 行ほか）。
- 行動の解釈は、Step の分類（1017〜1029 行）、`decodeDirectDropColumn`（648 行から）、`processAction`（662 行から。移動方式で `noop_override` が NOOP を左右へ置き換える）、`makeState`（1326 行から）にある。
- 果物を回る `GetBodyList()` のループは 8 か所（490・554・859・888・970・1247・1388・1514 行）。半径の `fruit_radii[` は 12 行。
- 盤面は、const の `makeState` が mutable の `grid_cache_` へ float で入れ（1461 行）、結果の構築が複製する（1524 行。P14）。
- LunarLander の結果と 2 つの Env の `enable_shared_from_this` は P13 のとおり。

### 3.7 DropMerge のエピソード統計（c68178）

- `StepResult` の構築子は Env の 18 個の値を 1 つずつ写す（88〜105 行）。写す先のメンバも 18 個ある（112〜130 行）。
- `Reset`（435 行から）は統計を 1 行ずつ戻す（457〜473 行）。統計のメンバは [DropMergeEnv.hpp](../../src/env/dropmerge/src/DropMergeEnv.hpp) の 322〜342 行にある。
- `StepResult::GetScalar`（1579〜1694 行）は鍵を if の連鎖で比べ、終了理由の 5 つの鍵（1645〜1664 行）は鍵と値だけが違う。`if (!episode_ended_) return` は 9 行ある。
- DropMergeEnv.hpp の 314 行のコメント「aux用 (Resetで初期化しない)」の並びにある `episode_reward_`（318 行）は、Reset で 0 に戻る（Reset の 455 行）。

### 3.8 道具のテスト（c7d223・f0f3b8・fd5a4a）

- [btr_to_metrics.py](../../apps/tools/btr_to_metrics.py) の `eval_step`（110 行）は eval 点の番号 i を `(i + 1) × 250,000` の exp_step にし、`emit_evals`（130 行から）はゼロだけの行を飛ばす。tag は `52_eval2/10_game_score_mean`・`52_eval2/11_game_score_mean_ema`・`52_eval2/16_game_score_max` と閾値ごとの `52_eval2/<番号>_game_score_ge<閾値>` である。`--skip-checkpoints`（382 行）で重み由来の指標を省ける。テストのファイルは無い。
- [optuna_common.py](../../apps/tools/optuna_common.py) の `execute_study_trial`（2931 行から）は途中の失敗を要約と trial 属性に残し、`execute_asked_trial`（3159〜3182 行）は失敗を trial の状態 `FAIL` にする。Runner は `--runner-exe` の実行体を起動する（1153 行から）。[optuna_workspace_test.py](../../apps/tools/optuna_workspace_test.py) の CLI の試験は `--n-trials 0` などで、2 本目の seed を失敗させる試験は無い。
- [metrics-viewer.js](../../src/apps/metrics-viewer/src/main/resources/static/metrics-viewer.js) の `DETAIL_CACHE_BYTES`（8 行）、`DataCache.retainWindows`（556〜573 行）、`requestVisibleData` の先読みの打ち切り（3708 行）、`NameClipboard.copy`（1970〜1981 行）、`decodeBase64Bytes`（83〜102 行）。server の `MetricTraceEncoder`（[MetricTraceEncoder.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/util/MetricTraceEncoder.java) の 13 行）は 250,000 要素ごとに分ける。`MetricTraceEncoder` を名指すテストは無い。

## 4. 未決表

すべて暫定の既定である。課題の対応方針をそのまま既定にした行は、理由にその旨を書く。

| 番号 | 論点 | 暫定の既定 | 理由と依存 |
|---|---|---|---|
| U1 | 実装の順と段階 | 段階に分けない。課題の順は問わない。コードに手を入れる前に、A13 の比較に使う変更前の Debug の Runner と DLL と、A14 に使う Release の Runner と DLL を保存する。足す特性テストは、直す前のコードで通ることを確かめてから直す | 段階の分け目は求められていない。比較の基準は実装の前に保存したものに限る（P3） |
| U2 | 担当 | 実装は起票と別の枠（別の実装の枠への依頼）で行う。依頼のときは、RFD0210・RFD0212 と同時ではなく、順に渡す | 起点の会話は、別の枠へ渡す実装待ちの RFD を用意する依頼である（§9 の 1）。3 本は同じ作業ツリーで順に入れる（§6.5） |
| U3 | Network の走査（a5370c） | `NetworkBody` に、全 module を branch・block つきで順に渡す内部の関数を 1 つ置く。branch・struct・module のどれかが null なら、その関数の中の 1 か所で飛ばす。6 か所はすべてこの関数を呼ぶ。実行器の準備は、branch ごとの枠を今のとおり branch の数だけ作ってから、この関数で埋める。`MakeGraphViz` は、branch の節点と辺を作る branch の並びを今のまま持ち、block を回す部分にこの関数を使う。たどる順（branch の順、block の順）は変えない | 課題の対応方針の 2 案のうち、検査を 1 か所に寄せる案。今の 5 か所と同じ飛ばし方なので、作られる Network の結果は変わらない（§3.1。null の module を作る構築は無い）。頻度×単価: SN の構成で学習の更新ごとに 1 回、module の数（Atari の SN の構成で十数個）×関数の呼び出し 1 回で、1 回の更新（ミリ秒の桁）に比べて無視できる。速さは A14 で確かめる |
| U4 | SN の式（c5c9a7） | `nn_impl.cpp` の中に、SN の重みを行列にする関数、entry から σ を作る関数（行列化を中で行う）、実効の分母を求める関数、無効を判定する関数（`MakeSpectralNormState` の double の判定も同じ規則の関数にする）、単位化の関数を置き、`kEps` は 1 つにする。`ComputeParameterNormSplit` の無効の集計と `ComputeSpectralNormValidity` は同じ判定の関数を使う。公開の口（`ComputeSpectralSigma` の形、`invalid_count` と `ComputeSpectralNormValidity` の 2 つの口）は変えない。`PowerIterationStep` の保つ形の単位化は今のまま残す。DQN と ImageCls の見張りは触らない | 課題の対応方針どおり。演算の順と回数を変えない（P3）。2 つの口は online と target の使い分けで、口を 1 つにすると DQN の呼び出しが変わる。見張りは §1.3 |
| U5 | 重みの写しの対（7c926a） | parameter と buffer の個数の検査と、名前による対応付けを共通化する。source の登録順に対を確認し、`CopyTo` は全 parameter と全 buffer を、`SoftCopyTo` は浮動小数でない buffer を、対を見つけるたびにコピーする。lerp をまとめて呼ぶ単位と SN の u・v の単位化は今のまま | target 更新 1 回ごとに名前を各 1 回引く。浮動小数でない buffer を含め、即時にコピーする対を保持するための一時参照は増やさない。後続の名前が見つからない場合も、それまでのコピー結果を保つ。更新の負荷は A14 で測る |
| U6 | ProfiledValue の有無（55c396） | `Config` に、設定キー自体か配下（キーに `.` を足した形で始まるキー）が書かれているかを答える protected の口を、`HasConfigValue` の隣に 1 つ置く（§5.1）。既定の接頭辞を引き、上書きの接頭辞が空でないときだけ上書きの接頭辞も引く。表を引くだけで、読んだ記録を付けない。3 か所はこの口を呼び、`DefaultDQNAgentConfig` の上書きの接頭辞の分岐を消す。読む前に置く既定、読む順、WARN と ERROR、config dump、完全キーの表は変えない。RFD0194 の集計の道具の読み取りの呼び出しの並び（`READ_CALLS`）に、新しい口の名前を `HasConfigValue(` の隣に足す。そのうえで集計の道具を期待の一覧と突き合わせ、差が 55c396 の 3 か所だけから出るなら、置き場の README の決まりに従って期待の一覧を直し、根拠を実装計画に書く | 課題の対応方針の 2 案のうち、`Config` の共通の口に置く案。上書きの接頭辞の扱いを口に任せられる。空の接頭辞で相対キーを引かない形は `HasConfigValue` と同じで、P8 に合う。読んだ記録を付けないのは P7。optional の読み口の案は §1.3。集計の道具は、`HasConfigValue(` を読み取りの呼び出しとして数えから外すが、新しい名前はその文字列を含まない（P20） |
| U7 | 報酬の変換と clip（5f695d） | `scaler_impl.cpp` の中に、clip して範囲の外の割合も返す関数を 1 つ置く（割合を測るかを引数で選ぶ。測らないときは同期しない）。観測の正規化の 2 つの `normalizeInternal`、2 つの報酬の `Scale` と `ScaleWithoutUpdate` がこれを使う。報酬の各クラスは clip の前までの変換を 1 つの 処理にまとめ、`Scale` は「統計の更新、std の取得と診断用の std への書き込み、変換、clip と割合、割合の記録」の順で呼ぶ。`ScaleWithoutUpdate` は「診断用の std、変換、clip（割合は測らない）」とする。clip が無効のときの割合の書き方と初期値、`GetScalar`、Save と Load は変えない | 課題の対応方針どおり。食い違いの扱いは §1.3。`ReturnStdRewardScaler` は統計の更新だけを差し替えるので（P12）、`Scale` の中で更新を先に呼ぶ順を保てば同じ値になる。演算の数は変えない |
| U8 | DropMerge の Step の分割（269a9f） | 課題の対応方針どおり、Step を「行動の解釈」「物理の反復（sim_steps と合体スコアを返す）」「終了の裁定（done・truncated・理由を返す）」「エピソード終了時の記録」の private の関数へ分け、Step は進行と報酬の合算だけを書く。`calcReward` は消し、合体スコアが正のときに報酬と生の報酬へ足す今の条件を保ったまま、物理の 1 frame ごとに今と同じ順で足す。行動は Step の先頭で 1 回だけ「種類と列」に解釈し、`processAction` と統計へ渡す。範囲の外の action の今の扱いと、移動方式の `noop_override` による置き換え（`processAction` の中。統計と NOOP の罰は置き換える前の行動で数える）は保つ。列の中心・壁へのクランプの上限・出現の高さ・果物の半径を小さな private の関数にし、果物を回るループは「果物ごとに関数を呼ぶ」private の関数にする。回る順と、dynamic の body と Fruit の絞り込みは変えない。乱数を引く位置と順を変えない | 課題の対応方針どおり。float の和は足す順で値が変わるので、足す順と回数を保つ（G2）。置き換えの扱いは §3.6 の `processAction` の今の動き。各 step で行動の解釈を 1 回にし、物理反復の開始と終了判定の関数呼び出しは各 1 回。果物の走査回数は同じで、各走査につき果物 1 個あたり 1 回の処理を呼ぶ。物理 frame の回数と乱数の使用回数は同じ |
| U9 | 盤面の受け渡し（269a9f） | 結果は観測時点の盤面を保ち、aux の要求ごとに float32 の [rows, cols] を返す。`grid_cache_` は消す。実装の入口で、観測の Tensor を Env の外の受け手がその場で書き換えないことを確かめる。確かめられないか、書き換える経路があれば、結果に観測とは独立した盤面を保持する（依頼の U9 の既定に従う）。aux の鍵・形・型・device・値と `GetScalar("grid")` は変えない | 課題の対応方針どおり。参照で持つ形は P15 が欠けているので、確かめを実装の入口に置き、だめなら複製に戻す。1 step ごとに従来は盤面の全 N マスを float へ変換してさらに 4N byte を複製する。独立した盤面なら新たな複製は N byte で、aux の要求 1 回につき N マスを float へ変換する |
| U10 | LunarLander の結果と `enable_shared_from_this`（269a9f） | LunarLander の Reset と Step は Env の共有所有を要求せず、それぞれの結果に生成時の値を保持する。2 つの Env から `enable_shared_from_this` を外す。結果が持つ値は今のまま | 課題の対応方針どおり。外から見える違いは G2 の 1 つだけ（P13） |
| U11 | DropMerge のエピソード統計（c68178） | Reset が戻すエピソード統計（DropMergeEnv.hpp の 322〜342 行の `term_reason_` 1 個と `ep_` で始まる 15 個、計 16 個）を、既定値つきの 1 つの型（`DropMergeEnv::EpisodeStatistics`）にまとめる。Env は Reset でそれを既定値へ戻し、結果は 1 つのメンバで写す。`action_mode_`・`blocked_candidate_frames_`・`step_count_` などのエピソード統計でない値は今のまま別に持つ。`GetScalar` は、終了理由の 5 つの鍵を鍵と終了理由の表にし、エピソードの終わりにだけ値を持つ鍵の判定を 1 か所で書く。メトリクスの鍵の名前と値は変えない。DropMergeEnv.hpp の 314 行のコメントを実際の動き（`episode_reward_` は Reset で戻る）に合わせる | 課題の対応方針どおり。まとめる範囲は「Reset で戻す統計」にした。Reset で戻すほかの値（step の数、DROP 無しの数）は、統計でなく進行の状態なので含めない |
| U12 | BTR 変換のテスト（c7d223） | `apps/tools/btr_to_metrics_test.py`（unittest）を足す。一時ディレクトリに、少量の合成の `Experiment.npy` と、途中にゼロだけの行を挟んだ合成の `Evaluation.npy` を置き、`--skip-checkpoints` で CLI を回す。評価点の exp_step がゼロの行の番号を飛ばした値（`(i + 1) × 250,000`）であること、eval の tag と平均値・最大値・閾値の到達率の値、定義と値を既存の指標の読み手（`metrics_source.py`）で読めることを確かめる。`btr_to_metrics.py` は変えない。AGENTS.md の標準のテストの一覧には足さない（その節は workspace の仕組みと補助の launcher と MLflow bridge の手順である）。回し方はテストのファイルの先頭に書く | 課題の対応方針どおり。一覧の節の題に当たらない |
| U13 | Optuna の途中失敗のテスト（f0f3b8） | `optuna_workspace_test.py` に 1 件足す。一時の workspace と、代わりの Runner（1 本目の seed は既知の指標を書いて終了値 0、2 本目は終了値 1 で終わる。`--runner-exe` で渡すか、Runner を起動する関数をテストの中で差し替える）で、`run-study` を 1 trial 回す。trial の状態が `FAIL` で値が無いこと、保存された要約に成功と失敗の 2 本が残ることを確かめる。`optuna_common.py` は変えない | 課題の対応方針どおり。差し替えはテストの中で行い、本体に口を足さない（P18） |
| U14 | Viewer のテスト（fd5a4a） | Playwright のテストを足す。(1) `DataCache` に大きな window を直接入れて `retainWindows` を呼び、近傍の tag を残して古い順に捨てることを確かめる。(2) `page.evaluate` で `windowBytes` を大きく見せ、容量で打ち切った遠方のグラフを次の Reload まで再取得せず、Reload で新しい取得が始まることを確かめる。Reload は画面の Reload のボタンを押して送る。(3) `addInitScript` で、`isSecureContext` が偽の場合と `writeText` が拒む場合を作り、Copy Name のボタンを押して、選択範囲のコピーへ切り替わり、拒まれたあとは API を呼ばないことを確かめる。(1) で window を直接入れることと (2) で大きさを大きく見せることは、状態を作る準備で、利用者の操作を模すものではない。(4) `base64ToFloat64Array`・`base64ToFloat32Array` へ 2 本以上の文字列を渡し、つないだ値になることを確かめる。server の側は、Java の単体テスト `MetricTraceEncoderTest` を足し、250,001 要素が 2 本に分かれることを確かめる。`DETAIL_CACHE_BYTES` と本体は変えない。(1)(2) は `ComparisonResolutionPlaywrightTest`、(3) は `RunListPlaywrightTest`、(4) は `MetricsPlotPlaywrightTest` に置く | 課題の対応方針どおり。置き場は、同じ経路を今通しているテストのクラスにした（(1)(2) は容量の確かめ、(3) は Copy Name の成功の場合を持つ） |
| U15 | 振る舞いが変わらないことの確かめ方 | A13 の前後比較を、本 RFD の全部の変更を入れた最後に 1 回行う。組は P2 の 6 構成に、SN の 2 構成（Atari の `run.@btrsn` と `run.@capall`。soft update は既定の τ）を足した 8 構成。速さは A14 で、NN は Release の Atari の `run.@btrsn` で更新 1 回あたりの実時間を（P4）、DropMerge は Release の nzrep で Run の実時間を（P5）比べる。速さの測定ができない場面（正式の Run がメイン機を使っているなど）では、測らずにその旨を実装計画に書き、判定は保留にする | 課題が名指す確かめ方（同 seed の一致、速さが変わらないこと）を、最近の同じ種類の RFD（RFD0206 の A15、RFD0207 の A13・A14）の形にそろえた。SN は出荷の既定に無いので足す（P9） |
| U16 | 範囲の外の点 | 本 RFD では扱わない（起票の候補）: (a) 報酬の clip が無効のときの割合の書き方と初期値の食い違い、(b) 4 つの scaler の `GetScalar` の並び、(c) `SoftCopyTo` の名前による対応を呼び出し間で保持する案（測ってから決める） | §1.3。(a)(b) は 5f695d、(c) は 7c926a の残りである |
| U17 | 文書の追随 | 設計 210 の §12.1 のテストの表（[jp](../design/210_metrics_viewer.jp.md)）に、数列の符号化の行（`MetricTraceEncoderTest`）を足す。設計 120・130・200 のテスト節に、DropMerge・Network・報酬スケーラそれぞれの特性テストの再現手順への参照を足す。英訳にも同じ参照を足し、設計 120・200 の翻訳元の blob は同じ変更を反映した和文に合わせる。設計 130 は既存の翻訳待ちがあるため、確認済みの翻訳元の blob を保持し、今回英訳に足した内容と翻訳待ちの範囲を実装計画に書く | 新しいテストとその再現手順を、各領域のテスト節から引けるようにする |

## 5. 仕様

### 5.1 公開の口（U6）

`anet/config.hpp` の `Config` に、protected の口を 1 つ足す。草案は次のとおり（名前は実装で変えてよい。§6.3 の前文）。

```cpp
namespace anet {
    class Config {
    protected:
        /// key 自体か、key の配下（key + "." で始まるキー）が書かれているか。
        /// 既定の接頭辞を引き、上書きの接頭辞が空でないときだけ上書きの接頭辞も引く。読んだ記録は付けない。
        bool HasConfigValueOrChildren(const ConfigData& config_data, const std::string& key) const;
    };
}
```

隣の `HasConfigValue` は key 自体だけを見る。新しい口は、ProfiledValue のように 1 つの値の書き方（bare）と配下の書き方（`.type` など）の両方を持つ設定キーに使う。答えは次の表の 1 行で決まる（行の条件は重ならない）。

| 書かれているキー | 答え |
|---|---|
| 既定の接頭辞の key（両接頭辞が空なら相対キー自身）、または既定の接頭辞の `key.` で始まるキーが 1 つ以上ある | 真 |
| 上の行に当たらず、上書きの接頭辞が空でなく、上書きの接頭辞の key、または `key.` で始まるキーが 1 つ以上ある | 真 |
| 上の 2 行に当たらない（既定の接頭辞が空でなく上書きの接頭辞が空のときに、接頭辞の無い相対キーだけが書かれている場合を含む） | 偽 |

key と同じ文字で始まる別のキー（key が `gamma` のときの `gamma_mode` など）は、`.` で区切られていないので当たらない。空の key では、どのキーも 1・2 行目に当たらないので、3 行目の偽になる（呼ぶ側の 3 か所はどれも固定の名前を渡す）。

## 6. 実装契約

### 6.1 変えるもの

| 課題 | ファイル | 変えること | 未決表 |
|---|---|---|---|
| a5370c | nn_impl.hpp・nn_impl.cpp（`NetworkBody`・`Network`・`NetworkForwardExecutor::Impl`） | 走査の関数と 6 か所の呼び出し | U3 |
| c5c9a7 | nn_impl.cpp | SN の式の内部の関数と `kEps` | U4 |
| 7c926a | nn_impl.cpp（`Network::CopyTo`・`SoftCopyTo`） | 対にする内部の関数 | U5 |
| 55c396 | config.hpp（`Config`）・default_dqn_agent.hpp（`DefaultDQNAgentConfig`）、RFD0194 の集計の道具（audit_config_messages.py、要れば expected.jsonl） | 有無を答える口と 3 か所の呼び出し、集計の道具の読み取りの呼び出しの並び | U6 |
| 5f695d | scaler_impl.cpp（観測の正規化 2 つと報酬の scaler 2 つ） | clip の関数と変換の関数 | U7 |
| 269a9f | DropMergeEnv.hpp・DropMergeEnv.cpp、LunarLanderEnv.hpp・LunarLanderEnv.cpp | Step の分割、行動の解釈、果物の走査、盤面の受け渡し、結果の構築子 | U8・U9・U10 |
| c68178 | DropMergeEnv.hpp・DropMergeEnv.cpp | エピソード統計のまとまりと `GetScalar` | U11 |
| c7d223 | apps/tools/btr_to_metrics_test.py（新規） | テスト | U12 |
| f0f3b8 | apps/tools/optuna_workspace_test.py | テスト 1 件 | U13 |
| fd5a4a | Viewer の Playwright のテスト 3 クラス、MetricTraceEncoderTest.java（新規） | テスト | U14 |
| （文書） | 設計 120・130・200・210 の jp・en | 検証資材への参照と数列の符号化テストの行 | U17 |

C++ に足すテストは、どれもタグ `[rfd0211]` を付ける（A3〜A9 で引く）。置き場は実装計画で決める。

### 6.2 変えないもの（本当の制約か）

| 変えないもの | 理由 | 本当の制約か |
|---|---|---|
| 正しい設定の Run の metrics・定義レコード・WARN・fail-fast の文言と時機、乱数の消費の順、checkpoint の形式 | P1・P6。G2 | 制約（この RFD のゴール） |
| `ComputeSpectralSigma` の形と、無効の数を返す 2 つの口 | U4 | 制約ではない。口を 1 つにするなら DQN の呼び出しと合わせて別に行う |
| `SoftCopyTo` が呼ぶたびに名前を引くこと | §1.3 | 制約ではない（U16） |
| 報酬の clip が無効のときの割合の書き方と初期値、`GetScalar` の並び | §1.3 | 制約ではない（U16） |
| DQN と ImageCls の SN の見張り | §1.3 | 制約ではない。別の課題 |
| DropMerge の範囲の外の action の扱い、`noop_override` の置き換え、メトリクスの鍵の名前、aux の鍵・形・型 | G2。U8・U9・U11 | 制約（G2） |
| 道具の本体（btr_to_metrics.py、optuna_common.py、metrics-viewer.js、MetricTraceEncoder.java） | G3。P18 | 制約ではない。テストを足すだけの課題である |

### 6.3 クラス一覧

> 従えない事情があれば、実装する側が理由を実装計画に書いて変えてよい（質問しない）。ただし、一覧に無い機能グループを新しく立てるときは、作る前に開発者に確かめる。

| 名前 | 区分 | 責務（1 行） | 置き場（機能グループ） |
|---|---|---|---|
| `NetworkBody` | 変更 | 全 module を branch・block つきで順に渡す | nn（`nn_impl.hpp`・`nn_impl.cpp`） |
| `Network` | 変更 | 走査・SN の式・重みの対を内部の関数で行う | nn（`anet/nn.hpp`・`nn_impl.cpp`） |
| `Config` | 変更 | 設定キー自体か配下が書かれているかを答える | config（`anet/config.hpp`） |
| `DefaultDQNAgentConfig` | 変更 | ProfiledValue の有無を共通の口で調べる | DQN の Agent（`default_dqn_agent.hpp`） |
| `ConstantSingleTensorNormalizer`・`RunningStdSingleTensorNormalizer` | 変更 | clip を共通の関数で行う | scaler（`scaler_impl.hpp`・`scaler_impl.cpp`） |
| `ConstantRewardScaler`・`RunningStdRewardScaler` | 変更 | 変換を 1 つの関数にし、clip を共通の関数で行う | scaler（`scaler_impl.hpp`・`scaler_impl.cpp`） |
| `DropMergeEnv` | 変更 | Step を分け、行動を 1 回で解釈し、果物の走査を 1 つにする | DropMerge の Env（`DropMergeEnv.hpp`・`DropMergeEnv.cpp`） |
| `DropMergeEnv::EpisodeStatistics` | 新規 | Reset で戻すエピソード統計を既定値つきで持つ | DropMerge の Env（`DropMergeEnv.hpp`） |
| `DropMergeEnv::Result`・`DropMergeEnv::StepResult` | 変更 | 盤面の Tensor と統計のまとまりを持つ | DropMerge の Env（`DropMergeEnv.cpp`） |
| `LunarLanderEnv` と、その `ResetResult`・`StepResult` | 変更 | 共有所有を要求せずに Reset と Step の結果を返す | LunarLander の Env（`LunarLanderEnv.hpp`・`LunarLanderEnv.cpp`） |
| `MetricTraceEncoderTest` | 新規 | 数列を 250,000 要素ごとに分けることを確かめる | Viewer のテスト（`src/apps/metrics-viewer/src/test/java/.../util/`） |
| `BtrToMetricsTest` | 新規 | BTR の結果の変換を CLI で通して確かめる | 道具のテスト（`apps/tools/btr_to_metrics_test.py`） |

新しい機能グループは立てない（足すテストのファイルは、それぞれの対象の隣の置き場に入る）。

### 6.4 移行対象

検索は、範囲をリポジトリ全体（`git grep -i`）にした。

| 検索語 | 当たった数 | 移すもの |
|---|---|---|
| `grid_cache_`・`calcReward` | `grid_cache_` は DropMergeEnv.hpp 1・DropMergeEnv.cpp 2、`calcReward` は DropMergeEnv.hpp 1・DropMergeEnv.cpp 3。docs では課題記録（269a9f）と過去の RFD（`docs/memo/done` の RFD0039）だけ | コードは U8・U9 で消す。課題記録と過去の RFD は過去の記録なので直さない |
| `shared_from_this` | `src/env` の 4 行（P13）。設計文書と `CONTEXT.md` に無い | U10 |
| `HasConfigValue` | src で 18 行（config.hpp 3、schedule.hpp 8、default_dqn_agent.hpp 4、scaler.hpp 1、config_test.cpp 1、RFD0194 の集計の道具 1）。設計文書に無い | 今の呼び出しは変えない。隣に口を足し、集計の道具の並びに新しい名前を足す（U6・P20） |
| `SoftCopyTo`・`GetSpectralNormEntries` | 設計 130 の jp 175・320・321・338 行、en 174・319・320・337 行 | 書かれた契約（τ の検証、u・v の単位化、branch・block をたどって完全な名前を付けること）は変わらないので直さない |
| `MetricTraceEncoder` | 本体 1 と、使う側。テストと設計文書に無い | テストを足し、設計 210 §12.1 に行を足す（U14・U17） |
| `btr_to_metrics`・`optuna_workspace_test` | 道具と RFD0108・RFD0195 などの過去の記録 | 道具とテストの手順は変えない。過去の記録は直さない |

設定キーの名前、メトリクスの名前、ログの文言は変えないので、設定・サンプルの移行は無い。公開ヘッダでは `anet/config.hpp` に protected の口が 1 つ増えるだけで、基盤の外で書ける拡張点（interface・部品・登録口）は足さない。

### 6.5 ほかの RFD との実装の順序

- 同じ日に起票した RFD0210（Runner・メトリクスの宣言・Env の基盤）と RFD0212（DQN の Actor・Learner・Replay・RND）とは、同時に実装せず、同じ作業ツリーで順に入れる。本 RFD の `default_dqn_agent.hpp` の直し（55c396）は RFD0212 と同じファイルに触れうる。どちらが先でもよく、後から入る側は前の変更を残したまま書き換える。
- まだ実装していない RFD のうち、同じ箇所を触るものを、`docs/memo` の RFD の本文を `SoftCopyTo`・`RewardScaler`・`scaler_impl`・`nn_impl`・`DropMergeEnv`・`LunarLanderEnv`・`btr_to_metrics`・`optuna_common`・`metrics-viewer.js`・`default_dqn_agent.hpp` で引いて探した（実装済みかは、各 RFD を指す課題の状態で見た）。
  - [RFD0135](0135_nn_block_metrics_10rfd.md)（ブロック別の勾配メトリクス）は同じ走査を足す。本 RFD が先なら、U3 の関数を使う。
  - [RFD0150](0150_residual_alpha_gate_10rfd.md)・[RFD0166](0166_noisynet_effective_weight_spectral_norm_10rfd.md) は SN の式を触る。本 RFD が先なら、U4 の関数の上に足す。あとなら、本 RFD はその RFD の写しも含めて寄せる。
  - [RFD0148](0148_target_update_step_axis_10rfd.md) は `SoftCopyTo` を呼ぶ側を触り、本体には触れない。どちらが先でもよい。
  - [RFD0165](0165_nn_head_projection_separation_10rfd.md)・[RFD0169](0169_outside_core_extension_layout_10rfd.md) は nn の宣言の置き場に触れうる。どちらが先でもよく、後から入る側は、走査の関数をその置き場に合わせる。
  - [RFD0079](0079_cpp_internal_linkage_convention_10rfd.md) は `.cpp` の内部リンケージの一括の是正である。本 RFD が足す内部の関数は、今の時点でその規約に従う（P19）。
  - [RFD0143](0143_serialize_10rfd.md) は scaler の状態の保存を触る。本 RFD は Save と Load を変えないので、どちらが先でもよい。
  - [RFD0085](0085_dropmerge_eval_score_axes_10rfd.md)（統計を足す）と [RFD0086](0086_dropmerge_macro_actions_10rfd.md)（行動の解釈を触る）は、本 RFD が先なら、U11 のまとまりと U8 の 1 回の解釈に足す。[RFD0154](0154_scalar_threshold_rate_10rfd.md)・[RFD0162](0162_decision_aligned_nstep_10rfd.md)・[RFD0167](0167_smdp_transition_duration_10rfd.md)・[RFD0142](0142_agent_prev_action_obs_10rfd.md) は DropMerge と LunarLander の Env に触れる。どちらが先でもよく、後から入る側は Step の分け方に合わせて読み直す。
  - [RFD0108](0108_metrics_tag_numbering_10rfd.md) は `btr_to_metrics.py` の RAM の tag を変える。U12 のテストは eval の tag を確かめるので、RFD0108 が eval の tag も変えるなら、そのときにテストの期待値も直す。
- 段階を持つ RFD の途中で本 RFD が入っても、取り直す基準は無い（本 RFD は振る舞いを変えない）。

### 6.6 置き場を変えるときの扱い

追跡しているファイルやフォルダの移動・改名・分割・削除はない。追加ファイルは BTR と Viewer のテスト、および特性テストの記録支援と基準値・再現手順。[RFD レビュー観点](../quality/rfd.md) の「契約の変更」の表の行には当たらない。

## 7. 受入

テストの実行体は Debug（`out/test/Debug/` と `apps/runner/bin/Debug/`）を使う。「既知の失敗」は、本 RFD のコードに手を入れる前に同じ実行体を回して記録した失敗を指す。検索の受入は `git grep -n` で、表に書いた文字列を固定の文字列として引く。

| 番号 | 確かめること | 確かめ方 |
|---|---|---|
| A1 | ビルド | AGENTS.md の「AI エージェントでのビルド注意事項」の形で `cmake --build --preset x64-Debug` が終了値 0。A14 に使う Release も同じ形で終了値 0 |
| A2 | 既存のテスト | `out/test/Debug/` の `anet-*-test.exe` の全部が、既知の失敗のほかに失敗を出さない。AGENTS.md の 589〜595 行の Python のテストと、`src/apps/metrics-viewer` の `mvn -B test` が通る。§3.4 の 3 つの設定キーを書く DQN のテストは、期待値を変えずに通る |
| A3 | 走査（a5370c） | `src/core/base/src/nn_impl.cpp` と `nn_impl.hpp` で `GetBlocks()` を引き、当たる行が、`GetBlocks` の定義（nn_impl.hpp）、走査の関数の中、Body の構築（今の 1692 行）だけ。足した特性テスト（`anet-core-base-test.exe "[rfd0211]"`）で、2 つの branch・SN と Noisy の block を持つ Network の、`GetSpectralNormEntries` の名前の並び、`GetNoisyParameterEntries` の並び、`MakeGraphViz` の DOT の文字列が、直す前のコードで記録した値と一致する（直す前のコードで通ったことを実装計画に記録する） |
| A4 | SN の式（c5c9a7） | `nn_impl.cpp` で、`kEps = 1.0e-12` が 1 行、`size(0), -1` が 1 行、`clamp_min(1.0)` が 1 行、`logical_not(torch::isfinite` が 1 行。足した特性テスト（`[rfd0211]`）で、spectral と spectral_cap の Network（spectral で重みが 0 の層を含む）の `ComputeParameterNormSplit` の全欄、`ComputeSpectralNormValidity`、`ComputeNoisyParameterStatistics`、学習の forward の出力が、直す前のコードで記録した値とビット単位で一致する |
| A5 | 重みの写しの対（7c926a） | `nn_impl.cpp` で、`named_parameters(true)` と `named_buffers(true)` がそれぞれ 2 行で、いずれも名前による対応付けに使う一覧を取得する共通関数の中にある。`ANET_ASSERT(src` が 2 行以下。足した特性テスト（`[rfd0211]`）で、SN と整数の buffer を持つ Network に τ 0.001 の `SoftCopyTo` と `CopyTo` を当てたあとの target の全 parameter・buffer が、直す前のコードで記録した値とビット単位で一致する。後続の名前が欠けるときに先に処理した値と例外が従来どおりであり、先に形状不一致がある場合はその例外が先に出る。`[nn][soft-copy]` のテストが通る |
| A6 | ProfiledValue の有無（55c396） | `src/algo/dqn/src/default_dqn_agent.hpp` で `GetOverridePrefix(` と `MakeOverrideConfigKey(` と `starts_with("sync_interval.")` が 0 行、`HasConfigValueOrChildren(`（実装で名前を変えたらその名前）が 3 行。足したテスト（`anet-core-base-test.exe "[rfd0211]"`）で §5.1 の表の 3 行と、key と同じ文字で始まる別のキーが当たらないこと、既定の接頭辞だけが空でない場合に相対キーだけなら偽、両接頭辞が空なら同じ相対キーで真になること、口を呼んだあとも読まれない設定キーの検出（`RequireAllKeysRead`）がそのキーを読まれないキーとして挙げることを確かめる。リポジトリの根で `.\.venv\Scripts\python.exe src/core/base/testdata/rfd0194/audit_config_messages.py --expected src/core/base/testdata/rfd0194/expected.jsonl` が終了コード 0（期待の一覧を直したときは、直した組と根拠が実装計画にある） |
| A7 | 報酬の変換と clip（5f695d） | `src/core/base/src/scaler_impl.cpp` で `torch::clamp(` が 1 行、`mean().item<float>()` が 2 行（clip の関数の中と、外れ値の割合の今の 517 行）。足した特性テスト（`[rfd0211]`）で、Constant・RunningStd・ReturnStd の報酬の scaler と 2 つの観測の正規化について、clip の有効と無効のそれぞれで、決まった入力の列に `Scale`（正規化は統計を更新する呼び出し）と `ScaleWithoutUpdate`（正規化は読むだけの呼び出し）を交互に当てた出力と `GetScalar` の `clip_ratio` の列が、直す前のコードで記録した値とビット単位で一致する（NaN は NaN どうしで一致とする） |
| A8 | DropMerge の Step（269a9f） | `src/env/dropmerge` で `calcReward` と `grid_cache_` が 0 行。`src/env/dropmerge` と `src/env/lunarlander` で `shared_from_this` が 0 行。`DropMergeEnv.cpp` で `fruit_radii[` が 1 行。足した特性テスト（`anet-env-dropmerge-test.exe "[rfd0211]"`）で、4 つの行動の方式（Move・MoveFast・Direct・DirectNoop）のそれぞれに、決まった seed と、範囲の外の action を含む決まった行動の列（Move・MoveFast・DirectNoop は NOOP を含め、Direct は列 0 の DROP と範囲外の DROP を含める）を 200 step 当て、各 step の観測の全 Tensor、報酬と生の報酬、done と truncated、aux の全 Tensor、`StepResult` の全 scalar の鍵の値が、直す前のコードで記録した値と一致する。`anet-env-lunarlander-test.exe` が既知の失敗を除いて通る。追加する受入試験で、自動変数の LunarLanderEnv に Reset と Step を順に呼び、両方の結果が得られる。これは変更前に bad_weak_ptr となる意図した改善を確かめる試験であり、変更前の特性テストから除く |
| A9 | DropMerge のエピソード統計（c68178） | `DropMergeEnv.cpp` で `, ep_`（結果の構築子の初期化子の形）が 0 行、`if (!episode_ended_) return` が 1 行。`DropMergeEnv.hpp` で、`term_reason_` 1 個と `ep_` 15 個の計 16 個が Env の直下のメンバでなく `EpisodeStatistics` の中にある（読んで確かめ、実装計画に行を記録する）。値は A8 の特性テストで確かめる |
| A10 | BTR 変換のテスト（c7d223） | `.\.venv\Scripts\python.exe apps\tools\btr_to_metrics_test.py` が通る。破壊の確かめ: `emit_evals` の exp_step を、ゼロの行を除いた連番から作る形に一時的に変えるとテストが落ち、戻すと通ることを実装計画に記録する（変更は戻す） |
| A11 | Optuna の途中失敗のテスト（f0f3b8） | `.\.venv\Scripts\python.exe apps\tools\optuna_workspace_test.py` が通る。破壊の確かめ: 失敗した seed を除いて成功の trial にする形に一時的に変えると、足したテストが落ちることを実装計画に記録する（変更は戻す） |
| A12 | Viewer のテスト（fd5a4a） | `src/apps/metrics-viewer` で `mvn -B test` が通り、足した Playwright のテストが skip されずに通る（Edge が無い機械では、skip したことを実装計画に記録し、Edge のある機械で回すまで判定は保留）。`MetricTraceEncoderTest` が通る。`metrics-viewer.js` と `MetricTraceEncoder.java` に差分が無い（着手時と検査時の作業ファイルの SHA256 を比較する）。人が確かめる項（(1)(2) の準備を API で作る操作そのものの確かめ。コミットの前に開発者が行う）: Edge で、scalar の tag が 200 以上の Run を 4 本重ねて開き、下までスクロールしてから上へ戻り、画面に近いグラフが描かれ続けることを見る |
| A13 | 前後比較（G2・U15） | RFD0103 の検証資材（[run_validation.py](../../src/core/base/testdata/rfd0103/run_validation.py)）の短縮条件（P2）と正規化の方法を使い、`.scratch/rfd0211/` に置く呼び出しから、P2 の 6 構成と、Atari の `run.@btrsn`・`run.@capall` の 2 構成（両方とも `A2.model.soft_update_tau=0.001`、`A2.model.hard_update_interval=-1`。capall の IQN 射影は `AtariIQNTauProj512`。ほかは Atari の構成と同じ）の 8 構成を、U1 の保存済みの Debug の実行体と変更後の Debug の実行体に同じ入力で渡す。Run 名には `run_{t}_tmp_211_` を使う。各 Run の終了値が 0 で、各構成の比較点が 1 点以上ある。`90_perf/`・`91_resource/`・`92_resource/` を除く全 scalar の tag・step・値が 8 構成とも一致する（NaN は同じ表記どうしで一致とする）。Run の `config/` の設定の記録と、WARN と ERROR の行（Run 名、Run のパス、ソースの位置は共通の表記に正規化）も一致する。停止・ログの欠け・scalar が空の実行は比較の失敗とする |
| A14 | 速さ（U15） | 着手前に保存した Release の実行体と変更後の Release の実行体を、捨て Run のあと交互に 3 巡以上流す。(1) Atari の `run.@btrsn`（qbert、IQN、128 lane、batch 256）の新旧各 Run で、Agent が使う `DefaultDQNAgent.model.soft_update_tau=0.001` と `DefaultDQNAgent.model.hard_update_interval=-1` を設定記録から確かめる。warmup 後の learn step 64 から 256 までの経過秒数（Actor と Env を含む）を 192 で割る。その中央値が、直す前の最大値以下（P4）。(2) DropMerge の nzrep（seed 1、8 lane、評価停止、50,000 experience）で、Run を終えるまでの実時間の中央値が、直す前の最大値以下。直す前の 3 つの値の幅（最大と最小の差）が中央値の 2% を超えたら、5 巡にする（P5）。測れない場面では U15 のとおり保留にし、条件を実装計画に書く |
| A15 | 文書（U17） | 設計 210 の jp と en の §12.1 の表に `MetricTraceEncoderTest` の行がある。en の 1 行目の `translated-from` の blob が、直したあとの jp の `git hash-object` と一致し、`progress:done` である。設計 120・130・200 の jp と en のテスト節から [RFD0211 の検証資材](../../src/core/base/testdata/rfd0211/README.md) を開ける。設計 120・200 の en の翻訳元 blob がそれぞれ jp の `git hash-object` と一致する。設計 130 の en の翻訳元 blob は今回の変更前の値を保ち、実装計画に今回英訳した内容と翻訳待ちの箇所がある |

## 8. issue の対応表

| issue | 題（要点） | area | 根拠の位置 | 直す | 受入 |
|---|---|---|---|---|---|
| [issue-20261111-a5370c](../management/issues/issue-20261111-a5370c.md) | NetworkBody の走査が 6 か所に写され、null の検査が場所ごとに違う | 315_nn | [nn_impl.cpp](../../src/core/base/src/nn_impl.cpp) 188・1848・1911・2066・2135・2212 行 | U3 | A2・A3・A13・A14 |
| [issue-20261111-c5c9a7](../management/issues/issue-20261111-c5c9a7.md) | SN の式が 3〜5 か所ずつ写され、無効の数を返す口も 2 つある | 315_nn | [nn_impl.cpp](../../src/core/base/src/nn_impl.cpp) 262・287・302・343・347・1967・2041・2058・2125・2427 行 | U4 | A2・A4・A13・A14 |
| [issue-20261111-7c926a](../management/issues/issue-20261111-7c926a.md) | CopyTo と SoftCopyTo が parameter と buffer を名前で対にする処理を別々に持つ | 315_nn | [nn_impl.cpp](../../src/core/base/src/nn_impl.cpp) 2349〜2434 行 | U5・U16 | A2・A5・A13・A14 |
| [issue-20261123-55c396](../management/issues/issue-20261123-55c396.md) | ProfiledValue が書かれているかの判定が 3 通りある | 324_dqn・316_config | [default_dqn_agent.hpp](../../src/algo/dqn/src/default_dqn_agent.hpp) 245〜254・421〜428・701〜713 行 | U6 | A2・A6・A13 |
| [issue-20261111-5f695d](../management/issues/issue-20261111-5f695d.md) | clip と範囲の外の割合が 4 か所、報酬の変換が 2 回ずつ書かれている | 314_tensor | [scaler_impl.cpp](../../src/core/base/src/scaler_impl.cpp) 289〜297・437〜447・784〜811・843〜894 行 | U7・U16 | A2・A7・A13 |
| [issue-20261111-269a9f](../management/issues/issue-20261111-269a9f.md) | DropMergeEnv::Step が 267 行で、行動の解釈・DROP の位置・果物の走査・盤面の受け渡しにも写しがある | 322_env_individual | [DropMergeEnv.cpp](../../src/env/dropmerge/src/DropMergeEnv.cpp) 648・662・1005・1461・1479・1524 行、[LunarLanderEnv.cpp](../../src/env/lunarlander/src/LunarLanderEnv.cpp) 682・937 行 | U8・U9・U10 | A2・A8・A13・A14 |
| [issue-20261111-c68178](../management/issues/issue-20261111-c68178.md) | エピソード統計を 1 つ足すと 5 か所を直す | 322_env_individual | [DropMergeEnv.cpp](../../src/env/dropmerge/src/DropMergeEnv.cpp) 88〜130・457〜473・1579〜1694 行、[DropMergeEnv.hpp](../../src/env/dropmerge/src/DropMergeEnv.hpp) 314・322〜342 行 | U11 | A2・A8・A9・A13 |
| [issue-20261128-c7d223](../management/issues/issue-20261128-c7d223.md) | BTR の結果の変換を通しで確かめるテストが無い | 311_dev_tools | [btr_to_metrics.py](../../apps/tools/btr_to_metrics.py) 110・130・348 行 | U12 | A10 |
| [issue-20261128-f0f3b8](../management/issues/issue-20261128-f0f3b8.md) | Optuna の複数 seed の途中失敗を確かめるテストが無い | 311_dev_tools | [optuna_common.py](../../apps/tools/optuna_common.py) 2931・3159 行、[optuna_workspace_test.py](../../apps/tools/optuna_workspace_test.py) 95 行 | U13 | A11 |
| [issue-20261125-fd5a4a](../management/issues/issue-20261125-fd5a4a.md) | Viewer の容量を超えたときの解放、Copy Name の代わりの経路、分割した数列の復号を通すテストが無い | 120_metrics_viewer | [metrics-viewer.js](../../src/apps/metrics-viewer/src/main/resources/static/metrics-viewer.js) 8・83・556・1970・3708 行 | U14・U17 | A12・A15 |

## 9. グリルの材料

起票の会話（2026-11-29〜30）の開発者の発言。決定としては扱わない。

1. 「グリル頑張ってSIL実装中。だけどまだクレジット余りそうなので実装待ちRFDを出来るだけ用意したい。仕様調整軽いのを出来るだけ集めてー」
2. 「SILと同時にふるわけなじゃない」（SIL が触るファイルと重なる課題も、SIL のあとに渡すなら含めてよい、という趣旨）
3. 「ちゃんと見る余裕ないからまずは質問不要でリスク低いリファクタリングを優先したいかも」

AI が会話で示した見立て: 未着手で RFD を持たない 122 件から、方針の決まった 59 件を 7 つの束に分けて示した。3 の発言を受け、そのうち挙動を変えず判断の残らないものに絞り、3 本にまとめた。本 RFD に入れなかった課題（挙動を変える直し、判断が残るもの、画面で確かめる必要のあるもの）は、課題のまま残る。

## 10. 関連

- 設計 [130](../design/130_neural_networks.jp.md)・[210](../design/210_metrics_viewer.jp.md)
- [RFD0094](done/0094_evalpanel_step_history_10rfd.md)、[RFD0103](done/0103_temporl_reference_alignment_10rfd.md)、[RFD0122](0122_small_refactor_and_test_gap_fixes_10rfd.md)、[RFD0125](0125_dqn_learner_update_skeleton_10rfd.md)、[RFD0161](0161_observation_pipeline_10rfd.md)、[RFD0182](0182_source_layout_10rfd.md)、[RFD0194](0194_config_key_full_names_in_messages_10rfd.md)、[RFD0206](0206_core_and_app_small_fixes_10rfd.md)、[RFD0207](0207_dqn_small_fixes_and_refactors_10rfd.md)
- トピック別まとめ [315](../wiki/concepts/framework/315_nn.md)・[314](../wiki/concepts/framework/314_tensor.md)・[316](../wiki/concepts/framework/316_config.md)・[324](../wiki/concepts/framework/324_dqn.md)・[322](../wiki/concepts/framework/322_env_individual.md)・[311](../wiki/concepts/framework/311_dev_tools.md)・[120 Viewer](../wiki/concepts/apps/120_metrics_viewer.md)
