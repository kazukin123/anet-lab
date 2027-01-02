# AlphaZero 型 Agent のサーベイ 4　実装と検証

調査日 2026-12-16

範囲　実シミュレータ、C++ と libtorch、GPU 1 枚で、まず GridMaze で学習し、その後に 2 人対戦を扱う場合。公開実装の調査と、失敗を区別する検証例を示す。方式は未決定。

関連　[探索と乱数](alphazero_search_chance_survey_2026-12-16.md)・[見えない情報](alphazero_hidden_information_survey_2026-12-16.md)・[学習](alphazero_learning_survey_2026-12-16.md)

## 目次

- [1. 試作で既に確かめられる範囲](#1-試作で既に確かめられる範囲)
- [2. シミュレータと探索を照合する](#2-シミュレータと探索を照合する)
  - [複製と乱数と引き直し](#複製と乱数と引き直し)
  - [指定した結果列の再生](#指定した結果列の再生)
- [3. 可変の合法手と探索記録](#3-可変の合法手と探索記録)
  - [どの手に確率を割り当てたか](#どの手に確率を割り当てたか)
  - [教師を後から検算できるか](#教師を後から検算できるか)
- [4. 推論をまとめると探索はどう変わるか](#4-推論をまとめると探索はどう変わるか)
  - [独立な木から集める](#独立な木から集める)
  - [一つの木から先に複数選ぶ](#一つの木から先に複数選ぶ)
  - [再利用と学習との競合](#再利用と学習との競合)
  - [半減のラウンドをまとめる条件](#半減のラウンドをまとめる条件)
  - [六つの公開実装の対応表](#六つの公開実装の対応表)
  - [MiniZero の根から学習まで](#minizero-の根から学習まで)
- [5. 小さい正解から学習と対戦まで](#5-小さい正解から学習と対戦まで)
  - [手計算できる検査](#手計算できる検査)
  - [GridMaze での検査](#gridmaze-での検査)
  - [対戦での検査](#対戦での検査)
- [6. 費用と強さの比較](#6-費用と強さの比較)
- [7. 反例と総合評価](#7-反例と総合評価)
- [8. 調査の限界](#8-調査の限界)
- [9. 出典](#9-出典)
- [10. 論点表](#10-論点表)

## 1. 試作で既に確かめられる範囲

**シミュレータの正しさ、探索による改善、学習による定着は、別々に失敗する。** 例えば全手を正しく評価しても、合法手を並べ替えたときに教師だけ古い順序なら学習結果は逆転し得る。以下で「検査」「例」「比較」とした箇所は本稿の提案で、実施結果や受入基準ではない。

| 既存の参照先 | ここから先に残る問い |
|---|---|
| [MuZero のトピック別まとめ](../../docs/wiki/concepts/framework/325_muzero.md)・[定数ネットでの逆伝播試験](../../src/algo/muzero/src/muzero_based_agent_test.cpp#L200) | 試作が確かめた訪問数と割引和に、偶然の確率、同じ席の次の手、終局時の両席の結果をどう加えて確かめるか |
| [試作の展開](../../src/algo/muzero/src/muzero_based_agent.cpp#L554)・[探索](../../src/algo/muzero/src/muzero_based_agent.cpp#L658)・[Actor の記録](../../src/algo/muzero/src/muzero_based_agent.cpp#L877) | 潜在状態を進める箇所を実機で読むとき、合法手と観測をどの時点で取り直すか。初期推論値、探索後の値、実行手を混同していないか |
| [Agent と学習 §2](../../docs/design/110_agents_and_learning.jp.md)・[交代制の Env の既報](../notes/turn_based_multi_agent_api.md) | 行動を選ばない行、終局、合法手が一つの局面を区別できるか。試作は無効な行で止まる。全行動を不許可にしただけで無効行を表現できるとは限らない |
| [GridMaze の設定例](../../apps/runner/config/GridMaze_muzero.txt)・[既存の到達可能性の記録](../../docs/wiki/concepts/subjects/gridmaze.md) | 迷路の到達可能性と学習の失敗をどう分けるか。既存の試作用設定は他方式での成功実績を表さない |

## 2. シミュレータと探索を照合する

### 複製と乱数と引き直し

OpenSpiel は、状態の複製、ある席の知識を保つ履歴の引き直し、偶然の候補と確率を返す操作を区別している。確率を明示するゲームと内部で抽出するゲームにも区別がある。[OpenSpiel・状態 (2026/12 閲覧), clone, resample_from_infostate, chance_outcomes, ChanceMode]

```
The cloned state is independent of the original: modifying one does not affect the other.

複製は元から独立しており、片方を変更しても他方に影響しない。
```
[OpenSpiel・状態 (2026/12 閲覧), clone]

想定する実機では複製が約 1 µs、乱数の種の差し替えと見えない部分の引き直しが可能。これは依頼時の条件。GridMaze の複製速度や探索一回の時間を測った値ではない。次の表は [OpenSpiel・試験 (2026/12 閲覧), ApplyActionTestClone, RandomSimulation] と [見えない情報編 §1・5](alphazero_hidden_information_survey_2026-12-16.md) から作った検査例。

| 変えるもの | 変わってよいもの | 不変なものと照合先 |
|---|---|---|
| 複製だけを一手進める | その複製の状態、乱数の消費位置 | 原本と兄弟の履歴、合法手、次の結果。探索を挟まない原本と同じ手列を当てる |
| 探索用の種だけ | まだ確定していない偶然 | 既知の履歴と確定済みの内容。複製時に既に決めた順まで変わるかは別に確認 |
| 見えない部分だけ | 知識と両立する具体的な世界 | 本人の履歴、既知の残り枚数、公開情報。頻度は条件付き確率と照合。一様抽出と相手の行動を織り込む推定を分ける |
| 本番の見えない真の状態だけ | 本番で後に現れる結果 | 探索用の世界と乱数列を同じにしたときの方策入力、候補、教師、選択。非同期なら到着順も固定するか反復分布を比べる |

再現用には、局の初期化、本番の偶然、探索で引く世界、探索内の偶然、根の Gumbel を区別する。共通乱数の比較では、どの反復のどの事象までを同一にしたかを残す。スレッドが先着した順に種を消費すると、同じ初期 seed でも対応がずれる（本稿の検査条件、[探索編 §6](alphazero_search_chance_survey_2026-12-16.md)）。

**複製が独立に動いても、次の乱数まで独立とは限らない。** MiniZero の [StochasticEnv](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/environment/stochastic/stochastic_env.h#L23) には偶然の候補・確率と結果指定の API があり、[乱数器](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/environment/stochastic/stochastic_env.h#L38) も環境が持つ。例えば 2048 では [act の既定値](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/environment/stochastic/puzzle2048/puzzle2048.h#L90) で偶然まで進め、[actChanceEvent](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/environment/stochastic/puzzle2048/puzzle2048.cpp#L51) は環境内の乱数器で位置とタイルを引く。[getLegalChanceEvents と getChanceEventProbability](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/environment/stochastic/puzzle2048/puzzle2048.cpp#L74) で分布を取得できる。これらの API が存在しても、AlphaZero の木に偶然ノードがあることにはならない。

```
Environment env = env_;

探索用の環境を、現在の環境のコピーで初期化する。
```
[MiniZero (2026/12 閲覧), [ZeroActor::getEnvironmentTransition](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/actor/zero_actor.cpp#L247)]

この経路では乱数器の内部状態も複製される。複製先で種を替えず、同じ環境から同じ手列を同じ乱数消費順で進めれば結果が一致する。[実際の着手](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/actor/actor_group.cpp#L121) も [BaseActor::act](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/actor/base_actor.cpp#L22) で元の環境を進めるため、この条件では探索が未来の出目を先に知り得る。さらに [推論入力の作成](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/actor/zero_actor.cpp#L55) と [展開と逆伝播](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/actor/zero_actor.cpp#L79) で手列を別々に再生する。同じ標本の再生ごとに種を変えると、今度は推論した局面と展開した局面がずれる。以上はソースからの推論で、特定の対局で漏れを観測した結果ではない。

**検査例。** 観測と確定済みの内容を揃え、本番の未来の乱数だけが異なる原本を用意する。まず同じ手で本番の結果が違う組を選ぶ。探索の世界・種・評価器を固定したら、探索中の結果列、評価入力、教師、選択手が原本の差で変わらないか調べる。次に本番を固定し、探索の標本だけを変えて既知の分布に近づくかを測る。各標本内では入力と展開の履歴を突き合わせる。本番と同じ結果が一度出ただけでは漏れとは言えない。

### 指定した結果列の再生

結果の列挙と指定は追加できる見込みにとどまり、乱数直前での中断と巻き戻しはない。したがって、通常の抽出で確かめられることと、結果指定を使った厳密な検算には差がある。

1. **現状の抽出**　小さな確率表が別に分かる場面で、手の前の複製から種を替えて最後まで実行する。結果と連鎖の長さの同時頻度を照合する。出なかった結果を不可能とは扱わない。
2. **列挙が可能な場合**　手の前から同じ指定列を再生し、次に必要な事象の種類、候補と条件付き確率を識別できるか確かめる。先頭から再実行するたびに既指定部分の順序と結果が同じか、別の事象に指定を誤用していないかを見る。任意の結果を一つ指定できても、次の候補が分からなければ全列挙はできない。
3. **指定列の境界**　短い指定の残りを抽出した場合と、すべて指定した場合を区別する。到達不能な指定、連鎖終了後に余る指定、確率ゼロの候補を成功した経路に数えない。中断可能な API は要件に置かない。

検算例として最初が確率 1/4 で終了し、それ以外のときだけ次が確率 1/3 で成功するなら、三つの経路の質量は 1/4、1/4、1/2。順に価値が 0、+1、−1 なら期待値は −1/4。終点を均等に平均すると 0 になる。途中の結果まで指定した再生でも、残りを抽出して同じ平均に近づくか照合できる（[探索編 §4](alphazero_search_chance_survey_2026-12-16.md) の本稿用の計算例）。

## 3. 可変の合法手と探索記録

### どの手に確率を割り当てたか

Huang と Ontañón は、状態依存の無効手マスクを通して方策勾配を計算する根拠と、選択時にだけマスクする場合との差を調べた。証明対象は方策勾配であり、木探索が作る教師の改善には別の条件がある。[FLAIRS・Mask (2022), Invalid Action Masking]、[探索編 §1](alphazero_search_chance_survey_2026-12-16.md)

```
invalid action masking corresponds to a valid policy gradient.

無効な行動をマスクする処理は、正当な方策勾配に対応する。
```
[FLAIRS・Mask (2022), Introduction]

固定の全行動に得点を出して合法手だけ残す場合と、その局面の候補一つずつに得点を付ける場合では、空き列の費用と手の同一性を保つ手間が違う。例えば局面ごとの候補数 Lᵢ を最大長 M にそろえると、B 行で BM−ΣLᵢ 列が空く。詰めて計算するなら局面ごとに正規化の境界を戻す必要がある（本稿の計算）。

- マスク後に候補抽出、教師の正規化、損失をそれぞれ検算する。極端に大きい違法手の logit を加えても合法手の確率は不変。合法手が一つなら確率 1。教師のゼロと対数の負の無限大の積が非数にならないかも見る。
- 候補の並びだけ変え、手の識別子で並べ直して確率と Q を比較する。Gumbel も手に対応させる。先着順による同点処理を別に検査する。意味が同じ手が重複していれば抽出前から質量が増える。
- 根の合法手を子に流用しない。Mctx では根に無効手の指定があり、全手無効のときに添字 0 を返す箇所もある。添字が返ることから着手可能とは判断できない。[Mctx・試験 (2026/12 閲覧), masked_argmax, test_mask_invalid_actions, test_mask_all_invalid_actions]

### 教師を後から検算できるか

OpenSpiel の libtorch 版は、通常終局でも両者負けを表せない。[PlayGame](https://github.com/google-deepmind/open_spiel/blob/4956843d7375e29a4c986425c66f897d7ac15340/open_spiel/algorithms/alpha_zero_torch/alpha_zero.cc#L152) は終局なら両席の Returns を残し、早く切ると片席の値を反転して他席に入れる。さらに **どちらの経路でも** [learner](https://github.com/google-deepmind/open_spiel/blob/4956843d7375e29a4c986425c66f897d7ac15340/open_spiel/algorithms/alpha_zero_torch/alpha_zero.cc#L363) は全手の観測と合法手、方策に共通の価値教師 `trajectory->returns[0]` を結び付ける。[VPNetEvaluator::Evaluate](https://github.com/google-deepmind/open_spiel/blob/4956843d7375e29a4c986425c66f897d7ac15340/open_spiel/algorithms/alpha_zero_torch/vpevaluator.cc#L73) の戻り値は次のとおり。

```
// TODO(author5): currently assumes zero-sum.
double p0value = Inference(state).value;
return {p0value, -p0value};

現状は零和を仮定し、推論した席 0 の値と、その逆符号を返す。
```
[OpenSpiel・Torch (2026/12 閲覧), vpevaluator.cc, VPNetEvaluator::Evaluate]

例えば通常終局が (−1, −1) でも、席 1 の手を含めて教師は −1。これを正確に学んだ推論は (−1, +1) を返し、席 1 の勝ちとして扱う。席 1 に +1 の教師を書き込む処理はない。検算には、軌跡、学習に渡した値、推論から戻した両席の値の三つが要る。[学習編 §3](alphazero_learning_survey_2026-12-16.md)

| 後で答えたい問い | 区別して照合する値の例 |
|---|---|
| どの手をなぜ選んだか | 局と判断時点、手番、観測可能な履歴、合法手の対応、ネットの版、探索予算、候補、訪問数、Q、未訪問の補完、実行手、強制の有無 |
| どの方策を学んだか | 根の事前分布、探索から作った教師、温度を適用した実行分布。実行手だけを保存しても三者は戻らない |
| どの価値を学んだか | 探索前と後、視点、実際の両席の結果、終了理由、途中打ち切り、割引の単位、対戦相手の版 |
| 再探索が当時の情報だけを使ったか | 過去の観測履歴から再構成した信念と合法手。後の結果列を使う再現検査と、改めて抽出し直す教師生成を分ける |

上表は [学習編 §1–4](alphazero_learning_survey_2026-12-16.md) に基づく点検例。常時すべて保存する前提ではない。全ノードの記録は費用の比較を変えるため、詳細再現用の小標本と通常の総数を分ける。

## 4. 推論をまとめると探索はどう変わるか

### 独立な木から集める

OpenSpiel の libtorch 版では、探索側が観測と合法手を渡し、要求ごとの返答を待つ。推論側は先頭を受け取った後に期限を設け、最大行数に届かなくても計算する。実装中の 1 ms はこの版の設定例である。[OpenSpiel・Torch (2026/12 閲覧), vpevaluator.cc]

```
deadline = absl::Now() + absl::Milliseconds(1);

期限を現在時刻から 1 ミリ秒後に置く。
```
[OpenSpiel・Torch (2026/12 閲覧), vpevaluator.cc のキュー取り出し]

一つの木から一度に一要求だけ出すなら、同時に進められる木の本数がバッチの上限になる。独立な木を増やせば木内の逐次更新を保てる一方、1 局だけでは埋まらない。重み、乱数、計算結果と同点処理を固定し、各木の訪問履歴が逐次版と一致するかを照合できる。GPU の丸め差で順位が変わる場合は、最初の不一致の二手の得点差も残す（本稿の比較条件）。

### 一つの木から先に複数選ぶ

Cazenave は探索木に訪問統計、別の表にネットの評価を持たせる方式を試した。未完了の推論を仮に損として扱う Virtual Loss と、その時点の平均を保って仮の訪問だけ増やす Virtual Mean で結果が違った。[Batch MCTS (2023), §3–4]

```
The transposition table contains the results of the inferences

同一局面を引く表には推論結果を入れる。
```
[Batch MCTS (2023), 要旨]

通常の逐次 PUCT で 64 状態を評価する相手に対する囲碁の結果。各条件 400 局。表中の行数は 1 バッチ当たりの有用な推論数。[Batch MCTS (2023), Table 3]

| 方法 | 仮の訪問数 | バッチ数 × 最大行数 | 有用な行数の平均 | 勝率 |
|---|---:|---:|---:|---:|
| Virtual Loss | 3 | 8 × 32 | 25.16 | 20.75% |
| Virtual Mean | 3 | 8 × 32 | 22.10 | 31.00% |
| Virtual Loss | 2 | 32 × 32 | 28.25 | 79.00% |
| Virtual Mean | 1 | 32 × 32 | 26.63 | 97.00% |

大きなバッチを指定しても、最初は根の事前確率がない。少ないバッチ数では逐次版より多くの行を評価しても負け越した。後半の行は仮の訪問数も異なる。同じ実時間、同じ推論行数、Gumbel での結果とは読めない。

本稿の検査例では、未完了分と確定した訪問数を分ける。重複、取消し、期限切れのあとに仮の訪問が残らず、一件の評価を二度戻さないかを見る。Gumbel の同一ラウンドで各候補の初回を束ねる場合は、全候補の結果がそろう前に遅い手が落ちないかも見る。到着順だけで半減の結果が変わる場合、計算時間が順位に混ざる。

### 再利用と学習との競合

OpenSpiel の推論入力のハッシュには合法手と観測が入り、学習側にキャッシュを消す処理がある。[OpenSpiel・Torch (2026/12 閲覧), vpnet.h, vpevaluator.cc, alpha_zero.cc]。同じ入力への推論結果を再利用する条件と、部分木を次の根に残す条件には差がある。

- **推論結果**　重みの版と入力が同一で推論が確定的なら再利用の候補。入力に履歴や視点が含まれる場合、それらも一致させる。学習中の重みと混ざる場合、消去後に旧版への応答が戻る順序も検査する。
- **木の統計**　同じ表示でも、そこに達した行動からの推定や残り時間が違えば続きの分布は変わる。実際の観測と矛盾する仮想世界の統計を使い続けると、根の再抽出だけでは直らない。[見えない情報編 §1–3](alphazero_hidden_information_survey_2026-12-16.md)
- **学習と推論**　交互実行と、固定した推論用の版を使い学習と重ねる方式では、待ち時間、メモリ、教師の古さが変わる。[学習編 §5](alphazero_learning_survey_2026-12-16.md) に交互実行の例がある。libtorch の推論専用モード、勾配を記録しないこと、モデルの評価モードは分ける。推論専用モードで作ったテンソルを勾配計算に戻すと制約がある。[PyTorch・推論 (2026/12 閲覧), Gradient Modes, inference_mode]

### 半減のラウンドをまとめる条件

**先に決まるのが候補の集合か、訪問数の予定だけかで、一括推論の意味が変わる。** MiniZero は [sequentialHalving](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/actor/gumbel_zero.cpp#L90) で候補を切り詰め、次のラウンドで残す手を固定する。一方、Mctx の [根の選択](https://github.com/google-deepmind/mctx/blob/428bfb7e1c931715cd3d74f9c65e9991afd86df8/mctx/_src/action_selection.py#L140) と [score_considered](https://github.com/google-deepmind/mctx/blob/428bfb7e1c931715cd3d74f9c65e9991afd86df8/mctx/_src/seq_halving.py#L23)、LightZero の [_select_root_child](https://github.com/opendilab/LightZero/blob/139ada5e69bdc3cb0a1bddad4ced473292635aa4/lzero/mcts/ctree/ctree_gumbel_alphazero/mcts_gumbel_alphazero.cpp#L154) と [_score_considered](https://github.com/opendilab/LightZero/blob/139ada5e69bdc3cb0a1bddad4ced473292635aa4/lzero/mcts/ctree/ctree_gumbel_alphazero/mcts_gumbel_alphazero.cpp#L413) は、予定した訪問数に一致する手のうち、その時点の最大を一つ選ぶ。先の結果が Q の正規化や係数を変えると、2 手目以降に追加評価を受ける候補も変わり得る。途中で集合を固定して一括処理すると、逐次版とは選び方が変わる。

例えば 4 手を一度ずつ訪問し、次の 2 手を選ぶ。Q が順に (1, 0.2, 0, 0.1)、最大値を引いた logit と Gumbel の和が (0, 0, 1.5, 0) のとき、[Mctx の既定の変換](https://github.com/google-deepmind/mctx/blob/428bfb7e1c931715cd3d74f9c65e9991afd86df8/mctx/_src/qtransforms.py#L88) で全手の得点は (5.1, 1.02, 1.5, 0.51)。この時点で固定すると 1 番と 3 番が残る。1 番の次の標本が −1 で平均が 0 になれば、Q の幅は 0.2、係数は 5.2 になる。訪問 1 回の手のうち 2 番が 5.2 で 3 番の 1.5 を抜く。[LightZero の変換](https://github.com/opendilab/LightZero/blob/139ada5e69bdc3cb0a1bddad4ced473292635aa4/lzero/mcts/ctree/ctree_gumbel_alphazero/mcts_gumbel_alphazero.cpp#L275) も範囲と最大訪問数を使う。数値は Mctx の式による本稿の例。

根の候補を固定しても、その下の評価先まで決まるとは限らない。以下は [探索編 §1・6](alphazero_search_chance_survey_2026-12-16.md) と上の Batch MCTS をつないだ、各ラウンドの開始時に集合を固定する場合の計算例。各実装の速度の実測ではない。

初期評価を除き 4 候補に 16 回をラウンド間で等分する例では、最初に各 2 回、残る 2 候補に各 4 回を追加する。各回に新しい推論が 1 行ずつ必要で、全行が一度に入ると仮定する。

| 投入の仕方 | 呼び出しと行数 | 保てる依存関係と崩れる例 |
|---|---|---|
| 逐次 | 16 回 × 1 行 | 前の反映を終えてから選べる。転送と起動を毎回待つ |
| 各候補から一つずつ | 4 行を 2 回、2 行を 4 回 | 同じ候補の 2 回目は展開後に選べる。他の候補と Q の範囲や同一局面の統計を共有すると逐次との差が残る |
| ラウンドごと | 8 行を 2 回 | 転送・起動を減らせる。固定した一手読みで独立な結果を評価するならまとめやすい。未展開の同じ子を 2 度選ぶと、逐次なら 2 度目に読めた孫に届かない |

順位を付ける時点では、各候補の完了数と予定数を照合し、仮の訪問を取り除いて同じ範囲で Q を正規化する。速い手から順に残すと計算時間が順位に混じる。遅い一件を待つ間は別の局を入れられるが、単局の待ち時間は残る。終局、列挙、キャッシュの命中で訪問数と必要行数もずれる。同じ入力を一度だけ推論して複数の経路へ返せても、同じ世界と乱数を複写した分は独立な標本に数えられない。

比較では候補、乱数の対応、モデル版を固定し、返答順だけを反転する。ラウンド終了ごとに確定した訪問、異なる評価先、生存候補、実行手、教師の差を照合する。期限切れを含む場合は途中のラウンドを捨てる場合と、完了分で順位を決める場合の両方で、候補別の未完了率と手の変化を記録する。

### 六つの公開実装の対応表

2026-12-16〜17 に読んだ範囲。リンクは §9 のコミットのファイルと該当行。実装名の下に経路を限定した。「別」は別の入口・訓練系で、左記の探索と一緒に呼ばれない。「なし」はその経路に該当する選択・統計・学習処理がないことを指す。汎用の状態に情報を詰められるだけでは対応と数えない。以下は静的な読み取りで、組み合わせの動作試験はしていない。

| 比較する処理 | Mctx の Gumbel MuZero | LightZero の Gumbel AlphaZero、C++ 木 | MiniZero の Gumbel AlphaZero |
|---|---|---|---|
| Gumbel の根 | [gumbel_muzero_policy](https://github.com/google-deepmind/mctx/blob/428bfb7e1c931715cd3d74f9c65e9991afd86df8/mctx/_src/policies.py#L125) と [根の選択](https://github.com/google-deepmind/mctx/blob/428bfb7e1c931715cd3d74f9c65e9991afd86df8/mctx/_src/action_selection.py#L105)。予定訪問数ごとに逐次選択 | [_select_root_child](https://github.com/opendilab/LightZero/blob/139ada5e69bdc3cb0a1bddad4ced473292635aa4/lzero/mcts/ctree/ctree_gumbel_alphazero/mcts_gumbel_alphazero.cpp#L154)。同様に逐次選択 | [selection](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/actor/gumbel_zero.cpp#L74) と半減。ノイズは別設定 |
| 根より下 | [interior_action_selection](https://github.com/google-deepmind/mctx/blob/428bfb7e1c931715cd3d74f9c65e9991afd86df8/mctx/_src/action_selection.py#L163)。改善した確率から訪問の割合を引く | [_select_interior_child](https://github.com/opendilab/LightZero/blob/139ada5e69bdc3cb0a1bddad4ced473292635aa4/lzero/mcts/ctree/ctree_gumbel_alphazero/mcts_gumbel_alphazero.cpp#L201) も改善した確率と訪問の差 | [selectFromNode](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/actor/mcts.cpp#L139) 以降は PUCT |
| 偶然ノード | この入口にはなし。別の [stochastic_muzero_policy](https://github.com/google-deepmind/mctx/blob/428bfb7e1c931715cd3d74f9c65e9991afd86df8/mctx/_src/policies.py#L234) は [確率を訪問数＋1 で割り最大を選ぶ](https://github.com/google-deepmind/mctx/blob/428bfb7e1c931715cd3d74f9c65e9991afd86df8/mctx/_src/policies.py#L532) | なし。別の [StochasticMuZeroMCTSCtree](https://github.com/opendilab/LightZero/blob/139ada5e69bdc3cb0a1bddad4ced473292635aa4/lzero/mcts/tree_search/mcts_ctree_stochastic.py#L12) にある | なし。[getEnvironmentTransition](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/actor/zero_actor.cpp#L247) で手列を再生。環境には [候補と確率の API](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/environment/stochastic/stochastic_env.h#L26) がある（§2） |
| 見えない情報 | 情報集合・信念の更新なし。入力は呼出側 | [_simulate](https://github.com/opendilab/LightZero/blob/139ada5e69bdc3cb0a1bddad4ced473292635aa4/lzero/mcts/ctree/ctree_gumbel_alphazero/mcts_gumbel_alphazero.cpp#L580) に世界の引き直しなし | 再生する環境を情報集合で束ねる処理なし |
| 可変の合法手 | [_mask_invalid_actions](https://github.com/google-deepmind/mctx/blob/428bfb7e1c931715cd3d74f9c65e9991afd86df8/mctx/_src/policies.py#L376) は根。子の logits は呼出側が用意 | [_expand_leaf_node](https://github.com/opendilab/LightZero/blob/139ada5e69bdc3cb0a1bddad4ced473292635aa4/lzero/mcts/ctree/ctree_gumbel_alphazero/mcts_gumbel_alphazero.cpp#L445) で環境の合法手 | [calculateAlphaZeroActionPolicy](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/actor/zero_actor.cpp#L215) で展開ごとに判定 |
| 同じ席の連続手 | [backward](https://github.com/google-deepmind/mctx/blob/428bfb7e1c931715cd3d74f9c65e9991afd86df8/mctx/_src/search.py#L272) の discount を正に保てる | [update_recursive](https://github.com/opendilab/LightZero/blob/139ada5e69bdc3cb0a1bddad4ced473292635aa4/lzero/mcts/ctree/ctree_gumbel_alphazero/node_gumbel_alphazero.h#L32) は自己対戦で毎回反転。対 bot の固定視点と別で、任意の交代には未対応 | [getNormalizedMean](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/actor/mcts.cpp#L40) は行動の席で反転。[Connect6 の nextPlayer](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/environment/connect6/connect6.h#L24) に連続手あり |
| 零和でない結果 | 単一の継続価値。任意の両席の値は返さない | 固定視点または反転。両席別の値なし | スカラーの符号変換。両者負けを保持する別の成分なし |
| 葉のまとめ方 | [search の body_fun](https://github.com/google-deepmind/mctx/blob/428bfb7e1c931715cd3d74f9c65e9991afd86df8/mctx/_src/search.py#L88) は複数の根を一括処理し、反復ごとに反映 | [_forward_collect](https://github.com/opendilab/LightZero/blob/139ada5e69bdc3cb0a1bddad4ced473292635aa4/lzero/policy/gumbel_alphazero.py#L308) が環境ごとに呼び、[_simulate](https://github.com/opendilab/LightZero/blob/139ada5e69bdc3cb0a1bddad4ced473292635aa4/lzero/mcts/ctree/ctree_gumbel_alphazero/mcts_gumbel_alphazero.cpp#L513) は逐次 | [doCPUJob と doGPUJob](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/actor/actor_group.cpp#L81) が複数局分をまとめる。[step](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/actor/zero_actor.cpp#L129) の一木の処理は既定 1 行。増やしても根の別候補に分散されない |
| 次の手への木の再利用 | [instantiate_tree_from_root](https://github.com/google-deepmind/mctx/blob/428bfb7e1c931715cd3d74f9c65e9991afd86df8/mctx/_src/search.py#L347) で新規 | [get_next_action](https://github.com/opendilab/LightZero/blob/139ada5e69bdc3cb0a1bddad4ced473292635aa4/lzero/mcts/ctree/ctree_gumbel_alphazero/mcts_gumbel_alphazero.cpp#L477) で新規 | [handleSearchDone](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/actor/actor_group.cpp#L116) で着手後 resetSearch |
| Replay の量と再利用 | なし。探索関数の外 | [既定容量](https://github.com/opendilab/LightZero/blob/139ada5e69bdc3cb0a1bddad4ced473292635aa4/lzero/policy/gumbel_alphazero.py#L139) 100 万件。[更新数](https://github.com/opendilab/LightZero/blob/139ada5e69bdc3cb0a1bddad4ced473292635aa4/lzero/entry/train_alphazero.py#L126) が未指定なら新規遷移数 × [0.25](https://github.com/opendilab/LightZero/blob/139ada5e69bdc3cb0a1bddad4ced473292635aa4/lzero/policy/gumbel_alphazero.py#L74) の整数部が更新回数。消費行数にはさらにバッチ行数を掛ける。別の ReZero は Replay の [再解析](https://github.com/opendilab/LightZero/blob/139ada5e69bdc3cb0a1bddad4ced473292635aa4/lzero/mcts/buffer/game_buffer_rezero_mz.py#L194) で [search_with_reuse](https://github.com/opendilab/LightZero/blob/139ada5e69bdc3cb0a1bddad4ced473292635aa4/lzero/mcts/buffer/game_buffer_rezero_mz.py#L305) に直前の探索値と実際の手を渡す | [ReplayBuffer::addData](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/learner/data_loader.cpp#L43) で既定 4 万局相当。更新数との関係は下記 |
| 自己対戦と学習 | 収集・学習ループなし | [train_alphazero](https://github.com/opendilab/LightZero/blob/139ada5e69bdc3cb0a1bddad4ced473292635aa4/lzero/entry/train_alphazero.py#L100) は収集・格納後に更新。[五目の設定例](https://github.com/opendilab/LightZero/blob/139ada5e69bdc3cb0a1bddad4ced473292635aa4/zoo/board_games/gomoku/config/gomoku_gumbel_alphazero_bot_mode_config.py#L10) は対 bot であり自己対戦の実測ではない | [ZeroServer::run](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/zero/zero_server.cpp#L210) が収集と最適化を順に指示 |

| 比較する処理 | KataGo の囲碁探索 | Leela Chess Zero の classic と自己対戦 | OpenSpiel の libtorch 版 AlphaZero |
|---|---|---|---|
| Gumbel の根 | なし。[selectBestChildToDescend](https://github.com/lightvector/KataGo/blob/3bb29ccc40c0d3126bd65881a200c3f2d0aa97e9/cpp/search/searchexplorehelpers.cpp#L406) の PUCT 系 | なし。[PickNodesToExtendTask](https://github.com/LeelaChessZero/lc0/blob/33195d50e90e78d1cf8e4e6587d9bf39d1a1a5d0/src/search/classic/search.cc#L1561) の PUCT 系 | なし。[対局用 MCTSBot](https://github.com/google-deepmind/open_spiel/blob/4956843d7375e29a4c986425c66f897d7ac15340/open_spiel/algorithms/alpha_zero_torch/alpha_zero.cc#L178) は PUCT |
| 根より下 | [getExploreSelectionValue](https://github.com/lightvector/KataGo/blob/3bb29ccc40c0d3126bd65881a200c3f2d0aa97e9/cpp/search/searchexplorehelpers.cpp#L38)。事前確率と探索項 | 同じ [選択処理](https://github.com/LeelaChessZero/lc0/blob/33195d50e90e78d1cf8e4e6587d9bf39d1a1a5d0/src/search/classic/search.cc#L1666) の探索項 | [PUCTValue](https://github.com/google-deepmind/open_spiel/blob/4956843d7375e29a4c986425c66f897d7ac15340/open_spiel/algorithms/mcts.cc#L332)。偶然は別処理 |
| 偶然ノード | なし | なし | [木内の SampleAction](https://github.com/google-deepmind/open_spiel/blob/4956843d7375e29a4c986425c66f897d7ac15340/open_spiel/algorithms/mcts.cc#L315) と [実対局の抽出](https://github.com/google-deepmind/open_spiel/blob/4956843d7375e29a4c986425c66f897d7ac15340/open_spiel/algorithms/alpha_zero_torch/alpha_zero.cc#L119) が両方ある。偶然直後の終局には下記の制約 |
| 見えない情報 | 情報集合の探索なし | 情報集合の探索なし | なし。別の [ISMCTSBot::RunSearch](https://github.com/google-deepmind/open_spiel/blob/4956843d7375e29a4c986425c66f897d7ac15340/open_spiel/algorithms/is_mcts.cc#L67) が [履歴を引き直す](https://github.com/google-deepmind/open_spiel/blob/4956843d7375e29a4c986425c66f897d7ac15340/open_spiel/algorithms/is_mcts.cc#L207) |
| 可変の合法手 | [playoutDescend 内の判定](https://github.com/lightvector/KataGo/blob/3bb29ccc40c0d3126bd65881a200c3f2d0aa97e9/cpp/search/search.cpp#L1379) | [ExtendNode の GenerateLegalMoves](https://github.com/LeelaChessZero/lc0/blob/33195d50e90e78d1cf8e4e6587d9bf39d1a1a5d0/src/search/classic/search.cc#L1921) | [Prior と Inference](https://github.com/google-deepmind/open_spiel/blob/4956843d7375e29a4c986425c66f897d7ac15340/open_spiel/algorithms/alpha_zero_torch/vpevaluator.cc#L79) に合法手または偶然の候補 |
| 同じ席の連続手 | [getOpp](https://github.com/lightvector/KataGo/blob/3bb29ccc40c0d3126bd65881a200c3f2d0aa97e9/cpp/search/search.cpp#L1518) で交代 | [DoBackupUpdateSingleNode](https://github.com/LeelaChessZero/lc0/blob/33195d50e90e78d1cf8e4e6587d9bf39d1a1a5d0/src/search/classic/search.cc#L2262) で反転 | [MCTSearch](https://github.com/google-deepmind/open_spiel/blob/4956843d7375e29a4c986425c66f897d7ac15340/open_spiel/algorithms/mcts.cc#L393) は決定した席の成分を使用。毎手反転しない |
| 零和でない結果 | [getResultUtility](https://github.com/lightvector/KataGo/blob/3bb29ccc40c0d3126bd65881a200c3f2d0aa97e9/cpp/search/searchhelpers.cpp#L259) で勝敗と無勝負を一つの効用にする。両席個別の結果なし | 引き分けを扱えても上記の反転では両者負けを表せない | 探索本体は席別の結果を読める。学習と評価で失う（§3） |
| 葉のまとめ方 | [NNEvaluator::serve](https://github.com/lightvector/KataGo/blob/3bb29ccc40c0d3126bd65881a200c3f2d0aa97e9/cpp/neuralnet/nneval.cpp#L865) が要求をまとめ、[evaluate](https://github.com/lightvector/KataGo/blob/3bb29ccc40c0d3126bd65881a200c3f2d0aa97e9/cpp/neuralnet/nneval.cpp#L1171) にキャッシュ | [GatherMinibatch](https://github.com/LeelaChessZero/lc0/blob/33195d50e90e78d1cf8e4e6587d9bf39d1a1a5d0/src/search/classic/search.cc#L1278) と [ProcessPickedTask](https://github.com/LeelaChessZero/lc0/blob/33195d50e90e78d1cf8e4e6587d9bf39d1a1a5d0/src/search/classic/search.cc#L1457) で木から候補を集め照合 | [Runner](https://github.com/google-deepmind/open_spiel/blob/4956843d7375e29a4c986425c66f897d7ac15340/open_spiel/algorithms/alpha_zero_torch/vpevaluator.cc#L117) が要求をまとめる。[実行例の初期値](https://github.com/google-deepmind/open_spiel/blob/4956843d7375e29a4c986425c66f897d7ac15340/open_spiel/examples/alpha_zero_torch_example.cc#L60) は推論 1 行 |
| 次の手への木の再利用 | [Search::makeMove](https://github.com/lightvector/KataGo/blob/3bb29ccc40c0d3126bd65881a200c3f2d0aa97e9/cpp/search/search.cpp#L404) で子を引き継げる。[runBotWithLimits](https://github.com/lightvector/KataGo/blob/3bb29ccc40c0d3126bd65881a200c3f2d0aa97e9/cpp/program/play.cpp#L1358) では消去条件あり | [NodeTree::MakeMove](https://github.com/LeelaChessZero/lc0/blob/33195d50e90e78d1cf8e4e6587d9bf39d1a1a5d0/src/search/classic/node.cc#L465) に引き継ぎ。[SelfPlayGame::Play](https://github.com/LeelaChessZero/lc0/blob/33195d50e90e78d1cf8e4e6587d9bf39d1a1a5d0/src/selfplay/game.cc#L158) は ReuseTree が無効なら削る。[既定は無効](https://github.com/LeelaChessZero/lc0/blob/33195d50e90e78d1cf8e4e6587d9bf39d1a1a5d0/src/selfplay/game.cc#L71) | [MCTSearch](https://github.com/google-deepmind/open_spiel/blob/4956843d7375e29a4c986425c66f897d7ac15340/open_spiel/algorithms/mcts.cc#L353) は新しい根 |
| Replay の量と再利用 | [同期例](https://github.com/lightvector/KataGo/blob/3bb29ccc40c0d3126bd65881a200c3f2d0aa97e9/python/selfplay/synchronous_loop.sh#L57) は [増える窓](https://github.com/lightvector/KataGo/blob/3bb29ccc40c0d3126bd65881a200c3f2d0aa97e9/python/shuffle.py#L414) から抽出。開始下限 10 万行、抽出目標 60 万行、新規 1 行につき平均 8 行までの予算 | エンジンにはなし。旧 TensorFlow 系の [get_latest_chunks](https://github.com/LeelaChessZero/lczero-training/blob/4207eb751c44ee5ef9a33dcc2f9199de98ee223b/tf/train.py#L50) と [設定例](https://github.com/LeelaChessZero/lczero-training/blob/4207eb751c44ee5ef9a33dcc2f9199de98ee223b/tf/configs/example.yaml#L7) は最新 10 万チャンク、2,048 行 × 14 万更新。新しい JAX 系の [保持例](https://github.com/LeelaChessZero/lczero-training/blob/4207eb751c44ee5ef9a33dcc2f9199de98ee223b/docs/example.textproto#L32) は 5 万チャンク。どちらも各行の再利用回数は不明 | [learner](https://github.com/google-deepmind/open_spiel/blob/4956843d7375e29a4c986425c66f897d7ac15340/open_spiel/algorithms/alpha_zero_torch/alpha_zero.cc#L319) と [設定例](https://github.com/google-deepmind/open_spiel/blob/4956843d7375e29a4c986425c66f897d7ac15340/open_spiel/examples/alpha_zero_torch_example.cc#L52)。容量 65,536 行、約 1/3 の新規行で [現容量の整数バッチ分](https://github.com/google-deepmind/open_spiel/blob/4956843d7375e29a4c986425c66f897d7ac15340/open_spiel/algorithms/alpha_zero_torch/alpha_zero.cc#L416) を抽出。満杯でおよそ 3 倍 |
| 自己対戦と学習 | [同期例](https://github.com/lightvector/KataGo/blob/3bb29ccc40c0d3126bd65881a200c3f2d0aa97e9/python/selfplay/synchronous_loop.sh#L99) は 500 局→シャッフル→更新。[モデルを読み替える自己対戦](https://github.com/lightvector/KataGo/blob/3bb29ccc40c0d3126bd65881a200c3f2d0aa97e9/cpp/command/selfplay.cpp#L151) も別にある | [WriteTrainingData](https://github.com/LeelaChessZero/lc0/blob/33195d50e90e78d1cf8e4e6587d9bf39d1a1a5d0/src/selfplay/game.cc#L352) で書き出す。別の [TrainingPipeline.run](https://github.com/LeelaChessZero/lczero-training/blob/4207eb751c44ee5ef9a33dcc2f9199de98ee223b/src/lczero_training/daemon/pipeline.py#L217) は新規チャンクを待って [所定回数を更新](https://github.com/LeelaChessZero/lczero-training/blob/4207eb751c44ee5ef9a33dcc2f9199de98ee223b/src/lczero_training/daemon/pipeline.py#L325) | [対局と学習のスレッド](https://github.com/google-deepmind/open_spiel/blob/4956843d7375e29a4c986425c66f897d7ac15340/open_spiel/algorithms/alpha_zero_torch/alpha_zero.cc#L598) を並行実行 |

**組み合わせの境界。** Mctx は [最多訪問の候補から選ぶ手とノイズを除いた教師](https://github.com/google-deepmind/mctx/blob/428bfb7e1c931715cd3d74f9c65e9991afd86df8/mctx/_src/policies.py#L211) を分ける。一方、LightZero の [_init_collect で mcts_ctree を有効にした経路](https://github.com/opendilab/LightZero/blob/139ada5e69bdc3cb0a1bddad4ced473292635aa4/lzero/policy/gumbel_alphazero.py#L267)は [改善分布から抽出または最大を実行](https://github.com/opendilab/LightZero/blob/139ada5e69bdc3cb0a1bddad4ced473292635aa4/lzero/mcts/ctree/ctree_gumbel_alphazero/mcts_gumbel_alphazero.cpp#L536) し、[同じ分布を KL 損失にも渡す](https://github.com/opendilab/LightZero/blob/139ada5e69bdc3cb0a1bddad4ced473292635aa4/lzero/policy/gumbel_alphazero.py#L222)。Gumbel という名前だけから実行手の規則は決まらない。六つの対象経路では、Gumbel、偶然、情報集合、両者負けの四つをまとめて処理する例は確認できなかった。Gumbel と偶然を組み合わせた研究例は [探索編 §3](alphazero_search_chance_survey_2026-12-16.md) にある。

**OpenSpiel の終局判定。** PUCT と偶然を組み合わせた [PlayGame](https://github.com/google-deepmind/open_spiel/blob/4956843d7375e29a4c986425c66f897d7ac15340/open_spiel/algorithms/alpha_zero_torch/alpha_zero.cc#L117) は、[席が打った直後](https://github.com/google-deepmind/open_spiel/blob/4956843d7375e29a4c986425c66f897d7ac15340/open_spiel/algorithms/alpha_zero_torch/alpha_zero.cc#L151) にだけ終局を調べる。偶然の処理から別の偶然や通常の席に移る場合は次の反復に進めるが、偶然直後に終局すると [IsChanceNode](https://github.com/google-deepmind/open_spiel/blob/4956843d7375e29a4c986425c66f897d7ac15340/open_spiel/spiel.h#L522) が偽になり、[終局を示す負の番号](https://github.com/google-deepmind/open_spiel/blob/4956843d7375e29a4c986425c66f897d7ac15340/open_spiel/spiel_globals.h#L36) で対局用の配列を引きかねない。これは §3 の零和の仮定とは別の問題。決定→偶然→終局と決定→偶然→決定→終局を分けて検査できる。ISMCTS はこの対局経路の外にある。

**Leela Chess Zero の訓練周期。** 同じ版の新しい訓練系では、[設定例](https://github.com/LeelaChessZero/lczero-training/blob/4207eb751c44ee5ef9a33dcc2f9199de98ee223b/docs/example.textproto#L118) の新規 5 万チャンクを目安に 250 更新する。保持数と待機数は別設定。[次の待機数](https://github.com/LeelaChessZero/lczero-training/blob/4207eb751c44ee5ef9a33dcc2f9199de98ee223b/src/lczero_training/daemon/pipeline.py#L228) は前回の超過分を考慮し、基準の半分を下限とする。[待機の省略](https://github.com/LeelaChessZero/lczero-training/blob/4207eb751c44ee5ef9a33dcc2f9199de98ee223b/src/lczero_training/daemon/pipeline.py#L376) も可能。[局面の抽出率](https://github.com/LeelaChessZero/lczero-training/blob/4207eb751c44ee5ef9a33dcc2f9199de98ee223b/docs/example.textproto#L63) は 0.03 であり、チャンク数と局面数を同じ単位で割って再利用回数にはできない。

### MiniZero の根から学習まで

[Wu ら (2024), p.5, Setup と Table II](https://arxiv.org/pdf/2310.11305#page=5) は 9 路の囲碁と 8×8 のオセロで通常の AlphaZero・MuZero を 200 回、Gumbel 版を 2 回と 16 回で学習した。残差ブロック 3 個、反復ごとに自己対戦 2,000 局、直近 4 万局から 200 更新。計算機は GTX 1080 Ti **4 枚**。この条件から GPU 1 枚での時間は求められない。

```
For board games, we train two models for α0 and µ0 with
200 MCTS simulations.

盤上ゲームでは AlphaZero と MuZero の二つのモデルを探索 200 回で学習する。
```
[Wu ら (2024), p.5, Setup]

公開版でこの比較を読み直す際には、論文の条件、設定の初期値、実際に通った関数を区別できる。

1. **どの状態を評価するか。** [ZeroActor::beforeNNEvaluation](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/actor/zero_actor.cpp#L51) と [afterNNEvaluation](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/actor/zero_actor.cpp#L74) の AlphaZero 側では、根の環境を複製して手列を進め、終局は環境の結果、継続なら合法手とネットの評価を使う。[MuZero 側](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/actor/zero_actor.cpp#L231) は内部の潜在状態で進み、実機による合法手判定は根に限る。2048 の実環境には偶然の API があるが、この再生経路は乱数器も写す。同じ手列で本番と同じ結果を先読みし得る（§2）。
2. **根をどう絞るか。** [ZeroActor::selection](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/actor/zero_actor.h#L57) を切り替える `actor_use_gumbel` と、[addNoiseToNodeChildren](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/actor/zero_actor.cpp#L194) が使う `actor_use_gumbel_noise` は独立で、後者の前に Dirichlet の分岐がある。[既定値](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/config/configuration.cpp#L13) は探索 50 回、候補上限 16、前記二つは無効、Dirichlet は有効。Gumbel の選択だけ有効にしても、Gumbel 雑音付きの重複なし抽出にはならない。
3. **いつ減らすか。** [sequentialHalving](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/actor/gumbel_zero.cpp#L90) は根の初回評価後、logit 順に候補を制限する。割当計算の出発点は設定した候補数。実際の合法手の数が少なくても同じ値から始める。最少訪問の候補を選び、同数なら logit 順にする。全候補が予算に達し、次の割当が正で設定上の残数が 2 を超える場合に半減する。
4. **何を対局と学習へ渡すか。** [decideActionNode](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/actor/gumbel_zero.cpp#L60) は設定により[sortCandidatesByScore](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/actor/gumbel_zero.cpp#L121) で訪問済みの候補を logit と Q の加点で並べた先頭か、訪問数に基づく温度付き抽出を使う。一方 [ZeroActor::getMCTSPolicy](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/actor/zero_actor.h#L49) が呼ぶ [GumbelZero::getMCTSPolicy](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/actor/gumbel_zero.cpp#L9) は未訪問を補い、保存した雑音を引いた logit に Q の項を足す。最大より 38 を超えて低い項は省き、指数を重みとして出力する。実行手、訪問分布、この重みは一致しなくてよい。連続手は [Connect6Env::act](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/environment/connect6/connect6.cpp#L23) や [Dots and Boxes の手番保持](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/environment/dotsandboxes/dotsandboxes.cpp#L178) に実例がある。Connect6 は引数なしの nextPlayer を拒み、MuZero でも同じように使えるとは言えない。
5. **どの窓から何回学ぶか。** [現行の初期値](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/config/configuration.cpp#L38) は並行 32 局、2,000 局 × 20 反復の窓、[train](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/learner/train.py#L176) は 500 更新 × 1,024 行で 512,000 行分。これは論文の 200 更新とは異なる。[addData と sampleEnvAndPos](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/learner/data_loader.cpp#L24) は局内の重みの和で局を選び、その中から局面を引く。優先抽出が無効なら長い局ほど選ばれやすい。平均で新規 1 局に L 行あるとすると、消費行数／新規行数は 256/L。各行を 256 回使う意味にはならない。
6. **どこで版が替わるか。** [selfPlay](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/zero/zero_server.cpp#L240) と [optimization](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/zero/zero_server.cpp#L331) は別の仕事。Python 側の [save_model](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/learner/train.py#L122) が PyTorch の重みと TorchScript を保存し、C++ 側の [Network::loadModel](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/network/network.cpp#L14) は後者を読んで評価モードにする。反復が交互でも `zero_server_accept_different_model_games` の初期値は真なので、同じ反復に入った局をすべて同じ版と見なせない。

**候補数 16 の境界。** 初回の根の評価を除く予算を B、設定と実際の候補をともに 16 とする。MiniZero の [初回割当](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/actor/gumbel_zero.cpp#L99) は max(1, floor(B/64))、[次の割当](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/actor/gumbel_zero.cpp#L109) は floor(B/32)。16〜31 回では前者が 1、後者が 0 なので、一度も候補を半減しない。余りは全候補のうち訪問の少ない手に回る。32 回なら最初の半減が可能になる。[Mctx](https://github.com/google-deepmind/mctx/blob/428bfb7e1c931715cd3d74f9c65e9991afd86df8/mctx/_src/seq_halving.py#L58) と [LightZero](https://github.com/opendilab/LightZero/blob/139ada5e69bdc3cb0a1bddad4ced473292635aa4/lzero/mcts/ctree/ctree_gumbel_alphazero/mcts_gumbel_alphazero.cpp#L349) は毎回の追加割当が最低 1。16 回ちょうどなら両者も再訪しないが、例えば 28 回なら最初の 16 回の後に訪問数 1 の手を 8 回、訪問数 2 の手を 4 回選ぶ。MiniZero ではこのとき 12 手が 2 訪問、4 手が 1 訪問になる。以上は逐次で予算を使い切った場合の計算。

**一つの木で仮の損失が効く箇所。** [ZeroActor::step](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/actor/zero_actor.cpp#L129) の `actor_mcts_think_batch_size` は [既定 1](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/config/configuration.cpp#L17)。増やした場合、バッチ内では推論結果を返す前に仮の損失を足す。[GumbelZero::selection](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/actor/gumbel_zero.cpp#L74) が並べるのは [getCount()](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/actor/mcts.h#L45) と logit なので、同順位の入れ替わりを除けば同じ根の候補を繰り返す。[内部の PUCT](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/actor/mcts.cpp#L181) には [仮の損失を含む訪問数](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/actor/mcts.cpp#L58) が効く。未展開の同じ末端に着いた重複は推論の投入後に反映対象から外れる。Gumbel の根で別々の候補から一件ずつ集められる実例とは数えない。

ただし半減の順位は別である。[step で仮の損失を戻す前](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/actor/zero_actor.cpp#L153) に [afterNNEvaluation が半減を呼ぶ](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/actor/zero_actor.cpp#L96)。[順位付け](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/actor/gumbel_zero.cpp#L127) は [仮の損失を含む平均](https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/actor/mcts.cpp#L51) を使うため、半減する回には最後に評価した候補の順位に影響し得る。これは一件ずつでもこの呼出順なら起こり得る。複数局を束ねる経路とは区別し、候補選択時の回数と半減時の仮の損失を別々に検査できる。

## 5. 小さい正解から学習と対戦まで

### 手計算できる検査

以下は [探索編 §1、4–6](alphazero_search_chance_survey_2026-12-16.md)、[見えない情報編 §4–5](alphazero_hidden_information_survey_2026-12-16.md)、[学習編 §3](alphazero_learning_survey_2026-12-16.md) の導出を、どこが壊れたか見分けるために並べた例。

| 入力 | 正解や比較対象 | 異なったときに疑う処理 |
|---|---|---|
| 全候補で q が同じ | 補完も同じなら教師は元方策。Gumbel の最大手を選ぶ頻度も元方策に従う | 温度、二重に足した乱数、違法手の混入 |
| 候補を一度ずつ測った時点で予算終了 | 訪問数教師は候補内一様でも、改善した方策は Q と事前分布で変わる | 残予算の丸め、実行手と教師の取り違え |
| §2 の三経路 | 全列挙では −1/4。独立抽出では反復の平均とばらつきを照合 | 結果の等重み化、連鎖の途中での確率の掛け忘れ |
| 等確率の二色を当てる問題 | 次の判断で色が見えれば勝率 1、見えなければ 0.5 | 観測を区別しない共有、世界ごとの先読み |
| 同じ席が続けて打ち、交代後に両者負け | 各手の当事者の終局ラベルがすべて −1 | 各手での符号反転、両者負けを引き分けや途中打ち切りとする混同 |

### GridMaze での検査

[GridMazeEnv::Step](../../src/env/gridmaze/src/GridMazeEnv.cpp#L371) では壁への移動はその場に残り、穴とゴールは終局、未終局のまま上限に達したときは打ち切りになる。壁に向かう手を無効手として消せば元の問題が変わる。以下は既存の設定や試作を変更せずに整理した検証案。

1. **基準値を作れるか。** 固定盤面で、残り手数を含めた状態を考える。残り h 手の各行動の基準値を、実際のその手の報酬と、未終局なら割引した残り h−1 手の最良値の和で計算する。h=0 の境界は有限手数の評価なら 0、途中打ち切りを継続扱いする場合は別に定義する。報酬設定が違えば最短路と最高収益の経路は一致しない。
2. **同じ遷移か。** 盤面、位置、残り手数を固定し、壁、穴、ゴール、最終手でゴール、上限到達の順に、探索用遷移と実際の Step の観測・報酬・終了理由を比べる。対戦用の複製機能が GridMaze にもあるとは仮定しない。
3. **教師を作れるか。** 評価器を手計算の基準値にした場合、近似値にした場合、未学習のネットにした場合で根の選択を比べる。同率の最善手は集合で判定する。探索の改善幅が負なら、候補外、途中脱落、末端誤差のどこで逆転したかを記録する。
4. **学習が反映されるか。** 固定した少数局面で更新前後の方策損失・価値誤差と、対象の手の確率が動くかを見る。次に実際の収集、教師生成、保存、抽出、更新、更新版での再評価を通す。固定標本を覚えられても未使用の迷路への汎化は示せない。
5. **どこまで強くなったか。** 学習用と評価用の盤面を分け、同じ評価盤面で開始時と学習後のネット単独と探索込みを比較する。到達率、穴への落下、上限到達、収益、基準値との差を並べる。探索込みだけが改善する場合と、ネット単独にも移る場合を分ける。

### 対戦での検査

GridMaze での結果からは、相手がいる局面の信念、同じ席の連続手、交代時の視点は分からない。§5 の小例を通してから、同一の対戦相手と初期条件で席を交換する。初期条件を組にしたら、評価のばらつきも組ごとに見積もる。対局内の手数を独立な勝敗数に数えない。[学習編 §3–4](alphazero_learning_survey_2026-12-16.md) を前提にした比較例。

- **局面単位**　固定したネットで、方策だけ、一手、ビーム、PUCT、Gumbel を比べる。手順を読む範囲と偶然の処理を固定してから一つずつ替える。基準となる強い探索にも推定誤差があるため、手計算可能な局面の最適値と区別する。
- **対局単位**　先後ごとの勝ち、相手の勝ち、両者負けを残す。直近の相手、異なる時期の固定相手、学習に使わない相手との対戦表を分ける。探索に使った世界を本番の未来として再利用しない。
- **学習単位**　同じ重みに探索を付け外しする比較と、探索なしの方策勾配を独立に学習する比較を分ける。前者は判断時の寄与、後者は教師を作る費用込みでの差を問う。複数の学習 seed での集約と最良時点を選ぶ偏りは [既報](few_seed_comparison_reporting_survey_2026-11-04.md) を参照。

## 6. 費用と強さの比較

GPU の計算は非同期なので、呼び出しを返すまでの時間だけでは実行時間を測れない。

```
time measurements without synchronizations are not accurate.

同期を伴わない時間計測は正確ではない。
```
[PyTorch・CUDA (2026/12 閲覧), Asynchronous execution]

以下は測定対象の分け方。GPU の計算区間をイベントで測る場合も、利用者が待つ時間には転送、キュー、CPU 上の選択が入る。毎ノードで同期して測定すると、本来重なる処理を直列にし得る。[PyTorch・CUDA (2026/12 閲覧), Asynchronous execution]、[試作の同期箇所](../../src/algo/muzero/src/muzero_based_agent.cpp#L701)

| 何をそろえるか | 記録するもの | 分かること |
|---|---|---|
| 判断回数 | 手当たりの複製、Step、指定列の再生回数と長さ、独立な世界数、異なる結果数、最大深さ | 「探索 1 回」が隠している費用 |
| ネットで評価した実行行数 | バッチの分布、空き列、重複、キャッシュ命中、取り消した行、確定した訪問 | 推論のうち着手や教師に使えた割合 |
| 同じ評価局面と実時間 | 1 手の待ち時間の中央値と上位分位、時間内の着手数、価値差、対戦成績 | 一手の応答と多数局同時実行の違い |
| 学習開始からの同じ実時間 | 完了局数、教師の局面数、更新回数、版の遅れ、CPU・GPU の待ち、最大メモリ、固定相手への成績 | 強い教師を少数作る費用と、多くの勝敗を集める効果 |

例えば手当たりの複製が K 回なら、依頼時の条件から複製だけの直列時間はおよそ K µs。ここから Step、引き直し、推論の時間や局数は推定できない。処理が重なれば各区間の合計と全体時間も一致しない。計測を入れた実行と通常実行を分け、実時間と経験数の区別は [既存 wiki](../../docs/wiki/concepts/methods/model_based_evidence.md) を参照する。

## 7. 反例と総合評価

- **バッチが埋まるほどよいか。** §4 の実測では有用な推論行数が少ない側が勝ち越しに近づいた条件がある。独立局面が十分にあるか、同じ木の古い統計で選び続けていないかを分けて問える。
- **再現できれば正しいか。** 同じ隠れた真の状態や未来の乱数を使い回せば、毎回同じ誤った勝率も再現できる。指定列の再現と、見えない部分を入れ替えた不変性の両方に意味がある。
- **学習が動けば対戦に進めるか。** 迷路だけでは二席の結果も情報制約も試せない。小局面の正解、探索時の価値差、学習後の単独方策、対戦表、同じ実時間での成績のうち、どこまで確かめたかを残すと、失敗の原因を絞りやすい。

## 8. 調査の限界

公開実装はソースと公式資料の確認に限った。OpenSpiel の一般 API が提供する機能をそのまま libtorch 版 AlphaZero が全て使えるとは確認していない。Mctx は別の実行環境である。囲碁の表から対象条件でのバッチ幅や期限は決まらない。実機の追加機能、GridMaze の探索・学習、GPU の速度とメモリ、対戦の強さは未測定。

## 9. 出典

被引用数は 2026-12-16 の OpenAlex の各レコード。継続更新の資料は閲覧月を示す。

**論文**

[Batch MCTS, 2023] Tristan Cazenave（Université Paris Dauphine–PSL、LAMSADE、CNRS、単著）. [Batch Monte Carlo Tree Search](https://www.lamsade.dauphine.fr/~cazenave/papers/BatchMCTSFinal.pdf). Springer LNCS 掲載版、[初稿 2021/04](https://arxiv.org/abs/2104.04278)。[5 件](https://openalex.org/W3153823898)

[FLAIRS・Mask, 2022] Shengyi Huang, Santiago Ontañón（Drexel 大、著者）. [A Closer Look at Invalid Action Masking in Policy Gradient Algorithms](https://arxiv.org/pdf/2006.14171). FLAIRS 35、初稿 2020/06。[792 件](https://openalex.org/W3037164854)

[Wu ら, 2024] Ti-Rong Wu（中央研究院、筆頭・責任著者）ほか. [MiniZero: Comparative Analysis of AlphaZero and MuZero on Go, Othello, and Atari Games](https://arxiv.org/pdf/2310.11305). [IEEE Transactions on Games](https://doi.org/10.1109/TG.2024.3394900)、初稿 2023/10。[31 件](https://openalex.org/W4396531193)

**公式資料・公開実装**

§2–4 のソースを確認した版（2026/12 閲覧）。各関数へのリンクは表と本文に付けた。Leela Chess Zero の学習側は別リポジトリ。

- [google-deepmind/mctx `428bfb7e1c93`](https://github.com/google-deepmind/mctx/tree/428bfb7e1c931715cd3d74f9c65e9991afd86df8)
- [lightvector/KataGo `3bb29ccc40c0`](https://github.com/lightvector/KataGo/tree/3bb29ccc40c0d3126bd65881a200c3f2d0aa97e9)
- [LeelaChessZero/lc0 `33195d50e90e`](https://github.com/LeelaChessZero/lc0/tree/33195d50e90e78d1cf8e4e6587d9bf39d1a1a5d0)
- [opendilab/LightZero `139ada5e69bd`](https://github.com/opendilab/LightZero/tree/139ada5e69bdc3cb0a1bddad4ced473292635aa4)
- [rlglab/minizero `06bcbef9e859`](https://github.com/rlglab/minizero/tree/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd)
- [google-deepmind/open_spiel `4956843d7375`](https://github.com/google-deepmind/open_spiel/tree/4956843d7375e29a4c986425c66f897d7ac15340)
- [LeelaChessZero/lczero-training `4207eb751c44`](https://github.com/LeelaChessZero/lczero-training/tree/4207eb751c44ee5ef9a33dcc2f9199de98ee223b)

[OpenSpiel・状態, 2026/12 閲覧] Google DeepMind、OpenSpiel 開発者. [clone](https://openspiel.readthedocs.io/en/latest/api_reference/state_clone.html)・[resample_from_infostate](https://openspiel.readthedocs.io/en/latest/api_reference/state_resample_from_infostate.html)・[chance_outcomes](https://openspiel.readthedocs.io/en/latest/api_reference/state_chance_outcomes.html)・[spiel.h](https://github.com/google-deepmind/open_spiel/blob/4956843d7375e29a4c986425c66f897d7ac15340/open_spiel/spiel.h).

[OpenSpiel・試験, 2026/12 閲覧] Google DeepMind、OpenSpiel 開発者. [basic_tests.cc](https://github.com/google-deepmind/open_spiel/blob/4956843d7375e29a4c986425c66f897d7ac15340/open_spiel/tests/basic_tests.cc).

[OpenSpiel・Torch, 2026/12 閲覧] Google DeepMind、OpenSpiel 開発者. [alpha_zero.cc](https://github.com/google-deepmind/open_spiel/blob/4956843d7375e29a4c986425c66f897d7ac15340/open_spiel/algorithms/alpha_zero_torch/alpha_zero.cc)・[vpevaluator.cc](https://github.com/google-deepmind/open_spiel/blob/4956843d7375e29a4c986425c66f897d7ac15340/open_spiel/algorithms/alpha_zero_torch/vpevaluator.cc)・[vpnet.h](https://github.com/google-deepmind/open_spiel/blob/4956843d7375e29a4c986425c66f897d7ac15340/open_spiel/algorithms/alpha_zero_torch/vpnet.h).

[Mctx・試験, 2026/12 閲覧] Google DeepMind、Mctx 開発者. [action_selection.py](https://github.com/google-deepmind/mctx/blob/428bfb7e1c931715cd3d74f9c65e9991afd86df8/mctx/_src/action_selection.py)・[policies_test.py](https://github.com/google-deepmind/mctx/blob/428bfb7e1c931715cd3d74f9c65e9991afd86df8/mctx/_src/tests/policies_test.py).

[PyTorch・推論, 2026/12 閲覧] PyTorch 開発者. [Gradient Modes](https://docs.pytorch.org/cppdocs/api/autograd/modes.html)・[inference_mode](https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad_mode.inference_mode.html).

[PyTorch・CUDA, 2026/12 閲覧] PyTorch 開発者. [CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html).

## 10. 論点表

★ は当初の五つの想定（実機、Gumbel、自ターン内、種の交換と引き直し、終局と最新の自分）に選び方が明記されていなかった論点。根拠の節番号はこの稿、§4 の実装名は固定したソースへの参照。費用は本稿の見積もりで、小は局所的な差し替え、中は探索・収集の再検証、大は既存データの再生成や複数部分の変更を伴う場合を指す。候補は併用できるものもある。

| 番号 | 決めること | 選択肢 | 選択肢ごとの根拠と反例（出典つき） | どの条件ならどれか | あとで変える費用 | 分かっていないこと | 確かめ方 |
|---|---|---|---|---|---|---|---|
| 実01 | 探索中の遷移 | 実機の複製／学習モデル | 複製はルールを保つが隠れた真の情報も残る。学習モデルは実機不要だが合法手を誤り得る（§1・§4 MiniZero、探索編 §3） | 正確に再生できるなら実機。実機を呼べず近似誤差を測れるならモデル | 大。入力と教師、試験が変わる | 深い経路の費用差 | 同一の手列で観測・合法手・報酬を照合 |
| 実02 | 偶然の再現 | 種だけ／結果列の指定／途中まで指定して残りを抽出 | 種は現状で使えるが特定の枝に届く保証なし。指定は確率和を検算できるが候補取得も要る。途中指定には条件付き抽出が要る（§2 OpenSpiel・状態） | 頻度比較は種。確率が分かれば指定。連鎖が長ければ途中まで | 大。実機の操作と記録に波及 | 指定失敗の判別、再生時間 | 三経路の正解と不足・余剰の列を照合 |
| 実03 ★ | 乱数を何と対応させるか | 本番の複製をそのまま使用／処理順／局・手・反復・事象別／比較手で共有 | 丸ごと複製は再生できても本番の出目を先読みし得る。処理順は単純だが非同期で入れ替わる。事象別は追跡しやすいが記録が増える。共有は負相関で逆効果（§2 MiniZero、探索編 §6） | 同一標本の検算なら複製、逐次基準は処理順、並行再現は事象別、対比較は正相関時のみ共有 | 中。既存の再現記録が使えなくなる | 実際の相関 | 本番の未来だけ替え探索結果の不変性を確認。標本間は頻度、標本内は入力と展開の一致、手の間は差の分散を検査 |
| 実04 ★ | 合法手の表現 | 全手のマスク／局面別の候補列 | 全手は対応が安定するが空き列が増える。候補列は短くできるが順番や重複で教師を誤る（§3 Mask・Mctx） | 全手数が小なら固定。疎で手を識別できれば可変 | 大。出力と保存形式に波及 | 候補数の偏りと詰め直す費用 | 候補の順を変え手ごとの確率・損失を比較 |
| 実05 ★ | 無効行と終了をどう表すか | 行の印で残す／有効な行だけ詰めて戻す | 行を保つと照合しやすいが全手無効の添字を誤用し得る。詰めると無駄は減るが戻し先を誤り得る（§1・3） | 並び固定の境界では印、推論内部で空行が多ければ圧縮 | 中。入力・出力の対応 | 全行無効時の処理 | 一手のみ、非手番、終局、打ち切りを混在 |
| 実06 ★ | 価値の保存単位 | 固定席の値と符号／席ごとの値／三結果 | 固定席からの反転は零和限定。両席なら両者負けを保つが別々の推定は矛盾し得る。三結果は整合するが事象の追加に弱い（§3 OpenSpiel、学習編 §3） | 零和で同じ情報なら反転可。両者負けありなら両席か三結果 | 大。旧記録から失った事象を戻せない | 過去記録に終了理由があるか | 通常終局と早期終了を各席で再構成 |
| 実07 ★ | 評価する葉の集め方 | 複数局／同一木／両方 | 複数局なら木内の逐次性を保てるが単局で埋まらない。同一木は単局でも集められるが、MiniZero の Gumbel の根では同じ候補に集中する。併用は待ちと競合が増える（§4 OpenSpiel、Batch MCTS、MiniZero） | 多局の収集なら複数局、単局で待ちが長ければ同一木も比較 | 中。予約と取消しを追加 | どの並列度で手が変わるか | 逐次版から最初に食い違う訪問、バッチ内の異なる根の手数・末端数と実時間を測る |
| 実08 ★ | 半減の同期単位 | 一件ずつ／候補ごと一件の波／ラウンド全部 | 逐次は最新の値を使えるが転送が多い。波は同じ手への依存を保つが同期が増える。全件は呼出を減らすが、Mctx・LightZero では生存集合から変わり得る（§4「半減のラウンドをまとめる条件」） | 生存集合が固定で候補間が独立なら波、評価先まで固定できれば全件 | 中。配分器と結果待ち | 遅い候補の影響 | 完了順を交換し生存集合、訪問数、教師を比較 |
| 実09 ★ | 未完了の訪問の扱い | 仮の損失／平均を保つ仮訪問／独立局のみで予約なし | 仮の損失は PUCT で重複を減らせるが、MiniZero の根では候補選択に効かず半減順位には残り得る。平均維持が優位の囲碁例でも逐次に負ける。予約なしは並列局を要する（§4 Batch MCTS・MiniZero） | 衝突が多い時だけ両方式と逐次を対照 | 中。逆伝播と寿命管理 | 取消し、重複した応答の頻度 | 確定と未完了を別集計し候補選択時と半減時の値、終了時の残数ゼロを照合 |
| 実10 ★ | 推論の締め切り | 満杯／最初の要求からの期限／即時 | 満杯は効率的でも要求元が少なければ停止する。期限は小バッチが増える。即時は待ちが短いが GPU を使い切れない場合がある（§4 OpenSpiel） | 発行数が保証されれば満杯、変動すれば期限、逐次基準は即時 | 小。期限と投入条件 | 待ちの上位分位 | 発行元が減る終盤と一局だけで測る |
| 実11 ★ | 木の再利用 | 毎手破棄／一致した子を昇格／観測や信念で再検証 | 破棄は古い統計が残らず再計算が必要。昇格は訪問を残すが条件が変わり得る。再検証には履歴が要る（§4 MiniZero・KataGo・Lc0、見えない情報編 §1） | 同一状態・版なら昇格候補、観測が増えれば再検証、不一致なら破棄 | 中〜大。ノードと履歴の寿命 | 昇格後の事前分布と旧訪問の影響 | 実観測に合わない世界を入れ、再探索と照合 |
| 実12 ★ | 推論のキャッシュ | なし／版ごとに消去／版と入力を鍵に保持 | なしは単純だが再計算。消去は遅れた返答に弱い。版別は混在を防ぎやすいがメモリ増（§4 OpenSpiel・KataGo） | 反復が少なければなし、版境界で全応答が終われば消去、並行なら版別 | 中。照合キーと失効処理 | 同じ入力の再出現率 | 旧応答を更新後に返し版・合法手・結果を比較 |
| 実13 ★ | 自己対戦と更新の順 | 交互／並行／固定版を定期交換 | 交互は版が揃うが遊休が出る。並行は隠せる待ちがあるが GPU を奪い合う。固定版は整合するが古くなる（§4 MiniZero・OpenSpiel、学習編 §5） | 単一 GPU の競合が大なら交互、待ちが大なら並行、局内の一貫性なら固定 | 大。重みとキューの所有期間 | 教師の版の遅れ | 同じ実時間で完了局、更新数、版差、固定相手への成績 |
| 実14 ★ | Replay の量 | 直近だけ／局・反復の窓／局面数の窓／増える窓 | 直近は新鮮だが偏る。局数固定はメモリ変動、局面数固定は長局が多くなる。増える窓は旧版も残す（§4 MiniZero・OpenSpiel・KataGo、学習編 §5） | 版の新しさなら直近、局単位の再現なら局、記憶量を固定するなら局面 | 中。保存量と再開時の互換性 | 分布変化の速さ | 年齢・局長・席別の抽出率を照合 |
| 実15 ★ | 再利用回数と抽出 | 一度／更新数固定／新規行当たりの消費を制限、均等／優先 | 一度は古さを抑えるが教師が高価。更新数固定は収集量で倍率が変わる。比率制限は供給不足で待つ。優先は同じ局面に集中し得る（§4 MiniZero・KataGo・OpenSpiel） | 生成費が高く安定なら複数、分布変化が速ければ低倍率 | 中。収集と更新の調整 | 未使用率と偏り | 消費行／新規行と行別回数の分布、再解析費を別計測 |
| 実16 ★ | 保存する項目 | 実行手と結果／分布・視点・版も保存／標本だけ詳細に再現 | 最小では教師が戻らない。分布付きでも隠れた世界を再構成できないことがある。全経路の常時保存は高価（§3、見えない情報編 §5） | 勝敗のみ、再学習、詳細検証で必要範囲を分ける | 大。欠けた項目は後付けできない | 観測履歴からの復元性 | 保存前後で候補・教師・実行手と終了理由を照合 |
| 実17 ★ | 探索量の数え方 | 訪問／独立な抽出と実機の操作／推論行／実時間 | 訪問は再利用を含む。抽出は推論費を含まない。推論行は待ちを含まない。実時間だけでは原因不明（§4・6） | 配分の検査は訪問、精度は独立数、費用の比較は行数と実時間の両方 | 小〜中。過去ログの比較に制約 | 有効な評価の割合 | 根初期化、重複、取消し、再生と転送を別計上 |
| 実18 ★ | 検査の順番 | 手計算→迷路→対戦／学習全体から先に確認 | 小例は原因を狭めるが競合を見逃す。全体は配線を早く試せるが失敗の切り分けが難しい（§5） | 視点・確率は小例、収集と更新は迷路、一般化は固定対戦 | 小。後から原因を探す費用には差 | どの故障が先に現れるか | 偶然直後の終局（§4 OpenSpiel）、固定標本の学習、未使用盤面、席交換、異世代対戦まで別々に記録 |
| 実19 ★ | 基準値と強さの評価 | 手計算／強い探索／ネット単独と探索込み／別学習 | 正解は小局面に限る。強い探索にも偏り。付け外しは判断時だけ、別学習は教師の費用も含む（§5–6） | 局面誤差なら正解、実戦なら席交換、学習効率なら同時間の別学習 | 中。評価相手と標本の維持 | 教師改善と実戦の相関 | 盤面と相手を固定し局単位・学習 seed 単位で集計 |
| 実20 ★ | 期限内に終わらない半減 | 前回の順位を使う／完了分で再選択／全候補を待つ | 前回は新しい情報を捨てる。完了分は遅い手に不利。全件待ちは期限を越え得る（§4 半減のラウンド） | 期限厳守で費用差が大なら前回、差が小さければ完了分とも比較、配分を守るなら全件 | 中。中断と取消し、教師の保存 | 遅さと価値の関係 | 高価な手だけ遅らせ順位と欠落率を比較 |
| 実21 ★ | 版を替える時点 | 手ごと／局ごと／反復ごと | 手ごとは新鮮でも一局で方策が混じる。局ごとは長局で遅れ、反復ごとも異なる版を受け入れ得る（§4 MiniZero・KataGo） | 木を持ち越す間は固定が単純。頻繁に更新するなら版別に失効を検査 | 中。重みの保持と再開 | 古い教師の混入率 | 版を替えた直後の木・キャッシュ・局面の版を突き合わせる |
