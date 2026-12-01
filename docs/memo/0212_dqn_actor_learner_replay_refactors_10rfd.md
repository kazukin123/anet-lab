# RFD0212: DQN の Actor・Learner・Replay・RND の、挙動を変えない整理（UQE の問い合わせと探索、行動側の診断の読み出し、Actor の設定の分け方、RND の方式の分岐、合わせた Q、分解の目標値、窓の規則と PER の鍵）

> 2026-11-30 起票（暫定）。質疑を省いた。確定した決定は持たず、AI が置いた既定と決めきれない点を §4 の未決表に置いた。§5〜§7 は §4 の暫定の既定を前提に書き、前提にした行の番号を名指す。
> 起点: 2026-11-30 の会話。開発者は、ちゃんと見る余裕がないので、まずは質問の要らない、リスクの低いリファクタリングを優先したいと述べた。仕様の調整が軽い課題を集め、触る置き場ごとに分けた束（同じ日に起票した RFD0210・RFD0211 と本書）の 1 本である。SIL（RFD0201）は先にコミットされている（bbe72a51）。
> 課題: 7 件（§8 の対応表）。どれも、学習・行動選択・記録の値を変えない整理である。8 件目の候補だった [issue-20261123-c3b5ef](../management/issues/issue-20261123-c3b5ef.md) は、挙動を保つ形に判断が残るので外した（§1.3）。
> 2026-12-01 改訂。入口レビューを受け、探索の閾値、target capture の行範囲、Run の短縮と未実施時の扱いを具体化した。変更前の試験に基づき、RND の variance_feedback と none の組における待ちの通知とボーナス抑止、および Rainbow の Q ヒント出力条件の記述を現行の挙動に合わせた。
> 2026-12-01 改訂。U7 と §9 に窓の factory の検査順を記録した。RND の前後比較項目と待機ログ、PER の統計を確かめる条件を受入の記述に合わせた。

## 1. 目的と問題

### 1.1 問題

DQN 系（`src/algo/dqn`）と、それが使う基盤の Replay・RND（`src/core/base`）に、同じ規則や手順を何か所にも写した箇所が 7 件たまっている。どれも監査とリファクタリング候補の抽出で見つかり、直し方まで課題に書かれている。

- **行動選択の側（3 件）。** UQE の τ の問い合わせ・score・探索の当て方が、行動選択と、価値の分解・TempoRL のための関数に 2〜4 回ずつ写されている（[issue-20261125-0e98cb](../management/issues/issue-20261125-0e98cb.md)）。行動側の診断の読み出し（`DQNActionInfo::GetScalar`）が 294 行の 1 つの関数で、「指定した行動を除いた最大値」を 2 回写す（[issue-20261111-e80c7b](../management/issues/issue-20261111-e80c7b.md)）。`ActorQHintConfig` が、ヒントではなく行動の選び方（価値の分解・β・TBO）と診断の割引率を決めていて、名前と役割が合わない（[issue-20261125-fa1be2](../management/issues/issue-20261125-fa1be2.md)）。
- **学習器の側（2 件）。** 「価値の分解なら合わせた Q を作る」1 行が Learner の 6 か所に条件つきで写され、同じ目的の `DqnForwardExecutor` と 2 つの道になっている（[issue-20261125-8eff2e](../management/issues/issue-20261125-8eff2e.md)）。価値の分解の目標値（`MakeDecomposedTargets`）が、RFD0125 で 1 か所にした Munchausen の評価と hard target の行動選択を写している（[issue-20261125-5cef87](../management/issues/issue-20261125-5cef87.md)）。
- **基盤の側（2 件）。** RND の推定器の外側に、統計と誤差の方式の分岐が 4 か所戻り、倍率を 1 にする条件が 2 か所に分かれている（[issue-20261125-7c9e47](../management/issues/issue-20261125-7c9e47.md)）。Replay の窓の規則 3 クラスが同じ骨格の写しで、PER のスカラーの鍵も一覧・条件式・分岐の 3〜4 か所に並ぶ（[issue-20261111-2c251b](../management/issues/issue-20261111-2c251b.md)）。

### 1.2 ゴール

- 題材の課題 7 件がすべて片付く（各課題の事象が今のコードから無くなる）。
- 挙動を変えない。設定キー、メトリクスの名前と値、checkpoint の形式、ログ・WARN・ERROR の文言と順と回数、乱数を引く位置・順・回数、forward の数と順、AMP の範囲の端、Agent が記録する設定を、前後で同じにする（P1・P2）。わざと変えるものは無い。
- 写しを 1 か所に寄せ、次に規則・指標・方式を足すときの直し漏れを無くす。

### 1.3 非ゴール（退けた案と、本当の制約か）

- **[issue-20261123-c3b5ef](../management/issues/issue-20261123-c3b5ef.md)（Actor 近似の初期優先度で n 先の hint を待つ手順が、Replay と step 診断の 2 か所にある）を範囲に入れない。** 本当の制約ではない。課題の方針は、待つ部分を基盤の公開ヘッダの部品にして両方が使う形だが、今の 2 つは、待ちの判定（Replay は ready の区間、step 診断は lane の step 数）、hint の検査（Replay だけが `ValidateHint` を呼ぶ）、打ち切りの扱い（Replay は max の初期優先度、step 診断は NaN）、Release と Debug での振る舞いが違う（[replay_buffer_impl.cpp](../../src/core/base/src/replay_buffer_impl.cpp) 364〜469 行、[dqn_assembler.cpp](../../src/algo/dqn/src/dqn_assembler.cpp) 170〜225 行）。共通の部品にすると、どちらかの挙動を変えるか、違いを部品の引数で残すかを選ぶことになり、公開の口の形も決める。質問の要らない整理という本書の線に入らないので、課題ごとに扱う。課題の `rfd` 欄は書かない。
- **課題が名前を挙げる別の課題を範囲に入れない。** [issue-20261111-d1d12b](../management/issues/issue-20261111-d1d12b.md) の群 6（基底が派生の種別を真偽とメンバの組で持つ。0e98cb の最後の行）と、[issue-20261112-4efa57](../management/issues/issue-20261112-4efa57.md)（replay fit の診断が更新の前半を別に書く。5cef87 の最後の行）が当たる。本当の制約ではない。どちらも形を選ぶ判断が残る別の関心で、d1d12b は手間 8 以上の課題である。
- **`ActionPolicy::SelectAction` の 8 つの引数を束ねる案**（0e98cb の事象の 1 行）。本当の制約ではない。課題の対応方針に無く、基底の口の形を変えると、試験の代役（[dqn_fixture_test.hpp](../../src/algo/dqn/src/dqn_fixture_test.hpp) 320・1741 行）にも波及する別の関心なので、範囲に入れない（U1）。
- **行動選択の側で top-2 から「指定した行動を除いた最大値」を作る別の書き方**（`MakeUQEActionInfo` の `full_q_margins`、[dqn_actor.cpp](../../src/algo/dqn/src/dqn_actor.cpp) 1286〜1295 行）を、読み出しの側の関数へ寄せる案。本当の制約ではない。課題の対応方針は読み出しの側の 2 か所だけを 1 つにし、行動の step ごとに通る演算の並びを変える理由が無いので、範囲に入れない（U2）。
- **Agent の可視化用の forward の、合わせた Q の 1 行**（[default_dqn_agent.cpp](../../src/algo/dqn/src/default_dqn_agent.cpp) 858 行）を Learner の関数へ寄せる案。本当の制約ではない。β の持ち主が Agent で、課題の対応方針は Learner の 6 か所だけを挙げるので、範囲に入れない（U5）。
- **今の挙動の癖を直すこと。** PER が有効で優先度の合計が 0 以下のとき、知らない `replaybuffer.` の鍵にも NaN を返すこと（P14）と、`statistics.mode = variance_feedback` と `error_norm.mode = none` の組を止めないこと（P15）。本当の制約ではない（クリーンブレークで直せる）。直すと挙動が変わるので、本書は今のまま写し、課題の候補にする（U9・U10）。

### 1.4 機構とゴールの対応

| 足すもの・変えるもの | ゴールへの寄与 | 課題 |
|---|---|---|
| UQE の τ の問い合わせ・score・探索を作る関数を 1 つずつ置く | 行動選択と、分解・TempoRL のための関数が同じ規則を使う | 0e98cb |
| 行動側の診断の読み出しを群ごとの関数と 1 つの表に分ける | 指標を足す・直すときに読む範囲を群に絞り、鍵の重複を止める | e80c7b |
| Actor の設定を、行動選択に使う行動価値の設定とヒントの設定に分ける | 行動の β や分解を変える作業で、直す場所を見落とさない | fa1be2 |
| RND の統計の型が、倍率・clip・待ち・ボーナスの抑止を答える | 方式を見る分岐を構築の 1 か所に戻し、読むだけの採点と条件をそろえる | 7c9e47 |
| 合わせた Q を足す Learner の関数を 1 つ置き、`DqnForwardExecutor` の暗黙の変換を無くす | 合わせた Q を読む forward を足すときの書き忘れを無くす | 8eff2e |
| 分解の目標値が、Munchausen の評価と hard target の行動選択の共通の関数を使う | target の作りを変える作業が 1 か所で済む | 5cef87 |
| 窓の規則の走査を 1 つにし、PER の鍵を 1 つの表から引く | 規則・鍵を足すときに写す箇所を減らし、一覧への足し忘れを無くす | 2c251b |

### 1.5 成功の測り方

- §7 のビルド・テスト・検索の受入を満たす。時間制約で前後比較が不足した構成や、正式 Run との競合で速度を測れない場合は、同節の区分で保留する。
- 写しが消えたことを、§7 の検索の受入（件数）で確かめる。
- DQN の前後比較（A10）では scalar の点、設定の記録、WARN・ERROR の文言と順が、同項の条件で一致する。RND の初回・再開の前後比較（A11）では同項が定める scalar の点が一致する。

## 2. 前提

| 番号 | 種類 | 内容 | 出典 | 確かめ |
|---|---|---|---|---|
| P1 | 守る線 | DQN 系の Agent まわりの挙動を変えない直しでは、設定キー、メトリクスの名前、checkpoint の形式、ログと WARN・ERROR の文言・順・回数、乱数の消費の順、Agent が記録する設定を変えない | [324 DQN のトピック別まとめ](../wiki/concepts/framework/324_dqn.md) の「変えるときの条件」（278 行） | 対象外 |
| P2 | 守る線 | 学習器の更新の進行・Munchausen の評価・target の式を変えるときは、乱数を引く位置と順、forward の順、AMP の範囲の端、優先度の準備→最適化→反映の順を変えず、31 組の短い Run で全 scalar の点を一致させる。target の式の共通の関数は実空間の値だけを受ける | [321 Agent 共通のトピック別まとめ](../wiki/concepts/framework/321_agent_core.md) の 231・232 行（RFD0125 §4 D5・D11・D13・D17） | 対象外 |
| P3 | 既存部品の働き | 学習器の更新の速さは、Release で、着手前に保存した実行体と直した後の実行体を交互に 3 巡以上流し、更新 1 回あたりの実時間の中央値が直す前の最大値を超えないことで確かめる | [321 Agent 共通のトピック別まとめ](../wiki/concepts/framework/321_agent_core.md) の 233 行（RFD0125 §4 D16） | 対象外 |
| P4 | 既存部品の働き | DQN の前後比較の組は、RFD0128 §6.4 の 34 構成に RFD0207 の受入 A13 の 3 組を足した 37 構成。条件は seed 1、8 lane、8,704 experience、決定的 backend、FP32。RFD0207 の実装で、この 37 構成を流す `validation.py` と入力が作業ツリーの `.scratch/rfd0207/` に作られた（追跡していない） | [RFD0207](0207_dqn_small_fixes_and_refactors_10rfd.md) §7 の A13、[RFD0128 の検証資材](../../src/core/base/testdata/rfd0128/README.md) の「基準と入力」、`.scratch/rfd0207/validation.py` の有無（2026-11-30 に `ls` で確かめた） | 対象外 |
| P5 | 既存部品の働き | RND の設定キー・式・統計を変えるときは、RND 無効・whiten の累積・whiten の直近重み・`variance_feedback`・`collect_errors` に当たる 5 構成で、同 seed・決定的モードの全 scalar の点を一致させる。読むだけの採点を挟んでも `Estimate`・`Learn`・`Diagnostics` は変わらない。`variance_feedback` の中身と checkpoint の書式は変えない | [321 Agent 共通のトピック別まとめ](../wiki/concepts/framework/321_agent_core.md) の 229・230・235・239 行、[RFD0191 の検証資材](../../src/core/base/testdata/rfd0191/README.md) の「既存挙動の比較」 | 対象外 |
| P6 | 既存部品の働き | 窓の規則の検証資材は、短縮 6 構成（`run_validation.py`）と、LunarLander の窓の 3 Run（`run_current.py`。action_change・episode_end・variable）を持つ | [RFD0104 の検証資材](../../src/core/base/testdata/rfd0104/README.md) の「入力と既定の等価性」「公開経路と smoke」 | 対象外 |
| P7 | 過去の判断 | IQN＋UQE の行動の score は、同じ forward の risk の問い合わせの平均で、追加の forward をしない | [ADR 0019](../adr/0019-iqn-uqe-score-without-extra-forward.md) | 対象外 |
| P8 | 過去の判断 | Learner の設定全体を Actor へ渡す形は退けた（ADR 0036）。Actor Q ヒントは常に 5 列で、列の数をモードで変えない（ADR 0075） | [ADR 0036](../adr/0036-actor-q-hint-three-columns-munchausen.md)、[ADR 0075](../adr/0075-actor-q-hint-five-columns-carry-per-head-values.md) | 対象外 |
| P9 | 過去の判断 | Network は合わせた Q を出さず、DQN 側の 1 つの関数（`DecomposedValueCombiner::Combine`）が外的・内的の Head から合わせる。新しい方策や診断の forward を足すときは、Head の出力に結合を当ててから `q`・`q_dist` を読む | [ADR 0074](../adr/0074-intrinsic-value-head-lives-in-primary-network-as-composite-head.md)、[324 DQN のトピック別まとめ](../wiki/concepts/framework/324_dqn.md) の 270 行 | 対象外 |
| P10 | 過去の判断 | RFD0125 は、Munchausen の評価を基底の 1 つの関数にした（D10）。進行を「関数を受け取る 1 つの補助」にして分布ごとの違いを渡す形は退けた（target と要素誤差が仮想関数の上書きの型だから） | [RFD0125](0125_dqn_learner_update_skeleton_10rfd.md) の 188 行（D10）・423 行（退けた案） | 対象外 |
| P11 | 過去の判断 | RND の設定キーの置き場は段階とモードの名前空間で決めた（ADR 0088）。`SuppressesBonus` は、次に採点する batch の内的報酬を 0 にするかを返す公開の口である（RFD0191 §8.4） | [ADR 0088](../adr/0088-rnd-config-is-scoped-by-stage-with-per-mode-namespaces.md)、[RFD0191](0191_rnd_raw_error_and_recent_learning_10rfd.md) の 703 行 | 対象外 |
| P12 | 過去の判断 | `BatchUpdateResult::GetScalar` の整理（RFD0122 D6）は、名前を解析して受ける群を群ごとの関数にして今の順で先に引き、直接比べる鍵を、鍵と値の作り方を 1 行ずつ並べた 1 つの表から引く形にした。直接比べる鍵も群ごとの関数に分けて中を if の連鎖のままにする形は退けた（鍵の重複や届かない分岐が機械で見つからない） | [RFD0122](0122_small_refactor_and_test_gap_fixes_10rfd.md) の 135 行（D6）、[321 Agent 共通のトピック別まとめ](../wiki/concepts/framework/321_agent_core.md) の 137・138 行 | 対象外 |
| P13 | 事実 | `iqn_risk_query` は、IQN の行動選択では、どの呼び出しでも真で渡る（Actor の 2 か所は `true`、TempoRL の `SelectFromValues` は既定の `true`、Learner は IQN のとき真の `iqn`）。IQN でないときは、条件 `quantile_mode == iqn && iqn_risk_query` が偽になるので値が効かない | [dqn_actor.cpp](../../src/algo/dqn/src/dqn_actor.cpp) の 1396・1413〜1416・1599〜1601・1702 行、[dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp) の 2793 行 | 対象外 |
| P14 | 事実 | PER が有効なとき、知らない `replaybuffer.` の鍵は sampler の `GetScalar` へ渡る。sampler は優先度の合計が 0 以下なら鍵を見ずに NaN を返し、0 より大きければ値なしを返す。PER が無効なら、14 個の一覧にない鍵は値なしになる | [replay_buffer_impl.cpp](../../src/core/base/src/replay_buffer_impl.cpp) の 1164〜1177・2250〜2255 行 | 対象外 |
| P15 | 事実 | `statistics.mode = variance_feedback` と `error_norm.mode = none` の組は、設定の検証で止まらない。この組では、`error_norm.none.warmup_steps` は採点にも待ちの INFO にも使わず、`SuppressesBonus` は false を返す。変更前の特性テストで、predictor の待ちの開始と終了だけが出ることを確認した | 変更前の [intrinsic_rnd.hpp](../../src/core/base/src/intrinsic_rnd.hpp) の `UsesRawError` と [intrinsic_rnd.cpp](../../src/core/base/src/intrinsic_rnd.cpp) の `Estimate`・`SuppressesBonus` | 対象外 |
| P16 | 事実 | 窓の規則 3 つは、slot ごとの検査の順が違う。判断で区切る規則は、判断のフラグ（offset が 1 以上）を dummy より先に見て、行動の不一致をエラーにする。行動の変化で区切る規則は、dummy を先に見て、不一致でそこまでの長さを返す。エピソードの終わりで区切る規則は、行動を見ず、行動の比べ方も作らない。どれも上限の検査と dummy のエラーの文言が同じ | [replay_buffer_impl.cpp](../../src/core/base/src/replay_buffer_impl.cpp) の 29〜128 行 | 対象外 |
| P17 | 事実 | hard target の行動選択 3 か所のうち、分解の目標値は β で合わせる実行器を作って渡し（2783〜2785 行）、ほかの 2 か所は `NetworkForwardExecutor` から β なしの `DqnForwardExecutor` への暗黙の変換で渡す（2307・2672 行） | [dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp) の 2301〜2310・2668〜2673・2781〜2786 行 | 対象外 |
| P18 | 事実 | Munchausen の評価の 2 つの写しは、capture の行数の検査のエラー文が違う（`Munchausen target capture expected rows=` と `Decomposed Munchausen target capture expected rows=`）。行の対応付けは、分解の側では current と next の件数が同じなので、同じ値になる | [dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp) の 2206〜2221・2732〜2743 行 | 対象外 |
| P19 | 事実 | DQN のテストは、`SelectAction` に `NetworkForwardExecutor` を渡して暗黙の変換に頼る（例: [dqn_actor_test.cpp](../../src/algo/dqn/src/dqn_actor_test.cpp) 707・771 行）。検索語 `SelectAction(` で、dqn_actor_test.cpp に 17 行、dqn_learner_test.cpp に 1 行、dqn_fixture_test.hpp に 2 行（代役の上書き） | `git grep -c "SelectAction(" -- 'src/algo/dqn/src/*_test.cpp' 'src/algo/dqn/src/*_test.hpp'`（2026-11-30） | 対象外 |
| P20 | 事実 | SIL（RFD0201）が足した経路は、本書が寄せる写しを増やしていない。下限損失は current の値を使い（2889〜2905 行）、上位エピソード記憶の Replay は元の Replay を包むだけで、窓の規則と PER の鍵を持たない | [dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp) の 1054〜1081・2889〜2905 行、[replay_buffer_impl.cpp](../../src/core/base/src/replay_buffer_impl.cpp) の 3000〜3066 行 | 対象外 |
| P21 | 過去の判断 | RFD0078 は「公開 ReplayBuffer API のシグネチャ、設定キー、replay item key の符号化、sampling 分布、`Size()` の意味、PER の完成と eviction の ready の基準は変更しない」とした。318 のトピック別まとめが変えるときの条件として持つ。境界の計算を内部の責務として集約する RFD0078 の直しの範囲の線である | [RFD0078](done/0078_replay_frame_history_integrity_10rfd.md) の 206 行、[318 RL 共通のトピック別まとめ](../wiki/concepts/framework/318_rl_core.md) の 202 行 | 対象外 |
| P22 | 事実 | 探索の ε が `std::numeric_limits<float>::epsilon()` 以下なら、`MakeEpsilonGreedyAction` は乱数を引かずに greedy の行動を返す | [dqn_actor.cpp](../../src/algo/dqn/src/dqn_actor.cpp) の 831〜839 行 | 対象外 |
| P23 | 事実 | step 診断の部品は、`LearnerConfig` から `ActorQHintConfig` を作って持つ（Munchausen・TBO・分解・外的の bootstrap）。ヒントを出すかは `DqnComponentAssembler::CreateActor` が `use_per` と初期優先度のモードから決め、`Actor` の構築に真偽で渡す | [dqn_assembler.cpp](../../src/algo/dqn/src/dqn_assembler.cpp) の 84〜85・378〜382 行 | 対象外 |
| P24 | 過去の判断 | ADR 0036 は、Actor へ渡す `ActorQHintConfig` が共通型 `MunchausenConfig` を `munchausen` として持ち、TBO の設定を併せて持つと決めた。判断の中身は、Actor へは Learner の設定全体でなく、共通型の Munchausen の設定と TBO を渡すことである | [ADR 0036](../adr/0036-actor-q-hint-three-columns-munchausen.md) の 13・22 行 | 対象外 |

## 3. 現状（2026-11-30 に確かめた）

行番号は 2026-11-30 の作業ツリー（`96b82055`）のものである。課題の本文の行番号は、RFD0182・RFD0207・RFD0201 のコミットでずれている。

### 3.1 UQE の問い合わせ・score・探索（0e98cb）

- τ の問い合わせ: `UQEActionPolicy::MakeUQEActionInfo`（[dqn_actor.cpp](../../src/algo/dqn/src/dqn_actor.cpp) 1112〜1302 行、191 行・11 引数）の 1139〜1176 行が、診断の固定 midpoint・全範囲（非 spatial の Thompson）・lane ごとの下限（tail か点か）・時間の値の tail・時間の値の点の 5 分岐を持つ。点の本数は、可視化用の全範囲の問い合わせを併用するとき 1、それ以外は `tau_rule.num_taus`。`MakeValueQueryTaus`（1355〜1374 行。基底と UQE）が、同じ「下限の取り方」と「tail か点か」を別に書く（点の本数は常に `num_taus`）。
- score: `MakeUQEActionInfo` の 1215〜1224 行（IQN なら risk の平均、lane ごとの τ なら `MakeVectorizedUQEValues`、それ以外は `MakeUQEValues`）と、`UQEActionPolicy::MakeActionScores`（1392〜1407 行）が別に書く。`MakeActionScores` は spatial のとき `GetSpatialTauTensor` を取り直し、`selection_taus` は Thompson のときだけ使う。
- 探索（greedy の行動に、spatial なら lane ごとの ε、そうでなければ今の ε を当てる）: 994〜998 行（`EpsilonGreedyActionPolicy::SelectAction`）、1238〜1242 行（`MakeUQEActionInfo`）、1387〜1389 行（`ActionPolicy::SelectFromValues`）、1418〜1420 行（`UQEActionPolicy::SelectFromValues`）の 4 か所。lane ごとの ε は、UQE の方策が UQE 用の ε を、`EpsilonGreedy` が通常の ε を使う（`GetSpatialEpsilonTensor` の 3 つ目の引数）。
- 診断の組み立て（margin の比、full query との不一致、行動ごとの margin）: 1259〜1300 行。
- 検索語と件数: `MakeUQEActionInfo` の呼び出し 5（1311・1313・1339・1343・1352 行）、`MakeActionScores(` の呼び出し 3（1416・1599・1600 行）、`SelectFromValues(` の呼び出し 2（1702 行と dqn_learner.cpp 2793 行）、`iqn_risk_query` はテストを除く `src` に 11 行（dqn_actor.cpp 7、dqn_actor.hpp 4）、`MakeEpsilonGreedyAction(` は dqn_actor.cpp に 10 行（定義 2、呼び出し 8）。
- `iqn_risk_query` は値が効かない（P13）。

### 3.2 行動側の診断の読み出し（e80c7b）

- `DQNActionInfo::GetScalar`（[dqn_actor.cpp](../../src/algo/dqn/src/dqn_actor.cpp) 392〜685 行、294 行）が、上から順に、価値の分解の行動選択の群（394〜410 行）、schedule の 4 値（411〜414 行）、skip（416〜457 行）、snapshot（458〜465 行）、IQN の方策の診断（467〜496 行）、分位の裾（498〜568 行。p90 の計算を中に持つ）、エピソード開始時の margin（570〜639 行）、行動別の UQE（641〜684 行）を引き、どれにも当たらなければ `BatchActionInfo::GetScalar` へ渡す。
- 「指定した行動を除いた最大値」は 626〜637 行と 666〜678 行の 2 か所（検索語 `other_values.max(1)` で 2 行）。
- skip の群は、鍵の種類を 3 つの真偽と鍵の比較で表し、まとめた値の並びの位置を入れ子の三項演算子で決める（416〜419・437・452〜455 行）。

### 3.3 Actor の設定（fa1be2）

- `ActorQHintConfig`（[dqn_actor.hpp](../../src/algo/dqn/src/dqn_actor.hpp) 227〜236 行）は `munchausen`・`use_tbo`・`tbo_epsilon`・`gamma`・`decomposed`・`beta`・`extrinsic_bootstrap_mode`・`intrinsic_gamma` を持つ。
- `dqn::Actor` はこの設定で、行動の forward に掛ける β と合わせた Q を作るか（[dqn_actor.cpp](../../src/algo/dqn/src/dqn_actor.cpp) 1559〜1562 行）、価値の分解の診断を作るか（1586〜1611 行）、`effective_gamma`・`effective_intrinsic_gamma`・Munchausen の値（1613〜1616 行）を決める。ヒントを作るのは 1619〜1630 行で、出すかは別の引数 `emit_actor_q_hint`（1431・1438 行）が決める。
- 構築: DefaultDQN（[default_dqn_agent.cpp](../../src/algo/dqn/src/default_dqn_agent.cpp) 928〜935 行）、Rainbow（[rainbow_agent.cpp](../../src/algo/dqn/src/rainbow_agent.cpp) 125 行。`munchausen` と `gamma` だけ）、step 診断（P23）。
- 検索語と件数（`src` と `docs/design`）: `ActorQHintConfig` 17 行（本体 11、テスト 4、設計 200 jp・en 各 1）、`emit_actor_q_hint` 7 行（本体 5、設計 200 jp・en 各 1）、`actor_q_hint_config_` 9 行。

### 3.4 RND の方式の分岐（7c9e47）

- `RndNoveltyEstimator` の中で方式を見る箇所は、構築（[intrinsic_rnd.cpp](../../src/core/base/src/intrinsic_rnd.cpp) 688〜692 行）のほかに 4 つ: `Estimate` の待ちの通知（789〜793 行）、`EstimateWithoutUpdate` の倍率の条件（825〜826 行）、`GetMultiplierClipping`（841〜853 行）、`SuppressesBonus`（855〜858 行）。checkpoint の書式の照合（926・946・948 行）は数えない。
- 倍率を 1 にする条件: 更新する側は `WhitenStatistics::UpdateStatistics`（297〜318 行）と `VarianceFeedbackStatistics::Estimate`（336〜353 行。350 行の、lane ごとの件数による mask）。読むだけの側は外側の 825〜827 行と、`StandardizeWithoutUpdate`（235〜242 行、489〜502 行）。読むだけの側は、今の件数 1 つで batch の全 lane を判定する。
- predictor の待ちの件数を、`WhitenStatistics::predictor_warmup_steps_`（216・324 行）、`VarianceFeedbackStatistics` の基底の `warmup_steps_`（401 行）、外側の `config_.predictor.warmup_steps`（789・825・878 行）が持つ。基底の `warmup_steps_` と `IsWarmingUp` は、whiten では誤差の段階の待ち（213〜214 行）を、`variance_feedback` では predictor の待ち（401 行）を指す。
- 検索語と件数（intrinsic_rnd.cpp）: `config_.UsesRawError()`・`config_.statistics.mode`・`config_.error_norm.` のどれかに当たる行は 13 行（790〜793・826・843・847・848・851・857・926・946・948 行）。

### 3.5 合わせた Q（8eff2e）

- `if (config_.intrinsic.decomposed) DecomposedValueCombiner::Combine(...)` が [dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp) の 630 行（replay fit）、699・704 行（Noisy の probe）、809 行（policy churn）、2266 行（QR・IQN の current）、2982 行（TD の current）の 6 か所にある。Agent の可視化用の forward（[default_dqn_agent.cpp](../../src/algo/dqn/src/default_dqn_agent.cpp) 858 行）にも 1 か所ある。
- もう 1 つの道は `DqnForwardExecutor`（[dqn_math.hpp](../../src/algo/dqn/src/dqn_math.hpp) 253〜265 行）で、構築で受けた β があれば forward のあとに合わせる。Actor（[dqn_actor.cpp](../../src/algo/dqn/src/dqn_actor.cpp) 1560 行）と分解の目標値の hard target（dqn_learner.cpp 2783 行）が使う。構築子は 1 引数でも呼べて explicit でないので、暗黙の変換に頼る呼び出しがある（P17・P19）。

### 3.6 分解の目標値（5cef87）

- `Learner::MakeDecomposedTargets`（[dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp) 2708〜2811 行）は基底の非仮想の関数で、`quantile_mode` の比較を 2 つ（2714・2715 行）持ち、そこから作った `quantiles`・`iqn` で値の鍵、平均、gather、score、τ の追加を分ける。
- Munchausen の評価の写し: `Learner::ForwardMunchausenValues`（2186〜2239 行）と、`MakeDecomposedTargets` の 2726〜2761 行。違いは、読む出力が 1 つか 2 つか、TempoRL の 2B 行を扱うか（分解は TempoRL と併用できない）、エラー文（P18）。
- hard target の行動選択の写し: `QuantileLearnerBase::SelectTargetActions`（2301〜2310 行）、`Learner::MakeTarget`（2668〜2673 行）、`MakeDecomposedTargets`（2781〜2786 行）の 3 か所。渡す実行器が違う（P17）。
- 可塑性の target capture の切り出し位置を書く箇所は 3 つ（2220〜2221・2546〜2547・2741〜2742 行）。更新の初めに戻す箇所（1893〜1894 行）は別にある。
- 検索語と件数: `ForwardMunchausenValues(` は定義 1・呼び出し 2（2318・2654 行）、`target_policy_->SelectAction(` は 3 行、`plasticity_.target_capture_offset =` は 4 行（戻す 1、書く 3）、`target capture expected rows=` は 2 行。

### 3.7 窓の規則と PER の鍵（2c251b）

- 窓の規則: `DecisionWindowRule`・`ActionChangeWindowRule`・`EpisodeEndWindowRule`（[replay_buffer_impl.cpp](../../src/core/base/src/replay_buffer_impl.cpp) 44〜128 行）が、上限の検査（文言も同じ）、上限の値、slot を進めてフラグを読むループ、dummy のエラー（文言も同じ）、終端で `offset + 1` を返す行をそれぞれ持つ。違いは P16。公開の factory が 3 つあり（149〜162 行。宣言は [replay_buffer.hpp](../../src/core/base/include/anet/replay_buffer.hpp) 28〜34 行）、選ぶ側は設定の文字列で呼び分ける（[dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp) 1018〜1026 行）。
- 窓の規則の `GetMaxLength` は、Sample の中で行ごとに呼ばれる（replay_buffer_impl.cpp 1278 行）。CPU の整数の行動は、slot ごとに tensor を作らずに比べる（29〜41 行）。
- PER の鍵: 既知の鍵 14 個の一覧（`IsPerScalarKey`、2187〜2210 行）。完成待ちの統計の 7 個は、`DefaultReplayBuffer::GetScalar`（2213〜2255 行）の入口の条件式（2222〜2225 行）と個別の分岐（2229〜2239 行）にもう一度ずつ出る。2 個は facade（2243〜2250 行）、5 個は sampler の `GetScalar`（1164〜1177 行）で分岐する。
- 検索語と件数: `Create(Decision|ActionChange|EpisodeEnd)WindowRule`（正規表現、表の下の「窓の factory」）は `src` と `docs/design` に 23 行（replay_buffer.hpp 3、replay_buffer_impl.cpp 3、dqn_learner.cpp 3、replay_buffer_test.cpp 10、設計 150 jp・en 各 2）。`Invalid window: dummy slot inside window` と `Invalid window limit` は replay_buffer_impl.cpp に 3 行ずつ。`IsPerScalarKey` は 2 行。

検索「窓の factory」（正規表現）:

```text
git grep -n -E "Create(Decision|ActionChange|EpisodeEnd)WindowRule" -- src docs/design
```

## 4. 未決表

| 番号 | 論点 | 暫定の既定 | 理由と依存 |
|---|---|---|---|
| U1 | 0e98cb の部品の分け方 | 方策に 3 つの部品を置く。(1) τ の問い合わせ: 「下限の取り方（全範囲・lane ごと・時間の値）、tail か点か、本数」から risk の τ を作る関数を UQE の方策に 1 つ置き、`MakeUQEActionInfo` の 5 分岐と `MakeValueQueryTaus` が呼ぶ。診断の固定 midpoint と、点の本数（全範囲の問い合わせの併用で 1）は呼ぶ側が渡す。(2) score: `MakeUQEActionInfo` の 3 分岐と `MakeActionScores` を 1 つの関数にする。lane ごとの τ は、抽選済みの `selection_taus` があればそれを使い、無いときだけ `GetSpatialTauTensor` を引く。(3) 探索: 「greedy だけを求められたら greedy の行動、spatial なら lane ごとの ε、そうでなければ今の ε」を 1 つの関数にし、4 か所が呼ぶ。UQE 用の ε を使うかは方策の種類で決める。`iqn_risk_query` を宣言・定義・呼び出しから消す。診断の組み立て（margin の比・不一致・行動ごとの margin）を関数に出す。`SelectAction` の 8 つの引数の形は変えない | 課題の対応方針のとおり。乱数を引く呼び出し（`GenerateTaus` と `MakeEpsilonGreedyAction`）の順と回数、forward の数は変えない（P1）。(3) で greedy だけのときに探索を当てない形は、`MakeUQEActionInfo` の今の形（ε を 0 にして当てる）と同じ結果で、乱数も引かない（P22）。(2) の `selection_taus` は、spatial の方策では同じ step の `GetSpatialTauTensor` と同じ値（τ のラダーは `UpdateSchedule` でだけ進む）。`iqn_risk_query` を消しても結果は変わらない（P13）。IQN の score を risk の平均にする線は保つ（P7）。引数の束ねは範囲外（§1.3） |
| U2 | e80c7b の分け方 | RFD0122 D6 と同じ形にする。名前を解析して受ける群（価値の分解の行動選択、skip の接頭辞、行動ごとの full Q の margin、エピソード開始時の margin、行動別の UQE）は群ごとの関数にし、今の順で先に引く。各関数は、自分の群の鍵でなければ値なしを返す。どの群にも当たらなければ、直接比べる鍵（schedule の 4 つ、skip の 5 つ、snapshot の 2 つ、IQN の方策の 2 つ、分位の裾の 5 つ）を、鍵と値の作り方を 1 行ずつ並べた 1 つの表から引く。表の鍵がどの群の解析にも当たらないこと（群を先に引いても、今と同じ群に届くこと）を、特性テストで確かめる。表に同じ鍵を 2 行書いたら、ビルドかテストで止まる（手段は実装計画で決める）。skip の値の位置を決める式は 1 つの関数にする。「指定した行動を除いた最大値」は 1 つの関数にして、margin と UQE の 2 か所が呼ぶ。分位の裾の p90 の計算は、`AttachQuantileTailPolicyDiagnostics` の隣の関数へ出す。鍵の名前、返す値、止まる条件と文言、群を引く順は変えない。直す前に、認識する鍵の全部を、値がある状態と無い状態で引く特性テストを足し、今のコードで通す | P12（同じ読み出しの整理で選んだ形と、退けた形）。課題の対応方針は「群ごとの private 関数」だが、直接比べる鍵まで群ごとの関数に分けると、P12 が退けた形になる。群を引く順を保つのは、先に当たった群が返す作りなので、順を変えると結果が変わりうるため（P1）。今は直接比べる鍵の一部が群より前にあるが、表の鍵と群の解析が重ならなければ、表を後に引いても届く先は変わらない。top-2 で作る別の書き方は範囲外（§1.3） |
| U3 | fa1be2 の分け方と名前 | 2 つの設定にする。行動選択に使う行動価値の設定 `ActorActionValueConfig`（`munchausen`・`use_tbo`・`tbo_epsilon`・`gamma`・`decomposed`・`beta`・`intrinsic_gamma`）と、ヒントの設定 `ActorQHintConfig`（ヒントを出すか、`extrinsic_bootstrap_mode`）。`Actor` の構築は、今の真偽の `emit_actor_q_hint` と `ActorQHintConfig` に代えて、この 2 つを受ける。`ResolveActorQHintValues` と step 診断の部品は 2 つを受ける。ヒントを出すかは、今と同じく `DqnComponentAssembler::CreateActor` が決めてヒントの設定に入れる。Rainbow は `ActorActionValueConfig` に `munchausen` と `gamma` を入れる。ヒントを出す条件は DefaultDQN と共通で、PER が有効で初期優先度のモードが `actor_approx` の場合とする。設定キーは変えない（内部の構造体だけ） | 課題の対応方針のとおり。ヒントを出すかを決める箇所と、step 診断がヒントの設定を作る箇所は今のまま（P23）。名前は、用語集の「Actor」（行動選択の部品）と「Actor Qヒント」、用語集の定義が使う「行動価値」に合わせた（「value」だけの名前は、用語集が避ける語の value branch・value scale と紛れる）。Learner の設定全体を Actor へ渡す形にはしない（P8）。ヒントの列の数は変えない（P8）。ADR 0036 が持ち主として名指す `ActorQHintConfig` から、Munchausen と TBO の欄が `ActorActionValueConfig` へ移る。Actor へ渡すのが共通型の Munchausen の設定と TBO であるという判断（P24）は変わらないので、新しい ADR は起こさず、ADR 0036 の先頭に注記を足す（U13）。Munchausen・TBO・分解の値は、ヒントの式も使うが、行動の forward と診断が先に使う値なので行動選択の側に置き、ヒントの式へは構築で渡す |
| U4 | 7c9e47 の口 | `RndStatistics` に、次を答える関数を置く。(1) 今の件数で倍率が有効か、(2) 誤差から倍率を作る（統計を更新しない。件数を引数に取る）、(3) clip を当てるかと上限、(4) 次の batch のボーナスを 0 にするか、(5) 知らせる待ちの並び（設定キーと件数。今の順の predictor の待ち、誤差の段階の待ち）。`RndNoveltyEstimator` は方式を見ずにこれを呼ぶ。`WhitenStatistics::UpdateStatistics` も (2) を使い、倍率の条件を 1 か所にする。誤差の段階の待ちと predictor の待ちは別の名前で持つ。`variance_feedback` と `error_norm.mode = none` の組の今の動き（P15）は、`variance_feedback` の統計がそのまま答える。INFO の文言と出る順、読むだけの採点の判定（今の件数 1 つで全 lane）、更新する採点の判定（lane ごとの件数）、checkpoint の書式は変えない。`Learn` の predictor の待ちの判定（878〜879 行）は方式によらないので外側に残す | 課題の対応方針のとおり。P5（5 構成の一致、読むだけの採点と更新の一致、`variance_feedback` の中身と書式）、P11（`SuppressesBonus` の口は変えない）。組の扱いを直すのは挙動を変えるので範囲外（U10） |
| U5 | 8eff2e の 2 案 | 課題の 2 案のうち「Learner に、出力に合わせた Q を足す（分解でなければ何もしない）関数を 1 つ置き、6 か所が呼ぶ」案にする。`DqnForwardExecutor` の構築子は explicit にし、暗黙の変換に頼る呼び出し（dqn_learner.cpp 2307・2672 行と、テストの呼び出し。P19）は、β なしの実行器を明示して作る。Agent の可視化用の forward の 1 行は残す | Learner の forward は `NetworkModel` を通して学習の状態と capture を扱う（例: 2265 行）ので、`DqnForwardExecutor` に通す案は呼び出しの形と forward の経路を変え、forward の順と AMP の範囲の端を確かめる範囲が広がる（P2）。関数 1 つの案は計算も呼ぶ位置も変えない。結合を当ててから読む線（P9）を 1 か所で守れる。Agent の 1 行は範囲外（§1.3） |
| U6 | 5cef87 の形 | 課題の対応方針のとおり。`ForwardMunchausenValues` は読む出力の鍵を並びで受け、鍵ごとの current と next を返す。`MakeDecomposedTargets` はそれを使う。capture の行数の検査のエラー文は、呼ぶ側ごとの今の文言を保つ（呼ぶ側が見出しを渡す。P18）。hard target の行動選択は基底の Learner の関数 1 つにし、3 か所が呼ぶ。β で合わせる実行器を使うかは呼ぶ側が渡す（P17）。分布ごとの違い（選んだ行動の値、平均、risk の score）は、今ある仮想関数の型のまま派生に置き、関数を受け取る補助にはしない。capture の行範囲の確定は従来の分岐ごとに行い、確定値を書き込む箇所を 1 つにする（更新の初めに戻す箇所は残す）。`MakeDecomposedTargets` の本体から「分布を持たない」の比較を消す。IQN の τ の扱いは、`QuantileLearnerBase::MakeTarget` と同じ判定を使う | P2（乱数と forward の順、target の式は実空間）、P10（関数を受け取る補助は退けた）。切り出し位置と件数は、今の 3 か所の処理の最終値を保つ。TempoRL は target capture が指定されれば、Munchausen が無効、online、online_reuse のときも件数 B・開始 0 を設定し、target のときは件数 B・開始 B を設定する。通常と価値分解は各経路で先行する capture の有無と検査結果を保つ。エラー文を保つのは P1 |
| U7 | 2c251b の窓の規則と公開の factory | 走査の骨格を 1 つのクラスにし、規則ごとの差は「slot ごとに、続ける・ここで閉じる（長さ）・不正（エラー）」を返す小さな判定にする。判定の中の検査の順は、規則ごとの今の順を保つ（P16）。行動の比べ方は、行動を見る規則だけが作る。CPU の整数の行動を slot ごとに直接比べる今の速い比べ方は残す。上限の検査と dummy のエラーの文言は 1 か所にする（文言は今のまま）。上限が有効な場合に公開の規則の種類を検査する。公開の factory は 3 つを 1 つにし、規則の種類を列挙で受ける（§9 の草案。`SampleWindowRuleKind` と `CreateSampleWindowRule`）。選ぶ側（dqn_learner.cpp）は設定の文字列から種類を選ぶ（`learner.skip.target_window` の値は、設定の読み取りが `decision`・`action_change`・`episode_end` のどれかに限っている。[default_dqn_agent.hpp](../../src/algo/dqn/src/default_dqn_agent.hpp) 626〜627 行）。上限が 1 未満のときの止め方と文言は今のまま。旧い 3 つの名前は残さない | 課題の対応方針のとおり。P16（検査の順を変えると、dummy と判断が同じ slot にあるときなどのエラーと長さが変わりうる）。`GetMaxLength` は Sample で行ごとに通る（§3.7）ので、比べ方を変えない。P21 の線は RFD0078 の直しの範囲の線で、窓の factory を変えない制約ではない。sampling の分布・item key・ready の基準は変えない。クリーンブレークなので別名を残さない |
| U8 | 2c251b の PER の鍵 | 14 個の鍵を、鍵と「値を返す関数」の 1 つの表にし、既知の鍵の一覧は表から導く。facade が答える 9 個（完成待ちの統計 7 個、facade の 2 個）の行は、今の排他と「持ち主が無ければ NaN」を写す。sampler が答える 5 個の行は、PER が有効なら sampler の `GetScalar` へ渡し、無効なら既知キーの値なしを表す NaN を返す。sampler の分岐は残す。表に無い鍵の扱い（P14）は今のまま（PER が有効なら sampler へ渡し、無効なら値なし）。鍵の文字列は変えない。直す前に、14 個と知らない `replaybuffer.` の鍵 1 つを、PER 無効、PER 有効で優先度の合計が 0、PER 有効で `actor_approx` の完成のあと、の 3 つの状態で引く特性テストを足し、今のコードで通す | 課題の対応方針のとおり。表に無い鍵を表で先に値なしにすると、P14 の今の返り値（PER 有効で合計 0 のときの NaN）が変わる。sampler の鍵を sampler の型の口に移す案は、内部の口（`ReplayPriorityStore`）とテストの代役（[replay.cpp](../../src/core/base/src_testing/replay.cpp)）まで変えるので、小さい方を既定にした |
| U9 | 範囲外の候補（PER の知らない鍵） | PER が有効で優先度の合計が 0 以下のとき、知らない `replaybuffer.` の鍵に NaN を返す今の動き（P14）を、どの状態でも値なしにそろえる仕事を、新しい課題の候補にする（工程末の起票の候補で開発者が選ぶ） | §1.3。購読の書き間違いの WARN が、Run の始めだけ出ない |
| U10 | 範囲外の候補（RND の組） | `statistics.mode = variance_feedback` と `error_norm.mode = none` の組を、設定の検証で止めるか、意味を決める仕事を、新しい課題の候補にする | §1.3。P15 |
| U11 | 課題どうしの実装の順 | e80c7b（特性テストから）→ 0e98cb → fa1be2 → 8eff2e → 5cef87 → 7c9e47 → 2c251b（窓の規則、PER の鍵の特性テスト、PER の鍵）の順にする | e80c7b と 0e98cb は同じファイルで、読み出しの特性テストを先に入れると、0e98cb の直しが診断の値を変えないことも同じテストで見られる。fa1be2 は `Actor` の構築の口を変えるので、行動選択の中身の直しのあとにする。5cef87 は 8eff2e の関数を使う。基盤の 2 件は DQN の直しと独立で、最後にまとめて基盤のテストを通す |
| U12 | 前後比較の組 | 基準の実行体は、本書の変更を入れる直前の作業ツリーから、Debug と Release で作って保存する。比較は全部を入れたあとに 1 回行い、合わなければ課題ごとに戻して原因を絞る（実装計画に書く）。組は §7 の A10・A11 のとおり。分解の組は、LunarLander の比較用連鎖を `run.@rnd` と検証用 profile に固定して SIL を外し、 `DefaultDQNAgent.intrinsic.value_mode = decomposed` と `skip.enabled = false` を指定し、TD・QR・IQN × Munchausen（無効・`target`・`online`・`online_reuse`）× `learner.intrinsic.extrinsic_bootstrap_mode`（`combined`・`extrinsic`）× TBO（無効・有効）の 48 組にする | P2・P4・P5・P6。5cef87 の対応方針が、31 組に分解の組（TD・QR・IQN × Munchausen の方式 × `extrinsic_bootstrap_mode` × TBO）を足すとしている。94 構成を比較する。時間が足りない場合は、比較を完了した構成、片側だけを実行した構成、未実行と未確認の変更を報告に残す |
| U13 | 文書の追随 | 設計 200 の `ActorQHintConfig` の文（jp 271 行、en 272 行）を、U3 の 2 つの設定の形に直す。設計 150 の窓の規則の 2 段落（jp 220・224 行、en 221・225 行）の factory の名前を、U7 の名前に直す。英訳は和文を直したあとに `$anet-translate-docs` でファイルを指定して追随させる。ADR 0036 の先頭に、Munchausen と TBO の欄を持つ構造体が `ActorActionValueConfig` になったことと、判断は変わらないことの注記を 1 つ足す（本文は書き換えない）。過去の RFD・実装記録・課題記録は過去の記録なので直さない。wiki のトピック別まとめは道具が作る節を持つので手で直さない | クリーンブレーク（旧い名前を現用の文書に残さない）。過去の記録を書き換えない。ADR は本文を書き換えず、あとの変更を先頭の注記で知らせる（P24） |

## 5. 等価の線

本書はどの課題でも挙動を変えない（§1.2）。課題ごとに、前後で同じであることを確かめる値を挙げる。どれも §7 の受入で確かめる。

| 課題 | 同じであること |
|---|---|
| 0e98cb | 行動、`uqe_values`・`full_q_*` の aux、`iqn_policy_diagnostics`、`selection_taus`、乱数（τ の抽選と ε の抽選）を引く順と回数、forward の数 |
| e80c7b | 認識する鍵の全部の返り値（値・NaN・値なし）、止まる条件と文言、群を引く順 |
| fa1be2 | 行動の forward の β、診断と Trace が読む割引率と Munchausen の値、ヒントの 5 列、ヒントを出す Actor の組 |
| 7c9e47 | `Estimate`・`EstimateWithoutUpdate`・`Learn` の戻り値、`Diagnostics` の値、`SuppressesBonus`、待ちの INFO の文言と順、checkpoint の中身 |
| 8eff2e | 6 か所の forward の出力、hard target の行動 |
| 5cef87 | target・要素誤差・Munchausen の診断の値、forward と τ の抽選の順、可塑性の target の特徴の切り出し、エラー文 |
| 2c251b | 窓の長さと、エラーの文言と時機、Sample の結果と乱数、PER の 14 個と知らない鍵の返り値 |

## 6. 実装契約

### 6.1 変えるもの

§4 の U1〜U8 の既定のとおり。触るファイルは `src/algo/dqn/src` の本体とテスト、`src/core/base/src/intrinsic_rnd.cpp`・`replay_buffer_impl.cpp` とそのテスト、`src/core/base/include/anet/replay_buffer.hpp`、設計 200・150（jp・en）、ADR 0036 の先頭の注記である（U13）。

### 6.2 変えないもの（本当の制約か）

- 設定キー、メトリクスの名前と値、checkpoint の形式、ログと WARN・ERROR の文言・順・回数、乱数の消費の順、forward の数と順、AMP の範囲の端、Agent が記録する設定（P1・P2）。本当の制約ではないが、挙動を変えない直しの線として守る。わざと変えるものは無い。
- 基盤の公開ヘッダは、窓の factory（U7）のほかは変えない。本当の制約ではない。ほかに変える理由が無い。
- Evaluation Trace の列と Actor Q ヒントの列の数と値（P8）。本当の制約ではない（ADR 0075 を改める判断で変えられる）。本書は写しをまとめるだけで、列を変える理由が無い。
- PER の知らない鍵の返り値と、RND の `variance_feedback` と `none` の組の動き（P14・P15）。本当の制約ではない。直すと挙動が変わるので、課題の候補にする（U9・U10）。
- 出荷設定（`apps/runner/config`）。本当の制約ではない。設定キーを変えないので、直す行が無い。

### 6.3 クラス一覧

> 従えない事情があれば、実装する側が理由を実装計画に書いて変えてよい（質問しない）。ただし、一覧に無い機能グループを新しく立てるときは、作る前に開発者に確かめる。

| 名前 | 区分 | 責務 | 置き場（機能グループ） |
|---|---|---|---|
| ActionPolicy | 変更 | 探索を当てる関数を持つ。`iqn_risk_query` の引数を持たない | DQN 系の共通部品（dqn_actor） |
| UQEActionPolicy | 変更 | τ の問い合わせと score を作る関数を持ち、`MakeUQEActionInfo` はそれを順に呼ぶ。診断の組み立てを関数に出す | DQN 系の共通部品（dqn_actor） |
| EpsilonGreedyActionPolicy | 変更 | 探索を当てる関数を呼ぶ | DQN 系の共通部品（dqn_actor） |
| ThompsonSamplingActionPolicy | 変更 | τ の問い合わせの関数を通して行動を選ぶ | DQN 系の共通部品（dqn_actor） |
| DQNActionInfo | 変更 | 診断の読み出しを、群ごとの関数と直接比べる鍵の表で行う | DQN 系の共通部品（dqn_actor） |
| ActorActionValueConfig | 新規 | 行動選択に使う行動価値の設定（Munchausen・TBO・割引率・価値の分解と β） | DQN 系の共通部品（dqn_actor） |
| ActorQHintConfig | 変更 | ヒントを出すかと、外的の bootstrap の設定だけを持つ | DQN 系の共通部品（dqn_actor） |
| Actor | 変更 | 2 つの設定を受ける | DQN 系の共通部品（dqn_actor） |
| DqnComponentAssembler | 変更 | Actor と step 診断に 2 つの設定を渡す | DQN 系の共通部品（dqn_assembler） |
| DqnForwardExecutor | 変更 | 構築子を explicit にする | DQN 系の共通部品（dqn_math） |
| Learner | 変更 | 合わせた Q を足す関数、hard target の行動選択の関数を持つ。Munchausen の評価が複数の出力の鍵を受ける。分解の目標値がそれらを使う | DQN 系の共通部品（dqn_learner） |
| QuantileLearnerBase | 変更 | hard target の行動選択を基底の関数に任せる | DQN 系の共通部品（dqn_learner） |
| MunchausenForwardResult | 変更 | 鍵ごとの current と next、capture の切り出し位置を持つ | DQN 系の共通部品（dqn_learner） |
| DefaultDQNAgent | 変更 | Actor の 2 つの設定を作る | DefaultDQNAgent（default_dqn_agent） |
| RainbowAgent | 変更 | `ActorActionValueConfig` を渡す | RainbowAgent（rainbow_agent） |
| RndNoveltyEstimator | 変更 | 方式を見ずに統計の型へ問い合わせる | 内的報酬（RND） |
| RndStatistics | 変更 | 倍率・clip・ボーナスの抑止・知らせる待ちを答える | 内的報酬（RND） |
| WhitenStatistics | 変更 | 誤差の段階の待ちと predictor の待ちを別の名前で持ち、倍率の関数を使う | 内的報酬（RND） |
| VarianceFeedbackStatistics | 変更 | 倍率・clip・ボーナスの抑止・知らせる待ちを答える | 内的報酬（RND） |
| DecisionWindowRule・ActionChangeWindowRule・EpisodeEndWindowRule | 削除 | （走査の骨格を SlotScanWindowRule へ移す） | Replay（replay_buffer） |
| SlotScanWindowRule | 新規 | slot を順に見て、規則ごとの判定で窓を閉じる位置を返す | Replay（replay_buffer） |
| SampleWindowRuleKind | 新規 | 窓の規則の種類（判断で区切る・行動の変化で区切る・エピソードの終わりで区切る）。公開ヘッダ | Replay（replay_buffer） |
| DefaultReplayBuffer | 変更 | PER の鍵を 1 つの表から引く | Replay（replay_buffer） |

新しい機能グループは立てない。τ の問い合わせ・score・探索・指定した行動を除いた最大値の関数は dqn_actor に、合わせた Q と hard target の行動選択の関数は dqn_learner に置く（名前は実装で決める）。

### 6.4 移行対象

経路の検索（2026-11-30、`git grep`、追跡しているファイルの全体）の検索語と件数:

- `iqn_risk_query`: テストを除く `src` 11 行（dqn_actor.cpp 7、dqn_actor.hpp 4）。テストに 0 行。課題記録の 2 件（54c7e1・0e98cb）は直さない。
- `ActorQHintConfig`: `src` 15 行（本体 11、テスト 4。dqn_actor_test.cpp 2、dqn_munchausen_test.cpp 2）、設計 200 jp・en 各 1 行。`emit_actor_q_hint`: 本体 5 行、設計 200 jp・en 各 1 行。ADR 0036 は本文を書き換えず、先頭に注記を足す（U13）。`docs/memo` の過去の記録と課題記録は直さない。
- `SelectAction(` のテストの呼び出しのうち、暗黙の変換に頼るもの（P19。dqn_actor_test.cpp・dqn_learner_test.cpp）。ビルドが通るまで直す。
- `DecomposedValueCombiner::Combine(`: dqn_learner.cpp 6 行。
- `target_policy_->SelectAction(`: dqn_learner.cpp 3 行。`plasticity_.target_capture_offset =`: 4 行。
- 検索「窓の factory」（§3.7）: 23 行（replay_buffer.hpp 3、replay_buffer_impl.cpp 3、dqn_learner.cpp 3、replay_buffer_test.cpp 10、設計 150 jp・en 各 2）。追跡しているファイルの全体では 27 行で、残る 4 行は `docs/memo` の過去の記録（RFD0182 の 1 行、RFD0104 の RFD と実装記録の 3 行）なので直さない。
- `IsPerScalarKey`: 2 行。
- intrinsic_rnd.cpp の方式の分岐: §3.4 の 13 行（checkpoint の 3 行を除く 10 行を直す）。`RndStatistics` とその派生は intrinsic_rnd.cpp の中だけで使う型で、名指しで構築するテストは無い（課題の対応方針の検索）。
- 文書: U13 の 3 か所（設計 200 jp・en、設計 150 jp・en、ADR 0036 の先頭の注記）。
- 振る舞いが変わる今のテストと設定: 無い（挙動を変えない）。口が変わるので直すテストは、`ActorQHintConfig` を組むもの（4 行）、`Actor` を構築するもの、`SelectAction` に暗黙の変換で渡すもの、窓の factory を呼ぶもの（10 行）である。期待値は変えない。

### 6.5 ほかの RFD・課題との順序

- 本書は、RFD0207（実装済み）と RFD0201（SIL。bbe72a51 でコミット済み）のあとのコードに対して書いた。SIL が足した経路は、本書が寄せる写しを増やしていない（P20）。
- 同じファイルを触る、まだ実装していない RFD（`docs/memo` を、本書が触るファイル名・旧いファイル名 `dqn_based_agent`・クラス名で引き、指す課題が全部は解決していないもの）: [RFD0107](0107_noisy_gain_lane_ladder_10rfd.md)、[RFD0134](0134_network_lock_audit_10rfd.md)、[RFD0142](0142_agent_prev_action_obs_10rfd.md)、[RFD0159](0159_input_mapping_joystick_10rfd.md)、[RFD0162](0162_decision_aligned_nstep_10rfd.md)、[RFD0167](0167_smdp_transition_duration_10rfd.md)、[RFD0168](0168_nstep_target_correction_10rfd.md)、[RFD0169](0169_outside_core_extension_layout_10rfd.md)、[RFD0171](0171_replay_eviction_sample_count_10rfd.md)、[RFD0173](0173_intrinsic_reward_novelty_10rfd.md)、[RFD0183](0183_temporl_skip_followups_10rfd.md)、[RFD0191](0191_rnd_raw_error_and_recent_learning_10rfd.md)（課題 1 件が対応中で、コードは 2573b18e で入っている）。本書を先に入れる。あとの RFD は本書のあとのコードに対して書く。とくに、RFD0167・RFD0168（target の式）は U6 の共通の関数を、RFD0183（TempoRL の後続）は U2 の表と U7 の窓の規則を、RFD0173（NGU）は U4 の統計の口を、RFD0107（ノイズのラダー）は U1 の部品を前提にする。これらの RFD が本書の途中で入ることは想定しない。入るときは、本書の課題 1 件ずつの切れ目で入れ、A10・A11 の基準の実行体を作り直す。
- 同じ日に起票した RFD0210・RFD0211 とは、触る置き場が重ならないように分けた。同じ夜に続けて実装するときは、前の RFD の変更を含む作業ツリーから本書の基準の実行体を作り、前の RFD の変更が比較の差に混ざらないようにする（U12）。
- RFD0209（PPO）は main に入っている。本書が触る関数を呼ばない（`git grep` で、PPO の置き場 `src/algo/ppo` を本書の識別子で引いて 0 行。2026-11-30）。

## 7. 受入

| 番号 | 確かめること | 確かめ方 |
|---|---|---|
| A1 | ビルドとテスト | Debug の全ビルドが通る。`anet-algo-dqn-test` と `anet-core-base-test` の既定スイートが通る。失敗を例外とできるのは、変更前の同じケース・順・seed でも再現し、ケース名、原因、結果を記録したときだけ。課題の対応方針が挙げるテスト（0e98cb・fa1be2・7c9e47・8eff2e・5cef87 の「テスト」の行）は、期待値を変えずに通る。口の移行（§6.4 の最後の行）のほかに、テストの期待値を変えない |
| A2 | UQE の部品（U1） | `git grep -n iqn_risk_query -- src` が 0 行（今は 11 行）。`git grep -n -F "MakeEpsilonGreedyAction(" -- src/algo/dqn/src/dqn_actor.cpp` が 4 行（定義 2 と、探索の関数の中の呼び出し 2。今は 10 行）。`MakeUQEActionInfo` の本体を `GenerateTaus(` で引いて 1 行（可視化用の全範囲の問い合わせ。risk の τ は τ の問い合わせの関数が作る。今は 4 行） |
| A3 | 診断の読み出し（U2） | 直す前に足した特性テスト（固定の鍵をすべて引き、動的な鍵は接頭辞の種類ごとに代表の添字を使う。payload がある場合とない場合で、値・NaN・値なし・従来のエラーを区別する。各動的な鍵の不正添字は既存テストと照合する）が、直す前と後の両方で通る。「指定した行動を除いた最大値」を作る式（行動の軸を、指定した行動の前後で切って連結し、最大値を取る）が dqn_actor.cpp に 1 か所だけある（今は 626〜637 行と 666〜678 行の 2 か所。実装計画に、その関数と呼ぶ 2 か所の行を記録する）。表に同じ鍵を 2 行書くとビルドかテストが止まることを、一度入れて確かめ、戻したことを実装計画に記録する |
| A4 | Actor の設定（U3） | `git grep -n -F actor_q_hint_config_ -- src` が 0 行（今は 9 行）。dqn_actor.hpp の `Actor` の構築子の宣言に、真偽の `emit_actor_q_hint` の引数が無い。dqn_actor.hpp の `struct ActorQHintConfig` の定義の開始から閉じ括弧までに、`munchausen`・`use_tbo`・`tbo_epsilon`・`gamma`・`decomposed`・`beta`・`intrinsic_gamma` の欄が無い。設計 200 jp・en の該当の文に `ActorActionValueConfig` がある。ADR 0036 の先頭に U13 の注記があり、本文の行は変わっていない（`git diff` で、追加の行だけ） |
| A5 | RND の方式の分岐（U4） | 表の下の検索「RND の方式」で intrinsic_rnd.cpp を引き、`RndNoveltyEstimator` のメンバ関数の中で当たる行が `Save`・`Load` の中だけ（3 行。今は 13 行）。統計の型の中の行は数えない。`RndNoveltyEstimator` のメンバ関数の中で `config_.predictor.warmup_steps` に当たる行が `Learn` の中の 1 行だけ（今は 3 行）。`intrinsic_test.cpp` の既存テスト（`[rnd_warmup_count]` と、課題が挙げる行のテスト）が期待値を変えずに通る。whiten の standardize と none は predictor の待ち、誤差の段階の待ちの順に INFO が出ること、`variance_feedback` と `none` の組では predictor の待ちの開始と終了だけが出ること（P15）を、捕まえたログの行の順で確かめるテストが、直す前と後の両方で通る |
| A6 | 合わせた Q（U5） | `git grep -n -F "DecomposedValueCombiner::Combine(" -- src/algo/dqn/src/dqn_learner.cpp` が 1 行（今は 6 行）。dqn_math.hpp の `DqnForwardExecutor` の構築子の宣言に `explicit` がある（ビルドが通ることで、暗黙の変換に頼る呼び出しが残っていないことも確かめる） |
| A7 | 分解の目標値（U6） | dqn_learner.cpp で、`target_policy_->SelectAction(` が 1 行（今は 3 行）、`plasticity_.target_capture_offset =` が 2 行（更新の初めに戻す 1 と、書く 1。今は 4 行）、`target capture expected rows=` が 1 行（今は 2 行）。`MakeDecomposedTargets` の本体を `kQuantileModeNone` で引いて 0 行（今は 1 行）。TempoRL の target capture は Munchausen 無効、online、online_reuse で先頭の B 行、target で次の B 行を使うことを学習器の試験の値で確かめる |
| A8 | 窓の規則（U7） | 検索「窓の factory」（§3.7）が 0 行（今は 23 行）。`git grep -n -F "Invalid window: dummy slot inside window" -- src/core/base/src/replay_buffer_impl.cpp` と `git grep -n -F "Invalid window limit" -- src/core/base/src/replay_buffer_impl.cpp` が 1 行ずつ（今は 3 行ずつ）。`[rfd0104]`・`[replay_buffer]` の窓のテストが、factory の呼び方のほかは変えずに通る。replay_buffer.hpp の宣言が §9 の草案と同じ名前と引数である（変えたときは、その理由が実装計画にある） |
| A9 | PER の鍵（U8） | 直す前に足した特性テスト（14 個と知らない `replaybuffer.` の鍵 1 つを、PER 無効・優先度合計0・PER 有効で `actor_approx` の完成後で引く。PER 無効なら既知の14個は NaN、未知の鍵は値なし）が、直す前と後の両方で通る。既知の鍵かを答える関数（今の `IsPerScalarKey`、replay_buffer_impl.cpp 2187〜2210 行）の定義の開始から閉じ括弧までを `ReplayBuffer::PER_` で引いて 0 行（今は 14 行。表から答える）。facade が答える 9 個の鍵の名前は、replay_buffer_impl.cpp でそれぞれ 1 行（表の行）だけに当たる（今は 2〜3 行ずつ） |
| A10 | DQN の前後比較 | 基準は U12 の実行体（Debug）。組は、P4 の 37 構成（`.scratch/rfd0207/validation.py` と入力。無ければ RFD0207 §7 の A13 の手順で作り直す）に、U12 の分解の 48 組と、P6 の短縮 6 構成と窓の 3 Run を足した 94 構成。条件は P4 の短縮条件（seed 1、8 lane、8,704 experience、決定的 backend、FP32）。窓の 3 Run は RFD0104 の検証資材の条件のまま。RFD0207 からは37件の入力を再利用し、RFD0207 固有の指標削除の比較例外は適用しない。Run 名は `run_{t}_tmp_212_` で始める。比べるのは全 scalar の点（`90_perf/`・`91_resource/`・`92_resource/` を除く）、Run の `config/` 下の設定の記録の全ファイル・全行（Run 名・Run のパスは共通の表記へ正規化）、Agent の json の設定の記録、WARN・ERROR の文言と順（Run 名、Run のパス、cpp・hpp のソースの位置は共通の表記へ正規化）。停止・ログの欠落・scalar が空の実行は比較の失敗とする。全構成で全項目の一致を確認できれば合格。時間が足りない場合は、完了した構成、片側だけを実行した構成、未実行と未確認の変更を報告に列挙し、未確認を合格に数えない |
| A11 | RND の前後比較 | P5 の 5 構成の入力と比較方法を `compare_rnd.py` から引き、作業用スクリプトで U12 の Release の基準と変更後へ同じ現行設定・seed を渡す。旧キーを移行する分岐は使わず、LunarLander の比較用 profile で SIL を外す。両側とも最初の Run を 8,704 experience に短縮する。全 scalar の点（時間と資源を除く）を比較する。あわせて、基準の実行体がこの 5 構成のうち RND を有効にした 4 構成（whiten の累積・whiten の直近重み・`variance_feedback`・`collect_errors`）の Run の終わりに保存した Agent checkpoint を、変更後の実行体と基準の実行体がそれぞれ同じ設定で読み（`auto_load_file`）、続けた 8,704 experience の全 scalar の点（時間と資源の tag を除く）が両者で一致する。合格は全部の一致 |
| A12 | 速さ | P3 の手順（Release、Atari qbert、IQN、128 lane、batch 256、捨て Run のあと新旧を交互に 3 巡以上）で、warmup 後の learn step 64 から 256 の経過時間（Actor・Env を含む）を192で割った値を各 Run で得る。変更後の中央値が基準の最大値以下。正式 Run が稼働中、または長い Run を起こせない時間帯なら測定を保留し、その条件を実装計画に書く。基準が作れなければ、その失敗と条件を記録し、性能差は判定不能とする |

検索「RND の方式」（正規表現、intrinsic_rnd.cpp）:

```text
git grep -n -E "config_\.(UsesRawError\(\)|statistics\.mode|error_norm\.)" -- src/core/base/src/intrinsic_rnd.cpp
```

見積もり（項番 33 の頻度と単価）: Actor の step 1 回あたり τ・score・探索の補助呼び出しが最大3個。Learner の更新 1 回あたり、合わせた Q と target の判定に小さな補助呼び出しが数個。RND は intake 1 回あたり最大4回程度の方式ごとの参照と分岐。窓は Sample の行数 × 上限 J 以下の slot ごとに既存のフラグと行動の検査を行い、小さな判定の呼び出し1回が増えうる。いずれも CPU の短い分岐または関数呼び出し数十 ns 程度の見積もりで、追加の forward・Tensor 演算・同期は計上しない。PER の指標の読み出しは購読の間隔ごと。A12 で Learner の更新を測る。Actor 単体や Sample 単体の測定は受入範囲外。

## 8. issue の対応表

| issue | 題 | area | 根拠の位置 | 直す | 受入 |
|---|---|---|---|---|---|
| [issue-20261125-0e98cb](../management/issues/issue-20261125-0e98cb.md) | UQE の τ の問い合わせと score の作り方が 2 回ずつ書かれ、探索の適用も 4 か所にある | 321_agent_core | dqn_actor.cpp 994〜998・1112〜1302・1355〜1374・1376〜1421 行 | U1 | A1・A2・A10・A12 |
| [issue-20261111-e80c7b](../management/issues/issue-20261111-e80c7b.md) | DQNActionInfo::GetScalar が 6 種の指標群を 1 つの関数で処理し、指定した行動を除いた最大値を 2 回写す | 321_agent_core | dqn_actor.cpp 392〜685・626〜637・666〜678 行 | U2 | A1・A3・A10 |
| [issue-20261125-fa1be2](../management/issues/issue-20261125-fa1be2.md) | ActorQHintConfig が行動の選択と診断の割引率を決めていて、名前と役割が合わない | 321_agent_core | dqn_actor.hpp 227〜236 行、dqn_actor.cpp 1431〜1445・1559〜1630 行、default_dqn_agent.cpp 928〜935 行、rainbow_agent.cpp 125 行、dqn_assembler.cpp 84〜85 行 | U3 | A1・A4・A10 |
| [issue-20261125-7c9e47](../management/issues/issue-20261125-7c9e47.md) | RndNoveltyEstimator の外側に方式の分岐が 4 か所戻り、倍率を 1 にする条件が 2 つの側に別々に書かれている | 321_agent_core | intrinsic_rnd.cpp 169〜353・489〜502・789〜793・825〜858 行 | U4 | A1・A5・A11 |
| [issue-20261125-8eff2e](../management/issues/issue-20261125-8eff2e.md) | Learner が合わせた Q を作る処理を 6 か所に書き、DqnForwardExecutor と 2 つの道になっている | 321_agent_core | dqn_learner.cpp 630・699・704・809・2266・2982・2307・2672 行、dqn_math.hpp 253〜265 行 | U5 | A1・A6・A10・A12 |
| [issue-20261125-5cef87](../management/issues/issue-20261125-5cef87.md) | MakeDecomposedTargets が Munchausen の評価と hard target の行動選択を写している | 321_agent_core | dqn_learner.cpp 2186〜2239・2301〜2310・2668〜2673・2708〜2811・2546〜2547 行 | U6 | A1・A7・A10・A12 |
| [issue-20261111-2c251b](../management/issues/issue-20261111-2c251b.md) | Replay の窓の規則 3 クラスが同じ骨格の写しで、PER のスカラーの鍵も 3〜4 か所に並ぶ | 318_rl_core | replay_buffer_impl.cpp 44〜162・1164〜1177・2187〜2255 行、replay_buffer.hpp 28〜34 行、dqn_learner.cpp 1018〜1026 行 | U7・U8 | A1・A8・A9・A10 |

## 9. グリルの材料

開発者の発言（2026-11-30。決定として扱わない）:

1. 「グリル頑張ってSIL実装中。だけどまだクレジット余りそうなので実装待ちRFDを出来るだけ用意したい。仕様調整軽いのを出来るだけ集めてー」
2. 「SILと同時にふるわけなじゃない」
3. 「ちゃんと見る余裕ないからまずは質問不要でリスク低いリファクタリングを優先したいかも」

AI の案（決定として扱わない）: 起票の時点で、題材の課題の対応方針に複数の案や「対応のときに決める」が残っていた行に、挙動を保つ側の既定を置いた。U2（RFD0122 D6 と同じ形）、U3（`ActorActionValueConfig` の名前と欄の分け方）、U5（関数 1 つの案）、U6（エラー文を保つ）、U7（判定の順を保つ、公開の factory の形）、U8（知らない鍵の返り値を保つ）、U12（分解の 48 組）である。c3b5ef は、共通の部品にすると挙動か公開の口の形を選ぶことになるので外した（§1.3）。

U7 の公開ヘッダの草案（`src/core/base/include/anet/replay_buffer.hpp`。グリルか実装の入口のレビューで見直す）:

```cpp
namespace anet::rl {

    class SampleWindowRule;

    /// 窓の規則の種類。Sample の起点から、どこで窓を閉じるかを選ぶ。
    enum class SampleWindowRuleKind {
        DECISION,       ///< 次の判断の直前で閉じ、区間内の行動の一致を検証する。
        ACTION_CHANGE,  ///< 起点と違う行動の slot の直前で閉じる。
        EPISODE_END,    ///< 行動と判断を問わず、エピソードの終わりか上限で閉じる。
    };

    /// 種類と上限から窓の規則を生成する。上限は 1 以上。
    std::shared_ptr<const SampleWindowRule> CreateSampleWindowRule(SampleWindowRuleKind kind, int max_length);

} // namespace anet::rl
```

上限が 1 未満なら従来の上限のエラーを送出する。上限が有効で列挙の範囲外なら、不明な規則としてエラーを送出する。両方に違反する場合は先に上限を検査する。

列挙の値の書き方は、同じヘッダの `ReplayInitialPriorityMode`（`FIXED`・`MAX`・`ACTOR_APPROX`）にそろえた。種類と生成の関数の 2 つは、「規則の種類を選んで、その規則を作る」関係である。

## 10. 関連

- 設計 [200](../design/200_dqn_agents.jp.md)・[150](../design/150_replay_buffer.jp.md)・[212](../design/212_rnd_lifelong_novelty.jp.md)・[214](../design/214_value_decomposition.jp.md)
- ADR [0019](../adr/0019-iqn-uqe-score-without-extra-forward.md)・[0035](../adr/0035-munchausen-target-learner-local-real-space.md)・[0036](../adr/0036-actor-q-hint-three-columns-munchausen.md)・[0074](../adr/0074-intrinsic-value-head-lives-in-primary-network-as-composite-head.md)・[0075](../adr/0075-actor-q-hint-five-columns-carry-per-head-values.md)・[0088](../adr/0088-rnd-config-is-scoped-by-stage-with-per-mode-namespaces.md)
- [RFD0104](done/0104_temporl_skip_auxiliary_only_10rfd.md)、[RFD0121](0121_extrinsic_intrinsic_value_decomposition_10rfd.md)、[RFD0122](0122_small_refactor_and_test_gap_fixes_10rfd.md)、[RFD0125](0125_dqn_learner_update_skeleton_10rfd.md)、[RFD0127](0127_eval_trace_intrinsic_reward_columns_10rfd.md)、[RFD0128](0128_dqn_agent_refactor_bundle_10rfd.md)、[RFD0130](0130_rnd_estimate_statistics_perf_10rfd.md)、[RFD0191](0191_rnd_raw_error_and_recent_learning_10rfd.md)、[RFD0207](0207_dqn_small_fixes_and_refactors_10rfd.md)
- トピック別まとめ [321 Agent 共通](../wiki/concepts/framework/321_agent_core.md)・[324 DQN](../wiki/concepts/framework/324_dqn.md)・[318 RL 共通](../wiki/concepts/framework/318_rl_core.md)
