# RFD0235　実際の報酬から学ぶ、Q から独立した状態価値 V を DefaultDQNAgent に足す

> 2026-12-26 起票。グリルで決定。細部は推奨案を採用。
> 起点は [課題 51b760　DefaultDQNAgent に、外的報酬の割引収益を予測する、Q から独立したスカラーの Value Head を追加する](../management/issues/issue-20261226-51b760.md)。

## 1. 問題とゴール

合法手の最大の Q を状態の評価に使うと、行動の順位は合っていても、状態どうしを比べるには数値の精度が足りないことがある。今の DefaultDQNAgent には、実際の報酬に合わせて直接学んだ状態価値が無く、最大の Q か、Q を合成する部品である Dueling の `v` で代えるしかない（P1）。

この RFD は、行動の選択と Q の TD 学習の作りを今のまま保ち、実際の報酬の列から状態価値 V を別に学んで、推論で名前で取り出せるようにする。学ぶ値は、記録を生んだ方策に従ったときの、外的報酬の割引収益の期待値である。最適な価値でも、任意の方策での価値でもない。

| 番号 | ゴール |
|---|---|
| G1 | **独立した V**: Q と別に学ぶ 1 つの値を、推論で名前で取り出せる |
| G2 | **実際の報酬から学ぶ**: 外的報酬の割引収益だけを教師にする。n-step の設定で変わらず、別のエピソード・別の lane・上書きされた遷移の値を混ぜない |
| G3 | **行動と TD は変えない**: 行動の選択、Q の TD 目標、PER の優先度に V を使わない |
| G4 | **学び具合が見える**: 教師のある行の割合、V の損失、予測と教師の平均を読める |
| G5 | **今の重みから始められる**: V の無い重みを読み、V だけを足して始められる。V を持つ重みは保存と再開ができる |
| G6 | 題材の課題がすべて片付く |

成功は、§6 の受入がすべて通ることで測る。とくに G3 は、V の損失の勾配を Q の特徴へ返さない既定の `stop` で、V を有効にした Learner と無効の Learner に同じ遷移を与え、Q の重みと優先度が一致すること（A9）で測る。`merge`（D4）を選ぶと、V の損失の勾配が、特徴を作る Q の Network の重みも動かすので、Q の重みは一致しない。`merge` では、Q の側の勾配に足されるのが V の損失の勾配だけであること（A10）を確かめる。成績の改善は要件に含めない。

### 非ゴールと退けた案

| 番号 | 含めないもの | 消える案と、それが本当の制約か |
|---|---|---|
| N1 | V を行動の選択・TD 目標・優先度に使うこと | V を bootstrap や方策の改善に使う案が消える。技術の制約ではない。G3 のとおり、V の値が行動と Q の教師に影響しない形で始めるためである |
| N2 | 分布の出力、TD や λ-return による教師、Ensemble、Policy Head | 教師や出力の形を選ぶ案が消える。制約ではない。別の関心であり、名前（D13）と推論の口（D17）を教師の種類に依らない形にして、あとで足せるようにする |
| N3 | RainbowAgent・PPO・MuZero に足すこと | 同じ部品を他の Agent でも使う案が消える。制約ではない。DQN 系の 2 つの Agent の寄せ方は [RFD0128](0128_dqn_agent_refactor_bundle_10rfd.md) の関心である |
| N4 | 個別の利用側への組み込みと、性能の実験 | V を使って成績を上げる試みが消える。制約ではない。何に使うかが決まってから、その題材の実験として行う |

退けた設計の案は §9.2 に置く。

## 2. 前提

| 番号 | 種類 | 内容 | 出典 | 確かめ |
|---|---|---|---|---|
| P1 | 事実 | 今ある状態価値は 2 つで、Dueling の `v` は Q を合成する部品、診断の `state_value` は合法手の最大の Q（Munchausen が有効なら soft 価値）である | [dqn_heads.cpp:619](../../src/algo/dqn/src/dqn_heads.cpp#L619)、[dqn_actor.cpp:183](../../src/algo/dqn/src/dqn_actor.cpp#L183) | 済み |
| P2 | 用語 | 「割引収益」は、ある step からエピソードの終わりまでの報酬の割引和で、bootstrap を含まない（Monte Carlo Return に当たる） | [CONTEXT.md:50](../../CONTEXT.md#L50) | 済み |
| P3 | 既存部品の働き | Replay には割引収益の欄がある。エピソードの終わりに、残っている各遷移へ 1 step ごとの報酬から計算して書く。打ち切りは、既定では「分からない」のままにする | [replay_buffer_impl.cpp:653](../../src/core/base/src/replay_buffer_impl.cpp#L653)、[同 1681](../../src/core/base/src/replay_buffer_impl.cpp#L1681) | 済み |
| P4 | 事実 | この欄が有効になるのは、SAIL項を使うときだけである | [dqn_learner.cpp:1040](../../src/algo/dqn/src/dqn_learner.cpp#L1040) | 済み |
| P5 | 事実 | 欄に入る報酬は、報酬スケーラを通したあとの値である。内的報酬を合算する構成では、それも足されている | [default_dqn_agent.cpp:1218](../../src/algo/dqn/src/default_dqn_agent.cpp#L1218) | 済み |
| P6 | 過去の判断 | 欄の値は、書いたときの割引率とスケールで固まる。途中で変わる構成は、使う側が止める | [ADR 0103](../adr/0103-replay-keeps-episode-discounted-return-per-slot-written-back-at-episode-end.md) | 済み |
| P7 | 事実 | 報酬の動的なスケーリングは共通の既定では有効である。Atari と DropMerge の A1、LunarLander の `run.@sil` は切っている | [agent.txt:366](../../apps/runner/config/agent.txt#L366)、[Atari.txt:861](../../apps/runner/config/Atari.txt#L861)、[LunarLander.txt:130](../../apps/runner/config/LunarLander.txt#L130)、[DropMerge.txt:764](../../apps/runner/config/DropMerge.txt#L764) | 済み |
| P8 | 既存部品の働き | 損失は行ごとの値に標本の重みを掛けて平均し、既定では 1 回で逆伝播する。優先度は TD 誤差から別に作る | [dqn_learner.cpp:3188](../../src/algo/dqn/src/dqn_learner.cpp#L3188)、[同 3199](../../src/algo/dqn/src/dqn_learner.cpp#L3199) | 済み |
| P9 | 過去の判断 | 出力を足した前例は 2 つある。内的報酬の Head は Q と同じ Network の中にあり、有無が違う重みは読めない。skip は特徴を受け取る別の Network で、skip の無い重みからも始められる | [ADR 0074](../adr/0074-intrinsic-value-head-lives-in-primary-network-as-composite-head.md)、[ADR 0062](../adr/0062-networkmodel-holds-auxiliary-network-fed-by-primary-outputs-with-target-used-only-for-acting.md)、[default_dqn_agent.cpp:899](../../src/algo/dqn/src/default_dqn_agent.cpp#L899) | 済み |
| P10 | 既存部品の働き | 既定では、勾配のクリップは Network ごとに 1 回である。同じ Network に V を置くと、特徴への勾配を止めても、クリップが効く回では Q の更新の大きさが変わる | [dqn_learner.cpp:1478](../../src/algo/dqn/src/dqn_learner.cpp#L1478) | 済み |
| P11 | 事実 | 教師があるのは、終わったエピソードの行だけである。Montezuma の Run 115 の 27.5〜42.5M では、収益が分かる行は 2.5M ごとの窓で 22.5〜53.0% だった | [実験記録:59](../experiments/default-dqn/atari/2026-11-08_montezuma-rnd-taiga-aligned.md#L59) | 済み |
| P12 | 既存部品の働き | 推論の出力を名前で取り出す口は既にある。使っているのは HeatMap のパネルと画像メトリクスである | [HeatMapPanel.cpp:458](../../src/apps/runner/src/HeatMapPanel.cpp#L458)、[image.cpp:190](../../src/core/base/src/image.cpp#L190) | 済み |
| P13 | 守る線 | 機能を足すときは、無効なら forward の回数・乱数の消費・損失・優先度・checkpoint の形を今と同じに保つ | [RFD0098 §5.9](0098_temporl_skip_policy_10rfd.md#L261) | 済み |
| P14 | 事実 | V の損失を共有の特徴へ流したとき、Q の学習が良くなるか悪くなるかは、anet では測っていない | 欠け。前提なしで決めた | 済み |
| P15 | 事実 | V ではなく skip の価値での実測。LunarLander の 1.5M step 以降の成績は、勾配を特徴へ流す形が 209 [189〜228]、止める形が 209 [176〜231] で、同じ帯だった | [実験記録:31](../experiments/default-dqn/lunarlander/2026-11-05_temporl-train-repeat-timing.md#L31) | 対象外 |
| P16 | 事実 | 外の事例。割引率の違う Q を補助として学ぶ形は、Rainbow をしばしば上回った。一方、PER と組むと 10 ゲーム中 4 ゲームで成績が下がった | [サーベイ §1.2](../../reports/survey/skip_auxiliary_task_noise_survey_2026-11-27.md#L39)、[同 52](../../reports/survey/skip_auxiliary_task_noise_survey_2026-11-27.md#L52) | 対象外 |
| P17 | 事実 | LunarLander の 2M の Run は、1 本 14〜25 分だった | [実験記録:15](../experiments/default-dqn/lunarlander/2026-12-05_top-episode-forms-and-all-row-sail.md#L15) | 対象外 |
| P18 | 既存部品の働き | Network の重みは丸ごと読むので、出力を足すと、足す前の重みは今の読み方では読めない | [ADR 0062](../adr/0062-networkmodel-holds-auxiliary-network-fed-by-primary-outputs-with-target-used-only-for-acting.md) | 対象外 |
| P19 | 事実 | 外の事例は両方ある。IQL は V を Q と別の Network・別の optimizer で学び、V に target を持たせない。外的と内的の価値では、Agent57 は別の Network、MEME と RND の公開実装は土台を共有して Head だけを分ける | [作業ノート](../../reports/notes/value_network_placement.md)、[サーベイ §2](../../reports/survey/value_decomposition_head_nstep_survey_2026-11-27.md#L48) | 対象外 |
| P20 | 事実 | skip の別 Network は skip 専用の書き方で、`dqn_network_model.cpp` と `.hpp` に skip を含む行が 65 行ある（大文字小文字を区別しない検索） | [dqn_network_model.cpp:64](../../src/algo/dqn/src/dqn_network_model.cpp#L64) | 対象外 |
| P21 | 事実 | qbert の Run で、Q 側の勾配がクリップされた率は、skip の勾配を `merge` で流すと 93.5〜100%、`split` で 47.4〜66.9%、skip なしで 51.1〜79.3% だった（10〜15M・20〜25M・30〜35M の 3 つの窓。`merge` と skip なしは 2 seed、`split` は 1 seed） | [実験記録:100](../experiments/default-dqn/atari/2026-10-31_temporl-qbert-50m-learning.md#L100) | 対象外 |
| P22 | 既存部品の働き | skip と、内的報酬の Head を分ける構成は、同時に使えない。V は、そのどちらとも同時に使う | [default_dqn_agent.hpp:295](../../src/algo/dqn/src/default_dqn_agent.hpp#L295) | 対象外 |
| P23 | 既存部品の働き | 動的なスケールで学んだ重みは、固定のスケールの設定では読めない。種類が違うとエラーで止まる | [default_dqn_agent.cpp:879](../../src/algo/dqn/src/default_dqn_agent.cpp#L879) | 対象外 |
| P24 | 既存部品の働き | Replay の「報酬の成分」を 2 つ以上にすると、skip が使う窓の抽選と一緒に使えない | [replay_buffer_impl.cpp:1513](../../src/core/base/src/replay_buffer_impl.cpp#L1513) | 対象外 |
| P25 | 事実 | 外の事例では、Go-Explore が、方策の学習には切った報酬を、記録の点数には環境の報酬をそのまま使う | [作業ノート:91](../../reports/notes/self_imitation_memory.md#L91) | 対象外 |
| P26 | 事実 | 記憶の行は、点の高いエピソードだけから来る。LunarLander の Run の 1.5〜2M では、記憶にあるエピソードの点は 3.585〜3.716 で、報酬の倍率 0.015 で割ると約 239〜248 点だった。そのうち 2 つの群（下限の損失を使う E・F）の、UQE で評価した平均は 197.2〜213.2 点だった | [実験記録:38](../experiments/default-dqn/lunarlander/2026-11-30_sil-top-episode-and-munchausen.md#L38)、[同 34](../experiments/default-dqn/lunarlander/2026-11-30_sil-top-episode-and-munchausen.md#L34) | 対象外 |
| P27 | 既存部品の働き | skip と内的報酬の損失は、今も記憶の行に掛けていない | [設計 216:51](../design/216_top_episode_memory.jp.md#L51) | 対象外 |
| P28 | 事実 | 次の 4 つの環境は、時間の上限に達すると打ち切りになる。上限は GridMaze 100、LunarLander 1,000、DropMerge 20,000、Atari 27,000 step（108,000 フレーム） | [GridMaze.txt:301](../../apps/runner/config/GridMaze.txt#L301)、[LunarLander.txt:542](../../apps/runner/config/LunarLander.txt#L542)、[DropMerge.txt:1713](../../apps/runner/config/DropMerge.txt#L1713)、[Atari.txt:1427](../../apps/runner/config/Atari.txt#L1427) | 対象外 |
| P29 | 事実 | 打ち切りが多い時期は教師が減る。Montezuma の Run 115 の 30〜32.5M では、終わったゲームの手数の 90.8% が打ち切りのゲームで、収益が分かっていた行は 22.5% だった | [実験記録:1644](../experiments/default-dqn/atari/2026-11-08_montezuma-rnd-taiga-aligned.md#L1644) | 対象外 |
| P30 | 既存部品の働き | Learner は、受け取った報酬を Replay へ渡すだけで、ほかでは読まない。列を増やしても Q の計算には届かない | [dqn_learner.cpp:1912](../../src/algo/dqn/src/dqn_learner.cpp#L1912) | 対象外 |
| P31 | 既存部品の働き | 上位エピソード記憶と混ぜるとき、片方に無い欄は 0 と「分からない」で埋まる | [replay_buffer_impl.cpp:2837](../../src/core/base/src/replay_buffer_impl.cpp#L2837) | 対象外 |
| P32 | 既存部品の働き | 今の学習率は Learner に 1 つで、Q と skip が同じ値を使う。V も同じ値にすると、0 にしたとき V も止まる | [dqn_learner.cpp:905](../../src/algo/dqn/src/dqn_learner.cpp#L905) | 対象外 |
| P33 | 事実 | 学習率を 0 にして学習を止める設定も、部品専用の学習率も、前例がある | [agent.txt:179](../../apps/runner/config/agent.txt#L179)（学習率 0）、[agent.txt:58](../../apps/runner/config/agent.txt#L58)（RND 専用） | 対象外 |
| P34 | 事実 | `state_value` は、今は「合法手の中で最大の Q」を指す診断の名前で、評価の Trace の表に V_s の列として出ている | [dqn_actor.cpp:183](../../src/algo/dqn/src/dqn_actor.cpp#L183)、[common.txt:181](../../apps/runner/config/common.txt#L181) | 対象外 |
| P35 | 事実 | 教師になる値の欄は `episode_discounted_return` という名前で、「エピソードの終わりまで」を `episode` で表している | [replay_buffer.hpp:72](../../src/core/base/include/anet/replay_buffer.hpp#L72) | 対象外 |
| P36 | 既存部品の働き | 合法手の最大の Q は、診断のほかに、Replay へ入れるときの優先度の見積もりでも、先の価値として使っている | [dqn_math.cpp:635](../../src/algo/dqn/src/dqn_math.cpp#L635) | 対象外 |
| P37 | 事実 | 今の診断の名前を設定で使っているのは 3 か所（Trace の列）である。DQN のコードでは、テストを含む 12 ファイルに出る | [common.txt:181](../../apps/runner/config/common.txt#L181)、[Atari.txt:42](../../apps/runner/config/Atari.txt#L42) | 対象外 |
| P38 | 既存部品の働き | Trace を作るとき、設定にある列の鍵が Agent に渡る。Agent は、求められた列だけを計算できる | [metrics.cpp:202](../../src/core/base/src/metrics.cpp#L202) | 対象外 |
| P39 | 既存部品の働き | 内的報酬の列は、この仕組みで今の観測から値を計算して足している。計算に使う部品は、重みの写しを持つ Actor では、Actor が重みを写すときに一緒に写す。写しを持たない Actor だけ、step ごとに読み取りの排他を取り、学習中の部品を直接読む | [default_dqn_agent.cpp:1156](../../src/algo/dqn/src/default_dqn_agent.cpp#L1156)、[同 1166](../../src/algo/dqn/src/default_dqn_agent.cpp#L1166) | 対象外 |
| P40 | 既存部品の働き | Actor は、観測の履歴と直前の行動を含めて Q に渡す入力を組み立てる。行動の情報は、遷移の一部として診断へ渡る | [dqn_actor.cpp:1797](../../src/algo/dqn/src/dqn_actor.cpp#L1797)、[rl.hpp:693](../../src/core/base/include/anet/rl.hpp#L693) | 対象外 |
| P41 | 既存部品の働き | Q の Network は、指定した Branch と、それが依る Branch だけを計算できる。τ に依らない Branch なら τ を渡さなくてよい | [nn_impl.cpp:1589](../../src/core/base/src/nn_impl.cpp#L1589)、[dqn_network_model.cpp:214](../../src/algo/dqn/src/dqn_network_model.cpp#L214) | 対象外 |
| P42 | 事実 | 名前で取り出す推論の口は、1 枚の観測を「エピソードの先頭」の形に整えてから Network に渡す | [default_dqn_agent.cpp:923](../../src/algo/dqn/src/default_dqn_agent.cpp#L923) | 対象外 |
| P43 | 事実 | 共通の既定は、Branch `main_feature` を skip の入力として公開している。今の題材の設定では、`main_feature` はどれも平らな特徴（[B, 特徴の数]）で、幅は構成で違う。IQN の融合した特徴には τ が入る | [agent.txt:420](../../apps/runner/config/agent.txt#L420)、[Atari.txt:706](../../apps/runner/config/Atari.txt#L706)、[同 1263](../../apps/runner/config/Atari.txt#L1263)、[同 1344](../../apps/runner/config/Atari.txt#L1344) | 対象外 |
| P44 | 既存部品の働き | checkpoint は先頭の書式名で形を見分け、知らない書式名なら止まる。Replay の中身は含まない | [default_dqn_agent.cpp:857](../../src/algo/dqn/src/default_dqn_agent.cpp#L857)、[設計 150 §7.6](../design/150_replay_buffer.jp.md#76-checkpoint) | 対象外 |
| P45 | 既存部品の働き | 観測の統計は、学習率と関係なく、遷移を受け取るたびに更新される | [default_dqn_agent.cpp:1240](../../src/algo/dqn/src/default_dqn_agent.cpp#L1240) | 対象外 |
| P46 | 既存部品の働き | スペクトル正規化は、学習の形で勾配を取る forward のたびに内部の状態を進める。Q の Network を余分に 1 回通すと、次の Q の出力が変わる | [nn_modules.cpp:118](../../src/core/base/src/nn_modules.cpp#L118) | 対象外 |
| P47 | 既存部品の働き | 予測が教師のばらつきをどれだけ説明するかの式は、PPO にある。教師の分散が 0 なら NaN になる | [ppo_math.cpp:109](../../src/algo/ppo/src/ppo_math.cpp#L109) | 対象外 |
| P48 | 既存部品の働き | RainbowAgent も、DefaultDQNAgent と同じ部品で step ごとの診断を作る | [rainbow_agent.cpp:141](../../src/algo/dqn/src/rainbow_agent.cpp#L141) | 対象外 |
| P49 | 既存部品の働き | skip は、FP16 の AMP との併用を構築時に止め、使わない設定の値も検査する | [default_dqn_agent.hpp:640](../../src/algo/dqn/src/default_dqn_agent.hpp#L640)、[ADR 0091](../adr/0091-config-keys-idle-under-chosen-mode-or-intended-pause-are-range-checked-not-notified.md) | 対象外 |
| P50 | 過去の判断 | 再開では、optimizer の学習率・weight decay・eps を今の設定の値に置き換える | [ADR 0053](../adr/0053-checkpoint-load-applies-current-config-to-optimizer-options.md) | 対象外 |
| P51 | 過去の判断 | Replay は成分の意味を持たず、特定のアルゴリズムの名前を公開の口に出さない | [ADR 0073](../adr/0073-replay-keeps-reward-components-and-builds-returns-per-component-discount.md)、[ADR 0103](../adr/0103-replay-keeps-episode-discounted-return-per-slot-written-back-at-episode-end.md) | 対象外 |
| P52 | 事実 | Replay に入る長さは、1 つの lane あたり Atari の A1 で 8,192 step（1,048,576 ÷ 128）、DropMerge の A1 で 2,048 step（524,288 ÷ 256）である。割引収益はエピソードの終わりに、残っている行へだけ書く。終わりから k step 前の行に教師がある期間は、Replay にいる間の（長さ − k）÷ 長さで、k が長さ以上なら一度も付かない | [Atari.txt:838](../../apps/runner/config/Atari.txt#L838)、[同 153](../../apps/runner/config/Atari.txt#L153)、[DropMerge.txt:752](../../apps/runner/config/DropMerge.txt#L752)、[同 13](../../apps/runner/config/DropMerge.txt#L13)、[replay_buffer_impl.cpp:653](../../src/core/base/src/replay_buffer_impl.cpp#L653) | 対象外 |
| P53 | 既存部品の働き | 評価の Actor は、既定で Q の重みの写しを持つ。写すのは、Actor の同期のときである。評価の画面の Actor は、既定で target の重みを写す | [agent.txt:508](../../apps/runner/config/agent.txt#L508)、[同 562](../../apps/runner/config/agent.txt#L562)、[dqn_actor.cpp:1679](../../src/algo/dqn/src/dqn_actor.cpp#L1679) | 対象外 |
| P54 | 既存部品の働き | Replay は、行動の情報の `GetInfo()` の列をすべて保存する。Trace の書き出しは、`GetInfo()` と `GetAuxData()` の中身をすべて文字にする | [replay_buffer_impl.cpp:1578](../../src/core/base/src/replay_buffer_impl.cpp#L1578)、[gui.cpp:789](../../src/core/base/src/gui.cpp#L789) | 対象外 |
| P55 | 事実 | 実験記録の下に複製した実効設定のうち、364 ファイルに `$agent_step state_value` の列があり、80 ファイル（内的報酬の Run）に `extrinsic_state_value` と `intrinsic_state_value` の列がある | `git grep -l "agent_step state_value" -- docs/experiments` と `git grep -l "agent_step extrinsic_state_value" -- docs/experiments` の件数（2026-12-26） | 対象外 |
| P56 | 事実 | Atari の報酬は、既定では環境の側で −1〜1 に切ってから渡る | [Atari.txt:1421](../../apps/runner/config/Atari.txt#L1421) | 対象外 |
| P57 | 既存部品の働き | 内的報酬の損失は、Replay 本体の行の和を、束の大きさで割る | [dqn_learner.cpp:3170](../../src/algo/dqn/src/dqn_learner.cpp#L3170) | 対象外 |
| P58 | 事実 | 割引収益の前提の検査は、SAIL項と上位エピソード記憶で 2 組に重複していて、まとめる仕事は別の課題で扱う | [課題 6d8842　割引収益の前提条件の検査が重複している](../management/issues/issue-20261216-6d8842.md) | 対象外 |
| P59 | 事実 | 設定のエラー文を検査する道具（RFD0194）は、今のコードでも期待の一覧と一致しない。ファイル・種類・名前の組で 66 組（余分 116 行、不足 31 行）が違う。RFD0217 のコミットでは一致していた。道具は設定の欄の名前を全部のソースから 1 つに集め、その名前をどのファイルの文でも拾うので、欄の名前が増えると、触っていないファイルの行も変わる。ずれを直す仕事は[課題 cfa28e　検査する道具の期待の一覧がずれている](../management/issues/issue-20261226-cfa28e.md)で扱う | [audit_config_messages.py:113](../../src/core/base/testdata/rfd0194/audit_config_messages.py#L113)。HEAD 7e5b3eb0 で README の手順のとおり実行し、RFD0217 のコミット 26dd2409 には `--ref` で当てた（2026-12-26） | 対象外 |

## 3. 確定事項

「V」は、この RFD で足す状態価値を指す。Dueling の `v` と、合法手の最大の Q は、そう書き分ける。

| 番号 | 決定 | 理由 |
|---|---|---|
| D1 | V の教師は、Replay が持つ、エピソードの終わりまでの割引収益だけにする。V を有効にすると、SAIL項を使わなくても、V 用の欄が有効になる | P2・P3・P4。n-step に依らない計算、終わりの報酬、上書き、別のエピソードとの分離を、欄が既に満たす（G2） |
| D2 | V は、Q の Network が公開した特徴を受け取る、別の小さな Network（状態価値の Network）で出す。Q の Network の構造と重みは変えない（公開出力に、V の入力の鍵を 1 つ足すだけである。D23） | P9・P10・P18。V の無い重みから始められ（G5）、勾配のクリップも Q と分かれる（G3）。[ADR 0113](../adr/0113-state-value-is-second-auxiliary-network-without-target.md) |
| D3 | V の Network は target の複製を持たない | P19、N1。V は bootstrap にも行動にも使わないので、target を読む相手がいない。評価の Trace が使うのは、target ではなく online の写しである（D15）。補助に target を持たせた理由（target の Actor の行動に使う。[ADR 0062](../adr/0062-networkmodel-holds-auxiliary-network-fed-by-primary-outputs-with-target-used-only-for-acting.md)）は、V には当たらない |
| D4 | V の損失の勾配を特徴へ返すかは `learner.state_value.feature_gradient` で選び、`stop`（返さない）を既定、`merge`（返す）をもう 1 つの値とする。skip や内的報酬の勾配を分ける構成での `merge` は、Q 側（内的報酬なら外的側）の更新に入れる | G3 のため既定は `stop`。P14 が欠けたままなので、流す形も選べるようにする。名前と値は skip の `feature_gradient` にそろえる。P15・P16・P21 |
| D5 | 教師の単位は、環境の報酬 × V 専用の定数 `learner.state_value.reward_scale` とする。報酬スケーラと内的報酬は通さない | P5・P7・P25。動的なスケーリングを使う構成でも教師の単位が変わらず、割引収益が書いたときのまま正しい（P6） |
| D6 | 収益が分からない行は V の損失に入れない。1 行も無い更新では V の損失を 0 とし、Q の学習は続ける | G2、N2。分からない行を推定で埋めると TD の教師になる。P11 |
| D7 | 上位エピソード記憶から来た行は、V の損失に入れない | P26・P27。点の高いエピソードだけの行を入れると、記録を生んだ方策での期待値より高くずれる |
| D8 | 打ち切りで終わったエピソードの扱いは `learner.state_value.truncation_mode` で選ぶ。既定の `exclude` は教師にせず、`terminal` は打ち切りの時点を終わりとみなして教師にする | P28・P29。どちらにも不利益がある。`exclude` は、終端で終わったエピソードだけから学ぶので、V が早く終わったエピソードの価値に寄る。`terminal` は、打ち切りに近い行の、その先の報酬を 0 とみなすので、低くずれる。教師の値そのものは正しい `exclude` を既定にし、打ち切りが多くて教師が足りない題材で `terminal` を選べるようにする。名前と値は SAIL項にそろえる |
| D9 | V の損失は、予測と教師の差の 2 乗に標本の重みを掛け、教師のある行の数で割った値とする。これに `learner.state_value.loss_weight` を掛けて逆伝播する | 期待値を学ぶには 2 乗が要る（Huber は平均からずれる）。標本の重みは、優先度で偏った抽選を戻すためで、skip と同じ（P8）。教師のある行の数で割るのは、教師の割合が変わっても `loss_weight` の意味を変えないためである。内的報酬の損失を束の大きさで割る（P57）のと違うのは、内的報酬には Replay 本体のどの行にも目標があるからである。不利益は、教師の少ない束では 1 行の重みが大きくなることで、`merge` では特徴への勾配の雑音が増える（§8 の U6） |
| D10 | 割引率は外的報酬の `learner.gamma` を使い、V 専用の割引率は作らない。割引率が途中で変わる設定では、V を有効にできない | P6。書いた収益は、あとから割引率を変えられないので、途中で変わる設定は止める。V 専用の割引率を持つ案は、制約ではなく、同じ割引率なら Q と並べて読めるので退けた。違う割引率が要る題材が出たら、欄に割引率を持たせて足せる |
| D11 | V の Network は、専用の optimizer と専用の学習率 `learner.state_value.learning_rate` で更新する。weight decay と勾配の上限は、Q と同じ設定値を V だけで計算して使う。Q の学習率を 0 にすれば、V だけを学べる | P32・P33。今の重みを固定して V だけを学ぶ使い方（課題の対応方針）を、更新対象を選ぶ設定を足さずに満たす |
| D12 | Replay へは、n-step の収益を作る報酬の成分のあとに、割引収益だけに使う報酬の列を足して渡す。割引収益の欄は、名前を付けて複数持てるようにする | P24・P30・P51。成分を増やすと skip と同時に使えないので、成分とは別の列にする。SAIL項の欄（スケール後の報酬）と V の欄（環境の報酬）を同時に持てる。[ADR 0114](../adr/0114-replay-discounted-return-columns-are-named-and-may-use-return-only-rewards.md) |
| D13 | 設定・出力・診断での名前は `state_value`、日本語は「状態価値」とする。教師の種類は名前に入れない | 状態価値という一般の語を、行動価値と並ぶ本来の意味で使う（開発者の発言、§9.1）。教師の種類を足しても名前が変わらない（N2） |
| D14 | 今の診断の `state_value`（合法手の最大の Q）は `q_state_value` に改名する。Head 別の 2 つは `extrinsic_q_state_value`・`intrinsic_q_state_value` とし、Trace の見出しは `V_q` にする。内部の名前も一度に変え、古い名前は残さない | P34・P36・P37、D13。同じ名前が 2 つの値を指すのを避ける |
| D15 | 評価の Trace は、`$agent_step state_value` の列を足したときだけ V を計算して出す。計算には、評価の Actor が重みを写すときに一緒に写した、online の Q と V の重みを使う。写しを持たない Actor では、step ごとに学習中の online の重みを読む。既定の列には入れない | P38・P39・P53・D3。V の動きを 1 step ごとに確かめる手段になる（G1・G4）。同じ行の Q と V の時点がそろい、V の動きに学習の進みが混ざらない。内的報酬の列と同じ仕組みに載る。評価の画面の Actor は既定で target の重みを使うので、その特徴は使わず、V が学んだ相手である online の Q も写す。列を足さない Run の速さとメモリは変わらない |
| D16 | 今ある画面と設定から V を選べるようにする。HeatMap のパネルのネットワークの選択肢と、画像メトリクスの設定の両方で使える | P12。V の分布を目で確かめる手段になる（G1・G4） |
| D17 | 推論の口は `state-value-net.forward`、出力の鍵は `state_value`、形は 1 行に 1 値（[B,1]）とする。Q の Network のうち V が要る Branch だけと、V の Network を続けて計算する | G1、P41・P42。形は Dueling の `v` と同じ。`policy-net.*`・`target-net.*` の出力は変えない |
| D18 | V の無い重みを V 有効で読むと、V だけを初期値で始めて警告を 1 回出す。V を持つ重みを V 無効で読むとエラーにする。V 無効のときの保存の形は今のままにする | G5、P9・P13・P44。学んだ V を黙って捨てない |
| D19 | FP16 の AMP と V は併用できない。BF16 の AMP は併用できる | P49。skip と同じ線にそろえる。勾配のスケーリングを V の optimizer へ広げる仕事は、FP16 で V を使う需要が出てから行う（§8 の U3） |
| D20 | V の Network の既定の構造は、`main_feature` を、幅 128 の層 2 つに通して 1 値を出す形とする。初期化は今の Head の設定に従う | P43。層の並びと幅は skip の既定にそろえる。`main_feature` の幅は構成で違うが、入力の幅は組み立てのときに決まるので、題材ごとの設定は要らない |
| D21 | V の入力は τ に依ってはならない。依る構成は構築時にエラーにする | P41・P43。V は 1 つの状態に 1 つの値で、τ ごとに変わる入力では定まらない |
| D22 | V の Network に Noisy の層を置くと、構築時にエラーにする | V は探索に使わないので、雑音は教師との差を増やすだけである（N1）。要る実験が出たら足す |
| D23 | V が無効なら、Replay の列と欄、Network、optimizer を作らず、forward の回数・乱数の消費・損失・優先度・checkpoint の形を今と同じにする。Q の Network の公開出力だけは、V の入力の鍵 `state_value_context` が 1 つ増える | P13。公開出力は、もう計算してある Branch に名前を付けるだけなので、計算は増えない。skip の `skip_context` と同じ形である（P43） |
| D24 | 学び具合のメトリクス 6 本を `metrics.scalar.@state_value` に置く。既定の連鎖には入れない | G4。既定に入れると、V を使わない Run の記録が変わる |
| D25 | SAIL項と上位エピソード記憶が使う前提の検査（動的なスケール、自動の後段スケール、分解しない内的報酬を止める検査）は、V には掛けない。2 つの検査を 1 つにまとめる仕事（P58）は、この RFD に取り込まない | D5 により、V の教師は報酬スケーラと内的報酬を通らない。V に要るのは D10 の割引率の検査だけである |
| D26 | エピソードの終わりは、環境が出す終端の印のままとする | P3。Life を失った時点を終端にする設定なら、V は Life 1 つ分の収益を学ぶ。そこでも Life をまたいだ収益を学ぶ案は消える。制約ではない。Life で区切らない設定にすれば学べるので、V だけの終わりの印は作らない。設計文書に書く |
| D27 | V を有効にする Run プロファイルは足さない。設定例は設計文書とユーザーガイドに書く | N4。どの題材で使うかが決まってから足す |

## 4. 利用者向け仕様

### 4.1 設定

V を足して学ぶ。

```ini
DefaultDQNAgent : state_value.enabled = true
metrics.scalar.$ = metrics.scalar.@state_value
```

学習済みの重みを読み、Q を固定して V だけを学ぶ。

```ini
DefaultDQNAgent : auto_load_file = <V の無い checkpoint>
DefaultDQNAgent : state_value.enabled = true
DefaultDQNAgent : learner.learning_rate = 0
DefaultDQNAgent : learner.state_value.learning_rate = 1e-4
```

設定キーは次のとおり。`DefaultDQNAgent.@baseline` に `?=` の既定として置く。

| キー | 既定 | 型と値域 | 意味 |
|---|---|---|---|
| `state_value.enabled` | false | 真偽 | V を作り、学び、保存する |
| `net.body.output.[state_value_context]` | `main_feature` | Q の Network の Branch 名 | V の Network へ渡す特徴 |
| `state_value.net.*` | 下の構造 | 通常の Network と同じ書き方 | V の Network の構造 |
| `learner.state_value.learning_rate` | 1e-4 | 0 以上の有限値。予定で変えられる | V の Network だけの学習率 |
| `learner.state_value.feature_gradient` | `stop` | `stop`、`merge` | V の損失の勾配を特徴へ返すか |
| `learner.state_value.loss_weight` | 1.0 | 0 以上の有限値 | 逆伝播する V の損失に掛ける重み |
| `learner.state_value.reward_scale` | 1.0 | 正の有限値 | 環境の報酬に掛ける定数 |
| `learner.state_value.truncation_mode` | `exclude` | `exclude`、`terminal` | 打ち切りで終わったエピソードの扱い |

```ini
DefaultDQNAgent.@baseline : net.body.output.[state_value_context] ?= main_feature
DefaultDQNAgent.@baseline : state_value.net.branch.[state_value_feature].bind ?= state_value_context
DefaultDQNAgent.@baseline : state_value.net.branch.[state_value_feature].structure ?= StateValueFC1 > StateValueReLU > StateValueFC2 > StateValueReLU
DefaultDQNAgent.@baseline : state_value.net.body.output.[features] ?= state_value_feature
```

`StateValueFC1` と `StateValueFC2` は幅 128 の全結合層、`StateValueReLU` は ReLU で、`nn.txt` に置く。V の Network の Branch は、Q の Network が公開した出力のほかに、観測の鍵も受け取れる。観測だけを受け取る構造にすると、V は特徴を Q と共有しない。

使うときに知っておくこと（設計文書にも書く）。

- **単位**: 出力の `state_value` は `reward_scale` を掛けた単位である。環境の報酬の単位に戻すには `reward_scale` で割る。`reward_scaler.*` とは別の設定で、互いに影響しない。環境が報酬を切ってから渡す題材（既定の Atari。P56）では、V も切ったあとの報酬の収益を学ぶ。
- **`reward_scale` の選び方**: 教師の大きさが 1〜10 ほどになる値を選ぶ。既定の 1.0 のままだと、1 局の点が 200 前後になる LunarLander では教師が 100 の桁になり、学習率 1e-4 で出力がその大きさに届くまでに多くの更新が要る見込みである（測っていない）。`reward_scaler` が定数のスケールの題材では、`reward_scaler.constant_scale` と同じ値にすると、Q と同じ単位で並べて読める。
- **学ぶ方策**: V が表すのは、記録を作った学習の Actor の価値である。ε・NoisyNet・skip による探索を含み、Replay に残る少し前の方策も混ざる。評価の Greedy の価値ではない。Q を固定して V だけを学ぶときも、学習の Actor の探索はそのまま残る。評価の方策の価値に近づけるには、学習の Actor の探索の設定を評価に合わせる。
- **教師の付く範囲**: 割引収益はエピソードの終わりに書くので、教師はエピソードの終わりに近い状態ほど多く付く。終わりから数えて、1 つの lane が Replay に持てる長さより前の状態には、一度も付かない（P52）。長いエピソードの序盤の V は、学んだ範囲の外の推定になる。
- **`merge` の学習率**: V 専用の学習率が効くのは V の Network だけである。`merge` で特徴へ流れた勾配は、Q の学習率で更新される。Q の学習率が 0 なら、`merge` でも特徴は動かない。
- **`stop` での `loss_weight`**: Adam は勾配の大きさで割って更新するので、`stop` で `loss_weight` を変えても、V の更新の大きさはほとんど変わらない。変わるのは勾配の上限の効き方である。
- **Q を固定した使い方**: Q の学習率を 0 にしても、target は online へ同期していき、観測の統計を使う構成では統計の更新で Q の出力が変わる（P45）。
- **`exclude`**: 終端で終わったエピソードだけから学ぶ。うまくいったエピソードほど上限まで続く題材では、V は低い側に寄る。早く終わるほど点が高い題材では、高い側に寄る。
- **`terminal`**: 打ち切りの時点から先の報酬を 0 とみなすので、打ち切りに近い行ほど低くずれる。割引率 0.997 では約 1,533 step、0.99 では約 458 step より先の重みが 1% を下回る。上限が 100 step の GridMaze（割引率 0.995）では、上限の時点の重みが約 0.61 残るので、教師は大きくずれる。
- **再開で変えた値**: `reward_scale`・割引率・`truncation_mode` を変えて再開しても、検出しない。V は新しい教師へ学び直す。

### 4.2 学習

更新 1 回の V の損失は、Replay 本体から来て、収益が分かっている行だけで計算する。

- 行 i の教師は `reward_scale × G_i`。G_i は、環境の報酬から作った割引収益で、行動の前の状態に対応する。
- V の損失は `Σ w_i (V_i − reward_scale × G_i)² ÷ 教師のある行の数`。w_i は標本の重みで、優先度付きの抽選を使わない構成では 1 とする。
- V の入力は、Q の学習の forward が公開した特徴である。Q の Network を余分に通さない（P46）。
- 教師のある行が 1 つも無い更新では、V の勾配は 0 になる。V の optimizer は通常どおり 1 回進むので、weight decay と、過去の勾配の慣性の分だけ V の重みが動く。
- TBO、Munchausen、n-step、内的報酬、報酬スケーラは、V の教師に掛からない。
- V は優先度に影響しない。

どの Network の勾配でも、非有限の値を見つけたら、どの重みも更新する前に止める（今の skip と同じく、テンソルの検査を有効にしたビルドで働く）。

### 4.3 構築時の判定

設定の値は、V が無効でも §4.1 の表の型と値域で検査する。空、型違い、表に無い選択値、非有限、値域の外は、完全なキー・実際の値・期待を示してエラーにする。

V が有効なときは、さらに次を検査する。`learner.enabled` の値によらない。上から順に当て、最初に当たった行の理由で止まる。どれにも当たらなければ構築する。

| 条件 | 結果 |
|---|---|
| FP16 の AMP を使う（`learner.use_amp` が真で `learner.use_amp_bf16` が偽） | エラー。3 つのキーを示す |
| `learner.gamma` が定数でない | エラー。予定の種類と、定数が要る理由を示す |
| V の Network の入力が、Q の Network の公開出力にも観測にも無い鍵を参照する | エラー。鍵と、使える鍵の一覧を示す |
| V の Network の入力が τ に依る | エラー。τ に依る Branch の名前を示す |
| V の Network に、Noisy を有効にした層がある | エラー。層の名前を示す |
| V の Network の Body が `features` を公開しないか、その形が [B, 特徴の数] でない | エラー。実際の形を示す |

次は V と同時に使える: 通常・QR・IQN の Q、Dueling の有無、Munchausen、TBO、PER、n-step、SAIL項、上位エピソード記憶、skip（勾配のどの扱いでも）、内的報酬（合算でも、Head を分けても。skip と Head を分ける構成を同時に使えないのは今と同じ。P22）、動的な報酬スケーリング、BF16 の AMP。

### 4.4 推論

`state-value-net.forward` は、観測を受け取り、`state_value`（[B,1]）を返す。評価の形で計算し、雑音も Dropout も入らない。1 枚の観測から履歴を作る方法は、`policy-net.forward` と同じである（P42）。Head を分けた内的報酬の構成でも、内的報酬との合成は通さない。

V が無効のとき、この口は無い。画像メトリクスの設定で指定すると、今と同じ「無い関数を指定した」エラーで起動時に止まる。

```ini
image.shm.[state_value] : sweep_obs.network_key = state-value-net.forward
image.shm.[state_value] : sweep_obs.output_key = state_value
```

HeatMap の画面では、V が有効な Agent のときだけ、ネットワークの選択肢に `state-value-net` を出す。選んだときの関数は `forward`、出力の鍵は `state_value` だけを許し、ほかの組み合わせは今の組み合わせの検査と同じく、理由を示して止める。

### 4.5 評価の Trace

```ini
app.eval_trace_panel.columns.[411] = $agent_step state_value label:V
```

見出しは `V_s` にしない。過去の Trace の `V_s` は合法手の最大の Q で、同じ見出しが 2 つの値を指すためである。

V は、その step の行動の選択で Q が受け取ったのと同じ入力（履歴と直前の行動を含む）で計算する。計算は §4.4 の推論と同じ評価の形で、雑音は入らない。重みは online のもので、Actor が target の重みで行動していても変わらない（D3）。

評価の Actor が写しで動くとき（既定）は、Actor が重みを写すのと同時に online の Q と V も写し、次に写すまで同じ写しで計算する。写しを持たない Actor では、step ごとに学習中の重みを読む。Trace の画面を閉じている間は、写しも計算もしない。

列があるときは、Trace の 1 step ごとに Q の Network の要る Branch と V の Network を 1 回ずつ計算し、写しで動く Actor では Q と V 1 組分のメモリが増える。

行の条件は重ならず、どの Agent も 1 行だけに当たる。

| Agent の状態 | `$agent_step state_value` の列 |
|---|---|
| DefaultDQNAgent、V 有効 | V の予測 |
| DefaultDQNAgent、V 無効 | 空欄。V が無効なので計算しないことを、Run ごとに 1 回 INFO で知らせる |
| RainbowAgent | 知らない鍵として、最初の読み出しで止まる（step ごとの診断は同じ部品で作るが、V を持たない。P48） |
| step ごとの診断を持たない Agent（PPO など） | 空欄（今と同じ） |

**古い設定での注意**: 利用者の手元の設定に `$agent_step state_value` の列が残っていると、合法手の最大の Q から、V の予測（V 無効なら空欄）へ黙って変わる。今までの値は `q_state_value` で読む。`extrinsic_state_value`・`intrinsic_state_value` の列は、知らない鍵として、評価の Trace の画面を開いて最初に値を読むときに止まる。

実験記録の下に複製した実効設定（P55）を `--config` で再実行するときも同じである。`state_value` の列は空欄になり、Head 別の列を持つ設定は、Trace の画面を開くと止まる。開く前に、列の鍵を新しい名前へ書き換える。画面を開かなければ、学習の結果は変わらない。

### 4.6 メトリクス

`metrics.scalar.@state_value` に置く。どれも学習の更新ごとの値で、平均は教師のある行だけで取る。

| tag | 鍵 | 値 |
|---|---|---|
| `57_agent_state_value/01_loss` | `state_value_loss` | 予測と教師の差の 2 乗の平均。標本の重みも `loss_weight` も掛けない |
| `57_agent_state_value/02_return_known` | `state_value_return_known` | Replay 本体から来た行のうち、教師のある行の割合 |
| `57_agent_state_value/03_mean` | `state_value_mean` | 予測の平均 |
| `57_agent_state_value/04_target_mean` | `state_value_target_mean` | 教師の平均。`reward_scale` を掛けた単位で、03 と直接比べられる |
| `57_agent_state_value/05_explained_var` | `state_value_explained_variance` | `1 − Var(教師 − 予測) ÷ Var(教師)`。1 なら教師のばらつきを説明しきり、0 なら平均を出すのと同じ |
| `57_agent_state_value/06_grad_norm` | `state_value_grad_norm` | V の Network の勾配のノルム。クリップの前 |

| 状態 | 値 |
|---|---|
| V が無効 | 6 本とも NaN |
| V が有効で、教師のある行が 0 | 02 は 0、06 は 0、ほかは NaN |
| 教師のある行が 1 | 05 だけ NaN |
| 教師の分散が 0 | 05 だけ NaN |

表は上から順に当て、最初に当たった行で決める。どれにも当たらなければ、6 本とも有限の値である。`merge` のとき、Q の勾配のノルムと更新量のメトリクスは V から流れた分を含む。勾配の雑音の診断は、Q の損失だけを見る（skip と同じ）。

### 4.7 checkpoint

重みと設定の組は、次の 4 行のどれか 1 つに当たる。

| 重み | 設定 | 結果 |
|---|---|---|
| V なし | 無効 | 今と同じ |
| V なし | 有効 | Q・skip・内的報酬などを今と同じに読み、V の Network と optimizer は初期値で始める。警告を 1 回出す |
| V あり | 有効 | V の Network と optimizer の状態も戻す。学習率・weight decay・eps は今の設定の値に置き換え、違えば知らせる（P50） |
| V あり | 無効 | エラー。`state_value.enabled` の完全なキーを示す |

V を持つ保存は、中身を読む前に V の有無が分かる書式にする。V を知らない古い実行ファイルは、知らない書式として止まる（P44）。V の Network の構造が保存と違うときは、今の Network の読み込みと同じくエラーになる。

## 5. 実装契約と移行対象

### 5.1 Replay の公開の口

- 報酬の形は、列の合計（成分の数 + 割引収益だけに使う列の数）が 1 なら [lane]、2 以上なら [lane, 列の合計] とする。ほかの形は止める。成分の数だけで決める[今の検査](../../src/core/base/src/replay_buffer_impl.cpp#L1545)を、列の合計で決めるように広げる。渡す関数の宣言は変えない。
- 割引収益だけに使う列は、1 step ごとの値を記録し、割引収益の計算だけに使う。n-step の収益、初期優先度の見積もり、上位エピソード記憶の点数には使わない。
- 割引収益の欄は 0 個以上を指定でき、それぞれに、標本に載せる鍵、読む報酬の列、割引率を読む成分、打ち切りの扱いを持つ。標本には、鍵の値と、鍵に `_known` を付けた印を載せる。分からない行の値は 0、印は偽である。
- 構築時に次をエラーにする: 鍵が空、鍵（`_known` を付けたものを含む）が互いにか既存の標本の鍵と重なる、読む列が範囲の外、割引率の成分が範囲の外、割引収益だけに使う列の数が負。どの欄も読まない列は許す。
- 欄を持つ Replay で lane ごとの差し替えを止める今の規則は、欄が 1 つ以上あるときに当てる。
- 上位エピソード記憶の Replay は、割引収益の欄も、割引収益だけに使う列も持たない。記憶の側の行では、V の欄は 0 と「分からない」になる（P31）。
- SAIL項の欄の鍵は今のまま `episode_discounted_return` とする。V の欄の鍵は DQN の側で決め、Replay の公開の口には出さない（P51）。

V が有効なとき、DefaultDQNAgent は環境の報酬を、報酬スケーラを通す前の値のまま、最後の列に入れて渡す。成分が 1 つなら 2 列、内的報酬の Head を分ける構成なら 3 列になる。`reward_scale` は、損失を計算するときに掛ける。

### 5.2 状態価値の Network

- 組み立ては skip と同じ手順にする。Q の Network の公開出力の形を確かめ、参照する鍵だけを入力にして作り、作った直後に 1 回通して形を検査する。
- 初期値の乱数は V 専用の名前から作り、Q・skip・Replay・Actor の乱数の列を変えない。
- 構造の図と、形とパラメータ数のログを、skip と同じに出す。
- `learner.enabled` が偽なら、V は推論だけに使う。
- 推論と、写しを持たない Actor の Trace の計算は、学習の更新と重ならないように、今の Q の推論と同じ読み取りの排他の中で行う。
- Trace のための online の Q と V の写しは、Actor の同期に従う今の仕組み（P39）で、Actor が重みを写すときの排他の中で Actor の device に作る。排他を別に取らない。online の重みで動く Actor の Q の写しを使い回すかは、実装で決める。

### 5.3 更新の順序

Q・skip・内的報酬の更新の経路は今の順のまま保ち、V を次のように足す。

| 構成 | `stop` | `merge` |
|---|---|---|
| Q だけ、または skip・内的報酬を同じ更新にまとめる構成 | V の損失を V の Network だけへ逆伝播する | V の損失を Q の損失に足し、1 回で逆伝播する |
| skip の勾配を分ける構成 | 同上 | Q の損失の側に足す |
| 内的報酬の勾配を分ける構成 | 同上 | 外的報酬の損失の側に足す |

どの構成でも、すべての勾配を取り終えてから検査し、クリップし、それぞれの optimizer を進める。V の更新のために、値を CPU へ読み戻す回数を増やさない。

### 5.4 Trace の入力

Actor は、Q に渡した入力を、行動の情報の専用の口で診断に渡す。`GetInfo()` と `GetAuxData()` には載せない。前者は Replay に保存され、どちらも Trace の書き出しに出るためである（P54）。入力を保持するのは、V の列を求められた Actor だけにし、テンソルは複製しない。診断の側で履歴を組み立て直さない。組み立てを 2 か所に置くと、Q の入力とずれるためである（P40）。行動の情報から入力を読めないときは、列の鍵を示して止まる。

### クラス一覧

> 従えない事情があれば、実装する側が理由を実装計画に書いて変えてよい（質問しない）。ただし、一覧に無い機能グループを新しく立てるときは、作る前に開発者に確かめる。

| 名前 | 区分 | 責務 | 置き場 |
|---|---|---|---|
| StateValueConfig | 新規 | V の有効・Network の構造の設定を持ち、検査する | DQN・dqn_config |
| LearnerConfig の中の状態価値の設定 | 新規 | V の学習率・勾配の扱い・重み・倍率・打ち切りの扱いを持ち、検査する | DQN・dqn_config |
| StateValueHead、StateValueHeadFactory | 新規 | 特徴から `state_value` を 1 値で出す | DQN・dqn_heads |
| StateValueNetworkDefinition | 新規 | V の Network を作るための指定をまとめる | DQN・dqn_network_model |
| NetworkModel | 変更 | V の Network を持ち、推論の口・保存・読み込み・図と、Trace のための写しを受け持つ | DQN・dqn_network_model |
| Learner | 変更 | V の教師を読み、損失・更新・メトリクスを受け持つ | DQN・dqn_learner |
| DefaultDQNAgentConfig、DefaultDQNAgent | 変更 | 設定の読み取り、報酬の列の追加、保存の書式、推論の口、V の診断を受け持つ | DQN・default_dqn_agent |
| StateValueStepDiagnosticsProvider | 新規 | 今の診断を包み、V の列を足す。Actor が重みを写すときに、online の Q と V を写す | DQN・default_dqn_agent |
| Actor、DQNActionInfo | 変更 | 求められたときだけ、Q に渡した入力を行動の情報の専用の口で渡す。診断の名前を改める | DQN・dqn_actor |
| DqnComponentAssembler、DQN の計算の関数 | 変更 | 診断と優先度の見積もりの名前を改める | DQN・dqn_assembler、dqn_math |
| ReplayBufferConfig、ReplayEpisodeDiscountedReturnConfig | 変更 | 割引収益の欄を複数にし、割引収益だけに使う列の数を持つ | core・replay_buffer |
| DefaultReplayBuffer、ReplayExperienceStorage、EpisodeCapturingReplayBuffer | 変更 | 列を記録し、欄ごとに書き戻し、標本に載せる。記憶へは成分だけを渡す | core・replay_buffer_impl |
| ComputeExplainedVariance（関数） | 変更 | PPO から共通の置き場へ移し、使う行を選べるようにする（P47）。PPO の値は変えない | core・advantage |
| SweepHeatMapDialog | 変更 | Agent が持つ推論の口に合わせて、ネットワークの選択肢を出す | runner・HeatMapPanel |

### 移行対象

**診断の改名（D14）**。検索は `state_value`・`StateValue`・`V_s` を、大文字と小文字を区別して、追跡しているファイルの全体にかけた（437 ファイル）。区別しないと 9 ファイル増えるが、`_dupenv_s` などの関数名、Java の変数名、課題の文で、診断の名前ではない。どのファイルも、次の 1 行だけに入る。

| 扱い | 対象 |
|---|---|
| 直す | `apps/runner/config/common.txt`（列 410）、`apps/runner/config/Atari.txt`（42・43 行）、`src/algo/dqn/src` の 12 ファイル、[config_test.cpp](../../src/core/base/src/config_test.cpp#L1174)、設計文書の日本語版 [020](../design/020_user_guide_run.jp.md)・[140](../design/140_observability.jp.md)・[160](../design/160_applications_and_tools.jp.md)・[200](../design/200_dqn_agents.jp.md)・[214](../design/214_value_decomposition.jp.md)、CONTEXT.md の「Actor Qヒント」（この RFD の起票で直した）。合わせて 21 ファイル |
| 実装後の取り込みで直す | 設計文書の英語版 5（翻訳の工程）、wiki の概念のページとサマリ 11。合わせて 16 ファイル |
| 直さない（過去の記録） | ADR、実験記録（複製した実効設定を含む。再実行したときの列は §4.5 の注意のとおり）、過去の RFD と実装記録、課題、wiki の経緯の行、[RFD0094 の検証資材](../../src/core/base/testdata/rfd0094/compare_configs.py#L13)（当時の設定を比べる道具）。合わせて 395 ファイル |
| 直さない（別のもの） | `apps/tools/optuna_common.py`、[EvalTracePanel_test.cpp](../../src/apps/runner/src/EvalTracePanel_test.cpp#L1060)（報酬の列に付けた仮の見出し）、`replay_buffer_test.cpp` の観測の値と仮のヒントの列を指す名前、画像と動画の中の偶然の一致。合わせて 5 ファイル |

**Replay の口（D12）**: `replay_buffer.hpp`、`replay_buffer_impl.cpp`・`.hpp`、[dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp#L1040)（SAIL項の欄と、[記憶の Replay](../../src/algo/dqn/src/dqn_learner.cpp#L1099)）、`replay_buffer_test.cpp`、`dqn_learner_test.cpp`、[RFD0194 の期待の一覧](../../src/core/base/testdata/rfd0194/expected.jsonl#L263)（263・264 行。設定のエラー文を検査する道具が今も読む。直し方は下の「期待の一覧の直し方」）、設計文書 [010](../design/010_framework_overview.jp.md#L168)・[150 §6.1.2](../design/150_replay_buffer.jp.md#612-エピソード終端までの割引収益)。

**期待の一覧の直し方**: `expected.jsonl` は、道具の出力で作り直さず、手で直す。変えてよいのは次の 2 つだけである。

- この RFD が足す・直す・消すエラー・警告・INFO の文と、設定キーを渡す呼び出しの行。旧い欄の名前を持つ 263・264 行もここに入る。実装後の文に合わせて足す・直す・消す。どのファイルの何の文かを、実装記録に書く。
- この RFD が足す設定の欄の名前によって、触っていない文の拾われ方が変わった行。実装後の出力に合わせる。起草のときに、今のコードに `reward_scale` を足して当てると、そうなる行は 0 だった。§4.1 のほかの欄の名前は、今の設定にもある。

今ある 66 組のずれ（P59）は、この RFD では直さず、一覧にも足さない。置き場の [README](../../src/core/base/testdata/rfd0194/README.md) の方針に従い、当てた規則（[RFD0194](0194_config_key_full_names_in_messages_10rfd.md) §8.1・§8.7）と根拠を実装記録に残す。

**説明分散の関数**: `ppo_math.cpp`・`.hpp`、[ppo_learner.cpp](../../src/algo/ppo/src/ppo_learner.cpp#L518)、`ppo_math_test.cpp`（共通の側のテストへ移す）。

**設定**: `agent.txt`（§4.1 の既定）、`nn.txt`（V の層）、`metrics_scalar.txt`（`@state_value`）。`apps/runner/config` のどの題材の設定も、個別の変更は要らない。

**設計文書**: [200](../design/200_dqn_agents.jp.md) に状態価値の節を足し、§8.2 checkpoint に V の行を足す。[150](../design/150_replay_buffer.jp.md) に列と欄、[140](../design/140_observability.jp.md) に Trace の列とメトリクス、[020](../design/020_user_guide_run.jp.md) に §4.1 の 2 つの設定例と Trace の列の例を書く。

**ADR**: 新しい判断は [0113](../adr/0113-state-value-is-second-auxiliary-network-without-target.md)・[0114](../adr/0114-replay-discounted-return-columns-are-named-and-may-use-return-only-rewards.md) に書いた。次の 3 つは一部だけ変わるので、先頭に注記を足した。

| ADR | 変わる判断 |
|---|---|
| [0062](../adr/0062-networkmodel-holds-auxiliary-network-fed-by-primary-outputs-with-target-used-only-for-acting.md) | 補助の Network は online と target の対を持つ。V の補助は target を持たない（D3） |
| [0073](../adr/0073-replay-keeps-reward-components-and-builds-returns-per-component-discount.md) | Push の報酬の列は、すべて成分である。成分のあとに、割引収益だけに使う列を持てる（D12） |
| [0103](../adr/0103-replay-keeps-episode-discounted-return-per-slot-written-back-at-episode-end.md) | 割引収益の欄は 1 つである。名前の付いた欄を複数持てる（D12） |

### 同じ箇所に触る、まだ実装していない RFD

どれとも順不同である。先に入った側の形を基準にし、あとから入る側が、重なった箇所の受入を再実施する。段階を持つ RFD の途中で重なるときは、完結した変更の切れ目で取り込む。

| 重なる箇所 | RFD |
|---|---|
| `$agent_step state_value` を設定例に使う | [RFD0184](0184_eval_session_step_trace_10rfd.md)。この RFD が先なら、RFD0184 の例は `q_state_value` に読み替える。RFD0184 が先なら、この RFD の改名の対象にその設定を含める |
| 補助の Network と skip の更新 | [RFD0183](0183_temporl_skip_followups_10rfd.md) |
| Learner・Replay・Actor の整理 | [RFD0212](0212_dqn_actor_learner_replay_refactors_10rfd.md)、[RFD0171](0171_replay_eviction_sample_count_10rfd.md)、[RFD0134](0134_network_lock_audit_10rfd.md) |
| 教師の計算と更新の軸 | [RFD0148](0148_target_update_step_axis_10rfd.md)、[RFD0162](0162_decision_aligned_nstep_10rfd.md)、[RFD0167](0167_smdp_transition_duration_10rfd.md)、[RFD0168](0168_nstep_target_correction_10rfd.md) |
| Head と AMP の作り | [RFD0164](0164_nn_forward_amp_consolidation_10rfd.md)、[RFD0165](0165_nn_head_projection_separation_10rfd.md)、[RFD0166](0166_noisynet_effective_weight_spectral_norm_10rfd.md)、[RFD0172](0172_bootstrapped_multihead_q_10rfd.md) |
| 内的報酬 | [RFD0173](0173_intrinsic_reward_novelty_10rfd.md) |
| 設定ファイルの置き場とメトリクスの番号 | [RFD0181](0181_config_file_layout_10rfd.md)、[RFD0108](0108_metrics_tag_numbering_10rfd.md) |

RFD0167（遷移ごとの経過時間を割引に通す）があとから入るときは、割引収益の計算にも経過時間を通すかを、その RFD で決める。

## 6. 受入

CPU、固定 FP32、相対誤差 1e-5、絶対誤差 1e-6 で比べる。「一致」とだけ書いた項目は完全一致である。設定・Network・Learner・checkpoint は `dqn_config_baseline_test.cpp`・`dqn_network_model_test.cpp`・`dqn_learner_test.cpp`・`dqn_concrete_test.cpp`、Replay は `replay_buffer_test.cpp`、説明分散は `advantage_test.cpp` で検査する。

| 項番 | 検査と合格条件 |
|---|---|
| A1 | **教師の値**。割引収益だけの列に [1,2,4]、成分の列にその 0.1 倍を入れ、割引率 0.5 で、V の欄は [3,4,4]。[0,0,−1] と割引率 1 で [−1,−1,−1]。n-step を 1 と 3 にしても同じ。成分の n-step の収益は、列を足さない Replay と一致する |
| A2 | **混ざらない**。終わる時期の違う 2 つの lane と、エピソードより短い容量で、教師は同じ lane の同じエピソードの、残っている遷移だけに書かれる。別の lane の終わりでは変わらない。上書きした遷移は 0 と「分からない」に戻る |
| A3 | **打ち切り**。2 つの欄を同時に持ち、片方を「打ち切りを除く」、片方を「終わりとみなす」にして、打ち切りで終わるエピソードを入れる。前者は分からないまま、後者は打ち切りの時点までの収益になる。終端と打ち切りが重なれば、両方とも書かれる。まだ終わっていないエピソードは、両方とも分からない |
| A4 | **Replay の不正な指定**。§5.1 のエラーの各条件を 1 つずつ、範囲の両端を含めて拒否する。報酬の形は、列の合計が 2 以上なら、列が足りない・多い・1 次元のときに拒否し、列の合計が 1 なら、2 次元のとき（[lane, 1] を含む）に拒否する。どの欄も読まない列を持つ指定は通る |
| A5 | **skip の窓との同時使用**。成分 1 つと割引収益だけの列 1 つで、窓の抽選が動き、V の欄も A1 と同じ値になる。成分 2 つと窓の組は、今と同じくエラーになる |
| A6 | **上位エピソード記憶**。記憶の行を混ぜた束で、SAIL項の欄は今と同じ値と印を持ち、V の欄は 0 と「分からない」になる。記憶の行の観測と収益だけを変えても、V の損失、V の重みの更新、`02_return_known` は変わらない。本体 4 行（うち教師あり 3 行）に記憶の 2 行を混ぜた束で、`02_return_known` は 0.75 になる |
| A7 | **損失とメトリクスの値**。予測 [1,2,3,4]、印 [真,真,偽,真]、割引収益 [3,4,9,4]、`reward_scale` 0.5、標本の重み [1,0.5,1,2] で、逆伝播する損失は 2.75、`01_loss` は 1.4166667、`02_return_known` は 0.75、`03_mean` は 2.3333333、`04_target_mean` は 1.8333333、`05_explained_var` は −20。`loss_weight` を 2 にすると、V の勾配だけが 2 倍になり、`01_loss` は変わらない |
| A8 | **教師が少ない束**。0 行・1 行・教師の分散 0 で、メトリクスが §4.6 の表のとおりになる。0 行でも更新は止まらず、Q の重みは V を無効にした更新と一致する。V の重みに非有限の値を入れて更新すると、テンソルの検査を有効にしたビルドで、Q と V のどの重みも変わる前に止まる |
| A9 | **Q を変えない**。`stop` の V 有効と、V 無効の Learner を、同じ seed と同じ遷移の列で 20 回更新し、Q の online と target の重み、Q の optimizer の状態、PER の優先度、抽選された行が一致する。Q だけ、skip（まとめる・分ける）、内的報酬（合算、Head を分けて勾配をまとめる・分ける）の各構成で確かめる。スペクトル正規化を使う構成を 1 つ含める |
| A10 | **`merge`**。特徴の重みの勾配が、Q だけの勾配に、`loss_weight` を掛けた V の損失の勾配を足した値になる。skip・内的報酬の勾配を分ける構成では、Q 側（外的側）の勾配だけが変わり、skip 側・内的側の勾配は V 無効と一致する |
| A11 | **専用の学習率とクリップ**。Q の学習率 0 では Q の online の重みが変わらず、V だけが変わる。V の学習率 0 ではその逆になる。勾配の上限を V だけが超える束で、V の更新だけが縮み、Q の更新は V 無効と一致する。予定で変わる V の学習率が、更新のたびに反映される。V の optimizer の weight decay と eps は、Q の設定の値と一致する |
| A12 | **学べる**。報酬 [0,0,1]、割引率 0.5 の決まった 3 step の遷移を繰り返し入れ、`stop`、Q の学習率 0、V の学習率 1e-3、seed 1 つで 1,000 回更新すると、3 つの状態の予測と [0.25,0.5,1] の差の 2 乗の平均が、最初の 1/10 以下かつ 1e-2 以下になる |
| A13 | **checkpoint**。§4.7 の 4 行を 1 つずつ確かめる。V なし×有効では、Q の重みが保存と一致し、V が同じ seed の初期値と一致し、警告が 1 回だけ出る。V あり×有効では、推論の出力が保存の前と一致し、続けた 1 回の更新の結果が、保存せずに続けた結果と一致する。設定の学習率を変えて再開すると、新しい値が使われる。V あり×無効のエラーは `state_value.enabled` を示す。skip・内的報酬・動的なスケーリングを使う構成でも往復できる |
| A14 | **推論の口**。通常・QR・IQN と Dueling の有無、内的報酬の Head を分ける構成で、`state-value-net.forward` が [B,1] の `state_value` だけを返し、2 回呼んで一致する。online と target の重みを違えておき、値が、online の Q の Network が公開した特徴を V の Network に直接通した値と一致する。Q の出力に Noisy を使う構成でも一致する。`policy-net.forward` と `target-net.forward` の出力の鍵と値は V 無効と一致する。V 無効では口が無い |
| A15 | **構築時の判定**。§4.3 の表の各行を 1 つずつ拒否し、示すと書いたキーや名前がエラーに含まれる。BF16 の AMP では構築できる。§4.1 の各キーは、V 無効でも、空・型違い・値域の外・知らない選択値を拒否し、値域の端（学習率 0、`loss_weight` 0）を受け入れる。`reward_scale` は 0 を拒否する |
| A16 | **無効のとき**。V 無効の Agent で、Replay に渡す報酬の形と標本の鍵、Network と optimizer の数、保存の書式名と大きさが、V の設定を持たない構成と一致する。`@state_value` を選ぶと 6 本とも NaN になる。さらに、[RFD0103 の検証資材](../../src/core/base/testdata/rfd0103/run_validation.py)と同じ 6 構成・同じ短縮条件（8 lane、batch 16、8704 experience、seed 1、FP32、決定論的 backend、評価停止）で、実装の前に保存した実行体と、実装のあとの実行体を走らせる。走らせるたびに変わる実時間と資源の値（`90_perf/`・`91_resource/`・`92_resource/`）を除く全 scalar の tag・step・値が、6 構成とも一致する |
| A17 | **題材の設定**。CartPole・GridMaze・LunarLander・DropMerge・Atari の既定と、Atari の `main_feature` の幅が既定と違う構成（`run.@btrnet`）で、`state_value.enabled = true` だけを足して Network を組み立て、1 回の更新と推論ができる |
| A18 | **Trace**。V 有効で、列の値が、その step の行動の選択で Q が受け取った入力を、Actor が最後に重みを写した時点の online の Q と V に通した値と一致する。写したあとに学習の更新を挟んでも計算に使う重みは変わらず、写し直すと、その時点の重みになる。履歴を重ねる構成と、直前の行動を入力にする構成で、2 step 目以降も一致する。評価の Actor が target で行動するときも、online の Q と V の値になる。写しを持たない Actor では、更新のたびに最新の重みの値になる。列が無ければ、V の計算・写し・入力の保持のどれもしない。列があっても、`GetInfo()` と `GetAuxData()` の鍵は、列が無いときと一致する。§4.5 の表のほかの 3 行も確かめ、V 無効の行では INFO が 1 回だけ出る |
| A19 | **HeatMap**。V 有効のときだけ選択肢に `state-value-net` が出て、`forward` と `state_value` の組だけが通る。画像メトリクスの設定例で画像ができ、V 無効では起動時に既存のエラーで止まる。画面は実物でも見て確かめる |
| A20 | **改名**。今の値が `q_state_value`・`extrinsic_q_state_value`・`intrinsic_q_state_value` で読め、改名の前と一致する。既定の Trace の 410 の見出しは `V_q` になる。知らない鍵を止める検査は、[既存のテスト](../../src/core/base/src/metrics_test.cpp#L206)に任せ、古い鍵を書くテストは足さない。下の検索 1 と 2 が条件を満たす |
| A21 | **Replay の口の移行**。下の検索 3 が 0 件。SAIL項と上位エピソード記憶の既存のテストが、期待値を変えずに通る。設定のエラー文を検査する道具（P59）を、[README](../../src/core/base/testdata/rfd0194/README.md) の手順で実装の前と後に実行し、出力の差の行（`unexpected` と `missing`）が前後で完全に一致する。前は今の期待の一覧、後は直した期待の一覧に当てる。`git diff` で見た期待の一覧の差分が、§5 の「期待の一覧の直し方」の 2 つに収まる |
| A22 | **説明分散**。PPO の既存の値の検査が、移した関数で期待値を変えずに通る。使う行を選んだ結果が、その行だけを渡した結果と一致する |
| A23 | **メトリクスの設定**。`@state_value` の 6 本が §4.6 の tag と鍵で定義され、既定の連鎖に入っていない。tag は 40 文字以内である |
| A24 | **設計文書**。§5 の移行対象に挙げた日本語版に、§4.1 の「使うときに知っておくこと」の全部と、Trace の V がどの時点の重みによるかが書かれている |
| A25 | **Agent から Replay への受け渡し**。動的なスケーリングと合算の内的報酬を有効にした Agent に、決まった遷移を渡すと、V の欄の値が、環境の報酬だけから計算した割引収益と一致する。内的報酬の Head を分ける構成と、SAIL項を同時に使う構成（定数のスケール 0.1）でも一致し、SAIL項の欄は V 無効のときと一致する。`reward_scale` を変えても欄の値は変わらない。SAIL項と V で打ち切りの扱いを逆にすると、打ち切りで終わったエピソードの行の印が、欄ごとに設定のとおりに分かれる |

検索はリポジトリの直下で行う。

検索 1: 0 件であること（今は 72 行・15 ファイル）。

```text
git grep -n -E "extrinsic_state_value|intrinsic_state_value|actor_state_value|bootstrap_state_value|ActorStateValue|IntrinsicStateValue|ExtrinsicStateValue" -- src apps "docs/design/*.jp.md" CONTEXT.md
```

検索 2: RFD0094 の検証資材の 1 行だけであること（今は 3 行）。

```text
git grep -n "state_value label:V_s" -- src apps
```

検索 3: 0 件であること（今は 22 行・7 ファイル）。

```text
git grep -n -P "[.:]episode_discounted_return\b|episode_discounted_return\.|Config episode_discounted_return\b" -- src "docs/design/*.jp.md"
```

## 7. issue の対応表

| ID | 題 | area | 現在の根拠 | 確定事項 | 受入 |
|---|---|---|---|---|---|
| [issue-20261226-51b760](../management/issues/issue-20261226-51b760.md) | DefaultDQNAgent に、外的報酬の割引収益（Monte Carlo Return）を予測する、Q から独立したスカラーの Value Head を追加する | 324_dqn、318_rl_core | [Dueling の v](../../src/algo/dqn/src/dqn_heads.cpp#L619)、[診断の値](../../src/algo/dqn/src/dqn_actor.cpp#L183)、[欄を有効にする条件](../../src/algo/dqn/src/dqn_learner.cpp#L1040)、[欄に入る報酬](../../src/algo/dqn/src/default_dqn_agent.cpp#L1218) | D1〜D27 | A1〜A25 |

課題の受入の例は、1 が A1・A25、2 が A2・A3・A8、3 が A12・A13・A16・A7、4 が A9・A11 に当たる。

## 8. 未決事項と範囲外の候補

設計に未決は無い。次は、条件がそろったら扱う。課題に記録したのは U5 だけで、ほかはこの表を正本とする。

| 番号 | 内容 | 理由と再開条件 |
|---|---|---|
| U1 | V の損失の勾配を、Q と別の optimizer の状態で特徴へ返す形（skip の `split` に当たる） | 実験の結果が要る。`merge` でクリップが増えて Q の成績が落ちたら扱う |
| U2 | 打ち切りで終わったエピソードのうち、終わりから遠い行だけを教師にする形 | 実験の結果が要る。`terminal` で終わり際のずれが問題になったら扱う |
| U3 | FP16 の AMP と V の併用 | 別の関心。FP16 で V を使う需要が出たら扱う |
| U4 | Q の更新の計算そのものを省いて、V だけを学ぶモード | 別の関心。V だけの学習を長く使い、Q の計算時間が惜しくなったら扱う |
| U5 | skip の Network と V の Network の共通の部分をまとめること | 別の関心。skip の側は skip 専用の書き方で、名指す行が多い（P20）。3 つ目の補助の Network が要るときか、[RFD0128](0128_dqn_agent_refactor_bundle_10rfd.md) で 2 つの Agent を寄せるときに扱う。[課題 d1d12b　リファクタリング候補 16 群](../management/issues/issue-20261111-d1d12b.md)の群 2 に記録した |
| U6 | V の損失を束の大きさで割る形 | 実験の結果が要る。`merge` で、教師の少ない束の雑音が Q の成績を落としたら扱う |
| U7 | 教師のある行が、エピソードの終わりから何 step 前かを示すメトリクス | 実験の結果が要る。V の誤差が序盤に偏ると分かったら扱う。終わりまでの step 数は今の Replay に無く、欄を足す仕事になる |

## 9. グリルの材料

決定ではなく、決めるまでの材料である。

### 9.1 開発者の発言（2026-12-26）

- ゴールと非ゴール: 「これでよい」
- 欠けた前提（P14）の扱い: 測ることを書かずに決める
- V の置き場: 「別の Network」
- 特徴への勾配: 「止める・流すの 2 択」
- 教師の単位: 「環境の報酬×専用の定数」
- 上位エピソード記憶の行: 「入れない」
- 打ち切り: 「設定で選ぶ」
- Replay の口: 「報酬の後ろに列を足す」
- V だけを学ぶ使い方: 「V 専用の学習率」
- 名前: 「V を状態価値として本来かつ一般的な位置付けに」（`state_value` を選択）
- 今の診断の改名先: 「q_state_value」
- 評価の Trace: 「列を足したときだけ」
- 細部 14 件: 「推奨で埋める」
- 評価の Trace の V の重み: 「写すときに Q と V」（起草のあとに、草案だけを別モデルに読ませた検討で反対が出て、聞き直した）
- 起草と点検で決めた細部 12 件（τ に依る入力と Noisy の層を止める、教師が 0 行でも V の optimizer を進める、出力の形、V 無効のときの Trace と HeatMap、Trace の見出し、RainbowAgent の扱い、説明分散の置き場、実装の前後の Run の比較、U6・U7 を今は作らないこと、Head 別の旧い列を持つ設定が止まること）: 「推奨で埋める」

### 9.2 退けた案

| 論点 | 退けた案 | 理由 |
|---|---|---|
| V の置き場 | Q と同じ Network に Head を足す | V の無い重みを読めず、クリップを Q と共有する（P10・P18） |
| V の置き場 | Network・損失・保存を 1 つの専用部品がすべて持つ | Q の特徴・排他・保存の順を、専用部品と Learner の 2 か所で合わせることになる |
| 教師の単位 | Q と同じスケール後の報酬 | 動的なスケーリングを使う構成で、書いた収益が古い倍率のまま残る（P6・P7） |
| 教師の単位 | Q と同じスケール後の報酬を使い、動的なスケーリングなどの使えない構成を、SAIL項と同じ検査で止める | Q と同じ単位で読め、報酬の列も足さずに済む。ただし、動的なスケーリングが有効な共通の既定（P7）のままでは V を使えず、内的報酬を合算する構成でも使えない。課題が求める「報酬の値域に依らない」形から外れる |
| 教師の単位 | スケール後の値を割り戻す | 定数のスケールでしか戻せず、合算した内的報酬は分けられない（P5） |
| 記憶の行 | V の損失に入れる、設定で選ぶ | 学ぶ値が「記録を生んだ方策での期待値」でなくなる（P26） |
| 打ち切り | 常に使わない | 打ち切りが多い時期に教師が大きく減る（P29） |
| Replay の口 | 遷移の型に環境の報酬の欄を足す、渡す関数に引数を足す | DQN の都合が、すべての Agent が使う型と、上書きする 8 か所の宣言に広がる |
| V だけを学ぶ | 更新する対象を選ぶモード | 学習率 0 で同じことができる（P33） |
| 名前 | `episode_value` など、教師か区間を表す名前 | 状態価値の一般の名前を使う（D13） |
| Trace の V の重み | 毎 step、学習中の最新の重みを読む | 同じ行の Q と時点がずれ、V が学習の進みでも動く。step ごとに学習の更新を待つ |
| Trace の V の重み | V だけを写し、Actor の Q が出した特徴に通す | 評価の画面の Actor は既定で target の重みを使うので（P53）、V が学んでいない側の特徴を受け取り、値がずれる |
| 評価の Trace | 出さない、行動の選択のたびに計算する | 前者は V を 1 step ごとに確かめられない。後者は列を使わない Run も遅くなる |

### 9.3 Replay の公開の口の草案

名前は実装計画で改めてよい。

```cpp
/// エピソードの終わりまでの割引収益の欄 1 つ分。標本の info に key と key + "_known" で載せる。
struct ReplayEpisodeDiscountedReturnConfig {
    std::string key = kEpisodeDiscountedReturnKey;
    int reward_column = 0;          ///< Push の報酬の列番号。
    int gamma_component = 0;        ///< 割引率を読む成分の番号。
    bool include_truncated = false; ///< 打ち切りも終端として書き戻す。
};

struct ReplayBufferConfig {
    int reward_component_count = 1;    // 今のまま。n-step の収益を作る成分の数
    int episode_only_reward_count = 0; ///< 成分の後ろに続く、割引収益だけに使う列の数。
    std::vector<ReplayEpisodeDiscountedReturnConfig> episode_discounted_returns; ///< 空なら欄を持たない。
    // ほかは今のまま
};
```
