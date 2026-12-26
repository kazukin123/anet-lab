# RFD0232　PER の重要度重みの正規化を選び、Q ネットの更新幅を測る

> 2026-12-19 起票。グリルで決定。計測と検証の細部は推奨案を採用した。
> 起点は [課題 8e8678　PER のバッチ最大値による重みの縮みとばらつき](../management/issues/issue-20261219-8e8678.md)。既定は `max`。設定名と共通 Replay の公開メンバは一括移行する。
> 2026-12-19 改訂。§4.1・§8 の定数 β の指定を [ADR 0064](../adr/0064-profiledvalue-bare-scalar-reads-as-value-field.md) に合わせた。§1・§3・§9 に、選択機能を残し、既存の実験では max を維持して効果比較を行わない決定と、将来の比較の扱いを記した。

## 1. 問題とゴール

優先度付き経験再生（PER）は、よく選ばれる経験ほど損失に掛ける重要度重みを小さくする。現在は、抽選したバッチの最大重みで全行を割る。大きな重みが一つあると他の行まで小さくなる。バッチごとに倍率が変わるので、優先度の効き方を変えたときに、抽選と更新幅のどちらが学習に効いたのか分かりにくい。

同じ抽選結果に対して、行間の比を保ちつつ平均を 1 にする方式と、正規化を省く方式を選べるようにする。従来の計算を既定に保ち、既存の PER 設定をまとめ、更新後に Q ネットが実際にどれだけ動いたかを Run に記録できるようにする。実装の受入は §8 で行う。学習効果は今回は評価せず、比較方法を §9 に残す。

### 1.1 現状と根拠

[課題の試算](../management/issues/issue-20261219-8e8678.md#L43)は、指数分布と対数正規分布から作った優先度について各 2,000 バッチを調べたもの。バッチ 256、α＝0.6 で、β＝0.4 の平均重みは順に 0.43 / 0.53、β＝1 では 0.14 / 0.22。学習 Run の実測ではない。AdamW の履歴、勾配クリップ、重み減衰などが介在するため、重みの平均からパラメータの更新倍率を直接は推定できない。

[作業ノート §1〜3](../../reports/notes/per_importance_weight_normalization.md#L5)と原典を照合した。[PER §3.4](https://arxiv.org/pdf/1511.05952#page=5) は個々の重みを 1 以下に抑える目的を説明する。[Dopamine](https://github.com/google/dopamine/blob/master/dopamine/jax/agents/rainbow/rainbow_agent.py#L390-L414) はバッチ内最大、[PFRL](https://pfrl.readthedocs.io/en/latest/_modules/pfrl/replay_buffers/prioritized.html) はバッチ・記憶全体・正規化なしを選べる。[LaBER §3.3–4](https://proceedings.mlr.press/v162/lahire22a/lahire22a.pdf) の mean は再抽選前の候補の勾配ノルムの近似値を平均する。同論文の結果から今回の mean の優劣は決められない。

### 1.2 非ゴール・退けた案

| 案 | 今回扱わない理由 |
|---|---|
| 抽選則、TD 誤差から優先度を作る式、一様抽選で補う処理を変える | 変更自体は可能だが正規化の比較に別の差が混ざる。補完の是非は [課題 e90762](../management/issues/issue-20261111-e90762.md) で扱う。 |
| AdamW、学習率、クリップ、α・βを同時に最適化する | 設定を変更できても、更新幅の変化の原因を切り分けられなくなる。 |
| skip 専用ネットや層別の更新量まで記録する | 追加可能だが、今回は構成をまたいで Q ネット全体を比べる。層別診断は [0135_nn_block_metrics_10rfd.md](0135_nn_block_metrics_10rfd.md) の別の関心。 |
| mean を既定にして成績の向上を実装の合否にする | 一括移行は可能だが P5 の実測を欠き、既存の比較条件まで変わる。§9 の結果を得れば既定を再検討できる。 |

## 2. 前提

| 番号 | 種類 | 内容 | 出典 | 確かめ |
|---|---|---|---|---|
| P1 | 既存部品の働き | α は抽選、β は重みに効く。現在は抽選後に最大で割る。 | [要求](../../src/algo/dqn/src/dqn_learner.cpp#L1938)・[抽選](../../src/core/base/src/replay_buffer_impl.cpp#L1109) | 済み |
| P2 | 既存部品の働き | 行ごとの損失を重み付けして平均し、最適化する。 | [損失](../../src/algo/dqn/src/dqn_learner.cpp#L3178)・[更新](../../src/algo/dqn/src/dqn_learner.cpp#L1216) | 済み |
| P3 | 既存部品の働き | 抽選不足を補う行と、別に抽選して合流する上位エピソードの行がある。 | [補完](../../src/core/base/src/replay_buffer_impl.cpp#L1151)・[別記憶](../../src/algo/dqn/src/dqn_learner.cpp#L1096)・[合流](../../src/core/base/src/replay_buffer_impl.cpp#L2872) | 済み |
| P4 | 事実 | 平均重みの指標は通常 Replay の行を使う。 | [読出し](../../src/algo/dqn/src/dqn_learner.cpp#L3568)・[選択](../../src/algo/dqn/src/dqn_learner.cpp#L1528)・[設定](../../apps/runner/config/metrics_scalar.txt#L307) | 済み |
| P5 | 事実 | 正規化だけを変えた実際の学習効果は未確認。 | 欠け。前提なしで決めた。§1.1 の試算と区別する。 | 済み |
| P6 | 既存部品の働き | 勾配と勾配ノイズスケールは実更新前に測る。 | [勾配](../../src/algo/dqn/src/dqn_learner.cpp#L1467)・[ノイズ](../design/200_dqn_agents.jp.md#L857) | 対象外 |
| P7 | 用語 | β＝0 は補正なし。正規化を省いても β による補正は残る。 | [重み](../../src/core/base/src/replay_buffer_impl.cpp#L1142) | 対象外 |
| P8 | 事実 | 外部実装には割らない方式がある。LaBER の平均対象は異なる。 | §1.1 | 対象外 |
| P9 | 既存部品の働き | 両 Agent の既定と環境ごとの上書きがある。 | [DefaultDQN](../../apps/runner/config/agent.txt#L328)・[Rainbow](../../apps/runner/config/agent.txt#L478)・[Atari](../../apps/runner/config/Atari.txt#L115) | 対象外 |
| P10 | 用語 | IS は重要度サンプリング。重みの平均は per_is_weight_mean と呼ぶ。 | [既存の鍵](../../apps/runner/config/metrics_scalar.txt#L307) | 対象外 |
| P11 | 既存部品の働き | 内的価値の係数は誤差の診断にも使う。skip の係数は補助誤差の寄与を決める。 | [内的価値](../../src/algo/dqn/src/dqn_learner.cpp#L613)・[skip](../../src/algo/dqn/src/dqn_learner.cpp#L2825) | 対象外 |
| P12 | 事実 | 固定初期値と上限の単位は α 乗前。固定初期値は Learner のクリップを通らない。 | [初期化](../../src/core/base/src/replay_buffer_impl.cpp#L462)・[更新](../../src/algo/dqn/src/dqn_learner.cpp#L1568)・[変換](../../src/core/base/src/replay_buffer_impl.cpp#L1184) | 対象外 |
| P13 | 既存部品の働き | 抽選は最大で要求行数の 10 倍試し、不足分には正規化前に 1 を入れる。 | [試行](../../src/core/base/src/replay_buffer_impl.cpp#L1124)・[補完](../../src/core/base/src/replay_buffer_impl.cpp#L1160) | 対象外 |
| P14 | 既存部品の働き | skip・価値分解の split では共有部に複数回の更新があり得る。 | [共有部](../../src/algo/dqn/src/dqn_learner.cpp#L1284)・[skip](../design/200_dqn_agents.jp.md#L588) | 対象外 |
| P15 | 事実 | 同じ更新幅でも元の大きさが倍なら比は半分。既存の重み診断は更新前で σ を除く。 | [数値例](../../reports/notes/per_importance_weight_normalization.md#L25)・[診断](../design/200_dqn_agents.jp.md#L813)・[テスト](../../src/algo/dqn/src/dqn_network_integration_test.cpp#L245) | 対象外 |
| P16 | 既存部品の働き | grad_norm と grad_clip_ratio は勾配の大きさと閾値超過を表す。 | [読出し](../../src/algo/dqn/src/dqn_learner.cpp#L3443) | 対象外 |
| P17 | 既存部品の働き | 後続の優先度は TD 誤差に依存し、同じ seed でも全期間の抽選一致は保証できない。 | [更新前の誤差と反映](../../src/algo/dqn/src/dqn_learner.cpp#L3195)・[記憶への反映](../../src/core/base/src/replay_buffer_impl.cpp#L2227) | 対象外 |
| P18 | 事実 | α＝0 では正の優先度がすべて同じ抽選質量になる。 | [α 乗](../../src/core/base/src/replay_buffer_impl.cpp#L1203) | 対象外 |
| P19 | 既存部品の働き | 評価ごとに平均エピソード収益が得られる。 | [評価設定](../../apps/runner/config/metrics_scalar.txt#L26) | 対象外 |
| P20 | 既存部品の働き | Learner から共通 Replay の公開設定に抽選方法と初期値などを渡す。 | [呼出し側](../../src/algo/dqn/src/dqn_learner.cpp#L1068)・[公開設定](../../src/core/base/include/anet/replay_buffer.hpp#L82) | 対象外 |
| P21 | 既存部品の働き | 勾配ノイズスケールの任意購読は間隔 503。FP16 は非対応。 | [設定](../../apps/runner/config/metrics_scalar.txt#L403)・[条件](../design/200_dqn_agents.jp.md#L861) | 対象外 |

## 3. 確定事項

| 番号 | 決定 | 理由 |
|---|---|---|
| D1 | 両 Agent で max・mean・none を選べる。コード、両 @baseline、共通 Replay の正規化の既定は max。 | P1・P5・P7・P8・P9。既存の比較条件を保ち、割り方だけを比較する。 |
| D2 | 通常の PER 抽選ごとに、補完行も含む全行を同じ値で割る。別記憶との合流時は再正規化しない。 | P3・P13。補完行を含む元の比を保ち、別記憶の重み 1 も保つ。 |
| D3 | §4 のとおり既存の共通設定を learner.per.* に移行する。旧名の別名は作らない。 | P9・P10 と開発者指定（§10）。設定の置き場と読み手を一致させる。 |
| D4 | intrinsic.priority_lambda と skip.priority_lambda は各機能に残す。固定値と上限はそれぞれ value とする。 | P11・P12。誤差を合成する係数と共通の優先度設定を区別する。 |
| D5 | 公開設定も ReplayBufferConfig.per にまとめる。抽選方法は sampler_type、β は抽選時の引数を維持する。 | D3・P20。二重の有効フラグを持たず、設定名と転記先をそろえる。 |
| D6 | Run で任意に Q ネットの更新前後の差を測る。全更新後に共有部を一度数える。 | P2・P6・P14。更新の相殺も含めて測り、skip の有無をまたいで比較する。 |
| D7 | q_param_update_norm と q_param_update_ratio を公開する。比の分母が 0 なら比は NaN。 | D6・P15・P16。Q のパラメータと明示し、変化と元の大きさを分離する。 |
| D8 | §5 の任意購読を追加する。既定の Run には加えない。 | P4・P21。記録時に限り費用を払い、勾配ノイズスケールと測定点を合わせられる。 |
| D9 | §8 で受入を判定する。開発者の決定により §9 の効果比較は行わない。 | P5・P17。固定入力での正しさを、学習の経過とは独立に確かめる。 |
| D10 | 将来 §9 の設計で比較する場合は 4 群を使い、終盤の成績と安定性を保つ場合は途中の成績向上も改善に数える。 | P17・P18・P19。優先度なしの対照を置き、学習の早さと到達点を見る。 |

## 4. 利用者向け仕様

### 4.1 一括移行

表の両側に `learner.` を付ける。DefaultDQNAgent と RainbowAgent の設定、継承元、個別の上書き、コマンドライン、設定例で共通。設定を省略すれば現在と同じ継承・既定値を使う。型の読み方は既存の ConfigData、時間変化は [ProfiledValue](../../src/core/base/include/anet/schedule.hpp#L37) に従う。キーごとに該当する行をすべて検査する。

| 従来 | 新しい名前 | 型・許す値 | コードの既定と用途 |
|---|---|---|---|
| use_per | per.enabled | 真偽値 | true。false なら一様抽選 |
| per_alpha | per.alpha | 有限の実数、0 以上 | 0.6。抽選質量の指数 |
| per_beta とその配下 | per.beta とその配下 | 実数のスケジュール。使用値は有限で 0〜1（両端込み） | constant 0.4。start 0.4、end 1、steps 100000 の初期値も保持 |
| per_eps | per.eps | 有限の実数、0 以上 | 1e-6。誤差への加算値 |
| per_initial_priority_mode | per.initial_priority.mode | fixed / max / actor_approx | fixed。固定、更新履歴の最大、Actor の近似による初期化 |
| per_initial_priority | per.initial_priority.fixed.value | 有限の実数、0 以上 | 1。固定のときだけ使う |
| use_per_prio_clip | per.priority_clip.enabled | 真偽値 | false。誤差から作る優先度の上限を使うか |
| per_prio_clip_value | per.priority_clip.value | 有限の実数、0 以上 | 50。クリップ有効時だけ使う |
| 新設 | per.is_weight_norm_mode | max / mean / none | max。抽選した重要度重みの割り方 |

[両 Agent の設定](../../apps/runner/config/agent.txt#L328)はコード既定を上書きする。β は 0.4 → 1 の linear で DefaultDQN は 10,000,000、Rainbow は 20,000 exp step、クリップ有効・上限 20。既存値を維持し、新設行を両 @baseline に加える。

```text
DefaultDQNAgent.@baseline : learner.per.is_weight_norm_mode ?= max
RainbowAgent.@baseline : learner.per.is_weight_norm_mode ?= max
run.@per_mean : A2.learner.per.is_weight_norm_mode = mean
```

末尾は A2 を読む構成での上書き例。新しい Run プロファイルを配布する要件はない。β は定数の指定と既存の子キー、各 phase を含め、接頭辞だけを移す。単一区間の constant は `learner.per.beta = 0.4` のように書く。名前付き区間の定数だけは `learner.per.beta.phase.[name].value` に置く。他の単一区間は start と end を使う。linear、cosine、cosine_restart は正の整数 steps、cosine_restart は有限の正の cycle_mult、exponential は有限の正の time_constant が必要。phased は既存の区間名・順序・重複検査を適用し、各区間は phased 以外、正の整数 steps が必要。選択した型が使う値を [現行の検査](../../src/core/base/include/anet/schedule.hpp#L118)で確認する。時刻 0 の値で始め、更新末尾の exp step で次の要求用の値を決める。[先読みの順序](../design/200_dqn_agents.jp.md#L285)も維持する。

### 4.2 検査と組み合わせ

次の順で判定する。エラーならその場で止める。型変換は既存の設定読込を使い、明示した空のモード名、型に合わない入力、列挙外の値、範囲違反には完全な設定キー・入力値・期待する型または値域を含める。モード名は表の小文字と完全一致。異常値の丸めや既定値への置換は行わない。

1. PER 無効時も learner.enabled=false による学習休止時も §4.1 の各設定を[学習休止で戻る箇所](../../src/algo/dqn/src/dqn_learner.cpp#L1029)より前に単独で検査する。固定初期値は別の初期化方式でも検査する。クリップ上限も無効時に単独の値域を検査する。現行の [クリップ有効時の検査](../../src/algo/dqn/src/dqn_math.cpp#L490)から適用範囲が広がる。β の未選択の区間・項目には上記の既存規則を適用する。 学習休止なら単独検査までで終え、学習用 Replay は作らず、学習時の組合せに対する警告を出さない。学習中のみ次の 2、3 に進む。
2. 検査に通り per.enabled が false なら、全方式とも一様抽選。補正を使わず、学習用 Replay の初期化用の推定器や Actor ヒントも作らない。Q の更新量は購読できる。
3. true なら、初期優先度は選択した方式で決める。fixed は固定値、max は[1 を初期値](../../src/core/base/src/replay_buffer_impl.cpp#L1105)として、[反映した Learner 優先度の α 乗後の最大値](../../src/core/base/src/replay_buffer_impl.cpp#L1208)を履歴全体で保持し、その値を再度 α 乗せずに使う方式、actor_approx は既存の推定器を使う。クリップ有効なら従来どおり Learner と近似計算の生の優先度に上限を適用する。固定値はその対象外。α＝0 と actor_approx、ε＝0、クリップ上限 0 や ε 以下に対する [既存の警告条件と頻度](../../src/algo/dqn/src/dqn_math.cpp#L477)を新しい完全キーで維持する。初期化方式と割り方は独立で、すべての組合せで §4.3 を用いる。

学習用の分岐とは独立に、[ADR 0058](../adr/0058-approx-priority-column-computed-by-agent-step-diagnostics.md) の Evaluation Trace は PER の有無にかかわらず step の診断部品がヒントを組み立て直し、近似優先度を計算する。

単独の旧キーは通常の未読設定として扱い、併記時も新キーの値だけが効く。旧キー専用の検出や変換は設けない。新旧の実行体と設定を混ぜると旧実行体は新キーを、新実行体は旧キーを読めず、設定が適用されない。たとえば旧実行体が移行済みの [Atari の設定](../../apps/runner/config/Atari.txt#L844)を読んで実行に進むと、他に旧名の指定がなければ α＝0.2、β＝0.2 固定の代わりにコード既定の 0.6、0.4 固定になる。クリップもコード既定の無効になる。次の Run が設定を読み直すときに影響する。

### 4.3 抽選と正規化

通常 Replay の各 PER 抽選で、従来どおり有効件数 N、抽選木の各行の質量を総質量で割った確率 P、要求時の β を用い、正規化前の重みを w＝(N P)^(−β) とする。抽選順・抽選確率・初期優先度の由来・更新対象の識別子・乱数消費を変えない。試行上限で残った行は従来の一様抽選で補い、w＝1 を入れる。警告は Run ごとに初回に出す。

有効な抽選結果について指定方式の 1 行を適用する。対象は今回返す全 B 行。重複は出現ごとに数える。

| 方式 | 返す値 | w が 1, 3, 1, 1（後ろ 2 行が補完）の例 |
|---|---|---|
| max | 各 w を全行の最大値で割る。従来の計算順を保つ | 1/3, 1, 1/3, 1/3 |
| mean | 各 w を全行の算術平均で割る。1 を超える値も許す | 2/3, 2, 2/3, 2/3 |
| none | 各 w をそのまま返す | 1, 3, 1, 1 |

全行補完または β＝0 では全方式で全行 1。正の重みがすべて等しければ max と mean は 1、none は元の値。B＝1 も同じ。分母に ε を加えず、再クリップもしない。別の抽選単位や先読みの前後で分母を共有しない。上位エピソード記憶の行は別に引き、重み 1 のまま合流する。通常の行と合わせて割り直さない。従って複合バッチの損失全体が一律に拡大するとは限らない。既存の per_is_weight_mean は通常の行を測る。実効サンプルサイズの比は共通倍率が相殺されるため、平均の縮みを測る用途には使わない。

## 5. Q ネットの更新量

[学習で使う online ネット](../../src/algo/dqn/src/dqn_network_model.cpp#L226)のパラメータ全体を θ とする。共有部、各価値 Head、バイアス、学習対象の NoisyNet の σ も含める。勾配のない要素も同じ集合に含め、変わらなければ差は 0。target、skip 専用ネット、RND、乱数や統計の状態、optimizer の状態は除く。skip や内的価値から共有部へ届いた更新は含む。

- 1 回の学習について、最初の optimizer 更新前を θ₀、同じ学習の全 optimizer 更新後を θ₁ とする。前回の記録時点との差ではない。重み減衰や丸めを含む実値を比べる。split で同じ値に +0.1 と −0.1 が加わって元に戻れば寄与は 0。
- `q_param_update_norm` は ‖θ₁ − θ₀‖₂。各要素の差の二乗を全体で合計して平方根を取る。`q_param_update_ratio` はこの幅を ‖θ₀‖₂ で割った無次元の値。百分率への換算はしない。層別の比を合算しない。[作業ノート §4](../../reports/notes/per_importance_weight_normalization.md#L25)、[Composer](https://docs.mosaicml.com/projects/composer/en/stable/_modules/composer/optim/decoupled_weight_decay.html)、[Karras ら](https://openaccess.thecvf.com/content/CVPR2024/papers/Karras_Analyzing_and_Improving_the_Training_Dynamics_of_Diffusion_Models_CVPR_2024_paper.pdf#page=4) は更新幅と元の大きさを区別する参考例。
- [GradScaler が更新を省略](../../src/core/base/src/nn_util.cpp#L372)しても結果が返り、有限の θ が不変なら幅は 0。分母が正なら比も 0。分母 0 のときは比だけ NaN。[学習休止中の空の結果](../../src/algo/dqn/src/dqn_learner.cpp#L1903)は測定対象外で両方 NaN。学習を試みた回でも θ₀ または θ₁ に非有限値があれば両方 NaN とし、計算結果が有限の公開値にならなければその指標を NaN とする。学習そのものが異常終了したときに結果を捏造しない。
- train の `@learn $learn_step $update_result` で [既存の間隔判定](../design/200_dqn_agents.jp.md#L861)を鍵ごとに使う。加算前の learn step で、いずれかが必要な回だけ更新前の値を保存し、同じ回の差分計算は共用する。未購読・間隔外は当該鍵を NaN、未知の鍵は未定義とする。前の測定値を持ち越さない。購読なし・両方間隔外では追加の保存・集計・CPU 転送を行わない。追加の forward、乱数消費、学習状態の変更、checkpoint への保存はない。
- `apps/runner/config/metrics_scalar.txt` に次を追加する。間隔は既存の正整数指定で変更できる。既定の連鎖や @full、@gradnoise に自動追加しない。勾配ノイズスケールの購読を要求せず、更新量単独では FP16 も対象にする。

```text
metrics.scalar.@q_update : [37_agent_qtd/26_q_param_update_norm] ?= q_param_update_norm @learn $learn_step $update_result interval:503
metrics.scalar.@q_update : [37_agent_qtd/27_q_param_update_ratio] ?= q_param_update_ratio @learn $learn_step $update_result interval:503
```

## 6. 実装契約

DQN でユーザー入力を読み、モードを検査してから共通 Replay に渡す。両 Agent の読込と診断に同じ完全キーを使う。初期優先度用の推定器、Actor のヒント、抽選後の優先度更新、価値分解と skip の合成、先読み、上位エピソード記憶も新しい設定を参照する。共通層は具体的な Agent の名前、設定ファイルの階層、学習指標を解釈しない。

### 6.1 公開 API

§10 の宣言を使う。ReplaySamplerType は抽選方法、ReplayInitialPriorityMode は初期優先度、ReplayImportanceWeightNormMode は抽選後の重みを決める。ReplayPerConfig は Replay が構築時に必要とする PER 設定をまとめる。ReplayBufferConfig の他の指定と CreateReplayBuffer、Sample の呼び方は維持する。共通側の α の既定 0.5 と Learner 側の 0.6 は別々に保つ。Learner は有効時に実効値を渡す。

直接構築でも抽選方法・初期化方式・正規化方式の各列挙外の値と α・固定値の非有限値や負値は構築時に拒否し、対応する名前・実値・許容値を示す。完全キーの転記があればそれを使う。既存の [直接構築の制約](../../src/core/base/src/replay_buffer_impl.cpp#L3291)も守る。一様抽選に fixed 以外の初期化を直接渡せば停止し、優先抽選の actor_approx には推定器を要求する。DQN が PER 無効なら初期化用の指定は渡さず、共通側の fixed を使う。一様抽選には有効な正規化指定の効果がない。

### 6.2 クラス一覧

> 従えない事情があれば、実装する側が理由を実装計画に書いて変えてよい（質問しない）。ただし、一覧に無い機能グループを新しく立てるときは、作る前に開発者に確かめる。

| 名前 | 区分 | 責務 | 置き場（機能グループ） |
|---|---|---|---|
| ReplayImportanceWeightNormMode | 新規（列挙） | 重みの割り方を区別する | core/base 公開 replay_buffer |
| ReplayPerConfig | 新規 | α、初期優先度、正規化方式を渡す | core/base 公開 replay_buffer |
| ReplayBufferConfig | 変更 | 抽選方法と per の指定を受ける | core/base 公開 replay_buffer |
| PrioritizedSampler | 変更 | 抽選と補完を終えた重みに方式を適用する | core/base 内部 replay_buffer_impl |
| DefaultReplayBuffer | 変更 | 初期優先度の新しい指定を参照する | core/base 内部 replay_buffer_impl |
| LearnerConfig | 変更 | per 設定をまとめ、新しい完全キーで検査する | algo/dqn 内部 dqn_config |
| DefaultDQNAgentConfig | 変更 | DefaultDQN の設定を読む | algo/dqn 内部 default_dqn_agent |
| RainbowAgentConfig | 変更 | Rainbow の設定を読む | algo/dqn 内部 rainbow_agent |
| DqnComponentAssembler | 変更 | ヒントを使う条件を新設定から決める | algo/dqn 内部 dqn_assembler |
| Learner | 変更 | 抽選要求、係数、購読に応じた更新前後の測定を担う | algo/dqn 内部 dqn_learner |
| BatchUpdateResult（DQN） | 変更 | 学習した時点の 2 指標を公開する | algo/dqn 内部 dqn_learner |

## 7. 移行対象と境界

2026-12-19 の追跡ファイルに次の大文字小文字を区別しない拡張正規表現を適用した。集計はファイル単位で、該当行のうち設定を表すものだけを移す。A1 でも同じ検索を行う。

```text
use_per_prio_clip|use_per\b|per_alpha|per_beta|per_eps|per_initial_priority_mode|per_initial_priority|per_prio_clip_value
```

| 範囲 | 件数 | 行き先 |
|---|---:|---|
| apps | 9 | agent、Atari、DropMerge、GridMaze、LunarLander の各 txt と 11・12・13_batch_run.bat の設定・コメント・CLI は §4。metrics_scalar.txt の per_beta は既存指標として維持し §5 を追加 |
| src/algo/dqn/src | 17 | 下記 16 ファイルを移行。dqn_math.hpp の関数引数は維持 |
| src/core/base の公開・実装とテスト | 5 | include/anet/replay_buffer.hpp、src/ の replay_buffer_impl.hpp・cpp、env_test.cpp、replay_buffer_test.cpp を移行。説明中の旧キーも直す |
| src/core/base/testdata の現用実行入力 | 3 | rfd0094 と rfd0125 の run_validation.py、rfd0130/run_performance.py の起動引数を移す |
| 同 testdata の比較資料など | 37 | 下記の理由で維持 |
| docs/design | 6 | 020_user_guide_run、150_replay_buffer、200_dqn_agents の jp・en をともに更新。設定例・抽選の式・API・計測・テストの説明を該当する節に反映 |
| CONTEXT.md | 1 | raw priority、SumTree leaf priority の α と ε の説明から旧設定名への依存を除く |
| docs/quality | 1 | impl.md の名前の例を per.alpha に合わせる |
| docs/experiments、docs/runs、docs/adr、docs/memo、docs/management、docs/wiki | 847 | 順に 779、1、3、35、9、20。保存済み実験、Run、当時の決定、課題の事象、資料を引用する記録は維持。未実装の設計は下記の順序で扱う |
| reports/survey、CHANGELOG.md、data/workspaces | 4 | 調査当時の BTR 資料 2 本、変更履歴、metrics_viewer_tag_sets.json の既存指標名を維持 |

DQN 側の移行対象は default_dqn_agent.hpp、rainbow_agent.hpp、dqn_config.hpp・cpp、dqn_assembler.cpp、dqn_math.cpp、dqn_learner.hpp・cpp、dqn_fixture_test.hpp と dqn_actor_test.cpp、dqn_assembler_test.cpp、dqn_concrete_test.cpp、dqn_intrinsic_test.cpp、dqn_learner_test.cpp、dqn_math_test.cpp、dqn_munchausen_test.cpp。設定名と設定メンバが対象。関数の局所引数、時間変化の内部状態、`per_beta`、`per_is_weight_mean`、`per_is_ess_ratio` などの既存指標名は移さない。特に [クリップ無効時に負値を許す検査](../../src/algo/dqn/src/dqn_concrete_test.cpp#L858) は拒否の確認へ変更する。

- [固定 17 入力比較](../../src/core/base/testdata/rfd0072/README.md#L5)の baseline 17 本、resolution 6 本、profiled_migration.py は固定コミットの設定文法を再現する。rfd0092/config の 11 本は過去の Run の写し。rfd0084/README.md は当時の検証条件、rfd0101/run_validation.py の AGENT_KEYS は指標名。これらの期待値や旧入力を作り直さず、互換読込を追加しない。
- 検索に現れない追加対象は [枠組みの拡張点の表と Replay 節](../design/010_framework_overview.jp.md#L184) の jp・en、dqn_agent_scalar_test.cpp の指標検査。設定とテストを同時に移す。設定値、適用順、代入記号、参照先の意味、bat の CP932 と CRLF を保つ。Run 出力や個人の workspace を書き換えない。ファイルの移動・改名・削除は伴わない。
- `PrioritizedSampler`、`ReplayBufferConfig`、`LearnerConfig`、`dqn_learner`、`metrics_scalar.txt`、`agent.txt` 等の重複箇所に注意する。特に [0135_nn_block_metrics_10rfd.md](0135_nn_block_metrics_10rfd.md) の層別更新、[0152_metric_targeted_hyperparam_control_10rfd.md](0152_metric_targeted_hyperparam_control_10rfd.md) の制御キー、[0212_dqn_actor_learner_replay_refactors_10rfd.md](0212_dqn_actor_learner_replay_refactors_10rfd.md) の診断と Replay の鍵が重なる。層別指標に必要な個別の差分、学習中の動的な設定変更は本 API の範囲外。新たな利用側を待たせる前提は置かない。
- 同じ箇所を扱う 0079、0096、0107、0108、0118、0163、0164、0169、0171、0173、0181、0183、0191、0209、0218 を含め、先後は固定しない。相手が先なら実装済みの名称・購読経路で §7 の検索と A1・A3・A6 の基準を取り直す。本件が先なら相手の設定例、テスト、転記先は新契約を使い、指標名の衝突と同じ測定の二重実行を検査する。相手のステージ間では完了した部分を基準にする。途中で重なれば同じ箇所を統合後に再度検索し、両方の関連受入を再実施する。本件は一括移行する。

## 8. 実装の受入

A1〜A8 の全項を満たしたら実装の受入を終える。比較実験の成績はこの合否に使わない。固定入力での数値の比較は、同一経路の一致は完全一致、独立に再計算した有限値は絶対誤差 1e-6 ＋ 期待値の絶対値の 1e-5 以内とする。明示した欠測以外の NaN・無限大は不合格。テスト用の公開 API を増やさずに確認する。

1. **A1　移行の全数検査**。Git 追跡ファイル全体に §7 の検索を再実行し、新旧の差分と合わせ、移す行に旧設定名、旧メンバ、古い診断キーが残る件数が 0 であること。局所変数・引数、既存指標、固定資料、引用に当たる行は §7 の意味で除く。移行前の設定・bat の対象行と移行後を一対一で照合し、§4.1 の名前と追加の既定行・任意購読以外で値・選択順・代入方法に変更がないことを確認する。現用の既定キー検査とその回帰テストは [既定キーの検査手順](../../src/core/base/testdata/rfd0072/README.md#L25)で通す。
2. **A2　設定と境界**。両 Agent で §4.1 の各行を読み、指定省略、各列挙値、true/false、数値 0・正値、β の両端と途中、定数、複数区間を検査する。省略時はコードおよび両 @baseline でそれぞれ §4.1 の値。正規化 3 方式 × 初期化 3 方式 × PER 有無 × クリップ有無を各 Agent で通し、§4.2 の有効な指定だけが作用する。空・未知の方式、型違い、負値・非有限値、β の範囲外と不正な期間は該当する型・範囲ごとに構築失敗と診断内容を確認する。特に PER 無効時の未知方式、max 初期化時の負の固定値、クリップ無効時の負の上限値も拒否する。共通 Replay 直指定でも §6.1 の有効・無効の各例を検査する。 学習休止時も単独の値域・列挙違反を拒否する。直接構築は抽選方法の列挙外、および一様・優先の各抽選で初期化と正規化それぞれの列挙外を構築時に拒否する。[履歴の最大の検査](../../src/core/base/src/replay_buffer_test.cpp#L4484)で α＝1、同じ行を 7、3 と更新して次の初期値が 7。[Evaluation Trace の既存入力](../../src/algo/dqn/src/dqn_concrete_test.cpp#L4536)で PER 無効でも approx_priority は 0.6。
3. **A3　抽選の同一性**。同じ内容・優先度・乱数状態から各方式を別々に開始し、優先度更新を挟まずに複数回抽選する。非一様の確率、β＝0、0.4、1、B＝1 と複数行、重複抽選を含める。各回の行の識別子と順番、確率、由来、次回の抽選が同じ。元の N と P から §4.3 を別計算して全行を比較する。省略と明示 max は従来の重みと一致、mean の平均は 1、none は未正規化。α＝0 で全件有効・同じ質量なら全方式が 1。PER 無効では方式によらず従来の一様抽選・重み付けなし。先読みの有無それぞれで同じ条件内を比較する。
4. **A4　補完と合流**。[全行補完テスト](../../src/core/base/src/replay_buffer_test.cpp#L3461)を 3 方式に広げる。複数回の不足で既存の警告は同じ Run に 1 回、全行補完は全重み 1。部分補完は補完前の重みと補った 1 を使い §4.3 の 4 行の例も確認する。通常と上位記憶を混ぜ、上位行は常に 1、通常行の値と per_is_weight_mean は合流前と一致し、通常行だけが通常 Replay の優先度更新対象になる。
5. **A5　実更新**。同じ初期の Q、optimizer 状態、バッチと乱数から各方式で 1 学習更新を行い、学習前後の全パラメータをテスト側でも読み、§5 の両値と照合する。TD・QR・IQN、両 Agent で対応する構成を使う。通常と Fused AdamW、NoisyNet、skip と価値分解の各 split についても対応する経路で確認する。共有部の相殺、skip 専用の変化、変化なし、FP16 の更新見送りは全更新後の Q の実差を使う。例えば θ₀＝(3,4)、差＝(0.3,0.4) は幅 0.5、比 0.1。元が全て 0 なら幅は実差、比だけ NaN。
6. **A6　購読**。未購読と購読で同一の固定入力に対し Q の更新後の値・損失・次の抽選が一致する。片側だけ、両方、間隔 2 と 3 の組み合わせで、加算前 learn step 0〜6 の各鍵の記録点が既存の間隔判定と一致する。[既存のテスト用プロファイラ](../../src/algo/dqn/src/dqn_fixture_test.hpp#L259)で、更新前の保存と差分集計の各処理全体に付けた識別可能な計測区間を数える。1 学習更新につき少なくとも一方の記録点なら両区間がそれぞれ 1 回、両方不要な点では各 0 回。学習休止中に購読しても各 0 回で両値は NaN。非有限のパラメータがあって結果が返る場合も両値は NaN。未購読、間隔外、比の未成立は当該値が NaN、未知の鍵は未定義。PER 無効でも単独購読できる。
7. **A7　短い Run**。DropMerge の [run.@iqn32_repro](../../apps/runner/config/DropMerge.txt#L670) を土台に、Agent の完全キーで下記の値を CLI から上書きし、同じ 1 seed で max・mean・none 各 1 Run。各 Run の `config/config_data.txt` で `DefaultDQNAgent.learner.per.enabled=true`、`DefaultDQNAgent.learner.per.alpha=0.6`、`DefaultDQNAgent.learner.per.beta.type=constant`、`DefaultDQNAgent.learner.per.beta=0.4`、`DefaultDQNAgent.learner.per.is_weight_norm_mode` が各方式、`DefaultDQNAgent.learner.replay_batch_size=256` を確認する。§5 の両 tag と既存の `39_agent_per/74_is_weight_mean` を train の @learn、$learn_step、$update_result、interval:1 で選ぶ。`json/config_resolution.json` の選択記録と `metrics.jsonl` の `metrics.scalar.defs` で確認。最初の学習更新から連続 10 回の learn step で各 tag の有限値が 1 個ずつあり、幅と比は非負、平均重みは正、max は 1 以下、mean は 1。Run の両判定にも §8 冒頭の許容誤差を適用し、max は 1＋1.1e-5 以下、mean は 1 との差の絶対値が 1.1e-5 以下とする。10 回に達しない、異常終了、値が欠ける場合は未合格。方式間の成績差を要求しない。
8. **A8　回帰と文書**。変更した共通基盤・DQN のテスト、両 Agent の設定読込、現用の起動例の解決が成功する。設定由来の未読キー一覧に移行したキーが出ない。§7 の現行文書の日英両版で構成例・値・制約と対応する公開 API が一致する。旧名を入力する新たな回帰テストや過去のファイルを書き換えた期待値は使わない。

## 9. 後続の効果検証と終わり方

仮説は「バッチ最大値の揺れによる重みの縮みを抑えると、実際の更新が安定し、同じ経験数で学習が早くなる」。平均が 1 になることは数式の確認にすぎず、仮説の実証には学習 Run が要る。

開発者は max・mean・none の選択機能を残し、既存の学習実験では max を維持して mean と none を採用しないと決めた。§8 の短い Run では 3 方式の動作を確認する。本節の DropMerge 12 Run による効果比較は実施しない。以下の設計は参考として残し、将来の比較を開始する条件は定めない。

- DropMerge、バッチ 256 で、α＝0.6 の max（基準）・mean・none、α＝0 の max（対照）の 4 群。全群 PER 有効。β は exp step で 0.4 から 1 へ線形に上げ、1 に達した後も測る。実験開始前に共通の学習予算、到達 step、評価間隔と seed 3 個を固定する。各 seed の 4 本で方式と α 以外の設定をそろえる。計 12 Run。対照は優先度による偏りを除いた比較で、α を変えた差には補正の変化も含まれる。
- 更新幅・更新比率、per_is_weight_mean、[勾配ノイズスケール](../../apps/runner/config/metrics_scalar.txt#L403)を同じ learn step 間隔 503 で選ぶ。FP32 または BF16、バッチを割り切る小バッチ数 8 とする。勾配ノイズスケールは grad_noise_scale_adam、信号、分散も併記し、未成立を 0 にしない。grad_norm、grad_clip_ratio、β の経過と照合し、重み・更新幅の平均とばらつき、クリップ頻度、非有限値や発散を群別に示す。計測点の値は毎回の更新の平均を表すとは限らない。
- 同じ seed・同じ評価時点で `21_eval/02_policy_reward` を比較する。予定した総 exp step を T とし、前半は 0 から 0.5T まで、終盤は 0.8T から T までの評価値を各 seed でそれぞれ平均する。両区間に評価点があるよう予定を組む。成績は α＝0.6 の max との差を示す。学習時の収益も併記する。更新幅の増加だけを成績改善に数えない。
- 安定性の判定には、学習の数値異常による停止と、更新後の Q パラメータまたは学習損失の非有限値を使う。いずれかが 1 回でもあればその Run は発散とする。更新幅のばらつき、勾配ノイズスケールやクリップ頻度の増加だけでは発散としない。比較対象が 1 seed でも発散したら改善なし。残りで基準の発散、機器などによる中断、必要な評価点の欠測があれば保留とする。途中終了の理由も記録する。
- 残りは実験前に収益の単位で固定した非負の同等幅 δ を全群に適用する。区間ごとに各 seed の差を δ 超なら向上、−δ 未満なら悪化、それ以外は同等とする。3 seed の分類が一致した場合はその分類を採り、一致しなければその区間は保留。例えば δ＝0 で終盤の差が +10、+10、−1 なら保留する。
- 終盤が保留なら総合も保留、悪化なら改善なし、向上なら到達成績の改善。終盤が同等のときに限り、前半が向上なら早さの改善、保留なら保留、それ以外は改善なし。各区間の判定と全 seed の内訳を記録して終える。既定の変更は別途判断する。

## 10. グリルの材料

2026-12-19 の開発者の指定は、既存分を含めた learner.per.* への移行、enabled と is_weight_norm_mode の採用、既存設定ファイルの移行。AI は当初、既存の平らな設定に方式を足す案、実測後に既定を選ぶ案、mean を既定にする案、指標名から Q を省く案も提示した。開発者は実測前に max を既定に決め、Q を明示し、公開 C++ 設定もまとめる案を選んだ。計測間隔・検証の細部は一覧で推奨案を選択した。

公開ヘッダの草案を関連部分に絞って示す。他の既存メンバは省略した。

```cpp
namespace anet::rl {
    /// 抽選した重要度重みを何で割るか。
    enum class ReplayImportanceWeightNormMode { MAX, MEAN, NONE };

    /// 優先度付き抽選の構築時の指定。
    struct ReplayPerConfig {
        float alpha = 0.5f;
        struct {
            ReplayInitialPriorityMode mode = ReplayInitialPriorityMode::FIXED;
            struct { float value = 1.0f; } fixed;
        } initial_priority;
        ReplayImportanceWeightNormMode is_weight_norm_mode =
            ReplayImportanceWeightNormMode::MAX;
    };

    struct ReplayBufferConfig {
        ReplaySamplerType sampler_type = ReplaySamplerType::UNIFORM;
        ReplayPerConfig per;
    };
}
```

たとえば `config.sampler_type = anet::rl::ReplaySamplerType::PRIORITIZED;` と `config.per.is_weight_norm_mode = anet::rl::ReplayImportanceWeightNormMode::MEAN;` を指定して従来の CreateReplayBuffer へ渡す。

## 11. 課題の対応表

| ID | 題 | area | 現在の根拠 | 確定事項 | 受入 |
|---|---|---|---|---|---|
| [issue-20261219-8e8678](../management/issues/issue-20261219-8e8678.md) | PER の重要度重みを batch 内の最大で割るので、α と β が大きいほど勾配が縮み、batch ごとに大きさがぶれて、実効の学習率が下がる | 318_rl_core、324_dqn | [最大で割る箇所](../../src/core/base/src/replay_buffer_impl.cpp#L1171)・[損失と更新](../../src/algo/dqn/src/dqn_learner.cpp#L3184) | D1〜D10 | A1〜A8 |

## 12. 未決事項

実装に関する未決はない。学習効果は §9 の比較を行うまで未確認。
