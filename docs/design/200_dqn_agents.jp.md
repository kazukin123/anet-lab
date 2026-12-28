# DQN系Agent

> 主たる観点: 具象機能単位（DefaultDQNとRainbow。行動選択・学習・同期工程を時系列で併記）

## 1. はじめに

### 1.1 目的

本書は、ANETのDQN系Agentである`DefaultDQNAgent`と`RainbowAgent`の構成、行動選択、学習更新、model同期、保存契約を説明する。
共通Agent contractとDQN固有実装の境界を分け、新しいDQN系Agentまたは学習方式を追加するときの変更点を明確にする。

### 1.2 対象読者

- DefaultDQNまたはRainbowの設定・実装を変更する開発者
- DQNのActor、Policy、Learner、Network Headを追加する開発者
- snapshot同期、PER、checkpoint、metricの整合をレビューする担当者

### 1.3 記載範囲

現行の`DefaultDQNAgent`、`RainbowAgent`と、両者が合成する`anet::rl::dqn`内部componentを扱う。
Agent共通contractは[Agentと学習](110_agents_and_learning.jp.md)、ReplayBuffer共通内部は[ReplayBuffer](150_replay_buffer.jp.md)、Network moduleは[ニューラルネットワーク](130_neural_networks.jp.md)を参照する。

## 2. DQN系の概要と基本概念

### 2.1 対応アルゴリズム

まず学習・探索方式の全体像を示し、[2.2節](#22-実装レイヤー)以降で実装上の部品と接続を説明する。本節では論文のアルゴリズムに加え、本実装で選べるtarget計算や探索強度の構成も扱う。各方式の狙いと基本的な処理だけをまとめ、導出・評価条件・詳細な比較は参考論文へ委ねる。

#### 2.1.1 一覧

次の表の「対応」は、その方式を選べることを表し、すべてを同時に使えることや、原論文の実験設定を再現することを意味しない。実際の構成は[7章](#7-defaultdqnとrainbowの構成設定)の設定とRunの解決済み設定で確認する。

| 方式 | 主に変えるもの・狙い | 本実装の対応 | 参考論文・実装 |
|---|---|---|---|
| DQN | Q値をNetworkで近似し、Experience ReplayとTarget Networkで学習を安定させる | 両Agentの基礎。通常Qは`TDLearner` | [DQN (2015/02)][paper-dqn] |
| Double DQN | bootstrapする行動の選択と価値の評価を分け、最大値による過大評価を抑える | 両Agentの`learner.use_double_dqn` | [Double DQN (2015/09)][paper-double-dqn] |
| Dueling Network | 状態価値Vと行動間のadvantage Aを分けてQ値を表す | 両AgentのHeadで選択可能 | [Dueling (2015/11)][paper-dueling] |
| N-step return | 複数stepの報酬をまとめ、後の状態の推定値につなぐ | 両Agentの`learner.use_n_step`と`learner.n_step` | [Rainbow (2017/10), Multi-step learning][paper-rainbow] |
| Prioritized Experience Replay（PER） | priorityに応じて経験の抽選頻度を変え、重要度サンプリング重みで抽選の偏りを補正する | 両Agentの`learner.per.enabled`。保存・抽選は共通ReplayBuffer | [PER (2015/11)][paper-per] |
| NoisyNet | 学習可能なノイズ付き重みにより、Networkの出力を変動させて探索する | DefaultDQNのHead射影とNN実行設定（[7.3節](#73-defaultdqn-の-noisy-実行設定)） | [NoisyNet (2017/06)][paper-noisy] |
| Rainbow | DQNの6つの拡張を組み合わせる | `RainbowAgent`は共通部品の責務分担を確かめるために残す。Run では使わない。原論文との相違は[2.1.3節](#213-rainbowの構成要素) | [Rainbow (2017/10)][paper-rainbow] |
| QR-DQN | 固定した分位レベルごとの収益を学び、収益分布を表す | 両Agentの`QRLearner` | [QR-DQN (2017/10)][paper-qr] |
| Implicit Quantile Network（IQN） | 分位レベルτを入力とし、分位関数を学ぶ | DefaultDQNの`IQNLearner` | [IQN (2018/06)][paper-iqn] |
| Upper Quantile Exploration（UQE） | 平均収益の代わりに上位分位または上側の平均で行動を比較する | DefaultDQNのQR・IQN方策（[2.1.5節](#215-uqe上位分位を使う行動選択)） | [方策の実装](../../src/algo/dqn/src/dqn_actor.cpp)。関連：[IQN (2018/06), Section 4][paper-iqn] |
| Thompson Sampling | 不確かさを表す分布から標本を取り、その標本で最良の行動を選ぶ | DefaultDQNの`ThompsonSampling`。収益分位を使う実装との差は[2.1.6節](#216-thompson-samplingと本実装の分位サンプリング) | [Thompson Sampling (2017/07), Chapter 4][paper-thompson] |
| Munchausen RL | 対数方策項を報酬へ加え、softな価値の更新と組み合わせる | DefaultDQNのTD・QR・IQN（[6.3節](#63-munchausen-rl)） | [Munchausen (2020/07)][paper-munchausen] |
| TempoRL | 行動に加えて、その行動を続ける長さを学ぶ | DefaultDQNのskip方策（[6.5節](#65-defaultdqnのskip方策)） | [TempoRL (2021/06)][paper-temporl] |
| Random Network Distillation（RND）・内的報酬 | 固定したランダムNetworkの出力を予測する誤差を、新しさの手掛かりとして報酬へ加える | DefaultDQNの`intrinsic.enabled`（[2.1.9節](#219-rndと内的報酬)） | [RND (2018/10)][paper-rnd]、[212の解説](212_rnd_lifelong_novelty.jp.md) |
| Transformed Bellman Operator（TBO） | 可逆変換hでQ値とBellman targetを圧縮し、値のスケールを扱いやすくする | DefaultDQNの`learner.use_tbo`（[2.1.10節](#2110-tboq値とtargetの圧縮)） | [TBO (2018/05), Section 3.2][paper-tbo] |
| 楽観ターゲット | bootstrap方策を、平均だけでなく収益分布の上側を見るscoreで決める | DefaultDQNの`target_policy`と`use_optimistic_target`（[2.1.11節](#2111-楽観ターゲット)） | [設定・方策解決](../../src/algo/dqn/src/default_dqn_agent.hpp)、[target計算](../../src/algo/dqn/src/dqn_learner.cpp) |
| spatial exploration（Ape-X由来） | 同時に動くlaneごとに探索強度を変える | 両AgentのActorでεを配置。UQE用τはDefaultDQN（[2.1.12節](#2112-spatial-explorationlaneごとの探索強度)） | [Ape-X (2018/03), Section 3.1][paper-apex]、[SpatialLadderSchedule / ActionPolicy](../../src/algo/dqn/src/dqn_actor.cpp) |

探索方策の設定とtau生成は[2.4節](#24-actionpolicyとdqnactioninfo)、RNDによる内的報酬の組込みは[6.2節](#62-experience受入れと学習更新)を参照する。

#### 2.1.2 DQNの基本

DQNは、状態sで行動aを選んだ後の割引収益の期待値を`Q(s,a)`としてNetworkで近似する。経験`(s,a,r,s')`をReplayへ蓄え、そこから取り出したminibatchで、現在のQ値をBellmanターゲットへ近づける。以下は1-step・通常Qの基本形であり、dは真の終端で1、それ以外で0とする。[DQN (2015/02), Methods][paper-dqn]

$$
y = r + \gamma(1-d)\max_{a'}Q_{\theta^-}(s',a')
$$

`θ`は更新するonline Network、`θ⁻`はbootstrapに使うtarget Networkのパラメータである。Experience Replayは連続する経験の相関を弱めて経験を再利用し、Target Networkは更新対象と教師値の変化を切り離す。行動選択にはQ値が最大の行動とランダムな行動を混ぜるepsilon-greedyを使う。[DQN (2015/02), Methods][paper-dqn]

本実装ではonline/targetの管理を`NetworkModel`、通常Qのlossを`dqn::Learner`、経験の保存と抽選を共通ReplayBufferが担当する。通常Qで選ばれる具象型は`TDLearner`である。分布を学ぶQR/IQNでも、この経験受入れ・学習・target同期の骨格を共有する（[2.3節](#23-online-networkとtarget-network)・[2.5節](#25-dqnとreplaybuffer)）。

#### 2.1.3 Rainbowの構成要素

原論文のRainbowは、DQNの異なる箇所を変える6要素を組み合わせる。[Rainbow (2017/10), Extensions to DQN / The Integrated Agent][paper-rainbow]

```mermaid
flowchart LR
    subgraph T["target計算"]
        direction TB
        DD["Double DQN<br/>行動の選択と価値の評価を分離"]
        N["N-step<br/>複数stepの報酬を使う"]
        DD ~~~ N
    end
    subgraph V["価値の表現"]
        direction TB
        DU["Dueling<br/>Q = V + A − mean(A)"]
        C["C51<br/>固定した収益の値に対する確率"]
        DU ~~~ C
    end
    subgraph E["探索・Replay"]
        direction TB
        NZ["NoisyNet<br/>重みのノイズ振幅も学習"]
        P["PER<br/>抽選頻度と補正重みを変える"]
        NZ ~~~ P
    end
    T ~~~ V ~~~ E
```

本実装の `RainbowAgent` は、DQN 系の共通部品の責務分担を2つ目の Agent から確かめるために残し、Run では使わない。通常 Q または QR、epsilon-greedy の Actor（`EpsilonGreedy` と `0`）、Greedy 固定の target を使う。IQN、Head の射影設定（Noisy の選択）、報酬スケーラ、観測の正規化、stacker、`nn_viz` は持たない。原論文の構成と両Agentの相違は[7.1節](#71-主な相違)を参照する。

#### 2.1.4 分位学習：QR-DQNとIQN

通常Qは収益の平均、QR/IQNは収益の分布を学ぶ。τは分布のどの位置を見るかを表し、τ=0.9は90パーセンタイルに対応する。[QR-DQN (2017/10), Distributional RL][paper-qr]

```mermaid
flowchart LR
    S["観測"] --> TD["通常Q"] --> Q["行動ごとの平均Q"]
    S --> QR["QR-DQN<br/>τの位置は固定"] --> ZQ["N本の分位値<br/>本数は固定"]
    S --> IQN["IQN<br/>τを入力する"] --> ZI["指定したτの分位値"]
    T["問い合わせるτと本数"] --> IQN
```

**QR**は固定した`τ_i = (i − 0.5) / N`の収益の値を学び、**IQN**はτを入力する分位関数を学ぶ。どちらもquantile Huber lossを使う。QRは確率質量を固定して収益の値を学ぶ点で、収益の値を固定して確率を学ぶC51と異なる。[QR-DQN (2017/10), The Quantile Approximation / Quantile Huber Loss][paper-qr] [IQN (2018/06), Section 3][paper-iqn]

本実装では、DefaultDQNの`quantile_mode`で通常Q・QR・IQNを切り替え、Rainbowは`use_qr`で通常Q・QRを切り替える。分位出力は`q_dist`、平均は`q`である。IQNのtau生成とUQEによる問い合わせは[2.4節](#24-actionpolicyとdqnactioninfo)、学習用tauとlossの扱いは[7.2節](#72-設定グループ)を参照する。

#### 2.1.5 UQE：上位分位を使う行動選択

本実装のUQEは、平均Qの代わりに収益分布の上側で行動を比較する。τ=0.9なら、指定分位は90パーセンタイル、上側の平均は上位約10%の平均になる。[UQEActionPolicy](../../src/algo/dqn/src/dqn_actor.cpp)、[MakeRiskBiasedScore](../../src/algo/dqn/src/dqn_math.cpp)

```mermaid
flowchart LR
    Z["収益分布"] --> M["分布全体の平均<br/>平均Qによる選択"]
    Z --> P["指定分位の値<br/>UQE: use_tail_mean=false"]
    Z --> T["指定分位から上側の平均<br/>UQE: use_tail_mean=true"]
    M --> A["score最大の行動<br/>ε探索を適用する前"]
    P --> A
    T --> A
```

QRは分位点をソートして抽出し、IQNは指定分位または`[τ,1]`を問い合わせる。τの時間変化・lane配置と、選択後の`uqe.epsilon`探索は[2.4節](#24-actionpolicyとdqnactioninfo)を参照する。[実装：MakeUQEActionInfo](../../src/algo/dqn/src/dqn_actor.cpp) 分位を使う方策の一般的な説明は[IQN (2018/06), Sections 3–4][paper-iqn]を参照する。

#### 2.1.6 Thompson Samplingと本実装の分位サンプリング

一般的なThompson Samplingは、観測した経験を踏まえたモデルの不確かさを事後分布で表し、そこからモデルの標本を1つ取り、その標本の下で最良の行動を選ぶ。行動自体を一様に乱択するepsilon-greedyに対し、標本化した価値の比較を通じて探索する。[Thompson Sampling (2017/07), Chapters 3–4][paper-thompson]

本実装の`ThompsonSampling`は、ベイズモデルの事後分布を保持する方式ではなく、学習した収益分布の分位を利用する方策名である。非spatial時の動作は次のとおりで、QRとIQNではscoreの作り方が異なる。[実装：ThompsonSamplingActionPolicy / MakeUQEActionInfo](../../src/algo/dqn/src/dqn_actor.cpp)

- **QR**：呼出しごと・laneごとにτを`[0,1]`から一様に1つ引き、同じτを全行動へ使う。`uqe.use_tail_mean=false`ではその分位、`true`ではその分位から上側の平均で比較する。
- **IQN**：`tau_rule`に従って`[0,1]`全体へ複数のτを配置し、各行動の出力平均で比較する。random配置なら標本平均であり、1本なら1分位の比較になる。fixed配置ならτ生成自体に乱数を使わない。

spatial有効時は、両方式ともlaneごとのτを下限または指定分位としてUQEと同じ計算へ渡す。epsilonによる乱択も別に適用する。[実装：ThompsonSamplingActionPolicy / MakeUQEActionInfo](../../src/algo/dqn/src/dqn_actor.cpp) 収益分布が表す結果のばらつきと、一般的なThompson Samplingが扱うモデルの不確かさは区別して読む。[IQN (2018/06), Section 2.1][paper-iqn] [Thompson Sampling (2017/07), Chapter 4][paper-thompson]

#### 2.1.7 Munchausen RL

Munchausen RLは、Q値から得るsoftmax方策πの対数を使い、報酬に`α τ log π(a|s)`を加える。αは加算項の強さ、τはsoftmaxの温度であり、ここでのτはIQNの分位レベルとは別の量である。bootstrapも行動の最大値だけでなく、方策で重み付けした`Q − τ log π`を使う。DQNへの具体化では対数方策項をclipする。この項は一般に非正で、選ばれやすい行動ほど減点が小さいため、「外的報酬に正の探索ボーナスを足す」とは異なる。[Munchausen (2020/07), Sections 2, 4 / Appendix B.1][paper-munchausen]

原論文は、この更新を暗黙のKL正則化と行動価値の差（action gap）の拡大という観点から説明し、DQNとIQNへの適用を示している。[Munchausen (2020/07), Sections 3–4][paper-munchausen] 本実装はTD・QR・IQNに対応し、N-step returnへの先頭項の加算、分布targetの組立、方策を計算するNetworkの選択を[6.3節](#63-munchausen-rl)で定める。Double DQNとの併用は現行契約では認めない。

#### 2.1.8 TempoRLとskip方策

TempoRLは「行動a」と「スキップ長j」を分けて学ぶ。skipの価値は、スキップの割引報酬と区間末尾の行動価値から学習する。[TempoRL (2021/06), Sections 3.1–3.3][paper-temporl]

```mermaid
flowchart LR
    S["現在の状態"] --> A["primary方策<br/>行動aを選ぶ"]
    A --> J["skip方策<br/>スキップ長jを選ぶ"]
    J --> R["同じaをj step返す"] --> N["次の判断"]
```

N-stepは**targetに含める経験の長さ**、TempoRLは**実際に行動を続ける長さ**を変える。[Rainbow (2017/10), Multi-step learning][paper-rainbow] [TempoRL (2021/06), Section 3.2][paper-temporl] 本実装は`skip.enabled`で選び、継続中もprimaryを毎step forwardする。Network・学習window・勾配の扱いは[6.5節](#65-defaultdqnのskip方策)を参照する。

#### 2.1.9 RNDと内的報酬

RNDは、固定したランダムNetworkの出力をpredictorに学習させ、予測誤差を新しさの手掛かりにする。[RND (2018/10), Section 2.2][paper-rnd] DefaultDQNで報酬へ組み込む流れは次のとおり。

```mermaid
flowchart LR
    S["次観測"] --> F["固定した教師"]
    S --> P["学習するpredictor"]
    F --> E["予測誤差"]
    P --> E
    E --> B["正規化・clip<br/>内的報酬 β × (α − 1)"]
    B --> R["学習報酬<br/>Replayへ保存"]
    X["スケール済み外的報酬"] --> R
```

UQEが行動選択のscoreを変えるのに対し、RNDは学習する報酬を変える。数式、採点・補助学習の順序、設定、指標、保存と引き継ぎは[212 RNDによる新しさの評価と内的報酬](212_rnd_lifelong_novelty.jp.md)を参照する。

#### 2.1.10 TBO：Q値とtargetの圧縮

TBOは可逆な非線形変換hでQ値とtargetを圧縮する。報酬との合成は実空間で行い、その結果をh空間へ戻す。[TBO (2018/05), Section 3.2][paper-tbo]

```mermaid
flowchart LR
    Q["bootstrap値<br/>h空間"] --> I["逆変換 h⁻¹"]
    I --> V["実空間で<br/>報酬＋割引した価値"]
    V --> H["変換 h"] --> Y["target<br/>h空間"]
```

`learner.use_tbo`で選び、QR/IQNでは各分位を逆変換する。報酬スケーラは**報酬の尺度**、TBOは**Q値とtargetの表現**を変える。逆変換は`TransformHInv`、圧縮は`TransformH`に対応する。[実装：dqn::Learner / QuantileLearnerBase](../../src/algo/dqn/src/dqn_learner.cpp)

#### 2.1.11 楽観ターゲット

楽観ターゲットは、次状態でbootstrapする方策を、収益分布の上側を見るscoreで決める構成である。UQEをActorだけで使えば実際の行動が変わり、target方策でも使えば学習の教師値を組み立てる際の選択も変わる。Munchausen OFFではscoreが最大の行動を選び、選択した行動の価値・分布をtarget Networkで評価する。選択に使った上位分位のscore自体を、そのままbootstrap値に置き換える処理ではない。Munchausen ONでは、そのscoreから作るsoft方策で混合する（[6.3節](#63-munchausen-rl)）。[実装：targetの行動選択・価値評価](../../src/algo/dqn/src/dqn_learner.cpp)

DefaultDQNで`use_optimistic_target=true`のときは、`actor.[train].policy`からtarget方策の既定を作る。コピー後に`epsilon`と`uqe.epsilon`を0にし、`EpsilonGreedy`は`Greedy`にする。コピー元の種類がUQEまたはThompsonSampling以外の場合は、一度WARNを出す。`use_optimistic_target=false`のときは、`Greedy`と`epsilon` 0を既定とする。

どちらの場合も、`tau_rule`はfixed×32、`full_distribution_query`は既定値から始め、その後で`target_policy.*`の上書きを適用する。上書き後は`spatial.enabled`をfalseに固定する。[実装：DefaultDQNAgentConfig](../../src/algo/dqn/src/default_dqn_agent.hpp)

#### 2.1.12 spatial exploration：laneごとの探索強度

Ape-XのActorごとに異なるεを使う考え方を、同じActor内のlaneへ適用している。[Ape-X (2018/03), Section 3.1][paper-apex] [実装：ActionPolicy / SpatialLadderSchedule](../../src/algo/dqn/src/dqn_actor.cpp)

```mermaid
flowchart LR
    subgraph A["Ape-X: Actorごとに配置"]
        A0["Actor 0: εが小さい"]
        A1["Actor 1: εが大きい"]
    end
    subgraph L["本実装: 同じActor内のlaneへ配置"]
        L0["lane 0: εが小さい"]
        L1["lane 1: εが大きい"]
    end
    A0 -.-> L0
    A1 -.-> L1
```

Ape-XのAtari実験はεを学習中固定する。[Ape-X (2018/03), Section 4.1][paper-apex] 本実装は`spatial.enabled`で選び、`first`・`last`の両端を`linear`または`log`で配置する。両端には時間変化も指定でき、DefaultDQNではUQEのε・τにも広げている。時間の変化とlane間の配置は独立に指定する（[2.4節](#24-actionpolicyとdqnactioninfo)）。[実装：epsilon-greedy / UQEのlane別設定](../../src/algo/dqn/src/dqn_actor.cpp)

### 2.2 実装レイヤー

`DefaultDQNAgent`と`RainbowAgent`は、どちらも`AgentBase`と共通`rl::Learner`を実装する具象Agentである。`CreateLearner()`は外側のAgent自身を返し、外側が共有mutexや前後処理を管理したうえで、内側の`dqn::Learner`へ更新を委譲する。 両 Agent は `DqnComponentAssembler` を呼び、Head の初期化と射影は呼び出しごとに渡す。RND が有効な場合は primary と同じ時機に target と predictor の構造図を記録する。DefaultDQN は取り込み・可視化・Actor 用の Perception を作って出力 spec を照合し、`SelectHeadFactory` で Head を選ぶ。可視化用 Perception の出力 spec を Network の入力に使い、IQN の場合は `taus` を足す。`InitializeLearner` で Learner を作り、`RecordNetworkStructure` で構造図を記録する。[Network に渡す入力 spec](#24-actionpolicyとdqnactioninfo)、[Perception の構築と照合](135_forwarder_and_perception.jp.md#61-構築)を参照。

DQNの共用部品は、学習、行動、Network、組み立て、共通の計算の5つに分かれる。両具象Agentはこれらを合成しており、`DefaultDQNAgent`または`RainbowAgent`が内側の`dqn::Learner`を継承する構造ではない。

### 2.3 Online NetworkとTarget Network

`dqn::NetworkModel`はonline Networkとtarget Networkを保持する。Actorはカタログ項目の`network`設定に応じてonlineまたはtargetをsourceとして行動を選び、Learnerはonlineで現在値を計算し、targetをbootstrap値の計算に使う。targetは`soft_update_tau`または`hard_update_interval`に従って学習後に更新する。

HeadとLearnerは次を組み合わせる。

| 構成 | 出力 | Learner |
|---|---|---|
| 通常Q | Actionごとの`q` | `TDLearner` |
| QR-DQN | Action・quantileごとの`q_dist`と平均`q` | `QRLearner` |
| IQN | 注入したtausごとの`q_dist`と標本平均`q` | `IQNLearner` |
| Dueling | valueとadvantageを合成したQ | TD、QR、IQNと組合せ可能 |

Double DQN、N-step、PER、勾配clip、AMPなどはLearner設定で組み合わせる。すべての組合せを「Rainbow」という名称だけから暗黙に仮定せず、Runの解決済み設定を確認する。

### 2.4 ActionPolicyとDQNActionInfo

`ActionPolicy`はNetwork forwardとAction選択を担当し、Action、Q値、quantileなどを`DQNActionInfo`へまとめる。現行の共通部品にはepsilon-greedy、UQE、Thompson Samplingがある。DefaultDQNとRainbowでは、`CreateActor`を呼ぶたびにカタログ項目の`policy`から方策を作り、そのActorが所有する。Agentが所有する方策は学習target用であり、Learnerが参照する。

DefaultDQNのIQNでは、各Policyが`tau_rule`（`num_taus`と`random|fixed|stratified|systematic|antithetic`）に従ってtausを生成し、受領したObservationのshallow copyへ注入してからforwardする。`random` は範囲全体から各点を独立に一様抽選する。`stratified`は各等幅層から独立に1点、`systematic`は行ごとに1つの位相を共有した等間隔点、`antithetic`は範囲中点に関する鏡映ペア（奇数本では末尾に独立点）を生成する。`fixed`は各等幅区間の中点へ固定配置する決定論的な方式で、RNGを消費しない。方策のコード上の既定はrandom×32である。target方策の既定を組み立てる際はfixed×32に戻す。evalのfixed×32は出荷設定`agent.txt`の`actor.@eval_base`で指定する。UQEは時間の値として評価した実効τを下限とし、`uqe.use_tail_mean=true`では下限から1までの平均、`false`では全点を下限へ固定した`Zτ`をaction scoreにする。非spatial Thompsonは`[0,1]`、spatial Thompsonはlaneごとの下限を使う。tau配置方式と時間の値 `uqe.tau` は別の設定概念である。Thompsonの`uqe_tau`指標は常にNaNとなる。

IQN+UQEは任意の`full_distribution_query`を持つ。既定はdisabledで、enabled時はrisk tausとfull `[0,1]` tausを連結して1回だけforwardする。`q_values`/`uqe_values`/`q_quantiles`はrisk側、`full_q_values`/`full_q_quantiles`はfull側であり、Headが連結全体から返す平均`q`は使わない。point UQEのrisk側は同値なα 1本に縮約する。非IQN modeではenabled設定を休眠状態のまま保持して無視するため、quantile modeの切替時に同時変更する必要はない。IQNでenabledにしたままUQE以外のPolicyを選ぶ構成は設定エラーになる。

DefaultDQN の Actor は観測を device へ移し、開始の印と一緒に自身の系列ストアへ書く。最新行から束を作って行動選択用の Forwarder に渡し、得た Perception を方策と補助情報の生成に使う。行動列を要求する構成では、skip と強制行動を反映した行動番号を最新行へ書く。Rainbow の Actor は観測を device へ移して方策に渡す。

DefaultDQN は可視化用の Perception の出力 spec を Network に渡し、行動選択と Sample の出力 spec を構築時に照合する。`perception.block.[stack].count` が 1 のときも、範囲を要求した観測の形は `[S, *frame_shape]` になる。保存には Env と同じ単フレーム spec を使う。[Forwarder と Perception](135_forwarder_and_perception.jp.md#61-構築)を参照。

共有ロック内で `GetTensorDictFunction` の返す関数が選択済みの全キーを調べる。CUDA 宛てで CPU 入力があり、他の定義済み入力も CPU か転送先にある場合、現在のストリームで CPU 入力を非同期指定で送り、転送末尾にイベントを記録してから推論を発行する。関数を抜けるまでにイベントまでを一度待つ。他の場合は従来の `TensorDict::To` を使う。別の CUDA 番号も他のデバイスに当たる。転送途中の例外やイベントで完了を確認できない場合はそのストリームの完了を確認する。それも失敗すれば続行しない。

ProfiledValueのrootの定数は `epsilon = 0.05` のようにbare値で指定し、`type` の既定は `constant` となる。実効typeがconstant以外の場合、bare値は `value` 欄に保持されるが、評価と型付きdumpには使われない。bare値だけで定数へ切り替えることはできないため、定数に戻す場合は `epsilon.type = constant` と意図するbare値を併記する。phase内の定数は `phase.[name].value` で指定する。

時間の値は `epsilon`・`uqe.epsilon`・`uqe.tau` のProfiledValueで指定する。spatial explorationは `spatial.enabled` で選択し、`spatial.scale=linear|log` と `spatial.epsilon.first/last`・`spatial.uqe.epsilon.first/last`・`spatial.uqe.tau.first/last` でlaneの両端を指定する。両端もProfiledValueである。`SpatialLadderSchedule`が両端を評価してラダーを生成し、定数両端ではTensorを再利用する。既存のlane割り当てを保ち、1 laneはfirstとなる。

logラダーは `max(端, 1e-4)` の列を指定端へ線形に伸縮する。clamp後の両端が等しければ指定端の線形補間を使う。両端とも下限以上なら従来の生成経路を維持する。DropMergeとLunarLanderのlast=0は0のまま扱い、中間laneも旧系列から変わる。`epsilon`・`uqe_epsilon`・`uqe_tau`は使用中のlane平均を返し、各値の `_lane_min`・`_lane_max`も取得できる。方策に使わない既知の指標はNaNとなる。

#### 有効な行を指定する場合

DefaultDQN は `BatchState::active` が偽の行だけ合法手マスクを全真に置き換え、全 lane で推論と探索を行う。呼び手は無効な行の行動と付帯情報を捨てる。無効な行を指す強制行動は受け付けない。次のいずれかを使う Actor は無効な行を受け取ると履歴や方策を更新する前に停止する。

- 過去の行を参照する Perception（FrameStack 2 枚以上、直前の行動など。1 枚だけなら使える）
- `DefaultDQNAgent.skip.enabled=true`
- 行動選択時の `noisy.mode=sample` と `noisy.hold=episode` の組み合わせ

Rainbow の Actor と Learner、DQN 系の step 診断も無効な行で停止する。

DefaultDQN の学習では有効な行だけで打ち切り時の合法手を検査し、現在と次の観測の統計、報酬スケーラの統計とクリップ率、内的報酬、Replay を更新する。無効な lane の割引和は保持する。更新回数の加算量には有効な行数を lane 数で割った比率を掛ける。全行無効なら更新結果は空で、統計も診断も進めない。未定義または全行有効なら従来の加算量を使う。warm-up などは呼び手が渡した step 数に従う。

### 2.5 DQNとReplayBuffer

内側の`dqn::Learner`はCPU上の共通ReplayBufferを所有し、ExperienceをPushしてからwarmup、sample可能数、update creditを確認する。更新可能な間はminibatchをsampleし、学習deviceへ移してTDまたはquantile lossを計算する。N-step、frame stack、generation-aware item key、PER、prefetchの共通contractは[ReplayBuffer](150_replay_buffer.jp.md)を正本とする。

PERが有効で初期優先度の方式が`actor_approx`の場合、カタログ項目の名前や用途にかかわらず、Agentが作るすべてのActorは既存forwardからDQN固有の`float32[B,5]` hintを作る。combinedの列は次の順序である。分解時の前3列は外的Headの値とし、内的の2列も使う。

| 列 | 値 |
|---:|---|
| 0 | 実際に選択したActionのaction score |
| 1 | OFFでは`max_a` action score、Munchausen ONではsoft state value（TBO時はh空間） |
| 2 | Munchausen bonus（実空間）。OFFでは0 |
| 3 | 内的HeadのQ_sa。combinedでは0 |
| 4 | 内的HeadのV_q。combinedでは0 |

共通ReplayBufferはpayloadをopaqueな行として運び、DQNの`InitialPriorityEstimator`だけが`K = 5`を検証・decodeする。N-step確定後、確定収益へ開始hintのbonusを1回加え、bootstrap hintのstate valueと割引からLearner更新前のraw priorityを推定する。true terminalでもbonusを残し、bootstrapだけを使わない。TBO有効時はstate valueを実空間へ戻して合成し、完成targetをh空間へ変換する。

通常Q/QRでは既存の平均Q、IQN+UQEでは行動選択と同じrisk-biased action scoreからhintを作る。`uqe.use_tail_mean=true`はupper-tail mean、`false`は`Zτ`であり、full queryを有効にしてもActor Qヒントへfull分布平均は使わない。Munchausen ONでも追加forwardは行わず、この既存scoreのsoft化による近似である。強制行動がある場合も、Actor は行動を確定してから、その行動の Q と bonus をヒントに入れる。`ActorActionValueConfig` は共通の `MunchausenConfig`、TBO、割引率、価値の分解と β の設定を持つ。`ActorQHintConfig` はヒントを出すかと、分解時に外的価値の bootstrap に使う方策を持つ。`munchausen.enabled` は Munchausen の計算、`ActorQHintConfig::enabled` はヒントの出力を制御する。共通設定の`log_policy_mode`はLearner専用でActorは参照しない。Rainbow は Munchausen を無効にし、PER が有効で初期優先度が `actor_approx` のときは同じ5列のヒントを出す。 `action_mask` があれば状態の値と soft 価値は合法手だけで計算し、強制後の再計算も行動の aux にある同じ mask を使う。

学習側の `learning_rate`・`weight_decay`・`gamma`・`munchausen.alpha`・`munchausen.entropy_tau` と `model.soft_update_tau` は、`UpdateFromBatch`の先頭で`exp_step`から評価する。warmup中も評価し、全optimizer groupのlrと通常groupのdecayへ反映する。σ専用groupのdecayは固定の `noisy_weight_decay` を維持する。soft updateはその時点のτを受け取る。`per.beta`だけはstep 0の値で始め、各更新末尾に評価して次の抽選要求へ渡す。prefetchを含む抽選の要求順序は変えない。

`MunchausenConfig`は時間の値の宣言、`MunchausenValues`は評価済みの値である。Actorも自身の`exp_step`でγ・α・entropy_tauを評価し、`DQNActionInfo`へ保持する。`To` はこの値を引き継ぐ。強制行動は方策の出力と同じ device で反映する。step診断は既存の`GetScalar`でこれらを受け取り、現在のヒント、収益、bootstrap割引を計算する。schedule γでは完成待ちの報酬列も保持し、bootstrap時のγと揃える。

`$agent`は `learning_rate`・`weight_decay`・`soft_update_tau`・`gamma`・`munchausen_alpha`・`munchausen_entropy_tau` を公開する。checkpointのoptimizer optionsの比較と上書き、RewardScalerの初期化、初期ホライズン表示はstep 0の値を使う。endpointはProfiledValueのboundsで検証する。spectral normを使うsoft updateでは定数の1を許すが、scheduleの全端点は[0,0.1]に限る。

内側の`dqn::Learner`は、共通ReplayBufferを組むときに、成分ごとの割引率の設定が定数かscheduleかで`needs_return_recompute`を決める。scheduleの成分だけ、抽選時に保存したstep報酬から収益を作り直す。定数の成分は、Push時に保存した収益をそのまま使う。

QR・IQNでPERに書き戻す優先度は、currentの分位点の平均とtargetの分位点の平均の差の絶対値に`per.eps`を足した値から作る。分位点の組ごとの誤差の絶対値の平均ではない。

## 3. コンポーネント定義

| コンポーネント | 定義 |
|---|---|
| `DefaultDQNAgent` | scaler、target用Policy、Train Actor snapshotなどを組み合わせる設定可能なDQN系Agent |
| `IntrinsicRewardCoordinator` | DefaultDQNのprivateな入れ子。内的報酬の採点、β、補助学習、診断、保存・読込、Evaluation Traceの採点と写しをまとめる |
| `RainbowAgent` | DQN 系の共通部品の責務分担を確かめる2つ目の Agent。Run では使わない |
| `DqnComponentAssembler` | 具象 Agent の設定型を受け取らず、Head・方策・Actor・Learner の生成と値の振り分けを共通化する |
| `DiagnosticDemandTable` | 固定指標の群の購読解析・間隔・gate・要求を持つ |
| `NetworkModel` | online/target Network、target更新、保存・読込をまとめるResource |
| `DQNActionInfo` | Action、Q補助情報、Replay初期priority hint、評価済みγ・Munchausen値、snapshot診断を運ぶActionInfo |
| `SpatialLadderSchedule` | 両端の時間の値と並べ方を所有し、laneのTensorと統計を保持する |
| `ActionPolicy` | Network出力からActionを選択する基底component |
| `dqn::Actor` | 系列ストア、Forwarder、Policy、Network、RNG、同期StateをまとめるActor実装 |
| `dqn::Learner` | 1 batch の更新の進行、通常 Q の計算、ReplayBuffer、optimizer、更新credit、target同期、PER更新をまとめる内部Learner |
| `TDLearner` | 通常Qのとき選ばれる具象型。上書きを持たず、ReplayBufferとoptimizerを準備する。target・誤差・forward・TBOの変換は基底の`dqn::Learner`が担当する |
| `QuantileLearnerBase` / `QRLearner` / `IQNLearner` | target quantileと方式別のquantile Huber lossを計算するLearner |
| `GenerateTaus` | IQNの5種のtau配置方式に従い、指定のdevice上にτを生成する自由関数。固定の範囲を受ける形と、laneごとの下限を受ける形がある |
| `RewardScaler` / `ObservationNormalizer` | DefaultDQNのExperience前処理とNetwork入力正規化を担当するcomponent |

## 4. コードマップ

| 領域 | 主なファイル |
|---|---|
| DQN共通部品 | [学習](../../src/algo/dqn/src/dqn_learner.hpp)、[行動](../../src/algo/dqn/src/dqn_actor.hpp)、[Network](../../src/algo/dqn/src/dqn_network_model.hpp)、[組み立て](../../src/algo/dqn/src/dqn_assembler.hpp)、[共通の計算](../../src/algo/dqn/src/dqn_math.hpp)、[設定の型（dqn_config.hpp）](../../src/algo/dqn/src/dqn_config.hpp) |
| DQN Head | [dqn_heads.hpp](../../src/algo/dqn/src/dqn_heads.hpp)、[dqn_heads.cpp](../../src/algo/dqn/src/dqn_heads.cpp) |
| DefaultDQN | [default_dqn_agent.hpp](../../src/algo/dqn/src/default_dqn_agent.hpp)、[default_dqn_agent.cpp](../../src/algo/dqn/src/default_dqn_agent.cpp) |
| Rainbow | [rainbow_agent.hpp](../../src/algo/dqn/src/rainbow_agent.hpp)、[rainbow_agent.cpp](../../src/algo/dqn/src/rainbow_agent.cpp) |
| ReplayBuffer | [replay_buffer.hpp](../../src/core/base/include/anet/replay_buffer.hpp)、[replay_buffer_impl.hpp](../../src/core/base/src/replay_buffer_impl.hpp)、[replay_buffer_impl.cpp](../../src/core/base/src/replay_buffer_impl.cpp) |
| 内的報酬 | [intrinsic.hpp](../../src/core/base/include/anet/intrinsic.hpp)、[intrinsic.cpp](../../src/core/base/src/intrinsic.cpp)、[intrinsic_rnd.hpp](../../src/core/base/src/intrinsic_rnd.hpp)、[intrinsic_rnd.cpp](../../src/core/base/src/intrinsic_rnd.cpp)。詳細は[内的報酬](212_rnd_lifelong_novelty.jp.md) |
| 系列の保管と取り出し | [tensor_store.hpp](../../src/core/base/include/anet/tensor_store.hpp)、[tensor_store.cpp](../../src/core/base/src/tensor_store.cpp) |
| Runner設定例 | [apps/runner/config](../../apps/runner/config) |
| DQN test | DQNの各役割と具象Agentの `dqn_*_test.cpp`、[dqn_test.cpp](../../src/algo/dqn/src/dqn_test.cpp)、[dqn_actor_test.cpp](../../src/algo/dqn/src/dqn_actor_test.cpp)（探索ラダー）、[intrinsic_test.cpp](../../src/core/base/src/intrinsic_test.cpp)、[tensor_store_test.cpp](../../src/core/base/src/tensor_store_test.cpp) |

## 5. 静的構造

```mermaid
classDiagram
direction LR

class AgentBase
class LearnerInterface
class DefaultDQNAgent
class RainbowAgent
class IntrinsicRewardCoordinator
class LifelongNoveltyEstimator
class DqnComponentAssembler
class NetworkHeadFactory
class DiagnosticDemandTable
class DqnNetworkModel
class ActionPolicy
class DqnActor
class DqnLearner {
    step_t learn_step_
    float current_per_beta_
}
class TDLearner
class QuantileLearnerBase
class QRLearner
class IQNLearner
class ReplayBuffer
class Optimizer

AgentBase <|-- DefaultDQNAgent
AgentBase <|-- RainbowAgent
LearnerInterface <|.. DefaultDQNAgent
LearnerInterface <|.. RainbowAgent
DefaultDQNAgent ..> DqnComponentAssembler : 構築
RainbowAgent ..> DqnComponentAssembler : 構築
DqnComponentAssembler ..> NetworkHeadFactory : 生成
DqnComponentAssembler ..> ActionPolicy : 生成
DqnComponentAssembler ..> DqnActor : 生成
DqnComponentAssembler ..> DqnLearner : 生成
DqnLearner *-- DiagnosticDemandTable
DefaultDQNAgent *-- IntrinsicRewardCoordinator
IntrinsicRewardCoordinator *-- LifelongNoveltyEstimator
DefaultDQNAgent *-- DqnNetworkModel
RainbowAgent *-- DqnNetworkModel
DefaultDQNAgent *-- ActionPolicy : target用
RainbowAgent *-- ActionPolicy : target用
DefaultDQNAgent *-- DqnLearner
RainbowAgent *-- DqnLearner
DefaultDQNAgent ..> DqnActor : 生成
RainbowAgent ..> DqnActor : 生成
DqnLearner <|-- TDLearner
DqnLearner <|-- QuantileLearnerBase
QuantileLearnerBase <|-- QRLearner
QuantileLearnerBase <|-- IQNLearner
DqnLearner *-- ReplayBuffer
DqnLearner *-- Optimizer
DqnLearner --> DqnNetworkModel
DqnActor *-- ActionPolicy
DqnLearner --> ActionPolicy : target用
```

`LearnerInterface`は共通`anet::rl::Learner`、`DqnLearner`は内部`anet::rl::dqn::Learner`を表す。外側AgentはRunから見えるLearner facadeであり、共有mutexを取得してから内側Learnerを呼ぶ。

## 6. 主要フロー

### 6.1 Actor生成と行動選択

[子ごとの問い合わせ](110_agents_and_learning.jp.md)では、DefaultDQN は受入れで落とし、ほかの部品も読まない観測キーだけに `NeedsObservation(key) == false` と答える。落とす前に正規化が読むキーや、稼働中の RND に渡す元の観測一式は必要。初回は必須キーの欠落を名前付きで拒否する。過去の行を読む構成は無効行が混じると従来どおり拒否する。

DefaultDQN は Perception に `action_mask` が残ると、構築時に [Env の契約](120_environments.jp.md) と Actor・Learner の系列を検査する。同名の系列は Env の同じキーに由来し、現在の行で終わる必要がある。`has_stack_axis` が真なら `[B,S,A]` の最後の行を使う。Rainbow は Env の `[B,A]` を使う。Q・skip・RND は明示的に入力に指定でき、未使用の mask に警告を出さない。`DropKeys` で除くと DQN の合法手の検査と制限が外れ、Replay にも `action_mask` を保存しない。評価 Runner の強制の検査と RND の入力は Env の観測に従う。

Greedy・UQE・Thompson は各 score が最大の合法手を選び、同点は番号の小さい順とする。ε の探索は各 lane の合法手から一様に引く。Actor は CPU の観測に合法手がないと行動選択前に止まり、打ち切りで `done` が偽の次の観測は Agent が Replay に入れる前に同じ検査をする。学習時は合法手のない行の値を 0 とする。Double DQN の online 選択、QR・IQN の分位、価値分解、skip の窓の終点でも、その局面の合法手から行動を選び、元の値を取り出す。診断も [合法手だけで集計する](140_observability.jp.md)。

```mermaid
sequenceDiagram
    participant R as Runner
    participant G as DQN Agent
    participant A as DQN Actor
    participant S as 行動選択用Forwarder
    participant P as ActionPolicy
    participant N as Actor Network

    R->>G: CreateActor(actor_request)
    G->>G: カタログ項目のpolicyからPolicyを作り、source Networkを選ぶ
    opt DefaultDQN
        G->>G: 単フレームと行動のspecからForwarderを作成
    end
    opt modelを複製
        G->>N: sourceからcloneを作成
    end
    G-->>R: DQN Actor
    R->>A: MakeAction(step_counts, batch_state)
    A->>A: DefaultDQN Train snapshotを判定
    alt DefaultDQN
        A->>A: 観測をdevice転送し、系列を使う場合は開始の印とともに保存して束を取得
        A->>S: Forward(観測の束)
        S-->>A: Network入力
    else Rainbow
        A->>A: 観測をdevice転送
    end
    A->>P: SelectAction(observation, Network, RNG)
    opt DefaultDQN IQN
        P->>P: tausを生成して入力copyへ注入
    end
    P->>N: forward
    N-->>P: q または q_dist
    P-->>A: DQNActionInfo
    opt PER有効かつ初期優先度がactor_approx
        A->>A: Q hintをfloat32 Bx5でpack
    end
    opt 行動の系列を使う場合
        A->>A: 強制行動とスキップを反映した行動を同じ時刻に記録
    end
    A-->>R: DQNActionInfo
```

共有Networkを使うActorはLearner更新との競合を避けるためshared lock内でPolicyを呼ぶ。clone Actorはprivate Networkを使い、forward中にsource Networkを参照しない。

### 6.2 Experience受入れと学習更新

RND の基本概念、数式と処理順、設定・指標の具体例は [212 RND による新しさの評価と内的報酬](212_rnd_lifelong_novelty.jp.md)を参照する。

`EstimateWithoutUpdate`は学習側の採点を動かさずに可視化用の値を計算する。DefaultDQNのstep診断は`IntrinsicRewardCoordinator`へ採点と写しを委ね、要求された列に`intrinsic.`の鍵があれば、または分解時の初期優先度診断に必要なら採点し、Actorが写しを持つときは自分の推定器とβの写しを所有する。`ActorSyncFollower`はnetworkと同じ読み取りロックの中で写し直す時機を受ける。写しを持たないActorではstepごとに学習側をロックして読む。学習の入口とTraceのボーナスは、Coordinatorの`CalculateBonus`で同じ式から作る。

DefaultDQN の `intrinsic.enabled=true` は、privateな`IntrinsicRewardCoordinator`を構築する。facadeの既存write lock内で外的報酬をスケールし、Coordinatorの`AdvanceBeta`で学習の有効・無効によらず現在のexp stepのβを評価する。学習有効時は`ScoreBonus`が採点と診断を行って終端の処理・内的スケーラ・β倍を適用したボーナスを返し、Agentが報酬へ足す1行を実行してから、Coordinatorの`Learn`が補助学習を進める。`intrinsic.observation=next_state`（既定）は次観測を採点・学習し、`intrinsic.use_done_mask=true`（既定）のときdoneのbonusだけ0にする（truncatedは加算する）。falseでは終端の採点値も足す。`state` は行動した時点の生の観測を採点・学習し、doneでもmaskしない。この場合use_done_maskは使わず、既定と違うfalseだけ構築時1回WARNする。Actorのframe stack後の入力とは別である。`intrinsic.value_mode=combined`（既定）では報酬へ畳み込む。`decomposed`では、doneの処理後に内的スケーラを当て、βを掛けずに外的・内的の2成分をReplayへ渡す。行動選択で2つのHeadをβで合わせる。`learner.enabled=false` ではRunに1回INFOを出し、採点と補助学習を休止する。

RND は target.net と predictor.net から固定 target と predictor を組み、両方を同じ head.output_dim に射影する。whiten は採点前の観測統計と誤差統計を読み、採点後に更新する。標準化と生の誤差の式を選べる。生の誤差の待ちでは、その値で内的スケーラを更新したあとに報酬を 0 にする。variance_feedback は観測と誤差の再帰統計を lane 順に更新する。各モードの式、clip、待ちの件数は [RND の設計](212_rnd_lifelong_novelty.jp.md) を参照する。

補助学習の刻みと抽選は Coordinator が管理する。intake モードは、lane 数 × 比率 ÷ バッチ件数を credit に足し、今の intake から重複なく引く。rollout モードは全 lane の生の観測をため、エポックごとに並べ替えて学ぶ。完了時に一括で学ぶか、次の rollout の間に分散できる。どちらも学ぶ時点の観測統計で正規化し、predictor の待ちで休止した step は成功回数に入らない。詳しい条件は [RND の補助学習](212_rnd_lifelong_novelty.jp.md#5-predictor-の補助学習) を参照する。

```mermaid
sequenceDiagram
    participant R as TrainRunner
    participant G as DQN Agent
    participant L as Inner DQN Learner
    participant B as ReplayBuffer
    participant N as Online and Target Network
    participant O as Optimizer

    R->>G: UpdateFromBatch(step_counts, experience)
    G->>G: mutex取得とAgent固有前処理
    G->>L: UpdateFromBatch(processed experience)
    alt learner.enabled=false
        L-->>G: 未測定のBatchUpdateResultを1件
    else 学習有効
        L->>B: Push(experience)
        alt warmupまたはsample数が不足
            L-->>G: 空のBatchUpdateResultList
        else 更新可能
            loop update creditが1以上
                L->>B: Sample(minibatch, beta)
                B-->>L: ExperienceSamples（現在と次の観測の束）
                opt DefaultDQN
                    L->>L: Sample 用 Forwarder で束から Perception を作成
                end
                opt IQNLearner
                    L->>L: current/target用tausを独立生成
                end
                L->>N: currentとtargetを計算
                N-->>L: lossとTD error
                L->>O: backwardとstep
                opt PER有効
                    L->>B: UpdatePriorities(item_keys, priorities)
                    B-->>L: appliedとstale件数
                end
                L->>N: target Networkを更新
                L->>L: betaとlearn_stepを更新
            end
            L-->>G: 1件以上のBatchUpdateResult
        end
    end
    G->>G: ActionPolicyのscheduleを更新
    G-->>R: BatchUpdateResultList
```

DefaultDQNは外側AgentでRewardをscaleし、ObservationNormalizerの統計を更新してから生Observationとscale済みRewardを内側へ渡す。Rainbowはこの前処理を持たず、同じinner Learner contractへ直接委譲する。

`learner.enabled=false`は学習を完全に止めた評価専用Runのための設定である。`learner.enabled` の既定は `true`。学習直後の評価が必要なタグには `run.eval_schedule.[tag].warmup_count = 0` を書き、継承した offset が不要なら `offset = 0` も書く（既定は先頭の発火を 1 回抑止する）。`learner.enabled=false` では ReplayBufferを構築せず、Push、Sample、forward、backward、optimizer stepのいずれも呼ばない。Optimizerはcheckpointのpayload互換のため構築したままとする。有効な行があれば全診断keyが未成立=NaNの`BatchUpdateResult`を1件返す。LEARNイベントは`update_results`が空だと発火せず、評価は`EpisodeEvalObserver::OnLearn`から駆動されるためである。この形で1 train stepが1 learn stepになり、`eval_schedule`の`interval`をそのままtrain step周期として使える。Reward scale、Perception の統計更新、ActionPolicy の schedule は引き続き動く。観測統計を更新しない構成は Normalize を省くか、`perception.block.[norm].mode=none` またはクリップ無効の `constant` を使う。`auto_load_file`を伴わない`learner.enabled=false`は初期重みの評価になるため、1度だけWARNする。

`NeedsExperience(uses_results)` が `false` を返すのは、学習停止中で更新結果を使わず、経験によって変わる状態もない場合だけ。対象のある `running`、クリップを使う `constant`、動的な報酬スケール、報酬クリップのいずれかがあれば経験が要る。予定を進めるだけなら不要である。有効行のある次の更新まで学習率と weight decay の保存値、内的報酬の β を使う評価値と診断値が古くなり得る。その間に同期した Actor の写しを使う診断では、その更新後の再同期まで差が残り得る。これらや固定倍率の適用率を毎回使うなら更新を呼ぶ。

### 6.3 Munchausen RL

`action_mask` がある場合、現在の bonus と次の soft 価値は各局面の合法手だけで正規化する。合法でない行動の確率と、確率 0 の項の寄与を 0 とする。

全行の SAIL項で下側のクリップが負のときは減点が重なり、Learner が Run ごとに 1 回警告する。[6.6 全行の SAIL項](#66-全行の-sail項)

DefaultDQNのTD / QR / IQNは`learner.munchausen.enabled=false`を既定とする。`log_policy_mode=target`、`alpha=0.9`、`entropy_tau=0.03`、`clip_value_min=-1`が既定値である。OFFでもmodeと値域を検証し、ONとDouble DQNまたは解決後のThompson targetとの併用は構築エラーにする。`use_optimistic_target`によるPolicyコピー後に判定する。

| mode | bonus用current出力 | next価値・方策用出力 |
|---|---|---|
| `target` | 正規化済みcurrent/nextを連結したtarget forwardの先頭B行 | 同じforwardの残りの終端行。skip無効時は全体2B、有効時はwindow終端を加えて3B |
| `online` | current train・target-valueの後のNoGrad / eval fresh online | skip無効時B、有効時はwindow終端を加えた2Bのtarget forward |
| `online_reuse` | 既存current train出力をdetach | skip無効時B、有効時はwindow終端を加えた2Bのtarget forward |

ONではhard action選択を呼ばない。IQNはcurrent N本、target M本、必要ならfresh online N本の順にtauを生成する。target modeのbonusはM本、他modeはN本を使う。OFFのforward順とRNG消費は維持する。target modeのplasticity captureはskip無効時`[2B,F]`、有効時`[3B,F]`を検証し、通常nextに対応するB〜2B行を返す。

方策・bonus・soft bootstrapはNoGrad・FP32実空間で計算する。TBO時は各分位点を個別に逆変換する。先頭状態のclip済みbonusをN-step returnへ1回加え、終端maskはbootstrapだけへ掛ける。TDはsoft state value、QR/IQNは各行動の全分布を方策確率で混合し、完成したtargetだけをh変換する。

`target_policy->GetRiskScoreSpec()`がUQEの現在tauとtail-mean設定を返す場合、`MakeRiskBiasedScore`で実空間分位点をソートして方策scoreを求める。他の対応Policyは分位点平均を使う。QR hard経路も同じ抽出計算を使うが、IQN softは既存tau集合の経験分位近似であり、hard IQNとの厳密一致は保証しない。helperはcurrent/next scoreと別にnext平均Qを受け取り、`soft_gap`を常に平均Q基準で求める。UQEのτの時間の値のStateはPolicyが所有する。

`forward_target`、`forward_munchausen_online`、`munchausen_target`を別々に計測する。後者は実空間化からtarget組立までを含む。初期化ログでmodeと平均/risk score源を確認できる。`@munchausen` agent profileはenabledとtarget mode、Double DQN OFFを設定し、Atariの`run.@munch`がIQN構成と診断購読を束ねる。

### 6.4 DefaultDQN Train Actor snapshot

`DefaultDQNAgent.actor.[key].clone_model=true`かつ`sync_interval.*`を宣言したActorがprivate Networkの定期snapshotを持つ。同期では、networkを写す同じsourceの読み取りロックの中で`ActorSyncFollower`も呼ぶ。step診断が所有する推定器とβの写しは、この通知に従う。同期周期profileは`exp_step`で更新し、現在のageは`train_step`で測る。判定とcopyは`MakeAction()`のforward直前に行うため、Serial/Pipeline Runnerのどちらでも同じaction境界になる。

```mermaid
sequenceDiagram
    participant R as TrainRunner
    participant A as Clone Train Actor
    participant S as Source Online Network
    participant P as Private Network

    R->>A: MakeAction(step_counts, state)
    A->>A: sync intervalをexp_stepで更新
    alt train_step ageがinterval以上
        A->>S: parameterとbufferを読取
        S-->>A: snapshot
        A->>P: copy
        A->>A: last sync train_stepを更新
    end
    A->>P: action forward
    A-->>R: actionとsnapshot intervalとage
    opt RunnerまたはGUIが強制同期
        R->>A: Sync()
        A->>S: parameterとbufferを読取
        S-->>A: snapshot
        A->>P: copy
        A->>A: 次actionをage基準に予約
    end
```

`Sync()`はstepを受け取らないため、強制同期後に最初に呼ばれたactionの`train_step`をage 0の基準にする。shared Actorと`sync_interval.*`未宣言のActorは定期snapshotを持たない。

DefaultDQNのprimary Headはboolの `head.use_dueling` で選び、既定trueはV + A − mean(A)である。Agentは初期化の `head.init.*` を `ConfigReader<WeightInitConfig>` で読み、`nonlinearity` を `linear` として既定にする。射影は `head.projection.*` を読む。設定DTOも `head.init`・`head.projection`・`head.use_dueling` と同じ階層に揃える。skip側は `skip.head.*` を使い、初期化の8項目は省略するとprimaryから継承する。

### 6.5 DefaultDQNのskip方策

Actorごとの `actor.[key].skip.max_length_mode` は `full`（既定、1〜J）・`single`（常に1）・`variable`（1〜整数ProfiledValueの `max_length`）で幅を選ぶ。variableはexp_stepで上限を評価し、選択に渡す値だけを絞る。すでに継続している区間は上限低下でも切らない。singleは継続状態を持たず毎step方策の提案を使い、skip方策のjの選択だけを省く。どのモードでもskip forward、τ問い合わせ、J本のskip_q_valuesを維持する。`skip_max_length` はvariableの現在の上限を返し、ほかとskip無効時はNaN。

Learnerの `learner.skip.target_window` は `decision`（既定）・`action_change`・`episode_end` を選ぶ。後者2つは補助学習用で、skipとLearnerが有効なら宣言された全Actorがsingle、またはvariableで常に1であることを構築時に検証する。用途名から学習Actorを推測しない。違反するActorはすべてエラーに含める。feature_gradient=stopは対照群として許し、共有部へ勾配が届かないこととpriority_lambdaによる優先度への影響をRunに1回INFOで説明する。Learner無効時は組み合わせを検査しない。

max_lengthを指定した場合はモードによらずProfiledValueの共通検証で下限1、有効時は上限Jも検査する。variableの値はskip有効時に必須。full/singleで指定した値は使わず、skip有効ならActorごとに一度WARNする。skip無効では必須・上限Jの検査とWARNを行わない。既定の等価性・3モード・窓・短縮Run・実験の手順は[RFD0104検証資材](../../src/core/base/testdata/rfd0104/README.md)を参照する。

共通のskip設定はagent.txtの `DefaultDQNAgent.@baseline` に無効のまま `?=` で置く。共有網はnn.txtの `SkipFC1 > SkipReLU > SkipFC2 > SkipReLU` を使い、枝は `skip_context` をbindする。envは `skip.max_length ?= J` とIQNの融合済み `skip_context` を指定する。`run.@skip` はenabled・指標・Trace列・greedy評価を選び、Agentのチェーンを書き直さない。GridMazeはskip専用のepsilon-greedy（0.60→0.05）も選ぶ。feature_gradient・Dueling・action_in・層幅はCLIの設定キーで指定する。

`skip.enabled=false`が既定で、無効時はskip網を構築しない。設定値の型・列挙・範囲の検証は無効でも行う。Jの実装既定0は未指定を表し、有効時はJを必須とする。明示0以下は無効時も拒否し、明示1は許す。有効時はprimaryのonline／targetにskipのonline／targetを加え、同期を同じ時点で行う。skip targetはtargetを元にするActorだけが使い、Learnerのbootstrapはprimaryを使う。

`skip.net.*`は通常のNetworkと同じbranch・block・bind・body.output記法を使う。入力specはprimaryのBody公開出力、Observation、包含型の`action`、IQNの`taus`から、実際に参照する鍵だけを構築する。primaryのdummy出力でshapeを確定する。IQNはprimaryの融合済み特徴（[B,K,F]）か、skip網自身でtausと融合した特徴を使う。tausのbind自体は必須にせず、HeadがIQNでrank3、それ以外でrank2を要求する。`skip.network_mode=action_out`（既定）はactionのbindを禁止し、`action_in`はactionのbindを要求する。いずれもskip有効時のAgent構築で検証する。包含型のactionは離散specでone-hot化する。`skip.net.structure`と`skip.net.detail`を独立したGraphVizとして出す。GraphVizでは平均出力`skip_q`と、QRの固定K／IQNの可変K（-1）を持つ`skip_q_dist`を分けて示す。起動ログはskip網のパラメータ形を`skip.`付きで列挙し、online／targetのテンソル数にはskip分も含める。

Headは`features`を読み、TDでは`skip_q`、QR／IQNでは`skip_q_dist`と分位平均の`skip_q`を返す。既定の分離型は全action×Jを出し、`skip.network_mode=action_in`の包含型はJだけを出す。`skip.head.use_dueling=true`（既定false）はprimaryの選択actionの値をdetachし、`Q(s,a) + advantage(j) - advantage(1)`を分位ごとに組む。射影と初期化は`skip.head.projection.*`・`skip.head.init.*`で上書きでき、省略した項目はprimaryから継承する。

Actorはprimaryを毎step全laneで実行する。判断laneだけが選択actionと長さjを採用し、残りj−1回は合法な間だけ同じactionを返す。途中で合法でなくなったlaneはそのstepで判断し直し、行動と長さを選び直す。episode開始は残り回数を破棄する。skipのforwardは継続laneを含めて1回行い、方策用RNGをprimaryと分ける。既定のskip方策は同じActionPolicyの現在のε・τ・spatial配置を使用する。`actor.[key].skip.policy.*`を指定すると独立したPolicyを構築する。greedy評価はskipもgreedyにする。

Actorの `skip.nn_forward_mode=shared`（既定）では、skip側のforwardはQ側の `nn_forward_key` と同じNN実行設定で動く。`dedicated` では `skip.nn_forward_key` で宣言済みのNN実行設定を選ぶ。設定を共用しても、用途別の実行オブジェクト・ノイズ・乱数状態は独立である。どちらのモードでもskip用のseed・時計・forwardの回数と順序は同じで、`single`でもskipのforwardを行う。Learner側のskipは引き続き `learner.current.nn_forward_key` の設定を使う。

ActionPolicyはprimaryの特徴量と使用したtausをActorまで一時保持する。IQNの既定skip方策は同じrisk queryを使い、任意のfull query部分はscoreから除く。専用skip方策は自身のtau rule・現在tau・spatial配置でqueryを作り、primary queryの末尾へ加える。primaryとskipはこの同じtausを各1回のforwardで評価し、primaryの選択には元の領域、skipの選択には追加領域だけを使う。平均方策はfull range、UQEは指定分位またはtailをそのまま問い合わせる。Actorの返却infoは`decision`、auxは`skip_decision`・`skip_length`・`skip_q_values`を持つ。Actor近似PERのQヒントは継続による上書き後のactionから作る。

Learnerは同じReplay sampleからQのn-step targetとwindowのskip targetを作る。skip targetは窓の割引報酬にγ^kのprimary bootstrapを加え、doneではbootstrapを除く。Munchausenの先頭bonusは1回だけ加え、TBOの計算は実空間へ戻してから行う。target方式のMunchausen forwardはcurrent B・通常終端B・窓終端Bの3B、その他の終端評価は2Bをまとめる。

skip currentの入力特徴量は`learner.skip.feature_gradient=stop`でdetachし、`merge`ならprimaryへ勾配を返す。この2モードはQ lossと`learner.skip.loss_weight`倍のskip lossを一度だけbackwardし、primaryとskipを別々に同じ閾値でclipする。

`split`は同じforward・更新前のパラメータからQと重み付きskipの勾配を別々に求める。primaryのQ勾配・primaryのskip勾配・skip Networkの勾配を独立して同じ閾値でclipし、primaryには別々のAdam状態による更新の和を加える。追加optimizerはLearnerが所有し、primaryの通常・sigmaパラメータをまとめて扱う。lr・eps・betasとlrスケジュールはprimaryと同じ、weight decayは0とし、decayはQ側で一度だけ適用する。`loss_weight`はどのモードでもskip lossへの倍率であり、更新量の倍率ではない。policy churnは両step全体の前後を測る。GNSの入力はQ lossとprimary parameterだけである。skip有効時のFP16 AMPは非対応で構築時に拒否し、BF16またはAMPなしを使う。

`learner.skip.sample_weight=uniform`が既定で、`kmax`では行ごとのskip lossへ`max_lengths / mean(max_lengths)`を掛ける。重みの和はBで、IS重みと積にする。TD値自体は変えない。PERは`|δQ| + learner.skip.priority_lambda * |δskip| + ε`で、係数の既定は0。同じIS重みを両lossへ掛ける。

Actorは判断時の長さ別回数をdevice上で累積し、`Sync()`（定期snapshotの同期も含む）で消す。`GetScalar()`の`skip_session_decision_rate`は判断回数／lane step数、`skip_session_length_mean`は選択長の平均、`skip_session_length_rate.[j]`は判断回数中の長さjの割合である。初回読出し時だけCPUへ転送し、stepごとの同期を増やさない。skip無効・未成立はNaN、添字範囲外はfail-fast。判断がないsessionでは判断率0、長さの平均・割合はNaNになる。`$eval.[greedy] $actor @session_end`の購読は学習側の座標に記録される。

畳み込みまでの共有と完全非共有を比べる独立profile、数値例、checkpoint・設定移行・Run等価性の確認は[RFD0103検証資材](../../src/core/base/testdata/rfd0103/README.md)を参照する。これらのprofileは既定のNetwork構造を変えず、既定構造のcheckpointとは互換にしない。

### 6.6 全行の SAIL項

`action_mask` がある場合、基準の行動は合法手の中から選ぶ。合成の bootstrap では外的 Q と β 倍の内的 Q の和が最大になる行動、それ以外では外的 Q が最大になる行動の外的 Q を使う。

通常の外的 TD 損失を掛ける行ごとに、現在の状態を target 網で評価する。TBO は分位点ごとに実空間へ戻してから平均する。基準行動の外的 Q を V、取った行動の値を q = min(Q(s,a), V) とする。

| 構成 | 基準行動 |
|---|---|
| 1 Head | 外的 Q が最大の行動 |
| 2 Head、外的の bootstrap | 外的 Q が最大の行動 |
| 2 Head、合成の bootstrap | 同じ target 出力の外的 Q ＋ β × 内的 Q が最大の行動 |

| 行の条件 | α を掛ける前の項 |
|---|---|
| 既知の G > V | min(G − V, clip_max) |
| 既知の G ≤ V、max(G,q) = V | 0 |
| 既知の G ≤ V、max(G,q) < V | max(max(G,q) − V, clip_min) |
| 未知、advantage_only | max(q − V, clip_min) |
| 未知、zero | 0 |

この項に α を掛け、Munchausen の項も含む n-step の収益に 1 回足してから目標を変換する。全分位点と同じ起点の skip 窓に同じ値を足す。本体の行と通常の TD を使う記憶の行（plain）に適用する。TD 無効の記憶の行は下限・margin 損失で学ぶ。内的の目標、診断評価、Actor の初期優先度は従来の定義を使う。

`learner.sail` の 6 キーの既定は `enabled=false`、`alpha=0.9`（予定を指定可）、`clip_min=-1`、`clip_max=1`、`unknown_return_mode=advantage_only`、`truncation_mode=exclude`。G が未知の行では `advantage_only` は行動価値の差 q − V を使い、`zero` は SAIL 項を 0 にする。打ち切りでは `exclude` は G を未知として扱い、`terminal` は打ち切りまでの割引収益を G に使う。数値は有限、α ≥ 0、clip_min ≤ 0、clip_max > 0 とし、無効時も値域とモードを検査する。有効時は外的 γ と報酬のスケールを固定し、内的報酬があれば価値を分解する。記憶の行だけの SAIL との併用、および plain の記憶だけが打ち切りを採る組は構築時に止める。Munchausen 有効で clip_min が負なら 1 Run に 1 回警告する。

任意の `metrics.scalar.@sail` が、Replay 本体から来た行で求めた 4 つの平均を `37_agent_qtd/` に出す。各組は生値と EMA である。

| タグ | 集計する値 |
|---|---|
| 51_sail_bonus / 52_sail_bonus_ema | 符号つきの項 |
| 53_sail_active / 54_sail_active_ema | G が既知で V より大きい行の割合。α が 0 でも数える |
| 55_sail_return_known / 56_sail_return_known_ema | G が既知の行の割合 |
| 57_sail_imitation / 58_sail_imitation_ema | 既知なら項からクリップ後の減点を引いた量、未知なら 0 |

無効時は値が NaN となり、行は出力されない。

## 7. DefaultDQNとRainbowの構成・設定

### 7.1 主な相違

| 観点 | `DefaultDQNAgent` | `RainbowAgent` |
|---|---|---|
| Policy | ActorカタログとLearner targetを個別構成。epsilon-greedy、UQE、Thompson Sampling | Actorごとのepsilon-greedyとLearner target用greedy |
| 前処理 | RewardScaler、ObservationNormalizer、frame stack | frame stackなし（device転送のみ）。専用scaler/normalizer設定なし |
| Head/Learner | TD/QR/IQN、Dueling有無を選択 | TD/QR、Dueling有無を選択。Head の射影設定なし |
| Replay拡張 | N-step、PER、prefetch、replay ratio、TBOなど | N-step、PER。現行Configはprefetch、TBO、fused optimizerを無効化 |
| Actor clone | カタログの`clone_model`と任意の`sync_interval.*`で指定。同期に従うstep診断の写しも同じロックの中で更新 | カタログの`clone_model`で指定。定期snapshotなし |
| spatial exploration | Actorごとに利用可能 | Actorごとに共通方策のspatial設定を利用可能 |
| 保存・読込 | 独自archive payloadと`auto_load_file`あり | 独自Save/Load overrideなし |

### 7.2 設定グループ

両 DQN で `learner.top_episode.enabled` を有効にすると、記憶から引いた行の `td.mode`（none・plain・sail）、`lower_bound.enabled`、`margin.enabled` を組み合わせられる。`episodes` と `max_episode_length` は容量、`truncation_mode` は打ち切り時の採否、`batch_size` は1更新で上位から引く件数を決める。[上位エピソード記憶](216_top_episode_memory.jp.md)

| グループ | 主な責務 |
|---|---|
| Network/Head | `quantile_mode` は `none` で行動ごとに単一の Q 値、`qr` で固定の分位水準ごとの価値、`iqn` で入力した分位水準に応じた価値を予測する。ほかに QR の分位点数、Dueling、初期化、online/target 同期を設定する |
| ActionPolicy | Policy種類、epsilon、UQEのτの時間の値、IQN tau配置方式、Actorカタログ項目とtargetの方策 |
| Train Actor | shared/clone、snapshot同期周期 |
| Learner | 学習の有効化(`enabled`)、optimizer、update間隔・比率、AMP、Double DQN、N-step、PER、TBO |
| Replay | capacity、batch size、warmup、prefetch、priority mode |
| 前処理 | frame stack、Reward scale、Observation normalize |
| 内的報酬 | intrinsic.enabled、ProfiledValue の intrinsic.beta、intrinsic.observation、intrinsic.use_done_mask、intrinsic.learn.*。RND の統計、誤差の式、predictor の待ちと Network は intrinsic.rnd.*。段階ごとのキーは [RND の設定一覧](212_rnd_lifelong_novelty.jp.md#7-設定の一覧) を参照する。 |

RND の既定は agent.txt の @baseline に置く。補助学習は intake（比率 0.25・32 件）、観測は next_state、統計は whiten、誤差は標準化で倍率の上限は 5、誤差の統計の待ちは 12,800 件である。Atari・GridMaze・LunarLander・DropMerge の `run.@rnd` は有効化、2 つの Body、群 56 の指標を選ぶ。Atari と DropMerge は誤差の統計の待ちを 200,000 件にする。Atari の専用 CNN と β = 0.03、DropMerge の `DMRnd*` と β = 0.01、`run.@rnd_vec`、Atari の `run.@rnd_taiga` の選び方は [RND の組み合わせ](212_rnd_lifelong_novelty.jp.md#6-名前のある組み合わせ) と [RND の Network](212_rnd_lifelong_novelty.jp.md#93-rnd-の-network) を参照する。

`intrinsic.enabled = false` では RND の Network・optimizer・統計を生成しない。分解と内的報酬スケーラの認識した設定値は無効時も型・列挙・値域を検証する。分解や内的スケーラの設定で、現行の診断対象に当たる未使用の明示的な非既定値は対象ごとに 1 回 WARN する。既知の診断キーは無効時も保持して NaN を返す。DQN は `intrinsic.hpp` の Factory を使う。

Evaluation Traceのstep診断は`intrinsic.error`・`intrinsic.normalized_error`・`intrinsic.bonus`を出す。値の時点、未成立とdoneの扱い、統計方式ごとの単位、乱数層の制約は[212](212_rnd_lifelong_novelty.jp.md#98-evaluation-trace-で読む値)を参照する。これらは群56の集約診断とは別である。

全keyと既定値の正本は`DefaultDQNAgentConfig`、`RainbowAgentConfig`、`LearnerConfig`、`ActionPolicyConfig`と[apps/runner/config](../../apps/runner/config)である。本書へ設定一覧を複製せず、Runの`config/config_data.txt`と`config/<tag>.txt`で解決結果を確認する。

`DefaultDQNAgentConfig`は読み取り順を保った関心ごとの関数を呼ぶ。内的報酬は`ReadIntrinsic`、Headと共通の構築設定は`ReadHeadAndCommon`、学習設定は`ReadLearner`で読む。語と数値の範囲は`ValidateChoice`・`ValidateRange`、接頭辞配下の写しと記録は`CopyAndRecordPrefix`を使い、記録は基底の`RecordConfigValue`を通す。方策とτの検証は、型と同じ[`dqn_config.hpp`](../../src/algo/dqn/src/dqn_config.hpp)の`ValidateActionPolicy`・`ValidateTauRule`が持つ。

DefaultDQNでは`quantile_mode`の既定が`qr`、`qr.num_quantiles`の既定が51である。IQN learnerは勾配側`learner.iqn.current_taus`とtarget分布側`learner.iqn.target_taus`を独立に持ち、どちらも既定random×64でN≠Mを許す。target action選択はこの2系統とは別に`target_policy.tau_rule`を使う。旧DefaultDQN keyの`use_qr`と直下`num_quantiles`は現行契約に含めず、Rainbowの`use_qr`と`num_quantiles`は維持する。

IQN専用lossはcurrent側Nをsum、target側Mをmeanし、Huber項を`kappa`で除算する。`N = 1`では分散の不偏推定を使わず、`q_std`を明示的に0とする。分位数を持たない`quantile_mode=none`では`q_std`が成立しないため`NaN`を返し、0へ偽装しない。

両 Agent の `learner.per.enabled` は既定で true。false なら一様抽選し、初期優先度の推定器を作らない。`per.initial_priority.mode` は `fixed`（既定）、`max`、`actor_approx` から選ぶ。`per.initial_priority.fixed.value`（既定 1）は固定値で、クリップ対象外。`per.priority_clip.enabled` が true なら Learner と近似 Actor が作る生の優先度に `per.priority_clip.value` を上限として適用する。コードの既定は無効・50、配布する両 `@baseline` は有効・20。

`per.alpha`（既定 0.6）、`per.eps`（既定 1e-6）、固定値、クリップ上限は有限かつ非負とし、`per.beta` は 0〜1 とする。β のコード既定は定数 0.4。配布設定では 0.4 から 1 まで DefaultDQNAgent は 1,000 万、RainbowAgent は 2 万 exp step で線形に変化する。PER 無効時や学習休止時も各値と方式を検査する。`per.is_weight_norm_mode` の `max`、`mean`、`none` は[共通 Replay](150_replay_buffer.jp.md#24-per) の抽選ごとに適用する。既定は `max`。

### 7.3 DefaultDQN の Noisy 実行設定

`nn_forward.[key]` は不変な opaque 設定カタログ。`actor.[key].nn_forward_key` と `learner.current.nn_forward_key` / `learner.target.nn_forward_key` は解決済み設定を参照し、欠落・未知参照を設定読み込み時に拒否する。Actorのskip側は `skip.nn_forward_mode=shared|dedicated`（既定shared）で選ぶ。dedicatedでskip有効なら `skip.nn_forward_key` の欠落を全Actorについて拒否し、書かれたキーの未知参照とモード値の列挙はskipの有効・無効やsharedによらず検証する。sharedで書かれたキーは使わず、skip有効時だけActorごとに一度WARNする。skip無効時は必須検査とWARNを行わない。項目内容は利用する具象部品の準備時に検証し、全具象部品の準備後に未読キーを拒否する。未参照項目は検証しない。Noisy OFFでも明示した既知値の型・列挙・値域を検証するが、利用しない実行方式の必須項目は要求しない。共通の `act_sample` は sample/call/batch、`mu_only` は評価用途。内容の具体型・解釈・検証はそれを利用する Body Linear と各 Head 内部に閉じ、Actor/Learner は解釈せず、初期化時は不透明な設定、実行時は呼び出し情報を渡す。

TD・QR・IQN と Dueling の最終射影は `head.projection.noisy.enabled=false` / `head.projection.noisy.sigma0=0.5` で選択する。Actor は専用箱1個と行動選択時計、Learner はcurrent用1個・target用途のonline用1個・target用1個の箱と実更新のlearn_stepを使う。named seed は acting・学習・τ の既存 RNG から独立する。target 計算の設定・箱・時計は全 forward で保持する。Munchausen target方式では、skip無効時の `[2B]` 入力に `[0..B-1,0..B-1]`、有効時の `[3B]` 入力に `[0..B-1,0..B-1,0..B-1]` の NetworkForwardRowMapping をCPU側で検証・確定して一度転送する。これにより同一遷移のcurrent・n-step終端・window終端が同じ ε を使う。online_reuse の sample/sample または μ-only/μ-only 可否は各計算部品が検証する。

Munchausen 有効かつ target のとき、Learner は学習と Replay 診断でそれぞれ直近の表だけを保持する。現在・次の 2 組に、TempoRL の学習だけ窓終端を足し、次・窓終端だけの中間表は作らない。診断は PER の学習バッチを含め常に 2 組である。転送先の種類と番号、遷移数、組数が一致すれば、行番号の再作成・範囲検査・複製・転送を省く。表は保存しない。無効・online・online_reuse の TempoRL 学習では次・窓終端の表を従来どおり渡す。

Config DTO は設定値と nn_forward_key のみを持ち、カタログは ConfigData を保持する。Agent が選択済み搬送型を Resource として持ち、初期化時に用途別 NetworkForwardExecutor を準備する。Actor は専用実行オブジェクト、Learner は現在値／target 用を持つ。target用途のonline／targetは同じ設定・時計種別で独立したStateを持ち、network_forward.target_online／network_forward.targetのnamed seedを使う。probeのμ-only側は既定Forwardで、sample側だけが専用実行を持つ。CallInfo は別の文で生成し、時計を進める判断は Actor／Learner に残す。Learnerはcurrent実行器とtarget／診断の用途ペアを持ち、target captureは通常更新だけに渡す。ActionPolicyは実行器を参照で借用する。DQNの6射影Headは共通基底で準備・再利用検証・parameter列挙を行い、value→adv順と固有の計算を維持する。Double DQNとMunchausen onlineのsampleは箱の分離で乱数の割り当てが変わるが分布は同じである。 Noisy parameter のある Network では、Agent が構築時に sample/call/batch の probe 設定を準備し、Learner へ渡す。購読時に設定を作り直さない。

Learner の forward_resources は必須の初期化入力である。有効時は current/target の参照キーと対応する Resource を準備前に検証する。空キーを使う直接構築では既定 Resource を明示し、無効時は休眠契約を維持する。

通常/Fused AdamW は Noisy ON のとき σ 専用 group を使い、`learner.noisy_weight_decay=0` が既定。OFF は従来の単一 group と順序を維持する。μ-only の current は σ の gradient を作らず、σ を更新・decay しない。sample で成立した σ gradient は既存の全体 norm/clip に含まれる。checkpoint と snapshot の parameter に σ を含め、ε・時計・RNG は保存しない。checkpoint 引き継ぎ時は σ 専用 group にも現在の optimizer 設定を適用し、weight_decay は learner.noisy_weight_decay で決める。

Atari の `nz_learning` は既存の μ 初期化・AMP を継承する。`nz_reference` と `nz_reference_off` は4射影の default 初期化・σ0=0.5、Body2FCの force_fp32=true、既存チェーンのAMPと標準call/batchを揃え、Noisy enabled だけを変える。episode/sample は結合 Run の Actor 上書き条件として指定する。指定チェーン末尾へ profile を追加する実行例と受け入れ手順は [専用検証手順](../../src/core/base/testdata/rfd0084/README.md)を参照する。

### Body で V と A を計算する場合

通常の DQN と QR-DQN では次のように完成値を公開できる。各右辺は Body で定義した Branch 名である。

```ini
DefaultDQNAgent : head.use_dueling = true
DefaultDQNAgent.net.body : output.[dueling_value] = value_final
DefaultDQNAgent.net.body : output.[dueling_advantage] = adv_final
DefaultDQNAgent.net.body : output.[features] = common
```

バッチ数 B、行動数 K に対し V は [B,1]、A は行動順に [B,K]。QR では両方の末尾に分位点数 N の軸を加える。Head は全行動の平均を引いた A に V を足す。通常は q、v、a、QR は q_dist、v_dist、a_dist と q_dist の分位点平均 q を返す。補助出力の A は平均を引く前の値である。

直接合成では Head に重みがなく、Head の Noisy 射影を有効にできない。初期化と sigma0 は検証する。上例で head.use_dueling を false に変えると features だけを射影する。直接合成だけなら features は省ける。切替時も完成値の組と形状を検証し、value_feature・adv_feature との混在は拒否する。完成値の指定がなければ従来の特徴入力を使う。IQN は常に特徴入力を使う。

### 外的報酬から学ぶ状態価値 V

`DefaultDQNAgent.state_value.enabled = true` で、online の Q と並べて V を 1 つ作る。既定は無効。V の出力は行動の選択、TD 目標、優先度には使わない。V 専用の target は持たない。

- Q が公開した `state_value_context`（既定は `main_feature`）を、幅 128 の全結合層と ReLU の組に 2 回通し、最後に 1 値へ射影する。`state_value.net` で観測だけを入力にすることもできる。分位点 τ に依存する特徴、V の Noisy 層、FP16 の AMP は使えない。BF16 は使える。
- Replay の最後の報酬列に、環境が返した外的報酬を保存する。エピソード終了時に、その lane に残っている行へ定数の `learner.gamma` で割り引いた収益を書き込む。n-step、内的報酬、報酬スケーラ、SAIL 項はこの列に影響しない。古い行が上書きされる長いエピソードでは、序盤の教師は一度も得られず、V は学習範囲外の推定になる。
- 学習中の Actor が作った履歴には、ε、NoisyNet、skip による探索や過去の方策が混ざる。Q を固定しても探索は残る。評価方策の価値に近づける場合は、学習の探索設定を評価に合わせる。
- 本体の既知行だけで、予測と教師の差の 2 乗に標本の重みを掛け、合計を既知行数で割る。上位記憶の行は分母にも含めない。既知行がなければ勾配は 0 で、AdamW の過去の勾配と weight decay による更新は続く。

以下のキーは `DefaultDQNAgent.learner.state_value` の下に置く。

| キー | 既定 | 使い方 |
|---|---|---|
| `learning_rate` | 1e-4 | V 専用の AdamW の学習率。0 以上で予定を指定できる。eps と weight decay は Q と共通。勾配のクリップは別々に行う |
| `feature_gradient` | stop | `stop` は特徴への勾配を切る。`merge` は Q 側（分離時は外的側）の損失へ加える。共有特徴には Q の学習率が効く |
| `loss_weight` | 1 | 逆伝播の前に V の損失へ掛ける 0 以上の値。`stop` では Adam が勾配の大きさで割るため、主にクリップの効き方が変わる |
| `reward_scale` | 1 | 割引収益に掛ける正の定数。V をこの値で割ると環境の報酬の単位に戻る |
| `truncation_mode` | exclude | `exclude` は打ち切りを除き、`terminal` はその先の報酬を 0 とする。終端と重なればどちらも教師にする |

教師の大きさが 1〜10 程度になるよう倍率を選ぶ。LunarLander は 1 局 200 点でも既定の倍率では教師が 100 の桁になり、学習に時間が掛かる可能性がある（未測定）。Q と単位をそろえるなら定数の `reward_scaler.constant_scale` と同じ値を指定する。両設定は独立している。Atari など環境で報酬を切る場合は、切ったあとの値を使う。Atari で Life を失うたびに環境が終端を返す設定では、V は Life 1 つ分の収益を学ぶ。

`exclude` は好成績の局ほど上限に届く題材では低めに、早く終わるほど高得点なら高めに偏る。`terminal` は正の報酬が続くと打ち切り付近を過小評価する。先の報酬の重みが 1% を下回るのは γ が 0.997 なら約 1,533 step、0.99 なら約 458 step 後。GridMaze の γ 0.995 では 100 step 後にも約 0.61 残る。

## 8. lifetime・同期・保存読込

### 8.1 ResourceとState

- 外側Agentが`NetworkModel`、Policy、inner Learner、scaler類、`IntrinsicRewardCoordinator`のlifetimeを所有する。inner Learnerは、Agentの基のseedと用途ごとの名前から5種類のprobe RNGを構築して所有し、購読の再設定でも保持する。
- Coordinatorは推定器、βの予定と直近値、補助学習のcredit・累計回数・lane抽選の乱数、診断値を所有する。TraceはAgentと同じ寿命でCoordinatorを参照し、推定器の写しを作るときと直接読むときの既存のロック境界を保つ。
- inner Learnerは外側の`NetworkModel`を参照し、OptimizerとReplayBuffer、学習の進みを表す`learn_step`とPERの`per_beta`を所有する。
- shared ActorはAgent所有Networkを参照し、clone Actorはprivate Networkを所有する。どちらもLearnerそのものは参照しない。
- epsilonとUQEのτの時間の値はActionPolicy、update creditとwarmup latch、policy churnのupdate単位request/probe/Qはinner Learner、snapshot intervalとlast sync stepはclone Actorが更新・所有するStateである。IQNのtau配置方式は設定であり、各forwardのtausはPolicyまたはLearnerが所有するRNGから生成する一時入力である。policy churnのfixed midpoint tausは乱数を使わず、同じupdateの最大3 forwardで共有する。
- outer Agentの共有mutexはLearner更新、shared Actor forward、clone/sync copyの境界を直列化する。

### 8.2 checkpoint

V を使うと `DefaultDQNAgent-4`（内的報酬ありは末尾に `;intrinsic`）で V と専用 optimizer も保存する。V のある保存を V 無効で読むとエラーになる。V のない保存を有効で読むと 1 回警告し、V は初期値から始める。再開時の学習率、weight decay、eps は現在の設定を使う。倍率、割引率、打ち切りの扱いを変えても検出しないので、新しい教師に合わせて学び直す。

V が有効なら分解やスケーラにかかわらず第4版が優先される。V が無効で、分解または動的な外的・内的報酬スケーラを使う構成は第3版（`DefaultDQNAgent-3`、内的報酬有効なら`;intrinsic`付き）を使う。分解の有無、`feature_gradient`、スケーラの種類を重みの読込み前に照合し、相違はERRORとする。動的スケーラの統計とreturn_stdのlane別割引和も保存する。lane数だけが違う場合は統計を引き継ぎ、割引和を0から始めて1回WARNする。V 無効で combined・定数スケーラの構成は旧形式を維持する。

以下の第1版・第2版の説明は `intrinsic.enabled=false` を基準とする。有効時は次の追加節も保存・復元する。

内的報酬が有効な DefaultDQN は、Agent の識別子に `;intrinsic` を付ける。RND の識別子と統計のモードに続けて固定 target、predictor、AdamW の状態、観測と誤差の統計、target 出力の統計、採点観測数を保存する。その後に補助学習の credit、抽選の乱数の状態、成功回数を保存する。引き継ぎ直後は rollout が空で、学習途中の位置は引き継がない。累積で保存した checkpoint は割らない式で読める。詳しい書式は [RND の保存と引き継ぎ](212_rnd_lifelong_novelty.jp.md#97-保存と引き継ぎ) を参照する。

`split`のoptimizerは通常の4役割に`primary_skip`を加え、追加optimizerのmoment・stepを保存する。4役割のcheckpointからsplitへは追加状態を初期化して一度WARNし、5役割からstop／mergeへの読込は拒否する。復元後は追加optimizerにも現在のlr・eps・betasを適用し、weight decayは0に保つ。stop／mergeの保存形式は変更しない。

V 無効で combined・定数スケーラの保存形式は、第1版の `DefaultDQNAgent` と第2版の `DefaultDQNAgent-2` で識別する。識別子はdefault_dqn_agent.cpp内の `kCheckpointFormatV1` / `kCheckpointFormatV2` に一元化し、書込・読込・診断で共有する。skip無効時は既存の第1版、skip有効時はprimaryとskipのonline／targetの4 Networkを持つ第2版を保存する。識別子以外のバイト配置は変更しない。optimizer は primary通常・primaryσ・skip通常・skipσの役割名と状態を保存する。読み込み時は保存された役割でgroupを対応付け、momentとstepを復元してから現在のoptionsを役割ごとに適用する。空のσ groupも役割を保持する。

このうち skip 無効の checkpoint は従来の header と2 Network・optimizer の形式を保持する。これを skip 有効で読むと primary とその optimizer 状態を引き継ぎ、skip を新規初期化して一度 WARN する。この分岐は基準 Run から skip 学習へ移るための現行契約である。skip 有効の checkpoint を無効の構成で読む場合は fail-fast する。Actor の継続状態と replay は保存しない。

現行`DefaultDQNAgent::Save()`はarchive header、Config文字列、NetworkModel、inner Learnerを保存する。NetworkModelは上記の有効・無効の形式に従い、inner `dqn::Learner::Save()`はOptimizerの状態と、有効時のgroup役割を保存する。`auto_load_file`はAgent構築中にこのpayloadを読み、NetworkとOptimizerへ復元する。有効な内的報酬の保存・復元はCoordinatorの`Save`・`Load`へ委ねる。

次は現行DefaultDQN checkpointへ保存・復元しない。

- ReplayBufferの内容、generation、priority、通常sample RNG、prefetch状態
- plasticity/policy churn probe RNGと、update途中のpolicy churn測定State
- Learnerの`learn_step`、update credit、ウォームアップの開始通知済みかつ終了通知待ちの状態、PERの`per_beta`などの学習進行State
- Q入力用ObservationNormalizerの統計（外的・内的の動的RewardScalerとRND専用統計は保存する）
- RunのStepCountsとmetric系列
- Actor-private snapshot、同期周期runtime、last sync step、Actor RNG

checkpoint の読み込みでは、新しい Run に Network と Optimizer を引き継ぎ、構成に応じて RND 本体、補助学習の状態、内的・外的報酬スケーラも引き継ぐ。Config文字列はarchiveから読み取ってlogへ出すが、現在のAgent Configを置換しない。Optimizer の moment と step は checkpoint から引き継ぎ、各 param group の options（lr、weight_decay、eps、betas、amsgrad）は現在の設定から生成した値で置き換える。checkpoint と異なる項目は group・対応する設定キー・保存値・設定値をRunに1回INFOへ出し、適用後の lr・weight_decay・eps は group ごとに INFO へ出す。設定キーのない betas・amsgrad はキー表記を省く。同一設定なら差分の通知は出ない。learner.enabled=false でも同じ規則を適用する。Network構成とOptimizer payloadが互換である必要がある。

`RainbowAgent`は現行コードで独自の`Save()` / `Load()`をoverrideせず、基底Agentのno-opを使う。DefaultDQNと同じcheckpoint対応があると仮定しない。

Rainbowは `head.init.*` の8項目を `ConfigReader<WeightInitConfig>` で読み、構築前に検証する。`nonlinearity` の既定は `linear` で、設定記録のキーは入れ子DTOのメンバのパスと一致する。RainbowのDueling設定は `use_dueling_net` を使う。

ActorからReplayへ渡す判断のinfo鍵は `BatchActionInfo::kKeyDecision` で共有する。skip出力・行動入力・補助情報・GetScalarの鍵と分布modeはDQN側の所有型、optimizer role・Torch archive鍵・GraphViz tagは利用するcpp内の定数が持つ。書込・読込・比較・表示・診断で同じ定義を参照し、外部の文字列値と保存順は変えない。

NetworkのSN u/vはnamed bufferなので、DefaultDQN checkpointのonline/target Networkとともに保存・復元される。`Clone()`は構築seedを再利用して同じ構造を再構築してから、parameterとbufferを完全copyする。

## 9. 可観測性・性能・エラー

固定指標の gradient noise・noisy・policy churn・replay fit は `DiagnosticDemandTable` が購読の解析・間隔・gate・要求を持つ。plasticity の3チャネルと attention の層別要求は固有構造を保つ。各群の scalar は `ReadDiagnosticScalar` を通し、既知で未成立の値を NaN、未知キーを nullopt とする。skip・Munchausen・IQN・weight norm も同じ読み出しを使う。指標と範囲の境は名前で参照し、並びは `MakeDiagnosticMetricKeys` と値の pack のコンパイル時検査で照合する。

### 9.1 metric

内的報酬の群 `56_agent_in` は `$agent intrinsic.<key> @learn` で読む。`bonus_mean`・`bonus_max`・`bonus_min` はbeta倍と選択したmask後の値、`bonus_pos_ratio` は正のlaneの割合。`bonus_share` は `Σ|bonus| / (Σ|scaled external reward| + Σ|bonus|)`（分母0はNaN）で、負のボーナスでも0〜1に収まる。`error_mean`・`error_std` は選択した方式の統計（stdは分散の平方根）、`error_step` は今回の誤差平均。`target_feature_var` は出力次元ごとの一生の母分散の平均（1件目は0）、`target_feature_max` は今回の出力の絶対値最大。`clip_ratio` は倍率上限に達した lane の比率で、clip 無効時は0。`predictor_loss` は直近の成功stepの損失を、学習しないintakeでも保持する（未学習・読込直後はNaN）。`learn_count` は実際にoptimizerが進んだ累計回数で、predictor の待ちで休止した step は数えない。無効時とlearner停止による休止中も既知キーを保ち、NaNを返す。未知キーだけnullopt。構築時にキーを固定したatomicの診断値を読むため、UI読み出しで新たなロックを取らない。 whiten の標準化では、誤差の統計の待ちが明けてから累積か EMA の統計を更新する。生の誤差を使う方式では、その方式の待ちが明けてから診断用の累積統計を更新する。どちらも統計が空なら NaN になる。

step診断の`intrinsic.error`・`intrinsic.normalized_error`・`intrinsic.bonus`は群56の集約値とは別に、評価の遷移ごとの値を保持する。

- `DQNActionInfo`はAction、Q値・quantile補助情報、必要に応じてReplay初期priority hintを運ぶ。
- `episode_start_action_uqe_margin.[i]`と`episode_start_action_q_margin.[i]`は、episode開始laneだけを対象に、action `i`の値と最良の他actionとの差をbatch内平均する。UQE版はUQE値、Q版はnetwork出力のQ系scoreを使い、TBO有効時もh空間のまま扱う。IQN+UQEでは両者が同じrisk-biased action scoreになり、full-distributionの`E[Z]`ではない。episode開始laneがないstepは`NaN`を返し、scalar出力をskipする。
- DefaultDQNは`train_actor_snapshot_interval`と`train_actor_snapshot_age`をActionInfoから公開する。定期snapshotがないActorでは両値を`NaN`とし、同期したactionのageは0になる。
- Rainbowはsnapshot診断を設定しないため、同じkeyの取得は`std::nullopt`になる。
- `BatchUpdateResult`はloss、TD error、Q統計、勾配、PER更新結果などを公開し、inner Learnerは`replaybuffer.*` keyをReplayBufferへ委譲する。

IQN探索診断は、行動選択とloss計算に既に使ったTensorを再利用する。Policy側でrisk quantile数を`K`、UQE上位2行動を`a1,a2`とすると、`iqn_policy_margin_mc_ratio`は次である。標準偏差はfloat32の不偏標準偏差を使う。

```text
s[b,a] = std_k(risk_quantiles[b,a,k]) / sqrt(K)
ratio[b] = (uqe[b,a1] - uqe[b,a2]) / (sqrt(s[b,a1]^2 + s[b,a2]^2) + 1e-6)
```

`iqn_uqe_full_q_argmax_disagreement`はUQEとfull Qのargmax不一致率、`action_full_q_margin.[i]`は`mean_b(full_q[b,i] - max_{a != i}(full_q[b,a]))`である。可視化用のfull queryがない場合、full依存値は`NaN`になる。margin ratioが成立するのは、IQNのUQE・Thompsonで行動選択に使ったtail、または非spatial Thompsonの行動選択用の全範囲から、`K >= 2`本を得た場合である。行動を決める問い合わせが点の場合は、可視化用のfull queryを併用しても`NaN`になる。不正なaction indexは有効範囲を含めてfail-fastする。診断値は1本のdetached packed TensorとしてActionInfoへ渡し、複数keyの取得ではCPU materializeを1回だけ行う。診断用forwardやtau生成は追加しない。

Learner側では`z[b,i]`をcurrent quantile、`y[b,j]`をtarget quantile、`delta=y-z`、本数を`N,M`として次を使う。

```text
current_scale[b] = std_i(z[b,i]) / sqrt(N)
target_scale[b]  = std_j(y[b,j]) / sqrt(M)
priority_ratio[b] = abs(mean_i(z[b,i]) - mean_j(y[b,j]))
                    / (sqrt(current_scale[b]^2 + target_scale[b]^2) + 1e-6)
pair_abs_td[b] = mean_ij(abs(delta[b,i,j]))
cancellation[b] = clamp(1 - abs(mean_ij(delta[b,i,j])) / (pair_abs_td[b] + 1e-6), 0, 1)
```

`iqn_current_mc_scale`、`iqn_target_mc_scale`、`iqn_priority_mc_ratio`はbatch平均である。`iqn_first_*`は優先度sourceが`fixed_initial|max_initial|actor_initial`の初回Learner priority更新行だけを平均し、`iqn_first_quantile_loss_norm`は現行sample lossを`N`で除算する。初回行がない場合は`per_sample_initial_count=0`かつ`iqn_first_*=NaN`、PER無効時も同じ初回契約とする一方、一般scale/ratioは計算する。`N < 2`または`M < 2`では該当scaleと依存ratioを`NaN`にする。TBO有効時はpriorityと同じh空間で計測する。Learner診断は既存priority readbackへ同梱し、PER無効時も固定長pack 1本で回収する。

QR / IQN共通のtail診断は、tau順のquantile列`z[0..K-1]`を値で再sortせず、`h=floor(K/2)`、偶数時のmedianを`(z[h-1]+z[h])/2`、奇数時を`z[h]`とする。奇数時の中央要素は上下tailから除外し、次のQ値単位の幅を使う。

```text
upper_std = sqrt(mean_{i=K-h..K-1}((z[i] - median)^2))
lower_std = sqrt(mean_{i=0..h-1}((median - z[i])^2))
```

Policyの`policy_upper_truncated_std`と`policy_lower_truncated_std`は最終実行actionの幅をbatch平均する。`lower_risk_full_q_argmax_disagreement`は`mean(z)`と`mean(z)-lower_std`のargmax不一致率、`quantile_crossing_ratio`は全batch・action・隣接tauにおける`z[i] > z[i+1]`の割合である。`policy_selected_crossing_depth_p90_ratio`は最終実行actionについて`d[i]=max(z[i]-z[i+1],0)`をaction内rangeで正規化し、positive crossingだけのnearest-rank p90をlaneごとに求めてbatch平均する。crossingなし、またはrangeが0のlaneは`0`とする。QRは既存`q_quantiles`、IQNはfixedな`full_q_quantiles`だけを使う。5値はper-action幅、detached full quantile alias、global診断を共有payloadに保持し、最初のscalar参照時に最終actionをgatherして1本だけCPU materializeする。percentile sortもこの初回参照時だけ行う。強制行動を指定した場合も、Actor が確定した行動をこの参照で使う。

Learnerの`upper_tail_priority_spearman`は、経験actionのcurrent quantileから得たsample単位`upper_std`と、clip後かつ`per.alpha`適用前のraw PER priorityの平均順位Spearman相関である。QRはquantile index順、IQNは`current_taus`の昇順permutationをquantileにも適用する。tail値はPER有効時だけ既存priority readbackの末尾へ同梱し、pack先頭、clip件数、Replay更新順序、新しいwait境界なしという契約を維持する。PER無効、batch sizeが2未満、どちらかの順位列が定数、または`K < 2`では`NaN`とする。Policy側も必要なfull distributionがない場合と`K < 2`は`NaN`である。crossing深度p90はrangeで正規化した無次元量だが、TBO有効時は他のtail診断と同じくh空間内で算出し、real-spaceへ逆変換しない。すべてfloat32で学習graphからdetachする。

現在のsnapshot metricは[metrics_scalar.txt](../../apps/runner/config/metrics_scalar.txt)の`metrics.scalar.@full`へ登録し、baselineには含めない。Event、step軸、targetの一般contractは[可観測性](140_observability.jp.md)を参照する。

### 9.2 性能

- 主要境界はActor forward、Replay sampleとH2D、online/target forward、loss、backward、optimizer、PER priority readbackである。
- shared Actorは追加Networkを持たないがLearnerのunique lockと競合する。clone Actorは追加memoryと同期copyを使う代わりにforwardを分離する。
- PipelineTrainRunnerとReplay prefetchは異なる1-deep overlapである。Runner、Replay、H2D、GPU学習のどこが隠れたかをprofileで分けて確認する。
- AMP/BF16、fused optimizer、prefetchはdevice対応と再現性を含めて同じ設定・seedで比較する。
- IQNはfusion以降とHeadの中間Tensorがtaus数Kに比例する。Policy用KとLearner用N/Mを分けてprofileし、追加の`E[Z]` forwardは行わない。

### 9.3 エラー境界

- shared ActorのdeviceがAgent deviceと異なる場合は、cloneを有効にするか同じdeviceを指定する。
- Action数、Observation shape、sample tensorのshape・dtype・deviceをAgent、Actor、Learner境界で検証する。
- `actor_approx`のhintは`float32[B,5]`を要求し、schema違反はfail-fastする。全列をfinite検証し、nonfiniteはDebug buildでfail-fastし、`NDEBUG` buildではmax初期化へfallbackする。
- 未知Policy、無効なPER mode、非finiteまたは範囲外設定、互換性のないcheckpointは処理を継続しない。
- DefaultDQNは未知`quantile_mode`、QRのquantile数不正、IQNのtau数・配置方式の不正、IQN+UQE/spatial Thompsonで使うtau下限の非有限値・範囲外を構築時に拒否する。DefaultDQNとRainbowは、`quantile_mode` にかかわらず、`learner.quantile_huber_kappa` が有限かつ正であることを構築時に検証する。
- Rainbowは`use_qr=true`のとき`num_quantiles>1`を要求し、不正な件数を通常Qへ読み替えない。
- Normalizeの `running.post_process_type` は0〜3を要求する。Perceptionの構築時に検証する。
- `model.soft_update_tau`は構成によらず全active値の有限性と`[0, 1]`を検証する。online/targetのどちらかにSNがあり、soft update構成（`model.hard_update_interval<=0`）の場合は、rootがconstantで値が1の例外を除き、全active端点の上限を0.1とする。hard updateではτを更新に使用しないが、profile宣言そのものは検証する。

既知事項として、Actorの正規化はAgent mutexの外で行う一方、Normalizeの統計は `DefaultDQNAgent::UpdateFromBatch` のunique lock内で更新する。現在の出荷設定は `perception.block.[norm].mode=none` であり、統計を更新しない。

### 9.4 可塑性メトリクス

DQNは2チャネルを持つ。actualはonline/targetのTD計算で使ったtrain-mode/autocast forwardから`main_feature`等の指定branchを捕捉し、target更新前の特徴を同じ`BatchUpdateResult`へ載せる。probeはReplayBufferの一様・非復元sampleを既存obs正規化へ通し、NoGrad・eval mode・learnerと同じautocastで`ForwardOnlineUpTo`を実行してAgent最新値として公開する。

online actual、target actual、probeの有効化とcapture cadenceは、各plasticity scalar購読行の最小intervalで独立に決まる。さらに行ごとのintervalをObserverと同じbucket規則で評価し、そのlearn stepで発火する指標の和集合だけを計算する。このためdormant等のcadenceを維持したままsrank系だけを粗くでき、srank系が不要なstepではSVDを実行しない。同じstepのδ=0.01 / 0.05 / 0.20は1回のSVDを共有する。`final_feature_branch_key`は購読時だけ必須・branch存在検証し、購読ゼロでも設定値は構築時に読んで局所の値域を検証する。capture/sample/statsは行わない。baseline設定は`main_feature`を指定するが、DTOは未指定を空文字で保持し、設定不在を暗黙に補完しない。既知だがそのlearn stepで未計測のkeyは`NaN`、未知keyは`nullopt`である。probeは非capture stepやsample不足時に前回値を再利用しない。probeの件数は`learner.plasticity.probe.batch_size`で指定し、常に1以上を要求する。コードの既定値は512、出荷設定`@baseline`では4096である。チャネル別の読み方は[Run分析ユーザーガイド4.7節](030_user_guide_analysis.jp.md#47-可塑性メトリクスを読む)を参照する。

parameter側は、online networkを`final_feature_branch_key`の依存閉包でfeature/readoutへ分け、生weight norm 2値、SN適用後の実効weight norm 2値、各群の最大sigma 2値を持つ。activation captureとは独立した購読cadenceでupdate適用前に測定し、online/targetのSN validity sentinelとともに固定長8要素packとして同じ`BatchUpdateResult`へ載せる。6公開値のいずれかを初めて読むときだけpack全体をCPUへ移し、同じevent内でcacheする。sentinelが異常を示した場合だけNetworkを再walkし、online/targetと完全layer名を含めてfail-fastする。SN layerがない群のsigmaは`NaN`、実効normは生normと同じである。購読が無ければparameter列挙もD2Hも行わない。

### 9.5 Policy churnメトリクス

DefaultDQNは、ReplayBufferの一様・非復元probe上で1 learner updateによるonline expected Qとgreedy actionの変化を測り、target update後のonline/target差と合わせて`35_agent_churn`へ7 scalarを公開する。測定本体は共通`dqn::Learner`に置くが、config、購読、baseline公開はDefaultDQNだけであり、Rainbow、ImageClsは現行対象外である。NoisyNetを持つDefaultDQNでも、before / after / target を既定の μ-only として同じ条件で比較する。

測定順は次に固定する。

1. Q由来keyがその`learn_step`で発火した場合だけ、caller-owned `policy_churn_probe` RNGで完全なprobe batchを1回取得し、既存Observation正規化を適用する。件数は`learner.policy_churn.probe.batch_size`で指定する（既定1024）。
2. 通常学習のforward、backward、grad clipを完了する。
3. 実際のoptimizer step直前に`online-before`、直後に`online-after`を取得する。
4. 通常のhard copyまたはsoft updateを実行する。
5. target系keyが必要なら`target-after`を取得し、固定長7要素float32 CPU packを`BatchUpdateResult`へ確定する。

churn forwardは`NoGrad`、eval mode、autocast明示無効のFP32で行い、外側LearnerがBF16/FP16でも精度契約を変えない。TD/QRはNetworkの`q`を使う。IQNは`learner.policy_churn.iqn.num_taus`本の`(i+0.5)/K`をprobe batchへ展開し、同一Tensorをbefore/after/targetで共有して得た`q`をexpected Qとする。TBOの逆変換は行わずNetwork出力空間で差を取る。

online 4指標はaction churn率、全状態・行動のabsolute Q差平均、行動ごとの状態平均signed Q差の最大/最小である。target 2指標はtarget update後のgreedy不一致率とabsolute Q差平均である。`target_sync_age`はhard update後の`learn_step % hard_update_interval`、soft updateでは`NaN`とする。hard sync stepではonline/target指標が厳密に0となる。

購読はtrain scopeの`@learn $learn_step $update_result`だけを解釈し、keyごとの`IntervalGate`で発火を決める。online群はbefore+after、target群はafter+target、ageだけならsample/forwardなしとし、複合購読ではprobeとafterを共有する。購読ゼロではsample、forward、集計、payloadを作らない。完全なprobe batchを取得できない場合は縮小せずQ由来6値を`NaN`にする。7 keyは常に既知として扱い、未発火・未成立は`NaN`、未知keyだけを`nullopt`にする。

baselineは7行ともinterval 503である。hard update intervalを`C`、metrics intervalを`I`としたとき`C / gcd(C, I) == 1`なら、観測位相が`target_sync_age=0`へ固定されるため、intervalごとに1回だけWARNする。位相数2以上とsoft updateは許容し、警告しない。

### 9.6 Replay当てはまり診断

`metrics.scalar.@replay_fit`を明示選択すると、`46_agent_replay_fit`の13指標を既定503 learner updatesごとに観測する。既定のprofileには含めない。各行のIntervalGateで当該更新の要求を合成し、母数だけ、片群だけ、TDだけ、損失だけ、実PERだけの要求を分ける。PER無効時の実PER平均と選択比はNaNで、それらだけの要求では群も評価しない。

測定位置は既存plasticity/policy churn probeの後、`UpdateFromSamples`の前である。両Networkをeval・NoGrad・FP32で評価し、modeを例外時も復元する。学習capture・正規化統計・optimizer・PER更新へ触れない。IQNは固定midpointを使い、hard UQEのtail/point選択はPolicy所有のrisk Stateに従う。Policyの診断指定は内部autocast、補助full query、方策診断も制御する。

target組立は`MakeTarget`、サンプル別誤差は`ComputeElementError`を学習と共有する。IQNのtau生成関数は従来の生成位置で呼び、通常のRNG消費順序を保持する。診断のbatch次元は入力shapeから決める。TDは符号付き残差の絶対値、損失は方式別のIS適用前の値を使い、TD clipはTD系損失だけに適用する。QR/IQNのsum/mean・kappa規約は学習と同じである。

各群の件数は`learner.replay_fit.probe.batch_size=1024`、IQNの固定分位点数は`learner.replay_fit.iqn.num_taus=32`で、どちらも正整数。結果は更新ごとの`BatchUpdateResult`に保存し、未購読・非測定回・件数不足・ゼロ分母はNaN、未知keyだけnulloptを返す。uniform TDは母数加重平均、比は平均同士の比である。空群は加重和へ寄与せず、非空の不足群は全体平均をNaNにする。

学習有効時に解決済みtarget PolicyがThompsonSamplingであれば、購読設定時にfail-fastする。学習無効時は測定しない。採用理由と完全な指標表は[ADR 0039](../adr/0039-replay-fit-sampling-history-groups-not-holdout.md)と[RFD0073](../memo/done/0073_replay_fit_metrics_10rfd.md)を参照する。

### 9.7 Noisy 診断

`metrics.scalar.@noisy` の `47_agent_noisy` は feature/readout×weight/bias の σ mean-abs / L2 ratio 8統計と、`noisy_q_abs_diff`、`noisy_action_disagreement_ratio`、`noisy_action_entropy` の3 probe 指標を更新前に測る。既定の購読間隔は503更新。対象のない feature 統計は正常な NaN であり、ratio の分母は対応する μ のみを使う。既知キーの未測定・不足・対象なしは NaN、未知キーだけ nullopt。

probe は `learner.noisy_probe.probe.batch_size=128`、`num_draws=32`、`iqn.num_taus=32` が既定。専用 RNG で一様非復元抽選した B 状態を FP32・eval・NoGrad、IQN は固定 midpoint τ で評価する。平均側は既定Forwardでμ-onlyを1回、sample側は専用の準備済み実行でsample/call/batchをR回評価する。反復内は全状態で ε 共有、反復間は独立。3指標の推論を共用し、Q差の絶対値平均、argmax 不一致率、状態毎の行動頻度 entropy の平均（nats）を逐次集計する。

統計だけの購読では probe を実行しない。probe は専用箱・時計・RNG と mode/精度 guard を使い、通常更新の ε・RNG・SN 等の永続 buffer を変えない。既存 probe は既定の μ-only、actual 指標は通常 forward の実際の出力を使う。追加の μ-only Q 統計は公開しない。

### 9.8 勾配ノイズスケール

TD / QR / IQN は autocast 内で計算した長さ B の重み付き要素損失と、その平均である既存の loss を `Optimize(primary_loss, weighted_element_loss, skip_loss)` へ渡す。測定は zero_grad 前に、同じグラフから k 個の小バッチの勾配を autograd::grad（retain_graph、allow_unused、create_graph=false）で取得する。forward・乱数抽選は増やさず、学習の .grad・optimizer state を変更しない。共通計算部は nn_util、購読と EMA State は Learner が所有する。単一損失・AdamW の用途に限定する。 skip有効でもGNSが使うのはQのweighted_element_lossだけであり、skip_lossは測定に含めない。

小バッチ勾配の二乗平均 s と平均勾配の二乗 b から、信号 `(k*b-s)/(k-1)`、分散 `(s-b)*B/(k-1)` を推定する。Adam 版は更新前の exp_avg_sq と step、所属 group の beta2、learner.adam_eps による固定前処理 `1/(sqrt(v_hat)+eps)` で測る。今回得た勾配だけで使用判定し、全小バッチ未使用は除外、一部未使用は0寄与とする。使用parameterのstate不足はその群とallだけを未成立にする。feature依存閉包・readoutの分類はweight normと共通だが、使用されたNoisy sigmaも計測対象に含む。

train scope の @learn / $update_result 購読をkey別IntervalGateで判定し、加算前learn_stepの発火点の和集合で1回測る。購読された版・群は測定点を共有し、成立した信号・分散のEMA対を1回更新する。有限の負の信号も取り込み、EMA信号が非正ならscale・ratioをNaNとする。未成立回はEMAを更新せず公開値を前回値で埋めない。空群はraw・scaleともNaNで、allへの寄与は0。各keyは自身の発火時だけ公開し、既知の未購読・未発火・未成立はNaN、未知だけnulloptとする。EMAはcheckpointに保存しない。

公開は49_agent_gradnoiseの15指標で、metrics.scalar.@gradnoise（全行interval 503）で明示購読する。`learner.grad_noise.num_micro_batches`の既定8はBを割り切る2以上、`learner.grad_noise.ema_alpha`の既定0.05は有限の(0,1]。`learner.grad_noise.num_micro_batches`が2以上であることと`learner.grad_noise.ema_alpha`の値域は購読がなくても構築時に検証する。Bを割り切る条件は購読時に検証し、FP16は学習前にfail-fastする。FP32 / BF16は対象で、BF16の丸めを測定に含める。群別購読時だけfinal_feature_branch_keyを検証する。異なるintervalは許容し起動時1回WARNする。共有Noisy epsilonに条件付けた値であり、BatchNorm等のサンプル間結合では独立抽出の解釈を保証しない。

### 9.9 Attention エントロピー診断

各 sample の有効な token の数を n とし、空きの key を除いた分布のエントロピーを ln n で割る。n が 2 未満の sample と空き位置の query を除き、残った query を head・sample をまたいで等しい重みで平均する。残らなければ NaN になる。マスクが無ければ n は系列長になる。

DefaultDQNのTD/QR/IQN共通Learnerは、`attention_entropy.[n]`の`@learn $update_result`購読行から発火更新の和集合を求め、パラメータ更新前だけ測定する。`learner.attention_entropy.probe.batch_size`は既定256・1以上必須。Learner が所有する専用 RNG（named seed `attention_entropy_probe`）でReplayBufferから一様・非復元抽出し、不足時はその更新を未測定とする。正規化は適用のみで、eval・NoGrad・Learnerと同じautocastの既定Contextで`learner.final_feature_branch_key`まで部分forwardする。IQNのtausは不要であり、学習用RNG・PER統計・正規化統計・network bufferを変更しない。実行modeは例外時も復元する。

captureへ`TransformerEncoder/attention_entropy/`を要求し、実行順の各moduleの層数長Tensorを連結して全層まとめて1回CPUへ転送する。0始まりの通し番号で`BatchUpdateResult`へ格納し、再平均・再正規化しない。測らない更新とsample不足は`GetScalar`でNaNとなり、前回値は持ち越さない。非整数・負の番号は購読時、層数以上は最初の測定で鍵・層数・許容範囲・記入済み鍵ごとの層数を添えてfail-fastする。Transformer無しの閉包はcaptureの接頭辞未達で止まる。購読ゼロでは抽出・追加forward・エントロピー計算を行わない。

値は1つの層のhead・query・sampleの平均を`ln n`で正規化した0〜1の指標で、1が一様、0が1トークンへの集中である。層平均の集中度の推移と成績の時期を読むためのもので、一部headの集中の有無や成績低下との因果関係は判定しない。`metrics.scalar.@attention`（baseline外）は`48_agent_attention`へ4層分をinterval503で公開する。検証手順は[RFD0093検証](../../src/core/base/testdata/rfd0093/README.md)を参照する。

### 9.10 価値の分解

`intrinsic.value_mode=decomposed`のHead、結合、2成分の目標値・損失・PER、merge/split、内的スケーラ、Actor診断とTraceの契約は[214 価値の分解](214_value_decomposition.jp.md)を正本とする。`metrics.scalar.@value_decomposition`の任意の群`77_agent_value`は、Head別のloss・Q・勾配norm、内的Qの割合とスケーラ倍率、学習Actorのlane平均、eval/eval_targetのsession累積を公開する。既定の購読には含めない。

### 9.11 Q ネットの更新量

`metrics.scalar.@q_update` は両 Agent の任意購読（間隔 503）。`@learn $learn_step $update_result` で加算前の学習ステップを使う。`q_param_update_norm` は最初の更新前から全更新後までの online Q パラメータの差の L2 ノルム、`q_param_update_ratio` はそれを更新前の L2 ノルムで割った値。共有部と NoisyNet の σ は一度ずつ数え、target、skip 専用ネット、RND は除く。PER 無効時も使える。

分母 0 なら比だけが NaN。未購読・間隔外の指標、学習休止時や更新前後のパラメータが非有限の場合は NaN。両方不要なら保存も差分計算も行わない。

## 10. テストと拡張時の確認事項

`[rfd0232]` と `[q_update]` で両 Agent の設定と更新量を確認する。購読間隔を変えても学習結果と次の抽選が変わらないことを検査する。

報酬スケーラの出力と clip の統計は [RFD0211 の検証資材](../../src/core/base/testdata/rfd0211/README.md)で確かめる。

[RFD0182の検証資材](../../src/core/base/testdata/rfd0182/README.md)で、ファイル分割の前後で定義とテストの本体が一致することと、Runnerの学習結果が一致することを確認する。

価値の分解と報酬スケーラを変えるときは、[RFD0121検証資材](../../src/core/base/testdata/rfd0121/README.md)の数値検査、checkpoint判定表、既定5構成の前後比較とAtari性能測定を確認する。

構築・設定読み込み・内的報酬・診断の責務を変えるときは、[RFD0128検証資材](../../src/core/base/testdata/rfd0128/README.md)の34構成の前後比較、旧checkpointの継続、Releaseの速度、指標の並びの破壊検査を確認する。

TD・QR・IQN の更新の進行、Munchausen の評価、Bellmanターゲットの組み立てを変えるときは、[RFD0125 検証資材](../../src/core/base/testdata/rfd0125/README.md)の基準保存、31 組と BF16 の前後比較、target の式の数値検査、Release の性能比較を確認する。

内的報酬の倍率・補助学習・保存と引き継ぎ・無効時の同一性・設定群・smoke は [RFD0116 検証資材](../../src/core/base/testdata/rfd0116/README.md)を参照する。性能測定は他の Run と競合しない条件で別途行う。

Actorのskip側のNN実行設定、既定7構成の完全一致、4 env×既定/skipの全キー比較とqbertの評価による切り分けは[RFD0106検証資材](../../src/core/base/testdata/rfd0106/README.md)を参照する。

- [RFD0104検証資材](../../src/core/base/testdata/rfd0104/README.md): Actorの幅、補助学習の窓、既定6構成の等価性、ステージ0・ステージ1の実行と集計。

skipの更新方式・重み・session指標・構造の群を変えるときは[RFD0103検証資材](../../src/core/base/testdata/rfd0103/README.md)の数値、checkpoint、設定・Run比較を確認する。

RFD0101の比較・実Run手順は[RFD0101検証資材](../../src/core/base/testdata/rfd0101/README.md)を参照する。

TempoRL の window・Actor・learner・checkpoint・指標を変える場合は、[RFD0098検証資材](../../src/core/base/testdata/rfd0098/README.md) の契約テスト、4環境の無効時等価性、smoke、Atari性能比較を実行する。長時間学習の合否は短い検証とは分けて記録する。

主なDQN testはDQNの各役割と具象Agentの `dqn_*_test.cpp`と[dqn_test.cpp](../../src/algo/dqn/src/dqn_test.cpp)に置く。探索ラダーは[dqn_actor_test.cpp](../../src/algo/dqn/src/dqn_actor_test.cpp)で検証する。DQNの検証には[intrinsic_test.cpp](../../src/core/base/src/intrinsic_test.cpp)、[tensor_store_test.cpp](../../src/core/base/src/tensor_store_test.cpp)も使う。Replay共通testは[replay_buffer_test.cpp](../../src/core/base/src/replay_buffer_test.cpp)に置く。

DQN系Agentを追加・変更する場合は、少なくとも次を確認する。

1. 外側Agent、共通DQN component、ReplayBufferのどのlayerへ責務を置くかを明示する。
2. outer Agentが`CreateLearner()`で自身を返す場合、mutex取得と前後処理をinner Learner呼出しの外側へ保つ。
3. Actorカタログ項目ごとのPolicy、source Network、shared/clone、`Sync()`契約をtestする。
4. TD/QR/IQN、Dueling、Double DQN、N-step、PERの有効・無効組合せをConfigとshapeの両方で検証する。IQNはN≠M、N=1、入力Observation非汚染も確認する。
5. PER更新にはsample時のgeneration-aware `item_keys`を使い、物理indexを代用しない。
6. `actor_approx` schemaをDQN layerに閉じ、共通ReplayBufferへQ値の意味を持ち込まない。
7. 保存対象と非保存Stateを列挙し、互換checkpointと非互換checkpointの結果をtestする。
8. 追加metricのsource、step軸、未対応Agentでの`nullopt`または`NaN`条件を定義する。
9. policy churnを変更する場合は、zero update、online差分、hard/soft target、FP32 autocast境界、IQN fixed taus、購読ゲート、caller-owned probe RNGの非干渉を確認する。
10. 勾配ノイズ計測を変更する場合は、`Optimize`の第2引数の平均とlossの一致、推定式、群別の成立条件、購読の和集合と共有EMA、決定論環境のON/OFF非干渉を確認する。本線BF16 smoke・実時間/追加メモリ・値の未成立率を含む手順は [RFD0092検証資材](../../src/core/base/testdata/rfd0092/README.md) を参照する。

11. attention診断を変更する場合は、購読の和集合・更新前の層平均・captureの位置順・未測定NaN・RNG/統計/buffer/modeの非干渉を確認する。両smokeとGPU/性能受入の手順は [RFD0093検証資材](../../src/core/base/testdata/rfd0093/README.md) を参照する。

## 11. 関連文書

### 11.1 設計文書

- [フレームワーク全体概要](010_framework_overview.jp.md)
- [実行基盤と設定](100_runtime_and_configuration.jp.md)
- [Agentと学習](110_agents_and_learning.jp.md)
- [ニューラルネットワーク](130_neural_networks.jp.md)
- [可観測性](140_observability.jp.md)
- [ReplayBuffer](150_replay_buffer.jp.md)
- [アプリケーションとツール](160_applications_and_tools.jp.md)
- [Agent実装の所有権ガイドライン](../ownership_guideline.md)

### 11.2 ADR

- [DefaultDQN の TBO 公開範囲 ADR](../adr/0001-default-dqn-tbo-scope.md)（§2.1.10・§7.1）
- [Actor 初期優先度の近似 ADR](../adr/0010-actor-priority-mean-q-approx.md)（§2.5）
- [Replay 初期優先度ヒントの分担 ADR](../adr/0012-replay-initial-priority-hint-completion.md)（§2.5）
- [Actor Network の所有 ADR](../adr/0013-actor-network-resource-policy.md)（§6.1・§8.1）
- [IQN の bind 積 DAG ADR](../adr/0018-iqn-via-bind-product-dag.md)（§2.1.4）
- [IQN+UQE の action score ADR](../adr/0019-iqn-uqe-score-without-extra-forward.md)（§2.4・§2.5）
- [可塑性メトリクスのチャネル ADR](../adr/0031-plasticity-metrics-out-of-band-partial-forward.md)（§9.4）
- [Spectral Normalization ADR](../adr/0032-spectral-norm-self-impl-buffer-semantics.md)（§8.2・§9.3）
- [Policy churn の測定 ADR](../adr/0033-policy-churn-fixed-probe-and-target-lag.md)（§9.5）
- [Munchausen ターゲットの計算 ADR](../adr/0035-munchausen-target-learner-local-real-space.md)（§2.1.7・§6.3）
- [Munchausen 用の Actor Q ヒント ADR](../adr/0036-actor-q-hint-three-columns-munchausen.md)（§2.5・§9.3）
- [名前付き Actor カタログ ADR](../adr/0038-actor-config-catalog-without-runmode.md)（§2.4・§6.1・§6.4）
- [Replay 当てはまり診断 ADR](../adr/0039-replay-fit-sampling-history-groups-not-holdout.md)（§9.6）
- [NoisyNet の実行状態と設定キー ADR](../adr/0048-noisynet-epsilon-in-caller-execution-state-and-nn-forward-key.md)（§7.3）
- [checkpoint 読込時の optimizer 設定 ADR](../adr/0053-checkpoint-load-applies-current-config-to-optimizer-options.md)（§8.2）
- [勾配ノイズスケールの測定 ADR](../adr/0054-gradient-noise-scale-in-band-microbatch-split-includes-bf16.md)（§9.8）
- [step trace の近似優先度 ADR](../adr/0058-approx-priority-column-computed-by-agent-step-diagnostics.md)（§6.2）
- [補助 Network と target の用途 ADR](../adr/0062-networkmodel-holds-auxiliary-network-fed-by-primary-outputs-with-target-used-only-for-acting.md)（§6.5・§8.2）
- [Replay の可変長ウィンドウ ADR](../adr/0063-replay-slot-keeps-per-step-reward-and-end-and-samples-variable-windows.md)（§6.5）
- [ProfiledValue の定数記法 ADR](../adr/0064-profiledvalue-bare-scalar-reads-as-value-field.md)（§2.4）
- [時間で変わる割引率 ADR](../adr/0065-scheduled-gamma-recomputes-return-at-sample.md)（§2.5）
- [Actor Q ヒントの 5 列 ADR](../adr/0075-actor-q-hint-five-columns-carry-per-head-values.md)（§2.5・§9.3）

### 11.3 参考論文

年月は、DQNは掲載月、それ以外はarXiv初稿の公開月を示す。

- [DQN, 2015/02] Mnih et al. "Human-level control through deep reinforcement learning." Nature 518, 529–533. [論文][paper-dqn]
- [Double DQN, 2015/09] van Hasselt, Guez, Silver. "Deep Reinforcement Learning with Double Q-learning." AAAI 2016. [論文][paper-double-dqn]
- [PER, 2015/11] Schaul et al. "Prioritized Experience Replay." ICLR 2016. [論文][paper-per]
- [Dueling, 2015/11] Wang et al. "Dueling Network Architectures for Deep Reinforcement Learning." ICML 2016. [論文][paper-dueling]
- [NoisyNet, 2017/06] Fortunato et al. "Noisy Networks for Exploration." ICLR 2018. [論文][paper-noisy]
- [Thompson Sampling, 2017/07] Russo, Van Roy, Kazerouni, Osband, Wen. "A Tutorial on Thompson Sampling." Foundations and Trends in Machine Learning 11(1), 1–96, 2018. [解説論文][paper-thompson]
- [Rainbow, 2017/10] Hessel et al. "Rainbow: Combining Improvements in Deep Reinforcement Learning." AAAI 2018. [論文][paper-rainbow]
- [QR-DQN, 2017/10] Dabney, Rowland, Bellemare, Munos. "Distributional Reinforcement Learning with Quantile Regression." AAAI 2018. [論文][paper-qr]
- [Ape-X, 2018/03] Horgan et al. "Distributed Prioritized Experience Replay." ICLR 2018. [論文][paper-apex]
- [IQN, 2018/06] Dabney, Ostrovski, Silver, Munos. "Implicit Quantile Networks for Distributional Reinforcement Learning." ICML 2018. [論文][paper-iqn]
- [TBO, 2018/05] Pohlen et al. "Observe and Look Further: Achieving Consistent Performance on Atari." arXiv:1805.11593. [論文][paper-tbo]
- [RND, 2018/10] Burda, Edwards, Storkey, Klimov. "Exploration by Random Network Distillation." arXiv:1810.12894. [論文][paper-rnd]
- [Munchausen, 2020/07] Vieillard, Pietquin, Geist. "Munchausen Reinforcement Learning." NeurIPS 2020. [論文][paper-munchausen]
- [TempoRL, 2021/06] Biedenkapp, Rajan, Hutter, Lindauer. "TempoRL: Learning When to Act." ICML 2021. [論文][paper-temporl]

[paper-dqn]: https://doi.org/10.1038/nature14236
[paper-double-dqn]: https://arxiv.org/abs/1509.06461
[paper-per]: https://arxiv.org/abs/1511.05952
[paper-dueling]: https://arxiv.org/abs/1511.06581
[paper-noisy]: https://arxiv.org/abs/1706.10295
[paper-thompson]: https://arxiv.org/abs/1707.02038
[paper-rainbow]: https://arxiv.org/abs/1710.02298
[paper-qr]: https://arxiv.org/abs/1710.10044
[paper-apex]: https://arxiv.org/abs/1803.00933
[paper-iqn]: https://arxiv.org/abs/1806.06923
[paper-tbo]: https://arxiv.org/abs/1805.11593
[paper-rnd]: https://arxiv.org/abs/1810.12894
[paper-munchausen]: https://arxiv.org/abs/2007.14430
[paper-temporl]: https://arxiv.org/abs/2106.05262
