# anet-lab

anet-lab は libtorch を基盤とした強化学習実験プロジェクトです。
この文書は、実装仕様ではなく、プロジェクト内で使う強化学習ドメイン用語の意味を揃えるための用語集です。

## Language

### DQN・価値表現

**DQN系エージェント**:
行動価値を推定する Q ネットワークを中心に学習する Agent 群。DefaultDQN、QR-DQN、Rainbow のような DQN 派生手法を指す。
_Avoid_: Q Agent, value agent

**Train Actor network snapshot**:
`clone_model` が真の `DefaultDQNAgent` の Train Actor が行動選択に使う、Learner の online network の parameter と buffer の時点コピーで、ActionPolicy・ObservationNormalizer・乱数状態は含まない。`actor.[train].sync_interval` を宣言すると定期的に取り直す。
_Avoid_: policy snapshot, frozen policy, 方策固定

**価値ストリーム**:
Dueling DQN 系の Q ネットワークで、Q を合成する部品 V を推定するための特徴表現と最終射影の流れ。この V は Q の一部で、別に学ぶ「状態価値」とは違う。
_Avoid_: V branch, value branch

**アドバンテージストリーム**:
Dueling DQN 系の Q ネットワークで、行動ごとの優位性 A を推定するための特徴表現と最終射影の流れ。
_Avoid_: A branch, advantage branch

**価値の分解**:
Q を、環境の報酬（外的報酬）で学ぶ出力と、新しさなどの探索用の報酬（内的報酬）で学ぶ出力の和で表し、それぞれを別の報酬で学ぶ構成。行動には、内的の側に重みを掛けて合わせた値を使う。
_Avoid_: 価値ストリームの分離（Dueling の語と紛れる）, Q の分割

**intake**:
学習側の Agent が、全 lane ぶんの経験を 1 回受け取ること。Replay へ入れる前の受け取りで、lane の数だけ exp step が進む。
_Avoid_: 取り込み（wiki の取り込みと紛れる）

**rollout**:
学ぶ前にためる、続いた intake のまとまり。長さは intake の数で数える。
_Avoid_: エピソード（Env の区切りと紛れる）, 軌跡

**Bellmanターゲット**:
報酬と次状態のブートストラップ価値から作る、現在の Q 値が近づくべき教師値。
_Avoid_: target Q, TD target

**target return**:
実報酬の N-step 割引和で、bootstrap 価値は含まない。γ が定数の成分では ReplayBuffer へ投入時に保存した値を使い、γ が schedule の成分では抽選時に保存済みの 1 step ごとの報酬から求める。
_Avoid_: n-step reward, stored return

**報酬の成分**:
ReplayBuffer が 1 step ごとに別々に記録する報酬の並びの 1 本。成分ごとに target return を持ち、成分の意味は利用側が決める。
_Avoid_: 報酬チャネル, サブ報酬

**割引収益**:
ある step からエピソードの終わりまでの報酬の割引和で、bootstrap 価値を含まない。target return を、エピソードの終わりまで延ばした値に当たる。
_Avoid_: モンテカルロ収益, return-to-go

**状態価値**:
ある状態から先の割引収益の期待値で、行動によらず状態だけで決まる値。単に状態価値と書くときは、Q と別に実際の報酬から学ぶ V を指し、行動価値の最大などで代えた値は「Q から求めた状態価値」と書き分ける。
_Avoid_: V_s（Q から求めた値の意味で）, MC value, episode value

**上位エピソード記憶**:
報酬の和が上位のエピソードから写した遷移を、ReplayBuffer の上書きとは別に持ち続ける器。今のエピソードで見た観測を覚えて新しさを出す、NGU のエピソード内の記憶とは別のものである。
_Avoid_: エピソード記憶, SIL バッファ

**下限の損失**:
実際に得た割引収益が Q を上回るときだけ、Q を割引収益へ引き上げる損失。Q が割引収益以上なら 0 になる。
_Avoid_: SIL 損失, 下限ロス

**margin 損失**:
上位エピソード記憶の行動の Q を、ほかのどの行動の Q より決まった幅以上高くする損失で、history margin とは別のものである。差が幅に届いていれば 0 になる。
_Avoid_: 幅つき損, 模倣損失

**SAIL項**:
Bellmanターゲットの報酬側へ加える補正項で、割引収益と取った行動の Q の大きいほうから、その状態の基準の値（ふつうは Q の最大）を引いた差を、決めた範囲に切って作り、減点の部分（取った行動の Q が基準の値より低いぶん）と、自己模倣の部分（割引収益が取った行動の Q を上回るぶん）の和に分けられる。上位エピソード記憶から来た行だけに加える形と、通常の損失を掛ける行の全部に加える形がある。
_Avoid_: SAIL の足す値, SAIL 報酬（報酬そのものではない）

**Q空間**:
学習器が Q 値として扱う値の表現空間。TBO 有効時は圧縮済みの h 空間を、TBO 無効時は実空間を指す。
_Avoid_: value scale, output scale

**実空間Q値**:
環境報酬のスケールで解釈できる未変換の Q 値。TBO 有効時は h 空間 Q 値を逆変換して得る。
_Avoid_: raw Q, untransformed Q

**h空間Q値**:
Transformed Bellman Operator の変換関数 h によって圧縮された Q 値。TBO 有効時にネットワークが直接出力し、損失計算で扱う値。
_Avoid_: transformed Q, compressed Q

**報酬スケーラ**:
ReplayBuffer に保存される報酬のスケールを調整する構成要素。TBO とは別に、報酬そのものの大きさを変える。
_Avoid_: reward normalizer, reward transform

**Transformed Bellman Operator**:
Bellman ターゲットを可逆な変換関数 h で圧縮し、大きな Q 値に対する学習を安定させる手法。anet-lab では TBO と略す。
_Avoid_: value transform, Bellman transform

**Munchausen項**:
実行行動の scaled log-policy を clip し、Bellmanターゲットの報酬側へ加える補正項。N-step target return では先頭遷移に一度だけ加え、終端マスクの対象にはしない。
_Avoid_: log-policy bonus（soft価値側の τ·ln π と区別できない）, entropy bonus（soft価値ブートストラップの項と混同）, Munchausen reward（報酬そのものではない）

**soft価値ブートストラップ**:
次状態の bootstrap 価値を hard argmax ではなく、方策で重み付けした entropy 正則化付きの継続価値として求める方式。
_Avoid_: soft Q（価値関数の名前と紛れる）, max-entropy target（手法一般の総称）, softmax bootstrap（方策そのものと混同）

**方策温度**:
Munchausen RL の方策分布の軟らかさを制御する温度。IQN の taus や network 更新率など、他の tau 系パラメータとは別概念である。
_Avoid_: tau（多義）, τ（無修飾）, 温度（何の温度か不明）

**楽観ターゲット**:
次状態の bootstrap 方策を、期待値ではなく分布の上側を見る risk-biased スコアで決める target 計算。Munchausen OFF では hard argmax、ON では soft 混合として同じ設定が効く。
_Avoid_: optimistic bootstrap（価値側まで楽観と誤解される）, UQE ターゲット（方策の実装名で呼ばない）, 楽観 Q（価値関数の名前と紛れる）

**taus（τサンプル）**:
IQN で分布 Z の評価点として使う τ∈[0,1] のサンプル列。環境が渡す Observation ではなく、Agent（ActionPolicy / Learner）が forward 直前に NN 入力へ注入する。
_Avoid_: 観測キー扱い, tau テンソル（曖昧）

**tau配置方式**:
taus の並べ方の区分（random / fixed / stratified / systematic / antithetic）。被覆を強める軸と範囲中点対称を強める軸を持ち、`fixed`は指定範囲をK個の等幅区間に分けた中点へ固定配置してRNGを消費しない。UQE の τ の時間の値（`uqe.tau` の schedule）とは別概念。
_Avoid_: sampling mode, tau schedule（減衰スケジュールと混同）

### 方策ベースの学習

**PPO系エージェント**:
方策を表す Network を、方策勾配で直接学ぶ Agent 群。rollout の経験だけで更新する PPOAgent と、同じ部品を分け合う派生手法を指す。
_Avoid_: policy agent, actor-critic agent（Actor は行動選択の部品の名前で、紛れる）

### スキップ（TempoRL）

**スキップ**:
判断の step で選んだ行動を、スキップ長の間そのまま続ける区間（TempoRL）。Agent の判断の間隔であり、Env が 1 agent step の中でエミュレータフレームを反復する frame_skip とは層が違う。
_Avoid_: action repeat（frame_skip と混同）, 行動反復, frame skip（Env 側）, マクロ行動（Env が足す行動）

**スキップ長**:
スキップで同じ行動を続ける agent step の数 j。1 以上、最大スキップ長 J 以下で、J は Agent の設定が持つ。
_Avoid_: repeat count, 持続長, 継続長

**スキップ価値**:
状態と選んだ行動を条件に、スキップ長ごとに「その長さだけ続けてから行動価値に従う」価値を推定する Q（skip Q）。終点の価値は行動価値で測り、スキップ価値自身では測らない。
_Avoid_: 継続価値, skip Q 関数（英語名は skip Q）

**判断**:
Actor が行動とスキップ長を選ぶ step であり、スキップの途中の step では新たな判断を行わず、続けている行動を出す。スキップを持たない Agent では、すべての step が判断である。
_Avoid_: 意思決定ステップ, decision step（英語名は decision）

**連続区間**:
同じ行動が続いた step の並び。判断の有無を問わない点で、判断で決めた区間であるスキップとは違う。
_Avoid_: 同一行動区間, action run

**補助学習のみモード**:
すべての Actor がスキップ長を常に 1 にして毎 step 判断し、行動価値は今までどおり学びながら、skip Head を判断で区切らない窓（連続区間の窓、または上限 J とエピソードの終わりだけで閉じる窓）で補助タスクとして学ぶ構成。この構成の skip Head の出力はスキップ価値ではなく、行動に使わない。
_Avoid_: 補助タスクモード, aux-only（英語名は auxiliary-only mode）

### NoisyNet・探索

**NoisyNet**:
学習可能なスケールを持つパラメータ摂動を、行動選択に用いる探索方式。摂動の大きさを学習することは、較正された不確実性を推定することと同じではない。
_Avoid_: 不確実性推定器, 行動への加算ノイズ

**ノイズスケール（σ）**:
NoisyNet のパラメータ摂動の大きさを調整する学習可能な係数。重みのスペクトル正規化に使う特異値の σ や、価値分布の分位幅とは別の量である。
_Avoid_: 不確実性, 分位幅, spectral sigma

**ノイズサンプル（ε）**:
NoisyNet のパラメータ摂動の一回の実現を決める乱数。ε を保持しても、学習可能な μ・σ や方策全体が固定されるわけではない。
_Avoid_: ε-greedy の確率, policy snapshot, 方策固定

**μ-only**:
NoisyNet のノイズサンプル ε を 0 とし、学習された μ を用いる計算。非線形ネットワークの出力をノイズについて平均した期待値とは区別する。
_Avoid_: ノイズ平均, mean Q（ノイズ平均との混同）, expected Q（ノイズ期待値の意味での使用）

**保持方式**:
NN 実行設定で、ノイズサンプル ε をいつ引き直すかの区分（`call`: 呼び出しごと、`count`: N 回ごと、`episode`: lane の episode 開始ごと）。Learner が受け付けるのは `call` だけ。
_Avoid_: 更新頻度（Learner の update と紛れる）, reset 周期（Env の reset と紛れる）

**共有範囲**:
NN 実行設定で、1 回の forward の中で ε をどの単位で共有するかの区分（`batch`: 全サンプルで共有、`sample`: dim 0 のサンプルごとに独立。Actor では env、Learner では遷移に当たる）。
_Avoid_: 独立ノイズ（区分の片側だけを指す）, per-env / per-transition（呼び出し側の語で区分名にしない）

**ノイズ probe**:
ReplayBuffer から一様に抜いた同じ状態集合に対して、μ-only と sample の出力を比べる診断。Q 差・行動不一致率・反復エントロピーを出す。policy churn（1 update の前後）や target policy disagreement（online と target）とは比較の相手が違う。
_Avoid_: 探索指標（探索の良さは示さない）, 不確実性（較正された量ではない）

**spatial exploration（ε ラダー）**:
学習の lane ごとに探索の強さ（ε や UQE の τ）を、両端の値と並べ方（log・linear）で段状に割り当てる方式。両端は時間で変わってよく、全 lane で 1 つの値を使う探索（時間の値）とは別のキーで持つ。
_Avoid_: vectorized exploration（導入時の名。RFD0002）, ε 分布, lane ごとの減衰（時間の値と紛れる）

**時間の値**:
全 lane に共通で、学習の進み（exp_step）に沿って変わる探索・学習パラメータの値。探索ではラダーの両端とは別のキーで持ち、どちらを使うかはラダーの有効化だけで決まる。
_Avoid_: 時間の両端とlaneの両端を兼ねる記法（意味が二義的になる）, 減衰（直線に限る印象）, アニーリング（温度の語）

### Replay・PER

**Replay初期優先度ヒント**:
学習Actorが既存の行動推論結果から生成し、ReplayBufferが初期優先度を完成させるまで不透明な`float32[B,K]`として運ぶ小さなメタデータ。Actorが計算した最終優先度ではなく、payloadの意味は生成元Agentと初期優先度推定器が所有する。
_Avoid_: Actor優先度, Actor priority, Actor-computed priority, final priority

**Actor Qヒント**:
Replay初期優先度ヒントへ格納するDQN固有payload。実行行動の価値、bootstrap用にQから求めた状態価値、Munchausen項（OFFでは0）、内的Headの実行行動の価値とbootstrap用にQから求めた状態価値をActorから初期優先度推定器へ渡す。常時5列で、価値の分解が無効なら内的の2列は0である。
_Avoid_: Actor優先度, Actor priority, Actor TD error, final priority

**近似Actor初期優先度**:
ReplayBufferが遷移のサンプリング可能化境界で、Replay初期優先度ヒント（DQNではActor Qヒント）、target return、終端情報、実n-step数から計算する初期優先度。最初の有効なLearner更新後はLearner優先度が最終権威になる。
_Avoid_: Actor優先度, Actor priority, Actor-computed priority, final priority

**優先度source**:
現在のSumTree leafへ適用した値の由来を表す`none`、`fixed_initial`、`max_initial`、`actor_initial`、`learner_updated`の区分。初期状態かどうか、フォールバック理由、item generationとは別の概念。
_Avoid_: initial flag, fallback reason, priority type

**初回Learner priority更新**:
ReplayBufferからsampleした時点の優先度sourceが`fixed_initial`、`max_initial`、`actor_initial`のいずれかである行へ、Learnerが初めて計算済みpriorityを反映する更新。`none`と`learner_updated`は含めない。
_Avoid_: 初回sample, 初回minibatch, initial priority投入

**raw priority**:
指数 α を適用する前の非負の優先度。Learner と近似 Actor では TD 誤差の絶対値に ε を足し、必要に応じて上限を適用した値を指す。
_Avoid_: leaf priority, sampling probability, TD error

**SumTree leaf priority**:
raw priority を α 乗し、SumTree に保存して抽選の質量に使う値。最大優先度初期化と Actor/Learner の比較にはこの値を使う。
_Avoid_: raw priority, TD error, sampling probability

**replay item key**:
Sampleされたreplay itemを後続の優先度更新まで識別する、generationと物理slotをpackしたopaqueな`int64`値。Sampleが返し、Learnerが解釈せず`UpdatePriorities`へ返す。
_Avoid_: index, physical index, logical index, slot index

**slot index**:
ReplayBuffer内部のリングストレージ上の物理位置。全envを1次元化した位置は`flat_slot_index`と呼び、外向けのreplay item keyとは区別する。
_Avoid_: replay item key, logical index, sample index

**ready range**:
env laneごとの、未来側条件（N-stepに必要な未来観測の書込完了・unroll終端確定・未上書き）をすべて満たした論理時刻区間。過去のstack履歴が残っているかは含まない。`InitialPriorityCompleter`とeviction統計の判定基準。
_Avoid_: valid range（dummy除外前後のどちらとも読める）, sampleable（stack込みの最終集合と混同する）

**sampleable range**:
ready rangeへ、wrap後のhistory marginと、窓の規則（可変長の区間サンプル）が要る未来側の余白（窓の上限まで。窓の規則が無ければ0）を適用した、sample候補の最終論理時刻区間。uniform sampling、PER、`Size()`、可視化accessorが共有する唯一の集合。dummyはこの区間に含まれたまま列挙時にphysical slot単位で除外する。
_Avoid_: valid indices（実装上の列挙結果であって概念名ではない）, ready range（未来側条件のみの広い区間と混同する）

**history margin**:
履歴が一周した場合や、途中から切り出したエピソードでは、最古の行から系列の指定が過去に届く行数だけ抽選対象から外す。たとえば観測4枚なら3行、直前行動4つなら4行を空ける。エピソード開始の印が先頭にあれば、その前は指定した方法で埋められる。
_Avoid_: stack margin（NN構成の語と紛れる）, padding幅（padding可否とは独立の除外幅）

**履歴開始**:
ReplayBufferのslotに保存された観測のうち、frame stackがそれより過去へ遡らない最初の観測。laneの最初の観測と、done/truncationの次の観測がこれに当たり、入力`BatchState::episode_start`と一致する。Push時にslotへ確定し、paddingはここから前を先頭frameで埋める。ring上書きで失われた履歴は履歴開始ではなくhistory marginで除外する。
_Avoid_: episode boundary（前後どちらか曖昧）, terminal flag, unwritten slot, episode_startフラグ（入力フィールドとslotの保存値を混同する）

**replay 抽選履歴群**:
学習用に抽選可能なreplayの遷移集合を、学習用抽選を経験したかどうかで分けた群。未抽選群と抽選済み群からなり、観測自体の既知・未知や学習からの除外を表さない。
_Avoid_: train / validation split, held-out split, 学習履歴群

**未抽選群**:
replay 抽選履歴群のうち、現在保持している遷移として学習用抽選を一度も経験していない集合。
_Avoid_: 未学習群, held-out, validation set

**抽選済み群**:
replay 抽選履歴群のうち、現在保持している遷移として学習用抽選を一度以上経験した集合。学習更新の適用完了は条件に含めず、処理中・先読み済みの対象も含む。
_Avoid_: 学習済み群, trained set

**遷移の年齢**:
ReplayBuffer内の遷移について、その遷移が属するlaneのwrite cursor（Push済み件数）から当該遷移のlogical indexを引いた値。単位はepisode終端のdummyを含むlaneのPush回数であり、train stepやlaneをまたいだexp stepとは異なる。sampleable rangeの遷移にだけ定義し、dummy自体は平均の対象に含めない。replay 抽選履歴群の構成記述子として群ごとの平均を記録する。
_Avoid_: staleness（`target_sync_age`のtargetの古さと混同）, recency（定性語）, exp step年齢（単位が違う）

**replay 当てはまり診断**:
`replay_fit`。未抽選群・抽選済み群と実PERバッチを、学習と同じtarget式・固定分位点・FP32・eval modeの共通条件で評価したTD・損失・母数・平均年齢・PER 選択比の診断群。学習系列に触れず、held-out分割でも過学習の判定器でもない。
_Avoid_: held-out TD, overfit metrics, td_holdout_ratio, 汎化ギャップ, 記憶ギャップ

**PER 選択比**:
実PERバッチの平均絶対TDを、母数で加重したreplay全体の平均絶対TDの推定で割った比。1付近は「この評価条件で平均TDに差がない」までを意味し、一様抽選への退化とは断定しない。
_Avoid_: PER bias, priority ratio（SumTree leaf priorityの比と紛れる）, selectivity（無修飾）

### Module・設定参照

**Module Config**:
`Module`インスタンスへ構築時に実際に注入された不変の設定情報。設定ファイルのinclude・継承・overrideを解決した後の値を、注入先を区別できるscope付きkeyで保持する。`Module::GetConfigData()`は`std::optional<ConfigData>`を返し、`nullopt`は取得未対応、値ありの空`ConfigData`は対応済みだが設定項目なしを表す。複合Moduleは子を含む実効設定を返し、同一scope/keyの同値は統合、異値は契約違反とする。ログdumpと将来のGUI設定ブラウザは同じ情報を利用する。元の記述箇所やoverride経路は追跡せず、実動情報は含めない。`Module`は純粋interfaceを原則とするが、段階導入中は既存実装への波及を避けるため`GetConfigData()`だけdefaultで`nullopt`を返し、全Module対応時にpure virtual化を再検討する。
_Avoid_: raw config, config provenance, runtime property, EnvSpec metadata

**Property**:
構築時に設定から導出された値、`auto`戦略の選択結果、または実行中の状態など、Moduleの実動情報。Module Configとは別の自己記述情報として扱い、`ConfigData`へ混在させない。
_Avoid_: config, resolved config

設定用語の改訂契約は[RFD0072](docs/memo/done/0072_config_selection_final_value_10rfd.md)と[ADR 0042](docs/adr/0042-config-inheritance-as-differential-base.md)を参照する。

**プロファイル (設定プロファイル)**:
`@` セグメントで命名する、選択や値参照の入力となる設定部品。実効側へ組み込む前の定義であり、カタログ項目の identity とは区別する。
_Avoid_: 素材(旧称), プリセット, テンプレート, ワークスペース(別概念)

**選択チェーン**:
`コピー先.$ = 選択元 > 差分`の形で、各選択元の最終値を右側の差分で重ね、その設定のベースを作る指定。ベースに対する個別・部分指定と、同じ選択キーの再指定は区別する(RFD0072改訂契約)。既定キーはチェーンの置き換えと独立に残る。
_Avoid_: include(入力を取り込む処理), マージ(適用規則が曖昧)

**カタログ**:
`[key]` を identity として持ち、コードや structure 記述などから名前で参照される部品定義群（NN block、Actor 設定、configured eval tag、metrics 定義など）。各項目は実効側に読み口を持つ定義であり、共通記述のためのプロファイルとは区別する。
_Avoid_: 部品集(曖昧), library

**NN 実行設定**:
NN の構造や学習パラメータとは独立に、呼び出し時の駆動方法（ノイズ方式など）を指定する、カタログ `nn_forward` の項目。Actor・Learner の現在値・target 構築の各用途が参照キー `nn_forward_key` で参照する（Actor のスキップ価値の forward は、既定の `skip.nn_forward_mode = shared` では行動価値の forward と同じ参照を使い、`dedicated` のとき `skip.nn_forward_key` で別に参照する）。設定を共用しても、各呼び出し側のノイズ・乱数・保持状態を共用することは意味しない。
_Avoid_: NN 構造設定（構造と実行方法を混同）, 実行プロファイル（設定プロファイルと混同）, tag（metrics と評価タグの語）, nn_runtime（旧称。runtime は実行中の状態・操作の語）

**NN 実行オブジェクト**:
対象Networkの寿命を保持するNetworkForwardExecutor。名前付き用途では、設定・時計種別を準備時に使い、準備済み処理と内部の専用Stateを持つ。StateはNetworkごとに独立する。既定用途では部品を準備せず、Stateと時計種別を持たない。

**NN 呼び出し情報**:
時計の今の値・episode_start・行対応だけを持つ不変の NetworkForwardCallInfo。設定・時計種別は準備時に使い、実行オブジェクトが内部Stateと呼び出し情報から内部 Context を生成する。

**NN 実行状態**:
名前付きNN実行オブジェクトが内部に1つ持つprivate Resource。層ごとのノイズサンプル・抽選時の時計・専用乱数をNNの計算部品が更新する。呼び出し側から取得・操作できず、networkの同期・保存の対象ではない。
_Avoid_: ノイズ状態（ノイズ以外も入り得る）, module の状態（module は持たない）, snapshot（network の複製と混同）

**capture**:
forward の出力のほかに持ち帰るものを、呼び出し側が鍵の集合で要求し、forward の中で body（branch 出力）、module（診断値）、NetworkStruct（nn_trace）が書き込む器。渡さない forward は不変で、要求した鍵が書かれなければ error になる。
_Avoid_: trace（nn_trace、metrics の trace チャネルの両方と混同）, hook（登録して残る形ではない）

**nn_trace**:
行動選択の forward から取り出す、NN の途中の出力（branch の入力と、描画できる block の出力）。要求した step だけ作られ、可視化（Conv2d の pane、メトリクスの画像記録）が読む。
_Avoid_: trace（metrics の trace チャネルと混同）, activationトレース

**選択の最終値**:
選択元のベース・部分指定・個別指定と、そのキーへのRunプロファイル・CLIの指定を反映した値とキー集合。プロファイル・カタログ・通常prefixの種類によらず継承で読む結果であり、型付きConfigによる既定補完とは別である。
_Avoid_: 完成結果(旧称。カタログ限定の含み), スナップショット(旧挙動)

**Run プロファイル**:
Runを特徴づける環境・Agent・予算等の選択と、宣言済み値スロットの値の組を`run.@<name>`で命名したもの(`run.seed`は含めず、同一プロファイルと複数seedを比較母集団とする)。通常設定を上書きするRunの指定であり、同じキーへのCLI指定がさらに優先する。
_Avoid_: 幹(旧称), Run設定(別概念), プリセット

**上書き層**:
チェーンの後段へ置く、ファイルローカルの差分キー群。A1/A2/A3・E1・M1/M2・P1は対象(A=Agent、E=Env、M=Metrics、P=app)と恒久度(大番号ほど一時的)を示す運用上の名前であり、設定継承では通常prefixとして扱う。
_Avoid_: 実験レイヤ(曖昧), patch, 旧名 R/X/O(A2/A3/M2へ吸収済み)

**個別指定**:
ベースから継承した値に対して、その設定キーへ`=`で直接与える値(個別指定)。プロファイル内外ともベースより優先し、同じキーへのRunプロファイル・CLIの指定にだけ負ける。
_Avoid_: デフォルト直書き(旧契約では選択に負ける指定を指した), 上書き(上書き層と混同)

**既定キー**:
`?=`で書く既定値。その設定の`.$`が同じキーを供給しない場合だけ最終値に残り、選択チェーンの置き換えと独立に存在する。同じキーに`=`があれば順序に関係なく`=`が勝つ。設定キーにだけ書け、選択宣言(`.$`)・Runプロファイル・CLIでは書けない。
_Avoid_: 弱い葉(上書き層A1〜A3の強弱と混同), 下書き(口語), @defaults(取り下げた既定値専用プロファイル)

**読まれない設定キー**:
Run の実効設定に残った設定キーのうち、どの読み口も読まなかったもの。現行契約にあるキーでも、持ち主が作られなければ読まれない設定キーになる。
_Avoid_: 読まれない葉(leaf の直訳), 未知キー(現行契約に無いキーだけを指す), 死にキー(口語)

**在庫**:
読まれなくても誤りではない設定キー。選択の宣言に源として現れた通常prefix、参照されなかった共有のカタログ項目、作らなかったクラスの設定、持ち主が休止を宣言したprefixの設定キーを指す。
_Avoid_: dormant(評価タグの状態の語), 未使用設定(誤りと区別しない)

**完全キー**:
root から末尾までを書いた、設定ファイルにそのまま書ける設定キー。部品や切り出した設定の中だけで通じる相対キーとは区別する。
_Avoid_: 全名, フルパス, 絶対キー

**実効 device**:
`auto` を含む device 指定を解決して、Agent・Env・評価が実際に使う device。設定を解決した結果には指定値（`auto` など）が残るので、設定の実効値とは区別する。
_Avoid_: 採用値(採用エピソードの語と紛れる), 実効値(設定を解決した値と紛れる), 採用した device

### Env・実行

**Env name**:
同一Run内でBatchEnvと各laneの出力元を人間が識別するための、不透明でimmutableな表示名。BatchEnv nameはRun内で一意とし、lane nameは`env.[<BatchEnv name>].[<lane index>]`で表す（ログの出力元表記を評価セッションの`eval.[<tag>]`と同じ設定記法に揃えたもの。BatchEnv単位のログは`env.[<BatchEnv name>]`）。Envはnameの意味を解析せず、挙動、RunMode、設定、seed、RNG、metrics identityの決定には使用しない。
_Avoid_: Env ID, Env key, role, context

**Actor Env contract**:
AgentがActor生成時に、対象EnvのEnvSpecを入力・出力として受理できるか判断する契約。Train EnvとEval EnvのEnvSpecが同一であること自体は全Agent共通の要件ではなく、汎用的な同一I/O判定はAgentが選べる補助手段として扱う。
_Avoid_: Env間互換性, RunManager compatibility, canonical EnvSpec

### DropMerge終局診断

**NoLegal candidate**:
DropMergeで、現在のfruitを配置できるDROPが1つもない瞬間状態。盤面の安定や状態の継続時間は含まない。
_Avoid_: candidate, 詰み

**blocked persistence**:
NoLegal candidateが連続して成立する物理frame区間と、その継続長。
_Avoid_: persistence, 安定待ち

**投了**:
NoLegal candidateが継続する盤面で方策がNOOPを選び続ける行動。EnvはこれをNoLegalDrop終端として受理する（罰なし）。
_Avoid_: 諦め, give-up, resignation action（明示的な専用行動と混同）

**NEET**:
合法DROPが存在するのにNOOPを選び続ける方策の病理。投了（詰みでのNOOP）とは区別する。
_Avoid_: 停滞（あいまい）, no-op連発

**NoDropTimeout**:
合法DROPがあるのにDROPしないままショットクロックを使い切った敗着終端（done）。詰みでの投了は含まない（それはNoLegalDrop）。
_Avoid_: 時間切れtruncation, タイムアウト打ち切り

### DropMerge観測拡張

**直前行動観測**:
直前stepでAgentが選択した行動を、Observation（env が足す）か Perception（Agent が `prev_action` のキーで足す）に含める拡張の総称。obsには「そのobsへ至らせた行動」を入れ、episode先頭は未行動とする（env が足す形は全ゼロ・マーカー無し、Perception の `prev_action` は −1 で、Network の入口で全ゼロになる）。記録するのは選択した命令であり、執行の成否は問わない。
_Avoid_: action feedback, action echo

**prev-action trio**:
DropMergeのvector観測末尾へ連結する [valid, noop, drop_x] の3 scalar。drop_xは直前DROP命令列の中心を [-1,1] 正規化した値で、非DROPは0。独立した観測キーではない。
_Avoid_: prev_actionキー（Perception の `prev_action` と混同）, action one-hot

**DROP列マーカー**:
direct系action modeでは未使用になるgridのdropper classを再利用し、直前DROPの命令列をtop rowに描画するマーカー。move系の「現在のdropper位置」表示とは別意味。
_Avoid_: dropper marker（move系表示と混同）

### Atari/ALE

**sticky actions**:
確率`repeat_action_probability`で当該エミュレータフレームの入力行動を無視し、直前の実行行動を継続させるALEの確率性注入。ALE内部RNGがエミュレータフレーム単位で判定する（AtariEnvの自前skipループでもact()単位=エミュレータフレーム単位なので原義と同一）。丸暗記方策（open-loop）を壊すための機構で、frame_skip（時間抽象化）とは別概念。
_Avoid_: action repeat（frame_skipと混同）, 行動ノイズ

**flavor**:
Atariゲームのモード×難易度の組合せ（`setMode`/`setDifficulty`、Machado et al. 2018の用語）。同一ROMからルール違いの環境バリエーションを作る軸で、ゲーム（ROM）の選択とは別階層。
_Avoid_: game variant, ステージ

**生スコア**:
reward clip適用前の環境スコア。AtariEnvでは`game_score`（Step結果のGetScalar、通常は速報値・実game over/truncationで確定）が持ち、事例比較に使うのは常にこちら。`Step()`が返すreward（`reward.mode` による変換と、Life を失った step の設定値を含む学習報酬）とは別物。集計単位はRLのエピソードではなくゲーム1回であり、`episodic_life=true`では両者が一致しない。
_Avoid_: reward（学習報酬と曖昧）, episode reward（どちらを指すか不明）, episode_score（旧キー名。エピソード単位と誤読させる）

**人間正規化スコア**（HNS）:
生スコアを`100 * (score - random) / (human - random)`で人間プレイヤー基準へ写した値（100=人間、%表記）。基準表は57ゲーム系（Wang 2016系、現代論文が使う）と49ゲーム系（Mnih 2015）の2系統があり、同じゲームでも値が異なる（Pongのhumanは14.6対9.3）ため、どちらの表で正規化したかを常に添える。分母は絶対値化しない。
_Avoid_: 正規化スコア（何基準か不明）, CHNS（クリップ版は別概念）, 人間比（口語）

**プロトコルプロファイル**:
sticky actions・NoOp reset・episodic life・fire reset等の評価条件の組（`AtariEnv.@v5_noop0` / `AtariEnv.@v5_noop30` / `AtariEnv.@classic` / `AtariEnv.@100k`）。設定プロファイルの一種で、env スロットの選択チェーンから選ぶ。スコアはプロファイル間で直接比較不可であり、比較先の事例がどの条件かを常に確認する。env idのバージョン（Gymnasiumのv0/v4/v5）はこの命名の由来だが、anet-labでは条件セット名として扱う。**「v5」は env id の世代であって NoOp reset の有無を決めない**（raw ALE v5 に noop start は無く、Gymnasium `AtariPreprocessing` wrapper の既定は `noop_max=30`）。このため v5 系は `@v5_noop0` / `@v5_noop30` の 2 本に分けてあり、`@v5` という単独のプロファイルは置かない。
_Avoid_: プロトコルプリセット(旧称), envバージョン（Gymnasium環境IDと混同）, 難易度設定（flavorと混同）

**RAM メトリクス**（RAM metric）:
AtariEnv 固有の、ALE RAM 1 バイトのエミュレータフレームごとの列をゲーム 1 回（hard reset から実 game over / truncation まで。soft reset をまたぐ）に畳んだ確定値。番号付きの汎用キー `ram_metric.[n]` で参照し、中身はゲーム別の RAM 定義を `AtariEnv.ram_metric.[game].metrics` の行で番号へ結んで決める。今のゲームに番号が無ければ NaN、どのゲームも番号付けていなければ未知キー。番号は metrics 側の固定の接点であり、ゲームを変えても metrics 定義を変えない。番号には全ゲーム共通の大まかな意味がある（1 = 面クリア回数、2 = ボス撃破回数、3 = ボス命中回数）。
_Avoid_: slot（ReplayBuffer / eval の語）, channel（metrics チャネル）, index, ram_watch（原案の語）, RAM 番地キー（`ram_min.[0xCC]` 型）

**RAM 定義**（RAM definition）:
ゲーム別に名前を付けた「バス番地 + 畳み方」（`AtariEnv.ram_metric.[game].[label] = 0xCC dec_count`）で、数える畳み方には、別の番地の値の条件を `when` で付けられる（`0xBA dec_count when 0x83 == 22`）。番地は `0x80`〜`0xFF` で書き、その意味は利用側が持つ。番号付けされて初めて評価され、番号の無い定義は RAM 知識の置き場として残せる。ラベルはオーバーレイとログに出る名前で、metrics 側の参照には使わない。
_Avoid_: RAM ウォッチ, プローブ（plasticity の probe チャネルと混同）, イベント定義（回数だけでなく到達値も含む）

**畳み方**（reducer）:
RAM 定義がエミュレータフレームごとの列を 1 値に畳む規則。`max_seen` / `min_seen` / `distinct_seen` / `last_seen` は v0 を含む到達値（`distinct_seen` は見た値の種類数、`last_seen` は最後に読んだ値）、`inc_count` / `dec_count` / `reach_count:N` / `change_count:A:B` / `bit_rise_count:MASK` / `bit_fall_count:MASK` は遷移の回数（`reach_count` はレベルではなく N に入った回数、`change_count` は値が A から B に変わった回数、`bit_*_count` は MASK の中で立った・落ちたビットの数）、`stay_steps:N` / `first_seen_steps:N` は step を単位にする値（step の終わりの値が N だった step の数と、初めて N になった時点の step の数。後者は一度も N にならなければ値なし）。時間方向（ゲーム内のエミュレータフレームの列）の畳み込みであり、lane 方向の集約 prefix（`mean.` / `max.` / `min.` / `std.`）やキー側の演算（`.ge.[N]`）とは層が違う。
_Avoid_: 集約（lane 方向と混同）, min / max（集約 prefix の語）, 統計（回数を含まない印象）

### 実行系統

**RunMode**:
Train / Eval 系（Eval, Eval1, Eval2）という Env の実行系統の区分。Env は生成時に自分の RunMode を固定して保持し（Sampler 選択・終端契約・挙動分岐に使う。`GetRunMode()` で参照）、Reset / Step の実行時引数では受け取らない。Agent インタフェース（Actor 生成要求）は RunMode を受け取らず、Actor の方策・network 選択は Actor 設定が決める。Eval1 / Eval2 の区別は Env 用途にだけ残る（RFD0061 P3 で再考）。configured eval tag のタグ名（eval_target 等）とは別概念。
_Avoid_: per-call mode, eval flag, 実行時モード引数, actor mode（Actor の用途ラベルとしては使わない）

**online 構成**:
人が Runner の GUI を監視・操作する実行構成。エラー通知ではログに加えてダイアログを表示する。Train / Eval を表す `RunMode` とは別概念。
_Avoid_: online RunMode, interactive RunMode

**batchrun 構成**:
人の応答なしに期限まで Runner を走らせ、終了後に次の Run へ制御を返す実行構成。エラー通知はモーダル表示せずログへ出す。Train / Eval を表す `RunMode` とは別概念。
_Avoid_: batch mode, batch RunMode

**configured eval tag**（評価タグ）:
`run.eval.[tag]` で宣言する常設評価系の定義と識別子。1 タグ = 1 configured eval インスタンス（タグ文字列が Env name になり、省略時の Actor キーにもなる。`actor` で別のカタログ項目を指せる）。定義は純粋で、書いただけでは何もインスタンス化されない——定期駆動は eval schedule が名前参照で宣言する。タグの内容（run_mode / env overlay / actor）を参照する鏡写しインスタンス（EvalPanel）は別インスタンスであり、第二のタグインスタンスにはならない。標準タグは `eval`（online net）と `eval_target`（target net。target net の無い Agent では dormant にする）。
_Avoid_: eval profile, eval preset, RunMode（別概念）

**eval schedule**（定期駆動）:
`run.eval_schedule.[tag]` で configured eval tag を名前参照し、定期評価の駆動（interval / use_background）を宣言するエントリ。Env + Runner + Observer の生成はこのエントリが駆動し、消費者は EpisodeEvalObserver ただ一つ。interval は必須（`0` = 明示 OFF = dormant）で、未定義タグの参照は fail-fast。
_Avoid_: eval interval 設定（キー名でなく機構名で呼ぶ）, スケジューラ（消費者コンポーネントと混同）

**dormant**（寝タグの状態）:
定義済みの評価タグが有効な eval schedule を持たない（エントリ無し、または `interval=0` の明示 OFF）ことから導出される「意図された休止」状態。宣言検証と name 予約だけが行われ、runner / Env / actor / observer は生成されない（Actor を作らないので Actor キーの参照先も解決しない）。意図された状態なので fail-fast の対象外——dormant タグを参照する scalar はエラーではなく、タグごとRunに1回のINFO で skip される（未宣言タグの参照＝typo は従来どおりエラー）。trace は鏡写しインスタンスがあればそこへ結び付き、無ければ同じくINFOでskip される。
_Avoid_: disabled（エラー状態と紛らわしい）, 無効タグ, interval=0 タグ（旧契約の宣言方法）

**鏡写しインスタンス**（mirror eval instance）:
configured eval tag の内容（run_mode / env overlay / actor）を参照して、アプリケーションが名前を付けて `CreateEvalRunner(name, tag)` で作る 1 lane の EvalRunner インスタンス。タグ自身のインスタンス（configured eval）とは別で、eval schedule に駆動されず評価セッションを持たない。人が開始・停止・手動操作するので scalar の購読先にはならず、タグが dormant のときだけ最初に作られた鏡写しが trace の購読先になる。EvalPanel が唯一の利用者。
_Avoid_: 動的 Eval, EvalPanel runner（アプリ側の名前）, ad-hoc eval / on-demand eval

**episode scope**（エピソードスコープ）:
BatchEnvのlaneを論理episodeへまとめる範囲。`PER_LANE`は各laneが独立したepisodeを持ち、`SHARED`は全laneが一つのepisode lifecycleを共有する。並列度であるlane数と、評価で数えるepisode数を分離するための語彙。
_Avoid_: 終端モード, global count mode, batch episode数

**episode group**（エピソードグループ）:
一つのepisode lifecycleを共有するlaneの集合。`PER_LANE`では1 lane、`SHARED`では全laneが1 groupになる。episodeの開始・完了・採用はlaneではなくgroupを単位に解釈する。
_Avoid_: lane group（lane分割一般と混同）, eval batch, worker group

**episode return**（エピソードリターン）:
一つのepisode groupが開始から完了までに得たrewardの総和。`PER_LANE`では当該laneの総和、`SHARED`では全lane・全stepの総和になる。評価session内の複数returnにはmean / max / min / stdを適用できる。
_Avoid_: TotalReward, eps_total_reward, episode reward（step rewardとの区別が曖昧）

**train step**:
TrainRunner の反復回数。

**exp step**:
Env から得た遷移の数。

**update step**:
Learner に Experience を渡した更新処理の回数。

**learn step**:
Learner が実行した学習更新の回数。

**agent step**:
行動選択で得た行動を受け、1 lane の Env が 1 回進む単位で、Atari では設定に応じて複数のエミュレータフレームを含む。N lane すべてが遷移する BatchEnv では、各 lane が 1 agent step 進むと exp step は N 進む。
_Avoid_: `$agent_step`（Evaluation Trace の列で値を読む target）

**lane**:
BatchEnv 内で一つの Env に相当する単位。

**有効な行**（active row）:
lane ごとに 1 行ずつ渡る観測と経験の行のうち、受け取った Agent が扱う行で、行動選択ではその Agent が行動を決める行、経験ではその Agent から見た 1 つの遷移としてそろった行を指す。印を付けない構成では、すべての行が有効な行である。
_Avoid_: 判断（スキップの語）, 手番の行（ゲームの語を持ち込まない）, valid row（Replay の語と紛れる）

**エピソード長**（episode length）:
一つのepisode groupが開始から完了までに要したEnvの`Step()`回数。`PER_LANE`では当該laneのstep数、`SHARED`ではbatch全体の`Step()`回数でlane数は掛けない——episode returnが全lane・全stepの総和なのとは意図的に非対称で、長さは量ではなく時間だから`num_envs`を変えても値の意味が変わらないようにする。全envで`$runner`から`mean./max./min./std.episode_steps`として取れる。単位はagent stepで、frameskip前のエミュレータフレームの数ではない。
_Avoid_: episode_len（GridMazeの旧env固有キー）, game_steps（Atari固有。episodic_life下ではepisode境界が別）, game_frames（エミュレータフレームの数）, エピソードステップ数

**評価セッション**（evaluation session）:
eval schedule の 1 回の発火で、全 episode group を開始状態に揃えて採用 episode N 本（`eval_episodes`）を完走させる評価の単位で、`clone_model` が真なら一つの network snapshot を使い、偽なら学習中の network を共有する。`eval_batch_size` は並列度を表し、`@session_end` は N 本の集約を記録する通知、`@episode_end` は各採用 episode の完了と個体値の trace を記録する通知である。
_Avoid_: 評価エピソード（1本と誤読させる）, eval 1回（何本かが伝わらない）, eval batch

**採用エピソード**（adopted episode）:
評価セッションで、開始境界に採用権（grant）を与えられたepisode。セッション開始時はgroup index順に先頭`min(N, G)` groupへ採用権を発行し、採用episodeが完了したときに残りがあれば、そのgroupの次episodeへ発行する。発行したN本は完了まで集計対象であり、終了後に最初のN完了を選ぶものではない。採用権のないepisodeは完了しても集計しない。
_Avoid_: 完走エピソード（非採用の完走を含む）, 最初に終わったN本, 終了順採用エピソード

**排水**（drain）:
終了経路で、進行中の背景評価セッションを完走またはキャンセルで終わらせてから、ログとメトリクスの記録先を閉じる手順。完走したセッションは通常どおり記録し、キャンセルしたセッションは何も集計しない。
_Avoid_: flush（出力バッファの書き出し。排水の後段の別工程）, 完走待ち（キャンセルと記録先を閉じる順序を含まない）, 部分集計（キャンセルは集計しない）

### Actor 設定

**Actor 設定**（actor config）:
`CreateActor` が消費する設定の総体。方策とそのスケジュール、network 選択（online / target）、clone と同期周期、推論精度、探索器（MuZero の温度・noise）を含む。スキーマは Agent が所有し、`<AgentPrefix>.actor.[key].*` のカタログ項目として宣言する。Learner 側の `target_policy` は含まない。
_Avoid_: train_policy / eval_policy（旧キー）, Agent 設定（上位概念）, actor profile（`@` プロファイルと混同）

**Actor キー**（ActorKey）:
利用者が Actor 設定カタログで明示する Actor 設定の identity。設定キー `run.train.actor` / `run.eval.[tag].actor` が参照し（C++ 側は `ActorRequest::actor_key`）、省略時は Runner 名（`train` / eval タグ名）を使う。既知キー `train` / `eval` は Runner の既定値であって Agent 実装は名前を解釈しない（唯一の例外は DefaultDQN の `use_optimistic_target` で、Learner の target_policy の既定コピー元として `[train]` の policy を参照する。未定義なら fail-fast）。未定義キーの参照は fail-fast、dormant スロットでは解決しない。
_Avoid_: actor name（instance 名と混同）, run_mode（用途ラベル）, actor_config（キーとも名前とも読めない）, 設定キーとしての actor_key（旧綴り。Runner 側の actor 要素は参照 1 つだけなので `actor`）

**Actor 生成要求**（ActorRequest）:
Runner が Agent へ渡す「どの env に、どの device と seed で、どの Actor キーの Actor を作るか」の宣言。Actor 設定の中身は含まず、用途ラベル（RunMode）も含まない。seed は Runner が master seed から `actor/<Runner 名>` で派生する。
_Avoid_: ActorSpec（Spec は出来上がったものの仕様を指す）, CreateActor 引数, actor context（旧 ActionContext の連想。廃止済み）

**学習側 counts**（source counts）:
Actor のスケジュール更新と snapshot 判定に使う、直近の Sync 時点の train runner の StepCounts。train runner 自身は live、configured eval はセッション開始時の値、鏡写しインスタンス（EvalPanel）はパネルが Sync した時点の値を Actor の MakeAction に渡す。EvalRunner の `@episode_end` / `@session_end` イベントは常にこの値に載る（configured eval はセッション開始時、鏡写しは直近の Sync 時点）。eval runner 自身の counts（eval 座標系の metrics 用。`@train` 系はこちら）とは別。
_Avoid_: event_counts（実装名）, eval step（eval 座標系と混同）

### Runner GUI

**主領域**:
Runner 画面中央で Train pane・Eval pane が占める領域。Centre を占める pane が隠れるか浮動すると表示中で docked の相方が Centre へ移って戻れば取り戻し、一方が Centre、他方が左右いずれかの dock か Centre と同じ幅の上下の帯に表示されている間だけ等分の分割ポリシーの対象になり、それ以外の配置は wxAUI の素の配分に任せる。
_Avoid_: main area, センター領域

**補助 pane**:
HeatMap・Conv2d のように View メニューから動的追加される右端の可視化 pane 群。名前は生成時刻で一意化され、追加時に既存の補助 pane 列（最外周の右列）へ同じ幅で縦積みされる。Train/Eval/Evaluation Actions/Log の常設 pane とは寿命も配置規約も異なる。
_Avoid_: aux panel, ツールパネル, サブパネル

**ツールバー pane**:
Runner 画面上端に既定配置される操作バー群（Run 制御 / Step 表示 / Run 操作 / Panel 表示）の pane 種別。バーは役割ごとに分かれ、Run 制御のように 1 本へ複数の対象が載る場合は区切りで対象の境界を示す。ドラッグ・アンドック・再ドックはできるが閉じることはできず、Reset Layout で既定位置（上端 1 行）へ戻る。常設 pane・補助 pane とは別カテゴリ。
_Avoid_: コマンドバー, ribbon, ツールバーウィンドウ

**実行時 UI 操作**:
pause/resume、Eval の 1 step 実行、View FPS 変更のように、Run の実行中に GUI から行う一時的な操作の区分。実効設定（config dump）には記録されないため、Run の比較・再現の根拠にしない。設定変更（config）とは区別する。
_Avoid_: 動的設定, runtime config（設定と混同）, UI 設定

**強制行動**（forced action）:
人の操作（キー・クリックなど）によって、方策の選択に代えて実行させる、lane ごとに指定する行動。step trace では、方策が選んだ行動と区別して読む。
_Avoid_: 手動 Action, manual action, 上書き（設定の上書き層と紛れる）, 強制Action（表記ゆれ）

**step trace**:
Runner の遷移 1 つを 1 件とし、行動を選ぶ時点の値（行動・Q）、遷移のあとの値（報酬・終端・env の info）、遷移全体の値（近似Actor初期優先度）を持つ記録の単位。Evaluation Trace の 1 行で、trace へ出すときもこの単位で 1 レコードにする。
_Avoid_: step 行, 履歴行, step log, ステップ履歴

**追従 pane**:
鏡写しインスタンス（EvalPanel）の step から描き、Live モード／Trace モードを持つ pane（EvalPanel・EvalActionPanel・Conv2d）。学習側の更新で描く HeatMap は含まない。
_Avoid_: 連動パネル, 同期パネル

**Live モード／Trace モード**:
追従 pane の表示の状態。Live モードは鏡写しインスタンスの最新の step を追い、Trace モードは Evaluation Trace で選んだ step trace の時点の表示を出し続ける。
_Avoid_: 履歴表示, 再生表示, Eval 表示モード

### Run管理

**ワークスペース (Workspace)**:
Runの入力（workspace config）と成果物（`runs/`、`optuna/`）を一体で束ねる自己完結フォルダ。既定の置き場は`data/workspaces/`直下で、指定はパス（相対=`workspaces/`基準、絶対パスで任意の場所も可。Eclipseのworkspace指定と同形式）。実験系列の分類・退避・削除・復帰はworkspaceフォルダのOS操作だけで行い、フォルダ外に分類のメタデータを持たない。Runner・Metrics Viewer・optunaハーネスはいずれも「workspaceを選んで箱の中で完結する」。既定は`_default`。
_Avoid_: プロジェクト, プロファイル（`@` 側の語。ワークスペースには使わない）, runs_dir（出力先設定であって箱ではない）

**workspace config**:
`workspaces/<ws>/config/_main.txt`。共通`_main.txt`（common/metrics/agent/nn）の後に後勝ちで重ねる、env選択（`$include <DropMerge.txt>`等）を含むworkspace固有の設定差分。runnerの`--config`明示起動（完全自己記述モード）ではworkspace解決を行わず、configを生成する側が`$include`の並びで合成順に責任を持つ。
_Avoid_: workspace設定ファイル（あいまい）, プロファイルconfig

**Agent checkpoint**:
Agent が `Save` で書く archive（Run 終了時の `agent_close.anet` など）で、DefaultDQN では header、保存時の Config 文字列、online/target Network、optimizer と、構成に応じて RND 本体、補助学習の credit・抽選の乱数状態・累計成功回数、内的・外的報酬スケーラを含む。Replay、Run の step、Actor と Replay の乱数状態は含まない。
_Avoid_: snapshot（Train Actor network snapshot と紛れる）, セーブデータ, モデルファイル

**checkpoint 引き継ぎ**:
新しい Run の Agent 構築中に `auto_load_file` で Agent checkpoint を読み込み、Network・optimizer と、構成に応じて RND 本体・補助学習・報酬スケーラの状態を引き継ぐ操作。Replay、Run の step、Actor と Replay の乱数状態は新しい Run のものを使う。
_Avoid_: 再開, 継続（Run 全体を同じ進行位置から続ける操作と紛れる）

### Metrics基盤

**Run作業セット**:
選択中workspaceの`runs/`ディレクトリ直下のRunフォルダ群。Metrics Viewerが可視化する「見たいRun」の集合で、workspaceの切替とフォルダを入れる・出す・リネームするファイル操作が登録・解除・改名の手段。キャッシュ保守は表示の作業セットと別に、設定済みworkspaces directory直下の全workspaceを対象とする。設定範囲外の退避Runは追跡しない。
_Avoid_: runs list（UI表示と混同）, アーカイブ（作業セット外の保管側を指す）

**Metricsマスタ**:
Runフォルダ内でメトリクス記録の正とみなす唯一の系列。現行は`metrics.jsonl`（圧縮後は`.jsonl.gz`も同一マスタのライフサイクル段階）。キャッシュ・表示・外部ブリッジはすべてマスタから従属導出する。
_Avoid_: 生データ（L0スキーマと混同）, ソース（あいまい）

**Metricsキャッシュ**:
マスタから従属構築される破棄可能な導出物。いつ削除してもマスタから同一内容を再構築でき、サイズ・更新時刻・スキーマ版の不整合を検出したら警告なしに全破棄・再構築してよい。マスタと並ぶ第2の正にしない。
_Avoid_: スナップショット（旧kryo実装と混同）, DB（役割が伝わらない）

**Metricsキャッシュ世代**:
1回の全再構築で作られるMetricsキャッシュの同一性。通常追記では同じ世代を保ち、マスタ同一性の喪失やschema不一致による全再構築で新しい世代へ切り替わる。
_Avoid_: schema version（様式の版であって内容の同一性ではない）, update ID（通常追記では変わらない）

**TagStats**:
1つのscalar tagでcommit済みの有効な全点を対象とする正確な統計。表示rangeやLODに依存せず、無効値とtag隔離後の点は含まない。
_Avoid_: viewport stats, LOD stats, range summary

**範囲統計**:
1つのscalar tagで、指定したstepの閉区間に入るcommit済みの有効な全点を対象とする、LODから作らない正確な統計。範囲によらないTagStatsとは別物である。
_Avoid_: viewport stats（範囲を決めるのは表示の状態でなくstepの閉区間）, LOD stats, TagStats（全期間の統計と混同）

**タグセット (Tag Set)**:
Metrics Viewerで名前を付けて保存した、表示するtagの順序の無い集合。workspaceをまたいで共有し、呼び出すとtagの選択がその中身に置き換わる。
_Avoid_: タグリスト（Tags欄のtag一覧と混同）, プリセット, タググループ（tag番号の群と混同）

**序数**（メトリクス点の）:
同一チャネル・同一tagの系列内での記録の出現順（0始まり）。scalarとtraceの同名tagは別系列であり、序数も別に数える。同一系列のstepは非減少だが一意ではない（同一stepへ複数episodeの値が正当に載る）ため、点のidentityと順序は序数が持ち、stepは座標値として扱う。
_Avoid_: index（多義）, step（座標値であってidentityではない）

**LODバケット**:
tag内の連続する序数区間（幅は固定倍率の冪）をmin/max/last/件数/総和へ畳み込んだ集約単位。バケット幅は序数で数え、step幅では数えない（tag間・区間内のstep密度差に依存しないため）。全スケールでの描画とバケット境界に整合する区間統計はここから導出する。
_Avoid_: ダウンサンプル点（単一代表値と混同）, ビン（step軸の等幅分割と混同）

**共通Step区間**:
同じグラフでRun間を比較するための、Step軸上の等幅区間。各Runの記録頻度や点数が異なっても同じ区間を使う。観測が無い区間は値を持たず、保存LODバケットの序数区間とは別の単位である。
_Avoid_: LODバケット（保存の序数区間と混同）, 共通level（記録頻度の差を表せない）

**バイアス補正EMA**:
ゼロ初期化した EMA 内部値を観測済みサンプルの重み和で正規化して読み出す平滑方式。出力は常に「これまで観測したサンプルの指数重み付き平均」となり、初回サンプルを引きずる初期値バイアスが O(1/t) で消える。ウォームアップ中も欠損なく step 1 から有効値を出力するため、tag 間の step 整列を壊さない。
_Avoid_: debiased EMA（表記ゆれ）, ウォームアップEMA（累積平均遷移方式と混同）, Adam補正（最適化器の文脈と混同）

**時間重みEMA**:
各観測の重みを経過時間に比例させる平滑方式。更新間隔が不揃いでも「観測1回＝1票」ではなく「その観測が持続した時間の分だけの票」になるため、長く停滞した区間が正しく支配的になり、実経過時間どおりの平均へ収束する。throughputのように停滞が長時間続きうる量で、サンプル重みの平滑が停滞を過小評価するのを防ぐ。
_Avoid_: 移動平均（窓幅方式と混同）, サンプル重みEMA（重み付けの基準が逆）

**step座標系**:
メトリクス点のstep値がどの座標上の値かを決める、カウンタ所有Runnerとstep軸の組。`exp_step`のような軸名だけでは同一性が決まらず、train runnerの`exp_step`とeval runnerの`exp_step`は別座標系である（同じeval tagでも`@episode_end` / `@session_end`はtrain側、`@train`はeval側のカウンタに載る）。2つのtagを同じ横軸で比較してよいのは座標系が一致するときだけで、到達step基準の相対範囲も座標系ごとに解決する。
_Avoid_: step軸（軸名だけでは所有Runnerが決まらない）, タイムライン（実時間と混同）

**metrics定義レコード**:
Runnerが構築したmetrics observerの解決済み定義を、チャネルとtagで区別してMetricsマスタへ書き出した記録。「設定にこう書いた」ではなく「実際にこう構築された」を表し、step座標系、source key、event、target、EMA、intervalを含む。チャネル（scalar / trace）ごとに別レコードを持ち、trace側はsource keyの代わりに宣言順のkey列を含む。解析側はこれを正本とし、設定ファイルから軸や定義を再導出しない。
_Avoid_: metrics設定（設定ファイル側と混同）, スキーマ（レコードの様式ではなく内容を指す）

**trace**（トレース）:
統計（scalar）とは別に、1件の個体（laneのエピソード完了など）を1レコードとして識別子付きで記帳するメトリクスチャネル。固定属性と個別値の集合を持ち、集約しない。系列はチャネルとtagの組で識別するため、同じtagのscalarとは別系列である。NNの途中の出力を可視化へ流すnn_traceとは別概念。
_Avoid_: activationトレース（nn_trace側の呼び名）, record（config dump等のjson行と区別できない）, journal（RFD0144 の Episode Journalはforensic側の別概念）, ログ

**速報値／確定値**:
Step の結果から読む env の値の、読むイベントで決まる意味。`@train` で読むとその step の途中の値（速報値）、`@episode_end` で読むとそのエピソードの終わりの値（確定値）になる。
_Avoid_: 完了値（鍵の名前で区別する旧来の言い方）, 現在値（env への問い合わせが返す今の状態と紛れる）

**query channel**:
Metrics Viewerのqueryの発行系列で、1つのブラウザタブの中に、問い合わせの種類（グラフの描画、範囲統計）ごとに1つある。ページロード時に生成した識別子と、その系列で単調増加する連番でqueryを識別する。連番の大小はchannel内でのみ意味を持ち、channel間では比較しない。Viewerを2つのタブで開けば、channelは種類ごとに2つずつになる。
_Avoid_: HTTPセッション（同一ブラウザの別タブが同一になり単位が合わない）, 接続（TCP接続と1対1ではない）, クライアント（プロセスとタブのどちらとも読める）

**query supersede**:
同じquery channelのより新しいmetrics queryが、そのchannelの古いqueryを取り消して同時実行枠を明け渡させる規則。frontendのHTTP切断の検出には依存せず、サーバが連番の大小だけで判定する。異なるchannelは相互に取り消さず、プロセス全体の同時実行枠だけを共有する。取り消されたqueryはエラーではなく「追い出された」ものとして扱い、画面の更新失敗表示に出さない。
_Avoid_: キャンセル（利用者の明示操作と混同）, abort（frontend側のHTTP打ち切りを指す別概念）, タイムアウト（時間経過による打ち切りと混同）

**Run色**:
Metrics ViewerがRunへ割り当てる表示色で、graphの線・bandとRun listのchipが同じ色を共有する。今の比較の中での役割であってRunの属性ではなく、保存しない（reloadとworkspace切替で配り直す）。見分けやすさを保証するのは選択中Runの集合に対してだけで、未選択Runとの重複は許す。Runの同一性を担うのはrunIdであり、色ではない。
_Avoid_: palette（色の候補集合であって割り当てではない）, 凡例色（凡例はrunIdを出す別要素）, Run識別色（同一性を色が持つと読める）

**分離距離**:
2つのRun色の見分けやすさを測るOKLab空間のユークリッド距離。sRGBの数値差やHSLの角度差は同じ量でも見え方が揃わないため使わない。現行の20色paletteは0.04程度の近接ペアを含み、選択本数が増えるほど達成できる最小距離は下がる（`Recolor`の配色で5本0.20、7本0.15、10本0.12）。
_Avoid_: 色差（CIEのΔE*abと混同）, コントラスト（背景との明度差を指す別概念）

**購読ヒント**:
scalar metrics 定義から起動時に集約した購読一覧（key・event・target・interval）を生産者（agent 等）へ渡す静的ヒント。汎用機構であり、消費側が関心キーを filter して解釈し、購読の無い計測は行わない。内容は metrics定義レコードと同源（「実際にこう構築された」解決済み定義）。
_Avoid_: subscription（一般語）, lazy metrics, plasticity hint（固有機構ではない）

**`$actor`**:
scalar / trace metrics の参照先の一つで、当該 Runner の Actor を指す。ε・温度など Actor 所有の実行時値を読む。`$eval.[tag]` と組み合わせればスロット別の値になる。Learner 側の `target_policy` は `$agent` のまま。
_Avoid_: `$agent epsilon`（旧。Agent 経由の policy 値参照）, `$runner actor.*`（prefix 委譲方式は採らない）

### 観測と可視化

**Observation**:
環境がエージェントへ渡す観測。anet-lab では複数の観測キー（`vector` / `grid` / `action_mask`）を持つ `TensorDict`。
_Avoid_: obs tensor, state input

**観測キー**:
Observation `TensorDict` の各エントリを識別する文字列キー。`vector`（低次元ベクトル観測）、`grid`（画像・格子観測）、`action_mask`（合法手マスク。学習入力には含めない）。
_Avoid_: obs field, channel, feature key

**空きの要素**:
要素の数が足りないときに、長さの決まった並びの観測キーに残る、中身の無い位置。番号の並びでは −1 で表す。
_Avoid_: パディング, 欠損（値が取れなかったことと紛れる）, 未行動（直前の行動が無いこと）

**有効な token**:
Network が扱う token の並びのうち、空きの要素から作られたのではない token。並びの先頭に足す、学習する token も含む。
_Avoid_: valid token, 実 token

**token のマスク**:
token の並びの、どれが有効な token かを表す真偽の並び。真が有効を表す。
_Avoid_: padding mask（真が空きを表す向きと紛れる）, attention mask（query と key の組ごとのマスクと紛れる）, mask（それだけでは合法手マスクと紛れる）

**Frame**:
ReplayBuffer に保存する、観測側の 1 step 分で、Observation のうち Agent が残すキー（Env の観測のキーの一部）に、Agent が足した情報を合わせた `TensorDict`。slot のうち観測にあたる部分で、行動・報酬・終了は含まない。
_Avoid_: フレーム（ALE のエミュレータフレームと紛れる）, slot（行動・報酬・終了も含む ReplayBuffer の 1 件）, stacked obs

**Perception（知覚）**:
Agent が、Observation と自分の持つ関連情報（直前の行動など）から作る、Network へ渡す入力で、形は Agent の設定が決め、forward のたびに引き直す taus は含めない。Network ごとにあり、どの Network への入力かを添えて使う。
_Avoid_: percept（生の入力の側を指す語）, agent state, state input, 特徴（Network の Body の出力）

**Forwarder**:
`TensorDict` を受けて `TensorDict` を返す変換。Network と、Forwarder の並びが依頼に合わせて作ったものがこれに当たり、後者は、その使い道の状態（行ごとの履歴など）を持てる。
_Avoid_: Transform（NN の Transformer と紛れる）, パイプライン（`PipelineTrainRunner` と紛れる）, preprocessor（Network の入口の整形と紛れる）, wrapper（Env 側の語）

**Forwarder の並び**（ForwarderBuilder）:
設定に書いた順に Forwarder の部品を並べた定義で、依頼に合った Forwarder を作る（自分は Forwarder ではない）。Perception を作る並びは、その使い道の 1 つ。
_Avoid_: 観測パイプライン, stage chain, レイヤ（NN の層と紛れる）

**Forwarder の部品**（ForwarderModule）:
Forwarder の並びの 1 つぶんの定義で、依頼に合った Forwarder を作る。重ねる範囲を答える、正規化する、キーを落とす、spec の宣言を変える、直前の行動を足す、置き場の列を範囲で取って名前を付ける、の 6 種類が標準である。
_Avoid_: ステージ, フィルタ

**Forwarder の依頼**（ForwarderRequest）:
Forwarder の並びに、Forwarder を作ってもらうときに渡すもの。Forward の種類と、付帯の情報を持つ。
_Avoid_: Forward の依頼（Forward そのものへの依頼と読める）

**Forward の種類**（ForwardKind）:
依頼で作る Forwarder が行う変換の種類の名前。何を渡して何が欲しいかで名付け、統計を更新しつつ Frame を作る、束から Perception を作る、の 2 つがある。
_Avoid_: 場面, Scene（呼ぶ側の状況の名前）, モード, フェーズ, 経路

**stack 軸**:
置き場から範囲で取った列（観測キー、行動）を時刻の順に重ねた軸。範囲で取った列は必ずこの軸を持ち、範囲の長さが 1 でも長さ 1 の軸になる。
_Avoid_: 時系列の軸, time axis, スタック次元

**束**:
基準点と範囲の指定で、直近の系列の置き場（`LaneTimeTensorStore` の実体）から切り出した値の組で、Perception を作る Forwarder の入力になる。キーは、範囲の指定が付けた束での名前で、置き場の列の名前と違ってよい。
_Avoid_: バンドル, バッチ（学習用のバッチと混同）

**範囲の指定**（SeriesRange）:
置き場の 1 つの列について、束での名前と、基準点（系列を取る lane と時刻の組）からの相対位置の最初と最後と、エピソードの開始より前の埋め方を書いたもの。同じ列を、違う名前で、別々の範囲で取れる。
_Avoid_: 窓, 枚数とずらし, アンカー（基準点の意味で）

**値のスケール**（ValueScale）:
観測キーの値のスケールが決まっているか（Scaled）、決まっていないか（Unscaled）の区分で、値に上下限があるかは表さない。キーを作る側が宣言し、正規化の対象は Unscaled のキーである。
_Avoid_: 尺度（scale の直訳）, Fixed / Unfixed, 正規化フラグ（加工の名前で表さない）

**probe**:
可視化のために experience / agent / network いずれかの source から、キーと index を指定して数値列を取り出すデータ抽出子。
_Avoid_: accessor, getter, sampler

**状態スイープ**:
選択された vector-type の観測キーから2成分を選び、格子状に走査して各点を Q ネットワークに通し、値をヒートマップ化する可視化手法。
_Avoid_: sweep heatmap, state grid scan

### 分類・データセット

**targets**:
分類データセットの各画像に付いた正解クラス ID（画像 1 枚に 1 個、長さ＝画像数）。observation の `vector` に載り、学習器の教師信号になる。
_Avoid_: labels, ground truth, y

**class_names**:
クラス ID から人間可読なクラス名への対応（長さ＝クラス数）。行動空間の `value_labels`（離散行動＝予測クラスの表示名）はこれを指す（各画像の正解 ID である targets とは別物）。
_Avoid_: labels, classes, categories

**DatasetKey**:
利用者が設定カタログで明示する、データセット実体の process 内 identity。同一 key は同一の manifest / cache を共有し、異なる key は設定が同じでも別実体。path 比較から identity を導出しない。
_Avoid_: dataset name, dataset id, path identity

**ImageDataset**:
process 内で共有される分類データセット実体（manifest / decode / pre-augment cache）。DatasetKey を identity として複数 Env から共有され、走査位置や乱数のような mutable 状態を持たない。
_Avoid_: data source, per-env dataset

**ImageDataSource**:
1 つの Env が専有するデータ供給機構（sampler / RNG / augment / collate）。mutable 状態を持つため定義上共有されず、カタログ identity を持たない（設定は Env 配下に置く）。共有されるのは参照先の ImageDataset だけ。
_Avoid_: shared source, source catalog, dataset

**Train ImageDataSource**:
ImageCls の学習系統に使う標準の ImageDataSource 定義。ImageCls は、使用する RunMode にかかわらず Train ImageDataSource と Eval ImageDataSource の両方が特定されていることを前提とし、両者が同じ ImageDataset を明示的に参照することも許容する。
_Avoid_: main source, default source, train dataset

**Eval ImageDataSource**:
ImageCls の評価系統に使う標準の ImageDataSource 定義。ImageCls は、使用する RunMode にかかわらず Train ImageDataSource と Eval ImageDataSource の両方が特定されていることを前提とし、両者が同じ ImageDataset を明示的に参照することも許容する。
_Avoid_: eval tag source, configured eval source, eval dataset

**ImageCls Dataset pair**:
標準の Train ImageDataSource と Eval ImageDataSource が参照する、1つの画像分類問題を構成するImageDatasetの組。同じImageDatasetを両側から参照することもできるが、入力shapeとclass_namesを含む観測・行動契約は一致しなければならない。
_Avoid_: train/eval catalog, dataset profile, paired source

**epoch**:
データセットを一巡（全サンプルを 1 回ずつ）走査する単位。train は毎 epoch シャッフルし直す（一巡ごとに scalar `epoch_count` が進む）。「データ被覆」の関心であり、metrics を区切る窓（episode）とは別軸で、両者を等値にしない。eval の episode は「eval 1 回の採点区間」であり、`eval_window.mode=full`なら1 epochと一致し、`rotating`なら複数windowをかけて一巡する。
_Avoid_: pass, round, sweep

**eval window**:
eval の accuracy 1 点を作る採点区間。`eval_window.mode=full` なら全件 1 周、`rotating` なら `eval_window.rotating_size` 件ずつカーソル継続で消化する（複数 window で全件を一巡）。`rotating_size`は非選択中もrotating方式の完全な設定として保持され、未設定状態を持たない。データ被覆の単位である epoch（dataset cycle）とは別軸。Env はこの区間の終端を全 lane 同時の episode 終端（done）へ翻訳して報告する。lane は window の slice であり、lane 0 だけを代表にしない。
_Avoid_: eval episode 長, eval バッチ, サンプル数（size と区別）

**accuracy**（env scalar キー）:
直近に確定した採点サイクルの正解率。サイクル＝train は epoch（wrap で確定、初回 wrap 前は NaN）、eval は eval 1 回分（終端で確定）。境界で snapshot し `GetScalar("accuracy")` は常に snapshot を読む。per-lane の窓値（旧 episode 単位 stream キー）は持たない。
_Avoid_: episode_accuracy, pass_accuracy, batch_accuracy

### 可塑性・表現統計

**srank**:
バッチ特徴行列 (N, D) の特異値の累積寄与が 1−δ に達する最小本数。上限は min(N, D) で、ランク崩壊の直接指標として読む。観測δは0.01 / 0.05 / 0.20で、無印のsrank keyは既存Runとの比較用にδ=0.01を表す。
_Avoid_: effective rank（δ 規約を伴わない多義語）, rank

**dormant unit**:
バッチ平均絶対活性を層平均で正規化したスコアが τ 以下のユニット。τ=0.025 が dormant、τ=0 が dead（dead は dormant の部分集合）。
_Avoid_: dead neuron（τ=0 の dead と τ=0.025 の dormant を区別しない呼び方）

**部分 forward**:
NetworkBody のトポロジカルソート済み branch 列から、対象 branch の依存閉包だけを実行して打ち切り、実行済み state を返す測定専用 forward（ForwardUpTo）。NoGrad + eval mode 固定で、学習経路の数値系列に影響しない。
_Avoid_: partial forward（表記ゆれ）, probe forward, feature forward

**final feature branch**:
観測から計算された特徴が 1 本に集約される、feature 側の最後の branch。τ や行動などの条件が合流する前にあり、依存閉包の学習パラメータが feature、外が readout になる。慣習名は main_feature。
_Avoid_: main_feature（既定値の名前であって概念名ではない）, penultimate（IQN では head 直前でない）, feature key（旧称）

**weight norm 分割（feature/readout）**:
final feature branch の依存閉包に属する学習パラメータを feature、閉包外 branch と head の学習パラメータを readout とする二群分割。各群の一括 L2 を、activation の feature norm と区別して扱う。
_Avoid_: feature norm（activation側との混同）, body/head 分割

**実効重み**:
Spectral Normalization 適用層で forward が実際に使う正規化後の重み。optimizer が更新する生パラメータとは区別し、SN 下では生ノルムが制約されず実効側だけが正規化で抑えられる。SN 非適用層では生パラメータと一致する。
_Avoid_: normalized weight（手法名の Weight Normalization と紛れる）, W_eff（記号は文書内の式でのみ使う）

**attention エントロピー**:
TransformerEncoder の層で、各 head の各クエリの attention 分布のエントロピーを ln n（n は有効な token の数。token のマスクが無ければ系列長）で割り、n が 2 以上の sample の有効な token のクエリの全部を、head と sample をまたいで同じ重みで平均した値。1 が一様、0 が 1 トークンへの集中。
_Avoid_: 反復エントロピー（ノイズ probe の行動頻度の指標）, attention collapse（現象の名前であって指標ではない）, 注意エントロピー（表記ゆれ）

**層平均**:
1 つの層の中の要素をまとめた平均。attention エントロピーでは head・クエリ・sample、dormant unit ではユニットについて取り、層をまたいだ平均ではない。
_Avoid_: 層内平均（表記ゆれ）

### 方策更新統計

**policy churn**:
同じ状態集合に対して、1 回の learner update の前後で expected Q の greedy 行動が変わった割合。表現の健全性ではなく、更新による方策の落ち着かなさを表す。
_Avoid_: plasticity churn（可塑性指標と混同）, action churn（探索行動の変化とも読める）, policy drift（複数 update にまたがる変化と混同）

**target policy disagreement**:
同じ状態集合に対して、online network と target network の expected Q の greedy 行動が食い違う割合。target の遅れを方策空間で表し、target network 自身の update 前後 churn とは区別する。
_Avoid_: target churn（target update 前後の変化と混同）, policy churn target（online update 前後の指標と混同）, target lag（値・Q差・時間のどれを指すか曖昧）

### 勾配統計

**勾配ノイズスケール**:
1 回の更新の勾配について、サンプルごとのばらつきの合計 trΣ を平均の向きの大きさ ‖G‖² で割った値で、信号とノイズが同じ大きさになるバッチの大きさを表す。更新自身の batch を小バッチに分けて推定し、NoisyNet の ε は更新と同じ 1 抽選に固定した条件付きの値（Adam 版は 1/(√v̂+ε) で前処理した勾配で測る）。
_Avoid_: ノイズスケール（NoisyNet の ε・ノイズ probe と紛れる）, 臨界バッチ（曲率を含む別の量）, 勾配ノイズ（ばらつきそのもの trΣ と紛れる）

### ソース構成

**公開ヘッダ**:
ライブラリが、ほかのライブラリと実行体に読ませるヘッダ。基盤の外で書けると宣言した拡張点の interface・部品・登録口を置く。

**内部ヘッダ**:
ライブラリ自身と、その単体テスト、テスト用の口の実装だけが読むヘッダ。

**テスト用の口**:
ライブラリが、テストのためだけに出すヘッダと補助。テスト実行体だけが使え、製品のコードからは使えない。
_Avoid_: テストユーティリティ, テストサポート

**Agent の系統**:
共通部品を分け合う Agent の実装の括り。DQN 系、PPO 系、MuZero 系など。
_Avoid_: ファミリー

### 開発の工程

**RFD**:
Request for Discussion。1 回の変更について、開発者と AI がグリルで決めたことを、要求から設計の契約まで、AI がそのまま実装し確かめられる形で書き、理由と退けた案も残す文書。番号は 0 埋めの 4 桁で、コミット・課題・テストをつなぐ。
_Avoid_: PRD（本来は製品の要求書を指す。RFD0195 より前の記録とコミット件名には残る）
