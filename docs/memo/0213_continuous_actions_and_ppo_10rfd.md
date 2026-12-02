# RFD0213 連続行動の受け渡しと LunarLander の PPO

> 2026-12-01 起票（暫定）。質疑を省き、設計の既定を §3 の未決表に置く。
> 起点は開発者の発言（2026-12-01）「…連続行動PPOが無難かと。」「両方作る（既定は clip）」「勧める 4 件を入れる」。この 4 件は §6 の表の第 2〜5 行を指す。

## 1. 目的と範囲

連続値のエンジン出力を PPO が選び、LunarLander が受け取り、実行した出力と評価報酬を Runner で確認できるようにする。現行の [Env 契約](../../src/core/base/include/anet/rl.hpp) は次元ごとの範囲を記述できるが、単体 Env に渡せる値は整数 1 個である。[PPO Actor](../../src/algo/ppo/src/ppo_actor.cpp) も logits から選んだ整数を学習と Env に共用する。連続時は分布から引いた元の値を学習用に保持する必要がある。

1 体ずつ Box2D を進める Env と、複数 lane を 1 回の tensor 演算で進める Env のどちらも対象にする。後者は 4 次元で次元ごとに範囲が異なる例で確かめる。学習成績は Greedy 評価の平均エピソード報酬で測る。

行動の形、逐次・並列の結果と aux、末尾の価値の二重計算、離散 entropy の非有限勾配も今回解決する。初回は離散 LunarLander DQN と CartPole PPO、末尾の価値計算の修正後は CartPole PPO に同じ条件での一致を要求する。離散 entropy の修正後は同じ PPO で差の有無と内容を記録する。

SAC と連続 Replay は「別の関心」であるため、経験を再利用する学習器を作るときに扱う。Actor と Critic に異なる観測を渡す案、連続行動を次の観測に入れる案は、ともに「実験の結果が要る」ため、現在の観測で不足することを示す実験結果が出たときに扱う。離散を一律に長さ 1 のベクトルへ移す案は DQN と既存 Env の振る舞いを保つという制約に抵触する。連続 CartPole は最大出力の選択だけで解けるため、学習の正しさの判定には使わない。

## 2. 前提

|番号|種類|内容|出典|確かめ|
|---|---|---|---|---|
|P1|既存実装|単体の離散 Env と、バッチを直接実装する Env の両方を Factory で組み立てる。|[env.hpp](../../src/core/base/include/anet/env.hpp)|対象外|
|P2|既存設計|PPO が rollout を使い切り、分布の計算は core、Head と更新は PPO 系に置く。|[RFD0209 §11](0209_ppo_family_and_on_policy_core_parts_10rfd.md)|対象外|
|P3|既存実装|anet の LunarLander は独自の力、接地判定、報酬を持つ。|[LunarLanderEnv.cpp](../../src/env/lunarlander/src/LunarLanderEnv.cpp)|対象外|
|P4|外部仕様|連続 LunarLander は主・横の 2 入力を独立に受ける。|[Gymnasium 実装](https://github.com/Farama-Foundation/Gymnasium/blob/main/gymnasium/envs/box2d/lunar_lander.py)|対象外|
|P5|参照設定|RL Zoo の連続版は 16 環境、100 万遷移で訓練する。|[RL Zoo PPO](https://github.com/DLR-RM/rl-baselines3-zoo/blob/master/hyperparams/ppo.yml)|対象外|
|P6|実験結果|anet の連続版が 3 seed で報酬 200 に届く設定。|欠け|対象外|

## 3. 未決表

優先順位は、あとでグリルする際に呼び出し側へ波及しやすい順を示す。

|番号・論点|暫定の既定|理由・依存|優先|
|---|---|---|---|
|U1 単体 Env の口|共通の SingleEnv に Reset と問い合わせを置き、離散と連続を派生させる。逐次とプールは lane の結果を組み立てる処理を共有する。|P1。開発者の発言「案Aで良いんだけど、LunarLanderの作りとしては、コア部分は共通実装で、SingleDiscreteEnv 版とSingleContinuousEnv 版が差分クラスとして出来る感じ？」。発言の「案A」はこの行の型別 Step を指す。離散の Step と既存 Factory の呼び元を維持できる。|1|
|U2 行動の変換|clip と tanh を用意し、clip を既定にする。Actor 出口で各次元を Env の min/max に写す。info の policy_sample に変換前の値を保存する。|P2。クリップ結果から元の値を復元できず、tanh の逆算も端で不安定になる。|2|
|U3 分布の口|抽選・決定的な値・log 確率を共通化し、解析的 entropy は拡張に置く。tanh の entropy は現在の方策から再パラメータ化して引いた標本で推定する。|P2、U2。旧方策の標本で新方策の entropy を測ると交差エントロピーになる。|3|
|U4 行動の形|離散は int64 の単体スカラーとバッチ [B]。連続は float32 の [A]、[B,A]、rollout では [T,B,A]。log 確率は次元間の和で 1 遷移に 1 個。|P1、U2。混合範囲の tensor をバッチのまま更新できる。|4|
|U5 表示・強制|Trace と画面に Env 単位の実行値を次元名とともに表示する。離散番号を強制する矢印操作は連続 Env で無効。プログラムから連続 Actor に離散強制が届けば明示的に失敗する。|U4。整数をスロットルとして解釈すると、表示と実行値を取り違える。|5|
|U6 LunarLander|LunarLanderEnv と LunarLanderContinuousEnv を別の class_id にし、共通の物理・報酬・描画情報に入力を渡す。既存の環境設定を両 Factory で読む。連続版で obs_include_action=true は構築エラー。|P3、P4。離散番号の one-hot 観測には連続版で対応する値がない。|6|
|U7 評価|学習と確率的評価は各 Actor の乱数源で抽選。Greedy は Gaussian の平均に選んだ変換を適用し、乱数を消費しない。|U2、U3。評価間で方策の代表値と探索を区別できる。|7|
|U8 メトリクス|rollout 全遷移の実行値の平均・母標準偏差、学習した log 標準偏差、端に達した割合を次元別に記録し、EMA を用意する。tanh の entropy は推定と明記する。|U2、U3、U7。飽和と探索幅の縮小を別々に判断できる。|8|
|U9 正規化|最初は既存の 8 成分の観測と元の報酬で測る。必要なら設定で利用できる既存の変換だけを試し、評価の報酬は元の単位を使う。|P3、P5、P6。CleanRL の正規化は全環境に適用されるが、Zoo の当該設定は指定しない。|9|
|U10 学習設定|16 lane、1024 step、ミニバッチ 1 個に 64 遷移（minibatch_count=256）、4 epoch、γ=0.999、λ=0.98、entropy 係数 0.01、学習率 0.0003、比の clip 幅 0.2、log 標準偏差初期値 0。|P5、P6。参照設定の収集量を合わせ、初回の比較点を明確にする。|10|
|U11 aux の範囲外|lane の指定が上限以上なら空の一覧。全 lane 指定では既存の null の飛ばし方を維持する。終了数は done と truncated の論理和を数える。|P1。逐次・プールの同じ契約を保ち、上限外の未定義動作を解消する。|11|
|U12 末尾の打ち切り|次の観測の価値を末尾で 1 回だけ計算し、打ち切りと末尾の bootstrap に共用する。done が優先する。|P2。値と重みが同じ時点での二重 Forward を除ける。|12|
|U13 離散 entropy|確率 0 の寄与とマスクの勾配を 0 とする。通常入力と同じ seed の結果差を単独の修正で測る。|P2。0 の対数を逆伝播する経路を除く必要がある。|13|
|U14 方策 Head の置き場|PPO の専用 Head は ppo_heads に置く。|P2、U2、U3。学習可能な標準偏差を持つため、RFD0209 §7.8 の専用 Head を分ける条件が成立する。既存の ppo_network_model に同居させる案との比較は §4.2。|14|

## 4. 方式の比較と実装契約

|方式|処理の費用|保守と呼び出し元|
|---|---|---|
|現行の整数 Step|各 lane の整数 1 個|既存 Env をそのまま使える。連続を表せない。|
|U1 の型別 Step|連続 tensor の CPU 転送はバッチごとに高々 1 回。各 lane の値は借用する。|既存の離散 Step の実装はそのままで、Factory の段階で型が決まる。|
|離散と連続を共用する引数|分岐と仮想呼び出しが lane ごとに入る。|SingleDiscreteEnv の参照は src 下の本体・テストを含む 21 ファイル。引数を変えると既存 Env も追随する。|
|BatchEnv だけで連続を実装|まとめて動く Env では転送を省ける。|単体の物理 Env ごとに逐次、並列、自動リセットを実装することになる。直接バッチ型ではこの口を使う。|
|clip|Gaussian の log 確率と entropy を解析式で求める。|Env で同じ端点に写る異なる標本も、学習時には区別する。CleanRL の PPO と同じ構成。|
|tanh|各次元に tanh と対数ヤコビアン補正。entropy は新しい標本を 1 回使う。|変換前の標本を保存すれば極端な値でも逆変換を避けられる。|

Gymnasium は単一の Step と空間記述を組み合わせ、EnvPool は task ID からバッチ環境を選ぶ。TorchRL の Bounded は次元ごとの下限と上限を持つ。anet では既存の単体 Env を移行する費用と、異なる範囲をバッチで扱う利点を別々に評価した。[Gymnasium](https://gymnasium.farama.org/environments/box2d/lunar_lander/)・[EnvPool](https://envpool.readthedocs.io/en/latest/content/python_interface.html)・[TorchRL](https://docs.pytorch.org/rl/stable/reference/generated/torchrl.data.Bounded.html)・[CleanRL](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_continuous_action.py)

### 4.1 Env の契約（U1・U4）

単体 Env が受ける行動は Step 呼び出し中のみ有効。Factory は離散版と同じ設定・seed・名前・run mode から連続 Env を返す。EnvRepository に登録し、BatchEnvBuilder が逐次またはプールを選ぶ。直接バッチ型は BatchEnvFactory から組み立てる。どちらも EnvSpec を唯一の行動仕様とする。

### 4.2 分布と境界（U2〜U8）

PPO の方策 Head は `ppo_heads.hpp` と `ppo_heads.cpp` に置く。`GaussianHeadFactory` が特徴の幅に合わせて `GaussianHead` を作り、`NetworkModel` が方策と価値の Head を組み合わせる。物理、分布、更新の各処理はそれぞれ既存の機能グループに置く。

Head は各次元の平均と、学習可能で状態に依存しない log 標準偏差を出す。両者を optimizer、保存、再読込、評価 Actor の同期の対象に含める。分布は通常の標本と代表値を同じ変換前座標で返す。clip は標本をそのまま採点し、tanh は各次元の正規 log 密度から `2*(log(2)-u-softplus(-2*u))` を引く。位置と範囲への一次変換が寄与する定数は新旧の比で消える。entropy の表示は正規化座標に統一する。

元標本は Gaussian から得た変換前の値（policy_sample）、実行値は Env に渡す行動値を指す。Actor は clip または tanh の結果 y を各次元の下限 l と上限 h に対し `l+(y+1)*(h-l)/2` で写す。有限な float32 の上下限を認め、端点を含む区間内の有限値を返す。Env に渡す行動と学習用の標本を分け、旧方策と新方策は同一標本を採点する。連続設定は `PPOAgent.policy.continuous.transform`（clip/tanh）と `PPOAgent.policy.continuous.log_std_init`（分散とその逆数を float32 の正の有限値で表せる値。標本の生成と再採点に余裕を持たせる）を使う。空・不明な方式、次元数 0、有限でない境界、または l >= h の境界は構築エラー。Step で dtype・形・範囲・有限性が不正な入力は物理を進める前に失敗する。空、型違い、未知の transform、非有限または上記の値域外の log_std_init は離散・連続とも設定読込時にエラーとする（ADR 0091）。離散方策では連続用の値を行動計算に使わない。

LunarLander は主入力が正なら出力 (x+1)/2、それ以外は停止。横は絶対値が 0.5 を超えると符号と絶対値を使い、それ以外は停止する。左右と主は同時に働く。燃料の罰は主出力の 0.30 倍と横出力の絶対値の 0.03 倍の和。Gymnasium と共通なのはこの入力・燃料契約である。anet は世界座標で力とトルクを加え、各 step に −0.01、着地・墜落は報酬に ±100 を加算する。Gymnasium は噴射点に力積を加え、終端で報酬を ±100 に置く。anet の打ち切りは limit_step（C++ 初期値 1000）で、終了を優先する。

#### クラス一覧

> 従えない事情があれば、実装する側が理由を実装計画に書いて変えてよい（質問しない）。ただし、一覧に無い機能グループを新しく立てるときは、作る前に開発者に確かめる。

|名前|区分|責務|置き場（機能グループ）|
|---|---|---|---|
|SingleEnv、SingleContinuousEnv、SingleContinuousEnvFactory|新規|単体 Env の共通操作、連続行動の受け渡し、連続 Env の生成を分担する。|core の rl|
|ActionSpec、SingleDiscreteEnv|変更|連続の行動の形を返し、離散の Step と共通操作を両立する。|core の rl|
|SingleBatchEnv とその Result・ResetResult・StepResult|新規|複数の単体 Env の結果を組み立て、lane ごとの終了と aux を保持する。|core の env|
|DiscreteBatchEnvBase、VectorizedDiscreteBatchEnv、ThreadPoolDiscreteEnv、EnvRepository、BatchEnvBuilder|変更|型に合う単体 Env を登録して組み立て、逐次・並列で進める。|core の env|
|ActionDistribution、CategoricalDistribution|変更|方策標本の共通操作と、離散 entropy の有限な勾配を提供する。|core の distribution|
|EntropyActionDistribution、DiagGaussianDistribution、TanhDiagGaussianDistribution|新規|解析的 entropy の口、対角正規分布、tanh 補正付きの採点を担う。|core の distribution|
|GaussianHead、GaussianHeadFactory|新規|連続方策の平均と学習可能な log 標準偏差を出す Head を生成する。|PPO の ppo_heads（U14 方策 Head の置き場）|
|SingleExperience、BatchExperience、BatchActionInfo|変更|単体経験への切り出しで各成分を保持し、Trace に実行値を返す。|core の rl|
|PPOAgentConfig|変更|連続方策の変換と log 標準偏差の初期値を読み、値域を検査する。|PPO の ppo_config|
|TensorVectorProbe|変更|行動の次元名と範囲を用いて表示の成分を選ぶ。|core の probe|
|NetworkModel、Actor、Learner、UpdateResult、PPOAgent|変更|Head の合成、標本の取得と範囲変換、再採点、rollout 統計、行動仕様の検査を分担する。|PPO の ppo_network_model・ppo_actor・ppo_learner・ppo_agent|
|LunarLanderWorld、LunarLanderBase|新規|物理・報酬と描画用の状態を共有し、単体 Env の共通操作を委譲する。|LunarLander の LunarLanderEnv|
|LunarLanderEnv、LunarLanderEnvFactory|変更|既存の行動番号をエンジン出力に変換する単体 Env を作る。|LunarLander の LunarLanderEnv|
|LunarLanderContinuousEnv、LunarLanderContinuousEnvFactory|新規|2 次元のエンジン入力を受ける単体 Env を作る。|LunarLander の LunarLanderEnv|
|LunarLanderContinuousViewCreator|新規|連続版の環境名にも共通の表示を割り当てる。|LunarLander の LunarLanderView|
|EvalPanel、EvalTracePanel|変更|連続行動の各成分を表示し、離散専用の強制入力を制限する。|Runner の EvalPanel・EvalTracePanel|

#### 機能グループの見込み

|観点|PPO 専用 Head を分ける（U14 方策 Head の置き場の暫定の既定）|既存のモデル組み立てに置く案|
|---|---|---|
|置き場と責務|anet-algo-ppo 内部の ppo_heads.hpp / ppo_heads.cpp。方策の出力と学習可能なパラメータを管理する。|同ライブラリ内部の ppo_network_model.hpp / ppo_network_model.cpp に組み立てと出力をまとめる。|
|今回と今後|GaussianHead と GaussianHeadFactory が今回の対象。RFD0209 §11 の拡張例は既存の ppo_network_model に置く。今回は学習可能な標準偏差を持つため、同 RFD §7.8 の専用 Head を分ける条件を採る。後続クラスの予定はない。|今回の 2 クラスを NetworkModel と同居させる。独立した Head の変更にも組み立て側を開く。|
|責務の境界|Gaussian の密度と抽選は core の distribution、Network の合成は既存の ppo_network_model が受け持つ。|近い既存グループは ppo_network_model。合成と Head の内部状態の変更理由が異なるため、今回は分ける。|
|分類・設計|[カテゴリ表](../../reports/tools/categories.json) の既存行 326_ppo（Topic #19）のパス規則が両ファイルを含む。[PPO 設計](../design/230_ppo_agents.jp.md) §3 の専用 Head の節に出力と所有者を書く。|同じカテゴリと設計文書の §3 にまとめる。|

### 4.3 移行対象

core の rl・env・distribution と経験の切り出し、PPO の config・NetworkModel・Actor・Learner、LunarLander の Env・Factory・view、Runner の eval・Q 表示・キー入力と Trace の数値取得、PPO・LunarLander のサンプル設定とテストを移行する。Q 値の無い方策は Q 値を表示せず、実行値を連続値として読めるようにする。Replay は GetShape に従う確保の形のみ確認する。過去の Run・実験記録・ADR は当時の形式を保持する。現用の離散クラス名、設定、checkpoint の契約を保つ。

ppo_heads の新設は既存カテゴリ 326_ppo の規則で分類できるため、カテゴリ表の差分は生じない。PPO 設計 §3 に専用 Head の節を追加する。

設計文書は [拡張点の表](../design/010_framework_overview.jp.md)、[Env](../design/120_environments.jp.md)、[方策ベースの部品](../design/115_on_policy_learning.jp.md)、[PPO](../design/230_ppo_agents.jp.md)、[Run ガイド](../design/020_user_guide_run.jp.md) が対象。各ページに追加するのは、順に Factory の登録口、行動の形と範囲、分布の座標、rollout と診断、設定と操作である。

## 5. 受入

|項目|対象・方法|判定|
|---|---|---|
|A1 離散の無回帰|Debug 既定スイート。Release・CPU・決定論・seed 1 で変更前と後の離散 LunarLander DQN と CartPole PPO を同じ設定で全点照合。|初回は双方が一致。U12・U13 は PPO に関係する修正で、以降の比較対象は CartPole PPO。U12 単独修正の後は一致。U13 の後は差が出た tag、初出 step、最大差、評価値の範囲を記録する。|
|A2 分布|CPU/CUDA で正規密度・entropy を解析値と比較。tanh は数値微分との照合と極端な標本の逆伝播。|各行に 1 値。FP32 の解析値比較は絶対誤差 1e-5、有限差分（刻み 1e-3）は絶対誤差 2e-3。極端な値の log 密度と勾配は有限。|
|A3 単体 LunarLander|同一初期状態から主の 0 とその直上、横の ±0.5 とその外、同時噴射を入力する。逐次・並列と不正入力も試す。|U4 の形・型、U6 の出力・燃料・終了、範囲外拒否が一致。|
|A4 学習|報酬が内部の最適点で最大になる小環境で clip と tanh を CPU の明示実行テストにする。|seed 123、16 lane × 16 step の rollout を 40 回更新した後の決定的評価が更新前を上回る。|
|A5 成績|連続 LunarLander、clip、CPU、seed 1〜3。評価は Greedy と抽選別に記録する。|各 seed の最後の Greedy 評価セッション 5 回の平均が 200 以上ならその seed の目標達成。NaN または 5 回未満は未達。3 seed 全てが達成なら成績の受入合格。未達でも試行の記録は完了できる。|
|A6 直接バッチ|異なる範囲を持つ 4 成分の直接バッチ Env で rollout と更新を 1 回通す。|各成分がその範囲内、採点の形が [B]、更新が有限。|
|A8 表示・入力|連続 LunarLander の Runner で Trace と矢印操作、4 次元の直接バッチテストで Actor の強制指定を確認する。|Trace は実行値と一致し、矢印で強制されず、Actor は離散の強制指定を拒否する。|
|A7 監査課題|§6 の 4 件を可視テストで検証する。|マスク位置の勾配 0 と有効成分の有限性、形 {A}、終了・継続混在時の保持と aux、末尾の次観測 Forward 1 回を各々確認。|

A1 は同じ起点の実行体を使い、初回の双方一致を U12 の着手条件にする。U12 の一致を確かめて最後に U13 を直す。A5 は 1 seed あたり最大 300 万遷移か 1 時間の早い方まで。同時最大 3 本。初回・再試行とも、同一の学習設定で seed 1〜3 をすべて実行した 3 本を 1 組とする。ある 1 組で 3 seed 全てが達成した場合だけ成績を合格とし、異なる設定から最良値を選ばない。U9・U10 を変更した再試行はこの組単位で最大 2 回とし、各 Run と設定を記録する。実時間と step/s は参考値。GPU は単体テストに限る。

比較対象は起動から 32,768 exp step で停止するまでに書かれたすべての scalar と trace。各 tag の固有の step 軸、lane、値、重複件数を [比較スクリプト](../../src/core/base/testdata/rfd0097/compare_metrics.py) の既定で比較する。実行速度と資源を表す 90_perf/・91_resource/・92_resource/ だけを除く。CPU・seed 1・決定論は config/run.txt の run.seed、json/agent.json と json/run.json の実効 device、config/backend.txt の backend.deterministic_algorithms で照合する。A5 は config/config_data.txt とモジュール設定で env.class_id=LunarLanderContinuousEnv、agent.class_id=PPOAgent、PPOAgent.policy.continuous.transform=clip、CPU、各 Run の seed を全条件で確認する。初回は PPOAgent.rollout.length=1024、PPOAgent.learner.minibatch_count=256 と U9・U10 の既定値を照合する。再試行はその組で宣言した設定と各 seed の実効設定を照合する（rollout 256、minibatch_count 64 の組を含む）。

A6 は異なる元標本 2 と 3 がともに clip で上限になる例を使い、実行値は一致、保存した標本と各 log 確率は異なることを確かめる。tanh は元標本 20 と 30 で端に丸まっても同じ検査をする。更新直前の同一方策による再採点と保存した旧 log 確率の誤差は 1e-5 以内。A6 の直接バッチ Env で各次元の端の割合も照合する。正規化した実行値の絶対値が 0.999 以上の遷移数を rollout の全遷移数で割る。

A8（表示と入力）の Trace と矢印は連続 LunarLander の Runner で確認する。Trace は同じ Step の event.experience.action の各次元と一致し、eval pane への矢印入力で実行値と表示が手動指定されないことを確かめる。強制指定の拒否は 4 次元の直接バッチ Env を使い、連続 Actor の公開 API に離散の強制指定を直接渡すとエラーになることを確かめる。

## 6. 課題の対応表

|課題・題|area|現行コードの根拠|対応|受入|
|---|---|---|---|---|
|[issue-20261201-4ffeb3 連続 LunarLander の PPO](../management/issues/issue-20261201-4ffeb3.md)|320_env_core、326_ppo|[Actor の MakeAction](../../src/algo/ppo/src/ppo_actor.cpp)、[単体 Env 契約](../../src/core/base/include/anet/rl.hpp)|U1〜U10、U14|A1〜A6、A8|
|[issue-20261103-b2a0b1 連続行動の形](../management/issues/issue-20261103-b2a0b1.md)|318_rl_core|[ActionSpec::GetShape](../../src/core/base/include/anet/rl.hpp)|U4|A6、A7|
|[issue-20261111-006d9a lane の結果と aux の重複](../management/issues/issue-20261111-006d9a.md)|320_env_core|[逐次とプールの Step](../../src/core/base/src/env.cpp)|U1、U11|A1、A7|
|[issue-20261201-04e3b4 末尾の二重 Forward](../management/issues/issue-20261201-04e3b4.md)|326_ppo|[AppendIntake と UpdateFromRollout](../../src/algo/ppo/src/ppo_learner.cpp)|U12|A1、A7|
|[issue-20261201-14fade entropy の非有限勾配](../management/issues/issue-20261201-14fade.md)|321_agent_core、326_ppo|[CategoricalDistribution::ComputeEntropy](../../src/core/base/src/distribution.cpp)|U13|A1、A7|

## 7. グリルの材料

### 公開ヘッダの草案（U1・U3・U4）

```cpp
namespace anet::rl {
    class SingleEnv : public Module {
    public:
        virtual const std::string& GetName() const = 0;
        virtual RunMode GetRunMode() const = 0;
        virtual EnvSpec GetSpec() const = 0;
        virtual std::shared_ptr<const SingleResetResult> Reset() = 0;
    };
    class SingleDiscreteEnv : public SingleEnv {
    public:
        virtual std::shared_ptr<const SingleStepResult> Step(int64_t action) = 0;
    };
    class SingleContinuousEnv : public SingleEnv {
    public:
        virtual std::shared_ptr<const SingleStepResult> Step(std::span<const float> action) = 0;
    };
    class SingleContinuousEnvFactory;
    class ActionDistribution {
    public:
        virtual ~ActionDistribution() = default;
        virtual torch::Tensor Sample(torch::Generator generator) const = 0;
        virtual torch::Tensor GetMode() const = 0;
        virtual torch::Tensor ComputeLogProb(const torch::Tensor& samples) const = 0;
    };
    class EntropyActionDistribution : public ActionDistribution {
    public:
        virtual torch::Tensor ComputeEntropy() const = 0;
    };
}
```
