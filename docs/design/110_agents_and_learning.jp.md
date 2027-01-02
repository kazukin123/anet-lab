# Agentと学習

> 主たる観点: 機能単位（Agent、Actor、Learnerの共通契約。処理工程を時系列で併記）

## 1. はじめに

### 1.1 目的

本書は、ANETの各Agent実装が従う`Agent`、`Actor`、`Learner`の共通契約と所有権を説明する。
具象アルゴリズムに依存せず、Runから行動選択と学習更新を利用する境界、新しいAgentを追加する際の拡張点を明確にする。

### 1.2 対象読者

- Agent実装を追加・変更する開発者
- Actor生成、学習更新、model同期の共通フローを確認する開発者
- Network、Optimizer、ReplayBufferなどの所有経路を確認するレビュー担当者

### 1.3 記載範囲

現行のAgent共通interface、`AgentBase`、factory、repository、登録済みAgentを扱う。
DQN固有の構成と学習方式は[DQN系Agent](200_dqn_agents.jp.md)、PPO系の構成と学習方式は[PPO系Agent](230_ppo_agents.jp.md)、方策ベースのAgentが使う共通部品は[方策ベースの学習の共通部品](115_on_policy_learning.jp.md)、ReplayBuffer内部は[ReplayBuffer](150_replay_buffer.jp.md)、Network内部は[ニューラルネットワーク](130_neural_networks.jp.md)を参照する。
将来設計や未実装案は規範仕様に含めない。

## 2. 基本概念と外部contract

### 2.1 Agent、Actor、Learner

- `Agent`はRunから利用する入口であり、ActorとLearnerを生成する。device取得、保存・読込、可視化用functionの公開境界でもある。
- [Agent::CreateStepDiagnosticsProvider](../../src/core/base/include/anet/rl.hpp) は step ごとの診断を担当する部品を作る。対応しない場合は空を返す。[可観測性](140_observability.jp.md)を参照。
- `Actor::MakeAction(step, state, options)`は`StepCounts`、`BatchState`、空の既定値つきの`MakeActionOptions`から`BatchActionInfo`を生成する。`Sync()`はActor固有のsourceから推論Resourceを強制同期する。
- [Actor::AttachSyncFollower](../../src/core/base/include/anet/rl.hpp) は Actor と一緒に同期する `ActorSyncFollower` を弱参照で受け取る。非対応なら `false` を返す。[同期の手順](100_runtime_and_configuration.jp.md#63-pipeline-train-step)と [DQN 系 Agent](200_dqn_agents.jp.md)を参照。
- `MakeActionOptions.nn_trace`は既定で偽。その回に真を渡したときだけ、対応するActorが行動forwardのnn_traceを作り、AuxDataへ入れる。偽ではcapture、env 0の切り出し、FP32化、cloneを行わない。非対応のActorは最初の要求だけWARNし、nn_traceを入れずに続ける。要求は呼び出しごとに渡し、ActorやNotifierへ登録しない。
- 同一Actor instanceの`MakeAction()`と`Sync()`は並行呼出ししない。必要な直列化はActorを利用するRunner側が守る。
- `Agent::CreateActor(const ActorRequest&)`は対象spec、device、seed、`actor_key`を受け取る。Agentは構築時に読んだtyped Actorカタログから名前を解決し、方策、network、cloneを選ぶ。未定義名や非対応clone、sharedのdevice不一致は生成前にfail-fastする。 評価と学習の Runner は `MakeAction` と `UpdateFromBatch` の例外に Runner 名、Env 名、`actor_key` を添え、元の文を残す。非同期の学習では次の step または `Shutdown` で結果を受け取るときに添える。
- `Agent::CreateActor()`はrequest内に対象Envの`BatchEnvSpec`と`EnvSpec`を受け取り、そのActorを生成できるかを具象Agentが判断する。通常の同一state/action契約には`EnvSpec::CheckSameStateActionSpec()`を使用できるが、異なるspecを扱えるAgentへ共通層が一律制約を課さない。
- `Learner`は`BatchExperience`を受け取り、0件以上の`BatchUpdateResult`を`BatchUpdateResultList`として返す。1回のExperience受入れが必ずparameter更新を発生させるとは限らない。
- `AgentBase`はdevice、Envのspec、共有mutexなど、複数Agentに共通する実行資源を保持する。

`Actor`と`Learner`は行動選択と学習更新の依存方向を分けるinterfaceである。ActorまたはPolicyからLearnerの内部状態を参照してはならない。

#### 有効な行

`BatchState::active` は lane ごとの bool 配列 `[N]` で、未定義なら全行が有効になる。`ReadActiveRows()` が型と `done` の行数を検査し、定義済みなら CPU 上の値を返す。Env と Runner はこの欄を設定しない。行動選択の state ではその Agent が手を決める行、経験の state ではその Agent の遷移がそろった行を示す。経験の next_state の印は参照しない。

基盤の外で書く Actor・Learner も、無効な行を扱うか、入口で `state.RequireAllRowsActive(呼び手の名前)` を呼ぶ。PPO・MuZero・ImageCls・Rainbow は無効な行で停止し、最初の lane を報告する。DefaultDQN の制限は [DQN 系 Agent](200_dqn_agents.jp.md) を参照。

複数の Agent を束ねる側は lane 数と順序を保ち、無効な行の観測と報酬を 0、各フラグと合法手マスクを偽にする。各 Agent の次の手番か終端までの報酬をまとめ、その行動を選んだときの情報と必要な優先度ヒントを添える。強制行動は手を決める側だけに渡し、打ち切りの次観測にはその Agent の合法手を残す。渡した経験は先読みが参照するので書き換えない。詳細は [RFD0225 §6.9](../memo/0225_active_rows_in_batch_state_and_default_dqn_10rfd.md) を参照。

#### 子ごとの経験と観測キーの要否

複数の Agent を束ねる側は、全キーの観測仕様で各子を組み立てる。二つの問い合わせは独立で、既定はどちらも `true`。副作用はなく、例外は伝播させる。

- 構築後に仕様にある各キーについて `Agent::NeedsObservation(const std::string& key) const` を聞く。答えは変わらない。Actor か Learner が読むキーは必要で、`false` のキーは行動用、経験の現在・次の観測からそれぞれ省いても結果と副作用が変わらない。仕様外の名前には `true` を返す。
- 全 lane 分をまとめて配るたびに、省略を検討する子には子専用の経験を作る前に一度、`Learner::NeedsExperience(bool uses_results) const` を聞く。更新結果を一部でも使う場合や、件数で評価・通知・ステップを進める場合は `true` を渡す。子と呼び手は配布中の答えを保つ。必ず更新する子には聞かなくてよい。
- 答えが `true` なら行数・順序・`active` とステップ数を保って更新し、使う結果を元の順に扱う。`false` なら子専用の抽出・組み立て・コピー・転送と更新を一緒に省ける。その後の行動・乱数・更新と保存内容は変わらない。保存内容の例外は、有効行のある次の更新までの、予定で決まる学習率と weight decay の値だけ。

全員が不要でも共有する経験と親の通知用の経験は保つ。学習停止や空の更新結果から要否を推定しない。[DefaultDQN の判定](200_dqn_agents.jp.md)も参照。単体の Runner は毎回更新し、診断と可視化を含めて全キーを渡す。旧版の引数なしの呼び出しと上書きには引数を追加し、外部の派生実装を含めて再ビルドする。

### 2.2 Actorカタログと生成

`run.train.actor`は既定`train`、`run.eval.[tag].actor`は既定タグ名で、`<Agent>.actor.[key]`を参照する。EvalPanelは参照する評価タグの指定を使う。Actor用seedは`actor/<Runner名>`から派生し、各Actorが独立した乱数・方策状態を持つ。RunModeはEnvの用途選択だけに残る。

強制行動はその回の `MakeActionOptions::forced_actions` で渡す。`ForcedActions::ByLane(lane, action)` は 1 lane を指定し、`ByMask(mask, actions)` は lane 数と同じ長さの bool と int64 のテンソルで指定する。印が真の lane にだけ行動が適用される。Eval Runner は Reset 前に指定の範囲を、Reset 後に Env の `action_mask` で合法かを検査し、遷移の `forced` を lane ごとに記録する。Actor が返した行動を Env が実行する。（[ADR 0083](../adr/0083-forced-actions-are-make-action-input-and-actor-output-is-executed-action.md)）

ActorはModuleでもあり、`Runner::GetActor()`とmetricsの`$actor`からepsilon・温度などを参照できる。方策スケジュールは`MakeAction`の学習側countsで進む。EvalRunnerは`Sync(source_counts)`で学習側countsを保持し、評価イベント自体のcountsは別に数える。

DefaultDQN は Env の1ステップ分の観測 spec から、同じ Builder で受入れ、可視化、行動選択、Sample の Forwarder を作る。Actor と Learner は Forwarder が要求する範囲で系列ストアと ReplayBuffer をそれぞれ構築し、得られる束の spec を Forwarder の入力と照合する。[Forwarder と Perception](135_forwarder_and_perception.jp.md#6-処理フロー)を参照。

### 2.3 StateとResource

Agent系の所有権は次の原則に従う。

- Network、Optimizer、ReplayBuffer、RNG、ConfigなどのResourceは、AgentをRun単位のlifetime ownerとする。DQN の probe 専用 RNG は、内側の Learner が Agent の基の seed と用途ごとの名前から構築して所有する。購読を設定し直しても作り直さない。
- 「Agent所有」はAgent classの直接fieldだけを意味しない。Agentが所有するLearnerやActorの配下へ配置しても、Agentのlifetime内に閉じていればよい。
- epsilon、EMA、warmup counterなどの可変Stateは、それを更新するコンポーネントが所有する。
- 特定Actorだけが使用するsnapshot NetworkはActor所有のprivate Resource、複数ActorとLearnerが参照するNetworkはAgent所有のshared Resourceとして区別する。
- Policyは推論に必要なResourceだけを参照し、Learnerへの逆依存やAgent module間の循環依存を作らない。

詳細な判断基準は[Agent実装の所有権ガイドライン](../ownership_guideline.md)を正本とする。

### 2.4 登録済みAgent

| `agent.class_id` | 位置付け | 詳細 |
|---|---|---|
| `DefaultDQNAgent` | 設定可能なDQN系Agent | [DQN系Agent](200_dqn_agents.jp.md) |
| `RainbowAgent` | DQN 系の共通部品の責務分担を確かめる2つ目の Agent。Run では使わない | [DQN系Agent](200_dqn_agents.jp.md) |
| `PPOAgent` | 方策を直接学ぶPPO系のAgent（離散行動）。rolloutをためて学ぶ | [PPO系Agent](230_ppo_agents.jp.md) |
| `MuZeroAgent` | MuZeroの試作実装 | 現行コードを参照 |
| `ImageClsAgent` | 共通Run/Agent contract上で画像分類を学習する実装 | 現行コードを参照 |

Runner が系統の公開初期化関数を呼んで登録し、`AgentRepository`がclass IDから`AgentFactory`を解決する。（[ADR 0079](../adr/0079-agents-live-in-per-family-libraries-outside-core-and-head-authoring-parts-are-public.md)）
公開初期化関数は、同じ関数が複数回呼ばれても登録を1回だけ行う。初回の登録が途中で失敗した場合は、以後の呼び出しも失敗する。Repositoryに同じclass IDのfactoryを直接登録すると例外になり、先に登録したfactoryが残る。

## 3. コンポーネント定義

| コンポーネント | 定義 |
|---|---|
| `AgentRepository` | process内のAgentFactory registry。class IDをfactoryへ対応付ける。[MarkUnusedConfigInventory](../../src/core/base/src/agent.cpp) は、選択中の Agent が使う範囲を除き、各 factory が宣言した設定を在庫として扱う |
| `AgentFactory` | EnvSpec、BatchEnvSpec、device、ConfigData、seedから具象Agentを構築するinterface。[GetConfigPrefixes](../../src/core/base/include/anet/rl.hpp) で読み取る設定の prefix を宣言する。既定は class ID |
| `DefaultAgentFactory` | `agent.class_id`と`agent.device`を解決し、登録済みfactoryへ構築を委譲する |
| `Agent` | Actor/Learner生成、device、保存・読込を公開する共通interface |
| `AgentBase` | device、Env情報、共有mutexを提供する基底実装 |
| `Actor` | BatchStateからBatchActionInfoを生成し、必要に応じて推論Resourceを同期するinterface |
| `Learner` | Experienceを受け取り、0件以上の更新結果を返すinterface |
| Agent Resource | Network、Optimizer、ReplayBufferなど、具象Agentが必要に応じて構成するResource |

## 4. コードマップ

| 領域 | 主なファイル |
|---|---|
| 共通contract | [rl.hpp](../../src/core/base/include/anet/rl.hpp) |
| Agent基盤・repository・factory | [agent.hpp](../../src/core/base/include/anet/agent.hpp)、[agent.cpp](../../src/core/base/src/agent.cpp) |
| DQN系 | [DQN系Agent](200_dqn_agents.jp.md) |
| PPO系 | [PPO系Agent](230_ppo_agents.jp.md) |
| 方策ベースの共通部品（行動の分布、advantageの推定） | [distribution.hpp](../../src/core/base/include/anet/distribution.hpp)、[advantage.hpp](../../src/core/base/include/anet/advantage.hpp)。[方策ベースの学習の共通部品](115_on_policy_learning.jp.md) |
| ImageCls | [image_cls_agent.hpp](../../src/algo/imagecls/src/image_cls_agent.hpp)、[image_cls_agent.cpp](../../src/algo/imagecls/src/image_cls_agent.cpp) |
| MuZero試作 | [muzero_proto_agent.hpp](../../src/algo/muzero/src/muzero_proto_agent.hpp)、[muzero_proto_agent.cpp](../../src/algo/muzero/src/muzero_proto_agent.cpp) |
| 初期登録 | [RunnerApp](../../src/apps/runner/src/RunnerApp.cpp) が系統ごとの公開初期化関数を呼ぶ。[InitDqn](../../src/algo/dqn/src/dqn.cpp)、[InitMuZero](../../src/algo/muzero/src/muzero.cpp)、[InitImageCls](../../src/algo/imagecls/src/imagecls.cpp)、[InitPpo](../../src/algo/ppo/src/ppo.cpp) |

## 5. 静的構造

```mermaid
classDiagram
direction LR

class AgentRepository {
  +Register(factory)
  +GetAgentFactory(class_id)
  +MarkUnusedConfigInventory(data, active_class_id)
}
class AgentFactory {
  +CreateAgent()
  +GetTargetAgentClassId()
  +GetConfigPrefixes()
}
class Agent {
  +CreateActor()
  +CreateLearner()
  +GetDevice()
  +Save(archive)
  +Load(archive)
}
class AgentBase
class Actor {
  +MakeAction(step, state, options)
  +Sync()
}
class Learner {
  +UpdateFromBatch(step, experience)
}
class AgentResource

AgentRepository o-- AgentFactory : 登録
AgentFactory ..> Agent : 生成
Agent <|-- AgentBase
Agent ..> Actor : 生成
Agent ..> Learner : 生成
Agent o-- AgentResource : lifetimeを束ねる
```

図は共通contractだけを表す。具象AgentはAgent自身、所有するLearner、または特定Actorの配下へResourceを配置できる。Network、Optimizer、ReplayBufferの存在や直接の保持関係は共通contractではない。

## 6. 処理フロー

### 6.1 Actor生成、行動選択、同期

```mermaid
sequenceDiagram
    participant R as Runner
    participant G as Agent
    participant A as Actor

    R->>G: CreateActor(actor_request)
    G-->>R: Actor
    loop Runner step
        R->>A: MakeAction(step_counts, batch_state, options)
        A-->>R: BatchActionInfo
    end
    opt 強制同期が必要
        R->>A: Sync()
        A-->>R: 同期完了
    end
```

Actor内部のObservation加工、Network forward、Policy、snapshot同期は具象実装の責務である。RunnerによるActor生成と同期の利用箇所は[実行基盤と設定](100_runtime_and_configuration.jp.md)、GUI Evalの同期は[アプリケーションとツール](160_applications_and_tools.jp.md)を参照する。

DefaultDQNのskip網は `skip.network_mode=action_out|action_in` で構成を選ぶ。action_inはaction入力のbindを必須とし、action_outはそのbindを禁止する。有効時だけskip網を構築し、無効時は設定値だけを検証する。IQNの既定入力はprimaryの融合済み特徴で、skip側のtaus bindは必須にしない。Jはenvが既定を持ち、実装既定は未指定（0）。明示1は許し、明示0以下は無効時も拒否する。

DefaultDQNのskip有効時は、Actorがlane別に継続行動・選択した長さ・残り回数を所有する。`episode_start`で継続を解除し、infoの`decision`で新しい判断を示す。RunnerのstepやEnvのframe skipは変えず、primaryのforwardも毎step行う。primary／skipのcloneと同期は同じAgentのロック内で行う。強制行動は `MakeActionOptions::forced_actions` で lane ごとに渡す。Actor は方策の選択を終えてから強制を反映し、その行動を Runner が実行する（[ADR 0083](../adr/0083-forced-actions-are-make-action-input-and-actor-output-is-executed-action.md)）。TempoRL では強制した step を長さ 1 の判断として記録し、その lane は次の step で判断し直す。 継続中の行動が最新の `action_mask` で合法でなくなると、直前で判断の窓を閉じ、その lane の行動と長さを選び直す。長さには mask を適用しない。

DefaultDQNのActorごとの `skip.max_length_mode` はfull・single・variableを選ぶ。full/variableは継続状態をActorが所有し、singleは毎step判断して方策の提案をそのまま使う。variableの整数ProfiledValueはMakeActionの学習側exp_stepで進める（評価側は直近Syncのcounts）。skip NetworkのforwardとJ本のauxはどのモードも維持する。幅と補助学習用の窓の組み合わせはAgentがカタログ全体に対して検証し、Runnerの用途を推測しない。具体的な契約は[DQN系列](200_dqn_agents.jp.md)のskip方策、確認手順は[RFD0104検証資材](../../src/core/base/testdata/rfd0104/README.md)を参照する。

### 6.2 Experience受入れと更新結果

```mermaid
sequenceDiagram
    participant R as TrainRunner
    participant G as Agent
    participant L as Learner
    participant N as Notifier

    R->>G: CreateLearner()
    G-->>R: Learner
    loop Train step
        R->>L: UpdateFromBatch(step_counts, experience)
        L-->>R: BatchUpdateResultList
        opt 更新結果が1件以上
            R->>N: Notify LearnEvent
        end
    end
```

`LearnEvent`を生成するのはLearnerではなく、更新結果を受け取ったRunnerである。LearnerがReplayBufferを使うか、1回の呼出しで何回更新するかは具象実装が決める。PPO系のLearnerは、経験をrolloutにためる間は空の結果を返し、rolloutが埋まった呼出しで、複数回の更新の結果をまとめて返す。

## 7. 設定・lifetime・エラー・性能特性

### 7.1 構築設定

- `agent.class_id`が具象AgentFactoryを選ぶ。
- `agent.device`は`auto`、`cpu`、`cuda`、`cuda:N`で対象deviceを指定する。既定は`auto`で、実効deviceは`json/agent.json`に記録する。
- EnvSpec、BatchEnvSpec、device、seed、ConfigDataはfactoryから具象Agentへ渡す。
- アルゴリズム固有設定は具象AgentのConfigが読み取る。存在する値の型変換失敗は共通`ConfigData`がfail-fastし、既定値はキー欠落時だけ使う。enum、範囲、組み合わせは各具象Configまたは再利用設定型の構築時validatorが検証する。
- Actorの方策・network選択・model複製有無は、`ActorRequest::actor_key`で参照するActorカタログ（`<Agent>.actor.[key]`）から具象Agentが解決する。RunModeは受け取らない。

設定一覧の正本は実際のConfig classと[apps/runner/config](../../apps/runner/config)であり、本書では全キーを複製しない。

### 7.2 lifetimeと同期

- Agentは1 Run内のResource lifetimeを束ね、Run終了後まで残る暗黙のglobal状態を増やさない。
- Train Actor、configured Eval Actor、EvalPanel Actorは用途ごとに生成される。共有ResourceとActor-private Resourceを区別する。
- AgentBaseの共有mutexは具象Agentがmodel更新・同期の境界に利用できるが、mutexの存在だけで全操作が自動的にthread-safeになるわけではない。
- 同一Actorの`MakeAction()`と`Sync()`を直列化し、shutdown時はActor/Learnerを利用するworkerを停止してからAgentを破棄する。

### 7.3 保存と読込

`Agent`は`Serializable`としてarchive APIを公開するが、基底実装の`Save()`と`Load()`はno-opである。保存対応の有無、Network・Optimizer・学習Stateなどの対象、互換性は具象Agentごとに文書化する。
checkpoint対応を追加・変更するときは、保存しないStateを明示し、復元後のstep、RNG、ReplayBuffer、Actor-private Resourceの初期状態を確認する。

### 7.4 エラーと性能

- 未登録class ID、EnvSpecとのshape・Action不整合、非対応deviceや設定組合せは構築境界でfail-fastする。
- Actor推論とLearner更新は高頻度境界であり、Network forward、optimizer、ReplayBuffer、device転送などの具象処理へ計測範囲を置く。
- model cloneと同期は一貫したsnapshotを得られる一方、copy時間と追加memoryを伴う。共有か複製かをRunModeごとに実測する。

### 7.5 scalar metric購読

`RunManager`は実際にattachしたscalar metrics定義を`ScalarMetricSubscription`へ変換し、学習開始前に`Agent::ConfigureScalarMetricSubscriptions()`へ1回渡す。購読はsource key、event、optional target、interval、runner scope、eval名を保持する。基底Agentはno-opであり、具象Agentは自身が所有するtrain-scope `LEARN` keyだけをfilterして、重いcaptureやprobeのON/OFFとcadenceを決める。購読が無いmetric処理は完全に不活性でなければならない。 DQN の内側 Learner は、購読の振り分け、検証、Resource の準備を分ける。固定指標の4群は `DiagnosticDemandTable` で gate と要求を共有し、plasticity のチャネルと attention の層別要求は固有構造を保つ。

## 8. テストと拡張時の確認事項

公開の拡張点は[フレームワーク全体概要の拡張点の表](010_framework_overview.jp.md#43-拡張点)を参照。

共通のfactory登録とRunner連携は[init_test.cpp](../../src/core/base/src/init_test.cpp)と[trainer_test.cpp](../../src/core/base/src/trainer_test.cpp)、アルゴリズム内部は各具象Agentのtestで確認する。Actorカタログの公開契約test `[rfd0061]` と、設定改名・カタログ移行の比較手順は[testdata/rfd0061/README.md](../../src/core/base/testdata/rfd0061/README.md)を参照する。

Agentを追加・変更する場合は、少なくとも次を確認する。

1. 系統の公開初期化関数から `RegisterAgentFactory` を呼び、一意な class ID で factory を登録する。 class ID と異なる prefix の設定を読む Agent は、factory で [GetConfigPrefixes](../../src/core/base/include/anet/rl.hpp) を上書きする。
2. EnvSpec/BatchEnvSpecとのshape・action数の整合を構築時に検証する。
3. Trainと各Eval用途について、Actorの共有・複製・`Sync()`契約を定義する。
4. `UpdateFromBatch()`が更新なしを空listで表し、1件以上の結果を正しい順序で返す。
5. ActorまたはPolicyからLearnerへの逆依存を作らない。
6. StateとResourceの所有者を[Agent実装の所有権ガイドライン](../ownership_guideline.md)に合わせる。
7. 保存対応の有無、保存対象、非保存State、互換性を明示してtestする。
8. metric、可視化、error、性能計測を共通interfaceへ無理に混在させず、既存のProvider・Observer・profile境界へ接続する。

## 9. 関連文書

- [フレームワーク全体概要](010_framework_overview.jp.md)
- [実行基盤と設定](100_runtime_and_configuration.jp.md)
- [環境](120_environments.jp.md)
- [ニューラルネットワーク](130_neural_networks.jp.md)
- [可観測性](140_observability.jp.md)
- [ReplayBuffer](150_replay_buffer.jp.md)
- [アプリケーションとツール](160_applications_and_tools.jp.md)
- [方策ベースの学習の共通部品](115_on_policy_learning.jp.md)
- [DQN系Agent](200_dqn_agents.jp.md)
- [PPO系Agent](230_ppo_agents.jp.md)
- [Agent実装の所有権ガイドライン](../ownership_guideline.md)
- [ADR 0079](../adr/0079-agents-live-in-per-family-libraries-outside-core-and-head-authoring-parts-are-public.md) 系統ごとのライブラリでの Agent 登録
- [ADR 0083](../adr/0083-forced-actions-are-make-action-input-and-actor-output-is-executed-action.md) 強制行動を MakeAction に渡す理由
- [用語集](../../CONTEXT.md)
- [ADR一覧](../adr/)
