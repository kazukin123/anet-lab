# ReplayBuffer

> 主たる観点: 機能単位（ReplayBuffer。Experienceの蓄積からsample・転送までの処理工程を時系列で併記）

## 1. はじめに

### 1.1 目的

本書は、Envが生成したObservationをExperienceとして保持し、ReplayBufferへ蓄積・sampleし、Learner deviceへ渡すまでのデータ経路を説明する。
N-step、frame stacking、PER、prefetch、非同期H2Dの境界とstorage lifetimeを明確にする。

### 1.2 対象読者

- ReplayBuffer、Learner入力、device転送を変更する開発者
- 学習throughputやmemory使用量を改善する開発者
- PER、prefetch、pipeline実行の順序をレビューする担当者

### 1.3 記載範囲

現行の`BatchExperience`、`ExperienceSamples`、`ReplayBuffer` interface、`DefaultReplayBuffer`、`PrefetchingReplayBuffer`、frame stack、device transferを扱う。
DQN固有のQ値schemaと学習式、MuZero固有buffer、ImageCls dataset/cacheは本書の共通ReplayBuffer仕様へ混在させない。

## 2. 基本概念と外部contract

### 2.1 RunnerからLearnerへ渡すExperience

`BatchExperience`は1回のbatch遷移を表し、概ね次を保持する。

- 現在の`BatchState`
- Actorが生成した`BatchActionInfo`
- laneごとのReward
- 終端を含む次の`BatchState`

RunnerからのRewardは`[N]`である。Agentが複数の報酬成分を使う場合だけ、取り込みからReplayへ渡す報酬を`[N,C]`にする。成分の数Cは構築時の`ReplayBufferConfig.reward_component_count`（既定1）で固定する。1成分のshapeと計算順は変えない。成分の意味は利用側Agentが所有する。

RunnerはEnvが再利用するstorageからExperienceを切り離すため、State、Reward、次Stateを必要な境界でcloneする。
Runnerの次行動用状態はStep結果の`continue_state`から取得する。終端laneはStep内で自動Resetされるが、ReplayBufferへ保存する`next_state`はリセット前の終端観測を保持する。

経験の state の `BatchState::active` が偽の行は、その lane の遷移に数えない。例えば同じ lane の 2 回目だけが無効なら、1 回目の次の観測は 3 回目になる。無効な行では打ち切りの次観測も書かず、n-step の割引も進まない。フラグ未定義では全行を扱う。

### 2.2 ReplayBuffer公開contract

| 操作 | 現行contract |
|---|---|
| `Push(batch_exp, gammas)` | 構築時の`num_envs`と同じlane数を持つ1 step分のExperienceと、成分数だけの割引率を受け取る。各laneの最初の有効な行と、前の有効な行が`done || truncated`だった次の有効な行だけ`BatchState::episode_start == true`とし、有効な行をすべて事前検証してから書き込む。`DefaultReplayBuffer`は有効な行だけのObservation、Action、info、履歴開始を事前確保storageへ即時copyし、N-step確定用の軽量recordをlane別queueへ積む |
| `Sample(out_samples, minibatch_size, beta, gammas)` | 成分数だけの割引率を受け取る。`Size() >= minibatch_size`を前提に、sample可能transitionからminibatchを作る。不足時はassertで停止し、暗黙に小さいbatchへ変更しない |
| `Size()` | 保存済みraw slot数ではなく、ready rangeへstackのhistory marginとwindowの追加未来marginを適用し、dummyを除外したsampleable rangeのtransition数を返す |
| `UpdatePriorities(item_keys, priorities)` | PER有効時にgeneration-aware keyへraw priorityを適用し、applied/stale件数を返す。uniform samplerでは更新を行わない |

ReplayBuffer capacityは全laneの合計として指定する。現行実装は`capacity_per_env = capacity / num_envs`とし、`actual_capacity = capacity_per_env * num_envs`へ切り下げ、laneごとに同じ長さのring時間列を持つ。generation keyの基数とSumTree容量には、この`actual_capacity`を使う。

`ExperienceSamples`はObservation、Action、target return、N-step次状態、terminal、N-step長、IS weight、Agent固有infoを持つ。`replay_item_keys`と混合時の`replay_index`はCPU `int64`、`per_priority_sources`はCPU `int8`のmetadataとしてdevice転送後もCPUへ残す。その他のTensorは`DefaultReplayBuffer`ではstorage device、`PrefetchingReplayBuffer`では指定したtarget device上で返る。

`To`、`ForEachTensor`、`ToString`は同じフィールド一覧を使う。`To`はCPU・CUDAのどちらへ送る場合も、未定義のTensorを未定義のまま返し、必須フィールドの検証は利用側へ残す。`ForEachTensor`は定義済みのTensorだけを渡す。`ToString`にはwindowの全フィールドと、γの再計算に使う`sampled_rewards`・`sampled_window_rewards`も含む。

keyは物理indexではなく`generation * actual_capacity + flat_slot_index`であり、ring overwrite後のstale更新を識別する。sample結果のTensor handleとmetadataはcallerが所有する。非同期CUDA転送では転送元payloadをready event完了まで内部で保持し、consumer streamへ`record_stream`して早期再利用を防ぐ。

`ValidIndexManager` は lane ごとに、保持されている経験のうち n-step と unroll の未来側の条件が確定した ready range を管理する。uniform sampling、PER、`Size()` と可視化 accessor は、上書き後に履歴が届かない行を除き、窓の未来側条件を適用して、終端専用の行も除外した範囲を使う。上書き後の履歴の余白は範囲が最も過去まで届く長さである。`InitialPriorityCompleter` と eviction 統計は ready range を使う。

Push・Sample・一様probe・履歴probeはcallerから成分ごとの現在のγの列を受け取り、builderとextractorはγを永続保持しない。Push時にはそのγで成分ごとのn-step収益を保存する。初期priorityの完成待ちentryには、同じPushで評価した成分ごとの収益とbootstrap割引率を保持する。

`Push`・`Sample`・`SampleUniqueUniform`・`ProbeSamplingHistory`へ渡す`gammas`は、成分ごとの1 stepの割引率を読む`std::span<const float>`である。同期呼び出し中だけ借り、先読みと遅延Pushをworkerへ渡す境界では値を所有するvectorへコピーする。

定数γでは保存済み収益をそのまま返す。schedule γの構成だけは、抽選した各起点のstep報酬を長さN（窓はJ）へ0埋めしたsnapshotとして`ExperienceSamples`へ持たせる。`FinalizeReturns(gammas)`は既存builderと同じ逆順の和で収益を作り、bootstrapと同じγを使う。複数成分では`needs_return_recompute`で指定した成分だけを再計算し、定数成分の保存値は保つ。収益は1成分なら`[B]`、複数なら`[B,C]`、step報酬snapshotはそれぞれ`[B,N]`、`[B,N,C]`である。done・truncatedの実長は既存の`n_steps`・窓長に従う。snapshotと再計算のフラグは`To`と`ForEachTensor`の転送対象である。

prefetchは抽選時のsnapshotを保持し、consumerの`Sample`が返す時点のγで収益を確定する。ringが上書きされても元のstorageを読み直さない。窓収益と診断用抽選も同じ契約である。βは従来どおり抽選要求時の値を使い、γの確定時機とは分離する。

### 2.3 Frame stacking

Actor と ReplayBuffer は、自身の [LaneTimeTensorStore](155_lane_time_tensor_store.jp.md) を持つ。ReplayBuffer は `Push` 時に開始の印を保存し、打ち切りの終端行には開始の印を付けない。`obs` では標本の行、`next_obs` では `t + actual_n_steps` の行を基準点にする。開始の印より前を埋める処理は系列ストアが担当する。上書きで消えた履歴に届く標本は抽選対象から除く。真の終端の `next_obs` は学習の契約の保証対象外である。

Learner は Sample 用の Forwarder が要求する範囲で ReplayBuffer を作り、`GetSampleObsSpecs` の結果と Forwarder の入力 spec を照合する。範囲を指定したキーは長さ 1 でも `[B, S, *frame_shape]`、指定しない観測キーは `[B, *frame_shape]` で返す。TempoRL の窓の終点にも同じ範囲を使う。[Forwarder と Perception](135_forwarder_and_perception.jp.md#64-sample)を参照。

ReplayBuffer は、観測・行動・開始の印・行動に付く info を同じ置き場に保存する。後から届く info の列は、過去の行と値を省いた行をゼロで埋める。可視化やエピソードの書き出しでは、観測のキーのみを観測として返す。 `DumpToLog()` は lane ごとに残っている行だけを出す。空の ReplayBuffer では行を出さない。

Sample の直前行動は基準点の 1 行前までの行動である。打ち切りの終端行と差し替えで保存した終端行では、直前に実行した行動まで返す。通常の `Push` で真の終端になり、次のエピソードの開始行を `next_obs` の基準点にした場合は、指定された値で埋める。`PrevAction` では −1 である。

### 2.4 PER

Prioritized Experience Replayでは、priorityに応じてindexをsampleし、確率からImportance Sampling weightを計算する。
有効件数を N、各行の抽選確率を P とし、要求時の β から `w = (N P)^(-β)` を求める。試行上限に達して一様抽選で補った行は w = 1 とする。`max`（既定）は全行の最大値、`mean` は算術平均で各 w を割り、`none` は w をそのまま返す。分母には補完行と重複した行をすべて数える。平均で割ると 1 を超える行もある。β = 0 または全行補完なら全方式で 1 となる。先読みでも抽選ごとに完結し、上位エピソード記憶の行（重み 1）との合流後には割り直さない。

初期sourceは`fixed_initial`、`max_initial`、`actor_initial`、学習後は`learner_updated`、無効slotは`none`である。priority値0と無効化はsourceで区別する。Actor近似modeでは開始stepの初期priority hintをopaqueな行としてN-step確定まで運び、ready化境界でbootstrap hintと組み合わせる。共通層は列の意味を解釈せず、注入された`InitialPriorityEstimator`がschema検証と推定を行う。true terminalではbootstrap spanを空にし、truncatedは開始hintを検証してからmax初期化へfallbackする。nonfinite hintまたは推定値はDebug buildでfail-fastし、`NDEBUG` buildではmax初期化へfallbackする。成分ごとの収益と割引も推定器へ渡す。DQNのschemaと推定式は[DQN系Agent](200_dqn_agents.jp.md)を参照する。

LearnerはTD error等から新しいpriorityを作り、sample時に返されたkeyへ`UpdatePriorities(item_keys, priorities)`する。更新はbatch全体をpreflightし、負key、generation 0/future、長さ不一致、負またはnonfinite priorityでは部分適用しない。過去generationだけは要素単位で棄却し、戻り値の`ReplayPriorityUpdateResult`がapplied/stale件数とActor初期priority・Learner更新priorityの比較統計を返す。同一keyの重複は入力順のlast-winsである。
uniform samplerでもPERの既知scalarキーは公開し、PER無効時の値をNaNとする。

### 2.5 Agentごとの適用範囲

| Agent | 本書の共通ReplayBuffer |
|---|---|
| `DefaultDQNAgent` | inner `dqn::Learner`が使用する |
| `RainbowAgent` | inner `dqn::Learner`が使用する |
| `MuZeroAgent` | 使用しない。試作実装固有の`MuZeroReplayBuffer`を持つ |
| `ImageClsAgent` | 使用しない。Env/datasetからbatchを直接学習する |
| `PPOAgent` | 使用しない。今の方策で集めた経験を`LaneTimeTensorStore`にため、1回の更新で使い切る |

共通interfaceを利用するかどうかは具象Agentが決める。`ReplayBuffer`を全Learnerの必須componentとして扱わない。

## 3. コンポーネント定義

| コンポーネント | 定義 |
|---|---|
| `BatchExperience` | Runnerが1 stepで作るbatch遷移 |
| `ExperienceSamples` | ReplayBufferから抽出しLearnerへ渡すminibatch |
| `ReplayBuffer` | Push、Sample、Size、priority更新と可視化accessorを公開する共通interface |
| `DefaultReplayBuffer` | storage、valid index、sample、N-step/PERを束ねるfacade |
| `ReplayExperienceStorage` | lane別ring storageへObservation、Action、infoと実slotの履歴開始を保持する。未書込slotとdummy slotの履歴開始はfalse |
| `ExperienceQueueController` | laneごとの遷移からN-step targetを確定する |
| `ValidIndexManager` | 書込状態とN-step/unrollの未来側条件からready rangeを管理し、history margin・windowの追加未来margin・dummy除外を加えたsampleable rangeを全consumerへ提供する |
| `ReplayExperienceSampler` | uniformまたはpriority付きindexを選ぶ |
| `ReplayPriorityStore` / `SumTree` | priority source、leaf、total、weighted sampleを管理する |
| `InitialPriorityCompleter` | N-step確定時にfixed、max、Actor近似の初期priorityを完成させる |
| `ExperienceSampleExtractor` | indexからstack、N-step、next stateをminibatchへ組み立てる |
| `PrefetchingReplayBuffer` | 1-deep sampleとdevice transferを先読みするdecorator |
| `DeviceTransfer` | CPU sampleを同期転送、またはpinned sourceからCUDA copy streamへ転送する |
| `EventRecycler` | CUDAEventと転送元payloadのlifetimeを完了まで保持・再利用する |
| `LaneTimeTensorStore` | ReplayBuffer と Actor がそれぞれ保持する。lane 一式の tensor を時間順に保持し、lane と時間を指定して読む。たまっている範囲の全体は、`GetAll` で時刻 × lane の形のまま、複製せずに読める。[RND の rollout 補助学習](212_rnd_lifelong_novelty.jp.md#5-predictor-の補助学習)と、[PPO 系の rollout](230_ppo_agents.jp.md#61-蓄積)に使う。 |

## 4. コードマップ

| 領域 | 主なファイル |
|---|---|
| Experience/Replay interface | [rl.hpp](../../src/core/base/include/anet/rl.hpp) |
| Replay config/factory/prefetch | [replay_buffer.hpp](../../src/core/base/include/anet/replay_buffer.hpp) |
| Replay内部component | [replay_buffer_impl.hpp](../../src/core/base/src/replay_buffer_impl.hpp)、[replay_buffer_impl.cpp](../../src/core/base/src/replay_buffer_impl.cpp) |
| device transfer | [transfer.hpp](../../src/core/base/include/anet/transfer.hpp)、[transfer.cpp](../../src/core/base/src/transfer.cpp) |
| 系列の保管と取り出し | [tensor_store.hpp](../../src/core/base/include/anet/tensor_store.hpp)、[tensor_store.cpp](../../src/core/base/src/tensor_store.cpp) |
| Runner側Experience生成 | [trainer.cpp](../../src/core/base/src/trainer.cpp) |
| DQN側利用 | [DQN系Agent](200_dqn_agents.jp.md) |
| test | [replay_buffer_test.cpp](../../src/core/base/src/replay_buffer_test.cpp) |

## 5. 静的構造

```mermaid
classDiagram
direction LR

class TrainRunner
class BatchExperience
class Learner
class ReplayBuffer
class DefaultReplayBuffer
class PrefetchingReplayBuffer
class ReplayExperienceStorage
class ExperienceQueueController
class ValidIndexManager
class ReplayExperienceSampler
class ReplayPriorityStore
class SumTree
class InitialPriorityCompleter
class ExperienceSampleExtractor
class DeviceTransfer
class EventRecycler

TrainRunner ..> BatchExperience : 生成
Learner --> ReplayBuffer : Push/Sample
ReplayBuffer <|-- DefaultReplayBuffer
ReplayBuffer <|-- PrefetchingReplayBuffer
PrefetchingReplayBuffer o-- ReplayBuffer : decorator
PrefetchingReplayBuffer *-- DeviceTransfer
PrefetchingReplayBuffer *-- EventRecycler
DefaultReplayBuffer *-- ReplayExperienceStorage
DefaultReplayBuffer *-- ExperienceQueueController
DefaultReplayBuffer *-- ValidIndexManager
DefaultReplayBuffer *-- ReplayExperienceSampler
DefaultReplayBuffer *-- ReplayPriorityStore
ReplayPriorityStore *-- SumTree
DefaultReplayBuffer *-- InitialPriorityCompleter
DefaultReplayBuffer *-- ExperienceSampleExtractor
```

図の`ReplayPriorityStore`、`SumTree`、`InitialPriorityCompleter`はPER有効時だけ構成する。現行DQNではinner LearnerがReplayBufferを直接保持し、外側AgentがそのLearnerのlifetimeを束ねる。具象配置は[DQN系Agent](200_dqn_agents.jp.md)を参照する。

## 6. 処理フロー

### 6.1 PushとSample

```mermaid
sequenceDiagram
    participant R as TrainRunner
    participant L as Learner
    participant B as DefaultReplayBuffer
    participant Q as N-step Queue
    participant V as ValidIndexManager
    participant S as ReplayExperienceSampler
    participant P as Priority Store
    participant X as ExperienceSampleExtractor

    R->>L: UpdateFromBatch(BatchExperience)
    L->>B: Push(experience, gammas)
    B->>Q: laneごとの遷移を追加
    Q-->>B: 確定したtarget return / terminal
    B->>V: ready rangeを更新
    opt PER
        B->>P: 初期priorityとsourceを確定
    end
    alt warmupと更新条件を満たす
        L->>B: Sample(minibatch_size, beta, gammas)
        B->>V: GetValidIndices1D()
        V-->>B: sampleable indices
        B->>S: SampleIndices(sampleable indices, beta)
        S-->>B: sampled indices / IS weight
        B->>X: ExtractSamples(storage, sampled indices)
        X-->>B: stack/N-stepを組み立て
        B-->>L: ExperienceSamples
        opt PER
            L->>B: UpdatePriorities(item_keys, priorities)
            B->>P: 現generationのleafを更新
            B-->>L: ReplayPriorityUpdateResult
        end
    end
```

### 6.1.1 Sample時の可変長window

成分数が2以上で窓規則が指定された場合は、構築時に成分数と窓規則の指定を示して拒否する。窓の収益を成分へ展開しない。

Pushはn-stepの確定とは別に、各遷移の1-step reward、done／truncated、`BatchActionInfo.info["decision"]`を保持する。decisionはboolのlane列で、省略時は全laneを判断とみなす。打ち切り後のdummy slotは終端観測の保存専用であり、windowの途中には入れない。

`ReplayBufferConfig.window_rule`は構築時に渡す窓規則で、規則が返す最大長からsampler自身のRNGで1以上の長さkを一様に選ぶ。`CreateSampleWindowRule(SampleWindowRuleKind::DECISION, J)`は次の判断の直前、done／truncatedの遷移を含む位置、上限Jのいずれかまでを最大長とし、区間内のaction一致を検証する。抽出した`ExperienceSamples.window`はk、最大長、割引報酬和、終わり方、k先のstack済み観測を持つ。tensor列挙とCPU／CUDA転送、prefetchもこの欄を運ぶ。

window指定時のsampleable範囲は未来側に`max(1, n_step, J)`の遅れを置く。Sample、一様非復元sample、抽選履歴probe、件数が同じ範囲を使う。容量下限にもこの遅れを含める。PER初期優先度の完成とeviction統計は従来のn-step ready範囲を使う。規則が無ければwindowは空で、追加の乱数を使わない。

可変長windowの追加規則は `CreateSampleWindowRule(SampleWindowRuleKind::ACTION_CHANGE, J)`（起点と同じ行動の連続区間）と `CreateSampleWindowRule(SampleWindowRuleKind::EPISODE_END, J)`（行動も判断も問わない区間）で構築する。前者は異なる行動のslotの直前で閉じ、後者は行動変化でも閉じない。いずれも判断のフラグを無視し、done/truncatedの遷移を含めて閉じ、上限Jで止まる。区間内のdummyはエラー。samplingの候補範囲・kの一様抽選・PER・転送の契約は規則間で共通である。[RFD0104検証資材](../../src/core/base/testdata/rfd0104/README.md)に境界・短縮Runの確認手順がある。

### 6.1.2 エピソード終端までの割引収益

`ReplayBufferConfig::episode_discounted_returns` は割引収益の欄の一覧で、既定は空。Push の報酬は `reward_component_count` 個の成分に `episode_only_reward_count` 個の列を加えた形とする。合計が 1 なら [lane]、2 以上なら [lane, 合計]。追加列は n-step、窓、初期優先度や記憶の点数には使わない。

各欄は報酬の列 `reward_column` と割引率の成分 `gamma_component`（ともに既定は 0）を別々に指定する。終端の Push で渡された γ と各遷移の 1 step 報酬を使い、書き込みの排他内で、その lane に残る同じエピソードの末尾から G を計算する。終端と打ち切りが重なれば終端を優先する。打ち切りのみなら `include_truncated = true` の欄だけ書く。上書きした件の値とフラグは 0 と偽に戻る。

サンプルの info には実数 `key`（既定名 `episode_discounted_return`）と真偽 `key + "_known"` が載る。空の鍵、他の欄や既存の鍵との重複、範囲外の列・成分は認めない。先読みした束は抽選時点の値を保つ。上位エピソード記憶は採用時に既定名の収益を独自に計算し、全行の既知フラグが真になる。本体にだけある欄は記憶の行で 0 と偽になる。ReplaceLane は γ を受け取らないため、欄を持つ Replay では停止する。

### 6.2 1-deep prefetchとCUDA転送

```mermaid
sequenceDiagram
    participant L as Learner
    participant P as PrefetchingReplayBuffer
    participant B as Inner ReplayBuffer
    participant W as Prefetch worker
    participant C as CUDA copy stream
    participant U as Consumer CUDA stream

    L->>P: Sample()
    alt cold start
        P->>B: 同期Sample
        B-->>P: CPU samples
        P->>P: target deviceへTransferSamples
        opt target deviceがCUDA
            P->>C: pinned sourceからnon-blocking H2D
            C-->>P: ready event
        end
    else prefetched batchあり
        P->>W: 完了済みfutureをconsume
        W-->>P: device samplesとready event
    end
    P->>W: 次のFetchを1件enqueue
    par 次のFetchをbackground実行
        W->>B: Sample()
        B-->>W: CPU samples
        opt target deviceがCUDA
            W->>C: pinned sourceからnon-blocking H2D
            C-->>W: ready event
        end
    and 現在batchをconsume
        opt ready eventあり
            P->>U: event待ちとrecord_stream
        end
        P-->>L: target device上のsamples
    end
```

futureを起動する前の`Push`はinnerへ同期委譲する。prefetch中の`Push`はRunner側でstable化済みのBatchExperienceを浅く保持し、同じworker FIFOへwrite-behindするため、現在消費するprefetched batchには反映せず、次のFetchより前に適用する。
`UpdatePriorities`はin-flight fetchとqueued Pushの完了を待ってからinnerへ委譲し、sampleとmutationの順序を固定する。futureは同時に最大1件であり、worker例外はfutureの`get()`または次の同期境界でcallerへ再送出する。

## 7. 設定・lifetime・エラー・性能特性

### 7.1 主な設定

| 設定 | 意味 |
|---|---|
| replay capacity | 全laneを合わせた要求容量。実容量はlane数の倍数へ切り下げる |
| `reward_component_count` / `needs_return_recompute` | 成分数（既定1）と、その数のboolフラグ。真の成分は`FinalizeReturns`で抽選・消費時のγから収益を作り直す。長さが成分数と違う構成はERROR。いずれかが真ならstep報酬snapshotを保持する |
| `n_step` | target return の将来長。1 以上。0 以下は ReplayBuffer の構築時に拒否する |
| sampler type | DQN の `learner.per.enabled = false` は抽選可能な遷移から一様に引く。`true` は優先度に応じた確率で引く |
| `per.alpha` | priorityをsample確率へ反映する強さ |
| `per.initial_priority.fixed.value` | 新規transitionの初期priority |
| `per.initial_priority.mode` | `fixed` は `per.initial_priority.fixed.value` の値、`max` は最大優先度で新しい遷移を登録する。`actor_approx` は Actor の Q 値などを使って TD 誤差を近似し、初期優先度を決める |
| `per.is_weight_norm_mode` | `ReplayImportanceWeightNormMode` の `MAX`、`MEAN`、`NONE`。`ReplayBufferConfig::per` は `ReplayPerConfig` で、α の既定は 0.5。DQN は設定した α（既定 0.6）を渡す |
| stack count / keys | stackする過去frame数とObservation key |
| MuZero unroll steps | sample時に前方へ取り出す追加step数 |
| prefetch decorator | sampleとtarget device転送の1-deep先読み |

具体的な外部keyは具象Agent ConfigとRun内設定成果物を基準とする。

`CreateReplayBuffer` は `sampler_type`、初期優先度の方式、正規化方式の列挙値と、α・固定値が有限かつ非負であることを検査する。一様抽選を直接指定するなら初期優先度は `fixed` とする。優先抽選の `actor_approx` には推定器を渡す。

### 7.2 storage lifetime

Push は有効な行の開始フラグと観測・行動・info を検査し、有効な lane に打ち切りがあれば終端観測も検査する。検査が済んでから新しい info 列を追加し、有効な行をキーごとにまとめて書く。全行無効なら列を追加しない。各 lane の割引収益を計算したあと、打ち切りの終端行をまとめて書き、その位置の割引収益をゼロ、既知フラグを偽に戻す。容量を一周して終端行が開始位置を上書きするときも、この順で履歴の境界を保つ。

- RunnerはEnvの再利用storageからExperienceをcloneして切り離す。
- `DefaultReplayBuffer::Push()`はObservation、Action、info、`episode_start`由来の履歴開始を同じ実slotへcopyし、ring overwriteまで保持する。
- real/dummyの各書込みでslot generationを進め、sourceを`none`へ戻してleafを無効化する。SumTree容量とkey基数には丸め後の`actual_capacity`を共通使用する。
- 非同期CUDA転送ではready event完了までpinned sourceを保持する。
- consumer streamで使用するTensorは`record_stream`し、allocatorの早期再利用を防ぐ。
- shutdown時はprefetch workerと未完了eventを回収してからstorageを破棄する。

### 7.3 エラーと並行性

- `Sample()`を呼ぶ側は`Size() >= minibatch_size`を満たすまで更新を開始しない。不足時はReplayBufferがfail-fastする。
- `DefaultReplayBuffer::Push()`は書込み前に有効な行の`episode_start`をpreflightする。各laneの期待値は最初の有効な行がtrue、以後は前の有効な行の`done || truncated`であり、1 laneでも不一致ならどのlaneにも書き込まずfail-fastする。
- shape、lane数、stack key、index範囲、priority値を境界で検証する。
- background sample/transferの例外はfutureの`get()`または次の同期境界でcallerへ再送出する。
- `DefaultReplayBuffer`はPushをstorageのunique lock、Sampleをshared storage lockとmetadata lock、Sizeとpriority更新をmetadata lockで保護する。並行最適化ではlock順序と決定性を維持する。
- Push、Sample、priority更新の順序を変える最適化では、再現性とstale batchの意味を明示する。
- `ReplayInitialPriorityHint::GetPayloadCpu()`は初回だけpack済み`float32[B,K]`を1本のtensorとして同期D2Hし、同じCPU tensorをcacheする。ReplayBuffer内部は各行を小さなopaque配列へコピーし、Estimatorへ所有権を渡さないspanとして渡す。列schemaは具象Agent側で定義する。

### 7.4 性能

- 現行DQNはReplay storageをCPU上に置き、CUDA学習ではpinned memoryとcopy streamでH2Dを重ねる。
- prefetchの効果はsample/H2D時間とGPU学習時間の比で変わる。必ずprofileで比較する。
- frame stack、N-step、MuZero unrollはsample時の読出し量とmemory帯域を増やす。
- PipelineTrainRunnerとReplay prefetchは別の1-deep overlapであり、同時利用時はどの処理が隠れているかを分けて測る。

### 7.5 可観測性

`ReplayBuffer`は`Module`としてstorageとPERのscalar/Tensor accessorを公開し、`PrefetchingReplayBuffer`はinnerの値を透過的に委譲する。主なkey groupは次のとおりである。

| key group | 内容 |
|---|---|
| `replaybuffer.storage.*` | state、action、target return、next state、terminal、N-step |
| `replaybuffer.per.total` / `values` / `distribution` | priorityの総量、leaf、分布 |
| `replaybuffer.per.*_initial_mass_ratio` | fixed、max、Actor近似を含む初期sourceのmass比率 |
| `replaybuffer.per.actor_completion_*` | Actor近似completionの試行、成功、fallback |
| `replaybuffer.per.priority_update_stale_drop_count` | overwrite済みgenerationとして棄却した累積件数 |
| `replaybuffer.per.last_evicted_never_sampled_ratio` | 直近Pushでsample前にevictされたready slotの比率 |

PERの既知scalar keyは、uniform samplerでPERが無効の場合も`NaN`を返す。値0へ読み替えず、未知scalar keyだけを`std::nullopt`で表す。metric定義、Event、step軸は[可観測性](140_observability.jp.md)を参照する。

eviction統計はready rangeを基準にする。追い出されるslotはhistory margin期間中すでにsample不可であるため、`last_evicted_never_sampled_ratio`は「sample機会があったのに引かれなかった」件数をmargin分だけ過大に数える近似を含む。sampleable rangeを基準にするとwrap後の追い出しが構造的に0件となるため、margin幅がcapacityに対して十分小さいことを前提に、この近似を監視用途として許容する。

### 7.6 checkpoint

成分のstep報酬と収益も保存対象外である。成分数と再計算のフラグは、新しいRunの利用側設定から再構築する。

現行の共通ReplayBufferはAgent archiveへserializeされない。DQN系checkpointを読み込んでも、次は新規構築時の状態から始まる。

- storage内容、slot generation、valid index、N-step queue
- SumTree、priority source、Actor hint completion状態
- sampling RNG
- prefetch future、queued Push、copy stream、EventRecycler

加えてDQN側のwarmup latchとPER betaもcheckpoint対象外である。したがって読込後はReplayBufferが空の新しいRunとしてwarmupをやり直し、旧Runと同じsample列や学習stepの連続性を保証しない。DQN archiveの保存対象は[DQN系Agent](200_dqn_agents.jp.md)を参照する。

### 7.7 一様・非復元probe sample

`SampleUniqueUniform(out, batch_size, random, gammas)`はsampleable indexから一様・非復元で一意なCPU batchを返し、IS weightを1にする。RNGはcallerが所有し、ReplayBufferはprobe用RNGを保持しない。件数不足時は`false`を返し、出力とcaller RNGを変更しない。全件要求のindex選択はRNGを消費しないが、window指定時は各起点の長さ抽選にcaller RNGを使う。通常sampler、priority、`MarkSampledOnce`、eviction統計へは触れない。

DQN の内側 Learner は、Agent の基の seed と `plasticity_probe`・`policy_churn_probe` の名前から独立した `RandomGenerator` Resource を構築して所有し、各 sample 呼び出しへ渡す。購読を設定し直しても乱数列を継続する。このため policy churn の ON/OFF や cadence は、通常 Replay sample と plasticity probe の乱数列を変えない。呼び出す側ごとの再現性はその基の seed が担い、ReplayBuffer の seed から probe の列を暗黙に生成しない。

`PrefetchingReplayBuffer`は呼出時までに受理したPushとin-flight prefetchをFIFO順でsettleしてからinnerへ委譲するが、通常prefetched batchは消費・並べ替えない。このためprobeの有無で通常sample列を変えない。

### 7.8 抽選履歴別のprobe

`ProbeSamplingHistory(request, random, gammas)`は同じstorage/metadata snapshotのsampleable集合を、既存の`sampled_once_`で未抽選群Uと抽選済み群Sに分ける。通常Sample（prefetch済みを含む）でSへ移り、ringへのPushで新世代に置換されるとUへ戻る。dummyやhistory marginは候補に含めない。

`counts`は両群の母数と平均年齢を返す。年齢はlaneのwrite cursorと保持中のlogical indexとの差で、単位はepisode終端のdummyを含むそのlaneへのPush回数である。dummy自体は平均の対象に含めない。空群の平均年齢はNaN。母数だけなら候補Tensor・抽選RNG・経験バッチを作らない。

`unsampled_batch_size`と`sampled_batch_size`は独立した任意の抽出要求で、要求された群の候補だけを保持し、一様・非復元抽出する。件数は正整数、抽出時のcaller RNGは必須。不足群はnulloptとし、他群の結果を失効させない。IS weightは1で、既存extractorによりframe stack・n-step・generation-aware keyを復元する。通常sample系列、抽選履歴、PER priorityを変更しない。

Prefetching版は既存probeと同じFIFO待機を行い、受理済みPushとprefetchをsettleしてから委譲する。次回の通常batchは保持する。DQN の群抽出 RNG は、内側 Learner が Agent の基の seed と `replay_fit_probe` の名前から構築時に作って所有し、購読の再設定でも保持する。

## 8. テストと拡張時の確認事項

`replay_buffer_test.cpp` では、各方式の行別の重み、一部または全行の補完、合流後の重み、構築時の不正値の拒否を確認する。

一括書き込みの保存値と抽選の基準値・実行方法は [Replay の比較手順](../../src/core/base/testdata/rfd0228/README.md) を参照。

- [RFD0121検証資材](../../src/core/base/testdata/rfd0121/README.md): 成分ごとの収益と割引、定数の保持とscheduleの再計算、初期優先度、窓拒否、1成分の同一性。

- [RFD0128検証資材](../../src/core/base/testdata/rfd0128/README.md): 全フィールドの転送・走査・文字列化、CPU/CUDAでの未定義保持、変更前の実行体との比較。
- [RFD0104検証資材](../../src/core/base/testdata/rfd0104/README.md): action_change・episode_endの窓、終了・dummy・ring wrap・転送の確認。

RFD0101の段階別比較・短い実Run・7環境全キー比較は[RFD0101検証資材](../../src/core/base/testdata/rfd0101/README.md)を使う。

可変窓の判断境界・終端・truncated・stack・ring折返し・一様抽選・sampleable遅延は [RFD0098検証資材](../../src/core/base/testdata/rfd0098/README.md) の公開 ReplayBuffer テストを使う。window を追加する実装は通常転送・prefetch・probe経路も含め、規則無しのRNGとsample列を維持する。

[replay_buffer_test.cpp](../../src/core/base/src/replay_buffer_test.cpp)には、現行source上で次のtest caseが置かれている。

- multi-envのPush/Sampleとvalid index
- N-step、terminal、frame stack、unroll
- uniform/PER、IS weight、generation-aware key、stale priority更新
- fixed/max/Actor近似の初期priority completionとfallback
- visualization accessor
- concurrent Push/Sample/UpdatePriorities
- CPU/CUDA device transfer
- caller-owned probe RNGの決定性・consumer間分離・件数不足時とwindow無しの全件時の非消費
- PrefetchingReplayBufferの決定性、FIFO順序、Push/priority更新との同期、write-behind payloadのlifetime
- 履歴開始のfail-fast、容量到達前後、短episode、pending/wrapped metadata、およびstack・N-step・lane・capacity・Uniform/PER・CPU Prefetchを組み合わせた384条件の非既定integrity assay

変更時は公開`ReplayBuffer` contractを保ち、同じseedに対するsample列、PER metadata、CPU path、CUDAが利用可能な場合の非同期pathを確認する。capacityとlane数を変更するtestでは要求容量ではなく`actual_capacity`も確認する。background workerの例外伝播やshutdown順序を変更する場合は、既存test範囲に含まれると仮定せず専用回帰testを追加する。

384条件のmatrixは`[.][integrity_assay]`で通常suiteと`[replay_buffer]`から除外する。全条件は`src/core/base/testdata/rfd0078/run_integrity_assay.py`でcase別processとして実行し、固定seed、完了標記、timeout、終了コードを記録する。手順は[testdata/rfd0078/README.md](../../src/core/base/testdata/rfd0078/README.md)を参照する。

### エピソードのコピーと混合バッチ

`CreateReplayBuffer()` は `ReplayBuffer` と `EpisodeLaneController` を継承する `EpisodeReplayBuffer` を返す。通常の利用側は `ReplayBuffer` として受け取れる。`CreateEpisodeCapturingReplayBuffer()` は `EpisodeReplayBuffer` を受け取るので、Push した本体の lane から終了直後のエピソードを取り出せる。`TopEpisodeMemory` は保存先を `EpisodeLaneController` として受け取り、一様 Replay の lane を入れ替える。コピーの先頭より前のフレームを必要とする行を抽選から外し、最後の実遷移まで抽選する。打ち切りではリセット前の観測を保持し、通常の TD が先の価値を計算できる。真の終端では次観測の値を学習目標に使わない。

`EpisodeCapturingReplayBuffer` は保存可能な末尾の報酬和を `TopEpisodeMemory` に渡し、採用が決まったときにコピーする。`CreateMixedReplayBuffer` は各組から指定件数を引き、不足を Push の受け先で補い、組順に結合して行の出どころを `replay_index` に入れる。優先度更新は経験のキーで元の Replay に届く。先読みは混合 Replay の外側に置く。[上位エピソード記憶](216_top_episode_memory.jp.md)

各抽選経路で返すキーに元の組を符号化し、本体を使う履歴診断でも同じキーを優先度更新へ返せる。複数の PER へ同時に返すときは、更新先の `ReplayPriorityController::TryValidatePriorityKeys()` を先に呼ぶ。検査済みなら `true`、不正なキーなら例外、未対応なら既定の `false` を返す。後から上書きされた古い世代は更新時に失効として数える。未対応の組が1つならその組を最初に更新し、2つ以上なら書き込み前に拒否する。混合 Replay が入れ子なら内側の更新先まで確認し、適用・失効件数を合計する。

## 9. 関連文書

現行contractは本書、採用理由はADR、実装時点の要求と作業範囲はmemoを参照する。

- [フレームワーク全体概要](010_framework_overview.jp.md)
- [実行基盤と設定](100_runtime_and_configuration.jp.md)
- [Agentと学習](110_agents_and_learning.jp.md)
- [ニューラルネットワーク](130_neural_networks.jp.md)
- [可観測性](140_observability.jp.md)
- [DQN系Agent](200_dqn_agents.jp.md)
- [sample prefetch ADR](../adr/0005-sample-prefetch-stale-per.md)
- [Actor priority近似 ADR](../adr/0010-actor-priority-mean-q-approx.md)
- [generation-aware item key ADR](../adr/0011-generation-aware-replay-item-key.md)
- [初期priority completion ADR](../adr/0012-replay-initial-priority-hint-completion.md)
- [sample prefetch実装計画](../memo/done/0013_sample_prefetch_10rfd.md)
- [device transfer実装計画](../memo/done/0020_device_transfer_common_part_10rfd.md)
- [PER priority transfer実装計画](../memo/done/0021_replay_per_priority_transfer_10rfd.md)
