---
title: Agentと学習
page_kind: サマリ
material: "[[docs/design/110_agents_and_learning.jp.md|110_agents_and_learning.jp]]"
material_kind: 設計文書
concepts:
  - "[[docs/wiki/concepts/framework/321_agent_core.md|321 Agent 共通基盤]]"
  - "[[docs/wiki/concepts/framework/318_rl_core.md|318 強化学習 共通基盤]]"
  - "[[docs/wiki/concepts/framework/324_dqn.md|324 Agent個別実装 DQN系列]]"
  - "[[docs/wiki/concepts/framework/325_muzero.md|325 Agent個別実装 MuZero系列]]"
  - "[[docs/wiki/concepts/framework/326_ppo.md|326 Agent個別実装 PPO系列]]"
updated: 2026-12-30
---
# Agentと学習

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#設計文書)

## 元の材料

[Agentと学習](../../../design/110_agents_and_learning.jp.md) blob:c531173f9ec3d1fe9110d00e082c9144c1cf0bbf

## 要点

- Actor の同期に追従する部品は弱参照で登録する。強制行動はその回だけ lane またはマスクで指定する。
- Agent は Actor と Learner が使う状態と資源を管理し、具象 Agent が生成・保存の契約を実装する。
- Actor の方策や参照する Network は ActorRequest の actor_key でカタログから解決する。
- 同じ Actor に MakeAction と Sync を同時に呼ばないよう、Runner 側が直列化する。
- Learner は Experience を受け取り、更新が成立したかを実行側へ返す。
- 登録済み Agent に、方策を直接学ぶ PPO 系の `PPOAgent`（離散行動。rollout をためて学ぶ）がある。PPO 系の構成と方策ベースの共通部品は別の文書（230・115）が扱う。
- モデルの所有と複製、同期、checkpoint の保存・読込は、学習中と評価中でどの状態を見るかを決める。

## 内容

### 2. 基本概念と外部contract

- `Agent`はRunから利用する入口であり、ActorとLearnerを生成する。device取得、保存・読込、可視化用functionの公開境界でもある。
- 登録済みAgentは`DefaultDQNAgent`、`RainbowAgent`（Runでは使わない）、`PPOAgent`、`MuZeroAgent`（試作）、`ImageClsAgent`である。
- Runner が系統の公開初期化関数を呼んで登録し、`AgentRepository`がclass IDから`AgentFactory`を解決する。

### 3. コンポーネント定義

- `AgentFactory` — EnvSpec、BatchEnvSpec、device、ConfigData、seedから具象Agentを構築するinterface。
- `Actor` — BatchStateからBatchActionInfoを生成し、必要に応じて推論Resourceを同期するinterface。

### 4. コードマップ

- PPO系は[PPO系Agent](../../../design/230_ppo_agents.jp.md)、方策ベースの共通部品（行動の分布、advantageの推定）は`distribution.hpp`・`advantage.hpp`と[方策ベースの学習の共通部品](../../../design/115_on_policy_learning.jp.md)へ対応付ける。

### 6. 処理フロー

- `LearnEvent`を生成するのはLearnerではなく、更新結果を受け取ったRunnerである。LearnerがReplayBufferを使うか、1回の呼出しで何回更新するかは具象実装が決める。
- PPO系のLearnerは、経験をrolloutにためる間は空の結果を返し、rolloutが埋まった呼出しで、複数回の更新の結果をまとめて返す。

### 7. 設定・lifetime・エラー・性能特性

- EnvSpec、BatchEnvSpec、device、seed、ConfigDataはfactoryから具象Agentへ渡す。
- Train Actor、configured Eval Actor、EvalPanel Actorは用途ごとに生成される。共有ResourceとActor-private Resourceを区別する。

### 8. テストと拡張時の確認事項

- 系統の公開初期化関数から `RegisterAgentFactory` を呼び、一意な class ID で factory を登録する。
- metric、可視化、error、性能計測を共通interfaceへ無理に混在させず、既存のProvider・Observer・profile境界へ接続する。

### その後の変更

- §2.1 に「有効な行」を新設した。`BatchState::active` は lane ごとの bool で、未定義なら全行が有効である。`ReadActiveRows()` が型と行数を検査して CPU の値を返す。Env と Runner は設定しない。
- 行動選択の state ではその Agent が手を決める行を、経験の state では遷移がそろった行を指す。next_state の印は参照しない。
- 基盤の外の Actor・Learner も、無効な行を扱うか、入口で `state.RequireAllRowsActive(呼び手の名前)` を呼んで止める。PPO・MuZero・ImageCls・Rainbow は無効な行で止まり、最初の lane を報告する。
- 複数の Agent を束ねる側の責務を定めた。lane の数と順序を保ち、無効な行の観測と報酬を 0、各フラグと合法手マスクを偽にする。次の手番か終端までの報酬をまとめ、強制行動は手を決める側だけに渡す。打ち切りの次の観測にはその Agent の合法手を残し、渡した経験を書き換えない。
- 複数の Agent を束ねる側が子ごとに聞ける問い合わせを 2 つ足した。どちらも既定は `true` で副作用を持たず、例外は伝播させる。
- `Agent::NeedsObservation(key)` は構築後に答えが変わらない。`false` のキーは、行動用の観測と、経験の現在・次の観測から省ける。子は全キーの観測仕様で組み立てる。
- `Learner::NeedsExperience(uses_results)` は、全 lane 分を配るたびに、子専用の経験を作る前に一度聞く。`false` なら経験の組み立てと更新を一緒に省け、保存内容の差は、有効行のある次の更新までの学習率と weight decay の予定値だけに限る。
- 全員が不要でも、共有する経験と親の通知用の経験は保つ。単体の Runner は毎回更新し、全キーを渡す。

## 主要な概念

- [321 Agent 共通基盤](../../concepts/framework/321_agent_core.md)
- [318 強化学習 共通基盤](../../concepts/framework/318_rl_core.md)
- [324 Agent個別実装 DQN系列](../../concepts/framework/324_dqn.md)
- [325 Agent個別実装 MuZero系列](../../concepts/framework/325_muzero.md)
- [326 Agent個別実装 PPO系列](../../concepts/framework/326_ppo.md)
