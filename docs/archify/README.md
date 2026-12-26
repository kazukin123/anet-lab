# anet-lab Archify Atlas

現行 checkout を根拠に、anet-lab の全体像から実行時詳細までを 5 枚の Archify マップで表した索引です。
5 図は同じ canonical term（Run、RunManager、TrainRunner、RunnerThread、Agent、Actor、Learner、BatchEnv、
Forwarder、LaneTimeTensorStore、Frame、Perception、NetworkModel、ReplayBuffer、Notifier、Observer、MetricsLogger、Run フォルダ、
Metricsマスタ、Metrics Viewer）を使います。

## 推奨閲覧順

`表示` は GitHub Pages 上のレンダリング結果、`html` と `json` はリポジトリ内の実ファイルです。

| 順序 | 図 | 何が分かるか | 表示 | ファイル |
|---:|---|---|---|---|
| 1 | システム構成 | 主要コンポーネント、主経路、thread・device・ファイルの境界、外部依存 | [表示](https://kazukin123.github.io/anet-lab/docs/archify/anet_lab_00_system_architecture.html) | [html](anet_lab_00_system_architecture.html) / [json](anet_lab_00_system_architecture.archify.json) |
| 2 | Run 実行ワークフロー | workspace 選択から構築、反復、評価、終了、成果物の分析まで | [表示](https://kazukin123.github.io/anet-lab/docs/archify/anet_lab_10_run_workflow.html) | [html](anet_lab_10_run_workflow.html) / [json](anet_lab_10_run_workflow.archify.json) |
| 3 | 学習ステップの呼び出し順序 | 1 step の行動、観測の加工、Env の Step、学習の更新、通知の順序 | [表示](https://kazukin123.github.io/anet-lab/docs/archify/anet_lab_20_training_step_sequence.html) | [html](anet_lab_20_training_step_sequence.html) / [json](anet_lab_20_training_step_sequence.archify.json) |
| 4 | 実験データの流れ | 設定、State、Experience、Frame と Perception、minibatch、Event、metrics、設定の写し、成果物の流れ | [表示](https://kazukin123.github.io/anet-lab/docs/archify/anet_lab_30_experiment_dataflow.html) | [html](anet_lab_30_experiment_dataflow.html) / [json](anet_lab_30_experiment_dataflow.archify.json) |
| 5 | runtime の状態遷移 | 設定の解決、構築、実行、一時停止、終了処理、失敗の遷移 | [表示](https://kazukin123.github.io/anet-lab/docs/archify/anet_lab_40_runtime_lifecycle.html) | [html](anet_lab_40_runtime_lifecycle.html) / [json](anet_lab_40_runtime_lifecycle.archify.json) |

## 生成根拠の Git revision

89076d83d2d2c25045bac54869a19138d8ee3fd4 のソースと構築定義を確認した。構成図では BatchEnv の観測検査、実行図では Evaluation Actions の表示、学習ステップ図では Replay への書き込み順と重要度重みの正規化、データフロー図では Q の更新量の記録を追える。起動・一時停止・終了の状態遷移は引き続き同じである。

## Evidence gap

学習ステップ図は SerialTrainRunner と DefaultDQN の代表経路を追う。PPO は rollout をためてから更新するため、DQN の Sample の矢印を通らない。Pipeline の別スレッドでの更新はカードに示した。aux_spec を宣言する Env は今回の確認では Atari だけで、Trace の列名と AtariView が読む。`BatchState::active` は受け取る側の契約だけがあり、この欄を設定する Env・Runner・Agent はまだ無いので、生産者の矢印は描いていない。整数 ID の `Embedding` と token のマスクは Network の内部の仕組みで、部品と経路の図には載せていない。`DropKeys` と token のマスクを使う構成も、`apps/` の設定と bat には無い。実機の実行時間と外部サービスへの送信は今回の静的調査の範囲外である。

## 主なコード根拠

- 起動と終了: [RunnerApp.cpp](../../src/apps/runner/src/RunnerApp.cpp) の `OnInit`・`CompleteRunInitialization`・`OnRun`・`OnExit`、[RunnerFrame.cpp](../../src/apps/runner/src/RunnerFrame.cpp) の `OnClose`。Pause と速度表示: [StepStatusObserver.hpp](../../src/apps/runner/src/StepStatusObserver.hpp) の `SetTrainingPaused`・`OnTrainStepCompleted`。
- workspace と設定: [app_util.cpp](../../src/core/base/src/app_util.cpp) の `GetDataRootDir`・`WorkspaceService::Resolve`・`CreateWorkspaceConfigManager`。
- 構築と反復: [trainer.cpp](../../src/core/base/src/trainer.cpp) の `RunManager::RunManager`・`SerialTrainRunner::DoStep`・`PipelineTrainRunner::DoStep`・`RunnerThread::ProcessStep`、[thread.cpp](../../src/core/base/src/thread.cpp) の `ThreadBase::ThreadMain`。
- Agent の系統: [dqn.cpp](../../src/algo/dqn/src/dqn.cpp) の `InitDqn`、[default_dqn_agent.cpp](../../src/algo/dqn/src/default_dqn_agent.cpp) の `CreateActor`・`UpdateFromBatch`、[dqn_actor.cpp](../../src/algo/dqn/src/dqn_actor.cpp) の `Actor::MakeAction`、[dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp) の `Learner::UpdateFromBatch`・`SetupReplayBuffer`。
- 観測の加工は [Forwarder と Perception](../design/135_forwarder_and_perception.jp.md) と [LaneTimeTensorStore](../design/155_lane_time_tensor_store.jp.md) を参照。Actor と ReplayBuffer はそれぞれ [系列ストア](../../src/core/base/include/anet/tensor_store.hpp) を持つ。[SpecForwarder](../../src/core/base/include/anet/forwarder.hpp) の `GetRequiredSeries` が各部品の必要範囲を返す。[Actor](../../src/algo/dqn/src/dqn_actor.cpp) は直近の履歴を使い、[Learner](../../src/algo/dqn/src/dqn_learner.cpp) は `SetupReplayBuffer` で学習用の Forwarder を作り、`MakeSamplePerception` で抽選結果を加工する。範囲の決め方は [ADR0107](../adr/0107-series-ranges-are-declared-by-forwarder-parts-and-answered-by-the-built-forwarder.md)、最新行に合法手がない場合の行動選択と学習の違いは [ADR0108](../adr/0108-action-mask-is-read-from-the-latest-perception-row-and-a-row-without-legal-actions-stops-selection-but-zeroes-targets.md) を参照。
- Frame のキー: [forwarder.cpp](../../src/core/base/src/forwarder.cpp) の `DropKeysModule` が経験の受入れで指定キーを除き、[default_dqn_agent.cpp](../../src/algo/dqn/src/default_dqn_agent.cpp) の `frame_intake_`・`frame_specs_` が Frame の仕様を決める。Actor は [dqn_actor.cpp](../../src/algo/dqn/src/dqn_actor.cpp) の `SelectFrameKeys` で同じキーだけを device へ移す。決め方は [ADR0110](../adr/0110-dropkeys-removes-keys-from-the-stored-frame-and-defaultdqn-narrows-observations-by-intake-output-keys.md) を参照。
- 有効な行: [rl.hpp](../../src/core/base/include/anet/rl.hpp) の `BatchState::active`・`ReadActiveRows`・`RequireAllRowsActive`。DefaultDQN は有効な行だけで統計と Replay を更新し、[dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp) の `UpdateFromBatch` が有効な行の比率で更新の回数を加算する。過去の行を読む Perception、skip、エピソードごとのノイズ保持を使う Actor と、Rainbow・PPO・MuZero・ImageCls は無効な行で停止する。決め方は [ADR0109](../adr/0109-per-row-active-flag-lives-in-batchstate-and-the-receiving-agent-decides-how-to-handle-inactive-rows.md) を参照。
- Network の内部: 整数 ID の表引きと token のマスクは [ニューラルネットワーク](../design/130_neural_networks.jp.md) と [ADR0111](../adr/0111-token-mask-is-named-by-branch-key-carried-in-forward-context-and-blocks-declare-handling.md) を参照。
- 評価と通知: [rl.hpp](../../src/core/base/include/anet/rl.hpp) の `Notifier`（登録・解除・通知を同時に呼べる契約）、[observers.cpp](../../src/core/base/src/observers.cpp) の `EpisodeEvalObserver::OnLearn`・`Shutdown`、[rl.cpp](../../src/core/base/src/rl.cpp) の `Notifier::Shutdown`。
- Metrics の書き手: [metrics_logger.hpp](../../src/core/base/include/anet/metrics_logger.hpp) の `LogScalar`・`LogTrace`、[metrics_logger.cpp](../../src/core/base/src/metrics_logger.cpp) の `Log(tag, ConfigData)`（`config/<tag>.txt`）。読み手: [MetricsIngestor.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/service/MetricsIngestor.java)、[RunConfigService.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/service/RunConfigService.java)、[RangeStatsQuery.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/service/RangeStatsQuery.java)、[metrics_source.py](../../apps/tools/metrics_source.py)。cache の置き場所: [MetricsCacheDatabase.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/infra/MetricsCacheDatabase.java)、扱い: [ADR0015](../adr/0015-metrics-cache-disposable-derivative.md)。 [IngestScheduler.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/service/IngestScheduler.java) の `defersAppend` は、読み込みが追いついた後に追記だけを見つけた場合、次の取り込み時刻まで待つ。

- PPO の登録と学習は [ppo.cpp](../../src/algo/ppo/src/ppo.cpp) と [ppo_learner.cpp](../../src/algo/ppo/src/ppo_learner.cpp) の ComputeGae 呼び出しを参照。上位エピソードの抽選元は [dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp) の SetupReplayBuffer と [混合 Replay の決定](../adr/0101-top-episode-memory-is-a-second-replay-behind-a-mixing-wrapper.md) を参照。Env の補助データの仕様は [rl.hpp](../../src/core/base/include/anet/rl.hpp) の `EnvSpec::aux_spec` と、[gui.cpp](../../src/core/base/src/gui.cpp) の Trace の列の組み立てを参照。
- 評価行動の表示は [EvalActionPanel.cpp](../../src/apps/runner/src/EvalActionPanel.cpp#L740) の `PlanQValueRows` で決まる。合法手に絞っても強調行は残る。表示行とクリック先の行動番号は区別する。
- [Replay の書き込みと抽選](../../src/core/base/src/replay_buffer_impl.cpp) は、割引収益を計算してから打ち切りの終端行を書き、抽選時に補完行も含めて重みを求める。`learner.per.is_weight_norm_mode` は最大値で割る `max` が既定で、平均で割る `mean` と割らない `none` も使える。
- [Learner の更新量計測](../../src/algo/dqn/src/dqn_learner.cpp#L3203) は [任意購読](../../apps/runner/config/metrics_scalar.txt#L403) の対象ステップで動く。更新前後の差の L2 ノルムと、それを更新前のノルムで割った比を記録する。

## doc/code drift

[全体概要](../design/010_framework_overview.jp.md) §4.2 の表は画面パネルを apps/runner に挙げる。現在のソースは src/apps/runner/src にあり、配布用の実行体と設定は apps/runner にある。ビルド時の共通基盤のターゲット名は anet-core-base で、PPO は anet-algo-ppo からこれにリンクする。

## 言語について

説明は日本語、固定の Viewer UI と HTML の言語指定は英語。
