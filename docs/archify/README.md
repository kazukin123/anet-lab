# anet-lab Archify Atlas

実験を準備するときは 2 枚目、学習と記録のタイミングを確かめるときは 3 枚目、終了を待つ理由を調べるときは 5 枚目から読める。全体の構成は 1 枚目から順に追う。

## 推奨閲覧順

| 順序 | 図 | 何が分かるか | 表示 | ファイル |
|---:|---|---|---|---|
| 1 | システム構成 | 画面、学習スレッド、Agent、環境、記録を読む別プロセスの境界 | [表示](https://kazukin123.github.io/anet-lab/docs/archify/anet_lab_00_system_architecture.html) | [HTML](anet_lab_00_system_architecture.html) / [JSON](anet_lab_00_system_architecture.archify.json) |
| 2 | Run の手順 | Workspace を選び、実行・休止・評価を経て結果を比較するまで | [表示](https://kazukin123.github.io/anet-lab/docs/archify/anet_lab_10_run_workflow.html) | [HTML](anet_lab_10_run_workflow.html) / [JSON](anet_lab_10_run_workflow.archify.json) |
| 3 | 学習ステップ | Serial での行動、終了通知、Replay の抽選、更新、記録の順序 | [表示](https://kazukin123.github.io/anet-lab/docs/archify/anet_lab_20_training_step_sequence.html) | [HTML](anet_lab_20_training_step_sequence.html) / [JSON](anet_lab_20_training_step_sequence.archify.json) |
| 4 | 実験データ | 観測から学習するデータと、Run に残すデータの違い | [表示](https://kazukin123.github.io/anet-lab/docs/archify/anet_lab_30_experiment_dataflow.html) | [HTML](anet_lab_30_experiment_dataflow.html) / [JSON](anet_lab_30_experiment_dataflow.archify.json) |
| 5 | 実行と終了 | Pause が止める処理、終了時の待ち合わせ、例外の行き先 | [表示](https://kazukin123.github.io/anet-lab/docs/archify/anet_lab_40_runtime_lifecycle.html) | [HTML](anet_lab_40_runtime_lifecycle.html) / [JSON](anet_lab_40_runtime_lifecycle.archify.json) |

## 生成根拠の Git revision

`000cc27b58e54f8e7b2709a6015376d9ddd69290` を基準に、作業ツリーにある実装・配布設定・ビルド定義を照合した。表示リンクは GitHub Pages 用。ローカルでは HTML を開く。図とカードの本文は日本語で、`meta.locale` は省略した。固定の Viewer UI と HTML の言語指定は英語。

## 図を読むときの手掛かり

### 1. 構成と所有者

中央の矢印は起動から記録まで、上下の矢印は行動と学習の受け渡しを表す。Actor が決めた行動を受け取って `BatchEnv::Step` を呼ぶのは TrainRunner。DefaultDQN では Agent が NetworkModel を所有し、Actor は設定に従ってモデルを共有するか、自分用の写しを使う。[行動選択と Step](../../src/core/base/src/trainer.cpp#L609)、[Actor の生成](../../src/algo/dqn/src/default_dqn_agent.cpp#L1002)、[所有者の判断](../ownership_guideline.md#L88)を参照。

- Runner は C++20・libtorch・wxWidgets を使う。`AnetRLRunner` は共通基盤 `anet-core-base` と各 Agent・Env をリンクし、Atari は有効な構成で加わる。[外部依存](../../CMakeLists.txt#L172)と[リンク対象](../../src/apps/runner/CMakeLists.txt#L47)を参照。
- Metrics Viewer は Java 17・Spring Boot の別プロセス。Python の分析ツールとも、Run フォルダのファイルを通じて記録を共有する。[Viewer のビルド定義](../../src/apps/metrics-viewer/pom.xml#L24)と[Python の入力選択](../../apps/tools/metrics_source.py#L13)を参照。

### 2. Workspace から実行へ

`--workspace`、`--select-workspace`、`--config` のうち 2 つ以上を指定すると起動時に停止する。Workspace では共通設定に `app.runs_dir` と個別設定を重ね、Run の選択と CLI の適用後にも出力先が変わっていないか調べる。`--config` の直接指定では Workspace を経由しない。[入力源の選択](../../src/core/base/src/app_util.cpp#L261)、[設定の重ね合わせ](../../src/core/base/src/app_util.cpp#L540)、[CLI と参照解決](../../src/core/base/src/config_impl.cpp#L36)を参照。

[RunManager](../../src/core/base/src/trainer.cpp#L1063) が学習用の Env、Agent、TrainRunner を組み、評価とメトリクスの購読を設定する。[配布設定](../../apps/runner/config/common.txt#L4) の `run.train.runner_type` は `pipeline`、[キーがないときの初期値](../../src/core/base/src/trainer.cpp#L852)は `serial`。評価タグを宣言しただけでは定期評価は始まらない。

### 3. 学習ステップ

[SerialTrainRunner::DoStep](../../src/core/base/src/trainer.cpp#L564) で更新できる 1 回を描いた。最初だけ Reset し、以後は前の `continue_state` を使う。終端のある Step ではグループごとに `EpisodeEndEvent` を送り、経験には `next_state` を使う。両者の違いは[離散環境の終端処理](../../src/core/base/src/env.cpp#L803)で確認できる。

1. [Actor](../../src/algo/dqn/src/dqn_actor.cpp#L1799) は使うキーを選び、必要な履歴から Perception を作る。行動選択の入力と Replay 用に保存する Frame の関係は [ADR 0107](../adr/0107-series-ranges-are-declared-by-forwarder-parts-and-answered-by-the-built-forwarder.md) と [ADR 0110](../adr/0110-dropkeys-removes-keys-from-the-stored-frame-and-defaultdqn-narrows-observations-by-intake-output-keys.md) にある。
2. [DefaultDQNAgent](../../src/algo/dqn/src/default_dqn_agent.cpp#L1312) が Learner の呼び出しを受ける。有効な行が 1 行もなければここで空の結果を返す。学習が有効で対象の行があれば、内部の [Learner](../../src/algo/dqn/src/dqn_learner.cpp#L1976) が経験を Push し、蓄積量と更新の条件を満たす回だけ Sample する。抽選から更新までを 1 ステップ中に複数回繰り返すこともある。
3. [通知とカウンター](../../src/core/base/src/trainer.cpp#L650)の処理では、結果リストが空でなければ `LearnEvent` を 1 件、続いて毎回 `TrainEvent` を送る。カウンターを進めるのは通知後。最後の `LogScalar` は、[Notifier](../../src/core/base/src/rl.cpp#L1279) から呼ばれた [Observer](../../src/core/base/src/observers.cpp#L1197) が値を記録する例である。

[Pipeline](../../src/core/base/src/trainer.cpp#L739) は前の処理の完了を待ち、通知してから今回の行動を決める。前回の経験の学習と今回の Env の Step が重なる。

例えば、2 回目の `DoStep` では [1 回目の経験を学習に渡し](../../src/core/base/src/trainer.cpp#L771)、[保持する経験とカウンターを 2 回目の値に置き換える](../../src/core/base/src/trainer.cpp#L793)。[3 回目の冒頭](../../src/core/base/src/trainer.cpp#L739)で送る `TrainEvent` には、1 回目の経験に対する学習結果と 2 回目の経験・カウンターが一緒に入る。結果が空でないときは、その直前の `LearnEvent` でも同じ組み合わせになる。

[PPO](../../src/algo/ppo/src/ppo_learner.cpp#L380) は rollout がそろってから更新し、[評価セッション](../../src/core/base/src/trainer.cpp#L381)は学習を行わない。

### 4. 学習用データと Run の記録

- 左の 2 列は経験の流れ。Actor から下へ進み、ReplayBuffer から Learner へ上がる。[Replay の保持先](../../src/algo/dqn/src/dqn_learner.cpp#L1104)は CPU で、[抽選後に学習用の device へ転送する](../../src/algo/dqn/src/dqn_learner.cpp#L2011)。先読みが有効なら [Replay 側で転送](../../src/core/base/src/replay_buffer_impl.cpp#L2572)し、[転送済みのバッチを受け取る](../../src/core/base/src/replay_buffer_impl.cpp#L2703)。Replay の先読みと [Pipeline の並行実行](../../src/core/base/src/trainer.cpp#L739)は別の設定である。
- [独立した状態価値 V](../../apps/runner/config/agent.txt#L418) は既定で無効。有効なら [環境の報酬の列](../../src/algo/dqn/src/default_dqn_agent.cpp#L1369)を足し、[エピソード終了時に割引収益を書き戻す](../../src/core/base/src/replay_buffer_impl.cpp#L1702)。打ち切りだけで終わった場合は既定で除外する。通常の Replay から抽選した行のうち、教師のある行で [V の損失](../../src/algo/dqn/src/dqn_learner.cpp#L3164)を計算する。V は専用の optimizer を使い、既定では Q の特徴に勾配を返さない。Dueling の V とは用途が異なる。[ADR 0113](../adr/0113-state-value-is-second-auxiliary-network-without-target.md) と [ADR 0114](../adr/0114-replay-discounted-return-columns-are-named-and-may-use-return-only-rewards.md) を参照。
- [MetricsLogger](../../src/core/base/include/anet/metrics_logger.hpp#L202) は `scalar` にタグ、ステップ、値を、`trace` にタグ、ステップ、レーン、データを記録する。[動画](../../src/core/base/src/metrics_logger.cpp#L846)は MKV にフレームを書き、タグごとのパスを `video` として残す。設定によっては PNG も書く。[Viewer の設定表](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/service/RunConfigService.java#L32)は `config/config_data.txt` を読む。
- [Viewer](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/infra/MetricsSource.java#L19) と [分析ツール](../../apps/tools/metrics_source.py#L13)は `metrics.jsonl` を優先し、無ければ `metrics.jsonl.gz` を読む。[ADR 0015](../adr/0015-metrics-cache-disposable-derivative.md) のとおり、`metrics_cache.db` は正本から作り直せる。[inspect_run.py](../../apps/tools/inspect_run.py#L655) は鮮度などの条件を満たすキャッシュを使える。数値の転送先には [TensorBoard](../../apps/tools/tb_bridge.py#L92) と [MLflow](../../apps/tools/mlflow_bridge.py#L202) がある。

### 5. 実行と終了

状態図はアプリケーションの処理も含む。[RunnerStatus](../../src/core/base/include/anet/rl.hpp#L1416) の列挙値は `NOT_INITIALIZED`、`RUNNING`、`COMPLETED` の 3 つ。[RunManager](../../src/core/base/src/trainer.cpp#L1090) は構築成功で `RUNNING` になり、指定ステップ数に達すると [TrainRunner が STOP で COMPLETED に移る](../../src/core/base/src/trainer.cpp#L137)。ウィンドウを閉じるだけでこの値になるとは限らない。

- [構築スレッドの終了を待って結果を受け取る](../../src/apps/runner/src/RunnerApp.cpp#L479)。[構築中に閉じる要求を受けた場合](../../src/apps/runner/src/RunnerApp.cpp#L499)は結果を受け取ってから閉じる。終了要求も例外もなく構築に失敗した場合は、画面に `Run initialization failed` が残る。
- [Pause](../../src/core/base/src/thread.cpp#L43) は次の処理を始めないためのフラグ。実行中の処理がすべて終わるまで待つ操作ではない。[定期評価](../../src/core/base/src/observers.cpp#L667)は学習の通知に応じて起動する。バックグラウンドなら次の同じタグの評価を投入する前に前回の完了を待つ。
- [通常の Close](../../src/apps/runner/src/RunnerFrame.cpp#L1829) では学習スレッドを停止して待つ。バックグラウンドの評価を待つ必要があり、終了を取り消せる場合に `Keep running` を選ぶと、スレッドを起動し直す。直前に休止していた場合は休止したままにする。閉じる場合は設定に従って保存し、[バックグラウンドの評価を回収](../../src/core/base/src/observers.cpp#L586)してログを閉じる。待ち時間を過ぎても協調停止を要求してから結果を待つため、期限は強制終了時刻にはならない。
- [Pipeline の最後の結果](../../src/core/base/src/trainer.cpp#L695)は終了時にも回収する。学習や評価の worker で起きた例外は結果の取得時に届く。[学習スレッドの例外](../../src/apps/runner/src/RunnerApp.cpp#L620)はメインスレッドに渡して再送出し、[致命的な失敗](../../src/apps/runner/src/RunnerApp.cpp#L938)として報告する。例外経路では通常の Close と同じ保存順を保証できない。

## doc/code drift

| 箇所 | 資料の記載 | 実装で確認した動作 |
|---|---|---|
| 学習回数 | [用語表](../design/010_framework_overview.jp.md#L83)は `learn_step` を学習更新数としている。 | Serial は [結果リストの件数](../../src/core/base/src/trainer.cpp#L672)を加える。[学習無効の DQN](../../src/algo/dqn/src/dqn_learner.cpp#L1976) でも有効な行があれば、評価を動かすために 1 件返す。更新回数と必ずしも一致しない。 |
| Pipeline | [担当表](../design/100_runtime_and_configuration.jp.md#L103) と [設定表](../design/100_runtime_and_configuration.jp.md#L337)には、行動選択と学習も重なると読める記述がある。 | [同じ文書の詳細](../design/100_runtime_and_configuration.jp.md#L323)と [DoStep](../../src/core/base/src/trainer.cpp#L766) では、今回の行動を決めてから前回の経験を学習に渡す。 |
| 手動保存 | [設計 160](../design/160_applications_and_tools.jp.md#L421) は UI で休止しないとしている。 | [Save Checkpoint](../../src/apps/runner/src/RunnerFrame.cpp#L1742) は [設計 020](../design/020_user_guide_run.jp.md#L567) のとおりダイアログの前に休止する。キャンセルしても自動で再開しない。 |
| 終了 | [Close の順序](../design/160_applications_and_tools.jp.md#L408)には評価の回収を待つ処理が抜けている。 | [Keep running は終了を取り消す](../../src/apps/runner/src/RunnerFrame.cpp#L1848)。終了を続ける場合は[バックグラウンド評価の回収](../../src/apps/runner/src/RunnerFrame.cpp#L1866)、[TrainRunner の終了](../../src/apps/runner/src/RunnerApp.cpp#L869)を経て [MetricsLogger を解放する](../../src/apps/runner/src/RunnerApp.cpp#L899)。 |
| Viewer の取り込み | [設計 160](../design/160_applications_and_tools.jp.md#L426) では旧 Workspace の最後の利用が終わると gzip を閉じ、サイズや更新時刻が変わるとキャッシュを破棄する。 | [取り込み用のセッション](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/service/WorkspaceManager.java#L84)は共有し、[最後の読み手が利用を終えた時点](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/service/WorkspaceManager.java#L439)では閉じない。[読み込み済みの位置や内容を照合](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/infra/MetricsCacheDatabase.java#L269)し、通常の追記で世代は変えない。 |
| 評価の trace | [ADR 0047](../adr/0047-mirror-eval-instance-subscribes-dormant-trace-and-trace-rows-carry-timestamp.md#L17) は未稼働の鏡写し評価への購読と行ごとの時刻を定めた。 | [定期設定のない評価](../../src/core/base/src/trainer.cpp#L983)は購読を見送り、[trace の書き手](../../src/core/base/include/anet/metrics_logger.hpp#L213)に時刻はない。[設計 140](../design/140_observability.jp.md#L553) も時刻を未実装としている。 |
| Viewer のポート | [起動ログ](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/MetricsViewerApplication.java#L26)には既定値 8080 と出る。 | [配布設定](../../src/apps/metrics-viewer/src/main/resources/application.properties#L4) は 8082。実際の接続には起動時の上書きも考慮する。 |

## Evidence gap

- 図は Runner と DefaultDQN を中心にした代表経路。全 Agent・全 Env に共通する実行順や、すべての観測の履歴長を定めるものではない。[ADR 0109](../adr/0109-per-row-active-flag-lives-in-batchstate-and-the-receiving-agent-decides-how-to-handle-inactive-rows.md) のとおり、無効な行の扱いは受け取る Agent によって変わる。
- Pipeline で通知される経験と学習結果のずれが、各メトリクスの記録や評価に与える影響は測っていない。
- 調査したのはリポジトリの実装と設定。実際の GPU 利用、処理時間、エンコーダの利用可否、外部ツールへの転送結果、例外時の出力ファイルの完全性は確認していない。
