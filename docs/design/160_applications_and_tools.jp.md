# アプリケーションとツール

> 主たる観点: 機能単位（Runner GUI、Metrics Viewer、Optuna harness）

## 1. はじめに

### 1.1 目的

本書は、ANETの共通runtimeを人間または外部processから利用するapplicationとtoolの責務、接続、process境界を説明する。Runner、Metrics Viewer、OptunaがRun directoryを介して疎結合に連携する構造を明確にする。

### 1.2 対象読者

- Runner GUI、分析tool、実験harnessを変更する開発者
- UI thread、Trainer thread、background loader、runner子processのlifetimeを確認する開発者
- Run artifactを介したapplication間contractをレビューする担当者

### 1.3 記載範囲

実行時の配置と起動方法を扱う。Runner と Metrics Viewer のソースは `src/apps/`、実行体と jar、設定、起動 launcher、道具は `apps/` に置く。Agent、Env、学習loop、metric生成の内部は各設計文書を参照する。
Metrics Viewerの内部仕様（cache schema、設定一覧、HTTP API、依存ライブラリ）は[Metrics Viewer](210_metrics_viewer.jp.md)を正本とし、本書ではprocess境界と接続だけを扱う。

## 2. コンポーネント定義

### 2.1 ANET RL Runner

| コンポーネント | 定義 |
|---|---|
| `RunnerApp` | wxWidgets application entry。config、RunManager、RunnerThread、GUI、loggingのlifecycleを統括する。Run directory自体は`MetricsLogger`が保持する |
| `WorkspaceService` | coreのapplication共通基盤。workspace pathと新規名の検証・解決・新規生成、MRU、`last_workspace.txt`、config合成、`app.runs_dir`不変条件を管理する |
| workspace選択dialog | Runner固有GUI。履歴、`workspaces/`直下一覧、任意path参照、新規名、`workspace.dialog_skip`選好を起動前に選択する。新規名は`WorkspaceService`の検証結果を入力欄の下へ即時表示し、不正な間はOKを無効化する |
| `RunnerFrame` | menu、status bar、4本のtoolbar pane、close順序を管理するmain window。Train eventから生成したstatus snapshotを`UIDataStore`で受け取り、`wxUpdateUIEvent`で操作状態と表示値を同期する。wxAUIの制約吸収（dockサイズ往復・遷移時同期・pane⇄メニュー連動）は基底`anet::rl::gui::AuiLayoutFrame`（gui.hpp）が担う。現在Centreにいる主paneは隠れるかfloatするまで占有を保ち、離れたら相方を昇格する。隠れた占有者がCentre情報を保ってdockedで再表示されると取り戻し、側面へdockしたpaneはそこに留まる。一方がCentreで相方が主pane専用のLeft/Rightの列なら幅を、Centreと同じ幅のTop/Bottomの帯なら高さを等分し、置き場の変化時は200msのUPDATE_UIでも当てる。Centreの主paneのcaptionの末尾には`[Centre]`を付ける。最後の主paneを隠す・pinで外すことを止める判定を各導線で共有し、✕・pin・Floatableと占有規則は200msのUPDATE_UIで状態から適用する。未知の経路で主paneが不在ならTrainをCentreへ戻し、両方CentreならEvalを降格してWARNする。paneの表示切り替えでwindow sizeは変更しない |
| `anet::rl::gui::Panel` | Env固有Viewなどの共通panel。構築時に明示styleにも`wxFULL_REPAINT_ON_RESIZE`を加え、停止中もresize後の画面全体を描き直す。Viewごとの指定は不要。別windowであるwxGLCanvasは各canvas側で設定する。`wxEVT_CHAR_HOOK`を`EVT_FORWARDED_KEY`へ転送し、`Skip`で標準のキー処理を続けながら`StopPropagation`で親への伝播を止める。Panelより上でキーを受ける部品は`EVT_FORWARDED_KEY`を使う。 |
| `TrainPanel` | Train eventからEnv固有Viewを更新し、GUI timerで断面を描画する |
| `EvalPanel` | 専用`EvalRunner`をtimerまたは強制行動で駆動し、clone modelの同期を管理する |
| `EvalActionPanel` | Eval ActorのAction候補を可視化し、選択Actionを`EvalPanel`へ渡す。`full_q_quantiles`があれば優先し、なければ`q_quantiles`、`q_values`へfallbackする。ヒストグラムの平滑化半径 `EvalActionPanel.smooth_radius` は1以上の整数で、コードの既定は4。平滑化を無効にする設定でも、起動時に半径を検証する。ヒストグラムのビン数 `EvalActionPanel.hist_bins` は 1 以上の整数として構築時に検証する。Q と同じ局面の観測の `action_mask` を読み、`Legal Only` では合法な行動だけを並べる。非合法でもハイライトする行は残し、色の計算から除く。外すと全行動を表示し、表の非合法行の背景に灰色を重ねる。ハイライトの色を優先する。 |
| `LogPanel` | wxLogの画面表示とlevel filterを提供する。WARN以上とVERBOSEの色分け、薄い時刻、未確認のWARN/ERRORの件数、Auto-scroll・Wrap・Indent・全体コピー・クリア・検索の操作帯を持つ |
| `DefaultViewFactory` | Env class IDからTrain/Eval用Viewを生成する |
| `ImageProviderManager` | configで定義された画像Provider/Observerを生成・登録する |
| `RunnerThread` | Train RunnerをUI threadから分離し、pause、resume、stopを提供する |

### 2.2 Metrics Viewer

| コンポーネント | 定義 |
|---|---|
| `MetricsViewerApplication` | Spring Boot application entry |
| `RunScanner` | runs directory直下から`metrics.jsonl`または`metrics.jsonl.gz`を持つRunを列挙する |
| `MetricsCacheDatabase` | RunごとのSQLite cache、source fingerprint、generation、短命connectionを管理する |
| `MetricsIngestor` / `LodIngestWriter` | JSONL/gzipをstreaming parseし、L0、factor 4 LOD、`TagStats`を同一transactionで更新する |
| `IngestScheduler` / `LoadingThread` | actionable Runへpriority 3 : background 1で1 blockずつ単一writerへ配分し、terminal/no-op Runは同一cycleで再検査しない |
| `MetricsRepository` | Runごとの短命read snapshotでrange解決、点数quota、単一LOD projectionを組み立てる |
| `MetricsService` | Run metadata、range query semaphore、priority集合を提供するapplication service |
| `MetricsViewerController` | `/api/runs.json`、`/api/metrics.json`、`/api/runs/prioritize`、`/api/config.json`、`/api/range-stats.json`を公開するREST controller |
| `MetricsViewerClientApp` | browser側のRun/tag選択、viewport、Reload、取り込みpoll、描画世代を所有する |
| `DataFetcher` / `DataCache` | viewport単位のrange取得、binary projection decode、3画面window置換を担当する |
| `PlotlyController` / `TagInfoPanel` | raw/MinMax/Mean/Band、signed-log、zoom/pan、scroll lockを扱い、tag名から全期間と表示範囲の統計を開く |

### 2.3 Optuna harnessとlauncher

| コンポーネント | 定義 |
|---|---|
| `dropmerge_optuna.py` | DropMerge domain、CLI、探索parameterを定義するentry script |
| `DropMergeDomain` | 探索空間、generated config、cost、score tagをまとめるdomain adapter |
| `OptunaHarnessRuntime` | dry-run、run-trial、run-study、summary、cleanupを実行する共通runtime |
| `RunnerProcessManager` | runner子processの起動、timeout、中断、終了を管理する |
| `MetricsSummarizer` | `metrics.jsonl`または`metrics.jsonl.gz`を指定`exp_step` windowで集計する |
| Optuna storage/artifact store | trial state/attributesとDashboard用artifactを永続化する |
| `compress_workspace_metrics.py` | workspaceの完了Runを検査し、検証済みgzipへRun単位で移行する |
| `.bat` launcher | Runner、通常/Optuna Metrics Viewer、Optuna Dashboard、workspace metrics圧縮の入口を提供する |

## 3. コードマップ

### 3.1 Runner

| 領域 | 主なファイル |
|---|---|
| application entry、config、logging | [RunnerApp.hpp](../../src/apps/runner/src/RunnerApp.hpp)、[RunnerApp.cpp](../../src/apps/runner/src/RunnerApp.cpp) |
| workspace共通基盤 | [app_util.hpp](../../src/core/base/include/anet/app_util.hpp)、[app_util.cpp](../../src/core/base/src/app_util.cpp) |
| workspace選択GUI | [WorkspaceDialog.hpp](../../src/apps/runner/src/WorkspaceDialog.hpp)、[WorkspaceDialog.cpp](../../src/apps/runner/src/WorkspaceDialog.cpp) |
| main frame、pane、入力操作 | [RunnerFrame.hpp](../../src/apps/runner/src/RunnerFrame.hpp)、[RunnerFrame.cpp](../../src/apps/runner/src/RunnerFrame.cpp) |
| Train View | [TrainPanel.hpp](../../src/apps/runner/src/TrainPanel.hpp)、[TrainPanel.cpp](../../src/apps/runner/src/TrainPanel.cpp) |
| Eval View、model同期 | [EvalPanel.hpp](../../src/apps/runner/src/EvalPanel.hpp)、[EvalPanel.cpp](../../src/apps/runner/src/EvalPanel.cpp) |
| 評価行動・ログ・補助pane | [EvalActionPanel.cpp](../../src/apps/runner/src/EvalActionPanel.cpp)、[LogPanel.cpp](../../src/apps/runner/src/LogPanel.cpp) |
| EvalTracePanel | [EvalTracePanel.hpp](../../src/apps/runner/src/EvalTracePanel.hpp)、[EvalTracePanel.cpp](../../src/apps/runner/src/EvalTracePanel.cpp) |
| HeatMapPanel | [HeatMapPanel.hpp](../../src/apps/runner/src/HeatMapPanel.hpp)、[HeatMapPanel.cpp](../../src/apps/runner/src/HeatMapPanel.cpp) |
| Conv2dPanel | [Conv2dPanel.hpp](../../src/apps/runner/src/Conv2dPanel.hpp)、[Conv2dPanel.cpp](../../src/apps/runner/src/Conv2dPanel.cpp) |
| ErrorDialog | [ErrorDialog.hpp](../../src/apps/runner/src/ErrorDialog.hpp)、[ErrorDialog.cpp](../../src/apps/runner/src/ErrorDialog.cpp) |
| Trace 再生と列の表示（`gui::TracePlayer` など） | [gui.hpp](../../src/core/base/include/anet/gui.hpp)、[gui.cpp](../../src/core/base/src/gui.cpp) |
| runtime接続 | [trainer.hpp](../../src/core/base/include/anet/trainer.hpp)、[trainer.cpp](../../src/core/base/src/trainer.cpp) |
| default config | [apps/runner/config](../../apps/runner/config) |

離散の強制行動は、EvalPanelが初期化時に保持したActionSpecで有効範囲を確認する。範囲外なら指定値と有効範囲をstatus field 0へ英語で表示し、Runログには出さない。Live復帰・model同期より前に戻るため、環境、step数、Trace選択は変わらない。EvalRunnerも両コンストラクタで対象環境のActionSpecを保持し、直接渡された範囲外の強制行動はReset・Actor実行・Stepより前にfail-fastする。判定時にEnvSpecを再取得しない。

範囲内の強制行動では、キー操作と EvalActionPanel のクリックのどちらも `EvalRunner::EnsureEnvReset` で初回の Reset を済ませ、`IsActionLegal` で lane 0 の行動を調べる。偽ならステータス欄 0 に `Action 2 is not legal now.` のように表示し、Live 復帰・同期・Step を行わない。問い合わせ自体は状態を変えず、Reset 前や `action_mask` がない場合には `nullopt` を返す。Runner は直接指定された場合も Agent の設定にかかわらず Env の観測で検査し、合法でなければ Actor に渡す前に止める。

#### EvalPanel の終端表示

EvalPanel は lane 0 のエピソードが終わると、View の外側の余白に約 0.5 秒間、3 DIP の枠を表示する。Done は暗い背景では明るい水色、明るい背景では濃い青、Truncated と両フラグ成立は琥珀色を使う。`app.eval_panel.episode_end_border = false` で枠を無効にできる（既定は有効）。

Runner のステータスバーに直近 1 件の結果を `Last Eval: 184 steps  R +92.5  DONE` のように表示する。`Last Eval:` に続けて長さ、合計報酬、終了理由（`DONE`、`TRUNCATED`、`DONE+TRUNC`）の順に左詰めで並べる。文字色とフォントは隣の速度欄と同じステータスバー標準のものを使う。終了理由の長さの差は行末の余白で吸収する。長さと報酬には終端ステップを含む。複数 lane が共有するエピソードでは Runner が集計したグループ全体の報酬を表示する。

初回終端以降、Live の自動再生中も一時停止中も最新結果を表示する。Trace の過去ステップ表示中は結果欄を隠し、Live に戻ると最新結果を再表示する。Trace に画像がないステップでは View と同じ位置・大きさに `no data for this step` を表示する。Eval と Train の View は上下左右とも同じ余白を使う。

### 3.2 Metrics Viewer

| 領域 | 主なファイル |
|---|---|
| Spring entry/config | [MetricsViewerApplication.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/MetricsViewerApplication.java)、[application.properties](../../src/apps/metrics-viewer/src/main/resources/application.properties) |
| scan/source identity | [RunScanner.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/infra/RunScanner.java)、[MetricsSource.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/infra/MetricsSource.java) |
| SQLite cache | [MetricsCacheDatabase.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/infra/MetricsCacheDatabase.java)、[MetricsIngestor.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/service/MetricsIngestor.java)、[LodIngestWriter.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/service/LodIngestWriter.java) |
| scheduling/query | [IngestScheduler.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/service/IngestScheduler.java)、[LoadingThread.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/service/LoadingThread.java)、[MetricsRepository.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/service/MetricsRepository.java)、[MetricsService.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/service/MetricsService.java) |
| REST API | [MetricsViewerController.java](../../src/apps/metrics-viewer/src/main/java/io/github/kazukin123/anetlab/metricsviewer/view/MetricsViewerController.java) |
| browser UI | [index.html](../../src/apps/metrics-viewer/src/main/resources/static/index.html)、[metrics-viewer.js](../../src/apps/metrics-viewer/src/main/resources/static/metrics-viewer.js)、[metrics-viewer.css](../../src/apps/metrics-viewer/src/main/resources/static/metrics-viewer.css) |

### 3.3 Optunaとlauncher

| 領域 | 主なファイル |
|---|---|
| DropMerge CLI/domain | [dropmerge_optuna.py](../../apps/tools/dropmerge_optuna.py) |
| harness共通runtime | [optuna_common.py](../../apps/tools/optuna_common.py) |
| Runner launcher | [10_run.bat](../../apps/10_run.bat) |
| workspace対応補助launcher | [resolve_workspace.bat](../../apps/tools/resolve_workspace.bat)、[31_tb_bridge.bat](../../apps/31_tb_bridge.bat)、[41_mlflow_bridge.bat](../../apps/41_mlflow_bridge.bat) |
| Metrics Viewer launcher | [22_metrics_viewer_java.bat](../../apps/22_metrics_viewer_java.bat) |
| Dashboard launcher | [23_optuna_dashboard.bat](../../apps/23_optuna_dashboard.bat) |
| 詳細運用仕様 | [optuna.md](optuna.md) |

### 3.4 Evaluation Trace

`EvalTracePanel`は右端の列に一つだけ置く常設paneで、ViewメニューとPanelツールバーから表示する。既定は非表示。既定はstepの降順で新しい行を上に並べ、列見出しのクリックで数値の降順・昇順を切り替える。報酬が非ゼロの行と終端行に色を付ける。`max_rows`は既定1000、`pct_window`は既定10000で、ともに1以上の整数とする。明示的に閉じた間は購読を付けたまま生成をskipし、再表示では履歴・百分位・診断の窓をすべて空にする。最大化による一時非表示は`IsPaneOpen`が`savedHiddenState`を参照して開いたままと判定し、Trace本体と追従paneのsnapshot取得・選択・診断を継続する。メニューのcheckも同じ判定に従い、最大化中の明示開閉は復元用フラグと同期する。

paneを閉じた間は`StepTraceBuilder::Suspend`でstep診断を休ませる。開いたときは`Resume`を呼び、採点用の写しが無ければ`EvalPanel::SyncModel`を通してActorをその場で同期する。起動時から閉じている場合も生成器を作った直後に休ませ、宣言だけで写しの費用をかけない。

列幅は見出しと標準余白から始め、新規行の表示値と遅延確定した列だけを計測して拡張する。保持中の全行は毎step走査せず、短い値への入替えや古い行の削除でも縮めない。手動調整列はその表示中の自動変更を止め、明示的な開き直しで幅と履歴を初期化する。テーマ・フォント・DPI変更には追従し、最小幅は操作バー全体と、表示の並びで左端から最初の行動列までの現在の合計幅（余白・縦スクロールバーを含む）の大きい方とする。行動列が無ければ操作バーだけを基準とし、連続行動は最初の次元別行動列までとする。列幅・外観変更時に更新し、ドック／フロートとRunnerの幅縮小処理でも守る。左端の1列は`wxGrid::FreezeTo`で固定し、横スクロールしても常に表示する。固定列の見出しは別windowなので、ソート印の再描画は両方の見出しへ行う。残りの列は横スクロールとする。通常セル・見出し・罫線・固定列の境界線・選択はシステム色を使う。非ゼロ報酬には緑、終端には橙の薄い色を標準背景へ重ね、終端を優先する。選択背景と選択文字色は行の強調より優先する。行選択の強調を列見出しへ波及させず、見出しのシステム配色はLive／Traceで変えない。色付けの設定は持たない。

固定した左端の列のほかは、見出しのドラッグで表示の並びを入れ替えられる。wxの列ドラッグ（`EnableDragColMove`）は固定列と併用できないため、gui.hpp/cppの`gui::EnableColumnDragMove`が見出しのドラッグと差し込む境界の印を受け持ち、移動はwxの表示位置（`SetColPos`）に任せる。固定列は動かさず、その前へも入れない。固定列の表示位置を変えないので、wxが固定域を列番号で数える処理と表示位置は一致したまま保たれる。移動の前に`wxEVT_GRID_COL_MOVE`を送り、移動の後で最小幅を測り直す。列番号と値・列幅・ソート印の対応は変わらない。列の境界の帯を掴む操作は列幅の変更としてwxに残す。並びは保存せず、明示的な開き直しで設定の列番号の順へ戻す。行の高さは外観から決め、ドラッグでは変えない。選べる行はTraceの1行だけとする。wxの範囲選択の通知は拒否できないため、セルのドラッグ・Shift／Ctrlのクリック・全選択などで広がった選択は、同じ処理の中でTraceの行（Liveなら選択なし）へ戻す。選択の解除だけの操作は戻さない。

操作バーは、Play/Pauseのトグル・Stop・Step back・Step forward・Slower・Fasterの順の6アイコンと、slider・速度表示を持つ。16 DIPの記号とシステム文字色をメインツールバーと共有し、無効表示はwxに委ねる。コマ送りは縦棒の右に右三角、コマ戻しは左三角の右に縦棒で、メインのEval Stepも同じ送り記号を使う。Trace中は操作バー全体を2 DIPの赤枠で囲み、再生・一時停止・行選択の間も維持する。枠の領域を常に予約して配置を動かさず、Live復帰ですべて消す。captionのTrace表示と通常のactive/inactive配色も維持する。

`TraceFollower`は`CreateTraceSnapshot`によるsnapshot生成・snapshot表示・Live復帰の共通interfaceで、EvalPanelのView、EvalActionPanel、Conv2dが実装する。interfaceと再生・表示補助はcoreのgui.hpp/cppに置き、行の生成はmetrics機能群へ依存する。履歴は開いていたpaneの不変snapshotに加え、ダンプ用に遷移前状態のTensor参照、action_infoとstep_resultの共有参照、counts、Runner・Env・Agent名、通知時点のforcedを保持する。行削除とpane閉鎖で解放する。Conv2dはCPU活性を保持し、選択時に画像化する。paneを開く前の行は`no data for this step`となる。SweepHeatMapは追従しない。

行を選ぶとTraceモードとなりEvalPanelを停止する。行tではEval Viewが遷移後、Q/Conv2dが判断時点を表示し、captionに`Trace: step`を出す。`gui::TracePlayer`はwxの実機操作に依存しない再生制御を担当する。`gui::AppendTracePercentile`と`gui::FormatTraceValue`も同じ機能群に置く。書式は列定義のメソッドにせず、列定義・値・行動情報を受け取るGUI関数で算出する。TracePlayerへは表の下端から上端の再生順で行IDを渡す。再生はLiveなら下端から、Traceなら選択行から上へ進み、上端で止まる。上端で停止中の再生だけは下端へ戻る。コマ送りと戻るは端で止まる。Liveでコマ送りを押すと表の上端でTraceに入り`Trace: end`を出す。Liveでコマ戻しを押すと表の上から2行目で`Trace: step back`、1行だけならその行で`Trace: start`を出す。速度は1/8〜8倍、1xはEvalのfps×step_per_frameである。速度ラベルとstatus通知はx0.125・x0.25・x0.5・x1・x2・x4・x8とする。

停止、表でのEsc、手動行動、Eval Resume、Trace paneを明示的に閉じる操作（✕・メニュー・ツールバー・Reset Layout）でLiveに戻る。Liveに戻すだけではEvalを再開しない。手動行動はLiveへ戻してから実行する。空履歴では操作列とsliderを無効にする。FPS 0では`CanPlay`によって再生ボタンだけを無効にし、次のUI timerで変更を反映する。既に再生中ならPause操作を有効に保ち、速度0では進めず、FPS復帰後に続行する。操作結果はstatus field 0へ英語で表示し、Runログへは出さない。

`manager.Update()`はTrace開始・Live復帰・追従paneの表示変更と、列幅または外観の変更で最小幅が変わり実際のpane幅が不足した場合に行う。最小幅が変わらない通常の行追加・行選択・tickでは、最小幅処理による再配置を行わない。行移動はcaptionを更新しframeへ再描画を要求する。浮動paneのframeタイトルも直接揃える。計測は`EvalTracePanel::ApplySelection.layout` / `ReturnToLive.layout`と`RefreshCaptions`、最小幅の変更は`UpdateMinimumSize`で分ける。

数値は整数なら整数、それ以外は有効数字4桁、非有限値は空欄。`display:pct`は自身を含む有限値の直近窓で`100*(小さい件数+同値件数/2)/件数`を列の確定時に一度だけ算出して保持する。全件同値は50%である。即時列は行追加時、遅延列は`StepTrace.value_ready`がtrueになった時点で処理し、NaNでの確定でも待機を終える。表示上限を超えて消えた行は更新通知が指定する列だけを窓へ反映する。複数列の部分更新で以前に確定した値を二重投入しない。GUIはAgent固有のキーを判定しない。既定の`Q_sa`・`V_q`・`trunc`は設定の`label:`で指定し、取得キーと値は変えない。既定列はstep、ep_step、action、reward、forced、done、trunc、Q_sa、V_q、prio、prio_pctの順で、行動と報酬を隣接させる。

並べ替えはgui.hpp/cppの`TraceRowSorter`が担当し、表示値の数値で比較する。百分位列は保持した百分位、行動列は行動番号を使い、pendingと非有限値は向きによらず下端、同値はstep降順とする。既定は実step降順。新規行と遅延値が確定した行を位置へ入れ直すが、保持対象は常にstepの新しい順にmax_rows件で、百分位窓は並べ替えで変えない。選択行IDと再生状態を維持し、選択行を可視範囲へ出す。Liveは上端を表示し続ける。並べ替えは見出しを動かさずに離したとき（`wxEVT_GRID_COL_SORT`）に行い、列幅と列の並びのドラッグでは並べ替えない。見出しのダブルクリックは離すたびの並べ替え2回として扱う。開き直しでは並べ替えも初期化する。

TraceモードはTracePlayerの選択の有無で判定する。RunnerFrameはanetのPanelから転送された↑↓をEvalTracePanelの行移動へ回し、←→は消費する。移動の通知は出さない。表・ログ欄・スライダーが自分で使う矢印は奪わない。Liveの転送矢印と、モードによらないテンキー・Evaluation Actionsのクリック・Ctrl・Spaceの進み方は維持する。EvalPanelは有効な強制stepの成功後、status field 0へ`Forced action: 番号:名前`を出す。行動指定なしのStepでは出さず、Runログにも出さない。EvalRunnerのlane指定の`forced`は初期値0、強制stepは1、通常stepは0で、通知前に確定する。

行のダブルクリックは行選択と通知内容のダンプを行う。`TraceDumpFormatter`はGUIに依らず、`Trace dump step=... lane=...:`で始まるINFOの1行とVERBOSEの複数行1件を作る。INFOには全列（表の書式、未確定はpending）と、名前・countsの全欄・実行行動・forced・報酬・終端・action_infoのinfo/aux・step_resultのauxを出す。通知項目は列の構成によらず出す。単一要素Tensorは値、複数要素と空Tensorは形・型・元deviceのみ、未定義はundefinedとする。

Step 結果の補助データの鍵に `EnvSpec.aux_spec` で要素のラベルが宣言されている場合、INFO は定義済みの Tensor を平らに並べ、`step_result.aux.<鍵>.<ラベル>=値` をラベルの順に出す。要素数とラベル数の不一致はエラーになり、NaN の要素は省く。補助データに鍵が無い場合は項目を省き、鍵があって Tensor が未定義の場合は `undefined` を出す。

VERBOSEは状態・行動情報・Step結果の既存の文字列化にinfoと不透明なReplay初期優先度ヒントを加える。転送と文字列化はダンプ時だけ行い、GPUの内容はCPUへ写して書く。追従paneのsnapshotは出さない。ログ欄の既存のlevel処理を維持する。

[RFD0094検証資材](../../src/core/base/testdata/rfd0094/README.md)に、pane同期・プレイヤー・速度とメモリの受入手順を置く。[RFD0105検証資材](../../src/core/base/testdata/rfd0105/README.md)に、矢印・forced・並べ替え・再生順・ダンプと4環境の学習値比較の手順を置く。

### 3.5 Logs

`LogPanel`は下段のLogs paneで、上部の操作帯とRichEdit（`wxTE_RICH2`）のログ欄を持つ。Logsの設定は`app.log_panel.*`に置く。表示levelの初期値は`app.log_panel.level`（Runのログファイルには効かない）、Auto-scroll・Wrap・Indentの既定は`app.log_panel.auto_scroll`・`app.log_panel.wrap`・`app.log_panel.indent`（共通設定でいずれも`true`）から読み、構築時に押したときと同じ経路で反映する。View menuのLog Levelのチェックは、LogPanelが読んだlevelに合わせる。操作帯は左から、未確認の警告・Auto-scroll・Wrap・Indent・Copy all・未読の行数・伸びる検索欄・Older/Newer match・Clear logの順に並ぶ。未確認の警告と未読の行数は0件の間は欄ごと隠す。未確認の警告は左端に置いて残りを左へ詰め、未読の行数は検索欄の左に置いて、出入りで検索欄の幅だけが変わるようにする（Auto-scrollなどのボタンの位置を動かさない）。Clear logは誤操作を避けるため右端に置き、wxの標準アイコンにゴミ箱が無いため、再生ボタンと同じくシステム文字色のSVGで描く。操作の結果にステータスバーは使わない。

ログの受け口`LogPanel::Target`はwxLogを継承し、表示levelで絞ってから、時刻と本文（`[I] 本文`）を分けて`AppendRecord`へ渡す。時刻はwxの`TimeStampMS`と同じ書式から後ろの`: `だけを除いたもので、パネルでは半角スペース1つで本文へ続ける（Runログファイルの形は変えない）。Debug・Traceは基底の整形を通してデバッグ出力へ回す。Runログの`wxLogChain`がこの受け口を前の受け口として保持するため、受け口は差し替えない。区切りの改行は次の記録の前に置き、末尾に空行を残さない。

色はFATAL/ERROR・WARN・VERBOSEの本文に付け、行の頭の時刻はlevelによらず本文より一段薄い青みの灰色にして、折り返したときも記録の境目が分かるようにする。ライト・ダークはログ欄の背景の明るさで選び、テーマ変更の通知で全行を塗り直す（色付きの行、時刻の順）。

追記は利用者の選択を保つ。Auto-scroll（既定ON）がOFFの間は、表示の先頭の文字と横位置も保つ。ONに戻すと末尾へ飛ぶ。状態は保存しない。

`+N`は、Auto-scrollを止めている間に届き、まだ画面に映っていない行の数で、止めている間に自分のペースで続きを読むための入り口である。行の頭の位置を古い順に控え、表示の下端の行までに頭が映った行を既読にする（スクロールバーで飛ばした行も既読とし、上へ戻っても未読に戻さない）。既読は追記・スクロールが止まったとき・ジャンプ・検索・`+N`・折り返しや字下げの切替・大きさの変化・paneの再表示で進め、paneが隠れている間は進めない。映る位置に届いた行はすぐ既読になる。`+N`を押すと、次の未読の行を直前の3行と一緒に表示の上の方へ出し、映った分だけを既読にする。押すたびに続きへ進み、押した後に届いた行も未読に足す。最下まで映っても、Auto-scrollはOFFのままにする（追従を始めると、行がまとまって届いたときに読む前に押し出されるため）。ONに戻すかClearで0にする。未確認の警告は画面に映っただけでは減らさないが、`+N`は流れの目安なので映れば既読とする。

利用者のスクロール（ホイール・キー・スクロールバー・選択のドラッグ）で最下が見えなくなると、Auto-scrollは自動でOFFになる。通知はnativeの処理の前に来て、RichEditはホイールのスクロールを通知の後も続けることがあるため、一続きの操作の最初に最下が見えていたかを控え、表示の先頭が100 ms動かなくなってから決める。通知の来ないスクロールに備えて、追記の前にも最下が見えているかを確かめる。OFFの間に、操作の前は見えていなかった最下がスクロールで見えたら、自動でONに戻す。判定を待っている間に行が届いたときは、追記で最下が外れる前に決める。操作の前から最下が見えていたとき（最下にいるままのクリックやキー）は戻らない。最下へのスクロール（`SB_BOTTOM`）と横の通知は自ら送るため見ない。ログ欄の大きさが変わったときは、ONの間は最下を見せ続ける。ジャンプ・検索・`+N`はスクロールの通知を出さないので、OFFのままになる。

Wrap（既定ON）はログ欄を作り直さずに切り替え、MSWは`EM_SETTARGETDEVICE`、それ以外は`wxTE_DONTWRAP`の付け外しで行う。ログ欄はOFFへ戻せるよう`wxHSCROLL`付きで作ってから折り返す。wxはRICH2に`ES_DISABLENOSCROLL`を付けるため、MSWでは折り返している間だけ`EM_SHOWSCROLLBAR`で横スクロールバーを隠す。Indent（既定ON）は折り返した2行目以降を本文の頭（時刻と種類の後ろ）にそろえる段落の字下げで、既にある行は全体への1回の指定、これから足す行は追記ごとの既定の書式でそろえる。wxは既定の書式を合成するときに2行目以降の字下げを引き継がないため、追記ごとに字下げを含めて渡す。幅は時刻と種類の文字数を固定幅フォントで測り、1/10 mmに直す。記録の中の改行で始まる続きの行は別の段落なので字下げしない。折り返さない間は効果がないので、Indentは押せなくする。

未確認の警告は、表示したWARN以上の記録を古い順に数える。ボタンは一番古い未確認の行を選び、その3行上から表示する。▾の`Mark all as viewed`は全件を見たことにする。画面に映っただけでは数を減らさず、表示しないlevelの記録とClearした記録は数えない。RunnerFrameは`GetUnviewedAlerts`をUpdate UIで読み、Panels toolbarのLogsに印と件数のtooltipを出す。印は未確認があるときだけ幅を取り、印の有無が変わったときはtoolbarの大きさを測り直してpaneを並べ直す（toolbarのidle更新の外で行う）。この並べ直しと主paneの幅の当て直しは後回しにした処理なので、Closeでpaneの管理を外した後に回ってきたものは何もしない（frameは削除を待つだけのため）。

検索は大文字小文字を区別しない部分一致で、Enterと▲で古い方へ、Shift+Enterと▼で新しい方へ進む。語が空の間は▲▼を押せない。起点は選択、選択が無ければ末尾で、端まで行ったら反対の端から続ける。一致が無ければ検索欄の背景を薄い赤にする。Ctrl+FはLogs paneにフォーカスがあるときだけ検索欄へ移り、検索欄のEscはログ欄へ戻る。警告へのジャンプと検索はAuto-scrollをOFFにする。

Copy allは表示中の全行をOSの改行で渡す。ClearはRunログファイルに触れない。

## 4. 静的構造

```mermaid
flowchart LR
  subgraph RP["AnetRLRunner process"]
    APP[RunnerApp]
    RM[RunManager]
    RT[RunnerThread]
    RF[RunnerFrame]
    TP[TrainPanel]
    EP[EvalPanel]
    QP[EvalActionPanel]
    LP[LogPanel]
    ML[MetricsLogger]

    APP --> RM
    APP --> RT
    APP --> RF
    APP --> ML
    RF --> TP
    RF --> EP
    RF --> QP
    RF --> LP
    TP --> RM
    EP --> RM
    QP --> EP
  end

  RUN[(Run directory)]
  ML --> RUN
  APP --> RUN

  subgraph VP["Metrics Viewer process / browser"]
    LT[LoadingThread]
    MI[MetricsIngestor]
    DB[(Run-local SQLite cache)]
    MR[MetricsRepository]
    MS[MetricsService]
    MC[MetricsViewerController]
    CA[MetricsViewerClientApp]
    PL[PlotlyController]

    LT --> MI
    MI --> DB
    DB --> MR
    MR --> MS
    MS --> MC
    MC <--> CA
    CA --> PL
  end

  RUN --> MI

  subgraph OP["Optuna harness / Dashboard"]
    OH[OptunaHarnessRuntime]
    PM[RunnerProcessManager]
    ODB[(optuna.db)]
    AS[(artifact store)]
    OD[Optuna Dashboard]

    OH --> PM
    OH --> ODB
    OH --> AS
    ODB --> OD
    AS --> OD
  end

  PM -->|runner子processを起動| APP
  RUN --> OH
```

RunnerはviewerやDashboardへ直接接続しない。Run directory、Optuna DB、artifact storeがprocess間contractである。この境界により、学習中でも別processから追記済みmetricsを閲覧できる。

## 5. 処理フロー

### 5.1 Runner起動

```mermaid
sequenceDiagram
    participant OS as OS/wxWidgets
    participant A as RunnerApp
    participant W as WorkspaceService/Dialog
    participant C as ConfigManager
    participant M as MetricsLogger
    participant I as RunInitThread
    participant R as RunManager
    participant F as RunnerFrame
    participant T as RunnerThread

    OS->>A: OnInit()
    A->>W: CLI / dialog / history / _defaultからworkspace確定
    W-->>A: config path + runs path
    A->>C: 共通main + runs注入 + workspace config + CLI + merge
    C-->>A: ConfigData
    A->>M: Init(JsonlBackend, app設定)
    M-->>A: Run directory
    A->>A: backend/Env registry初期化
    A->>F: GUI paneを生成・表示
    A->>I: 設定のコピーで構築を開始
    A-->>OS: OnInitからtrue（イベントループ開始）
    I->>R: RunManager(ConfigData, reserved_env_names)
    R-->>I: Agent、Train Runner、configured Eval
    I-->>A: 完了を通知
    A->>I: join、結果を一度だけ受領
    Note over A,F: 終了要求がなくRUNNINGの場合だけ初期化の後半へ進む
    A->>F: Initialize(RunManager)
    F->>R: EvalPanel用EvalRunnerを生成
    A->>T: RunnerThreadを生成
    A->>T: Start()
```

GUIはmain thread、Train Runnerは`RunnerThread`で動く。TrainPanelはTrain eventでView dataを更新し、GUI timerで描画断面を取得する。View dataを作るのは、timerが断面を取得した後の最初のTrain eventと、前回作ってから200ms経ったTrain eventだけである（`UIDataStore`）。Train Viewを隠している間とFPSが0の間も、200msごとの作成は続く。EvalPanelはGUI timer上で通常の`BatchEnv`を持つ独立EvalRunnerをstep単位で進めるため、`EvalSessionEnv`を使うconfigured background evalとは別用途である。強制行動と既存のmodel同期方式もEvalPanel側に維持する。全Agentで`app.eval_panel.eval_config_tag`に参照するEval tagを明示し、その`run_mode`、`env.*`、`actor`参照を別instanceへ適用する。`actor`省略時はタグ名を使う。共通既定は`eval_panel`タグと同名の専用Actorを参照し、DQN系はtarget netのGreedy（Rainbowはε=0）、MuZeroは温度0・探索noiseなし、ImageClsは最大スコア選択とする。表示用Env設定は標準評価タグから継承し、環境別のEnv上書きを適用する。定期評価の方策とは独立に変更できる。未定義のEval tagまたはActor参照はfail-fastする。

RunnerFrameのRun制御 / Step表示 / Run操作 / Panel表示toolbarはwxAUI paneとして上端に配置し、Reset LayoutでRow 0へ回収する。layerは補助列（20）より外側の30とし、Evaluation Actionsや補助列の上まで全幅に並べる。wxは窓の縁へドラッグしたtoolbarをlayer 10へ置くため、そのときはReset Layoutで30へ戻す。gripperは`AddPane()`が有効化する`wxAuiToolBar`内蔵の標準描画だけを使う。Reset Layoutで`ToolbarPane()`を再適用した後はpane側を`Gripper(false)`に戻し、内蔵gripperと重複させない。buttonの背景・hover・checked色はwxWidgets標準art/system colourへ委ねる。Train toggle直後とexp/episode間は標準separatorで区切り、学習の`exp_step`と`episode_count`は選択・コピー可能なread-only text controlへ分ける。操作状態は200ms周期の`wxUpdateUIEvent`で実状態から再構成するため、shortcut、自動pause、menu、paneのcloseを別経路として扱っても表示が収束する。status snapshot更新はRunnerFrame自身のupdate eventへBindし、Train toggle toolのenable/check更新から分離する。Runごとに共有Notifierへ1個の`StepStatusObserver`を登録する。学習RunnerのStepと経過時間はTrainer threadで1つのsnapshotにまとめ、強制更新間隔0のrequest-driven `UIDataStore`を介してmain threadへ渡す。main threadから`TrainRunner`の可変count、EMA、開始時刻を直接読まない。各評価通知の`n_transitions`を`eval`と`exp`の両方に、学習の`DoStep`完了時の`exp_step`・`train_step`の増分を`exp`・`train`に足す。Pipelineでも通知が遅れる最初と最後のステップを含む。各欄は直近3秒の合計を3で割り、同一ミリ秒の通知はまとめて保持する。TrainをPauseする際に、完了通知と同じロック内で同じ時刻を使って3欄の速度を一度だけ保存する。Pause中も各窓は実遷移を数え、UIは`eval`と`exp`に現在値と保存値、`train`に保存値を表示する。括弧はPause時点で計測済みの保存値を示す。現在値は初回ステップまで`-`、計測開始後は窓が空なら0になる。Resumeで保存値を消し、次のPauseで取り直す。数値は`eval`と`exp`が整数、`train`が小数点以下2桁。速度欄は `eval 9,999 (9,999) steps/s    exp 99,999 (99,999) steps/s    train (999.99) steps/s` の表示幅を作成時に確保する。これより長い文字列は欄の端で切れることがある。TrainのPause／Resumeでも左端のメッセージ欄とLast Evalの区切りは同じ位置に保つ。背景評価の終了を待ってから、登録したObserver本体を解除する。

補助launcherは第1引数、`GetAppDataDir()/last_workspace.txt`、`_default`の順でworkspaceを解決し、選択済み`runs/`だけをDOT/MP4/TensorBoard/MLflowへ渡す。既存workspace rootと`runs/`だけを解決条件とし、`config/_main.txt`は要求しない。launcherはworkspaceや`runs/`を生成しない。MLflow DBは[ADR 0022](../adr/0022-mlflow-database-lives-with-workspace-runs.md)の限定例外として`<workspace>/runs/mlflow.db`に置く。

RunManagerの構築中はメインのイベントループで描画とログの書き出しを続ける。構築だけを`RunInitThread`へ移し、DefaultViewFactory、Trainer observer、ImageProviderManager、FrameのInitialize、Notifier一覧、学習スレッドの生成・開始はメインスレッドに残す。`IsRunInitialized()`はこの後半まで正常に完了した場合だけtrueとなる。起動の開始と完了をINFOに記録し、完了の`elapsed_sec`は構築開始直前からの実時間を小数点以下2桁で表す。status barのfield 0は構築開始時に`Initializing run...`とし、後半の完了時に`app.train_auto_start`に応じて`Training started`または`Run initialized`、構築後にRUNNINGでなければ`Run initialization failed`へ置き換える。この更新は完了通知を受けた経路だけで行い、強制Closeや`OnExit`での受領ではframeへ触れない。構築の取消や同期起動へ戻す切替は設けない。

### 5.2 Metrics Viewerの取り込みとviewport range更新

```mermaid
sequenceDiagram
    participant L as LoadingThread
    participant F as metrics.jsonl / .jsonl.gz
    participant D as Run-local SQLite
    participant R as MetricsRepository
    participant B as Browser Client
    participant C as REST Controller
    participant S as MetricsService
    participant P as PlotlyController

    loop priority 3 : background 1
        L->>F: 完成行を最大1,000,000行streaming parse
        L->>D: L0 + LOD + TagStats + offsetをcommit
    end

    B->>C: GET /api/runs.json
    C->>S: getRuns()
    S->>R: Run/tag metadata取得
    R->>D: 短命read connection
    D-->>R: generation、進捗、Run/tag metadata
    R-->>S: Run/tag metadata
    S-->>C: Run一覧response
    C-->>B: Run一覧JSON
    B->>C: POST /api/metrics.json + inclusive step range
    C->>S: getMetrics(request)
    S->>R: range query + point quota
    R->>D: 同一snapshotでordinal解決 + L0/LOD読込
    D-->>R: 完成LODとrange境界
    R-->>S: 単一level projection
    S-->>C: encoded raw/LOD response
    C-->>B: metrics JSON
    B->>B: TypedArrayへdecodeして3画面windowを置換
    B->>P: viewportをraw/MinMax/Mean/Bandで描画
```

HTTP requestはMetricsマスタを直接読まず、background writerがcommitしたSQLite snapshotを読む。
各rangeは前回応答へ依存せず、clientはviewport左右1画面を含む3画面windowを置換する。
完全検証済みの`ready` / `error` Runはsource/cache属性が不変なら本文・fingerprint・SQLiteへ入らず、
即時処理可能な`converting` backlogがないcycleは10秒sleepする。
取り込み中Runがある間はRun metadataを4秒pollして進捗表示だけを更新し、Auto Reloadは30秒ごとにmetadataを取り直して最新stepへfollow中の系列だけrangeを更新する。

### 5.3 Optunaのmulti-seed trial

```mermaid
sequenceDiagram
    participant U as CLI
    participant H as OptunaHarnessRuntime
    participant O as Optuna Study
    participant P as RunnerProcessManager
    participant X as AnetRLRunner child
    participant R as workspace/runs
    participant S as MetricsSummarizer

    U->>H: run-study / run-trial
    H->>O: askまたはtrial登録
    loop effective seed
        H->>H: trial configとmanifest生成
        H->>P: runner起動要求
        P->>X: --config + override
        X->>R: metrics/log/checkpoint出力
        X-->>P: return code
        H->>S: matched exp_step windowを集計
        S->>R: metrics_summary.*
    end
    H->>H: seed scoreをaggregate
    H->>O: tell(COMPLETE/PRUNED/FAIL)
    H->>R: multiseed_summary.* / seed_runs.json
```

`run-study`は各trialで`run-trial`子processを起動せず、自身がrunner子processを管理する。multi-seedは1 trial内で逐次実行され、`--n-jobs > 1`では複数params候補が並列に進む。

### 状態価値の表示

HeatMap で V 有効のときだけ選べる `state-value-net` は、関数 `forward`、出力 `state_value` の組で使う。画像メトリクスでも次のように選べる。V 無効で指定すると起動時に関数が見つからず止まる。

```ini
image.shm.[state_value] : sweep_obs.network_key = state-value-net.forward
image.shm.[state_value] : sweep_obs.output_key = state_value
metrics.image.[57_agent_img/01_state_value].$ = image.shm.@qmax > image.shm.[state_value]
```

Trace の `$agent_step state_value` は行動時と同じ入力（履歴と直前の行動を含む）を使う。target で行動していても、最後の Actor 同期時点の online の Q と V の写しで計算する。写しを持たない Actor は毎 step 最新の重みを読む。列を使うと Q の必要な部分と V を各 1 回計算し、写す場合は 1 組分メモリが増える。画面を閉じている間は写しも計算もしない。DefaultDQNAgent で V 無効なら空欄になり、Run ごとに 1 回 INFO が出る。RainbowAgent は未知の鍵として止まり、ステップ診断のない Agent は空欄になる。

## 6. Entry pointと運用境界

| 用途 | Entry point | 既定出力・URL |
|---|---|---|
| GUI Run | `apps/10_run.bat [--workspace <path>]` | `<workspace>/runs` |
| 通常Runの可視化 | `apps/22_metrics_viewer_java.bat` | `http://localhost:8082` |
| Optuna study/artifact | `apps/23_optuna_dashboard.bat <workspace_path>` | `<workspace>/optuna`、`http://127.0.0.1:8088` |
| DropMerge探索 | `.venv\Scripts\python.exe apps\tools\dropmerge_optuna.py run-study --workspace <path> ...` | `<workspace>/runs`、`<workspace>/optuna` |

- 通常Runnerはworkspaceを選び、実験差分は末尾の`key=value` overrideで渡す。`--config`はworkspaceを使わない完全自己記述起動に限定する。
- Viewerは`data/workspaces`を既定の親directoryとし、画面のselectorでcurrent workspaceを切り替える。親directoryは`--metricsviewer.workspaces-dir`で差し替える。
- Optuna harnessは既存workspaceと`config/_main.txt`をpreflightし、Runを`runs/`、SQLite storage・artifact store・harness logを`optuna/`へ固定する。run系の出力overrideは選択workspaceの`optuna/`配下だけを許可する。
- Optuna harnessのPythonはrepository rootの`.venv`を使う。
- Viewer frontendはbuild工程を持たず、Plotlyはjarに含めたWebJarから配信する。ブラウザからの外部接続なしでグラフを描ける。

## 7. Lifetime・エラー・性能特性

### 7.1 Runner

- `RunnerApp`が`RunManager`、`RunnerThread`、Frameを保持し、loggerの初期化・flush・停止順序を統括する。Run directoryと`run_dir_`は`MetricsLogger`が所有する。`app.show_error_dialog`は未指定時`true`で、online構成は`true`、batchrun構成は`false`へ解決する。構成名はコードで推測しない。
- batchrun構成では、`ConfigData`解決直後から既定GUI loggerをapp所有の`wxLogStderr`へ切り替える。Run成立前は親stderr、standard stream開始後は`stderr.log`、通常logger構築後は既存Run logへ出し、部分初期化と終了時もactive targetをdanglingさせない。online構成では従来どおりエラーダイアログを表示する。
- close時はTrain停止、`agent_close.anet`保存、log/metrics flush、EvalPanel detach、AUI破棄の順序を維持する。保存は`app.save_agent_on_close=true`かつRunManagerがRUNNINGの場合だけ行う。close時Saveが失敗しても共通error reporterで通知した後に後続cleanupを続行する。Save/Open Run Folderの失敗はnon-fatalであり、Run継続とprocess終了コードを変えない。
- GUI callbackで発生した契約違反の例外は共通error reporterで英語のerror logをflushしてmain loopを終了する。Trainer threadと構築スレッドの例外は現在例外をmain threadへ転送する。fatalを報告するcallbackはmain thread所有のfatal latchを設定する。`RunnerApp::OnRun()`はwxWidgetsの元の非ゼロ値を保ち、元が0でもfatal済みなら1を返す。未受領の構築結果には触れず、RUNNINGでないRunManagerの学習RunnerをShutdownしない。
- 初期化中（構築スレッド開始から結果受領まで）の拒否可能なCloseは一度だけ記憶して拒否し、構築後に初期化の後半と学習開始を省いて閉じる。RUNNINGなら学習前のAgentを保存できる。RUNNINGでなければ`Failed to initialize RunManager.`を出し、終了要求がなければウィンドウを残す。HeatMapは初期化までUpdate UIとhandlerで抑止する。
- 初期化中の`Close(true)`は構築を待ってから既存のclose手順へ進む。構築失敗はその場で既存reporterへ渡し、保存せず閉じ、終了コード1とする。OS終了の問い合わせはRunnerAppの`OnQueryEndSession`でFrameの通常Closeと区別して受け、初期化中は同じ待機経路へ通して拒否しない。初期化後はwxの既定処理に委ねる。
- OS終了確定の通知はwxの既定処理を保ち、Closeの道を足さない。wxWidgets 3.3.3では`CallOnExit()`がFrameと子パネルをCloseなしで削除してから`OnExit()`を呼び、その戻り値で`exit()`する。`OnExit()`は残る構築スレッドを待ってから出力を片付ける。未処理の構築失敗は表示・保存を省いて戻り値1へ反映する。LogPanelが先に削除された場合、ログチェーンのUI参照を切り離してファイル側だけへ排出する。通常完了通知、拒否できないClose、OnExit以外では構築を待たない。
- Train panelのFPSは描画頻度だけを制御し、0またはTrain Viewの非表示中は描画timerを停止しても学習は継続する。表示状態と選択FPSは初期化前も保持し、再表示時は現在選択されているFPSで再開する。observerは表示切替で外さない。Eval panelのFPSはEvalRunnerを進めるGUI timer周期であり、Evalの実行速度そのものも変える。menuの選択肢はTrainが`Config`（設定の値）・0 (Off)・0.1・0.5・1・5・10・15・30・60、Evalが`Config`・0.1・0.5・1・5・10・15・30・60・120で、timer周期は1000/FPS msとする。実行時のFPS選択はconfig dumpへ書き戻さない。
- 起動時とReset Layoutの主paneは`app.main_view`（`train`・`eval`・`both`、既定`train`）で決まる。昇格した主paneの元のdock位置をFrameが1組保持し、隠れていた占有者がCentre情報を保ってdockedで再表示されると復元する。Resetで位置の記憶を消す。主paneを隠す・floatできるのは相方が開いてdockedのときだけで、両方dockedなら両方をfloatできる。CentreのpaneはwxAUIがcaptionドラッグを始めないためcaptionのpinボタンで、側面のpaneはドラッグでもpinでも外せる。主paneのpinはFloatable・✕と同じ値で描き、UPDATE_UIの宣言が追いつく前のpin押下も基底の判定で止める。pin後の昇格も既存200ms UPDATE_UIで行う。Logs・Evaluation Actions・Evaluation Trace・HeatMap・Conv2dもpinを持ち、toolbar paneは対象外。側面へdockしたpaneはそこに留まり、最後の主paneはpinも✕も無く動かせない。最大化中の開閉判定には一時非表示を除いた開閉状態を使う。menu・toolbarとEvalのStep・再開でpaneを開閉するときと、Reset Layoutでは、wxがdock付きの追加やdockへのdropで行うのと同じく先に最大化を解き、最大化したpaneの横に別のpaneを並べない。最大化paneの✕とpinはwxのrestore経路に任せる。floatしたpaneをdockへ落とすとwxはrestoreのイベントを出さずに最大化を解くので、既存200ms UPDATE_UIで解けたことを拾ってポリシーを当て直す。幅のLoadLayout往復は最大化中に行わない。
- 両主paneが表示中でdockedで、一方がCentre、相方だけがLeft/Rightのdockにあるときは、その列以外の表示中の縦dockをclient幅から差し引いた主領域の幅を等分する。方向・layer・rowでdockを特定し、layer・rowの値自体は横の等分を制限しない。相方だけがTop/Bottomのdockにあり、表示中のLeft/Rightのdockのlayerがすべてその帯より大きいときは、Centreのpane.rectの高さとその帯の実dock_sizeの和を等分する。同じdockにLogsや補助paneが同居する列・帯と、左右の列と同じか内側のlayerを含むCentreより広い帯は対象外。横の最小幅200+200と補助列→Evaluation Actions列の縮小順を保ち、縦の高さが200+200に足りないときは最小高でclampしてLogs・toolbarや左右の列を縮めない。既存の遷移とresizeに加え、200msのUPDATE_UIで主paneの置き場（方向・layer・row・位置・float・表示）が変わったときだけ当てる。起動・Resetの比較値は現在の置き場で、dock_sizeは比較しない。サッシで変えた幅・高さは次の遷移か置き場の変化まで保つ。表示中でdockedのCentreの主paneだけcaptionの末尾に半角スペースと`[Centre]`を付け、既存のTrace注記も保持する。float・側面・非表示の主paneと、ほかのpaneにはこの印を付けない。
- Centreの印だけの変化はTrace注記と同じくcaptionの再描画と浮動frameのタイトル更新に留め、通常のTrace行移動ではAUI全体を組み直さない。許可済みの浮動paneのcloseでは、wxがframe参照を消す前にwindowを旧sizerから外し、遅延破棄前の再表示でも二重登録を防ぐ。メニューhideとVetoにはこの解放を行わない。
- Panels toolbarは表示中のpaneの選択枠を操作可否と独立に維持する。最後の主paneのボタンが無効でもシステムの強調色で枠を描き、文字色と操作拒否は標準の無効状態を保つ。
- Centreのdock寸法は伸縮領域の大きさなので、共通のdockサイズ同期で`pane.dock_size`へ書き戻さない。構造化スナップショットでもCentreはliveの記憶値を使い、昇格中に別paneを隠したり幅の往復をしても、元の側面dockへ戻る幅を保持する。
- Evaluation Actionsの表はAction・Mean・Max・Min・Stdの順に並べ、ヒートマップの操作行はReset Rangeを左端に置く。行番号とAction列は文字幅に、数値列は見出しと`-0.000`の文字幅に合わせ（wxの自動幅と同じ余白10 DIP）、より長い値が出た列だけを文字数が増えたときに測って広げ、縮めない。縦スクロールの幅は、表示中に行が収まらないときだけ表の幅へ足す。paneの幅は表の幅＋ヒートマップ180で、最小幅と既定幅（起動・初期化・Reset Layout）を同じ値にし、表の幅が変わったら当て直す。floatした窓は利用者が直接大きさを決めるので、最小を表の幅と見出し＋1行の高さに緩め、残りの行は縦スクロールで見せる。wxはfloatにした時点の最小を窓へ写すため、置き場の変化（下記）でpane・panel・窓の最小を直し、窓が画面からはみ出すときは高さを抑える。dock時の最低高さは見出しと最大4行、既定高さは見出しと最大10行で、いずれも全行動数を上限とする。起動後とReset Layout後、左右の列を初めてほかのpaneと共有するときに、列の高さから既定高さに対応する伸び率（`dock_proportion`）を求める。最低高さと既定高さが同じなら伸び率1で余りをほかのpaneに渡す。単独の列では列いっぱいになる。上下の帯に単独で移したときは既定高さに枠とタイトルを加えた高さにする。表示行の変更や数値列の拡大では手動調整した比率を維持する。Auto Range の次のチェックボックス `Legal Only` は Live と Trace に共通で、切り替えると範囲をリセットする。行の見出しとクリックで送る番号は元の行動番号で、絞り込んでも dock の高さを変えず、縦スクロールの要否は表示行数で判定する。
- Evalの`app.eval_panel.step_per_frame`は1以上のint値を起動時に検証する。`EvalPanel`は起動時configと独立した実行時値を持ち、`View > Eval Steps per Frame`のConfig・固定値（1・2・4・10・20・50・100）・Customから変更する。Custom入力は現在値から始め、1〜2,147,483,647の整数だけを確定する。キャンセルでは値・選択を維持し、固定値と同じ数を入力してもCustomの選択を保持する。実行時変更は次の自動評価更新とTraceの基準速度（現在のFPS×現在のstep数）へ反映し、起動時configとconfig dump、一時停止・Trace状態、手動Stepの1 step動作は変えない。Eval FPSとstep数のmenuからの変更は`EvalPanel::ReportSpeedChange()`でINFOへ記録し、`EvalPanel`が最後に出したresumed表示とfield 0が一致する間だけ、その表示を新しい値へ書き直す。setterは起動時の初期化とtestからも呼ばれるため、報告はmenuの経路だけが呼ぶ。初期選択はConfigで、初期化前は操作できない。
- `DefaultDQNAgent::Save`はAgentのshared mutexをserialization全体で保持する。runtime SaveはLearnerのunique lockと排他し、UI側でTrainをpauseしない。`RunnerApp::SaveAgent`はopen、serialization、flush、closeの失敗段階をpath付き例外として通知し、RunnerFrameがUI継続可否を決める。不完全fileは自動削除しない。

### 7.2 Metrics Viewer

- `MetricsService`の`@PostConstruct`でLoadingThreadを開始し、`@PreDestroy`で最大30秒待って停止する。
- `WorkspaceManager`はcurrent workspaceをepoch付きsnapshotとして保持し、APIとingest cycleへleaseを渡す。切替はingest gateで直列化し、旧snapshotのgzip sessionは最終lease解放時に閉じる。
- source kind、size、mtime、先頭/commit直前hashが一致しない場合はSQLite cacheを破棄して新しいgenerationで再構築する。
- `TagStats`はcommit済みL0全点、LODは子がそろった完成bucketだけから作り、viewport queryから独立して保持する。
- Reload/Auto ReloadはPlotly DOMを再構築するため、選択tag、LOD表示mode、signed-log、scroll lockなどのpage stateはclient appが所有する。
- 既定系列予算、request全体予算、LOD page cache容量、query同時実行数は`application.properties`で制御する。
- activeなgzip取り込み中だけはsource streamをblock間で保持するため、そのRun folderの移動をサポートしない。

### 7.3 Optuna

- 中断時はまず`Ctrl+C`を1回送り、harnessへrunner停止とtrial state更新を行わせる。
- SQLiteで`--n-jobs > 1`を使うとlock競合とGPU性能干渉が起こり得る。
- DB recordとRun folderは別lifetimeである。Run folderを削除してもOptuna trialは残り、保存pathがstaleになる。
- summary studyは閲覧用であり、source studyを変更しない。

### 7.4 wikiと課題の保守

- `wiki_support.py headers` は、サマリと概念のページの YAML ヘッダを本文、フォルダ、目録、作業の記録から再生成する。すべての入力を検証してから変わるページだけに書き、手動で追加した欄を残す。サマリの題の次には一覧の種類別見出しへ戻る導線を作る。ページと作業の記録を書いたあとに実行する。
- `wiki_support.py summaries` は、同じ入力の検証と値の計算を使い、材料の種類別に並べた[サマリの一覧](../wiki/summary/README.md)を作る。点検とブランチの取り込みで `headers` の直後に実行する。
- `scan` は YAML ヘッダの欠落・不一致・入力不備と、サマリの導線の不一致や「主要な概念」から実在しない概念ページへのリンクを `warnings` に出す。警告は点検の起動条件に含めない。サマリの長さは YAML ヘッダと、題の直後から続く空行・導線の行を除いて数える。一覧ページはサマリとして数えない。`reports/` の置き場に外れた Markdown も警告する。
- wikiは外の正本を束ね、書く部分の意味はエージェントが判断する。材料・取り込み・記録は[wikiの規約](../wiki/README.md)に従う。 サーベイ・論文解説・作業ノートをそれぞれ `reports/survey/`・`reports/paper/`・`reports/notes/` から読む。資料ごとのサマリはファイル名に `_summary` を付け、要約時の blob を記録する。概念のページは元の資料を直接引く。
- 課題の正本はdocs/management/issues/の単票。解決・次版の状態と監理の項目は人が決め、それ以外の状態はグリルの開始や実装計画の保存などの工程の出来事に合わせてAIが書く。AIの判定は別の欄で持ち、判定が済みを示す課題の解決はコミットの準備で持ちかける。課題は種類（機能追加・機能改善・性能改善・リファクタリング・不具合・不整合・調査）と分類（domain）を持ち、rfd欄でその課題を直すRFDを1本だけ指す（課題とRFDはN:1）。parent・depends・rfdはObsidianのリンクで書く。新しいRFDは直下に保持し、rfdでそれを指す課題を1件以上伴う。
- reports/tools/wiki_support.pyのscanは読み取りだけで材料・blob・リンクと実装済みのRFDの取り込み漏れを返す。サマリがない場合や「元の材料」の blob が現在と合わない場合も pending に含める。原本が消えたサマリ、書式の不備、外から wiki へ入るリンク切れは warnings に挙げ、警告だけでは点検を開始しない。RFDの実装済みは、そのRFDを指す課題の判定と状態から導き（解決の課題は済みとして数え、次版・対応しない・不要になったの課題が残るRFDは実装済みにしない）、取り込み済みかはパスとblobで突き合わせる。mapsはINDEX（表のあとの解決待ち・再開候補・課題の無いRFD・対応内容のある未着手の課題を含む）、トピック別まとめのファイル・RFD一覧と課題の目印の間を作り直す。全入力と目印の検証が済むまで出力せず、区画外とwikiログは保つ。RFD一覧はファイルに触れたコミットの件名から作るので、コミットの準備は予定のコミットの件名と対象ファイル（`--pending-subject`・`--pending-files`）を渡し、そのコミットの行を同じコミットに入れる。
- `maps` は、RFD の振り直しの行にコミットの名指しがある場合、そのコミットの旧い番号を振り直した RFD に当てる。マージ中は `HEAD` と `MERGE_HEAD` の両側の履歴を読み、マージのコミット前に一覧を作り直せる。書式は [memo の採番](../memo/README.md#採番)、衝突を解く手順は [RFD0204](../memo/0204_branch_merge_conflict_assist_10rfd.md) を参照する。
- reports/tools/chat_utterances.pyは、会話の記録（Claude CodeとCodexの`*.jsonl`）から、開発者の発言の行だけを、語か期間（日本時間の日付で、両端の日を含む）で引く。読み取りだけで、発言ごとに日付・会話の識別子・次の発言までにAIが道具を使った回数を添え、最後に、どちらの形にも当たらず飛ばしたファイルと壊れた行の数を出す。道具の結果、環境が差し込んだ行、通知、サブエージェントの会話は返さない。質問欄への返答と、人の操作でない起動の会話（Codex の`source`が`exec`の会話、Claude Code の`entrypoint`が`sdk-`で始まる行）も返さない。見立てを作る・育てるときの手がかりと、会話からwikiを引く手順が呼ばれた割合の確かめに使う。残さないと断りのある会話を外す判定と、Plan Modeの会話かどうかの判定は、読む側が行う。
- reports/tools/stage_issue_memos.pyは、課題の管理外のメモ（priority・memo・tags）の変更だけを、indexの中身を土台に欄の単位でindexへ載せる。作業ツリーとほかの欄・本文は変えないので、Obsidianでの手入れを、同じファイルにあるAIの作業の変更と分けてコミットできる。読めない課題が1件でもあれば何も載せない。テストはreports/tools/stage_issue_memos_test.py。
- reports/tools/housekeeping_candidates.pyは、利用側のルートでreports/housekeeping/candidates.jsonを検査し、対象行の前提条件を順に判定する。結果をJSONで返し、予算に応じた選定と了承確認はanet-housekeepingが行う。テストはreports/tools/housekeeping_candidates_test.py。
- .agents/hooks/commit_cue.pyは、Claude Code（.claude/settings.json）とCodex（.codex/hooks.json）のUserPromptSubmitのhookで、前の発言のあとに入ったコミットをAIへ知らせる。commitは人がAIの知らないところで行うので、AIの覚えている「未コミット」を古いまま言わせないためである。セッションごとに前に見たHEADを.git/anet-commit-cue/に覚え、新しいコミットがあったときだけ、件名を新しい順に3件まで出す。初めての発言、変化なし、resetで戻ったとき、失敗したときは何も出さない。Codexは、人が`/hooks`で信頼してから動く。テストは.agents/hooks/commit_cue_test.py。
- .agents/hooks/search_guard.pyは、Claude Code（.claude/settings.json）とCodex（.codex/hooks.json）のPreToolUseのhookで、ディスク全体（`/`・`C:\`・ホームなど）を起点にした再帰の検索を、実行の前に止める。ツールの打ち切りや停止のあとも検索のプロセスが残り、端末全体が重くなったためである。コマンドをパイプや`;`で区切り、引用符の中は区切らずに、grep -r・rg・find・Get-ChildItem -Recurseなどの起点の引数を見る。読めないときや失敗したときは通す。Codexは、人が`/hooks`で信頼してから動く。テストは.agents/hooks/search_guard_test.py。
- 一覧の既定は本版。依存とWSJFの継承は全件で計算し、アプリケーションの課題はareaに自身のkeyがあるものだけを出す。一覧の列は対象・工程・領域・分類・種類・RFDを持つ。INDEXとトピック別まとめの表は位置の番号の列を持たず、1件の増減や並べ替えでほかの行を書き換えない（コミットの差分を変わった課題の行だけにする）。統計は単票から状態・種類・分類・完了の理由を集計し、直下RFDの状態はそれを指す課題の状態から導く。過去の保管場所の集計は保持する。
- PyYAML 6.0.3をreports/tools/requirements.txtで明示する。repoの.venvへ導入して使う。

## 8. テストと変更時の確認事項

- [LunarLander の GUI テスト](../../src/apps/runner/src/RunnerFrame_test.cpp)を `[eval_panel_end]` で単独実行する。自動再生・一時停止中の最新結果、狭い幅での Trace 往復、暗い背景・明るい背景の枠、消灯と購読解除を確認する。`ANET_TEST_EPISODE_BORDER_OFF=1` の別プロセスでは枠を無効にして同じ操作を検証する。[完了集計のテスト](../../src/core/base/src/episode_end_test.cpp)は同じタグで lane ごとと共有エピソードの報酬を確認する。

- [RFD0122検証資材](../../src/core/base/testdata/rfd0122/README.md): windowを作らないQ値加工の単体テスト、Panelのキー転送の特性テスト、coreの9箇所の破壊検査と4環境の全scalar比較。GUIの表示・フォーカス・実キーの動作は人が確認する。

- [RFD0114検証資材](../../src/core/base/testdata/rfd0114/README.md): issueからINDEX・トピック別まとめ・統計への公開CLI、依存とWSJF継承、不正入力時の全出力不変、同blobの実装済み検出、隔離したskill試走と移行の検証。

- [RFD0110検証資材](../../src/core/base/testdata/rfd0110/README.md): 主paneの初期表示・Centre昇格とdock位置復帰、三導線の開閉制限、最大化中の開閉、Train描画timer、未知経路の保険とWARN、既定スイートの失敗集合を確認する。captionのドラッグと実画面の幅は人が確認する。

- [RFD0109検証資材](../../src/core/base/testdata/rfd0109/README.md): 構築中のtimer・ログ・pane操作、初期化中のCloseとOS終了問い合わせ、失敗と不完全な構築、ウィンドウ先行破棄、既定スイートの失敗集合、4環境の全scalar点の完全一致。実機の描画とOSの「応答なし」は人が確認する。

- [RFD0105検証資材](../../src/core/base/testdata/rfd0105/README.md): Traceモードの転送矢印、forcedの通知時点、並べ替えと再生順、ダンプの書式と実画面での表示時間、4環境の数値等価性。

- [RFD0095検証資材](../../src/core/base/testdata/rfd0095/README.md): トピック別まとめ・blob・リンクの読み取りと、取り込み・点検・housekeepingの試走を確認する。
- [RFD0202・RFD0203・RFD0219 検証資材](../../src/core/base/testdata/rfd0202/README.md) でサマリの鮮度、内外のリンク、概念の配置と点検条件、YAML ヘッダの生成と警告、サマリの一覧と導線を確かめる。会話の記録を引く道具は、2 つの環境の記録の見本で、返る発言、期間の端の日、飛ばした数、引数のエラーを確かめる。

- [RFD0094検証資材](../../src/core/base/testdata/rfd0094/README.md): 列、時点、診断、再生、snapshot、5構成の数値等価性。表示・操作の変更では実wxWidgetの`AnetRLRunner-gui-test`で幅・配色・toggle・赤枠を確認し、UI処理の計測と実Runの速度を区別する。

- Runner UI変更: Frame close順序、toolbarのdock/float/reset、pane/menu/toolbar連動、Train/Eval入力、model sync、FPS、status snapshot、theme変更時のSVG差し替えを確認する。 step数の変更は`AnetRLRunner-gui-test "[eval_steps]"`で設定検証・Trace保持を確認し、実RunnerAppのメニュー・Custom入力・キャンセル・自動評価・手動Stepは`AnetRLRunner-gui-test "[eval_steps_menu]"`を単独processで実行する。後者は通常スイートには含めない。評価速度の表示順・幅、複数の評価Runnerの遷移数、`exp`の総遷移数、`eval`から学習を除外することは`AnetRLRunner-gui-test "[runner_step_status]"`を単独processで確認する。`[paused_step_status]`はPause中の現在値と保存値、背景評価の完走、Pause／Resume前後のメッセージ欄の位置と幅を、`[step_rate_window]`は3秒窓の失効と未計測・0の区別を確認する。Step表示toolbarの見出しと、総エピソード数が学習だけを数えることは`AnetRLRunner-gui-test "[runner_step_toolbar]"`を単独processで確認する。Frame close時に背景評価の排水の後で`StepStatusObserver`をDetachすることは、`AnetRLRunner-gui-test "[runner_close_drain]"`を単独processで実行して確認する。これも通常スイートには含めない。Logs paneは`AnetRLRunner-gui-test "[log_panel]"`で末尾の空行・時刻の形と色・選択と表示位置・未読の行数と`+N`の読み進め・Auto-scrollの自動解除と再開・設定からの既定・Wrap・Indent・検索・未確認の警告を確認する。Copy allは利用者のクリップボードを書き換えるため、`"[log_panel_clipboard]"`を明示したときだけ実行する。`"[log_panel_demo]"`はRunを起こさずに各levelの行を1秒ごとに足す窓を開き、閉じるまで手で操作を試せる（Panels toolbarの印はRunnerで確かめる）。
- Metrics Viewer backend変更: SQLite/source identity、ingest/LOD、range API、scheduler、query concurrencyの各integration testを実行する。
- Metrics Viewer UI変更: `RunListPlaywrightTest`、`TagListPlaywrightTest`、`MetricsPlotPlaywrightTest`、`GraphInteractionPlaywrightTest`、`SignedLogPlaywrightTest`、`RunComparisonPlaywrightTest`で、Run/tag操作、設定表、範囲統計、オフライン描画、viewport精細化、LOD mode、遅着応答、Reload、Plotly状態、タッチ操作を確認する。
- Optuna変更: dry-run、短いrun-trial、artifact/DB state、interrupt cleanupを確認する。
- process間contract変更: 旧Run artifactを読めるか、または明示的なmigration/non-goalを記録する。

## 9. 関連文書

- [Run実行ユーザーガイド](020_user_guide_run.jp.md)
- [Run分析ユーザーガイド](030_user_guide_analysis.jp.md)
- [開発環境](040_development_environment.jp.md)
- [実行基盤と設定](100_runtime_and_configuration.jp.md)
- [Agentと学習](110_agents_and_learning.jp.md)
- [環境](120_environments.jp.md)
- [可観測性](140_observability.jp.md)
- [DQN系Agent](200_dqn_agents.jp.md)
- [Metrics Viewer](210_metrics_viewer.jp.md)
- [DropMerge Optuna利用ガイド](optuna.md)

### ADR

- [ADR 0016 RunnerFrame の dock サイズの保存と復元](../adr/0016-runnerframe-aui-layout-roundtrip.md) — §7.1
- [ADR 0021 workspace フォルダによる Run の分類](../adr/0021-run-classification-by-workspace-folder.md) — §5.1
- [ADR 0022 workspace ごとの MLflow DB](../adr/0022-mlflow-database-lives-with-workspace-runs.md) — §5.1
- [ADR 0045 Run 終了時の背景評価の完走とキャンセル](../adr/0045-eval-session-drain-on-exit-wait-or-discard.md) — §7.1
- [ADR 0056 wiki の要約と実験記録の正本](../adr/0056-wiki-is-derived-summary-and-readme-keeps-original-analysis.md) — §7.4
- [ADR 0057 Evaluation Trace の列と読み取り時点](../adr/0057-eval-trace-columns-declared-apart-from-metrics-and-read-at-transition-time.md) — §3.4
- [ADR 0066 主 pane による Centre の占有](../adr/0066-main-panes-occupy-centre-dynamically-and-no-flow-empties-centre.md) — §7.1
- [ADR 0068 課題が持つ作業の状態と順序](../adr/0068-work-state-and-order-live-in-issues-prd-stays-an-instruction-document.md) — §7.4
- [ADR 0069 課題と RFD の対応と実装済みの判定](../adr/0069-issues-point-to-prds-n-to-1-and-prd-completion-is-derived.md) — §7.4
- [ADR 0081 課題の kind による成果物の区分](../adr/0081-issue-kind-splits-product-into-code-and-document.md) — §7.4
- [ADR 0082 進行中の通知と Notifier の Detach](../adr/0082-notifier-detach-does-not-wait-for-in-flight-notifications.md) — §5.1・§8
