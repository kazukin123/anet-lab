# 上位エピソード記憶と SIL の下限の損失 実装メモ

## 概要

[RFD0201](0201_top_episode_memory_sil_lower_bound_10rfd.md)・[課題 11428b](../management/issues/issue-20261124-11428b.md) に従い、DQN 系で、報酬和が上位のエピソードの末尾を保持し、その遷移を設定件数だけ学習バッチに加える。既定は `learner.top_episode.mode = none`。その他の既定は 16 本、長さ 4096、打ち切り除外、抽選 32 行、下限を使う各モードの重み 1 とする。

## 主な変更

1. Replay の追加の口でエピソードを出し入れし、終端まで抽選可能にする。打ち切りのダミー位置と、写した末尾より前のフレーム履歴の欠落を区別する。報酬和が正の候補を末尾の和で選び、同順位なら古いものを入れ替える。採用時にだけ遷移を写し、収益を計算する。格納完了時の通知に元の lane・エピソード番号と入れ替えた経験を含める。
2. 複数の Replay の件数と Push の宛先を受け取る。件数の一括更新、件数不足の補充、束の各欄の照合と結合、組番号とキーの振り分け、診断の委譲を実装する。
3. DQN の構築時に7キーと組み合わせを検査し、更新時に抽選件数と損失の重みを反映する。スカラー・QR・IQN の外的Qに片側の Huber を適用し、内的損失・skip・優先度・既存指標に使う行をRFDの表に合わせる。先読み中の通知の寿命を守る。
4. Atari・DropMerge の実際の終端を lane ごとに数え、VERBOSE の終端行と採用行を同じ番号で照合できるようにする。設定、10本の任意メトリクス、RFD §12 の日英設計・索引・専用ページ216を実装結果に揃える。

## テスト

1. 最初に、実 Replay と DQN Learner で正の報酬のエピソードを作り、混合行から正の下限損失が観察できる結合テストを失敗させ、最小の有効経路を通す（受入14）。以降は各挙動ごとに失敗を確認してから実装し、関連テストを再実行する。
2. lane の出し入れと抽選を公開の口で検査する。γ=0.997 の5ステップ、同点の入れ替え、除外、異なる次観測の打ち切り2例、コピー回数と順位低下、履歴不足と最終遷移を順に追加する（受入1〜6）。
3. 混ぜた行とキーを使い、件数不足・差し替え・組順・PER の更新先・異常系・形状と再計算指定を確認する（受入7〜9）。先読みの有無で結合テストと採用通知を確かめる（受入14・18）。
4. Learner の数値・逆伝播・既存の行別指標を検査する。3モード、Huber 両側の領域とTD clip、TBOの分位点例、split 時の内的勾配を含む。解決済み設定・無効時の経路・設定エラーを確認する（受入10〜13）。
5. Atari に実ROMを使い、DropMerge の終了理由も含めて lane ごとの連番・重複・優先される理由を検査する。採用のある各 Env の短い Run で採用行を終端行へ一対一に照合する（受入18）。

## 検証

- ビルドは Visual Studio の開発環境を初期化して実行する。例として `cmd /s /c 'call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 && cmake --build --preset x64-Debug --target anet-core-base-test anet-algo-dqn-test anet-env-atari-test anet-env-dropmerge-test'`。該当タグを実行し、ROM の skip と実行済みのテストを区別する。
- 性能測定は改訂前のコミット `d9ad2136cef9ccee01b93ffcddada76d9914d570` と実装後の同じ Release 設定を使う。128 lane、同じゲーム・seed・設定で、変更前、実装後無効、実装後下限有効を順に3巡以上。warm-up 後20万 exp step の中央値をRun単位で比較し、無効は基準の最小以上、有効は基準の中央値の97%以上を判定する。有効の各 Run で記憶が満杯、入れ替え1回以上、測定区間に有限な下限活動率の値が必要。成立しないゲームは全条件を替えたゲームで再測定する（受入15）。
- AtariSmoke-01 の smoke で4本、採用した性能測定の最初の有効 Run で残る6本の値レコードを数える。実測後に Run 名・測定区間・速度・ログ例・判定を216の日英両版へ記録する（受入16〜18）。設定の実効値・リンク・用語・差分を検査し、RFDのレビューと実装のレビューを各観点に従って行う。

## 前提

- [ADR 0101](../adr/0101-top-episode-memory-is-a-second-replay-behind-a-mixing-wrapper.md) に従い、本体を包む採用側と第2の一様 Replay を混ぜ、先読みはその外に1つ置く。通常構成の Replay の経路と乱数消費を保つ。
- 受入6（コピーした経験の一致）について開発者が確認した。n-step の到達先の真の終端フラグが真の行では、打ち切りフラグの値によらず、次観測の値だけを比較から外す。終端の抽選、現在観測、行動、各成分の収益、n-step の長さ、フラグは比較する。真の終端フラグが偽の打ち切りではリセット前の次観測まで照合する。Replay の既存の設計150と合う。
- 学習実験での下限とTDの競合、部屋23の報酬が得られた位置の分析、PPOからの利用、チェックポイント保存は今回の受入の外に置く。
- 7つの既定値は `mode=none`、`episodes=16`、`max_episode_length=4096`、`truncation_mode=exclude`、`batch_size=32`、`lower_bound.loss_weight=1`、`lower_bound_td.loss_weight=1`。
- 名前は既存の `CreateReplayBuffer` と `AtariEnv::CaptureObservation` の用例に合わせた。混合件数の排他は `Sample` ごとに1回、件数を変えたときにもう1回。128 lane・batch 128・replay ratio 1では128 exp stepにつき約1更新であり、小さな件数配列をコピーする区間は競合なしで数µs未満と見積もる。出荷プロファイルの4本のObserverは下限損失・活動率を生値とEMAで各2回取得するため、上位を引いた更新では最大4回 `.item<float>()` がGPUを同期する。GPU計算が完了していれば1回あたり数〜数十µs程度、未完了なら残りの計算も待つ。これらは個別計測の値ではなく、速度の受入は3条件の実測で判定する。
- `ReplayBuffer` の既存の基底APIを保ち、複数のPERに対する部分更新を防ぐため、キーだけを事前検査する追加インターフェース `ReplayPriorityKeyValidator` を設けた。内蔵PERは対応し、包みは実際に更新する子まで検査の可否をたどる。独自実装が事前検査に対応しない組は、一度の更新に1組まで含められる。その組の検査と適用を最初に済ませる。

## 受入テストの実行記録

- `.venv\Scripts\python.exe .scratch/rfd0201/run_acceptance.py performance perf1` で、変更前・無効・下限有効の順に3巡した。速度の値レコードは各 Run 97件。個別記録は `.scratch/rfd0201/tmp_rfd0201_perf1_*.json` と AtariSmoke-01 の同名 Run にある。終端照合は `.scratch/rfd0201/match_episode_logs.py` を2つの機能検証 Run に対して実行した。
- `anet-core-base-test [shipped_config]` は955 assertions、`prepare.py prepare` と `prepare.py compare` の固定17入力は157 assertions、既存の Runner GUI 実行体の LogPanel 表示レベルのテストは16 assertionsで通過した。2つの短いRunで既定の表示でもファイルにVERBOSE終端・採用行が残ることを確かめた。
- `src/core/base/testdata/rfd0072/check_default_leaves.py` は、変更対象外の `apps/tools/metrics_viewer.py` の4行（217・218・219・222）のDashアプリ属性を設定キーとして検出し、終了コード1を返した。該当ファイルと検査器には基準コミットからの差分がない。DQN 系2プロファイルの実効設定14件は期待値と一致した。

- `.venv\Scripts\python.exe .scratch/rfd0201/run_tests.py full1` は、Replay 120ケース・20,014 assertions、DQN 335ケース・155,037 assertions、実ROMのAtari 3ケース・313 assertions、DropMerge 33ケース・3,195 assertionsで全件通過。生ログは `.scratch/rfd0201/full1-*.log`。既定キー検査で挙がったDash属性4件は、変更前コミット `d9ad2136` の入力と検査器でも同じ行に再現した。

- Runner GUI の `[log_panel][rfd0201]` は16 assertionsが通過した。Breakoutで記録した終端行・採用行と同じ本文をRunnerのLogPanelとFileLoggerにつなぎ、`info` では両方が画面に出ず、`verbose` では両方が表示され、Runファイルでは両設定とも両方が残ることを確認した。
- 実Learnerを使う `[dqn][top_episode]` は114 assertions。先読みの有無の両方で上位の行を抽選し、そのキーだけで優先度を更新しても本体の優先度の合計が変わらない。混合束の既存指標は本体行だけを学習した場合とも照合した。

- 追加した `[log_panel][rfd0201]` の実行対象は `Episode end and admission records reach the Run file at both panel levels`。従来の表示設定16 assertionsとは別に16 assertionsが通過した。
- 実装レビュー初回の指摘を受け、一様非復元抽選・履歴診断のキーと複数PERの事前検査・更新数を修正した。再現手順とスクリプトは[受入テスト](../../src/core/base/testdata/rfd0201/README.md) に保存した。補助NOOPが実ゲームを終了させる実ROMのケース、DropMerge終端の得点・手数・座標、異なる束の成分数と下限の入力形状を再確認した。

## 経過

- 2026-11-29　受入6の改訂は独立再レビューで OK。変更前の Release 実行体を保存した。実 Replay から DQN の下限損失までの結合テストは、実装前に先読みの有無の両方で失敗し、実装後の Debug で両方通過した。

- 2026-11-29　未決事項監査。真の終端に達する行の次観測の扱いを開発者が決定し、受入6の改訂と実装を依頼した。
- 2026-11-29　実ROMの Breakout `tmp_rfd0201_verify1_atari_1` と DropMerge `tmp_rfd0201_verify1_dropmerge_1` を各16 lane・8192 exp stepで実行した。両方とも終了コード0。前者は終端189件に対して採用33件（うち入れ替え31件）、後者は終端256件に対して採用10件（うち入れ替え8件）。すべての採用行に対して同じ学習lane・番号の終端行がちょうど1件あり、両環境の全16 laneで初回1からの連番を確認した。Atariの状態指標 `11_count`、`12_transitions`、`15_replaced`、`16_rank_lost` は各59件の値を出した。両Runのログファイルと `metrics.jsonl` から再確認できる。
- 2026-11-29　同じGPUの別Runを停止後、Breakout の同一 Release 条件で3巡9本を完走した。学習待ち4,096 exp step後20万 exp step、各97点。変更前・無効・有効の中央値はそれぞれ5,754.23・6,137.76・5,782.12 exp step/s。無効は変更前最小5,290.83以上、有効は変更前中央値の100.48%で97%の基準以上。全有効Runが16本満杯、入れ替え260・237・232件、区間中の有限な活動率は各1,540件。3巡のRun名と10指標の内訳は[設計216](../design/216_top_episode_memory.jp.md#breakout-の速度測定)に記録した。測定に使ったRelease実行体のSHA-256は変更前 `0D1355892A137D528A8079ED3A5E0AD72C88384141ABF001F5F520238BF95B48`、実装後 `3BF1EBA93DF426A4574CC2815B12DBEA99BD28C0322B9852578D14F8E15898DC`。
- Release Runner と4群の Debug テストを MSVC でビルドした。最初の機能検証は Replay 767、DQN 80、Atari（実ROM）313、DropMerge 3,135 assertions が通過した。グループ番号はCPUのint64で組順に並び、通常のReplayが返す束には定義しない。DQNはこの順序を用いて学習行と本体行の診断を分ける。
- 2026-11-29　レビュー修正後のRelease実行体（SHA-256 `F5983780F33138B7B2C4AD8EFE5FA6B2E45095159732474C519D74AE0E2BE968`）を変更前・無効・下限有効の順に再び3巡した。無効5,654.29 ≥ 変更前最小5,143.78、有効5,645.96 / 変更前中央値5,717.28 = 98.75%。全9本で自動終了と97点を確認し、各有効Runは16本満杯、入れ替え245・265・248件、区間中の活動率各1,540件。測定後に仕上げた独自Replayの事前検査は複数組の優先度を一度に更新する場合に限って通る。このDQNは優先度を本体1組にだけ返す。終了ログの不採用行の重複／逆順、速度ファイルの欠落／短縮は一時ファイルで不合格になることも確認した。

## 完了記録

- 受入6の改訂はRFDの独立レビュー2回目で通過。実装では、診断抽選のキー、複数PERへの更新の事前検査、全終了理由のログ値、測定の再現手順を修正した。実装計画と実装は独立レビュー4回目で両方OK。見送った機能上の指摘はない。応答原文は `.scratch/rfd0201/review-20261129-2149-impl.md`。
- `run_tests.py final` の全グループは、Replay 123ケース・20,049 assertions、DQN 335ケース・155,072 assertions、実ROM Atari 4ケース・333 assertions、DropMerge 33ケース・3,226 assertionsで通過。最後の定数参照・宣言順の整理後もRelease RunnerとDebugをビルドした。全DQN試験の実行中に発生した同一実行体のリンク競合は、終了後のリンクで解消した。`run_tests.py rereview_final focused` は順に821・115・333・3,226 assertions、`AnetRLRunner-gui-test [log_panel][rfd0201]` は16 assertionsですべて通過。ログは `.scratch/rfd0201/final-*.log` と `.scratch/rfd0201/rereview_final-*.log`。
- [再現手順](../../src/core/base/testdata/rfd0201/README.md) と[日英設計の実測記録](../design/216_top_episode_memory.jp.md#レビュー修正後の再測定)を保存した。速度の再測定後に行った変更は独自Replayの複数組更新時の検査、同じ条件式の集約、宣言順とテストの整理。課題11428bは残件無し。機能の受入に未実施はない。出荷設定に対する既存のDash属性の誤検出4件は別の課題候補とする。
