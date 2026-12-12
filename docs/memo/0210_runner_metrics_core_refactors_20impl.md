# RFD0210 実装計画

## 概要

[暫定 RFD](0210_runner_metrics_core_refactors_10rfd.md) §8 の10件を対象に、同じ入力を変更前後の Debug Runner で実行し、設定の受理・例外、通知順、全 scalar と定義 JSON を比較する。開始時の HEAD は b2be03df。実験用設定は作業ツリーから固定する。

## 主な変更

| 課題 | 変更箇所と検証する契約 |
|---|---|
| 3ebab4 | metrics_logger.hpp/.cpp、trainer.cpp、metrics_logger_test.cpp。設定ファイル名と実際の書き出し先、衝突メッセージを照合する |
| 4a6b6f | trainer.hpp/.cpp。評価設定、名前予約、訓練、評価構築、購読を分け、設定記録と登録・検査・ログの順を保つ |
| 7cc67b | trainer.hpp/.cpp、episode_end_test.cpp。step の前半と通知の後半を分け、外部 counts と自己 counts、評価 session の通知順を比較する |
| fe23e0 | rl.hpp/.cpp、env.cpp、trainer.cpp、observers.cpp。lane と group の対応、終端の読み取りを共通化し、PER_LANE・SHARED の 1・4 lane で検証する |
| 645ecc | metrics_impl.hpp、metrics.cpp、observers.hpp/.cpp、trainer.cpp と定義を組む既存テスト。受理する語・属性値と定義の JSON を固定する |
| be150a | metrics.hpp/.cpp、gui.cpp、EvalPanel.cpp、EvalTracePanel.cpp と関連テスト。列の target・display を種類で持ち、旧文字列との比較を除く |
| 78c643 | observers.cpp と observers_test.cpp。graph の字句を共通化し、RFD §5.2 の各入力に対する key・target・間隔と失敗文言を固定する |
| 0ef722 | probe.hpp/.cpp、image.cpp、HeatMapPanel.cpp、probe_test.cpp、observers_test.cpp。取得元固有の WARN・index・範囲を保ち、5種類と未知名の集計を同一入力で検査する |
| 79bf13 | rl_impl.hpp、rl.cpp、replay_buffer_impl.cpp、probe.cpp、image.cpp と関連テスト。base・base.subkey・base.・無関係な入力を区別し、呼び出し元ごとの dtype と例外を保つ |
| b1205d | EvalTracePanel_test.cpp、LogPanel_test.cpp、AtariEnv_test.cpp。ファイル内で重なる文字列を定数にまとめる |

設計100・120・140は日本語と英語に追随させる。実装の基準は関数・クラス名で照合する。

## 旧名と移行先

| 旧名 | 移行先 |
|---|---|
| `SanitizeEnvConfigFilename` | `MetricsLogger::ConfigDumpFileName` |
| `RunManager::MetricsWiring`・`metrics_wiring_`・`dormant_eval_tags_` | 構築中の `WireMetrics` とローカルの休止 tag 集合 |
| `DoStepInternal`・`notify_episode_end` | `Advance`・`NotifyTransition` と各公開呼び出し元の終了通知 |
| `StepAxisToken`・`EventToken`・`FieldToken` | `metric_tokens::GetCanonicalName` |
| `BatchExperienceVectorProbe`・`AgentTensorVectorProbe` | `TensorVectorProbe` の取得元 EXPERIENCE・AGENT |
| `MaxIdxExtractor`・`MinIdxExtractor`・`MeanIdxExtractor`・`StdIdxExtractor`・`ArgmaxIdxExtractor` | `SelectIdxExtractor` |
| `GetObservationSpecKeyForBase`・`ParseObservationSubKey` | `detail::SplitObservationKey` |

未使用の probe・集計・スケール設定の削除名は RFD §3.8 と §6.3 に列挙した。静的検査の結果は `.scratch/rfd0210/static.log` にある。

## テスト

最初に MetricsLogger の公開経路で tag から実ファイルの出力先までを確かめる。特性テストは既存実装で通し、対応する変更のあとに同じ期待値で再実行する。新しい API のケースは一つずつコンパイル失敗または assertion の失敗を確認して実装する。評価通知の4条件、全 token・graph 文法、extractor、空 subkey の経路を現行実装で採取してからそれぞれを移行する。645ecc を be150a・78c643 より先に進める。

## 検証

1. MSVC の VsDevCmd を通して Debug・Release Runner、Debug GUI テストをビルドし、比較元の実行体・DLL・設定を .scratch/rfd0210 に固定する。
2. RFD0103 の6構成と前景 GridMaze を seed 1・8 lane・8704 experience で実行する。RFD §7 の A13 の全条件を構成別に記録する。タイムスタンプの後ろに tmp を付ける。
3. 各課題は §7 の検索とテストで検証する。Debug 全体と GUI テストを明示ビルドし、base、algo、env、GUI のテスト結果を開始時点の失敗と照合する。ログは .scratch/rfd0210 に保存する。
4. Release の交互3巡は正式 Run が走っていないときに行う。変更前後の中央値、変更前の最小値、試行ごとの終点を記録する。未実施の項目は残件にする。

```powershell
cmd /s /c 'call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 && cmake --build --preset x64-Debug --parallel 2 --target AnetRLRunner AnetRLRunner-gui-test all'
out/test/Debug/anet-core-base-test.exe "[rfd0210]"
.venv/Scripts/python.exe -B .scratch/rfd0210/compare_runs.py post2
```

## 前提

以下はすべて「不在のあいだに推奨で採った」判断である。

| 問い | 選んだもの | 理由 |
|---|---|---|
| 実装順 | 比較元を保存し、宣言の語を列・factory より先に整理 | 共通箇所を順に移行できる |
| 設定の記録名 | MetricsLogger が名前を返す | 実際の出力と衝突検査を一致させる |
| RunManager | 検証・構築・配線を分ける | 処理順を維持できる |
| EvalRunner | step と通知を分け、呼出元が終了処理を選ぶ | counts と通知順を維持できる |
| episode group | BatchEnvSpec に4つの対応関数を置く | scope が対応を決める |
| graph | 字句のみ共通化 | 独自の受理条件を保つ |
| 宣言の定義 | 語の表と種類の値を共有する | 入力と出力の別名を保てる |
| Evaluation Trace | target・display の種類を列が持つ | 文字列に戻す場所を限定できる |
| probe | 取得元の違いを保ち、WARN のクラス名だけ変更 | 削除したクラスを指す文言が残らない |
| 観測キー | 内部関数で分け、各経路で値とエラーを決める | Replay と経験の処理が異なる |
| テストの文字列 | ファイルごとの定数 | 現在のテストに共有ヘッダが無い |
| 設計 | 100・120・140の和英 | 構築と group の記述が変わる |
| 比較 | 7構成。評価ログは所要時間を正規化し、進捗行を除く | 実時間が変わっても開始・終了と評価値の差が分かる |
| 速度 | 正式 Run と重ならないときに Release で交互3巡 | 競合の影響を避ける |

## 経過

- 2026-11-30 入口レビューは差し戻し。前景ログと空 subkey の比較、旧名の探索、件数と性能基準、内部実装の指定を訂正した。同じ担当による再レビューは OK。
- Debug の変更前 Runner・GUI テストのビルド成功。変更前 Runner の SHA256 は 3FDBC693795A580B9FABDFD4B510EA5D39AA0AECF2B2136476C9FF7CF50D2BB0。設定の snapshot は7環境、15 assertions 成功。
- 変更前の Debug・Release 実行体はそれぞれ `.scratch/rfd0210/baseline-bin/` と `baseline-release/` に保存した。Release は同時コンパイル数を 2 にしてビルドした。
- 比較入力は `.scratch/rfd0210/short_runs.py` が `validation/input-*.txt` に固定する。LunarLander の現行既定にある SIL の上位 32 件と短縮時の batch 16 が両立しないため、RFD0103 の通常 DQN 群と skip 群を明示した。変更後も同じファイルを読む。変更前の成功分は 0・2・3・4・6 が pre1、5 が pre2、1 が pre3。前景評価は開始と終了が各 8 回、4 種類の scalar が各 8 点。
- ConfigDumpFileName と BatchEnvSpec の group API は RED のコンパイルエラーを確認した。EvalRunner の通知順、宣言の語、観測キーを含む 7 テスト・398 assertions が成功。graph と probe の本体を直す前に全 10 テスト・450 assertions が成功した（`.scratch/rfd0210/all-characterization.log`）。graph ではテスト内型を Catch の GENERATE に渡したときの MSVC のリンクエラーを通常の配列で回避し、既存の log::info の wxLOG_Message を検査した。
- Release の速度比較は保留。メイン機で 16:44 起動の `AnetRLRunner_ab11.exe` が稼働中で、一時 Run の印も本作業の scratch 引数もないことを確認した。依頼の競合回避条件により交互 3 巡は実施せず、fe23e0 の性能受入を残す。検証用の実行手順は `.scratch/rfd0210/round_robin.py` に置いた。
- `cmake --build --preset x64-Debug --parallel 2 --target AnetRLRunner AnetRLRunner-gui-test all` は終了値 0（`all-debug-pass2.log`）。変更後の `[rfd0210]` は全 10 件・450 assertions 成功（`all-characterization-after.log`）。固定設定の解決をもう一度実行し、7 環境の TXT・JSON 全 14 ファイルの SHA256 が変更前と一致した。静的検査は `static.log`、入口レビューは `review-entry.md` と `review-entry-again.md` に保存した（いずれも `.scratch/rfd0210/`）。
- 7 構成すべてで終了値 0。時間・資源を除く全 scalar の tag・step・値は合計 206,556 点が一致した。定義 JSON は 7 件の scalar と Atari の trace 1 件が tag・type を含めて一致。WARN・ERROR、評価の設定と開始・終了ログも一致し、前景評価の開始・終了は各 8 回、評価の 4 指標は各 8 点だった。 詳細は `.scratch/rfd0210/validation/post1/comparison.json`。
- 静的検査で構築関数の開き・閉じ括弧を含む本体を計測した。RunManager は 289 → 28 行、ObserverFactory は 351 → 16 行。独立レビューを受け、trace の診断でも宣言と同じ表から正式な target 名を得るよう修正した。対象外の field は従来どおり unknown を出す。
- 実行したビルドコマンドは `cmd /s /c 'call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 && cmake --build --preset x64-Debug --parallel 2 --target AnetRLRunner AnetRLRunner-gui-test all'`。
- 前景 GridMaze は評価停止の入力から `run.eval_schedule.[eval].interval=64`、`use_background=false`、`run.eval.[eval].eval_episodes=3`、`eval_batch_size=2` とし、同じ固定入力を変更前後に渡した。
- 独立レビュー初回の時点で全12テスト実行体と6フィルタが終了値0（`.scratch/rfd0210/suite-post1/results.json`）。出荷設定の hidden テスト `[ppo_shipped_cartpole]` を追加で明示実行し、176 assertions が成功した。
- 追加の通知順・6項目の counts・graph の key・宣言の制御語は、本体を b2be03df から独立ビルドして検証した（5件378 assertions 成功、`.scratch/rfd0210/baseline-characterize-extra.log`）。最終実装の `[rfd0210]` は10件483 assertions 成功（`characterization-review-after.log`）。最終差分の `git diff --check` と `check_static.py` も成功した。
- レビュー指摘修正後は、再び7構成すべてで全206,556点、定義JSON全体、WARN・ERROR、評価ログが一致した（`validation/post2/comparison.json`）。前景開始・終了各8回、4指標各8点。設定スナップショットも全14ファイルのSHA256が一致した（`snapshot-review.log`）。
- 全スイート2巡目で core の既存テスト `Linear reports one fatal for invalid forward configuration` に例外ログ2件（期待1件）。ほかの11実行体・7フィルタは成功。同じ seed 353693454 で再現し、単独では成功した。動画ログのテスト → バックグラウンド評価の意図的な失敗 → Linear の3ケースに縮小。b2be03df でも同じ順で、Linear 本来の例外と評価の `unknown_score` の両方を受け取った（`baseline-linear-background-video.log`）。評価の失敗を検査するテスト末尾でログを配送するようにした。最終ビルドと再現3ケース（12 assertions）が成功し、同じseedの全coreは35,515 assertions 全成功（726 passed、1 skipped）。全12実行体・7フィルタの失敗は解消した。別seed 143248530 でも同じ35,515 assertionsが成功した。
- 自己点検と独立再レビューを完了。実装計画・実装はともに OK。受入の残りは正式 Run と競合する Release の速度測定。既存の3ケースを独立ビルドで再現したときの2つの文言は `baseline-linear-background-video.log`、最終検証は `final-test-isolation-{build,three,suite}.log` に保存した。

### 2026-12-01 Release の速度測定

- 正式 Run 終了後に、LunarLander の同一入力を変更前の `.scratch/rfd0210/baseline-release` と RFD0211 着手前に保存した `.scratch/rfd0211/baseline-Release` に渡した。評価停止、8 lane、ThreadPool 8 スレッド、8,704 経験。両実行体の捨て Run のあと、新旧を3巡交互に実行した。全8本が終了値0で、速度は各9点採れた。
- 最後の `90_perf/12_exp_step_per_sec` は変更前が 1853.161、2078.862、2264.600、変更後が 2030.058、1981.265、2056.223 経験/秒。変更後の中央値 2030.058 が変更前の最小値 1853.161 以上のため、A14（速さ）を満たした。変更前の中央値は 2078.862。入力と集計は `.scratch/rfd0210/performance-20261201-104830/` に保存した。
