# Replay と Env の行の一括書き込み 実装メモ

## 概要

[RFD0228](0228_batched_row_writes_for_many_observation_keys_10rfd.md) §6〜8 に従い、[Replay の Push](../management/issues/issue-20261217-834b10.md) と [Env の結果の書き込み](../management/issues/issue-20261217-865419.md) を速くする。設定とメトリクスは変えない。観測が BatchEnv の宣言と違えば最初の Reset または Step で止める。

## 主な変更

- 公開ヘッダ tensor_store.hpp の LaneTimeTensorStore::AppendLane → AppendRows。行、行き先の lane 番号、開始の印を受け取り、§6.1 の順で全件検査する。各 lane の最新時刻から次の位置を求め、CPU の連続領域は直接写す。それ以外は位置を一度だけ用意し、キー単位で書く。省略した追加列はゼロにする。
- replay_buffer_impl.hpp / cpp の ReplayExperienceStorage::Push → PushRows、PushTerminalDummy → PushTerminalRows。DefaultReplayBuffer::Push で全体の検査を維持し、有効な行の継ぎ目と全列、必要な終端観測を検査してから info 列を追加する。有効行を書き、各 lane の番号・退避統計・待ち行列・割引収益・ダミーの番号・確定・優先度を従来順で処理し、最後に終端行を書いてその位置の割引収益と既知フラグを消す。排他範囲は維持する。報酬等の読みは型変換を保って CPU にまとめ、確定値は CPU で直接書く。
- default_dqn_agent.cpp の IntrinsicLearnRolloutBatcher は端数だけを offset から切り出し、収集済み行数から循環する lane 番号を渡す。既存の全行 Append は維持する。
- 公開ヘッダ tensor_util.hpp の CopyBatchItem に context を追加。§6.4 の順にキーの過不足、名前順の最初の不一致を検出し、Env 名と診断情報を出す。env.hpp / cpp の DiscreteBatchEnvBase に状態の行を書く関数を置き、両 BatchEnv の 8 か所を移す。行動の CPU 化はループ前。worker は担当行だけを書き、印と報酬は CPU で直接書く。非連続の観測と GPU は従来のコピーを使う。
- §7.4 の既存テストは呼び方だけ移行する。設計 010・120・150・155 の日英を更新し、英訳の blob と進捗を照合する。既存の題材と過去の記録は維持する。

## テスト

対象は Push / Sample、AppendRows / Gather、Agent の経験入力と診断値、CopyBatchItem、Reset / Step。各条件と回数は RFD §8 の表に従う。

1. 本体変更前に Release の Runner と DLL を保存する。最初に Push から保存値の読出しまでを通す。既存の ExperienceSampleExtractor をテストで差し替えて全位置を読み、抽選用には別の通常構成を使う。受入 A3（保存値・抽選）のうち変更前に成立する部分を固定する。4 lane、容量各 8、3-step、40 回、報酬 1・2 成分、途中から届く info、無効・打ち切りの重なりと容量一周を含め、各回に単独 lane と照合。一様と PER 各 5 回も記録する。
2. 受入 A11（内的報酬）の 2 lane × 長さ 2、3 回分の有効行、ミニバッチ 1、固定 seed、use_spread 両設定で学習回数と正の損失列を記録。旧値は一度だけ作り、以後は保存値の浮動小数を絶対誤差 1e-5、損失を相対誤差 1e-5、他を完全一致で検査する。受入 A7（時間）の隠しテストも旧本体で通して実行体を保存する。
3. 以降は挙動ごとにテストを一つ追加して失敗を確認し、最小変更で通してから整理・再試験する。まず指定 lane のみ進むこと、次に受入 A2（置き場）のゼロ行、拒否時不変、印、非連続、CUDA 決定性両設定を確認。端数を移し損失を再確認する。
4. 受入 A3（保存値・抽選）の終端観測不正時の不変性、受入 A4（操作数）の Push 各条件の順で移行し、旧値を再照合する。最後の利用箇所を移してから単一行 API を消す。
5. 受入 A6（観測）の両実装 × 8 種 × 3 時機、未定義、lane 0 基準、CPU・CUDA の値、CartPole の終端越えを順に確認。受入 A4（操作数）は両 Env でも 8 / 64 lane を比較し、worker 2 本の通知と呼び出し側を別に検査する。各スレッドで ones の通知を確かめ、慣らし後 10 回を数える。

## 検証

```powershell
cmd /s /c 'call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 && cmake --build --preset x64-Debug'
ctest --preset x64-Debug --output-on-failure
cmd /s /c 'call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 && cmake --build --preset x64-Release'
```

- 受入 A1（全 Debug）と変更前後のログ・比較結果を .scratch/rfd0228/ に分ける。標準出力・標準エラーを保存し、長めに待機、終了値と失敗箇所を集計。停止疑いはログ進捗と CPU 時間を併せて見る。受入 A5（検索）は §8 の S1〜S3、受入 A10（設計）は本文と git hash-object で確認。
- Release で [rfd0228-timing] を新旧交互 3 巡以上。20 回慣らして 200 回の中央値を記録。1,024 lane の Push 42 キーは旧の 1/4、Step 47 キー・14 worker は 1/2 以下。128 lane の画像 1 キーは新中央値が旧最大値以下。
- 代表構成の短い試走で実効設定と比較手順を確認。受入 A8（等価性）は [RFD0142](0142_agent_prev_action_obs_10rfd.md) の等価性の比べ方で 4 環境各 1 seed、決定性 2 項目を照合。learn 1,000、件数不足なら 10,000。compare_metrics.py の exact_match と TD・報酬・損失の各件数を確認。不一致なら原因を調べて停止する。
- 受入 A9（Atari 性能）は tmp 名、同じゲーム、128 lane、前後交互 3 巡以上。warmup 後 20 万 exp step の 90_perf/12_exp_step_per_sec の有限値の中央値を Run ごとに取り、各群の中央値の比が 97% 以上か確認する。

### 実施記録（2026-12-17）

基準は 6cb08761b2631b9c44169b0173539565b2ff0ce3。上記ビルドは Ninja の独立ターゲットを継続する場合に末尾へ `-- -k 0`、個別ビルドではその前に `--target anet-core-base-test` などを付けた。以下のログは特記以外 .scratch/rfd0228/baseline-impl/ に標準出力・標準エラーを合わせて保存し、終了値、末尾、失敗箇所を確認した。

- 変更前 Release 全ビルド成功（build.log）。Runner と依存 DLL を同じ場所に保存。実行体 SHA256 は 48DDBDD276240DBBFDE65C1A0612D02B920734554B47C3E3673CE6B0467205F7。
- 変更前の実行体で `out/test/Release/anet-core-base-test.exe '[rfd0228],[rfd0228-timing]'` を実行（old-final.log、71,188 項目成功）。旧テスト実行体は old-timing.exe。テスト用の比較データは [比較手順](../../src/core/base/testdata/rfd0228/README.md) と同じフォルダの replay-1.txt と replay-2.txt。各成分数につき 160 行は step、lane 順、残り 10 行は一様、PER の順。各行を replay_buffer_test.cpp の ReplaySnapshotExtractor と同じ順で読み、全値とファイル終端を照合。2 成分の再計算フラグ数と画像の Grid 宣言を試験側で訂正した。記録後に改行と行末空白だけ整え、全数値の並びが不変と確認した。
- `out/test/Release/anet-algo-dqn-test.exe '[rfd0228]'` で seed 123 の損失を記録。1 回の取り込みで最後の更新の損失だけを読めるので ratio=0.25、epochs=1 とし、1 rollout につき 1 更新とした。非分散の 3 回、分散の 2 回を再照合し 39 項目成功。基準値は本体変更後に作り直していない。
- `out/test/Release/anet-core-base-test.exe` に順にタグを渡した。指定行の追加は未定義で失敗（rows-red.log）後に [tensor_store] 10 件成功。ゼロ行、指定順、非連続、エラー時の不変性、CUDA 決定性両設定を含む [rfd0228][tensor_store] 198 項目成功（rows-validation.test）。[rfd0228][replay_buffer] の事前検査は試験側の割引収益を有効にしてから、不正な終端観測での部分更新を再現（replay-red2.test）。変更後 [replay_buffer] 141 件成功（replay-green.test）。
- [rfd0228][op_count] で Push は 8 条件で失敗（ops-red.test）後、CPU の読み書きをまとめて成功（ops-green.test）。Env は [rfd0228][env] の観測不一致と [rfd0228][op_count] の呼び出し側・worker 内の操作数で失敗を確認（env-red.test、worker-red.test）。変更後の Release 全ビルド成功（release-all.log）。out/test/Release の anet-core-base-test、anet-algo-dqn-test、anet-env-cartpole-test にそれぞれ [rfd0228] を渡し、9 件 71,821 項目、1 件 39 項目、1 件 3 項目成功（new-実行体名.log）。テストの定数化・配置整理後も基盤 9 件成功（tests-clean.test）。
- 受入 A5（検索）は §8 の順に 0、1、3 件。残る 3 行は GPU 側。受入 A10（設計）は指定検索 1 件。設計 010 §4.3、120 §7.1・§8、150 §7.2、155 §1 の日英を照合し、.venv/Scripts/python.exe .scratch/rfd0228/docs.py で blob、進捗、見出し、表、コードブロック、英訳の日本語残りとリンクを検査した。全 4 組成功。用語集追加なし。

- 受入 A8（等価性）は `.scratch/rfd0228/equiv.ps1 -Label equivalence -Cases GridMaze` と同じコマンドの `-Cases LunarLander,DropMerge,Atari` を実行。前後の実効設定で seed=1、backend.deterministic_algorithms と backend.cudnn_deterministic は両方 true、Atari は qbert。全 226,564 件で exact_match=true（.scratch/rfd0228/equivalence/ の環境名.json、old と new の tmp_環境名）。各列の件数は old.counts から確認した。

| 環境 | scalar と trace の合計 | TD 誤差 | 学習報酬 | 損失 |
| --- | ---: | ---: | ---: | ---: |
| GridMaze | 31,348 | 497 | 496 | 497 |
| LunarLander | 15,649 | 122 | 78 | 122 |
| DropMerge | 101,593 | 997 | 875 | 997 |
| Atari | 77,974 | 998 | 1,064 | 998 |

- 受入 A7（処理時間）は `.scratch/rfd0228/timing.ps1 -Label timing` で Release の変更前後を交互に実行。各回の中央値（ms）は .scratch/rfd0228/timing/ の各ログから転記した。

| 条件 | 変更前 1 巡目 | 2 巡目 | 3 巡目 | 変更後 1 巡目 | 2 巡目 | 3 巡目 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Push 1,024 lane | 225.25320 | 221.81320 | 208.21605 | 0.74855 | 0.70200 | 1.26725 |
| Step 1,024 lane | 26.84430 | 26.80620 | 24.75200 | 3.42165 | 3.22885 | 4.08110 |
| Push 128 lane | 2.27945 | 2.88705 | 2.63060 | 0.10145 | 0.07660 | 0.09460 |
| Step 128 lane | 0.49820 | 0.41675 | 0.44070 | 0.43485 | 0.25495 | 0.36385 |

1,024 lane の新旧の中央値の比は Push 0.34%、Step 12.76%。128 lane の新中央値は Push 0.09460 ms、Step 0.36385 ms で、それぞれ旧最大値 2.88705 ms、0.49820 ms 以下。全条件を満たした。別プロジェクトの Runner は停止していないため、他プロセスの負荷の影響は排除していない。

- 受入 A9（Atari のスループット）は `.scratch/rfd0228/perf.ps1 -Label performance` を実行。qbert、128 lane、seed=1、最初の 20 万 exp step を除いて次の 20 万を集計。全 6 Run が正常終了し各 40 件。変更前は 3,282.57、3,306.90、3,551.15 exp/s、変更後は 3,422.25、3,236.85、3,328.57 exp/s。各群の中央値の比は 3,328.57 / 3,306.90 = 100.66% で 97% 以上（.scratch/rfd0228/performance/measurements.json）。巡ごとに大小が入れ替わるため、学習全体の速度向上を示す結果とは扱わない。

- 受入 A1（Debug 全体）は上記の全ビルド成功、`ctest --preset x64-Debug --output-on-failure` で 11/11 成功（1,070.49 秒、debug-all.log と debug-ctest.log）。
- 実装レビュー観点の自己点検では、計画と対象差分を照合し、対象 31 ファイルの git diff --check、改行、既存 28 ファイルの BOM と C++ の追加文字列の重複を確認した。受入の未実施と自己点検後の未決はなし。課題 2 件の状態・対応内容と一覧、wiki のトピック別まとめ 314・318・320 も更新した。

### 初回レビュー後の修正

- Codex、Claude とも計画は OK、実装は差し戻し。未決なし。Release の追加試験で形状の見逃しを再現（review-red.test）。保存領域を共有する試験の初版は一周後の GetAll 自体が例外になるため、新しい時刻を Gather で読むよう訂正した。共有する入力だけ、列をまたいだ共有も含めて書き込み前に複製する。容量 1 の入れ替えを CPU と CUDA の両設定で確認した。
- エラーに関する RFD §6.5 との差は異常入力に限る。従来は添字や copy_ が範囲外で止まっていたが、直接メモリを読み書きするとその検査が無くなり、誤った列の対応や領域外アクセスを招く。このため BatchEnv の行動と書き込み先の行、Replay の報酬・印・列の行数・レイアウトを、アクセス前に対象が分かる診断付きで拒否する。行動は変更前の item と同じく int64 に変換する。正常時のログ・設定・メトリクスは変えていない。
- CPU に必要な値が既にあれば同期転送は 0 回。GPU のみのときに残る同期は、各 BatchEnv の Step ごとに行動 1 回、Push ごとに報酬・開始・終端の各 1 回。1,024 lane では行動 8 KiB、報酬 1〜2 成分で 4〜8 KiB、印は各 1 KiB。転送開始の固定費を仮に 10 µs、実効 10 GB/s と置くと各 10〜11 µs、Step と Push で合計約 42 µs。これは先行する GPU 処理の待ち時間を除いた見積もりで、実測ではない。
- 動詞は AppendRows が LaneTimeTensorStore::Append と同じ追記、PushRows と PushTerminalRows は DefaultReplayBuffer::Push と同じ経験の投入、RequireObservations は RequireLane と同じ前提検査、WriteStateRow は metrics_logger.hpp の WriteFrame と同じ出力先への書き込み、ClearDiscountedReturn は LogPanel::ClearLog と同じ保持値の消去。テストの Make は MakeNameTestEnvSpec と同じ生成。
- テストは余分なキーの名前をラベルから区別し、記録先はスレッドごとの DebugInfoGuard と共有所有に変更。worker 終了時に登録を解除する。初期化・宣言区切り・定数・include・分岐のコメントも修正。wiki 314 の決定と不採用理由は保ったまま旧名を除いた。設計 010 の表外、120 §7.3、150 §8、155 §4 の説明を日英に反映し、翻訳とリンクを再確認した。
- Release 全ビルド（review-green.log）とテスト修正後の基盤再ビルド成功。基盤の [rfd0228] は 10 件 71,863 項目成功（review-fixed.test）。比較データは移動だけで数値は更新していない。

受入 A7（修正後の時間）は timing.ps1 の Label を reviewed-timing にして再測定した。単位は ms。

| 条件 | 変更前 1 巡目 | 2 巡目 | 3 巡目 | 変更後 1 巡目 | 2 巡目 | 3 巡目 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Push 1,024 lane | 223.68405 | 223.82465 | 219.07825 | 1.21180 | 1.17900 | 0.90790 |
| Step 1,024 lane | 28.73105 | 25.87010 | 24.81315 | 3.74785 | 3.15585 | 3.44180 |
| Push 128 lane | 2.77865 | 2.51180 | 2.44460 | 0.08365 | 0.05420 | 0.10110 |
| Step 128 lane | 0.50180 | 0.47930 | 0.50475 | 0.31840 | 0.26875 | 0.28805 |

1,024 lane では変更前の Push の 0.53%、Step の 13.30%。128 lane は Push 0.08365 ms、Step 0.28805 ms とも旧最大値以下で、全条件を満たした。

受入 A9（修正後の Atari の速度）は perf.ps1 の Label を reviewed-performance にして 3 巡を測った。旧比 95.08% で未達だった。旧版も 1 巡目から 3 巡目の間に約 12% 下がったため、追加を 4 巡と先に決めた。条件と交互の順序を保ち、最初の 3 巡を含めた 7 巡で判定した。別プロジェクトの Runner も動作しており、ばらつきの原因は特定していない。

| 版（exp/s） | 1 巡目 | 2 巡目 | 3 巡目 | 4 巡目 | 5 巡目 | 6 巡目 | 7 巡目 | 中央値 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 変更前 | 3,430.66 | 3,271.85 | 3,012.57 | 3,333.11 | 3,130.96 | 3,408.49 | 3,294.56 | 3,294.56 |
| 修正後 | 3,363.25 | 3,110.86 | 2,960.28 | 3,363.52 | 3,299.18 | 3,232.09 | 3,434.00 | 3,299.18 |

`.scratch/rfd0228/more.ps1 -Label additional-performance` で追加測定と集計。全 14 Run 成功、各 40 件、中央値の比は 100.14% で基準を満たした（.scratch/rfd0228/additional-performance/measurements.json）。初回レビュー前の測定値は含めていない。

- `.scratch/rfd0228/recheck.ps1 -Label reviewed-equivalence -Cases GridMaze,LunarLander,DropMerge,Atari` で変更前の同じ 4 Run と修正後の 4 Run を比較した。両決定性設定、seed、ゲームと各タグの件数は初回と同じで全 226,564 件が一致（reviewed-equivalence/ の各 JSON）。
- 修正後も Debug 全ビルド成功、同じ CTest で 11/11 成功（1,089.27 秒、reviewed-debug-all.log、reviewed-debug-ctest.log）。README 追加後の 32 ファイルで旧名・改行・BOM・重複文字列と差分、日英の対応を再検査し、未実施・未決なし。

### 2 回目のレビュー後の修正

- 既存の ResetProbeEnv の State と呼び出し 2 箇所を元の名前に戻し、新しい ObservationProbeEnv の MakeState は維持した。テストの先頭ヘッダと既存 include 順を戻し、RestoreAlgorithms の空行を除いた。本体の変更なし。差分、BOM、重複の再検査で問題なし。
- Release と Debug で上記ビルドに `--target anet-core-base-test` を付け、各構成で `ctest --preset x64-Debug -R '^anet-core-base-test$' --output-on-failure`（Release は x64-Release）を実行。Release 成功、Debug は seed 4088025057 で既存ログ件数の 2 件が失敗。別 seed で基盤の既定スイート成功（final-Release.test、final-Debug.test、final-Debug-recheck.test）。本体修正後の全体 11/11 と、このテストだけの整理後の基盤再試験を区別した。
- `out/test/Debug/anet-core-base-test.exe --rng-seed 4088025057` と、末尾に `'~[.]~[rfd0228]'` を付けて追加テスト全件を除いた場合の両方で log_test.cpp:198（3 件、期待 1 件）と config_test.cpp:1974（2 件、期待 0 件）が失敗した（seed-default.log、seed-exclude.log）。追加テストと当該 2 件だけなら成功（seed-new.log）、既存テストを絞った場合も成功（pair-config.log、pair-log.log、seed-existing.log）。[既存課題 881930](../management/issues/issue-20261202-881930.md) と症状が似ているが発生源は未特定。追加テストを除いても再現するため、既存の期待値やログ収集には手を加えていない。調査初回に全件指定で対象外の隠し試験も選んでしまい、RFD0093 の環境変数未設定で失敗、長時間の網羅試験中にこの誤指定だけを中断した（order-with.log）。この試行は既定試験の判定に含めていない。

## 前提

- 基準は 6cb08761 の本体。ADR 0044（開始の印）と 0109（有効な行）を維持。全行無効なら列を追加しない。CPU のみ直接書き、GPU の位置転送は 1 回にまとめる。GPU での番号転送は pinned メモリから非同期で行う。
- Sample 高速化、info 保存方針、Env 集計の統合、MuZero、ImageCls は対象外。新規 ADR・設定・機能グループは不要。

## 完了報告（2026-12-17）

- 実施内容　Replay の有効行と終端行の一括追加、Env の行の直接書き込み・観測検査、内的報酬の端数の移行を完了した。実施した検証は上記のとおり。RFD の受入に未実施はない。
- 変更ファイル　基盤・DQN・CartPole の本体とテスト、比較データと手順、設計 010・120・150・155 の日英、実装記録、対象 2 課題と一覧・wiki。両課題を対応中・残件無しとし、wiki_support.py maps で一覧を更新した。
- レビュー結果　計画と実装は Codex、Claude とも 3 回目で OK。共有入力、診断・形状、計測の所有、既存テストの変更範囲、設計と検証資材を再確認した。見送った指摘なし。Claude が実行できなかった機械検査は作業側で実施した。原文は .scratch/rfd0228/ の review-20261217- で始まるファイル（Codex は 0531・0648・0703、Claude は 0523・0645・0702 の impl）。Claude API の同一セッションの費用表示は順に約 2.41、4.48、6.17 USD（最終表示約 6.17 USD）。
- 決まらなかったこと　既存ログ件数の失敗の発生源は未特定。課題 881930 への再現条件追記を候補 1 件として残す。対象の 2 課題には残件なし。
- 判断してほしいこと　この既存課題への追記の採否。実装上の判断待ちはない。
- 次にできること　既存課題に再現条件とログを残せる。
