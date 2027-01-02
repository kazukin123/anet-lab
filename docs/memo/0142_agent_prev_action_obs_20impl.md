# 直近の系列と直前行動観測の実装計画

入力元は [RFD0142](0142_agent_prev_action_obs_10rfd.md)。変更前の基準は `40299389`。

## 概要

ステージ 1 で、Actor のフレーム積層と ReplayBuffer の観測・行動・info の保存を `LaneTimeTensorStore` に載せ替える。変更前と同じ seed の Run を比較する。ステージ 2 で直前の行動を足す部品を追加し、LunarLander の既定の入力を移す。

## 主な変更

- Actor、ReplayBuffer、可視化で行動の列名と離散 spec を共有するため `anet/rl.hpp` に `kActionSeriesKey` と `MakeActionSeriesSpecs` を置く。履歴の必要行数は Actor の容量、Replay の抽選範囲、Learner の下限検査で共通なので `anet/tensor_store.hpp` に `GetSeriesLookback` を置く。
- `agent.txt` では重ねる設定の移動に合わせて同じ並びの正規化設定を Perception 節に集め、NN、行動選択、Learner との設定範囲を見出しで明示する。

- `anet/tensor_store.hpp` と `tensor_store.cpp` で、lane 別の時刻、上書き、開始の印、列の追加と後書き、範囲の切り出しを実装する。PPO と RND が使う `GetAll` は `[時刻, lane, …]` のビューを返す。
- `ReplayExperienceStorage` は、観測・行動・info と開始の印を同じ置き場から読む。学習用の抽選、物理スロットと絶対時刻の対応、終端の行、上位エピソード記憶の差し替えを保つ。観測の accessor とエピソードの書き出しでは観測キーだけを返す。
- `ForwarderBuilder` は部品が求める範囲を集めて束の spec を作る。`FrameWithStatsUpdate` と `PerceptionFromSeries` を使い、Actor・Learner・可視化が同じ契約で束を渡す。Rainbow は既存の学習経路で Replay の載せ替えを通す。形・型・軸などの照合を `RequireSameSpecs` に集約する。
- 重ねる枚数とキーの設定を `perception.block.[stack]` へ移す。RFD §6.10 の固定入力・基準・バッチ・設計文書・wiki を移行し、設計文書 155 に置き場の契約を書く。
- ステージ 2 は `PrevAction` と `Series` を追加し、離散 spec の下限が −1 の入力で未行動を全ゼロにする。LunarLander の `obs_include_action` を廃止し、既定プロファイルの Q に新しい部品から行動を渡す。

## テスト

公開 API の `LaneTimeTensorStore`、Forwarder の構築と `Forward`、ReplayBuffer の `Push`・`Sample`・書き出しと差し替え、Actor の `MakeAction`、Runner の出荷設定を使う。一つの挙動を RED → GREEN にしてから次へ進む。

1. 上書きした置き場から、まだ残る時刻を読め、消えた時刻は拒否する。`Append` から `Gather` までをまず通す。次に lane 別の書き込みと差し替え、開始の印、範囲の埋め方、後から足す列と位置指定による後書きの順に確かめる。
2. `FrameStack` が指定した範囲と束の spec を構築結果が答え、与えた束から積層した値を返す。経験の受入れの依頼と受入の各構築エラーを確かめる。
3. Actor と Replay から同じ基準点を取って結果を比較する。既存 Replay テストの期待値を維持し、終端・打ち切り・上書き・途中からの差し替えと info の欠損を RFD §7 に沿って確かめる。
4. ステージ 1 の等価性と性能を確認してから、`PrevAction` と `Series`、学習・行動選択・可視化の未行動、n-step の基準点、Network 入力と LunarLander の設定を順に確かめる。ステージ 2 の最後に Atari の構築と短い Run、等価性、性能を確認する。

## 検証

詳細ログは `.scratch/rfd0142/` に保存する。ビルドは失敗箇所と終了コード、Run は条件ごとの出力・終了状態・比較結果を確認する。

```powershell
cmd /s /c 'call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 && cmake --build --preset x64-Debug --parallel 4'
cmd /s /c 'call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 && cmake --build --preset x64-Release --target AnetRLRunner --parallel 4'
ctest --preset x64-Debug --output-on-failure
git diff --check
```

- 各ステージの exe と同じ時点の出荷設定を使う。等価性は `src/core/base/testdata/rfd0097/compare_metrics.py` と実効設定で判定する。各比較の判定前に、学習の TD 誤差と学習リターンの件数を確かめる。性能は Atari 128 lane の warm-up 後 20 万 exp step で 3 巡以上、RFD §7 の順序で実行する。
- 設定の移行では `rfd0072/prepare.py` の解決結果を旧名と新名の対応で比較し、`[shipped_config]` と RFD §7 の検索 S1〜S7 も実行する。設定・番号付きバッチの編集直前には実行中のプロセスを確認する。
- Atari の直前行動ありの構成は、Atari.txt を読み込む検証用設定の末尾で、既定の `run.$` と Agent の素材の連鎖を使う。Perception は最後に適用される `A3.perception`、Network は二つの stream が `iqn_fusion` を読む元の `net.@iqn` に検証用の配線を書く。1 行動の構成では `count` を省略し、4 行動の構成では `Flatten` の branch を足す。`config_data.txt` の実効値、`dot/net.structure.dot` の `input: prev_action`、未使用による WARN の件数で確かめる。

## 前提

- ユーザー判断が必要な仕様の未決は 0 件。置き場の初期実装は時刻が先の配置を使い、既存の時刻優先の書き込みと `GetAll` を活かす。Actor の置き場は Actor の内部で `mutable` とし、`const MakeAction` からその Actor の履歴を更新する。
- ステージ 1 の設定移行は `frame_stack.count` → `perception.block.[stack].count`、`frame_stack.keys.*` → `perception.block.[stack].keys.*`。旧 Forward の種類、開始の印の入力キー、積層専用の補完処理と Replay の旧積層口は RFD §7 の検索対象に沿って廃止する。
- 直前行動の値は Actor が実際に返した離散行動。エピソード開始や可視化では −1。LunarLander の RND 入力は Env の 8 次元を読む。DropMerge の Env 側の入力と、別課題の RND への行動入力は対象外。
- Replay の device 転送は `prepare_series_rows` の計測範囲で、lane 一式の `Push` ごとに列単位でまとめる。例えば 128 lane で各 lane が 84×84 の 8 bit の画像 1 枚なら、約 0.9 MB。転送路が 10〜25 GB/s の場合、画像 1 列あたり約 0.04〜0.09 ms に転送の待ち時間が加わる。同じ device では転送自体がない。実時間は受入の Run で確認する。

## 検証記録

- 2026-12-12。変更前の Release Runner のビルドは終了コード 0（Ninja の再ビルド対象なし）。ログは `.scratch/rfd0142/baseline-release-build.log`。
- 変更前の設定を `.scratch/rfd0142/baseline-config/` に保存し、`run-equivalence.ps1` で構成別に実効設定と終了値を確認した。初回の GridMaze は 130,304 exp step で学習を終了したあと、終了処理で `0xC0000008`。LunarLander は 39,936、DropMerge は 281,344 exp step で終了コード 0。詳細は `.scratch/rfd0142/baseline-runs.log` と各 Run のログ。
- Debug の `anet-core-base-test` を、上書き、lane 別の書き込み・差し替え、後から足す列、位置指定での後書きの順にビルドした。各テストで追加する口が無いことによる RED を確認後、`[tensor_store]` を実行して GREEN を確認した。位置指定の後書きまでで 6 件・57 断定。ログは `.scratch/rfd0142/store-*-red.log` と `store-*-green-*.log`。
- Atari の変更前 Run は 455,936 exp step、終了コード 0。LunarLander・DropMerge・Atari は、変更前の記録を比較ツールで読み、受入が指定する TD 誤差と学習リターンの件数がいずれも 1 件以上であることを確かめた。件数は順に 122／78、997／875、998／1,064。
- GridMaze は標準出力を継承した起動と `System.Diagnostics.Process` からの直接起動でも、学習終了後に `0xC0000008` を返した。評価を同期で行う上書きも 128 exp step の試走の終了処理で同じ値を返した。CDB 配下では当該例外を採取できず、CDB 自身の終了値で Runner の正常終了を判定していない。ログは `.scratch/rfd0142/baseline-grid-*`。
- GridMaze は `apps/runner/bin/Release/AnetRLRunner.exe` から起動し直し、130,304 exp step、終了コード 0。保存した比較用 exe と SHA-256 が一致した。TD 誤差は 497 件、学習リターンは 496 件。比較に使う記録は `.scratch/rfd0142/baseline-grid-installed/tmp_GridMaze`。
- 続く Debug の試験では、範囲の取り出し、`FrameStack` が指定した列と軸を束で受ける経路、履歴を持たない場合の束を順に追加した。`anet-core-base-test.exe '[tensor_store],[perception],[forwarder]'` は 37 件・550 断定が通過した。ログは `.scratch/rfd0142/store-start-green-test.log`。
- ReplayBuffer の info 列の追加と lane 差し替えのテストで、追加前の失敗を確認した。ReplayBuffer の観測・行動・info と開始の印を共通の置き場へ移し、旧設定から組み立てた積層範囲もその置き場から取るようにした。移行後の Debug の `[replay_buffer],[tensor_store],[perception],[forwarder]` は 172 件・21,891 断定が通過した。ログは `.scratch/rfd0142/replay-late-info-*.log` と `.scratch/rfd0142/replay-replace-*.log`。
- 置き場と Forwarder の追加時点で `cmake --build --preset x64-Debug` が通過した。`ctest --preset x64-Debug --output-on-failure` は 11 実行体中 9 件が通過。Core は `C:/tmp` のファイルの削除拒否とログの件数検査で失敗し、DropMerge は基準 JSON の読み込みで失敗した。リポジトリ直下から DropMerge の実行体を起動し直すと 36 件・4,075 断定が通過した。詳細は `.scratch/rfd0142/debug-ctest.log` と `debug-dropmerge-repo-root.log`。
- 再開時のソースを再ビルドすると、前回ログに失敗が残った Replay の追加テストを含む関連 173 件が通過した。新しい範囲指定を渡す Replay 往復テストは追加直後にビルドで失敗し、実装後に 82 断定が通過した。
- 旧経路を除いたあと、Core の関連 216 件・26,246 断定が通過した。固定入力比較は 17 構成・157 断定が通過。設定の代入形式の検査は対象外の `apps/tools/metrics_viewer.py` の 4 行を検出した。詳細は `.scratch/rfd0142/stage1-debug-core.log` と `stage1-config-*.log`。
- DQN の検証では、Actor の初回で開始の印が偽のときの埋め方と、履歴に依らず判定できる上位エピソード記憶の設定検査の後退を検出した。初回の観測を先頭として扱い、Learner では実際の履歴長で下限を検査する形に直した。離散画像のテストは、宣言した dtype の値を渡すよう修正した。変更前の失敗は `.scratch/rfd0142/stage1-debug-dqn.log`。
- 代表 2 環境の初回の等価性は GridMaze 31,348 件、LunarLander 15,649 件が完全一致した。いずれも決定論設定と必要な TD 誤差・学習リターンの件数を確認した。最終の Release Runner で 4 環境を揃えて取り直す。
- 最終のステージ 1 の Release Runner と出荷設定 18 ファイルは `.scratch/rfd0142/AnetRLRunner-stage1.exe` と `.scratch/rfd0142/stage1-config/` に保存した。同じ exe から複製したことを SHA-256 で確認した。
- 最終の同じ Release Runner で 4 環境が終了コード 0。変更前との比較では、GridMaze 31,348 件、LunarLander 15,649 件、DropMerge 101,593 件、Atari 77,974 件が完全一致した。各環境で両側の TD 誤差と学習リターンが 1 件以上あり、決定論設定が有効。ログは `.scratch/rfd0142/stage1-final-runs.log`、`stage1-final-comparison.log` と各環境の比較 JSON。
- ステージ 1 の旧経路・補完・旧設定を対象とする検索は全 6 種で 0 件。Debug 全体と Release Runner のビルド、`git diff --check` が通過した。
- 修正後の Debug は DQN 354 件・155,680 断定、PPO 39 件・1,188 断定が通過した。ほかの `ctest --preset x64-Debug --output-on-failure -E 'anet-algo-(dqn|ppo)-test'` は 9 実行体中 7 件通過。Core の Logger の件数検査と、DropMerge の基準 JSON 読み込みで失敗した。リポジトリ直下から個別に再実行すると、Logger 1 件・7 断定、DropMerge 36 件・4,075 断定が通過した。ログは `.scratch/rfd0142/stage1-debug-final-*.log`、`stage1-ctest.log`、`stage1-retest-*.log`。
- 2026-12-12、ステージ 1 の性能試験を実施。Atari（Q*bert）128 lane で、ウォームアップ 20 万 exp step の後の 20 万 exp step を、変更前と変更後で交互に 3 巡した。全 6 本が終了コード 0 で、各 Run の計測区間に有限の速度レコードが 40 件あった。Run ごとの中央値は順に、変更前 5,756.86／5,835.12／5,651.72、変更後 5,424.92／5,586.70／5,960.16 exp step/s。構成ごとの中央値の比は 97.0443% で、受入の下限 97% を 0.0443 ポイント上回った。計測は 8 分 47 秒。ログは `.scratch/rfd0142/stage1-performance.log`、集計は `.scratch/rfd0142/stage1-performance/measurements.json`。

- ステージ 2 の Release Runner と Debug の Core・DQN・LunarLander のビルドが通過した。追加した対象テストを含む初回の Debug 実行は、Core 214 件・26,393 断定、DQN の Actor 1 件・7 断定、LunarLander 5 件・82 断定が通過した。ログは `.scratch/rfd0142/stage2-debug-*.log`。
- ステージ 2 の4環境で、ステージ 1 の保存済み Runner と設定から得た記録を同じ seed と決定論設定で比較した。GridMaze 31,348 件、LunarLander 15,649 件、DropMerge 101,593 件、Atari 77,974 件がすべて一致し、両側に TD 誤差と学習リターンがあった。LunarLander は 39,936 exp step、Train 256 lane、Env の上限 1,000 step、Replay 容量 512,000 を記録から確認した。ログは `.scratch/rfd0142/stage2-equivalence-*.log`、比較 JSON は `.scratch/rfd0142/stage2-runs/`。
- Atari Q*bert の行動1つの構成が終了コード 0 で短い学習を完走した。行動4つの構成も構築・起動を確認した。両方で設定の実効値、ネットワーク図の `input: prev_action`、未使用による警告0件を確かめた。ログは `.scratch/rfd0142/stage2-atari-smoke.log` と `.scratch/rfd0142/stage2-atari-count4-probe.log`。

- ステージ 2 の最初の測定は、既定構成にステージ 1 の exe を指定したため参考値とした。ステージ 2 の exe を使って取り直した結果は、変更前 6,304.38、既定 6,224.37（98.73%）、直前行動4つ 6,077.59（96.40%）exp step/s。直前行動4つで 97% に届かなかった。全9本が終了コード 0、各40件。ログは `.scratch/rfd0142/stage2-final-performance.log`。
- RFD §9 の U4（系列の取り出しの実時間）に従い、ReplayBuffer が現在と n-step 後、判断窓の末尾の基準点をまとめて渡し、列ごとに一度で取り出すよう変更した。Actor では全 lane の同時刻への書き込みに位置の転送を省いた。

- まとめ読みの変更後、`cmake --build --preset x64-Debug --parallel 3` と `cmake --build --preset x64-Release --target AnetRLRunner --parallel 3` が通過。リポジトリ直下から `out/test/Debug/anet-*-test.exe` 全11本を順に実行してすべて終了コード 0。Core は CUDA が利用できるため1件をスキップし、その1件は別プロセスで `CUDA_VISIBLE_DEVICES=-1` を指定して通過した。ログは `.scratch/rfd0142/final-anet-*.log` と `final-cpu-only.log`。追加テストでは判断窓の途中で行動を変更して失敗したため、次の判断まで選択した行動を保持する入力に修正した。
- まとめ読みの変更後、`run-equivalence.ps1` と `compare-stage1.ps1` で4環境計226,564件が再び完全一致した。Atari の直前行動1つの構成も455,936 exp step まで実行し、実効設定、Network 図、未使用警告0件を確認。ログは `.scratch/rfd0142/optimized-runs.log`、`optimized-compare.log`、`optimized-atari.log`。RFD §7 の検索 S1〜S7（旧 Forward、補完処理、積層器と旧設定）はすべて0件。対象の `git diff --check HEAD` も通過した。

- まとめ読み後の `run-performance.ps1` で、変更前・ステージ 2 の既定・ステージ 2 の直前行動4つの順に交互に3巡した。各 Run の中央値は変更前 6,009.08／5,479.96／6,260.21、既定 5,632.64／5,920.79／6,103.84、直前行動4つ 6,052.26／6,111.91／6,177.57 exp step/s。変更前 6,009.08 に対し既定 5,920.79（98.53%）、直前行動4つ 6,111.91（101.71%）で双方が 97% 以上。全9本が終了コード 0、各40件。行動4つは全3本で実効値、図、警告を確認した。`.scratch/rfd0142/optimized-performance.log` と `.scratch/rfd0142/optimized-performance/measurements.json` に記録した。

## 経過と残件

- レビューで指摘された負の基準時刻は相対位置の計算前に拒否する。固定設定キーをマクロで読み、上位エピソード記憶の下限、観測の2範囲の期待値、終端行の info、系列ストアの入力拒否を追加検証した。設定の読み取りと試験コードの修正後に Release Runner と Debug の Core・DQN を再ビルドし、関連する Core 174 件、DQN 25 件が通過。`.scratch/rfd0142/review4-anet-*.log` と `review3-release.log` を参照。設計文書・用語集・wiki は、開始の印を置き場へ渡す処理、束と各部品の役割に合わせた。

- 再開時の差分には、置き場と束の基本 API、`FrameStack` が `PerceptionFromSeries` に範囲を答える口、ReplayBuffer の観測・行動・info と Sample の保存部分、設計文書 155 があった。
- 2026-12-12。開発者から、Run が実行中でも変更を進めてよいとの回答を受けた。出荷設定の編集前に `Get-CimInstance Win32_Process` で `12_batch_run.bat` を確認した。性能試験へ進める状態になった時点で知らせる。
- ステージ 1 の Actor・Learner・可視化を束の経路へ接続した。ReplayBuffer は範囲の指定を受け、過去側の余白に範囲が最も古くまで届く行数を使う。旧 Forward の種類と軸の補完、旧積層器を外した。出荷設定、番号付き bat、固定 17 構成のキーを移した。
- 既存の学習 Run が同じ GPU を使用中だったため性能試験を保留し、開発者からマシンが空いたとの連絡を受けて実施した。ステージ 1 の性能基準は通過した。
- ステージ 2 の `PrevAction`・`Series`・Network 入口と LunarLander の移行を実施した。改善後に4環境の等価性、Atari の1行動構成の学習、性能、Debug 全11実行体の通過を確認した。

## 最終結果

- 2026-12-12。レビューの最後にテストの初期化を指示付きに直し、DQN 25件・435断定が通過した。今回の再開後は Codex、Claude とも3往復で実装計画・実装の両方が OK。最終原文は `.scratch/rfd0142/review-20261212-2149-impl.md` と `review-20261212-2148-impl-claude.md`。Claude API の同一セッションの最終表示額は約8.40 USD。
- 最終 Release で `run-equivalence.ps1`、`compare-stage1.ps1` を再実行し、4環境計226,564件が完全一致した。Atari の直前行動1つも学習と入力の検査を通過。記録は `.scratch/rfd0142/reviewed-runs/`、`reviewed-compare.log`、`reviewed-atari.log`。
- 最終 Release の `run-performance.ps1` は Q*bert 128 lane、20万 exp step の待ちの後に20万 exp step、3構成を交互に3巡。変更前 6,140.71、既定 6,186.71（100.75%）、直前行動4つ 6,102.01（99.37%）exp step/s。全9本が正常終了し各40件、直前行動4つの実効設定・入力・未使用警告の検査も3本とも通過した。記録は `.scratch/rfd0142/reviewed-performance.log` と `reviewed-performance/measurements.json`。関連4課題の判定は残件無し。
