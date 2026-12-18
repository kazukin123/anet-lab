# 上位エピソード記憶で同じ点なら短いエピソードを残す 実装メモ

## 概要

[RFD0218](0218_top_episode_shorter_on_tie_10rfd.md) に従い、上位エピソード記憶が同じ点のエピソードを選ぶ規則と、枠の寿命を追加する。選んだ既定値は「前提」を参照。

## 主な変更

- `TopEpisodeMemory` は、写した部分の報酬の和を有効数字 6 桁に丸めて順位を比べる。正の候補に対して、最小の和、期限、エピソード全体の長さ、採用順で採否と外す枠を決める。全体の和と写した部分の順位差も丸めた和で比べ、記憶の最小・最大の和は丸める前の値を返す。
- `EpisodeCapturingReplayBuffer` は、区切りまでの lane ごとの遷移数と、Replay 本体へ積んだ全 lane の遷移数を `Entry` へ渡す。採否に掛ける長いエピソードの WARN は、Run で最初の 1 回だけ出す。
- DefaultDQNAgent と RainbowAgent が同点時のモードと寿命を読み、無効な値を構築時に拒否する。DQN Learner の採用・入れ替えログに長さと期限の欄を足す。`metrics.scalar.@top_episode` から長さと期限の 6 指標を得られるようにする。
- 設計 216 の日本語版と英語版へ、採用規則、設定、ログ、WARN、指標を反映する。

## テスト

対象は `CreateEpisodeCapturingReplayBuffer` の `Push`、`TopEpisodeMemory` の通知と `GetStats`、エージェント構築時の設定検査、DQN Learner のログとメトリクス。次の順でテストを 1 件ずつ追加し、失敗を確認してから該当する挙動を実装する。

1. 実際の Replay への `Push` から、丸める前の和がわずかに小さいエピソードが `newer` で採用されるところまでを通す。既存の同点採用と、和が異なるときの不採用も検証する。
2. `shorter` の採否と長さの統計を確認する。正でない和、空き、同じ点で長さが異なる場合、長さも等しい場合、異なる点を区別する。
3. `fresh_shorter` の採否と期限の統計を確認する。ちょうど寿命に達する場合、異なる和の期限切れ、同じ和で複数の期限切れ、同じ `Push` の採用順を含める。
4. 複数 lane の `Push` で、全体の長さと時刻、終端と打ち切りでのリセットを確認する。
5. WARN が出る条件と内容を確認する。各ケースの前に通知状態を初期化し、全体と末尾の和の符号、境界の長さ、打ち切りでの上限、同じ Run で 1 回だけ出ることを確かめる。
6. 設定値のエラー、ログの欄順と期限の値、状態メトリクスの出どころを DQN のテストで確認する。

## 検証

```powershell
cmd /s /c 'call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 && cmake --build --preset x64-Debug --target anet-core-base-test anet-algo-dqn-test'
out/test/Debug/anet-core-base-test.exe '[top_episode]'
out/test/Debug/anet-algo-dqn-test.exe '[top_episode]'
out/test/Debug/anet-core-base-test.exe '[replay_buffer],[shipped_config]'
./.venv/Scripts/python.exe src/core/base/testdata/rfd0072/check_default_leaves.py
./.venv/Scripts/python.exe src/core/base/testdata/rfd0072/prepare.py compare
cmd /s /c 'call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 && cmake --build --preset x64-Release --target AnetRLRunner'
./.venv/Scripts/python.exe src/core/base/testdata/rfd0218/acceptance.py
```

- Replay と DQN の関連テストを Debug で実行し、実装レビュー観点の機械検査と自己点検を行う。
- MSVC を初期化して Release の Runner をビルドし、`apps/11_batch_run.bat` のステージ 118 の引数を使って、RFD の受入 10 に従い、一時の Montezuma 試運転を行う。`fresh_shorter`、寿命 2,000,000、学習側の `episodic_life=false` が実効設定に入ることを確認する。メトリクスの保持本数が 1 以上になったら停止し、上限を 4,000,000 exp step とする。採用・入れ替えの全行を学習側の終了ログと照合し、6 指標とその step を調べる。上限まで記憶が空だった場合は seed を変えて 1 回やり直す。
- 設計 216 を日英で読み合わせ、`同点なら古い` と `oldest among ties` が `newer` の説明だけに出ることを確認する。

## 前提

- 実装の判断を要する未決は 0 件。RFD の改訂行で暫定の印が外れている。
- 現行 Atari の終了ログは `game_len`。試運転時点で RFD0220 が先に入っていれば `game_steps` を使う。
- ADR 0101 の Replay の構成と ADR 0102 の関心ごとの設定を使う。用語の定義は設計 216 に置く。
- 同点のモードの既定は `newer`、寿命の既定は 8,000,000 exp step とする。
- 報酬を切る前の値での順位、コピー可能長を超える設定の構築時の扱い、学習への効き目の確認は RFD の範囲外。

## 経過

- 2026-12-05 既定の採否、短さ、寿命、全体の長さと時刻、WARN、設定、DQN のログと指標の順に、各テストが対象機能を入れる前に失敗することを確かめた。ビルド・テストの出力は `.scratch/rfd0218-red-*` と `.scratch/rfd0218-green-*` に保存した。初回のビルドは VS 2026 の標準ライブラリと CMake が記録した VS 2022 コンパイラが混在したため、VS 2022 の開発環境へ切り替えた。
- 2026-12-05 枠の期限切れ数は、格納が成功したときに格納後の記憶から更新する。不採用でも、その時刻で残っている期限切れの枠を数える。
- 2026-12-05 DQN の統合テストを先読みあり・なしで実行した。先読みが動くと `Push` と優先度の合計を読む処理が重なり得るため、合計の前後一致は先読みなしで確かめ、記憶行の優先度更新の適用件数が 0 であることは両方で確かめた。
- 2026-12-05 初回レビューの指摘を受け、汎用 Replay の WARN に受入 9 の欄を置き、DQN の指標との対応は設計 216 に記した。WARN は Fail-Fast の表の「ほかの設定や Run の形との組み合わせで効き目が無くなるか弱まる、書き忘れかもしれない、支えない組み合わせかを部品では判定できない構成」の行に当たる。満杯の採否と期限の統計を更新する箇所に説明を足し、テストの初期化と include の順を規約にそろえた。
- 2026-12-05 試運転と照合のスクリプトを [RFD0218 の受入資材](../../src/core/base/testdata/rfd0218/README.md) へ置き、設計 216 の日英から参照した。

## 検証結果

- Debug の Replay・DQN テストターゲットと Release の Runner をビルドした。出力は `.scratch/rfd0218-debug-final-build.log` と `.scratch/rfd0218-release-runner-build.log`。
- Replay と出荷設定の `[replay_buffer],[shipped_config]` は 143 件・22,384 検査が通った。3 モードの採否、長さと期限の統計、打ち切りの長さ上限、WARN の回数と欄を確かめた。出力は `.scratch/rfd0218-debug-final-core-test.log`。
- DQN の `[top_episode]` は 16 件・380 検査が通った。構築時の設定エラー 7 種を記憶の有効・無効の両方で検証し、統合テストで既定と `fresh_shorter` のログの欄順、期限切れ表示の 0 と 1、状態指標を確かめた。
- `prepare.py compare` は固定の 17 構成・157 検査が通った。`check_default_leaves.py` の指摘は、既に記録されている Metrics Viewer の Python 属性への代入 4 件だった。[issue-20261202-580f5d](../management/issues/issue-20261202-580f5d.md)
- 設計 216 の日英で節と追加した表を読み合わせ、「同点なら古い」「oldest among ties」は `newer` の説明各 1 行だけに現れる。英語版の設定節には、日本語版に先に入っていた設定の説明も反映した。
- 実装レビュー観点の機械検査で差分の空白、改行、UTF-8 BOM を確認した。ヘッダの `using namespace`、本番コードの動的キャスト、TODO、共有契約へのプロジェクト固有語の混入は各 0 件。重複した 2 つの文字列は DQN テストで入力に使う設定キーだった。
- Montezuma の試運転 `data/workspaces/AtariRnd-02/runs/tmp_20261205-181256_rfd0218_s1/` は RFD の受入 6・10 を満たした。実効設定で `fresh_shorter`、寿命 2,000,000、`AtariEnv.episodic_life = false` を確認した。最初の保持本数 1 の record が出た 600,960 exp step に、長さ 3 指標はすべて 4,072、累積・期限の 3 指標はすべて 0 だった。同じ記録を検出して終了を要求し、Runner は終了値 0 で終了した。
- 試運転で採用した 1 本（lane 119、`episode_count=2`）は、採用ログの `episode_length=4072` と学習側の `Game over.` の `game_len=4072` が一致した。打ち切りからの採用と入れ替えはこの Run では 0 本で、該当する場面の規則は Replay と DQN のテストで確認した。引数と照合結果は `.scratch/rfd0218-smoke.log` に保存した。
- 初回レビュー後も Debug の 143 件・16 件、Release ビルドが通った。`src/core/base/testdata/rfd0218/acceptance.py` の `--show-arguments` でステージ 118 の引数を取り出し、`--verify-run` で上記の 6 指標と長さを生データから再確認した。
- 既定の Atari 構成の Breakout で、上位エピソード記憶を有効にし、40,000 exp step を上限に終了させた。実効設定は `newer`、寿命の設定値は 8,000,000。Run のログを `Top episode admitted` と `Top episode replaced` で検索して 87 件、`Top episode memory: episode length` で検索して 0 件だった。Run は `data/workspaces/AtariRnd-02/runs/run_20261205-182817_tmp_0218_default/`。
- 性能の比較測定は RFD の受入に含まれず、今回の試運転は動作の確認に使った。
- 受入スクリプトは上限に自動 pause を使い、Runner のログに到達を残してから通常の終了を要求する。4,000,000 exp step までに正の保持本数が出た場合と、上限まで空であった場合を分け、上限前の途中終了や上限を超えた初回の記録を失敗として扱う。
- 保存済みの 600,960 exp step の Run を再照合し、上限の到達・途中終了・上限後の初採用・書きかけのログを試験入力で判定した。上限経路の試走では、検証時だけ上限を 220,032 exp step に設定し、Runner の自動 pause から終了までと、記憶が空のときの 3 指標を確認した。Run は `data/workspaces/AtariRnd-02/runs/tmp_20261205-183730_rfd0218_s1/`、起動と判定の記録は `.scratch/rfd0218-short-cap.log`。

## レビュー結果

- Codex と Claude は、第 3 往復で実装計画と実装の両方を OK と判定した。既定値の参照と、受入スクリプトの上限前・上限到達・上限後の判定を確認した。原文は `.scratch/rfd0218/review-20261205-1840.md` と `.scratch/rfd0218/review-20261205-1840-claude.md`。Claude API の同一セッションの最終表示額は約 6.01 USD。

## 完了報告

- 上位エピソード記憶の 3 モードと枠の寿命、ログ、6 指標、再実行できる受入手順を実装し、RFD0218 の受入を確認した。
- 今回の実装で決まらなかったことと起票候補はなし。[題材の課題](../management/issues/issue-20261130-eb5240.md) のうち、報酬を切る前の点を使う順位付けは別の対応として残る。学習への効果測定は後続の Atari 実験で扱う。
