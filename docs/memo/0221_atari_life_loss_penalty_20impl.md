# Env の出来事ごとの報酬と Atari の Life 報酬 実装メモ

## 概要

[RFD0221](0221_atari_life_loss_penalty_10rfd.md) の確定事項に従い、Atari の学習用・評価用 Env に Life を失った step の報酬を加える。既定は clip、追加報酬は両モードとも 0 とする。DropMerge と GridMaze の出来事別報酬を同じ名前空間へ移す。

## 主な変更

- AtariEnvConfig は reward.mode と両モードの life_loss を ROM を開く前に読み、選択外の値も検査する。Step は frame skip 直後、補助 NOOP の前の残機と game over で減りを数える。game over では減る前の残機が 1 の場合に限る。終端判定と生スコア集計は従来の条件を使う。
- AtariStepResult とゲーム完了ログに life_loss_count を渡す。ゲーム単位の数として途中・終了は回数、Life だけの終端は NaN を返し、ALE が新しいゲームを始めるたびに 0 へ戻す。hard reset と、soft reset の FIRE 中にゲームが終わって再開する場合が該当する。§7.5 のグラフ 8 本、記録 5 本を設定する。Evaluation Trace の Life 回数と直近の報酬からの step 数は任意表示とする。
- 旧 → 新の一覧（同じ Env・プロファイルの配下）。Atari の reward_clip=true/false → reward.mode=clip/raw。DropMerge の time_penalty → reward.no_drop、noop_penalty → reward.noop、game_over_penalty → reward.game_over、no_drop_timeout_gameover_penalty → reward.no_drop_timeout。GridMaze の reward_goal → reward.goal、reward_hole → reward.hole、reward_wall → reward.wall、reward_step → reward.step。テストタグは `[noop_penalty]` → `[reward_noop]`。別名は設けない。既存の計算と値を維持する。
- §9.1 のテスト、bat（CP932/CRLF）、検証資材、利用ガイド 020、設計 120・220、用語集、命名規約を更新する。
- Atari の設定は `RewardConfig` にまとめ、`Mode` で選択したモード、`EventValues` で各モードの値を保持する。どちらの値も起動時に検査し、Step では読み直さない。

## テスト

### Public interface / surface

- AtariEnvFactory・DropMergeEnvFactory・GridMazeEnvFactory の `ValidateConfig` を通して、評価側の上書きと新しい設定キーの検査を確かめる。Atari の設定検査に ROM は要らない。
- 学習と評価の `AtariEnv::Step` の戻り値で報酬・観測・終端を、`GetScalar` で `life_loss_count`・`lives`・`game_score` を比べる。
- 受入15で Step が使う判定そのものを ROM なしで呼べるよう、環境のヘッダに `HasLostLife` を宣言する。受入4は Step と同じ `RewardConfig::Apply` で、clip の上下限を含む式を直接確かめる。

### 優先 behavior

Breakout の各 Life に設定した報酬が一度だけ加わり、ゲーム開始時に回数が 0 へ戻る。生スコアと終端は同じ行動列の対照群と一致する。DropMerge・GridMaze の有限な報酬は移行前と同じ値を返す。

### TDD 順序

- 最初に Breakout の同一 seed・行動列を raw の 0 と −10 で 1 ゲーム流し、Step の返す報酬の差と開始残機 5 を照合する。失敗を確認してから最小実装を行う。
- 同じ経路の観測・終端・生スコア・step 数（受入 2）、clip の対照と飽和（受入 3・4）、Life 終端と学習・評価（受入 5）、Pong（受入 6）、ゲーム回数とログ（受入 7）、両モードの値域・既定（受入 8・9）、ROM に依存しない判定 9 組（受入 15）を各挙動ごとに RED → GREEN の順で進める。
- DropMerge と GridMaze の新しい名前で有限値を読むこと、非有限値は使われない場合もキー名・指定値付きで拒否することを確認する（受入 10・14）。

## 検証

- リポジトリルートで MSVC の環境を初期化して Debug を構成・ビルドする。
```powershell
cmd /s /c 'call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 && cmake --build --preset x64-Debug'
```
- 3 Env のテストを実行し、ROM のスキップは区別する。受入 11 は開始コミットの設定と変更後の設定を [rfd0093-config-snapshot] で 7 環境分採取し、§10 の追加・移動・値・順を照合する。受入 12 は §9.2 の検索 3 本と除外表で確認する。
- 受入 13 は §10 の raw/−10 で短い Run を流し、学習・eval・greedy の実効設定、指定 5 系列の有限値、ゲーム記録、ログを確認する。Evaluation Trace の既定列は受入 11 の設定比較で確かめる。

- 3 環境は `out/test/Debug/anet-env-atari-test.exe`・`out/test/Debug/anet-env-dropmerge-test.exe`・`out/test/Debug/anet-env-gridmaze-test.exe` を実行する。出荷設定は `out/test/Debug/anet-core-base-test.exe [shipped_config]`。
- [設定比較と Run の実行手順](../../src/core/base/testdata/rfd0221/README.md) に、設定採取に使う環境変数、7 環境の比較コマンド、既定の Run の起動と検査、画面の確認箇所をまとめた。

## 前提

- Atari の既定は `reward.mode=clip`、`reward.raw.life_loss=0`、`reward.clip.life_loss=0`。
- 設定採取の基準は着手時点の `eca9ed68`。レビューの比較基準は RFD 確定版を含む `691748de`。この間の `apps/runner/config` の差は 0 ファイル。開発者の指定により C:/dev/anet-lab で実装する。適用直前に旧バッチの有無を確認する。既存の設定差分を識別するため、開始コミットに加えて着手時の作業ツリーの設定も採取する。§9.2 の履歴資料と英訳は移行検索の除外表による。
- 学習効果の比較・性能測定は今回の受入の範囲外。課題は 0cb166（Atari の Life 報酬）と 5a4551（DropMerge・GridMaze の報酬設定移行）。

## 検証結果（2026-12-11）

- §9.3 はメイン機で、当初動いていた 11 番のバッチの終了後、設定と bat を反映する直前にも旧バッチ・Runner が動いていないことを確認した。

- Debug は上の MSVC 初期化から `cmake --build --preset x64-Debug --parallel 4 --target anet-env-atari-test anet-env-dropmerge-test anet-env-gridmaze-test AnetRLRunner` でビルドした。リポジトリルートで `out/test/Debug/anet-env-atari-test.exe`、同ディレクトリの `anet-env-dropmerge-test.exe` と `anet-env-gridmaze-test.exe` を引数なしで実行。Atari 69 件（80,751 assertion）、DropMerge 36 件（4,075）、GridMaze 13 件（2,251）がすべて通った。ROM のスキップは 0 件。初回に Breakout の差が 0（期待 −10）、回数キーが欠落、両 Env の新しいキーが未読となる失敗を確認した。ログは `.scratch/rfd0221/` の `red-*.log`、`review-atari.log`、`review-dropmerge.log`、`review-gridmaze.log`。
- 受入 1〜10・14・15 は上記 3 Env テストによる。Breakout は Life を 5 回失い、最後を含む。life 終端を使う構成では soft reset 4 回。Pong は 0 回。実 ROM と、ROM を使わない境界値テストを併用した。
- 受入 11 は `ANET_RFD0093_CONFIG_ROOT` と `ANET_RFD0093_OUTPUT` を切り替え `out/test/Debug/anet-core-base-test.exe [rfd0093-config-snapshot]` で各 7 環境を採取した。開始コミットの設定に今回の設定移行だけを施した写しを使う比較は 7/7 で規定外の差 0。着手時の作業ツリーと変更後の実ファイルの比較も 7/7 で規定外の差 0。開始コミットと変更後の実ファイルを直接比べると、着手前からの設定変更が 96 キー残る（Atari 58、DropMerge 18、GridMaze 8、LunarLander・CartPole 各 6）。各比較の JSON は `.scratch/rfd0221/{baseline-json,projected-json,working-before-json,after-json}` に保存した。再実行用の比較は `src/core/base/testdata/rfd0221/compare_config.py`。
- 受入 12 は RFD §9.2 の 3 通りを追跡ファイルに当て、指定の除外後それぞれ 0 行。bat 3 本は CP932 と CRLF。出荷設定検査 `out/test/Debug/anet-core-base-test.exe [shipped_config]` は最新版をビルドして 9 件・1,084 assertion 通過。別の監査 `src/core/base/testdata/rfd0072/check_default_leaves.py` は 4 件を報告した。開始コミットのソースでも同じ 4 件で、いずれも `apps/tools/metrics_viewer.py` の UI 属性（217〜219・222 行）。
- 受入 13 の短縮構成は `.scratch/rfd0221/smoke.py --run` が既定の Run チェーンの末尾に短時間用プロファイルを追加して Debug Runner を実行した。検証用に学習 8 lane、replay 16,384、warmup 1,024、評価 1 ゲーム、上限 8,192 exp step とした。出力は `.scratch/rfd0221/runs/run_20261211-115855_tmp_rfd0221/`。実効設定 3 ファイルはすべて raw / −10。指定の有限点は学習 2 系列各 38、eval 2 系列各 1、greedy 1 系列 1。ゲーム記録の定義に回数があり、学習の完了ログに `since_reward_steps` の直後に `life_loss_count=5` がある。ERROR と reward の未読 WARN は 0。8 lane に関する空間探索の WARN が 1 件。Runner の Evaluation Trace で列名を確認して [列見出しの画面](../../.scratch/rfd0221/evaluation-trace.jpg) を保存した。開発者の目視は次の既定構成で行った。
- 既定構成での受入 13 は `run_20261211-121614_tmp_rfd0221_default`。Release・学習128環境、学習・評価条件は Atari の既定のまま、12:16 に開始した。学習のゲーム終了と最初の eval（10 ゲーム）、greedy（100 ゲーム）の完了を確認した。greedy は経験 10,300,288・学習 39,453 ステップで開始し、12:52 に完了した。13:01 に実行中の評価の終了を待って Runner が正常終了した（終了コード 0）。`check_run.py` は受入 13(a)〜(d) を通過。実効設定 3 本とも raw / −10、有限点は学習 2 系列各 13,012、eval 2 系列各 31、greedy 1 系列 1。ゲーム記録の定義、完了ログ、ERROR と未読の報酬 WARN が 0 件であることも確認した。既定列の変更前に、受入用 Run の [Evaluation Trace の列見出し](../../.scratch/rfd0221/default-evaluation-trace.jpg) を記録した。2026-12-11 に開発者が画面で `lives` と `since_reward_steps` の間に `life_loss_count` があることを確認し、受入 13(e) を完了した。
- 第1回レビューは Codex・Claude とも差し戻し。FIRE が soft reset 中に次のゲームを始めた場合に回数が残る不具合を、実 ROM で再現した（`.scratch/rfd0221/red-fire.log`）。初期化を ALE のゲーム開始処理へ移し、通常の soft reset で保持し、再スタート時に 0 へ戻ることを確認した。空文字を含む不正値の診断、テストの識別子、判定名、コメント、再実行手順と計画も修正した。
- 第2回レビューを受け、各環境の設定 JSON の欠落・破損時も残りを比較するようにし、学習ゲームがフレーム上限で終わった場合も完了として検査するよう修正した。欠落・不正 JSON を含む比較と、打ち切りログ、未読の報酬警告を使って両方の終了コードを検証した。
- 第3回レビューは両者とも計画 OK。実装の指摘は比較する前後の JSON がともに空のオブジェクトの場合に一致と表示する点。比較不能として非ゼロで終えるよう修正した。7 環境のうち CartPole の両側だけを空にした場合は終了値 1、実データ同士の比較は 7/7・終了値 0。
- 別件の候補として、soft reset の FIRE 中に次のゲームが始まると、従来の生スコア・ゲームの長さが前のゲームから続き、前ゲームの完了記録も欠ける。既存集計の変更は本 RFD の対象外である。

## レビュー結果

第4回は Codex・Claude がともに実装計画と実装を OK とした。[Codex の原文](../../.scratch/rfd0221/review-20261211-130341-codex.md)・[Claude の原文](../../.scratch/rfd0221/review-20261211-130341-claude.md)。Claude は同一の Opus 5.5 セッションを再開し、各回の API 費用表示は順に 2.5530・4.7318・6.7391・6.9604 USD（概算）だった。

受入 13(e) の開発者確認を受け、Atari の Life 報酬と DropMerge・GridMaze の報酬設定移行の両課題を残件無しと判定した。

2026-12-11、画面受入後の開発者指定で `life_loss_count` と `since_reward_steps` を Evaluation Trace の既定列から外した。変更直前・直後の実効設定を 7 環境で比較し、差は Atari の列 315・320 の削除だけだった。5 本のゲーム記録に両方の値が残ることを確認した。受入 11 の設定比較は全 7 環境、出荷設定テストは 9 件（1,084 assertion）が通った。
