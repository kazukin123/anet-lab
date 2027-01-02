# Atari の報酬間隔と RAM メトリクス 実装メモ

設計の正本は [RFD0220](0220_atari_stall_metrics_and_ram_conditions_10rfd.md)。対象課題は [6aec52](../management/issues/issue-20261129-6aec52.md)。比較の基準は `26250cf9177d1adae1130df0ac4071e2c623240b`。

## 概要

Atari の実ゲームごとに、最後に報酬が出た step、その後の長さ、RAM の値や出来事を記録する。基盤側は `EnvSpec` に宣言された要素のラベルを使って、Evaluation Trace の INFO ダンプを展開する。設定、実装、テスト、現行の設計文書を同時に移行する。

## 主な変更

- `AtariEnv` の設定で既存の 8 語に `last_seen`、`stay_steps:N`、`first_seen_steps:N`、`change_count:A:B` を加える。数える語は同じフレームの RAM を比較する条件を持てる。診断は RFD §7.1 の順序、値域、文面に合わせる。
- `Step`、命を失ったあとの NOOP、soft reset の FIRE で `game_score` の加算に渡す報酬と同じ入力を使って `last_reward_steps` を更新する。`since_reward_steps` は `game_steps` との差とする。`stay_steps` は Step の窓を終えた直後に数える。補助 NOOP の前に表示用の値を作り、Step 結果は実ゲームの確定時点の値を所有する。
- `AtariEnv` は番号順の定義を初期化時に並べ、Step 結果に値の連続領域を持たせる。値の番号と位置の対応は共有する。補助データ `ram_metric` は float32 の tensor 1 本とし、ログと共通の判定で表示から省く要素を NaN にする。仕様と補助データは現在のゲームに番号つき定義がある場合だけこの鍵を持つ。
- `anet/rl.hpp` の `EnvSpec` に任意の `aux_spec` を加え、JSON に空の対応も出す。`CheckSameStateActionSpec` の比較対象は観測と行動とする。`anet/gui.hpp` の `TraceDumpFormatter::FormatInfo` と `EvalTracePanel` を Env 仕様の受け渡しに移行し、ラベルを付けて平らに並べた要素を出す。AtariView はラベルを初期化時に覚え、番号順で表示する。
- RFD §7.4 の Montezuma 用 98 定義と 5 本の記録、全 Atari の報酬間隔のグラフ 5 本、Evaluation Trace の既定列と `run.@montezuma_columns` を Atari.txt に入れる。RFD §7.6 の現行のテストと設計文書を移行する。
- 評価列を追加したので、Run ガイド §6.5 の列番号の表も追随させる。

## テスト

AtariEnv は設定から組み立てた Env の Reset、Step、GetSpec、完了ログを確認する。設定の失敗は ROM を読む前の Env 生成経路で確かめる。各項目を 1 ケースずつ RED → GREEN にしてから次へ進む。

1. 設定の `last_seen` が RAM の初期値と更新値を番号つきの Step 結果へ返す経路を通す。
2. `stay_steps`、`first_seen_steps`、`change_count` の順に、Step の窓の途中、窓の終わり、Step 外、ゲーム終了に現れる違いを確かめる。次に `when` の条件と診断を確かめる。既存の `[ram_metric]` の期待値も照合する。
3. 報酬が出ない Step、報酬が出た Step、命だけを失った終端、実ゲームの終わりで `game_steps` と新しい 2 鍵を照合する。
4. ログと補助データの省略規則、番号の順序、1 定義でも番号なしの鍵が未知であること、定義のないゲームを確かめる。`EnvSpec` の JSON と比較も確かめる。
5. `TraceDumpFormatter::FormatInfo` を通してラベルの順、NaN、未定義 tensor、宣言だけある鍵、宣言のない鍵、要素数の不一致、多次元 tensor を確かめる。既存の行動表示と VERBOSE の出力も照合する。

## 検証

性能比較の変更前の exe と設定は基準コミットでそろえる。開発者の指示に従い、ほかの性能測定の終了を移行の条件にせず、元の作業ツリーで実装と検証を行う。

```powershell
cmd /s /c 'call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 && cmake --build --preset x64-Debug --target anet-env-atari-test anet-core-base-test'
ctest --test-dir out/build/x64-Debug -R "anet-(env-atari|core-base)-test" --output-on-failure
git grep --untracked -n "game_len" -- src/env/atari
git grep --untracked -n -E '(^|[^0-9A-Za-z_])game_len([^0-9A-Za-z_]|$)'
git diff --check
```

- Python の `inspect_run_test.py` と Metrics Viewer の `MetricsIngestorIntegrationTest` を実行する。
- RFD §8 の受入 14 に従い、既定の学習つき Montezuma でゲーム完了行、報酬の値、部屋ごとの滞在の合計、グラフを確認する。
- 受入 15 では Tracy が有効な Release build の変更前と変更後を交互に 3 本以上ずつ走らせる。300,000 exp step を超えた Run の `ThreadPoolDiscreteEnv::Step` の時間を Run ごとの中央値にし、各群の中央値の比が 1.03 以下かを照合する。
- 受入 16 では Evaluation Trace の列、AtariView のオーバーレイ、ダブルクリックのダンプを Montezuma と Breakout で調べる。Breakout で報酬が出た行を取り、同じゲームのその後の増加を確認する。

## 前提

- ADR 0104・0105 と用語集の該当項目は RFD 起草時に整備済み。現在のコードでは初期値を hard reset の直後に読み、既存の RAM 8 語はフレームごとに更新する。新しい集計もこの経路を使う。
- 現用の旧名 `game_len` と `game_len_` を `game_steps` と `game_steps_` に移行し、集約値の参照 `mean.game_len` と `max.game_len` も同様に移行する。RFD §2.6 で定めた記録とグラフのタグ名は維持する。
- Montezuma の部屋間移動の定義は RFD §11 の後続事項。一般の `change_count:A:B` は今回実装し、テストで確認する。
- ユーザー判断が必要な未決事項は 0 件。

## 経過

- 既存の性能測定との分離のため別の作業ツリーで始めたが、開発者の指示を受け、作成済みの差分を元の作業ツリーへ移した。
- `last_seen` を指定した Pong の Step 結果のテストは、追加前に未知の畳み方で失敗し、追加後は 2 assertion が通った。

## 検証結果

- `cmake --build --preset x64-Debug --target anet-core-base-test anet-env-atari-test` と `ctest --test-dir out/build/x64-Debug -R '^anet-(env-atari|core-base)-test$' --output-on-failure` が通過。基盤と Atari の 2 件。追加の `[rfd0220]` は基盤 2 ケース、Atari 7 ケースが通過。
- `out/test/Debug/anet-core-base-test.exe '[shipped_config]'` は 8 ケースが通過。`prepare.py compare` は RFD0072 の固定入力 17 構成が通過。基準版と変更後の Montezuma 設定を解決して比較した。変更前 1,683 キー、変更後 1,792 キーで、差のある 141 キーは予定の範囲内だった。
- `check_default_leaves.py` は Atari.txt に指摘なし。今回の差分に含まれない `apps/tools/metrics_viewer.py` の既存の 4 行で終了値 1。
- `python apps/tools/inspect_run_test.py` は 73 件、`mvn -o -f src/apps/metrics-viewer/pom.xml -Dtest=MetricsIngestorIntegrationTest test` は 28 件が通過。
- Atari のソースで `game_len` は 0 件。全体の旧名は RFD §2.6 の保持対象と履歴に限られる。`git diff --check` が通過。
- 変更前後の `cmake --build --preset x64-Release --target AnetRLRunner` が通過。基準版の exe と Atari.txt は性能比較用に保存した。
- 受入 14（既定 Montezuma の学習 Run）。`run_20261205-193147_tmp_rfd0220_smoke` の実効設定で `episodic_life=false` を確認。学習ゲーム 46 行すべてで、部屋ごとの滞在の和と報酬の 2 鍵の和がそれぞれ `game_steps` と一致した。完了ログと `42_env/25_since_reward_steps_mean` の出力を確認した。
- 受入 16（評価画面）の Montezuma。`run_20261205-193346_tmp_rfd0220_gui_mz` で `since_reward_steps`・`room`・`x` の列を確認。step 1 の `room=1`、`x=80` を読み、続く step で `x=84`、`88` に変わることを確認した。オーバーレイは番号順で、0 の回数と未到達を省いた。step 1 のダブルクリックで `step_result.aux.ram_metric.room_last=1` が出て、形だけの項目が無いことをログで確認した。
- 受入 16（評価画面）の Breakout。既定の `run_20261205-193540_atari_breakout` で `since_reward_steps` の列と、`room`・`x` の列が無いことを確認した。step 548 の報酬は 1、`since_reward_steps` は 0。step 549 からゲーム終了の step 597 まで報酬は 0 で、`since_reward_steps` は 1 から 49 まで 1 ずつ増えた。起点と終点を INFO ダンプでも確認した。
- 受入 15（Step 性能）の初回は、各 Run を 128 lane、終了条件 300,001 exp step で実行し、終了ログと 2,344 回の区間を照合した。300,032 exp step に相当する。周期メトリクスの最後の記録は 299,776。変更前 3 本の中央値は 13.626、14.402、15.835 ms、変更後は 12.284、13.412、14.015 ms。群の比は約 0.9313。Find zone で最初の変更前 Run が 2,344 件・13.63 ms と出ることを確かめ、全 6 本は同じ範囲の CSV を同じ中央値の規則で集計した。採取の標準出力と進捗は `.scratch/rfd0220/performance-*.log`、Run ログ、Tracy の生データ、CSV、集計値は各測定ディレクトリに保存した。
- 受入 15（Step 性能）の最終版は、変更前後を交互に 3 本ずつ採取した。各 Run は 128 lane、300,032 exp step、Tracy の `ThreadPoolDiscreteEnv::Step` は 2,344 件。変更前の RAM 定義は 37 本、変更後は 135 本。

  | 群 | 1 回目 | 2 回目 | 3 回目 | 群の中央値 |
  | --- | ---: | ---: | ---: | ---: |
  | 変更前 | 13.616 ms | 13.819 ms | 13.763 ms | 13.763 ms |
  | 変更後 | 12.746 ms | 12.539 ms | 12.959 ms | 12.746 ms |

  比は 0.9261（7.4% 短縮）で、上限の 1.03 を満たした。Run ログ、Tracy の生データと CSV は `.scratch/rfd0220/performance-final/`、採取ログと集計は `.scratch/rfd0220/performance-final.log` と `.scratch/rfd0220/performance-final/result.json`。

## レビュー対応

- 第 1 往復は Codex・Claude とも計画が OK、実装が差し戻し。初期値から減る `last_seen`、窓の途中と補助 NOOP、条件つきの減少、Pong の Step をまたぐ方向つき遷移、通常終端と打ち切りの報酬間隔、ダンプの従来出力を確かめるテストを補った。
- Asterix の補助 NOOP を再現した。公開 Step 結果で、補助 NOOP で初めて現れた値の到達時点、条件つきの減少、滞在を確認した。表示用の補助データの値は NOOP 前のフレームを指す。Breakout は既存の実 ROM テストで得点を設定し、soft reset の FIRE 系列で生報酬が 42 入るとき、直前の Step 番号が記録されることを確認した。
- 受入 8（報酬間隔）で、補助 NOOP の生報酬が 0 でない実 ROM の場面は未確認。25 ゲームの 1 フレームずつの試行で、Step の報酬が 0、命だけを失った直後の NOOP の報酬が非ゼロになる組を見つけられなかった。Asterix では補助 NOOP が実ゲームを終え、その確定値と生報酬 0 の場合を確認した。非ゼロの場合は通常の Step と FIRE でテストした `AddGameReward` に同じ入力を渡すことをコードで確認した。
- 現行の設計220、Run ガイド、Atari.txt の説明を実際の値と表示に合わせた。条件判定の関数名を問いの形に揃え、JSON のキーとテストの識別子を定数化した。学習と評価の `TrainEvent` は `trainer.cpp` のすべての生成箇所で `env_` を渡すことを確認した。
- 修正後の Debug と Release ビルドが通過。Atari の関連 11 ケース・908 assertion と基盤の追加 2 ケース・17 assertion を再実行して通過した。ログは `.scratch/rfd0220/debug-build-review1.log`、`.scratch/rfd0220/release-build-review1.log`、`.scratch/rfd0220/atari-review1-test.log`、`.scratch/rfd0220/core-review1-test.log`。
- 第 2 往復は両方とも計画が OK。実装は Claude が OK、Codex が新規 Breakout テストの得点キーの直書き 2 箇所を指摘した。テスト内の定数を共有し、第 3 往復は両方とも計画・実装が OK。
- 最終の Debug ビルドと実 ROM を使う Atari 11 ケース・908 assertion が通過した。ログは `.scratch/rfd0220/debug-build-final.log` と `.scratch/rfd0220/atari-final-test.log`。

## 完了報告

- 実施内容。Atari のゲーム単位の報酬間隔、条件つき RAM メトリクス、Montezuma の追加 98 定義と、評価画面でのラベルつきのダンプを実装した。最終版の Step 性能と学習・評価画面は上の検証結果のとおり。
- 変更ファイル。Atari の Env・View・テストと設定、基盤の Env 仕様・GUI ダンプとテスト、Runner の評価パネル、Python と Metrics Viewer の既存検証、現行の設計・Run ガイド、課題と派生一覧。
- レビュー結果。3 往復で Codex・Claude とも計画・実装が OK。最終原文は `.scratch/rfd0220/review-20261205-2004.md` と `.scratch/rfd0220/review-20261205-2004-claude.md`。Claude の API セッションの最終表示は概算 4.84 USD。AtariView に Env が届かない懸念は、学習・評価とも生成経路で Env を渡すことを確かめた。
- 決まらなかったこと。なし。部屋間移動の定義は RFD §11 の後続事項。補助 NOOP の非ゼロ報酬を実 ROM で確認できなかった範囲と理由は「レビュー対応」に記録した。
- 判断してほしいこと。なし。
- 次にできること。部屋番号が変わるフレームの値を観測し、RFD §11 の条件を満たすときに部屋間移動の定義を追加できる。
