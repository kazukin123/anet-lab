# Q から独立した状態価値の実装メモ

## 概要

[RFD0235](0235_state_value_network_10rfd.md) の §3〜5 を DefaultDQNAgent に実装する。[課題 51b760](../management/issues/issue-20261226-51b760.md) の対象は、実際の外的報酬を教師とする状態価値 V の学習と推論。行動、TD 目標、優先度は Q のまま。既定では V を作らない。

## 主な変更

- 診断を先に移行する。Q 由来の診断 `state_value` → `q_state_value`、`extrinsic_state_value` → `extrinsic_q_state_value`、`intrinsic_state_value` → `intrinsic_q_state_value`、`actor_state_value` → `actor_q_state_value`、`bootstrap_state_value` → `bootstrap_q_state_value`、ActorStateValue → ActorQStateValue、IntrinsicStateValue → IntrinsicQStateValue、ExtrinsicStateValue → ExtrinsicQStateValue、Trace 410 の V_s → V_q、kStepStateValueKey → kStepQStateValueKey、IntrinsicStepDiagnosticsValues → StepDiagnosticsValues。DQN の Actor・Assembler・Math とテスト、common.txt・Atari.txt、config_test を同時に移す。
- core の ReplayBufferConfig.episode_discounted_return → episode_discounted_returns。RFD §9.3 の名前を使い、enabled → 一覧の有無、component → reward_column と gamma_component に分ける。Storage で追加列を保持し、lane の終端と上書きで欄ごとに値と印を更新。Push の列数、鍵の重複、lane 差し替えを検査する。窓と上位記憶へは成分だけを渡す。SAIL の鍵と値は維持。PPO の ComputeExplainedVariance は core の advantage へ移し、選択行で計算可能にする。
- dqn_config・DefaultDQNAgentConfig と agent.txt・nn.txt に §4.1 の既定と §4.3 の検査を追加。StateValueHead と Factory、StateValueNetworkDefinition、NetworkModel で専用 seed による online のみの V を作る。図・形・パラメータ数を出す。必要な入力だけを解決し、読み取りロック下の state-value-net.forward で評価する。
- Agent はスケール前の外的報酬を末尾に追加。Learner は本体の既知行だけを教師とし、既存 forward の特徴から重み付き二乗誤差を計算する。stop は切り離し、merge は Q 側へ足す。全勾配を検査後、別々にクリップし optimizer を進める。6 指標は metrics_scalar.txt の任意の連鎖に置く。
- V があるときだけ新しい書式名でモデルと optimizer を保存。読み出しは §4.7 の組み合わせを照合し、今の設定を適用。Actor の入力を専用の口で渡し、StateValueStepDiagnosticsProvider が要求時だけ online の Q と V を同期して Trace を作る。HeatMapPanel の選択肢と組み合わせを検査する。
- 日本語設計 010・020・140・150・160・200・214 と RFD0194 の期待一覧を §5 の範囲で更新。旧名の検査は §6 の 3 検索と現用範囲の固定文字列検索で行い、同名の別用途、過去の記録、後続の英訳・wiki 取り込みを区別する。

## テスト

1. 出荷設定の Trace 410 を解決し Q の診断名と見出しを読むテストから始める。既存の診断値と Head 別の鍵を確認する（受入20）。
2. Replay の Push → Sample で列と n-step、lane・上書き、打ち切り、拒否条件、窓、上位記憶を順に検証する（受入1〜6・21）。説明分散は PPO の期待値を保ちマスクを試す（受入22）。
3. 設定の拒否と既定、Agent 構築からの推論、報酬の受け渡し、損失・少数行・6 指標を順に確認する（受入14・15・17・25・7・8・23）。
4. Learner 更新で Q と抽選の同一性、merge の勾配、専用の学習率とクリップ、3 状態の学習、保存再開を確かめる（受入6・9〜13）。Trace 同期と HeatMap・画像を通す（受入18・19）。無効時は実行体間でも比べる（受入16）。

各項目内でも外から確認できる挙動を 1 つずつ選び、テスト 1 件の失敗を確認してから最小限の変更で通す。整理は通過後に行い再検査する。数値条件は §6 に従う。

## 検証

```powershell
cmd /s /c 'call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 && cmake --build --preset x64-Debug'
cmd /s /c 'call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 && cmake --build --preset x64-Debug --target AnetRLRunner-gui-test'
out/test/Debug/anet-core-base-test.exe
out/test/Debug/anet-algo-dqn-test.exe
out/test/Debug/anet-algo-ppo-test.exe
.venv/Scripts/python.exe src/core/base/testdata/rfd0194/audit_config_messages.py --expected src/core/base/testdata/rfd0194/expected.jsonl
git diff --check
```

実装前に Debug の実行体を保存。RFD0103 の 6 構成を §6 の短縮条件で前後比較する。代表構成の実効設定と比較結果を先に確かめ、性能・資源を除く全 scalar を照合する。画面でも選択肢と出力を確認する。設定診断は前後の unexpected・missing を行単位で比較する。標準出力とエラーは `.scratch/rfd0235/` に保存し、完了時に終了値・件数・失敗箇所を確認。進捗が止まったときはログの更新と CPU 時間を合わせて見る。

### 検証記録

以下、日付は 2026-12-26、ログは `.scratch/rfd0235/`。Debug のビルドコマンドは上記の MSVC 初期化つきで、並列数 2 と該当の target を指定した。稼働中の他の処理は停止しなかった。

- ビルドは Runner・GUI テスト・Core・DQN・PPO の 5 対象で成功（all-build.log）。3 状態の学習を含む DQN の `[rfd0235]` は dqn-first.log で 8 件 3623 検査成功。追加したテストでは通常終端と打ち切りを同時に立てたため通常終端が優先され、v2.log は 16 件中 1 件失敗。打ち切りだけで試して SAIL と V の独立を確認。v3.log は 17 件中、新しい履歴検査のみ失敗。Actor が保持した前の行動番号を入力層の one-hot と比較していた。番号と変換後の値を別に検査するよう直した。
- GUI のテスト起動時に画像処理を二重に初期化していたため、Runner を起動するテストの一覧に登録し、再ビルド成功（gui-build.log）。`apps/runner/bin/Debug/AnetRLRunner-gui-test.exe "[rfd0235],[rfd0235_dialog]" --out .scratch/rfd0235/dialog-catch.log` は 2 件 20 検査成功。実際の wxDialog のキャプチャ（%TEMP%/anet-rfd0110-54308/state_value.png）で state-value-net、forward、state_value を確認。
- 他の Run と GPU を取り合わないよう CPU テストでは子プロセスの CUDA_VISIBLE_DEVICES=-1、OMP_NUM_THREADS=1、MKL_NUM_THREADS=1 を指定した。上の Core は 790 件 110426 検査成功・29 件スキップ（core-cpu.log）、PPO は 25 件 1025 検査成功・16 件スキップ（ppo-cpu.log）。スキップは成功数に含めない。
- 設定の `.venv/Scripts/python.exe src/core/base/testdata/rfd0072/prepare.py prepare` と同じスクリプトの `compare` は 17 入力・157 検査成功（prepare.log、compare-config.log）。同ディレクトリの `check_default_leaves.py` は終了値 1。今回触っていない apps/tools/metrics_viewer.py の 217・218・219・222 行の 4 件だけを検出（leaves.log）。実効設定は上記 Core の `[rfd0093-config-snapshot]` を実装後にも実施し、7 構成の 15 検査成功（config-after.log、resolved-after）。変更は V の設定と診断名・見出しの移行。
- 設定診断の期待一覧は手で修正。RFD0194 §8.1 の R2（設定外の値）・§8.7 に当たるのは default_dqn_agent.cpp の Actor が必要な診断の鍵 key と、dqn_network_model.cpp の state_value.{} のパラメータ名・形。replay_buffer_impl.cpp の旧 component・enabled の 2 文を、欄の key・reward_column・gamma_component の 3 文に置換。これらは Agent が組み立てる Replay の引数で、出荷設定に同名のキーは無い。上記 audit_config_messages.py は前後とも終了値 1、既存の差異 66 組。audit-before.log と audit-after.log の SHA256 はともに 1206E7BD9A47C0667DB53511155BDEA0239C871459BF0C4F7817C96B6EB9A811。RFD0235 §6 の git grep 1・3 は 0 件、2 は除外対象の src/core/base/testdata/rfd0094/compare_configs.py:13 のみ。

### 再検査

- DQN 全体の実行中は通常の exe が使用中のため、ビルド済みの同じオブジェクトを Ninja で .scratch/rfd0235/test235.exe にリンクし、`[rfd0235]` を指定した（MSVC 初期化後に `.venv/Scripts/python.exe .scratch/rfd0235/verify_dqn.py`）。v4.log では V の設定を一切書かない構成の Actor の指定まで欠けていた。Actor を同じにした v5.log では、旧形式に使わない Network 設定を含めたため 117 バイトずれた。保存時だけ無効な V の設定を除き、Runner と GUI テストを再ビルドしたうえで v6.log で双方 42370 バイト、18 件 8670 検査すべて成功。旧形式の復元・警告 1 回、1 更新の続き、学習率の変更、非有限勾配時の停止、教師の無い更新、履歴・前の行動、同期も含む。
- CUDA が使える条件で上の通常テストを再実行。PPO は全 41 件 1571 検査、Core は 818 件 112355 検査成功。CUDA が無い場合の 1 件だけスキップ（init_test.cpp:241、CPU では実施。regression.log、algo-ppo-full.log、core-base-full.log）。DQN の CPU 全体は v3 時点で 466 件成功・9 件スキップ・前述の行動番号の検査だけが失敗した（dqn-cpu.log）。保存修正後の通常テストを再ビルドし、`.venv/Scripts/python.exe .scratch/rfd0235/suites.py algo-dqn` は 477 件・213604 検査すべて成功（終了値 0、dqn-final-build.log、algo-dqn-full.log）。同じく保存修正後の `.venv/Scripts/python.exe .scratch/rfd0235/compare.py after final GridMaze LunarLander Atari DropMerge` と同スクリプトの `compare final bb` はともに終了値 0。GridMaze 27818、LunarLander 24688、Atari 23339、DropMerge 30869、skip 有効の GridMaze 38917・LunarLander 34791 がそれぞれ全点一致（aa-final.log、comparison-final.log）。いずれも初回レビューの指摘に対応する前の結果。

### 初回レビューへの対応と負荷の見積もり

- Codex は計画・実装、Claude は実装を差し戻した（review-20261226-1339.md、review-20261226-1332-claude.md）。受入の検査不足、同名の観測と分岐、非整数の定数列の説明分散、構築時の拒否順、同期、設計文書と検証記録、名前・区切り・コメントを見直す。英語版 010・020・140・150・160・200・214 と wiki の 317・318・324 本文は RFD §5 が後続の英訳・取り込みに指定した範囲。項番 71 の検索には含め、今回は現用の日本語版と実装・設定を判定対象とする。英語版の旧 Head 別の鍵をそのまま使うと読み出せない。課題一覧だけは自動生成対象。追加の旧名 2 語も src・apps・設計・wiki のトピック別まとめ・CONTEXT で検索し該当なし。
- CPU への読み戻しは Learner の勾配計算、検査、クリップ、更新を追跡。初回の対処では CUDA の非同期検査を使ったが、異常が後続の同期で表面化するため、2 回目のレビュー後に更新前の同期検査に改めた（経過を参照）。指標は別に、要求された更新だけ 6 本まとめて初回に 1 回。Trace は列を選んだ step だけ全 lane を 1 回にまとめ、ロックを解いてから CPU に移す。lane 内は CPU の値を読む。
- `.venv/Scripts/python.exe .scratch/rfd0235/copytime.py`（copytime.log、終了値 0）で同じ CUDA ランタイムの同期転送を 10 回予熱後 1000 回測定。中央値で指標は 1 更新 × 24 byte 1 回 × 6.4 µs、Trace は 8 lane の 1 step × 32 byte 1 回 × 6.4 µs。Replay の追加欄はサンプル 16 行の取得ごとに値 64 byte と印 16 byte を CPU から転送し、同期込み 5.9 + 5.7 ≈ 12 µs。いずれも CUDA 呼び出しの概算で、先行処理の完了待ちとテンソル確保は別。CPU 同士では転送なし。
- 写しの無い Trace は選択時に毎 step 読み取りロック 1 回。競合なしなら待ち 0。競合時には更新の残り時間を待つ。例えば比較の GridMaze（約 94 秒、1088 step）で 1 step の全処理を 1 更新分と見積もると 1 回約 86 ms。毎 step 競合し残り半分なら 1 回約 43 ms × 1088 回で約 47 秒相当。待ちの実測や上限ではなく、混雑時の規模をみるための仮定。写しのある構成は同期時の値を使い、推論のたびに共有ロックを取らない。
- 名前は PPO の NetworkModel::MakeInputSpecs と同じく入力の組み立てに Make、NetworkBuilder::BuildNetwork と同じく構築に Build、既存の Actor::Sync と同じく写しの同期に Sync、NetworkModel::GetOnlineNetwork と同じく保持値の参照に Get を使用。Head の生成は Factory、診断の提供は Provider。Fail-Fast 表では V の無い保存からの初期化が 447 行の WARN、設定による optimizer の置換と休止列が 442 行の INFO、形と本数の案内は 449 行の INFO。比較の GridMaze 両構成は WARN なし。他 4 構成は 8 lane での既存の spatial exploration の警告だけで、新しい WARN は 0 件。

### 初回レビュー後の再検査

- `variance-red.log` で同じ 0.9f が 3 行のときの失敗を確認。選択行の基準を先に引き、全行のときも最小と最大を比較。公開特徴の依存を調べるときは観測を同名の分岐より先に解決し、出力取得は分岐を優先。離散観測を直接公開したときも入力層を通す。Head の形の検査より先に Noisy 層を拒否するため、HeadFactory に既定で許可する問い合わせを追加。設定を無効にした場合の構文・空値、Noisy と出力欠落の同時違反、履歴を平坦化しない場合も検査した。
- 前記の MSVC 環境で `cmake --build --preset x64-Debug --parallel 2 --target anet-algo-dqn-test anet-core-base-test anet-algo-ppo-test AnetRLRunner-gui-test -- -k 0`。r1-build.log は比較中の Runner のリンクが失敗し、テストに改名前の関数呼び出しが 2 か所残っていた。比較終了を待ち、呼び出しを修正して r2-build.log で成功。後述のテスト修正後、同じ指定で target を DQN、Core に絞り再ビルド成功（r3-build.log、r3-core-build.log）。
- `out/test/Debug/anet-algo-dqn-test.exe "[rfd0235]"` は r2-dqn.log で 23 件中 1 件失敗。動的スケーラの保存名を定数スケーラの第1版と仮定していたため、既存の書式規約に合わせて分けた。V 設定なしと明示的な無効で書式・バイト数を直接比較する条件は維持した。再実行は 23 件 9807 検査成功（r3-dqn.log）。学習率 0 の両方向、V だけをクリップするときの Q の対照、RND・動的スケーラと skip の有無、online と target を違えた直接推論、同名分岐と直接公開した離散値の組、Head 分解、Trace の 2 回目の入力と値、無効時の空欄・INFO 回数、未知キーも検査。
- 無効時は構築に渡す V 定義が無く、Network と optimizer は増えない。Learner の対照で標本の V の鍵が無く、成分数と n-step の値が同じことを検査。Agent の内部の Replay は非公開なので、実 Agent の 2 step（1.5、3、γ 0.5）の教師平均 3 × 倍率、既知率、無効時の 6 本の NaN と SAIL の 3 指標の比較に、Replay の公開 API での欄の直接比較を組み合わせた。SAIL 項は報酬を 0.1 倍にした同じ行で V 欄の追加前後の値と印を比較し、V の収益の 0.1 倍とも照合。アプリ側の倍率 1 と 0.25 は収益を取り出した後にだけ掛ける。
- `out/test/Debug/anet-core-base-test.exe "[shipped_config]"` は 10 件 1052 検査成功（r2-shipped-core.log）。欄の比較を追加後の `out/test/Debug/anet-core-base-test.exe "[rfd0235],[shipped_config],[advantage]"` は 20 件 1303 検査成功（r3-core.log）。`apps/runner/bin/Debug/AnetRLRunner-gui-test.exe "[rfd0235],[rfd0235_dialog],[rfd0235_shipped]" --out .scratch/rfd0235/r2-gui-catch.log` は 3 件 68 検査成功。いずれも終了値 0。
- `.venv/Scripts/python.exe .scratch/rfd0235/suites.py algo-ppo core-base`（r2-regression.log）は終了値 1。Core は 818 件 112361 検査成功・CPU 専用 1 件スキップ。PPO は 40 件成功・1 件失敗（r2-algo-ppo-full.log）。ppo_actor_test.cpp:70 が乱数の観測で 0.500153661 と 0.499846339 の差が 0.001 より大きいことを要求した。該当テストを含む同一バイナリ `out/test/Debug/anet-algo-ppo-test.exe` を条件を変えず再実行し 41 件 1571 検査成功（終了値 0、r2-ppo-repeat.log）。失敗した乱数列の再現性は未確認。PPO の Actor と検査条件は変えていない。

## 前提

- ADR 0113・0114 と CONTEXT.md に従う。V は main_feature から幅 128 の 2 層とスカラー射影。学習率 1e-4、特徴への勾配 stop、損失重みと報酬倍率 1、打ち切り exclude。外的 gamma は定数。教師 0 行でも optimizer を進める。
- Replay の V 用の鍵は DQN 内の state_value_return とし、SAIL とは独立させる。Trace の写しは行動用と別に online の 1 組を保持する。V のある書式は既存の拡張書式に V の有無を判別できる名前を付ける。
- 性能・勝率の実験、個別の利用側への組み込み、RFD §8 の候補は対象外。設計上の未決なし。

## 経過

- 2026-12-26　基準 ceea2d1c。既存の設計、テストと設定を照合し、計画を保存した。
- 2026-12-26　課題を対応中にし、wiki_support.py maps 成功。実装前に上記 Debug ビルドの対象を `--target AnetRLRunner anet-core-base-test --parallel 6` に絞って実行し成功。以下のログの起点は `.scratch/rfd0235/`。build-before.log、AnetRLRunner.exe（SHA256 A58D8CA8AAA50F332772EFAA94A270015F97C54ACE4AA561CC8AE5CF90E9E801、DLL は apps/runner/bin/Debug を使う）、baseline-config に保存。上記設定診断は終了値 1、既存の差異 66 組を audit-before.log に保存。`[rfd0093-config-snapshot]` は ANET_RFD0093_CONFIG_ROOT に保存した設定、ANET_RFD0093_OUTPUT に resolved-before を指定し、7 構成の採取に成功（config-before.log、15 検査）。
- 2026-12-26　受入20（診断の改名）の RED。config_test.cpp の既定列を変更し、上記 Debug ビルドの対象を `--target anet-core-base-test --parallel 6` として成功。`out/test/Debug/anet-core-base-test.exe "[forced_columns]"` は 11 検査中 410 列だけが旧名・旧見出しで失敗（終了値 42、trace-red-build.log・trace-red.log）。
- 2026-12-26 12:17 JST　設定変更直前の確認で本機に Runner 1 件と 70_compress_workspace_metrics.bat が稼働中。出荷設定を変更する前に続行の判断を待つ。
- 2026-12-26　開発者から稼働中のプロセスを維持して続行する指示を受けた。12:19 JST に Runner と番号付きバッチの稼働を再確認し、Trace の設定とコードを更新。既定列の 11 検査が通過（trace-green.log）。受入1（報酬の追加列）のテストは旧 API で C2039 を確認（replay-red.log）。Replay の実装後、初回ビルドのリンク中にセッションが中断し、並列数を 2 にして再開した。
- 2026-12-26　再開後、Replay の検査に成功（replay-resume.log）。受入3〜5（打ち切り・検査・窓）は columns-red.log の失敗を確認して修正し、columns-green.log で 8 件 1164 検査が成功。受入22（説明分散）は adv-red.log の C2039 を確認して共通化、adv-green.log で 10 件 143 検査が成功。受入14（推論）は infer-red.log で未実装の C2039 を確認。12:33 JST に稼働状況を再確認して agent.txt と nn.txt を変更。推論のビルドでは OrderedMap の空判定を修正。比較のための旧 Runner では GridMaze の 2 構成を採取した。LunarLander は現在の上位記憶 32 行がバッチ 16 行以上となり起動失敗。比較時に限り前後とも上位記憶を 2 行とする。
- 2026-12-26　12:48 JST に稼働中の Runner と番号付きバッチを再確認。既存プロセスを維持し、任意の 6 指標を追加。infer3.log で比較の CPU 乱数条件の不一致、未実装の更新・保存・診断・指標を確認。設定の 19 検査は metric-green.log で通過。重み初期化は RND 同様に CPU の既定 generator を V の構築中だけ切り替える。loss-ui-red.log で損失の関数と画面の選択検査が未実装の C2039 を確認。Trace は共通の Actor と BatchActionInfo の仮想関数（rl.hpp）で要求と入力を渡す。派生型の決め打ちを避け、保持するテンソルを Replay や出力の辞書に混ぜないため。DQN 内で同期の相手を StateValueSnapshot に分け、内的報酬の診断と値の読み出しを共用する。
- 2026-12-26　損失・勾配・Trace・保存の初回実装で full-v1.log の 8 件 3603 検査中、決まった 3 状態の学習だけが失敗（MSE 0.47953807 → 0.187212691）。推論確認用の射影だけの構成を出荷設定の幅 128 の 2 層に変更し、seed・更新回数・閾値を保って再検査する。共通ヘッダー変更後の上記 Debug ビルドは `--parallel 2 --target AnetRLRunner AnetRLRunner-gui-test anet-core-base-test anet-algo-ppo-test anet-algo-dqn-test -- -k 0` で実施（all-build.log）。受入19（画像）では `.venv/Scripts/python.exe .scratch/rfd0235/image_check.py v1` が静止画を探して失敗した。ffprobe で実際の動画を読み、先頭フレームも確認。検査を動画に直し `image_check.py v2` は終了値 0。CartPole の有効時は 32×32 の 29 フレーム、無効時は state-value-net.forward が見つからず終了値 1（image-v2.log）。
- 2026-12-26　13:13 JST に稼働中の Runner とバッチを再確認。common.txt の改行を LF に戻し、行ごとの内容は変更なし。前後比較には RFD0103 の検証資材を呼ぶ .scratch/rfd0235/compare.py を使用。実装前は `before bb GridMaze LunarLander`、`before bb Atari DropMerge` と `before ll LunarLander`（上位記憶の行数を 2 に修正）、実装後は `after aa GridMaze LunarLander Atari DropMerge`、照合は `compare aa bb`。8 lane、batch 16、8704 experience、seed 1、FP32、決定論的 backend、評価停止を実効設定で確認。90_perf/・91_resource/・92_resource/ を除いた全 scalar の tag・step・値は GridMaze 27818、LunarLander 24688、Atari 23339、DropMerge 30869、skip 有効の GridMaze 38917・LunarLander 34791 の計 180422 点すべて一致（bb.log、bb2.log、ll.log、aa.log、comparison.log）。`apps/runner/bin/Debug/AnetRLRunner-gui-test.exe "[rfd0235_shipped]" --out .scratch/rfd0235/shipped-catch.log` は 6 構成で 48 検査成功。出荷時の Network と学習バッチを保ち、環境数を 8、Replay 容量を 8192（LunarLander は 65536）にして構築・更新・推論を確認した。
- 2026-12-26　自己点検は docs/quality/impl.md の全項目を適用範囲に沿って確認。基準との差分、git diff --check、項番 1〜5・72・76 と UTF-8 BOM・改行を検査（quality-final.log）。重なる識別子を整理し、残る候補は設定キー、設定で試す列挙値・不正値。機械検査の改行警告は .txt と .jsonl に対する Git の変換予告で、作業ファイルは LF。設計は日本語版 7 ページを更新。自己点検後に判断を求める未決なし。
- 2026-12-26　初回レビュー対応後の DQN 全体は `.venv/Scripts/python.exe .scratch/rfd0235/suites.py algo-dqn` で 482 件・214741 検査すべて成功（終了値 0、r3-full.log、r3-algo-dqn-full.log）。`.venv/Scripts/python.exe .scratch/rfd0235/compare.py after reviewed GridMaze LunarLander Atari DropMerge` と同スクリプトの `compare reviewed bb` は終了値 0。GridMaze 27818、LunarLander 24688、Atari 23339、DropMerge 30869、skip 有効の GridMaze 38917・LunarLander 34791 すべて True（各組の件数と全点が同じ、計 180422 点。aa-reviewed.log、comparison-reviewed.log）。前記と同じ短縮条件で、追加 WARN なし。再検査で項番 1〜7・62・71・72・76 を含む全項目を確認（quality-r3.log、git diff --check 成功、診断の差異は前と同じ SHA256）。重複は設定キー・設定値・不正値と未定義表示の語。レビュー後に判断を要する未決は今のところ無し。
- 2026-12-26　2 回目は両側とも計画 OK・実装差し戻し（review-20261226-1416.md、review-20261226-1411-claude.md）。Trace で上流と下流の特徴を両方要求しても分岐を重複実行しないよう、Network::ForwardOutputs で Body の公開名を受けて必要な分岐の和集合を実行する。離散値の直接公開を含む複数出力を既定の入力処理と分岐の規則で解決するため、公開ヘッダーに追加。ForwardUpTo は従来どおり branch だけを受け付ける。Noisy 層の可否は CanUseNoisyBody に統一。130 の NetworkHeadFactory と ForwardUpTo の節へ記載。設定値の定数化とクラス内の空行・宣言順も修正。
- 2026-12-26　テンソル検査有効時の CUDA で後続の同期までエラーを持ち越さないよう、Q・V と付随する勾配ノルムをまとめ、クリップと全 optimizer の更新に先立って 1 回の判定で ANET_SYSTEM_ERROR にする。Head 分解、skip の分離・合算では従来の同期を置き換え、FP32 は各勾配の検査を集約。BF16 単独経路の勾配検査は 1 回増えるため、V 有効時の損失の検査を tensor_check.cpp の isnan・isinf の正常時 2 回から isfinite の 1 回にまとめた。損失の異常は従来どおり逆伝播前に止める。更新ごとの損失と勾配の判定は BF16 で 2 → 2 回、ほかは減る。1 回の同期転送自体は前記の小さな転送の中央値で約 6 µs と仮定、勾配計算の完了待ちも発生する。検査無効ビルドには追加なし。
- 2026-12-26　2 回目の修正後、MSVC 初期化後の上記 4 target の Debug ビルド（並列数 3、r4-build.log）は成功。`.venv/Scripts/python.exe .scratch/rfd0235/recheck.py r4` で次の 4 検査を行い、すべて終了値 0（r4-targeted.log）。DQN `[value_nonfinite] -s` は CPU、CUDA FP32、CUDA BF16 それぞれで V のパラメータに無限大を設定し、勾配の異常を報告して Q・V の重みと両 optimizer の状態を変えないことを確認（1 件 30 検査、r4-norm.log）。Core `[rfd0235],[partial_forward],[branch_capture],[shipped_config]` は 20 件 1298 検査。上流と下流を同時に要求し、実行回数は上流・下流各 1、無関係な分岐は 0（r4-outputs.log）。DQN `[rfd0235],[rfd0098-review-nan],[rfd0121-review-nan],[optimizer],[bf16]` は 35 件 10167 検査（r4-affected.log）、GUI は前と同じ 3 件 68 検査（r4-catch.log）。自己点検と設定診断を再実施。quality-r4.log で既存 64 ファイルの BOM 維持と改行、重複を確認。constant の 2 件は gamma の例外表示と重みの初期化の別用途。audit-after.log は変更前と同じ SHA256、旧名の検索も同じ。
- 2026-12-26　2 回目の修正後の通常検査も実施。`.venv/Scripts/python.exe .scratch/rfd0235/suites.py algo-dqn` は終了値 0、482 件 214762 検査すべて成功（r4-full.log、r4-algo-dqn-full.log）。`.venv/Scripts/python.exe .scratch/rfd0235/compare.py after checked GridMaze LunarLander Atari DropMerge` と同スクリプトの `compare checked bb` は終了値 0。上記の短縮条件で GridMaze 27818、LunarLander 24688、Atari 23339、DropMerge 30869、skip 有効の GridMaze 38917・LunarLander 34791 の全 180422 点一致（aa-checked.log、comparison-checked.log）。
- 2026-12-26　3 回目は Claude が計画と実装とも OK、Codex が計画 OK・実装差し戻し（review-20261226-1443-claude.md、review-20261226-1450.md）。NN の一括取得を導入後の全体検証も `.venv/Scripts/python.exe .scratch/rfd0235/suites.py algo-ppo core-base` で終了値 0。PPO 41 件 1571 検査、Core 819 件 112412 検査成功、CPU 専用 1 件スキップ（r4-regression.log）。マスク単独の公開出力の指摘を既存の Slice 構成と分岐の実行回数の検査で再現。`out/test/Debug/anet-core-base-test.exe "[body_outputs],Slice transforms branch masks*"` は 2 件とも invalid map key で失敗（終了値 42、mask-red.log）。出力元の名前が branch 名と /token_mask の組に一致し、その branch がマスクを出す場合も、生成元の依存先を実行集合に加えるよう修正。
- 2026-12-26　マスクの修正後は前記 Debug の 4 target を並列数 2 で再ビルド（r5-build.log）、`out/test/Debug/anet-core-base-test.exe "[rfd0235],[rfd0233],[rfd0227],[partial_forward],[branch_capture]"` で 35 件 987 検査、`out/test/Debug/anet-algo-dqn-test.exe "[rfd0235]"` で 23 件 9828 検査すべて成功（各終了値 0、mask-green.log、r5-dqn.log）。Slice のマスク単独・特徴との同時要求で通常の Forward と一致し、依存先と生成元が各 1 回だけ実行される。品質検査（quality-r5.log）と git diff --check も確認。全体検証と前後比較はこのマスク修正の直前。今回の変更は ForwardOutputs の依存分岐とそのテストだけで、本体の呼び出し元は V 有効時の推論に限られるため、修正後は該当する検査を再実施した。
- 2026-12-26　4 回目は両側とも計画と実装 OK。課題 51b760 の判定を未確認から残件無しにし、状態は対応中に維持。`.venv/Scripts/python.exe reports/tools/wiki_support.py maps` は終了値 0、課題一覧・318・324 の 3 ファイルを更新（maps-final.log）。

## 完了報告

- 実施内容　既定無効の独立した V の Network を追加し、学習・推論・保存・診断を接続した。既存のプロセスは停止しなかった。
- 変更ファイル　DQN、Core の Replay・NN・説明分散、PPO の呼び出し、Runner の Trace・HeatMap、各テスト、設定と診断の期待値、日本語設計 010・020・130・140・150・160・200・214、課題 51b760 と一覧、実装記録。
- レビュー結果　Codex・Claude とも 4 回目で計画・実装 OK。原文は `.scratch/rfd0235/` の `review-20261226-1459.md` と `review-20261226-1457-claude.md`。Claude の各回の表示額の合計は定価換算約 24.48 USD（サブスク枠）。SDK に unrecognized_model の警告が出たが、4 回とも正常終了し原文を保存した。レビュー側が一部実行できなかった差分統計・改行・BOM・重複の検査は手元で確認。マスク修正後は関連検査を再実施。非有限勾配で V と Q が止まる実機検査は通常構成で行い、skip と Head 分解での V の停止は共通処理を通るコードで確認した。根拠が無く見送った指摘はない。
- 決まらなかったこと　なし。追加の起票候補なし。英訳と wiki 本文は RFD §5 の後続作業。
- 判断してほしいこと　なし。
- 次にできること　実装工程は完了。設定例は 020 の「状態価値を学習して表示する」に記載。
