# 埋め込みと token のマスク 実装メモ

## 概要

[RFD0227](0227_embedding_lookup_and_token_mask_10rfd.md) の3件を一括で実装する。整数を (raw) で渡し、−1 はゼロにする。マスクは明示指定のみ。既存の計算と重みの名前を保つ。

## 主な変更

- config_baseline_test.cpp の未使用カタログ検査で Embedding のみに仮の入力宣言を渡す。宣言から行数を決める設定も、全キーを読んだか検査する。

- nn.hpp の内部実装用名前空間 anet::nn::detail で GetTokenMaskKeys を共有する。§6.1 の鍵収集 2 箇所で未使用の block 定義を含めずに同じ参照先を得るため、構造文字列の解釈を NN に残す。NetworkConfig に公開操作を追加しない。nn_head.hpp の WithCapture と GetCapture と同じく、WithTokenMask は付加した文脈を返し、GetTokenMask は現在値を返す。TokenMaskSource::Read は指定キーから読み出し、CanExportTokenMask は後続に渡せるかを答える。

- nn.hpp、nn_head.hpp、nn_util.hpp に RFD §9.3 の公開口を追加。nn_impl と nn_modules で宣言から行数と範囲を決め、Linear と同じ初期化後に転置する。CUDA の範囲検査は assert 有効時だけ、毎 forward 1 回の同期（仮に 50 μs × 呼び出し回数）。
- branch の依存・部分実行・未使用検査・構造図・JSON と agent.cpp、dqn_network_model.cpp の入力収集にマスクの参照を加える。元入力と branch 出力を区別し、block ごとの上書きは後続へ残さない。
- ClsAppend で先頭を有効にし、集約で終了。両注意経路で全空行の射影結果をゼロにする。nn_util で有効な query に等しい重みを付ける。
- 設計 030、130、200 の日本語版と nn.txt のカタログと見本を §6.4 に合わせる。

## テスト

公開の Network 構築と forward、capture、ComputeAttentionEntropy、Agent の入力選択を対象に、§7 の各小項目の条件と閾値を使用。nn_test.cpp と鍵収集元のテストで一つずつ失敗を見て最小実装で通す。

1. 設定から離散入力を埋め込み、one-hot と Linear の出力・勾配と比較。続いて行数・範囲・初期化（A2〜A4、A13）。
2. branch のマスク付き平均から始め、各集約・延長・指定と形の検査（A8〜A10）、注意の両経路と全空行・集約の不変性（A5〜A7）を順に通す。
3. 上書き・公開・依存・準備済み実行（A12）、診断（A14）、鍵収集と記録（A16）、CUDA の決定性（A15）を確認。
4. 既存構成の名前と Run の一致（A11）、全ビルドと既定テスト（A1）、文書検索（A17）。

## 検証

```powershell
cmd /s /c 'call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 && cmake --build --preset x64-Release --target AnetRLRunner --parallel 4'
cmd /s /c 'call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 && cmake --build --preset x64-Debug --parallel 4'
```

変更前後に RFD0142 の等価性手順で4環境を各 seed 1、決定性有効で実行。learn 1000、件数不足なら10000で取り直し。compare_metrics.py の exact_match、TD と報酬の件数、変更後のログを確認。Debug の anet-core-base-test と anet-algo-dqn-test の既定全件に加え [nn][rfd0227][.cuda] を指定。ログは .scratch/rfd0227/ に保存する。

### 変更前の実行

対象のソースと設定に差分がない時点で開始。サンドボックス内の MSVC が C1902 で失敗した（base.log）。外で再実行し、対象の NN オブジェクトのコンパイル後にそのソースを変更した。変更前の実行ファイルのリンク成功（release-before.log）。変更前の全 Run は終了値 0（old.log）。次のコマンドは記録用で、再実行時は出力先を分ける。

```powershell
pwsh -NoProfile -File .scratch/rfd0142/run-equivalence.ps1 -Runner apps/runner/bin/Release/AnetRLRunner.exe -ConfigDirectory apps/runner/config -OutputDirectory .scratch/rfd0227/old
```

| 環境 | exp step | TD 誤差の件数 | 学習報酬の件数 |
|---|---:|---:|---:|
| GridMaze | 130304 | 497 | 496 |
| LunarLander | 39936 | 122 | 78 |
| DropMerge | 281344 | 997 | 875 |
| Atari（qbert） | 455936 | 998 | 1064 |

### Debug の検証

標準出力と標準エラーを .scratch/rfd0227/ の対象別ログへまとめた。終了通知を待ち、途中は Ninja の完了数とテスト名、出力が止まったときは CPU 時間を照合した。

```powershell
cmd /s /c 'call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 && cmake --build --preset x64-Debug --target anet-core-base-test --parallel 4'
out/test/Debug/anet-core-base-test.exe '[rfd0227]~[.cuda]'
out/test/Debug/anet-core-base-test.exe '[nn][rfd0227][.cuda]'
out/test/Debug/anet-core-base-test.exe
out/test/Debug/anet-algo-dqn-test.exe
```

- 全ビルド成功（all.build）。core 787 件成功、CUDA 非搭載時用 1 件スキップ（final-anet-core-base-test.log）。DQN 441 件成功（final-anet-algo-dqn-test.log）。この2本は設定読み取り・警告の重複抑制とテスト定数の整理前にビルドした版。
- 整理後の core の追加テスト 13 件 297 項目成功（audit-core.test）。CUDA は SDPA の有無と BF16 の有無で各 10 更新を 2 回、重みの完全一致と有限性、範囲外の 7 の拒否を確認。236 項目成功（final-cuda.log）。

Debug 全体の再ビルド後、core 787 件成功、1 件スキップ（38,289 項目成功）、DQN の追加テスト 1 件 3 項目成功。Release の AnetRLRunner もビルド成功。ログは .scratch/rfd0227/ の audit-all.build、audit-all-core.log、audit-dqn.log、release-after.log。

### 設定の変更前確認

2026-12-15 21:47:42 に anet-sv の 12_batch_run.bat（PID 30532）と Release-exp の AnetRLRunner（PID 53600）が稼働中。anet-lab の nn.txt は変更を保留。

2026-12-16 04:50:44 に開発者の了承を受けて再確認。anet-sv の同じ bat だけが稼働中で Runner は無し。anet-lab の nn.txt に ItemEmbed（type は Embedding、embed.dim は 32）と注記を追加した。

### 設定と文書

RFD §7 の A17（文書と設定の注記）の git grep 4 本を指定どおり実行した。表の Embedding、設計と設定の token_mask_key、device-side assert の説明を確認。「有効な token」は日本語の設計 030・130・200 で各 1 行。

出荷設定を加えた直後の `out/test/Debug/anet-core-base-test.exe '[shipped_config]'` は 9 件中 1 件失敗（shipped.log）。7 環境すべてで接続先のない ItemEmbed の行数を決定できなかったため、検査側で 1 カテゴリの宣言を渡した。実際の入力宣言が無いときに行数を要求する本体の仕様は変えない。

同じ Debug の core ターゲットを再ビルドし、`out/test/Debug/anet-core-base-test.exe '[shipped_config],[rfd0227]~[.cuda]'` は 22 件 1,347 項目成功（catalog.build、catalog.test）。

### 変更後の実行と照合

```powershell
pwsh -NoProfile -File .scratch/rfd0142/run-equivalence.ps1 -Runner apps/runner/bin/Release/AnetRLRunner.exe -ConfigDirectory apps/runner/config -OutputDirectory .scratch/rfd0227/new
pwsh -NoProfile -File .scratch/rfd0227/compare.ps1
```

各試走と本実行が終了値 0。比較は src/core/base/testdata/rfd0097/compare_metrics.py の既定の除外条件を使用。両側の run.seed = 1、決定性の設定 2 件と Atari の qbert を確認。4 環境とも exact_match = true で token_mask_key の警告なし（new.log、compare.log、環境名.json）。性能は測っていない。

| 環境 | 新旧各側の比較点数 | TD | 学習報酬 |
| --- | ---: | ---: | ---: |
| GridMaze | 31,348 | 497 | 496 |
| LunarLander | 15,649 | 122 | 78 |
| DropMerge | 101,593 | 997 | 875 |
| Atari | 77,974 | 998 | 1,064 |

### 既定スイートの再確認

設定変更後の core 全件（core-catalog.log、seed 1038854963）は 786 件成功、1 件失敗、1 件スキップ。metrics_logger_test.cpp:267 で正常なストリームにもかかわらず wxLOG_Error を 1 件検出。書き込み・フラッシュ・ストリーム状態は正常。単独指定の初回は引数エラーで実行されず、`out/test/Debug/anet-core-base-test.exe 'Jsonl writer logs*'` で 15 項目成功（core-alone.log）。直前の Transformer spectral normalization requires SDPA と合わせた同じ seed の実行も 16 項目成功（core-pair.log）。

`out/test/Debug/anet-core-base-test.exe --rng-seed 1038854963` で同じ失敗が再現（core-same.log）。`'~[rfd0227]~[.]' --rng-seed 1038854963` でも同じ箇所で失敗（core-without.log、773 件成功、1 件失敗、1 件スキップ）。RunnerThread の例外テストとの 2 件では成功（core-worker.log）。追加テストを除いても起こるが原因は未特定。別課題の候補とする。既定実行は seed 1556987480 で 787 件成功、1 件スキップ（core-default.log）。期待値は変更していない。

### 自己点検

docs/quality/impl.md の全項目を適用範囲に照らして確認。基準との差分と新規計画を照合。git diff --check、BOM 維持、名前・禁止語・キャスト・TODO の検索で追加の問題なし。重複文字列の候補 embed.num_classes と embed.dim は設定キー。ADR と用語集の変更なし。実装上の未決なし。

### 再提出前の検証

初回レビュー後に上記の Debug 全ビルドと Release Runner、既定の core（789 件成功、1 件スキップ）、DQN（441 件成功）、CUDA（236 項目成功）、出荷設定と追加テスト（24 件 1,359 項目成功）を実行した。ログは green-review.build、rel-review.build、green-all.log、dqn-review.test、green-cuda.log、green-focused.log。4 環境は出力先を review に変更して同じ条件で完全一致（compare-review.log）。

その後、内部関数を MakeFromBlock に改名し宣言順を整理。再度同じビルドを実行した（final-debug.build、post-release.build）。次の検証でも変更前と全 226,564 点が完全一致した（post.log、compare-post.log、post-環境名.json）。件数は上表と同じ。

```powershell
pwsh -NoProfile -File .scratch/rfd0142/run-equivalence.ps1 -Runner apps/runner/bin/Release/AnetRLRunner.exe -ConfigDirectory apps/runner/config -OutputDirectory .scratch/rfd0227/post
pwsh -NoProfile -File .scratch/rfd0227/compare-post.ps1
```

### 設定の比較と既定キーの監査

```powershell
.venv/Scripts/python.exe src/core/base/testdata/rfd0072/prepare.py prepare
.venv/Scripts/python.exe src/core/base/testdata/rfd0072/prepare.py compare
.venv/Scripts/python.exe src/core/base/testdata/rfd0072/check_default_leaves.py
```

固定 17 入力の全キー・文字列値など 157 項目成功。check_default_leaves.py は 4 件検出して終了値 1。すべて apps/tools/metrics_viewer.py の Dash オブジェクトへの代入（217〜219、222 行）を設定とみなしたもの。今回の設定は ItemEmbed 2 キーのみ追加、検出なし。ログは prepare.py-prepare.log、prepare.py-compare.log、check_default_leaves.py.log。

既定キー検査の 4 件は既存の [課題 580f5d](../management/issues/issue-20261202-580f5d.md) と同一のファイル・行・事象。検査器と当該 Python ファイルには差分なし。

最終 Debug の既定 DQN は 441 件 164,037 項目成功、CUDA 指定は 236 項目成功（post-dqn.log、post-cuda.log）。既定 core は seed 2750666847 で 788 件成功、1 件失敗、1 件スキップ（post-core.log）。config_test.cpp:1863 の未読キーの警告は件数が合ったが、最後のレコードは先行する EpisodeEvalObserver の forced eval failure だった。[課題 881930](../management/issues/issue-20261202-881930.md) と同じ非同期ログ混入を確認した。先述の JSONL 失敗は同じ原因か未確認。対象 2 ケースだけでは 14 項目成功（post-pair.log）。既定 core を再実行し seed 3963917772 で 789 件成功、1 件スキップ、38,301 項目成功（post-default.log）。再提出前の機械検査で w/lf、BOM 維持、重複文字列は前述の設定キーのみ。

## 前提

- 表の幅 embed.dim は正の整数で必須。入口で整数の離散入力のカテゴリ数がすべて分かり一致する場合だけ、行数 embed.num_classes を省略できる。明示して表を広げても許す ID の上限は宣言のまま。空き −1 の出力と勾配はゼロ。範囲は CPU と assert 有効時の CUDA で調べる。
- token_mask_key は未指定ならマスクなし。branch の指定は集約まで続き、block の指定はその呼び出しだけで優先。整数は −1 以外、bool は真が有効。先頭に追加した token は有効。全空行の注意の射影はゼロ。

基準は 33462d4290a77cb9bda04eaee9e37d6c2a206b59。ADR 0111 と用語集は変更しない。位置符号化、項目別 head、性能・成績の比較は対象外。

## 経過

- 2026-12-16 初回レビューで Codex は計画・実装、Claude は実装を差し戻した。単独構造でのマスク指定を構築時に拒否し、実行時にも辞書・格納先を検査。未使用カタログと実行時で block 指定の検査を共有した。追加テストで修正前の失敗 3 項目を確認（review-red.test）。診断、警告、対照条件、宣言順、集成体初期化、重複定数、設計 130 の記述も修正。
- 2026-12-16 05:09:34 に番号付き bat と Runner が無いことを確認し nn.txt を LF に統一。git ls-files --eol で w/lf。Git が次に触れたときの CRLF 変換予告あり。
- 2026-12-16 2 回目のレビューで両者が実装を承認。Codex の指摘で比較の手順と結果を検証節に集約した。

- 2026-12-15 既存の anet-sv と並行してビルドと GPU 検証まで行うことを開発者が選択。
- 2026-12-15 表引きの未登録、宣言の自動解決、初期化、集約、依存と指定、注意、診断、DQN 入力、構造図と JSON の順に失敗から成功まで確認。各回のログは red1〜red9 と green1〜green9（依存のテストのコンパイル修正後は red5b、診断の red7 は引数追加前のビルド失敗）。追加の回帰確認は override、combined、cuda。uint8 の 255 が −1 と一致する事象もテストで再現し、符号を考慮して修正した（unsigned、unsigned-fixed）。
- 2026-12-15 追加した WARN は、設定の組み合わせで効き目がなくなるか、書き忘れか、支えない組み合わせかを部品で判断できない場合に当たる。入力の下限、扱い未宣言の block、使い道のない指定を対象にした。

## レビュー結果

2026-12-16、Codex と Claude Opus 5.5 が 3 往復で計画・実装ともに OK。原文は .scratch/rfd0227/ の review-20261216-0506.md、0543、0545（同じ接頭辞）と review-20261216-0502-claude.md、0541、0544（同じ接頭辞と末尾）。Claude の同一セッションの最終費用表示は概算 4.43 USD。最終確認は設定比較のコマンド・結果・ログの位置。見送った指摘なし。対象 3 件を対応中のまま残件無しと判定し、wiki_support.py maps 成功（maps.log）。

## 決まらなかったこと

実装上の未決なし。2026-12-16 に開発者が選んだ [課題 881930](../management/issues/issue-20261202-881930.md) に、評価エラーの混入と、原因未確認の JSONL テストの失敗を分けて追記した。

## 完了報告

整数 ID の表引きと token マスクを NN に追加し、DQN の入力選択、出荷設定の見本、日本語の設計文書とテストを更新した。Debug・Release のビルド、DQN と CUDA、既定 core の再実行が成功。既存 4 環境は変更前と 226,564 点すべて一致した。処理速度は測定していない。レビューは両者とも OK。実装について追加判断を要する事項はない。
