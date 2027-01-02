# 基盤・道具・Metrics Viewer の監査課題 実装メモ

## 概要

[RFD0214](0214_core_tools_viewer_audit_fixes_10rfd.md) の10課題を扱う。Run の結果を変えてよい条件は RFD §5.1 に従う。

## 主な変更

- MetricsLogger の JSON と個別出力、TrimCopy と ParseDevice、標準出力のパス表示を §5 に合わせる。補助ファイルの失敗は種類と tag で1回知らせ、マスタへの記録は続ける。
- NetworkBranch が各 bind の名前と参照元を保持し、NetworkBody の2つの forward と構造図がそれを使う。整形した入力は同名 branch の結果と区別する。
- DropMerge の引数検査と固定 params の検証を試行の前に行い、取得後の例外を同じ試行の FAIL として記録する。メトリクスは共通の読み取り口から utf-8-sig で開く。
- Viewer の統計を ScalarStatsAccumulator、極値の選択を LodExtremeOrder に集め、取り込み・範囲問い合わせ・射影で共有する。
- 設計130・140・200・210の日本語と英訳、Optuna 利用ガイドに反映する。

### 共有する処理と呼び出し元

| 変更前 | 変更後 | 呼び出し元 |
|---|---|---|
| optuna_common の resolve_metrics_path / open_metrics_text | metrics_source の同名関数。読み取り時に utf-8-sig を渡す | Optuna のスコア集計・メトリクス読み取り |
| 取り込み・範囲集計での更新と、保存済み統計の復元 | ScalarStatsAccumulator の add と toTagStats | MetricsIngestor・RangeStatsQuery が点を追加し、MetricsRepository が保存済み統計から TagStats を作る |
| 書き込みと表示用の2か所の極値選択 | LodExtremeOrder | LodIngestWriter、MetricsRangeProjector |

## テスト

最初に MetricsLogger の公開 Log から個別 JSON と JSONL を読み戻し、空のオブジェクトが失われることを再現してから直す。以後は1つの挙動ごとにテストと修正を組にする。TrimCopy と ParseDevice の UTF-8 入力、標準出力の警告、補助ファイルの各出力経路、同名 branch の公開 Forward と capture、Optuna の CLI と DB、Viewer の取り込みと問い合わせの順で確かめる。現在も通る経路は期待値を固定して共有化のあと再実行する。

## 検証

- リポジトリルートで `cmd /s /c 'call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 && cmake --build --preset x64-Debug'`。同じ MSVC 初期化で `cmake --build --preset x64-Release --target AnetRLRunner`。既定ビルドから外れるテストは対象名を明示して再リンクする。
- `out/test/Debug/anet-core-base-test.exe "[rfd0214]"` と `"[nn]"`。各ライブラリと環境の既定スイートを同じ seed で実行する。Python は AGENTS.md の7ファイルと atari5_test.py・btr_to_metrics_test.py を .venv から1ファイルずつ実行する。Viewer は src/apps/metrics-viewer で `.\mvnw.cmd -B test`。
- RFD0103 の6構成の固定入力で Debug の前後を実行する。各構成の scalar 全点、WARN/ERROR の順、定義、json/config/dot の名前と中身を照合する。空のオブジェクトの差はファイルと位置を残す。乱数生成と呼び出し順を差分で確認する。
- 競合がないときだけ、LunarLander の評価を全停止した20,000 experience の Release Run で捨て Run 後、変更前後を交互に3巡測定する。各 Run の性能値3点以上を確認し、最後の値で RFD の基準を判定する。
- 和文と英訳の blob、Before/After の検索、issue 対応表、観点ファイルの自己点検、独立レビューまで行う。

## 前提

両構成の Runner と DLL はコード変更前のものを保存する。凍結した設定からは、比較条件で指定した値だけを上書きする。ディレクトリ作成の例外、body output の同名優先順、学習・評価の乱数列を維持する。日本語パスの通常 INFO は、非UTF-8コードページで実測できた範囲だけ判定する。

### 不在のあいだに推奨で採った判断

| 問い | 選択 | 理由 |
|---|---|---|
| U1 構築順 | C++・Python・Java・文書の順に取り組み、変更前に Debug と Release を保存。 | 同じ実行体と設定を使って前後を比較できる。 |
| U2 文字分類 | 前後の空白を調べる両方の経路で unsigned char にしてから isspace に渡す。 | 日本語のバイト列も C ライブラリが受け取れる範囲に入る。 |
| U3 空の JSON | 空のオブジェクトを {} として保持し、配列・null・丸めの規則を保つ。 | 個別 JSON と JSONL が同じ型を記録する。 |
| U4 標準出力のパス | INFO・WARN・WARN の対象名に PathToUtf8 を使う。 | 既存のパス出力と同じ変換を使える。 |
| U5 補助ファイルの失敗 | 6か所で open と flush 後の状態を調べ、種類・tag ごとに1回 WARN を出す。JSONL の記録は続ける。内部の stream に失敗を注入する。 | 個別ファイルを作れない場合にもマスタに記録できる。 |
| U6 同名入力の扱い | 構築時に入力を優先して参照元を固定し、通常・部分 Forward と構造図で共有。Body 出力は従来の選択順。 | 依存探索と実行の食い違いを解消し、既存の Body 出力を保てる。 |
| U7 Optuna の試行 | 3コマンドとも nhead は正の整数に制限。固定次元との組み合わせは試行作成前に調べ、試行作成後の想定外の例外は FAIL として記録する。 | 無効な入力で DB を変更せず、失敗した試行が RUNNING に残るのを防げる。 |
| U8 メトリクスファイルの選択 | metrics_source に統一し、utf-8-sig と共有の未発見メッセージを使う。 | 生ファイル優先と gzip 代替を保ち、BOM を除ける。 |
| U9 統計更新 | 取り込みと範囲集計は Welford 更新を使い、全期間の問い合わせは保存済み統計を復元して TagStats に変換する。 | 加算順を保ったまま取り込みと範囲の結果を一致させられる。 |
| U10 同値の極値 | LodExtremeOrder で値を比較し、同値のときは最小・最大とも最小の序数を選ぶ。 | 書き込みと端の再集計で同じ点を選べる。 |
| U11 設計200の構築手順 | Perception の作成と照合、Head の選択、入力 spec、Learner の作成、構造図の記録の順に直す。 | DefaultDQN のコンストラクタと現行の入力 spec に対応する。 |
| U12 利用・設計文書 | 設計130・140・200・210の和英と Optuna 利用ガイドを更新。 | 利用者が参照する文書に対象の契約が書かれている。 |
| U13 正常 Run の比較 | 固定した6構成の全 scalar・定義・補助ファイル・WARN/ERROR を C++ 修正後に比較する。 | 出力と乱数順の回帰を一度に検出できる。 |
| U14 追加の課題候補 | NN の他の文字分類、同名 branch の構築規則、通常の通知の文字列変換を報告に残す。 | それぞれ今回の修正とは別に採否を決める必要がある。 |
| U15 速度 | Release の捨て Run のあと前後を交互に3巡。終了条件を両方20,000にし、競合時は保留。 | 通常 forward の変更を、同じ計測間隔と負荷で比べる。 |

## 経過

- 2026-12-02 入口レビューは差し戻し2回、3回目でOK。引数検査の優先、内部関数の責務、受入の期待値・終了条件、参照先を改訂した。不在のあいだに推奨で採った15件の問い・選択・理由は[前提の表](#不在のあいだに推奨で採った判断)に記録した。
- 最初のテストで空の JSON が null になることを再現した。補助ファイルの失敗と同名 branch の通常 Forward・capture も変更前に再現した。変更後は `[rfd0214]` の5ケース32検証が通った。UTF-8 の空白と警告の表示は現在のテスト用ロケールで変更前から期待どおりだった。
- NN のテスト用組み立て経路で出たコンパイルエラーを直し、Debug の全体ビルドが通った。構築時の bind の参照元判定は本体とテスト用の双方で同じ関数を使う。

- b30f2f の成功時の INFO は適用を見送った。Windows ACP 932、日本語の親フォルダ、ASCII の Run 名、8 experience の実 Runner で、変更前の2行は日本語パスを正しく表示した。UTF-8 に替えた試作では同じ時機の INFO の本文が空になった。元の文言を失う変更は §5.1 に無いため、依頼書の決まり3に従い INFO の2行を元に戻した。失敗時の WARN の対象と本文の修正は適用した。通常の通知側の変換は範囲外。A4 の `.string()` を0件にする静的条件はこの2行で未達。実測記録は `.scratch/rfd0214/path-info-before.json` と `.scratch/rfd0214/path-info.json`。

補助ファイルの書き込み異常は内部の stream の状態を直接渡して検証する。速度比較は短縮設定の終了条件両方を20,000に上書きする。既定間隔5,000で3点以上得るために選んだ。

### 検証の記録

| 対象 | 実行と結果 | 記録 |
|---|---|---|
| C++ の回帰 | `out/test/Debug/anet-core-base-test.exe "[rfd0214]" --rng-seed 353693454` は5ケース32検証、同じ実行体の `"[nn]"` は153ケース1,760検証が通過 | `.scratch/rfd0214/core-focused.log`、`core-nn.log` |
| Python | `.venv/Scripts/python.exe apps/tools/optuna_workspace_test.py` と同じ形で次の各ファイルを個別に実行。compress_workspace_metrics_test、mlflow_bridge_test、metrics_source_test、inspect_run_test、tb_bridge_test、optuna_workspace_test、optuna_metrics_gzip_test、atari5_test、btr_to_metrics_test の9本146テストが通過。成功通知を例外処理の範囲に移したあとも Optuna の18件が通過 | `.scratch/rfd0214/*_test.log`、`optuna_workspace_test-final.log` |
| Metrics Viewer | `src/apps/metrics-viewer` で `mvnw.cmd -B test`。初回は327件通過・1件タイムアウト。タグの再読み込みテストは単独で通過し、全件を再実行して328件通過・skip 0 | `.scratch/rfd0214/viewer-full.log`、`viewer-reload-retry.log`、`viewer-full-repeat.log` |
| 設計の英訳 | 4文書とも和文の Git blob、見出し階層、コードブロック数、表の行数が一致し、参照先ファイルも存在する。英訳210にある `設定なし` は UI に実在する文字列。130で前回の英訳以降に増えた PPO・CompositeHeadFactory の記述も反映した。glossary の追加なし | `.scratch/rfd0214/audit.py` |
| 初回の6構成 | `.venv/Scripts/python.exe .scratch/rfd0214/validation.py compare before after`。GridMaze 27,382点、LunarLander 24,496点、Atari 23,229点、DropMerge 30,747点、GridMaze skip 38,633点、LunarLander skip 34,655点、合計179,142点が一致。補助ファイルの集合、定義、WARN・ERROR の並びも一致。JSON の空オブジェクトについては構成ごとに例外の位置を保存 | `.scratch/rfd0214/after/<構成>/comparison.json` |

乱数の呼び出しは変更していない。Network 構築では同じ `config.branches` の順で `NetworkStructBuilder::Build` に `random_source` を渡し、その後で bind の参照元だけを記録する。実行時も従来のトポロジカル順で branch と module を呼ぶ。MetricsLogger、文字・パス変換、Python・Java の変更には Runner の乱数経路がない。

Debug の既定テストは基盤、DQN・ImageCls・MuZero・PPO、環境6種の11実行体がすべて終了値0。基盤の739件中1件は GPU が存在する環境で CUDA 不在時の検査を skip する既定動作。追加で実行した非公開の設定テスト2件は出力先等の環境変数を与えずに失敗し、`ANET_RFD0103_OUTPUT`、`ANET_RFD0084_CONFIG_BEFORE`、`ANET_RFD0084_CONFIG_OUTPUT` を設定して再実行すると、それぞれ10,889検証・44検証が通過した。別の非公開タグ `[rfd0103-arms]` も15検証が通過した。ログは `.scratch/rfd0214/*-with-input.log` と `dqn-rfd0103-arms.log`。

初回の全6構成で許容した差は、`json/env-env_spec.json` の `/data/action_spec/info`、`/data/info`、`/data/state_spec/info` と `json/net.body.json` の `/data/config_profiles` が `null` から `{}` になったことだけ。照合したファイル数は GridMaze 29、LunarLander 35、Atari 32、DropMerge 31、GridMaze skip 32、LunarLander skip 38。

依頼の対象外の設計英訳は未訳2本（115・230）、和文の更新あり3本（011・110・135）。135の§6.1に対応する英訳は現行英訳の§3なので、設計200の英語リンクは実在するその節を指す。

自己点検で、bind のない branch が空の Tensor を作る際に、入力と出力の辞書を分けると従来と違う device を選べることを確認した。従来の統合辞書と同じく、辞書順で先頭のキー（同名なら先行 branch の出力）の device を選ぶ。テストでは CPU と Meta Tensor を使い、先行 branch の出力キーが入力キーより前に並ぶ条件を作った。MetricsLogger は、同じ tag を複数の JSON 出力と設定出力で使った場合にも、JSON に1回・設定に1回の WARN になることを追加で確かめる。

最終 Debug 全体ビルドは終了値0。実行中の Runner へのリンクで1回 LNK1104 になり、そのプロセスの正常終了後に再リンクした。最終の `[rfd0214]` は6ケース36検証、`[nn]` は154ケース1,761検証がすべて通った。最終 Release Runner も終了値0。`build-final.log`、`final-focused.log`、`final-nn.log`、`release-acceptance.log` はいずれも `.scratch/rfd0214/` にある。最終実行体の SHA-256 は Debug が `E106691C27AC8754852E4C5A0708218090DD334657BF494700347A5DF0B3263D`、Release が `CC4A4A757222397668BBD770A153E7C7922B321F49CCFF40E4A1CDA01502DEB6`。

最終リンク後の実行体で6構成を再照合した。各 Run の開始時刻が最終 Debug 実行体の更新後であることを確認し、`.scratch/rfd0214/accepted-comparisons.json` に採用した各 Run（`verified`）を記録した。6構成、179,142点、補助ファイル計197件で、許可した4位置の空オブジェクト以外の差は0件。WARN・ERROR の並びと定義も全構成一致した。コードページ932の最終 Run では stdout・stderr とも INFO に正しい日本語の転送先が出た（`.scratch/rfd0214/path-info-after.json`）。

### 速度と自己点検

Release、LunarLander、評価停止、終了20,000 experience。変更前・変更後に捨て Run を各1回行い、その後3巡を交互に測った。全8 Run の実効終了値・評価間隔と、各4点の `90_perf/12_exp_step_per_sec` を検査した。採用した最後の値（exp/s）は変更前 1672.07、1684.61、1546.11、変更後 1685.06、1835.00、1520.59。中央値は変更前1672.07・変更後1685.06。変更後の中央値が変更前の最小値1546.11以上で A13 合格。`.scratch/rfd0214/performance.json` に各 Run 名と値がある。

実装レビュー観点の86項目を適用範囲に照らした。設定・ADR・skill は変更対象外。C++ の所有・借用、型、初期化、毎 forward の同期転送の有無、ログと失敗時の動作、テストと文書を差分で照合した。既存ファイルの BOM・LF を保持し、対象の `git diff --check HEAD` は終了値0。統計・極値の比較・メトリクスの読み取りを共用先で検索し、旧 DQN 構築関数の表記は設計200の両言語とも0件。開発者判断を待つ未決は0件。A4 は WARN と ASCII の挙動を確認済み。成功時 INFO に関する静的条件だけは実機結果に基づく見送りとして残す。A5 の補助ファイル警告はこの時点では ASCII パスで確認した。日本語パスでの検証は以下の再レビュー記録に記す。

### 独立レビューの差し戻しと再検証

1回目は計画・実装とも差し戻し（`.scratch/rfd0214/review-20261202-0203-impl.md`）。取り込みと範囲集計で点を加算し、全期間問い合わせで保存値を復元する区別を計画と課題 9ab26a に反映した。gzip テストは共通の metrics_source から直接 import する。

固定 trial のテストに非整数 `--nhead abc` と成功結果の標準出力失敗を追加した。修正前は前者の診断名が変わり、後者は OSError が呼び出し元まで伝播して2件とも失敗した。修正後は既存の整数変換診断を保ち、成功 JSON の生成・書き込み・flush 後に COMPLETE を記録する。Optuna ワークスペース全18件が通過し、出力失敗の終了値2、FAIL、failure_message、harness イベント、同一条件での再実行成功を確認した。

日本語パスを追加しただけではテストの既定ロケールが UTF-8 のため36検証が通った。Windows の対象ケースだけ LC_CTYPE をコードページ932にし、終了時に元の値を復元して再検査した。修正前は40検証中9件が失敗し、open・write の WARN から種類・tag・日本語パスを読めなかった（`metrics-red-cp.log`）。UTF-8 のバイト列を明示的に引用して警告に渡すようにした。open・書き込み・flush を含む区間はプロファイラで計測する。テストと補助関数の配置、定数、統計の説明も修正した。

修正後、同じコードページ932の `[rfd0214]` は6ケース40検証が通過した（`.scratch/rfd0214/metrics-green-cp.log`）。JSON・config・DOT の6経路で警告の本文に種類・tag・日本語の親パスが残り、JSONL に各 tag の2件が残ることを確認した。全件比較と Release の再測定は `review_validation.py` で続行中。

2回目の独立レビューは計画 OK、実装差し戻し（`.scratch/rfd0214/review-20261202-0220-impl2.md`）。動作の指摘は解消した。`metrics_logger_test.cpp` は Catch ヘッダを先頭に戻して標準・wx・anet の順とし、`nn_test.cpp` は bind・入力・結果の照合に共通のキー定数を使った。変更はテストの2ファイルのみ。

2ファイル修正後の `anet-core-base-test.exe [nn],[rfd0214] --rng-seed 353693454` は158ケース1,793検証すべて通過（`.scratch/rfd0214/review2-core.log`）。

3回目の独立レビューは計画・実装とも OK（`.scratch/rfd0214/review-20261202-0225-impl3.md`）。Viewer の2クラスの抜粋実行では `rangesCoveringTheWholeTagIncludeEveryDuplicatedBoundaryPoint` が7点中1点を返して1件失敗した。続く同じソースでの `mvnw.cmd -B test` は全328件成功、失敗・エラー・skip は0（`viewer-review.log`、`viewer-reviewed-full.log`）。抜粋時の失敗原因は確定していない。Debug 全体・基盤テストの再ビルド、Release Runner、`[rfd0214]`・`[nn]`・gzip テストも終了値0。

### レビュー後の最終実行体の比較

Debug の SHA-256 は `0C34DFDDFE0672FD6E9093655EF26DDF9281678C208CD6AB2E13E051F1970009`、Release は `B649737F10833F22CA8BECA5855314CE644A9F59EF8BA496F112C8790E8770A0`。`validation.py reviewed` と `validation.py compare before reviewed` は終了値0。同じ4位置の `null` → `{}` を除き、179,142点・197ファイル、WARN・ERROR の内容と並びが一致した。詳細は `.scratch/rfd0214/reviewed/` の各構成の `comparison.json` にある。

| 構成 | scalar の点 | 補助ファイル | 許容した JSON の位置 | ほかの差 |
|---|---:|---:|---:|---:|
| atari | 23,229 | 32 | 4 | 0 |
| dropmerge | 30,747 | 31 | 4 | 0 |
| grid | 27,382 | 29 | 4 | 0 |
| grid-skip | 38,633 | 32 | 4 | 0 |
| lunar | 24,496 | 35 | 4 | 0 |
| lunar-skip | 34,655 | 38 | 4 | 0 |

最終 Release の3巡は変更前 1537.51・1613.66・1562.79、変更後 1477.52・1684.57・1819.57 exp/s。変更後の中央値1684.57が変更前最小1537.51以上で合格（変更前中央値1562.79）。全サンプルで4点を記録した。 `.scratch/rfd0214/performance-reviewed.json` に Run 名と全測定値がある。自己点検とレビューが完了。対象10課題は対応中。成功時 INFO を見送った b30f2f は残件有り、それ以外の9件は残件無しと判定した。
