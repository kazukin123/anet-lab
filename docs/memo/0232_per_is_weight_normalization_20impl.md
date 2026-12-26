# PER の重要度重みの正規化と Q ネットの更新量 実装メモ

## 概要

[RFD0232](0232_per_is_weight_normalization_10rfd.md) §4〜8 と [課題 8e8678](../management/issues/issue-20261219-8e8678.md) が対象。通常 Replay の各抽選で補完後に max（既定）、mean、none を適用する。両 Agent で online Q の更新幅と更新比率を任意に記録する。

## 主な変更

- 先行分は開発者指定により C++ と単体テスト。後続分は共有設定・bat とそれに依存する起動確認、移行資材と文書の追随。実験側の実行体と設定の分離を確認し、開発者が機能を残す方針を選んだので再開した。

- 共通 Replay に ReplayPerConfig と ReplayImportanceWeightNormMode を設ける。CreateReplayBuffer で列挙と数値を調べ、PrioritizedSampler で割り方だけを切り替える。抽選、補完、先読み、合流、更新先は維持する。
- 両 Agent の読込と LearnerConfig、診断の完全キー、Assembler、Learner、テスト、現用の起動引数を一括移行する。学習休止前に単独の値を検査し、組合せの警告は学習中に限る。
- Learner で加算前の learn step に購読を鍵別に判定する。必要な回だけ最初の更新前に online Q の全パラメータを保存し、全更新後の差を一度集計する。BatchUpdateResult に q_param_update_norm と q_param_update_ratio を公開し、@q_update に間隔 503 で置く。未測定は NaN。非有限の入力では両方、元のノルムが 0 なら比のみ欠測とする。
- 購読間隔の正整数検査は共通の DiagnosticDemandTable で認識した鍵にだけ適用する。直接購読で負値が符号なし整数に変わるのを防ぐ。表を使う既存の診断にも適用し、既存の Run の正の間隔はそのまま扱う。
- RFD §7 の設定 5 本、metrics_scalar.txt、番号 11〜13 の bat、検証用 Python 3 本、設計 010・020・150・200 の日英、CONTEXT.md、実装レビュー観点の例を更新する。bat は CP932、CRLF を保つ。

| 旧 | 新 |
|---|---|
| learner.use_per | learner.per.enabled |
| learner.per_alpha | learner.per.alpha |
| learner.per_beta と配下 | learner.per.beta と配下 |
| learner.per_eps | learner.per.eps |
| learner.per_initial_priority_mode | learner.per.initial_priority.mode |
| learner.per_initial_priority | learner.per.initial_priority.fixed.value |
| learner.use_per_prio_clip | learner.per.priority_clip.enabled |
| learner.per_prio_clip_value | learner.per.priority_clip.value |
| ReplayBufferConfig.per_alpha | ReplayBufferConfig.per.alpha |
| ReplayBufferConfig.per_initial_priority_mode | ReplayBufferConfig.per.initial_priority.mode |
| ReplayBufferConfig.per_initial_priority | ReplayBufferConfig.per.initial_priority.fixed.value |

## テスト

- Public interface / surface は CreateReplayBuffer と Sample、両 Agent の設定読込・学習・購読、BatchUpdateResult::GetScalar。
- TDD 順序は次の各挙動についてテストを一つ書き、失敗を確認して最小実装で通す。整理後に再実行する。
- 優先 behavior は以下の 3 件。

1. CreateReplayBuffer から Push、UpdatePriorities、Sample まで通し、非一様の重みを mean で割った結果を独立に計算して比べる。none と省略・明示 max、β・件数・重複・先読み別の抽選同一性、補完と合流を §8 の条件で検査する。
2. 共通の直接構築、DefaultDQNAgent と RainbowAgent の設定読込・構築で既定、方式の全組合せ、β の区間、休止時を含む不正入力と診断を検査する。履歴最大と Evaluation Trace も確認する。
3. 学習結果の GetScalar を実際の更新前後のパラメータと照合する。TD・QR・IQN、通常と Fused AdamW、NoisyNet、split、FP16 の見送り、分母 0 と非有限を扱う。間隔 2・3 の単独・同時購読と未購読で step 0〜6 の値、保存・集計区間の回数、損失、更新、次の抽選を比べる。

## 検証

```powershell
cmd /s /c 'call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 && cmake --build --preset x64-Debug --target anet-core-base-test anet-algo-dqn-test AnetRLRunner'
ctest --preset x64-Debug -R 'anet-core-base-test|anet-algo-dqn-test' --output-on-failure
./.venv/Scripts/python.exe src/core/base/testdata/rfd0072/check_default_leaves.py
./.venv/Scripts/python.exe src/core/base/testdata/rfd0072/check_default_leaves_test.py
```

- 標準出力と標準エラーを .scratch/rfd0232/ に保存し、長めに待って終了値と失敗箇所を確認する。進捗が止まった場合はログの更新と CPU 時間を調べる。
- §7 の全件検索と変更前後の設定・bat の行照合、起動例の解決・未読キー、日英の説明・リンクを確認する。
- §8 の短い Run は DropMerge の run.@iqn32_repro で同じ seed、α 0.6、β 0.4 固定、256 行。各方式の実効設定、選択記録と定義、最初から連続 10 更新の 3 指標を確認する。許容誤差は §8 に従う。

### C++ 先行分の検証

- 初回レビュー前の絞り込みは両 exe へ `[rfd0232]~[gradnoise],[split_numeric],[skip_kmax],[rfd0117_rejection]` を渡した。matrix-green は共通 5 件 1,724 検査、DQN 9 件 2,923 検査成功。両 Agent それぞれ 36 通りで設定を読み実際に 1 回更新し、線形 Head の原点と基底への出力から復元した重み・バイアスで幅と比を照合した。複数区間の β は時刻 0、2、4 で 0、0.5、1。FP16 の見送り、BF16 で重みが非有限になった場合、更新前が全て 0 の場合も通過。Rainbow の単独テストで Flatten 未登録となった実行順への依存も修正した。勾配ノイズ診断との同時購読は rainbow-green で TD・QR・IQN、通常と Fused、CPU FP32・CUDA BF16 の組合せが成功。初回レビュー提出版の全体 CTest は DQN 成功（970.33 秒）、共通は Logger の 1 件失敗で終了値 8（ctest.log）。
- docs/quality/impl.md の全項目で先行差分を自己点検。git diff --check と --stat、git ls-files --eol、検索、項番 62 と 72 を実施。C++ 24 ファイルの BOM 維持、追加行の禁止語なし。C++ で旧名の検索に残るのは局所名、引数、既存の内部状態・指標・テストタグ。設定キーの反復、テストの不正入力や診断文の断片を識別子の重複と区別した。配布・文書側には旧名が残る。
- 共通側の再検査で一様抽選に対する非固定指定 2 種の診断漏れを再現（review-core-red）。実値と期待値を表示するよう修正後、`[rfd0232],[rfd0117_rejection],[app_util],Logger level methods preserve wx levels and prefix` が 9 件 1,775 検査成功（review-core-green.test.log）。一様抽選の 3 方式で先読み有無ごとに 3 回の抽選行・順序が完全一致し重みは全行 1。`out/test/Debug/anet-core-base-test.exe --rng-seed 232` は 805 件中 804 件成功、CUDA 非対応環境用の 1 件スキップ、111,913 検査成功（core-final.log）。最初の seed の Logger 失敗は原因未特定。
- PER の WARN は AGENTS.md の「ほかの設定や Run の形との組み合わせで効き目が無くなるか弱まる」に該当する。学習中で PER 有効時の既存条件と Run あたり 1 回を維持し、無効時は「選んだモードや意図した休止」に従い通知しない。意図した既定の Run に WARN が出ないことは、共有設定の移行後に確認する。
- 初回レビュー後、合流結果の通常行の平均と per_is_weight_mean を照合し、上位行込みの平均とは異なる回があったことも検査した。単独・同時購読（間隔 2・3）と未購読で、PER の有無ごとに更新 0〜6 と次回の抽選まで、行の識別子と順序、損失、更新後の全パラメータを完全一致で比較。比較時は Replay と NoisyNet の乱数を個別に固定。両 Agent の無効指定は完全キーと実値・期待条件も検査した。
- 再レビュー後、DiagnosticDemandTable で間隔を検査し、記録用テストの宣言を区切った。間隔・再購読関連の 6 件は 827 検査成功（interval-check.log）。DQN の絞り込みで seed 3516856224 のとき TBO の初期優先度が 0.270118117 と 0.270112574 になり、既存テストの許容誤差を超えた。単独では通り、同じ実行順で再現（estimator.log、interval-repeat.log）。初期重みが他のテストに依存したため、この比較用の線形モデルだけを固定入力にした。テストでは現在の Q が 0.375、次状態が 0.875 になることも検査し、比較の許容誤差と本体計算は変えていない。任意の重みに対する数値差そのものは未解明。Debug 再ビルド後 `out/test/Debug/anet-algo-dqn-test.exe "[q_update],[per],[gradnoise][config],[probe-resubscribe],[scalar],[learner_values],A completed positive*" --rng-seed 3516856224` と seed 232 はそれぞれ 32 件、1,983 検査成功（last-3516856224.log と last-232.log）。再提出の 5 ファイルの機械検査を再実施。
- DQN の CTest が実行体を使用中のため、同じ Debug ビルドのオブジェクトとライブラリを Ninja のリンク指定で .scratch/rfd0232 に別名でリンク。isolated-red で購読間隔 0・負値の診断不備と PER 無効時のクリップ警告を再現した。修正後の `isolated-green.exe "[rfd0232]~[gradnoise],[split_numeric],[skip_kmax],[per],[rfd0194_per],[learner_values],A completed positive*"` は 36 件 3,845 検査成功。ログは isolated-green.test.log。再検査の 7 ファイルも BOM・改行の変化なし。

- 開発者が選んだ範囲は共通 Replay と DQN の C++ と単体テスト。上記ビルドコマンドの末尾の AnetRLRunner を外し、並列数 6 で両テストを Debug ビルドした。ログは `.scratch/rfd0232/`。共有設定と bat を旧実行体が使っているため、配布資材の移行と照合、既定キー検査、Runner のビルド、起動例、未読キー、短い Run、日英文書は今回の範囲外。RFD 全体の受入は移行後に行う。
- 設定と境界、抽選、補完のテストは `[rfd0232],[per],[mixed_replay]` などで確認。旧実装で設定メンバ不足、none で最大値による除算、無効な設定の見逃しを確認後に修正（core-red、core-three-red、core-invalid-red、dqn-read-red、dqn-invalid-red）。共通側 48 件、DQN 側は `[rfd0232],[per],[rfd0194_per],[learner_values]` で 25 件成功（core-invalid、dqn-invalid）。部分補完では同じ行が一様抽選でも出るので seed 11 の最初の抽選で警告の filled=2 と先頭 2 行の識別子も照合した。
- 学習結果で鍵が未定義の状態（q-red）、RainbowAgent で購読が届かず欠測となる状態（rainbow-red）を確認後に修正。RainbowAgent は Q の 2 指標だけを選別し、既存の診断が有効にならないようにした。未購読・片側・両側・休止で更新前保存と差分集計の区間を数えた。ゼロの分母と FP16 の更新見送りは検査済み。非有限の勾配を与えると Debug の FP32 は勾配検査で停止するので、結果が返る BF16 で非有限のパラメータを検査する。
- 公開 Sample は確率自体を返さない。抽選に使った質量と有効件数から確率と重みを独立計算し、none を含む各方式と同じ seed の識別子・由来・順序を照合した。PrioritizedSampler 内の sampled_probs の代入は差分でも確認。合流時は通常行の重みを単独抽選と比較。Learner は SelectPrimaryRows で通常行を抜き出して優先度更新と per_is_weight_mean に使う。
- GPU の読み戻しは記録対象の結果で最初の GetScalar 時だけ、2 要素計 8 バイトを 1 回。未購読・間隔外は 0 回。転送と同期に仮に 10〜100 μs/回を見込むと、間隔 503 で平均 0.02〜0.20 μs/更新、間隔 1 で 10〜100 μs/更新。実測ではなく、先行 GPU 処理の待ち時間、保存・集計の計算時間は別。更新前の複製に online Q の 1 組分を使い、差と二乗和はパラメータごとに倍精度で計算する。

### 配布設定の検証

- 2026-12-19 20時台に設定の移行前の稼働状況を確認。anet-sv の 11_batch_run.bat と Runner 2 本（r090、API 用）が稼働し、anet-lab の bat・Runner はなかった。前回の確認と異なり、r090 と次の r091 の bat は専用の実行体を呼び、専用の config/_main.txt は同じ runner_r085 内の lab_config/_main.txt を読む。専用設定がリンクでないことも確認した。開発者が機能を残して配布移行を進める方針を選んだ。稼働中の Runner がある場合の個別の続行確認を取らず、分離の確認で進めた点は手順から外れた。anet-sv のファイルと実行中のプロセスは変更していない。標準の旧 Runner で新しい共有設定を読むと旧キーがなく、例えば Atari の α が 0.2 から 0.6 に変わりうる。
- 基準は 16e6b259。上記 Debug コマンドに --parallel 4 を追加してビルド成功。Release は同じ VsDevCmd から cmake --build --preset x64-Release --parallel 3 --target AnetRLRunner で成功。以下のログ、検査用の入力と補助スクリプトは .scratch/rfd0232/ 内に置いた。
- §7 の旧名を現用の範囲で検索。配布設定 5 本、bat 3 本、検証用 Python 3 本の 138 箇所を移行した。dist.py で保存した移行直前の各行と比較し、キーの置換と両 Agent の max 追加、metrics_scalar.txt の任意購読だけが差分。13_batch_run.bat の並行変更は保持した。bat は CP932 と CRLF のまま。旧名が残る箇所は現在値と指標 per_beta、テスト名・局所名など。過去の記録と固定入力は維持した。
- 既定キー検査の回帰 16 件成功。check_default_leaves.py は終了値 1。移行直前の 9 ファイルの入力を使った検査も、移行後も、指摘は apps/tools/metrics_viewer.py の 217〜219・222 行の Python 属性への代入だけだった（checks.log、dist-check_default_leaves.py.log）。移行箇所の違反は 0 件。A1（全数検査）のうち、検査器全体の成功は [課題 580f5d](../management/issues/issue-20261202-580f5d.md) のため未達。この課題の修正は移行の範囲外。
- src/core/base/testdata/rfd0072/prepare.py prepare と compare は固定 17 入力、157 検査成功。out/test/Debug/anet-core-base-test.exe "[shipped_config]" は 10 件 1,052 検査成功。さらに values.py で [rfd0093-config-snapshot] を移行前後それぞれに適用。Atari、CartPole、DropMerge、GridMaze、GridMaze_muzero、ImageCls、LunarLander の 7 環境、既存 8,495 件の解決済みキー・文字列値は改名を対応付けて全件一致。増分は各環境で両 Agent の max 計 2 件のみ（values.log）。
- batcheck.py で 11 番の 118、12 番の 144、13 番の D04 の起動引数をそれぞれ 62、58、85 個展開し、設定行にして [rfd0117-resolve] で確認。新しい設定解決器では改名・既定 2 件を反映した前後の値と指標定義が全件一致（各 1,828、1,833、1,825 件、batcheck.log）。長時間の bat 自体は実行していない。11・12 番の既定 mz_r1kl は過去の比較に使った s221・s142 を指定し、現在の設定を渡すと PER の値が反映されない。実験の比較条件となる固定版の選択と個人の workspace は変更しなかった。13 番は新しくビルドした Release をコピーする。
- .venv/Scripts/python.exe .scratch/rfd0232/python_inputs.py は終了値 0。3 本とも compile で構文を確認した。変更した関数や定数を抽出し、現用設定と合わせて out/test/Debug/anet-core-base-test.exe "[rfd0117-resolve]" で 4 構成を照合した。RFD0094 の LunarLander は PER 有効と actor_approx、RFD0125 は expected_values の PER 指定だけを LunarLander に適用して base で true、no_per で false、RFD0130 は Atari の RND 無効時の BASE_ARGS で α と β の開始・終了がすべて 0.5 になった（python-resolve/）。過去の固定入力を使う長時間の比較と性能測定は今回の検証範囲に含めず、Python の各スクリプト全体は実行していない。
- 日英の 010・020・150・200 で変更前の翻訳元が一致していた。新しい用語の追加はない。更新した節の設定例・動作・リンクを照合し、checks.py で全 4 組の見出し・表の行・コードブロックの数、追加したキーの出現数、翻訳元のハッシュを確認した。リンク先ファイルの欠落と英語版のコードブロック外の日本語は 0 件。

- 配布移行後の out/test/Debug/anet-algo-dqn-test.exe "[rfd0232],[q_update]" --rng-seed 232 は 10 件、57,089 検査に成功した。両 Agent の設定読込、違反、購読、学習更新を確認した（dist-dqn.log）。
- A7（短い Run）は .venv/Scripts/python.exe .scratch/rfd0232/short.py max mean none の後に .venv/Scripts/python.exe .scratch/rfd0232/verify_runs.py --final を実行。Release で --config を使い _main.txt と DropMerge.txt を読み、run.@iqn32_repro、seed 232、CPU、128 lane、バッチ 256、容量 8192、warmup 768、終了 4096 exp step。CPU のため AMP と fused optimizer を無効にした。評価は開始を遅らせ、学習の動作だけを確認した。両 Q 指標と平均重みは train、@learn、$learn_step、$update_result、間隔 1 とした。
- .scratch/rfd0232/release/runs/ の run_20261219-210831_max、run_20261219-211557_mean、run_20261219-212150_none はすべて終了値 0。config/config_data.txt で PER 有効、α 0.6、定数 β 0.4、方式、バッチを照合し、json/config_resolution.json と metrics.jsonl の metrics.scalar.defs で選択と 3 指標の定義を照合。未読設定の警告なし。各 Run で learn step 0〜11 に各指標の有限値が 1 個ずつあった。更新幅と比は非負。最初の 10 更新の平均重みの範囲は max 0.32119781〜1、mean 0.99999994〜1.00000012、none 0.90704882〜1。許容誤差内。verified-runs.log に更新幅と比の範囲も保存。学習効果の比較はしていない。
- Git 追跡ファイル全体の検索と現用箇所の完全キー検索を実施。旧キーの移行漏れなし。実装レビュー観点の全項目を適用範囲ごとに点検した。差分・改行・BOM・用語を検査。追加の C++ 変更はなく項番 72 は対象外。ADR 変更なし。

- 開発者の選択で agent.txt の α の説明を訂正する直前に、2026-12-19 21:41:06 に Get-CimInstance Win32_Process で確認し、番号付き bat と Runner はともに 0 件。コメント 2 行だけをメモリ上で元に戻すと変更前の SHA256 と一致した。.venv/Scripts/python.exe .scratch/rfd0232/values.py を再実行し、訂正前後の resolve-in_6hsk0/new と resolve-ujytdvrj/new で 7 環境の全 8,509 件が一致。out/test/Debug/anet-core-base-test.exe "[shipped_config]" は再び 10 件 1,052 検査成功。

## 前提

- 共通の α は 0.5、DQN は 0.6。コードの β は 0.4 固定、配布の両 baseline は現行の linear とクリップ設定を維持する。旧名の互換読込を設けない。既存指標 per_beta、局所引数、過去の記録と固定入力は対象外。
- ADR 0005・0011・0012・0058・0075・0101 の先読み、識別子、ヒント、評価診断、合流の責務を保つ。§9 の学習効果比較は行わない。
- §8 A7（短い Run）の定数指定は ADR 0064 と現行の schedule.hpp に合わせた。定数は learner.per.beta.type=constant と learner.per.beta=0.4、区間内は phase.[名前].value とする。互換キーは増やさない。

## 経過

- 開発者が C++ と単体テストの先行を選択。共有設定の移行は実験終了後とする。
- 2026-12-19 再開。開発者が機能を残し、実験では採用しない方針を選択した。§9 の効果比較は実施しない。anet-sv の 11_batch_run.bat が r090・r091 ともに専用の runner_r085 と同梱の lab_config を使うことを確認。共有設定を読み直すという先行時の前提が解消したので、anet-lab のみ配布設定・起動引数・日英文書を移行し、§8 の短い動作確認を行う。

- 2026-12-19 基準 878e79b6。仕様の未決なし。13_batch_run.bat の既存変更を保持する。19時28分に anet-sv の Runner 3 本と 11_batch_run.bat を確認。r090 の次の r091 でも anet-lab の設定を読み直すため、共有設定の変更前に稼働状況を再確認する。
- 19時30分58秒に同じ 3 本と bat が稼働中。r090 の config_data.txt では β が linear の 1→1、クリップ有効・上限 20。次の r091 の旧実行体は CLI で α と β の start だけを上書きするため、共通設定を移すと β が constant 0.4、クリップ無効になり得る。移行時期の確認待ち。課題の状態変更後の wiki_support.py maps は成功、課題と派生 3 ファイルの git diff --check は問題なし。実装、ビルド、受入、レビューはこれから。
- 開発者の選択に従い、共通 Replay、両 Agent の設定読込、Q の購読の順で C++ とテストを実装した。実行中の実験が読むファイルは変更していない。
- 20時07分に初回レビューを依頼。計画は Codex が OK、Claude がテスト節の書式で差し戻し。実装は両者が差し戻し。原文は `.scratch/rfd0232/review-20261219-2011.md` と `review-20261219-2005-claude.md`（Claude 定価換算 2.6937766 USD）。間隔別の学習結果と次の抽選、合流後の平均、設定違反の診断、無効時の警告、無名 namespace と定数の扱いを再検査する。
- 初回 CTest の共通側は 804 件中 802 成功、CUDA 利用可による 1 件スキップ、log_test.cpp:177 がログ 3 件に対し 5 件で失敗。seed 104067516 で Logger 単独は成功（logger-only.log）。今回の Replay テストを除いても Logger の失敗が再現し、app_util_test.cpp:307 で history.txt の置換も失敗した（without-per-tests.log）。同じバイナリでの切り分けのため、変更前からの失敗かどうかは未確定。再試行時にワイルドカードで非公開検査も対象にしてしまい、専用環境変数不足とリンク時の実行体使用中を招いたため、その再試行だけを中止した（core-retry.log、review-red.log）。
- 20時25分に再レビューを依頼。原文は `.scratch/rfd0232/review-20261219-2027.md` と `review-20261219-2023-claude.md`。両者とも計画は OK。実装は Codex がテスト用の派生クラス内の区切り、Claude が間隔の検査を共通の購読処理に移す点で差し戻した。通常の Debug 実行体に再リンク後の `[rfd0232],[split_numeric],[skip_kmax],[per],[rfd0194_per],[learner_values],A completed positive*,[top_episode],[scalar]` は 55 件 58,997 検査成功（dqn-final.log）。勾配ノイズの間隔 -1 と 0 で診断が揃わないことを修正前に確認（interval-red.test.log）。
- 20時36分に 3 往復目を依頼。Codex、Claude とも実装計画・先行実装を OK と判定した。原文は `.scratch/rfd0232/review-20261219-2037.md` と `review-20261219-2034-claude.md`。Claude の各実行の表示額は 2.6937766、3.722572、4.1569262 USD、合計約 10.57 USD（サブスクの定価換算、追加請求なし）。Claude が実行できなかった差分・改行・BOM・リテラルの機械検査は実装側で実施した。根拠不足で見送った指摘はない。
- 課題 8e8678 は対応中・残件有り。wiki_support.py maps で課題一覧と 318_rl_core、324_dqn の派生区画を更新した。共有設定・bat は触らず、Runner を起動しなかった。実験終了後に稼働状況を再確認してから配布資材、日英の文書、短い Run の順に進める。

- 配布移行時の RFD 再確認で単一区間の β の指定を訂正し、実験不採用に合わせて §1・§3・§9 を統一した。Codex は 3 回とも OK、Claude は比較対象の曖昧さと比較の位置づけを指摘し、3 回目に OK。原文は .scratch/rfd0232/review-20261219-2106-rfd.md、2110 と 2112 の同名のファイル、各回の -claude.md。最後の表示額は約 1.45 USD（サブスクの定価換算）。

- 配布分のレビューで、DQN のトピック別まとめの優先度計算に旧名の短縮形が残っていたため、§2.5 と同じ per.eps に直した。RFD のサマリにも効果比較を行わない決定を反映した。

- RFD の改訂は 3 往復目、配布分の実装計画と実装は 2 往復目で Codex、Claude ともに OK。配布分の初回は計画が OK、実装が差し戻し。上の wiki 訂正と Python 3 本の検証を追加し、両者が設定の解決結果、現用文書の短縮形、効果比較の扱いを再確認した。根拠不足で見送った指摘はない。原文は .scratch/rfd0232/ の review-20261219-2112-rfd.md、review-20261219-2128.md、review-20261219-2136.md とそれぞれの -claude.md。配布分の Claude の定価換算は 2.50、3.10 USD（サブスク）。
- 追加の Debug 版 max も終了値 0。verify_runs.py の check を runs/run_20261219-210222_max にも適用し、3 指標が 12 回ずつそろうことを確認した。
- 開発者が指定した範囲で配布設定の移行と短い Run の確認を終え、課題 8e8678 を解決とした。A1（全数検査）のうち、既定キー検査の終了値は既存の課題 580f5d により 1 のままであり、RFD の受入全項目が通ったとはしていない。

- 配布分の範囲外で見つかった agent.txt の既存コメントだけを直すと開発者が選択。α の上限を 1 とする記述と Greedy の説明を改め、有限かつ非負で、1 のときは優先度に比例して抽選すると記した。

## 決まらなかったこと

- bat 11・12 番の過去の固定実行体と現用設定は混用できない。開発者の選択で混用対策の起票は見送った。既定キー検査全体の失敗は既存の課題 580f5d で扱う。

- TBO 有効時の Actor 近似と Learner の優先度の差は [課題 cb1300](../management/issues/issue-20261219-cb1300.md) を起票。固定入力に変更する前の再現値を検証欄に記録した。原因は未確認。
- 共通テストの Logger 件数の失敗は [課題 881930](../management/issues/issue-20261202-881930.md) に追記。余分な 2 件の文面は未確認。

## C++ 先行分の完了報告

共通 Replay と両 Agent の C++・単体テストを変更し、Debug ビルドと上記の検査を実施した。計画と先行実装は 3 往復目で Codex・Claude ともに OK。開発者が選んだ 2 件を記録した。配布移行と短い Run は [課題 8e8678](../management/issues/issue-20261219-8e8678.md) に残す。既存の実験終了後に設定を読み直すプロセスの有無を確認し、定数 β の指定と RFD の記述をそろえてから RFD 全体の受入を行う。

## 配布移行の完了報告

配布設定 5 本、指標の定義、bat 3 本、検証用 Python 3 本と日英の設計書、wiki を更新した。既定の max を維持する。既存設定の解決値を照合し、DropMerge の短い Run で 3 方式の動作を確認した。開発者の判断で実験には新方式を採用せず、学習効果の比較は実施しなかった。[課題 8e8678](../management/issues/issue-20261219-8e8678.md) は対応済みで解決し、wiki_support.py maps と headers で一覧と見出しを確認した。

配布分は 2 往復目に、α のコメントは 1 往復目に Codex・Claude ともに OK。α の制約と抽選の実装、コメント訂正前後の解決結果を再確認した。原文は .scratch/rfd0232/review-20261219-2142-alpha.md と同 -claude.md（サブスク定価換算 3.30 USD）。見送った修正要求、開発者の判断待ち、追加の起票候補はない。先行分の課題 cb1300 と 881930、既定キー検査の課題 580f5d は別に扱う。11・12 番の固定版では新設定を使えない。
