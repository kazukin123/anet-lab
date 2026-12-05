# 上位エピソード記憶の SAIL項と margin 損失 実装メモ

## 概要

[RFD0216](0216_top_episode_sail_form_10rfd.md) の受入 1〜16 を実装する。記憶は既定で無効。有効にすると、記憶の行で通常の TD、SAIL で補正した TD、下限、margin 損失を組み合わせられる。対象課題は [fea3ad](../management/issues/issue-20261129-fea3ad.md)。

## 主な変更

- LearnerConfig、DefaultDQNAgentConfig、RainbowAgentConfig の設定を移行する。構文・値域は無効時も検査する。記憶が有効なら無損失の組、収益を使うときの予定付き γ を拒否する。Munchausen と下限は併用できる。
- dqn_math に SAIL項と margin 損失の計算を置く。Learner は、記憶の行だけ外的の目標の報酬側に SAIL項を加える。target の現在値は Munchausen の target モードで再利用し、ほかでは元の target の分位点抽選後に記憶の状態だけを評価する。skip の窓には加えない。外的 Q の分位点ごとに実空間に戻して平均し、完成した目標にだけ TBO 変換を掛ける。
- margin 損失と行動一致率には現在の行動選択値を使う。分解時は内的の値を detach して既存の β・TBO の合成に合わせる。損失の分母は混合バッチ全体。指標の分母は記憶行数で、行動一致は他の全行動を厳密に上回る割合。split でも下限と margin は外的の損失へ加える。
- 既存の metrics.scalar.@top_episode へ RFD §6.6 の生値5本と EMA 5本を追加する。構成または記憶行が対象外の更新では値を出さない。既定のプロファイルには加えない。
- 旧 learner.top_episode.mode の none は enabled=false、td は enabled=true と td.mode=plain、lower_bound は enabled=true・td.mode=none・lower_bound.enabled=true、lower_bound_td は enabled=true・td.mode=plain・lower_bound.enabled=true に移す。lower_bound_td.loss_weight を lower_bound.loss_weight に統合する。上書き時は継承元の下限設定にも注意する。agent.txt、LunarLander.txt、11・12番の bat、RFD0201 の受入スクリプト、RFD0194 の期待値を移行する。bat は CP932・CRLF を維持する。
- 設計216の日英へ数式・設定・拒否条件・指標、200の日英へ4キーと216への参照、設計一覧の日英へ概要を記す。旧キーの読み替えは本計画に記録する（CHANGELOG はリリース前に更新する運用）。用語と ADR 0102 は RFD 起草時に作成済み。

## テスト

- 対象は Agent の設定読み込み、実際の Learner の構築・Replay 更新・結果、既存の target 計算経路、Runner の実効設定と学習指標。
- 当初は新キーで下限と Munchausen を組んだ実 Replay 更新から着手する計画だった。実際の最初の RED → GREEN（01・02）は Munchausen 無効で、新キーの下限を通した。Munchausen と下限の併用は、構築の検査に続き、初回レビュー後に追加した QR の実 Replay 更新で確かめた。続いて設定の拒否境界（受入1・2・10）、SAIL の正・負・クリップと本体行（3）、Munchausen の加算（4）、分位点と同一 seed の IQN（5）、TBO（6）、価値分解（7）、skip 窓（16）、margin の数値・勾配・分母（8）、各指標の有無（11）の順に、挙動ごとに失敗確認から最小実装までを行う。
- 受入9の4本は設定と群判定のみ移行し、数値・演算・断定の種類を保つ。受入10の非有限・符号・無効時の組み合わせを個別に確認する。

## 検証

1. リポジトリルートから `cmd /s /c 'call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 && cmake --build --preset x64-Debug --target anet-algo-dqn-test'`。Debug の DQN テストで [dqn][top_episode] と関連スイートを実行する。Runner は同じ手順で x64-Release の AnetRLRunner をビルドする。
2. `.\.venv\Scripts\python.exe src/core/base/testdata/rfd0194/audit_config_messages.py --expected src/core/base/testdata/rfd0194/expected.jsonl`。期待値は §8.7 の完全キー規則と実際の診断呼出しに照合して手で変更する。受入9・13の差分制約と、§12 の残すファイルに限って旧名があることを git diff、git grep -l -F で確かめる。
3. 受入11の3構成を tmp workspace の同じ seed、上限300000 exp step で順次実行する。各 Run の config_data.txt から skip 有効・Munchausen 無効と各関心の値を確認する。全期間の metrics.jsonl で構成ごとに指定された全 tag の出現・不出現、終了 step とログの [W] ＋ top_episode が0件であることを確かめる。標準出力・標準エラー、試験ログは .scratch/rfd0216/ 以下に保存し、終了値と結果を記録する。
4. 設計文書6本を受入14に照合し、用語2件・ADR・日本語版と英語版のリンクを確かめる。自己点検後に独立レビューを依頼する。

## 前提

- 設定の既定は RFD §6.5 に従う。td.mode=plain、SAIL の α=0.9、clip は [0,1]、margin 幅0.1、各損失重み1。下限・margin は既定で無効。
- Replay の採用・抽選規則、記憶行の IS 重み1、内的・skip 損失と優先度更新から除く扱いは RFD0201 に従う。損失計算のための GPU からの同期読み戻しは行わない。追加の target forward は必要なときのみ、記憶行分（既定32/256）に限定する。
- 設定診断の期待一覧は RFD0194 §8.7 の対象外呼び出しとして、旧 lower_bound_td.loss_weight の1行を除き、td.sail.alpha・clip_min・clip_max、margin.width・loss_weight の5行を手で追加する。これらの引数は LearnerConfig の相対キーで、出力時に GetFullKey を通す（§8.1 の R5）。内部の seed 名は設定キーとは独立の名前を使う。
- 追加の target forward は IQN 用に分離した名前付き乱数列を使い、元の抽選が済んでから分位点を引く。NoisyNet の行対応表は記憶行数と束サイズが変わった時だけ作り直す。その時の既存 API による最大1回の同期転送は既定32個の int64（256バイト、事前見積もりは数十 µs / 変更）、定常時0回。
- 記憶行の結果指標は7個の float（28バイト）をまとめる。GetScalar が対象の更新結果を初めて要求したときだけ最大1回読み戻し、後続の購読は CPU キャッシュを使う。未購読時は0回。GPU の完了待ちを除く事前見積もりは数十 µs / 購読対象の更新で、負荷に依存する。Get と Compute の用法は既存の GetPrimaryRowCount、ComputeTopEpisodeLowerBound、ComputeTargetActionMean に合わせた。
- 実装の採否にユーザー判断を要する事項は0件。Montezuma の5群比較、環境別の幅と Munchausen の効果は次の実験で測る。今回の実装受入と効果判定は別に記録する。

## 経過

- 2026-12-02 グリル済みの RFD、現行の設定・目標計算・テストと ADR 0035・0101・0102 を照合した。11・12番の bat の実行は検出されず、別件 RFD0215 の性能測定を検出した。

## 検証結果

| 受入 | 手段 | 結果 |
|---|---|---|
| 1・2・10 設定 | `[dqn][top_episode][config]` を含む Debug テスト。非有限、符号、無効時の扱い、Munchausen・γ の組み合わせを確認 | 通過 |
| 3・4・5・6・7・16 SAIL | `SAIL shifts only memory targets in real space` ほか2本。正負の clip、Munchausen の各モード、TBO、QR・IQN、価値分解、skip・通常・記憶の行を比較。IQN は同じ seed で連続する2回の抽選を比較 | 通過 |
| 8 margin | 負・同点・幅に等しい・幅を超す差、単一行動、分位点平均（数式単体と QRLearner の混合バッチ更新）、外的・内的ヘッドの勾配、split・merge、TBO 原点の勾配を確認 | 通過 |
| 9 旧設定の互換性 | 指定4テストの設定と群判定を移行。期待値と断定は保持 | 4本とも通過。先読み1箇所の非決定的な失敗は下記 |
| 11 LunarLander | Release、seed 1、skip 有効・Munchausen 無効、3本とも Runner 終了値0 | 下表 |
| 12・13 移行 | 追跡ファイルへ `git grep -l -F` で2語を照合し、診断監査の期待差分も確認 | 一致42ファイルはすべて §12 の保存対象。診断監査277行一致、終了値0。変更は `top_episode.` の5行追加・1行削除 |
| 14・15 文書 | 216・200・一覧の日英6ファイルを照合。3つの翻訳元の blob と日付を更新。CONTEXT の2項目と ADR 0102 を確認 | 通過 |

| 構成 | Run（専用 workspace） | 出現した関心別 tag（各991件） |
|---|---|---|
| SAIL | `run_20261202-040218_tmp_rfd0216_sail` | 05〜10 |
| margin と通常TD | `run_20261202-040625_tmp_rfd0216_margin` | 09・10・21〜24 |
| 下限のみ | `run_20261202-041022_tmp_rfd0216_lower` | 01〜04・09・10 |

- 3本とも関心別の残りの tag は0件。Run のログに `[W]` と `top_episode` を含む行は0件。初回の集計は、終了直前のスカラー299776を終了 step とみなして失敗した。RunnerApp は次の束の先頭で実行終了を判定する。実効 `app.json` の exp_exit_step=300000・train_exit_step=−1、環境数256、最終スカラー299776、正常終了イベントを照合した。終了時の exp step は300032と求まる。
- Run の実行は `.venv/Scripts/python.exe .scratch/rfd0216/acceptance.py`。保存済み生ログの再検査は `.venv/Scripts/python.exe .scratch/rfd0216/postcheck.py`（終了値0）。結果は `.scratch/rfd0216/verified-{sail,margin,lower}.json`。実効設定と metrics.jsonl は同じ場所の `workspace/runs/` にある。
- Debug テストの経過は `.scratch/rfd0216/` の番号付きログに保存した。設定と Replay の RED → GREEN は 01〜04、SAIL は 05〜06（112検証）、margin は 07c〜10。初回レビュー前の Debug ビルドは `14-final.build.log`。同時点の対象テスト `out/test/Debug/anet-algo-dqn-test.exe "[dqn][top_episode]" --rng-seed 3388888439` は13件302検証通過（`16-final-focus.test.log`）。最終の TBO 原点テスト追加前の全体は405件162194検証通過（`11-full.test.log`）。
- 先読み有効時に、既存テスト `A completed positive episode contributes lower bound loss through DQN replay` の優先度合計の比較が断続的に失敗した（`14-final.test.log`）。変更前のコミット `32a5b799` の DQN と元テストを同じ Debug の依存ライブラリで独立にビルドし、同じ断定の失敗を再現した（`.scratch/rfd0216/baseline/repeat-1.log`）。先読みは Push を worker に送る一方、GetScalar はキューを待たず、2回の読み取りの間に通常 Replay の合計が動き得る。指定4本の期待値を保つため、同期方法の変更は別の課題候補とする。
- バッチ2本は CP932・CRLF、ほかの対象テキストは LF。既存25ファイルの BOM に変化はない。指定範囲の `git diff --check`、追加行の用語、既存の ADR の保持、C++ の宣言・名前・設定・計測・同期・テストの適用項目を点検した。

## レビューと再検証

初回レビューで、分位点 Learner の margin と下限・Munchausen の実 Replay 更新の検証、受入9の変更範囲、SAIL の入力 shape、設定の標準検査、識別子の参照について指摘があった。応答原文は `.scratch/rfd0216/review-20261202-0422.md`。

- 受入8の数式単体では境界・単一行動・分位点平均・TBO を検査した。追加した `Completed episodes train QR margins and lower bounds with Munchausen` は、Munchausen・下限・margin を有効にした QRLearner を構築して環境を走らせる。完了した正のエピソードを記憶から引いた混合バッチの更新で、下限損失が正になるときの margin を検査した。分位点の並びを2行動で逆にし、それぞれの平均が0と0.5、幅0.25のとき、記憶行の margin が手計算どおり0.75だった。構築だけを確認する設定テストとは別のテストである。
- 受入9の4テストを `32a5b799` の各本文と比較した。変更は設定と群を組む行、群を判別する条件式に限られ、`CAPTURE(mode, clip, weight)`、期待値の数値・演算、断定の種類を保持した。
- SAIL 計算の入力で Q [B,A]・行動 [B]・収益 [B] の対応を検査する。収益 [B,1] が受理されてしまうことを `22-review-red.test.log` に記録した。修正後は余分な次元と行数不一致をそれぞれ拒否する。モードの診断と margin 指標のテストは既存の名前付き定義を参照する。
- 設定監査は `check_default_leaves.py` を実行した。対象設定の指摘0件。全体では終了値1で、`apps/tools/metrics_viewer.py` の Dash 属性4行を設定代入として拾う。基準コミットの同じツール・入力でも、同じファイルの同じ4行・同じ4キーだけを検出した（`18-default-leaves.log`、`21-leaves-base.log`）。
- RFD0072 の `prepare.py prepare` と `prepare.py compare` は固定17入力・157検証通過。変更前後の現用7環境も `[rfd0093-config-snapshot]` で全キー・全文字列値を比較した。6環境では DefaultDQN・Rainbow の新旧キー各11件だけ、LunarLander ではそれらと新しい指標10件だけが変わった。計画から指定した全件の期待値と一致した（`20-compare.log`、`21-effective-checked.log`）。`out/test/Debug/anet-core-base-test.exe "[shipped_config]"` は8件955検証通過。RFD0194 の診断監査は277行一致。
- 修正後の x64-Debug DQN テスト・x64-Release Runner のビルドは成功。`[dqn][top_episode]` は15件308検証通過（`23-review-green.test.log`）。QR のテストデータを名前付きのヘッドに固定した最終オブジェクトでも、同じ15件308検証が通過（`27-final-focus.test.log`）。別実行では前述の先読みの優先度比較だけが失敗した（`25-review-focus.test.log`）。レビュー前の最終版では DQN 全406件162197検証が通過（`17-final-full.test.log`）。修正後の全体ログは `26-review-full.test.log`。最終 Release の再実行には `.scratch/rfd0216-finalruns/` を使う。

## 最終結果

- 再レビューは実装計画・実装ともに OK（計2回）。初回の6件を解消した。再確認したのは QRLearner の実 Replay 更新、SAIL の入力検査、受入9の差分、設定の全キー比較。開発者への仕様確認事項は0件。原文は `.scratch/rfd0216/review-20261202-0431.md`。
- x64-Debug の DQN 全体は **408件・162203検証通過**（`.scratch/rfd0216/26-review-full.test.log`）。QR ヘッドを名前で指定したテストデータで、対象15件308検証を再確認し、通常出力へ最終再リンクした実行体でも該当3件32検証が通過した（`27-final-focus.test.log`、`28-final-debug.test.log`）。
- 最終 Release でも3本とも通常終了し、再検査の終了値は0。各構成で必要な6タグがすべて出現し、対象外のタグと関連 WARN は0件。記録の最終スカラーは299776、256環境の次の束で exp_exit_step=300000 の終了条件に達した。

| 構成 | 最終 Release の Run | 各該当タグの件数 |
|---|---|---:|
| SAIL | `run_20261202-042640_tmp_rfd0216_sail` | 991 |
| margin と通常TD | `run_20261202-043008_tmp_rfd0216_margin` | 893 |
| 下限のみ | `run_20261202-043326_tmp_rfd0216_lower` | 900 |

各 Run の検査記録は `.scratch/rfd0216-finalruns/` の同名 JSON と `acceptance.log`、元データはその `workspace/runs/` にある。RFD0216 の受入1〜16を満たしたため、課題 fea3ad の AI 判定を「残件無し」とした。Montezuma の5群比較と環境別の幅・効果の判定は、本 RFD が定めた次の実験に残る。

工程末の課題候補は、先読み時の優先度テストの断続失敗と、既定キー監査による Dash 属性4行の誤検出。どちらも変更前に再現し、RFD0216 の実装と独立に対処できる。
