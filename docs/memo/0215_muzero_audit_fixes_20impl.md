# MuZero の設定・訪問方策・学習診断・探索の検証 実装計画

## 概要

[RFD0215](0215_muzero_audit_fixes_10rfd.md) の5課題を扱う。出荷設定の探索、行動、勾配の結果を基準と照合する。

## 主な変更

- MuZeroAgentConfig の構築子で展開数と探索回数を読み、完全キー・値・下限を含む例外で構築を止める。
- MuZeroActor から訪問回数を方策と行動に変える処理を切り出す。通常の float の重みと総和を使用し、総和のオーバーフロー時だけ最大訪問回数を基準に計算し直す。
- MuZeroLearner は Replay の mask から有効な時点を数える。方策エントロピー、平均ターゲット価値、価値と報酬の平均絶対誤差に使う。学習の損失は従来の 1/K を使う。
- MuZero のテスト用の小さな Network と環境を共有し、Search と Learner のテストをライブラリ内に追加する。設定・Actor の検証は AgentFactory・Actor を通す。

### 共有する処理と呼び出し元

命名は同じ MuZero の `MCTSEngine::SelectAction`、基盤テストの `MakeNetworkForwardState`、`anet::GetOrFail` に合わせた。`SelectVisitPolicy` は根の辺から行動と確率を選び、`MakeState` はテスト用のバッチを作り、`GetFloatBits` は保存用に float の表現を取り出す。

| 変更前 | 変更後 | 呼び出し元 |
|---|---|---|
| Actor の MakeAction 内で訪問回数を累乗して選択 | MuZero の内部ヘッダが宣言する関数。訪問回数、温度、一様乱数に対する方策と行動を返す | MakeAction、訪問方策のテスト |
| Actor の既存テストが小さな3つの Network、行動2種、MetricsLogger を用意 | テスト用の共通準備 | 既存の Actor 検証、設定・探索・学習の追加ケース |

## テスト

0. 本番コードに触れる前に、固定入力の実 Actor・Learner に同じ CPU バッチを複数回渡し、各 lane の行動、各更新の名前付きパラメータと勾配を float のビット列で保存する。変更後の同じテストと全要素を比較する。
1. 展開数を0・−1にして Factory の構築が所定の文面で拒否することを確認する。修正前の失敗を記録し、検査を入れて通す。展開数1で初回学習の loss.total が有限になることを確認する。
2. 探索回数を0・−1にして同じ手順で検証する。探索回数1の実 Actor は各 lane の全成分が有限、方策の総和は1（公差 1e−6）。
3. 報酬0.5、価値2、等しい logit の Network で Search を3回のシミュレーションとして呼ぶ。根と辺・子の訪問回数、子の下の辺、Q 値1.375と1.5を厳密に検証する。現在の探索の動作を固定する。
4. 低温0.01での非有限値を再現する。訪問回数[2,2,0]で各重みが有限、総和だけが溢れる入力でも、方策の両方の正の成分と乱数に応じた2行動を検証する。温度1、0.05、0、同率最大、乱数0・0.5・0.999と有限時の既存 float 式を検査する。強制行動を適用する位置、探索時の乱数消費を照合する。
5. 終端1 step と終端のない系列を使い、一定報酬と割引率0でターゲット価値を固定する。初回 UpdateFromBatch の4診断を理論値と公差1e−5で照合する。混在する系列では同じ seed で同じ Push を受けた別の Replay から mask を読み、有効件数と時点平均に差があることを検査する。全標本をまとめた値と区別できる入力で、時点ごとの平均から4診断の期待値を独立に算出する。

## 検証

再実行はリポジトリのルートを作業ディレクトリにして PowerShell から行う。MSVC の初期化とビルドは同じ cmd プロセスで実行する。

```bash
cmd /s /c 'call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 && cmake --build --preset x64-Debug --parallel 4'
```

```bash
cmd /s /c 'call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 && cmake --build --preset x64-Release --target AnetRLRunner --parallel 4'
```

```bash
.\out\test\Debug\anet-algo-muzero-test.exe --rng-seed 215
```

```bash
.\out\test\Debug\anet-algo-muzero-test.exe '[rfd0215]' --rng-seed 215
```

固定入力では専用テスト `[rfd0215-equivalence]` を `--rng-seed 215` で選び、`ANET_RFD0215_TRACE` に未作成の出力ファイルを指定する。[変更前後の実行体の準備、2回の実行と全要素の比較手順](../../src/core/base/testdata/rfd0215/README.md) を参照。保存済みの今回の基準と最終の比較には次を使う。

```bash
fc.exe /b .scratch\rfd0215\seeded-trace-before.json .scratch\rfd0215\review-split-trace.json
```

- MSVC 環境を VsDevCmd.bat で初期化し、`cmake --build --preset x64-Debug`、`cmake --build --preset x64-Release --target AnetRLRunner`、`anet-algo-muzero-test.exe` の既定スイートを実行する。追加ケースは `[rfd0215]` でも実行する。
- Debug の GridMaze_muzero は同じ入力で基準2本を先に採取。Run と盤面の seed 1、batchrun、2048 experience、Torch 1スレッド、背景評価間隔5を実効設定で確認する。比較対象は全 scalar の各 step・値、config 全ファイル、WARN・ERROR の文面と順序。Run 名・パスとログ中のソース行を正規化する。Agent の設定は json/agent.json と json/MuZeroAgent.json もファイル全体で比較する。
- 基準どうしで揺れた 21_eval/ だけを変更後の結果を見る前に記録する。train の報酬・温度・損失4種と EMA は必要な点が欠けるだけでも比較不能とする。90_perf/、4診断、基準で揺れた tag を除いた一致を確かめ、4診断は各点の変更前後と比を別途保存する。設定と警告の差は記録して判定する。
- Release では同じ設定で捨て Run 後に変更前後を交互に3巡流す。起動から終了までの実時間と各 Run 最後の 90_perf/90_elapse_hour の両方を使い、変更後の中央値が変更前の最大値以下かを調べる。他の Runner と競合した場合は条件を記録する。
- 4診断の代入が gradient_scale を参照しないことと、完全キーを使う下限の診断2か所を検索する。差分の自己点検と独立レビューを行う。

## 前提

不在のあいだに推奨で採った項目を以下に記録する。

| 問い | 選んだもの | 理由 |
|---|---|---|
| U1 展開数 | 設定を読んだ直後に 1 未満を完全キーと値付きで拒否する。 | 有効な展開を1時点以上必要とする。 |
| U2 探索回数 | 探索回数にも同じ下限を設ける。 | 訪問を含まない方策が Replay に入るのを構築時に防げる。 |
| U3 訪問回数と温度 | 温度0.001未満は先頭から最大を選ぶ。探索時は元の float の総和が有限のとき同じ算術を使い、溢れた場合だけ最大訪問回数で割って累乗し直す。一様乱数は探索時に各 lane で1回だけ引く。 | 通常設定の丸めと乱数列を維持できる。 |
| U4 診断値の平均 | 起点から K までに有効な標本がある時点数で価値・方策の3診断を割る。報酬は直前の mask を使い、起点から K−1 までで数える。 | 終端後の padding を平均に含めず、学習に使う損失の式を保てる。 |
| U5 探索の検証 | CPU・行動2種・報酬0.5・価値2・割引率0.5・ノイズなしで3回探索し、根・子・孫の訪問回数と Q を手計算と照合する。 | 0.5、1.375、1.5 は float で厳密に表せる。 |
| U6 テストの配置 | MuZero ライブラリ内の既定テストで設定・訪問方策・探索・診断値を検査し、公開 API と内部ヘッダの通常の呼び出し口を使う。 | 本番の API を増やさず利用経路を通せる。 |
| U7 実装順 | 直前の Debug・Release を保存して基準を採り、展開数、探索回数、探索テスト、低温での溢れ、診断値の順に進める。 | 設定を先に保証してから探索値を固定し、意図して変わる診断値を最後に比較できる。 |
| U8 他の設定 | n_step、learner.batch_size、buffer.capacity など他の整数設定の下限は追加の課題候補として記載する。 | 起点の5課題から外れ、0以下の事象を個別に検証していない。 |
| U9 基準 Run | GridMaze_muzero の出荷設定を batchrun・2048 experience・Torch 1スレッドで実行し、Run と盤面の seed 1・背景評価を維持する。基準2回で揺れた背景評価 tag を先に確定する。 | 背景評価の到着順による揺れと、改修による差を区別できる。 |
| U10 文書 | MuZero の詳細を記載していない設計110・用語集は現行のままとし、課題の生成行だけを更新する。 | 設定・診断の詳細を定義する既存の設計記述がない。 |

[ADR 0080](../adr/0080-tests-read-own-library-internals-and-reach-other-libraries-through-public-headers-and-test-support.md) に従って内部実装は同じライブラリのテストから使う。[ADR 0087](../adr/0087-messages-name-config-keys-by-full-key-recorded-at-read-time.md) に従って、構築子が読んだ完全キーを診断に使う。

## 経過

- 2026-12-02 RFD0214 の最終実行体を基準として保存。SHA-256 は Debug `0C34DFDDFE0672FD6E9093655EF26DDF9281678C208CD6AB2E13E051F1970009`、Release `B649737F10833F22CA8BECA5855314CE644A9F59EF8BA496F112C8790E8770A0`。基準の設定7ファイルと入力、各 Run は `.scratch/rfd0215/` に保存した。

- 入口の初回判定は差し戻し。最初の試走の実効設定は run.seed=1・GridMazeEnv.seed_mode=process で、盤面の seed が未指定だった。これを比較から外し、以後の入力には GridMazeEnv.seed=1 を追加する。差し戻しの6件と修正は `.scratch/rfd0215/review-20261202-0247-rfd.md` と RFD の改訂に記録した。

- 入口レビュー2回目は検索の母集団を明確にする指摘1件。src・apps の追跡ファイルを再集計し、3回目に RFD は OK。開発者に判断を求める項目は0件。

### 個別の修正とテスト

ログは `.scratch/rfd0215/` に標準出力・標準エラーをまとめた。ビルド、テスト、比較の終了コードとログ末尾を確認し、点ごとの記録はファイルに残す。

| 実行順 | 変更前の観測 | 修正後の検証 |
|---|---|---|
| 展開数の検査 | `unroll-red.log` で0・−1とも例外が出ず失敗 | Factory が完全キー・入力値・下限を示す例外で止まる。下限1では初回学習の損失が有限。 |
| 探索回数の検査 | `sim-red.log` で探索回数の0・−1だけが失敗 | Factory が同じ形式で止まる。下限1では Actor の2 lane の方策が有限で和1。 |
| 逆伝播 | 探索実装を変更する前に確かめた。 | `search-green.log` で根・子・孫側の訪問回数、Q 値が手計算と一致。探索本体に変更なし。 |
| 低温での訪問方策 | 元の式を切り出した段階の `visit-red.log` で10検証失敗。未訪問の辺を含む [3,1,0] は NaN、[2,2,0] は3成分とも0。 | 累乗または総和が溢れた場合に再計算。通常の有限値では float の累乗・加算の順と乱数の使用回数を保ち、温度0の同率最大は先頭を選ぶ。 |
| 4診断の平均 | `diag-red.log` では訪問方策を含む5ケースが通り、診断ケースの10検証だけが失敗。混在系列の平均ターゲット価値は33.33988、独立算出では25.00491。 | Replay の mask をバッチ方向にまとめ、有効な時点数をデバイス上で数える。終端・継続の理論値、混在の各時点の期待値に絶対誤差1e−5以内で一致。 |
| 固定入力での行動・更新 | 最初のテストは Torch のグローバル乱数を固定できておらず採用しなかった。Runner と同じ `MasterSeedManager` に直し、変更前2回の出力が全バイト一致した。この2回は設定値の下限検査を追加した後、Actor・Learner の計算を変更する前に実行した。使用した展開数3・探索回数5はいずれも有効。 | 変更後も6回×2 lane の行動と、6更新それぞれの12個の名前付きパラメータ（重み88要素、勾配88要素）が一致。3ファイルの SHA-256 は `C0EAF23E77916E2C505543D994DB17015509ED8096A7449A5EF9DB0E281C83C4`。 |

- Debug 全体は `cmake --build --preset x64-Debug --parallel 4` が成功（`full-debug.log`）。`out/test/Debug/anet-algo-muzero-test.exe [rfd0215] --rng-seed 215` は6ケース110検証、フィルタなしの `--rng-seed 215` は13ケース1,165検証、明示的に選択した `[rfd0215-equivalence]` は1ケース156検証すべて成功。`ANET_RFD0215_TRACE` に保存先を指定し、`seeded-trace-before.json` と `seeded-trace-after.json` をバイト単位で比較した。
- 個別テストのほか、`git grep -n -F gradient_scale -- src/algo/muzero/src/muzero_based_agent.cpp` は定義1行・損失4行だけ、`git grep -n -F "expected >= 1" -- src/algo/muzero/src/muzero_proto_agent.hpp` は設定値を拒否する2行だった。
- 計測の追加負荷は Actor の探索時に重みの総和の有限性を調べる比較と、Learner の更新1回につき既存のバッチ×展開マスクに行うバッチ方向の any と2個の総和。CPU への同期や追加の推論はない。通常 Run の実時間は受入の速度測定で別途記録する。

### 自己点検と Run の進行

- Release は `cmake --build --preset x64-Release --target AnetRLRunner --parallel 4` が終了値0（`runner-release.log`）。テスト出力の勾配キーを1か所にまとめて再ビルドした後も、既定13ケース1,165検証、固定入力1ケース156検証が成功し、`final-trace.json` は上記と同じ SHA-256 だった。
- 実装レビュー観点を一通り照合し、ヘッダの名前空間取り込み、本番の動的キャスト、大文字 TODO、共有契約への製品名の混入を検索した。該当0件。直した情報の置き場は MuZero 内部の型と設定の読み込みで、追加の本番公開 API はない。入口レビュー済みの RFD を含む当時の15ファイル（実装依頼14＋RFD 1）を検査した。既存12の BOM は保持し、新規3を含む全15ファイルとも LF。C++ の変更行の識別子重複、差分の空白エラーは0件。領域の設計110と用語集に該当する設定・診断の説明はなかった。
- 初回の実装レビュー時点では固定 seed の基準 Run を実行中。通常 Run の比較と速度は以下の終了結果で判定する。`.scratch/rfd0215/validation_seeded.py` は比較用の基準を確定してから変更後を照合する。Release の捨て Run と3巡の各 Run の前後、実行中15秒ごとに競合を調べる。

### 初回の実装レビューへの対応

- 実装計画・実装はともに差し戻し。原文は `.scratch/rfd0215/review-20261202-0313-impl.md`。固定入力を独立のテストファイルに分けたので、比較用の3ファイルだけを旧版に載せて再実行できる。識別子を定数にし、2 lane・1 thread を指定初期化し、テスト用 Logger と Network の準備順をコメントに記載した。
- Debug の基準を2本とも seed 1で完了した組に限定する。新しい比較器は実効設定、元ファイルのハッシュ、基準2本の名前、合格済みであること、対象が背景評価の tag であることを照合する。失敗した試走の報告ファイルを合格済みの除外一覧から分離した。
- 最初の固定 seed の基準で、温度は experience 4〜2040を4刻み、損失8系列と診断4系列は148〜2040を4刻みで記録した。学習間隔は4 lane と背景評価の開始記録（学習5回で experience 168、470回で2028）で照合した。報酬と EMA は同時終端の lane を1イベントとして記録したエピソード番号0〜32のうち13・17・27を除く30点の列を固定した。個々の Run でもこの列を検査する。速度は終了2048・4 lane・間隔100に対して train step 1・100・200・300・400・500の全点を要求する。
- 比較器に異常を注入し、試走の除外一覧、学習 tag の除外、両側の全損失から同じ step 164を落とすケース、両側の報酬2系列から同じエピソード番号4を落とすケース、最終計測が500のところ400で終わるケースをすべて拒否した（`comparator-controls.log`）。
- 不在のあいだに推奨で採った判断。固定入力比較の手順は [所定の検証用 README](../../src/core/base/testdata/rfd0215/README.md) と本計画から参照する。U10（設計文書・用語集を編集しない）の指定に従い、設計110への索引追加は見送った。
- 不在のあいだに推奨で採った判断。低温時の訪問方策 d413e6 について求められた個別の `ANET_PROFILE_FUNC` は見送った。現行 CMake は Tracy・NVTX を既定で有効にし、範囲追加は新しい名前のイベントを各 lane の全 step で出力する（`src/core/base/src/profile.cpp` の `PushNvtxRange` と `ProfileRange`）。§5.1 にない実行時出力を増やすため、依頼書の決まり3を優先した。既存の MakeAction 計測と指定の Run 全体の速度比較を使う。

- テスト分離後のビルド `review-split-build.log` と既定スイート `review-split-default.log` は成功（13ケース1,165検証）。固定入力 `review-split-trace.log` は1ケース156検証が成功。検証欄の `fc.exe /b` は「no differences encountered」、終了値0だった。初回のレビュー以降に本番コードへの変更はない。最終の対象はレビュー16ファイルと入口の RFD 1ファイルで計17ファイル。

### 固定 seed の基準 Run

`run_20261202-025708_tmp_215_before2` と `run_20261202-030933_tmp_215_before3` を正式の基準とした。実効設定は両方とも Run・盤面 seed 1、4 lane、Torch 1スレッド、探索40回、展開数3、両方の終了設定2048。11系列4,362点と4診断の変更前の値がそれぞれ一致した。config の10ファイルと Agent の JSON 2ファイルは全行一致し、WARN・ERROR はいずれも0件。速度の最後の記録は両方とも train step 500。

2本の間で異なるのは `21_eval/02_policy_reward` と `21_eval/04_policy_reward_ema` のみで、各94点の最初の差は experience 1288。前者が −1.3599993 と −1.2699994、後者が −1.6739550 と −1.6691995。変更後の起動前に、この2つを除外する合格済みの組と両元ファイルの SHA-256 を `.scratch/rfd0215/seeded-reference.json` に保存した。

### 変更前の本体での固定入力テストの再現

最終の README の手順で旧版にテストを載せられることも確認した。基準コミット `1016c6b424cfa7a48ad700a2402bd8f6b324a9b2` から MuZero 本体4ソースと3ヘッダを読み、検証専用ディレクトリにコピーした。最終版のテスト用3ファイルと組み合わせ、現行 Debug の CMake のコンパイル・リンク設定、RFD0214 適用後の共通ライブラリで別の比較用 exe をビルドした。MuZero は設定検査も入っていない旧版のオブジェクトを直接リンクした。`[rfd0215-equivalence] --rng-seed 215` は成功し、`reference-probe/trace.json` と `review-split-trace.json` は全バイト一致（SHA-256 `C0EAF23E77916E2C505543D994DB17015509ED8096A7449A5EF9DB0E281C83C4`）。実行手順・記録は `.scratch/rfd0215/reference_probe.py`、`reference-probe.log`、`reference-probe/test.log`。

### 変更後の GridMaze の等価性

`run_20261202-025708_tmp_215_before2` と `run_20261202-032210_tmp_215_after` で全11系列4,362点（train 報酬・EMA 各30点、温度510点、損失4種と EMA4種が各474点）の step・値が一致した。config/ の10ファイルと Agent の JSON 2ファイルは全行一致。WARN・ERROR は前後とも0件。背景評価で事前に除外した2系列はそれぞれ94点。性能 tag は別に測定する。4診断は全1,896点で比を計算できた。

| 診断の tag | 点数 | 変更後÷変更前の最小 | 最大 |
|---|---:|---:|---:|
| `37_agent_learn/01_value_mae` | 474 | 0.749999940 | 0.750000000 |
| `37_agent_learn/02_reward_mae` | 474 | 0.999999881 | 1.000000000 |
| `37_agent_learn/04_target_v_mean` | 474 | 0.749999941 | 0.750000000 |
| `37_agent_learn/05_policy_entropy` | 474 | 0.749999966 | 0.750000000 |

判定は合格。点ごとの `tag,step,before,after,after_per_before` は `.scratch/rfd0215/diagnostic-ratios.csv`。合否と除外は `after-comparison.json`、各 Run の実効設定はその Run の config と json に残した。

### Release の実時間

捨て Run を基準・変更後で各1本実行したあと、同じ順に3巡測定した。全6本が2048 experience で正常終了し、最後の `90_perf/90_elapse_hour` はすべて train step 500。ほかの Runner との競合は検出されなかった。起動から終了までの中央値は基準39.092秒、変更後36.201秒で、基準の最大39.935秒以内。最終 train 時間の中央値は基準0.009878610 h、変更後0.009314166 hで、基準の最大0.010335000 h以内。変更後の2巡目は46.748秒かかった。判定は両指標とも事前に定めた3巡の中央値で合格。

| 巡 | 基準の実時間（秒） | 変更後の実時間（秒） | 基準の最終 train 時間（h） | 変更後の最終 train 時間（h） |
|---|---:|---:|---:|---:|
| 1 | 39.092 | 36.201 | 0.009878610 | 0.009314166 |
| 2 | 39.935 | 46.748 | 0.010335000 | 0.012166389 |
| 3 | 36.711 | 35.053 | 0.009504444 | 0.009061111 |

実行は `.venv/Scripts/python.exe -B .scratch/rfd0215/validation_seeded.py perf`。各サンプルの Run 名・時間・最終 step を `.scratch/rfd0215/performance.json`、実行順と終了を `perf-validation.log` に保存した。基準の Release 実行体は SHA-256 `B649737F10833F22CA8BECA5855314CE644A9F59EF8BA496F112C8790E8770A0`、変更後は `CD97EBACEEB0573F8798633356C21D3F67A6381F9A4861FC9BD4AC5DF23D76C5`。計画の命名例は宣言と定義に合わせて `anet::GetOrFail` に訂正した。

### 完了判定

受入A1〜A9（ビルド、設定の2下限、訪問方策、4診断、探索、等価性、速度、検索）をすべて満たした。2026-12-02の最終独立レビューで実装計画・実装はともに OK（`.scratch/rfd0215/review-20261202-0342-impl3.md`）。5課題は対応中、AI 判定は残件無し。新規の確認事項はない。U8（他の整数設定の範囲検証）は別の起票候補として報告した。レビューで求められた設計110の索引と個別の profiling range は上記の理由で見送った。
