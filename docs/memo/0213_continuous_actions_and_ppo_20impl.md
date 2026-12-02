# 連続行動の受け渡しと LunarLander の PPO 実装メモ

## 概要

[RFD0213](0213_continuous_actions_and_ppo_10rfd.md) の U1〜U14 の暫定の既定で実装する。Env が範囲を定義し、PPO が変換前の標本を採点する。実行値を Runner と Trace に渡す。

## 主な変更

- Env の公開契約と Factory を離散・連続に分け、逐次・並列の結果格納と自動 Reset を共用する。連続の経験の形を修正する。
- Gaussian と tanh の分布、次元別の平均と学習可能な log 標準偏差を出す Head、Actor 出口の変換、rollout とメトリクスを追加する。
- LunarLander の物理・報酬を共用する薄い 2 つの Env を登録し、配布設定と設計文書を更新する。
- 離散の前後比較の後、末尾 bootstrap と離散 entropy を順に修正する。

## テスト

- **Public interface / surface**　直接バッチの Agent/Actor/Learner、分布の Sample・ComputeLogProb・ComputeEntropy、単体 Env と BatchEnv の Reset・Step、Runner の実画面と Trace、出荷設定を使う。
- **優先 behavior**　4 次元の行動を Actor から Env へ渡し、Learner で元標本を再採点する。各分布の解析値と勾配、各 Env の境界・燃料・終了、自動 Reset、Trace の表示値と矢印入力を上記の口から確かめる。clip と tanh は固定 seed の 40 rollout で Greedy の報酬の改善を確かめる。
- **TDD 順序**　直接バッチの 1 更新、分布と変換、単体 Env と GUI の順に失敗を再現して通す。監査 4 件は RFD §5 の順に修正し、離散の比較条件を固定する。

## 検証

MSVC を初期化してビルドする。

```powershell
cmd /s /c 'call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 && cmake --build --preset x64-Debug'
cmd /s /c 'call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 && cmake --build --preset x64-Release'
ctest --preset x64-Debug --output-on-failure
```

追加の受入はリポジトリ直下の PowerShell から実行する。GUI は Release の AnetRLRunner-gui-test ターゲットをビルドしておく。連続 LunarLander と既定設定を読み、学習の自動開始を無効にするテスト設定を明示する。

```powershell
& .\out\test\Debug\anet-algo-ppo-test.exe '[ppo_continuous_learn]'
& .\out\test\Debug\anet-core-base-test.exe '[shipped_config]'
& .\out\test\Debug\anet-algo-ppo-test.exe '[shipped_config]'
$env:RFD0105_UI_CONFIG = (Resolve-Path 'src/apps/runner/testdata/continuous_lander_trace.txt').Path
& .\apps\runner\bin\Release\AnetRLRunner-gui-test.exe '[rfd0105_ui_keys]' --success --out out/test-tmp/continuous-trace-result.txt
```

離散の記録は下の「離散の比較」の旧・新の Run フォルダを選び、親ディレクトリで次の形で比較する。環境変数 ANET_REPO_ROOT にリポジトリ直下の絶対パスを設定しておく。CartPole 初回の例を示す。

```powershell
python (Join-Path $env:ANET_REPO_ROOT 'src/core/base/testdata/rfd0097/compare_metrics.py') run_20261201-232555_tmp_cp_base run_20261201-235604_tmp_cp_a
```

変更前 Release Runner と変更後 Release Runner の同じ CPU・seed 1 の Run を rfd0097 の compare_metrics.py で比較する。離散 DQN/PPO の初回一致、末尾 bootstrap 単独の PPO 一致を順に確認し、entropy の修正後は差を記録する。連続 LunarLander は同一設定の seed 1〜3 のうち何本が目標に達したかを個別に記録する。

### 行動の同期転送の見積もり

単体 Env のバッチは Step ごとに CPU で全 lane の行動を検査する。今回の CPU 学習は device 間転送 0 回で、転送待ちは 0。CUDA Actor と CPU の単体 Env を組み合わせると 16 lane × 2 次元 × 4 byte = 128 byte を 1 step に 1 回、初回設定では 1 rollout に 1,024 回読む。1 回の同期が仮に 10 µs なら約 10.2 ms/rollout。これは待ち時間を仮定した見積もりで、先行する GPU 処理を待つ時間を含む実測値は取得していない。直接バッチ型 Env は行動を同じ device で使える。

## 前提

起点は feature/20261201-continuous-ppo、8b77dea4。開始時の git status は差分なし。変更前 Runner の SHA-256 は 75a3bdaa47673573150fbc6e00efc2982d678ff8aaf8f596b342ec12c2a2b8af。

|区分|固定した前提|
|---|---|
|既存コードで確認|単体 Env の基底は整数のみ。BatchEnv と Trace は tensor を運べる。rollout の行動は整数に平坦化している。|
|開発者が方向を示した点|単体は型別、方式は clip と tanh、既定は clip。未決の残りも推奨回答で進める指示を受けた。|
|実装計画へ固定|学習は元標本、画面と Trace は実行値。離散強制の連続への適用は拒否。上下限の等値を拒否。連続向け設定も単独検証する。|
|成績の判定|最後の Greedy 5 セッション平均が 200 以上かを seed 別に判定し、同一設定の 3 本全てで目標達成を求める。|
|範囲外|連続 Replay、SAC、Actor と Critic の別入力。既存の離散 Env と DQN の動作を保つ。|

## 経過

- 起点の Release Runner のビルド・複製とハッシュの照合に成功。CartPole PPO の比較用 Run は 32,768 exp step で正常終了した。
- LunarLander の試験設定から存在しない評価タグを除いた。配布の LunarLander_cpu.txt は QR で未定義の fusion を参照して構築に失敗したため、指定のもう一方の LunarLander.txt を CPU で実行する。

### モデル切替時の引き継ぎ

- 暫定 RFD の独立レビューは OK。連続分布・Actor・Learner、単体環境の共通処理、LunarLander の連続版・表示、設定と設計文書を実装した。実装の独立レビューはこれから。
- 4 次元の Agent 構築が離散専用の検査で失敗することを先に確認した。連続対応後は CPU・CUDA と clip・tanh の 4 通りで 52 検査が通った。この後で可視テストを直接 BatchEnv で動かす形に拡張し、分布・LunarLander・短い学習のテストも追加した。これらは改めてビルド・実行する。
- 変更前の離散 CartPole PPO と LunarLander DQN の CPU Run は正常終了。変更後の Release Runner をリンクした。Debug 全ビルドは一時停止の依頼を受けた時点で実行中。差分の空白検査は通過した。
- 再開時は実行済みビルドの終了結果を先に確認する。次に変更後の離散 2 構成を起動して R1-a（全点比較）を行う。比較が通った後に 04e3b4（末尾の価値計算重複）、R1-b（CartPole 再比較）、14fade（マスク付き entropy の勾配）、R1-c（最終比較）の順に進める。
- R2（連続 LunarLander の 3 seed）、全テスト、配布設定と Trace、課題ごとの判定、自己点検と実装レビューは未完了。b2a0b1（行動の形）と 006d9a（lane の処理を共通化）は実装済みで、受入結果は検証後に記録する。

### 離散の全点比較と連続 LunarLander の試運転

R1-a は起点の Runner と比較して CartPole PPO 3,247 点、LunarLander DQN 10,667 点が完全一致した。

連続版はこの照合に使った Release 実行体を固定し、CPU、clip、16 lane、100 万遷移で各条件を seed 1〜3 に適用した。全 Run で Greedy と抽選を各 30 セッション評価し、それぞれ最後の 5 セッション（各 5 エピソード）の平均を以下に示す。Run 名の末尾 1 は既定、2 は rollout 256・minibatch_count 64、3 は既定から value_coef だけを 0.05 に変更した。

|Run|Greedy|抽選|
|---|---:|---:|
|run_20261201-235950_tmp_lc1_1|138.732|119.603|
|run_20261202-000027_tmp_lc2_1|109.346|125.316|
|run_20261202-000027_tmp_lc3_1|131.787|127.502|
|run_20261202-000314_tmp_lc1_2|142.669|131.276|
|run_20261202-000314_tmp_lc2_2|139.499|133.849|
|run_20261202-000314_tmp_lc3_2|131.85|138.889|
|run_20261202-000611_tmp_lc3_3|118.501|123.155|
|run_20261202-000614_tmp_lc1_3|143.166|132.988|
|run_20261202-000614_tmp_lc2_3|131.59|130.967|

3 条件とも目標 200 に届いた seed は 0/3。既定の最終更新の entropy は 1.85〜1.98、approx KL は 0.0037〜0.0047、ratio clip fraction は 0.036〜0.054。main の端の割合は 0.292〜0.360、side は 0.328〜0.364 の範囲だった。上限の 2 回の再試行を実施し、配布設定には最初の条件を残した。

### 末尾の価値計算と離散 entropy の照合

|時点|比較元|比較先|結果|
|---|---|---|---|
|初回の離散 LunarLander DQN|run_20261201-232800_tmp_ll_base|run_20261201-235612_tmp_ll_a|10,667 点一致|
|初回の離散 CartPole PPO|run_20261201-232555_tmp_cp_base|run_20261201-235604_tmp_cp_a|3,247 点一致|
|末尾 bootstrap 修正後|同じ CartPole 起点|run_20261202-002008_tmp_cp_b|3,247 点一致|
|マスク付き entropy 修正後|同じ CartPole 起点|run_20261202-003724_tmp_cp_c|3,247 点一致、初出差分なし|

CartPole の比較対象列の SHA-256 は 3 回とも 658b8bd19820607b2ceedca71e1b462cbfc238e3ac3aeac2455962996b8feff1。最終の評価点も起点と同じ値だった。LunarLander の比較対象列は a8204ff109fc3972790489aeaf0ab480ea72d57835b0ffbfd8c300913be9e967。

先行レビューで共有 Actor の log 標準偏差が更新と競合する経路を修正した。Forward 中に次元数分を複製してから展開する。単体 Env の連続範囲と標準偏差の設定値の検査も補った。既存の DiscreteBatchEnvBase は離散 Factory を取る公開基底として維持し、共通の実装を新規の SingleBatchEnv へ移した。逐次・プールの離散クラスは引き続き DiscreteBatchEnvBase を継承する。

修正前のテストは末尾 Forward を 2 回計数し、マスク付き entropy は CPU と CUDA の全 12 検査で失敗した。修正後の直接バッチ更新・Forward 回数・確率の再採点・学習テストは合計 83 検査、分布と行動仕様は 27 検査、Runner の連続キーと Trace の GUI は 18 検査が通った。

### 連続 LunarLander の方策の測定値

各 Run の最終更新で測定した。平均と端の割合は実行値の集計である。当時の「標準偏差」は各ミニバッチ内の母標準偏差を算術平均した値で、rollout 全遷移の母標準偏差は元の記録から復元できない。レビュー修正後は全遷移の実行値から母標準偏差を計算する。

|条件|seed|entropy|approx KL|ratio clip fraction|main 平均|main ミニバッチ内標準偏差の平均|main 端の割合|side 平均|side ミニバッチ内標準偏差の平均|side 端の割合|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|既定|1|1.9769|0.0045|0.049|-0.4753|0.5704|0.3599|-0.0109|0.7385|0.3627|
|既定|2|1.8837|0.0037|0.0362|-0.4426|0.5522|0.2922|0.0074|0.74|0.3636|
|既定|3|1.8481|0.0047|0.0536|-0.4745|0.5403|0.3184|-0.0571|0.7193|0.3279|
|rollout 256|1|1.7782|0.0055|0.0649|-0.718|0.5139|0.6775|-0.1208|0.8509|0.6274|
|rollout 256|2|1.9394|0.005|0.0597|-0.7033|0.4896|0.5991|-0.1186|0.8929|0.728|
|rollout 256|3|1.5294|0.0051|0.0596|-0.5087|0.5279|0.3459|-0.0352|0.8031|0.4917|
|value_coef 0.05|1|1.9894|0.0047|0.0518|-0.4761|0.5594|0.3361|-0.0344|0.7603|0.4093|
|value_coef 0.05|2|1.8196|0.0047|0.0544|-0.4666|0.5507|0.3157|0.0024|0.7327|0.3453|
|value_coef 0.05|3|1.9928|0.0035|0.0331|-0.4762|0.5578|0.3383|0.0029|0.7307|0.3492|

### グリルで先に確認する 5 件

公開ヘッダの草案は RFD §7、単体・バッチ Env の契約は §4.1、分布と変換は §4.2 にある。

|優先|今回採った既定|別の案へ替えるときの変更範囲|
|---:|---|---|
|1 単体 Env|共通の Reset・問い合わせと、離散・連続それぞれの Step。同じ LunarLander の物理を 2 つの Env ID から利用する。|Step の引数を 1 種類にまとめる場合は、既存の単体 Env、Factory、逐次・並列の呼び出し元まで追随する。|
|2 行動の変換|clip を既定とし、tanh も選べる。rollout に変換前の標本を保存する。|変換方式を 1 つに絞る場合は設定、Actor の変換、Learner の再採点とメトリクスの意味を合わせる。|
|3 分布の口|抽選・決定値・log 確率を共通化し、tanh の entropy は現在の方策から引いて推定する。|entropy を全分布に必須とすると、推定用の標本の扱いを共通 API と Learner の両方で決め直す。|
|4 行動の形|連続行動を float32 の単体 [A]・バッチ [B,A]・rollout [T,B,A] とする。log 確率は次元間で和を取る。|lane ごとの行動オブジェクトを採る場合は、経験、rollout、バッチ Env、Trace の受け渡しを変える。|
|5 表示と強制|画面と Trace は Env に渡した実行値を次元別に示す。矢印による離散行動の強制は連続 Env で無効にする。|連続の手動操作を追加する場合は、次元別の入力 UI、強制行動の型、強制時の log 確率の扱いを決める。|

### 変更を分けて取り込む単位

1. 行動仕様の形（b2a0b1）。連続の [A] を返す契約と単体テストをまとめる。
2. lane の集計の共通化（006d9a）。終了数・自動 Reset・aux を逐次・並列でそろえた変更をまとめる。
3. 連続行動の本体。型別の単体 Env と Factory、PPO、LunarLander、Runner、設定、設計とテストをまとめる。
4. 末尾の価値計算重複（04e3b4）。Learner の変更を Forward 回数のテストと組にする。
5. 離散 entropy のマスク勾配（14fade）。分布の変更を CPU・CUDA の回帰テストと組にする。

共通のファイルは上記の単位で差分を分ける。末尾の価値計算とマスク勾配をこの順で適用すると、離散 PPO の 2 回の比較結果をそれぞれ対応付けられる。

### 設定・設計書の検証

- 配布設定の可視テストは 8 ケース 955 検査、固定 17 入力の全キーと文字列値の比較は 157 検査に合格した。
- 試運転の実効設定 823 キーと、配布設定の修正後の 829 キーを全件照合した。6 件の追加はいずれも選択元 A1 に移した NN 定義で、解決後の PPOAgent の値は同じ。既存キーの値の差はコマンドラインで指定した Run 名だけだった。
- 既定キーの静的検査は今回追加した設定の指摘が 0 件。既存の Metrics Viewer の Python 属性代入 4 件を設定の代入として検出する。
- 環境設計書は日英とも単体の Step・バッチの事前検証・LunarLander の連続制御と設定を更新した。翻訳元は 57f4e6302709d0bdfdb3bd52e6ccc2fb7989677a。日英の見出しの階層 29 件、コードフェンス 4 行、表 48 行が一致し、両方の相対リンクを確認した。
- 離散 CartPole の 32,504 遷移時点の実時間は起点 1.63 秒、連続対応後 1.96 秒、末尾の価値計算の修正後 2.89 秒、entropy の修正後 2.20 秒だった。いずれも 1 回の参考値で、合否は学習値と Trace の全点比較で判定した。

### 最終の受入と残件

|受入|検証結果|
|---|---|
|A1 離散の無回帰|LunarLander DQN は 10,667 点、CartPole PPO は 3 時点とも 3,247 点が起点と完全一致。|
|A2 分布|CPU・CUDA の解析値、tanh の数値微分、同じ実行値になる固定標本とマスク付き離散 entropy の検査を通過。分布・行動仕様は計 35 検査。|
|A3 単体 LunarLander|単体の噴射・燃料・境界と、逐次・スレッドプールの終了・自動 Reset・不正入力の検査で計 41 検査を通過。|
|A4 学習|内部に最適点がある環境で、clip と tanh ともに更新後の決定的評価の改善を確認。|
|A5 連続 LunarLander の成績|3 条件 × 3 seed のいずれも目標未達。最高の Greedy の最後の 5 セッション平均は 143.166。[本体の課題](../management/issues/issue-20261201-4ffeb3.md)に残件として記録した。|
|A6 直接バッチ・A8 表示と入力|4 次元の混合範囲で CPU・CUDA の更新と再採点を検査。連続設定で実行した GUI の記録は run_20261202-011506_tmp_lc_gui。実画面の main と side の両列を、同じ Step の実行行動と表示上の 4 有効桁まで照合した。矢印操作を含む GUI の 20 検査を通過。再現用の continuous_lander_trace.txt でも両列のセルと実行値の一致を確認した。Catch の --out で Runner による stdout の切り替え後も結果を一つのファイルに残せる。|
|A7 監査 4 件|行動の形、lane 処理の共通化、末尾の価値計算、離散 entropy を修正。末尾観測を共有 Body の Linear が処理した回数は更新で 1 回。同じ入力で意図的に 2 回推論した対照では 2 回を計数した。|

Debug と Release の全ターゲット、および Release の GUI テストをビルドした。PPO の対象 6 ケースは合計 376 検査に合格した。標準の Debug CTest は全 11 スイートを実行し、再検証を含めて 10 スイートがその起動方法で通過した。DropMerge は CTest の作業ディレクトリから既存の相対パスで基準 JSON 4 件を開けない。同じ実行体をリポジトリ直下から起動すると 35 ケース 4,043 検査が通った。core は初回の JSONL ログ検査と再実行の履歴ファイル置換でそれぞれ失敗し、最後の単独スイートは合格した。2 件が失敗した原因は確定していない。

連続 LunarLander の成績は、最初の離散照合に使った同じ Release 実行体で測った。後続のレビュー修正後は単体・統合・GUI の検証を行った。9 本の結果を同じ実行体で比較するため、追加の学習 Run は実行していない。成績を再検討するときは、既存 9 本の着陸・衝突・時間切れの内訳と報酬成分をまず調べる。別の起票候補は DropMerge の CTest 作業ディレクトリと、既存の LunarLander_cpu.txt から未定義の fusion を参照する件である。

暫定 RFD、実装計画、実装の独立レビューはいずれも OK。実装計画と実装は実装レビュー観点 86 項目に照合した。最終の修正要求は 0 件。

### 再レビューで確認した数値の境界

- 広い行動範囲では、上下限がともに有限でも差は float32 に収まらない。±3×10³⁸ の両端・中央の回帰テストが CPU・CUDA とも修正前に失敗した。境界を作る時点で差を調べ、必要な場合は倍精度で補間し、Env には float32 を渡す。
- 実行値の平均・母標準偏差・端の割合は rollout 全体で集計する。端の判定では Env に渡した値を倍精度で正規化する。1.0 と隣接する float32 を上下限にした回帰テストでは、修正前に実行値の全件が端にあっても割合 0 が記録された。
- 配布設定の exp_step は更新結果をもう一度平均する。有限な 2×10³⁸ と 3×10³⁸ の平均が出力から欠けたため、共通の MetricsLogObserverBase にも修正が必要になった。従来の float 加算があふれた時だけ並行して積算した倍精度の和を使い、通常の計算順と丸めを保つ。Observer のテストは NaN と無限値を混ぜ、実際に Logger の backend に届く有限な平均を照合する。
