# DQN の action_mask 実装メモ

## 概要

[RFD0222](0222_dqn_action_mask_10rfd.md) と [ADR 0108](../adr/0108-action-mask-is-read-from-the-latest-perception-row-and-a-row-without-legal-actions-stops-selection-but-zeroes-targets.md) に従い、DefaultDQN と Rainbow の行動選択・学習・診断で合法な行動だけを使う。設定は増やさない。

## 主な変更

- rl で ReadActionMask と ForcedActions::ValidateLegal を定義する。EvalRunner の EnsureEnvReset と IsActionLegal を使い、画面と Runner が順に強制行動を調べる。各 Runner は行動選択・経験受け渡しの例外に Runner 名・Env 名・actor_key を添える。
- Agent が Env の spec と Actor・Learner の系列の出どころを調べる。Actor と打ち切りの経験受入れで CPU 上の合法手を検査する。Q・skip・RND で bind しない mask だけを入力の警告対象から外す。
- DQN の方策は Perception の最新行で選び、行動の aux に bool の mask を載せる。継続できない skip は再判断する。Q ヒントの再計算にも同じ mask を使う。
- Learner は各局面の mask を hard・分位・Munchausen・価値分解・TempoRL、SAIL と margin に適用する。診断は指標ごとの対象行や合法な要素に絞る。
- RFD §9.1 の日本語設計 8 本と wiki 3 ページを更新する。

## テスト

- Public interface / surface は ReadActionMask、ForcedActions::ValidateLegal、EvalRunner の DoStep・IsActionLegal・EnsureEnvReset、Agent の構築、Actor::MakeAction、UpdateFromBatch・UpdateFromSamples、GetScalar、Replay の読み出し、評価画面のキーとクリック。
- 優先 behavior は違法手を選択・強制しないこと、空行での選択を止めて学習の目標では継続価値を 0 にすること、mask が無い場合の互換性。
- TDD 順序は公開の EvalRunner::DoStep で最初の強制を拒み、続く合法な強制で進む経路から始める。以降も一つの挙動ごとにテストを追加し、失敗を確認してから最小限の実装で通す。

1. 評価と共通 API、例外の文、画面のキーとクリック（受入 1・12・13・20・22）。
2. 方策と Actor の行動、ε の分布、最新行と skip、Agent の構築・経験受入れと Replay（受入 2〜6・14〜16・19・21・23）。
3. Learner と値の計算、Q ヒントと診断を固定値で照合する（受入 7〜11）。設計と wiki の検索、出荷設定の比較を行う（受入 17・18）。

## 検証

```powershell
cmd /s /c 'call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 && cmake --build --preset x64-Debug --parallel 5'
cmd /s /c 'call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 && cmake --build --preset x64-Debug --target AnetRLRunner-gui-test --parallel 5'
ctest --preset x64-Debug --output-on-failure
cmd /s /c 'call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 && cmake --build --preset x64-Release --target AnetRLRunner --parallel 5'
```

変更前後の Release で LunarLander・GridMaze・DropMerge・Atari qbert を出荷 seed、backend.@deterministic で学習 1,000 step まで実行。実効設定の deterministic_algorithms と cudnn_deterministic を確認し、src/core/base/testdata/rfd0097/compare_metrics.py の既定で全 scalar と trace を比較する。TD 誤差と学習報酬の件数が足りない環境は 10,000 step で再実行する。ログは .scratch/rfd0222/ に置く。

### 再実行の手順

リポジトリ直下の PowerShell で上のビルド後に実行する。テストは標準出力と標準エラーをまとめて `.scratch/rfd0222/` の各ログに保存した。GUI は非表示で終了を待って終了値を読み、出力とエラーを別々に保存した。長い処理は終了通知を待ち、進行が見えないときはログの末尾と CPU 時間を照合した。件数は Catch2 と CTest の末尾、比較は各 JSON の exact_match と counts で確認した。

```powershell
$env:PATH="$(Resolve-Path apps/runner/bin/Debug);$env:PATH"
out/test/Debug/anet-core-base-test.exe "[rfd0222]"
out/test/Debug/anet-algo-dqn-test.exe "[rfd0222]"
out/test/Debug/anet-algo-ppo-test.exe "[rfd0222]"
out/test/Debug/anet-env-dropmerge-test.exe
apps/runner/bin/Debug/AnetRLRunner-gui-test.exe "[rfd0222_ui]"
apps/runner/bin/Debug/AnetRLRunner-gui-test.exe "[rfd0105_ui_keys]"
ctest --preset x64-Debug --output-on-failure -R 'anet-(core-base|algo-dqn)-test'
```

比較に使う変更前の exe は 2a453b6e からビルドした Release を実装前に保存した。ローカルの検証用スクリプトは Git 管理外。実行のたびに出力先を分ける。起動時は `app.$=app.batchrun > P1`、`backend.$=backend.@deterministic`、`run.seed=1`、Atari は `E1.game=qbert`。開始確認は exp_step 128。その後の停止位置は表の環境順に 130304、39936、281344、455936。

```powershell
& .scratch/rfd0142/run-equivalence.ps1 -Runner .scratch/rfd0222/baseline.exe -ConfigDirectory apps/runner/config -OutputDirectory .scratch/rfd0222/old -LearnSteps 1000
& .scratch/rfd0142/run-equivalence.ps1 -Runner apps/runner/bin/Release/AnetRLRunner.exe -ConfigDirectory apps/runner/config -OutputDirectory .scratch/rfd0222/new2 -LearnSteps 1000
.venv/Scripts/python.exe .scratch/rfd0222/check.py old new2
```

### 実施結果

- 共通部と評価（受入 1・12・13・20・22）。Debug の `anet-core-base-test` と `anet-algo-ppo-test` の `[rfd0222]` がそれぞれ 4 ケース 38 検査、1 ケース 8 検査で通った。DefaultDQN の Eval と学習 2 種も実際に例外を発生させ、強制を拒む文と Agent から届く文を区別した。GUI の `AnetRLRunner-gui-test [rfd0222_ui]` で最初と実行中のキー、クリックを検査した。
- Agent と方策（受入 2〜6・14〜16・19・21・23）。`anet-algo-dqn-test [rfd0222]` で spec、履歴の出どころ、ε の抽選、同点、全行動が無効のときの停止、強制、skip の再判断、警告と bind、DropKeys、bool と int8 の系列、打ち切りを確認した。
- 学習と指標（受入 7〜11）。同じフィルタで、目標の行動選択と終端、合法手が無い場合の有限性、soft 価値と bonus、margin、Q の差と方策の診断を検査した。共通の計算を直接試す項目を含む。個別の構成を通しての検査と区別する。
- 変更前後の比較（受入 17）。上の Release ビルドと `.scratch/rfd0142/run-equivalence.ps1` を使い、短い起動確認の後、各環境で出荷 seed 1、学習 1,000 step に到達した。両側の実効値は 2 項目とも true。`.venv/Scripts/python.exe .scratch/rfd0222/check.py old new` で許容オプションなしの比較を行い、次の 4 件とも exact_match が true。件数の不足はない。ログは `old-runs.log`・`new-runs.log`・`old-new-*.json`。

| 環境 | 一致したレコード | 変更前の TD 誤差 | 変更前の学習報酬 |
|---|---:|---:|---:|
| GridMaze | 31,348 | 497 | 496 |
| LunarLander | 15,649 | 122 | 78 |
| DropMerge | 101,593 | 997 | 875 |
| Atari qbert | 77,974 | 998 | 1,064 |

- 文書（受入 18）。`rg -n action_mask docs/design docs/wiki` で DQN の選択・学習と共通処理を確認した。PPO の方策には適用しない。設計文書は日本語版を更新した。

### 受入条件と照合した値

| 受入 | 確認した経路と判定 |
|---|---|
| 1・2・23 | 共通の読み取りでキーの有無、各 dtype と形、行動数、両 Agent の spec 違反を確認。FrameStack、過去だけの Series、他の列からの改名、DropKeys を構築して判定。 |
| 3・4・5 | Greedy・ε・UQE・Thompson の選択と最小値の同点、ε とラダーの 1 万回の抽選を検査。4 枚の履歴で行動 2 が有効から無効、無効から有効になる 2 lane の選択と aux を照合。両 Agent が使う方策のテストと、両 Agent を構築するテストを分けた。 |
| 6・21 | DefaultDQN・Rainbow の学習用と評価用で全偽の lane 1 を拒否。打ち切りの例外前後に Replay の観測列が空で、有効な経験の後に空でなくなることを確認。done では受け入れ、合法な次状態でも終端なら報酬だけになることを Learner で照合。 |
| 7・9 | TD は online と target の順位を逆にし、通常の目標が 3.5 と 6、別の mask の窓末が 5.5 と報酬のみの 3 になることを実測。QR・IQN では Greedy と UQE で合法手の全分位から計算した損失を照合。分位平均と risk の選択が異なる QR の外的 bootstrap も検査。空行は終端の有無と hard・soft の両方を通した。 |
| 8・10 | ±1e6 を違法手に入れ、合法手の式で soft 価値と bonus を照合。1 Head の SAIL、合成で外的 5 と上位記憶で 10 の差、他の合法手が無い margin、通常と強制の Q ヒントを照合。 |
| 11 | q_gap の対象が 1 行と 0 行の場合、最大 Q の空行除外、churn の 4 要素、NoisyNet の同一の抽選、合成の 4 指標、full query ありの UQE と低い側の risk、行動別 margin・勝率、soft gap を確認。比較で違法手の値だけを変え、比較可能な指標は有限な値で照合。 |
| 12・22 | DefaultDQN と PPO を使う強制、Reset 前後の範囲と例外文を確認。強制の例外に actor_key が無く、Actor・学習の失敗と Pipeline 終了時の例外には文脈が付くことを確認。 |
| 13・20 | GUI のテスト用 Env で初回と実行中のキーとクリックを送り、拒否時の表示と step、合法手の再開、Reset 回数を検査。 |
| 14〜16 | skip の継続中に行動 2 が無効になると再判断し、Replay の窓が 1 で閉じた。bind と未使用の警告、DropKeys 後に行動 4 を選び強制後も状態の値が 9 になること、Env の強制検査が独立に残ることを確認。 |
| 17・18 | 上記の表と検索。修正後の Release でも全 226,564 件が一致（`new2-runs.log` と `old-new2-*.json`）。 |
| 19 | 本物の Perception の手前で Actor の履歴を記録して型と値を比較。Replay は別に 8 step を通し、今と次の 4 枚を打ち切りまで照合。どちらも bool と int8 で実施。 |
| 24 | 製品 Env による手動確認は「未決」を参照。 |

## 前提

- 実装開始時の 2a453b6e に RFD0142 の系列取得が入っている。Agent は has_stack_axis に従う。DropKeys で除くと Agent の検査も外れる。強制の検査は独立して Env の観測を使う。
- 同点は最小番号の合法手とし、埋め値を集計しない。学習で合法手がない行の値は 0、指標の集計対象が空なら NaN。mask がない場合は従来の乱数と演算を保つ。
- PPO の分布、Q の表示の印、新しい製品 Env、英訳は対象外。用語・ADR は既存の決定を使う。

## 経過

- 2026-12-12 未決事項の監査で判断待ちは 0 件。変更前の Release ビルドが成功し、比較用の実行ファイルを保存した。
- 2026-12-13 Q と RND で入力の選び方をそろえるため、Agent 側に MakeNetworkObservationSpecs を置いた。NN の一般的な警告は変えない。DQN と PPO の強制行動を同じ条件で試すため、テスト専用の Env と確認手順を既存の `anet/test/agent.hpp` と `src_testing/agent.cpp` にまとめた。機能カテゴリは 321_agent_core。既存の ForcedActions::Validate と同じく Validate は契約違反で例外を出し、Read は DefaultReplayBuffer::ReadSamplerScalar と同様に値を取り出す意味、Compute は ComputeTopEpisodeMargin と同じく計算、Select は SelectHardTargetAction と同じく候補の選択、Make は MakeActionSeriesSpecs と同じく値の作成に使った。
- 2026-12-13 最初の評価の強制、Pipeline の終了時の例外、方策と目標、診断、GUI の順に、変更前の失敗を確かめて修正した。例として、違法な行動を含めた q_gap が 49.625 になったケースは合法手に限定すると期待値の 0.625 になった。ログは `eval-red.log`、`exceptions-red.log`、`policy-red2-test.log`、`metric-red-test.log`、`ui-red-test.log`。
- 2026-12-13 Debug 全体の初回 CTest で EpisodeEvalObserver の終了ログの検査が旧形式を期待して失敗した。Runner 名と actor_key と元の例外が同じログにあることを検査し、単独再実行で成功した。

- 2026-12-13 初回 CTest は 8/11。上記の core に加え、DQN の既存 Rainbow 2 ケースが Flatten を未登録のまま使って失敗したため、各ケースで標準モジュールを登録した。DropMerge は CTest の作業場所から RFD0211 の相対パスの基準ファイルを開けなかった。リポジトリ直下から同じ `out/test/Debug/anet-env-dropmerge-test.exe` を実行し、全 36 ケース 4,075 検査成功（`drop-root.log`）。CTest の作業場所の変更は対象外。
- 2026-12-13 `anet-algo-dqn-test "[rfd0222],Rainbow Actor catalog*,RainbowAgent TensorDictFunction*"` は 14 ケース 503 検査成功（`targeted-test.log`）。行動 2 の残り 3 step を破棄したときの Replay の窓の上限 1 と、履歴の両方向の切り替えを含む。履歴は NN で int8 を 255 で割った後の入力、Replay は変換前の値と型で比較した。GUI の既存のテスト用 Actor に強制指定を反映し、`[rfd0105_ui_keys]` と `[rfd0222_ui]` がともに終了値 0（`u2-reg-test.log`、`u2-mask-test.log`）。反復中は配備済み DLL の再コピーを省いた Debug テスト用のビルドを使った。
- 2026-12-13 初回 CTest の失敗後、core と DQN の全テストを再実行して 2/2 成功（`ctest-redo.log`）。初回に成功した 8 本と合わせて 10 本が CTest で通り、残り 1 本がリポジトリ直下で通った。並び順で Flatten の登録が間に合わない 2 ケースは、今回のテスト追加で実行順が変わっても独立して動くようにした。評価終了時の検査は例外に文脈を足す決定に合わせた。
- 2026-12-13 初回レビューは Codex と Claude ともに差し戻し。テスト項目と実行記録を補い、強制行動、実データの形、診断の空行、soft 価値での極値を修正した。`rev-red.log` の失敗を再現した後、`review-green-*.log` で DQN 557 検査、core 41 検査、PPO 8 検査と GUI 2 件が成功した。宣言・命名・コメント、テストの置き場、Trace の列番号、設計 020 と 200 の例外条件も直した。

- 2026-12-13 指摘に沿って追加したケースを含む `anet-algo-dqn-test "[rfd0222]"` は 19 ケース 2,275 検査成功（`review-extra2-test.log`）。強制した lane と残りの lane でそれぞれ実際に選ばれた行動の Q を照合した。Debug 全体の再確認は `ctest-final.log` に保存。

- 2026-12-13 2 回目は Claude が OK、Codex が差し戻し。受入 7 では、違法手の値を最大にし、残る合法 2 手で分位平均と risk score の順位が逆になる入力を追加した。QR・IQN のそれぞれで Greedy と UQE の選んだ目標の全分位を照合した。受入 11 では mask と合法手の値を固定し、違法手の値だけを変えて policy churn、行動別勝率・margin、エピソード開始 margin が変わらないことを確認した。include 順とテストの名前空間も修正した。
- 2026-12-13 Debug 全体は 10/11 成功（`ctest-final.log`）。DropMerge だけが相対パスの問題で失敗し、同じ実行ファイルをリポジトリ直下から実行すると 36 ケース 4,075 検査成功（`drop-root-final.log`）。全体実行後に追加分を含めて再ビルドし、`[rfd0222]` で DQN 20 ケース 2,302 検査、PPO 1 ケース 8 検査成功（`review3-final-test.log`、`ppo-order-test.log`）。

- 2026-12-13 3 回目に Codex と Claude Opus 5.5 がともに計画と実装を OK と判定した。受入 7 の目標分位と受入 11 の診断、include 順、テストの名前空間を再確認した。policy churn の行動変更率は 2 回の実行結果を比較し、Q の差の 3 指標は各回で同じ期待値と照合した。見送った修正要求はない。原文は `.scratch/rfd0222/review-20261213-*.md`（Codex は 0145・0208・0216、Claude は 0137・0203・0214）。Claude の各回の表示額の合計は概算 15.63 USD。

- 2026-12-13 開発者の選択を受け、DropMerge の CTest の失敗を別件としてこの場で修正した。`src/env/dropmerge/CMakeLists.txt` で当該テストの作業ディレクトリをリポジトリ直下に指定した。修正前の `ctest --preset x64-Debug -R '^anet-env-dropmerge-test$' -V` は基準ファイルを読めず 36 ケース中 1 ケース失敗。MSVC 環境で `cmake --preset x64-Debug` を実行し、同じバイナリと同じテストコマンドで 36 ケース 4,075 検査成功。ログは `.scratch/rfd0222/` の `drop-red.log`、`drop-config.log`、`drop-green.log`。変更は DropMerge のテスト登録に限られるため、ほかの 10 本には全体実行時の結果を用いた。

## 未決

- 受入 24 の人によるキーとクリックの確認は mask を出す Env が製品に入った時点で行う。現時点では実施できず、完了判定から外す。

## 完了報告

- 実施内容　DQN の行動選択・学習・診断と評価時の強制行動にマスクを適用した。マスクのない 4 環境の比較で 226,564 件が完全一致した。CTest で失敗した DropMerge は上記のとおり修正して再確認した。
- 変更ファイル　「主な変更」の実装・テスト、設計 8 本、wiki 3 ページ、課題 eb08e5 と一覧、この実装記録。別件で DropMerge の CMakeLists.txt を変更した。
- レビュー結果　RFD0222 は 3 往復、別件は 1 往復でいずれも Codex と Claude が OK。別件では CTest の作業場所と読み込む相対パス、修正前後の結果を確認した。追加の修正要求はない。別件の原文は `.scratch/rfd0222/review-20261213-0221-codex.md` と `review-20261213-0219-claude.md`。Claude の別件の表示額は概算 9.64 USD、実装からの 4 回分の表示額の単純合計は概算 25.27 USD。
- 決まらなかったこと　受入 24 は「未決」のとおり。追加の起票はない。
- 判断してほしいこと　なし。
- 次にできること　対象 Env の導入後に受入 24 を実施する。
