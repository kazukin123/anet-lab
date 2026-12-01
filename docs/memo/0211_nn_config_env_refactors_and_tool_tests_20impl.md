# RFD0211 実装計画　NN・設定・環境の整理と道具のテスト

## 概要

[RFD0211](0211_nn_config_env_refactors_and_tool_tests_10rfd.md) §8 の10課題を対象とする。修正は同 RFD の順に拘らず、比較に使う Debug・Release の Runner、DLL、設定を先に保存する。製品に変更を入れる前に NN・scaler・DropMerge の特性値を記録する。今回の基準には RFD0210 の変更を含む。

## 主な変更

- NN の6か所の走査、SN の式、名前順の parameter・buffer の対応を集約する。既存の演算順、GraphViz、診断、実行器を保つ。
- `Config::HasConfigValueOrChildren` を保護メンバとして加える。既定と非空の上書き接頭辞の完全キーまたは配下を、未読状態を変えずに調べる。DQN の gamma、同期間隔、skip 長の3か所に適用する。RFD0194 の監査も同じ変更について確かめる。
- 観測・報酬の clip と報酬の変換を共通化する。DropMerge の Step、幾何計算、果物走査、統計を分け、結果へ保持した盤面を aux 要求時に変換する。LunarLander の結果は構築中のみ環境へアクセスする。
- BTR、Optuna、Viewer に公開経路の試験を加える。設計210の日英のテスト一覧を更新する。

- `src/core/base/include/anet/test/rfd0211_characterization.hpp` と `src/core/base/src_testing/rfd0211_characterization.cpp` はテスト専用。NN、scaler、DropMerge が記録する型・形・値を比較する。`src/core/base/testdata/rfd0211/` の8 JSON は旧実装で観測した基準値。同じ場所の README に値の採取と検証方法を置く。設計120・130・200のテスト節から特性テストの資材を引けるようにする。
- `nn_impl.cpp` はコピー先を名前で引くたびに対を処理する。`nn_test.cpp` は後続の名前が欠けるとき、先行する parameter・整数 buffer の値と先に発生した例外を公開 API から確認する。

## テスト

公開面は `Network`・scaler factory・`SingleDiscreteEnv`・補助ツールの CLI・Viewer の HTTP と Edge 操作。優先する挙動は NN の演算と列挙順、clip の割合、4方式の DropMerge の遷移と結果保持、設定の未読検査と空キー、Viewer の予算超過後の Reload。最初の確認は NN の2 branch・spectral の特性テスト。旧実装で値を採取・固定したあと、旧実装で比較を通し、走査・SN・コピーの変更後に同じテストで照合する。scaler と DropMerge も旧実装の値の確定→製品変更→同じ入力で比較の順。その後で各対象の実装と同じ比較を行う。設定の追加試験を既存のスイートに含める。LunarLander の自動変数の試験は、旧 Env をリンクして Reset の `bad_weak_ptr` を確認し、変更後に Reset・Step と Env 破棄後の結果読み取りを確認する。最後に8構成の Runner を比較する。

1. 旧 Debug の NN（2 branch・Noisy・spectral/cap・整数 buffer）、scaler（5種類×clip 有無）、DropMerge（4方式×200 step）を固定値と突き合わせる。設定の既定・上書き・空接頭辞・未読検査と、自動変数の LunarLander の Reset/Step も試す。
2. Debug 全体を MSVC 開発環境でビルドし、全テスト実行体と Python の標準テスト、Viewer の Maven のテストを実行する。CLI 試験では独立した作業用コピーに誤りを入れ、追加試験で捉えるかも確かめる。
3. RFD0103 の短縮6構成、Atari btrsn と capall の2構成を比較する。設定ファイルと診断、時間・資源以外の全 scalar を比較する。Release の性能は正式 Run の稼働を確認して判断する。RFD §7 の検索、Viewer 本体のハッシュ、英訳元の blob、全レビュー項目で自己点検後、計画と実装の独立レビューを受ける。
4. 開発者が Edge で200 tag 以上の Run を4本重ね、下までスクロールして上に戻った際の近傍グラフを確かめる。

## 検証

リポジトリのルートで使うコマンド。Viewer だけ `src/apps/metrics-viewer` に移動して実行する。

```powershell
cmd /s /c 'call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 && cmake --build --preset x64-Debug --parallel 2 --target all'
cmd /s /c 'call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 && cmake --build --preset x64-Release --parallel 2 --target AnetRLRunner'
.\.venv\Scripts\python.exe -B .scratch/rfd0211/debug_tests.py
.\.venv\Scripts\python.exe -B .scratch/rfd0211/short_runs.py compare
.\.venv\Scripts\python.exe -B src/core/base/testdata/rfd0194/audit_config_messages.py --expected src/core/base/testdata/rfd0194/expected.jsonl
mvn -B test
```

## 前提

- 変更前の比較元は RFD0210 を含む Debug と Release の Runner および DLL。対象外の作業ツリー変更を保持する。
- 入口で DropMerge の観測を参照だけで保持できるかを確かめる。共有ストレージを書き換えられるため、aux 向けには独立した盤面が必要。

不在のあいだに推奨で採った。各行は問い、選択、理由を示す。

| 問い | 選んだもの | 理由 |
|---|---|---|
| U1（着手順） | Debug・Release と設定を保存し、特性値を先に採る | 同じ入力と旧実行体で比較する |
| U2（担当順） | 0210 完了後・0212 の前 | 同じ作業ツリーで変更が重なる |
| U3（NN 走査） | branch 順・block 順を保ち、実行器の空枠と DOT の順も保持 | 作成可能な構造で実行と描画の結果を保つ |
| U4（SN の式） | 行列化・σ・分母・無効判定・単位化を共通化 | 更新順と無効値、公開診断を維持する |
| U5（重みの写し） | 名前を引く順と即時コピーを保ち、lerp の単位を維持 | 非浮動小数 buffer のコピーと SN の再正規化を維持する |
| U6（設定の有無） | 既定と非空の上書きの完全キー・配下を読む前に調べる | 未読検出・WARN・既定値を保つ |
| U7（clip） | 統計を更新する呼び出しだけ割合を測り、共通の変換を使う | 読み取り時の同期と診断の更新を防ぐ |
| U8（DropMerge の進行） | 行動・物理反復・終了裁定・終了の記録を分ける | 乱数と frame 単位の加算順を保つ |
| U9（盤面の独立） | 結果が int8 の独立した複製を保持 | TensorDict::At が返すハンドルから観測を書き換えられる |
| U10（LunarLander の所有） | 結果生成時だけ Env を const 参照で読む | 結果へ生成時の値を写すため共有所有は要らない |
| U11（統計の集約） | 終了理由と ep_ 15 個をまとめる | Reset と結果作成で同じ範囲を扱う |
| U12（BTR 変換） | ゼロ評価行を挟む NPY を CLI で変換 | 欠測点以降の step のずれを検出する |
| U13（Optuna） | 2 seed の後者を失敗させ trial と保存要約を読む | 部分成功を成功 trial にしない |
| U14（Viewer） | 実際のブラウザ・ボタンと Java の分割符号化を試験 | 64 MiB と 250,000 要素の境界を通す |
| U15（一致・性能） | 8 構成を同 seed で比較し、正式 Run と競合する速度測定は保留 | 機能と性能の判定を混同しない |
| U16（範囲の外） | clip 無効時の違い、GetScalar の並び、対のキャッシュは保留 | 既存の診断・メモリ使用・更新費用を変えうる |
| U17（設計文書） | 設計210のテスト表に符号化試験を追加し英訳を追随 | 追加試験を実行手順から引けるようにする |

## 経過

- 未決表は開発者不在のあいだに推奨案を採用した。採用した前提は「前提」の表に記録した。

- 入口レビューは修正後 OK。Direct の行動列に列0・範囲外の DROP を入れ、他3方式は NOOP を含める。両接頭辞が空なら bare 指定は既定の完全キーに一致する。Viewer は遠方の先読みを Reload まで取り直さないことを試験する。Atari の性能は learn step 64〜256 の Actor・Env 込みの経過秒数を192で割る。
- DropMerge の観測は `SingleResetResult::state` と `SingleStepResult::next_state` から読め、`TensorDict::At` は同じ storage を指す Tensor を返す。独立した aux を維持するため上記の複製を選択した。
- 比較元の `.scratch/rfd0211/baseline-Debug` の Runner SHA256 は `E522FD7FBC0BF2EED8D75DEE81002447E3EE7FC67E59083227A5B730E20900B6`、Release は `78DE04207CD03005FA37E39712801BCD51BBEC86DD77F0F4C798FE2B8E178A17`。設定は同階層の baseline-config。Viewer 本体は JS `1A1C8F6D67A8AA5BEB77D1EC02F76DD54EFEC99D0D08A07DA37CDDBC6AA88432`、Java `01EF8FDF7610FDD26CF7697F364B6C601D27DBC3181D6849C479F3A43DD703EB`。
- 着手前の RFD0194 診断集計は終了値1。SIL の top_episode、Replay、TensorStore など対象外の診断が既に期待値と異なる。今回の3か所による差の帰属を確かめ、無関係な期待値の更新は行わない。

- 旧実装の特性テストで NN・scaler 72 assertions、DropMerge 812 assertions が成功。DropMerge は4方式で計800 step、全観測・全 aux・scalar・報酬・終了フラグを収録した。Reset と Step の観測を上書きしても aux の盤面が変わらないことも確認した。
- Atari capall は既存の組み合わせで特徴量512次元と IQN 射影2304次元が不一致だった。検証用の `AtariIQNTauProj512` にそろえ、旧実行体で23,248点取得した。この同じ設定を変更後にも使う。製品設定へ変更を入れていない。
- BTR はゼロ評価行の後の exp_step を500,000へ詰める作業用コピーで、評価5 tag の試験が失敗した。Optuna は失敗 seed を除く作業用コピーで trial が COMPLETE となり、期待する FAIL との不一致を検出した。両方とも実作業ツリーでは成功。
- RFD0194 の変更前後の集計を比較すると、`default_dqn_agent.hpp` 旧245行の `MakeDefaultConfigKey("learner.intrinsic.gamma")` を拾った `call` 1件だけが減った。診断は同じ完全キーを引き続き使い、新しい存在判定は監査が読み取りとして除外する。対応する期待値1件のみ削除した。既存の差は着手前のログ `.scratch/rfd0211/audit-before-drift.log` と照合する。

- ビルドは Visual Studio の `VsDevCmd.bat -arch=x64 -host_arch=x64` を呼んだ cmd 内で `cmake --build --preset x64-Debug --parallel 2 --target all` と `cmake --build --preset x64-Release --parallel 2 --target AnetRLRunner`。ログは `.scratch/rfd0211/full-debug.log` と `.scratch/rfd0211/runner-release.log`。
- `out/test/Debug/anet-core-base-test.exe "[rfd0211]"` は変更後も 86 assertions 成功。`HasConfigValueOrChildren` の判定と未読検出14 assertions を含む。監査の標準の `--expected` は引き続き終了値1。更新前後の不一致ログは全行一致。A6（設定診断の標準監査）の終了値0は既存差のため保留。
- Edge の容量不足後の Reload 試験は、window の凍結を尊重し、古い値を持つ代替 window をキャッシュへ入れるよう修正。単体の Maven 実行で1件成功、skip なし。全体は再実行中。
- 性能は12月1日0時時点で正式 Run `run_20261130-230057_mz_burda_sillb_s3`（PID 11672）が同じ機械を使用しているため保留。A14の Atari 更新速度と DropMerge 実時間は判定しない。

- Maven の通し直しは327件成功、失敗・skip 0。容量の閾値、Reload、Copy Name の2つの代替条件、分割復号・符号化の追加試験を含む。ログは `.scratch/rfd0211/viewer-suite-final.log`。AGENTS.md 指定の Python 7ファイルと BTR の追加試験は成功。ログは `.scratch/rfd0211/python-*.log`。
- 独立レビューで、SN の2比較入力が元の `run.@hard125` を継承していると分かった。この2構成だけ hard update を外し、`A2.model.soft_update_tau = 0.001` と `A2.model.hard_update_interval = -1` を明示した。旧入力の出力は `-hard125` の比較記録と `old-hard125-` の Run へ退避。scalar 定義 JSON の比較も加えた。
- 静的受入の検索件数、Viewer 本体の SHA256、設計210の日英の blob 照合は成功。実測は `.scratch/rfd0211/static-check.json`。
- LunarLander の旧 `LunarLanderEnv.cpp` と `.hpp` を `21992e20` から作業用ディレクトリに採取し、新しい所有の受入試験と Debug でリンクした。自動変数に対する Reset で `bad_weak_ptr` になることを再現した。コマンドは VsDevCmd を初期化した `.venv/Scripts/python.exe -B .scratch/rfd0211/lunar_before.py`、ログは `.scratch/rfd0211/lunar-before-build.log`。
- DropMerge の16フィールドは `DropMergeEnv.hpp:226` の `EpisodeStatistics` にまとめ、Env は374行、StepResult は `DropMergeEnv.cpp:107` で保持する。
- Release Runner の最終ビルドは終了値0（`.scratch/rfd0211/runner-release-final.log`）。初回の MSVC エラーは、終了理由の表が関数ローカルの定数配列を constexpr で参照していたため。キー定数を cpp の名前空間スコープに置き、同じ表の値と文言を保った。
- 初回 Debug は CMake の構成後に新しいテスト支援 cpp を加えたため、その回のリンクで新しいシンボルが解決されなかった。最終ビルドは GLOB の再検査で再構成し、`.scratch/rfd0211/full-debug-final.log` に記録する。
- LunarLander の変更後の Debug 試験は5 assertions 成功。自動変数へ Reset、Step の順で呼び、Env 破棄後も観測と aux を読めた。`.scratch/rfd0211/lunar-characterization-after.log`。
- SN の旧実行体の2 Run で解決済み設定は τ=0.001、hard interval=-1。btrsn は23,189点、capall は23,246点。RFD0194 の監査の不一致ログは前後で同じ SHA256 `863F57174590CB148A8DC04C0AB37FF13737D89ACD199A43CF63655107D37D5F`。

### 最終検証（2026-12-01）

- Debug 全ビルドと Release Runner が終了値0。ログは `.scratch/rfd0211/full-debug-final.log`、`.scratch/rfd0211/runner-release-final.log`。
- Debug の既定テスト実行体11本はすべて終了値0。core は729ケース・35,602 assertions 成功、既存skip 1。追加の `[rfd0211]` は core 87 assertions、DropMerge 4方式・800 step の812 assertions、LunarLander 5 assertions がすべて成功。DQN の既定スイートは設定3か所の既存テストを含む。追加で RFD0103 の Actor 構成、設定収集、RFD0084 の設定比較も成功。後2件には専用の環境変数が必要だったため、当初の未設定での失敗を受けて、保存した比較用設定と作業用出力先を渡した。RFD0084 は同じ凍結設定を2つの経路で読み、製品の前後比較には8構成の Run を使った。
- 8構成の時間・資源以外の scalar 225,577点、両方の定義 JSON の有無と内容、全 config 記録、WARN・ERROR が一致。GridMaze 27,382、LunarLander 24,496、Atari 23,229、DropMerge 30,747、GridMaze の skip 38,633、LunarLander の skip 34,655、Atari btrsn 23,189、Atari capall 23,246 点。結果は `.scratch/rfd0211/comparison.json`。
- 最終ソースの静的受入は終了値0。RFD0194 の標準監査の終了値1と内容は変更前と同じ。今回の正当な差分1件は期待値に反映済み。
- Maven 327件（Edge 含む）と Python の標準7本および BTR の追加試験を確認済み。BTR と Optuna の破壊検査は作業用コピーだけに適用。
- 残件は正式 Run と競合する Atari と DropMerge の速度測定、RFD0194 の既存の標準監査差、Viewer の開発者による目視。範囲外の候補は無効 clip の比率規則、scaler の GetScalar の並び、名前対応のキャッシュ。
- 独立再レビューは実装計画・実装とも OK。原文は `.scratch/rfd0211/review-impl-final.md`。実装・自己点検・前後比較を完了し、保留事項を残して RFD0212 へ進む。

### cc-review 再レビュー前の検証

- 後続キーが欠ける Network のコピーを調べる追加テストは、修正前の実装で 7 アサーション中 3 件が失敗した。先行する parameter と整数 buffer が更新されず、形状不一致より後続のキー欠落が先に報告された。ログは `.scratch/rfd0211/copy-order-before.log`。
- 修正後は `cmake --build --preset x64-Debug --parallel 2 --target anet-core-base-test` を上記と同じ VsDevCmd 経由で実行して成功した。`out/test/Debug/anet-core-base-test.exe "[nn]"` は 153 ケース・1,755 アサーション、`out/test/Debug/anet-core-base-test.exe "[rfd0211]"` は 4 ケース・94 アサーションが成功した。実行時は `OMP_NUM_THREADS=1` と `MKL_NUM_THREADS=1`。ログは `.scratch/rfd0211/copy-order-build-after.log`、`copy-order-nn-after.log`、`copy-order-rfd0211-after.log`。
- 設計120・130・200の日英に同じ検証資材へのリンクを足した。設計130の英訳には今回の追記と別の翻訳待ち差分があり、英訳したのはテスト節の検証資材への参照1行。設計130の翻訳元は `67330909040c8603eb2215dc6864ca9fcdcf0d23` を保持する。翻訳待ちは §2.2 の観測 spec へのリンク先、§2.3 の PPO の出力と Head の合成、部品表の `CompositeHeadFactory`、活性化の例の `Tanh`、末尾の学習基盤・PPO への参照。設計120・200の英訳は現在の和文と翻訳元の blob が一致する。
- Release の速度測定は再実行していない。下記の数値はレビュー対応前の結果。
- 次の再レビューでは、回帰テストの登録名を定数化して登録と例外の照合で共有した。VsDevCmd を通して `cmake --build --preset x64-Debug --parallel 2 --target anet-core-base-test` を実行し、`out/test/Debug/anet-core-base-test.exe "[rfd0211]"` の 4 ケース・94 アサーションが成功した。ログは `.scratch/rfd0211/copy-order-constants-final-build.log` と `copy-order-constants-final-test.log`。保存済みの Atari btrsn 新旧各 3 本の `config_data.txt` で A14 の実効キー2件を確認した。日英の検証資材リンク6本と翻訳元 blob 3件は `python -B .scratch/rfd0211/verify_review_translation_links.py` で確認した。

### 2026-12-01 Release の速度測定

- 比較には、着手前に保存した `.scratch/rfd0211/baseline-Release` と RFD0212 着手前に保存した `.scratch/rfd0212/baseline-Release` を使った。新旧の Run ごとに両実行体の SHA256 と実効設定を確認した。
- DropMerge は短縮比較の入力に `NZREP` の ε 指定を適用し、seed 1、8 lane、batch 16、評価停止、50,000 経験に固定した。変更前の3本の幅が中央値の2.72%だったため、5巡に延長した。変更前は 105.00、107.41、104.55、103.00、103.44 秒、変更後は 107.91、105.68、103.86、103.25、105.22 秒。変更後の中央値 105.22 秒が変更前の最大 107.41 秒以下となり、A14（速さ）の DropMerge 側を満たした。変更前の中央値は 104.55 秒。入力と集計は `.scratch/rfd0210-0212/performance-20261201-105035/211-dropmerge/` に保存した。
- SN は Atari qbert、`run.@btrsn`、IQN、128 lane、batch 256、RR1、BF16、評価停止で、soft update の τ が 0.001、hard interval が -1。learn step 64 から256の経過時間を192で割った。変更前は 51.703、52.068、51.797 ms/更新、変更後は 51.411、54.057、53.391 ms/更新。変更後の中央値が変更前の最大値を2.54%超え、A14（速さ）の NN 側は不合格。変更前の中央値は 51.797。実効設定は新旧で一致し、原因の切り分けが残る。入力、Run、集計は `.scratch/rfd0210-0212/performance-20261201-111407/211-atari-btrsn/` に保存した。
- 最初の捨て Run では既存の `run.@hard125` が τ を0にしていた。実効設定の検査で検出し、当該 Run を測定から除いた。訂正後は捨て Run から測り直した。最初の記録は `.scratch/rfd0210-0212/performance-20261201-105035/summary.json` に保存した。
