# RFD0212 実装計画　DQN の行動選択・学習、RND、Replay の整理

## 概要

[RFD0212](0212_dqn_actor_learner_replay_refactors_10rfd.md) §8 の7課題を、現在の演算・RNG・ログ・設定・checkpoint の記録を保ちながら整理する。比較元には RFD0210・RFD0211 の実装を含む。

## 主な変更

- DQN の行動側で、診断の固定キーと添字付きの群、UQE の τ・score・探索、Actor の2つの設定を整理する。
- Learner で β を用いた Q の計算、Munchausen の forward と対象の出力、hard target の行動選択、capture の行範囲を共有する。
- RND の clip と待ちの扱いを統計方式へ移す。Replay の窓の走査を一つにし、公開 factory を `CreateSampleWindowRule` に移行する。既存の3 factory 名は現用コードと設計から置き換える。PER の14キーは表を正本とする。
- 設計150・200の日英を追随させ、ADR0036 先頭に新しい Actor 設定の対応を追記する。

## テスト

最初の優先度は `DQNActionInfo::GetScalar` の公開の読み出しで、行動側の診断を値・NaN・値なし・例外まで通して確かめる。挙動を維持する整理なので、特性テストは旧実装で通る期待値を置く。重複した固定キーだけは、故意に重複を入れたコピーのビルドが止まることを確かめる。

| 順 | 優先する挙動 | 基準を置く試験と、実装後に繰り返す試験 |
|---|---|---|
| 1 | 行動診断の値と欠測 | 公開の `GetScalar` で全グループを読み、特性テストを前後で通す。整理後は重複キーを MSVC が拒否することも確認する |
| 2 | UQE の問い合わせと探索 | 既存の policy・τ の試験にある seed、forward 数、行動、診断を基準に、問い合わせと探索を整理してから同じ試験と短縮 Run を通す |
| 3 | Actor の設定と Q ヒント | 既存の Actor・Munchausen 試験の Q ヒントと強制行動を基準に、設定の持ち主を分けてから期待値を保った試験を通す |
| 4 | Learner の合成 Q | 既存の値分解・診断試験の Q と誤差を基準に、合成の計算を一つにしてから同じ試験を通す |
| 5 | Learner の目標値 | 既存の TD・QR・IQN の Munchausen 試験の演算結果と forward 順を基準に、共通化後に同じ試験を通す。TempoRL の公開学習結果は4方式で通常の bootstrap の B 行を値で照合する |
| 6 | RND の待ちと倍率 | 3方式の INFO と既存の待ち・倍率・復元試験で基準を作り、統計方式へ移した後も同じ試験を通す。旧 checkpoint から新旧で再開する |
| 7 | Replay の窓と PER | 窓の既存試験と PER の3状態15キーの特性試験で幅と返り値を固定し、統合後に同じ試験を通す。新 factory の上限と種類の検査順も確認する |

## 検証

ルートの PowerShell で MSVC の環境を初期化してビルドする。

```powershell
cmd /s /c 'call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 && cmake --build --preset x64-Debug --parallel 2 --target all'
cmd /s /c 'call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 && cmake --build --preset x64-Release --parallel 2 --target AnetRLRunner'
.\out\test\Debug\anet-algo-dqn-test.exe "[rfd0212]"
.\out\test\Debug\anet-core-base-test.exe "[rfd0212]"
.\.venv\Scripts\python.exe -B .scratch/rfd0212/compare.py compare
```

Debug の DQN と core の既定スイート、名指しの既存試験、§7 の検索を行う。RFD0207の37、分解48、短縮6、窓3の Debug 比較と、Release の RND5・再開4の比較を行う。時間内に両側を検証できなかった構成は比較 JSON と報告で示す。正式 Run が稼働していれば、更新の速度測定は保留する。自己点検後に独立レビューへ出す。

## 前提

- 比較用の Runner SHA256 は Debug `37323D454931E0908EA1182FAE7A3D6E586A9DADDB7DBD07D9AF823063A0062B`、Release `840D46F1744EB735088C5DBE79387A134268166E4174546DD03878499B65BD0F`。各50 DLL と設定を `.scratch/rfd0212` に保存。
- `.scratch/rfd0207/inputs/` の37構成の入力と RFD0104 の条件を再利用する。比較は今回の全 scalar を対象にし、RFD0207 固有の指標削除の例外を使わない。
- 分解・RND の LunarLander 入力では SIL 無効の連鎖を使う。TempoRL の target capture は Munchausen target のとき offset=B、それ以外は0で、いずれも B 行を使う。

不在のあいだに推奨で採った。

| 問い | 選んだもの | 理由 |
|---|---|---|
| U1（UQE の問い合わせ・score・探索） | 下限と tail・点の条件から τ を作り、計算済みの入力から score と探索を行う。抽選済みの τ を使う条件を保つ | 乱数の順と、本数・明示診断時の違いを維持する |
| U2（行動側の診断） | 動的キーの群を従来順に参照し、固定の鍵は重複検査できる表から引く | payload が無いときの NaN・値なし・例外と、集計の順を保つ |
| U3（Actor の設定） | 行動価値の設定に Munchausen・TBO・分解と割引率を置き、Q ヒントの設定は有効無効と bootstrap の方式を持つ | 判断に使う設定と Replay へ送るヒントの責務を分ける |
| U4（RND の方式） | 方式のクラスに倍率の有効性、clip、ボーナスの待ちと通知を渡す | raw と whiten・variance feedback の現在の違いを維持する |
| U5（合わせた Q） | Learner の1関数にまとめ、DqnForwardExecutor の暗黙変換を廃止する | β・TBO・AMP と既存の呼び出し順を維持する |
| U6（分解の目標値） | Munchausen の出力選択、hard target と capture の記録を共通化し、既存の分布別計算を使う | TempoRL の先頭 B 行、target の後続 B 行、分解の行数検査を維持する |
| U7（Replay の窓） | 窓の走査とエラーを共有し、factory は種類と上限を取る。上限を先に検査する | 判断・行動変化・終端の検査順と CPU の整数比較を保つ |
| U8（PER の指標） | 既知の14キーを表にまとめ、sampler の5キーと未知キーの委譲を保持する | 優先度合計0と PER 無効の返り値を維持する |
| U9（未知の PER キー） | 現状の返り値を保つ | 値なしにそろえると WARN の時機が変わる |
| U10（RND の組み合わせ） | variance feedback と none の組み合わせは既存の挙動を保つ | 設定拒否や倍率の変更は今回の範囲外 |
| U11（実装順） | 行動の診断の特性試験、UQE、設定、合わせた Q、目標値、RND、Replay の順 | 公開経路と既存の差を作業前に試験で固定できる |
| U12（前後比較） | 旧 Debug/Release を保存し、94構成とRND5構成・4 checkpointの再開を同じ入力で比較 | 一致と未実施を区別する。分解と RND の設定は SIL を外す |
| U13（文書の追随） | 設計150と200の日英を更新し、ADR0036 の先頭に注記を足す | 現用の口と設計上の名前をそろえ、ADR の判断履歴を保持する |

## 旧名からの移行

| 旧名・旧引数 | 現用の呼び出しと移行先 |
|---|---|
| `CreateDecisionWindowRule`・`CreateActionChangeWindowRule`・`CreateEpisodeEndWindowRule` | 公開の `CreateSampleWindowRule` と `SampleWindowRuleKind::DECISION`・`ACTION_CHANGE`・`EPISODE_END` |
| Actor の `emit_actor_q_hint` と `actor_q_hint_config_` | 構築時に `ActorActionValueConfig` と `ActorQHintConfig` を渡す。ヒントの出力条件を `ActorQHintConfig::enabled` に入れる |
| `iqn_risk_query` | `MakeActionScores` と `SelectFromValues` の引数から廃止。IQN の経路では方策が持つ分布の設定を使う |
| `QuantileLearnerBase::SelectTargetActions` | TD、分布、値分解で `Learner::SelectHardTargetAction` を共用する |
| `per_scalar_detail::IsPerScalarKey` | 廃止。既知の PER キーは Replay の表から引く |
| `RndNoveltyEstimator::GetMultiplierClipping` | 統計側の `RndStatistics::GetMultiplierClipping` |

## 経過

- 未決表は開発者不在のあいだに推奨案を採用した。採用した前提は「前提」の表に記録した。

- 変更前の `[rfd0212]` は DQN 159 項目、RND と Replay 91 項目が通過。ログは `.scratch/rfd0212/baseline-dqn.log` と `.scratch/rfd0212/baseline-core-recheck.log`。RND の実測で `variance_feedback` と `none` の組では predictor の待ちだけが出た。旧 `UsesRawError()` は whiten と none の組だけを真にするため、`SuppressesBonus()` も誤差側の待ちを使わない。P15（組の現行動作）を訂正し、その動きを採った。


- 再現した検証用入力エラーに対処した。TD の train は ε-greedy に変更し、定数 ε は公開キー `.policy.epsilon` で指定した。TD と QR は skip 用の未使用出力を実在する `main_feature` に割り当てた。TD の V/A 枝は RFD0207 の比較入力と同じ `net.@qr` 配線につないだ。RND の累積・EMA・誤差収集では intake を 8 とした。両側とも同じ入力で比較する。失敗時のログは `.scratch/rfd0212` の各 preflight と Run フォルダに保存した。
- 本体とテストの最初の Debug ビルドで、既存の Munchausen テストに旧 `SelectTargetActions` の呼び出しが残っていて停止した。テストを共通の hard target の関数へ移し、期待値を保った。
- 固定キー表の `train_actor_snapshot_interval` を、すでにある `train_actor_snapshot_age` に置き換えた作業用コピーは MSVC の C2338（`Duplicate DQN action scalar key`）で停止した。本体の前後の SHA256 は一致。ログは `.scratch/rfd0212/actor-duplicate-probe.log`。
- 現用コード、設計文書で旧窓 factory の呼び出しは0件。Learner の合成 Q、hard target 行動選択、capture 行数エラーは各1件、capture offset の代入はリセットと設定の2件。RND の方式を調べる estimator の行は Save/Load の3件、predictor の閾値は Learn の1件。最大値の共通式は `dqn_actor.cpp:457` の `ComputeBestOtherAction`。episode 開始時の margin は679行、行動別 UQE margin は712行から呼ぶ。窓の dummy/上限エラーと PER の facade 9キーはそれぞれ1件。
- 01:25 JST に正式 Run `run_20261130-230057_mz_burda_sillb_s3` のプロセス `AnetRLRunner_ab11`（PID 11672）が稼働中だったため、速度の交互測定を保留した。

- 独立レビューを受け、Rainbow も PER が有効で初期優先度のモードが `actor_approx` の場合は Q ヒントを出すことを旧 `DqnComponentAssembler::CreateActor` と設定の読み取り箇所で確認した。U3（Actor の設定分割）と設計200を既存条件に合わせた。集成体の初期化はフィールド名で指定し、テストの順と優先する挙動を表にした。

- PER の3状態目を `actor_approx` の完成後に変更して14キーと未知キーを検査する。RND の待ちはバッチごとに INFO のレベル・文言・並びを検査する。変更前の実装と公開ヘッダーを作業用バイナリに組み直した再検証で、2ケース・108アサーションが通過した（`.scratch/rfd0212/baseline-expanded-r2/tests.log`）。
- RND の累積・EMA の初回は標準化の待ち12,800件、誤差収集は predictor の待ち12,800件の途中で保存する。旧 checkpoint からの再開で閾値に達することを各基準 Run の INFO で確認した。
- 比較の終了値は、全構成一致が0、実行失敗・不一致が1、成立した比較がすべて一致して残りに未実施がある場合が2。構成単位の証跡を `.scratch/rfd0212/comparison.json` に保存する。
- Learner の分布ごとの出力キー・行動値の平均・リスク score・外的方策に渡す値を、TD と分位点の Learner の仮想関数に置いた。行動の gather は既存の `GatherSelectedActionValues` を使い、Munchausen の forward・hard target の行動選択・capture への書き込みは基底で共用する。
- RND の待ちと Rainbow の Q ヒント条件について、訂正後の入口再レビューも OK。
- 更新後の core 既定スイートは732ケース・35,712アサーション通過、既存の1ケースが skip。変更後の `[rfd0212]` は3ケース・110アサーション、`[rfd0104]` は3ケース・282アサーション、`[rnd_warmup_count]` は2ケース・51アサーションが通過した。ログは `.scratch/rfd0212/core-*-final.log`。
- RND の初回5構成と旧 checkpoint からの再開4構成で、時間と資源を除いた584,927 scalar 点が一致した。各 Run は同じ実行用設定で8,704 experience。累積・EMA・誤差収集は再開でそれぞれの待ちを越えた。最終 Release Runner でも EMA 再開66,377点と誤差収集の再開66,883点が一致した。
- 比較の初回変更後 Runner の SHA256 は Debug `25297828EC288F230E88762A931A9BF836092D9725292C29166E46E2CF6814E4`、Release `28097EF388D807E64A7380193D8AB5CB5C11043D7EE0A544FBC9E5F9C0748F21`。レビュー対応後は Debug `1CFCF454C4AFBDB69DAB393A108FEAE797C94B4A4F186BA25C572048E546A2D8`、Release `22283F3C3ECFB8127E00D80B17B78B12036C95929E7A1EDECF58B9B665F3724A`。値分解はレビュー後の実行体で再比較する。
- 最終コードの Debug 全ビルドと Release の `AnetRLRunner` が終了値0（`.scratch/rfd0212/debug-final-all.log`、`release-final-recheck.log`）。テストは `OMP_NUM_THREADS=1` と `MKL_NUM_THREADS=1` で実行した。DQN の `[rfd0212]` 2ケース・167アサーション、TempoRL 関連28ケース・1,283、価値分解関連29ケース・15,323、Munchausen の指定タグ1ケース・112を確認した。TempoRL の追加試験は4方式で通常の bootstrap の B 行そのものを比較した。
- DQN の最終既定スイートは399ケース・161,986アサーションが通過した（`.scratch/rfd0212/dqn-default-final.log`）。該当タグと既定スイートを実行した5コマンドはすべて終了値0。

- 入口の独立再レビューは OK。分解・RND の入力から `run.@sil` を外し、使わない greedy 評価の schedule を生成から除く。初回 preflight の4構成は既存の評価タグが見つからず終了値1だったので、修正後の入力で同じ旧実行体を使う。


## 結果

- Debug の94構成のうち27構成、845,018 scalar 点、設定・Agent JSON・WARN・ERROR が一致した。各値分解モードを含む12構成は最終 Debug Runner で再実行した。未実施は既存入力31、値分解36の67構成。片側のみ、実行失敗、不一致は0件。未実施の設定における UQE、合成 Q、値分解した目標値の一致は未確認。
- Release の RND 5構成と旧 checkpoint 再開4構成は584,927 scalar 点が一致。最終版で再試験した EMA と誤差収集の2再開も一致。
- `.scratch/rfd0212/compare.py compare` の終了値は2。103構成のうち成立した36構成で一致し、67構成が未実施。全名称、実行の有無、照合の結果は `.scratch/rfd0212/comparison.json` と `.scratch/rfd0210-0212/report-20261130.md` に保存した。
- 速度の受入は下記の Atari qbert IQN で測定して合格した。価値の分解を有効にした構成の速度は別途測っていない。

- 最終の独立再レビューは実装計画と実装の両方が OK。原文は `.scratch/rfd0212/review-impl-final.md`。

### 2026-12-01 Release の速度測定

- 正式 Run の終了後に、着手前の `.scratch/rfd0212/baseline-Release` と最終 Release を比較した。RFD0207 で実測した固定入力と同じ構成（Atari qbert、IQN、128 lane、batch 256、RR1、BF16、評価停止）で、捨て Run のあと新旧を3巡交互に流した。実行体の SHA256 と各 Run の実効設定を照合した。
- learn step 64 から 256 までの実時間を192で割った結果は、変更前が 40.260、40.120、41.073 ms/更新、変更後が 39.896、40.188、40.771 ms/更新。変更後の中央値 40.188 が変更前の最大 41.073 以下となり、A12（速さ）を満たした。変更前の中央値は 40.260。入力、Run、集計は `.scratch/rfd0210-0212/performance-20261201-105035/212-atari/` に保存した。
