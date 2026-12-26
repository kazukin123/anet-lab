# BatchState の有効な行と DefaultDQN 実装メモ

## 概要

[RFD0225](0225_active_rows_in_batch_state_and_default_dqn_10rfd.md) の課題 edb222 と 0ae4e3 をまとめて扱う。既定は全行有効。行動選択と経験で独立に state.active を読む。

## 主な変更

- 受入 A7（無効行の値の影響）と A14（全行無効）は、動的スケールと固定スケール＋上位エピソード記憶の2構成に分ける。後者では外的・内的報酬の価値を分解する。両方とも running 正規化と内的報酬を使う。通常の Replay は Agent が公開する全件を、上位エピソード記憶は Agent の統計と独立した単体試験での抽出結果を比較する。

- rl.hpp の BatchState と単行への変換に active を足す。ReadActiveRows で bool の長さを検査し、RequireAllRowsActive で非対応の入口を保護する。呼び手と最初の偽の lane を示す。
- §6.3 の10か所で状態変更前に検査する。DefaultDQN の Actor は履歴参照、skip、エピソードごとの NoisyNet 保持、偽の行への強制行動を拒否する。偽の行の合法手マスクだけ全真にし、全 lane で推論する。
- Replay と上位エピソード記憶は元の lane 番号を保ち、偽の行の書き込みと終端処理を飛ばす。RewardScaler::Scale に省略可能な active を渡し、統計、割引和、clip 率を有効な行だけで更新する。
- DefaultDQNAgent::UpdateFromBatch で全偽なら処理を省く。観測の取り込みと内的報酬の採点には有効な行だけ渡す。内的報酬の学習量と抽選、rollout の境界と分配は §4 の累積式に従う。intake の件数不足で学習できず残量が1以上なら Agent ごとに一度警告する。Learner の加算量に有効行の比率を掛ける。
- NoisyNet のエピソード保持は LinearProjectionModule::HoldsNoiseForEpisode で設定の所有者が判定する。射影モジュールの公開宣言と実装に、この判定を追加する。return_std は抽出前に元の lane 数を検査する。
- 設計文書 010、110、150、200、212、216 の日本語版に契約と利用条件を記す。

## テスト

- Public interface / surface は BatchState の Clone・To・GetSingle・ToString・ReadActiveRows・RequireAllRowsActive、Actor の MakeAction、Learner の UpdateFromBatch、診断の Observe、ReplayBuffer の Push・SampleUniqueUniform、RewardScaler の Scale、Agent の GetScalar・GetTensorVector と出荷設定の Run。
- 優先 behavior は、行ごとの値の保持、非対応の入口での拒否、行動選択、遷移と統計の除外、学習回数と診断の一致の順とする。
- TDD 順序は以下のとおり。フラグの保存は Agent を使わない環境の呼び手にも独立して必要なため、最初に構築から単行の取得までを通す。行動時と経験時は異なる行を選べるので別々に通す。各挙動ごとに 1 テストを書き、失敗確認、最小実装、成功確認の順で進める。整理後は同じテストを再実行する。

1. BatchState の構築から Clone、To、GetSingle まで行の値を保つ経路を最初に通す。続いて表示、未定義、型と形の検査を確かめる。
2. 非対応の各入口、Actor の合法手、強制行動、制限と例外後の再利用を確かめる。
3. Replay の1段と複数段の遷移、報酬の統計と割引和、上位エピソード記憶を確かめる。
4. 内的報酬の各方式、Learner の更新件数、無効行の値を変えた場合と全偽の呼び出しを抜いた場合の診断と遷移を §8 に沿って比べる。

## 検証

変更前に基準の Runner をビルドして比較用 Run を採る。変更後も同じ手順で繰り返す。

```powershell
cmd /s /c 'call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 && cmake --build --preset x64-Debug'
```

- out/test/Debug の anet-core-base-test と anet-algo-{dqn,ppo,muzero,imagecls}-test で [rfd0225] と既定スイートを実行する。§8 の設計文書6本と検査呼び出しの検索を行う。
- LunarLander、GridMaze、DropMerge、Atari qbert を出荷 seed と deterministic で各1本、実効値を確認する。learn 1000 step で RFD0142 の指定2タグの件数が不足なら10000で再取得する。src/core/base/testdata/rfd0097/compare_metrics.py の exact_match を確認し、不一致なら原因を調べて停止する。

### 変更前の記録

2026-12-13、上記ビルドに `--target AnetRLRunner` を付けて成功。次のコマンドで各環境の試走と本走がすべて終了コード 0 になった。変更後は出力先を .scratch/rfd0225/after に替える。

```powershell
& .\.scratch\rfd0142\run-equivalence.ps1 -Runner apps/runner/bin/Debug/AnetRLRunner.exe -ConfigDirectory apps/runner/config -OutputDirectory .scratch/rfd0225/baseline
```

各本走の config/config_data.txt で seed 1、deterministic_algorithms と cudnn_deterministic がともに true、Atari は qbert と確認した。compare_metrics.py の read_run で両タグの件数を確認し、延長は不要。変更後の実効値も同じ。各環境ごとに .venv/Scripts/python.exe で src/core/base/testdata/rfd0097/compare_metrics.py を実行した。引数は baseline と after の同名の tmp_環境名ディレクトリ、--output は .scratch/rfd0225/compare-環境名.json。許容オプションなし。4 本とも終了コード 0、exact_match が true（下表の計 226,564 件）。

| 環境 | 終了 exp step | 比較対象件数 | TD 誤差 | 学習リターン |
|---|---:|---:|---:|---:|
| GridMaze | 130304 | 31348 | 497 | 496 |
| LunarLander | 39936 | 15649 | 122 | 78 |
| DropMerge | 281344 | 101593 | 997 | 875 |
| Atari | 455936 | 77974 | 998 | 1064 |

### 既定スイート

2026-12-13、上記の Debug 全ビルド成功。out/test/Debug/ の以下の exe を引数なしで実行し、全て終了コード 0。ログは .scratch/rfd0225/full2.log と full2-suites-実行体名.log。

| 実行体 | 成功件数 | 成功項目数 | スキップ |
|---|---:|---:|---|
| anet-core-base-test | 773 | 37936 | CUDA が利用できるため非搭載向け 1 件 |
| anet-algo-dqn-test | 439 | 163880 | なし |
| anet-algo-ppo-test | 42 | 1576 | なし |
| anet-algo-muzero-test | 14 | 1169 | なし |
| anet-algo-imagecls-test | 32 | 369 | なし |

テスト内の定数と列挙型の整理後にも全ビルドが成功し、基盤と DQN の [rfd0225] は各 6 件・8 件とも成功（full3.log、final-実行体名.log）。DQN の再実行は 439 件成功。基盤は seed 2727701011 で config_test.cpp:1940 と log_test.cpp:198 の 2 件が失敗した。既存課題 [881930](../management/issues/issue-20261202-881930.md) と同じ先行ログの混入があり、前者で Replay Push gammas count=0 のログを確認した。--rng-seed 2727701011 で再現し、同じ seed で ~[rfd0225] を追加しても同じ 2 件が失敗した。既定の再試行（seed 788454437）と --order decl は各 773 件成功、1 件スキップ。記録は full3-suites-実行体名.log、recheck-core-{seed,exclude,default,decl}.log。

### レビュー修正後の検証

2026-12-13、上と同じ Debug 全ビルドは終了コード 0（review3.log）。同じ 5 実行体を引数なしで実行した（review3-suites-実行体名.log）。

| 実行体 | 成功件数 | 成功項目数 | 終了コードと補足 |
|---|---:|---:|---|
| anet-core-base-test | 773 | 37938 | 0、CUDA が利用できるため 1 件スキップ |
| anet-algo-ppo-test | 42 | 1580 | 0 |
| anet-algo-muzero-test | 14 | 1173 | 0 |
| anet-algo-imagecls-test | 32 | 373 | 0 |
| anet-algo-dqn-test | 438 | 163976 | 42、既存の actor_beta が 1 件失敗 |
| anet-algo-dqn-test 再試行 | 439 | 163979 | 0、recheck-dqn-default.log |

DQN の seed 782412806 では、価値分解した 2 つの行動の違いを期待する既存の dqn_intrinsic_test.cpp の検査で、64 行とも同じ行動になった。引数 [actor_beta] --rng-seed 782412806 で単独実行した 5 回は全て成功（beta-1.log から beta-5.log）。引数なしの再試行は seed 3172685148 で成功。原因は未特定。既存の期待値は変えていない。

Runner の出力先を .scratch/rfd0225/reviewed にして同じ 4 環境で再実行し、試走・本走とも終了コード 0。seed と決定性、qbert を設定記録で再確認した。上と同じ compare_metrics.py で baseline と reviewed を比較し、全て終了コード 0、計 226,564 件で exact_match が true（reviewed-compare-環境名.json）。追加した抽選不足の WARN は 0 件。

- 2 往復目の指摘に従い、ヘッダの読み込み順とメンバの宣言順だけを変更した。改めて Debug の全ビルドを行い、上記 5 実行体に [rfd0225] を渡した。全て終了コード 0、17 件 897 項目が成功した（review4.log、review4-targets-実行体名.log）。実行時の処理とテスト内容は変わらないため、既定スイートと 4 環境の全件比較には順序変更前の結果を使った。

### 対象テストと検査の結果

- A2・A3（写しと検査）、A6（Replay）、A15（報酬）は anet-core-base-test。無効な行を挟んだ場合の n-step と、上位エピソード記憶での長さ、合計、終端、全件抽出を確認した（stored.log、6 件 215 項目）。A4（非対応の入口）は各 Agent のテスト。A11・A12（文書と入口）は git grep -F で BatchState::active が日本語版 6 本、RequireAllRowsActive( が PPO・MuZero・ImageCls で計 6 か所、Rainbow の実装で 1 か所。
- A5・A8・A13（行動と制限）、A7・A9・A14（無効行、単独利用、全行無効）、A16・A17（内的報酬と更新回数）は anet-algo-dqn-test（features2.log、8 件 557 項目）。テストの観測を Unscaled にし、正規化の統計が実際に得られることを確認した。
- 改訂後の A7(b)・A14(b)(c) を確認した。Agent は内部の Replay を公開しないため、Agent 同士は GetTensorVector で抽出可能な全件を公開された順で比較する。上位エピソード記憶は両 Agent の保存件数と遷移数が正で統計も一致することを確認し、全行無効の呼び出しを挟む別の単体試験において、公開の EpisodeReplayBuffer で全 6 件を SampleUniqueUniform で抽出し比較した。Agent 内の上位エピソード記憶から直接抽出してはいない。再確認には上記の基盤と DQN の実行体に `[rfd0225][active_rows][top_episode],[rfd0225][active_rows][learner]` を渡した。基盤は上位記憶 2 件 15 項目、DQN は Learner 2 件 546 項目が成功し、両方とも終了コード 0（accepted-実行体名.log）。
- 既存ファイル 39 本で BOM の変更なし。git diff --check、改行、用語、動的キャスト、TODO を確認した。繰り返すテスト用の識別子は定数と列挙型に整理した。

### 転送の見積もり

active 未定義なら追加の同期転送は 0 回。以下は GPU にあるフラグと観測を仮定した概算で、実測値ではない。CPU 上のフラグなら読み戻しは不要。128 lane でフラグ 128 B、行番号は最大 1 KiB。小さい転送 1 回を仮に 20 µs と置くと、Actor のフラグ読み戻しとマスクへの転送は各 1 回で 40 µs。経験は Agent、Learner、Replay、上位エピソード記憶で各 1 回読み戻すと 80 µs。さらに混在時、観測 1 種なら前後の観測、終了、打ち切り、報酬、内的報酬と診断用の行番号など 10 回程度の転送で約 200 µs。同じ TensorDict にある複数の観測は転送済みの行番号を共有する。GPU の先行処理待ちは含めていない。lane ごとの GPU 読み戻しは行わない。

## 前提

- 開始時点は f05a7ada。src に差分なし。Atari.txt の追加素材 @prev_action は選ばない。設定と bat は変更しない。
- ADR 0109 と CONTEXT.md に定義済み。4引数の構築を保ち、next_state.active は読まない。未定義時は同期を増やさず、定義時のみ呼び出し単位でまとめて読み取る。全真は従来経路へ戻す。
- 束ねる Agent、Env、Runner、外部から渡す step のスケジュールは対象外。仕様の未決なし。

### 実装上の判断

- D24（有効行の抽出）で推定器のエラーに出る行番号は 0 始まりの抽出後の番号。呼び手はその経験の state.active が真の lane を昇順に並べ、表示された番号で引く。例えば [偽, 真, 真] の行 0 は lane 1。未定義ならそのまま読む。推定器は元の lane を持たず、エラー文の解釈に依存させないため、例外自体は書き換えない。
- 同じく観測の取り込みでは、現行の FrameWithStatsUpdate が統計のみを更新し入力値をそのまま返すため、元の全行の観測を保存する。有効行を同じ値で書き戻すコピーを省ける。forwarder_test.cpp の Frame intake preserves the normalizer clip ratio without changing the frame でも確認する。将来ここで値を変換する場合は有効行へ戻す必要がある。
- §7.3・7.4（合法手検査）は呼び出し側で判定対象を整える。Actor では無効行のマスクを全真にし、経験では無効行を打ち切りの検査対象から外す。元の lane 番号を保ち、有効行の検査と後続の探索で同じマスクを使える。共有の ValidateLegalRows の引数は増やさない。
- 内的報酬の抽選不足は Fail-Fast 表の「ほかの設定や Run の形との組み合わせで効き目が無くなるか弱まる」場合に該当する。学習量が 1 回分に達しても抽選できなければ Agent ごとに 1 回だけ WARN を出す。変更後の既定 4 Run のログで exceeds active rows は 0 件。
- A14(c) の全件抽出は単一報酬で上位 6 件の単体試験。価値分解と内的報酬を使う上位 4 件の Agent では、統計が一致したまま上位記憶の個別の遷移だけが異なる場合を検出できない。開発者はこの制約を了承した。

## 経過

- 2026-12-13 計画を作成し、2件を対応中に変更。wiki_support.py maps は参照先不明の RFD なし。変更前の4環境の記録を取得した。
- 2026-12-13 計画承認後、BatchState、非対応の入口、Actor、Replay、上位エピソード記憶、RewardScaler、Learner の更新件数、内的報酬の抽選と蓄積を実装。各テストで変更前の失敗と変更後の成功を確認した。Debug の各テストを上記ビルドの --target で作成し、out/test/Debug の実行体にタグを渡した。ログは .scratch/rfd0225/ に保存した。
  - anet-core-base-test の [scaler],[rfd0225] は20件369項目成功（scale.log）。
  - anet-algo-ppo-test、anet-algo-muzero-test、anet-algo-imagecls-test、anet-algo-dqn-test の [rfd0225] で非対応の入口を確認（guards-anet-algo-*.log）。DQN はその後 [rfd0225],[rnd_rollout] で7件167項目成功（rollout.log）。
  - 統合テストを追加したところ、anet-algo-dqn-test の [rfd0225][learner] は Agent 構築で失敗。内的報酬を decomposed にしても動的スケールと上位エピソード記憶を併用できない（learner-red.log、learner-decomposed.log）。[RFD0201 の確定事項](0201_top_episode_memory_sil_lower_bound_10rfd.md) と [構築時検査](../../src/algo/dqn/src/default_dqn_agent.hpp#L132) による。受入 A7（無効行の値の影響）と A14（全行無効）の試験構成について開発者の判断待ち。
- 2026-12-13 開発者が 2 構成への分割を承認し、判断待ちを解消。RFD0201 の制限を維持して受入を改訂した。空の記憶同士が一致する場合を除き、改訂履歴に条件を明記した。RFD 改訂のレビューは Codex・Claude とも 3 往復目で OK。
- 2026-12-13 経験の打ち切り検査、報酬と内的報酬の採点、観測の取り込み、統合テスト、設計文書の日本語版 6 本を更新し、課題 2 件に対応内容を記録した。
- 2026-12-13 最初の実装レビューは両者とも計画と実装を差し戻し。テスト順と行番号の読み替え、合法手検査と観測の取り込み、警告の根拠、抽出方法の違いを追記した。return_std の行数違反は混在・全行無効の両方で再現し（width-red.log）、抽出前に検査するよう修正した。NoisyNet の設定判定、関数の配置、集成体、定数、PPO のエラーを直した。呼び手の識別、全真と未定義、表示の全文と診断を追加検証した。
- 2026-12-13 実行中の DQN テストに対するリンクは LNK1168（review1.log）。終了後の全ビルドは成功（review2.log）。Rainbow に開始フラグを続けて 2 回渡した追加テストが失敗し、2 回目を前の終了条件に合わせた。対象の 5 スイートは計 17 件 897 項目が成功した（review2-targets-実行体名.log の基盤・PPO・MuZero・ImageCls、rainbow.log の DQN）。
- 2026-12-13 実装計画と実装のレビューは Codex・Claude とも 3 往復目で OK。最後の確認はヘッダ順と宣言順、全ビルドと対象 17 件の結果。既定スイートと 4 環境比較は順序変更前の実行記録を使用した。根拠がなく見送った指摘はない。原文は .scratch/rfd0225/review-*-impl-*.md。
- 2026-12-13 課題 edb222 は残件無し、0ae4e3 は受入の検証に残件有り。A7(b) と A14(b)(c) の抽出方法を公開 API で確認できる範囲に変更するか、現行の条件を維持するかの判断待ち。工程末の候補は基盤の先行ログの混入（881930 への追記）と DQN の actor_beta の失敗（新規）。
- 2026-12-13 開発者が公開 API と Replay 単体試験を併用する案を選び、判断待ちを解消した。RFD の改訂履歴と A7・A14 の受入条件を更新した。コード変更はなく、上記 4 件の再実行で改訂後の条件を満たした。
- 2026-12-13 改訂した RFD と実装計画・実装のレビューは各通算 4 往復目で Codex・Claude とも OK。公開列と統計、独立した全件抽出が試験と一致すること、直接比較しない制約、再実行結果、課題判定と一覧の一致を確認した。両課題とも残件無し。wiki_support.py maps と git diff --check が成功した。

## 決まらなかったこと

検証中の別件は開発者の選択で両方記録した。DQN の actor_beta の失敗は [9798ca](../management/issues/issue-20261213-9798ca.md) に新規起票し、基盤のログ検査の再現条件は [881930](../management/issues/issue-20261202-881930.md) の事象に追記した。

## 完了報告

- 実施内容と変更ファイルは、BatchState の active、非対応の入口、DefaultDQN の行動選択と学習、Replay、報酬スケーラ、関連テスト、設計文書の日本語版 6 本、RFD と課題記録。対象の edb222 と 0ae4e3 は残件無し。
- Debug 全ビルドと対象 17 件が成功。既定 5 スイートは再試行を含め成功し、4 環境の 226,564 件が一致した。受入改訂後にも関連 4 件を再実行して成功。検証の条件と制約は検証節に記載した。
- RFD と実装計画・実装はそれぞれ Codex・Claude とも通算 4 往復目で OK。最後に公開列・統計と独立した Replay 単体試験の分担、課題判定と一覧を照合した。根拠がなく見送った指摘、開発者に確認を求める事項はない。
- 次の調査は上記 2 件に分けた。課題一覧とトピック別まとめの再生成が成功し、参照先不明の RFD は 0 件。
