# DQN の観測転送・行対応表と Learner ごとの経験作成 実装メモ

## 概要

[0236_dqn_learner_realtime_10rfd.md](0236_dqn_learner_realtime_10rfd.md) の全件を扱う。評価関数から戻れば CPU 入力を使い回せること、元の遷移ごとのノイズ共有と計算順、既存の経験と更新を保つ。設定・保存形式・公開メトリクスや常設カウンタは増やさない。既存のプロファイルに、転送から待ちまでを含む評価処理と行対応表の取得の範囲を設ける。

## 主な変更

- `default_dqn_agent` で共有ロック内のフレーム選択後に定義済みの全キーを確認する。CPU から CUDA への転送があり、他デバイスが混ざらないときだけ、現在のストリームで非同期転送、末尾のイベント、推論の順に発行する。転送元を保持し、正常時と後続の失敗時はイベントまで、発行途中の失敗やイベント確認失敗時は対象ストリームまで待つ。完了を確認できなければ報告して続行を止める。他は従来の `To` を使う。
- `dqn_learner` で Munchausen 有効かつ target の場合に限って、現在・次・必要なら窓終端の組ごとに行数と総数を確認する。TempoRL の中間表を省く。既存の NN の検査を通った表を Learner に学習・Replay 診断別に各 1 枚まで保持する。デバイス番号を含む転送先、元の行数、組数で照合し、生成に成功してから差し替える。値と実行状態は再利用の対象外とする。
- 公開ヘッダ `rl.hpp` に、外部の子実装も上書きできる `virtual bool NeedsExperience() const` を足す。既定は true。false はその intake でその子専用の作業と更新の両方を省ける保証とする。利用例はテストに限り、Trainer と既存の実装は変えない。依存先を再ビルドする。
- 設計 010 の拡張点、110 の配布手順、135 の入力寿命、200 の転送と行対応、130 の表の検査を日英で更新する。関連課題 67333e・248df5・07db50 と一覧も更新する。

- RFD §5.4 の機能グループ内に補助型を 2 つ置く。転送中の例外でも待ちを抜かさないための `EvaluationInputTransfer` と、任意の表を誤って再利用しないよう規則的な表の照合と差し替えをまとめた `MunchausenRowMapping`。既存の NN の `SelectRows` と `GetIndices` では、別の CUDA ストリームで使用した直後に表が差し替わる場合も、実行中の領域が再利用されないように使用ストリームを記録する。

## テスト

1. 最初に `Learner` の公開契約を通して、親が 2 lane 分の経験を作り、子が不要と答えた回だけ作成・更新を省き、結果を順に返すところまで 1 テストで確認する。宣言のない状態で失敗を確認し、既定実装を加えて通す。既存の DQN・PPO と直列・パイプラインの通知も調べる（経験作成・通知、受入 A8・A9）。
2. `GetTensorDictFunction` の転送指定を確認してから実装し、同期転送で準備した同一デバイス入力と全出力を比較する。全キー・一部選択、型とデバイスの混在、通常・ページ固定 CPU への即時上書き、対象外と不正入力を確認する。部分転送時と後続処理の例外で待ちを確認する（観測転送、受入 A1〜A3）。
3. 学習と診断のターゲット計算で表の構築回数を記録し、繰り返しでの失敗を確認して用途別の保持を実装する。TempoRL の余分な構築、行数・デバイス違いと不正形も順に検証する。毎回検査する表との比較に既存の各方式・分位点・マスク・価値分解・SAIL・NoisyNet のテストも使う（行対応、受入 A4〜A7）。

新しい振る舞いごとにテストを 1 件書いて失敗を確認し、最小の変更で通してから次に進む。回帰確認には同じ入力・初期状態で RFD §6 の比較条件を使う。

## 検証

リポジトリルートで MSVC を初期化してビルドする。対象テストから始め、依存先の再ビルドと回帰テストへ広げる。

```powershell
cmd /s /c 'call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 && cmake --preset x64-Debug -DCMAKE_TOOLCHAIN_FILE=C:/dev/vcpkg/scripts/buildsystems/vcpkg.cmake -DwxWidgets_DIR=C:/dev/wxWidgets-3.3.3/install/lib/cmake/wxWidgets-3.3'
cmd /s /c 'call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 && cmake --build --preset x64-Debug --target anet-core-base-test anet-algo-dqn-test anet-algo-ppo-test'
out\test\Debug\anet-core-base-test.exe "[trainer],[row_mapping],[rfd0236]"
out\test\Debug\anet-algo-dqn-test.exe "[rfd0236],[munchausen],[replay_fit]"
out\test\Debug\anet-algo-ppo-test.exe
```

### 実行記録

上記の構成と Debug ビルドを使用し、ビルド並列数は対象に応じて調整した。標準出力と標準エラーは `out/` のログへまとめ、終了コードと末尾、失敗行だけを確認した。長い実行では終了待ちを使い、必要時に Ninja の完了数・コンパイラの CPU 時間とメモリも確認した。

- `out/test/Debug/anet-algo-dqn-test.exe "[target_mapping]"` で学習と診断の作成回数を比較。4 条件の失敗から 12 assertion 合格へ（`green-map-test.log`）。診断 3 件・学習 2 件の 2 周と続く学習 1・1・2 件で、新規作成は順に 1・1・0・0・1・0・1 回。PER 併用の未抽選・抽選済み・学習バッチの診断と学習は 1・0・1・1 回、次の周は 1・0・1・0 回。TempoRL の学習と診断は 3 組と 2 組を初回だけ作成した。
- `out/test/Debug/anet-algo-dqn-test.exe "[target_mapping],[munchausen][capture]"` は行数の違いを見逃す 5 箇所を確認後、窓終端の有無、組ごとの件数、総数の上限、全キーの行数とデバイスを照合して 5 件・741 assertion 合格（`red-groups-test.log`、`green-groups-test.log`）。CPU で通常・TempoRL と全 4 方式を、行対応表を作り直す比較元と 3 回ずつ照合した。NoisyNet の対象行の特徴・時計・ターゲット、同じ遷移内のノイズ共有を確認。CUDA では別ストリームでの使用と差し替えも確認した。CUDA 番号だけの違いは転送の選択・表の照合で確認した。
- `out/test/Debug/anet-core-base-test.exe "[row_mapping],[rfd0236]"` は 6 件・158 assertion 合格（`rows-test.log`）。NN の任意の行番号の検査、変更からの保護、CPU と CUDA で再転送がないこと、2 lane の経験配布を確認。
- 行対応の変更前後に環境変数 `ANET_RFD0073_BASELINE_DIR` をそれぞれ `out/target-before`、`out/target-after` の絶対パスに設定し、`out/test/Debug/anet-algo-dqn-test.exe "[replay_fit_baseline]"` を実行。各 160 assertion 合格（`target-before.log`、`target-after.log`）。CPU の TD・QR・IQN、4 方式、TBO・PER・リスク指定の 80 条件。各 4 更新分の評価値・分位点・特徴・TD 誤差・診断・パラメータ・バッファ・乱数状態などのバイナリを Python の `Path.read_bytes()` で名前と内容まで比較し、80 ファイルすべて一致。
- コード上で、評価入力の待ちが選択したストリームの転送末尾のイベントまで 1 回であること、共通の `To` の既定が false のままであること、再利用する表を既存の検査と転送に成功した後だけ差し替え、失敗を伝播することを確認した。


- `cmake --build --preset x64-Debug -j 5 --target anet-algo-imagecls-test anet-algo-muzero-test AnetRLRunner-gui-test -- -k 0` も上と同じ MSVC 環境で成功（`deps.log`）。ワークツリーにある Runner 本体・テスト用派生も再ビルドした。Debug の `anet-algo-imagecls-test.exe` が 32 件・373 assertion、`anet-algo-muzero-test.exe` が 14 件・1173 assertion 合格（`suite-imagecls.log`、`suite-muzero.log`）。別リポジトリなど、このソースツリー外にある派生実装のビルドは含めない。
- 転送・学習停止・蓄積は `anet-algo-dqn-test.exe "[evaluation_transfer],[enabled],[replay_buffer][performance]"`、例外追加後は `anet-algo-dqn-test.exe "[evaluation_transfer]"`、経験配布と直列・パイプラインの通知は `anet-core-base-test.exe "[rfd0236],[learn_event]"` で確認した。結果は経過に記載。
- 初回レビュー時点のソースで、Debug の `out/test/Debug/anet-algo-dqn-test.exe`、`out/test/Debug/anet-core-base-test.exe`、`out/test/Debug/anet-algo-ppo-test.exe` を順次、フィルターなしで実行。すべて終了コード 0。DQN は 489 件・215478 assertion 合格（`suite-dqn.log`）。共通基盤は 820 件・112563 assertion 合格、CUDA が利用できない場合の初期化テスト 1 件は CUDA があるためスキップ（`suite-core.log` の `init_test.cpp`）。PPO は 41 件・1575 assertion 合格（`suite-ppo.log`）。GUI 実行と速度測定は受入対象外。
- 受入 A7 の既存テストは上記 DQN 全件のログで個別の実行も照合し、すべて合格。価値分解は `[decomposed_numeric]` と `Decomposed target plasticity captures only bootstrap rows`、SAIL は `[sail]` の通常のスカラー値と両方の窓の全分位点、マスクは `Masked Bellman targets use the legal action and zero empty next states` と `[soft_target]`、TempoRL の TD・QR・IQN・TBO は `[skip_numeric]`、特徴は `TempoRL exposes only the ordinary bootstrap rows in target capture`、診断の影響は `[replay_fit][noninterference]` で確認した。
- 自己点検では `docs/quality/impl.md` の全項目を適用範囲に沿って照合。基準からの `git diff --check`、改行、既存 31 ファイルの BOM、重複文字列、ヘッダの using、製品コードの動的キャスト、TODO、用語、プロセス契約、ADR、設計 5 組の翻訳元と相対リンクに問題なし。課題 3 件に対応内容を追記。判断待ち・新たな課題候補なし。


### レビュー修正後の確認

初回の全件実行後に変えた処理の検証として、同じ Debug ビルドで `anet-core-base-test` と `anet-algo-dqn-test` を再ビルド（`out/review-green.log`）。最終修正後は対象テストを再実行した。

- `out/test/Debug/anet-core-base-test.exe "[rfd0236],[row_mapping],[noisynet],[learn_event]"` は 29 件・459 assertion 合格（`out/review-core.log`）。CUDA の検査用複製だけを発行した場合の使用記録は 1 回で、表の差し替え後も複製値が一致した。
- `out/test/Debug/anet-algo-dqn-test.exe "[rfd0236],[noisynet],[skip_numeric],[munchausen][capture]"` は 42 件・11457 assertion 合格（`out/review-dqn.log`）。時計ごとの再抽選、未定義の入力、転送の例外、行対応の照合と差し替えを含む。
- 変更した節とテストの自己点検、差分・改行・BOM・重複文字列・用語・英訳元等の検査を再実行し、問題なし。


## 前提

- `NeedsExperience()` の既定値は true。子がその配布に必要な副作用も結果もないと保証して false を返した場合だけ、子専用の作業と更新を省略できる。
- 動詞は既存の要否判定 `NeedsSampling`、可否判定 `CanUpdate`、検査 `ValidateDeviceSamples`（いずれも `dqn_learner.hpp`）、件数取得 `GetPrimaryRowCount`（`dqn_learner.cpp`）、値取得 `Get`（`tensor_util.hpp`）、CUDA の利用を記録する `RecordStreamOn`（`transfer.hpp`）に合わせた。照合 `Matches` は元の件数・総数・デバイスの一致を表す。
- 基準は `7e987f78`。用語は `CONTEXT.md` の intake、既存の設計判断は ADR 0002（評価関数の統一）と 0109（active）に従う。新しい用語と ADR は不要。
- 転送の判定は選択後の観測だけを使う。呼び出し中は別名からも書き換えない。表の照合は固定順の反復に限る。診断内の PER 学習バッチも診断用を使う。
- 実装順はヘッダ変更に伴うビルドをまとめるため、独立した公開契約を先に通す。専用 Run や速度の下限、共通の配布処理、共通の転送既定や任意の行番号の検査の変更は対象外。

## 経過

- 2026-12-28　RFD と既存経路・受入を照合。判断待ちなし。
- 経験作成と通知。既定の子・明示する子・不要な子を混ぜたテストで、宣言のない状態の C3668・C2039 を確認。公開ヘッダへ既定の問い合わせを追加し、Debug の `anet-core-base-test.exe "[rfd0236],[learn_event]"` が 2 件・133 assertion 合格（`out/red-child.log`、`out/green-child-test.log`）。既存の DQN の学習停止・蓄積、PPO の蓄積も各テストの問い合わせを追加した。
- 設計 010・110・130・135・200 は 5 組とも変更前の英訳の翻訳元が変更前の日本語と一致。今回の変更を日英で照合して翻訳元を更新し、見出し・表・コードブロック・相対リンクを確認した。
- 観測転送のテストは ATen の `copy_` の入力と非同期指定を記録する。行対応の比較元は既存の `[replay_fit_baseline]` で取得する。
- 観測転送。同期指定のままでは 10 箇所で不一致（`out/red-frame-test.log`）。修正後、Debug の評価・学習停止・蓄積が 6 件・267 assertion 合格（`out/green-frame-test.log`）。対象判定と、転送途中とイベント記録後に例外を投げるテストを加え、CUDA 実機で評価関連 3 件・191 assertion 合格（`out/transfer-errors-test.log`）。デバイス障害で完了を確認できない場合の停止はコードで確認した。PPO は 41 件・1575 assertion 合格（`out/ppo.log`）。
- 行対応。テストのステップ数の型を合わせた後、ATen の `repeat` で行番号の反復を記録。再利用前は通常の学習と診断で毎回、TempoRL 学習では毎回 2 組と 3 組の両方を作成し、4 条件で期待と異なった（`out/red-map2-test.log`）。
- 初回レビューでは、Codex は計画と実装、Claude は実装を差し戻した。両者から求められた全件の結果と受入 A7 の構成別の検証を追記した。既定の応答、動詞の既存例、プロファイル範囲も記載した。評価関数はラムダなので、自動生成名に依存せず転送前から完了待ちまでを `DefaultDQNAgent::GetTensorDictFunction.evaluate` として計測する。
- Codex の指摘を受け、検査用複製だけを別ストリームで発行して表を差し替えるテストを追加。テストに CUDA のガード用ヘッダを追加した後、`anet-core-base-test.exe "[rfd0236][row_mapping]"` で使用記録が 0 回と再現（`out/review-red-rows.log`）。`GetIndices` にも使用記録を追加した。DQN は不正入力のキーを定数にし、未定義の必須観測を同期転送と評価関数の両経路に通した。NoisyNet は両側の時計を 0・1・2 と進め、前回とは異なる特徴と、毎回表を作る比較側と一致する抽選結果を確認した（`anet-algo-dqn-test.exe "[rfd0236]"` は 7 件・524 assertion 合格、`out/review-red-dqn.log`）。

## 完了報告

- 実施内容　評価用の観測の転送をまとめ、学習・診断で規則的な行対応表を再利用し、子ごとに経験作成と更新を省ける問い合わせを公開した。最終修正後に ImageCls・MuZero・PPO と Runner 本体・GUI テストの再リンクも成功（`out/review-deps.log`）。
- 変更ファイル　DQN と共通基盤、PPO のテスト、設計 5 組、実装記録、課題 67333e・248df5・07db50 と一覧・トピック別まとめ。3 件とも状態は対応中、判定は残件無し。`reports/tools/wiki_support.py maps` を実行し、対象外の開発ツールのリンクは変更から除いた。
- レビュー結果　Codex と Claude は各 2 回、最終判定は双方とも計画・実装ともに OK。再確認は複製時の CUDA ストリーム、未定義入力、ノイズの再抽選、プロファイル、行対応と各学習方式の検証結果。補助型の置き場と名前は既存グループと責務に沿うと判断。見送った修正要求なし。Claude 側では実行できなかったスクリプト検査と英訳元の照合は実装側で実施した。
- 原文は `.scratch/rfd0236/` に保存。Codex は `review-20261228-0337.md` と `review-20261228-0348.md`、Claude は `review-20261228-0331-claude.md` と `review-20261228-0346-claude.md`。Claude の報告額の単純合計は約 8.16 USD（サブスク利用時の定価目安で追加請求なし）。両回とも CLI はモデル名について `unrecognized_model` を出力したが、終了コード 0、エラー判定は False で両方のレビュー本文を取得した。
- 決まらなかったこと、起票候補、開発者に判断してほしいことはいずれもなし。
