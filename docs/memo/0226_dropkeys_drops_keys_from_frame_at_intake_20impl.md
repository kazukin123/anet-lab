# DropKeys で保存する Frame を絞る実装メモ

## 概要

[RFD0226](0226_dropkeys_drops_keys_from_frame_at_intake_10rfd.md) と ADR 0110 に従い、DefaultDQN が外すキーを Replay に保存せず、Actor と可視化の転送からも省く。設定と既定値は変えない。

## 主な変更

- Forwarder の DropKeys は受入れで未知キーを拒否し、Perception では既に消えたキーを許す。全消去は両方で拒否する。
- DefaultDQN は受入れ出力の空、未知キー、形・dtype 違いを順に拒否する。残るキーの Env 宣言を Frame の spec として保持し、除外名の昇順 JSON と行当たりのバイト数を除外時だけ INFO に出す。
- 行動選択、可視化、Sample の Perception と通常・上位エピソードの Replay に同じ spec を渡す。Actor は初回に元の観測を検査する。行ごとのフラグがあるときは有効行だけで統計を更新し、全行の今と次の観測を絞る。
- 設計 135・200 の日英版と wiki の関連記述を照合する。用語集と ADR は起草時に反映済み。

## テスト

- Public interface / surface は設定からの BuildForwarder と Forward、DefaultDQNAgent の構築とログ、CreateLearner と UpdateFromBatch、GetTensorVector、MakeAction、GetTensorDictFunction。
- 優先 behavior は RFD0226 §8 の次の各項目。
  - A2（受入れと Perception）で両方の並び・枚数、残る Tensor の同一性、未知キーと全消去を確認する。
  - A3（値の保持）で組み込み 6 種の受入れ前後を比較する。
  - A4（構築）で除外ログ、登録部品の不正な出力、受入れだけの SetSpec の影響を確認する。
  - A5（保存列）で設定から DefaultDQN、Learner、Replay まで経験を通し、有効な保存列と除外された現在・次の列を確認する。上位記憶と有効行指定の有無を組み合わせる。
  - A6（Actor）で meta Tensor の転送失敗を対照とし、4 step の行動と Q 値、余分なキーの拒否を確認する。
  - A7（可視化）で meta Tensor を含む観測と対照の全出力を比較する。
  - A8（mask）で履歴・保存から外れることと強制時のヒント、評価時の検査を確認する。
  - A9（外したキーの参照）で Series、明示した FrameStack、SetSpec の構築可否を確認する。
- TDD 順序は設定から受入れの構築、実行、保存用 Frame の出力までを 1 件で通すところから始める。旧 DefaultDQN はキー数の違いで構築が止まるため、先にこの公開経路で値とキーの契約を確認し、次に Agent の構築と保存列までを通す。続いて Actor、可視化を扱う。各挙動は 1 テストずつ失敗確認、最小実装、再実行の順で進め、既存の契約は回帰試験で確認する。

## 検証

```powershell
cmd /s /c 'call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 && cmake --build --preset x64-Debug'
& ./.scratch/rfd0142/run-equivalence.ps1 -Runner apps/runner/bin/Debug/AnetRLRunner.exe -ConfigDirectory apps/runner/config -OutputDirectory .scratch/rfd0226/baseline
ctest --preset x64-Debug -R 'anet-core-base-test|anet-algo-dqn-test' --output-on-failure
& ./.scratch/rfd0142/run-equivalence.ps1 -Runner apps/runner/bin/Debug/AnetRLRunner.exe -ConfigDirectory apps/runner/config -OutputDirectory .scratch/rfd0226/after
```

変更前に全ビルドと baseline、変更後に再ビルドとテスト、after を実行する。LunarLander・GridMaze・DropMerge・Atari qbert の実効 seed と決定性の両設定を確認し、各 tmp_環境名の前後を src/core/base/testdata/rfd0097/compare_metrics.py に渡す。RFD0142 の等価性の比べ方に従い learn 1000 step、TD 平均と訓練報酬の件数不足時は 10000。許容指定なしで exact_match を要求する。設計文書は RFD0226 §8 の検索で検査する。

### ビルドとテストの記録

作業場所は `.scratch/rfd0226/`。各ビルドは標準出力と標準エラーを同じログに保存した。終了コードと末尾を長めの待機で確認し、進捗が出ないときは CPU 時間、ログ、仮想メモリ残量も確認した。Runner の出力は各比較先の stdout.log・stderr.log と Run ごとのログにある。

- 変更前は上記の全ビルドが成功（before.log）。変更後は次のコマンドで成功（full.log と full-suite.log）。CTest 2/2、core は 774 件成功、CUDA を使えない場合のテスト 1 件は CUDA があるためスキップ（seed 1101355347）。DQN は 440 件成功（seed 3461693671）。詳細は out/build/x64-Debug/Testing/Temporary/LastTest.log。
- 個別の再現ではビルドに `--target anet-core-base-test` または `--target anet-algo-dqn-test` を付け、`out/test/Debug/` の同名 exe に `'[rfd0226]'` を渡した。Forwarder 全体では `'[perception]'`、Actor と mask では `'[rfd0226],[rfd0222]'` を使った。
- 受入れのデータと spec の両方に aux が残る失敗を再現し、修正後は同じ 52 項目が成功（intake-red、intake-green の各 -test.log）。組み込み 6 種の値と正規化順序を含む 29 件成功（parts-test.log）。
- Frame のキー数で構築を拒否する失敗を確認し、修正後は構築とログが一致（frame-red、frame-green）。登録部品の空・未知キー・形・型の検査も確認。LearnerPerceptionSetup の宣言に合わせて dqn_learner_test.cpp の 2 か所にも Frame の spec を渡した。既存の断定は変えていない。
- 上位エピソード記憶のテストでは動的報酬スケーリングを無効化した。行ごとのフラグを指定すると保存列の数が合わない失敗を再現し、修正後は通常・上位記憶とフラグ有無の 4 通りが成功（replay-check、replay-green）。最後の打ち切りを加えた版は既定スイートで確認した。
- Actor と可視化は meta Tensor の転送失敗を再現（actor-red、view-red）。Actor の比較は Agent の seed だけでは重みの初期値がそろわず、torch の seed も合わせて 4 step の行動と Q が一致した。mask の検査を含む 22 件と可視化の全出力の一致を確認した（actor-seed、view-green）。
- 設計 135 の日英の変更箇所を対応させ、翻訳元の blob を更新した。設計 200 は 6.1 の mask の段落を日英で更新した。英訳の元の版から残る差分は 2.4 の有効な行の 12 行で、今回の対象外につき翻訳元情報を維持した。日英で表の行数とコードブロック数が一致し、見出しの差はその 1 件だけ。コードブロック外の英訳に日本語はなく、相対リンク先 129 件が存在する。用語追加なし。受入表の旧記述は日英とも 0 件、新しい記述は 1 件。

```powershell
cmd /s /c 'call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 && cmake --build --preset x64-Debug --parallel 4'
ctest --preset x64-Debug -R 'anet-core-base-test|anet-algo-dqn-test' --output-on-failure -j 1
```

### 等価性の記録

変更前の DropMerge はビルドと重なり、Windows のメモリ割り当てに失敗して終了値 3、ビルドも C1060 で失敗した。終了を許可された時点でそのプロセスは終了済みだった。待機中のビルドが Atari 試走と一時重なった。その後は比較 Run とビルドを直列で実行した。変更前の Runner を再リンクする前に次のコマンドで DropMerge を取り直し、終了値 0 の再試行分だけを比較に使った。

```powershell
& ./.scratch/rfd0142/run-equivalence.ps1 -Runner apps/runner/bin/Debug/AnetRLRunner.exe -ConfigDirectory apps/runner/config -OutputDirectory .scratch/rfd0226/baseline-retry -Conditions DropMerge
```

全 8 本の本走の config/config_data.txt で run.seed = 1、backend.deterministic_algorithms と backend.cudnn_deterministic はともに true、Atari は両方 AtariEnv.game = qbert。各試走と採用した各本走の終了値は 0。learn 1000 step の各結果で両タグが 1 件以上あり延長不要。比較の除外は 90_perf/、91_resource/、92_resource/ だけ。旧・新の順で渡した。

```powershell
./.venv/Scripts/python.exe src/core/base/testdata/rfd0097/compare_metrics.py .scratch/rfd0226/baseline/tmp_GridMaze .scratch/rfd0226/after/tmp_GridMaze --output .scratch/rfd0226/after-compare-GridMaze.json
./.venv/Scripts/python.exe src/core/base/testdata/rfd0097/compare_metrics.py .scratch/rfd0226/baseline/tmp_LunarLander .scratch/rfd0226/after/tmp_LunarLander --output .scratch/rfd0226/after-compare-LunarLander.json
./.venv/Scripts/python.exe src/core/base/testdata/rfd0097/compare_metrics.py .scratch/rfd0226/baseline-retry/tmp_DropMerge .scratch/rfd0226/after/tmp_DropMerge --output .scratch/rfd0226/after-compare-DropMerge.json
./.venv/Scripts/python.exe src/core/base/testdata/rfd0097/compare_metrics.py .scratch/rfd0226/baseline/tmp_Atari .scratch/rfd0226/after/tmp_Atari --output .scratch/rfd0226/after-compare-Atari.json
```

| 環境 | exp step | TD 平均 | 訓練報酬 | 各版の scalar と trace の件数 | 比較終了値 | exact_match |
|---|---:|---:|---:|---:|---:|---|
| GridMaze | 130304 | 497 | 496 | 31348 | 0 | true |
| LunarLander | 39936 | 122 | 78 | 15649 | 0 | true |
| DropMerge | 281344 | 997 | 875 | 101593 | 0 | true |
| Atari qbert | 455936 | 998 | 1064 | 77974 | 0 | true |

全 226,564 件が一致した。メモリ削減量と速度の測定は対象外。除外ログは AGENTS.md の Fail-Fast 表「上記以外」に従い、保存しないキーとサイズを知らせる INFO を構築時に 1 回だけ出す。

2026-12-15 の DropMerge 再試行のログは 03:01:53〜03:07:20。変更後の全ビルドの full.log は 03:09:41 に作成、AnetRLRunner.exe の更新は 03:09:59。変更前全ビルドのあと、再試行までにビルドしたのはテストターゲットだけである。変更前の exe のハッシュは採取していない。

## 前提

受入れは値を変えない。SetSpec が受入れで変えた宣言は引き継がない。正規化統計の対象は並び順で決まる。Rainbow、RND、評価 Runner、ReplayBuffer 本体と公開 API は変えない。ユーザー判断待ちはない。

## 検証の追記

初回レビュー後に、上記と同じ Debug 全ビルドと CTest を直列で再実行した（review1.log、review1-suite.log）。終了値はともに 0。core 774 件成功、CUDA があるため 1 件スキップ（seed 3327101929）、DQN 440 件成功（seed 3021767735）。本体と出荷設定は同じなので 4 環境の比較結果はそのまま使う。git diff --check、改行、BOM、テスト定数と用語を再確認した。重複候補の type、fill.mode、perception.structure、perception は設定キーか接頭辞。Linear は既存の条件式の変更していない側に元からある値。

## 経過

- 2026-12-15 計画を保存。対象は課題 bd43a1。
- 同日、実装と検証を完了。設計 135・200、wiki の 314・324 と RFD0226 サマリを更新。既存の ADR 0110 と用語集は変更不要。自己点検で判断待ちはない。
- 初回レビューは計画が Codex OK、Claude 差し戻し。実装は両者から差し戻し。テストの対象と順序を分けて初回の範囲の理由を明記し、重複する設定値を定数にまとめ、保存列の名前を既存の定数から組み立てた。設計 135 の空白 2 か所と英訳元の版も更新した。
- 2 回目は計画・実装とも Codex と Claude が OK。課題 bd43a1 を対応中のまま残件無しとし、`./.venv/Scripts/python.exe reports/tools/wiki_support.py maps` で一覧とトピック別まとめを更新した。未解決の RFD 参照は 0 件。

## 完了報告

- 実施内容と変更ファイルは上記のとおり。Forwarder、DefaultDQN、Actor、Assembler、Learner とテスト、設計 135・200 の日英、wiki と課題に反映した。
- 検証は Debug 全ビルド、CTest 2/2、4 環境で全件一致。受入の未実施なし。スキップと英訳の既存差分は検証欄に記載した。
- レビューは両者 2 往復で OK。原文は `.scratch/rfd0226/` の review-20261215-0402-impl-codex.md、review-20261215-0423-impl-codex.md、review-20261215-0358-impl-claude.md、review-20261215-0420-impl-claude.md。Claude の実行ログに出た費用の合計は概算 4.93 USD。Claude が実行できなかった差分・改行・BOM・文字列の検査は手元で実施。変更前の DropMerge は再リンク前に取得した。既存の条件式の Linear は今回変えていない。設計 135 の 7.3 の句点後の空白は判定に影響しない。見送った修正要求はない。
- 決まらなかったこと、判断待ち、新規起票・既存へ追記・この場で直す・見送り推奨の候補はすべてなし。
