# 子ごとの経験作成と観測キーの省略 実装メモ

## 概要

[RFD0236](0236_dqn_learner_realtime_10rfd.md) の改訂分（§5.3、受入 A8〜A14）を [初版の実装](0236_dqn_learner_realtime_20impl.md) に加える。複数の Agent を束ねる側が子ごとに経験と観測キーの要否を判断できるようにする。どちらの問い合わせも既定は true。

## 主な変更

- [rl.hpp](../../src/core/base/include/anet/rl.hpp) の Learner は `NeedsExperience(bool uses_results) const` に変更し、Agent に `NeedsObservation(const std::string& key) const` を足す。前者は省略を検討する子に配布ごとに経験作成前に一度聞く。後者は全キーでの構築時に確定する。既存の派生と呼び手を再ビルドする。
- [DefaultDQNAgent](../../src/algo/dqn/src/default_dqn_agent.cpp) は内側の Learner が学習中か結果が必要なら必ず経験を求める。停止中も受入れに統計更新があるか、外的報酬が動的かクリップありなら必要。予定の反映や固定倍率だけでは求めない。
- [Forwarder](../../src/core/base/src/forwarder.cpp) は実際の並びの各位置で入力の値を読むキーと経験による状態更新を別々に示す。不明なら各々全キー、更新あり。正規化は対象キーと方式で判定する。DefaultDQN は受入れの出力に残らずほかの読み手もいない既知のキーだけを省略可能とする。RND の稼働時は元の観測をすべて残す。
- [Actor](../../src/algo/dqn/src/dqn_actor.cpp) の初回は必須キーを名前付きで検査し、届いたキーの仕様も検査する。更新は現在と次から独立に省略できるようにして、既存の読み手の欠落検出、全行無効の早期復帰を保つ。
- 設計 010・110・135・200 の日英版に契約と使い方を反映する。課題と wiki は改訂と実装に合わせて更新する。

## テスト

公開の Agent、Learner、Actor、Forwarder と Runner の通知を使う。次の順に一つずつテストを先に書き、失敗を確認してからその挙動を通す。既存の回帰テストは各変更後にも確認する。

1. 共通の Learner を使う配布テスト一つで、結果を使うかを切り替え、経験の作成・更新の回数、通知、行順を確認する。派生実装を移し、DQN・PPO の結果と既定動作も確かめる。
2. 停止中の DefaultDQN に結果を捨てると伝え、統計や報酬スケールの有無と学習中を含む全行・両列に広げる。省いた後の行動・乱数・保存・次の更新を比較し、全行無効、内的報酬の評価値と診断の同期も確認する。
3. 観測の要否を問い合わせ、DropKeys と正規化の順序、内的報酬、拡張部品、仕様外の名前を確認する。初回の行動と更新で不要キーを省き、学習の有無・履歴・有効行を組み合わせ、行動と付随情報、更新結果、統計、Replay の全列と不正入力の検出を比較する。過去の行を読む Actor は無効行の混在を両側で拒否する。
4. 全体を再ビルドし、既定実装と Runner の回帰テスト、単体の Runner・診断・可視化へ全キーを渡す経路のソース確認を行う。

## 検証

```powershell
cmd /s /c 'call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 && cmake --build --preset x64-Debug -j 4 --target anet-core-base-test anet-algo-dqn-test anet-algo-ppo-test anet-algo-imagecls-test anet-algo-muzero-test AnetRLRunner-gui-test'
out/test/Debug/anet-core-base-test.exe
out/test/Debug/anet-algo-dqn-test.exe
out/test/Debug/anet-algo-ppo-test.exe
out/test/Debug/anet-algo-imagecls-test.exe
out/test/Debug/anet-algo-muzero-test.exe
git diff --check
```

## 前提

- 設計の未決なし。両問い合わせの既定は true。引数なしの旧版の互換層は設けない。構築の観測仕様は共通のまま、仕様外のキー名には true。更新を省けるのは、呼び手が結果を使わず、以後の行動・更新と保存内容を保てる場合。保存内容の例外は有効行のある次の更新までの予定による学習率と weight decay だけ。
- 既存の Runner は常に更新し、観測は全キーのまま。振り分け本体、初版の観測転送と行対応表、設定・メトリクス、性能測定は範囲外。ADR 0110 との関係は RFD §5.3 を参照する。

## 経過

- 2026-12-28。基準は `e939d2c7`。初版の実装を保ち、[経験](../management/issues/issue-20261228-07db50.md)と[観測キー](../management/issues/issue-20261228-7f2fa3.md)に対応した。設計の前提は RFD の改訂で確認した。
- 共通の問い合わせを変える前に [配布テスト](../../src/core/base/src/trainer_test.cpp) が引数数と上書きの違いでコンパイルに失敗した。変更後は共通基盤の `[rfd0236]` が 2 件・162 assertion 合格。更新する子は行・順序・ステップ数・利用する結果を保ち、全員省略でも親の通知が残る。
- [DQN の判定](../../src/algo/dqn/src/dqn_concrete_test.cpp)は変更前に 80 assertion 中 6 件失敗。停止中、結果を使わず経験からの状態更新もないときに true を返していた。受入れの読み手と状態更新を分け、結果の利用有無を内側の Learner に渡すと、内側の停止テストと合わせて 104 assertion 合格。
- 省略前後で停止中の設定、online・target、AdamW の保存項目を再帰的に比較した。この時点で比べた初期状態の optimizer にはパラメータ別の履歴がなく、梱包や実行時のアドレスは比較しない。予定の途中で省いた直後と全行無効の後は学習率と weight decay を除き、有効行を含む次の更新後はこの 2 値も含めて一致。テストの未定義 Tensor の扱いと初回行動、双方が NaN の場合の比較を直し、[β の評価と診断](../../src/algo/dqn/src/dqn_intrinsic_test.cpp)を含めて 3 件・496 assertion 合格。
- キーの省略は既定の応答と Actor の初回照合で 3 件失敗した。構築時に省略可能な名前を確定させ、初回に渡された任意キーは引き続き検査する。受入れは入力の全キーを照合しておらず、DropKeys は欠けた任意キーをそのまま通せた。現在と次の受入れを両経路で共通にし、混在時は統計用の行を選んでから、全行から Frame を取り出す。変更後は 4 件・535 assertion 合格。
- [DQN の比較](../../src/algo/dqn/src/dqn_concrete_test.cpp)は各組み合わせで 2 lane、8 回。各回で現在と次の両方、現在だけ、次だけの順に省略を繰り返し、任意の 2 キーのうち片方だけを省く回も加えた。使わないキーのコピーは 0 回。行動の付随情報、公開された更新結果、統計の件数・平均・標準偏差・クリップ率と Replay の公開 6 列を比較した。停止時の Replay は両側ともなし。

| 学習 | 有効行 | 履歴 | 行動 | 更新・統計・Replay |
|---|---|---|---|---|
| あり | 全行 | なし | 一致 | 一致 |
| あり | 全行 | 2 枚 | 一致 | 一致 |
| あり | 一部 | なし | 一致 | 一致 |
| あり | 一部 | 2 枚 | 双方で従来どおり拒否 | 一致 |
| 停止 | 全行 | なし | 一致 | 一致 |
| 停止 | 全行 | 2 枚 | 一致 | 一致 |
| 停止 | 一部 | なし | 一致 | 一致 |
| 停止 | 一部 | 2 枚 | 双方で従来どおり拒否 | 一致 |

- 不正入力と拡張の確認を含めて DQN 5 件・2,783 assertion、共通基盤 3 件・166 assertion 合格。正規化の前後と稼働する RND で要否を確認した。更新時に受入れでの正規化、混在行からの抽出、Replay の現在と打ち切り時の次、RND の変換で欠落を拒否した。全行無効の更新は例外なく空で戻った。
- [Runner](../../src/core/base/src/trainer.cpp) の直列・パイプラインと評価は元の観測を使い、更新に渡す経験と通知を絞らない。診断と可視化にも全キーを渡す。Actor と評価用関数が内部で使う Frame の範囲は従来どおり。共通層の本体には振り分けを追加していない。
- 公開する [SpecForwarder](../../src/core/base/include/anet/forwarder.hpp) の `ReadsInput` と `UpdatesStateFromInput` は [forwarder.cpp](../../src/core/base/src/forwarder.cpp) の `ReadsValues` や `NormalizeAndUpdateStats` に合わせ、値の読み取りと状態更新を区別した。単純な問い合わせには新しい計測を追加せず、既存の MakeAction・Forward・UpdateFromBatch の計測範囲を保つ。
- 設計 010 の拡張点、110 の子ごとの問い合わせ、135 の行動と受入れ、200 の行動と学習停止を日英で照合した。変更前の翻訳元はいずれも一致。変更後の見出しと表、コードブロックの並びが一致し、英訳中に日本語の残りなし。相対リンクの参照先 163 件はすべて実在。英語版の翻訳元を更新し、用語の追加なし。
- Debug は「検証」のビルドに `-- -k 0` を付けた。各実行の標準出力・標準エラーは `out/l3-名称-対象.log` に保存した。名称は `1red`・`1green`（配布）、`2red`・`2green`（判定）、`saved`・`saved2`・`saved3`（保存と診断）、`3red`・`3green`（初回の受入れ）、`matrix`（8 通り）、`edge`（境界）、`full`（全件）。長い処理では完了を待ち、進み具合はビルド件数とログ末尾、終了値を確認した。
- 6 対象のビルド成功。全件の実行は DQN 492 件、共通基盤 822 件、PPO 41 件、ImageCls 32 件、MuZero 14 件が合格（合計 1,401 件、334,281 assertion）。共通基盤の CUDA 不在時の設定エラー 1 件は CUDA が使えたのでスキップ。同じ実行ファイルでその 1 件を別に実行し、4 assertion 合格。全 1,402 件を確認した。Runner の直列・パイプラインの LearnEvent も合格。GUI はビルドのみ。画面を変えておらず、専用の Run と速度測定は対象外。
- 自己点検でテスト内の正規化の選択値を定数にまとめ、DQN を再ビルドして該当テストを実行した。5 件・3,041 assertion 合格。検証の追加分は次のとおり。CUDA 不在の確認は独立した PowerShell プロセスで実行した。`out/l3-no-cuda-core.log`、`out/l3-const-build.log`、`out/l3-const-dqn.log` に記録した。設計・実装の未決なし。

```powershell
$env:CUDA_VISIBLE_DEVICES='-1'; out/test/Debug/anet-core-base-test.exe '[rfd0194_cuda]'
cmd /s /c 'call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 && cmake --build --preset x64-Debug -j 4 --target anet-algo-dqn-test -- -k 0'
out/test/Debug/anet-algo-dqn-test.exe '[rfd0236][intake],DefaultDQN excludes unused observations*'
```

### レビューと追加確認

- 実装レビューの初回に、拡張部品の既定応答を単体で確認するだけでは、組み合わせた後の Agent の応答が分からないとの指摘を受けた。[登録した部品のテスト](../../src/algo/dqn/src/dqn_concrete_test.cpp)に、読み取るキーと状態更新を宣言しない部品でキーを落とす例を追加した。学習・動的スケール・クリップをすべて止めても、そのキーを必要とし、結果を使わないときも経験を必要と答えることを確認した。
- DQN を同じ条件で再ビルドし、`out/test/Debug/anet-algo-dqn-test.exe '[rfd0236][intake],DefaultDQN excludes unused observations*,DefaultDQN validates observations from registered modules,Disabled learner leaves the replay buffer*'` を実行。7 件・3,072 assertion 合格（`out/l3-ext-build.log` と `out/l3-ext-dqn.log`）。`git diff --check` は指摘なし。設計 4 組の翻訳元と wiki のサマリ・ログの改訂元を `git hash-object` でも照合した。
- 初回は両者とも計画は OK、実装は差し戻し。上記の拡張部品のほか、履歴もキーの除外もない Actor に CPU の条件を増やしたこと、比較範囲と識別子の定数化を指摘された。
- [Actor](../../src/algo/dqn/src/dqn_actor.cpp) は、履歴もキー除外もない初回に開始の印の行数だけを参照する。履歴がある場合と、キーを除外する場合の初回は従来の CPU 検査を保つ。最初のテストで使った 1 枚の FrameStack も履歴を確保し、CPU 検査で止まった（`cudared`、`rev`）。そこで履歴を確保しない Normalize だけにして、修正前の初回に CUDA 上の BatchState が拒否されることを確認した（`noreadred` の DQN 1 件失敗）。修正後は同じ入力で行動を返した。
- 保存比較と行動比較は [DQN のテスト](../../src/algo/dqn/src/dqn_concrete_test.cpp)に置き、[テスト用の宣言](../../src/algo/dqn/src/dqn_concrete_test.hpp)を通して[価値分解のテスト](../../src/algo/dqn/src/dqn_intrinsic_test.cpp)からも使った。学習した状態から読み込み、β が変化する途中の省略直後、全行無効の後、有効行のある更新後に保存項目を照合。AdamW の履歴は非空で、アドレスをグループ内の位置で対応付けた。RND の教師・予測器、optimizer、入力・誤差・特徴の統計、採点と学習の回数、学習の残量と乱数、末尾まで一致した。
- テンソルの有無・形・型・デバイス・有限性・値を照合。価値分解で行動が 1 種類のときの 2 位との差だけは、診断の該当 2 列がともに NaN であることを確認した。停止時の loss は未定義で、スカラーでは NaN。保存項目の名前、メトリクス名、複数箇所で使う設定の選択値を定数で参照した。
- 修正後、DQN と Runner の GUI テストを再ビルドし、DQN の 54 件・10,697 assertion が合格。全件の結果は初回レビュー前、次の 54 件は修正後のもの。`out/l3-rev2-build.log` と `out/l3-rev2-dqn.log` に記録した。

```powershell
cmd /s /c 'call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 && cmake --build --preset x64-Debug -j 4 --target anet-algo-dqn-test AnetRLRunner-gui-test -- -k 0'
out/test/Debug/anet-algo-dqn-test.exe '[rfd0236][intake],DefaultDQN excludes unused observations*,DefaultDQN validates observations from registered modules,Disabled learner leaves the replay buffer*,[rfd0222],[rfd0225],[rfd0226],[perception],[actor]'
```

- 計画と実装は再レビューで両者とも OK。初回の指摘はすべて解消。レビュー記録の順序を経過の後にそろえた。確認を要する点、根拠がなく見送った指摘、追加の起票候補はない。

## 完了報告

- 実施内容　子ごとに更新結果の利用を伝え、経験作成と更新を省ける条件を判定できるようにした。構築時の観測仕様は全キーのまま、読まないキーを行動決定と更新の入力から独立に省ける。
- 変更ファイル　共通の Agent・Learner と Forwarder、DefaultDQN とその Actor・組み立て・Learner、関連テスト、設計 010・110・135・200 の日英版、改訂 RFD、実装メモ、課題と wiki。
- レビュー結果　改訂は 3 回、計画と実装は 2 回でそれぞれ両者とも OK。最終の変更後は DQN の関連 54 件合格。GUI はビルドのみ。性能測定は範囲外。
- 決まらなかったこと　なし。改訂で起票した [issue-20261228-7f2fa3](../management/issues/issue-20261228-7f2fa3.md) と、経験作成の [issue-20261228-07db50](../management/issues/issue-20261228-07db50.md) はいずれも残件無し。
- 判断してほしいこと　なし。
- 次にできること　複数の Agent を束ねる側で、子ごとに結果の利用有無と省く観測キーを指定できる。
