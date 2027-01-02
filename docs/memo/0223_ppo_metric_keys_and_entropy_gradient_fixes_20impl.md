# PPO の統計キーと entropy の勾配の実装メモ

## 概要

[RFD0223](0223_ppo_metric_keys_and_entropy_gradient_fixes_10rfd.md) の4件をまとめて扱う。行動番号は半角数字だけを認め、統計の名前は格納位置を指定して定義する。確率が0でも entropy の逆伝播を有限に保つ。

## 主な変更

- `ppo_learner.cpp` で購読と取得に共通の番号判定を直す。負号付きの0などは値なし、先頭の0は許可し、整数の範囲を超える番号も統計を有効にして値は NaN とする。
- `distribution.cpp` で `xlogy` の第2引数だけを float32 の最小正規化数で下から抑える。第1引数は確率を保つ。
- `UpdateResult` の3つの名前配列を列挙値を添字にして作る。読み書き・購読・一覧の既存の口を維持する。
- 設計 [230](../design/230_ppo_agents.jp.md) §9.2〜9.4 に CPU の5項目と購読条件、番号の扱いを、[115](../design/115_on_policy_learning.jp.md) §2.1 に勾配の保証を書く。課題4件と一覧に反映する。

## テスト

- Public interface / surface: PPOAgent の `ConfigureScalarMetricSubscriptions` から rollout 更新を経た `UpdateResult::GetScalar` と、`CategoricalDistribution` の `ComputeEntropy`・`ComputeLogProb` を使う。
- 優先 behavior: 行動番号の書式・範囲による値と購読の違い、CPU の5項目だけの購読、確率0・非正規化数での有限な勾配、通常入力での従来式との完全一致、統計の名前と格納位置の対応を確かめる。
- TDD 順序: 次の順で、挙動を変えるものは1件ずつ修正前の失敗と修正後の成功を確かめる。既存の挙動はテストで固定してから整理する。

1. `ppo_learner_test.cpp` で `ConfigureScalarMetricSubscriptions` から rollout 更新、`GetScalar` まで通し、負号付きの0だけで統計が有効になる失敗を再現して直す。
2. 全購読の結果で符号・空白・先頭の0・桁あふれを調べる。桁あふれの失敗を直し、単独購読も確認する。CPU の5項目だけの購読は現在の動きを固定する。
3. `distribution_test.cpp` で `ComputeEntropy` と `ComputeLogProb` の和を逆伝播し、負の無限大・−200・−90 を含む行で失敗を確認して直す。通常の入力の値と勾配は固定 seed と既存例で従来式と完全一致を確認する。
4. 統計38項目と行動2つの確率・頻度を固有値で検査する。製品とは独立に名前と列挙値を対にして現行で通し、定義を整理して再実行する。受入7の一時変更で検出力を確かめる。

## 検証

```powershell
cmd /s /c 'call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 && cmake --build --preset x64-Debug --target anet-algo-ppo-test anet-core-base-test'
out/test/Debug/anet-algo-ppo-test.exe "[ppo]"
out/test/Debug/anet-algo-ppo-test.exe "[ppo_shipped_cartpole]"
out/test/Debug/anet-core-base-test.exe "[distribution]"
git grep -n "並びは .* と同じにする" -- src/algo/ppo
git grep -nE '\.cpu\(|\.item|kCPU' -- src/algo/ppo/src/ppo_learner.cpp src/algo/ppo/src/ppo_learner.hpp src/core/base/src/distribution.cpp
```

- Debug で CPU・CUDA の両方を通す。列挙の平均と標準偏差の順を一時的に入れ替え、PPO 全件の成功を確認して戻す。次に平均の対応先を標準偏差に変え、独立した対応テストの失敗を確認して戻す。復元後に再ビルドする。
- 同期箇所の行数、読み戻し2関数の本文、統計生成の位置を変更前と照合する。設計2節と表を受入9で照合する。

### 実行結果（2026-12-13）

上記の Debug ビルドと3つのテストをリポジトリ直下で実行した。CPU と CUDA（RTX 5090）の双方を実行し、スキップなし。各回の標準出力と標準エラーはまとめて `.scratch/rfd0223/impl-*.log` に保存し、終了を待って終了値・件数・失敗箇所を確認した。

| 受入 | 結果 |
|---|---|
| 1・2 行動ごとの鍵 | `PPO update result answers*` で負号付きの0だけの購読は修正前に4件失敗、修正後314件通過。桁あふれも修正前は値なしで購読が効かず、修正後374件通過。末尾に文字が混じる場合は値なし。ログは `impl-01-*`・`impl-02-*` |
| 3 CPU の鍵 | 同じテストで5項目だけの購読を追加し414件通過。device の3値は NaN、CPU の5値は有限（`impl-03-host.log`） |
| 4 確率0の勾配 | `[distribution][rfd0223]` で負の無限大と−200の勾配について修正前に8件失敗。修正後は−90も含め28件通過（`impl-04-*`） |
| 5 通常の確率 | seed 12345 の標準正規分布から作った64行6列と1行3列の例で、全確率の下限を確認し、従来式との値・勾配の `torch::equal` が両 device で成立（`impl-05-equal.log`） |
| 6 格納位置 | `[ppo_learner][rfd0223]` は整理前に244件、整理後は `[ppo_learner]` 全11ケース982件通過。2行目と rollout と CPU に別々の値を置き、18・15・5項目と行動別4項目を照合した（`impl-06-*`） |
| 7 順序と取り違え | `kValueMean` と `kValueStd` の列挙順を逆にしても `[ppo]` 全41ケース通過。戻して `value_mean` の位置だけを `kValueStd` にすると欠けた項目を検出し2件失敗。さらに2つを相互に取り違えると値48と49の違いで4件失敗。いずれも復元し、並び順を指示したコメントは0件（`impl-07-*`） |
| 8 同期 | 検索結果は変更前後とも3・0・0行。差分に読み戻し2関数の変更は無い。統計の生成は `UpdateFromRollout` の両ループを抜けた後に1か所のみ |
| 9 設計 | 設計230の表の印5件、符号・空白・先頭の0、購読の有無と値の2行を照合。設計115 §2.1 で確率0の勾配を説明する行を確認 |
| 10 回帰 | 一時変更を戻して再ビルド後、`[ppo]` 41ケース1572件、`[ppo_shipped_cartpole]` 1ケース176件、`[distribution]` 7ケース82件が全て通過し終了値0（`impl-final-*`） |

## 前提

- 基準は `58339aab`。変更前の同期箇所は上記の3ファイルで順に3・0・0行。統計は rollout で共有し最初の読み出し時だけ転送する。
- CPU の5項目だけの購読時は device 統計を作らない。勾配の内訳は3項目のいずれかの購読でまとめて作る。設定、タグ、API、読み戻し、行動マスク、末尾の forward は変更しない。
- 新しい用語・ADR は不要。英訳と wiki の設計要約は別工程。RFD §8 に従い学習 Run 比較と性能計測は行わない。

## 経過

- 2026-12-13 既存の設定、実装、テスト、設計と照合した。判断待ちはなし。
- 2026-12-13 行動番号と勾配の失敗を順に再現して修正し、統計の対応を整理した。設計115は §2.1 だけを編集した。並行作業の §3.1 はそのままにした。
- 2026-12-13 実装レビュー観点を自己点検した。変更範囲、改行、BOM、識別子の重複、用語、同期箇所とテスト結果を確認。課題4件に対応を追記し、`reports/tools/wiki_support.py maps` で状態を一覧に反映した。今回の受入で未実施の検証は無い。
- 2026-12-13 レビュー1往復目。Codex は計画・実装とも OK、Claude は実装 OK、計画のテスト欄を差し戻し。対象の API、優先する挙動、実施順を区別して追記した。
- 2026-12-13 レビュー2往復目。両者とも計画・実装を OK と判定。テストの単独の期待値は既存の扱いに合わせた。Claude 側で実行できなかった差分・改行・BOM・重複の検査は実装側と Codex が実施した。原文は `.scratch/rfd0223/` の `review-20261213-0305.md`・`review-20261213-0307.md`（Codex）、`review-20261213-0302-claude.md`・`review-20261213-0306-claude.md`（Claude）。同一セッションの費用概算は初回1.25 USD、再開後の表示は1.39 USD。

## 決まらなかったこと

なし。

## 完了報告

- PPO の行動番号と統計名の扱い、分布の entropy の勾配を修正した。両テストファイルと日本語の設計115・230を更新した。
- 受入10項目を満たした。復元後の Debug テストは49ケース、1830件のアサーションが通った。レビューは Codex・Claude とも2往復で OK。見送った指摘、追加の課題候補、開発者の判断待ちは無い。
- 4件（14fade・2c105c・6fcfdc・ac0073）の判定を残件無しとし、状態は対応中とした。`wiki_support.py maps` で課題一覧とトピック別まとめを更新し、4件の反映を確認した。設計115 §3.1 と一覧のほかの課題は並行作業分である。
