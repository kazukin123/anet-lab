---
title: 探索の正しさと計算費の測り方
page_kind: 測り方
aliases:
  - Batch MCTS
  - Virtual Loss
  - Virtual Mean
  - OpenSpiel
  - 推論バッチ
  - 探索の検証
description: 推論をまとめたときの有用な行数と、同じ相手への勝率の順は一致しなかった。評価行数と実時間を分けて比べる必要がある。
updated: 2026-12-20
---
# 探索の正しさと計算費の測り方

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [測り方](../../index.md#測り方)

## 今の結論

推論をまとめたときの有用な行数と、同じ相手への勝率の順は一致しなかった。評価行数と実時間を分けて比べる必要がある。

## 分かっていること

### anet の知見

- 固定した GridMaze での基準値には盤面、残り手数、報酬と打ち切り条件が関わる。到達の検査だけでは対戦の視点や情報の制約を検証できない。（出典: [実装と検証](../../../../reports/survey/alphazero_implementation_survey_2026-12-16.md)、§5「GridMaze での検査」）

### 外の事例

- 状態を複製できても、将来の偶然の抽出、過去の情報を保った引き直し、任意の結果列を指定する再生で検査できる範囲が異なる。（出典: [実装と検証](../../../../reports/survey/alphazero_implementation_survey_2026-12-16.md)、§2「シミュレータと探索を照合する」）
- MiniZero の 2048 では環境の乱数器も複製される。同じ手列で本番の出目を先読みし得る。本番の乱数を替えたときの探索の不変性と、同じ標本での推論入力と展開の一致を別々に調べられる。（出典: [実装と検証](../../../../reports/survey/alphazero_implementation_survey_2026-12-16.md)、§2「複製と乱数と引き直し」）
- Mctx には無効手しかない場合でも添字が返る経路がある。手を決める行かどうかは、選択結果の添字だけでは判定できない。（出典: [実装と検証](../../../../reports/survey/alphazero_implementation_survey_2026-12-16.md)、§3「可変の合法手と探索記録」）
- OpenSpiel の libtorch 版は早期終了でも通常終局でも全手の価値教師を席 0 の結果にし、推論で席 1 に逆符号を返す。両者負けを正確に学んでも席 1 の勝ちと評価してしまう。（出典: [実装と検証](../../../../reports/survey/alphazero_implementation_survey_2026-12-16.md)、§3「教師を後から検算できるか」）
- OpenSpiel の PlayGame は席の手の直後だけ終局を調べる。偶然直後に終局する場合、次の反復で終局の番号を対局用配列の添字にし得る。（出典: [実装と検証](../../../../reports/survey/alphazero_implementation_survey_2026-12-16.md)、§4「六つの公開実装の対応表」）
- OpenSpiel の推論では先頭要求から期限を置く。一つの木に一要求だけなら、並行して進む木の数がバッチの上限になる。（出典: [実装と検証](../../../../reports/survey/alphazero_implementation_survey_2026-12-16.md)、§4「独立な木から集める」）
- 囲碁で最大 32 行を 8 バッチ、仮の訪問数 3 としたとき、逐次 PUCT 64 評価に対する勝率は Virtual Loss 20.75%、Virtual Mean 31.00%。有用な行数の平均は順に 25.16、22.10。各 400 局。（出典: [実装と検証](../../../../reports/survey/alphazero_implementation_survey_2026-12-16.md)、§4「一つの木から先に複数選ぶ」）
- MiniZero は候補を切り詰めるが、Mctx と LightZero は予定訪問数が一致する手からその都度一つ選ぶ。Q の範囲が変わると次の候補も変わるため、ラウンドの一括推論は生存集合から逐次版と違い得る。（出典: [実装と検証](../../../../reports/survey/alphazero_implementation_survey_2026-12-16.md)、§4「半減のラウンドをまとめる条件」）
- 同じ入力に対する推論を再利用できる条件でも、履歴や残り時間に依存する木の統計を次の根へ移せるとは限らない。（出典: [実装と検証](../../../../reports/survey/alphazero_implementation_survey_2026-12-16.md)、§4「再利用と学習との競合」）
- 六実装の比較では Mctx と LightZero の偶然ノード、OpenSpiel の情報集合探索は、それぞれ比較対象の探索とは別経路。KataGo と Leela Chess Zero には部分木の引き継ぎと消去の両方がある。（出典: [実装と検証](../../../../reports/survey/alphazero_implementation_survey_2026-12-16.md)、§4「六つの公開実装の対応表」）
- LightZero の ReZero は Replay 再解析の探索値を使い回す。次の着手への木の引き継ぎとは異なる。Leela Chess Zero の JAX 訓練系には新規 5 万チャンクを目安に 250 更新する設定例がある。（出典: [実装と検証](../../../../reports/survey/alphazero_implementation_survey_2026-12-16.md)、§4「六つの公開実装の対応表」）
- 探索を付け外した比較は着手時の寄与を、探索なしで別に学習した比較は教師生成も含む差を扱う。GPU の非同期呼び出し時間だけでは実時間は分からない。（出典: [実装と検証](../../../../reports/survey/alphazero_implementation_survey_2026-12-16.md)、§5–6「小さい正解から学習と対戦まで」「費用と強さの比較」）
- MiniZero の Gumbel AlphaZero は根の半減と雑音を別々に設定し、内部に PUCT を使う。直近 4 万局からの論文の 200 更新と、公開版の初期値の 500 更新は別条件。（出典: [実装と検証](../../../../reports/survey/alphazero_implementation_survey_2026-12-16.md)、§4「MiniZero の根から学習まで」）
- MiniZero は候補 16、探索 16〜31 回では半減しない。単一の木で推論をまとめる幅は既定 1。仮の損失は Gumbel の根で別の候補を選ばせる効果がなく、内部の PUCT と半減の順位には影響し得る。（出典: [実装と検証](../../../../reports/survey/alphazero_implementation_survey_2026-12-16.md)、§4「MiniZero の根から学習まで」）

## 横断的知見

- 補完: 学習時の探索回数を減らした比較と、判断時の推論をまとめた比較は別の費用を測る。条件の違い: 囲碁の少数探索の学習例は評価予算を増やし、バッチ化の研究は固定した逐次探索と対局した。（出典: [探索の芯と乱数](../../../../reports/survey/alphazero_search_chance_survey_2026-12-16.md)、§2。[実装と検証](../../../../reports/survey/alphazero_implementation_survey_2026-12-16.md)、§4）

## 見立て

- 一つの木からまとめて読むとき、候補の事前確率が少数の手に集中する局面ほど、未完了の評価を仮の損とする方法は平均値を保つ方法よりも、有力手への再訪を減らしてしまうのではないか。 状態: 未検証
  - 支える事実: 囲碁では仮の訪問数を 3 にそろえた条件で、仮の損を使った方が有用な行数は多く勝率は低かった（出典: [実装と検証](../../../../reports/survey/alphazero_implementation_survey_2026-12-16.md)、§4）。
  - 合わない事実: 事前確率の集中度別の比較はない。独立な木から集める方法では、木内で返答を待てる（出典: [実装と検証](../../../../reports/survey/alphazero_implementation_survey_2026-12-16.md)、§4）。
  - 条件の違い: 囲碁の集計は各局面の再訪率を測っていない。
  - 確かめ方: 同じ局面群を事前確率の集中度で分け、ネットと評価回数を固定する。返答前に同じ手を選ぶ割合と、逐次版の選択との一致率を比べる。
  - 出どころ: AI

## 分かっていないこと

- 単一 GPU で自己対戦と更新を並行した場合、判断待ちと推論の版の遅れが、同じ実時間での成績にどう影響するか？（出典: [実装と検証](../../../../reports/survey/alphazero_implementation_survey_2026-12-16.md)、§4・6–8）
- 同じ候補から一件ずつ送る場合とラウンド全件をまとめる場合で、期限内の有効な評価と実行手がどう変わるか？（出典: [実装と検証](../../../../reports/survey/alphazero_implementation_survey_2026-12-16.md)、§4・10）

## 撤回・更新

- 2026-12-17: 早期終了で両者負けを誤る → 通常終局でも学習と推論に共通する零和の仮定が残る（出典: [実装と検証](../../../../reports/survey/alphazero_implementation_survey_2026-12-16.md)、§3）
- 2026-12-17: 半減では各候補の配分が先に決まる → 訪問数だけを先に決める方式では、途中の結果で候補が変わり得る。（出典: [実装と検証](../../../../reports/survey/alphazero_implementation_survey_2026-12-16.md)、§4）

## 関連

- [Gumbel 探索と偶然の分岐](../methods/gumbel_search.md)
- [不完全情報での探索](../methods/imperfect_information_search.md)
- [自己対戦の教師と相手選び](../methods/self_play_learning.md)
- [Agent と学習 §2](../../../design/110_agents_and_learning.jp.md)
- [MuZero のトピック別まとめ](../framework/325_muzero.md)
