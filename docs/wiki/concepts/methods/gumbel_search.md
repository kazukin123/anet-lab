---
title: Gumbel 探索と偶然の分岐
page_kind: 手法
aliases:
  - Gumbel AlphaZero
  - Gumbel MuZero
  - MCTS
  - PUCT
  - Sequential Halving
  - completed Q
  - afterstate
  - progressive widening
  - 共通乱数
description: Gumbel による実行手の改善と、未訪問手を補った教師の改善は前提が違う。不偏な標本でも手を選んだ後の期待値は下がり得る。
updated: 2026-12-20
---
# Gumbel 探索と偶然の分岐

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [手法](../../index.md#手法)

## 今の結論

Gumbel による実行手の改善と、未訪問手を補った教師の改善は前提が違う。不偏な標本でも手を選んだ後の期待値は下がり得る。

## 分かっていること

### anet の知見

なし

### 外の事例

- 同じ Gumbel 標本で抽出時の首位を候補に残し、正確な Q の単調変換を足して再順位付けする場合、元方策の期待値を下回らない。確率順だけの候補選択には反例がある。（出典: [探索の芯と乱数](../../../../reports/survey/alphazero_search_chance_survey_2026-12-16.md)、§1「実際に打つ手」）
- 訪問した手の真の Q と未訪問手を埋める真の方策価値があれば、どの集合を訪問しても教師の改善が成り立つ。近似補完では既知の手が平均より上か下かを誤り得る。（出典: [探索の芯と乱数](../../../../reports/survey/alphazero_search_chance_survey_2026-12-16.md)、§1「学習に渡す分布」）
- 9 路囲碁で Gumbel MuZero は学習時 2 回でも学習し、通常の MuZero は 16 回以下で失敗した。評価は 800 回、2 seed。チェスの AlphaZero 比較は学習時 400 回だった。（出典: [探索の芯と乱数](../../../../reports/survey/alphazero_search_chance_survey_2026-12-16.md)、§2「学習と評価の読み分け」）
- Ms. Pac-Man では候補を再測定しない予算でも学習した。Beam Rider では Q に大きな係数を掛けすぎると悪化した。（出典: [探索の芯と乱数](../../../../reports/survey/alphazero_search_chance_survey_2026-12-16.md)、§2「学習と評価の読み分け」）
- Legends of Code and Magic には自ターンだけを読む例、応答まで読む例、PPO の例がある。ルールと学習量が異なり、探索範囲だけの優劣は分からない。（出典: [探索の芯と乱数](../../../../reports/survey/alphazero_search_chance_survey_2026-12-16.md)、§2「探索を浅くする場合と省く場合」）
- Hero Academy では 5 手の手順を一括で求める方が時間の均等割りより良好だった。Hearthstone には毎手探索し直し、木を引き継いで初手に多く配る例がある。新情報での再探索はこれらを踏まえた比較案。（出典: [探索の芯と乱数](../../../../reports/survey/alphazero_search_chance_survey_2026-12-16.md)、§2「同じ席が続けて打つときの再探索」）
- Stochastic MuZero の実験では確率を訪問数＋1 で割って最大の結果を選び、共著者の擬似コードは確率から引く。SGAZ は Tetris Block Puzzle で Gumbel と偶然ノードを組み合わせた。（出典: [探索の芯と乱数](../../../../reports/survey/alphazero_search_chance_survey_2026-12-16.md)、§3「偶然と観測を木のどこに置くか」）
- 2048 で Kao らが組み合わせたのは学習モデルを使う Gumbel MuZero と Stochastic MuZero。共著者の博士論文では根の候補 3 手で学習時 3 回が 16・50 回を上回った。学習時 3 回のモデルは評価 50 回で平均 394,645 点、評価 3 回で 359,721 点。（出典: [探索の芯と乱数](../../../../reports/survey/alphazero_search_chance_survey_2026-12-16.md)、§3「偶然と観測を木のどこに置くか」）
- 主要な結果だけを列挙して残りを捨てると、確定手との順位が逆転する例がある。固定した評価で残りを条件付き抽出する推定の分散には、残りの確率質量の二乗が掛かる。（出典: [探索の芯と乱数](../../../../reports/survey/alphazero_search_chance_survey_2026-12-16.md)、§4「列挙と抽出の境界」）
- Sparse sampling は先読みの深さに対し計算が指数的に増える。結果側の progressive widening で再訪を増やすと、少数の結果への偏りが残り得る。（出典: [探索の芯と乱数](../../../../reports/survey/alphazero_search_chance_survey_2026-12-16.md)、§4「深さを残す方法」）
- 二手の不偏な一回の評価を強く反映した計算例で、実行の期待値は 0.45 から約 0.2501 に落ちた。正規化は小差の順位を保っても事前分布に対する影響を増幅し得る。（出典: [探索の芯と乱数](../../../../reports/survey/alphazero_search_chance_survey_2026-12-16.md)、§5「推定誤差で優劣が逆転する例」）
- 表形式 AlphaZero の初期 W/N は [0,1] で、0 が負け、+0.5 が互角。学習時 1 手 6 回で初期値が +0.5 と 0 の EWN333 の最終 WRp は 43.05% と 10.62%。EWN333 は約 25 回、CDCPPPP は約 100 回で差がほぼ消えた。最大確率手を評価した結果に限る。（出典: [探索の芯と乱数](../../../../reports/survey/alphazero_search_chance_survey_2026-12-16.md)、§5「推定誤差で優劣が逆転する例」）
- 共通乱数で手の差の分散が下がるのは共分散が正のとき。Pig では経路分の出目列を根だけで共有した方が、短い列を各節点で共有するより良かった。最低回数を増やすと候補の幅と競合する。（出典: [探索の芯と乱数](../../../../reports/survey/alphazero_search_chance_survey_2026-12-16.md)、§6「共通乱数と最低回数」）
- 異分散の最良手識別や上位集合の誤りに関する保証は、分布と独立性などの前提があり、元方策との価値差の保証とは異なる。（出典: [探索の芯と乱数](../../../../reports/survey/alphazero_search_chance_survey_2026-12-16.md)、§6「分散と順位に応じた配分」）
- Oren らが探索方式を替えて学習したのは 9 路盤。チェスを含む比較はネットを固定した。（出典: [探索の芯と乱数](../../../../reports/survey/alphazero_search_chance_survey_2026-12-16.md)、§7）
- Mctx と LightZero は半減で予定訪問数を固定し、次の再訪先を逐次選ぶ。MiniZero は候補を切り詰めるが、候補 16 で探索 16〜31 回なら一度も半減しない。（出典: [実装と検証](../../../../reports/survey/alphazero_implementation_survey_2026-12-16.md)、§4「半減のラウンドをまとめる条件」「MiniZero の根から学習まで」）

## 横断的知見

- 補完: 候補を均等に訪ねた後、回数に基づく教師と価値に基づく教師では未訪問手への重みが異なる。条件の違い: 前者の訪問配分が同じでも、後者は補完した値の誤りに影響される。（出典: [探索の芯と乱数](../../../../reports/survey/alphazero_search_chance_survey_2026-12-16.md)、§1。[学習と自己対戦](../../../../reports/survey/alphazero_learning_survey_2026-12-16.md)、§1）

## 見立て

- 根での候補を固定したとき、結果のばらつきが大きい手に最初の評価を追加すると、全候補に均等に追加するより、優れた手が最初に落ちる頻度が下がるのではないか。 状態: 未検証
  - 支える事実: 一度ずつの不偏な測定でも、偶然よい値を得た手を選んで期待値が下がる例がある（出典: [探索の芯と乱数](../../../../reports/survey/alphazero_search_chance_survey_2026-12-16.md)、§5）。
  - 合わない事実: 未訪問手の補完だけでも逆転が起きる。候補から漏れた手は追加測定できない（出典: [探索の芯と乱数](../../../../reports/survey/alphazero_search_chance_survey_2026-12-16.md)、§5）。
  - 条件の違い: 二手の反例と、複数候補を半減させる比較では候補数が違う。
  - 確かめ方: 真値の分かる小例で候補と総評価回数を固定し、ばらつきの推定に使った標本も含めて、最良手が最初の半減で落ちた割合を比べる。
  - 出どころ: AI

## 分かっていないこと

- 結果側の反復に予算を回すとき、候補の漏れと途中脱落のどちらが最終的な価値差を支配するか？（出典: [探索の芯と乱数](../../../../reports/survey/alphazero_search_chance_survey_2026-12-16.md)、§7–8）
- 同じ根の候補と乱数で、偶然の独立抽出と訪問数による配分が半減の途中脱落率をどう変えるか？（出典: [探索の芯と乱数](../../../../reports/survey/alphazero_search_chance_survey_2026-12-16.md)、§3・10）
- ターンの持ち時間を揃えると、毎手の再探索、手順の一括実行、観測後の再探索で、時間切れと後半の選択損失はどう変わるか？（出典: [探索の芯と乱数](../../../../reports/survey/alphazero_search_chance_survey_2026-12-16.md)、§2・10）

## 撤回・更新

- 2026-12-17: 初期 W/N の大小だけで比較 → 0 は負け、+0.5 は互角を表す勝率での比較（出典: [探索の芯と乱数](../../../../reports/survey/alphazero_search_chance_survey_2026-12-16.md)、§5）

## 関連

- [不完全情報での探索](../methods/imperfect_information_search.md)
- [自己対戦の教師と相手選び](../methods/self_play_learning.md)
- [探索の正しさと計算費の測り方](../measurement/search_evaluation.md)
- [Agent と学習 §2](../../../design/110_agents_and_learning.jp.md)
- [MuZero のトピック別まとめ](../framework/325_muzero.md)
