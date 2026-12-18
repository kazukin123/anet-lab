---
title: LLMでRLの更新則を発見する研究
page_kind: サマリ
material: "[[reports/survey/llm_rl_algorithm_discovery_2026-11-07.md|llm_rl_algorithm_discovery_2026-11-07]]"
material_kind: サーベイ
concepts:
  - "[[docs/wiki/concepts/methods/llm_prior_knowledge.md|LLMの外部知識と探索]]"
  - "[[docs/wiki/concepts/measurement/evaluation.md|評価と比較の条件]]"
  - "[[docs/wiki/concepts/methods/model_based_evidence.md|Model-based Atariの評価]]"
updated: 2026-11-28
---
# LLMでRLの更新則を発見する研究

[anet-lab](../../../../../README.md) › [wiki の目録](../../../index.md) › [サマリの一覧](../../README.md#サーベイ)

## 元の材料

[LLMでRLの更新則を発見する研究](../../../../../reports/survey/llm_rl_algorithm_discovery_2026-11-07.md) blob:3e7d39c6f14476681ecafaa156ee23f5c1691dff

## 要点

- この分野の出力は、学習済みの行動方策とは限らない。たとえば「方策を大きく変えすぎないための罰則の式」を生成し、その式を使って複数の方策を学習する。外側では式を探索し、内側では通常のRLを実行する。したがって、環境を1回学習する費用と、よい式を見つけるまでの総費用を分ける必要がある。
- How Should We Meta-Learn の各アルゴリズムの発見は1回で、評価には16の環境seedを使う。したがって16回の独立した発見の実証ではない。さらにSGDから始める一部の比較は、評価環境ごとに学習率を調整するため、著者自身がfew-shotの条件とする。未見環境への無調整の転用とは区別される。本文 §6、§7.2、§8
- Multiagent Learning の実証は小規模ゲームの正確なゲーム木評価で、PSROの応答もvalue iterationによる。深層RLの学習成功を直接示す結果ではない。主評価は同系統のゲームへの転用が中心で、独立したAlphaEvolve探索は1回。人の選択を含み、収束保証もない。v3 §4、§6 Limitations
- DiscoGen の実験は3種類の公開モデルを用いる。既存実装から始める条件は空の関数から始める条件より成功しやすいが、生成物も既存実装に近づく。成功した試行だけを集めた分析でも、全体では固定の既存手法が上回る。個別の成功例を「RL更新則発見の全般的優位」には広げられない。公刊本文 §5、§8、Appendix I.2
- 損失だけを探索する公開設定は、探索用がMinAtarのBreakoutとFreeway、評価用がAsterixとSpaceInvaders。ほかの変更フラグはfalseである。ALEの画像Atari全般への転用評価ではない。固定設定

## 内容

### 1. 何を発見させるか

この表は調査上の整理である。生成箇所が違えば、失敗の意味も違う。損失だけの探索で悪い成績が出た場合と、学習loopを含めた生成でコードが動かなかった場合を、同じ「アルゴリズムの質」でまとめない。

### 2. How Should We Meta-Learn：単純な式と大きな更新器の違い

本調査での読み方は、「LLMなら任意の更新器をよくできる」ではなく、入力と出力が小さく、既存式からの変化を評価しやすい箇所が、比較的扱いやすいという条件付きの結果である。これは後述のDiscoGenの「変更可能な部分を増やすと失敗が増える」という観察とも整合するが、両論文の数値を直接合算した結論ではない。

### 3. 公開LPO実装の探索条件

事前検査は、有限性全般、`r=1`での値、同点での勾配を直接検査していない。`relu`で非負にはできても、同点で値と勾配が0になる条件まで自動的に満たすわけではない。これは公開コードの検査範囲の指摘であり、論文掲載のすべての生成式が条件違反だという判断ではない。

## 主要な概念

- [LLMの外部知識と探索](../../../concepts/methods/llm_prior_knowledge.md)
- [評価と比較の条件](../../../concepts/measurement/evaluation.md)
- [Model-based Atariの評価](../../../concepts/methods/model_based_evidence.md)
