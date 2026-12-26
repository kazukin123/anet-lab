---
title: DropMerge の上位エピソード記憶と全行の SAIL 項の探索履歴
page_kind: サマリ
material: "[[docs/experiments/default-dqn/dropmerge/2026-12-08_top-episode-memory-and-all-row-sail.md|default-dqn/dropmerge/2026-12-08_top-episode-memory-and-all-row-sail]]"
material_kind: 実験記録
concepts:
  - "[[docs/wiki/concepts/methods/self_imitation.md|自己模倣による価値学習]]"
  - "[[docs/wiki/concepts/subjects/dropmerge.md|DropMerge]]"
  - "[[docs/wiki/concepts/measurement/evaluation.md|評価と比較の条件]]"
updated: 2026-12-11
---
# DropMerge の上位エピソード記憶と全行の SAIL 項の探索履歴

[anet-lab](../../../../../../README.md) › [wiki の目録](../../../../index.md) › [サマリの一覧](../../../README.md#実験記録)

## 元の材料

[DropMerge の上位エピソード記憶と全行の SAIL 項の探索履歴](../../../../../experiments/default-dqn/dropmerge/2026-12-08_top-episode-memory-and-all-row-sail.md) blob:4c81e93742af1d857a279d4f5d9363eaef05f363

## 要点

- 47e のレシピ（IQN32 stratified＋Munchausen、NoisyNet、UQE の ε 1e-4、NoDropTimeout 罰 −20、B256/RR1）に、上位エピソード記憶と全行の SAIL 項を足した 3 群（D01: 記憶の行の TD・下限・全行の SAIL 項、D02: 全行の SAIL 項だけ、D03: 記憶の行の TD だけ）を各 1 本（seed 1）、50M 流し、流し直さない同じ seed の対照 3 本（47e・47d・nzrep）と比べた。
- 3 群とも 40〜50M の Greedy（Eval3）が対照の範囲の外で、物差し（対照 3 本の幅 104）を超えて低かった。順は D02、D03、D01 で、50M の評価専用 Run でも同じ順だった。
- NoDropTimeout で終わる局は、全行の SAIL 項を入れた D01・D02 だけで出た。D03 と対照はどの窓でも 0 だった。
- Q の最大と勾配のクリップの大きな上昇は、上位エピソード記憶を入れた D01・D03 だけで出た。D01 は戻らず、D03 は 30M 以降に下がったが点は戻らなかった。
- D03 は 0〜10M で 3 群と対照のうち最も高く、10M 以降は横ばいで、局の長さと maxrank が伸びなかった。
- ダブルスイカはどの評価でも 0 だった。

## 内容

### 条件と対象 Run

3 群は RTX 4060 の機械で、2026-12-08 の Release（`667f16b0`）で走った。対照はメイン機で前に走った Run。47e との実効設定の差は、群のキー、指標だけの probe のバッチの大きさ、設定キーの名前の付け替え、無効の機能の新しいキー、表示のキーだけだった。上位エピソード記憶は既定値（16 本、1 回の更新で記憶から 32 行）、全行の SAIL 項は α 0.9、[0, 1] に切った。評価専用 Run は 50M の checkpoint で 5 種の評価を各 5,000 局行った。物差しは同じ seed の対照 3 本の Eval3 の範囲の幅（10M ごとに 31・21・19・40・104）。

### 評価の点と終わり方

40〜50M の Eval3 は D01 353、D02 1,179、D03 803、対照 1,422〜1,526。評価専用 Run の `53_evalg` は D01 255、D02 1,195、D03 794（seed 2 の 47c は 1,295）。Eval3 の NoDropTimeout の割合は D01 が 20〜77%、D02 が 37〜43%、評価専用 Run の Greedy では 99.9% と 36%。D02 の 40〜50M の maxrank は 10.06（対照 10.30〜10.40）、局の長さは 618 step（対照 251〜261）。D03 の 0〜10M は 772（対照 639〜670）、10M 以降は 753〜803、局の長さは 176〜185 step のままだった。

### 学習の中身

バッチ内の Q の最大は、D01 が 5.5M から上がり 40〜50M で 308 万、勾配は 20M 以降ほぼ全部クリップされた。D03 は 10〜30M に 158〜220、クリップは最大 92%（15〜20M）で、40〜50M に 18、23% へ下がった。D02 は 4.5 以下でクリップ 0。D01 の Q が上がり始めた前後、下限が効いた行（5〜10M 1.9%）と全行の SAIL 項が効いた行（2.2%）は少なかった。記憶は D01 が 20M 以降ほぼ入れ替わらず、D03 は 10M 以降 5,170〜5,330 行で、50M で記憶から引いた行は延べ約 625 万行。機序は確かめていない。

## 主要な概念

- [自己模倣による価値学習](../../../../concepts/methods/self_imitation.md)
- [DropMerge](../../../../concepts/subjects/dropmerge.md)
- [評価と比較の条件](../../../../concepts/measurement/evaluation.md)
