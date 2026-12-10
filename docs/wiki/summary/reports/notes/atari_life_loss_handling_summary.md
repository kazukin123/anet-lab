---
title: 作業ノート：Atari の学習で命を失うことの扱い
page_kind: サマリ
material: "[[reports/notes/atari_life_loss_handling.md|atari_life_loss_handling]]"
material_kind: 作業ノート
concepts: []
updated: 2026-12-09
---
# 作業ノート：Atari の学習で命を失うことの扱い

[anet-lab](../../../../../README.md) › [wiki の目録](../../../index.md) › [サマリの一覧](../../README.md#作業ノート)

## 元の材料

[Atari の学習で命を失うことの扱い](../../../../../reports/notes/atari_life_loss_handling.md) blob:d2c163f0ab0bb1fb39ef1182dd02c04bfa95d0bc

## 要点

- ALE の Montezuma's Revenge には、最後の命のときに次の面へ進めない不具合がある（Go-Explore の Supplementary Information）。
- 方策で探索する形の Go-Explore は、命を失っても罰が無いので、危険を越えるためや部屋の入口へ早く戻るために命を捨てることを覚え、宝の部屋に命を残さずに着いて先へ進めなかった。この形に限って、最初に命を失った時点でエピソードを終えた。負の報酬は使っていない。
- Machado ら（JAIR 2018）§3.1 は、学習で命を失うとエピソードを終える形（Mnih ら 2015）が成績を下げうるという Bellemare ら（2016b）の報告を引き、ゲーム固有の情報を減らすためにも、終端には game over だけを使うよう勧める。命を失ったときの負の報酬は論じていない。
- Dopamine の Montezuma の公開設定は `terminal_on_life_loss = False`。
- Montezuma's Revenge で、エピソードを続けたまま命を失ったときに負の報酬を与えて比べた報告は、今回の検索では見つからなかった。

## 内容

### 命を失うことの扱いの事例

原典の本文を読んで確かめた（Go-Explore は arXiv の PDF の Supplementary Information、Machado らは ar5iv の HTML の §3.1）。事例は、命を失った時点でエピソードを終える形（Go-Explore の policy-based、Mnih ら）と、終えない形（Machado らの勧め、Dopamine の既定）に分かれ、負の報酬を与える形は見つからなかった。Bologna 大学の学位論文が負の報酬を扱うと検索結果の要約にあったが、本文は読んでいない。
