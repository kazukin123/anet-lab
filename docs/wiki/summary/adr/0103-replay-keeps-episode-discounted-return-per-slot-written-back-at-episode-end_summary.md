---
title: Replay は、各遷移のエピソードの終わりまでの割引収益を、エピソードの終わりに書き戻す欄で持つ
page_kind: サマリ
material: "[[docs/adr/0103-replay-keeps-episode-discounted-return-per-slot-written-back-at-episode-end.md|0103-replay-keeps-episode-discounted-return-per-slot-written-back-at-episode-end]]"
material_kind: ADR
concepts:
  - "[[docs/wiki/concepts/methods/self_imitation.md|自己模倣による価値学習]]"
  - "[[docs/wiki/concepts/framework/318_rl_core.md|318 強化学習 共通基盤]]"
updated: 2026-12-26
---
# Replay は、各遷移のエピソードの終わりまでの割引収益を、エピソードの終わりに書き戻す欄で持つ

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#adr)

## 元の材料

[ADR 0103](../../../adr/0103-replay-keeps-episode-discounted-return-per-slot-written-back-at-episode-end.md) blob:12cc797e92c7c809406cdf9279f29614384f0446

## 要点

- RFD0217 の全行の SAIL項のために、指定されたときだけ Replay 本体が件ごとに割引収益の欄を持つ。
- エピソードの終わりに、その lane に残る同じエピソードの件へ後ろから書き戻し、上書きされた件は「分からない」に戻す。
- 件の上書きを知るのは本体だけで、値はエピソードが終わるまで決まらないため、入れるときにも抽選のときにも作れない。
- 抽選のときにたどる案・累積和の差で出す案・別の包みが書く案は却下。終わっていないエピソードを抽選から外す案は先送り。
- 束には割引収益と既知かの 2 つの鍵で返し、口にアルゴリズムの名前を出さない。上位エピソード記憶は自分で計算して渡す。
- ADR 0063 の形と ADR 0065 の規則はそのまま残り、欄の値は書いたときの γ と報酬のスケールで固まる。
- 2026-12-26 の注記: 欄を名前つきの複数にする（ADR 0114、未実装）。書き戻し、上書きで戻ること、値が固まることは変わらない。

## 主要な概念

- [自己模倣による価値学習](../../concepts/methods/self_imitation.md)
- [強化学習 共通基盤](../../concepts/framework/318_rl_core.md)
