---
title: NetworkModel は primary の Network に加えて補助 Network を持ち、補助は primary の公開出力を入力に取る。補助の target は bootstrap に使わず、target を元にする Actor の行動にだけ使う
page_kind: サマリ
material: "[[docs/adr/0062-networkmodel-holds-auxiliary-network-fed-by-primary-outputs-with-target-used-only-for-acting.md|0062-networkmodel-holds-auxiliary-network-fed-by-primary-outputs-with-target-used-only-for-acting]]"
material_kind: ADR
concepts:
  - "[[docs/wiki/concepts/framework/324_dqn.md|324 Agent個別実装 DQN系列]]"
  - "[[docs/wiki/concepts/framework/315_nn.md|315 ニューラルネットワーク]]"
  - "[[docs/wiki/concepts/methods/temporal_abstraction.md|行動の時間尺度]]"
updated: 2026-12-26
---
# NetworkModel は primary の Network に加えて補助 Network を持ち、補助は primary の公開出力を入力に取る。補助の target は bootstrap に使わず、target を元にする Actor の行動にだけ使う

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#adr)

## 元の材料

[ADR 0062](../../../adr/0062-networkmodel-holds-auxiliary-network-fed-by-primary-outputs-with-target-used-only-for-acting.md) blob:d5995cb0ff489894a9624aa3686e85f0c24b494c

## 要点

- NetworkModel は primary と、primary の公開出力を入力に取る補助 Network を持てる。
- skip の補助 target は target ベースの Actor の行動に使い、学習の bootstrap には使わない。
- 特徴への勾配の扱いを選べ、後に split として loss ごとに Adam のモーメントを分ける方法を追加した。
- skip 有効時は primary・補助の online/target を同期、複製、保存の対象にする。
- 価値分解の内的 Head には行動入力で二度推論する問題がないため、後の ADR 0074 は primary の合成 Head を選んだ。
- 2026-12-26 の注記: 2 つ目の補助として、target を持たない状態価値の Network を足すことにした（ADR 0113、未実装）。skip の補助の形は変わらない。

## 内容

### 補助の役割

skip の行動を入力に取る構成では、すべてを primary に入れると行動決定後に primary の計算まで繰り返す。補助を分ければ2回目は補助だけを実行でき、特徴への勾配の扱いを境界で選べる。

### 同期と保存

補助があれば primary と同じ時点で target 同期と Actor の複製を行う。補助を使う checkpoint は各 Network の online と target を保持する。後続の価値分解では、この分割を必要としない内的 Head を primary 内に置いた。

## 主要な概念

- [324 Agent個別実装 DQN系列](../../concepts/framework/324_dqn.md)
- [315 ニューラルネットワーク](../../concepts/framework/315_nn.md)
- [行動の時間尺度](../../concepts/methods/temporal_abstraction.md)
