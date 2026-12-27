---
id: issue-20261225-ddebd1
title: ResBlock を pre で正規化ありにすると、入力とチャネル数が違う構成では 1 つ目の正規化の大きさが合わず構築できない
status: 未着手
raised: 2026-12-25
phase: 監査
scope: ResBlockModule の 1 つ目の正規化の層を作る箇所
kind: コード
area:
  - 315_nn
type: 不具合
domain: 基盤
ai_judge: 残件有り
ai_judged: 2026-12-27
docs:
  - docs/design/130_neural_networks.jp.md
rfd:
priority: 中
depends: []
parent:
value: 2
urgency: 3
risk: 1
size: 1
wsjf: 6
resolved:
resolution:
memo:
tags: []
---

## 背景

2026-12-25 の定常整備の監査（観点 defect、範囲 315_nn）で見つかった。開発者に質問はしていない。コードを読んで確かめたもので、実際には走らせていない。

nn_modules.cpp は[直近 90 日](../../../reports/stats/stats.json)の変更が 11 回で、これを超える src の cpp は 10 本なので、urgency を 2 から 3 に補正した。

## 事象

ResBlock の 1 つ目の正規化は、post では `conv1` の出力に、pre では入力にかかる。ところが、層の大きさは順序によらず出力のチャネル数で作る。

- 作る側: [1715 行](../../../src/core/base/src/nn_modules.cpp#L1715)は、`res.activation_mode` を見ずに `config_.channels` を渡す。
- 使う側: pre では [1818 行](../../../src/core/base/src/nn_modules.cpp#L1818)が、入力（チャネル数は `in_channels`）をそのまま渡す。
- pre でチャネル数が変わる構成は、コードが想定している。[1823 行](../../../src/core/base/src/nn_modules.cpp#L1823)のコメントは、次元が変わるときに活性化のあとの値から shortcut を射影すると書く。

止まる設定の例は、32 チャネルの Conv2d の後ろに次の block を置いたものである。

```text
net.block.[ResUp].type = ResBlock
net.block.[ResUp].res.channels = 64
net.block.[ResUp].res.activation_mode = pre
net.block.[ResUp].res.norm_type = group
net.block.[ResUp].res.group_norm_groups = 4
```

GroupNorm の重みは 64 個、入力は 32 チャネルなので、構築時の仮の forward で libtorch の例外になる。`res.norm_type = batch` でも、統計の大きさが合わず同じように止まる。`none` のとき、post のとき、チャネル数が同じときは起きない。

## 影響

- pre の ResNet のように、ResBlock でチャネル数を増やしながら正規化を入れる網を組めない。
- 例外の文は libtorch のもので、どの block のどの設定キーが原因かを示さない。正しい設定なので、書き直す所も分からない。
- 出荷設定で pre かつ正規化ありの ResBlock は 6 つあり、どれも前に置いた Conv2d でチャネル数を合わせているので止まらない。黙って誤った結果になることも無い。

## 対応方針

1 つ目の正規化の大きさを、pre では `in_channels`、post では今までどおり `config_.channels` にする。チャネル数が同じ構成では大きさも parameter の名前も変わらないので、既存の checkpoint はそのまま読める。

テストは、チャネル数が変わる pre の ResBlock を `group` と `batch` で作り、出力の形と、1 つ目の正規化の重みの数が入力のチャネル数であることを確かめる。

## 対応内容
