---
title: AtariEnv のゲーム固有 RAM メトリクスは番号付き汎用キーで参照し、意味はゲーム別の RAM 定義が持つ
page_kind: サマリ
material: "[[docs/adr/0046-atari-ram-metrics-bound-per-game-to-numbered-keys.md|0046-atari-ram-metrics-bound-per-game-to-numbered-keys]]"
material_kind: ADR
concepts:
  - "[[docs/wiki/concepts/subjects/atari.md|Atari横断]]"
  - "[[docs/wiki/concepts/framework/317_metrics.md|317 可視化・メトリクス]]"
  - "[[docs/wiki/concepts/framework/322_env_individual.md|322 Env個別実装]]"
updated: 2026-12-09
---
# AtariEnv のゲーム固有 RAM メトリクスは番号付き汎用キーで参照し、意味はゲーム別の RAM 定義が持つ

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#adr)

## 元の材料

[ADR 0046](../../../adr/0046-atari-ram-metrics-bound-per-game-to-numbered-keys.md) blob:8466a3eabd44b9840d0514f637aed3c53b77dd7c

## 要点

- ゲームごとの RAM 番地と意味を設定で定義し、メトリクスから番号付きの ram_metric を参照する。
- 番号の解釈は Run に保存された AtariEnv の設定で確認できる。
- コードに固定せず、ゲームごとの観測対象を再ビルドなしで変えられる。
- 集計は実ゲーム単位とし、定義のない番号は trace で null、scalar は出力しない。
- 後の契約ではその Step の結果を読み、残機だけを失った回と実ゲームが終わった回を区別する。

## 内容

### 記録の定義

ゲーム固有の進行を示す RAM は番地も意味もゲームによって異なる。番地番号をメトリクス名に埋めず、ゲーム別に番号・ラベル・集約方法を結び付ける。ゲームごとの C++ 表を更新する再ビルドも避けられる。

### 集計期間

実ゲーム中の全フレームを対象とし、残機を失った際の soft reset をまたいで集計する。画面表示とログでも同じ定義を使い、確定値の時点は Step の結果から読めるようにした。

### その後の変更

- 2026-12-05 の後発決定の追記: ADR 0104 で step を単位にする畳み方、数える語に付ける別の番地の条件、ゲームの終わりの値なしを足した。今ある畳み方の意味と毎フレーム読む決まりは変えない。ADR 0105 で、進行中の値を載せる補助データはラベルごとの鍵から、鍵 `ram_metric` の tensor 1 本と `EnvSpec` の要素ラベルの宣言へ移った。

## 主要な概念

- [Atari横断](../../concepts/subjects/atari.md)
- [317 可視化・メトリクス](../../concepts/framework/317_metrics.md)
- [322 Env個別実装](../../concepts/framework/322_env_individual.md)
