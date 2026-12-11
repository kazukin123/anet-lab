---
title: 作業ノート：分布型の価値学習の Atari の公開成績
page_kind: サマリ
material: "[[reports/notes/distributional_rl_atari_scores.md|distributional_rl_atari_scores]]"
material_kind: 作業ノート
concepts:
  - "[[docs/wiki/concepts/methods/tau_sampling.md|τ配置とIQN比較]]"
  - "[[docs/wiki/concepts/measurement/evaluation.md|評価と比較の条件]]"
  - "[[docs/wiki/concepts/subjects/atari.md|Atari横断]]"
  - "[[docs/wiki/concepts/subjects/montezuma_revenge.md|Montezuma's Revenge]]"
updated: 2026-12-11
---
# 作業ノート：分布型の価値学習の Atari の公開成績

[anet-lab](../../../../../README.md) › [wiki の目録](../../../index.md) › [サマリの一覧](../../README.md#作業ノート)

## 元の材料

[分布型の価値学習の Atari の公開成績](../../../../../reports/notes/distributional_rl_atari_scores.md) blob:ddbe7617c3a84f7c06e95e153f334eee080f33d1

## 要点

- FQF の原典（Dopamine、55 ゲーム、200M フレーム、30 no-op、sticky actions なし、3 seed）の人間正規化の平均・中央値は FQF 1426%・272%、IQN 1112%・218%、Rainbow 1213%・227%。
- 付録の表 4（1 seed）では Montezuma's Revenge は QR-DQN・IQN・FQF とも 0.0。Atari-5 の 5 ゲームでは、Battle Zone と Phoenix で FQF が IQN の 2 倍以上、Name This Game で下回り、Q*bert は QR-DQN より 1 桁以上低い。
- FQF は IQN よりおよそ 20% 遅く、τ を出す network の収束は保証できないと原典が書く。sticky actions の結果は v3 に無い。
- Atari-5 の論文は 5 ゲームから 57 ゲームの中央値を 10% 前後で推定する。読んだ範囲に FQF は出てこない。
- FQF を探索の手法と組み合わせて Montezuma's Revenge で測った報告は見つからなかった。

## 内容

### FQF の Atari の成績と Atari-5

FQF は arXiv の PDF（v3）の §4・§5 と付録を、Atari-5 は arXiv の HTML（v1）の §1〜§8 の始めを読んだ。FQF は IQN に τ を状態ごとに出す network（学習率 2.5e-9、RMSProp、畳み込みへ勾配を戻さない）を足し、τ 8・32・64 本の 6 ゲームの平均では IQN を上回った。原典は、人間の点に届かないゲームの多くを探索を要するもの（Montezuma's Revenge・Venture）とし、探索の手法との組み合わせを今後の方向に挙げる。Atari-5 の表 3 では IQN の 57 ゲームの中央値 237 に対し推定 215、Rainbow は 227 に対し 225。

## 主要な概念

- [τ配置とIQN比較](../../../concepts/methods/tau_sampling.md)
- [評価と比較の条件](../../../concepts/measurement/evaluation.md)
- [Atari横断](../../../concepts/subjects/atari.md)
- [Montezuma's Revenge](../../../concepts/subjects/montezuma_revenge.md)
