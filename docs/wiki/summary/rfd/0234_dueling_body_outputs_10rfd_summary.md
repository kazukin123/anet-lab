---
title: Dueling Head で Body が出力した V・A を直接合成する
page_kind: サマリ
material: "[[docs/memo/0234_dueling_body_outputs_10rfd.md|0234_dueling_body_outputs_10rfd]]"
material_kind: RFD
concepts:
  - "[[docs/wiki/concepts/framework/324_dqn.md|324 Agent個別実装 DQN系列]]"
  - "[[docs/wiki/concepts/framework/321_agent_core.md|321 Agent 共通基盤]]"
updated: 2026-12-25
---
# Dueling Head で Body が出力した V・A を直接合成する

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#rfd)

## 元の材料

[RFD0234　Dueling Head で Body が出力した V・A を直接合成する](../../../memo/0234_dueling_body_outputs_10rfd.md) blob:aa79fe379c8caa9ff86aa77d1652d5acd390629f

## 要点

- 課題 6925e7 の設計。通常の DQN と QR-DQN で Body が完成した V と A を公開すると、Dueling Head は射影を足さず行動平均を引いて合成する。
- Agent の既存設定と出力名の組で自動決定する。features も公開すれば同じ Body で Dueling を切り替えられる。IQN は既存の入力のまま。
- 価値を分解して直接合成を使う場合は内的専用入力を要求する。split 時に内的専用の Body の重みに減衰がかからない条件は [課題 46610e](../../../management/issues/issue-20261220-46610e.md) に分けた。
- 固定値、勾配、余分な射影の有無、保存と再読込、従来の特徴入力を検査する。Slice の追加には依存しない。
- 2026-12-20 に実装済み。仕様は [設計 200](../../../design/200_dqn_agents.jp.md)「Body で V と A を計算する場合」と [設計 214](../../../design/214_value_decomposition.jp.md) §2.1 にある。

## 内容

### 1. 問題とゴール

- Body が最終 Linear と行動順の組み立てまで済ませても、Dueling Head はそれを特徴とみなして再び射影していた。完成した V と A を明示したときは、そのまま合成する。
- 含めないもの: Head の構成を設定で公開すること、IQN の直接入力（τ を混ぜる特徴の契約が違う）、過去の特徴入力の重みを新しい Body へ自動で移すこと（行動順と最終層の配置が Body ごとに違う）、Branch の組み立て方と学習規則の変更。

### 3. 確定事項

- 新しい Agent 設定は足さない。Head の種類は既存の設定から、入力の方式は Body の公開名から決まる。公開名は `dueling_value` と `dueling_advantage` で、内的専用には `intrinsic_` を付ける。
- 直接合成する Head は射影も学習パラメータも持たない。補助出力の A は平均を引く前の値のままにする。
- 完成値と `features` の併記は許し、`use_dueling` を無効にすれば `features` の射影へ戻る。完成値と `value_feature`・`adv_feature` の混在は拒む。

### 4. 利用者向けの仕様

- V は [B,1]、A は [B,K]、QR では末尾に分位点の軸 N が付く。Q は V + A − A の行動平均で、平均は合法手で除かず全行動について取る。行動順は Body が保証し、入れ替わりは形から見つけられない。
- 構築時に、組の片側の欠落、特徴入力との混在、型と形の不一致、Head の Noisy 射影が有効な組み合わせを拒む。使わない初期化と `sigma0` の値も検証する。
- 価値の分解では、直接合成を使う側があれば `dedicated` を要求する。外的だけ、内的だけ、両方のどれも選べる。

### 5〜6. 実装契約と受入

- 特徴入力と IQN の経路、保存した重みの登録名・順序・形を保つ。固定値の Q、行動 1 つの Q からの勾配、保存と再読込、複製と target の同期、変更前の形式の重みの読み込みを照合する。

### 8. 範囲外の候補

- 内的 Head の最終 Linear を Body へ移すと、`split` でその重みに重み減衰がかからない場合がある。効果は測っていない。直接合成する Head の勾配ノルムは、Body に勾配があるかどうかを示さない。

## 主要な概念

- [324 Agent個別実装 DQN系列](../../concepts/framework/324_dqn.md)
- [321 Agent 共通基盤](../../concepts/framework/321_agent_core.md)
