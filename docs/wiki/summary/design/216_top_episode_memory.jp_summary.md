---
title: 上位エピソード記憶と SIL の下限の損失
page_kind: サマリ
material: "[[docs/design/216_top_episode_memory.jp.md|216_top_episode_memory.jp]]"
material_kind: 設計文書
concepts:
  - "[[docs/wiki/concepts/methods/self_imitation.md|自己模倣による価値学習]]"
  - "[[docs/wiki/concepts/framework/324_dqn.md|324 Agent個別実装 DQN系列]]"
  - "[[docs/wiki/concepts/subjects/montezuma_revenge.md|Montezuma's Revenge]]"
  - "[[docs/wiki/concepts/subjects/dropmerge.md|DropMerge]]"
updated: 2026-11-29
---
# 上位エピソード記憶と SIL の下限の損失

## 元の材料

[216 上位エピソード記憶と SIL の下限の損失](../../../design/216_top_episode_memory.jp.md) blob:d040c36c973d6d0de37f7ff8ca544e2ddc7bb17a

## 要点

- RFD0201 の実装前の設計である。設定キーはまだ使えない。
- 終わったエピソードのうち Replay に残る末尾の報酬和で採用を決め、その経験を別の Replay に保持する。
- 混合バッチの各行に掛ける損失をモードで切り替え、下限には割引収益が Q を上回る分だけ Huber を掛ける。
- 共通の記憶は格納完了を通知し、DQN Learner が VERBOSE を出す。元の lane と終了したエピソードの通算本数 `episode_count` で Atari・DropMerge の終端行と照合する。DropMerge では Env の VERBOSE 終端行から得点・手数・終了理由を引ける。両行は Run ファイルに残り、通常画面では隠れる。
- 設定例、実際のログ、速度と抽選の測定結果は実装時に追記する。

## 内容

### 保存・設定・損失

採用には割り引かない末尾の報酬和、学習の下限には遷移ごとの割引収益を使う。既定は無効。使うときの既定は 16 枠、最長 4,096 遷移、混合バッチのうち 32 行で、打ち切りは除外する。下限だけ、下限と TD、TD だけの 3 モードがある。下限の差には通常 TD の clip を掛けない。TBO では収益を変換し、Q と同じ尺度で比較する。

### ログと指標の読み方

Atari・DropMerge の各 Env と採用側は同じ学習 lane の終端・打ち切りを独立に数える。不採用でも番号は進み、格納先は別の `slot` で識別する。採用時の全体と末尾の報酬和の差はコピーで失った正味の報酬で、負にもなり得る。順位低下の累計から、失った報酬がどの部屋で出たかは分からない。`lower_bound`・`lower_bound_td` では、上位から引いて下限に該当する行がなければ有効割合は 0、上位から引かなければ値の行が出ない。`td` ではこの指標が出ないので、実抽選の有無は読み取れない。

## 主要な概念

- [自己模倣による価値学習](../../concepts/methods/self_imitation.md)
- [324 Agent個別実装 DQN系列](../../concepts/framework/324_dqn.md)
- [Montezuma's Revenge](../../concepts/subjects/montezuma_revenge.md)
- [DropMerge](../../concepts/subjects/dropmerge.md)
