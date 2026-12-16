---
title: 上位エピソード記憶の TD・下限・margin 損失
page_kind: サマリ
material: "[[docs/design/216_top_episode_memory.jp.md|216_top_episode_memory.jp]]"
material_kind: 設計文書
concepts:
  - "[[docs/wiki/concepts/methods/self_imitation.md|自己模倣による価値学習]]"
  - "[[docs/wiki/concepts/framework/324_dqn.md|324 Agent個別実装 DQN系列]]"
  - "[[docs/wiki/concepts/subjects/montezuma_revenge.md|Montezuma's Revenge]]"
  - "[[docs/wiki/concepts/subjects/dropmerge.md|DropMerge]]"
updated: 2026-12-16
---
# 上位エピソード記憶の TD・下限・margin 損失

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#設計文書)

## 元の材料

[216 上位エピソード記憶の TD・下限・margin 損失](../../../design/216_top_episode_memory.jp.md) blob:d2fc16bb21d2e774b33f764c71f46e643d2e1c42

## 要点

- SAIL 項は合成の bootstrap でも外的 Q の最大を使う。他に合法手がなければ margin の損失は 0。記憶専用の SAIL と全行の SAIL は併用できない。
- 両 DQN の `learner.top_episode.enabled` で上位エピソード記憶を有効にする。既定は無効。
- 終わったエピソードのうち Replay に残る末尾の報酬和で採用を決め、その経験を別の Replay に保持する。
- 記憶の行に掛ける TD を `td.mode`（none・plain・sail）で選び、下限の損失と margin 損失はそれぞれ別のキーで有効にする。`sail` は記憶の行の n-step 収益に SAIL項を 1 回足す。
- 全行の SAIL項を有効にすると、Replay 本体の行と `td.mode = plain` の記憶の行に同じ項が掛かる。記憶専用の `td.mode = sail` との併用は構築時に止まる。
- margin 損失は、記憶の行動の Q がほかの行動を幅以上上回るように掛け、行動を選ぶのと同じ Q で比べる。下限には割引収益が Q を上回る分だけ Huber を掛ける。
- 有効時は少なくとも 1 つの損失を選ぶ。下限と SAIL は外的 γ を定数にする。Munchausen はどの損失とも併用できる。
- 共通の記憶は格納完了を通知し、DQN Learner が VERBOSE を出す。元の lane と終了したエピソードの通算本数 `episode_count` で Atari・DropMerge の終端行と照合する。両行は Run ファイルに残り、通常画面では隠れる。
- Breakout の再測定で、下限有効時の速度中央値は 5,645.96 exp step/s、変更前の 98.75% だった。採用の確認には Atari と DropMerge の終端ログを使った。

## 内容

### 保存・損失

採用には割り引かない末尾の報酬和、学習の下限と SAIL項には遷移ごとの割引収益 G を使う。SAIL項は target の網で今の状態を評価した外的の Q（分位点は実空間へ戻して平均）から作り、全分位点に同じ値を足す。Munchausen が有効なら両方の項を足し、目標を作ってから TBO の変換を掛ける。`td.mode = sail` の SAIL項は、Replay 本体の行と skip の窓では 0。全行の SAIL項を有効にすると本体の行と `td.mode = plain` の記憶の行に同じ項が掛かり、`td.mode = sail` とは併用できない。margin 損失は価値分解では外的に β 倍の内的を足した Q で比べ、内的側には勾配を流さない。各損失は重みを掛けて束全体で平均する。上位の行には内的報酬と skip の損失を掛けず、IS 重みを 1 にする。下限の差には通常 TD の clip を掛けない。TBO では収益を変換し、Q と同じスケールで比べる。

### 設定と打ち切り

既定は無効。使うときの既定は 16 枠、最長 4,096 遷移、混合バッチのうち 32 行、`td.mode = plain`、SAIL の α 0.9・クリップ [0, 1]、margin の幅 0.1、重みはどれも 1 で、打ち切りは除外する。`terminal` で採用しても通常の TD は元の打ち切りフラグを保つが、下限や SAIL の G は打ち切り後の報酬を含まないので、残りの割引収益が非負と見込めない用途では `exclude` を使う。モード名と値の範囲は無効時も検査する。

### ログと指標の読み方

Atari・DropMerge の各 Env と採用側は同じ学習 lane の終端・打ち切りを独立に数える。不採用でも番号は進み、格納先は別の `slot` で識別する。採用時の全体と末尾の報酬和の差はコピーで失った正味の報酬で、負にもなり得る。記憶の行が無い更新と、該当の損失が無効な更新では、その指標と EMA の行が出ない。下限が有効な更新で `03_lb_active` が 0 なら、記憶から引いた全行で下限の勾配が 0 だった。SAIL項の平均と、G が target の最大外的 Q を上回る割合、記憶の行動がほかの全行動を上回る割合、margin 損失の平均と正の行の割合を、それぞれ EMA と組で出す。

### その後の変更

- 写せる長さは `max_episode_length` と通常の Replay の lane の容量の小さいほうで、打ち切りでは 1 枠を引く。和は有効数字 6 桁に丸めて比べる。
- `tie.mode`（`newer`・`shorter`・`fresh_shorter`）と `tie.fresh_shorter.lifetime_steps` を足した。`shorter` は同点ならエピソード全体が短いほうを残し、`fresh_shorter` は期限内を期限切れより上に置く（RFD0218）。
- 採用・入れ替えのログ行に全体の長さと外れた枠の情報が加わり、状態の指標に長さ（17〜19）、長さで入らなかった数（20）、期限切れ（25・26）が加わった。
- 長さ・報酬・終了の判定は、有効な行の遷移だけで数える。Replay へ積む遷移の数は有効な行の数だけ増え、フラグが未定義なら全 lane になる（§1）。

## 主要な概念

- [自己模倣による価値学習](../../concepts/methods/self_imitation.md)
- [324 Agent個別実装 DQN系列](../../concepts/framework/324_dqn.md)
- [Montezuma's Revenge](../../concepts/subjects/montezuma_revenge.md)
- [DropMerge](../../concepts/subjects/dropmerge.md)
