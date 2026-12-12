---
title: Atari のメトリクスに最後の報酬からの長さと RAM の滞在・条件・今の値・初めての時点を足す
page_kind: サマリ
material: "[[docs/memo/0220_atari_stall_metrics_and_ram_conditions_10rfd.md|0220_atari_stall_metrics_and_ram_conditions_10rfd]]"
material_kind: RFD
concepts:
  - "[[docs/wiki/concepts/subjects/atari.md|Atari横断]]"
  - "[[docs/wiki/concepts/subjects/montezuma_revenge.md|Montezuma's Revenge]]"
  - "[[docs/wiki/concepts/measurement/diagnostic_cost.md|計測の負荷と比較条件]]"
  - "[[docs/wiki/concepts/framework/322_env_individual.md|322 Env個別実装]]"
  - "[[docs/wiki/concepts/framework/320_env_core.md|320 Env 共通基盤]]"
  - "[[docs/wiki/concepts/framework/317_metrics.md|317 可視化・メトリクス]]"
updated: 2026-12-05
---
# Atari のメトリクスに最後の報酬からの長さと RAM の滞在・条件・今の値・初めての時点を足す

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#rfd)

## 元の材料

[RFD0220　Atari のメトリクスに、最後の報酬からの長さと、RAM の滞在・条件・今の値・初めての時点の畳み方を足す](../../../memo/0220_atari_stall_metrics_and_ram_conditions_10rfd.md) blob:a5c639c34aa6100f426955be6cbfc8d22310d18e

## 要点

- Montezuma のゲームが道の途中で止まって打ち切りまで続く形を調べるのに、最後の報酬からの長さ、部屋ごとにいた長さ、命を失った部屋などが今のメトリクスに無い。
- Step の結果の鍵に `last_reward_steps` と `since_reward_steps` を足し、今の `game_len` を `game_steps` に改める。グラフの tag の名前は変えない。
- RAM メトリクスの畳み方に `last_seen`（最後に読んだ値）、`stay_steps:N`（step の終わりの値が N だった step の数）、`first_seen_steps:N`（初めて N になった時点の step の数）、`change_count:A:B`（値が A から B に変わった回数）を足す。畳み方は 12 語になる。
- 数える畳み方に、別の番地の値の条件を `when` で付けられる（`0xBA dec_count when 0x83 == 22`）。
- `first_seen_steps:N` は、一度も N にならないゲームでは、実ゲームの終わりでも値なし（NaN）を返す。
- Montezuma に定義 98 本を足し、番号つきの定義は 135 本になる。ログ行と画面は、何も起きていない定義を省く。
- 補助データの RAM の値は tensor 1 本にまとめ、要素のラベルは Env の仕様の新しい欄 `aux_spec` で宣言する。Evaluation Trace のダンプは、宣言した鍵を要素ごとにラベルつきで出す。
- 部屋に入った側は、`change_count:A:B` で、元の部屋ごとの回数として定義できる。Montezuma の定義（部屋 22 に、部屋 14・21・23 から入った回数など 4 本）は、数え落とさないことを確かめてから足すので、この RFD では入れない（未決）。

## 内容

### 目的と問題

Montezuma の n-step 10 の群の Greedy では、3,500・3,600・5,600 点のゲーム 149 本のうち 144 本が、27,000 step の打ち切りで終わった。段 118 は、部屋 21 の右端と部屋 22 の左端を 1 手ごとに行き来していた。
この止まり方を調べる値（最後に報酬が出た step とそこからの長さ、部屋ごとにいた長さ、命を失った部屋、剣で倒した部屋、ゲームの終わりにいた部屋、今の部屋、部屋に入った側、部屋に初めて入った step）は、今の畳み方 8 語と、番地と畳み方の 2 語の書式では書けない。
今ある 8 語の意味、値なしの規則、集計の単位は変えない。学習の信号も変えない。tag の番号の振り直しは RFD0108 へ送る。

### 現状

RAM メトリクスは、1 つの番地を `act()` のたびに読み、実ゲーム 1 回ぶんを整数 1 つに畳む。出口は、Step の結果の鍵 `ram_metric.[n]`、補助データの `ram_metric.<ラベル>`、ゲーム完了のログ行の 3 つである。
補助データは、番号つきの定義ごとに tensor 1 個を Step のたびに作る。読むのは、AtariView のオーバーレイ、Evaluation Trace のダンプ、テストである。
段 118 の Run（50M、学習側 128 lane）では、ゲームごとの記録が学習側 18,465 行・6.1 MB、評価側 1,024 行、ゲーム完了のログ行が 19,824 行・3.98 MB だった。記録のファイルの全体は 3.1 GB だった。
Montezuma の部屋の番地（`0x83`）は、0〜23 の外の値を取らない（段 115 の seed 2 の Run の 36,166 ゲームで、`rooms_visited` が、入った部屋の数に等しかった）。部屋 22 の出入り口は、部屋 14（梯子）・部屋 21（左）・部屋 23（右）の 3 つである。
鍵としての `game_len` は、RFD0220 とこのサマリを除いて 407 ファイル 9,197 行にあり、過去の記録（実験記録と、RFD・実装計画）を除くと 24 ファイル 194 行である。

### 確定事項

`last_reward_steps` は、丸める前の報酬が 0 でなかった最後の時点の `game_steps` で、1 度も出ていなければ 0 である。`since_reward_steps` は `game_steps` との差である。数える範囲は `game_score` と同じで、値なしの規則は `game_steps` と同じである。報酬が 1 度も出ないゲームでは、`since_reward_steps` がゲームの長さになる。
`game_len` は、鍵・補助データ・ログ行・記録の列・グラフの値の鍵・コード・今の設計文書・用語集で `game_steps` に改め、別名は残さない。直すのは 9 ファイル 52 行（用語集の 1 行は起草で直した）、残すのは 15 ファイル 142 行である。
条件の書式は `<番地> <畳み方> when <番地> <比べ方> <値>` で、比べ方は 6 つ、条件は 1 つだけである。付けられるのは数える語（`_count` の 6 語と `stay_steps:N`）だけである。
ログ行とオーバーレイは、数える語が 0 の定義と、値なしの定義を省き、到達値の語は常に出す。
`since_reward_steps` のグラフ 5 本（学習側 3、Greedy の評価 2）を、どの Atari の Run にも出る設定に足す。Montezuma の新しい定義は記録の列だけに足し、グラフは足さない。
ゲームオーバーで終わったゲームでは、最後の命を失った部屋は `roomNN_lost` に入らない（残機の番地が減らない）。その部屋は `room_last` で読む。
設計判断の記録を 2 本起こす（ADR 0104・ADR 0105）。

### 選ばなかった形

値ごとに分けた数を 1 つの定義で返す形、滞在をフレームで数える形、一度も起きなかった時点に −1 を返す形は選ばなかった。
部屋に入った側を x の値の条件で分ける形は、部屋が変わるフレームの x を確かめる必要があり、しきい値も測らないと決められないので、選ばなかった。
部屋の移り方の定義 4 本を先に入れて、実装のあとの Run で確かめる形も選ばなかった。確かめが済むまでの Run の列が、少なめに出ている恐れがある。
ラベルの渡し方では、Step の結果に文字列の対応を足す形、`EnvSpec.info` に入れる形、画面が設定から読む形を選ばなかった。補助データを、値と「出す」の印の 2 本に分ける形も選ばなかった。

### 仕様と実装契約

`stay_steps:N` は、frame skip の窓の最後のフレームの値で数える。命を失ったあとの NOOP などのフレームは、どの step にも属さない。同じ番地の全部の N の `stay_steps` を足すと `game_steps` に等しい。
`change_count:A:B` は、今ある `_count` の語と同じく、毎フレームの値を前のフレームと比べる。A と B が同じ定義は ERROR にする。
定義の値は、語の数（2 か 6）、番地、畳み方、引数、`when`、条件の番地、比べ方、値の順に検査し、合わなければ設定を読むときに ERROR にする。引数つきの語に `:` が無い値と、引数の無い語に `:` を付けた値は、畳み方の一覧を示す文になる。
補助データの `ram_metric` は float32 の tensor 1 本で、要素は番号の小さい順、出さない定義は NaN である。ゲームごとの記録は、値なしを `null` と書く。番号つきの定義が無いゲームでは、仕様にも補助データにも載せない。番号なしの `ram_metric` は、Step の結果の鍵としては未知にする。
`aux_spec` は、仕様どうしの比較には入れず、仕様の JSON には出す。
Evaluation Trace のダンプの口は、行動の仕様の代わりに Env の仕様を受け取り、宣言した鍵を `step_result.aux.<鍵>.<ラベル>=値` に開いて、NaN の要素を省く。読む側は、平らに並べた要素の数をラベルの数と照らし、違えば例外で止める。形の次元は照らさない。宣言した鍵が補助データに無ければ、項目を出さない。鍵があって tensor が未定義のときは、今のまま `undefined` と出す。
AtariEnv は、Step のたびの領域の確保の回数を、定義の数に比例させない。
Atari.txt には、Montezuma の定義 98 本、記録 5 本の列、グラフ 5 本、Evaluation Trace の列（どのゲームにも `since_reward_steps`、Montezuma の部屋と x は Run プロファイル `run.@montezuma_columns`）を入れる。入れる前に、古い exe で走っている bat の並びが無いことを確かめる。

### 成功の測り方と受入

テストで、新しい語・条件・値なし・ERROR の各行、鍵の値、ログ行の形、補助データと仕様、ダンプの項目を確かめる。
Montezuma の tmp の Run で、記録の行の `ram_metric.[200]`〜`ram_metric.[223]` の和が `game_steps` に等しいことを確かめる。
性能は、変更前後の exe を交互に 3 巡以上、exp step が 300,000 を超えるまで走らせて確かめる。Run ごとの値は `ThreadPoolDiscreteEnv::Step` の区間の全部の呼び出しの時間の中央値、群の値は Run ごとの値の中央値で、変更後の群の値が変更前の 1.03 倍以下であることを見る。Runner の区間 `env_step` は serial の Runner にしか無く、既定の pipeline では測れない。

### 未決

Montezuma の部屋の移り方の定義（部屋 22 に、部屋 14・21・23 から入った回数と、部屋 22 から部屋 21 へ出た回数）を足すこと。部屋が変わるフレームで、部屋の番地が別の部屋の番号を経ることがあるかを、確かめていない。エミュレータを単体で動かす試し（frame skip 1）で、4 つの移り方のそれぞれを 1 回以上起こし、部屋の番地を 1 フレームごとに読んでから足す。足す仕事の課題は、足すと決めたときに起こす。

## 主要な概念

- [Atari横断](../../concepts/subjects/atari.md)
- [Montezuma's Revenge](../../concepts/subjects/montezuma_revenge.md)
- [計測の負荷と比較条件](../../concepts/measurement/diagnostic_cost.md)
- [322 Env個別実装](../../concepts/framework/322_env_individual.md)
- [320 Env 共通基盤](../../concepts/framework/320_env_core.md)
- [317 可視化・メトリクス](../../concepts/framework/317_metrics.md)
