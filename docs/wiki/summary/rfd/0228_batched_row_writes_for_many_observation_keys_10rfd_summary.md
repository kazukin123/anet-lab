---
title: 観測キーが多いときに遅い Replay の Push と Env の結果の書き込みを、キーごとにまとめて書く形に変える
page_kind: サマリ
material: "[[docs/memo/0228_batched_row_writes_for_many_observation_keys_10rfd.md|0228_batched_row_writes_for_many_observation_keys_10rfd]]"
material_kind: RFD
concepts:
  - "[[docs/wiki/concepts/framework/314_tensor.md|314 テンソル処理]]"
  - "[[docs/wiki/concepts/framework/318_rl_core.md|318 強化学習 共通基盤]]"
  - "[[docs/wiki/concepts/framework/320_env_core.md|320 Env 共通基盤]]"
updated: 2026-12-20
---
# 観測キーが多いときに遅い Replay の Push と Env の結果の書き込みを、キーごとにまとめて書く形に変える

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#rfd)

## 元の材料

[RFD0228: 観測キーが多いときに遅い Replay の Push と Env の結果の書き込みを、キーごとにまとめて書く形に変える](../../../memo/0228_batched_row_writes_for_many_observation_keys_10rfd.md) blob:ba8a5f142d441c640fc2894d32177c0ac78fbe11

## 要点

- 2026-12-17 に課題 834b10・865419 を題材にグリルして決めた。実装はまだである。
- 観測キーが数十個あると、Replay の Push と Env の結果の書き込みが、lane の数 × キーの数だけ小さな tensor 操作を呼ぶので遅い。試作（1,024 lane）では、Push の形を変えただけで、キー 42 個の 1 step が 286〜290 ms から 181 ms に縮んだ。
- 置き場（`LaneTimeTensorStore`）に、行ごとに行き先の lane を指定してまとめて足す口 `AppendRows` を足し、1 行ずつ足す `AppendLane` を消す。
- Push は、有効な lane の行を、lane ごとのループの前にキーごとにまとめて書く。番号・待ち行列・割引収益・優先度の順は変えない。
- 打ち切りの終端の行もまとめて書く。書くのは、その lane の割引収益を書いたあとにする。
- Env の観測のキー・形・型が、BatchEnv の宣言（lane 0 の Env の宣言）と違えば、黙って写さずに ERROR で止める。今は、足りないキーの行に不定の値が残る。
- キーの数によらず lane ごとに残る小さな操作（印・報酬・行動の読み書き）も、Push と Env の両方で直す。
- 保存する値と学習の結果は変えない。出荷の 4 環境の全レコードの一致と、変更前に記録した値との比べで確かめる。
- 速さは、tensor 操作の数を数えるふだんのテストと、時間を測る隠しテストの両方で確かめる。出荷の Env のキーは 1〜2 個なので、今の Run では速さの差はほとんど見えない見込みである。

## 内容

### 目的と問題

Push は、有効な lane ごとに 1 行の `TensorDict` を作り、キーごとに 1 行を書く。キー 42 個・1,024 lane では、1 回の Push で 43,008 回になる。Env の worker も、1 本の Env の結果を BatchEnv の結果へ写すとき、キーごとに、写す先の 1 行を取り出して写す。試作では、worker の 1 step が、キー 47 個で 27〜31 ms から 11〜12 ms に縮んだ。ただし、学習までを通した 1 step では、Env の側の差は測定のばらつきの中だった。

### 現状

書く位置は、打ち切りの終端の行と無効な行があるので、lane ごとにずれる。全 lane の行を受け取る `Append` は、時刻がそろうときだけキーごとに 1 回で写す。`AppendLane` を使う本体は、Replay と、内的報酬の rollout の 2 か所だけである。出荷の構成の Replay は CPU にある。`CopyBatchItem` を呼ぶのは `env.cpp` の 8 か所だけで、型が違えば変換し、足りないキーと余分なキーは飛ばし、どれも知らせない。出荷の 1 本ずつの Env 5 つは、どれも宣言どおりの観測を返す。

### 決定

- `AppendRows` は、足す行、行ごとの行き先の lane、行ごとの開始の印を受け取る。同じ lane が 2 回、範囲に無い lane、数の違いは ERROR にする。0 行なら何も変えない。
- 有効な lane の、継ぎ目・キー・形・型の検査は、終端の観測も含めて、最初の 1 行を書く前に全部済ませる。合わなければ、どの lane にも書かず、info の列も足さない。有効な lane が 1 本も無ければ、キー・形・型は検査せず、何も書かない。
- 終端の行の位置の割引収益をゼロ、既知の印を偽に戻すのも、割引収益を書いたあとにする。
- 内的報酬の rollout の端数の行も `AppendRows` で書く。
- Env の「観測と 3 つの印を 1 行へ書く」4 行を関数 1 つにし、8 か所から呼ぶ。worker は自分の lane の行だけに書く。
- 値が CPU にあり連続して並ぶときだけ直接写す。GPU の置き場は番号を 1 回送ってキーごとに 1 回の操作で書き、GPU に置いた BatchEnv の結果は今の書き方を残す。
- 設定キーとメトリクスは足さない。ADR は起こさない。
- [RFD0142](0142_agent_prev_action_obs_10rfd_summary.md) の置き場の口のうち、`AppendLane` を、前提が変わった（観測キーが数十個になる使い方が出た）として開き直した。

### 選ばなかった形

`Append` に有効な lane の印を足す形（rollout の端数の行が載らない）、渡した行のうちどれを使うかの番号も渡す形（今の Run で減る仕事がほとんど無い）、`AppendLane` の中だけを速くする形、今ある `Write` で書く形、lane ごとの小さな操作を残す形と Push だけで直す形、BatchEnv の宣言と違う観測を黙って写す形とキーの過不足だけを止める形、操作の数だけ・時間だけで確かめる形、Env の側を別の RFD に分ける形。

### 成功の測り方と受入

lane を 8 本から 64 本に増やしても、Push と Env の Step（worker の中を含む）の tensor 操作の数が等しい。1,024 lane で、キー 42 個の Push の時間が直す前の 1/4 以下、キー 47 個の Env の 1 step が 1/2 以下になる。128 lane・キー 1 個では、中央値が直す前の最大値以下である。128 lane の Atari の 1 秒あたりの step 数が、直す前の 97% 以上である。置き場の中身、抽選の結果、内的報酬の学習は、変更前に記録した値と比べる。

### 未決

未決は無い。

## 主要な概念

- [314 テンソル処理](../../concepts/framework/314_tensor.md)
- [318 強化学習 共通基盤](../../concepts/framework/318_rl_core.md)
- [320 Env 共通基盤](../../concepts/framework/320_env_core.md)
