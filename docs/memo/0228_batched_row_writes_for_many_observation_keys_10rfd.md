# RFD0228: 観測キーが多いときに遅い Replay の Push と Env の結果の書き込みを、キーごとにまとめて書く形に変える

> 2026-12-17 起票。課題 2 件を題材にグリルを行った。決め方の内訳は §4 の前文にある。
> 起点: 2026-12-17 の会話。開発者が、起票済みの課題 [issue-20261217-834b10](../management/issues/issue-20261217-834b10.md) と [issue-20261217-865419](../management/issues/issue-20261217-865419.md) を題材にした RFD のグリルを指示した。
> 課題: 2 件（§9 の対応表）。どちらも性能改善で、保存する値と学習の結果は変えない。Env の観測が BatchEnv の宣言と違うときの振る舞いだけを変える（D3）。

## 1. 目的と問題

### 1.1 問題

観測キー（`TensorDict` の項目）が数十個あると、値の量が小さくても、毎 step の書き込みが遅い。1 行ずつ・キーごとに小さな tensor の操作を呼ぶので、操作の数が lane の数 × キーの数になるためである。

- **Replay の Push**: 有効な lane ごとに、その行だけの `TensorDict` を作り、キーごとに 1 行を書く（P15、§3.1）。キーの多い観測の試作（1,024 lane、キー 42 個）では、Push の形を変えただけで、学習までを通した 1 step の平均が 286〜290 ms から 181 ms に縮んだ（P1）。
- **Env の結果の書き込み**: Env の worker は、1 本の Env の結果を BatchEnv の結果の 1 行へ写すとき、キーごとに、写す先の 1 行を取り出して写す（P7、§3.2）。同じ試作（1,024 lane、worker 14 本）では、worker の 1 step が、キー 47 個で 27〜31 ms から 11〜12 ms に縮んだ（P2）。ただし、学習までを通した 1 step では、差は測定のばらつきの中だった。縮むのは Env の側の時間である。

出荷の Env の観測キーは 1〜2 個なので（P11）、今の Run ではこの遅さはほとんど見えない。キーの多い観測を使う予定の仕事が、この直しを待っている（課題 834b10 の背景）。

### 1.2 ゴール

- G1: Replay の Push が、有効な lane の観測・行動・info を、キーごとにまとめて書く。1 回の Push の小さな tensor 操作の数が、lane の数で増えない。
- G2: 1 本の Env の結果を BatchEnv の結果へ書く処理が、lane ごと・キーごとに小さな tensor を作らない。
- G3: 同じ種の学習の結果が変わらない（Replay に保存する値、抽選、重み）。
- G4: キーの少ない今の構成で、遅くならない。
- G5: 題材の課題 2 件がすべて片付く。

### 1.3 非ゴール（退けた案と、本当の制約か）

- NG1: Actor の info を slot ごとに保存するのをやめること（[issue-20261123-68723d](../management/issues/issue-20261123-68723d.md)）。本当の制約ではない。同じループに触るが、何を保存するかの問題で、書き方の問題とは別の関心である。
- NG2: `env.cpp` で lane 1 本分の結果を書く処理が 4 か所に写されている件（[issue-20261111-006d9a](../management/issues/issue-20261111-006d9a.md)）の全部を片付けること。本当の制約ではない。本書が取るのは、観測と 3 つの印を書く 4 行だけである（D14）。終わったエピソードの数え方の食い違いと、補助データの一覧の 3 つの実装は、挙動を決め直す別の関心である。
- NG3: Sample を速くすること。本当の制約ではない。題材の課題は書き込みの側の遅さで、Sample は測っていない。
- NG4: 1 本の Env が、BatchEnv の結果のメモリへ直接観測を書く形にすること。本当の制約ではない。Env の拡張点の契約を作り替えることになり、写す回数を減らす別の関心である。
- NG5: MuZero の Replay と、ImageCls の Env。本当の制約ではない。MuZero は自前の置き場を持ち、ImageCls は lane の全部をまとめて作るので、どちらも本書の経路を通らない（§3.4）。

ゴールに届かないので退けた案は 2 つある（§10 の 2）。`AppendLane` の中だけを速くする案は、lane ごとに 1 行の `TensorDict` を作る費用が残る。Push が今ある `Write` を使う案は、書いてある位置しか直せないので、新しい行を足せない。

### 1.4 機構とゴールの対応

| 機構 | ゴール |
|---|---|
| 置き場に、選んだ lane の行をまとめて足す口 `AppendRows` を足す（D1） | G1・G3 |
| Push が、有効な行と、打ち切りの終端の行を、キーごとにまとめて書く（D5・D12） | G1・G3 |
| Push と Env の Step に残る、キーの数によらない lane ごとの小さな操作を直す（D2） | G1・G2 |
| Env の観測の 1 行を、キーごとに直接写す（D19・D20） | G2・G4 |
| Env の観測が BatchEnv の宣言と違えば止める（D3） | G3。写し方を変えても変えなくても、宣言と違う観測から黙って別の値を BatchEnv の結果に残さないため。速くするために要るわけではない |
| 操作の数のテストと、時間の隠しテスト（D4） | G1・G2・G4 の確かめ |

### 1.5 成功の測り方

- G1・G2: lane を 8 から 64 に増やしても、Push と、Env の結果の書き込みの tensor 操作の数が同じである（A4）。1,024 lane で、キー 42 個の Push の時間が直す前の 1/4 以下、キー 47 個の Env の 1 step の時間が 1/2 以下になる（A7）。
- G3: 変更の前後の実行体で、出荷の 4 環境の全レコードが一致する（A8。重みは直接は比べず、損失と TD 誤差のレコードの一致で代える）。置き場の中身・抽選・優先度から決まる重み付けと、内的報酬の学習は、変更前のコードで記録した値と比べるテストで確かめる（A3・A11）。
- G4: 128 lane・キー 1 個で遅くならない（A7）。128 lane の Atari の 1 秒あたりの step 数が、直す前の 97% 以上である（A9）。

## 2. 前提

| 番号 | 種類 | 内容 | 出典 | 確かめ |
|---|---|---|---|---|
| P1 | 事実（測定） | 試作で Push の形だけを変えると、1 step の平均が 286〜290 ms から 181 ms に縮んだ（1,024 lane、キー 42 個、pipeline、GPU） | [課題 834b10](../management/issues/issue-20261217-834b10.md) の事象 | 済み |
| P2 | 事実（測定） | 試作で 1 行の写し方だけを変えると、Env の worker の 1 step が、キー 47 個で 27〜31 ms から 11〜12 ms、キー 6 個で 6〜7 ms から 3.8〜3.9 ms に縮んだ（1,024 lane、worker 14 本）。学習までを通した 1 step では、差は測定のばらつきの中だった | [課題 865419](../management/issues/issue-20261217-865419.md) の事象 | 済み |
| P3 | 既存部品の働き | `LaneTimeTensorStore` は、キーごとに（時刻の位置、lane、1 行の形）の tensor を持つ。時刻は lane ごとの通し番号で、書いた lane だけが進む | [設計 155](../design/155_lane_time_tensor_store.jp.md) の 5 行、[tensor_store.cpp](../../src/core/base/src/tensor_store.cpp#L78) の 78 行 | 済み |
| P4 | 事実（コード） | 打ち切りの終端の行と無効な行があるので、書く位置は lane ごとにずれる | [replay_buffer_impl.cpp](../../src/core/base/src/replay_buffer_impl.cpp#L1562) の 1562・1611 行 | 済み |
| P5 | 事実（コード） | 今ある `Append` は全 lane の行を受け取る。全 lane の時刻がそろうときはキーごとに 1 回で写すが、ずれると lane ごと・キーごとに写す | [tensor_store.cpp](../../src/core/base/src/tensor_store.cpp#L113) の 113〜132 行 | 済み |
| P6 | 事実（コード） | 出荷の構成の Replay は、通常用と上位エピソード用のどちらも CPU に置き、固定メモリを使わない。GPU に置くのはテストだけである | [dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp#L1088) の 1088・1099 行 | 済み |
| P7 | 事実（コード） | `TensorDict::CopyBatchItem` を呼ぶのは、`env.cpp` の 8 か所だけである。Env の worker が、BatchEnv の結果の別々の行へ並列に書く。型が違えば変換し、足りないキーは飛ばし、どちらも知らせない | [tensor_util.hpp](../../src/core/base/include/anet/tensor_util.hpp#L380) の 380〜391 行、[env.cpp](../../src/core/base/src/env.cpp#L925) の 925 行 | 済み |
| P8 | 守る線 | Replay の件に手を入れても、抽選の分布、件のキー、優先度の準備の基準、入れる側と引く側の排他、番号の昇順を変えない | [318 RL コア](../wiki/concepts/framework/318_rl_core.md) の 251・276 行 | 済み |
| P9 | 過去の判断 | Push は、書く前に有効な行の `episode_start` を全部検査し、1 本でも合わなければどの lane にも書かない | [ADR 0044](../adr/0044-replay-frame-history-start-from-episode-start-at-push.md)、[設計 150](../design/150_replay_buffer.jp.md) の 305 行、[RFD0225](0225_active_rows_in_batch_state_and_default_dqn_10rfd.md) の D12 | 済み |
| P10 | 過去の判断 | 有効な行のフラグは、未定義と「全部真」が同じ意味である | [RFD0225](0225_active_rows_in_batch_state_and_default_dqn_10rfd.md) の D8 | 済み |
| P11 | 事実（コード） | 出荷の Env の観測キーは 1〜2 個である。Atari・DropMerge・LunarLander の学習の lane は 128〜256 である | [AtariEnv.cpp](../../src/env/atari/src/AtariEnv.cpp#L878) の 878 行、[DropMergeEnv.cpp](../../src/env/dropmerge/src/DropMergeEnv.cpp#L257) の 257 行、[Atari.txt](../../apps/runner/config/Atari.txt#L153) の 153 行 | 済み |
| P12 | 事実（コード） | `AppendLane` を使う本体は 2 か所だけである（Replay と、内的報酬の rollout）。`git grep -n -w AppendLane -- src` は 11 行で、残りは宣言・定義の 2 行とテストの 7 行である | [replay_buffer_impl.cpp](../../src/core/base/src/replay_buffer_impl.cpp#L544) の 544 行、[default_dqn_agent.cpp](../../src/algo/dqn/src/default_dqn_agent.cpp#L120) の 120 行 | 対象外 |
| P13 | 事実（コード） | 内的報酬の rollout が 1 行ずつ書くのは、有効な行の数が lane の数と合わないときだけである。1 回に書く行の行き先の lane は重ならない。無効な行を作る側は、リポジトリの中にまだいない | [default_dqn_agent.cpp](../../src/algo/dqn/src/default_dqn_agent.cpp#L114) の 114〜122 行、[RFD0225](0225_active_rows_in_batch_state_and_default_dqn_10rfd.md) の P33 | 対象外 |
| P14 | 事実（測定） | 試作の直した形の Push は、1,024 lane でキー 3 個が 6.5 ms、キー 42 個が 10.0 ms だった（10 step の平均。計測の負荷を含む） | キーの多い観測の試作で 2026-12-16 に測った、手元の測定の記録（リポジトリには入れていない）。2026-12-17 に記録のファイルを開いて確かめた | 対象外 |
| P15 | 事実（コード） | Push には、キーごとの書き込みのほかに、lane ごとの小さな操作が 6 回ある。`episode_start`・`reward`・`done` の読みと、収益・終端・step 数の書きである。報酬の成分が 2 つ以上なら収益の書きが成分の数だけになり、打ち切りの lane では終端の行の分の書きが 3 回加わる | [replay_buffer_impl.cpp](../../src/core/base/src/replay_buffer_impl.cpp#L1511) の 1511・1589・1592 行、680〜687 行、698〜700 行 | 対象外 |
| P16 | 事実（コード） | Env の Step には、観測の写しのほかに、lane ごとに 7 回の書き込み（`next_state` の 3 つの印、報酬、`continue_state` の 3 つの印）と、1 回の行動の読み出しがある | [env.cpp](../../src/core/base/src/env.cpp#L912) の 912〜947 行 | 対象外 |
| P17 | 事実（コード） | Step の結果は毎回新しく、初期化せずに作る。このため、足りないキーの行には不定の値が残る。Reset の結果は使い回す | [env.cpp](../../src/core/base/src/env.cpp#L620) の 620・661・675 行 | 対象外 |
| P18 | 事実（コード） | 出荷の 1 本ずつの Env 5 つ（Atari・CartPole・DropMerge・GridMaze・LunarLander）と、BatchEnv を通すテスト用の Env は、どれも宣言どおりのキー・形・型の観測を返す（コードを目で照らした。動かして確かめるのは A6・A8） | §3.3 | 対象外 |
| P19 | 事実（コード） | Replay は、観測のキー・形・型を自分の宣言と照らして止める。照らすのは BatchEnv の結果に写したあとの行なので、Env が間違えたことは見えない | [replay_buffer_impl.cpp](../../src/core/base/src/replay_buffer_impl.cpp#L525) の 525〜533 行 | 対象外 |
| P20 | 事実（外部ライブラリ） | LibTorch には、動いた tensor 操作ごとに知らせを受ける公開の口（`at::addThreadLocalCallback`）がある。リポジトリのテストで使っている所は無い | 手元の LibTorch の `ATen/record_function.h`（2026-12-17 に確認）、`git grep -n -e addThreadLocalCallback -e RecordFunctionCallback -- src` が 0 行 | 対象外 |
| P21 | 既存部品の働き | 時間を測って表示する、ふだんは流さないテストの先例が 1 つある。合格の線は持たない | [dqn_learner_test.cpp](../../src/algo/dqn/src/dqn_learner_test.cpp#L2108) の 2108 行 | 対象外 |
| P22 | 事実（コード） | Push のループの中で、置き場の時刻と開始の印を読むのは、エピソードの割引収益を書く処理だけである。待ち行列の処理と優先度の完成は、置き場の系列を読まない | [replay_buffer_impl.cpp](../../src/core/base/src/replay_buffer_impl.cpp#L635) の 635〜650・346〜445・1843〜1914 行 | 対象外 |
| P23 | 事実（コード） | BatchEnv の結果は固定メモリを使わない。置き場の列を固定メモリに置くかは、最初に書いた行が固定メモリにあるかで決まる | [env.cpp](../../src/core/base/src/env.cpp#L587) の 587〜590 行、[tensor_store.cpp](../../src/core/base/src/tensor_store.cpp#L83) の 83 行 | 対象外 |
| P24 | 事実（コード） | 連続行動の PPO のブランチ `feature/20261201-continuous-ppo` は、lane 1 本分の結果を書く処理を 1 つにまとめ、課題 006d9a を解決にしている。main にはまだ入っていない | 同ブランチの fd4ccf02 の `env.cpp` 751〜757 行（2026-12-17 に確認） | 対象外 |
| P25 | 事実（コード） | BatchEnv の結果のキー・形・型は、lane 0 の Env の宣言から作る | [env.cpp](../../src/core/base/src/env.cpp#L581) の 581・605〜623 行 | 対象外 |
| P26 | 事実（コード） | Env が返した観測の device が `env.device` と違うと、Debug と RelWithDebInfo の実行体は止まる。見るのは先頭のキーの値だけで、その値が未定義なら、device を読むところで例外になる。Release の実行体は止まらず、移して写す | [env.cpp](../../src/core/base/src/env.cpp#L749) の 749・778・792・872・919・937 行、[tensor_check.cpp](../../src/core/base/src/tensor_check.cpp#L31) の 31〜37 行、[tensor_check.hpp](../../src/core/base/include/anet/tensor_check.hpp#L11) の 11〜36 行、[CMakeLists.txt](../../CMakeLists.txt#L78) の 78〜80 行 | 対象外 |
| P27 | 事実（コード） | 置き場の行動の列は、足す行が省ける列である。省いた行はゼロになり、打ち切りの終端の行に今入れている行動の無効値（ゼロ）と同じ値になる | [replay_buffer_impl.cpp](../../src/core/base/src/replay_buffer_impl.cpp#L501) の 501〜503・694 行、[tensor_store.cpp](../../src/core/base/src/tensor_store.cpp#L149) の 149〜151 行 | 対象外 |
| P28 | 事実（コード） | エピソードの割引収益を書く処理は、エピソードが lane の容量いっぱいのとき、次に終端の行が入る位置にも値と既知の印を書く。そのあと終端の行を足すときに、その位置の値をゼロ、既知の印を偽に戻す | [replay_buffer_impl.cpp](../../src/core/base/src/replay_buffer_impl.cpp#L546) の 546〜550・643〜650・694 行 | 対象外 |
| P29 | 既存部品の働き | 1 本ずつの Env は、基盤の外でも書ける拡張点である | [設計 010](../design/010_framework_overview.jp.md) の 161 行 | 対象外 |
| P30 | 事実（コード） | BatchEnv は、lane の Env を、1 つの Factory と 1 つの設定から作る。BatchEnv が lane ごとに変えて渡すのは、名前と種だけである。宣言のキー・形・型は、出荷の Env 5 つでは定数か設定だけで決まり、テスト用の Env 5 つでは定数である。どれも名前と種によらない。このため、リポジトリに今ある Env では、どの lane の宣言も lane 0 と同じになる | [env.cpp](../../src/core/base/src/env.cpp#L559) の 559〜563 行、[AtariEnv.cpp](../../src/env/atari/src/AtariEnv.cpp#L875) の 875 行、[CartPoleEnv.cpp](../../src/env/cartpole/src/CartPoleEnv.cpp#L46) の 46 行、[DropMergeEnv.cpp](../../src/env/dropmerge/src/DropMergeEnv.cpp#L226) の 226 行、[GridMazeEnv.cpp](../../src/env/gridmaze/src/GridMazeEnv.cpp#L163) の 163 行、[LunarLanderEnv.cpp](../../src/env/lunarlander/src/LunarLanderEnv.cpp#L54) の 54 行、[env_test.cpp](../../src/core/base/src/env_test.cpp#L26) の 26・51・327 行、[trainer_test.cpp](../../src/core/base/src/trainer_test.cpp#L108) の 108・429・506 行、[EvalTracePanel_test.cpp](../../src/apps/runner/src/EvalTracePanel_test.cpp#L1424) の 1424 行 | 対象外 |

## 3. 現状（2026-12-17 に確認。行番号は commit 6f463fb3）

### 3.1 Replay の Push

`DefaultReplayBuffer::Push`（[replay_buffer_impl.cpp](../../src/core/base/src/replay_buffer_impl.cpp#L1489) の 1489〜1643 行）は、次の順で動く。

1. 有効な行の `episode_start` を 1 行ずつ読んで検査する（1508〜1518 行）。
2. 観測・行動・info を、置き場の device へ 1 回で移す（1552〜1559 行）。
3. 有効な lane ごとに（1561〜1639 行）、
   1. 観測・行動・info から 1 行分の `TensorDict` を作り、置き場へ 1 行足す。置き場は、キー・形・型を検査してから、キーごとに 1 行を書く（517〜553 行）。
   2. 番号、退いた件の数、抽選の記録を更新する。
   3. 報酬と終端を 1 行ずつ読み、待ち行列に入れる。設定があれば、エピソードの割引収益を、終端から開始の印まで戻りながら書く（1595〜1597 行）。
   4. 打ち切りなら、終端の観測を、行動と info の無い行として次の位置に足す（1611〜1635 行）。
   5. 待ち行列を進め、確定した件の収益・終端・step 数を書き、優先度を付ける（1637 行）。

キー 42 個・1,024 lane では、3-1 の行の書き込みだけで 1 回の Push に 43,008 回になる。3-5 の書き込みと 1・3-3 の読みはキーの数によらず、lane ごとに 6 回ある（P15）。

### 3.2 Env の Step

`VectorizedDiscreteBatchEnv`（順に動かす）と `ThreadPoolDiscreteEnv`（worker で並べて動かす）は、どちらも、1 本の Env の結果を BatchEnv の結果の 1 行へ書く（[env.cpp](../../src/core/base/src/env.cpp#L739) の 739〜810・850〜955 行）。「観測を `CopyBatchItem` で写し、`done`・`truncated`・`episode_start` を書く」4 行が 8 か所にある。Step では、`next_state` と `continue_state` の 2 回、観測を写す。行動は、呼び出し側のスレッドが lane ごとに 1 つずつ読む。

`CopyBatchItem` は、写す先にあるキーのうち、渡された観測にもあるキーだけを写す。足りないキーと余分なキーは飛ばし、型が違えば変換し、形が違っても広げられれば広げて写す（P7）。Step の結果は初期化せずに作るので、足りないキーの行には不定の値が残る（P17）。

### 3.3 Env の宣言と観測の照合

`SingleDiscreteEnvBase` から派生するクラスを `git grep` で数えると 10 個で、出荷の Env が 5 個、テスト用が 5 個だった。出荷の 5 個について、宣言のキー・形・型と、Reset・Step が返す観測を 1 つずつ照らし、食い違いは無かった。

| Env | 宣言と観測の位置 |
|---|---|
| Atari | [AtariEnv.cpp](../../src/env/atari/src/AtariEnv.cpp#L878) の 878 行、[AtariPreprocess.cpp](../../src/env/atari/src/AtariPreprocess.cpp#L162) の 162 行 |
| CartPole | [CartPoleEnv.cpp](../../src/env/cartpole/src/CartPoleEnv.cpp#L62) の 62・113・225 行 |
| DropMerge | [DropMergeEnv.cpp](../../src/env/dropmerge/src/DropMergeEnv.cpp#L257) の 257・270・1393 行 |
| GridMaze | [GridMazeEnv.cpp](../../src/env/gridmaze/src/GridMazeEnv.cpp#L167) の 167・362・411 行 |
| LunarLander | [LunarLanderEnv.cpp](../../src/env/lunarlander/src/LunarLanderEnv.cpp#L58) の 58・788・818 行 |

テスト用のうち、BatchEnv を通すもの（`env_test.cpp` の `ResetProbeEnv`、`trainer_test.cpp` の 2 つ、`EvalTracePanel_test.cpp` の `MaskedTraceEnv`）も、宣言どおりである。

### 3.4 本書の経路を通らないもの

- MuZero の Replay は、自前の置き場（[muzero_rb.cpp](../../src/algo/muzero/src/muzero_rb.cpp#L317) の 317 行）を使う。
- ImageCls の Env は、lane の全部の観測をまとめて作り、1 本ずつの Env を束ねる処理を通らない（[設計 120](../design/120_environments.jp.md) の 62 行）。
- DQN の Actor の履歴と PPO は、全 lane の行を `Append` で足す。時刻がそろうので、キーごとに 1 回で写している（P5）。

## 4. 確定事項

決め方: D1〜D4 は 1 問ずつ聞いて決めた（問い）。D5〜D16 は、今ある決まりと前の決定から導いて一覧で示し、戻す番号は挙がらなかった（一覧）。D17〜D24 は、推奨の既定の一覧を「推奨で埋める」と決めた（細部）。D25・D26 は起草で足した（起草）。起草のあと、会話を知らない別のモデルに本書とコードを読ませた。どの決定にも反対は無く、指摘に沿って D1・D3・D6・D12・D15・D17 の理由か範囲を補った（§10 の 4）。

| 番号 | 決定 | 理由と依存 | 決め方 |
|---|---|---|---|
| D1 | 置き場に、選んだ lane の行をまとめて足す口 `AppendRows` を足し、1 行ずつ足す `AppendLane` を消す。`AppendRows` は、足す行、行ごとの行き先の lane、行ごとの開始の印を受け取り、各 lane の次の時刻に書く。同じ lane を 2 回指定したとき、範囲に無い lane を指定したときは ERROR にする | 呼ぶ側が「どの行をどの lane へ」を渡すので、有効な行だけ・打ち切られた行だけ・rollout の途中からの行を、同じ口で書ける（P4・P13）。全 lane の行と、有効かどうかの印を渡す形は、Replay の 2 つの使い手には載るが、rollout の行が lane の順に並ばないので載らず、`AppendLane` を消せない。`AppendLane` は使い手が 2 か所だけで（P12）、`AppendRows` に 1 行を渡せば同じことができるので残さない | 問い |
| D2 | キーの数によらず lane ごとに残る小さな tensor 操作も、Push と Env の Step の両方で直す。読みは、ループの前に 1 回で CPU に並べる。書きは、書く先が CPU なら直接書く | Push だけを直すと、Env の側に lane ごとの操作が 8 回残る（P15・P16）。見積もりは、1,024 lane の Push で最大 6.5 ms、Env で 0.3〜0.6 ms である（§6.7）。Push だけを直す案も示したうえで、両方を選んだ | 問い |
| D3 | 1 本の Env が返した観測のキー・形・型が、BatchEnv の宣言（lane 0 の Env の宣言。P25）と違えば ERROR にする。最初に違う観測を返した Reset か Step で止まる。文には、Env の名前を出す。それに加えて、キーの過不足なら、足りないキーと余分なキーの名前を出す。形か型の違いなら、キーと、BatchEnv の宣言と実際の、形と型を出す。値が未定義か疎な tensor なら、キーと、宣言の形と型と、そのどちらなのかを出す（§6.4） | 今は黙って通り、足りないキーには不定の値が入る（P7・P17）。これを止めるのが目的である。形と型が違うときだけ今の写し方に落とせば、止めなくても速くはできるので、速さは理由にしない。設計 120 は、矛盾した宣言を暗黙に補正せず失敗させると決めている（同書 224・275 行）。照らす先が lane 0 の宣言なのは、BatchEnv の結果が、全 lane で 1 つの形を持つためである。リポジトリに今ある Env のうち、BatchEnv を通すものは、出荷のものもテスト用のものも宣言どおりで（P18）、1 つの BatchEnv に並ぶ Env の宣言は全 lane で同じなので（P30）、止まるようになる構成もテストも無い。リポジトリの外で書いた Env（P29）は、BatchEnv の宣言と違う観測を返していれば、最初の Reset か Step で止まるようになる。間違いを BatchEnv の結果に写す前に見つけられるのは、ここだけである（P19） | 問い |
| D4 | 速くなったことは、tensor 操作の数を数えるふだんのテストと、時間を測る隠しテストの両方で確かめる。時間の線は、1,024 lane で、キー 42 個の Push が直す前の 1/4 以下、キー 47 個の Env の 1 step が 1/2 以下、128 lane・キー 1 個では中央値が直す前の最大値以下とする | 操作の数は機械の速さによらず、lane ごとの処理が戻ればすぐ分かる。数が減っても時間が縮むとは限らないので、時間も測る。時間の線は、試作の測定（P1・P2・P14）から余裕を見て置いた | 問い |
| D5 | Push は、有効な lane の観測・行動・info を、lane ごとのループの前に、キーごとにまとめて書く。ループの中の順（番号、待ち行列、割引収益、終端の行、件の確定と優先度）は今のままにする | G1。ループの中で置き場を読むのは割引収益だけで、読むのは自分の lane だけなので、ほかの lane の行が先に書かれていても値は変わらない（P22）。順を保つのは P8 による | 一覧 |
| D6 | 有効な lane の、継ぎ目の検査と、観測・行動・info・終端の観測のキー・形・型の検査は、最初の 1 行を書く前に全部済ませる。有効な lane が 1 本も無ければ、キー・形・型の検査も、info の列の追加もしない。1 つでも合わなければ、どの lane にも書かず、初めて届いた info の列も足さない | P9 と、置き場の書き込みが全部の列を先に検査する決まり（[tensor_store.cpp](../../src/core/base/src/tensor_store.cpp#L44) の 44 行）。無効な行は、その Replay にとって無かった step なので、検査にも列の追加にも使わない（[RFD0225](0225_active_rows_in_batch_state_and_default_dqn_10rfd.md) の D12） | 一覧 |
| D7 | 置き場が GPU にあるときも、書く値は同じにする。行き先の番号を 1 回だけ送り、キーごとに 1 回の操作で書く | GPU の置き場はテストで使う（P6）。今ある `Write` が同じ書き方をしている（tensor_store.cpp の 246 行） | 一覧 |
| D8 | 渡さなかった info の列には、ゼロを書く | 今の `Append`・`AppendLane` と同じ（[RFD0142](0142_agent_prev_action_obs_10rfd.md) の D46） | 一覧 |
| D9 | Env の worker は、自分の lane の行にだけ書く。BatchEnv の結果に、worker どうしで共有する状態を足さない | 別々の行へ並列に書く今の形を保つ（P7） | 一覧 |
| D10 | 設定キーとメトリクスを足さない。ログの文も、Env の観測の ERROR（D3）と `AppendRows` の ERROR（D1・D18）のほかは足さない | G3。速い書き方は、選ぶ必要が無い | 一覧 |
| D11 | 学習の結果が同じかどうかは、実装の前に保存した実行体と比べる | [318 RL コア](../wiki/concepts/framework/318_rl_core.md) の 247 行（開始時の状態を再現できない後追いの比較は、基準にしない） | 一覧 |
| D12 | 打ち切りの終端の行も、打ち切られた lane の分を、キーごとにまとめて書く。書くのは、どの lane でも、その lane の割引収益を書いたあとにする。終端の行の位置の割引収益をゼロ、既知の印を偽に戻すのも、割引収益を書いたあとにする。終端の行の番号・印・待ち行列を進める順は今のままにする | G1。終端の行を先に書くと、その lane の最新の時刻が進み、割引収益を書く処理が開始の印を見る位置がずれる（P22）。戻すのを先にすると、エピソードが容量いっぱいのときに、終端の行の位置に割引収益が残る（P28）。待ち行列の処理は置き場の系列を読まないので、系列の行だけをあとで書ける | 一覧 |
| D13 | 内的報酬の rollout も、行の数が lane の数と合わないときは `AppendRows` で書く。ためる値は変えない | D1 で `AppendLane` を消すため。行き先の lane は重ならない（P13） | 一覧 |
| D14 | Env の「観測と 3 つの印を 1 行へ書く」4 行を、関数 1 つにして、8 か所から呼ぶ。課題 006d9a の残りは、その課題に残す | D2 で 4 行の中身が、CPU と GPU の 2 通りになる。写したままだと 8 か所に同じ分岐が並ぶ（NG2） | 一覧 |
| D15 | Env を GPU に置く構成でも動く。直接書くのは CPU のときだけで、GPU では今の書き方を残す。Release の実行体で、CPU で作った観測を GPU に置いた BatchEnv の結果へ移す動きも残す。Debug と RelWithDebInfo の実行体で、device の検査が、観測の検査（D3）より先に止める動きも、今のままにする（P26） | `env.device` は GPU も選べる（[設計 120](../design/120_environments.jp.md) の 221 行）。LunarLander は、`env.device` によらず観測を CPU で作る（[LunarLanderEnv.cpp](../../src/env/lunarlander/src/LunarLanderEnv.cpp#L818) の 818 行） | 一覧 |
| D16 | 今の構成で遅くならないことは、128 lane の Atari を、変更の前後の実行体で交互に 3 巡以上流して確かめる。1 秒あたりの step 数の中央値が、直す前の 97% 以上なら合格とする | G4。RFD0142 の D48 と同じ線と測り方で、環境によるばらつきを交互の比べで打ち消す | 一覧 |
| D17 | `AppendRows` に 0 行を渡したら、何も書かず、時刻も進めず、ERROR にもしない。確かめるのは、行き先の lane と印の数、足す行のどのキーの行の数も 0 であることだけで、キー・形・型は見ない | 有効な lane が 1 本も無い Push と、打ち切りが無い step を、呼ぶ側の分岐なしで扱える。まだ 1 行も書いていない置き場に 0 行を渡しても、列の形を決めてしまわない | 細部 |
| D18 | 開始の印の数が行の数と違えば ERROR にする。印の値は、0 を偽、0 以外を真と読む。開始の印を省ける形は作らない | `Append` の印の検査と、置き場が印を読む決まり（[tensor_store.cpp](../../src/core/base/src/tensor_store.cpp#L274) の 274 行）と同じ。使い手は 3 つで、省きたい使い手は rollout だけである（D13） | 細部 |
| D19 | 1 行を直接写すのは、書く先と渡した行がどちらも CPU にあり、値が連続して並ぶときだけにする。ほかのときは、置き場ではキーごとに 1 回の操作で、BatchEnv の結果では今の写し方で書く | 直接写せる条件がこれだけである。当たらないときに遅くなっても、値は同じである | 細部 |
| D20 | `TensorDict::CopyBatchItem` は、名前を変えずに残し、ERROR の文に出す呼び出し元の名前を引数に足す | 使い手は Env だけで（P7）、働きの名前は今のままで合う。`RequireSameSpecs` の `context` と同じ役である | 細部 |
| D21 | BatchEnv の宣言に無い余分なキーも ERROR にする | D3 の「違えば」に含める。Replay の検査も、キーの数が違えば止める（P19） | 細部 |
| D22 | Push の操作の数を数えるテストの場面は、全部有効（全 lane が有効で、打ち切りが無い）、一部無効（一部の lane が無効で、打ち切りが無い）、位置のずれ（全 lane が有効で、一部の lane が打ち切られる step と、書く位置が lane ごとにずれたその次の step）の 3 つにする | 書き方が分かれる場面がこの 3 つである（P4・P5） | 細部 |
| D23 | 時間の隠しテストは、直したあとも残す | 次にこの経路を触る人が、同じ条件で測り直せる。先例がある（P21） | 細部 |
| D24 | 時間の比べは、Release の実行体で、変更の前後を交互に 3 巡以上流し、中央値で比べる | 機械の状態によるばらつきを打ち消す。[RFD0210](0210_runner_metrics_core_refactors_10rfd.md) の受入 A14 と同じ形である | 細部 |
| D25 | 設計 155 に `AppendRows` を、設計 150 に Push の書き方を、設計 120 に観測の検査と書き方を、設計 010 の拡張点の表に Env が守ることを書く（§7.4） | 公開の口（D1）と、Env の拡張点の契約（D3）が変わるため | 起草 |
| D26 | ADR は起こさない | ADR の 3 つの条件のうち、「あとで変えるのが難しい」に当たらない。`AppendRows` の使い手は 3 か所で、D3 の検査も 1 か所なので、あとから変えられる。理由は本書で足りる | 起草 |

## 5. 未決

無い。

## 6. 仕様

### 6.1 選んだ lane の行をまとめて足す口（D1・D6〜D8・D17〜D19）

`AppendRows(足す行, 行ごとの行き先の lane, 行ごとの開始の印)` は、i 番目の行を、i 番目に指定した lane の次の時刻に書く。書いた lane だけが時刻を 1 つ進める。

| 場面 | 動き |
|---|---|
| lane 4 本のうち 2 と 0 を、この順で指定 | 足す行の 1 行目を lane 2 の次の時刻に、2 行目を lane 0 の次の時刻に書く。lane 1 と 3 の行・時刻・印は変わらない |
| lane ごとに次の時刻の位置が違う | 行ごとに、それぞれの位置へ書く。キーごとの操作の数は、行の数によらない |
| 後から足した列を、足す行が省いた | その列の、書いた行だけをゼロにする |

書けない場面は、次の順に当て、最初に当たった行で扱う。どの行にも当たらなければ書く。ERROR のときは、どの行も、時刻も、列も変わらない。

| 順 | 条件 | 扱い |
|---|---|---|
| 1 | 行き先の lane の数、印の数、足す行のキーごとの行の数（全部のキーについて見る）のどれかが、ほかと違う。キーが 1 つも無い足す行は、行の数を 0 と数える。行の数を数えられない値（未定義の値、行の次元が無い値）があるときも、ここに当たる | ERROR |
| 2 | 行き先の lane が 0 個 | 何も変えずに戻る |
| 3 | lane の数がまだ決まっていない置き場 | ERROR（今の `AppendLane` と同じ） |
| 4 | 範囲に無い lane がある、または同じ lane が 2 回ある | ERROR |
| 5 | 上書きしない置き場で、行き先のどれかの lane に空きが無い | ERROR（今の `AppendLane` と同じ） |
| 6 | 疎な tensor の値がある。または、キー・形・型・device が、最初の書き込みと違う（省いてよいのは、後から足した列だけ） | ERROR（同上） |

まだ 1 行も書いていない置き場では、6 の「最初の書き込み」がまだ無いので、疎な tensor かどうかだけを見る。渡したキー・形・型・device が、その置き場の決まりになる（今の `AppendLane` と同じ）。先に足した列（`AddKey`）があるときは、その列の形・型・device だけは、初めて書くときも照らす。開始の印は、0 を偽、0 以外を真と読む。

使い手に当てた結果:

| 使い手 | 載るか |
|---|---|
| Replay の、有効な lane の行（D5） | 載る。全 lane が有効なら、渡された全 lane の行をそのまま渡す。一部だけ有効なら、先に有効な行をキーごとに 1 回で抜き出す |
| Replay の、打ち切りの終端の行（D12） | 載る。打ち切られた行の終端の観測を抜き出し、行動と info は省く（省いた行動は、今の無効値と同じゼロになる。P27） |
| 内的報酬の rollout の、端数の行（D13） | 載る。rollout の途中の行から、行き先の lane を順に割り当てる |
| DQN の Actor の履歴、PPO の rollout、内的報酬の rollout の全 lane の行 | 使わない。全 lane を同じ時刻に書くので、今の `Append` のままでよい |

この口を前提に待っている RFD は、`docs/memo` を `AppendLane`・`LaneTimeTensorStore`・`tensor_store` で引いて見つからなかった。

### 6.2 Push の流れ（D2・D5・D6・D12）

変更後の `DefaultReplayBuffer::Push` は、次の順で動く。太字が変わるところである。

1. **`episode_start`・報酬・終端を、1 回で CPU に並べる。** 有効な行の `episode_start` を検査する。
2. 観測・行動・info を、置き場の device へ 1 回で移す。**有効な lane の中に打ち切りがあれば、終端の観測も移す。有効な lane があれば、観測・行動・info（と、移したなら終端の観測）の、キー・形・型を検査する。検査が全部済んでから、初めて届いた info の列を足す。**
3. **有効な lane の行を、キーごとにまとめて書く。**
4. 有効な lane ごとに、番号、退いた件の数、抽選の記録、待ち行列、割引収益、（打ち切りなら）終端の行の番号と印、件の確定、優先度を、今の順で進める。
5. **打ち切られた lane の終端の行を、キーごとにまとめて書く。その位置の割引収益をゼロ、既知の印を偽に戻すのも、ここで行う（P28）。**

有効な lane が 1 本も無い Push では、2 の検査も info の列の追加もせず、3〜5 は何も書かない。打ち切りの印が立っているのが無効な lane だけなら、終端の観測は、移しも検査もしない。どちらも、無効な行を飛ばす今の結果と同じである。有効かどうかによらず全 lane の分を見ている今の検査（報酬の形、有効な行のフラグの数、`decision` の形、初期優先度のヒントの行の数）は、そのまま残す。

5 を 4 のループの途中に置いてもよい。守るのは、どの lane でも、割引収益を書いたあとに終端の行を書くことと、Push を抜ける前に書き終えることである。Push の間は書く側だけが置き場を持つので（設計 150 の 308 行）、Sample が途中の状態を読むことは無い。件の数と優先度の更新だけを見る側は、書く側の排他とは別に動く（設計 150 の 308 行）。その側が見る番号・抽選の記録・優先度は、4 で今と同じ順に進むので、見える値の順は変わらない。

4 の途中で ERROR になったときは、置き場には有効な lane の行が全部あり、番号は途中の lane までしか進んでいない状態で残る。今も、途中の lane までを書いた状態で残る。ERROR のあとの Replay を使い続けることは、今と同じく想定しない。

件が確定したときに書く収益・終端・step 数は、置き場が CPU なら直接書き、GPU なら今の書き方のままにする（D2・D7）。

### 6.3 Env の結果の書き込み（D2・D9・D14・D15・D19）

- 1 本の Env の状態（観測と `done`・`truncated`・`episode_start`）を BatchEnv の結果の 1 行へ書く処理を、関数 1 つにする。Reset と Step の 8 か所が、これを呼ぶ。
- BatchEnv の結果が CPU にあれば、印と報酬は直接書く。観測は、D19 の条件に当たるキーを直接写し、当たらないキーは今の写し方で書く。
- 行動は、worker へ渡す前に 1 回で CPU に並べ、lane ごとに読む。
- `ThreadPoolDiscreteEnv` では、これまでどおり、worker が自分の lane の行だけに書く。

### 6.4 観測が BatchEnv の宣言と違うとき（D3・D20・D21）

1 行を写す前に、渡された観測キーの集まりが写す先と同じか、キーごとに形と型が写す先の 1 行と同じかを確かめる。違えば ERROR で止まる。写す先は lane 0 の Env の宣言から作るので（P25）、照らす先は、その BatchEnv が持つ 1 つの宣言である。lane ごとに宣言の違う Env を並べたときは、lane 0 と違う lane が止まる（リポジトリに今ある Env では起きない。P30）。文も「BatchEnv の宣言と違う」と書き、その Env が自分の宣言に反したとは言い切らない。

次の表の「宣言」は、BatchEnv の宣言である。表は、上から順に当て、最初に当たった行で扱う。キーが 2 つ以上違うときは、過不足（順 1・2）を先に見て、過不足が無ければ、キーの名前の順に最初に違ったキーへ順 3〜6 を当てる。「今」の列は、その違ったキーだけについての動きである。

| 順 | Env が返した観測 | 今 | 変更後 |
|---|---|---|---|
| 1 | 宣言のキーが足りない（余分なキーが同時にあるときを含む） | 足りないキーを飛ばす。Step の結果では不定の値が残る。余分なキーも飛ばす | ERROR。足りないキーと余分なキーの名前を、全部出す |
| 2 | 宣言に無いキーがある（足りないキーは無い） | 飛ばす | ERROR。余分なキーの名前を、全部出す |
| 3 | 宣言のキーはあるが、値が未定義か、疎な tensor である | LibTorch の例外。どの Env の、どのキーかは出ない | ERROR。キーの名前と、宣言の形と型と、実際の値が未定義か疎かを出す |
| 4 | 形が違い、宣言の形に広げられない（型も違うときを含む） | LibTorch の例外。どの Env の、どのキーかは出ない | ERROR。キーの名前と、宣言と実際の、形と型を出す |
| 5 | 形が違うが、宣言の形に広げられる（`[1]` と `[8]` など。型も違うときを含む） | 広げて写す（型も違えば変換する） | ERROR。同上 |
| 6 | 形は同じで、型が違う（float64 と float32 など） | 変換して写す | ERROR。同上 |
| 7 | 宣言どおり | 写す | 写す（同じ値） |

順 4〜6 の文の例:

```text
Env observation does not match the BatchEnv spec: env='env.[train].[3]' key='vector' expected shape=[8] dtype=float actual shape=[4] dtype=float
```

文の言い回しは実装で決めてよい。含めるのは、Env の名前と、表の「変更後」の列のものである。worker で起きた ERROR は、今と同じく、全部の worker が終わったあとに、lane の順で最初のものが呼び出し側へ届く（[env.cpp](../../src/core/base/src/env.cpp#L56) の 56 行）。この検査は、Release の実行体でも働く。Debug と RelWithDebInfo の実行体では、今ある device の検査（P26）が、この検査より先に動く。device の違う観測と、先頭のキーの値が未定義の観測は、そこで止まり、文も今のままである（D15）。

### 6.5 変わらないもの（G3・D10）

Replay に保存する値、件の番号とキー、抽選の乱数の列、優先度、統計、メトリクス、設定キー、ログの文（D1・D3・D18 の ERROR のほか）は変わらない。報酬・終端・`episode_start` の型が今の読み方で変換されていた場合も、同じ値に読む。

### 6.6 開き直す過去の決定

- [RFD0142](0142_agent_prev_action_obs_10rfd.md) の置き場の口の表のうち、`AppendLane`（同書 445 行）を `AppendRows` に置き換える。条件は「前提が変わった」である。当時の観測キーは 1〜2 個で、1 行ずつ書く費用は見えなかった。同書の、lane ごとに時刻を進める決まりと、後から足した列をゼロで埋める決まりは保つ（D8）。

過去の RFD の本文は書き換えない。

### 6.7 処理の見積もり（1 step あたり）

| 処理 | 増減 | 見積もり |
|---|---|---|
| Push の、キーごと・lane ごとの行の書き込み | 減る | 1,024 lane・キー 42 個で 43,008 回の小さな操作が、行の写しになる。試作では 1 step が 100 ms あまり縮んだ（P1） |
| Push に残っていた lane ごとの 6 回（D2） | 減る | 1,024 lane で最大 6.5 ms、128 lane で最大 0.8 ms。P14 のキー 3 個の時間の全部がこの分だったとした上限で、測ってはいない |
| Env の Step に残っていた lane ごとの 8 回（D2） | 減る | 1,024 lane で 0.3〜0.6 ms、128 lane で 0.1 ms 未満（1 回を 0.5〜1 µs と置き、worker 14 本で分けた見積もり。測っていない） |
| 一部の lane が無効なときの、有効な行の抜き出し | 増える | キーごとに 1 回。1,024 lane・キー 42 個で 1 ms 未満（見積もり。測っていない）。無効な行を作る側はまだいない（P13） |
| Env の観測の検査（D3） | 増える | lane ごと・キーごとに、`next_state` と `continue_state` の 2 回、名前・形・型を比べる。tensor は作らない。1 回を 0.1 µs と置くと、128 lane・キー 1 個で 256 回、0.03 ms 未満（worker で分けないとき）。1,024 lane・キー 47 個で 96,256 回、worker 14 本で分けて 0.7 ms ほど。見積もりで、測っていない。A7・A9 の時間に含めて測る |

出荷の構成（キー 1〜2 個、128〜256 lane）でも、減る処理のほうが多い見込みで、増える処理が A9 の線（3%）の半分を超える見込みは無い。128 lane の Atari の実測の 1 つは毎秒 6,670 step で（[実験記録](../experiments/default-dqn/atari/2026-08-17_baseline.md) の 69 行の RR1）、1 step は約 19 ms なので、線の半分は約 0.29 ms である。増えるのは、観測の検査の 0.03 ms 未満だけである（無効な行の抜き出しは、出荷の構成では起きない）。A9 の線は Atari だけに当てるが、出荷の構成の上限の 256 lane・キー 2 個でも、観測の検査は同じ置き方で 1,024 回、約 0.1 ms である。このため、先に試作で測る段は置かず、A7 と A9 で確かめる。

## 7. 実装契約

### 7.1 変えるもの

§6 のとおり。触るのは、テンソル処理の置き場（`tensor_store`）と `TensorDict`（`tensor_util`）、RL コアの Replay（`replay_buffer_impl`）、Env 基盤（`env`）、DefaultDQN の内的報酬の rollout（`default_dqn_agent`）である。

実装は 1 つの段階で行う。ただし、次の 2 つは本体を変える前に済ませる。

- 変更前の Release の実行体と依存 DLL を保存する（A8・A9 の基準。D11）。
- 時間の隠しテスト（A7）、Push の結果のテスト（A3）、内的報酬の rollout のテスト（A11）を先に足し、変更前の本体のまま build して通し、A3 と A11 の比べる相手の値を記録し、隠しテストの実行体を保存する。どれも、本書で変わらない口だけを使い、変更前のコードでも build できて動く形に書く。

### 7.2 変えないもの（本当の制約か）

- 置き場に入る値、件の番号とキー、抽選の分布と乱数の列、優先度、書く側と引く側の排他（D5・D10・D12）。本当の制約である。今あるすべての Run の再現性がこれに乗る（P8）。A3・A8 で確かめる。
- `Append`・`ReplaceLane`・`Write`・`AddKey` の口と働き。本当の制約ではない。全 lane を同じ時刻に書く使い手には、今の `Append` で足りる（§6.1）。
- Env が観測を返す形（1 本ごとに `TensorDict` を返す）。本当の制約ではない（NG4）。
- `n_episode_end` の数え方、補助データの一覧。本当の制約ではない（NG2・D14）。
- GPU に置いた BatchEnv の結果と GPU の置き場へ書く、キーの数によらない値の書き方（D2・D7・D15）。本当の制約ではない。出荷の構成では Replay が CPU で（P6）、`env.device` の既定も CPU なので、直しても効く Run が無い。
- 設定キー、出荷の設定、メトリクス（D10）。本当の制約ではない。足す理由が無い。

### 7.3 クラス一覧

> 従えない事情があれば、実装する側が理由を実装計画に書いて変えてよい（質問しない）。ただし、一覧に無い機能グループを新しく立てるときは、作る前に開発者に確かめる。

| 名前 | 区分 | 責務 | 置き場（機能グループ） |
|---|---|---|---|
| LaneTimeTensorStore | 変更 | `AppendRows` を足し、`AppendLane` を消す。選んだ lane の行を、キーごとにまとめて、それぞれの次の時刻に書く | テンソル処理（tensor_store） |
| TensorDict | 変更 | `CopyBatchItem` が、キー・形・型を写す先と照らし、違えば呼び出し元の名前つきの ERROR にする。CPU で連続なら直接写す | テンソル処理（tensor_util） |
| ReplayExperienceStorage | 変更 | 有効な lane の行と、打ち切りの終端の行を、まとめて受け取って書く。確定した収益・終端・step 数を、CPU なら直接書く | RL コア（replay_buffer_impl） |
| DefaultReplayBuffer | 変更 | Push で、読みを先に 1 回で並べ、検査を済ませてから、有効な行をまとめて書く。lane ごとの順は保つ | RL コア（replay_buffer_impl） |
| DiscreteBatchEnvBase | 変更 | 1 本の Env の状態を BatchEnv の結果の 1 行へ書く関数を持つ | Env 基盤（env） |
| VectorizedDiscreteBatchEnv | 変更 | Reset・Step が上の関数を呼ぶ。行動を 1 回で CPU に並べる | Env 基盤（env） |
| ThreadPoolDiscreteEnv | 変更 | 同上。worker が自分の lane の行に書く | Env 基盤（env） |
| IntrinsicLearnRolloutBatcher | 変更 | 端数の行を `AppendRows` で書く | DQN 系列（default_dqn_agent） |

### 7.4 移行対象

経路の検索は、Git が追跡するファイルの全体に、出力を切らずにかけた（2026-12-17）。`AppendLane`（単語として）は 18 行で、`src` が 11 行、`docs/design` が 2 行、課題 834b10 が 1 行、RFD0142 が 4 行である。`CopyBatchItem` は 17 行で、`src` が 9 行、課題と一覧が 6 行、wiki が 2 行である。本書の書き戻しで wiki に足した行は数えない。`PushTerminalDummy` と、置き場の `Push(` の呼び出しも引いた。

- コード
  - [tensor_store.hpp](../../src/core/base/include/anet/tensor_store.hpp#L60) の 60〜62 行と [tensor_store.cpp](../../src/core/base/src/tensor_store.cpp#L140) の 140〜156 行: D1。
  - [tensor_util.hpp](../../src/core/base/include/anet/tensor_util.hpp#L380) の 380〜391 行: D3・D19〜D21。
  - [replay_buffer_impl.cpp](../../src/core/base/src/replay_buffer_impl.cpp#L517) の 517〜581・676〜702・1489〜1643 行と [replay_buffer_impl.hpp](../../src/core/base/src/replay_buffer_impl.hpp#L159) の 159〜170 行: D2・D5・D6・D12。
  - [env.cpp](../../src/core/base/src/env.cpp#L739) の 739〜810・850〜955 行: D2・D3・D14・D15。
  - [default_dqn_agent.cpp](../../src/algo/dqn/src/default_dqn_agent.cpp#L114) の 114〜122 行: D13。
  - [env.hpp](../../src/core/base/include/anet/env.hpp#L219) の 219〜262 行: D14（`DiscreteBatchEnvBase` に、1 行へ書く関数の宣言を足す。基盤の外の Env が使う口は変わらない）。
- テスト（足す 1 つのほかは、呼び方が変わるもの。確かめる中身は変えない）
  - [tensor_store_test.cpp](../../src/core/base/src/tensor_store_test.cpp#L12) の 12・48・49・84・85・96・98 行: `AppendLane` を `AppendRows` に書き換える。
  - [CartPoleEnv_test.cpp](../../src/env/cartpole/src/CartPoleEnv_test.cpp#L5): BatchEnv を通すテストが無いので、1 つ足す（A6）。
  - [replay_buffer_test.cpp](../../src/core/base/src/replay_buffer_test.cpp#L2253) の 2253・2256・2964・2967・2980・2987・2989・3010・3033・3052 行: 置き場の `Push` と `PushTerminalDummy` の口が変われば、呼び方を合わせる。
- 文書（英訳は、和文を直したあとに `anet-translate-docs` でファイルを指定して追随させる）
  - [設計 155](../design/155_lane_time_tensor_store.jp.md) の 5 行（`AppendLane` を `AppendRows` に直す）と 35 行（テストの説明）。
  - [設計 150](../design/150_replay_buffer.jp.md) の 296 行（有効な行をキーごとにまとめて書くことと、終端の行を割引収益のあとに書く順）と 305 行（キー・形・型の検査も、書く前に済ませる）。
  - [設計 120](../design/120_environments.jp.md) の 224 行（観測が BatchEnv の宣言と違えば、最初の Reset か Step で ERROR になる。リポジトリの外で書く Env にも効く）、7.3 の性能（BatchEnv の結果が CPU なら直接書く）、275 行（合わないときに止まること）。
  - [設計 010](../design/010_framework_overview.jp.md) の 161 行（4.3 の拡張点の表の Env の行）: Env が返す観測は BatchEnv の宣言と同じキー・形・型にすることと、設計 120 への参照を、表の下に 1 文足す。表の列（interface・部品・登録口・基盤の外で書けるか）の中身は変わらない。
  - wiki: [314 テンソル処理](../wiki/concepts/framework/314_tensor.md)、[318 RL コア](../wiki/concepts/framework/318_rl_core.md)、[320 Env 基盤](../wiki/concepts/framework/320_env_core.md)、本書のサマリ。
- 直さないもの（同じ検索に当たったファイル）
  - [RFD0142](0142_agent_prev_action_obs_10rfd.md)（445・458・625・1022 行）と、`PushTerminalDummy` に触れる [RFD0078](done/0078_replay_frame_history_integrity_10rfd.md): 当時の記録である（§6.6）。
  - 課題 834b10・865419・006d9a の本文と、課題の一覧（`docs/management/issues/INDEX.md`）: 課題の本文は起票の記録で、一覧は道具が作り直す。
  - MuZero の置き場の `Push`（[muzero_rb.cpp](../../src/algo/muzero/src/muzero_rb.cpp#L317) の 317 行とそのテスト）: 別のクラスである（NG5）。

### 7.5 ほかの RFD との順序

同じ箇所を触る、まだ片付いていない RFD（その RFD を指す課題に、解決でないものがある RFD。`docs/memo` を `replay_buffer_impl`・`tensor_store`・`LaneTimeTensorStore`・`CopyBatchItem`・`env.cpp`・`IntrinsicLearnRolloutBatcher` で引いた）:

- [RFD0180](0180_core_perf_candidates_202607_10rfd.md)（暫定。性能の改善候補 5 件）。候補 3 のうち、「Env ごとに印を書く操作と、行動の読み出し」は、本書の D2 が片付ける。「Step のたびに結果を確保する」は残る。本書が先なら、RFD0180 のグリルで候補 3 を残りに絞る。
- [RFD0171](0171_replay_eviction_sample_count_10rfd.md)（暫定。退いた件の抽選の回数）。Push のループの中の記録を足す。本書はループの中の順を変えないので、どちらが先でもよい。
- [RFD0212](0212_dqn_actor_learner_replay_refactors_10rfd.md)（DQN の Actor・Learner・Replay の整理）、[RFD0218](0218_top_episode_shorter_on_tie_10rfd.md)（上位エピソードの入れ替え）、[RFD0169](0169_outside_core_extension_layout_10rfd.md)（暫定。拡張の配置）、[RFD0191](0191_rnd_raw_error_and_recent_learning_10rfd.md)（内的報酬）。触る関数が重ならない。どちらが先でもよい。
- RFD0213（連続行動の PPO）は、ブランチ `feature/20261201-continuous-ppo` にあり、`env.cpp` の同じ 8 か所を関数 1 つにまとめている（P24）。どちらが先でも、あとに入れる側が、その関数の中に D2・D3・D19 の書き方と検査を入れる。本書の D14 の関数と、そのブランチの関数は同じ役なので、2 つ残さない。

## 8. 受入

共通の条件: 「キーの多い観測」は、キーごとに 16 ビット整数 32 個の行とする。テスト用の Env は、Reset と Step で、構築のときに作っておいた観測と結果を返し、その中で tensor 操作をしない。

| 番号 | 確かめること | 確かめ方 | 決定 |
|---|---|---|---|
| A1 | build と既定のテスト | Debug の全 build が通り、全部のテストの実行体の既定のスイートが通る。今あるテストで書き換えるのは、§7.4 のテストの呼び方だけで、確かめる値は変えない | D10 |
| A2 | `AppendRows` の契約 | 足したテスト（`[rfd0228][tensor_store]`）が通る。lane 4 本の置き場で、§6.1 の「場面」の表の 3 行と、「条件」の表の 6 行を、1 つずつ確かめる。順 1 は、数の違いのほかに、1 つのキーだけ行の数が違う入力、未定義の値、行の次元が無い値でも確かめる。順 1 と 2 と、順 6 の疎な tensor は、まだ 1 行も書いていない置き場でも確かめる。開始の印に 2 を渡した行が、エピソードの最初の行と読まれることも見る。0 行を渡したあとに、別のキーの行を足せる（列の形が決まっていない）ことを見る。書いた行の値・開始の印・最新の時刻と、書かなかった lane の行・印・時刻の両方を照らす。ERROR の場面では、止まったあとに、全 lane の行・時刻・列の集まりが変わっていない。値が連続して並ばない行（ほかの tensor の列を切り出したもの）でも、同じ値になる。CUDA があれば、GPU の置き場でも、決定的な演算の設定（`backend.deterministic_algorithms`）が真と偽の両方で、同じ場面を確かめる | D1・D7・D8・D17〜D19 |
| A3 | Push の結果 | 足したテスト（`[rfd0228][replay_buffer]`）が通る。(d) のほかは、変更前のコードと変更後のコードの両方で通る。(a) lane 4 本、1 lane の容量 8、n-step 3、info の列 2 つ（片方は途中から届く）、割引収益を有効（打ち切りも含める）で、lane ごとに違う時刻に終端と打ち切りが来て、一部の行が無効になる経験を 40 回積む。無効な行と打ち切りが同じ Push に重なる回と、打ち切りの終端の行が、そのエピソードの最初の行を上書きする長さのエピソードを含める。報酬の成分 1 つと 2 つで行う。1 回積むごとに、観測・行動・info・開始の印・報酬・終端・収益・step 数・割引収益とその既知の印を、まだ書いていない位置を除く全部の位置で、次の 2 つと比べる。1 つは、同じ経験をその lane だけの Replay に 1 本ずつ積んだときで、全部の値が完全に等しい。もう 1 つは、本体を変える前のコードで記録した値で、報酬・収益・割引収益は差の絶対値が 1e-5 以下、ほかは完全に等しい（1 lane の Replay も同じ新しい書き方を通るので、それとの比べだけでは、どの lane も同じように間違えたことに気づけない）。(b) (a) を積み終えたあと、一様抽選と PER のそれぞれで、種を 1 つに固定して 5 回抽選し、選ばれた件のキーが、変更前に記録した値と完全に等しく、重みと収益は差の絶対値が 1e-5 以下である。(a) と (b) の幅は、別の機械でも通るようにするためのもので、記録した値がゼロのときも同じ幅で比べる。lane や step を取り違えればこの幅を超えるように、報酬の値は、絶対値を 1 以下にしたうえで、離しておく。(c) 止まる場面: 観測の 1 つのキーの形が違う経験と、`episode_start` が 1 lane だけ合わない経験では、止まったあと、どの lane の行も時刻も変わっていない。止まらない場面: 4 lane とも無効で、観測の形が違い、初めての info の列が届く Push では、行・時刻・info の列の集まりがどれも変わらない。打ち切りの印が立つのが無効な lane だけで、終端の観測の形が違う Push では、有効な lane の行だけが足される。(d) 終端の観測だけ形が違い、初めての info の列が同じ Push で届く経験でも、止まったあと、行・時刻・info の列の集まりが変わっていない（変更前のコードは、有効な行を書いてから止まるので、変更後のコードだけで確かめる）。(a) と (b) の記録は、変更前に 1 回だけ作り、変更後は作り直さない | D2・D5・D6・D8・D12 |
| A4 | tensor 操作の数 | 足したテスト（`[rfd0228][op_count]`）が通る。はじめに、1 回の `torch::ones` の数が 1 以上になることを確かめる（数える仕組みが働いていること）。(a) Push を、D22 の 3 つの場面で数える。全部有効は、全 lane が有効で打ち切りの無い Push。一部無効は、半分の lane が無効で打ち切りの無い Push。位置のずれは、全 lane が有効で半分の lane が打ち切られる Push と、その次の、書く位置が lane ごとにずれた Push の 2 つである。場面ごとに、キー 1 個と 42 個、報酬の成分 1 つと 2 つ、一様抽選と PER（`actor_approx` の初期優先度）の組について、lane 8 本と 64 本で数が等しい。無効と打ち切りが同じ Push に重なるときは、ここでは数えない（値は A3 で確かめる）。(b) `VectorizedDiscreteBatchEnv` の Step を、続く lane と終わる lane を半分ずつにして、キー 1 個と 47 個で数え、lane 8 本と 64 本で数が等しい。(c) `ThreadPoolDiscreteEnv`（worker 2 本）の Step を、(b) と同じ lane とキーの組で、呼び出し側のスレッドの数と、worker 2 本の中の数の合計のそれぞれについて数え、どちらも lane 8 本と 64 本で等しい。知らせはスレッドごとに受けるので、worker の分は、テスト用の Env が、その worker のスレッドで初めて呼ばれたときに 1 回だけ受け始める。そのとき `torch::ones` も 1 回だけ呼び、worker の中でも数が増えることを確かめる。ここまでを慣らしの Step で済ませ、数を 0 に戻してから、次の 10 回の Step を数える。確かめのための 1 回は、比べる数に入らない。デバッガの下では、DEBUG のログが行動を 1 つずつ読むので数えない | D2・D4・D14・D22 |
| A5 | 消した口と、写しの数 | 表の下の検索 S1 が 0 行（今は 13 行）、S2 が 1（今は 8）、S3 が 3 行以下（今は 24 行。残ってよいのは GPU に置いた BatchEnv の結果へ書く 3 行だけ） | D1・D14 |
| A6 | 観測の検査と値 | 足したテスト（`[rfd0228][env]`）が通る。`VectorizedDiscreteBatchEnv` と `ThreadPoolDiscreteEnv` のそれぞれで、lane 3 本のうち 1 本だけが、BatchEnv の宣言と違う観測を返す。違い方は、キーが足りない、余分なキー、過不足の両方、疎な tensor、広げられる形、広げられない形、型、形と型の両方の 8 つ、返す時機は、Reset、Step、終端のあとの Reset の 3 つとし、全部の組で止まる。文に、その lane の Env の名前と、§6.4 の表の「変更後」の列が出すと決めたもの（キーの名前を含む）を、全部含む。未定義の値は、Env を通さずに `CopyBatchItem` を直接呼び、文に、渡した context と、同じ列が出すと決めたもの（キーの名前、宣言の形と型、未定義であること）を、全部含むことを確かめる（Debug と RelWithDebInfo の実行体では、Env を通すと、device の検査が先に止めることがある）。lane 0 と lane 1 の宣言の形が違い、lane 1 が自分の宣言どおりの観測を返す場面でも、lane 1 で止まり、文が出す宣言の形は lane 0 のものである。宣言どおりなら、`next_state` と `continue_state` の観測・3 つの印・報酬が、Env の返した値と全部の lane で等しい。CUDA があれば、Env を GPU に置き、観測も GPU で作る構成でも値が等しい。1 行の写し（`CopyBatchItem`）を直接呼び、CPU の 1 行を GPU に置いた BatchEnv の結果へ写しても値が等しい（Debug と RelWithDebInfo の実行体は、Env を通すと device の違いで先に止まる。P26）。出荷の Env のうち、A8 に入らず、BatchEnv を通すテストも無い CartPole は、`VectorizedDiscreteBatchEnv` で Reset と、終端をまたぐ Step を流すテスト（`[rfd0228][cartpole]`）を足し、止まらないことを確かめる | D3・D9・D15・D20・D21 |
| A7 | 時間 | 足した隠しテスト（`[.][rfd0228-timing]`）を、D24 の比べ方で流す。1 回の実行は、20 回の慣らしのあとの 200 回の中央値を出す。(a) Push、1,024 lane、キー 42 個: 変更後の中央値が、変更前の中央値の 1/4 以下。(b) `ThreadPoolDiscreteEnv` の Step、1,024 lane、キー 47 個、worker 14 本: 同 1/2 以下。(c) Push と Step、128 lane、キー 1 個（84×84 の 8 ビット整数）: 巡ごとの値（1 回の実行の中央値）の、変更後の全部の巡での中央値が、変更前の巡での最大値以下。変更前と変更後の巡ごとの値を、実装記録に残す | D4・D23・D24 |
| A8 | 同じ結果 | 変更の前後の実行体で、出荷の 4 環境（LunarLander・GridMaze・DropMerge・Atari の `E1.game=qbert`）の scalar と trace の全レコードが一致する。比べ方は [RFD0142](0142_agent_prev_action_obs_10rfd.md) の「等価性の比べ方」（同書 809〜816 行）に、そのまま従う。前後の各 Run の `config/config_data.txt` で、`backend.deterministic_algorithms = true` と `backend.cudnn_deterministic = true` を確かめる。重み・抽選・優先度は、レコードには直接出ない。どれかが変われば、そのあとの損失（`38_agent_loss/01_loss`）と TD 誤差（`37_agent_qtd/01_td_mean`）が変わるので、この 2 つを含む全レコードの一致で代える。比べた件数の記録（`old.counts`）で、この 2 つの tag がどの環境でも 1 件以上あることを確かめる。種は環境ごとに 1 つとする | D5・D10〜D13 |
| A9 | 今の構成の速さ | 128 lane の Atari（[Atari.txt](../../apps/runner/config/Atari.txt) の既定）を、変更の前後の実行体で、交互に 3 巡以上流す。測る区間・読む tag・Run の値の出し方は、RFD0142 の「実時間の比べ方」（同書 847〜857 行）に従う。変更後の Run の中央値が、変更前の Run の中央値の 97% 以上である。使い捨ての Run なので、名前に `tmp` を入れる | D16 |
| A10 | 設計文書 | `git grep -c -F "AppendRows" -- docs/design/155_lane_time_tensor_store.jp.md` が 1 以上（今は 0）。設計 150 の 7.2 に、有効な行をまとめて書くことと、終端の行を割引収益のあとに書く順がある。設計 120 の 7.1 と 8 に、観測が BatchEnv の宣言と違えば Reset か Step で ERROR になることがある。設計 010 の 4.3 に、Env が返す観測の決まりと、設計 120 への参照がある。4 つの英訳（010・120・150・155 の `.en.md`）の 1 行目のコメントの `blob:` の値が、直したあとの和文を `git hash-object` で計算した値と等しく、`progress:done` である | D25 |
| A11 | 内的報酬の rollout の端数の行 | 足したテスト（`[rfd0228][intrinsic]`）が、変更前のコードと変更後のコードの両方で通る。lane 2 本、rollout の長さ 2 で、lane ごと・step ごとに違う値の観測を、一部の行が無効な経験として、rollout 3 回分の行がたまるまで渡す。種は 1 つに固定する。予測器のミニバッチは 1 行にする（損失は行の平均なので、2 行以上だと、行を取り違えても値が変わらないことがある）。学習のたびに読んだ `intrinsic.predictor_loss` の列が、同じ種で変更前のコードが記録した値と、全部の回で、相対誤差 1e-5 以内で一致する。記録した値がどれも 0 より大きいことを、先に確かめる（0 だと相対誤差で比べられない）。1e-5 の幅は、別の機械でも通るようにするためのもので、行を取り違えればこの幅を超えるように、観測の値を離しておく。記録は変更前に 1 回だけ作り、変更後は作り直さない。ためる領域を 2 つ使う設定と使わない設定の両方で行う | D13 |

A5 の検索:

```text
S1: git grep -n -E "AppendLane([^s]|$)" -- src docs/design
S2: git grep -c -F "CopyBatchItem(" -- src/core/base/src/env.cpp
S3: git grep -n -E "(done|truncated|episode_start)\[[a-z]+\]\.fill_" -- src/core/base/src/env.cpp
```

S1 が `s` の続く形を除くのは、置き場の中の `AppendLanes`（`Append` の中身。変えない）に当たらないようにするためである。

A11 を置くのは、ほかの受入では D13 を確かめられないためである。出荷の構成は端数の行を作らないので（P13）、A8 は通らない経路になる。今あるテスト（[dqn_intrinsic_test.cpp](../../src/algo/dqn/src/dqn_intrinsic_test.cpp#L451) の 451 行）は、学習した回数だけを見ている。

## 9. issue の対応表

| issue | 題 | area | 根拠の位置 | 直す | 受入 |
|---|---|---|---|---|---|
| [issue-20261217-834b10](../management/issues/issue-20261217-834b10.md) | Replay に積む処理が、有効な lane ごと・鍵ごとに 1 行ずつ書くので、観測の鍵が多いと 1 step が長い | 318_rl_core、314_tensor | replay_buffer_impl.cpp 517〜553・1561〜1639 行、tensor_store.cpp 140〜156 行 | D1・D2・D4〜D8・D10〜D13・D16〜D19・D22〜D26 | A1〜A5・A7〜A11 |
| [issue-20261217-865419](../management/issues/issue-20261217-865419.md) | TensorDict::CopyBatchItem が鍵ごとに 1 行を取り出して copy_ するので、観測の鍵が多いと Env の worker の 1 step が長い | 314_tensor、320_env_core | tensor_util.hpp 380〜391 行、env.cpp 750・782・794・800・875・925・938・944 行 | D2〜D4・D9〜D11・D14〜D16・D19〜D26 | A1・A4〜A10 |

## 10. グリルの材料

決定として扱わない。決定は §4 にある。

### 1. 開発者の発言（2026-12-17）

- ゴール・非ゴール・前提 P1〜P11 に「これでよい」。説明が要る番号は挙がらなかった。
- まとめて書く口の形（D1）に「番号の形（推奨）」。
- キーの数によらない lane ごとの操作をどこまで直すか（D2）に「Push と Env」。推奨は Push だけだった。
- Env の観測が BatchEnv の宣言と違うとき（D3）に「ERROR にする（推奨）」。
- 速くなったことの確かめ方（D4）に「両方（推奨）」。
- 細部の一覧（D17〜D24）に「推奨で埋める（推奨）」。

### 2. AI の案と、退けた形

| 案 | 扱い | 理由 |
|---|---|---|
| `Append` に、有効な lane の印を足す | 退けた（D1） | 内的報酬の rollout の端数の行は、足す行の番号と lane の番号が合わないので載らない。Replay の有効な行と終端の行だけなら、全 lane の行をそのまま渡せて、行の抜き出しも要らない |
| `AppendRows` に、渡した行のうちどれを使うかの番号も渡す（行の番号と行き先の lane の組で指定する） | 退けた（D1） | どの使い手も、行を抜き出さずに載る。ただし、抜き出しが要るのは、一部の lane が無効なときと打ち切りの行だけで、無効な行を作る側はまだいない（P13）。引数が 1 つ増えるのに、今の Run で減る仕事がほとんど無い |
| Env の側（D2 の Env の分・D3・D14）を別の RFD に分ける | 退けた（G5） | 通しの時間には効きにくく（P2）、振る舞いの変更（D3）もこちらだけにある。それでも、開発者が課題 2 件をまとめて題材にし、Env の側も直すと選んだ（D2・D3） |
| `AppendLane` の中だけを速くする | 退けた（§1.3） | lane ごとに 1 行の `TensorDict` を作る費用が残り、G1 に届かない |
| Push が、今ある `Write` で書く | 退けた（§1.3） | すでに書いた位置しか直せない |
| lane ごとの小さな操作を、そのまま残す | 退けた（D2） | キーが少ないときに残る時間の大半が、この分の見込みである（P14） |
| lane ごとの小さな操作を、Push だけで直す | 退けた（D2） | 推奨だったが、開発者が Env も選んだ |
| Env の観測が BatchEnv の宣言と違っても、今までどおり黙って写す | 退けた（D3） | 足りないキーに不定の値が入る（P17） |
| キーの過不足だけを ERROR にし、形と型は変換する | 退けた（D3） | 型の違いが黙って通り、直接写す条件もキーごとに変わる |
| 操作の数だけ、または時間だけで確かめる | 退けた（D4） | 数だけでは時間が縮んだか分からない。時間だけでは、ふだんのテストで遅い形に戻ったことに気づけない |

### 3. 公開ヘッダの草案（グリルで示し、決まった形）

```cpp
class LaneTimeTensorStore {
public:
    void Append(const TensorDict& lanes);
    void Append(const TensorDict& lanes, std::span<const uint8_t> history_starts);
    /// rows の i 行目を、lane_ids[i] の次の時刻に書く。1 回に書けるのは各 lane 1 行までで、同じ lane を 2 回指定したら ERROR。
    void AppendRows(const TensorDict& rows, std::span<const int64_t> lane_ids,
        std::span<const uint8_t> history_starts);
    // AppendLane は消す。ReplaceLane・Write・AddKey と読み出しの口は変えない。
};

class TensorDict {
public:
    /// 1 行分の観測を batch_index 行目へ写す。キー・形・型が写す先と違えば ERROR。context は ERROR の文に出す。
    void CopyBatchItem(int64_t batch_index, const TensorDict& single_dict, std::string_view context);
};
```

### 4. 別モデルの検討（2026-12-17）

会話を知らない別のモデル（Fable 5.2）に、本書の草案とコードを読ませた。決定への反対は無かった。指摘はコードで確かめてから、次のとおり扱った。

| 指摘 | 扱い |
|---|---|
| A3 が、変更前のコードの値と直接は比べていない | 直した（A3） |
| A4 の (c) が、worker の中の操作を数えていない | 直した（A4） |
| D1 の退けた理由のうち、終端の行の分がコードと合わない | 直した（D1、P27、本節の 2） |
| Env の側は別の RFD に分けられる。D3 の理由に速さを挙げるのは正しくない。CartPole とリポジトリの外の Env が確かめから漏れている | 分けない（本節の 2）。D3 の理由、§1.1、§1.4、A6、P18・P29 を直した |
| 照らす先は、その Env の宣言ではなく lane 0 の宣言である | 直した（P25、§6.4） |
| device が違うときの今の検査との関係が無い | 直した（P26、D15、A6） |
| 終端の行の位置の割引収益を戻す順が無い | 直した（P28、D12、§6.2） |
| 検査と、info の列を足す順が決まっていない | 直した（D6、§6.2、A3） |
| 0 行のときに、ほかの検査をするかが決まっていない | 直した（D17、§6.1） |
| 行の位置を、件の番号からではなく置き場の時刻から求めること | 実装計画へ送る。2 つがずれるのはエピソードごと差し替えたあとの Replay だけで、その Replay は Push を受けない（[dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp#L1132) の 1132 行）。値は A3・A8 で確かめる |
| 途中の ERROR と、件の数だけを見る側への影響が書かれていない | 直した（§6.2） |
| 決定的な演算の設定で、GPU の書き方が別の実装になるかもしれない | 直した（A2 に両方の設定を足した） |
| `AppendRows` は、時刻を何行も足す口にも読める | 名前は変えず、公開ヘッダの説明に「各 lane 1 行まで」を足した（本節の 3） |

## 11. 用語

- **キー**: 観測・行動・info の値を、`TensorDict` や置き場の中で見分ける名前。観測のものは、用語集の「観測キー」である。設定キーと、Replay の件のキーは別のもので、本書では必ず「設定」「件の」を付けて書く。
- **BatchEnv の結果**: BatchEnv の Reset・Step が返す、lane の数だけ行を並べた値（観測の `TensorDict`、3 つの印、報酬）。用語集の「束」（直近の系列の置き場から切り出した値の組）とは別のものなので、「束」とは書かない。
- **有効な行・無効な行**: 用語集の「有効な行」による。
- **開始の印**: 置き場が行ごとに持つ、エピソードの最初の行かどうかの印（設計 155）。
- **終端の行**: 打ち切りのときに、終端の観測だけを保存する行。コードと設計 150 では dummy と呼ぶ。
- **継ぎ目の検査**: Push の前に、前の有効な行の終わりと、今の行の `episode_start` が合うかを見る検査（P9）。

## 12. 関連

- 課題 [issue-20261217-834b10](../management/issues/issue-20261217-834b10.md)、[issue-20261217-865419](../management/issues/issue-20261217-865419.md)
- 関係する課題（本書で直さない）: [issue-20261123-68723d](../management/issues/issue-20261123-68723d.md)（NG1）、[issue-20261111-006d9a](../management/issues/issue-20261111-006d9a.md)（NG2。4 行の関数化だけを本書が取る）、[issue-20261103-182ca1](../management/issues/issue-20261103-182ca1.md)（RFD0180 の課題。候補 3 の一部を本書が取る）
- 設計 [010 全体像](../design/010_framework_overview.jp.md)、[120 環境](../design/120_environments.jp.md)、[150 ReplayBuffer](../design/150_replay_buffer.jp.md)、[155 LaneTimeTensorStore](../design/155_lane_time_tensor_store.jp.md)
- ADR [0044](../adr/0044-replay-frame-history-start-from-episode-start-at-push.md)、[0109](../adr/0109-per-row-active-flag-lives-in-batchstate-and-the-receiving-agent-decides-how-to-handle-inactive-rows.md)
- [RFD0142](0142_agent_prev_action_obs_10rfd.md)（置き場の口、等価性と実時間の比べ方）、[RFD0180](0180_core_perf_candidates_202607_10rfd.md)、[RFD0225](0225_active_rows_in_batch_state_and_default_dqn_10rfd.md)
- トピック別まとめ [314 テンソル処理](../wiki/concepts/framework/314_tensor.md)、[318 RL コア](../wiki/concepts/framework/318_rl_core.md)、[320 Env 基盤](../wiki/concepts/framework/320_env_core.md)
