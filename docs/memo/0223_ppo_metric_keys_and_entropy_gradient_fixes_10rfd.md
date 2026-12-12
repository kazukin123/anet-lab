# PPO の行動ごとの鍵の読み取り・統計の鍵の定義・entropy の勾配を直す RFD

> 2026-12-13 起票。開発者の指示（§13）により、問いを出さずに起草した。開発者に選んでもらう論点（ゴール・優先度・許容する不利益の選択）が無いことを確かめ、設計文書と課題の方針から導ける事項と、細部の推奨の既定で決定を埋めた（§5）。共通の前提の確かめは、開発者の指示で飛ばした（§4）。
> 起点: 課題の整理の会話（2026-12-13）で、開発者の手間（`size`）が 1〜2 の課題を束ねる案の 1 つとして、PPO の 4 件を 1 本の RFD にすると決めた。
> 課題: [issue-20261202-6fcfdc](../management/issues/issue-20261202-6fcfdc.md)・[issue-20261201-14fade](../management/issues/issue-20261201-14fade.md)・[issue-20261202-ac0073](../management/issues/issue-20261202-ac0073.md)・[issue-20261202-2c105c](../management/issues/issue-20261202-2c105c.md)（§9.4 の対応表）
> 関連: [設計 230 PPO系Agent](../design/230_ppo_agents.jp.md)、[設計 115 方策ベースの学習の共通部品](../design/115_on_policy_learning.jp.md)、[RFD0209](0209_ppo_family_and_on_policy_core_parts_10rfd.md)（PPO 系を作った RFD）、[RFD0222](0222_dqn_action_mask_10rfd.md)（DQN の action_mask）

## 1. 目的と問題

PPO 系の Agent に、小さな食い違いが 4 つある。

- **行動ごとの鍵が、符号の付いた番号を受け付ける。** `action_prob_<n>`・`action_freq_<n>` の `<n>` を、符号付きの整数として読み、負の値だけを除いている。`-0` は 0 と読めるので、`action_prob_-0` が行動 0 の鍵として通る。設計 230 §9.3 は「n が数字の並びでない鍵は値なし」としている（§2.1）。
- **CPU で分かる鍵だけを購読したときの扱いが、設計文書から読めない。** 設計 230 §9.4 は、§9.2 の表の鍵の購読があれば統計を計算すると書く。表には CPU で分かる 5 つの鍵も入っているが、実装はこの 5 つの購読では統計を計算しない（§2.2）。
- **確率 0 の行動があると、entropy の勾配が NaN になる。** entropy の値は 0 の項を 0 として数えるので有限だが、backward で非有限の値が生じ、optimizer へ渡る（§2.3）。
- **統計の鍵の名前と、値の置き場の対応が、別々の並びの順番で決まる。** 置き場は列挙で、名前は別の一覧で定め、両者を同じ順に並べることで対応させている。並びを片方だけ入れ替えても、型の検査も今のテストも通る（§2.4）。

この RFD は、4 つを設計文書の契約に合わせて直し、名前と置き場の対応を 1 か所で決める形に改める。

## 2. 現状

### 2.1 行動ごとの鍵の読み取り

- `ParseActionIndex` は、接頭辞のあとを符号付きの整数として変換し、変換が最後まで進み、値が 0 以上なら番号を返す（[ppo_learner.cpp](../../src/algo/ppo/src/ppo_learner.cpp#L59) の 59〜69 行）。`-0` と `-00` は 0 に変換されるので通る。値が整数の範囲を超える数字の並びは、変換の失敗として値なしになる。
- 同じ関数を、購読の判定（`IsDeviceStatKey`、[112〜116 行](../../src/algo/ppo/src/ppo_learner.cpp#L112)）と値の取得（`GetScalar`、[150〜155 行](../../src/algo/ppo/src/ppo_learner.cpp#L150)）が使う。購読の判定は、Learner が Train の LEARN の購読を受け取るところ（`ConfigureScalarMetricSubscriptions`、[219〜235 行](../../src/algo/ppo/src/ppo_learner.cpp#L219)）から呼ばれる。
- 設計 230 §9.3 は、`<n>` が 0 以上で行動数未満なら値を返し、行動数以上なら NaN、数字の並びでなければ値なし、と定める（[230 §9.3](../design/230_ppo_agents.jp.md#93-行動ごとの鍵)、371〜375 行）。
- 今のテストは、`action_prob_`・`action_prob_x`・`action_prob_-1`・`action_freq_1x`・`unknown` が値なしであることを確かめる（[ppo_learner_test.cpp](../../src/algo/ppo/src/ppo_learner_test.cpp#L384) の 384 行）。`-0` は確かめていない。

### 2.2 CPU で分かる鍵と購読

- CPU で分かる鍵は `learning_rate`・`ratio_clip_range`・`entropy_coef`・`policy_lag`・`epochs_run` の 5 つである（[ppo_learner.cpp](../../src/algo/ppo/src/ppo_learner.cpp#L104) の 104〜110 行）。`GetScalar` は、購読の有無によらず、この 5 つの値を返す（141 行）。
- 購読の判定は `IsDeviceStatKey` だけを見る（228 行）。この関数は、ミニバッチの鍵・rollout の device の鍵・行動ごとの鍵で真になり、CPU の 5 つの鍵では偽になる（112〜116 行）。CPU の鍵だけを購読した Run では、device の上の統計を作らず、読み戻しも起きない。
- 設計 230 §9.4 は「統計は、Train の LEARN の購読に、§9.2 の表か行動ごとの鍵のどれかがあるときだけ計算する」と書く（[230 §9.4](../design/230_ppo_agents.jp.md#94-購読と計算)、379 行）。§9.2 の表には CPU の 5 つの鍵も載っている（326〜369 行）。同じ節の 381 行は、時間の値・`policy_lag`・`epochs_run` を購読が無くても返すと書くが、それらの購読で統計を計算するかは書かない。

### 2.3 entropy の勾配

- `CategoricalDistribution` は、logits を float32 で `log_softmax` にかけて log 確率を作り、その指数を確率とする（[distribution.cpp](../../src/core/base/src/distribution.cpp#L8) の 8〜20 行）。`ComputeEntropy` は `xlogy(p, p)` を行ごとに足して符号を変える（47〜52 行）。
- `xlogy` の値は、第 1 引数が 0 の項を 0 にする。勾配は、第 2 引数について `grad · x / y` で、`p = 0` の成分では 0/0 になる（課題 14fade の事象が引く PyTorch 2.11.0 の微分の定義）。logits が負の無限大の行動と、有限でも float32 で確率が 0 に丸まる行動（log 確率がおよそ −104 より小さい行動）が、これに当たる。
- PPO の Learner は、ミニバッチの forward のあとに `ComputeEntropy().mean()` を損失に入れて backward する（[ppo_learner.cpp](../../src/algo/ppo/src/ppo_learner.cpp#L526) の 526 行、539 行、544 行）。`ComputeEntropy` を呼ぶのは、この 1 か所と、分布のテストだけである（`ComputeEntropy` を `git grep` で全体から引いて 14 件。うち `src` の呼び出しは ppo_learner.cpp の 1 件と distribution_test.cpp の 3 件）。
- 今のテストは、`[0, 0, −∞]` の entropy の値が有限であること（[distribution_test.cpp](../../src/core/base/src/distribution_test.cpp#L39) の 39〜46 行）と、全部の確率が正の logits で勾配が流れること（71〜80 行）を、別々に確かめる。確率 0 の成分を含む入力の勾配は確かめていない。
- 設計 115 §2.1 は「確率が 0 の行動（logits が負の無限大）は、entropy の項を 0 として数える」と書き、勾配については書かない（[115 §2.1](../design/115_on_policy_learning.jp.md#21-categoricaldistribution)、49〜50 行）。

### 2.4 統計の鍵と置き場

- `UpdateResult` は、統計の置き場を 3 つの列挙で定める。ミニバッチの統計 18 個、rollout の device の統計 15 個、CPU の統計 5 個である（[ppo_learner.hpp](../../src/algo/ppo/src/ppo_learner.hpp#L30) の 30〜44 行）。
- 鍵の名前は、`GetMinibatchStatKeys`・`GetRolloutStatKeys`・`GetHostStatKeys` が、列挙と同じ順に別に並べる（[ppo_learner.cpp](../../src/algo/ppo/src/ppo_learner.cpp#L83) の 83〜110 行）。対応は「並びは MinibatchStat と同じにする」などのコメント（85・96・106 行）だけで保たれている。
- 書く側は列挙の値の位置に値を置き（rollout の統計は 471〜480 行、CPU の統計は 457〜462 行、ミニバッチの統計は 580〜598 行）、読む側の `GetScalar` は、名前が見つかった並びの位置を置き場とする（138〜161 行）。
- 名前の並びを使う側は、Learner のほかに、テストの補助（全部の鍵の購読を作る [ppo_fixture_test.cpp](../../src/algo/ppo/src/ppo_fixture_test.cpp#L281) の 281〜283 行）、出荷の設定のテスト（[ppo_config_baseline_test.cpp](../../src/algo/ppo/src/ppo_config_baseline_test.cpp#L45) の 45〜47 行と 136〜144 行）、鍵のテスト（[ppo_learner_test.cpp](../../src/algo/ppo/src/ppo_learner_test.cpp#L362) の 362〜373 行）である（3 つの関数の名前を `git grep` で全体から引いて 23 件。うち `src` は 22 件で、ppo_learner.cpp・ppo_learner.hpp（宣言）と、ここに挙げたテストの 3 ファイルだけ）。

### 2.5 触る部品の変えるときの条件

- PPO 系のまとめ（[326 PPO系列](../wiki/concepts/framework/326_ppo.md#変えるときの条件)）は、毎 step と毎回の更新の経路に device 間の同期の転送を足すときは、頻度と 1 回の時間を見積もることを求める。この RFD は同期の転送を足さない（§7.4）。
- 同じまとめの「選ばなかった形」で、更新結果の統計の読み出しを `HostReadback` に載せる形は不採用である。この RFD は読み戻しの仕組みを変えない。

### 2.6 外の事例

PyTorch の `torch.distributions.Categorical` は、`entropy` で、正規化した logits を浮動小数の最小値（`torch.finfo(dtype).min`）で下から抑えてから確率と掛け、足して符号を変える（[categorical.py](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/distributions/categorical.py) の `entropy`。2026-12-13 に v2.11.0 の本文で確かめた）。抑えるので、確率 0 の成分でも勾配が有限になる。値は、log 確率をそのまま使うので、`xlogy(p, p)`（log を確率から計算し直す）と丸めの桁で違う。

## 3. ゴールと非ゴール

**ゴール**

- G1: 題材の課題 4 件の事象が無くなる。行動ごとの鍵は数字の並びの番号だけを受け付け、設計 230 §9.4 は CPU の鍵だけの購読の扱いを書き、entropy の勾配は確率 0 の成分があっても有限で、統計の鍵の名前と置き場は 1 か所で対になる。
- G2: どの成分の確率も float32 の最小の正規化数（約 1.18e−38）以上の入力では、entropy の値と勾配が今と変わらない。そういう入力だけで進む PPO の学習の結果も変わらない。

**非ゴール**

| 非ゴール | 理由 |
|---|---|
| PPO の行動の分布に `action_mask` をかける | 別の関心（分布の部品）。[RFD0222](0222_dqn_action_mask_10rfd.md) の X1 と [issue-20261212-e86edb](../management/issues/issue-20261212-e86edb.md) が持つ。本当の制約ではない（作る条件は、PPO で action_mask を出す Env を学ぶ需要が出たとき） |
| rollout の末尾で打ち切ると次の観測を 2 回 forward する件（[issue-20261201-04e3b4](../management/issues/issue-20261201-04e3b4.md)） | 別の関心（forward の回数と乱数列・状態への影響の確かめが要る）。本当の制約ではない。課題に残す |
| メトリクスの鍵と tag の名前、§9.2 の表の単位を変える | 課題はどれも名前の変更を求めていない。変えると過去の Run と並べて比べられなくなる。本当の制約ではない（変える需要が出たら別に起こす） |
| 統計の読み戻しの仕組み（rollout につき 1 回、最初に読まれたとき）を変える | 課題 ac0073 の方針が保つと書く。§2.5 の不採用の形（`HostReadback` に載せる）とも重なる。本当の制約ではない（読み戻しを変える需要が出たら別に起こす） |

**成功の測り方**は §8 に書く。

## 4. 前提

確かめの列は、開発者の指示（§13）で共通の前提の確かめを飛ばしたので、どの行も「飛ばした」である。

| 番号 | 種類 | 内容 | 出典 | 確かめ |
|---|---|---|---|---|
| P1 | 事実（文書） | 設計 230 §9.3 は、`<n>` が数字の並びでない行動ごとの鍵を値なしとし、行動数以上の n を NaN とする | [230 §9.3](../design/230_ppo_agents.jp.md#93-行動ごとの鍵)、373 行 | 飛ばした |
| P2 | 事実（コード） | 行動ごとの鍵の番号は符号付きの整数として変換され、`-0` が 0 として通る。購読の判定と値の取得が同じ関数を使う | [ppo_learner.cpp](../../src/algo/ppo/src/ppo_learner.cpp#L59) の 59〜69 行・112〜116 行・150〜155 行 | 飛ばした |
| P3 | 事実（コード） | CPU の 5 つの鍵だけを購読しても統計を計算しない。5 つの値は購読によらず返る | [ppo_learner.cpp](../../src/algo/ppo/src/ppo_learner.cpp#L141) の 141 行・228 行 | 飛ばした |
| P4 | 事実（コード） | `ComputeEntropy` は `xlogy(p, p)` で、確率 0 の成分の勾配が 0/0 になる。呼ぶのは PPO の Learner の 1 か所 | §2.3 | 飛ばした |
| P5 | 事実（コード） | 統計の鍵の名前と置き場は、列挙と名前の一覧を同じ順に並べることで対応している | §2.4 | 飛ばした |
| P6 | 事実（文書。外の実装） | PyTorch の Categorical は、log 確率を浮動小数の最小値で抑えてから確率と掛けて entropy を作る | §2.6 | 飛ばした |
| P7 | 守る線（課題の方針） | 課題 6fcfdc・ac0073 は、購読が無ければ統計を計算しない契約、未知の鍵の扱い、rollout につき 1 回の読み戻しを保つと書く | [6fcfdc](../management/issues/issue-20261202-6fcfdc.md)・[ac0073](../management/issues/issue-20261202-ac0073.md) の対応方針 | 飛ばした |
| P8 | 守る線（規約） | 今の仕様は設計文書が正本なので、振る舞いを変えたら設計文書も直す。英訳は、翻訳の道具が日本語の版の blob の変化で「更新あり」として拾う | [AGENTS.md](../../AGENTS.md) の 491〜492 行、[anet-translate-docs](../../.agents/skills/anet-translate-docs/SKILL.md) の 21 行 | 飛ばした |

## 5. 確定事項

| 番号 | 決定 | 理由 |
|---|---|---|
| D1 | 行動ごとの鍵の `<n>` は、1 文字以上の半角数字（`0`〜`9`）だけの並びのときに番号とする。符号（`-`・`+`）、空白、そのほかの文字を 1 つでも含めば、表に無い鍵と同じく値なしを返し、購読の判定でも統計を有効にしない。番号の判定と値の範囲（行動数との比べ）は分ける。数字の並びは、10 進の数として行動数未満なら番号、行動数以上（整数の範囲を超える並びを含む）なら NaN を返し、どちらも購読では統計を有効にする（§7.1） | P1 の「数字の並びでない鍵は値なし」「行動数以上は NaN」から一意に導ける。範囲を超える数字の並びも、行動数以上の番号である。課題 6fcfdc の方針（数字だけを受け付け、変換と行動数の境界を分ける）と同じ |
| D2 | `0` から始まる数字の並び（`00` など）も番号として受け付け、数として読んだ値の行動を指す（`action_prob_00` は `action_prob_0` と同じ値） | P1 は数字の並びかだけを条件にし、先頭の 0 を除いていない。D1 の判定から一意に導ける |
| D3 | 設計 230 §9.4 に、統計を計算する購読の鍵を「§9.2 の表のうち CPU の 5 つの鍵を除いたものと、§7.1 の行 3・4 に当たる行動ごとの鍵」と書き、CPU の 5 つの鍵だけを購読した Run では device の上の統計を作らず、読み戻しも起きないことを書く。実装は変えない（§7.2） | P3 の実装の働きを書き表すだけで、課題 2c105c の方針どおり。実装を文書に合わせる（CPU の鍵でも統計を計算する）と、要らない計算と読み戻しが増える |
| D4 | `ComputeEntropy` は、確率 0 の成分を含む入力でも、値と、logits への勾配が有限になるようにする。確率 0 の成分の logits への勾配は 0 である。確率が float32 の最小の正規化数（約 1.18e−38）以上の成分だけの入力では、値と勾配が今の `xlogy(p, p)` の式と bit まで一致する。0 より大きく最小の正規化数より小さい確率（非正規化数）の成分を含む入力では、値と勾配が有限であることだけを求め、今の式との一致は求めない（§7.3） | 勾配の NaN を消すのが課題 14fade の事象である。一致の条件は、開発者の指示（§13）で採った細部の推奨で、G2（P4 から、今の Run の結果を変えない）と、同じ seed の比べを Run なしで確かめられることによる。PyTorch の形（P6）は丸めの桁で値が変わるので採らない（§12） |
| D5 | 統計の鍵（ミニバッチ・rollout の device・CPU の 3 組）は、名前と置き場を 1 か所で対にして定義する。購読の判定、値の取得、名前の一覧を返す関数は、その定義から作る。名前の並びを列挙と同じ順に保つことで対応させる一覧を残さない。鍵の名前、単位、NaN の扱い、読み戻しの回数は変えない | 課題 ac0073 の方針（キーの定義で格納位置も指定する）による。P5 の取り違えの種を、型の検査に頼らず形で消す。P7 の契約は保つ |
| D6 | 性能の受入は置かない。読み戻しと同期の転送の回数を変えないことを、受入で確かめる（§7.4） | D1・D3・D5 は CPU の鍵の照合だけを変え、D4 は 1 ミニバッチに要素ごとの演算を 1 回足すだけである（§7.4 の見積もり）。§2.5 の条件（同期の転送を足すときに見積もる）に当たらない |

## 6. 未決表

なし。

## 7. 仕様

### 7.1 行動ごとの鍵の判定

鍵が `action_prob_` か `action_freq_` で始まるとき、接頭辞のあとの文字列 s に、次の表を上から順に当て、最初に当たった行で扱う。どちらの接頭辞でも始まらない鍵は、この表の外で、ほかの統計の鍵の照合へ進む（今のまま）。

| 順 | 条件 | 値の取得（`GetScalar`） | 購読の判定（`IsDeviceStatKey`） |
|---|---|---|---|
| 1 | s が空 | 値なし | 偽 |
| 2 | s に半角数字でない文字が 1 つでもある（`-`・`+`・空白・全角数字を含む） | 値なし | 偽 |
| 3 | s を 10 進の数として読んだ値が行動数以上（整数の範囲を超える場合を含む） | NaN | 真 |
| 4 | それ以外（0 以上、行動数未満） | 統計を計算した rollout ではその行動の値、計算しなかった rollout では NaN | 真 |

例（条件ではない）: `action_prob_-0`・`action_prob_-00`・`action_prob_+0`・`action_prob_ 0` は行 2、`action_prob_00` は行 4（行動 0）、`action_prob_99999999999999999999` は行 3。

### 7.2 購読と計算（設計 230 §9.4 の書き直し）

Train の LEARN の購読の鍵の全部を見て、次の 2 行のどちらか 1 行に当てる。2 行の条件は互いの否定で、重ならない。

| Train の LEARN の購読 | device の上の統計 | device の鍵の値 | CPU の 5 つの鍵の値 |
|---|---|---|---|
| 統計を有効にする鍵（device の鍵か、§7.1 の行 3・4 に当たる行動ごとの鍵）が 1 つも無い。購読が空のとき、CPU の 5 つの鍵だけのとき、§7.1 の行 1・2 に当たる行動ごとの鍵か PPO の知らない鍵だけのとき、それらが混ざったときを含む | 作らない。読み戻しも無い | NaN | 返る |
| 統計を有効にする鍵が 1 つ以上ある。device の鍵は、§9.2 の表のうち CPU の 5 つを除いたもの | 作る。rollout につき 1 回、最初に読まれたときに読み戻す | 値（成立しない値は NaN） | 返る |

勾配の内訳（`grad_norm_shared`・`grad_norm_policy`・`grad_norm_value`）は、統計を有効にする Run で、3 つの鍵のどれか 1 つでも購読があれば、3 つとも計算する（今のまま。[ppo_learner.cpp](../../src/algo/ppo/src/ppo_learner.cpp#L230) の 230〜232 行と 547〜555 行）。§9.2 の表に、どの鍵が CPU の 5 つかを読み取れる印か注記を足す。

### 7.3 entropy

- 値は、今と同じく `H = −Σ p log p` で、確率 0 の項を 0 とする。
- 確率 0 の成分（logits が負の無限大、または float32 で確率が 0 に丸まる成分）を含む行でも、backward のあとの logits の勾配は全成分が有限で、確率 0 の成分では 0 である。
- 確率が float32 の最小の正規化数以上の成分だけの入力では、値と勾配が `−Σ xlogy(p, p)` と bit まで一致する（D4）。
- 0 より大きく最小の正規化数より小さい確率の成分を含む行では、値と勾配は有限である。今の式との一致は求めない（その成分の log の値を抑えるので変わりうる）。
- 設計 115 §2.1 の箇条に、勾配が有限であることと、確率 0 の成分の勾配が 0 であることを足す。

### 7.4 性能

- 頻度×単価: D4 の変更は、ミニバッチの forward ごとに、[行, 行動数] の確率に要素ごとの演算を 1 回足す。CartPole の出荷の設定では 1 ミニバッチが数百行×2 行動で、ミニバッチの forward・backward・optimizer の step の時間に比べて小さい。step ごとの経路（行動選択）は通らない。
- D1・D3・D5 は、鍵の文字列の照合（購読の設定のときと、更新結果の値を読むとき）だけを変える。device の上の計算と転送は変えない。ただし、D1 で、統計を有効にする鍵の判定が 2 種類の行動ごとの鍵で変わる。`-` のあとに数字だけが続き 0 になる鍵（`action_prob_-0`・`action_freq_-00` など。今は符号付きの整数として読み、0 として受け付ける）は、今は有効にし、変えたあとは有効にしない。整数の範囲を超える数字の並びの鍵（今は読めずに値なし）は、今は有効にせず、変えたあとは有効にする。購読の全体で、今の判定で統計を有効にする鍵が 1 つでもあるか（変更前）と、変えたあとの判定（§7.2）で有効にする鍵が 1 つでもあるか（変更後）の組で、次の 4 行のどれか 1 行に当たる。

| 変更前に有効にする鍵 | 変更後に有効にする鍵 | 統計 | 例 |
| --- | --- | --- | --- |
| 無い | 無い | 無効のまま | 空の購読、CPU の 5 つの鍵だけ |
| ある | 無い | 有効から無効へ | `action_prob_-0` だけ（受入 2） |
| 無い | ある | 無効から有効へ | 整数の範囲を超える数字の並びの鍵だけ |
| ある | ある | 有効のまま | device の鍵を含む購読、`action_prob_-0` と整数の範囲を超える数字の並びの鍵の両方 |

- 読み戻しは、今と同じく rollout につき 1 回である。

## 8. 成功の測り方

- 題材の 4 件の事象を、§10 の受入のテストで確かめる。受入のテストは 3 種類ある。今の実装では落ち、変更後に通るもの（受入 1・2 の `-0` の鍵、受入 4 の確率 0 の成分の勾配）。今の実装でも通り、変更後も通ることで今の契約を保つもの（受入 3 の CPU の鍵だけの購読、受入 5 の値と勾配の一致、受入 6 の名前と置き場の対応）。一時的な変更で合否を見るもの（受入 7。(a) 列挙の並びを入れ替えても全部通ることで、名前と置き場の対応が並びの順に頼っていないことを見る。(b) 名前と置き場の対を誤らせると受入 6 が落ちることで、取り違えを見つけられることを見る）。
- G2 は、受入 5 の値と勾配の bit の一致から導く。PPO の Learner の数の計算で entropy のほかに変わるものが無いことは、受入 8 と §9.2 の範囲で見る。学習の結果を Run で比べることはしない。

## 9. 実装契約

### 9.1 クラス一覧

> 従えない事情があれば、実装する側が理由を実装計画に書いて変えてよい（質問しない）。ただし、一覧に無い機能グループを新しく立てるときは、作る前に開発者に確かめる。

| 名前 | 区分 | 責務 | 置き場（機能グループ） |
|---|---|---|---|
| `UpdateResult` | 変更 | 統計の鍵の名前と置き場を 1 か所の対で持ち、購読の判定・値の取得・名前の一覧をその対から答える。行動ごとの鍵を §7.1 の表で読む | `ppo_learner`（[ppo_learner.hpp](../../src/algo/ppo/src/ppo_learner.hpp)・ppo_learner.cpp） |
| `Learner` | 変更 | 購読の判定を `UpdateResult` に聞く（今のまま）。統計を書く位置を、対で定めた置き場から取る | `ppo_learner` |
| `CategoricalDistribution` | 変更 | entropy の値と勾配を §7.3 のとおりに返す | `distribution`（[distribution.hpp](../../src/core/base/include/anet/distribution.hpp)・distribution.cpp） |

### 9.2 移行対象

変える経路を、`ParseActionIndex`・`IsDeviceStatKey`・`GetMinibatchStatKeys`・`GetRolloutStatKeys`・`GetHostStatKeys`・`ComputeEntropy`・`xlogy`・`action_prob_`・`action_freq_`・「並びは MinibatchStat」「並びは RolloutStat」「並びは HostStat」で、追跡しているファイルの全体を `git grep -i` で引いて洗った（計 83 件、21 ファイル）。当たったファイルの扱いは次のとおりである。

| ファイル | 扱い |
|---|---|
| [src/algo/ppo/src/ppo_learner.hpp](../../src/algo/ppo/src/ppo_learner.hpp)・[ppo_learner.cpp](../../src/algo/ppo/src/ppo_learner.cpp) | 直す（D1・D2・D5） |
| [src/core/base/src/distribution.cpp](../../src/core/base/src/distribution.cpp) | 直す（D4） |
| [src/core/base/include/anet/distribution.hpp](../../src/core/base/include/anet/distribution.hpp) | 直さない。`ComputeEntropy` の宣言のコメント（行ごとの entropy を返す）は変わらない |
| [src/algo/ppo/src/ppo_learner_test.cpp](../../src/algo/ppo/src/ppo_learner_test.cpp) | テストを足す（受入 1〜3・6） |
| [src/core/base/src/distribution_test.cpp](../../src/core/base/src/distribution_test.cpp) | テストを足す（受入 4・5） |
| [src/algo/ppo/src/ppo_fixture_test.cpp](../../src/algo/ppo/src/ppo_fixture_test.cpp)・[ppo_config_baseline_test.cpp](../../src/algo/ppo/src/ppo_config_baseline_test.cpp) | 名前の一覧を使う。D5 で一覧を返す口の名前か形が変わるときだけ、呼び出しを合わせる。確かめる中身は変えない |
| [docs/design/230_ppo_agents.jp.md](../design/230_ppo_agents.jp.md) | 直す。§9.2 に CPU の鍵の印か注記、§9.3 に符号・空白を含む鍵と先頭の 0 の扱い（§7.1）、§9.4 を §7.2 の形に、§14 の `[ppo_learner]` の行は今の文言のまま（鍵の確かめを含む） |
| [docs/design/115_on_policy_learning.jp.md](../design/115_on_policy_learning.jp.md) | 直す。§2.1 の箇条に §7.3 の勾配の性質を足す |
| `docs/design/230_ppo_agents.en.md`・`docs/design/115_on_policy_learning.en.md` | 直さない。人が翻訳の道具（`anet-translate-docs`）を起動したときに、日本語の版の変化から作り直す（P8） |
| `docs/wiki/summary/design/230_ppo_agents.jp_summary.md`・`115_on_policy_learning.jp_summary.md` | 実装のあとの wiki の取り込み（`anet-ingest-wiki`）で、設計文書の変化から直す |
| [apps/runner/config/CartPole_ppo.txt](../../apps/runner/config/CartPole_ppo.txt) | 直さない。`action_prob_0` などの数字だけの鍵で、D1 のあとも同じ値を返す |
| `docs/memo/0209_*`・`docs/memo/0222_dqn_action_mask_10rfd.md`・題材の課題 | 直さない。過去の記録と、ほかの RFD・課題の本文である。0222 の P35「entropy は NaN にしない」は値の性質で、D4 と食い違わない |

### 9.3 実装の順序と、ほかの RFD

- D1〜D6 は互いに独立で、段階に分けない。
- [RFD0222](0222_dqn_action_mask_10rfd.md) の実装が、`src/algo/ppo/src/ppo_agent_test.cpp` にテストを足している。この RFD は同じファイルを触らないので、どちらが先でもよい。
- 同じ箇所（ppo_learner・distribution・設計 230・設計 115）を触るまだ実装していない RFD は、`docs/memo` をこれらのファイル名で引いて、同じ日に起こした [RFD0224](0224_design_doc_drift_fixes_10rfd.md) だけだった（RFD0209 は実装済み）。RFD0224 は設計 115 の §3.1 を直し、この RFD は §2.1 を直すので、節が違い、どちらが先でもよい。後から入る側は、先に入った側の文を残して書き足す。

### 9.4 issue の対応表

| ID | 題 | area | 根拠の位置 | 確定事項 | 受入 |
|---|---|---|---|---|---|
| [issue-20261202-6fcfdc](../management/issues/issue-20261202-6fcfdc.md) | PPO の行動別メトリクスが負号付きのゼロを行動0のキーとして受け付ける | 326_ppo | [ppo_learner.cpp](../../src/algo/ppo/src/ppo_learner.cpp#L59) 59〜69 行 | D1・D2 | 1・2 |
| [issue-20261201-14fade](../management/issues/issue-20261201-14fade.md) | 確率0の行動を含むと PPO のエントロピー勾配が NaN になる | 321_agent_core・326_ppo | [distribution.cpp](../../src/core/base/src/distribution.cpp#L47) 47〜52 行 | D4・D6 | 4・5・8 |
| [issue-20261202-ac0073](../management/issues/issue-20261202-ac0073.md) | PPO の統計の鍵と値の対応が、別々の並びの順で決まる（要点） | 326_ppo | [ppo_learner.hpp](../../src/algo/ppo/src/ppo_learner.hpp#L30) 30〜44 行、[ppo_learner.cpp](../../src/algo/ppo/src/ppo_learner.cpp#L83) 83〜110 行 | D5・D6 | 6・7・8 |
| [issue-20261202-2c105c](../management/issues/issue-20261202-2c105c.md) | 設計230で CPU 上のキーだけを購読した場合の device 統計の扱いが分からない | 326_ppo | [230 §9.4](../design/230_ppo_agents.jp.md#94-購読と計算) 377〜382 行、[ppo_learner.cpp](../../src/algo/ppo/src/ppo_learner.cpp#L228) 228 行 | D3 | 3・9 |

## 10. 受入

テストは `out\test\Debug\anet-algo-ppo-test.exe` と core のテストの実行体で、Debug の build で走らせる。device を受けるテストは CPU と CUDA の両方で走らせる（CUDA が使えない環境では CUDA の分を飛ばす。今のテストと同じ）。

| 項 | 確かめること | 確かめ方 |
|---|---|---|
| 1 | 行動ごとの鍵の読み取りが §7.1 の表に従う | 鍵のテスト（`[ppo_learner]`）に足す。全部の鍵を購読した rollout の更新結果で、`action_prob_-0`・`action_prob_-00`・`action_freq_-0`・`action_prob_+0`・`action_prob_ 0` が値なし（`has_value()` が偽）。`action_prob_00` の値が `action_prob_0` の値と等しい。`action_prob_99999999999999999999` と `action_freq_99999999999999999999` が NaN。今ある 384 行の確かめ（`action_prob_` ほか 5 つが値なし、`action_prob_2` が NaN）も通る |
| 2 | 符号の付いた鍵の購読は統計を有効にしない | 購読を `action_prob_-0` 1 つだけにして rollout を 1 つ更新し、`loss_total` と `action_prob_0` が NaN。購読を `action_prob_00` 1 つだけにすると、`loss_total` と `action_prob_0` が有限 |
| 3 | CPU の鍵だけの購読は統計を作らない | 購読を CPU の 5 つの鍵だけにして rollout を 1 つ更新し、`loss_total`・`explained_variance`・`action_prob_0` が NaN、5 つの鍵の値が有限 |
| 4 | 確率 0 の成分があっても勾配が有限で、その成分の勾配が 0 | `[distribution]` に足す。logits `[[0, 0, −∞]]` と `[[0, −200, 0]]`（float32 で 2 番目の確率が 0 に丸まる）のそれぞれで、`requires_grad` の logits から作った分布の `ComputeEntropy().sum() + ComputeLogProb(行動 0).sum()` を backward し、logits の勾配の全成分が有限、確率 0 の成分の勾配が 0（`== 0`）。あわせて logits `[[0, −90]]`（2 番目の確率は約 8.2e−40 で、float32 の非正規化数。0 に丸める環境では 0）で、値と勾配の全成分が有限。CPU と CUDA の両方。今の実装では NaN が出て落ちることを、足す前に確かめる |
| 5 | どの成分の確率も float32 の最小の正規化数以上の入力では、値と勾配が今の式と bit まで一致する | `[distribution]` に足す。seed を固定した標準正規の logits `[64, 6]` と、今のテストの `[[0.1, −0.2, 0.3]]` で、`ComputeEntropy()` の値が、テストの中で書いた参照の式 `−xlogy(p, p).sum(1)`（p は分布の `GetProbs()` と同じ作り方）と `torch::equal` で一致する。同じ入力で、`ComputeEntropy().sum()` を backward した logits の勾配と、参照の式を backward した勾配が `torch::equal` で一致する。CPU と CUDA の両方 |
| 6 | 統計の鍵の名前と置き場の対応が、名前で決まる | `[ppo_learner]` に足す。値が置き場ごとに違う統計（device の値は置き場の通し番号、CPU の値は 5 つとも違う数）を持つ更新結果を作り、ミニバッチ・rollout・CPU の全部の鍵（18・15・5）について、`GetScalar` が、テストの中に書いた鍵と列挙の値の対（例: `value_mean` と `kValueMean`）から求めた置き場の値を返す。テストの対は、製品の定義から作らずに書く。行動ごとの鍵（行動数 2 で 0・1）も同じに確かめる |
| 7 | 並びの順に頼る対応が残らない | (a) 実装のあとに、一時的な変更で、rollout の列挙の `kValueMean` と `kValueStd` の並びを入れ替えて build し、`[ppo]` が全部通ることを確かめて戻す。(b) 同じく一時的な変更で、製品の定義の `value_mean` の対を `kValueStd` にすると、受入 6 が落ちることを確かめて戻す。(c) `git grep -n "並びは .* と同じにする" -- src/algo/ppo` が 0 件 |
| 8 | 読み戻しと同期の回数が変わらない | (a) `src/algo/ppo/src/ppo_learner.cpp`・`ppo_learner.hpp`・`src/core/base/src/distribution.cpp` のそれぞれを、下の「受入 8 の検索」で引いた件数（`grep -c -E`）が、実装の前と同じである。起票の時点（HEAD 2a453b6e）では順に 3・0・0 件で、ppo_learner.cpp の 3 件は、統計の読み戻し、打ち切りの bootstrap の有無、KL で止める判定の行である。(b) `RolloutStatistics::GetDeviceValuesOnHost` と `ReadBackDeviceValues` の本文が、実装の前と同じである（`git diff` で、2 つの関数の本文の行に変更が無い。関数の位置を動かしただけなら、本文の行の並びが同じであることを見る）。(c) 統計を作る `std::make_shared<UpdateResult::RolloutStatistics>` が ppo_learner.cpp に 1 か所だけで、`Learner::UpdateFromRollout` の中の、epoch とミニバッチのループの外にある（HEAD の 454 行と同じ。rollout につき 1 つ作り、1 回だけ読み戻す） |
| 9 | 設計文書が §7 と合う | 設計 230 の `### 9.3` から `### 9.4` の見出しの前までに「符号」の語と「先頭」の語があり、符号・空白を含む鍵が値なし、`0` から始まる数字の並びが番号になると書いてある。`### 9.4` から `### 9.5` の見出しの前までに、CPU の 5 つの鍵の名前が全部あり、§7.2 の 2 つの行（統計を有効にする鍵が 1 つも無いときと、1 つ以上あるとき）と、CPU の 5 つの鍵だけの購読が前者に入ることが書いてある。`### 9.2` の表で CPU の 5 つの鍵の行に印か注記がある。設計 115 の `### 2.1` の節に、正規表現 `確率が?\s?0` に当たる語と「勾配」を同じ行に含む行があり（`grep -P` で引く。直す前の節では 0 件）、確率 0 の成分の勾配が 0 で有限と書いてある |
| 10 | 既存のテストが通る | `[ppo]` と `[distribution]` が CPU・CUDA で全部通る。hidden の `[ppo_shipped_cartpole]` も通る |

受入 8 の検索（拡張正規表現、`grep -E`）:

```text
\.cpu\(|\.item|kCPU
```

## 11. 用語

新しい語は無い。「鍵」は設計 230 §9 の語（メトリクスの source key）のまま使う。

## 12. 選ばなかった形（材料）

| 形 | 選ばなかった理由 |
|---|---|
| 符号付きの整数として読み、`-` で始まる鍵だけを別に除く | 判定が「符号付きの整数」のままで、`+0` や空白の扱いが変換の関数しだいになる。D1 は文字の種類で決め、変換と範囲を分ける |
| 範囲を超える数字の並びを値なしにする（今の働き） | P1 は数字の並びを番号とし、行動数以上を NaN とする。範囲を超えるかで扱いを変える理由が無い |
| 設計 230 §9.4 に合わせて、CPU の鍵の購読でも統計を計算する | 要らない device の計算と読み戻しが増える。課題 2c105c の方針は文書を実装に合わせる |
| entropy を PyTorch の形（log 確率を最小値で抑えて確率と掛ける）にする | 確率 0 の成分の勾配は有限になるが、値が `xlogy(p, p)` と丸めの桁で違い、PPO の Run の結果が今と変わる。同じ seed の比べに Run が要る。D4 の形は、確率が float32 の最小の正規化数より小さい成分の扱いだけを変え、どの成分の確率も最小の正規化数以上の入力では今と同じ値と勾配を返す |
| 確率 0 の成分を `where` で選んで 0 にする | 選ばれなかった側の勾配の計算で 0/0 が残り、NaN が伝わる |
| 統計の鍵の名前と置き場の対を、マクロで列挙と名前の両方へ展開する | 対を 1 か所に置く点は同じだが、読みにくい。D5 は形を実装計画に任せる（クラス一覧の責務の範囲） |

## 13. グリルの材料

- 開発者の発言（2026-12-13）: 「案１と案２をそれぞれRFD化したい。調整要素ないならグリル無しの推奨内容で生成してレビューまで実施。」
- AI の確かめ: 4 件の論点のうち、D1〜D3・D5 は設計 230 と課題の方針から導ける事項（論点の仕分けの ②）、D4 の「今の式と bit まで一致させる」と D6 は細部の推奨の既定で、ゴール・優先度・許容する不利益を開発者に選んでもらう論点（③）は無かった。細部は、開発者の指示を「推奨案で埋める」として扱った。
- AI の案（決定ではない）: 範囲外にした 04e3b4（rollout の末尾の 2 回の forward）は、同じ PPO の Learner の中の課題で、ここに入れると乱数列と状態への影響の確かめが加わるので外した。
