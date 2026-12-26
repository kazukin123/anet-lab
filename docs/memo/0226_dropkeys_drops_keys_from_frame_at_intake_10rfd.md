# RFD0226: DropKeys で外す観測キーを、経験の受入れで Frame から外し、Replay に積まない

> 2026-12-15 起票。課題 1 件を題材にグリルを行った。決め方の内訳は §4 の前文にある。起草で分かった、Frame から外すキーを Perception の側で読む部品の設定の扱いは、自己点検のあとに聞いて D19 にした。
> 起点: 2026-12-15 の会話。開発者が課題 [issue-20261215-bd43a1](../management/issues/issue-20261215-bd43a1.md) を起票させ、続けてその課題を題材にした RFD のグリルを指示した。
> 課題: 1 件（§9 の対応表）。性能改善で、Forwarder の契約（Frame は Env の観測と同じキーを持つ）を変える。

## 1. 目的と問題

### 1.1 問題

Env が、ほかの Agent が読むための大きな観測キーを出すことがある。2 人対戦で手番の Agent ごとに lane の行を振り分ける構成では、子の Agent は同じ Env の spec を受けるので、DefaultDQN もそのキーを受け取る（課題の背景）。

- **DropKeys で外しても、Replay は減らない**。`DropKeys` は、経験の受入れ（`FrameWithStatsUpdate`）ではキーを通し、束から Perception を作る依頼でだけ落とす（P1）。Replay は受入れの出力（Frame）を積むので、Network が読まないキーも積む。1 行 8,192 バイトのキーを 262,144 件積むと、そのキーだけで約 2.1 GB になる（計算。測っていない）。
- **読まないキーも device へ運ぶ**。Actor は Env の観測を丸ごと device へ移してから履歴に積む（P4）。Learner は、CPU に置いた Replay から取り出した束を device へ移す（P15、[dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp) の 1936 行）。
- **DefaultDQN は、Frame が Env の観測と同じ spec であることを前提に組む**（P2・P3）。受入れでキーを落とす部品は、構築で止まる（P2）。

### 1.2 ゴール

- G1: `DropKeys` で外すキーを Frame から外し、Replay（上位エピソードの Replay を含む）に積まない。
- G2: 外すキーを、Actor の観測と Sample の束として device へ送らない。
- G3: 受入れの出力に Env の観測の全キーが残る構成は、変更の前後で同じ結果になる。今構築できる構成は、どれも受入れの出力が Env の観測と同じキーを持つ（P2）。変更のあと、登録された 6 つの種類のうち受入れでキーを落とすのは `DropKeys` だけなので（D1・A3）、6 つの種類で組む構成では、`DropKeys` を書かない構成がこれに当たる。出荷の設定には `DropKeys` が無い（P25）。`DropKeys` のほかの部品（テストで登録する部品など）が受入れでキーを落とす構成は、今は構築で止まり（P2）、変更のあとは D3 の検査を通れば動く。これは新しく許す構成で、前後で比べる結果を持たない。
- G4: 題材の課題 bd43a1 がすべて片付く。

### 1.3 非ゴール（退けた案と、本当の制約か）

- **NG1: Rainbow を扱わない**。本当の制約ではない。Rainbow は Forwarder の並びを持たず（P8・P26）、`DropKeys` を書けない。作る条件: Rainbow で観測キーを外す需要が出たとき。
- **NG2: キーを外す場所は Agent の設定（`DropKeys`）だけにする**。Env の側、lane を振り分ける側、Network が bind しないキーを自動で外す形は作らない。本当の制約ではない。課題の対応方針で比べて退けた（§10 の 2）。
- **NG3: RND の入力と、評価 Runner の強制の検査は変えない**。本当の制約ではない。どちらも Replay ではなく Env の観測を読む（P6・P13）ので、G1・G2 に効かない。RND の入力からキーを外すのは、RND の設定という別の関心である。作る条件: RND の入力から大きなキーを外す需要が出たとき。RND の入力に Q の側と同じ加工（キーを落とすなど）を当てる話は、課題 [issue-20261122-ba42c9](../management/issues/issue-20261122-ba42c9.md) が持つ。
- **NG4: 正規化の式と統計の持ち方、重ねる履歴の持ち方を変えない**。本当の制約ではない。ゴールに要らない（[RFD0200](0200_forwarder_public_interface_rework_10rfd.md) の NG1 のうち、キーを落とす動きのほかの部分）。

### 1.4 機構とゴールの対応

| 足すもの・変えるもの | ゴールへの寄与 |
|---|---|
| `DropKeys` が経験の受入れでもキーを落とす（D1・D10） | 外すキーが Frame に入らない（G1） |
| Frame の spec を、Env の観測の spec のうち受入れの出力に残るキーの行にし、Replay と 3 つの Perception をそれで作る（D2〜D4） | Replay の置き場がそのキーを持たない。Sample の束にも入らない（G1・G2） |
| Actor・可視化・行ごとのフラグの経路で、観測を Frame のキーで絞る（D5〜D9） | Actor が外すキーを device へ送らず、どの経路の Frame もそろう（G1・G2） |
| 受入れの出力に Env の観測の全キーが残る構成（6 つの種類で組むなら `DropKeys` を書かない構成）で、Frame の spec が Env の観測の spec と同じになる（D2・D12） | 結果が前後で同じ（G3） |

### 1.5 成功の測り方

- §8 のビルド・テストの受入を満たす。Replay の置き場が外すキーを持たないこと（A5）と、Actor と可視化が外すキーを device へ送らないこと（A6・A7）を、テストで確かめる。
- `DropKeys` を書かない出荷の 4 環境で、変更の前後の scalar と trace の全レコードが一致する（A10）。
- メモリの量と速さは測らない。Replay が持たないキーの分だけ減ることは、置き場の spec から決まる（A5）。速さへの効き目は課題でも測っておらず、本書の決定はどれもそれに依らない。

## 2. 前提

P1〜P15 は、グリルの最初に示した共通の前提で、説明が要る番号は挙がらなかった。P16〜P20 は 1 問目（Q1）に添えた前提、P21 は範囲の確かめのあとに足した前提、P22〜P28 は起草で足した前提である。

| 番号 | 種類 | 内容 | 出典 | 確かめ |
|---|---|---|---|---|
| P1 | 既存部品の働き | `DropKeys` は、経験の受入れ（`FrameWithStatsUpdate`）ではキーを通し、束から Perception を作る依頼（`PerceptionFromSeries`）でだけ落とす。指定したキーが入力に無いときと、キーが 1 つも残らないときに止める | [forwarder.cpp](../../src/core/base/src/forwarder.cpp) の 1115〜1150 行（分岐は 1122 行）、[設計 135](../design/135_forwarder_and_perception.jp.md) の 4.1（87 行） | 済み |
| P2 | 事実 | DefaultDQN は、Frame が Env の観測と同じ spec であることを前提に組み、確かめる。受入れの出力をキー・形・dtype で照合し、Replay と Sample 用の Perception を Env の観測の spec で作って照合し、Actor の履歴を Env の観測の spec で作る | [default_dqn_agent.cpp](../../src/algo/dqn/src/default_dqn_agent.cpp) の 599・608〜610 行、[dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp) の 1014〜1015・1085〜1086・1137〜1139 行、[dqn_actor.cpp](../../src/algo/dqn/src/dqn_actor.cpp) の 1624 行 | 済み |
| P3 | 事実 | 同じ前提に立つ所がほかにもある。上位エピソードの Replay、Actor が最初の frame で spec と照らす検査、行動選択と可視化の Perception を Env の観測の spec で作ること | [dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp) の 1096 行、[dqn_actor.cpp](../../src/algo/dqn/src/dqn_actor.cpp) の 1774 行、[default_dqn_agent.cpp](../../src/algo/dqn/src/default_dqn_agent.cpp) の 612・975 行 | 済み |
| P4 | 事実 | Actor は Env の観測を丸ごと device へ移してから履歴に積み、Frame のキーで取り出す。Env の観測に余分なキーがあると、最初の frame の照合で止まる | [dqn_actor.cpp](../../src/algo/dqn/src/dqn_actor.cpp) の 1756・1774・1780〜1784 行 | 済み |
| P5 | 事実 | 可視化は、呼び出し側が渡す観測を device へ移して開始の束を作り（`MakeStartSeries`）、可視化用の Perception にかける | [default_dqn_agent.cpp](../../src/algo/dqn/src/default_dqn_agent.cpp) の 886〜895 行 | 済み |
| P6 | 事実 | RND は、受入れを通す前の経験を読み、Replay は読まない | [default_dqn_agent.cpp](../../src/algo/dqn/src/default_dqn_agent.cpp) の 1195〜1199 行、[RFD0222](0222_dqn_action_mask_10rfd.md) の D26（227 行） | 済み |
| P7 | 事実 | 行ごとのフラグ（`BatchState::active`）があるときは、受入れを有効な行に通して統計だけを更新し、Replay には加工しない元の経験を渡す | [default_dqn_agent.cpp](../../src/algo/dqn/src/default_dqn_agent.cpp) の 1209〜1216 行 | 済み |
| P8 | 事実 | Forwarder の並び（`ForwarderBuilder`）を作るのは DefaultDQN だけである。テストを除く src で使う所は default_dqn_agent.cpp と dqn_learner.cpp だけ | `git grep 'ForwarderBuilder\|BuildForwarder('` を src のテスト以外にかけた結果（2026-12-15） | 済み |
| P9 | 用語 | 用語集の Frame は「ReplayBuffer に保存する、観測側の 1 step 分で、Observation に Agent が足した情報を合わせた `TensorDict`」。キーを落とすと定義が変わる | [CONTEXT.md](../../CONTEXT.md) の 675 行 | 済み |
| P10 | 過去の判断 | [RFD0161](0161_observation_pipeline_10rfd.md) の D29: `DropKeys` は Frame には残し、落とすのは Perception の側だけ。理由は「汎用の部品の最初の 1 つ。黙って何もしない設定を作らない」 | [RFD0161](0161_observation_pipeline_10rfd.md) の 333 行 | 済み |
| P11 | 過去の判断 | RFD0161 の D6 と [ADR 0084](../adr/0084-forwarder-is-common-interface-and-chain-serves-requests-named-by-input-and-product.md): 共通の口は順方向だけで、ReplayBuffer には加工前の Frame を入れる。保存する形を加工する要求が出たら逆方向の口を足す（先送り） | [RFD0161](0161_observation_pipeline_10rfd.md) の 294 行、[ADR 0084](../adr/0084-forwarder-is-common-interface-and-chain-serves-requests-named-by-input-and-product.md) の 15 行 | 済み |
| P12 | 過去の判断 | [RFD0200](0200_forwarder_public_interface_rework_10rfd.md) の NG1: キーを落とす動きを変えるのは別の RFD（範囲の線）。同じ RFD の D21: 行動選択・Sample・可視化の 3 つの Perception の出力の spec が同じことを、構築のうちに確かめる | [RFD0200](0200_forwarder_public_interface_rework_10rfd.md) の 71・182 行 | 済み |
| P13 | 過去の判断 | RFD0222 の D23・D24: 評価 Runner の強制の検査は Env の観測を読む。mask の検査は、mask が Perception に残るときだけ当てる | [RFD0222](0222_dqn_action_mask_10rfd.md) の 224・225 行 | 済み |
| P14 | 既存部品の働き | 正規化（`Normalize`）の統計は、受入れに届く `Unscaled` の float のキーについて作る。今は、`DropKeys` で後から落とすキーにも統計を持つ | [RFD0200](0200_forwarder_public_interface_rework_10rfd.md) の D28（194 行）、[設計 135](../design/135_forwarder_and_perception.jp.md) の 7.2（178 行） | 済み |
| P15 | 事実 | `DropKeys` を書いた設定は apps・data・docs/experiments に 0 件で、使うのはテストと文書だけ。Replay は CPU に置く | `git grep -i 'dropkeys\|drop_keys'` の結果（2026-12-15）、[dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp) の 1086 行 | 済み |
| P16 | 事実 | 今も、Actor の履歴は Env の生の観測を積み、Replay は受入れの出力（行ごとのフラグがあれば元の経験）を積む。どちらも「受入れの出力は観測と同じ中身」（RFD0161 の D31）に頼っている | [dqn_actor.cpp](../../src/algo/dqn/src/dqn_actor.cpp) の 1756・1780 行、[default_dqn_agent.cpp](../../src/algo/dqn/src/default_dqn_agent.cpp) の 1209〜1216 行、[RFD0161](0161_observation_pipeline_10rfd.md) の 335 行 | 対象外 |
| P17 | 過去の判断 | 依頼の種類は RL の側が名前で定義し、汎用の層はその中身を解釈しない | [ADR 0094](../adr/0094-forwarders-are-built-per-request-and-builders-are-not-forwarders.md) | 対象外 |
| P18 | 過去の判断 | 情報が要るときは、作る側ではなく、出来た Forwarder に聞く | [ADR 0107](../adr/0107-series-ranges-are-declared-by-forwarder-parts-and-answered-by-the-built-forwarder.md) の Considered Options | 対象外 |
| P19 | 既存部品の働き | 今の部品は、受入れでない依頼を Perception として扱う。たとえば正規化は、受入れでなければ値を正規化する。依頼の種類を足すと、部品ごとに分岐が要る | [forwarder.cpp](../../src/core/base/src/forwarder.cpp) の 816・852〜874 行 | 対象外 |
| P20 | 過去の判断 | 出力の spec の確かめは、Forwarder の仕組みではなく、使う側の DefaultDQN が行う | [ADR 0096](../adr/0096-stack-axis-and-chain-validity-are-ensured-by-the-caller-not-the-forwarder-mechanism.md) | 対象外 |
| P21 | 既存部品の働き | `SetSpec` は、受入れでも spec の `scale`・範囲・ラベルの宣言を変えうる（当てる依頼を絞らない既定のとき） | [forwarder.cpp](../../src/core/base/src/forwarder.cpp) の 1001〜1050 行、[設計 135](../design/135_forwarder_and_perception.jp.md) の 88・158 行 | 済み |
| P22 | 既存部品の働き | 範囲は、部品の並びの位置によらず、Frame の 1 行分の spec から答える。Series は Frame に無い列を求めると「requests unknown column」で止まる。`FrameStack` は `keys.listed.names` に Frame に無いキーがあると止まる。`SetSpec` は、当てる依頼では入力に無いキーを指すと止まり、当てない依頼（`forward_kinds` に挙げない依頼）ではキーを調べずに通す | [forwarder.cpp](../../src/core/base/src/forwarder.cpp) の 487〜499・628〜632・750〜752・1005〜1014 行 | 対象外 |
| P23 | 既存部品の働き | Actor の最初の frame の照合は、device へ移した観測のキー・形・dtype を、Actor が受けた spec（今は Env の観測の spec）と照らす。キーの数が違えば「Actor frame has n keys; expected m.」で止まる | [dqn_actor.cpp](../../src/algo/dqn/src/dqn_actor.cpp) の 1756〜1775 行、[tensor_store.cpp](../../src/core/base/src/tensor_store.cpp) の 361〜366 行 | 対象外 |
| P24 | 既存部品の働き | DefaultDQN は Replay の観測の列を `GetTensorVector("replaybuffer.storage.state.<キー>")`（次の観測は `replaybuffer.storage.next_state.<キー>`）で返す。有効な抽出位置が無ければ空の並びを返す。あれば、Replay の置き場に無いキーを頼むと「ReplayBuffer observation storage key '<キー>' was not found.」で止まる | [default_dqn_agent.cpp](../../src/algo/dqn/src/default_dqn_agent.cpp) の 933〜936 行、[dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp) の 882〜887 行、[rl.hpp](../../src/core/base/include/anet/rl.hpp) の 1077〜1082 行、[replay_buffer_impl.cpp](../../src/core/base/src/replay_buffer_impl.cpp) の 605〜609・2318〜2327 行 | 対象外 |
| P25 | 事実 | 出荷の設定の Perception の並びは `stack > norm`（既定）と `stack > prev > norm`（LunarLander の A1、Atari の `run.@prev_action`）で、`SetSpec` も `DropKeys` も書かない | [agent.txt](../../apps/runner/config/agent.txt) の 184〜204 行、[LunarLander.txt](../../apps/runner/config/LunarLander.txt) の 375〜377 行、[Atari.txt](../../apps/runner/config/Atari.txt) の 732〜733 行 | 対象外 |
| P26 | 事実 | Rainbow は Learner に Perception の設定を渡さず、Learner は Env の観測の spec で Replay を作る。Rainbow の Actor は Perception を持たない | [rainbow_agent.cpp](../../src/algo/dqn/src/rainbow_agent.cpp) の 76〜78・124〜125 行、[dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp) の 1012・1085〜1086 行 | 対象外 |
| P27 | 既存部品の働き | 今、`SetSpec` を受入れだけに当てて `Unscaled` のキーを `Scaled` にし、後ろに running の `Normalize` を置くと、受入れはそのキーの統計を作らない。Env の観測の spec で作る Perception の構築は「Normalize key='<キー>' has no running statistics」で止まる | [forwarder.cpp](../../src/core/base/src/forwarder.cpp) の 816〜829・889〜893 行、[default_dqn_agent.cpp](../../src/algo/dqn/src/default_dqn_agent.cpp) の 608〜612 行 | 対象外 |
| P28 | 既存部品の働き | 上位エピソード記憶を混ぜるとき、通常と記憶用の Replay の Sample の spec が同じかを確かめ、違えば「Mixed replay part=n incompatible observation spec」で止まる | [replay_buffer_impl.cpp](../../src/core/base/src/replay_buffer_impl.cpp) の 2953〜2956 行、[dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp) の 1096〜1130 行 | 対象外 |

## 3. 現状（2026-12-15 に確かめた）

行番号は `3815e770` の作業ツリーのものである（§2 が挙げる src と apps のファイルに、未コミットの変更は無い）。

- **DropKeys**: 受入れではキーを通し、Perception を作る依頼で落とす。知らないキーと、全部を落とす指定は、Perception を作るときに止める（P1）。
- **Frame の spec**: DefaultDQN は Env の観測の spec をそのまま Frame の spec とし、受入れの出力のキー・形・dtype が同じかを確かめる（P2）。受入れでキーを落とす部品は、ここで「FrameWithStatsUpdate output has n keys」で止まる（[dqn_concrete_test.cpp](../../src/algo/dqn/src/dqn_concrete_test.cpp) の 1111〜1181 行）。
- **Replay**: 通常と上位エピソードの Replay を、Env の観測の spec で作る（P2・P3）。DefaultDQN が Learner に渡すのは、並びと、可視化の出力 spec だけである（[dqn_learner.hpp](../../src/algo/dqn/src/dqn_learner.hpp) の 459〜462 行）。
- **Actor**: Env の観測を device へ移し、最初の frame で Env の観測の spec と照らしてから履歴に積む（P4・P23）。Actor を組む関数は、Env の観測の spec を Actor の spec として渡す（[dqn_assembler.cpp](../../src/algo/dqn/src/dqn_assembler.cpp) の 392〜397 行）。
- **行ごとのフラグがある経験**: 受入れを有効な行に通して統計だけを更新し、Replay には元の経験を渡す（P7）。
- **可視化**: 渡された観測を device へ移して束にする（P5）。
- **mask**: Perception に mask が無ければ、DQN の合法手の検査を当てない。RND と評価 Runner は Env の観測を読む（P6・P13）。

## 4. 確定事項

「決め方」の列は、範囲（範囲の確かめで示し、合意を得た）、問い（1 問ずつ聞いた。自己点検のあとに残る未決として聞いたものを含む）、一覧（聞かずに示し、番号が挙がらなかった）、細部（細部の一覧。推奨の既定で埋める、と開発者が答えた）、起草（決定から導いて AI が書いた）のどれかである。

| 番号 | 決定 | 理由と依存 | 決め方 |
|---|---|---|---|
| D1 | `DropKeys` は、経験の受入れ（`FrameWithStatsUpdate`）でも指定したキーを落とす。落としたキーは Frame に入らず、Replay に積まない | G1。RFD0161 の D29（Frame に残す）を開き直す（§6.7）。開き直す条件は「前提が変わった」で、Env がほかの Agent 用の大きなキーを出す構成が生まれた（課題の背景）。D29 の理由（黙って何もしない設定を作らない）は、D10 の検査で保つ。P1・P10 | 範囲 |
| D2 | Frame の spec は、Env の観測の spec のうち、受入れの Forwarder の出力に残るキーの行だけを取ったものにする。受入れの出力の spec そのものは使わない | G1・G3。`SetSpec` は受入れでも `scale` などの宣言を変えうる（P21）ので、受入れの出力の spec を使うと、Perception の正規化が変わる構成がある（P27）。受入れの出力に Env の観測の全キーが残る構成（G3）では、Env の観測の spec と同じになる。P2・P3 | 範囲・一覧 |
| D3 | 構築のときに、受入れの出力について、キーが 1 つ以上あること、キーが Env の観測のキーの一部であること、残るキーの形と dtype が Env の観測と同じであることを確かめる。外れれば止め、キーに由来するときは文にキーの名前を入れる | 今の照合（受入れの出力と Env の観測の spec が、キー・形・dtype で同じ。P2）を、キーを減らすことだけ許す形に緩める。確かめるのは使う側（P20） | 一覧 |
| D4 | Replay（上位エピソードの Replay を含む）と、Sample・行動選択・可視化の Perception を、Frame の spec で作る。Learner は、Frame の spec を DefaultDQN から受ける。Learner に Perception の設定を渡さない Rainbow は、今のまま Env の観測の spec で作る | G1・G2。P2・P3・P26 | 範囲 |
| D5 | Env の観測から Frame を作るのは、DefaultDQN が、作った受入れの Forwarder の出力の spec のキーで観測を絞ることで行う（Q1 の B）。依頼の種類（Forward の種類）は足さない。変えるときの条件: 受入れで値を変える部品が要るようになったら、統計を更新せずに Frame を作る依頼の種類を足す形（§10 の 3 の案 A）を見直す | 開発者の選択（推奨は B）。直すのは DefaultDQN だけで、部品と公開ヘッダを変えない（P17・P19）。出来た Forwarder に聞く（P18）。受入れの出力は観測と同じ値という前提には、今も Actor と Replay が頼っている（P16）ので、D16 でその決まりを確かめる | 問い |
| D6 | Actor は、受け取った観測から Frame のキーだけを取り出してから device へ送り、履歴に積む | G2。今は丸ごと送る（P4）。Perception を持たない Actor（Rainbow）は、今のまま絞らない（NG1） | 範囲・一覧 |
| D7 | Actor の最初の frame の照合は、絞る前の観測について、Env の観測の spec と照らす（キー・形・dtype）。文は今のまま「Actor frame」で始める | G3。絞ったあとに照らすと、Env に無いキーが混ざった観測が黙って通る。今の照合の強さを保つ（P23） | 起草 |
| D8 | 行ごとのフラグがある経験では、Replay に渡す経験の観測（今と次）からも Frame のキーだけを取り出す。統計は今のまま有効な行だけで更新する | G1。今は Replay に元の経験を渡す（P7） | 範囲 |
| D9 | 可視化は、渡された観測から Frame のキーだけを取り出してから device へ送り、束にする | G1・G2。3 つの Perception の入力をそろえる（P5・P12） | 範囲 |
| D10 | `DropKeys` の検査: 指定したキーが入力に無いときに止める検査は、受入れの Forwarder を作るときに行う。キーが 1 つも残らないときに止める検査は、どの依頼でも行う。Perception を作る依頼では、入力にあるキーだけを落とし、無いキーには何もしない（止めない） | D1 の帰結。Perception を作る依頼の入力（Frame から作った束）には、落としたキーがもう無い。D29 の理由は、受入れでの検査で保つ。DefaultDQN は受入れを先に作る（default_dqn_agent.cpp の 608 行） | 範囲・一覧・細部 |
| D11 | 正規化は、並べたとおりに働く。`DropKeys` より後ろの正規化は、落としたキーの統計を持たない。前に置いた正規化は統計を持ち続ける（Perception では使わない）。並び方に決まりは足さない | P14。並びは決まりを持たない（ADR 0096） | 一覧 |
| D12 | 設定の移行は無い。受入れの出力に Env の観測の全キーが残る構成（G3。出荷の設定には `DropKeys` が無く、どれもこれに当たる）では、Frame も統計も今と同じである | P15・P25 | 一覧 |
| D13 | mask だけを `DropKeys` で外す構成（RFD0222）の動きは変わらない。合法手の検査は Perception に mask が無ければ行わず、方策と Learner は Perception から mask を読み、RND と評価 Runner は Env の観測を読む。Replay には mask も積まなくなる。外すキーを Perception の側で読む部品がある構成は D19 による | dqn_actor.cpp の 1739 行、default_dqn_agent.cpp の 1168 行、RFD0222 の D22・D24、P6・P13 | 一覧 |
| D14 | 受入の確かめは、観測の加工を変えるときの条件に従う。`DropKeys` のある構成とない構成で、Frame と Perception と Replay の中身をテストで確かめ、`DropKeys` を書かない出荷の 4 環境で、同じ seed・決定的な backend の前後の Run の scalar と trace を照らす | [wiki 314 の変えるときの条件](../wiki/concepts/framework/314_tensor.md)（118 行）、RFD0161 の D34・D35 | 一覧 |
| D15 | Frame のキーが Env の観測より少ないとき、構築で INFO を 1 行出す。形は `DefaultDQN: Frame excludes observation keys=["opponent_board"] bytes_per_row=8192` とし、キーは名前の順の JSON の並び、`bytes_per_row` は外すキーの、Env の観測の spec の 1 行分のバイト数の和である。外すキーが無ければ出さない | 外すキーと減る量を、Run のログから読めるようにする | 細部 |
| D16 | 「受入れはキーを落とすだけで、値を変えない」決まりは、構築で spec を（D3）、組み込みの部品の値をテストで（A3）確かめる。毎 step の実行時には確かめない | D5 が頼る決まり（P16）。実行時に確かめると毎 step 比べる処理が増え、組み込みの部品はテストで足りる | 細部 |
| D17 | テスト・設計文書・用語集・ADR を書き換える（§7.4） | G4。P9・P10・P11 | 範囲 |
| D18 | 判断を [ADR 0110](../adr/0110-dropkeys-removes-keys-from-the-stored-frame-and-defaultdqn-narrows-observations-by-intake-output-keys.md) に記録し、ADR 0084 に注記を足す | 3 つの条件がそろう。Frame の契約を変え、戻すには Replay の形を戻すことになる。RND が Env の観測の全部を読むのに Replay が一部しか持たないことは、文脈なしでは驚く。依頼の種類を足す案（A）と比べて選んだ | 起草 |
| D19 | 外すキーを、Perception を作る依頼で読む部品の設定（`Series` の `input_key`、`FrameStack` の `keys.listed.names`、`DropKeys` より前に置き、Perception を作る依頼にも当てる `SetSpec` の `keys`）は、Perception の構築で止める。止めるのは今の各部品の検査で、文にキーが入る（P22）。外すキーの履歴だけを別の名前で残す構成は書けなくなる。`DropKeys` にモードは足さない。変えるときの条件: 外すキーの履歴だけを残す構成が要るようになったら、`DropKeys` に「Frame に残して Perception だけで落とす」モードを足す形を見直す | 開発者の選択（推奨は止める形）。D1 の帰結で、Frame にキーが無いので部品が読めない。使う設定は無い（P15・P25）。部品が知らないキーを黙って飛ばす形は、RFD0161 の D29 の理由（黙って何もしない設定を作らない）に反する | 問い |

細部の 3 件（D10 の Perception の側の動き、D15、D16）は、開発者が「推奨で埋める」と答えた。D16 の「組み込みの部品」は、細部の一覧で「部品 5 つ」と書いたが、登録されている種類は 6 つ（`FrameStack`・`PrevAction`・`Series`・`Normalize`・`DropKeys`・`SetSpec`。工場は 5 つで、`PrevAction` と `Series` が同じ工場を使う。forwarder.cpp の 1182〜1187 行）なので、A3 は 6 つの種類を確かめる。

## 5. 未決表

未決は無い。起草で分かった論点（外すキーを Perception の側で読む部品の設定）は、自己点検のあとに聞いて D19 にした。

## 6. 仕様

### 6.1 DropKeys（D1・D10）

依頼の種類で表を選び、上の行から順に当て、最初に当たった行で扱う。`keys` の型と、空の並びを止める検査は、今のまま設定を読むときに行う（変えない）。

経験の受入れ（`FrameWithStatsUpdate`）:

| 条件 | 扱い | 今 |
|---|---|---|
| `keys` に、入力に無いキーがある | 構築で止める。文は今の「Unknown key '<キー>' in <設定キー>; available keys=[…].」で、`keys` の並びで最初の無いキーを挙げる | 通す |
| `keys` を落とすと、キーが 1 つも残らない | 構築で止める。文は今の「Invalid <設定キー>=[…]; expected at least one output key to remain.」 | 通す |
| それ以外 | `keys` を落とす。残るキーの値は入力と同じ Tensor | 通す |

Perception を作る依頼（`PerceptionFromSeries`）:

| 条件 | 扱い | 今 |
|---|---|---|
| `keys` のうち入力にあるキーを落とすと、キーが 1 つも残らない | 構築で止める。文は上と同じ | 同じ（入力に無いキーがあれば、その前に止める） |
| それ以外 | `keys` のうち入力にあるキーを落とし、入力に無いキーには何もしない | 入力に無いキーがあれば止める |

設定の例（外すキーを Replay にも積まない）:

```text
DefaultDQNAgent.perception.structure = drop > stack > norm
DefaultDQNAgent.perception.block.[drop].type = DropKeys
DefaultDQNAgent.perception.block.[drop].keys = opponent_board
```

`DropKeys` を並びのどこに置いても、受入れの出力からキーが消える。前に置いた部品は受入れでそのキーを見る（D11）。Perception を作る依頼で外すキーを読む部品の設定は、Perception の構築で止まる（D19）。

### 6.2 Frame の spec と構築の確かめ（D2・D3・D15）

DefaultDQN の構築は、次の順に進む。

1. 受入れの Forwarder を Env の観測の spec で作る（今と同じ）。
2. 受入れの出力の spec を、Env の観測の spec と照らす。次を上から順に当て、最初に当たったもので止める（D3）。キーが 1 つも無い。Env に無いキーがある（文にキーを入れる）。残るキーの形か dtype が違う（文にキーを入れる）。
3. Frame の spec を、Env の観測の spec から、受入れの出力に残るキーの行だけを取って作る（D2）。
4. Frame のキーが Env の観測より少なければ、INFO を 1 行出す（D15）。
5. 可視化と、試作の行動選択の Perception を、Frame の spec で作り、今と同じく照合する。Learner に Frame の spec を渡す（D4）。

受入れの出力に Env の観測の全キーが残る構成（G3）では、3 の Frame の spec は Env の観測の spec と同じで、5 は今と同じ spec で作る。

### 6.3 観測を Frame のキーで絞る所（D5〜D9）

絞るのは、Frame のキーを取り出すことで、値は変えない。

| 経路 | 今 | 変えたあと |
|---|---|---|
| Actor の行動選択 | 観測を丸ごと device へ移し、最初の frame で Env の観測の spec と照らし、履歴に積む | 最初の frame で、絞る前の観測を Env の観測の spec と照らす（D7）。Frame のキーを取り出してから device へ移し、履歴に積む（D6） |
| 経験の受入れ（行ごとのフラグなし） | 受入れの出力を Replay に渡す | 同じ。受入れの出力に外したキーが無い（D1） |
| 経験の受入れ（行ごとのフラグあり） | 有効な行を受入れに通して統計を更新し、元の経験を Replay に渡す | 統計は同じ。Replay に渡す経験の今と次の観測から、Frame のキーを取り出す（D8） |
| 可視化 | 渡された観測を device へ移して束にする | Frame のキーを取り出してから device へ移し、束にする（D9） |
| RND・合法手の検査・評価 Runner | Env の観測を読む | 同じ（NG3・D13） |

Frame のキーが観測に無ければ、今と同じく、照合か取り出しで止まる。

### 6.4 Replay と Learner（D4）

Learner は、DefaultDQN から受けた Frame の spec で、Sample 用の Perception、通常の Replay、上位エピソードの Replay を作る。Replay の束の spec と、Sample 用の Perception の入力を照合することは今と同じ（dqn_learner.cpp の 1137〜1139 行）。Rainbow は Learner に Perception の設定を渡さないので、今のまま Env の観測の spec で作る（P26）。

### 6.5 正規化の統計（D11）

| 並び | 受入れで統計を持つキー | Perception で正規化するキー |
|---|---|---|
| `drop > stack > norm`（`opponent_board` を落とす） | `opponent_board` を除く `Unscaled` の float のキー | 同じ |
| `norm > drop`（`opponent_board` を落とす） | `opponent_board` を含む | `opponent_board` を除く（Frame に無い） |
| `DropKeys` を書かない（6 つの種類で組む並び。G3） | 今と同じ | 今と同じ |

設計 135 の 7.2 が勧める「統計が不要なキーは前に置く `SetSpec` で `Scaled` にする」は、`DropKeys` を `Normalize` より前に置けば要らなくなる。`DropKeys` より前に置いた `SetSpec` が同じキーを指す並びは、その `SetSpec` が Perception を作る依頼にも当たる（当てる依頼を絞らない既定か、`forward_kinds` に `PerceptionFromSeries` を挙げる）とき、Perception の構築で止まる（D19）。受入れだけに当てる `SetSpec` は、Perception を作る依頼ではキーを調べずに通すので止まらない（P22）。

### 6.6 変わらないもの（D13・NG1・NG3）

- mask: mask だけを `DropKeys` で外す構成では、合法手の検査、方策と Learner の mask の読み方、強制のあとの Q ヒントの作り直し、評価 Runner の強制の検査は、今と同じである。Replay に mask も積まなくなるが、Learner は Perception を通してしか観測を読まない（dqn_learner.cpp の 1148〜1168 行）。
- RND: 受入れの前の経験を読む（P6）。外したキーも RND の入力には残る。
- Rainbow: Forwarder の並びを持たない（P26）。

### 6.7 開き直す過去の決定

- **RFD0161 の D29**（`DropKeys` は Frame に残す）を開き直す。条件は「前提が変わった」（D1）。D29 の理由のうち「黙って何もしない設定を作らない」は、受入れを作るときの検査で保つ（D10）。
- **RFD0161 の D6 と ADR 0084 の先送り**（保存するとき用の逆方向の口）: 再開の条件「保存する形を加工する要求」が今回そろったが、逆方向の口は作らない。キーを落とすだけなら、受入れ（順方向）の出力がそのまま保存する形になるためである。ReplayBuffer に入れるのは「加工前の Frame」から「受入れの出力（キーを落とすだけで値を変えない）」に変わる。ADR 0084 に注記する（D18）。
- **RFD0200 の NG1** のうち「キーを落とす動き」を、本書が変える。RFD0200 の NG1 は範囲の線で、制約ではない（同書 71 行）。

過去の RFD の本文は書き換えない。wiki 314 の「変えるときの条件」に、本書で変わることを書き足す（§7.4）。

### 6.8 増える処理の見積もり

Actor は毎 step、観測から Frame のキーを取り出す。取り出すのはキーと Tensor の参照で、値を写さない。キーの数は数個で、Network の forward に比べて無視できる。`DropKeys` があれば、device へ送る量と Replay に書く量が、外すキーの分だけ減る。性能の受入は置かない。

## 7. 実装契約

### 7.1 変えるもの

§6 のとおり。触るのは、テンソル処理の `DropKeys` の部品、DQN 系の DefaultDQN の構築と経験の受入れと可視化、Actor、Actor を組む関数、Learner の Replay と Sample の Perception の構築である。

### 7.2 変えないもの（本当の制約か）

- 受入れの出力に Env の観測の全キーが残る構成（G3）の振る舞い（行動、乱数を引く順、Replay の中身、統計、メトリクス、ログの文）。本当の制約である。今あるすべての Run がこの構成で動く（P15・P25）。受入 A10 で確かめる。`DropKeys` のほかの部品が受入れでキーを落とす構成は、今は構築で止まるので、ここに入らない（G3）。
- 公開ヘッダ（forwarder.hpp）と、依頼の種類。本当の制約ではない。D5 で依頼の種類を足さないと決めた。
- 設定キーと出荷の設定。本当の制約ではない。本書は設定キーを足さず、出荷の設定に `DropKeys` が無い（D12）。
- RND の入力、合法手の検査、評価 Runner の強制の検査。本当の制約ではない（NG3・D13）。
- Rainbow。本当の制約ではない（NG1）。
- 正規化の式、統計の持ち方、重ねる履歴の持ち方、Replay の重ね直しの方式。本当の制約ではない（NG4）。

### 7.3 クラス一覧

> 従えない事情があれば、実装する側が理由を実装計画に書いて変えてよい（質問しない）。ただし、一覧に無い機能グループを新しく立てるときは、作る前に開発者に確かめる。

| 名前 | 区分 | 責務 | 置き場（機能グループ） |
|---|---|---|---|
| DropKeysModule | 変更 | 経験の受入れでも指定したキーを落とす。知らないキーは受入れの Forwarder を作るときに止める。Perception を作る依頼では、入力にあるキーだけを落とす | テンソル処理（forwarder） |
| DefaultDQNAgent | 変更 | Frame の spec を作って確かめ、Learner・Actor・可視化に渡す。外すキーを INFO に出す。可視化と、行ごとのフラグがある経験で、観測を Frame のキーで絞る | DQN 系列（default_dqn_agent） |
| DqnComponentAssembler | 変更 | Actor を組むときに、Env の観測の spec と Frame の spec を渡す | DQN 系列（dqn_assembler） |
| Actor（DQN） | 変更 | Env の観測の spec と Frame の spec を受ける。最初の frame で、絞る前の観測を Env の観測の spec と照らし、device へ送る前に Frame のキーで絞る | DQN 系列（dqn_actor） |
| LearnerPerceptionSetup | 変更 | Frame の spec も運ぶ | DQN 系列（dqn_learner） |
| Learner（DQN） | 変更 | Frame の spec で、Sample 用の Perception、通常の Replay、上位エピソードの Replay を作る | DQN 系列（dqn_learner） |

### 7.4 移行対象

経路の検索は、Git が追跡するファイルの全体に、出力を切らずにかけた（2026-12-15。検索語は `DropKeys`・`drop_keys`・`キーを落と`・`経験受入れでは通す`・`Passes them through during ingestion`・`後から落とすキー`・`保存する観測は加工しない`・`frame_specs`・`FrameWithStatsUpdate output`・`stored frame`）。

- コード
  - [forwarder.cpp](../../src/core/base/src/forwarder.cpp) の 1115〜1150 行（`DropKeysModule`）: §6.1 のとおり直す（D1・D10）。
  - [default_dqn_agent.cpp](../../src/algo/dqn/src/default_dqn_agent.cpp) の 599〜621 行（Frame の spec と照合。D2・D3・D15）、742〜745 行（Learner に Frame の spec を渡す。D4）、886〜895 行（可視化。D9）、975〜976 行（Actor 用の Perception を Frame の spec で作る。D4）、1209〜1216 行（行ごとのフラグがある経験。D8。1210 行の注記「保存する観測は加工しない」も直す）。
  - [dqn_assembler.cpp](../../src/algo/dqn/src/dqn_assembler.cpp) の 392〜397 行: Actor に Env の観測の spec と Frame の spec を渡す。
  - [dqn_actor.hpp](../../src/algo/dqn/src/dqn_actor.hpp) の 330〜360 行、[dqn_actor.cpp](../../src/algo/dqn/src/dqn_actor.cpp) の 1592〜1629・1756〜1784 行: D6・D7。
  - [dqn_learner.hpp](../../src/algo/dqn/src/dqn_learner.hpp) の 459〜462 行、[dqn_learner.cpp](../../src/algo/dqn/src/dqn_learner.cpp) の 1008〜1019・1085〜1096 行: D4。
- テスト（断定が変わるもの）
  - [forwarder_test.cpp](../../src/core/base/src/forwarder_test.cpp) の 376 行 "FrameStack and DropKeys declare actual output specs for each Forward kind": 受入れの出力のキーの数が 2 から 1 に変わる。直す。
  - 同 547 行 "Intake Normalize tracks a dropped key unless SetSpec marks it scaled": 受入れで落としたキーの統計は、`DropKeys` より前の `Normalize` だけが持つ形に書き換える（D11）。`set > drop > norm` の並び（`SetSpec` は当てる依頼を絞らない既定）は、Perception の構築で止まる形にする（D19）。
  - 同 667 行 "DropKeys hides keys from Perception and preserves them in the stored frame": 逆になる。保存する Frame からもキーが消えることを確かめる形に書き換える（A2）。
  - 同 156・862・960 行: 断定は変わらない見込み（設定の誤りの順、Perception の依頼で全部を落とす指定、図）。実装で確かめる。
  - [dqn_concrete_test.cpp](../../src/algo/dqn/src/dqn_concrete_test.cpp) の 74 行 "Actor uses the latest raw frame and recomputes forced hints after DropKeys": Actor を Frame の spec で組む形に書き換え、mask を外したとき Perception の入力に mask が無いことを足す（A8）。
  - 同 196〜204 行（"A history or another column cannot replace the current mask" の `rows > drop`）: 今は通る。Perception の構築で止まる形に変わる（D19・A9）。
  - 同 211 行 "DropKeys bypasses the agent checks but not manual validation": 断定は変わらない。Replay に mask が無いことを足す（A8）。
  - 同 1111 行 "DefaultDQN validates observations from registered modules": 受入れでキーを落とす部品が通るようになる（G3 の範囲の外で、新しく許す構成）。キーを足す部品と dtype を変える部品で止まることを確かめる形に書き換える（A4）。
- 文書（英訳は、和文を直したあとに `anet-translate-docs` でファイルを指定して追随させる）
  - [設計 135](../design/135_forwarder_and_perception.jp.md): 2.1 の種類の表（30〜33 行。受入れの出力は Env の観測のキーの一部）、2.3（49 行。Frame は Env の観測のキーの一部に Agent が足した情報）、4.1 の `DropKeys` の行（87 行）、6.1（110 行。Frame の spec の作り方と照合）、6.2（118 行。Actor は Frame のキーだけを device へ移す）、6.3（124 行。受入れが外すキーを落とし、行ごとのフラグがある経験も Frame のキーで絞る）、6.5（134 行。可視化も Frame のキーで絞る）、7.2（178 行。§6.5 の表のとおりに書き換え、「後から落とすキーにも統計を持つ」を消す）、7.3（182 行。`DropKeys` の知らないキーの検査は受入れを作るとき）、7.4（186 行）。英訳 [135_forwarder_and_perception.en.md](../design/135_forwarder_and_perception.en.md) の対応する行（31〜33・49・88・110・119・125・135・179・183・187 行）。
  - [設計 200](../design/200_dqn_agents.jp.md) の 396 行（英訳 [200_dqn_agents.en.md](../design/200_dqn_agents.en.md) の 386 行）: `DropKeys` で mask を外すと Replay にも積まないことを足す。
  - [CONTEXT.md](../../CONTEXT.md) の 675 行（Frame）: Env の観測のうち Agent が残すキーに、Agent が足した情報を合わせたもの、に改めた（グリルで直した）。
  - ADR: 新しい ADR 0110 と、[ADR 0084](../adr/0084-forwarder-is-common-interface-and-chain-serves-requests-named-by-input-and-product.md) の注記（D18。グリルで書いた）。
  - wiki: [314 テンソル処理](../wiki/concepts/framework/314_tensor.md)（概要の 26 行、成立の経緯、選ばなかった形、変えるときの条件の 126 行）、[324 DQN 系列](../wiki/concepts/framework/324_dqn.md)（成立の経緯、変えるときの条件の 330 行）、本書のサマリ。
- 直さないもの（同じ検索に当たったファイル）
  - ReplayBuffer（[replay_buffer_impl.cpp](../../src/core/base/src/replay_buffer_impl.cpp)・`replay_buffer_impl.hpp`・`replay_buffer_test.cpp`）: 作るときに渡された Env の spec の観測の spec で置き場を作る（replay_buffer_impl.cpp の 1458 行）。Learner が、観測の spec を Frame の spec にした Env の spec を渡せば足り、ReplayBuffer は変えない。
  - 過去の RFD と実装記録: [RFD0142](0142_agent_prev_action_obs_10rfd.md)、[RFD0161](0161_observation_pipeline_10rfd.md) とその実装記録、[RFD0200](0200_forwarder_public_interface_rework_10rfd.md) とその実装記録、[RFD0207](0207_dqn_small_fixes_and_refactors_10rfd.md)、[RFD0222](0222_dqn_action_mask_10rfd.md) とその実装記録。当時の記録である（§6.7）。
  - 課題記録: 題材の課題と、`DropKeys` に触れる既存の課題 3 件（§12 の「関係する課題」）の本文と、道具が作る課題の一覧（`docs/management/issues/INDEX.md`）。課題の本文は起票と対応の記録で、一覧は道具が作り直す。
  - wiki のサマリ: サマリの一覧（`docs/wiki/summary/README.md`。道具が作る）と、設計 135・RFD0200・RFD0222 のサマリ。サマリは材料の版を写したもので、設計 135 のサマリは、設計 135 を直したあとの取り込み（`anet-ingest-wiki`・`anet-lint-wiki`）で作り直す。

### 7.5 ほかの RFD との順序

同じ箇所を触る、まだ片付いていない RFD（その RFD を指す課題に、解決でないものがある RFD。`docs/memo` を `DropKeys`・`forwarder.cpp`・`default_dqn_agent.cpp`・`dqn_actor.cpp`・`dqn_learner.cpp`・`FrameWithStatsUpdate` で引いた）:

- [RFD0212](0212_dqn_actor_learner_replay_refactors_10rfd.md)（DQN の Actor・Learner・Replay の、挙動を変えない整理。残る課題は UQE の問い合わせ、価値の分解の目標値、合わせた Q を作る処理）。触る関数が重ならない。どちらが先でもよい。あとに入れる側は、先に入った側のコードに対して書く。
- [RFD0218](0218_top_episode_shorter_on_tie_10rfd.md)（上位エピソード記憶の入れ替え）。本書が上位エピソードの Replay で変えるのは、作るときに渡す spec だけである。どちらが先でもよい。
- [RFD0134](0134_network_lock_audit_10rfd.md)（Network の排他の監査）、[RFD0169](0169_outside_core_extension_layout_10rfd.md)（暫定。core の外の拡張の配置）、[RFD0171](0171_replay_eviction_sample_count_10rfd.md)（暫定。Replay の抽選回数）、[RFD0191](0191_rnd_raw_error_and_recent_learning_10rfd.md)（RND）。本書は排他の形、拡張点の配置、Replay の抽選、RND の入力を変えない。どちらが先でもよい。

## 8. 受入

テストの共通の形。「大きなキー」は、`opponent_board`（float32、形 [2048]、1 行 8,192 バイト）とする。「中身の無い Tensor」は、meta device の Tensor（形と dtype だけを持ち、device へ移そうとすると止まる）である。

| 番号 | 確かめること | 確かめ方 | 決定 |
|---|---|---|---|
| A1 | ビルドとテスト | Debug の全ビルドが通る。`anet-core-base-test`・`anet-algo-dqn-test` の既定スイートが通る。今あるテストで断定を変えるのは、§7.4 のテストだけである | — |
| A2 | `DropKeys` の部品 | 足したテスト（`[rfd0226][perception]`）が通る。並び `stack > drop` と `drop > stack`、重ねる枚数 1 と 4 のそれぞれで、Env の観測の spec を {`vector` [1]、`aux` [1]}、`DropKeys` の `keys` を `aux` にする。(a) 受入れの Forwarder の出力と出力の spec に `aux` が無く、`vector` は入力と同じ Tensor である。(b) `vector` だけの spec で作った Perception の出力に `aux` が無い。(c) `aux` を含む spec で作った Perception の出力にも `aux` が無い。(d) `keys` を `missing` にすると、受入れの Forwarder を作るところで止まり、文に `missing` と `perception.block.[drop].keys` を含む。同じ設定で、Perception を作る依頼は止まらず、出力に `vector` と `aux` がある。(e) `keys` を `vector aux` にすると、受入れの Forwarder を作るところで止まり、文に `expected at least one output key to remain` を含む | D1・D10 |
| A3 | 受入れは値を変えない | 足したテスト（`[rfd0226][perception]`）が通る。登録された 6 つの種類（`FrameStack`・`PrevAction`・`Series`・`Normalize` の none・constant・running・`DropKeys`・`SetSpec`）のそれぞれを 1 つだけ並べた受入れの Forwarder に、値の分かる観測（`vector` が Unscaled の float [3]、`aux` が [2]）を通す。出力の各キーの値は入力と等しい（`torch::equal`）。出力のキーは、`DropKeys`（`keys` が `aux`）では `vector` だけ、ほかの種類では入力と同じ `vector` と `aux` である | D16 |
| A4 | DefaultDQN の構築と Frame の spec | 足したテスト（`[rfd0226][dqn]`）が通る。Env の観測を {`vector` [8]、大きなキー} にする。(a) `DropKeys`（`keys` が `opponent_board`）を書くと、構築が通り、INFO に `DefaultDQN: Frame excludes observation keys=["opponent_board"] bytes_per_row=8192` の 1 行が出る。`DropKeys` を書かなければ、この行は出ない。(b) 受入れで、Env に無いキー `test_extra` を足す登録した部品を並べると、構築で止まり、文に `test_extra` を含む。受入れで `vector` の dtype を変える部品なら、構築で止まり、文に `vector` を含む。(c) `SetSpec`（`keys` が `vector`、`scale` が `Scaled`、当てる依頼が受入れだけ）と running の `Normalize` を並べ（Env の `vector` は Unscaled の float）、`DropKeys` を書かない構成は、構築で止まり、文に `Normalize key='vector' has no running statistics` を含む（本書の前と同じ。Frame の spec が Env の `scale` を保つ。P27）。(d) 受入れで全部のキーを落とす登録した部品を並べると、構築で止まり、文に `FrameWithStatsUpdate output` を含む | D2・D3・D15 |
| A5 | Replay に積まない | 同じテストで、(a) の Agent の Learner に、大きなキーを持つ経験を、Replay が抽出できる件数まで渡す。行ごとのフラグなしの経験と、フラグが [真, 偽] の経験の 2 通りで行う。`GetTensorVector("replaybuffer.storage.state.vector")` が 1 件以上の列を返す（有効な抽出位置がある）ことを先に確かめる。そのうえで、`GetTensorVector("replaybuffer.storage.state.opponent_board")` と `GetTensorVector("replaybuffer.storage.next_state.opponent_board")` は止まり、文に `observation storage key 'opponent_board' was not found` を含む。上位エピソード記憶を有効にした構成でも、構築が通り（通常と記憶用の Replay の Sample の spec が同じかを、混ぜるときに確かめる。P28）、同じ結果になる | D1・D4・D8 |
| A6 | Actor が外すキーを device へ送らない | 同じテストで、まず中身の無い Tensor を `anet::To` で Actor の device へ移すと止まることを確かめる（テストの前提が成り立つことの確かめ）。(a) の Agent の学習用 Actor に、大きなキーを中身の無い Tensor にした観測を、4 step 渡す。止まらない。同じ seed で、Env の観測が `vector` だけで `DropKeys` を書かない Agent の Actor に、同じ `vector` の観測を渡したときと、行動と、aux の `q_values`（`DQNActionInfo::kActionQValuesAuxKey`）が一致する。最初の step の観測に Env に無いキー `test_extra` を足すと、止まり、文に `Actor frame has 3 keys; expected 2.` を含む | D6・D7 |
| A7 | 可視化が外すキーを device へ送らない | 同じテストで、(a) の Agent の `GetTensorDictFunction(kPolicyForwardKey)` に、大きなキーを中身の無い Tensor にした観測を渡す。止まらず、A6 の比べる Agent に同じ `vector` を渡したときと出力が一致する | D9 |
| A8 | mask を外す構成（RFD0222） | 書き換えた "Actor uses the latest raw frame and recomputes forced hints after DropKeys" が通る。mask を外したとき、Perception の入力に mask が無く、行動と Q ヒントの断定は今と同じである。"DropKeys bypasses the agent checks but not manual validation" が通る。同じテストで、Replay が抽出できる件数の経験を渡し、残したキーの列（`replaybuffer.storage.state.<残したキー>`）が 1 件以上返ることを確かめてから、`GetTensorVector("replaybuffer.storage.state.action_mask")` を頼むと止まり、文に `was not found` を含む | D13 |
| A9 | 外すキーを読む部品 | 足したテスト（`[rfd0226][dqn]`）が通る。`DropKeys`（`keys` が `aux`）と、`aux` を読む部品を 1 つ並べた DefaultDQN が、Perception の構築で止まる。`Series`（`input_key` が `aux`）は文に `requests unknown column=aux` を、`FrameStack`（`keys.mode` が `listed`、`keys.listed.names` が `aux`）は文に `keys.listed.names` と `aux` を、`DropKeys` より前の `SetSpec`（`keys` が `aux`、当てる依頼を絞らない既定）は文に `Unknown key 'aux'` を含む。`forward_kinds` を `FrameWithStatsUpdate` だけにした `SetSpec`（`keys` が `aux`）を `DropKeys` より前に置いた並びは、止まらない | D19 |
| A10 | 等価性 | `DropKeys` を書かない出荷の 4 環境で、変更の前後の scalar と trace の全レコードが一致する。比べ方は [RFD0142](0142_agent_prev_action_obs_10rfd.md) の「等価性の比べ方」（同書 809〜816 行）に、そのまま従う。環境（LunarLander・GridMaze・DropMerge・Atari の `E1.game=qbert`）、起動時の `backend.$=backend.@deterministic`、learn の step 1,000（件数が足りなければ 10,000）、`compare_metrics.py` の `exact_match`、除く tag は `90_perf/`・`91_resource/`・`92_resource/` で始まるものだけ。前後の各 Run の `config/config_data.txt`（解決後の実効設定）で、`backend.deterministic_algorithms = true` と `backend.cudnn_deterministic = true` を確かめ、Atari の Run では `AtariEnv.game = qbert` も確かめる | D12・D14・G3 |
| A11 | 設計文書と用語集 | `git grep -n -F -e "経験受入れでは通す" -e "後から落とすキーにも統計を持つ" -- docs/design` が 0 行（今は 135 の 87・178 行の 2 行）。`git grep -n -F -e "Passes them through during ingestion" -e "Statistics include keys dropped later" -- docs/design` が 0 行（今は 135 の英訳の 88・179 行の 2 行）。`git grep -c -F "Env の観測のキーの一部" -- docs/design/135_forwarder_and_perception.jp.md` が 1 以上（今は 0。用語集はグリルで直した） | D17 |

## 9. issue の対応表

| issue | 題 | area | 根拠の位置 | 直す | 受入 |
|---|---|---|---|---|---|
| [issue-20261215-bd43a1](../management/issues/issue-20261215-bd43a1.md) | DefaultDQN が、Perception で DropKeys により落とす観測の鍵も Replay に積む | 324_dqn、314_tensor | forwarder.cpp 1115〜1150 行、default_dqn_agent.cpp 599〜621・886〜895・975・1209〜1216 行、dqn_learner.cpp 1014〜1015・1085〜1096・1137〜1139 行、dqn_actor.cpp 1624・1756〜1784 行 | D1〜D19 | A1〜A11 |

## 10. グリルの材料

決定として扱わない。決定は §4 にある。

### 1. 開発者の発言（2026-12-15）

- ゴール・非ゴール・前提 P1〜P15 に「ok」。説明が要る番号は挙がらなかった。
- 範囲の候補 1〜8 に「ok」。先送りと、同時に作るものの追加は無かった。
- Q1 に「B で進める」。
- 細部の一覧に「推奨で埋める」。
- 別モデルの検討を入れるかに「入れない」。
- 自己点検のあとに残る未決（外すキーを Perception の側で読む部品の設定）に「(a) 止める」。

### 2. AI の案と、退けた形

| 案 | 扱い | 理由 |
|---|---|---|
| lane を振り分ける側が、子ごとにキーを外す | 退けた（課題の対応方針） | 子は Env の spec で作られるので、子ごとに spec を作り替える仕組みが要る |
| Replay が、Network の bind しないキーを自動で積まない | 退けた（課題の対応方針） | 暗黙の動きになり、FrameStack・Series・Normalize が読むキーも数える必要がある |
| Env の側でキーを出さない | 退けた（NG2） | ほかの Agent がそのキーを読む |
| 統計を更新せずに Frame を作る依頼の種類を足す（Q1 の A） | 退けた（D5） | 部品ごとに分岐が要り（P19）、公開ヘッダが変わる。受入れで値を変える部品が要るようになったら見直す |
| Frame の spec を、受入れの出力の spec そのものにする | 退けた（D2） | `SetSpec` が受入れで宣言を変えると、Perception の正規化が変わる（P21・P27） |
| Actor の照合を、絞ったあとの観測に当てる | 退けた（D7） | Env に無いキーが混ざった観測が黙って通る |
| 保存するとき用の逆方向の口を作る（ADR 0084 の先送り） | 作らない（§6.7） | キーを落とすだけなら、受入れの出力が保存する形になる |
| `DropKeys` に「Frame に残して Perception だけで落とす」モードを足す（残る未決の案 b） | 退けた（D19） | 設定キーの値が増え、使う構成が無い。外すキーの履歴だけを残す構成が要るようになったら見直す |
| 外すキーを読む部品が、無いキーを黙って飛ばす（残る未決の案 c） | 退けた（D19） | 部品の綴りの誤りが黙って通る。RFD0161 の D29 の理由に反する |

Q1 で比べた表（要約）:

| 場面 | A 新しい依頼の種類 | B 受入れの出力のキーで絞る |
|---|---|---|
| 正常 | Actor は毎 step、Frame の依頼の Forwarder に観測を通してから device へ送る | Actor は毎 step、受入れの出力の spec のキーで観測を絞ってから device へ送る |
| `DropKeys` を書かない構成 | 毎 step、何もしない部品の並びを 1 回通る | 全部のキーを選ぶだけ |
| 受入れで値を変える部品を足したとき | その部品が Frame の依頼も実装すれば、Actor と Replay がそろう | Actor は生の値、Replay は変えた値を持つ。今も同じ（P16）なので、決まりとして書く |
| アプリが登録した部品が、今の 2 種類しか答えない | 構築で `ForwarderBuilder does not support ForwardKind='Frame'` で止まる | 影響なし |

### 3. 公開ヘッダの草案（グリルで示した案 A。採らなかった）

```cpp
namespace anet::rl {
    inline constexpr char kForwardKindFrameWithStatsUpdate[] = "FrameWithStatsUpdate";
    inline constexpr char kForwardKindFrame[] = "Frame";  // 新: 統計を更新せずに Frame を作る
    inline constexpr char kForwardKindPerceptionFromSeries[] = "PerceptionFromSeries";

    ForwarderRequest MakeFrameWithStatsUpdateRequest();
    ForwarderRequest MakeFrameRequest();                  // 新
    ForwarderRequest MakePerceptionFromSeriesRequest();
}
```

`Frame` と `FrameWithStatsUpdate` は同じ Frame を出し、違うのは統計を更新するかどうかだけである。B ではヘッダは変わらない。

## 11. 用語

- **Frame**: 用語集の定義を、Env の観測のうち Agent が残すキーに、Agent が足した情報を合わせたもの、に改めた（§7.4）。
- **外すキー**: `DropKeys` の `keys` に書いたキー。本書の中の呼び方である。
- **Frame のキーで絞る**: 観測から Frame のキーだけを取り出すこと。値は変えない。
- **中身の無い Tensor**: 受入のテストで使う meta device の Tensor。形と dtype だけを持つ。

## 12. 関連

- 課題 [issue-20261215-bd43a1](../management/issues/issue-20261215-bd43a1.md)
- 関係する課題（本書で直さない）: [issue-20261109-adc5c4](../management/issues/issue-20261109-adc5c4.md)（Repository の形と登録の関数名）、[issue-20261122-ba42c9](../management/issues/issue-20261122-ba42c9.md)（RND の観測の加工が Q の側の並びと別。NG3）、[issue-20261125-9f1801](../management/issues/issue-20261125-9f1801.md)（Learner の probe。解決済み）
- 設計 [135 Forwarder と Perception](../design/135_forwarder_and_perception.jp.md)、[200 DQN 系 Agent](../design/200_dqn_agents.jp.md) の 6.1
- ADR [0110](../adr/0110-dropkeys-removes-keys-from-the-stored-frame-and-defaultdqn-narrows-observations-by-intake-output-keys.md)（本書の判断）、[0084](../adr/0084-forwarder-is-common-interface-and-chain-serves-requests-named-by-input-and-product.md)、[0094](../adr/0094-forwarders-are-built-per-request-and-builders-are-not-forwarders.md)、[0096](../adr/0096-stack-axis-and-chain-validity-are-ensured-by-the-caller-not-the-forwarder-mechanism.md)、[0107](../adr/0107-series-ranges-are-declared-by-forwarder-parts-and-answered-by-the-built-forwarder.md)
- [RFD0142](0142_agent_prev_action_obs_10rfd.md)（等価性の比べ方）、[RFD0161](0161_observation_pipeline_10rfd.md)、[RFD0200](0200_forwarder_public_interface_rework_10rfd.md)、[RFD0222](0222_dqn_action_mask_10rfd.md)、[RFD0225](0225_active_rows_in_batch_state_and_default_dqn_10rfd.md)
- トピック別まとめ [314 テンソル処理](../wiki/concepts/framework/314_tensor.md)、[324 DQN 系列](../wiki/concepts/framework/324_dqn.md)
