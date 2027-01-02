---
title: AlphaZero 型 Agent のサーベイ 4　実装と検証
page_kind: サマリ
material: "[[reports/survey/alphazero_implementation_survey_2026-12-16.md|alphazero_implementation_survey_2026-12-16]]"
material_kind: サーベイ
concepts:
  - "[[docs/wiki/concepts/measurement/search_evaluation.md|探索の正しさと計算費の測り方]]"
  - "[[docs/wiki/concepts/methods/gumbel_search.md|Gumbel 探索と偶然の分岐]]"
  - "[[docs/wiki/concepts/methods/imperfect_information_search.md|不完全情報での探索]]"
  - "[[docs/wiki/concepts/methods/self_play_learning.md|自己対戦の教師と相手選び]]"
  - "[[docs/wiki/concepts/framework/325_muzero.md|325 Agent個別実装 MuZero系列]]"
updated: 2026-12-17
---
# AlphaZero 型 Agent のサーベイ 4　実装と検証

[anet-lab](../../../../../README.md) › [wiki の目録](../../../index.md) › [サマリの一覧](../../README.md#サーベイ)

## 元の材料

[実装と検証](../../../../../reports/survey/alphazero_implementation_survey_2026-12-16.md) blob:e07926adf0bd31ea4c269db526895ebd5211e9bd

## 要点

- GridMaze の学習、偶然の扱い、対戦の情報制約にはそれぞれ別の正解が必要になる。
- 複製、種の交換、引き直し、結果の指定は、検査できる範囲が違う。
- 行動しない行と合法手が限られた局面を分け、手に対応した教師を照合する。
- 独立な木で推論を束ねる場合と、一つの木から先に複数選ぶ場合では探索への影響が違う。
- 推論の行数が多い側が、少ないバッチ数では逐次探索に負け越した例がある。
- 公開六実装の根、内部の選択、偶然、情報、結果の表現、推論と学習を同じ 11 項目で比較した。

## 内容

### 実機と教師（§1–3）

試作での逆伝播の試験を参照し、実機の遷移や可変の合法手について別に確かめられる問いを挙げた。OpenSpiel には状態複製、情報を保つ再抽出、偶然の確率を返す操作がある。通常の抽出だけでも結果の頻度は測れる。指定列の途中まで再生できるなら、次の結果の確率と指定の対応を別に照合できる。

MiniZero の 2048 は環境の乱数器も複製するため、同じ手列を進めると本番の出目を先に知り得る。環境は確率を返せても、木が偶然ノードを持つとは限らない。本番の乱数だけを入れ替えて探索が影響を受けないか、同じ標本では推論入力と展開時の結果が一致するかを別々に調べる。

候補の順を入れ替えても、手ごとに乱数を対応させた場合の確率と価値は照合できる。全手無効でも添字を返す公開実装があり、着手可能性の判定は別に要る。教師を検算するには、実行手、探索分布、推論値、終了理由、視点を区別する。

OpenSpiel の libtorch 版では、通常終局でも全手の教師が席 0 の結果だけになり、評価器は席 1 に逆符号を返す。(−1, −1) を正確に学んでも推論では (−1, +1) になる。早期終了だけを直してもこの誤りは残る。また、偶然の直後に終局する場合には、席の手の直後にしか終局を調べないため、次の反復で終局を通常の手番として処理し得る。

### 推論の並列化（§4）

OpenSpiel の libtorch 版では推論要求を集め、最初の要求を受けてから期限を設ける。単一の木から複数の末端を集める囲碁の研究では、仮の損を入れる場合と平均を保つ場合で同じ逐次探索に対する勝率が違った。推論結果のキャッシュと訪問統計の再利用は、重みの版、観測可能な履歴、実際に判明した結果の影響を別々に受ける。

半減の一括推論は転送を減らせるが、Mctx と LightZero は予定した訪問数から毎回一手を選ぶため、前の推論で再訪する手の集合まで変わり得る。候補を明示的に切り詰める MiniZero でも、候補 16、探索 16〜31 回では半減しない。単一の木のバッチ幅は既定 1。仮の損失は根の候補を分散させず、内部の PUCT と半減時の順位に影響し得る。

Mctx と LightZero の偶然ノードは Gumbel とは別の入口。KataGo と Leela Chess Zero には木を引き継げる経路がある。OpenSpiel の情報集合探索は libtorch 版とは別。MiniZero は実環境を進める C++ の探索と PyTorch の学習を分け、Gumbel の根の下で PUCT を使う。候補の半減とノイズは別設定。盤上ゲームの論文では直近 4 万局から 200 更新、公開版の初期値は 500 更新で、局面ごとの再利用回数は局長にもよる。

LightZero の ReZero が使い回すのは Replay 再解析時の探索値。Leela Chess Zero の新しい訓練系の設定例は新規 5 万チャンクを目安に 250 更新する。待機数の調整があり、各局面の再利用回数は決まらない。

### 正しさと費用（§5–8）

小さな分岐の確率和、観測で答えの変わる二択、両席の結果に手計算の例がある。固定盤面では残り手数と報酬を含めた基準値と比べ、収集から更新までを通した後に未使用盤面で方策単独と探索込みを分ける。対戦では席を交換して三結果を数える。

同じ評価行数と同じ実時間は異なる比較である。複製と再生、待ち時間、有用な評価、学習に使えた局数を区別する。実装や測定は行っていない。

[論点表（§10、21 件）](../../../../../reports/survey/alphazero_implementation_survey_2026-12-16.md#10-論点表) には選択肢と反例、変更費用、未確認点と確かめ方をまとめた。★ は当初の想定に明記のなかった論点。

## 主要な概念

- [探索の正しさと計算費の測り方](../../../concepts/measurement/search_evaluation.md)
- [Gumbel 探索と偶然の分岐](../../../concepts/methods/gumbel_search.md)
- [不完全情報での探索](../../../concepts/methods/imperfect_information_search.md)
- [自己対戦の教師と相手選び](../../../concepts/methods/self_play_learning.md)
- [325 Agent個別実装 MuZero系列](../../../concepts/framework/325_muzero.md)
