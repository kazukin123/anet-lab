---
title: 不完全情報での探索
page_kind: 手法
aliases:
  - PIMC
  - ISMCTS
  - RIS-MCTS
  - POMCP
  - MAPLE
  - ReBeL
  - strategy fusion
  - nonlocality
  - public belief state
  - 信念状態
  - 粒子
description: 見えない世界を正しく引き直しても、次の手をその時点の観測だけで選べなければ、同じ席の連続手でも評価を誤る。
updated: 2026-12-20
---
# 不完全情報での探索

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [手法](../../index.md#手法)

## 今の結論

見えない世界を正しく引き直しても、次の手をその時点の観測だけで選べなければ、同じ席の連続手でも評価を誤る。

## 分かっていること

### anet の知見

なし

### 外の事例

- Skat で相手の行動確率を使う推定は suit と null で改善し、grand は有意差なし。PI20 の判断時間は CLI の約 5 倍だった。（出典: [見えない情報](../../../../reports/survey/alphazero_hidden_information_survey_2026-12-16.md)、§1「履歴から世界を絞る」）
- 履歴に合う粒子が不足する場合と、想定した方策ではその観測の確率がゼロの場合では、抽出回数を増やす効果が異なる。（出典: [見えない情報](../../../../reports/survey/alphazero_hidden_information_survey_2026-12-16.md)、§1「信念と粒子」）
- LOTR:C で MO-ISMCTS は世界別 UCT に 1 秒でやや劣り、3 秒以上で有意に強くなった。Phantom (4, 4, 4) では MO だけが小差で上回り、1 手 1.5 秒超で MO、SO とも相対的に弱くなった。著者は小さい木を広く読み、相手の知識を過大に見積もる影響と考察した。（出典: [見えない情報](../../../../reports/survey/alphazero_hidden_information_survey_2026-12-16.md)、§2「世界別の探索と情報集合」）
- 根の席から同じに見える世界で相手の合法手は異なり得る。使えた回数と選んだ回数を混ぜると、候補になれなかった試行まで探索機会に入る。（出典: [見えない情報](../../../../reports/survey/alphazero_hidden_information_survey_2026-12-16.md)、§2「合法手と共有する統計」）
- Bridge の αμ は宣言側の共通手順ごとに世界別の勝敗を残し、有効な世界集合が同じときだけ優劣を判定する。相手は完全情報と仮定。2 手から 3 手で達成率が下がったのは 52 枚・20 世界だけで、全 3 条件とも信頼区間は示されていない。（出典: [見えない情報](../../../../reports/survey/alphazero_hidden_information_survey_2026-12-16.md)、§2「世界ごとの勝敗を組にして残す方法」）
- MAPLE は Gumbel AlphaZero で自己対戦し、1 手 16 回 × 5 世界。MAPLE-r と世界別探索の Elo は 9×9 Phantom Go で 1,209 対 1,063、11×11 Dark Hex で 1,076 対 1,130。抽出を学習した MAPLE は 1,354、1,266。実時間は揃えていない。（出典: [見えない情報](../../../../reports/survey/alphazero_hidden_information_survey_2026-12-16.md)、§2「複数の世界をまとめて評価する例」）
- Hanabi では根の知識で他席の手を選ぶとヒントの価値を落とす。自分の札だけが見える通常の形では影響はずっと弱いという著者の考察がある。RIS-MCTS の再抽出には元の世界との矛盾が残る。（出典: [見えない情報](../../../../reports/survey/alphazero_hidden_information_survey_2026-12-16.md)、§3「再引き直しと矛盾した経路」）
- ReBeL の終盤実験でランダムな公開信念での学習は役立たなかった。均衡の保証には 2 人零和などの前提があり、両者負けを含む場合にはそのまま使えない。（出典: [見えない情報](../../../../reports/survey/alphazero_hidden_information_survey_2026-12-16.md)、§3「公開の信念と局面の外の戦略」）
- 自ターン内で見分けられない二世界に別の最善手を当てると、実際には勝率 0.5 の手を 1 と見積もる。逆に途中で見分けられる世界をまとめても誤る。（出典: [見えない情報](../../../../reports/survey/alphazero_hidden_information_survey_2026-12-16.md)、§4「自分のターンで切るときの反例」）
- Hearthstone で情報集合を共有した実験の打ち切りは最低 20 ステップ後のターン末。最初のターン末に限定するのは大会への提出予定だった。（出典: [見えない情報](../../../../reports/survey/alphazero_hidden_information_survey_2026-12-16.md)、§4「情報集合を共有してターン末で評価した例」）
- 訓練中の価値推定だけが追加情報を使う事例がある。判断時の方策を固定して平均することと、真の世界ごとの最善手で教師を作ることでは結果が違う。（出典: [見えない情報](../../../../reports/survey/alphazero_hidden_information_survey_2026-12-16.md)、§5「探索と教師の情報漏れ」）
- Hanabi の SAD は訓練相手と 23.97 点、別モデルと 2.52 点。Other-Play を加えると 23.93 点と 15.32 点。協力での意思疎通を測った値である。（出典: [見えない情報](../../../../reports/survey/alphazero_hidden_information_survey_2026-12-16.md)、§6「カードゲームの自己対戦と失敗例」）
- SPARTA は相手の共通方策を既知とし、改善対象が一手でもその後まで評価した。DouZero の自己対戦は毎手の木探索を前提としなかった。（出典: [見えない情報](../../../../reports/survey/alphazero_hidden_information_survey_2026-12-16.md)、§6「カードゲームの自己対戦と失敗例」）
- ByteRL 専用に模倣と PPO で学習した相手が、札選びを ByteRL に任せた対戦部分で勝ち越した。デッキプールを 32 から 1,024 に広げると平均勝率は 90.4% から 54.2% に下がった。（出典: [見えない情報](../../../../reports/survey/alphazero_hidden_information_survey_2026-12-16.md)、§6「大会優勝者に対する専用の相手」）

## 横断的知見

- 補完: 本番の非公開部分を替えて判断が変わらなくても、世界ごとに実行できない手を選ぶ誤りは残る。条件の違い: 本番の情報への依存を比べる検査と、観測の有無で正解が変わる小例とでは検出対象が違う。（出典: [見えない情報](../../../../reports/survey/alphazero_hidden_information_survey_2026-12-16.md)、§4–5。[実装と検証](../../../../reports/survey/alphazero_implementation_survey_2026-12-16.md)、§2・5）

## 見立て

- 見えない情報を引き直す世界の数を増やしても、世界ごとに次の手を選ぶ探索では、情報を得ずに手番を続ける手への過大評価が残るのではないか。 状態: 未検証
  - 支える事実: 同じ席の連続手でも、次に色が分からないままなら世界ごとに当たりを選ぶ手順は実行できない（出典: [見えない情報](../../../../reports/survey/alphazero_hidden_information_survey_2026-12-16.md)、§4）。
  - 合わない事実: 次の選択前に色が見える場合は世界ごとに異なる手を選べる（出典: [見えない情報](../../../../reports/survey/alphazero_hidden_information_survey_2026-12-16.md)、§4）。
  - 条件の違い: 色を見られる時点が違うと実行できる手順も違う。
  - 確かめ方: 次の選択前に色が見える場合と見えない場合を作り、世界の数だけを増やす。同じ観測なら共通の手を選ぶ探索とも比べ、続ける手の推定値と実行時の勝率を記録する。
  - 出どころ: AI

## 分かっていないこと

- 相手の方策を誤って見積もる場合、世界の引き直しの偏りと、ターン末の価値の偏りをどこまで分けて測れるか？（出典: [見えない情報](../../../../reports/survey/alphazero_hidden_information_survey_2026-12-16.md)、§4・7–8）
- 同じ実時間でも世界を増やして各世界の訪問を減らすと、共通の手順と世界別探索の順位は変わるか？（出典: [見えない情報](../../../../reports/survey/alphazero_hidden_information_survey_2026-12-16.md)、§2・10）

## 撤回・更新

- 2026-12-17: Phantom で ISMCTS が優位 → 小差で優位だったのは MO に限り、時間を延ばすと相対成績が下がった（出典: [見えない情報](../../../../reports/survey/alphazero_hidden_information_survey_2026-12-16.md)、§2）

## 関連

- [Gumbel 探索と偶然の分岐](../methods/gumbel_search.md)
- [自己対戦の教師と相手選び](../methods/self_play_learning.md)
- [探索の正しさと計算費の測り方](../measurement/search_evaluation.md)
- [Agent と学習 §2](../../../design/110_agents_and_learning.jp.md)
- [MuZero のトピック別まとめ](../framework/325_muzero.md)
