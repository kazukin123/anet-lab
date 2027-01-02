---
title: DQN の Actor・Learner・Replay・RND の挙動を変えない整理の案
page_kind: サマリ
material: "[[docs/memo/0212_dqn_actor_learner_replay_refactors_10rfd.md|0212_dqn_actor_learner_replay_refactors_10rfd]]"
material_kind: RFD
concepts:
  - "[[docs/wiki/concepts/framework/321_agent_core.md|321 Agent 共通基盤]]"
  - "[[docs/wiki/concepts/framework/324_dqn.md|324 Agent個別実装 DQN系列]]"
  - "[[docs/wiki/concepts/framework/318_rl_core.md|318 強化学習 共通基盤]]"
updated: 2026-12-02
---
# DQN の Actor・Learner・Replay・RND の挙動を変えない整理の案

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#rfd)

## 元の材料

[RFD0212　DQN の Actor・Learner・Replay・RND の、挙動を変えない整理（UQE の問い合わせと探索、行動側の診断の読み出し、Actor の設定の分け方、RND の方式の分岐、合わせた Q、分解の目標値、窓の規則と PER の鍵）](../../../memo/0212_dqn_actor_learner_replay_refactors_10rfd.md) blob:0a1708c70524e274b734854c394ddb3808601e80

## 要点

- 暫定の起票で、確定した決定は無い。§5〜§7 は §4 の未決表の暫定の既定を前提にした試案である。
- 題材は、DQN 系と、それが使う基盤の Replay・RND の、同じ規則や手順の写しを 1 か所へ寄せる課題 7 件。開発者が「質問の要らない、リスクの低いリファクタリングを優先したい」と述べ、仕様の調整が軽い課題を置き場ごとに分けた束（RFD0210・RFD0211・本書）の 1 本である。
- ゴールは、7 件が片付き、挙動を変えないこと。設定キー、メトリクスの名前と値、checkpoint の形式、ログ・WARN・ERROR の文言と順と回数、乱数と forward の順と回数を前後で同じにする。わざと変えるものは無い。
- Actor 近似の初期優先度で n 先の hint を待つ手順の写し（c3b5ef）は、共通の部品にすると Replay と step 診断のどちらかの挙動か公開の口の形を選ぶことになるので外した。
- 行動選択の側: UQE の τ の問い合わせ・score・探索を作る関数を 1 つずつ置き、値が効かない `iqn_risk_query` を消す。行動側の診断の読み出しは、RFD0122 と同じく、名前を解析する群を群ごとの関数に、直接比べる鍵を 1 つの表にする。`ActorQHintConfig` を、行動選択に使う行動価値の設定（`ActorActionValueConfig`）とヒントの設定に分ける。
- 学習器の側: 合わせた Q を足す Learner の関数を 1 つ置き、`DqnForwardExecutor` の暗黙の変換を無くす。分解の目標値が、Munchausen の評価と hard target の行動選択の共通の関数を使う。
- 基盤の側: RND の統計の型が、倍率・clip・ボーナスの抑止・知らせる待ちを答え、推定器の外側の方式の分岐を無くす。窓の規則の走査を 1 つにし、公開の factory を種類の列挙を受ける 1 つにする。PER の鍵は 1 つの表から引く。
- 今の挙動の癖（PER が有効で優先度の合計が 0 以下のとき知らない鍵にも NaN を返すこと、RND の `variance_feedback` と `error_norm.mode = none` の組を止めないこと）は写して残し、課題の候補にした。
- 入口レビューで探索の閾値と target capture の対象行を明記した。RND の待機時の通知とボーナス抑止、Rainbow のヒントを出す条件は変更前の試験と照合する。

## 内容

### 問題と現状

課題は 3 つの置き場に分かれる。行動選択の側では、UQE の τ と score の作り方が行動選択と分解・TempoRL のための関数に 2 回ずつ、探索の当て方が 4 か所に写され、行動側の診断の読み出しが 294 行の 1 つの関数で、`ActorQHintConfig` がヒントでなく行動の選び方を決めている。学習器の側では、合わせた Q を作る 1 行が 6 か所にあり、分解の目標値が Munchausen の評価と hard target の行動選択を写している。基盤の側では、RND の推定器の外側に方式の分岐が 4 か所戻り、窓の規則 3 クラスが同じ骨格の写しで、PER の鍵が 3〜4 か所に並ぶ。SIL（RFD0201）が足した経路は、これらの写しを増やしていない。

### 未決表に置いた既定

どの行も、挙動を保つ側を既定にした。課題が 2 案を並べた合わせた Q は、Learner に関数を 1 つ置く小さい案にした。分解の目標値の capture の行数の検査は、呼ぶ側ごとの今のエラー文を保つ。窓の規則は、規則ごとの slot の検査の順と、CPU の整数の行動の速い比べ方を保つ。公開ヘッダには、種類の列挙 `SampleWindowRuleKind` と生成の関数 `CreateSampleWindowRule` の草案を置いた。`ActorQHintConfig` を分けるので、ADR 0036 の先頭に、判断は変わらず欄の持ち主が変わったことの注記を足す。実装の順は、読み出しの特性テストを先に、DQN 系の 5 件、基盤の 2 件の順にする。

### 条件付きの受入

受入は、ビルドとテスト、写しが消えたことの検索（`iqn_risk_query` 0 行、合わせた Q の呼び出し 1 行、旧い窓の factory 0 行など）、読み出しと PER の鍵の特性テスト、94 構成の DQN の前後比較（37 構成、分解の 48 組、窓の短縮 6 構成と 3 Run）と RND の 5 構成と checkpoint の続きの比較（どれも例外の無い全一致）、Learner の更新の速さである。基準の実行体は、本書の変更を入れる直前の作業ツリーから作る。これらは暫定の既定を採った場合の試案で、実装の入口のレビューで見直す。

## 主要な概念

- [321 Agent 共通基盤](../../concepts/framework/321_agent_core.md)
- [324 Agent個別実装 DQN系列](../../concepts/framework/324_dqn.md)
- [318 強化学習 共通基盤](../../concepts/framework/318_rl_core.md)
