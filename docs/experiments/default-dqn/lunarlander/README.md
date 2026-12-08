# DefaultDQNAgent / LunarLander 実験記録

LunarLander の DefaultDQNAgent 系 Run に関する探索索引です。

## campaign

| 期間 | 文書 | 主題 | 状態 |
|---|---|---|---|
| 2026-08-08〜 | [IQN導入とQR比較](2026-08-08_iqn.md) | IQN動作確認、ReplayBuffer capacity、warmup、UQE、quantile sample数、QR/IQN複数seed比較 | active |
| 2026-10-06〜2026-10-07 | [NoisyNet の導入確認（QR）](2026-10-06_noisynet.md) | NoisyNet の学習成立と診断メトリクス、spatial UQE への上乗せと ε の置き換えの matched 3-seed | completed |
| 2026-10-28 | [TempoRL 第二弾の段 2（分割・k_max の重み・ε-greedy）](2026-10-28_temporl-split-kmax-epsilon.md) | PRD103 §7 の段 2。合算の基準に対する分割・`kmax`・スキップ長の ε-greedy の同じビルド 3 seed 比較、`[greedy]` session の判断率、10/26 の同 seed との照合 | completed |
| 2026-10-29〜2026-11-04 | [TempoRLを行動に反映しないSingleの比較](2026-10-29_temporl-auxiliary-only-stage1.md) | PRD104 ステージ1。7群×3 seed×2M、Single各群と無効の比較、STOP対照、k=1、終了窓＋split。同じ重みのfullとsingleの評価 | completed |
| 2026-11-05 | [TempoRLのTrainの繰り返しの時期と長さの比較](2026-11-05_temporl-train-repeat-timing.md) | 4群×3 seed×2M。warmupだけ・50万exp stepまで・スキップ長の一様乱択を合算の基準と比較 | completed |
| 2026-11-05 | [TempoRLのSTOP×Singleと無効のbit比較](2026-11-05_temporl-stop-single-bit-compare.md) | 決定的モードのseed 1で、skipの学習がQ側へ届くかと、無効との差が乱数の順番とtargetのforwardだけかを100万exp stepまで比較 | completed |
| 2026-11-08 | [RNDの害の確認とpredictorの周期リセット](2026-11-08_rnd-harm-check-and-predictor-reset.md) | PRD116 §7の害の確認。`run.@rnd`（β 0.1）の3 seed×2Mを11/05の基準9本と比較。predictorを採点50,000件ごとに初期化する周期リセットの3 seed×2M | completed |
| 2026-11-30 | [上位エピソード記憶のモードとMunchausenの組み合わせ](2026-11-30_sil-top-episode-and-munchausen.md) | RFD0201の上位エピソード記憶。7群×3 seed×2M（モード4種、Munchausenの有無、報酬のスケールの固定）。padへの接触で着陸とする編集したEnv | completed |
| 2026-12-05〜2026-12-07 | [上位エピソード記憶の行の損失の形と全行のSAIL項](2026-12-05_top-episode-forms-and-all-row-sail.md) | RFD0216・RFD0217。19群×3 seed×2M（記憶の行のTD・SAIL項・下限・margin損失の組、全行のSAIL項、Munchausenの有無）。11/30と同じEnv・構成。4段目に、全行のSAIL項の下側を0に切る形、WF・W・Gのseed 4〜6、記憶の設定5通り | completed |
| 2026-12-07 | [RNDとTempoRLの2×2](2026-12-07_rnd-temporl-2x2.md) | TempoRLの有無×RNDの有無。12/05の記録のDに3群×3 seed×2Mを足した。Munchausenなし、報酬のスケールは固定、編集したEnv | completed |

## 知見のまとめ

- [wikiの知見](../../../wiki/concepts/subjects/lunarlander.md)から題材・機構と正本をたどる。

## 独自の分析

以下は探索対象を選ぶための位置付けである。ホバリング離脱・着陸定着の判定とseed差の知見はwikiからcampaignの正本へたどる。

### 探索環境としての位置付け

LunarLanderはDropMergeと比べて実験コストが大幅に低い。
IQN、UQE、ReplayBuffer、learner tau数などの動作確認、傾向分析、仮説生成、回帰確認に有用なため、DropMergeの探索と並行してcampaignを継続する。

LunarLanderで得た性能傾向をDropMergeへ直接一般化しない。
DropMerge投入前の不具合検出、仮説生成、実験条件の絞り込みに使い、最終的な性能判定はDropMerge自身のRunで行う。

詳細な条件、当時の解釈、判断の更新履歴はcampaign文書を参照してください。
