# 作業ノートの索引

| 日付 | ファイル | 題 | 関連 |
|---|---|---|---|
| 2026-12-04 | [montezuma_game_mechanics.md](montezuma_game_mechanics.md) | Montezuma's Revenge のゲームの仕組み | [Montezuma's Revenge](../../docs/wiki/concepts/subjects/montezuma_revenge.md) |
| 2026-12-04 | [rl_experiment_gpu_rental.md](rl_experiment_gpu_rental.md) | 強化学習実験向けの GPU レンタル | [Run 実行ユーザーガイド](../../docs/design/020_user_guide_run.jp.md) |
| 2026-12-05 | [self_imitation_memory.md](self_imitation_memory.md) | 自己模倣の記憶の持ち方の事例 | [RFD0201](../../docs/memo/0201_top_episode_memory_sil_lower_bound_10rfd.md)、[RFD0216](../../docs/memo/0216_top_episode_sail_form_10rfd.md)、[RFD0218](../../docs/memo/0218_top_episode_shorter_on_tie_10rfd.md)、[自己模倣による価値学習](../../docs/wiki/concepts/methods/self_imitation.md) |
| 2026-12-08 | [recent_history_and_replay_storage.md](recent_history_and_replay_storage.md) | 行動選択の側の直近の履歴と Replay の保存の持ち方の事例 | [RFD0142](../../docs/memo/0142_agent_prev_action_obs_10rfd.md)、[issue-20261122-4c0af5](../../docs/management/issues/issue-20261122-4c0af5.md) |
| 2026-12-09 | [batch_assembly_ownership.md](batch_assembly_ownership.md) | 学習用のバッチを作る手順を誰が束ねるかの事例 | [RFD0142](../../docs/memo/0142_agent_prev_action_obs_10rfd.md)、[issue-20261128-29cd97](../../docs/management/issues/issue-20261128-29cd97.md) |
| 2026-12-09 | [atari_life_loss_handling.md](atari_life_loss_handling.md) | Atari の学習で命を失うことの扱い | [Montezuma's Revenge](../../docs/wiki/concepts/subjects/montezuma_revenge.md) |
| 2026-12-11 | [distributional_rl_atari_scores.md](distributional_rl_atari_scores.md) | 分布型の価値学習の Atari の公開成績 | [τ配置とIQN比較](../../docs/wiki/concepts/methods/tau_sampling.md)、[Montezuma's Revenge](../../docs/wiki/concepts/subjects/montezuma_revenge.md) |
| 2026-12-12 | [invalid_action_masking.md](invalid_action_masking.md) | 価値ベースの学習で合法でない行動を外す事例 | [issue-20261212-eb08e5](../../docs/management/issues/issue-20261212-eb08e5.md) |
| 2026-12-13 | [turn_based_multi_agent_api.md](turn_based_multi_agent_api.md) | 交代で行動する複数 agent の Env の口の事例 | [issue-20261213-edb222](../../docs/management/issues/issue-20261213-edb222.md) |
| 2026-12-15 | [token_mask_and_pooling.md](token_mask_and_pooling.md) | 系列の空きを表すマスクの運び方と、まとめ方の事例 | [RFD0227](../../docs/memo/0227_embedding_lookup_and_token_mask_10rfd.md) |
| 2026-12-18 | [shared_weights.md](shared_weights.md) | 1 つの重みを複数の所で使うときの、書き方と数え方の事例 | [issue-20261217-8c0e5c](../../docs/management/issues/issue-20261217-8c0e5c.md) |
| 2026-12-19 | [per_importance_weight_normalization.md](per_importance_weight_normalization.md) | PERの重要度重みを何で割るか | [優先度付き経験再生（PER）](../../docs/wiki/concepts/methods/prioritized_replay.md) |
| 2026-12-26 | [value_network_placement.md](value_network_placement.md) | 状態価値を行動価値と別に学ぶとき、どの Network に置くかの事例 | [issue-20261226-51b760](../../docs/management/issues/issue-20261226-51b760.md) |
| 2026-12-28 | [cuda_transfer_completion.md](cuda_transfer_completion.md) | CPU から CUDA へ非同期転送した入力の再利用 | [issue-20261228-67333e](../../docs/management/issues/issue-20261228-67333e.md) |
| 2026-10-10 | [metrics_viewer_resolution_investigation_2026-10-10.md](metrics_viewer_resolution_investigation_2026-10-10.md) | Metrics Viewer の複数 Run 表示粒度の再現調査 | [Metrics Viewer の設計](../../docs/design/210_metrics_viewer.jp.md) |
