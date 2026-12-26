# 課題の一覧

道具が作り直す。手で直さない。既定は本版（次版・解決を除く）。

| ID | 状態 | WSJF | 待ち | 対象 | 工程 | 領域 | 分類 | 種類 | RFD | AIの判定 | 課題 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [issue-20261107-949e8a](issue-20261107-949e8a.md) | 対応中 | 5.0 | — | コード | その他 | 322_env_individual | Env | 機能追加 | [RFD0126](../../memo/0126_atari_ram_metric_distinct_and_bit_reducers_10rfd.md) | 残件無し | AtariのRAMメトリクスに値の種類数とビットを数える畳み方が無く、Montezumaの訪れた部屋の数や持ち物を記録できない |
| [issue-20261125-8eff2e](issue-20261125-8eff2e.md) | 対応中 | 5.0 | — | コード | 監査 | 321_agent_core | 学習基盤 | リファクタリング | [RFD0212](../../memo/0212_dqn_actor_learner_replay_refactors_10rfd.md) | 残件有り | DQN の Learner が、forward のあとに「価値の分解なら合わせた Q を作る」処理を 6 か所に条件つきで書き、同じ目的の DqnForwardExecutor と 2 つの道になっている |
| [issue-20261201-b30f2f](issue-20261201-b30f2f.md) | 対応中 | 3.5 | — | コード | 監査 | 312_util, 110_runner_app | 開発 | 不具合 | [RFD0214](../../memo/0214_core_tools_viewer_audit_fixes_10rfd.md) | 残件有り | Windows の非 ASCII workspace で標準出力の転送先ログだけがコードページに依存する |
| [issue-20261125-0e98cb](issue-20261125-0e98cb.md) | 対応中 | 3.0 | — | コード | 監査 | 321_agent_core | 学習基盤 | リファクタリング | [RFD0212](../../memo/0212_dqn_actor_learner_replay_refactors_10rfd.md) | 残件有り | UQE の τ の問い合わせと score の作り方が、行動選択の MakeUQEActionInfo と、skip・価値の分解のための関数に 2 回ずつ書かれ、探索の適用も 4 か所にある |
| [issue-20261111-61ad60](issue-20261111-61ad60.md) | 調査中 | 2.7 | — | コード | 実装 | 110_runner_app | 開発 | 調査 | — | 残件有り | GUI既定スイートのLogs折り返し整列テストが変更前から失敗する |
| [issue-20261117-eedd0c](issue-20261117-eedd0c.md) | 調査中 | 2.6 | — | コード | 実装 | 110_runner_app | UI | 不具合 | — | 残件無し | Evaluation Trace の単一行選択テストが合成ドラッグ後に失敗する |
| [issue-20261122-c1744a](issue-20261122-c1744a.md) | 対応中 | 2.6 | — | コード | RFD | 321_agent_core, 324_dqn | 学習基盤 | 機能改善 | [RFD0191](../../memo/0191_rnd_raw_error_and_recent_learning_10rfd.md) | 残件有り | RND と補助学習の設定キーが段階とモードの関係を表しておらず、warm-up の 1 つの件数が 2 つの待ちを束ねていて、設計文書 212 から設定と動きを引きにくい |
| [issue-20261218-454e5e](issue-20261218-454e5e.md) | 対応中 | 2.6 | — | ハーネス | RFD | 311_dev_tools | 開発 | 機能追加 | [RFD0231](../../memo/0231_housekeeping_consumer_candidates_10rfd.md) | 残件有り | anet-lab の housekeeping に、anet-lab を使う側のリポジトリが、anet-lab を書き換えずに自分の候補の行を足せる口が無い |
| [issue-20261125-a19ab8](issue-20261125-a19ab8.md) | 対応中 | 2.4 | — | ハーネス | ハーネス保守 | 311_dev_tools | 開発 | 機能改善 | — | 残件有り | AI の応答が今の決まりと成果物に沿う案に寄り、根本策や既存から外れる別案を、本筋と分けて示す場所が無い |
| [issue-20261125-5cef87](issue-20261125-5cef87.md) | 対応中 | 2.2 | — | コード | 監査 | 321_agent_core | 学習基盤 | リファクタリング | [RFD0212](../../memo/0212_dqn_actor_learner_replay_refactors_10rfd.md) | 残件有り | 価値の分解の目標値（MakeDecomposedTargets）が、RFD0125 で 1 か所にした Munchausen の評価と hard target の行動選択を写し、分布ごとの違いを quantile_mode の分岐で書いている |
| [issue-20261119-25e4d0](issue-20261119-25e4d0.md) | 調査中 | 2.0 | — | ハーネス | ハーネス保守 | 311_dev_tools | 開発 | 機能改善 | [RFD0198](../../memo/0198_reread_after_compaction_10rfd.md) | 残件有り | 会話が要約されたあと、続ける工程の手順を読み直さずに進めてしまう（読み直しを促す仕掛けが無い） |
| [issue-20261125-822a3e](issue-20261125-822a3e.md) | 対応中 | 1.6（引継ぎ） | — | ハーネス | ハーネス保守 | 311_dev_tools | 開発 | 機能改善 | [RFD0202](../../memo/0202_wiki_accumulate_and_lookup_10rfd.md) | 残件有り | wiki に知見が積み上がりにくく、引きにくい（質疑の答えを残す経路、題材をまたぐ知見、サーベイと公開実装の事例、「今の結論」と目録の長さ） |
| [issue-20261123-2cda10](issue-20261123-2cda10.md) | 調査中 | 1.5 | — | ハーネス | ハーネス保守 | 311_dev_tools | 開発 | 機能追加 | — | 判定不能 | レビューの出し方（2 モデルのクロスレビューを使うか、Claude 側を API とサブスクのどちらで動かすか、どのモデルを使うか）を切り替える設定が無く、そのたびに個人の CLAUDE.md・AGENTS.md・スキル・スクリプトの文面を書き換えている |
| [issue-20261130-eb5240](issue-20261130-eb5240.md) | 対応中 | 1.5 | — | コード | その他 | 318_rl_core, 324_dqn | アルゴリズム | 機能改善 | [RFD0218](../../memo/0218_top_episode_shorter_on_tie_10rfd.md) | 残件有り | 上位エピソード記憶の採用と入れ替えが報酬の回数と新しさだけで決まり、Montezuma で部屋 22 まで行ったゲームが骸骨の経路のゲームと同点で押し出され得て、下位の枠は最新の長いゲームで埋まる |
| [issue-20261104-52ffba](issue-20261104-52ffba.md) | 対応中 | 1.4 | — | ハーネス | ハーネス保守 | 311_dev_tools | 開発 | 機能改善 | — | 残件有り | 課題の仕組みに残る改善点をまとめて管理する（段階に分けた RFD の「実装済み」の時機ほか） |
| [issue-20261126-56483f](issue-20261126-56483f.md) | 対応中 | 1.3 | — | ハーネス | その他 | 311_dev_tools | 開発 | 機能追加 | [RFD0204](../../memo/0204_branch_merge_conflict_assist_10rfd.md) | 判定不能 | ブランチをまたぐマージの衝突（番号の重なり・wiki の追記・生成物）を、両側の内容と文脈を読んで解く AI の支援が無い |
| [issue-20261103-955e50](issue-20261103-955e50.md) | 調査中 | 1.2 | — | コード | RFD | 318_rl_core, 317_metrics, 110_runner_app, 311_dev_tools, 120_metrics_viewer | UI | 機能追加 | [RFD0081](../../memo/0081_evalpanel_episode_trace_10rfd.md) | 残件有り | EvalPanel のゲームを trace へ出す — dormant タグの trace を鏡写しインスタンスへ結び付け、trace 行の時刻で振り返る |
| [issue-20261226-51b760](issue-20261226-51b760.md) | 調査中 | 1.1 | — | コード | その他 | 324_dqn, 318_rl_core | アルゴリズム | 機能追加 | [RFD0235](../../memo/0235_state_value_network_10rfd.md) | 未確認 | DefaultDQNAgent に、外的報酬の割引収益（Monte Carlo Return）を予測する、Q から独立したスカラーの Value Head を追加する |
| [issue-20261103-23d185](issue-20261103-23d185.md) | 対応中 | 0.9 | — | ハーネス | RFD | 311_dev_tools | 開発 | 機能追加 | [RFD0187](../../memo/0187_issue_list_views_10rfd.md) | 残件有り | issue の一覧の見せ方（依存のツリー、スプレッドシート、見やすい表） |
| [issue-20261205-6727bc](issue-20261205-6727bc.md) | 対応中 | 0.8 | — | ハーネス | ハーネス保守 | 311_dev_tools | 開発 | 機能追加 | [RFD0219](../../memo/0219_wiki_summary_list_page_10rfd.md) | 残件有り | wiki のサマリを一覧するページが無く、Obsidian を使わない読み手がサマリを題名で探せない |
| [issue-20261220-b56fd0](issue-20261220-b56fd0.md) | 未着手 | 8.0 | — | コード | 監査 | 315_nn | 基盤 | 不具合 | — | 残件有り | TransformerEncoder の tf.nhead に 0 を指定すると構築時の検査でゼロ除算になる |
| [issue-20261225-fda0c4](issue-20261225-fda0c4.md) | 未着手 | 7.0 | — | コード | 監査 | 315_nn | 基盤 | 不具合 | — | 未確認 | ResBlock と TransformerEncoder が活性化・順序・正規化の未知の値を止めず、黙って別の構造の網を作る |
| [issue-20261225-020d4e](issue-20261225-020d4e.md) | 未着手 | 6.5 | — | コード | 監査 | 311_dev_tools | 開発 | 不具合 | — | 未確認 | Optuna の DropMerge 探索が書く NN の設定を Agent が読まず、どの試行も同じ網で動く |
| [issue-20261225-f8ca27](issue-20261225-f8ca27.md) | 未着手 | 6.5 | — | コード | 監査 | 316_config | 基盤 | 不具合 | — | 未確認 | コマンドラインの設定の上書きに空白が入ると、= の無い引数として黙って捨てられ、既定の値のまま Run が進む |
| [issue-20261201-fe9b95](issue-20261201-fe9b95.md) | 未着手 | 6.0 | — | コード | 監査 | 110_runner_app, 319_gui | UI | 不具合 | — | 残件有り | Runner の Close 後に予約済みのレイアウト処理が AUI 管理解除済みの frame に届く |
| [issue-20261213-ab6180](issue-20261213-ab6180.md) | 未着手 | 6.0 | — | ハーネス | 監査 | 311_dev_tools | 開発 | 不具合 | — | 残件有り | 課題メモの部分ステージで桁の足りない ID が複数の課題に一致する |
| [issue-20261213-ca9b61](issue-20261213-ca9b61.md) | 未着手 | 6.0 | — | 文書 | 監査 | 314_tensor | 基盤 | 不整合 | — | 残件有り | 設計155の GetAll の説明から空のときの例外と保存領域を再利用した後の扱いが抜けている |
| [issue-20261225-361932](issue-20261225-361932.md) | 未着手 | 6.0 | — | 文書 | 監査 | 317_metrics | 学習基盤 | 不整合 | — | 未確認 | 設計 140 と分析ガイド 030 の例が、2026-09 に eval_target へ改名した評価 tag の eval1 を使い、写した宣言は起動時に止まる |
| [issue-20261225-3f42ba](issue-20261225-3f42ba.md) | 未着手 | 6.0 | — | 文書 | 監査 | 314_tensor, 318_rl_core | 学習基盤 | 不整合 | — | 未確認 | CONTEXT.md の Forwarder・履歴開始の説明が、系列ストアが行ごとの履歴を持つ今の形と合わず、系列ストアの項も無い |
| [issue-20261225-4924db](issue-20261225-4924db.md) | 未着手 | 6.0 | — | コード | 監査 | 315_nn | 基盤 | 不整合 | — | 未確認 | 設計 130 と nn.txt が、読まれない設定キー net.body.[name].structure と、Network の入口に無い形・型の検査を案内している |
| [issue-20261225-713cbc](issue-20261225-713cbc.md) | 未着手 | 6.0 | — | 文書 | 監査 | 120_metrics_viewer | UI | 不整合 | — | 未確認 | 設計 210 と 040 の Viewer の起動手順が apps/runner から起動させ、Run が 1 つも出ず、リポジトリの外にタグセットとログを作る |
| [issue-20261225-8a5d1a](issue-20261225-8a5d1a.md) | 未着手 | 6.0 | — | 文書 | 監査 | 322_env_individual | Env | 不整合 | — | 未確認 | 設計 220 は Atari のプリセットの既定を v5_noop0 と書くが、出荷設定は 2026-08-27 から v5_noop30 で、設定の書き方の例も今の形と違う |
| [issue-20261225-ddebd1](issue-20261225-ddebd1.md) | 未着手 | 6.0 | — | コード | 監査 | 315_nn | 基盤 | 不具合 | — | 未確認 | ResBlock を pre で正規化ありにすると、入力とチャネル数が違う構成では 1 つ目の正規化の大きさが合わず構築できない |
| [issue-20261225-ef164c](issue-20261225-ef164c.md) | 未着手 | 6.0 | — | 文書 | 監査 | 320_env_core | Env | 不整合 | — | 未確認 | 設計 120 の EnvSpec の説明と Env 追加の確認事項に、観測の値のスケールの宣言が無く、135 への案内も無い |
| [issue-20261225-15fa1c](issue-20261225-15fa1c.md) | 未着手 | 5.5 | — | コード | 監査 | 315_nn | 開発 | リファクタリング | — | 未確認 | ResBlock の計算の順序（pre・post、shortcut、正規化の位置）を確かめるテストが無く、取り違えても全部のテストが通る |
| [issue-20261225-6d82b9](issue-20261225-6d82b9.md) | 未着手 | 5.5 | — | コード | 監査 | 322_env_individual | Env | 不具合 | — | 未確認 | DropMerge で合体の直後の DROP が SpawnBlocked になると、前の step の合体の点が終端の報酬にもう一度入る |
| [issue-20261225-7b26d2](issue-20261225-7b26d2.md) | 未着手 | 5.5 | — | コード | 監査 | 110_runner_app | UI | リファクタリング | — | 未確認 | 無人の Run を終える exp_exit_step・train_exit_step を Runner で動かして確かめるテストが無く、終わらない・保存しない壊れ方に気づけない |
| [issue-20261225-a0a921](issue-20261225-a0a921.md) | 未着手 | 5.5 | — | コード | 監査 | 321_agent_core, 324_dqn | 学習基盤 | リファクタリング | — | 未確認 | actor.[key].network = target の Actor が target network で行動することを確かめるテストが無く、取り違えても eval_target の成績が online の値になるだけで気づけない |
| [issue-20261123-abb245](issue-20261123-abb245.md) | 未着手 | 5.0 | — | ハーネス | 監査 | — | 開発 | 機能改善 | — | 判定不能 | docs/StampFly.md（約 100 KB）が 2026-08-23 から 3 か月、Git に追跡されないまま作業ツリーで書き足されている |
| [issue-20261213-073c53](issue-20261213-073c53.md) | 未着手 | 5.0 | — | コード | その他 | 110_runner_app | UI | 不具合 | — | 残件有り | View を登録していない Env で Runner を起動すると、TrainPanel と EvalPanel が nullptr の View を触って落ちる（View が無ければ WARN を出して続けたい） |
| [issue-20261220-166ad0](issue-20261220-166ad0.md) | 未着手 | 5.0 | — | 文書 | 監査 | 110_runner_app | UI | 不整合 | — | 残件有り | Runner の主画面は配布設定で Train、app.main_view 省略時は Eval になるが、設計 160 は既定を Train とだけ書いている |
| [issue-20261220-24ec89](issue-20261220-24ec89.md) | 未着手 | 5.0 | — | コード | その他 | 110_runner_app | UI | 不具合 | — | 残件有り | Runner の起動中に Shift か画面の左クリックで学習の一時停止を切り替えると、アクセス違反で落ちる |
| [issue-20261220-751aaa](issue-20261220-751aaa.md) | 未着手 | 5.0 | — | 文書 | 監査 | 324_dqn | アルゴリズム | 不整合 | — | 残件有り | 設計 200 の合法手の説明から、行動選択と学習で空のマスクを別に扱う理由をたどれない |
| [issue-20261220-b4ed7f](issue-20261220-b4ed7f.md) | 未着手 | 5.0 | — | 文書 | 監査 | 315_nn | 基盤 | 不整合 | — | 残件有り | 設計 130 の token マスクの説明から block ごとの扱いを決めた ADR 0111 にたどれない |
| [issue-20261220-e2c99e](issue-20261220-e2c99e.md) | 未着手 | 5.0 | — | コード | 監査 | 110_runner_app | UI | 不具合 | — | 残件有り | Runner の自動一時停止と Close が重なるとステータス欄の更新と学習終了が互いを待ち得る |
| [issue-20261220-e68c2f](issue-20261220-e68c2f.md) | 未着手 | 5.0 | — | 文書 | 監査 | 321_agent_core | 学習基盤 | 不整合 | — | 残件有り | 設計 110 の有効な行の説明から、受け手に検査を任せた ADR 0109 にたどれない |
| [issue-20261225-2ef8d8](issue-20261225-2ef8d8.md) | 未着手 | 5.0 | — | コード | 監査 | 316_config | 基盤 | 不具合 | — | 未確認 | コマンドラインの設定値に日本語などの ASCII 以外の文字があると、起動が止まるか、上書きが黙って捨てられる |
| [issue-20261225-611ea5](issue-20261225-611ea5.md) | 未着手 | 5.0 | — | コード | 監査 | 326_ppo | 開発 | リファクタリング | — | 未確認 | PPO の損失の合成・学習率・勾配の clip が、更新に実際に効いていることを確かめるテストが無く、効かなくなっても報告の値だけが正しく見える |
| [issue-20261225-820697](issue-20261225-820697.md) | 未着手 | 5.0 | — | コード | 監査 | 314_tensor | 基盤 | 不具合 | — | 未確認 | RND の観測の正規化で外れ値の除外を有効にすると、画像の観測では最初の外れ値で Run が止まる |
| [issue-20261225-9a41a0](issue-20261225-9a41a0.md) | 未着手 | 5.0 | — | 文書 | 監査 | 324_dqn | アルゴリズム | 不整合 | — | 残件有り | 設計 214 が PER の優先度に「下限と上限」を掛けると 2 か所で書くが、コードは per.eps を足し、上限は per.priority_clip.enabled が true のときだけ掛ける |
| [issue-20261225-ab2a5e](issue-20261225-ab2a5e.md) | 未着手 | 5.0 | — | コード | 監査 | 317_metrics | 学習基盤 | 不具合 | — | 未確認 | 日本語など ASCII 以外の文字を含むパスの workspace で画像メトリクスを有効にすると、動画の出力先が空になり、最初の画像で Run が止まる |
| [issue-20261225-b60c63](issue-20261225-b60c63.md) | 未着手 | 5.0 | — | コード | 監査 | 324_dqn | 基盤 | 不整合 | — | 未確認 | agent.txt の learner.replay_ratio の説明が「1 ステップあたりの更新回数」と書くが、実装は遷移 1 件あたりのサンプル数で、batch の大きさの分だけ食い違う |
| [issue-20261225-e6373d](issue-20261225-e6373d.md) | 未着手 | 5.0 | — | コード | 監査 | 120_metrics_viewer | UI | リファクタリング | — | 未確認 | Metrics Viewer で Metrics マスタの読み取りが途中で失敗したときの状態を確かめるテストが無く、完走した Run が再起動しても error のまま残る経路に気づけない |
| [issue-20261217-5ea80a](issue-20261217-5ea80a.md) | 未着手 | 4.7 | — | コード | その他 | 315_nn | 基盤 | 機能改善 | — | 残件有り | ネットの設定で、出力につながらない branch があっても知らせが出ない |
| [issue-20261225-26dcc4](issue-20261225-26dcc4.md) | 未着手 | 4.5 | — | コード | 監査 | 322_env_individual | Env | リファクタリング | — | 未確認 | LunarLander の着陸・墜落の終端と報酬の式・風を確かめるテストが無く、壊れてもテストが通る |
| [issue-20261225-64a55b](issue-20261225-64a55b.md) | 未着手 | 4.5 | — | コード | 監査 | 312_util | 基盤 | リファクタリング | — | 未確認 | 同じ run.seed から用途別の seed を導く式の値を固定するテストが無く、式が変わって同じ seed の Run が別物になっても気づけない |
| [issue-20261225-a47894](issue-20261225-a47894.md) | 未着手 | 4.5 | — | コード | 監査 | 110_runner_app | UI | 不具合 | — | 未確認 | Train View・Eval View を素早く 2 回クリックすると、2 回目が評価の再開・一時停止に回り、学習が止まったまま残る |
| [issue-20261225-f32961](issue-20261225-f32961.md) | 未着手 | 4.5 | — | コード | 監査 | 325_muzero | 学習基盤 | 不具合 | — | 未確認 | MuZero の Network の出力が NaN になると、探索が行動 -1 を選んで辺の配列を範囲外参照し、Release の Run が理由を出さずに落ちる |
| [issue-20261202-580f5d](issue-20261202-580f5d.md) | 未着手 | 4.3 | — | コード | 実装 | 311_dev_tools, 316_config | 開発 | 不具合 | — | 残件有り | 既定キー監査が Metrics Viewer の Python 代入 4 行を設定として誤検出する |
| [issue-20261225-c76634](issue-20261225-c76634.md) | 未着手 | 4.3 | — | コード | 監査 | 311_dev_tools | 開発 | リファクタリング | — | 未確認 | Optuna の道具の採点・seed の集約・重複の扱い・格子探索の再開を確かめるテストが無い |
| [issue-20261123-6b991d](issue-20261123-6b991d.md) | 未着手 | 4.0 | — | 文書 | 監査 | 311_dev_tools, 321_agent_core | 開発 | 調査 | — | 残件有り | 状態が中身と合わない課題が 3 件ある（対応中なのに実装計画も最近の作業も無い 23d185・52ffba、RFD が着手しないと書くのに未着手の 6f6c73） |
| [issue-20261125-fe014b](issue-20261125-fe014b.md) | 未着手 | 4.0 | — | コード | 監査 | 321_agent_core | 学習基盤 | 不具合 | — | 残件有り | 価値の分解の行動選択の診断（extrinsic_q_gap など）が、IQN の UQE では平均の Q ではなく risk の τ（全分布の問い合わせがあれば risk と全範囲を混ぜた τ）の平均で作られる |
| [issue-20261201-254e13](issue-20261201-254e13.md) | 未着手 | 4.0 | — | コード | 監査 | 315_nn, 324_dqn, 325_muzero, 326_ppo | 学習基盤 | リファクタリング | — | 残件有り | NN 構造図の同じ8設定を4つの Agent がそれぞれ列挙して読む |
| [issue-20261213-3a3761](issue-20261213-3a3761.md) | 未着手 | 4.0 | — | コード | 監査 | 311_dev_tools | 開発 | リファクタリング | — | 残件有り | 課題の area を検証するたびに分類ファイルを読み直して全パターンを組み立てる |
| [issue-20261213-ae1793](issue-20261213-ae1793.md) | 未着手 | 4.0 | — | ハーネス | 監査 | 311_dev_tools | 開発 | 不具合 | — | 残件有り | 課題メモの部分ステージで準備中に別途ステージされた本文が消える場合がある |
| [issue-20261220-af6f49](issue-20261220-af6f49.md) | 未着手 | 4.0 | — | コード | 監査 | 110_runner_app | UI | 不具合 | — | 残件有り | Evaluation Actions のヒストグラムで表示行数とビン数の積が int の上限を超える |
| [issue-20261225-1f5c99](issue-20261225-1f5c99.md) | 未着手 | 4.0 | — | コード | 監査 | 311_dev_tools | 開発 | リファクタリング | — | 未確認 | Run の形で書き出す Python の道具が 2 つとも書き手を自前で持ち、評価の名前の改名が片方にしか入っていない |
| [issue-20261225-336ad1](issue-20261225-336ad1.md) | 未着手 | 4.0 | — | コード | 監査 | 316_config, 317_metrics | 基盤 | 不具合 | — | 未確認 | 部品ごとの設定の記録が小数第 6 位で丸められ、1e-8 の設定が 0.0、6.25e-5 の学習率が 6.3e-05 と残る |
| [issue-20261225-536ec7](issue-20261225-536ec7.md) | 未着手 | 4.0 | — | コード | 監査 | 319_gui, 110_runner_app | UI | 不具合 | — | 残件有り | 浮動させた Evaluation View が、Trace から Live に戻しても選んだ行の絵と数値のまま残る（CartPole・GridMaze・ImageCls・LunarLander） |
| [issue-20261225-66f329](issue-20261225-66f329.md) | 未着手 | 4.0 | — | コード | 監査 | 311_dev_tools | 開発 | 不具合 | — | 未確認 | 定点統計の churn が改名をたどらず、移したファイルの変更回数を少なく数える |
| [issue-20261225-6c3a59](issue-20261225-6c3a59.md) | 未着手 | 4.0 | — | コード | 監査 | 314_tensor, 317_metrics | 学習基盤 | 不具合 | — | 未確認 | HeatMap 型の画像メトリクスが flags・image_width・image_height を捨て、MeanMode と書いた PER の優先度の図を合計で描く |
| [issue-20261225-8b0003](issue-20261225-8b0003.md) | 未着手 | 4.0 | — | コード | 監査 | 314_tensor | 基盤 | 不具合 | — | 未確認 | 定数の観測の正規化では成立しない統計（obs_norm.count など 4 つ）が、NaN でなく 0 と記録される |
| [issue-20261225-d37882](issue-20261225-d37882.md) | 未着手 | 4.0 | — | コード | 監査 | 320_env_core | Env | リファクタリング | — | 未確認 | 複数 lane の Run が使う BatchEnvBuilder のスレッドプールの経路（自動の worker 数と、worker の優先度を下げる処理）を確かめるテストが無い |
| [issue-20261225-da79ac](issue-20261225-da79ac.md) | 未着手 | 4.0 | — | コード | 監査 | 321_agent_core, 324_dqn, 318_rl_core | 学習基盤 | 不具合 | — | 未確認 | 重みの写しを持ち同期の周期を持たない Actor を学習に使うと、DQN 系は初期の重みのまま行動し続け、ERROR も WARN も出ない |
| [issue-20261225-eedfe8](issue-20261225-eedfe8.md) | 未着手 | 4.0 | — | コード | 監査 | 322_env_individual, 324_dqn, 315_nn, 326_ppo | 学習基盤 | 不整合 | — | 未確認 | 用語集が避ける語にした「尺度」「プロトコルプリセット」「継続長」が、現用の設計文書・トピック別まとめ・コードのコメントに残る |
| [issue-20261123-b73a41](issue-20261123-b73a41.md) | 未着手 | 3.7 | — | ハーネス | 監査 | — | 開発 | 機能改善 | — | 残件有り | 実験記録の本文に名前の出る学習 Run のうち、実効 config が複製されていないものがある（KFM の RND 誤差の記録で 13 本、LunarLander の TempoRL の記録で 12 本ほか） |
| [issue-20261213-52f01c](issue-20261213-52f01c.md) | 未着手 | 3.7 | — | コード | RFD | 324_dqn, 321_agent_core | 学習基盤 | 不具合 | — | 残件有り | 写しを持つ Actor の Trace の採点が、ロックを取らずに学習側の内的報酬スケーラを読む |
| [issue-20261220-bfbc4b](issue-20261220-bfbc4b.md) | 未着手 | 3.7 | — | コード | 監査 | 321_agent_core, 324_dqn | アルゴリズム | 不具合 | — | 残件有り | DQN の学習回数を数える値が単精度で増減しなくなり、更新が始まらないかループを抜けられない |
| [issue-20261111-9e6e27](issue-20261111-9e6e27.md) | 未着手 | 3.6 | — | コード | RFD | 110_runner_app | UI | 機能改善 | — | 残件有り | 無人で走るRun（番号付きbat）でWARNに気づけない |
| [issue-20261123-7bc755](issue-20261123-7bc755.md) | 未着手 | 3.5 | — | 文書 | 監査 | 110_runner_app, 319_gui | 開発 | 調査 | — | 残件有り | Logs の折り返し整列テストの失敗を 2 件の課題が扱い、調査中の 61ad60 は原因未特定のまま、RFD0113 の 15f115 が同じ失敗の原因と直す場所を特定している |
| [issue-20261123-ad7829](issue-20261123-ad7829.md) | 未着手 | 3.5 | — | コード | 監査 | 318_rl_core, 317_metrics | 学習基盤 | リファクタリング | — | 残件有り | Runner の counts と scalar の鍵に、一度も進まない sim_step と、reward・reward_ema と同じ値を返す別名 train_reward・train_reward_ema が残る |
| [issue-20261125-29c3b2](issue-20261125-29c3b2.md) | 未着手 | 3.5 | — | コード | 監査 | 317_metrics, 318_rl_core | 学習基盤 | 不整合 | — | 残件有り | metrics.graph の宣言の文法が設計140 に無く、実装は未知の @ や $ の語を黙って捨て、interval を両方 0 以下にすると黙って 1000 step ごとになる |
| [issue-20261125-3cb74a](issue-20261125-3cb74a.md) | 未着手 | 3.5 | — | コード | 監査 | 321_agent_core | 学習基盤 | 不具合 | — | 残件有り | 価値の分解の split（feature_gradient=split）で勾配ノイズの指標を購読すると、内的の Head の state が外的の optimizer に無いため Adam 版が常に未成立になり、ERROR も WARN も無く tag が欠ける |
| [issue-20261201-a79486](issue-20261201-a79486.md) | 未着手 | 3.5 | — | コード | 監査 | 316_config, 320_env_core | 基盤 | 不具合 | — | 残件有り | Env 別の設定記録で浮動小数点数の有効桁が失われる |
| [issue-20261213-5a25bc](issue-20261213-5a25bc.md) | 未着手 | 3.5 | — | ハーネス | 監査 | 311_dev_tools | 開発 | 機能改善 | — | 残件有り | 部分ステージ後に同じ行を直すと統計の変更行数が二重に積み上がる |
| [issue-20261220-61a5db](issue-20261220-61a5db.md) | 未着手 | 3.5 | — | 文書 | 監査 | 318_rl_core | 学習基盤 | 不整合 | — | 残件有り | 設計 150 から上書き後の抽選範囲と履歴開始を決めた ADR にたどれず、旧容量式に改訂の注記が無い |
| [issue-20261220-9a29ca](issue-20261220-9a29ca.md) | 未着手 | 3.5 | — | コード | 監査 | 120_metrics_viewer | UI | 不具合 | — | 残件有り | Metrics Viewer で初回の取得に失敗すると Auto Reload が成功しても Error 表示が消えない |
| [issue-20261225-0a27d7](issue-20261225-0a27d7.md) | 未着手 | 3.5 | — | コード | 監査 | 322_env_individual | Env | 不具合 | — | 未確認 | DropMergeEnv が seed_mode と action_mode の未知の値を別の方式で黙って動かし、drop_probs の要素の数も確かめない |
| [issue-20261225-38f791](issue-20261225-38f791.md) | 未着手 | 3.5 | — | コード | 監査 | 314_tensor | 基盤 | 不具合 | — | 未確認 | 報酬スケーラが clip_range・epsilon・reference_q_std の値域を検査せず、0 や負の値で報酬が全部 0 か NaN になる |
| [issue-20261225-8d5d24](issue-20261225-8d5d24.md) | 未着手 | 3.5 | — | コード | 監査 | 320_env_core | Env | リファクタリング | — | 未確認 | Env の基底が値の問い合わせ 3 つ（GetScalar・GetTensor・GetTensorVector）に既定を持たず、Env を 1 つ足すたびに nullopt を返すだけの関数を書く（23 の型で 57 個） |
| [issue-20261225-9f08f6](issue-20261225-9f08f6.md) | 未着手 | 3.5 | — | コード | 監査 | 326_ppo | 学習基盤 | 不具合 | — | 未確認 | PPO を checkpoint から引き継ぐと、重み減衰と adam_eps が保存した側の値に黙って戻り、今の設定が効かない |
| [issue-20261115-e5a0eb](issue-20261115-e5a0eb.md) | 未着手 | 3.4 | — | コード | RFD | 315_nn, 321_agent_core, 317_metrics | 学習基盤 | 性能改善 | — | 残件有り | 可塑性メトリクスの計算が、500 learn step ごとにメインスレッドで約 2 秒走り、その間は学習が止まる |
| [issue-20261103-1beaf9](issue-20261103-1beaf9.md) | 未着手 | 3.3 | — | コード | 監査 | 318_rl_core | 学習基盤 | 不具合 | — | 残件有り | PipelineTrainRunnerのイベントで、経験と学習結果が1 stepずれた組になる |
| [issue-20261123-c455b5](issue-20261123-c455b5.md) | 未着手 | 3.3 | — | コード | 実装 | 311_dev_tools, 110_runner_app | 開発 | 不具合 | — | 残件有り | 既定のスイートの batchrun_fatal_error_handling_test が、前の Run の重みを読む段を持つキューを既定にした bat で、重みが無い段を失敗に数えて落ちる |
| [issue-20261125-16374e](issue-20261125-16374e.md) | 未着手 | 3.3 | — | コード | 監査 | 321_agent_core, 318_rl_core | 学習基盤 | 不具合 | — | 残件有り | checkpoint の読み込みが parameter の device と形を今の Network と突き合わせず、CUDA で保存したものを agent.device=cpu で読むと Network が CUDA に載ったままになる（最初の forward で落ちる見込み） |
| [issue-20261201-b5b576](issue-20261201-b5b576.md) | 未着手 | 3.3 | — | コード | 監査 | 317_metrics | 学習基盤 | 不具合 | — | 残件有り | 異なる画像タグが同じファイル名に変換され、PNG・動画・設定が衝突する |
| [issue-20261220-28302b](issue-20261220-28302b.md) | 未着手 | 3.3 | — | コード | 監査 | 324_dqn | 学習基盤 | 不具合 | — | 残件有り | ImageCls の CutMix が同じデバイス上の経験の画像を書き換え、学習後の通知に混合後の画像が渡る |
| [issue-20261225-45410a](issue-20261225-45410a.md) | 未着手 | 3.3 | — | コード | 監査 | 317_metrics, 110_runner_app | 学習基盤 | 不具合 | — | 残件有り | 動画の ffmpeg を起動している間に Runner を閉じると、学習スレッドとメインスレッドが互いを待ち、応答なしのまま終わらない |
| [issue-20261103-3e1cf6](issue-20261103-3e1cf6.md) | 未着手 | 3.0 | — | コード | RFD | 322_env_individual | Env | 機能追加 | [RFD0085](../../memo/0085_dropmerge_eval_score_axes_10rfd.md) | 残件有り | DropMerge の評価スコア（本家互換スコアほか複数の軸） |
| [issue-20261103-c8fb06](issue-20261103-c8fb06.md) | 未着手 | 3.0 | — | コード | RFD | 312_util, 110_runner_app | 基盤 | 機能改善 | [RFD0071](../../memo/0071_uncaught_fatal_visibility_10rfd.md) | 残件有り | RFD0071: 捕まらない fatal の可視化（worker catch・set_terminate・エラーログ write-through） |
| [issue-20261111-006d9a](issue-20261111-006d9a.md) | 未着手 | 3.0 | — | コード | 監査 | 320_env_core | 学習基盤 | リファクタリング | — | 残件有り | env.cpp で lane 1 本分の Reset・Step の結果を書き込む処理が 4 か所に写され、GetAuxDataList も 3 つあり、数え方と範囲の外の扱いが食い違っている |
| [issue-20261111-3986b7](issue-20261111-3986b7.md) | 未着手 | 3.0 | — | ハーネス | ハーネス保守 | 311_dev_tools | 開発 | 機能改善 | — | 残件有り | テストを回す範囲・回数と、テストの控え・ログの置き場の決まりが無く、実装の時間と .scratch が膨らむ |
| [issue-20261111-585e60](issue-20261111-585e60.md) | 未着手 | 3.0 | — | コード | 監査 | 318_rl_core, 321_agent_core, 315_nn, 110_runner_app | 基盤 | リファクタリング | — | 残件有り | 名前やコメントが実際の動きと合わない関数・クラス・設定項目がある（BatchState の IsDone、DefaultAgentFactory、NetworkGraphVizConfig の 2 項目、Runner の 4 関数） |
| [issue-20261111-ea3483](issue-20261111-ea3483.md) | 未着手 | 3.0 | — | コード | 監査 | 318_rl_core | 学習基盤 | リファクタリング | — | 残件有り | scalar メトリクスの Observer が、イベントの中身を 6〜9 個の引数にばらして 3 段持ち回り、同じ 8 引数のコンストラクタを 4 回書いている |
| [issue-20261123-6ffe02](issue-20261123-6ffe02.md) | 未着手 | 3.0 | — | 文書 | 監査 | 318_rl_core, 317_metrics | 学習基盤 | 調査 | — | 残件有り | scalar メトリクスの Observer の 8 引数のコンストラクタと Parsed の struct を、cfe994 と ea3483 の 2 件が別々の直し方で扱っている |
| [issue-20261201-e77032](issue-20261201-e77032.md) | 未着手 | 3.0 | — | コード | 監査 | 324_dqn, 314_tensor | 学習基盤 | リファクタリング | — | 残件有り | RND の rollout 抽選で各サンプルの通し番号を分解して直後に同じ番号へ戻している |
| [issue-20261202-bc977d](issue-20261202-bc977d.md) | 未着手 | 3.0 | — | コード | RFD | 317_metrics, 110_runner_app | 学習基盤 | 不整合 | — | 残件有り | メトリクスの設定の @full の Q の最大の tag が 11_qmax_mean で、@baseline の 11_q_max_mean と表記が食い違う |
| [issue-20261207-3a0171](issue-20261207-3a0171.md) | 未着手 | 3.0 | — | コード | その他 | 324_dqn, 316_config | 学習基盤 | 不具合 | — | 残件有り | 楽観ターゲットのとき、設定の写しにターゲットの方策の spatial.enabled = true と行動側の段々の値が載るが、実際は段々を切って動く |
| [issue-20261216-6d8842](issue-20261216-6d8842.md) | 未着手 | 3.0 | — | コード | 監査 | 324_dqn | 基盤 | リファクタリング | — | 残件有り | 割引収益を目標に使う機能の前提の検査 3 つが、DefaultDQN の設定のコンストラクタに SAIL 項用と上位エピソード記憶用の 2 組で直に書かれている |
| [issue-20261216-9ca620](issue-20261216-9ca620.md) | 未着手 | 3.0 | — | コード | 監査 | 324_dqn, 321_agent_core | 基盤 | リファクタリング | — | 残件有り | SAIL 項と上位エピソード記憶の設定キー 22 件の読み取りが、DefaultDQN と Rainbow の設定に同じ並びで 2 つあり、キーを足すたびに両方を直している |
| [issue-20261220-1c0a18](issue-20261220-1c0a18.md) | 未着手 | 3.0 | — | 文書 | 監査 | 120_metrics_viewer | UI | 不整合 | — | 残件有り | 設計 210 の問い合わせの分離・自動配色・タグセット・設定表に対応する ADR へのリンクが無い |
| [issue-20261220-b2f458](issue-20261220-b2f458.md) | 未着手 | 3.0 | — | コード | 監査 | 110_runner_app | UI | 不具合 | — | 残件有り | Evaluation Actions のヒストグラムで大きな一定の Q 値が NaN のビン番号を生む |
| [issue-20261220-fff6bc](issue-20261220-fff6bc.md) | 未着手 | 3.0 | — | コード | 監査 | 318_rl_core | 学習基盤 | 不具合 | — | 残件有り | PER の優先度を更新した後に、並行して読んだ古い可視化データが新しい版のキャッシュに戻る |
| [issue-20261225-0f8054](issue-20261225-0f8054.md) | 未着手 | 3.0 | — | コード | 監査 | 320_env_core | Env | 不具合 | — | 未確認 | env.worker_type の未知の値がエラーにならずスレッドプールで動き、順次実行のときは env.worker_threads の範囲外の値も通る |
| [issue-20261225-2acb1b](issue-20261225-2acb1b.md) | 未着手 | 3.0 | — | コード | 監査 | 110_runner_app | UI | 不具合 | — | 未確認 | HeatMap の pane を閉じても Observer が外れず、10 learn step ごとの推論と動画の記録が Run の終わりまで続く |
| [issue-20261225-467068](issue-20261225-467068.md) | 未着手 | 3.0 | — | コード | 監査 | 311_dev_tools | 開発 | 不具合 | — | 未確認 | MLflow bridge が、設定の控えの無い Run が 1 つあると、ほかの Run も取り込まずに止まる |
| [issue-20261225-49cbd1](issue-20261225-49cbd1.md) | 未着手 | 3.0 | — | 文書 | 監査 | 317_metrics | 学習基盤 | 不整合 | — | 未確認 | 設計 140 に画像メトリクス（metrics.image）の設定の説明が無く、interval の数え方が型ごとに train_step・learn_step・エピソードと違うことをコードからしか知れない |
| [issue-20261225-5a43be](issue-20261225-5a43be.md) | 未着手 | 3.0 | — | コード | 監査 | 325_muzero | 学習基盤 | 不具合 | — | 未確認 | MuZero の Replay と Learner の設定に値域と組み合わせの検査が無く、一度も学習しない Run や勾配の向きが逆の Run が、何も知らせずに最後まで進む |
| [issue-20261225-680942](issue-20261225-680942.md) | 未着手 | 3.0 | — | コード | 監査 | 325_muzero | 学習基盤 | 不具合 | — | 未確認 | MuZeroAgent.model.structure.* の 6 キーは読まれるだけで Network に使われず、書き換えても構造が変わらないまま、効いた設定として記録に残る |
| [issue-20261225-8b748d](issue-20261225-8b748d.md) | 未着手 | 3.0 | — | 文書 | 監査 | 322_env_individual | Env | 不整合 | — | 未確認 | 設計 120 に DropMerge の終わり方ごとの終端・打ち切りと罰の説明が無く、無操作を敗着と決めた ADR 0014 と報酬の置き場所を決めた ADR 0106 にたどれない |
| [issue-20261225-8e070d](issue-20261225-8e070d.md) | 未着手 | 3.0 | — | コード | 監査 | 314_tensor | 基盤 | リファクタリング | — | 未確認 | 汎用の ForwarderBuilder が RL の依頼の種類の名前を見て、系列の範囲を部品に聞くかどうかを決めている |
| [issue-20261225-a94e46](issue-20261225-a94e46.md) | 未着手 | 3.0 | — | コード | 監査 | 318_rl_core, 324_dqn | 学習基盤 | リファクタリング | — | 未確認 | Replay の報酬成分を「先頭のスカラー」と「残りの配列」に分けて持つので、収益と割引の計算が型 4 つと処理 8 か所で 2 通りずつ書かれている |
| [issue-20261225-de16f8](issue-20261225-de16f8.md) | 未着手 | 3.0 | — | コード | 監査 | 312_util | 基盤 | 不具合 | — | 未確認 | Windows のユーザー名がコードページで表せない文字を含むと、アプリのデータの置き場を誤って作り、Runner が起動できない |
| [issue-20261225-ff5f0b](issue-20261225-ff5f0b.md) | 未着手 | 3.0 | — | コード | 監査 | 312_util | 基盤 | 不具合 | — | 未確認 | workspace か runs が別ドライブを指すジャンクションだと、runs_dir が空だという的外れなエラーで起動が止まる |
| [issue-20261103-9df5c5](issue-20261103-9df5c5.md) | 未着手 | 2.7 | — | コード | RFD | 318_rl_core, 110_runner_app, 314_tensor | 学習基盤 | 不具合 | [RFD0146](../../memo/0146_notifier_scoped_detach_10rfd.md) | 残件有り | Notifier::AttachScoped の Detach 契約修復 — wrapper ハンドルを返す |
| [issue-20261107-16ffd8](issue-20261107-16ffd8.md) | 未着手 | 2.7 | — | コード | RFD | 318_rl_core, 322_env_individual, 110_runner_app | 学習基盤 | 不整合 | — | 残件有り | ERROR のログを出したあとも Run を止めずに続ける箇所（Env・Agent の作成失敗、DropMerge の果物の範囲外）が Fail-Fast 原則と合わない |
| [issue-20261111-15ba39](issue-20261111-15ba39.md) | 未着手 | 2.7 | — | コード | 監査 | 110_runner_app | UI | リファクタリング | — | 残件有り | EvalPanel のモデル同期が mode を文字列のまま step ごとに解釈し直し、EvalTracePanel は pane の開閉から導ける active_ を 4 通りの問い合わせで合わせている |
| [issue-20261111-17fea4](issue-20261111-17fea4.md) | 未着手 | 2.7 | — | コード | 監査 | 324_dqn, 321_agent_core | 学習基盤 | リファクタリング | — | 残件有り | 方策の種類（policy_type）と分布の表し方（quantile_mode）を文字列のまま持ち回り、数字の別名の受け付け方が関数ごとに違う |
| [issue-20261111-52ed74](issue-20261111-52ed74.md) | 未着手 | 2.7 | — | コード | 監査 | 315_nn, 321_agent_core | 学習基盤 | リファクタリング | — | 残件有り | 可塑性指標の一覧と重みノルムのキーの並びを、nn・DQN・ImageCls の 5〜6 か所で手で合わせている |
| [issue-20261111-6c0bf1](issue-20261111-6c0bf1.md) | 未着手 | 2.7 | — | コード | 監査 | 322_env_individual | Env | リファクタリング | — | 残件有り | GridMazeEnv が毎 step 変わらない盤面を 1 マスずつ tensor へ書き直し、成功と穴落ちを報酬の値と設定の値が等しいかで判定している |
| [issue-20261111-c90df5](issue-20261111-c90df5.md) | 未着手 | 2.7 | — | コード | 監査 | 319_gui | UI | リファクタリング | — | 残件有り | ForwardedMouseEvent と ForwardedKeyEvent、Panel::OnMouse と OnKey が、型の名前だけ違う写しになっている |
| [issue-20261111-cdc102](issue-20261111-cdc102.md) | 未着手 | 2.7 | — | コード | 監査 | 316_config, 315_nn, 324_dqn | 基盤 | リファクタリング | — | 残件有り | WeightInitConfig などの設定の部品に読み取りの口が無く、使う側が 1 キーずつ読むので、同じ 6〜8 行が十数か所にあり、読み方も食い違っている |
| [issue-20261216-93602f](issue-20261216-93602f.md) | 未着手 | 2.7 | — | コード | 監査 | 324_dqn | 学習基盤 | リファクタリング | — | 残件有り | 偽の行がある経験で、DefaultDQN が、観測だけ有効な行に詰め、報酬や開始の印は全行のままの BatchExperience を作り、内的報酬の処理へ渡している |
| [issue-20261220-04b4e0](issue-20261220-04b4e0.md) | 未着手 | 2.7 | — | コード | 監査 | 321_agent_core, 324_dqn | 学習基盤 | リファクタリング | — | 残件有り | DQN の PER 設定 9 件を DefaultDQN と Rainbow がそれぞれ列挙して読む |
| [issue-20261220-ed770e](issue-20261220-ed770e.md) | 未着手 | 2.7 | — | コード | 監査 | 318_rl_core | 学習基盤 | 不具合 | — | 残件有り | PER で有限の優先度を α 乗すると float の範囲を超え、抽選確率と重要度重みが NaN になり得る |
| [issue-20261225-09fc48](issue-20261225-09fc48.md) | 未着手 | 2.7 | — | コード | 監査 | 316_config, 324_dqn, 325_muzero, 326_ppo | 基盤 | リファクタリング | — | 未確認 | 設定の値域と選択肢の検査を書く共通の関数が core に無く、DQN・PPO・ImageCls・MuZero・正規化の部品が別々に書いている |
| [issue-20261225-4b27c4](issue-20261225-4b27c4.md) | 未着手 | 2.7 | — | コード | 監査 | 315_nn | 基盤 | リファクタリング | — | 未確認 | NN の block の列を順に実行する関数が token のマスクの追跡も受け持ち、省略できる 4 つのポインタ引数と 2 本の状態を手で揃えている |
| [issue-20261225-ab437f](issue-20261225-ab437f.md) | 未着手 | 2.7 | — | コード | 監査 | 322_env_individual | Env | リファクタリング | — | 未確認 | Atari のゲーム 1 回分の統計に持ち主が無く、1 つ足すと 10 か所を直し、soft reset の FIRE でゲームが始まり直すと値ごとに違うゲームの集計になる |
| [issue-20261225-d825ae](issue-20261225-d825ae.md) | 未着手 | 2.7 | — | コード | 監査 | 120_metrics_viewer | UI | リファクタリング | — | 未確認 | Metrics Viewer の取り込みで、変化の有無の判定を IngestScheduler と MetricsIngestor の 2 か所が持ち、後者の近道は製品の経路でほぼ当たらない |
| [issue-20261226-cfa28e](issue-20261226-cfa28e.md) | 未着手 | 2.7 | — | コード | RFD | 311_dev_tools, 316_config | 開発 | 不整合 | — | 未確認 | 設定のエラー文を検査する道具（RFD0194）の期待の一覧が、今のコードと 66 組ずれていて、完全キーの抜けを見分けられない |
| [issue-20261108-06a3f0](issue-20261108-06a3f0.md) | 未着手 | 2.6 | — | コード | その他 | 316_config, 322_env_individual | 基盤 | リファクタリング | [RFD0118](../../memo/0118_atari_run_profile_flatten_10rfd.md) | 残件有り | Atari.txt の本流（サンプル効率優先・実時間優先）が Run プロファイル 11〜14 個の連結と本体の A2 の行と bat の引数の重ね合わせで定義され、人が読んで構成を理解できない |
| [issue-20261108-f0f243](issue-20261108-f0f243.md) | 未着手 | 2.6 | — | コード | RFD | 316_config, 322_env_individual | 基盤 | リファクタリング | [RFD0118](../../memo/0118_atari_run_profile_flatten_10rfd.md) | 残件有り | Atari の Run プロファイルの整理（本流を 1 つの平らなプロファイルにする） |
| [issue-20261103-b2a0b1](issue-20261103-b2a0b1.md) | 未着手 | 2.5 | — | コード | 監査 | 318_rl_core | 学習基盤 | 不具合 | — | 残件有り | ActionSpec::GetShapeが連続行動で次元数ぶんの1を並べた形を返す |
| [issue-20261103-7c9a70](issue-20261103-7c9a70.md) | 未着手 | 2.5 | — | コード | 監査 | 316_config | 基盤 | 不整合 | [RFD0181](../../memo/0181_config_file_layout_10rfd.md) | 残件有り | Agentの切替プロファイル@fast/@balance/@heavyがcommon.txtにあり、020 §3.6の表（agent.txtの役割）と食い違う |
| [issue-20261123-6bb71d](issue-20261123-6bb71d.md) | 未着手 | 2.5 | — | コード | 監査 | 315_nn, 321_agent_core, 317_metrics | 学習基盤 | 不整合 | — | 残件有り | コードの名前・エラー文・メトリクスの tag に CONTEXT.md の避ける語（feature key・mean Q・action churn）が残り、エラー文は実在しない設定キー名 feature_key を示す |
| [issue-20261123-a45289](issue-20261123-a45289.md) | 未着手 | 2.5 | — | 文書 | 監査 | 316_config, 322_env_individual | 基盤 | 調査 | — | 残件有り | RFD0118（Atari の Run プロファイルの整理）を指す課題が、題材の 06a3f0 と RFD の仕事の f0f243 の 2 件あり、範囲が同じで重なっている |
| [issue-20261123-b25c2b](issue-20261123-b25c2b.md) | 未着手 | 2.5 | — | 文書 | 監査 | — | アルゴリズム | 調査 | — | 残件有り | docs/memo.txt にアルゴリズムの思いつき 2 件が、課題にも wiki にも載らないまま 2026-05 から置かれている |
| [issue-20261220-bfdee6](issue-20261220-bfdee6.md) | 未着手 | 2.5 | — | コード | 監査 | 120_metrics_viewer | UI | 不具合 | — | 残件有り | Metrics Viewer で取得中に Workspace の切り替えに失敗すると読み込み表示が残る |
| [issue-20261225-cceee1](issue-20261225-cceee1.md) | 未着手 | 2.5 | — | コード | 監査 | 319_gui, 322_env_individual | UI | リファクタリング | — | 未確認 | 行動の名前を画面に出す仕組みが Env の View ごとに 3 通りあり、DropMerge と GridMaze は Env の行動の一覧を View に書き写している |
| [issue-20261225-df5bc4](issue-20261225-df5bc4.md) | 未着手 | 2.5 | — | コード | 監査 | 325_muzero | 学習基盤 | リファクタリング | — | 未確認 | MuZero の割引率が mcts.discount と buffer.gamma の 2 つの設定キーに分かれ、片方だけ変えると探索と学習が違う割引率で進む |
| [issue-20261118-dc5de3](issue-20261118-dc5de3.md) | 未着手 | 2.4 | — | コード | その他 | 317_metrics, 110_runner_app | 基盤 | 機能改善 | — | 残件有り | Atari の Run の列ごとにメトリクスの組と tag がずれ、本線・Taiga 寄せ・易しいゲームの Run どうしを Viewer で重ねて比べられない |
| [issue-20261120-7ac5fa](issue-20261120-7ac5fa.md) | 未着手 | 2.4 | — | コード | 実装 | 110_runner_app, 324_dqn | UI | 不具合 | — | 残件有り | IQN の学習中に HeatMap を既定の選択で開くと taus の不足で Run が停止する |
| [issue-20261103-e6dbb4](issue-20261103-e6dbb4.md) | 未着手 | 2.3 | — | コード | 監査 | 317_metrics | UI | リファクタリング | — | 残件有り | HeatMapとTimeHeatMapのRenderRawが値レンジ・サンプル配置・画像生成を重複して持ち、既に食い違っている |
| [issue-20261103-34d35d](issue-20261103-34d35d.md) | 未着手 | 2.3 | — | コード | RFD | 318_rl_core | 学習基盤 | 不具合 | [RFD0177](../../memo/0177_episode_end_read_semantics_10rfd.md) | 残件有り | `@episode_end` で読む値を、どの target でもそのエピソードの値にそろえる |
| [issue-20261111-360278](issue-20261111-360278.md) | 未着手 | 2.3 | — | コード | 監査 | 110_runner_app | UI | リファクタリング | — | 残件有り | Runner のパネルに描画と表の写しがある（GL キャンバスへ画像を貼る一式が 2 パネルに同文、EvalTracePanel の行の探索 8 か所と再生ツールの並び 3 か所） |
| [issue-20261113-b96b2c](issue-20261113-b96b2c.md) | 未着手 | 2.3 | — | コード | RFD | 324_dqn, 314_tensor | 学習基盤 | 機能改善 | — | 残件有り | 観測の正規化の統計が checkpoint に保存されず、統計を使う構成では checkpoint 引き継ぎのたびに 0 から始まる |
| [issue-20261201-04e3b4](issue-20261201-04e3b4.md) | 未着手 | 2.3 | — | コード | 監査 | 326_ppo | アルゴリズム | リファクタリング | — | 残件有り | PPO の rollout 末尾で打ち切ると全 lane の次観測を2回 Forward する |
| [issue-20261201-06f84b](issue-20261201-06f84b.md) | 未着手 | 2.3 | — | コード | 監査 | 318_rl_core, 324_dqn | 学習基盤 | リファクタリング | — | 残件有り | 上位エピソード記憶でコピーできる末尾の長さを Replay と呼び出し側が別々に決める |
| [issue-20261201-bdf47c](issue-20261201-bdf47c.md) | 未着手 | 2.3 | — | コード | 監査 | 311_dev_tools | 開発 | 調査 | — | 残件有り | ブランチのマージで移動前の wiki へのリンクを探す範囲を絞れるか調べる |
| [issue-20261202-44ff00](issue-20261202-44ff00.md) | 未着手 | 2.3 | — | コード | 実装 | 311_dev_tools, 324_dqn | 開発 | 不具合 | — | 残件無し | Replay の先読み中に、記憶の行の優先度更新を調べる DQN テストがまれに失敗する |
| [issue-20261202-881930](issue-20261202-881930.md) | 未着手 | 2.3 | — | コード | 実装 | 311_dev_tools | 開発 | 不具合 | — | 残件有り | 先行する非同期ログが core のログ件数テストに混ざる |
| [issue-20261212-371793](issue-20261212-371793.md) | 未着手 | 2.3 | — | ハーネス | RFD | 311_dev_tools | 開発 | 機能追加 | — | 残件有り | クラス構成の指針（9 行と、口の切れ目を確かめる 5 つの問い）が RFD0142 の材料の節にしか無く、実装のレビュー観点と RFD のグリルの決まりに置かれていない |
| [issue-20261213-9798ca](issue-20261213-9798ca.md) | 未着手 | 2.3 | — | コード | 実装 | 311_dev_tools, 324_dqn | 開発 | 調査 | — | 残件有り | DQN の actor_beta テストで外的報酬だけの行動と内的報酬を含む行動が全 64 行で一致し、検査が失敗することがある |
| [issue-20261213-e51fdd](issue-20261213-e51fdd.md) | 未着手 | 2.3 | — | ハーネス | 監査 | 311_dev_tools | 開発 | リファクタリング | — | 残件有り | 定点統計で課題数と RFD の状態を別々に単票から読み直している |
| [issue-20261217-d0a575](issue-20261217-d0a575.md) | 未着手 | 2.3 | — | コード | その他 | 314_tensor | 基盤 | 不具合 | — | 残件有り | 観測の正規化の running が 32 ビットの入力を前提にし、16 ビットの観測では Release で結果がずれ、Debug では止まる |
| [issue-20261220-3b5515](issue-20261220-3b5515.md) | 未着手 | 2.3 | — | コード | 監査 | 120_metrics_viewer | UI | リファクタリング | — | 残件有り | Metrics Viewer の軸の変更と凡例の操作で、表示範囲とグラフの再描画をそれぞれ組み立てている |
| [issue-20261220-dbcadd](issue-20261220-dbcadd.md) | 未着手 | 2.3 | — | コード | 監査 | 324_dqn | 学習基盤 | 不具合 | — | 残件有り | ImageCls の混合相手が同じラベルでも target_prob_mix_norm の分母が異なるラベル用のままになる |
| [issue-20261225-7f7119](issue-20261225-7f7119.md) | 未着手 | 2.3 | — | コード | 監査 | 319_gui, 322_env_individual | UI | リファクタリング | — | 未確認 | Env の View が結果から表示データを取り出す処理を確かめるテストが 6 つの Env とも無く、読み違えても絵を見るまで気づけない |
| [issue-20261225-c81372](issue-20261225-c81372.md) | 未着手 | 2.3 | — | コード | 監査 | 311_dev_tools | 開発 | リファクタリング | — | 未確認 | Optuna の共通 runtime に、転送するだけのクラス、届かない代わりの処理、4 回書いた結果の保存が残る |
| [issue-20261225-dcae6d](issue-20261225-dcae6d.md) | 未着手 | 2.3 | — | コード | 監査 | 324_dqn, 315_nn | アルゴリズム | 不具合 | — | 未確認 | V と A を Body から直接受け取る Dueling Head を BF16 の学習で使うと、最終の V と A が有効 8 ビットに丸められたまま Q になる |
| [issue-20261103-2d66d2](issue-20261103-2d66d2.md) | 未着手 | 2.2 | — | コード | RFD | 324_dqn, 321_agent_core, 325_muzero, 315_nn | 学習基盤 | 調査 | [RFD0134](../../memo/0134_network_lock_audit_10rfd.md) | 残件有り | 999: train/eval mode 整理後の排他精査 RFD（草案） |
| [issue-20261103-5addea](issue-20261103-5addea.md) | 未着手 | 2.2 | — | コード | RFD | 311_dev_tools, 318_rl_core, 315_nn, 312_util, 317_metrics, 321_agent_core, 319_gui, 316_config, 322_env_individual, 324_dqn, 110_runner_app, 325_muzero, 313_profiling | 開発 | リファクタリング | [RFD0079](../../memo/0079_cpp_internal_linkage_convention_10rfd.md) | 残件有り | RFD0079: .cpp の内部リンケージと namespace インデント規約 |
| [issue-20261103-cdac7c](issue-20261103-cdac7c.md) | 未着手 | 2.2 | — | コード | RFD | 321_agent_core | アルゴリズム | 機能改善 | [RFD0148](../../memo/0148_target_update_step_axis_10rfd.md) | 残件有り | target network 更新の step 軸正規化（`soft_update_tau` / `hard_update_interval`） |
| [issue-20261111-4351bc](issue-20261111-4351bc.md) | 未着手 | 2.2 | — | コード | 監査 | 321_agent_core | 学習基盤 | リファクタリング | — | 残件有り | DQN の Actor が const の MakeAction の中で 11 個の mutable メンバを書き換えて状態を進め、一時的な出力を結果の public メンバで運んでいる |
| [issue-20261123-c3b5ef](issue-20261123-c3b5ef.md) | 未着手 | 2.2 | — | コード | 監査 | 318_rl_core, 324_dqn | 学習基盤 | リファクタリング | — | 残件有り | Actor 近似の初期優先度で「n 先の hint を待って Estimate に渡す」手順が、Replay の内部と DQN の step 診断の 2 か所に写され、割引の計算はテストにも 3 つ目がある |
| [issue-20261225-fc3268](issue-20261225-fc3268.md) | 未着手 | 2.2 | — | コード | 監査 | 324_dqn, 321_agent_core | 学習基盤 | リファクタリング | — | 未確認 | 学習 1 回の本体 Learner::UpdateFromSamples が、価値の分解・上位エピソード記憶・Q の更新量の計算を直に書き、84 行から 223 行に増えた |
| [issue-20261103-72f807](issue-20261103-72f807.md) | 未着手 | 2.0 | — | コード | 監査 | 321_agent_core | アルゴリズム | 不具合 | — | 残件有り | use_td_clipが損失の前にTDをclampするため、clipを超えたサンプルの勾配が0になる |
| [issue-20261103-785e68](issue-20261103-785e68.md) | 未着手 | 2.0 | — | コード | RFD | 315_nn, 318_rl_core, 321_agent_core, 324_dqn, 319_gui, 320_env_core, 314_tensor, 312_util, 110_runner_app, 322_env_individual, 325_muzero | 開発 | リファクタリング | [RFD0169](../../memo/0169_outside_core_extension_layout_10rfd.md) | 残件有り | anet-core の外で実装する拡張点とコード配置の規約 |
| [issue-20261103-7c8cd7](issue-20261103-7c8cd7.md) | 未着手 | 2.0 | — | コード | RFD | 316_config | 基盤 | リファクタリング | [RFD0181](../../memo/0181_config_file_layout_10rfd.md) | 残件有り | 設定ファイルの配置（Agent 全体・具象 Agent・機能 include・フォルダ） |
| [issue-20261103-7f1789](issue-20261103-7f1789.md) | 未着手 | 2.0 | — | コード | RFD | 315_nn, 322_env_individual | 基盤 | 機能追加 | [RFD0088](../../memo/0088_nn_adaptive_max_pool_10rfd.md) | 残件有り | 出力の大きさで指定する max pooling（AdaptiveMaxPool2d） |
| [issue-20261103-a39330](issue-20261103-a39330.md) | 未着手 | 2.0 | — | コード | RFD | 321_agent_core, 324_dqn | アルゴリズム | 機能追加 | [RFD0147](../../memo/0147_iqn_first_priority_quantile_pair_10rfd.md) | 残件有り | RFD0147: IQN初回Learner priorityのquantile-pair方式 |
| [issue-20261111-07f4ed](issue-20261111-07f4ed.md) | 未着手 | 2.0 | — | コード | 監査 | 318_rl_core | 学習基盤 | リファクタリング | — | 残件有り | 「N エピソードに 1 回だけ記録する」状態が Conv2dVisualizationObserver と GraphVizObserver に少し違う形で書かれ、記録を始める条件と終える条件が食い違っている |
| [issue-20261111-54c7e1](issue-20261111-54c7e1.md) | 未着手 | 2.0 | — | コード | 監査 | 318_rl_core, 321_agent_core, 315_nn, 319_gui, 110_runner_app | 基盤 | リファクタリング | — | 残件有り | 呼ばれない関数・型・マクロと読まれないメンバ・届かない分岐が、core と Runner に合わせて 1,100 行以上残っている |
| [issue-20261111-90fa5c](issue-20261111-90fa5c.md) | 未着手 | 2.0 | — | コード | 監査 | 110_runner_app | UI | リファクタリング | — | 残件有り | EvalActionPanel の ComputeQValueHeatMap が 218 行で値の変換・範囲の更新・投票・色の正規化を並べ、データの受け渡しにスレッド越し用の部品と保護の無いメンバが混ざっている |
| [issue-20261112-983afe](issue-20261112-983afe.md) | 未着手 | 2.0 | — | コード | その他 | 324_dqn, 318_rl_core, 322_env_individual | アルゴリズム | 機能追加 | — | 残件有り | KFMの学習がボスへ行き着くかが偶然に頼る（1階の廊下の位置が観測に無く、Qも内的報酬も左へ進む向きを持てない） |
| [issue-20261114-9468cb](issue-20261114-9468cb.md) | 未着手 | 2.0 | — | コード | 実装 | 324_dqn, 110_runner_app | 学習基盤 | 性能改善 | — | 残件有り | Evaluation Traceを開いている間のActor同期で、RNDの推定器の写しが1回約170 msかかる |
| [issue-20261123-22d9bf](issue-20261123-22d9bf.md) | 未着手 | 2.0 | — | コード | 監査 | 318_rl_core, 110_runner_app, 322_env_individual | 学習基盤 | リファクタリング | — | 残件有り | TrainEvent の action_info が experience.action と同じ実体を重ねて持ち、読む側（Observer・パネル・View）が 2 通りに分かれている |
| [issue-20261123-68723d](issue-20261123-68723d.md) | 未着手 | 2.0 | — | コード | 監査 | 318_rl_core, 324_dqn | 学習基盤 | リファクタリング | — | 残件有り | 共通の Replay が Actor の info をすべて slot ごとに保存し、抽選のたびに切り出して学習 device へ送るが、本番で読む箇所が無い（入るのは step の旗にも保存する TempoRL の decision だけ） |
| [issue-20261123-c7c3ae](issue-20261123-c7c3ae.md) | 未着手 | 2.0 | — | 文書 | 実装 | — | 開発 | 不整合 | — | 残件有り | RFD0195 で名前だけを置き換えた既存の 118 行に、AGENTS.md の避ける語（既定葉・腕・旗・地図など）が残る |
| [issue-20261123-cbe34a](issue-20261123-cbe34a.md) | 未着手 | 2.0 | — | コード | 監査 | 318_rl_core, 317_metrics, 110_runner_app | 学習基盤 | 不整合 | — | 残件有り | 共通の Runner が 1 フレームごとに MetricsLogger を flush し（学習スレッドでは毎 step）、設計 140 とアプリが書く「境界でだけ flush」と食い違う |
| [issue-20261127-692b3e](issue-20261127-692b3e.md) | 未着手 | 2.0 | — | ハーネス | RFD | 311_dev_tools | 開発 | 機能改善 | — | 残件有り | RFD・ADR の採番が、ほかのワークツリーと main に無いブランチの番号を見ないので、並行の作業で同じ番号が重なる |
| [issue-20261211-908590](issue-20261211-908590.md) | 未着手 | 2.0 | — | コード | 実装 | 318_rl_core | 開発 | リファクタリング | — | 残件有り | observers_test.cpp のエピソード長の出荷設定テストが ema_alpha などの文字列を直書きで繰り返している |
| [issue-20261225-64ab5f](issue-20261225-64ab5f.md) | 未着手 | 2.0 | — | ハーネス | 監査 | 311_dev_tools | 開発 | 機能改善 | — | 未確認 | 定常整備の監査が起票する課題が解決する課題より多く、解決でない課題が 4 週で 196 件から 301 件へ増えた |
| [issue-20261103-58696c](issue-20261103-58696c.md) | 未着手 | 1.9 | — | ハーネス | RFD | 311_dev_tools | 開発 | 機能追加 | [RFD0112](../../memo/0112_claude_memory_tidy_10rfd.md) | 残件有り | Claude Code の memory の定期整備（`anet-tidy-memory` と housekeeping の候補 `memory-tidy`） |
| [issue-20261216-3e29b1](issue-20261216-3e29b1.md) | 未着手 | 1.9 | — | ハーネス | ハーネス保守 | 311_dev_tools | 開発 | 機能改善 | — | 残件有り | 会話だけでも wiki が書き換わるのに、wiki のコミットがセッションごとの手作業のままで、コミット漏れと、どのセッションの変更か分からない差分が起きやすい |
| [issue-20261123-98baff](issue-20261123-98baff.md) | 未着手 | 1.8 | — | 文書 | 実装 | 311_dev_tools | 開発 | 不整合 | — | 残件有り | docs のリンク切れが実装の前から 258 件あり、memo README のリンク切れ検査が空にならないので、新しく切れたリンクを見分けられない |
| [issue-20261119-9afcf4](issue-20261119-9afcf4.md) | 未着手 | 1.7 | — | コード | RFD | 311_dev_tools, 321_agent_core | 開発 | リファクタリング | — | 残件有り | テストごとに書かれている代役の Agent 8 個を、基盤のテスト用の口の代役へ寄せる |
| [issue-20261123-8cf911](issue-20261123-8cf911.md) | 未着手 | 1.7 | — | コード | 監査 | 318_rl_core, 321_agent_core | 学習基盤 | リファクタリング | — | 残件有り | Agent の拡張点 AgentFactory::CreateAgent が Notifier を受け取るが、本番の Agent 4 つはどれも使わず、使うのはテストの代役 1 つ（Observer の登録順を前にするため）だけ |
| [issue-20261202-e6b38d](issue-20261202-e6b38d.md) | 未着手 | 1.7 | — | コード | 監査 | 321_agent_core, 324_dqn | 開発 | 不整合 | — | 残件有り | 設計 212・214 が再検証の入口と案内する RND と価値の分解の検証資材が、RFD0191 で消えた設定キーを使っている |
| [issue-20261103-0ef7b8](issue-20261103-0ef7b8.md) | 未着手 | 1.6 | — | コード | RFD | 317_metrics, 311_dev_tools, 316_config, 318_rl_core, 321_agent_core, 120_metrics_viewer, 110_runner_app | UI | 機能改善 | [RFD0108](../../memo/0108_metrics_tag_numbering_10rfd.md) | 残件有り | メトリクスの tag の番号を全体で振り直す（群の番号と群の中の番号） |
| [issue-20261103-61d771](issue-20261103-61d771.md) | 未着手 | 1.6 | — | コード | RFD | 311_dev_tools | 開発 | 機能追加 | [RFD0156](../../memo/0156_cicd_improvement_10rfd.md) | 残件有り | CI/CD 改善（ビルド・テスト自動化、定点ジョブ、LLM 補助） |
| [issue-20261110-adf548](issue-20261110-adf548.md) | 未着手 | 1.6 | — | コード | その他 | 322_env_individual | Env | 機能追加 | — | 残件有り | GridMaze に MiniGrid 互換の課題が無く、難しい探索の検証と DI-engine との比較に使えない |
| [issue-20261113-d38960](issue-20261113-d38960.md) | 未着手 | 1.6 | — | コード | 実装 | 110_runner_app, 324_dqn, 318_rl_core | UI | 性能改善 | — | 残件有り | EvalPanel のモデル同期が UI スレッドで学習ロックを待ち、画面の更新や操作応答を止め得る |
| [issue-20261114-fbcbca](issue-20261114-fbcbca.md) | 未着手 | 1.6 | — | ハーネス | ハーネス保守 | — | 開発 | 機能改善 | — | 残件有り | ADR へのたどり方を改善する（wiki への取り込み遅れと漏れ、入口の方針、サブエージェントの経路） |
| [issue-20261115-3e5b77](issue-20261115-3e5b77.md) | 未着手 | 1.6 | — | 文書 | その他 | 311_dev_tools | 開発 | リファクタリング | — | 残件有り | 設計160（アプリケーションとツール）に開発環境の道具の記述が混ざっているので、開発環境の文書へ分けて整える |
| [issue-20261211-d528a3](issue-20261211-d528a3.md) | 未着手 | 1.6 | — | コード | その他 | 311_dev_tools, 316_config | 開発 | リファクタリング | — | 残件有り | 設定を変えたときの確かめの段取りと検査の道具が RFD0072 の検証資材の中にある |
| [issue-20261103-75b8da](issue-20261103-75b8da.md) | 未着手 | 1.5 | — | コード | RFD | 321_agent_core, 318_rl_core | アルゴリズム | 機能改善 | [RFD0168](../../memo/0168_nstep_target_correction_10rfd.md) | 残件有り | n-step の目標値の補正（窓の途中の Munchausen の項・方策オフの補正） |
| [issue-20261212-9fa9f8](issue-20261212-9fa9f8.md) | 未着手 | 1.5 | — | コード | その他 | 110_runner_app, 320_env_core, 321_agent_core, 319_gui, 311_dev_tools | 基盤 | 機能追加 | — | 残件有り | Runner が Env・Agent を共有ライブラリ（DLL）から実行時に読み込めず、足すには anet-lab のビルドと Runner の初期化の一覧を書き換える必要がある |
| [issue-20261103-e29c92](issue-20261103-e29c92.md) | 未着手 | 1.4 | — | コード | 監査 | 321_agent_core, 320_env_core, 319_gui, 315_nn | 基盤 | リファクタリング | — | 残件有り | 名前→factoryのRepositoryと自動登録マクロを4か所で別々に実装し、重複登録の扱いが食い違う |
| [issue-20261103-df24e5](issue-20261103-df24e5.md) | 未着手 | 1.4 | — | コード | 監査 | 312_util | 基盤 | 不具合 | — | 残件有り | AnetExceptionのstack_trace()がwxStackWalkerに頼っていて、Runnerのプロセスでは空になる |
| [issue-20261103-182ca1](issue-20261103-182ca1.md) | 未着手 | 1.4 | — | コード | RFD | 318_rl_core, 324_dqn, 315_nn, 320_env_core | 学習基盤 | 性能改善 | [RFD0180](../../memo/0180_core_perf_candidates_202607_10rfd.md) | 残件有り | 2026-07 のコアの詳細レビューで挙がった性能の改善候補 5 件 |
| [issue-20261103-50644a](issue-20261103-50644a.md) | 未着手 | 1.4 | — | コード | RFD | 317_metrics, 320_env_core, 321_agent_core, 318_rl_core, 110_runner_app | UI | 機能追加 | [RFD0184](../../memo/0184_eval_session_step_trace_10rfd.md) | 残件有り | 評価 session の step trace を Run の記録に残す |
| [issue-20261103-52bda0](issue-20261103-52bda0.md) | 未着手 | 1.4 | — | コード | RFD | 318_rl_core, 321_agent_core, 120_metrics_viewer, 311_dev_tools | UI | 機能改善 | [RFD0096](../../memo/0096_metrics_step_axis_interval_10rfd.md) | 残件有り | メトリクスの横軸と間隔を数える単位を分ける |
| [issue-20261103-66f453](issue-20261103-66f453.md) | 未着手 | 1.4 | — | コード | RFD | 110_runner_app, 316_config | 学習基盤 | 機能追加 | [RFD0151](../../memo/0151_run_queue_snapshot_10rfd.md) | 残件有り | Run キュー（計画スナップショット + exe 固定） |
| [issue-20261103-aa8701](issue-20261103-aa8701.md) | 未着手 | 1.4 | — | コード | RFD | 318_rl_core, 321_agent_core, 324_dqn, 320_env_core | 学習基盤 | 機能追加 | [RFD0143](../../memo/0143_serialize_10rfd.md) | 残件有り | Run Serialization（Run 全体 Save / Load） |
| [issue-20261107-2d4932](issue-20261107-2d4932.md) | 未着手 | 1.4 | — | コード | その他 | 110_runner_app, 324_dqn | UI | 機能追加 | — | 残件有り | EvalPanelで行動選択のτをランダムと固定で切り替えられず、学んだ行動と学習した価値の判断を見比べられない |
| [issue-20261109-adc5c4](issue-20261109-adc5c4.md) | 未着手 | 1.4 | — | コード | 監査 | 321_agent_core, 320_env_core, 319_gui, 315_nn | 基盤 | リファクタリング | — | 残件有り | Agent・Env・View・NNモジュールの4つのRepositoryが同じ形を別々に実装し、登録と取り出しの関数名もそろっていない |
| [issue-20261110-9d4e5a](issue-20261110-9d4e5a.md) | 未着手 | 1.4 | — | コード | その他 | 311_dev_tools | 開発 | 機能追加 | — | 残件有り | C++ の単純な書き方の問題を機械で検出する仕組み（lint・静的解析）が無い |
| [issue-20261112-4efa57](issue-20261112-4efa57.md) | 未着手 | 1.4 | — | コード | RFD | 321_agent_core | 学習基盤 | リファクタリング | — | 残件有り | replay fitの診断（EvaluateReplayFit）が学習の更新の前半を別に書き、分布の表し方での分岐を持っている |
| [issue-20261115-c89660](issue-20261115-c89660.md) | 未着手 | 1.4 | — | コード | その他 | 110_runner_app, 321_agent_core, 318_rl_core | UI | 機能追加 | — | 残件有り | Runner の Conv2dPanel と metrics.image の conv2d に、RND の target と predictor の畳み込みの出力が出ない |
| [issue-20261123-eac719](issue-20261123-eac719.md) | 未着手 | 1.4 | — | コード | 監査 | 318_rl_core, 317_metrics | 学習基盤 | リファクタリング | — | 残件有り | 画像の Observer 4 種は observers（318）にあり、それを作って Notifier へ付けるのは image（317）の ImageProviderFactory で、observers と image が互いを読んでいる |
| [issue-20261124-707776](issue-20261124-707776.md) | 未着手 | 1.4 | — | ハーネス | ハーネス保守 | 311_dev_tools | 開発 | リファクタリング | [RFD0199](../../memo/0199_agents_md_split_by_situation_10rfd.md) | 残件有り | AGENTS.md の全文を毎回読み、ビルド・Run・コミットメッセージなど状況ごとの決まりまで読み込む |
| [issue-20261202-5c367d](issue-20261202-5c367d.md) | 未着手 | 1.4 | — | コード | 監査 | 324_dqn, 321_agent_core | 基盤 | 不整合 | — | 残件有り | RND を切った Run では RND の設定キーを読まず値域も確かめないので、ADR 0091 の「休止中のキーは値域を検証する」と食い違う |
| [issue-20261211-a698e1](issue-20261211-a698e1.md) | 未着手 | 1.4 | — | コード | RFD | 315_nn, 324_dqn, 318_rl_core, 321_agent_core, 326_ppo | アルゴリズム | 機能追加 | — | 残件有り | 再帰（LSTM などの RNN 系）のネットワークで学ぶ仕組みが無く、frame stack より長い履歴に依る判断（エピソード内の新しさのボーナス、周期の長い仕掛け）を価値に反映できない |
| [issue-20261219-cb1300](issue-20261219-cb1300.md) | 未着手 | 1.4 | — | コード | 実装 | 324_dqn | アルゴリズム | 調査 | — | 判定不能 | TBO 有効時に Actor の近似初期優先度と Learner の TD 優先度の差がテストの許容誤差を超える |
| [issue-20261220-46610e](issue-20261220-46610e.md) | 未着手 | 1.4 | — | コード | RFD | 324_dqn, 315_nn | 学習基盤 | 調査 | — | 残件有り | DQN の価値分解で勾配を split にすると内的報酬専用の Body の重みに重み減衰がかからない場合がある |
| [issue-20261225-e1c88f](issue-20261225-e1c88f.md) | 未着手 | 1.4 | — | コード | 監査 | 319_gui, 322_env_individual | UI | リファクタリング | — | 未確認 | Env が View へ渡す表示データの形が、文字列の鍵と要素の位置だけで決まり、Env と View に別々に書かれている（LunarLander・DropMerge・GridMaze） |
| [issue-20261103-71c4f4](issue-20261103-71c4f4.md) | 未着手 | 1.3 | — | コード | RFD | 315_nn, 317_metrics, 321_agent_core | 学習基盤 | 機能追加 | [RFD0135](../../memo/0135_nn_block_metrics_10rfd.md) | 残件有り | NN ブロック別 勾配メトリクス — 背景・目的・基本方針（暫定） |
| [issue-20261103-b4e5c9](issue-20261103-b4e5c9.md) | 未着手 | 1.3（引継ぎ） | — | コード | RFD | 316_config, 110_runner_app | 基盤 | リファクタリング | [RFD0155](../../memo/0155_config_root_ownership_alignment_10rfd.md) | 残件有り | 設定 root の所有整合(`train.` / `app.run_name` 等の階層ずれ棚卸し) |
| [issue-20261103-b68e49](issue-20261103-b68e49.md) | 未着手 | 1.3 | — | コード | RFD | 110_runner_app, 318_rl_core, 322_env_individual | UI | 機能追加 | [RFD0159](../../memo/0159_input_mapping_joystick_10rfd.md) | 残件有り | 操作入力の Joystick 対応と操作マッピングの設定化（EvalPanel） |
| [issue-20261103-f39d10](issue-20261103-f39d10.md) | 未着手 | 1.3 | — | コード | RFD | 318_rl_core, 324_dqn | 学習基盤 | 不具合 | [RFD0141](../../memo/0141_background_eval_snapshot_ordering_10rfd.md) | 残件有り | Background eval の network snapshot 順序保証 |
| [issue-20261119-265a2e](issue-20261119-265a2e.md) | 未着手 | 1.3 | — | コード | RFD | 315_nn | 基盤 | 不整合 | — | 残件有り | 公開の Network のコンストラクタが内部の型 NetworkBody を引数に取り、基盤の外からは呼べない |
| [issue-20261103-07629c](issue-20261103-07629c.md) | 未着手 | 1.2 | — | コード | RFD | 110_runner_app, 318_rl_core, 319_gui | UI | 不具合 | [RFD0176](../../memo/0176_qvaluepanel_manual_action_state_alignment_10rfd.md) | 残件有り | EvalActionPanel の Q の表示と、手動で選んだ行動が当たる状態のずれ |
| [issue-20261103-71bb9a](issue-20261103-71bb9a.md) | 未着手 | 1.2 | — | コード | RFD | 311_dev_tools | 開発 | 機能追加 | [RFD0157](../../memo/0157_test_line_coverage_10rfd.md) | 残件有り | 行カバレッジ計測（OpenCppCoverage） |
| [issue-20261103-7227bf](issue-20261103-7227bf.md) | 未着手 | 1.2 | — | コード | RFD | 311_dev_tools, 317_metrics | 開発 | 機能追加 | [RFD0153](../../memo/0153_q_statistics_config_screening_10rfd.md) | 残件有り | Q 値統計による多環境ハイパラ健全性スクリーニング |
| [issue-20261103-8c3c6d](issue-20261103-8c3c6d.md) | 未着手 | 1.2 | — | コード | RFD | 318_rl_core, 324_dqn, 321_agent_core, 322_env_individual | 学習基盤 | 機能追加 | [RFD0171](../../memo/0171_replay_eviction_sample_count_10rfd.md) | 残件有り | replay の遷移が消えるまでの抽選回数と優先度を、PER の外の区分で測る |
| [issue-20261103-dbe666](issue-20261103-dbe666.md) | 未着手 | 1.2 | — | コード | RFD | 322_env_individual, 318_rl_core, 311_dev_tools | Env | 調査 | [RFD0163](../../memo/0163_dropmerge_neet_diagnostics_10rfd.md) | 残件有り | DropMerge の NEET 診断（trace で足りるか確かめてから指標化） |
| [issue-20261110-d21e5f](issue-20261110-d21e5f.md) | 未着手 | 1.2 | — | コード | RFD | 318_rl_core, 325_muzero | 学習基盤 | 不具合 | — | 残件有り | MuZeroのReplayで、truncatedで終わるときに補う価値が、打ち切った次の状態ではなく最後のstep自身のroot_valueになっている |
| [issue-20261111-e90762](issue-20261111-e90762.md) | 未着手 | 1.2 | — | コード | RFD | 318_rl_core | 学習基盤 | 不整合 | — | 残件有り | PERの抽選が埋まらないときに残りを一様の抽選で埋める代替が、明示した要求を黙って代替しない規約と食い違う |
| [issue-20261115-657248](issue-20261115-657248.md) | 未着手 | 1.2 | — | コード | ハーネス保守 | 311_dev_tools | 開発 | リファクタリング | — | 残件有り | 既存のソースと設定を、最新の規約（include の順・クラス宣言の区切り・関数名の形など）に合わせてまとめて点検し直す |
| [issue-20261122-258ef8](issue-20261122-258ef8.md) | 未着手 | 1.2 | — | コード | RFD | 321_agent_core, 324_dqn, 314_tensor | 学習基盤 | 不具合 | — | 残件有り | 統計つきの観測の正規化で、Actor が Agent の排他の外で統計を読み、学習と並んで走る評価の Actor で読み書きが競合する |
| [issue-20261206-b40300](issue-20261206-b40300.md) | 未着手 | 1.2 | — | コード | 実装 | 318_rl_core | 学習基盤 | リファクタリング | — | 残件有り | TrainEvent と TrainObserver の名前から評価ステップも通知することが読み取れない |
| [issue-20261211-e3dc7e](issue-20261211-e3dc7e.md) | 未着手 | 1.2 | — | コード | RFD | 322_env_individual | Env | リファクタリング | — | 残件有り | DropMerge の NoDropTimeout の設定が、step 数の 0 で「しない」を表し、1 つの真偽のフラグで終わり方と観測の次元の両方を切り替えている。モードの形にまとめるかを決める |
| [issue-20261213-a79831](issue-20261213-a79831.md) | 未着手 | 1.2 | — | コード | RFD | 324_dqn, 321_agent_core | 学習基盤 | 機能改善 | — | 残件有り | 偽の行がある経験と観測で、DQN の Actor の指標・付帯の情報は偽の行の値を含み、step の診断は止まる |
| [issue-20261103-15f115](issue-20261103-15f115.md) | 未着手 | 1.1 | — | コード | RFD | 110_runner_app, 319_gui | UI | 機能改善 | [RFD0113](../../memo/0113_runner_per_monitor_dpi_10rfd.md) | 残件有り | Runner を Per-Monitor V2 の DPI 対応で動かす RFD（manifest の gdiScaling を外す） |
| [issue-20261103-1edf84](issue-20261103-1edf84.md) | 未着手 | 1.1 | — | コード | RFD | 321_agent_core, 324_dqn, 315_nn | アルゴリズム | 機能追加 | [RFD0172](../../memo/0172_bootstrapped_multihead_q_10rfd.md) | 残件有り | Bootstrapped DQN 型の複数の Head（1 本の Run の中に別々の価値関数を持つ） |
| [issue-20261103-206933](issue-20261103-206933.md) | 未着手 | 1.1 | — | コード | RFD | 110_runner_app | 学習基盤 | 機能追加 | [RFD0175](../../memo/0175_seed_population_early_stop_10rfd.md) | 残件有り | 多数の seed で打席を稼ぐ（条件付きの打ち切りで、火が付かなかった Run を早く止める） |
| [issue-20261103-51220d](issue-20261103-51220d.md) | 未着手 | 1.1 | — | コード | RFD | 318_rl_core, 321_agent_core, 322_env_individual, 317_metrics | 学習基盤 | 機能追加 | [RFD0144](../../memo/0144_episode_forensics_10rfd.md) | 残件有り | Episode Forensics（特殊挙動エピソード自動捕捉・事後調査） |
| [issue-20261116-cc5942](issue-20261116-cc5942.md) | 未着手 | 1.1 | — | コード | その他 | 318_rl_core, 321_agent_core, 314_tensor, 324_dqn | 学習基盤 | 性能改善 | — | 残件有り | 同じデータを何度もdevice間で転送している箇所を洗い出して減らす（Replayのobsとnext_obsの重なるフレーム、RNDの採点とActorが別々に送る観測など） |
| [issue-20261201-582789](issue-20261201-582789.md) | 未着手 | 1.1 | — | 文書 | 監査 | 326_ppo, 318_rl_core | アルゴリズム | 調査 | [RFD0209](../../memo/0209_ppo_family_and_on_policy_core_parts_10rfd.md) | 残件有り | PPO 系の暫定仕様を実装結果と照らして再グリルする |
| [issue-20261215-6da261](issue-20261215-6da261.md) | 未着手 | 1.1 | — | コード | RFD | 315_nn | アルゴリズム | 調査 | — | 残件有り | 空きの token を注意とまとめから外すことの、成績への効き目を測っていない |
| [issue-20261217-8c0e5c](issue-20261217-8c0e5c.md) | 中断中 | 1.1 | — | コード | その他 | 315_nn | 基盤 | 機能追加 | — | 残件有り | 同じ block の定義を 2 つの branch で使うと重みが別々になり、branch をまたいで重みを共有できない |
| [issue-20261103-6f6c73](issue-20261103-6f6c73.md) | 未着手 | 1.0 | — | コード | RFD | 321_agent_core | アルゴリズム | 機能追加 | [RFD0183](../../memo/0183_temporl_skip_followups_10rfd.md) | 残件有り | TempoRL の後続（長い j の不確かさ・閉ループの割り込み・全 k の一括学習） |
| [issue-20261103-c16aab](issue-20261103-c16aab.md) | 未着手 | 1.0 | — | コード | RFD | 320_env_core, 322_env_individual, 312_util, 120_metrics_viewer, 311_dev_tools | UI | 機能追加 | [RFD0154](../../memo/0154_scalar_threshold_rate_10rfd.md) | 残件有り | スカラー閾値越え率の汎用化（Observation 層 / Viewer 層） |
| [issue-20261105-f4b870](issue-20261105-f4b870.md) | 未着手 | 1.0 | — | コード | その他 | 311_dev_tools, 315_nn | アルゴリズム | 調査 | — | 判定不能 | LLM が NN の重みを直接読み書きする試み（Weight-Space Programming）を anet で試す |
| [issue-20261111-d1d12b](issue-20261111-d1d12b.md) | 未着手 | 1.0 | — | コード | 監査 | 321_agent_core, 315_nn, 318_rl_core, 317_metrics, 316_config, 312_util, 313_profiling, 314_tensor, 322_env_individual, 110_runner_app | 学習基盤 | リファクタリング | — | 残件有り | 今は起こさないリファクタリング候補 16 群を暫定で 1 件にまとめた（手を付けるときに群ごとに分けて起票し直す） |
| [issue-20261119-cb9a0f](issue-20261119-cb9a0f.md) | 未着手 | 1.0 | — | コード | その他 | 324_dqn, 321_agent_core | アルゴリズム | 機能追加 | — | 残件有り | RNDの観測の正規化に、学習の前に一様乱数の行動で統計を作る前段（Burdaら）が無い |
| [issue-20261122-4b9e2d](issue-20261122-4b9e2d.md) | 未着手 | 1.0 | — | コード | RFD | 315_nn | 基盤 | 不整合 | — | 残件有り | NN の入口が、離散の Grid の入力で、stack 軸とクラスの次元を、定義に書かれないままチャネルへ畳む |
| [issue-20261122-d9499f](issue-20261122-d9499f.md) | 未着手 | 1.0 | — | コード | RFD | 316_config, 324_dqn, 314_tensor, 315_nn | 基盤 | 機能改善 | — | 残件有り | 見直したあとの設定の形と通知の決まりに沿わない設定キーと通知が、RND の外に残る（全体は調べていない） |
| [issue-20261218-54080d](issue-20261218-54080d.md) | 未着手 | 1.0 | — | ハーネス | ハーネス保守 | 311_dev_tools | 開発 | 機能改善 | [RFD0229](../../memo/0229_rfd_yaml_header_with_issues_10rfd.md) | 残件有り | RFD に YAML ヘッダが無く、RFD を読んでいるときに、その RFD を指す課題（元になった課題）を RFD の側から引けない |
| [issue-20261103-cfe994](issue-20261103-cfe994.md) | 未着手 | 0.9 | — | コード | 監査 | 318_rl_core | 学習基盤 | リファクタリング | — | 残件有り | イベント種別ごとにObserver interface・RunnerScopedラッパ・Notifierメソッド・MetricsLog派生を複製している |
| [issue-20261103-c5c791](issue-20261103-c5c791.md) | 未着手 | 0.9 | — | コード | RFD | 322_env_individual, 318_rl_core | 学習基盤 | 調査 | [RFD0179](../../memo/0179_rfd0097_performance_remeasurement_10rfd.md) | 残件有り | RFD0097: 判定不能4構成の性能再測定とDropMerge serial追加費用の調査 |
| [issue-20261103-f33167](issue-20261103-f33167.md) | 未着手 | 0.9 | — | コード | RFD | 324_dqn, 321_agent_core, 315_nn | アルゴリズム | 機能追加 | [RFD0107](../../memo/0107_noisy_gain_lane_ladder_10rfd.md) | 残件有り | 学習の Actor の lane ごとに NoisyNet のノイズの強さを変える（ノイズのラダー） |
| [issue-20261103-f40ae8](issue-20261103-f40ae8.md) | 未着手 | 0.9 | — | コード | RFD | 317_metrics, 314_tensor, 318_rl_core | UI | 性能改善 | [RFD0056](../../memo/0056_timehistogram_fine_grid_10rfd.md) | 残件有り | TimeHistogram fine-bin保持・描画時集約 |
| [issue-20261203-78c85a](issue-20261203-78c85a.md) | 未着手 | 0.9 | — | コード | その他 | 110_runner_app, 318_rl_core | 学習基盤 | 機能追加 | — | 残件有り | 走行中の Run に外から checkpoint の保存や評価を頼む口（REST などの API）が無く、Runner の画面の操作でしか頼めない |
| [issue-20261217-b747ce](issue-20261217-b747ce.md) | 未着手 | 0.9 | — | コード | その他 | 318_rl_core | 学習基盤 | 機能追加 | — | 残件有り | Runner が 1 つの Run に Agent を 1 つしか持てず、席ごとに別の Agent を当てる対局と、評価だけ相手を替えることを、Runner の設定では組めない |
| [issue-20261103-322a83](issue-20261103-322a83.md) | 未着手 | 0.8 | — | コード | RFD | 315_nn | アルゴリズム | 機能追加 | [RFD0150](../../memo/0150_residual_alpha_gate_10rfd.md) | 残件有り | 標準 Spectral Normalization と residual identity 開始を両立する α ゲート |
| [issue-20261103-53ed7a](issue-20261103-53ed7a.md) | 未着手 | 0.8 | — | コード | RFD | 110_runner_app, 319_gui | UI | 機能追加 | [RFD0186](../../memo/0186_runner_theme_switch_10rfd.md) | 残件有り | 起動中の Runner を OS のテーマ（ライト／ダーク）の切替に追従させる |
| [issue-20261103-afe841](issue-20261103-afe841.md) | 未着手 | 0.8 | — | コード | RFD | 321_agent_core, 324_dqn, 318_rl_core | 学習基盤 | 機能追加 | [RFD0145](../../memo/0145_staged_batch_replay_schedule_10rfd.md) | 残件有り | DefaultDQN Staged Batch / Replay Schedule |
| [issue-20261103-b13ed2](issue-20261103-b13ed2.md) | 未着手 | 0.8 | — | コード | RFD | 311_dev_tools | 開発 | 機能改善 | [RFD0185](../../memo/0185_release_packaging_cmake_10rfd.md) | 残件有り | リリース物の組み立てを CMake（install・CPack・ワークフロー preset）へ移し、手元でも同じコマンドで作れるようにする |
| [issue-20261205-256a1f](issue-20261205-256a1f.md) | 未着手 | 0.8 | — | コード | その他 | 324_dqn | アルゴリズム | 機能改善 | — | 残件有り | IQN の SAIL 項と上位エピソード記憶の下限の損失は分位点の平均だけを見て全分位点を同じ量だけ動かし、Montezuma の構成は上側の分位で行動を比べる UQE 方策と楽観ターゲットも使っていない |
| [issue-20261212-e86edb](issue-20261212-e86edb.md) | 未着手 | 0.8 | — | コード | RFD | 326_ppo, 321_agent_core | アルゴリズム | 機能追加 | — | 残件有り | PPO 系の行動の分布が観測の action_mask を使わず、合法でない行動を選びうる |
| [issue-20261213-d3b054](issue-20261213-d3b054.md) | 未着手 | 0.8 | — | コード | RFD | 324_dqn, 321_agent_core | 学習基盤 | 機能追加 | — | 残件有り | DQN の Actor が、過去の行を読む観測の加工・skip・NoisyNet のエピソード保持の構成で、偽の行を受け取ると止まる |
| [issue-20261103-969184](issue-20261103-969184.md) | 未着手 | 0.6 | — | コード | RFD | 321_agent_core, 318_rl_core, 322_env_individual | アルゴリズム | 機能追加 | [RFD0174](../../memo/0174_llm_actor_10rfd.md) | 残件有り | LLM Actor（LLM の事前知識で行動する Actor。単独 Agent と DQN ハイブリッド） |
| [issue-20261113-6f954f](issue-20261113-6f954f.md) | 未着手 | 0.6 | — | コード | RFD | 321_agent_core, 324_dqn | 学習基盤 | リファクタリング | — | 残件有り | Learner の診断の購読が、Run で使う診断の宣言と、呼び出しごとの要求を 1 つの口で兼ねている |
| [issue-20261116-948957](issue-20261116-948957.md) | 未着手 | 0.6 | — | コード | その他 | 315_nn, 324_dqn | 基盤 | 機能追加 | — | 残件有り | ImageClsで外部の学習済みモデルの重みを読み込んで転移学習できるようにする（今はanetが保存した同じ構造の重みしか読めない） |
| [issue-20261116-cc631d](issue-20261116-cc631d.md) | 未着手 | 0.6 | — | コード | その他 | 322_env_individual | Env | 機能追加 | — | 残件有り | ImageClsでFood-101以外のデータセット（CIFAR-100・ImageNetなど）を学習・評価に使えるようにする |
| [issue-20261119-497fce](issue-20261119-497fce.md) | 未着手 | 0.6 | — | コード | その他 | 324_dqn, 318_rl_core | アルゴリズム | 機能追加 | — | 残件有り | 内的の価値を非エピソードにしても、n-stepの和がエピソードの終わりで切れ、Burdaらのように内的の収益がエピソードをまたいで続かない |
| [issue-20261119-628657](issue-20261119-628657.md) | 未着手 | 0.6 | — | コード | その他 | 324_dqn | アルゴリズム | 機能追加 | — | 残件有り | 価値の分解で、合わせた Q に 1 本の損失を掛ける MEME 型を feature_gradient の第 3 のモードとして試す |
| [issue-20261122-ba42c9](issue-20261122-ba42c9.md) | 未着手 | 0.6 | — | コード | RFD | 321_agent_core, 314_tensor | 学習基盤 | 機能改善 | — | 残件有り | RND の観測の加工（byte を float に直す、自前の統計で正規化する）が、Q の側の Forwarder の並びと別に書かれている |
| [issue-20261129-216561](issue-20261129-216561.md) | 未着手 | 0.6 | — | コード | RFD | 326_ppo, 318_rl_core | アルゴリズム | 機能追加 | — | 残件有り | 上位エピソード記憶を PPO 系から使えない（エピソードの渡し方と、損失の側の使い方が決まっていない） |
| [issue-20261215-550c5a](issue-20261215-550c5a.md) | 未着手 | 0.6 | — | コード | RFD | 315_nn | 基盤 | 機能追加 | — | 残件有り | 長さの変わる一覧の、項目ごとに点をつける head が無い |
| [issue-20261215-9e3ba1](issue-20261215-9e3ba1.md) | 未着手 | 0.6 | — | コード | RFD | 315_nn | 基盤 | 機能追加 | — | 残件有り | token の並びの位置を表す仕組みが無く、並びの順に意味がある構成を TransformerEncoder で区別できない |
| [issue-20261103-145ee2](issue-20261103-145ee2.md) | 未着手 | 0.5 | — | コード | RFD | 321_agent_core, 318_rl_core, 316_config | 学習基盤 | 機能追加 | [RFD0152](../../memo/0152_metric_targeted_hyperparam_control_10rfd.md) | 残件有り | メトリクス目標値によるハイパラ自律調整 |
| [issue-20261103-4a2b5e](issue-20261103-4a2b5e.md) | 未着手 | 0.5 | — | コード | RFD | 315_nn, 321_agent_core | 基盤 | リファクタリング | [RFD0165](../../memo/0165_nn_head_projection_separation_10rfd.md) | 残件有り | NN Head の最終射影と出力変換の責務分離 |
| [issue-20261103-6c40b8](issue-20261103-6c40b8.md) | 未着手 | 0.5 | — | コード | RFD | 315_nn | アルゴリズム | 機能追加 | [RFD0166](../../memo/0166_noisynet_effective_weight_spectral_norm_10rfd.md) | 残件有り | NoisyNet のノイズ込み重みに対する Spectral Normalization |
| [issue-20261103-f993bc](issue-20261103-f993bc.md) | 未着手 | 0.5 | — | コード | RFD | 321_agent_core, 324_dqn, 325_muzero, 315_nn | 学習基盤 | リファクタリング | [RFD0164](../../memo/0164_nn_forward_amp_consolidation_10rfd.md) | 残件有り | NN 実行設定への AMP の集約（全 Agent 対象） |
| [issue-20261115-d3e094](issue-20261115-d3e094.md) | 未着手 | 0.5 | — | コード | その他 | 324_dqn, 321_agent_core | アルゴリズム | 調査 | — | 残件有り | RNDの改良版のSND（targetも自己教師で学ぶ蒸留）を、RNDの評価が落ち着いたあとに試すかを検討する |
| [issue-20261124-f9f964](issue-20261124-f9f964.md) | 未着手 | 0.5 | — | コード | RFD | 315_nn | 基盤 | リファクタリング | — | 残件有り | nn.hpp（RL に依らない層）の NN 呼び出し情報に、行の開始の印 episode_start の名前が残り、Forwarder の口と渡し方がそろわない |
| [issue-20261126-4c7b4e](issue-20261126-4c7b4e.md) | 対応中 | 1.6 | [issue-20261125-822a3e](issue-20261125-822a3e.md) | ハーネス | ハーネス保守 | 311_dev_tools | 開発 | 機能改善 | [RFD0203](../../memo/0203_wiki_page_yaml_header_10rfd.md) | 残件有り | サマリのページに YAML ヘッダが無く、Obsidian で題名や材料の日付を列にした一覧を作れない |
| [issue-20261103-ca1a85](issue-20261103-ca1a85.md) | 未着手 | 1.6 | [issue-20261103-1beaf9](issue-20261103-1beaf9.md) | コード | 監査 | 318_rl_core | 学習基盤 | リファクタリング | — | 残件有り | SerialとPipelineのDoStepが初期化・経験の組み立て・通知・カウンタ更新を別々に持ち、既に食い違っている |
| [issue-20261103-124da5](issue-20261103-124da5.md) | 未着手 | 1.5 | [issue-20261103-3e1cf6](issue-20261103-3e1cf6.md) | コード | RFD | 321_agent_core, 318_rl_core, 322_env_individual | アルゴリズム | 機能追加 | [RFD0167](../../memo/0167_smdp_transition_duration_10rfd.md) | 残件有り | SMDP 対応（遷移ごとの経過時間を割引に通す） |
| [issue-20261103-736e39](issue-20261103-736e39.md) | 未着手 | 1.4 | [issue-20261103-75b8da](issue-20261103-75b8da.md), [issue-20261107-949e8a](issue-20261107-949e8a.md) | コード | RFD | 324_dqn, 321_agent_core, 318_rl_core, 322_env_individual, 110_runner_app | アルゴリズム | 機能追加 | [RFD0173](../../memo/0173_intrinsic_reward_novelty_10rfd.md) | 残件有り | 内的報酬（NGU・E3B のエピソード内の新しさと RND）と方策の組 |
| [issue-20261129-3b0dfd](issue-20261129-3b0dfd.md) | 未着手 | 1.4 | [issue-20261103-7c8cd7](issue-20261103-7c8cd7.md) | コード | その他 | 316_config, 110_runner_app | 基盤 | 機能改善 | — | 残件有り | 設定ファイルをalgoごとに分け、使うalgoのファイルだけを読み込んで、使わないAgentのキーを実効設定に入れない案 |
| [issue-20261103-6661d2](issue-20261103-6661d2.md) | 未着手 | 1.3 | [issue-20261103-f39d10](issue-20261103-f39d10.md), [issue-20261103-2d66d2](issue-20261103-2d66d2.md) | コード | RFD | 318_rl_core, 324_dqn, 110_runner_app | 学習基盤 | 機能追加 | [RFD0136](../../memo/0136_best_checkpoint_10rfd.md) | 残件有り | best checkpoint の自動保存（eval 自己ベスト更新時の重み保持） |
| [issue-20261115-b02db6](issue-20261115-b02db6.md) | 未着手 | 1.3 | [issue-20261103-b4e5c9](issue-20261103-b4e5c9.md) | コード | その他 | 316_config, 324_dqn, 315_nn | 基盤 | リファクタリング | — | 残件有り | RND の Head の出力次元 intrinsic.rnd.output_dim が rnd の直下にあり、Head の初期値 intrinsic.rnd.head.init.* と置き場が分かれている |
| [issue-20261103-13bc20](issue-20261103-13bc20.md) | 未着手 | 0.8 | [issue-20261103-3e1cf6](issue-20261103-3e1cf6.md) | コード | RFD | 322_env_individual | Env | 機能追加 | [RFD0086](../../memo/0086_dropmerge_macro_actions_10rfd.md) | 残件有り | DropMerge のマクロ行動（落ち着くまで待つ・繰り返し回数の離散化） |
| [issue-20261108-227b05](issue-20261108-227b05.md) | 未着手 | 0.8 | [issue-20261103-736e39](issue-20261103-736e39.md) | コード | RFD | 324_dqn, 321_agent_core | アルゴリズム | 調査 | — | 残件有り | RNDのpredictorを周期的に初期化してbonusを続かせる案は、GridMazeとLunarLanderの試行で利得が無く、実装を戻した |
| [issue-20261103-578986](issue-20261103-578986.md) | 未着手 | 0.6 | [issue-20261103-b68e49](issue-20261103-b68e49.md) | コード | RFD | 318_rl_core, 319_gui, 110_runner_app | 学習基盤 | 機能追加 | [RFD0160](../../memo/0160_input_target_train_forced_action_10rfd.md) | 残件有り | 操作入力の入力先切替と Train 側の強制行動（学習への反映） |
| [issue-20261103-5a783c](issue-20261103-5a783c.md) | 未着手 | 0.6 | [issue-20261103-124da5](issue-20261103-124da5.md), [issue-20261103-75b8da](issue-20261103-75b8da.md) | コード | RFD | 321_agent_core, 322_env_individual | アルゴリズム | 機能追加 | [RFD0162](../../memo/0162_decision_aligned_nstep_10rfd.md) | 残件有り | 次の判断まで遡る n-step（判断単位の可変長 n-step） |
| [issue-20261215-bcc177](issue-20261215-bcc177.md) | 未着手 | 0.6 | [issue-20261215-6da261](issue-20261215-6da261.md) | コード | RFD | 315_nn | 基盤 | 機能追加 | — | 残件有り | token の並びのまとめ方が平均と先頭の token に限られ、学習するまとめと、先頭の token を除いた平均が無い |

着手できる 289 / 待ち 12 / 保留 0 / 次版 0 / 解決 0

## 解決待ち

AI の判定が「残件無し」で、解決でない課題。解決にするかは開発者が決める（コミットの準備で持ちかける）。

| ID | 状態 | AIの判定 | 判定日 | 課題 |
|---|---|---|---|---|
| [issue-20261107-949e8a](issue-20261107-949e8a.md) | 対応中 | 残件無し | 2026-12-25 | AtariのRAMメトリクスに値の種類数とビットを数える畳み方が無く、Montezumaの訪れた部屋の数や持ち物を記録できない |
| [issue-20261117-eedd0c](issue-20261117-eedd0c.md) | 調査中 | 残件無し | 2026-12-25 | Evaluation Trace の単一行選択テストが合成ドラッグ後に失敗する |
| [issue-20261202-44ff00](issue-20261202-44ff00.md) | 未着手 | 残件無し | 2026-12-25 | Replay の先読み中に、記憶の行の優先度更新を調べる DQN テストがまれに失敗する |

## 再開候補

解決の日付以後に（解決の日付が無ければ日付によらず）AI の判定が「残件有り」になった解決の課題。状態を戻すかは開発者が決める。

該当する課題はありません。

## 課題の無い RFD

docs/memo 直下の RFD のうち、どの課題の rfd からも指されないもの。その RFD の仕事の課題を作るか、題材の課題の rfd に書く。

該当する RFD はありません。

## 対応内容のある未着手の課題

状態が未着手なのに、対応内容に行がある課題。行の置き場（対応でない行は anet-create-issue の「起票のあとの追記」の節へ）と状態を確かめる。開発者が未着手へ戻した課題のように、どちらも正しければそのままでよい（状態は開発者が決める）。

| ID | 起票日 | 課題 |
|---|---|---|
| [issue-20261115-657248](issue-20261115-657248.md) | 2026-11-15 | 既存のソースと設定を、最新の規約（include の順・クラス宣言の区切り・関数名の形など）に合わせてまとめて点検し直す |
| [issue-20261115-b02db6](issue-20261115-b02db6.md) | 2026-11-15 | RND の Head の出力次元 intrinsic.rnd.output_dim が rnd の直下にあり、Head の初期値 intrinsic.rnd.head.init.* と置き場が分かれている |
