# 作業ノート: 行動選択の側の直近の履歴と Replay の保存の持ち方の事例

行動選択の側が持つ直近の系列（観測・行動・再帰の状態）と、Replay の保存を、外のライブラリがどう持ち、行動選択と学習で同じ読み方を使っているかの事例。RFD0142 のグリルで、Actor の側の直近の系列の置き場と Replay の保存を、同じ置き場のクラスの実体にする形（範囲の問い S2 の W）の先例を確かめるために調べた。行番号は取れていない。

## 1. RLlib の新しい API は、エピソードを両側の運び手にし、同じ connector を両側で使う

- 確かめた日: 2026-12-08
- 確かめた手段: 公式文書を web 取得で読んだ。ソース（`ray/rllib/connectors/` と `ray/rllib/env/single_agent_episode.py`）は取得が 404 で、確かめていない。
- 分かったこと:
  - エピソードのオブジェクト（`SingleAgentEpisode`）が、環境を回す側から学習の側へ、Replay から学習の側へ、データを運ぶ単位である。観測・行動・報酬・Module の出力を step の並びで持つ。
  - 切り分けたエピソードは、手前の数 step を「lookback buffer」として持つ。既定は 1 step で、設定（`episode_lookback_horizon`）で伸ばす。getter は、負の番号で手前を読む指定（`neg_index_as_lookback`）と、範囲の外を決まった値で埋める指定（`fill`）を持つ。
  - フレーム積層は 1 つのクラス（`FrameStacking`）で、行動選択の側（env から Module への並び）と、学習の側（Learner の並び。`as_learner_connector=True`）の両方に同じクラスを置く。どちらも、エピソードが持つ単一の観測から重ねた観測を作り、重ねたものはエピソードに保存しない。開始より前は 0 で埋める。
  - 再帰の状態は、両側の既定の並びに入る部品（`AddStatesFromEpisodesToBatch`、`AddTimeDimToBatchAndZeroPad`）が、エピソードから取り出して batch に足す。
  - 直前の行動と報酬を入力に足す既製の connector（`PrevActionsPrevRewards`）は、読んだ 4 ページには出てこなかった（存在は記憶による。未確認）。
  - 「行動選択と学習で同じ読み方を使う」ことを一般則として述べる文は、読んだ範囲には無い。積層の例が、その形になっている。
- 出典:
  - RLlib "Episodes". https://docs.ray.io/en/latest/rllib/single-agent-episode.html
  - RLlib "ConnectorV2 and ConnectorV2 pipelines". https://docs.ray.io/en/latest/rllib/connector-v2.html
  - RLlib "Env-to-module pipelines". https://docs.ray.io/en/latest/rllib/env-to-module-connector.html
  - RLlib "Learner connector pipelines"（"Example: Stacking the N most recent observations" の節）. https://docs.ray.io/en/latest/rllib/learner-connector.html

## 2. Reverb の TrajectoryWriter は、足した step の履歴を列ごとに参照し、列ごとに違う長さで切り出す

- 確かめた日: 2026-12-08
- 確かめた手段: 公開リポジトリの README と `reverb/trajectory_writer.py` を web 取得で読んだ。
- 分かったこと:
  - 書き手（`TrajectoryWriter`）は、step を足す口（`append`）と、足したデータへの列ごとの参照（`history`）と、参照を組み合わせて標本を登録する口（`create_item`）を持つ。
  - 列ごとに違う長さで切り出して 1 つの標本にできる（README の例は、観測を後ろ 5 つ、行動と報酬を後ろ 4 つ）。
  - データは 1 度だけ保存し、標本は保存したデータへの参照である。重なる標本がデータを二重に持たない。
  - 履歴は標本を作るために読む。行動選択のために履歴を読む使い方は、読んだ範囲には無い（読んだ側の読み）。
- 出典:
  - Reverb README. https://github.com/google-deepmind/reverb/blob/master/README.md
  - `reverb/trajectory_writer.py`. https://github.com/google-deepmind/reverb/blob/master/reverb/trajectory_writer.py

## 3. MuZero の公開擬似コードは、同じ関数で行動選択と学習の入力を作る

- 確かめた日: 2026-12-08
- 確かめた手段: 論文に付く擬似コード（`pseudocode.py`）を web 取得で読んだ。
- 分かったこと:
  - ゲームのオブジェクト（`Game`）が履歴を持ち、指定した位置の入力を作る関数（`make_image(state_index)`）を持つ。
  - 行動選択（`play_game`）は最新の位置（-1）でこの関数を呼び、学習の batch 作り（`ReplayBuffer.sample_batch`）は抽選した位置で同じ関数を呼ぶ。
  - Replay はゲームを丸ごと持つ（`save_game`）。行動選択の側の履歴と Replay の中身が、同じ型である。
- 出典: Schrittwieser ほか. "Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model." arXiv 1911.08265 の付属ファイル。https://arxiv.org/src/1911.08265v2/anc/pseudocode.py

## 4. rlpyt は、直前の行動と報酬を Agent の標準の入力にし、Replay は最新の Frame だけを保存する

- 確かめた日: 2026-12-08
- 確かめた手段: 公開リポジトリの `rlpyt/agents/base.py`、`rlpyt/replays/frame.py`、`rlpyt/replays/sequence/n_step.py` を web 取得で読んだ。
- 分かったこと:
  - Agent の標準の入力は、観測・直前の行動・直前の報酬の 3 つ組（`AgentInputs`）である。再帰の学習用は、これに最初の再帰の状態を足す（`AgentInputsRnn`）。
  - フレームを扱う Replay（`FrameBufferMixin`）は、最新の Frame だけを保存し、抽出のときに重ねた観測を組み立てる。
  - 系列の Replay（`SequenceNStepReturnBuffer`）は、再帰の状態を step ごとか一定の間隔で保存する（`rnn_state_interval`）。
  - 行動選択の側で重ねた観測を作る箇所と、Replay の積み直しと同じコードを使うかは、確かめていない。
- 出典:
  - https://github.com/astooke/rlpyt/blob/master/rlpyt/agents/base.py
  - https://github.com/astooke/rlpyt/blob/master/rlpyt/replays/frame.py
  - https://github.com/astooke/rlpyt/blob/master/rlpyt/replays/sequence/n_step.py

## 5. Stable-Baselines3 は、積層の履歴と Replay を別のクラスで持つ

- 確かめた日: 2026-12-08
- 確かめた手段: 公開リポジトリの `stable_baselines3/common/buffers.py` と `stable_baselines3/common/vec_env/stacked_observations.py` を web 取得で読んだ。
- 分かったこと:
  - Replay（`ReplayBuffer`）と rollout（`RolloutBuffer`）は、共通の基底（`BaseBuffer`）から作る。
  - フレーム積層の履歴は、環境の wrapper の側の別のクラス（`StackedObservations`）が持つ。reset で 0 にしてから、最新の位置に書く。
  - Replay は、重ねたあとの観測を保存する（環境の wrapper が重ねたものを受け取るため。読んだ側の読み）。
- 出典:
  - https://github.com/DLR-RM/stable-baselines3/blob/master/stable_baselines3/common/buffers.py
  - https://github.com/DLR-RM/stable-baselines3/blob/master/stable_baselines3/common/vec_env/stacked_observations.py

## 6. Tianshou は、Replay が抽出のときに重ね、行動選択の側は環境の wrapper に任せる

- 確かめた日: 2026-12-08
- 確かめた手段: 公開リポジトリの `tianshou/data/buffer/buffer_base.py` を web 取得で読んだ（`buffer/base.py` は 404）。
- 分かったこと:
  - Replay は、重ねる枚数（`stack_num`）を持ち、抽出の口（`get`）が、1 つ前の位置をたどる関数（`prev`）で後ろ向きに集めて重ねる。
  - エピソードの開始では、1 つ前の位置が同じ位置を返す。開始より前は、最初の Frame の繰り返しになると読める（推測。動かして確かめていない）。
  - 行動選択の側の積層は Replay を使わず、環境の wrapper で行う。
- 出典: https://github.com/thu-ml/tianshou/blob/master/tianshou/data/buffer/buffer_base.py

## 7. 手元のサーベイで確かめてある事例

- 確かめた日: 2026-12-08
- 確かめた手段: リポジトリのサーベイを読んだ（新しい web 取得はしていない）。
- 分かったこと:
  - TorchRL のフレーム積層（CatFrames）は、環境の側で重ねる作りと、Replay の側で抽出のときに重ねる作りの 2 通りを持つ。Replay は、storage・sampler・writer・transform を差し替える構成である。再帰の状態は、tensordict に載せて運ぶ部品（`TensorDictPrimer`、`InitTracker`）で扱う。
  - R2D2 は、長さ 80・重なり 40 の系列を Replay に入れ、エピソードの境はまたがず、行動時の再帰の状態の保存と burn-in を併用する。recurrent PPO は、rollout の先頭の状態を保存する。
- 出典:
  - [TorchRL のサーベイ](../survey/torchrl_survey_2026-11-20.md)（§3.3、§4.2）
  - [RNN 系の強化学習のサーベイ](../survey/rnn_family_rl_survey_2026-12-02.md)（§4.3、§4.5、§5.1、§5.2）

## 8. 確かめていないもの

- 確かめた日: 2026-12-08
- 確かめた手段: なし（記憶による、または取得できなかった）。
- 分かったこと:
  - RLlib のソース（connector と エピソードの実装）は 404 で読めていない。lookback の裏の実装（`InfiniteLookbackBuffer`）は記憶による。
  - Acme の adder、SEED RL の系列の置き場、Sample Factory、LightZero、Dopamine の Replay は、調べていない（Dopamine の「Replay が抽出のときに重ねる」は記憶による）。
- 出典: なし
