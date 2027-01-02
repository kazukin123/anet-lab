# 作業ノート: PERの重要度重みを何で割るか

優先度付き経験再生（PER）で、抽選後の重要度重みをどの集合の値で割るかを調べた。抽選確率を P、件数を N、補正の強さを β とする。

## 1. 最大で割る目的と対象

- 確認日 2026-12-19。PER 原論文の §3.4 と、Dopamine の JAX Rainbow の学習時に抽選してから損失に重みを渡す箇所を読んだ。
- 原論文では、補正の重みを (N P) の −β 乗とする。最大重みで割る理由は、各行に掛ける倍率を 1 以下に抑えて学習を安定させるためである。ここから、最適化後のパラメータの変化量まで同じ倍率になるとはいえない。
- Dopamine では優先抽選したバッチの確率に 1e-10 を足し、平方根の逆数を求め、そのバッチの最大重みで割る。優先抽選を使わない分岐では重みを 1 にする。
- 出典は [Schaul らの論文 §3.4](https://arxiv.org/pdf/1511.05952#page=5) と [Dopamine の rainbow_agent.py](https://github.com/google/dopamine/blob/master/dopamine/jax/agents/rainbow/rainbow_agent.py#L390-L414)。

## 2. PFRL では正規化を外しても補正を残せる

- 確認日 2026-12-19。PFRL の公開ソースで、PrioritizedReplayBuffer.sample から weights_from_probabilities をたどった。
- normalize_by_max が batch ならバッチ内、memory なら記憶全体の最小確率を基準にする。正の β では最小確率が最大重みに対応する。True は batch と同じ扱いになる。False では記憶の件数と抽選確率の積を −β 乗して返す。補正を外す操作とは異なる。
- 出典は [PFRL の prioritized モジュール](https://pfrl.readthedocs.io/en/latest/_modules/pfrl/replay_buffers/prioritized.html)。

## 3. LaBER-mean の平均を取る対象

- 確認日 2026-12-19。LaBER 論文の正規化の導出と MinAtar の比較を照合した。
- LaBER-mean は、再抽選する前の大きな候補集合を使い、勾配ノルムの近似値の平均を求める。再抽選した学習用バッチの重要度重みを、その重みの平均で割る操作とは異なる。
- MinAtar の図 1 では、候補の件数を学習バッチの 4 倍にした比較で LaBER-max が LaBER-mean と LaBER-lazy に劣った。この比較から、通常の PER で抽選後の重みを平均で割ると成績が上がるとは判断できない。
- 出典は [Lahire らの論文 §3.3・§4、図 1](https://proceedings.mlr.press/v162/lahire22a/lahire22a.pdf)。

## 4. 正規化を変えたときにパラメータの動きをどう比べるか

- 確認日 2026-12-19。MosaicML Composer の DecoupledAdamW の指標と集計処理を読み、Karras らが重みの大きさと更新幅を比較した箇所を確認した。どちらも PER の正規化方式を比較した結果ではない。
- Composer はパラメータごとに更新ベクトルとパラメータの L2 ノルムを別々に出す。更新ベクトルは Adam の状態、学習率、重み減衰などから計算する。更新前後のパラメータを保存して引き算する実装ではない。
- Karras らは拡散モデルで、Adam を使っていても重みが大きくなると重みに対する更新の割合が小さくなる点を論じた。更新幅とその割合は別々に動き得る。
- PER の比較での読み方を数値例で確かめた。更新前のパラメータを θ、更新後との差を Δθ とする。‖Δθ‖₂ が 0.1 のままでも、‖θ‖₂ が 10 から 20 になれば、‖Δθ‖₂ / ‖θ‖₂ は 0.01 から 0.005 になる。全体の比を求めるときは、分子と分母をそれぞれ全要素から計算する。層ごとの比を二乗して足しても全体の比は得られない。例えば 2 層とも更新幅が 0.1、重みのノルムが 10 なら全体の比は 0.01 で、各比の二乗和の平方根は約 0.0141 になる。
- 出典は [Composer の DecoupledAdamW の metric_functions と report_per_parameter_metrics](https://docs.mosaicml.com/projects/composer/en/stable/_modules/composer/optim/decoupled_weight_decay.html) と [Karras らの論文の重みの成長と CONFIG E](https://openaccess.thecvf.com/content/CVPR2024/papers/Karras_Analyzing_and_Improving_the_Training_Dynamics_of_Diffusion_Models_CVPR_2024_paper.pdf#page=4)。
