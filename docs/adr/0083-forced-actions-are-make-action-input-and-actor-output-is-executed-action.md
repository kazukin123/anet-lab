# 強制行動は `MakeAction` の入力とし、Actor の出力を実行された行動にする

> 2026-12-13 注記（[ADR 0109](0109-per-row-active-flag-lives-in-batchstate-and-the-receiving-agent-decides-how-to-handle-inactive-rows.md)）。有効な行のフラグが偽の行では、Actor の出力を実行せず、呼び出し側が捨てる。フラグが真の行と、フラグを立てない構成では、Actor の出力をそのまま実行する判断は、引き続き有効である。

強制行動を Runner が Actor の出力のあとで差し替えていたので、Actor は自分の出力が実行されたかを知らず、初期優先度のヒントを作り直す専用の仕組み（`WithAction` と、そのためだけの aux）が要り、TempoRL の skip の状態は強制を知らなかった（[PRD161](../memo/0161_observation_pipeline_10rfd.md)）。**強制行動は lane ごとの入力として `MakeAction` へ渡し、Actor が方策の選択のあとに反映して、Actor の出力をそのまま実行する**ことを決定する。行動から作る値（ヒント、skip の判断、直前の行動）が、どれも実行された 1 つの行動から作られる。

## Considered Options

- **あとからの差し替えを残し、作り直す値を足していく**: 行動から作る値が増えるたびに、差し替えの側も増える。却下。
- **lane 数ぶんの印と行動だけで表す**: 指定のほとんどは 1 lane で、呼ぶ側が lane 数を調べて組み立てることになる。1 lane 用とまとめ用の 2 つの作り方を持つ、1 つの型にした。
