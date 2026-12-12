# 要る系列の範囲は並びの部品の設定に書き、出来た Forwarder が答えて、置き場の持ち主がそれに合わせる

重ねる枚数とキーは Agent 全体の設定に置き、Sample の束の spec は ReplayBuffer が答えていたので、直前の行動のように系列を読む部品を足すたびに、Agent が範囲を解いて、行動選択の側と ReplayBuffer の両方へ配る必要があった（[RFD0142](../memo/0142_agent_prev_action_obs_10rfd.md)、[ADR 0095](0095-frame-stack-setting-is-agent-wide-and-replay-buffer-answers-sample-spec.md) を改め、[ADR 0094](0094-forwarders-are-built-per-request-and-builders-are-not-forwarders.md) と [ADR 0096](0096-stack-axis-and-chain-validity-are-ensured-by-the-caller-not-the-forwarder-mechanism.md) の一部を改める）。**直近の系列は、並びの外の置き場（`LaneTimeTensorStore` の実体で、Actor ごとと ReplayBuffer の保存にある）が持ち、要る範囲は、並びの部品の設定に書いて、1 行ぶんの spec から作った Forwarder が、範囲と束の spec を答え、置き場の持ち主（Actor と、Learner が作る ReplayBuffer）が、その範囲で置き場を作って束を切り出し、Forwarder に渡す**ことを決定する。ReplayBuffer にとっての上流は Forwarder で、範囲を書く所が 1 か所になり、系列を読む部品を足すときに Agent を直さずに済むためである。

## Considered Options

- **範囲を、Agent 全体の設定から Agent が作って配る**: 口を足さずに済むが、範囲を書く所と、部品を書く所が分かれたままになる。却下。
- **使う側が、Forwarder を作る前に、Builder に範囲を聞く公開の口を足す**: 出来たものではなく、作る側に聞くことになる。却下（並びが、部品を作る前に、中で部品に範囲を聞くことは行う）。
- **仮の spec で Forwarder を作って範囲を聞き、作り直す**: 作る回数が増え、仮の spec の意味が口から読めない。却下。
- **部品が、置き場を直接読む**: ロックと、基準点の決め方が、部品に漏れる。却下。
- **直前の行動を、Frame のキーとして保存する**: 置き場を足さずに済むが、ReplayBuffer が行動を二重に持ち、系列の持ち方が、足す入力ごとに増える。却下。
