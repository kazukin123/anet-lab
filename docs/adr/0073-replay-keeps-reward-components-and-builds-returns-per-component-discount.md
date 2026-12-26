# Replay は報酬を成分ごとに記録し、成分ごとの割引率で収益を作る。成分の意味は持たない

> 2026-12-26 注記（[RFD0235](../memo/0235_state_value_network_10rfd.md) D12、[ADR 0114](0114-replay-discounted-return-columns-are-named-and-may-use-return-only-rewards.md)）: Push の報酬は、成分のあとに、割引収益の計算だけに使う列を持てるようになった。この列は成分ではなく、n-step の収益も初期優先度も作らない。成分の数と意味、成分ごとの割引率の扱い、Replay が成分の意味を持たないことは変わらない。

価値の分解（[PRD 121](../memo/0121_extrinsic_intrinsic_value_decomposition_10rfd.md)）で外的報酬と内的報酬を別々の Head で学び、内的だけ割引率を変えられるようにするため、Replay は 1 step の報酬を複数の成分で受け取り、成分ごとの割引率で n-step の収益と初期優先度の見積もりの入力を作ることに決める。成分の数は Replay を組むときに決まり、1 成分なら今と同じ値になる。Replay は成分の意味も、合わせるときの重みも、終端のマスクも持たず、定数と schedule の割引率の扱いは [ADR 0065](0065-scheduled-gamma-recomputes-return-at-sample.md) の規則を成分ごとに当てる。

## Considered Options

- **Replay は step の報酬だけを成分で持ち、収益は Learner が抽選のあとに作る**: 成分が 1 つのときは、今と同じ値を保つために、定数の割引率で Push 時に保存する経路を残す必要がある（ADR 0065）。成分があるときだけ別の経路にすると、収益を作る経路が 2 通りになる。却下
- **内的報酬という名前の 2 本目の報酬を Replay に足す**: 汎用の Replay に、特定のアルゴリズムの名前と意味が入る。却下
- **重みを掛けてから足した 1 本の報酬のまま保存する（今の形）**: 重みを途中で変えても過去の遷移に効かず、成分ごとに割引率や終端の扱いを変えられない。価値の分解が無効のときの形として残す

## Consequences

- 窓の収益（skip が使う）の成分ごとの対応は作らない。成分が 2 つ以上の Replay に窓の規則を渡したら ERROR にする。価値の分解と skip を一緒に使う形を作るときに足す。
