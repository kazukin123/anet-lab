# 行ごとの「有効な行」のフラグは BatchState に置き、偽の行の扱いは受け取った Agent に任せる

席ごとに別の Agent を束ねる構成では、同じ呼び出しの中に、ある Agent が扱う行と扱わない行が混ざるが、`BatchState` には行を区別する欄が無かった（[RFD0225](../memo/0225_active_rows_in_batch_state_and_default_dqn_10rfd.md)）。**行ごとの bool の欄 `BatchState::active` を足し、未定義なら全部の行を有効とし、偽の行をどう扱うかは、受け取った Agent が決める**ことにした。フラグは、行動選択と経験の両方で要る行の性質で、`MakeActionOptions` は Learner に渡らず、束ねる側が行を抜き出して渡す形では、lane ごとの状態を番号で引く直しが子に残るためである。

## Considered Options

- **行動選択に渡す要求（`MakeActionOptions`）の欄にする**（[ADR 0072](0072-make-action-inputs-are-passed-per-call-through-runner-step-not-registered.md) の帰結に沿う形）: Learner に渡らず、経験の側に別の道が要る。却下。
- **観測に新しい鍵を足す**: フラグは局面の性質ではなく、子ごとに値が違う。観測を重ねる処理と Replay が、鍵を観測として扱う。却下。
- **束ねる側が行を抜き出し、lane の番号を添えて渡す**: 子が lane ごとの状態を番号で引く直しが残り、扱いを Agent に任せられない。却下。
- **行動の info の `decision` に載せる**: skip で同じ行動を続けている行の印で、意味が違う。却下。
- **基底の Actor・Learner の口が検査してから実装を呼ぶ**: 対応していない Agent が必ず止まるが、全部の Agent が通る口の形を変える。受け取る側が共通の検査を呼ぶ形にした。却下。
