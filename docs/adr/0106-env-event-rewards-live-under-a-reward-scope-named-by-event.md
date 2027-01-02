# Env の出来事ごとの報酬は reward のスコープに出来事の名前で置き、名前に符号を持たせない

出来事に結び付けた報酬の設定は、DropMerge の `<出来事>_penalty` と GridMaze の `reward_<出来事>` の 2 つの型があり、Atari に Life を失った step の報酬を足すと 3 つ目の型になるところだった（[RFD0221](../memo/0221_atari_life_loss_penalty_10rfd.md)）。**Env が出来事に結び付けて返す報酬の値（ゲームの点を決める値を除く）は `<Env>.reward.<出来事の名前>` に置き、値は報酬そのもので符号は自由とし、名前に `penalty`・`bonus` を使わず、符号を検査しない。報酬の単位が報酬のモードで変わるときは [ADR 0092](0092-mode-dependent-config-keys-live-in-per-mode-namespaces-under-concern-scopes.md) の形で `reward.mode` を置いてモードの名前空間に持ち、ほかの関心のモードや有効フラグ、ゲームによってその出来事が起きないときも、設定キーは `reward` に置いたまま、使われないまま黙って読む。**

## Considered Options

- **平らな `<出来事>_penalty` にそろえる**: 名前が符号を言うのに、値の符号は自由で、検査もしていない。却下。
- **平らな `reward_<出来事>` にそろえる**: 報酬の単位がモードで変わる Atari（切らない点と、−1・0・1 に切った報酬）で、モードの名前空間を置く場所が無い。却下。
- **有効フラグでしか使われない報酬（DropMerge の NoDropTimeout）は、フラグのまとまりごとモードの形（[ADR 0092](0092-mode-dependent-config-keys-live-in-per-mode-namespaces-under-concern-scopes.md)）へ移す**: フラグが観測の次元にも結び付き（[ADR 0014](0014-dropmerge-nodroptimeout-loss-not-truncation.md)）、報酬の名前をそろえることとは別の関心になる。報酬は `reward` に置き、まとまりの組み替えは別に扱う。却下。
- **新しく足す Atari だけをこの型にする**: あとで移しても移す量は同じだが、3 つの型が並ぶ期間ができる。並ぶ期間を作らず、今ある 8 つの設定キーと Atari の `reward_clip` も、同じ変更で移す。却下。
