# DropKeys で外すキーは保存する Frame からも外し、DefaultDQN は受入れの出力のキーで観測を絞る

Env がほかの Agent 用に大きな観測キーを出す構成で、`DropKeys` で外したキーも Replay に積み、Actor が device へ運んでいた（[RFD0226](../memo/0226_dropkeys_drops_keys_from_frame_at_intake_10rfd.md)）。**`DropKeys` は経験の受入れでもキーを落とし（Frame は Env の観測のキーの一部になる）、Actor・可視化・行ごとのフラグがある経験では、DefaultDQN が、作った受入れの Forwarder の出力のキーで観測を絞る**ことにした（RND と評価 Runner は今までどおり Env の観測を読む）。受入れはキーを落とすだけで値を変えない、という決まりの上で、部品と公開ヘッダを変えずに済むためである。

## Considered Options

- **統計を更新せずに Frame を作る依頼の種類を足す**: 受入れで値を変える部品ができても Actor と Replay がそろうが、部品ごとに分岐が要り、公開ヘッダが変わる。受入れで値を変える部品が要るようになったら見直す。却下。
- **保存するとき用の逆方向の口を作る**（[ADR 0084](0084-forwarder-is-common-interface-and-chain-serves-requests-named-by-input-and-product.md) の先送り）: キーを落とすだけなら、受入れ（順方向）の出力がそのまま保存する形になる。却下。
- **lane を振り分ける側が子ごとにキーを外す、Replay が Network の bind しないキーを自動で積まない**: 前者は子ごとに spec を作り替える仕組みが要り、後者は暗黙の動きで、並びの部品が読むキーも数えることになる。却下。
