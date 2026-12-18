# RFD0218 の受入検証

[RFD0218](../../../../../docs/memo/0218_top_episode_shorter_on_tie_10rfd.md) の受入 6・10 を実行する。Windows で Release の `AnetRLRunner` をビルドし、Montezuma の ROM と `data/workspaces/AtariRnd-02` を使える状態で、リポジトリルートから実行する。

```bash
./.venv/Scripts/python.exe src/core/base/testdata/rfd0218/acceptance.py
```

ステージ 118 の引数に `fresh_shorter`、寿命 2,000,000、上限 4,000,000 exp step を指定する。最初に `38_agent_top_episode/11_count` が 1 以上になった記録を読んで、該当する Runner に終了を要求する。上限は Runner の自動 pause に設定し、終了要求の前に上限到達をログに残す。上限まで記憶が空だったことを確認できた場合は seed を 2 に変えて 1 回試す。

実効設定のモード、寿命、`episodic_life`、追加の 6 指標、採用・入れ替えのログの長さを確認する。成功の終了値は 0。2 本とも記憶が空で長さが未確認なら 2。起動・照合の失敗はエラーを表示する。

`--show-arguments` を付けるとステージ 118 から展開した引数を表示する。終了済みの Run を照合する場合は、`--verify-run` にその Run フォルダを渡す。
