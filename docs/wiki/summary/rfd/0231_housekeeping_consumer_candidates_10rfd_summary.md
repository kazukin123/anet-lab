---
title: housekeeping に、使う側のリポジトリが自分の候補の行を足せる口を作る
page_kind: サマリ
material: "[[docs/memo/0231_housekeeping_consumer_candidates_10rfd.md|0231_housekeeping_consumer_candidates_10rfd]]"
material_kind: RFD
concepts:
  - "[[docs/wiki/concepts/framework/311_dev_tools.md|開発プロセス・開発ツール・テスト基盤（311）]]"
updated: 2026-12-18
---
# housekeeping に、使う側のリポジトリが自分の候補の行を足せる口を作る

[anet-lab](../../../../README.md) › [wiki の目録](../../index.md) › [サマリの一覧](../README.md#rfd)

## 元の材料

[RFD0231: housekeeping に、使う側のリポジトリが自分の候補の行を足せる口を作る](../../../memo/0231_housekeeping_consumer_candidates_10rfd.md) blob:f4f3ea43152749ff825db1e32846f35b45145838

## 要点

- グリルで決めた RFD で、未実装。課題は 1 件（454e5e）。
- housekeeping の候補は SKILL の表の 7 つに固定されていて、anet-lab を使う側のリポジトリは、anet-lab を書き換えずに自分の定期の作業を候補に足せない。
- 使う側は、自分のルートの `reports/housekeeping/candidates.json` に行の配列を書く。行は `name`・`skill`・`check`・`position`・`unit`・`pct`・`minutes` の 7 つの欄を持つ。
- 足した行は skill の名前を書き、了承されると、組み込みと同じくその skill の SKILL.md に従う。コマンドを直接起動する行は作らない。
- 検査と前提条件のコマンドの起動は、`reports/tools/housekeeping_candidates.py` が行い、JSON を返す。使う側も `reports/tools/` を anet-lab へのリンクで持つので、同じパスで届く。
- 前提条件のコマンド（シェルを通さない引数の並び）の終了値が 0 なら選び、1 なら選ばない。1 でも標準エラーに出力があれば、選ばずに最後の 1 行を報告に出す。それ以外の値・起動できない・60 秒を超えたときは、その行だけを外してその回のどの報告にも書き（予算に入る候補が無いときも）、ほかの選定は続ける。only / skip で外れる行のコマンドは回さない。コマンドは書き込みをしない約束である。
- 並びは、`position` が `first` の行、組み込みの候補、`last` の行の順。同じ側はファイルに書いた順。
- ファイルの誤り（読めない、欄の欠けや未知の欄、値の範囲の外、名前の重なり、skill がどちらの面にも無い）は、実行案の前に housekeeping 全体を止める。skill が片方の面にだけあるときは、その行だけを外す。名前に接頭辞は求めない。
- 組み込みの 7 候補の表と前提条件の文は変えない。起草では道具を足さずに AI が SKILL に従う形だったが、別モデルの検討で、使う側から道具に届くことが分かり、決め直した。

## 内容

### 問題とゴール

使う側のリポジトリは anet-lab の skill をリンクで使い、housekeeping も自分のルートで回すが、候補の表は anet-lab の SKILL の中にある。ゴールは、使う側のファイルに書くだけで行を足せること、足した行を先頭に置けること、前提条件を終了値で判定できること、足した行も較正・only / skip・了承・`runs.jsonl` に乗ることである。

### 決めた形と退けた形

組み込みも同じ行の形のファイルへ移す形は、置き場が 2 か所の写しになるか、使う側から anet-lab の中を読む決まりが要るので退けた。置き場は、housekeeping の記録の置き場で `runs.jsonl` と並ぶ `reports/housekeeping/` にした。書き方は、Claude Code と Codex でシェルが違っても同じに回せるよう、JSON とシェルを通さない引数の並びにした。優先の順は、開発者の選択で、行ごとに先頭か末尾かを書く欄を持つ形にした（推奨は常に先頭だった）。

### 実装と受入

足すのは道具とそのテストで、変えるのは housekeeping の SKILL.md と skills README の `.agents` と `.claude` の 2 組と、設計 160 の道具の箇条である。同じ表に `memory-tidy` を足す RFD0112 とは、どちらが先でもよいが、終了値の約束が 2 つ並ぶ。受入は 9 項で、写しの一致、文書の決まり、道具のテスト（ファイルの誤り 17 の場合と判定の各行）、一時の `candidates.json` を置いた `dry-run` の試走（並び、両方の面での判定、止まり方、空のときと only / skip）、使う側と同じ形のフォルダでの道具の試走、約束の範囲である。

## 主要な概念

- [開発プロセス・開発ツール・テスト基盤（311）](../../concepts/framework/311_dev_tools.md)
