# RFD0231: housekeeping に、使う側のリポジトリが自分の候補の行を足せる口を作る

> 2026-12-18 起票。グリルで決めた（§4.1 の D1〜D7 と D15・D17〜D19 は問いへの答え、§4.2 の D8〜D14・D16・D20〜D27 は前提から導いたもの、§4.3 の S1〜S16 は細部の一覧を推奨の既定で埋めたもの）。起草のあと別モデル（Fable）の検討を入れ、その論点から D15 を決め直し（起草では「道具を足さない」）、D17〜D27 と S11〜S16 を足した。
> 起点: anet-lab を使う側のリポジトリで、そのリポジトリの定期の作業を housekeeping の最初に入れたいが、その手段が無いと分かった。開発者は、anet-lab に一般の口を足し、使う側はその口に行を書く形を選んだ（§9 の 1）。
> 課題: [issue-20261218-454e5e](../management/issues/issue-20261218-454e5e.md)（§8 の対応表）。

## 1. 目的と問題

### 1.1 問題

[anet-housekeeping](../../.agents/skills/anet-housekeeping/SKILL.md) の候補は、SKILL の「候補と前提条件」の表にある 7 つ（stats・wiki-lint・audit・translate・survey・harness-map・atlas）で、優先の順も本文に固定されている（P1）。anet-lab を使う側のリポジトリは、anet-lab の skill をリンクで使い、housekeeping も自分のルートで回す（P6）。しかし、自分の定期の作業（そのリポジトリの道具で回す集計など）を候補に足すには、anet-lab の SKILL を書き換えるほかに手段が無い。そのため、使う側の定期の作業を housekeeping の予算と順に入れられず、手で呼ぶことになり、抜けやすい。

### 1.2 ゴール

- G1: 使う側のリポジトリが、自分のリポジトリのファイルに書くだけで、housekeeping の候補の行を足せる。anet-lab のファイルは書き換えない。
- G2: 足した行を、優先の順の先頭に置ける。
- G3: 足した行の前提条件を、決まったコマンドの終了値で判定できる（0＝対象がある、1＝対象が無い、それ以外＝失敗）。
- G4: 足した行も、組み込みの候補と同じく、見積もりの較正、only / skip、実行前の了承、runs.jsonl の記録に乗る。
- G5: 題材の課題 [issue-20261218-454e5e](../management/issues/issue-20261218-454e5e.md) が片付く。

### 1.3 非ゴール（退けた案と、本当の制約か）

- N1: 使う側の具体の作業（集計の道具や、それを回す skill）は作らない。退ける案は「anet-lab の側で使う側の作業を用意する」案である。本当の制約である。作業の中身は使う側のリポジトリが持ち、anet-lab に使う側の事情を混ぜない（P9）。
- N2: 予算の読み方と、実行前に了承を取る流れは変えない。退ける案は「足した行に専用の予算枠を設ける」案である。本当の制約ではないが、ゴールに要らない。今の流れに乗せるだけで G4 を満たせる。
- N3: housekeeping 以外の skill（audit の観点など）に、使う側の口を足すことは扱わない。退ける案は「どの skill にも使う側の差し込み口を足す」案である。本当の制約ではない。別の関心なので、要るときに別の RFD にする。
- N4: 質問を要する作業（RFD の起票など）を、足した行の候補にできるようにはしない。退ける案は「足した行の作業だけは了承のあとに質問してよい」案である。本当の制約である。了承のあとは質問しない約束（P5）と合わず、RFD0114 でも同じ理由で RFD の起票を候補から退けた（P10）。

### 1.4 機構とゴールの対応

| 足すもの・変えるもの | ゴールへの寄与 | 課題 |
|---|---|---|
| 使う側の候補のファイル `reports/housekeeping/candidates.json`（D3・D4・§5.1） | G1 | 454e5e |
| 検査と前提条件の判定をする道具 `reports/tools/housekeeping_candidates.py`（D15・§5.2・§5.3・§5.5） | G1・G3（使う側からも同じパスで届き、両方の面で同じに判定する） | 454e5e |
| 足した行の並べ方（`position` の欄。D6・§5.4） | G2 | 454e5e |
| 前提条件のコマンドと終了値の決まり（D5・D17・D18・S9・§5.3） | G3 | 454e5e |
| 足した行を、組み込みと同じ選定・了承・実行・記録に通す決まりと、ファイルの検査（D2・D7・D9・D10・D20〜D22・D24・D25・§5.2・§5.6） | G4 | 454e5e |

### 1.5 成功の測り方

- §7 の受入を満たす。
- `reports/housekeeping/candidates.json` に 1 行を書くと、anet-lab のファイルを変えずに、その行が housekeeping の実行案に出る（受入 A4）。使う側と同じ形のフォルダでも、道具がその行を選ぶ（受入 A8）。
- 前提条件のコマンドの失敗と、ファイルの誤りが、どちらも実行案の前か実行案の中に毎回見え、Claude Code と Codex で同じに出る（受入 A3・A5・A6）。
- candidates.json が無いリポジトリ（anet-lab 自身を含む）では、選定の結果が今と変わらない（受入 A7）。

## 2. 前提

| 番号 | 種類 | 内容 | 出典 | 確かめ |
|---|---|---|---|---|
| P1 | 事実 | 候補は SKILL の表に 7 つあり、既定の優先順も本文に固定されている | [anet-housekeeping](../../.agents/skills/anet-housekeeping/SKILL.md) 28〜40 行 | 済み |
| P2 | 既存部品の働き | 了承された候補は、表の「スキル」の列の skill の `SKILL.md` を読んで、その手順に従って実行する | [anet-housekeeping](../../.agents/skills/anet-housekeeping/SKILL.md) 56〜58 行 | 済み |
| P3 | 既存部品の働き | 見積もりは、`runs.jsonl` の同じ `name` の直近 5 件の `pct` と `minutes` の中央値を使い、無ければ表の初期見積を使う | [anet-housekeeping](../../.agents/skills/anet-housekeeping/SKILL.md) 42〜44 行 | 済み |
| P4 | 守る線 | housekeeping が書くのは、各 skill の出力先と `reports/housekeeping/` だけである | [anet-housekeeping](../../.agents/skills/anet-housekeeping/SKILL.md) 79 行 | 済み |
| P5 | 守る線 | 定常整備系の約束: 実行前の了承は housekeeping が取り、了承後の各作業は質問して止まらない。出力は `reports/` の下に置く（`docs/` は GitHub Pages に配信される） | [skills README](../../.agents/skills/README.md) 37 行 | 済み |
| P6 | 事実 | 使う側のリポジトリは、anet-lab を submodule として持ち、skill を 1 本ずつリンクで使う。housekeeping は使う側のルートで動くので、SKILL の相対パスは使う側のファイルを指す。使う側も自分の `reports/housekeeping/runs.jsonl` を持つ | 使う側のリポジトリの AGENTS.md とフォルダの中身で確かめた（2026-12-18） | 済み |
| P7 | 事実 | 今の前提条件は、AI が読んで判定する文である（ファイルの有無・日付、コマンドの出力の読み取り） | [anet-housekeeping](../../.agents/skills/anet-housekeeping/SKILL.md) 32〜38 行 | 済み |
| P8 | 過去の判断 | まだ実装していない RFD0112 は、同じ表に候補 `memory-tidy` を足す。その前提条件は、`memory_support.py scan` の出力を AI が読んで判定し、終了コードが 0 以外なら選ばない | [RFD0112](0112_claude_memory_tidy_10rfd.md) §5.3（190〜199 行） | 済み |
| P9 | 過去の判断 | プロジェクト固有のファイル名や検査を、共通の作業契約に埋め込まない | [311 のトピック別まとめ](../wiki/concepts/framework/311_dev_tools.md) 252 行（RFD0087）、[ADR 0049](../adr/0049-process-contract-kept-project-neutral-anet-specifics-in-registry-and-viewpoints.md) | 済み |
| P10 | 過去の判断 | RFD の起票を housekeeping の候補にする形は、了承後は質問しない約束と合わないとして退けた | [RFD0114](0114_findings_intake_and_fix_rfd_10rfd.md) 84 行 | 済み |
| P11 | 守る線 | SKILL は `.agents/skills/` と `.claude/skills/` の 2 か所の実体コピーで、直したら両方へ反映する。skill の本体でないものは 2 か所にコピーしない | [skills README](../../.agents/skills/README.md) 3 行、[311 のトピック別まとめ](../wiki/concepts/framework/311_dev_tools.md) 286 行（RFD0197） | 済み |
| P12 | 守る線 | housekeeping に候補を足しても、`runs.jsonl` の既存の行は書き換えない | [311 のトピック別まとめ](../wiki/concepts/framework/311_dev_tools.md) 271 行（RFD0112） | 済み |
| P13 | 守る線 | クリーンブレーク: 旧い形のための互換の層を残さない | [AGENTS.md](../../AGENTS.md) の「クリーンブレーク方針」 | 済み |
| P14 | 事実 | Claude Code の Bash の道具は POSIX のシェル（Git Bash）、Codex は PowerShell でコマンドを回す。同じコマンドの文字列でも、引用符・変数・区切りの読み方が違う | Claude Code と Codex の道具の入力の定義（2026-12-18 に確認） | 対象外 |
| P15 | 守る線 | Fail-Fast 原則: 前もって検証できる誤り（パス、スキーマ、宣言の整合）は実行まで潜伏させず、明示要求の不履行はエラーにする。補助の操作の失敗は、知らせたうえで続ける。原則の表は Run の設定を例に書いてあり、本書は skill が読む設定ファイルに同じ考えを当てる | [AGENTS.md](../../AGENTS.md) の「Fail-Fast 原則」 | 対象外 |
| P16 | 事実 | 使う側のリポジトリは、`reports/tools/` を anet-lab の `reports/tools/` へのリンクで持つ。組み込みの wiki-lint の前提条件も、repo の `.venv` から `reports/tools/wiki_support.py scan` を回す形である | 使う側のリポジトリの AGENTS.md と `.gitignore`（2026-12-18 に確認）、[anet-housekeeping](../../.agents/skills/anet-housekeeping/SKILL.md) 33 行 | 対象外 |
| P17 | 守る線 | 了承の前は、選定と見積もりに必要な読み取り専用の調査だけを行う | [anet-housekeeping](../../.agents/skills/anet-housekeeping/SKILL.md) 53 行 | 対象外 |
| P18 | 事実 | 使う側のリポジトリの `.agents/skills/` と `.claude/skills/` は、skill を 1 本ずつリンクで入れる本物のフォルダで、anet-lab の skills README は入らない | 使う側のリポジトリの AGENTS.md（2026-12-18 に確認） | 対象外 |

## 3. 現状（2026-12-18 に確かめた）

### 3.1 候補の表と選定

- 表の列は、名前・スキル・前提条件・単位・初期見積（消費率 / 分）である（[SKILL](../../.agents/skills/anet-housekeeping/SKILL.md) 30 行）。
- 手順 2 で候補ごとに前提条件を確かめ、通ったものを優先順に並べて only / skip を当てる。手順 3 で、残予算と残時間に収まる限り上から取る。`dry-run` は手順 4 で選定結果を報告して終わる（同 49〜51 行）。
- 了承された候補は、手順 6 で 1 単位ずつ実行し、`runs.jsonl` に 1 行足す（同 56〜59 行）。行の形は `run_id`・`tool`・`name`・`unit`・`started`・`ended`・`minutes`・`pct_before`・`pct_after`・`pct`・`outcome`・`note` である（同 63〜71 行）。

### 3.2 使う側のリポジトリでの動き

使う側のリポジトリは、anet-lab を submodule として持ち、anet-lab の skill を 1 本ずつリンクで自分の `.agents/skills/` と `.claude/skills/` に入れて使う。使う側だけの skill も、同じフォルダに並ぶ。housekeeping は使う側のルートで動き、`reports/housekeeping/runs.jsonl` などの相対パスは使う側のファイルを指す（P6）。組み込みの 7 候補の前提条件も、使う側のファイルに対して判定される。

### 3.3 同じ表を触る、まだ実装していない RFD

`docs/memo` の直下の RFD（本書を除く）を `housekeeping` で検索した（2026-12-18。`git grep -l housekeeping -- ':(glob)docs/memo/*_10rfd.md'` で、本書を除いて 10 本: 0112・0114・0120・0157・0187・0195・0197・0202・0208・0219）。指す課題がすべて解決の 0114・0120・0195・0197・0208 を除くと、[RFD0112](0112_claude_memory_tidy_10rfd.md)・[RFD0157](0157_test_line_coverage_10rfd.md)・[RFD0187](0187_issue_list_views_10rfd.md)・[RFD0202](0202_wiki_accumulate_and_lookup_10rfd.md)・[RFD0219](0219_wiki_summary_list_page_10rfd.md) の 5 本が残る。候補の表に行を足すのは RFD0112 だけである。RFD0157 は housekeeping から回す案に触れるだけ（62 行）、RFD0187 は更新のきっかけの選択肢に挙げるだけ（59 行）、RFD0202 は wiki の点検の前提条件を事実として引き、housekeeping の報告をリンクの直しの対象に数えるだけ、RFD0219 は wiki の点検の手順の中で housekeeping の `dry-run` に触れるだけ（353 行）で、どれも候補の表・前提条件・選定の決まりを変えない。

## 4. 確定事項

### 4.1 問いで決めたこと

D15・D17〜D19 は、別モデルの検討の論点を受けた問いで決めた。

| 番号 | 決定 | 理由 | 前提 |
|---|---|---|---|
| D1 | 組み込みの 7 候補は、SKILL の表のまま残し、前提条件も AI が読んで判定する文のままにする。使う側の行だけを、別のファイル（D3・D4）から読む | G1〜G4 は組み込みの形を変えずに満たせる。組み込みも同じ行の形のファイルへ移すと、置き場が skill のフォルダなら 2 か所の写しになり（P11）、`reports/` なら使う側のルートから anet-lab の submodule の中を読む決まりが要る。前提条件の形を 1 つにそろえることは別の関心である | P7・P11 |
| D2 | 足した行には skill の名前を書き、housekeeping は、組み込みの候補と同じく、その skill の `SKILL.md` を読んで従う。作業そのものとしてコマンドを直接起動する行は作らない（前提条件のコマンド `check` は、選ぶかを決めるだけで、作業ではない） | 書き込み先（P4）と了承後の約束（P5）を、今の決まりのまま守れる。スクリプトだけの作業は、それを回す短い skill で包める | P2・P4・P5 |
| D3 | 候補の行のファイルは、housekeeping を回したリポジトリのルートから見た `reports/housekeeping/` の下に置く | housekeeping の記録の置き場で、使う側の `runs.jsonl` と並ぶ（P6）。`reports/` の下に手で書く設定を置く前例もある（`reports/tools/categories.json`）。AGENTS.md の節は毎回の会話で読まれる文書に候補のデータを混ぜ、`.agents/` の下は使う側でリンクの置き場として追跡されない | P4・P5・P6 |
| D4 | ファイルは `reports/housekeeping/candidates.json` の JSON の 1 ファイルで、中身は行の配列にする。前提条件のコマンドは、シェルを通さない「プログラムと引数の並び」で書く | Claude Code と Codex でシェルが違っても（P14）、同じに回せる。JSON として読めないことや欄の欠けを、機械的に見つけられる。Markdown の表では、`\|` を含むコマンドがセルを壊す | P14 |
| D5 | 前提条件のコマンドの終了値が 0 なら、その行を選ぶ。1 なら選ばない。それ以外の値のとき、コマンドを起動できないとき、時間の上限（S9）を超えたときは、その行だけを選ばず、その回の報告（§5.7）に行の名前・コマンド・終了値（起動できない、打ち切った、はその旨）を書き、ほかの候補の選定は続ける | 失敗を了承の前に毎回見せつつ、ほかの定常整備を止めない。失敗は 1 行の中で閉じている。1 と同じく選ばないだけにすると、失敗と「対象が無い」を区別できず、黙った代替になる | P15 |
| D6 | 足した行は、行ごとに先頭か末尾かを書く欄（`position`）を持つ。優先の順は、先頭の行、組み込みの候補（既定の優先順）、末尾の行の順で、同じ側の行どうしはファイルに書いた順にする | 後回しにしたい重い作業も足せるようにする（開発者の選択。推奨は、欄を持たず常に組み込みより前に置く形だった）。どの組み込みの前かを書く形は、組み込みの名前が使う側との約束になるので退けた | §9 の 1 |
| D7 | candidates.json の、コマンドを回す前に分かる誤り（§5.2 の検査に当たるもの）は、実行案を出す前に housekeeping 全体を止め、どの行のどの欄の誤りかを報告する。`dry-run` でも同じに止める | 書いた設定の誤りを実行の前に止める Fail-Fast 原則の考えを、skill が読む設定ファイルに当てる（P15）。止まるのは了承の前なので、作業が途中で止まる損は無い。コマンドを回したあとの失敗（D5）とは、実行の前か後かで扱いが分かれる | P15・D5 |
| D15 | 検査（§5.2）と、前提条件のコマンドの起動・打ち切り・終了値の判定（§5.3）は、`reports/tools/` に足す道具 1 本が行い、結果を JSON で返す。housekeeping を回す AI は、その JSON を読んで並べ、選定・実行案・報告に使う（起草では §4.2 で「道具を足さない」と導いていたが、その根拠にした「使う側のルートから anet-lab の道具の置き場を決める決まりが無い」が事実と違った（P16）ので、問いで決め直した） | 使う側からも同じパスで届き（P16）、組み込みの wiki-lint と同じ使い方になる。D4 の「シェルを通さない」は、道具がプログラムを直接起動するときだけ成り立つ。§5.2・§5.3 は機械的な決まりなので、テストで固定できる | P16・D4 |
| D17 | 前提条件のコマンドが終了値 1 で終わり、標準エラーに空でない出力があるときは、選ばないうえで、その回の報告（§5.7）に「選ばなかった（標準エラーあり）」として、行の名前と標準エラーの最後の空でない 1 行を出す。標準エラーが空の 1 は、今のとおり報告に書かない | Python は捕まえない例外でも終了値 1 で終わるので、そのままでは最も起きやすい失敗が「対象が無い」に黙って紛れる（D5 が避ける形）。失敗に数えると、警告を標準エラーに出す正常な 1 まで失敗に見え、0・1・それ以外の約束（G3）がぼやける | D5・G3 |
| D18 | 行の `skill` が、どちらの面の場所（S7）にも無いときは、実行案の前に全体を止める（§5.2）。今の面には無く、もう片方の面にだけあるときは、その行だけ選ばず、その回の報告（§5.7）に「この面に無い」と書き、ほかの選定は続ける。道具は、両方の面の場所を見る | どちらの面にも無いのは書き手の誤り（綴りなど）で、実行の前に止める（D7・P15）。片方の面だけで回す作業は意図した形で、RFD0112 の `memory-tidy` も面で分かれる候補を認める（P8）。全体を止めると、もう片方の面で組み込みの候補まで回せなくなる | D7・P8・P15 |
| D19 | 使う側の行の `name` に、決まった接頭辞は求めない。組み込みの候補と名前が重なったら、今のとおり実行案の前に止まり（§5.2）、使う側が行の名前を変える | 組み込みの候補を足すのはまれで、重なっても止まって名前が示されるので、1 か所の書き換えで直る（D7）。接頭辞の規則は、組み込みと使う側の両方の名前の決め方を縛る | D7 |

### 4.2 前提から導いたこと

| 番号 | 決定 | 根拠 |
|---|---|---|
| D8 | 足した行の前提条件のコマンドは、housekeeping を回したリポジトリのルートを作業フォルダにして回す | P6（housekeeping は使う側のルートで動き、相対パスは使う側を指す）、D3 |
| D9 | 足した行の作業も、組み込みと同じく `runs.jsonl` に 1 単位 1 行を足し、`name` に行の名前を書く。行の形は変えない。既存の行は書き換えない | P3・P12、D2 |
| D10 | 足した行の見積もりの較正と only / skip は、行の名前で、今の決まりのまま動く。較正の記録が無い行は、行の初期見積（`pct`・`minutes`）を使う | P3、D9 |
| D11 | 足した行が呼ぶ skill も、定常整備系の約束（了承後は質問しない、git の書き込みをしない、出力は各 skill が定める固定パス、1 単位ごとに保存）に従う。この約束を skills README と housekeeping の SKILL に書く（D22） | P5・N4、D2 |
| D12 | candidates.json が無いか、中身が空の配列なら、足した行は無いものとし、選定は今と同じに動く。anet-lab 自身もこれに当たる | D3・D4 |
| D13 | SKILL の変更は `.agents/skills/` と `.claude/skills/` の両方に入れ、2 つの中身を同じにする。candidates.json の形の説明は SKILL の本文に書き、skill のフォルダに別のファイルを足さない | P11 |
| D14 | 互換の層は持たない。旧い形が無いので、移す元も無い | P13 |
| D16 | RFD0112 との実装の順序は §6.6 のとおりにする | P8 |
| D20 | `check` のコマンドは書き込みをしない（読み取り専用）。housekeeping と、それが呼ぶ skill は、`candidates.json` を書かない。どちらも SKILL に書く（後者は「禁止」に足す）。道具はこれを強制できないので、約束として書く | P17（了承の前は読み取り専用の調査だけ）。`check` は了承の前と `dry-run` でも回る（§5.3）。呼ばれる skill が `candidates.json` を書き換えると、次の回に了承の前に回るコマンドが変わる |
| D21 | 足した行は、only / skip で外れるものを、`check` を回す前に外す。外した行の `check` は回さない。組み込みの候補の扱い（前提条件を確かめてから only / skip を当てる）は変えない | P17、D10。組み込みの前提条件は読むだけだが、足した行の `check` はプログラムの起動である |
| D22 | 定常整備系の約束（D11）を、skills README に加えて、housekeeping の SKILL の本文にも書く。了承のあとで、足した行の作業に質問が要ると分かった単位は、質問せずに `outcome: failed` で `runs.jsonl` に記録し、理由を `note` と完了報告に書いて次の単位へ進む | P18（使う側からは skills README が見えない）、P5・N4、`runs.jsonl` の `outcome` の値（[SKILL](../../.agents/skills/anet-housekeeping/SKILL.md) 71 行） |
| D23 | skills README の「anet-housekeeping が呼ぶ候補と対応」の行（35 行）に、`candidates.json` の行は、その行の `skill` を呼ぶことを足す | D2 |
| D24 | 足した行は、1 回の実行で 1 単位にする。複数の単位を取るのは、組み込みの translate だけの例外のまま | [SKILL](../../.agents/skills/anet-housekeeping/SKILL.md) 50 行、S6 |
| D25 | 道具を起動できないとき（repo の `.venv` が無いなど）と、道具の終了値が 0・1 以外のときは、`candidates.json` があるのに足した行を読めないので、実行案を出す前に housekeeping 全体を止め、道具の出力を報告する。`candidates.json` が無ければ、道具を回さない | D7・P15（明示した要求の不履行を黙って通さない）、D12 |
| D26 | 前提条件の判定（§5.3）の受入は、Claude Code と Codex の両方の面で回す。使う側と同じ形（skill と `reports/tools/` をリンクで入れたフォルダ）でも、道具を 1 回回して確かめる | G1、D4・P14（面でシェルが違っても同じに回ることを確かめる） |
| D27 | 組み込みの候補 `memory-tidy`（RFD0112）は、終了コード 0 以外を「選ばず、理由を報告する」とし、本書の足した行の約束（1 は選ばず、標準エラーが空なら報告しない）と違う。同じ SKILL に 2 つの約束が並ぶことを §6.6 に書く | P8、D5・D17 |

### 4.3 細部（推奨の既定で埋めた）

| 番号 | 事項 | 決めたこと | 理由 |
|---|---|---|---|
| S1 | 欄の名前 | `name`・`skill`・`check`・`position`・`unit`・`pct`・`minutes` の 7 つ | `runs.jsonl` の `name`・`unit`・`pct`・`minutes` と同じ語にそろえる（§3.1） |
| S2 | `position` の値 | `"first"`（先頭）か `"last"`（末尾）だけ。省略は誤り | 既定を置くと、書き忘れが黙って先頭に入る |
| S3 | `name` の形 | 英小文字・数字・ハイフンだけで、英小文字で始まる。組み込みの候補の名前とも、ファイルの中のほかの行の名前とも重ねない | 組み込みの名前と同じ形にし、only / skip と較正を名前 1 つで引けるようにする（D10） |
| S4 | `pct` と `minutes` | `pct` は 0 より大きく 100 以下の JSON の数、`minutes` は 1 以上で、小数点も指数も持たない JSON の整数（`10.0` は誤り）。どちらも `true`・`false` は誤り | 表の初期見積（消費率 / 分）と同じ単位にする |
| S5 | `check` の形 | 1 個以上の空でない文字列の並び。先頭は次のどちらか。(1) コマンド名: `/` も `\` も含まない文字列。PATH で探す。(2) 相対パス: `/` か `\` を含み、絶対パスでない（ドライブ名や `/`・`\` で始まらない）文字列。リポジトリのルートを起点に解決する。絶対パスは誤り。先頭が `.py`・`.bat`・`.cmd`・`.ps1`・`.sh` で終わるもの（大文字と小文字を区別しない）も誤り | シェルを通さない D4 の形。Windows では、これらのファイルはシェルなしで起動できない。絶対パスは、使う側の機械ごとに違い、リポジトリに書く設定にそぐわない（S16） |
| S6 | `unit` の形 | 空でない文字列。実行案と `runs.jsonl` の `unit` に写すだけ | 表の「単位」の列と同じ働き |
| S7 | skill の確かめ | リポジトリのルートの下に、Claude Code なら `.claude/skills/<skill>/SKILL.md`、Codex なら `.agents/skills/<skill>/SKILL.md` があること | それぞれの面が skill を読む場所 |
| S8 | 未知の欄 | 決まった 7 つ以外の欄があれば誤り | 綴りの誤りを黙って読み飛ばさない（P15） |
| S9 | 前提条件のコマンドの時間の上限 | 60 秒。超えたら打ち切り、D5 の失敗として扱う | 止まらないコマンドで、選定が進まなくなるのを防ぐ |
| S10 | 出どころと理由の表示 | その回の報告（§5.7）では、足した行に「candidates.json」と出どころを添える。終了値が 0 の行には、前提条件のコマンドの標準出力の最後の空でない 1 行を、選んだ理由として添える（出力が空なら添えない） | 組み込みの行と見分けられ、「新しい対象が 3 件」のような理由を見せられる |
| S11 | 道具の名前と置き場 | `reports/tools/housekeeping_candidates.py`。テストは `reports/tools/housekeeping_candidates_test.py` | `stage_issue_memos.py` とそのテストと同じ並べ方。使う側からもリンクで同じパスで届く（P16） |
| S12 | 道具の呼び方 | リポジトリのルートで、repo の `.venv` の Python から `reports/tools/housekeeping_candidates.py --surface claude\|codex --builtin <組み込みの候補の名前をカンマで> [--only a,b] [--skip a,b]` を回す。`--builtin` には、その時点の SKILL の表の名前の列を全部渡す | 組み込みの wiki-lint と同じ回し方（P16）。面と組み込みの名前を引数で受けるので、道具は SKILL の表を読まない |
| S13 | 道具が返す形 | 標準出力に JSON を 1 つ返す（§5.5） | housekeeping は、この JSON だけで並び・実行案・報告を組める |
| S14 | 道具自身の終了値 | 0＝判定を終えた（行の失敗があっても 0）、1＝§5.2 の誤りで止めた、2＝引数の誤り | 0・1・2 の約束を道具自身にもそろえる。argparse の既定も 2 |
| S15 | 文字コード | `check` のコマンドは、環境変数に `PYTHONUTF8=1` を足して起動する。標準出力と標準エラーは UTF-8 として読み、読めない文字は置き換える | Windows の Python が日本語を cp932 で出して化けるのを防ぎ、壊れた出力でも道具を止めない |
| S16 | `check` の例 | 例と受入には、`.venv/Scripts/python.exe` のように、リポジトリのルートからの相対パスで Python を書く（絶対パスは S5 で誤り） | どの Python で回るかを、その面の PATH に任せない |

## 5. 仕様

### 5.1 candidates.json の形

`reports/housekeeping/candidates.json` は、行（JSON のオブジェクト）の配列である。各行は S1 の 7 つの欄をすべて持ち、ほかの欄を持たない（S8）。

```json
[
  {
    "name": "weekly-tally",
    "skill": "xxx-weekly-tally",
    "check": [".venv/Scripts/python.exe", "tools/weekly_tally.py", "--check"],
    "position": "first",
    "unit": "1 回",
    "pct": 5,
    "minutes": 10
  }
]
```

| 欄 | 型と値域 | 意味 |
|---|---|---|
| `name` | 文字列。英小文字・数字・ハイフンだけで、英小文字で始まる（S3）。重なりは §5.2 の 4 で見る（D19） | 候補の名前。only / skip、較正、`runs.jsonl` の `name` に使う（D9・D10） |
| `skill` | 空でない文字列。`SKILL.md` の在りかは §5.2 の 4 と §5.3 で見る（S7・D18） | 了承されたときに読んで従う skill（D2） |
| `check` | 1 個以上の空でない文字列の並び。先頭は S5 の形 | 前提条件のコマンド。リポジトリのルートで、シェルを通さずに回す（D4・D8）。書き込みをしない（D20） |
| `position` | `"first"` か `"last"`（S2） | 並べる側（D6） |
| `unit` | 空でない文字列（S6） | 単位。実行案と `runs.jsonl` の `unit` に写す |
| `pct` | 0 より大きく 100 以下の数。真偽値は誤り（S4） | 初期見積の消費率 |
| `minutes` | 1 以上の整数。小数点か指数を持つ数と、真偽値は誤り（S4） | 初期見積の分 |

### 5.2 ファイルの検査（D7・D18・D19）

道具（S11）は、`check` を 1 つも回す前に、次の 1〜4 を上から順に当てる。2〜4 は、その項に当たる誤りを全部集め、1 つでもあればそこで止める（あとの項は当てない）。止めたときは、`ok: false` と、その項の誤りの一覧を返し、終了値 1 で終える（S14）。housekeeping は、そのとき実行案を出さずに止まり（`dry-run` でも同じ）、誤りの一覧を報告する。誤りの項目の形は §5.5 のとおりである。

1. ファイルが無い。→ 誤りではない。足した行は無い（D12）。ただし housekeeping は、ファイルが無ければ道具を回さない（D25）。
2. JSON として読めない。または、いちばん外側が配列でない。（ファイルの単位の誤り）
3. 配列の要素ごとに、要素がオブジェクトでない、S1 の欄のどれかが無い、S1 にない欄がある（S8）、欄の型や値が §5.1 の表の「型と値域」に合わない（`check` の先頭の形（S5）を含む）。1 つの要素に複数の誤りがあれば全部を、複数の要素に誤りがあれば全部の要素の誤りを、一覧に入れる。
4. `name` が `--builtin` の名前かほかの要素の `name` と重なる（重なった要素はどれも）、または `skill` の `SKILL.md` が S7 のどちらの場所にも無い。当たる要素を全部、一覧に入れる。

空の配列は 2〜4 のどれにも当たらず、足した行は無い（D12）。

### 5.3 前提条件の判定（D5・D8・D17・D18・D21・S9）

検査を通った行ごとに、ファイルの順で、次の表を上から当て、最初に当たった行の結果にする。`check` を回すのは表の 3 行目より下だけで、1 回に 1 行ずつ回す。回すときは、リポジトリのルートを作業フォルダにし、シェルを通さずに 1 つのプログラムの起動として、環境変数に `PYTHONUTF8=1` を足して起動する（D4・D8・S15）。

| 当たる条件 | 結果（`result`） | 選ぶか | その回の報告に書くもの（§5.7） |
|---|---|---|---|
| `--only` があり、その名前に無い。または `--skip` の名前にある（`check` は回さない。D21） | `option` | 選ばない | 書かない（組み込みの候補で only / skip が外したときと同じ） |
| `skill` の `SKILL.md` が、今の面（`--surface`）の場所に無い（もう片方の面にだけある。`check` は回さない。D18） | `other_surface` | 選ばない | `name` と「この面に無い」 |
| 起動できない（プログラムが見つからないなど） | `failed`（`failure: "not_started"`） | 選ばない | `name`・`check`・「起動できない」 |
| 60 秒を超えた（S9）。打ち切る | `failed`（`failure: "timeout"`） | 選ばない | `name`・`check`・「打ち切った」 |
| 終了値が 0 | `selected` | 選ぶ | 標準出力の最後の空でない 1 行を、選んだ理由として添える（空なら添えない。S10） |
| 終了値が 1 で、標準エラーが空でない | `stderr` | 選ばない | `name` と「選ばなかった（標準エラーあり）」と、標準エラーの最後の空でない 1 行（D17） |
| 終了値が 1 で、標準エラーが空 | `not_selected` | 選ばない | 書かない |
| 上のどれにも当たらない（終了値が 2・3 以上・負の値など） | `failed`（`failure: "exit"`） | 選ばない | `name`・`check`・終了値 |

失敗の行があっても、ほかの行の判定は続け、道具は終了値 0 で終える（D5・S14）。

### 5.4 並び（D6・D21）

housekeeping は、組み込みの候補の前提条件を今のとおり確かめて only / skip を当て、道具の結果のうち `selected` の行と合わせて、次の順に並べる（手順 2）。

1. `position` が `"first"` の `selected` の行（ファイルに書いた順）
2. 組み込みの候補（既定の優先順）
3. `position` が `"last"` の `selected` の行（ファイルに書いた順）

手順 3 の選定（残予算と残時間に収まる限り上から取る）は、この並びに当てる。足した行は、1 回の実行で 1 単位である（D24）。

### 5.5 道具の口（S11〜S14）

呼び方:

```text
<repo の .venv の Python> reports/tools/housekeeping_candidates.py --surface claude|codex --builtin <名前をカンマで> [--only a,b] [--skip a,b]
```

- リポジトリのルートで回す。`--surface` と `--builtin` は必須で、`--builtin` には SKILL の表の名前の列を全部渡す（S12）。`--only` と `--skip` は、housekeeping の引数の `only=`・`skip=` をそのまま渡す。
- 標準出力に JSON を 1 つ出す。形は次のとおり。

```json
{
  "ok": true,
  "errors": [],
  "rows": [
    {
      "name": "weekly-tally", "skill": "xxx-weekly-tally",
      "check": [".venv/Scripts/python.exe", "tools/weekly_tally.py", "--check"],
      "position": "first", "unit": "1 回", "pct": 5, "minutes": 10,
      "result": "selected", "exit_code": 0, "failure": null,
      "reason_line": "新しい対象が 3 件", "stderr_line": null
    }
  ]
}
```

- `ok` が `false` のとき、`errors` に §5.2 の誤りの項目を並べ、`rows` は空にする。誤りの項目は、いつも次の 6 つの鍵を持ち、当たらないものは `null` にする。
  - `rule`: 当たった §5.2 の項の番号（2・3・4）
  - `index`: 行の番号（配列の何番目か、1 から数える）。ファイルの単位の誤り（項 2）では `null`
  - `name`: その要素の `name` が文字列なら、その値。ほかは `null`
  - `field`: 欄の名前。ファイルの単位の誤りと、要素がオブジェクトでない誤りでは `null`
  - `value`: 書かれていた値（JSON の値のまま）。欄が無い誤り、ファイルの単位の誤りでは `null`。要素がオブジェクトでない誤りでは、その要素
  - `expected`: 期待する形を書いた文字列（空にしない）
- `rows` は、ファイルの順に全部の行を並べる。`result` は §5.3 の表の値。`exit_code` は、`check` を回して終了値を得た行だけ数、ほかは `null`。`failure` は `failed` の行だけ `not_started`・`timeout`・`exit` のどれか、ほかは `null`。`reason_line` は `selected` の行だけ（標準出力が空なら `null`）、`stderr_line` は `stderr` の行だけ持つ。
- 道具自身の終了値は S14 のとおり。

### 5.6 実行と記録（D2・D9・D10・D22）

- 見積もりは、`name` で `runs.jsonl` を引き、直近 5 件の中央値を使う。記録が無ければ、行の `pct` と `minutes` を使う（D10）。
- 了承された足した行は、組み込みと同じく、`skill` の `SKILL.md` を読んでその手順に従う（D2）。開始と終了の時刻と使用率を記録し、`runs.jsonl` に 1 行足す。`name` は行の `name`、`unit` は行の `unit` である（D9）。
- 足した行が呼ぶ skill は、定常整備系の約束に従う（D11・D22）。質問が要ると分かった単位は、質問せずに `outcome: failed` で記録し、理由を `note` と完了報告に書いて次へ進む（D22）。

### 5.7 その回の報告（D5・D17・D18・D25・S10）

housekeeping がその回に出す報告は、手順の分かれ方で次のどれか 1 つである。表を上から当て、最初に当たった行で扱う（たとえば、`dry-run` でも、前提条件を通る候補が無ければ 2 行目、`dry-run` でなく候補が無ければ 4 行目ではなく 2 行目になる）。

| 場合 | 手順 | 報告 |
|---|---|---|
| §5.2 の誤りか D25 で止めた | 2 | 誤りの一覧か道具の出力だけ |
| 前提条件を通る候補が 1 つも無い（only / skip で外れた結果を含む） | 2 で終える（`dry-run` でも同じ） | 「前提条件を通る候補が無い」と、下の「選ばなかった候補」 |
| `dry-run`（予算に入る候補が 0 個のときを含む） | 3 の選定のあと、4 で終える（予算に入る候補が 0 個でも、3 の「予算不足」では終えない） | `dry-run` の報告 |
| `dry-run` でなく、予算に入る候補が 0 個 | 3 で終える | 「予算不足」の報告 |
| `dry-run` でなく、予算に入る候補がある | 5 の実行案、8 の完了報告 | 実行案と完了報告 |


- 道具の結果が `failed`・`stderr`・`other_surface` の行は、止めたときを除く、その回のどの報告（前提条件を通る候補が無いとき、`dry-run`、「予算不足」、実行案、完了報告）にも「選ばなかった候補（candidates.json）」として、§5.3 の表の最後の列のものを並べる。選定の結果（候補が残らない、予算に入らない）によらず、毎回見えるようにする（D5）。
- `dry-run` の報告と「予算不足」の報告は、選定の結果（予算に入った候補。0 個ならその旨）に加えて、前提条件を通った候補の全部を §5.4 の並びのまま並べ、各候補に、見積もり（消費率 / 分）と、予算に入ったかを添える。実行案も、予算で外れた候補を同じ並びの末尾に「予算で外した」と添えて並べる。
- 足した行には「candidates.json」と出どころを添える。選んだ行には、`reason_line` があれば添える。
- §5.2 の誤りで止めたときと、D25 で止めたときは、実行案を出さず、誤りの一覧か道具の出力だけを報告する。

## 6. 実装契約

### 6.1 変えるもの

- 道具 `reports/tools/housekeeping_candidates.py`（新規。§5.1〜§5.3・§5.5。D15・S11〜S15）と、そのテスト `reports/tools/housekeeping_candidates_test.py`（新規。`unittest` で書き、`stage_issue_memos_test.py` と同じく、ファイルを直接回して走る）。
- `.agents/skills/anet-housekeeping/SKILL.md` と `.claude/skills/anet-housekeeping/SKILL.md`（同じ中身。D13）
  - 「候補と前提条件」に、使う側の候補（`reports/housekeeping/candidates.json`）の節を足す。§5.1 の形、`check` が書き込みをしないこと（D20）、道具の呼び方（§5.5）、§5.3 の結果の読み方、§5.4 の並び、定常整備系の約束（D22）を書く。
  - 「既定の優先順」の文を、§5.4 の並びに合わせる。
  - 「手順」の 2 に、`candidates.json` があれば道具を回すこと、§5.2 と D25 で止めること、§5.4 の並びを入れる。2 の終わりに、前提条件を通る候補が 1 つも無ければ、§5.7 の報告を出して終えること（`dry-run` でも同じ）を入れる。3 に、`dry-run` では予算に入る候補が 0 個でも「予算不足」で終えずに 4 へ進むことと、「予算不足」の報告の項目（§5.7）を入れる。4 に、`dry-run` の報告の項目（§5.7）を入れる。6 に、足した行も `skill` の `SKILL.md` を読むこと、`runs.jsonl` の `name`・`unit`、質問が要ると分かった単位の扱い（D22）を書く。
  - 「禁止」に、`candidates.json` を書かないことを足す（D20）。
  - 「完了報告」に、§5.7 の項目を足す。
- `.agents/skills/README.md` と `.claude/skills/README.md`（同じ中身）
  - 13 行の anet-housekeeping の用途に、使う側の `reports/housekeeping/candidates.json` の行も候補にすることを足す。
  - 35 行の「anet-housekeeping が呼ぶ候補と対応」に、`candidates.json` の行はその行の `skill` を呼ぶことを足す（D23）。
  - 37 行の「anet- スキル共通の約束」の対象に、`candidates.json` の行が呼ぶ skill を足す（D11）。
- [設計 160](../design/160_applications_and_tools.jp.md) の、`reports/tools/` の道具を 1 項ずつ並べた箇条（jp は 435〜438 行、en は 436〜439 行）に、`housekeeping_candidates.py` の働きを 1 項足す（jp と en）。

### 6.2 変えないもの（本当の制約か）

- 組み込みの 7 候補の行と前提条件の文（D1）。本当の制約ではない。前提条件の形をそろえるのは別の関心である。
- 予算の読み方と了承の流れ（N2）。本当の制約ではない。ゴールに要らない。
- `runs.jsonl` の行の形と既存の行（D9・P12）。既存の行を書き換えないのは本当の制約である（過去の記録）。行の形は、足した行も同じ欄で書けるので変える理由が無い。
- 「禁止」の書き込み先（P4）。本当の制約ではない。D2・D3 により、今の決まりに収まる（`candidates.json` を書かないことは足す。D20）。
- `agents/openai.yaml`。本当の制約ではない。表示名と短い説明は、使う側の行を足しても変わらない。
- `reports/tools/categories.json`。本当の制約ではない。`^reports/tools/` の行が、新しい道具を 311 に入れる。

### 6.3 クラス一覧

> 従えない事情があれば、実装する側が理由を実装計画に書いて変えてよい（質問しない）。ただし、一覧に無い機能グループを新しく立てるときは、作る前に開発者に確かめる。

足す・変える・消すクラスは無い。道具は関数で書く。

### 6.4 移行対象

2026-12-18 に、`git grep -n -i housekeeping -- AGENTS.md CONTEXT.md docs/design docs/process docs/quality docs/agents docs/wiki/README.md .agents .claude reports/tools reports/INDEX.md` で 68 行（28 ファイル）を引き、候補の表・前提条件・優先の順・選定の決まりを書く行を拾った。道具の一覧は、`git grep -n 'stage_issue_memos' -- docs .agents .claude AGENTS.md` で、設計 160 の jp と en の道具の段落を拾った。

- 直すもの: §6.1 の 4 ファイル（`anet-housekeeping` の SKILL.md 2 本、skills README 2 本）と、設計 160 の jp と en。
- 足すもの: 道具とテスト（§6.1）。
- 直さないもの:
  - ほかの skill の SKILL.md（`anet-audit`・`anet-create-issue`・`anet-harness-map` とその `references/harness-map-contract.md`・`anet-lint-wiki`・`anet-stats`・`anet-survey-queue`・`anet-translate-docs`、`.claude` の写しも）。housekeeping から呼ばれることを書くだけで、候補の表と選定の決まりを書かない。
  - `anet-housekeeping/agents/openai.yaml`（§6.2）。
  - [wiki の規約](../wiki/README.md) 176 行・198 行。wiki-lint の行の値を書くだけで、変わらない。
  - 設計 160（jp と en）の RFD0095 の検証資材の行。housekeeping の試走に触れるだけである。
  - `docs/agents/` の動線マップ（README・`harness_map_workflow.archify.json`・`harness_map_workflow.html`）。`anet-harness-map` が作り直す生成物で、手で直さない。SKILL の変更のあと、housekeeping の候補 `harness-map` の前提条件（`.agents/skills` の差分）が通るので、次に回したときに作り直される。

### 6.5 置き場を変えるときの扱い

当たらない。追跡しているファイルやフォルダを移す・改名する・分ける・消すことはしない。

### 6.6 ほかの RFD との順序

[RFD0112](0112_claude_memory_tidy_10rfd.md) は、同じ SKILL の表に `memory-tidy` の行を足す（P8）。どちらが先でもよい。

- 本書が先のとき: RFD0112 は、本書のあとの SKILL に行を足す。housekeeping が `--builtin` に表の名前の列を全部渡すので、`memory-tidy` も名前の重なりの検査に入る。
- RFD0112 が先のとき: 本書は、`memory-tidy` を含む表に §6.1 の節を足す。「既定の優先順」の文を直すときは、そのとき表にある組み込みの候補を全部並べる。

どちらが先でも、同じ SKILL に、前提条件のコマンドの終了値の約束が 2 つ並ぶ。`memory-tidy`（組み込み）は 0 以外を「選ばず、理由を報告する」、足した行は §5.3 のとおりである（D27）。SKILL には、足した行の約束を使う側の候補の節に書き、組み込みの行の約束と混ぜない。

RFD0157・RFD0187・RFD0202・RFD0219 は表と選定の決まりを変えないので、順序の扱いは要らない（§3.3）。

## 7. 受入

試走（A4〜A7）は、anet-lab のルートに、受入のための `reports/housekeeping/candidates.json` を一時に置き、`/anet-housekeeping S dry-run`（Codex では `$anet-housekeeping S dry-run`）で回す。行の `skill` には、両方の面にある `anet-stats` を使う（`dry-run` なので実行はされない）。`check` には `[".venv/Scripts/python.exe", "-c", "import sys; sys.exit(<終了値>)"]` の形を使う。試走が終わったら、一時のファイルを消し、`git status --short -- reports/housekeeping` に何も出ないことを確かめる。

| 番号 | 確かめること | 確かめ方 |
|---|---|---|
| A1 | 2 か所の写しが同じ（D13） | `diff -q .agents/skills/anet-housekeeping/SKILL.md .claude/skills/anet-housekeeping/SKILL.md` と `diff -q .agents/skills/README.md .claude/skills/README.md` が、どちらも何も出さない |
| A2 | SKILL と README と設計 160 に決まりがある（§6.1） | `git grep -c 'reports/housekeeping/candidates.json' -- .agents/skills/anet-housekeeping/SKILL.md .claude/skills/anet-housekeeping/SKILL.md .agents/skills/README.md .claude/skills/README.md` が 4 ファイルとも 1 以上。README の 2 本は、`git grep -n 'candidates.json'` で引いた行に、`anet-housekeeping` の用途の行、「anet-housekeeping が呼ぶ候補と対応」の行、「anet- スキル共通の約束」の行の 3 つが入る（D23・D11）。`git grep -c 'housekeeping_candidates.py' -- .agents/skills/anet-housekeeping/SKILL.md .claude/skills/anet-housekeeping/SKILL.md docs/design/160_applications_and_tools.jp.md docs/design/160_applications_and_tools.en.md` が 4 ファイルとも 1 以上。SKILL の本文が、§6.1 の SKILL の箇条（D20・D22・D25、§5.3 の結果の読み方、§5.4 の並び、§5.7 の報告、「禁止」の行）を書いていることを、1 項ずつ照らして確かめる |
| A3 | 道具の検査と判定（D5・D7・D17・D18・D19・D21・S5・S14・S15） | `.venv/Scripts/python.exe reports/tools/housekeeping_candidates_test.py` が成功し、テストが次の場合を持つ。§5.2 の誤り: (a) JSON として読めない、(b) いちばん外側がオブジェクト、(c) `position` の無い行、(d) `foo` という未知の欄、(e) `position` が `"middle"`、(f) `pct` が 0、(g) `minutes` が 1.5、(h) `check` が空の並び、(i) `name` が `--builtin` の名前と同じ、(j) 同じ `name` の 2 行、(k) `skill` がどちらの面にも無い、(l) `name` が `Tally`、(m) `check` の先頭が `tools/x.PY`（大文字の拡張子）、(n) `minutes` が `10.0`、(o) `pct` が `true`、(p) `check` の先頭が絶対パス、(q) `position` の無い行と、`name` が `--builtin` の名前と同じ行の 2 つを持つファイル。どれも終了値 1・`ok: false` で、誤りの項目が §5.5 の 6 つの鍵を持ち、`rule` が当たった項（(a)(b) は 2、(i)(j)(k) は 4、(q) は 3 だけで、4 の誤りは入らない、ほかは 3）、`index` が行の番号（(a)(b) は `null`）、`field` が欄の名前（(a)(b) は `null`）、`value` が書かれていた値（(a)(b)(c)(q) は `null`）で、どの `check` も回らない（`check` に、回ればファイルを作るコマンドを置き、ファイルができないことで見る）。§5.3 の各行: `option`（`--skip` の行と `--only` に無い行の両方。どちらも `check` が回らない）、`other_surface`（`check` が回らない）、`not_started`、`timeout`（テストでは打ち切りの秒数を短くして呼んでよい。道具の引数には出さない）、`selected`（`reason_line` が標準出力の最後の空でない行）、`stderr`（`stderr_line` が標準エラーの最後の空でない行）、`not_selected`、終了値 2 と 3 の `exit`。どれも終了値 0 で、`rows` の並びがファイルの順。標準出力に UTF-8 の日本語を出す `check` で、`reason_line` が元の文字と同じ。引数の誤り（`--surface` が無い）で終了値 2 |
| A4 | 足した行が並びどおりに出る（G1・G2、D6） | 終了値 0 の `position: "first"` の行を 2 つ（`t-first-a`・`t-first-b` の順）と、終了値 0 の `position: "last"` の行を 1 つ（`t-last`）書いて試走する。`dry-run` の報告の、前提条件を通った候補の全部の並び（§5.7）が、`t-first-a`、`t-first-b`、前提条件を通った組み込みの候補（既定の優先順）、`t-last` の順で、足した 3 行に「candidates.json」が添えてある。`check` を `[".venv/Scripts/python.exe", "-c", "print('reason-line-x'); import sys; sys.exit(0)"]` にした行には `reason-line-x` が添えてある |
| A5 | 前提条件の結果が両方の面で同じに出る（G3、D5・D17・D26） | 終了値 1（標準エラーが空）・終了値 1（標準エラーに `boom` を出す）・2・3 の行と、`check` の先頭が存在しないプログラム（`no-such-program-xyz`）の行と、終了値 0 の行を 1 つずつ書き、Claude Code と Codex の両方で試走する。どちらの面でも、標準エラーが空の終了値 1 の行は、選ばれた候補にも「選ばなかった候補」にも出ない。標準エラーありの行は「選ばなかった（標準エラーあり）」と `boom` で出る。終了値 2・3 と起動できない行は、`name`・`check` と、終了値（2・3）か「起動できない」で出る。終了値 0 の行と組み込みの候補の、前提条件を通った候補の並び（§5.7）は、同じ条件でこれらの行を除いて試走した結果と同じ。あわせて `only=<標準エラーありの行の名前>,<終了値 2 の行の名前>` で試走すると、手順 2 で「前提条件を通る候補が無い」の報告で終わり、その 2 行が「選ばなかった候補（candidates.json）」として出る。予算に入らない見積もり（`pct` を 100、`minutes` を 999）の終了値 0 の行だけを `only=` で指して `S dry-run` で試走すると、`dry-run` の報告に、予算に入った候補が 0 個であることと、その行の見積もりと「予算に入らない」が出る |
| A6 | ファイルの誤りで止まる（D7・D25） | A3 の (k) のファイルで試走すると、実行案（選定結果）を出さずに止まり、誤りの項目（行の番号、`skill` の欄、書かれていた値）が出る。道具を起動できないときと終了値が 0・1 以外のときに止まること（D25）は、試走では作らず、SKILL の手順 2 にその文があることを A2 の照らしで確かめる |
| A7 | ファイルが無いか空のとき、only / skip（D10・D12・D21） | candidates.json が無いときと、中身が `[]` のときの試走で、`dry-run` の報告の選定結果（選ばれた候補とその順）が、本書を実装する前の SKILL で同じ日に試走した結果と同じになる。終了値 0 で `pct` が 1、`minutes` が 1 の `position: "first"` の行 `t-first-a` を書き、`skip=t-first-a` で試走すると選定結果に `t-first-a` が出ず、`only=t-first-a` で試走すると選定結果の候補が `t-first-a` だけになる |
| A8 | 使う側と同じ形で道具が回る（G1、D8・D18・D26） | リポジトリの外の一時のフォルダに、使う側と同じ形を作る。`.claude/skills/` と `.agents/skills/` は本物のフォルダにし、anet-lab の `anet-stats` を 1 本ずつリンクで入れ、一時のフォルダだけにある skill `tmp-tally`（`.claude/skills/tmp-tally/SKILL.md` だけ。`.agents` には置かない）を置く。`reports/tools/` は anet-lab の `reports/tools/` へのリンクにする。一時のフォルダだけにあるスクリプト `tools/t.py`（終了値 0 で終える）を置き、`reports/housekeeping/candidates.json` に、`skill` が `tmp-tally`、`check` が `[".venv/Scripts/python.exe", "tools/t.py"]` の行を 1 つ書き、`.venv` を anet-lab の `.venv` へのリンク（ジャンクション）にする。そのフォルダをルートにして、`.venv/Scripts/python.exe` で `reports/tools/housekeeping_candidates.py --surface claude --builtin stats` を回すと、終了値 0 で、その行が `selected` になる。`--surface codex` で回すと `other_surface` になる。終わったら一時のフォルダを消す |
| A9 | 約束の範囲（D11・D22） | `.agents/skills/README.md` の「anet- スキル共通の約束」の段落の行（`git grep -n 'anet- スキル共通の約束' -- .agents/skills/README.md` で引く）に `candidates.json` の文字列がある。`.agents/skills/anet-housekeeping/SKILL.md` に `outcome: failed` の文字列があり、その文が質問の要る単位の扱い（D22）である |

## 8. issue の対応表

| ID | 題 | area | 根拠の位置 | 直すもの | 受入 |
|---|---|---|---|---|---|
| [issue-20261218-454e5e](../management/issues/issue-20261218-454e5e.md) | anet-lab の housekeeping に、anet-lab を使う側のリポジトリが、anet-lab を書き換えずに自分の候補の行を足せる口が無い | 311_dev_tools | [anet-housekeeping](../../.agents/skills/anet-housekeeping/SKILL.md) 28〜40 行（候補の表と既定の優先順）・49〜51 行（選定） | D1〜D27、S1〜S16 | A1〜A9 |

## 9. グリルの材料

決定として扱わない。

### 1. 開発者の発言（2026-12-18）

- 使う側のリポジトリの RFD のグリルで、housekeeping の最初に、そのリポジトリの定期の集計を入れたいと分かった。housekeeping は anet-lab の skill なので、使う側の作業を足せない。anet-lab に一般の口を足し、使う側はその口に行を書く形を選んだ。anet-lab を使うほかのリポジトリも、いずれ同じ口を使う。
- 口に求めることとして、行を足せる、足した行を先頭に置ける、前提条件を決まったコマンドの終了値（新しい対象があれば 0、無ければ 1、失敗なら 2）で判定できる、の 3 つを挙げた。
- 優先の順は、AI の推奨（欄を持たず、常に組み込みより前）ではなく、行ごとに先頭か末尾かを書く欄を持つ形を選んだ（D6）。

### 2. AI の案と、比べた形

| 論点 | 比べた形 | 選んだ形 |
|---|---|---|
| 組み込みとの関係（D1） | 組み込みは表のまま／組み込みも同じ行の形のファイルへ移し、前提条件をコマンドにそろえる | 表のまま |
| 起動するもの（D2） | skill だけ／コマンドだけ／行ごとに選ぶ | skill だけ |
| 置き場（D3） | `reports/housekeeping/` の下／ルートの専用ファイル／使う側の AGENTS.md の節／`.agents/` などの下 | `reports/housekeeping/` の下 |
| 書き方（D4） | JSON・引数の並び／Markdown の表・文字列／JSON Lines | JSON・引数の並び |
| 終了値が 0・1 以外（D5） | その行だけ外して報告／全体を止める／選ばないだけ | その行だけ外して報告 |
| 優先の順（D6） | 常に組み込みより前／先頭か末尾の欄／どの組み込みの前かを書く | 先頭か末尾の欄 |
| ファイルの誤り（D7） | 全体を止める／その行だけ外す／読めないときは全行、行の誤りはその行 | 全体を止める |
| 検査と起動の担い手（D15） | `reports/tools/` に道具 1 本を足す／housekeeping を回す AI が SKILL の文に従う | 道具を足す（起草では AI としていた） |
| 終了値 1 で標準エラーがあるとき（D17） | 選ばず報告に出す／失敗にする／黙って選ばない | 選ばず報告に出す |
| skill が片方の面にしか無い行（D18） | 全体を止める／その行だけ外す／どちらにも無ければ止め、片方だけなら外す | どちらにも無ければ止め、片方だけなら外す |
| 名前の接頭辞（D19） | 求めない／決まった接頭辞を求める（HTTP の `X-` の形。RFC 6648 は新しく使わないよう勧めた。記憶による） | 求めない |
| 口そのもの（別モデルの検討で比べた） | 前提条件のコマンドを持たず、対象が無ければ skill が `outcome: skipped` で終える／使う側が自前の入口の skill を持ち、自分の作業のあとで housekeeping を呼ぶ | どちらも採らない。前者は対象が無いときも予算の枠を先に取り、G3 を満たさない。後者は実行案と了承が 2 つに分かれ、較正と only / skip に乗らない（G4） |

## 10. 用語

- **使う側のリポジトリ**: anet-lab を自分のリポジトリの中に取り込み、その skill と工程の決まりを使って開発するリポジトリ（P6）。
- **候補の行**: housekeeping が選ぶ作業 1 つ分。組み込みの候補は SKILL の表の 1 行、使う側の候補は candidates.json の配列の 1 要素である。ファイル名と本書の `candidate` は、この housekeeping の候補を指す。用語集の NoLegal candidate（DropMerge の盤面の用語。_Avoid_ に candidate を挙げる）とは別のものである。
- **前提条件のコマンド**: 候補の行の `check`。道具が回し、終了値で、今回の選定にその行を入れるかを決める。
- **面**: housekeeping を回す道具の別。Claude Code と Codex で、skill を読む場所とシェルが違う（S7・P14）。
- **`unit`**: housekeeping の候補の単位（表の「単位」の列と `runs.jsonl` の `unit`）。用語集の dormant unit（NN のユニット）とは別のものである。

## 11. 関連

- [anet-housekeeping](../../.agents/skills/anet-housekeeping/SKILL.md) — 口を足す skill
- [skills README](../../.agents/skills/README.md) — 定常整備系の約束と 2 か所の写し
- [RFD0112](0112_claude_memory_tidy_10rfd.md) — 同じ表に候補を足す、まだ実装していない RFD
- [RFD0114](0114_findings_intake_and_fix_rfd_10rfd.md) — RFD の起票を候補から退けた判断
- [311 開発ツール（wiki）](../wiki/concepts/framework/311_dev_tools.md) — トピック別まとめ
