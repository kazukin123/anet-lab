---
title: 作業ノート：強化学習実験向けの GPU レンタル
page_kind: サマリ
material: "[[reports/notes/rl_experiment_gpu_rental.md|rl_experiment_gpu_rental]]"
material_kind: 作業ノート
concepts:
  - "[[docs/wiki/concepts/apps/110_runner_app.md|RunnerApp（110）]]"
updated: 2026-12-04
---
# 作業ノート：強化学習実験向けの GPU レンタル

[anet-lab](../../../../../README.md) › [wiki の目録](../../../index.md) › [サマリの一覧](../../README.md#作業ノート)

## 元の材料

[強化学習実験向けの GPU レンタル](../../../../../reports/notes/rl_experiment_gpu_rental.md) blob:2dc443d3c3242535ba48b018e02a4a79dfd699da

## 要点

- 2026-12-03 の確認では、SkyRig は Windows のクラウド PC を時間貸しする。RTX 5090 32 GB は $0.65/時から、RTX 4090 24 GB は $0.43/時から。
- SkyRig の最低料金の RTX 5090 構成は 4 vCPU・RAM 16 GB。vCPU・RAM・ストレージ・地域で料金が変わり、停止中もストレージに課金される。
- Runpod の Pods は Docker イメージで起動する。公開価格では RTX 5090 32 GB が $1.39/時、RTX PRO 6000 Blackwell 96 GB が $2.69/時。
- Google Compute Engine の G4 は Windows Server 2022・2025 に対応する。g4-standard-48 は RTX PRO 6000 Blackwell Server Edition 96 GB を 1 基持つ。
- ドスパラで Palit の RTX 5090 GameRock OC 32 GB に 1,198,000 円と発送予定の表示があった。
- クラウドでの RunnerApp の起動、実験速度、配置可能な構成の料金は未確認。
- Runpod の RTX 3090 24 GB は $0.50/時、RTX 4090 24 GB は $0.89/時、L40S 48 GB は $1.09/時。RTX 3090 の掲載構成は 16 vCPU・RAM 125 GB。
- Vast.ai の Linux コンテナでは、ホストの GPU 台数に対する利用台数の比に応じて CPU と RAM の基準割り当てが決まる。
- 日本銀行の2026年12月2日分の中心相場 160.85 円/ドルでは、Runpod の RTX 3090・5090 は約 80・224 円/時、SkyRig の RTX 4090・5090 は約 69・105 円/時から。
- Runpod の Community は公開単価で RTX 3090 が約35円/時、RTX 5090 が約111円/時。国内の新品5090完成機は1,729,980円の表示例があった。

## 内容

### 公式の仕様と表示価格

Windows で動かせる候補は SkyRig と Google Compute Engine の G4。Runpod の Pods は Docker イメージで起動する。国内販売価格は調査日の一例である。

### Linux コンテナと円換算

Runpod は GPU ごとに vCPU・RAM を料金表に載せる。Vast.ai はホストと契約方式で構成・料金が変わり、ストレージと転送にも課金する。円換算は掲載の時間単価に対して行った。

### 購入と時間貸しの2年・3年比較

初期費用から売却額を引き、電気代を加えた試算では、3年で購入が安くなる月あたりの稼働時間は、Community との比較で3090換装195時間、3090の別PCで505時間、5090の別PCで388時間だった。Secure との比較では順に63、129、162時間。同じ仕事にかかる実時間をそろえた仮定であり、売却額と消費電力も仮定である。

常時稼働の3年では、3090換装が約52万円、3090別PCが約81万円、Community の3090が約93万円。5090は別PC約192万円、Community 約292万円、CloudRift の3か月予約を購入時の公開単価で更新できると仮定すると約232万円。CloudRift の実際の空きと必要なCPU・RAMの割り当ては未確認。

### BF16 学習で使う GPU の比較

RTX 3090 は BF16 の行列演算に対応し、RTX 5070 Ti と比べて VRAM が8 GB多い。公開の PyTorch BF16 学習では、5070 Ti は3090に対し MobileNetV3 で約10%高いスループット、DistilGPT2 ではほぼ同じだった。anet の比較には対象 Run のピーク VRAM と評価を含む実時間の確認が要る。

## 主要な概念

- [RunnerApp](../../../concepts/apps/110_runner_app.md)
