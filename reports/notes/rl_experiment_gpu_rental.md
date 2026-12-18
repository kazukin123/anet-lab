# 作業ノート: 強化学習実験向けの GPU レンタル

Windows で運用している RunnerApp の実験を別の計算機に分けるときの候補を記録する。

## 2026-12-03 公式の仕様と表示価格

- SkyRig の Windows クラウド PC では RTX 5090 32 GB が $0.65/時から、RTX 4090 24 GB が $0.43/時から。RTX 5090 の最低構成は 4 vCPU・RAM 16 GB。vCPU、RAM、ストレージ、地域で料金が変わり、停止中もストレージに課金される。[SkyRig（2026/12 閲覧）、Pricing・Setting Up Your Cloud PC]
- Runpod の Pods は Docker イメージで起動する。2026-12-01 更新の料金表では RTX 5090 32 GB が $1.39/時（9 vCPU・RAM 35 GB）、RTX PRO 6000 Blackwell 96 GB が $2.69/時（16 vCPU・RAM 188 GB）。[Runpod（2026/12）、GPU Cloud Pricing・Pod templates]
- Google Compute Engine の G4 では Windows Server 2022 と 2025 に対応する。g4-standard-48 は RTX PRO 6000 Blackwell Server Edition 96 GB を 1 基、48 vCPU、RAM 180 GiB を持つ。[Google Cloud（2026/12 閲覧）、Operating system details・GPU machines]
- ドスパラの RTX 5090 一覧で、Palit GameRock OC 32 GB に 1,198,000 円の価格と発送予定が表示された。調査日の販売例である。[ドスパラ（2026/12 閲覧）、商品一覧]

提供元の公開ページで確認した。RunnerApp の起動、実験速度、実際に選べる地域・構成とその料金は未確認。

## 2026-12-03 Linux コンテナと円換算

- Runpod の公開料金表で、RTX 3090 24 GB は $0.50/時（16 vCPU・RAM 125 GB）、RTX 4090 24 GB は $0.89/時（6 vCPU・RAM 41 GB）、L40S 48 GB は $1.09/時（16 vCPU・RAM 94 GB）。[Runpod（2026/12）、GPU Cloud Pricing]
- Vast.ai は Linux コンテナを提供する。CPU と RAM の基準割り当てはホストの GPU 台数に対する借りた台数の比で決まる。オンデマンド、予約、割り込みありで料金が異なり、ストレージと転送にも課金される。個別ホストの料金と空きは未確認。[Vast.ai（2026/12 閲覧）、Docker Execution Environment・Pricing]
- 日本銀行の12月2日公表の中心相場 160.85 円/ドルで換算すると、Runpod の RTX 3090・4090・L40S・5090・RTX PRO 6000 は順に約 80・143・175・224・433 円/時。SkyRig の RTX 4090・5090 は約 69・105 円/時から。いずれも掲載の時間単価の換算で、追加費用や決済時の換算差は含めていない。[日本銀行（2026/12）、外国為替市況の中心相場] [Runpod（2026/12）、GPU Cloud Pricing] [SkyRig（2026/12 閲覧）、Pricing]

## 2026-12-03 購入と時間貸しの2年・3年比較

Runpod の GPU 別ページには、RTX 3090 は Community $0.22/時・Secure $0.50/時、RTX 5090 は Community $0.69/時・Secure $1.39/時とある。上記の為替で順に約35・80円/時と約111・224円/時。地域、必要な構成、空きによって実際に借りられる料金は変わる。[Runpod（2026/12 閲覧）、RTX 3090 と RTX 5090 の On-demand GPU pricing] [日本銀行（2026/12）、外国為替市況の中心相場]

ドスパラの表示例は中古 RTX 3090 単体199,900円（在庫なし）、新品の RTX 5090 搭載 GALLERIA XPR7A-R59-WL の基本構成1,729,980円。東京電力の従量電灯Bの第3段階の単価は40.54円/kWhで、燃料費調整額と再エネ賦課金が別に加減される。[ドスパラ（2026/12 閲覧）、各商品ページ] [東京電力エナジーパートナー（2026/12 閲覧）、従量電灯Bの料金単価]

以下は1台分の試算。購入側は購入額から期末売却額を引き、稼働時の電気代を足す。電気の単価は40円/kWh、売却額とコンセントでの消費電力は仮定。冷房、修理、未稼働時の電力、クラウドの追加費用は含めない。各組で同じ仕事にかかる実時間を等しいと仮定する。月あたりの分岐は「購入額と売却額の差 ÷（レンタル時間単価 − 電気の時間単価）÷ 月数」で求める。

| 購入案 | 初期費用 / 売却の仮定 | 稼働時の電力 | Secure との分岐（2年 / 3年） | Community との分岐（2年 / 3年） |
|---|---:|---:|---:|---:|
| 既存機に RTX 3090 を載せる | 25万 / 10万円 | 追加0.35 kW | 94 / 63 時間/月 | 292 / 195 時間/月 |
| RTX 3090 の別PCを用意する | 40万 / 12万円 | 0.50 kW | 193 / 129 時間/月 | 758 / 505 時間/月 |
| RTX 5090 の別PCを買う | 173万 / 60万円 | 0.75 kW | 243 / 162 時間/月 | 581 / 388 時間/月 |

### 常時稼働の場合

年8,760時間を上の表の電気代と購入・売却額に当てると、2年 / 3年の総費用は3090換装が39.5万 / 51.8万円、3090別PCが63.0万 / 80.6万円、5090別PCが165.6万 / 191.8万円。Runpod Community の公開単価で、3090は62.0万 / 93.0万円、5090は194.4万 / 291.7万円。CloudRift の5090の3か月予約は公開単価が $0.55/時（約88円/時）で、同単価で更新できると仮定すると155.0万 / 232.5万円。CloudRift の必要な構成と空きは未確認。Runpod の Savings plans は新規購入を終了している。[Runpod（2026/12 閲覧）、RTX 3090 と RTX 5090 の On-demand GPU pricing・Pods Pricing] [CloudRift（2026/12 閲覧）、Complete GPU Pricing Chart] [日本銀行（2026/12）、外国為替市況の中心相場]

## 2026-12-04 BF16 学習で使う GPU の比較

RTX 3090 は Ampere の Tensor Core で BF16 の行列演算に対応する。NVIDIA の仕様表で、BF16 入力・FP32 累積・密行列の理論ピークは RTX 3090 が 71.2 TFLOPS、RTX 5070 Ti が 87.9 TFLOPS。RTX 3090 は VRAM 24 GB・帯域 936 GB/s・公称カード電力 350 W、RTX 5070 Ti は 16 GB・896 GB/s・300 W。[NVIDIA（2026/12 閲覧）、Ampere Tuning Guide・Blackwell GPU Architecture の表3・表5]

LynxBenchAI の公開測定から、Linux 上で PyTorch の BF16 学習を行った行を確認した。[TechnoLynx（2026/12 閲覧）、各 GPU の Training]

| BF16 の学習モデル | RTX 3090 | RTX 5070 Ti | RTX 5060 Ti |
|---|---:|---:|---:|
| MobileNetV3 | 181.03 | 198.68 | 122.03 |
| DistilGPT2 | 182.47 | 182.52 | 93.85 |

同じモデルの公開スループットでは、5070 Ti は3090に対し MobileNetV3 で約10%高く、DistilGPT2 ではほぼ同じ。3090 は MobileNetV3 で5060 Tiより約48%高かった。anet の候補を選ぶ際は、追加機に割り当てる設定のピーク VRAM を学習・評価込みで確認し、16 GB 機と24 GB 機を比べる。上の測定では anet の実時間と消費電力を測っていない。

## 出典

- [SkyRig, 2026/12] SkyRig. [Pricing](https://skyrig.cloud/pricing)、[製品ページ](https://skyrig.cloud/)、[Setting Up Your Cloud PC](https://pro.skyrig.cloud/help/articles/setting-up-your-cloud-pc)。
- [Runpod, 2026/12] Runpod. [GPU Cloud Pricing](https://www.runpod.io/pricing)、[Pod templates](https://docs.runpod.io/pods/templates/overview)。
- [Google Cloud, 2026/12] Google Cloud. [Operating system details](https://docs.cloud.google.com/compute/docs/images/os-details)、[GPU machines](https://docs.cloud.google.com/compute/docs/accelerator-optimized-machines)。
- [ドスパラ, 2026/12] サードウェーブ. [GeForce RTX 5090の商品一覧](https://www.dospara.co.jp/BR31/geforce-rtx5090.html)。
- [Vast.ai, 2026/12] Vast.ai. [Docker Execution Environment](https://docs.vast.ai/guides/instances/docker-environment)、[Pricing](https://docs.vast.ai/guides/instances/pricing)。
- [日本銀行, 2026/12] 日本銀行金融市場局. [外国為替市況 2026年12月2日](https://www.boj.or.jp/statistics/market/forex/fxdaily/fxlist/fx261202.pdf)。
- [Runpod, 2026/12] Runpod. [RTX 3090 GPU Rental](https://www.runpod.io/gpu-models/rtx-3090)、[RTX 5090 GPU Rental](https://www.runpod.io/gpu-models/rtx-5090)。
- [ドスパラ, 2026/12] サードウェーブ. [中古RTX 3090](https://www.dospara.co.jp/SBR1522/IC673061.html)、[GALLERIA XPR7A-R59-WL](https://www.dospara.co.jp/TC30/MC20004-SN4855.html)。
- [東京電力エナジーパートナー, 2026/12] 東京電力エナジーパートナー. [従量電灯B・C](https://www4.tepco.co.jp/ep/private/plan/old01.html)。
- [CloudRift, 2026/12] CloudRift. [GPU Rental Pricing](https://www.cloudrift.ai/pricing)。
- [Runpod, 2026/12] Runpod. [Pods Pricing](https://docs.runpod.io/pods/pricing)。
- [NVIDIA, 2026/12 閲覧] NVIDIA. [Ampere GPU Architecture Tuning Guide](https://docs.nvidia.com/cuda/archive/12.6.1/ampere-tuning-guide/index.html)、[NVIDIA RTX Blackwell GPU Architecture](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf)。
- [TechnoLynx, 2026/12 閲覧] TechnoLynx. LynxBenchAI 26Q3 Index、[RTX 3090](https://www.technolynx.com/lynxbench-ai/gpu/nvidia-geforce-rtx-3090/)、[RTX 5070 Ti](https://www.technolynx.com/lynxbench-ai/gpu/nvidia-geforce-rtx-5070-ti/)、[RTX 5060 Ti](https://www.technolynx.com/lynxbench-ai/gpu/nvidia-geforce-rtx-5060-ti/)。
