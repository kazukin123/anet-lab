# 作業ノート: CPU から CUDA へ非同期転送した入力の再利用

複数の観測テンソルを CUDA に送るとき、CPU が元のバッファを書き換えられる時点と、推論結果を読める時点を区別する。

## 2026-12-28 入力の転送完了を待つ範囲

PyTorch の公式チュートリアルで複数テンソルを送る例と転送中に元データを書き換える例を読み、CUDA Runtime API のイベントと同期の仕様を照合した。

- PyTorch の例では、テンソルごとに待つ代わりに、複数の転送を `non_blocking=True` で続けて依頼し、最後にまとめて待っている。速度差はテンソルの数や大きさ、機器によって変わる。[PyTorch の転送例](https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html)
- CPU のメモリをページ固定した場合、GPU へのコピーが終わる前に元の領域を書き換えると、GPU に届く値が変わり得る。元のテンソルを保持していても、同じ領域を指す別のテンソルからの書き込みは防げない。逆方向でも、非同期で CPU に戻した値は読み出す前にコピーの完了を確かめる。[PyTorch の転送方向ごとの注意](https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html#other-copy-directions-gpu-cpu-cpu-mps)
- CUDA の `cudaEventRecord` は、その呼び出し時点までにストリームに入った処理を記録する。`cudaEventSynchronize` はその処理の完了を待つ。入力転送の直後に記録すれば、その後に同じストリームへ入れた推論は待つ対象に含まれない。先に入っていた処理は含まれる。[CUDA Runtime API のイベント](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__EVENT.html)
- 非同期の API でも、ページ固定していない CPU メモリからの転送などで呼び出し側が待つことがある。明示的に待つ回数と実時間の変化は別々に扱う。[CUDA Runtime API の同期の仕様](https://docs.nvidia.com/cuda/cuda-runtime-api/api-sync-behavior.html)

公式資料の確認に限る。anet-lab での動作と速度は測定していない。
