# Official Flash4DGS CPS checkpoint互換検証：AMD Strix Halo / RDNA3.5
**2026年12月27日 JST｜SceneHarbour試験プロジェクト｜非商用研究用途**

## 結論

Flash4DGS著者が配布する **Coffee Martini / Sear Steak のlossless CPSチェックポイント**を、独立したHIP/ROCmレンダラーで読み込み、論文条件と同じcam00の全300枚、1352×1014で描画した。論文は3 seed平均の画質・第1seedのFPS、今回は公開されている各1チェックポイントである。独立学習モデルとの比較ではない。

| シーン | 論文 RTX4090 PSNR | 本検証 PSNR | 論文 FPS | 初回 E2E / GPU-span FPS | 修正・最適化後 E2E / GPU-span FPS |
|---|---:|---:|---:|---:|---:|
| Coffee Martini | 28.84 dB | **28.759 dB** | 1671 | 293.46 / 305.76 | **390.62 / 413.93** |
| Sear Steak | 34.17 dB | **34.130 dB** | 1930 | 336.33 / 352.21 | **472.04 / 504.48** |

両シーンのPSNRは論文値との差が0.1 dB以内（Coffee −0.081、Sear −0.040 dB）。SearはGPUストリーム区間時間ベースで500fpsを超えた。同期込みE2Eでは両シーンとも500fps未達。Coffeeの500fpsを無理な近似で主張していない。論文の6シーン平均32.34dB / 1841fpsをこの2シーンの結果と混同しない。

### ハードウェア性能比の参考

| シーン | 最適化後GPU FPS／論文FPS | 256/1008GB/s比例目安 | 実測／比例目安 | 273/1008GB/s感度目安 |
|---|---:|---:|---:|---:|
| Coffee Martini | 24.77% | 424.38fps | 97.54% | 452.56fps |
| Sear Steak | 26.14% | 490.16fps | 102.92% | 522.71fps |

256GB/sはStrix Haloの8,000MT/s・256bit LPDDR5X公称帯域、1008GB/sはRTX4090公称帯域。273GB/sは感度比較用の仮定。帯域比例は実測の達成率を判断する参考であり、GPU演算・キャッシュ・CPU同期・カーネル差を考慮した厳密なクロスGPU予測ではない。

## 検証条件
- MS-S1 Max、Ryzen AI Max+ 395、Radeon 8060S / gfx1151（RDNA3.5 wave32）、Windows PyTorch 2.15.0+rocm10.2.0 / HIP 7.17.26434。既存の更新済み環境を使用。
- 公式CPS：Coffee 665,116個、86,792,688 bytes（SHA-256 6db0935bb1efd0f5a773b2ee3c3bc799d36af4974b2d83a4421d9ce133d13c85）、Sear 450,886個、48,995,166 bytes（SHA-256 99c37ad94337f1b78d855dd3261706b9bb0dcd180f2762e01f063b8d160ab077）。Hugging Face LFSハッシュ照合済み。
- NPZはallow_pickle=False、スキーマ・shape・有限値を検証。公式camera JSONを使用。train camera toneの.ptはダウンロード・ロードせず、holdoutへ露出補正や追加学習を適用していない。
- Meta公式Neural 3D Videoのcam00動画300枚をRGBにデコード、PIL bicubicで1352×1014へリサイズ。正方形cropなし。時刻はframe index /299。
- PSNRはRGB [0,1]のフレーム毎MSEから−10log10(MSE)を求め全300フレーム平均。8bit丸め後の参考PSNRおよびチャネル毎PSNR平均も集計JSONに併記。
- FPSは4周のうち各周先頭11枚を除く289枚、合計1156枚。GPU-spanは開始・終了GPUイベントの経過時間（途中のhost count readback待ちを含むため純粋なカーネル実行時間の総和とは異なる）。E2EはPython描画呼び出し・GPU完了同期等を含む壁時計。両者ともデータ読込、モデル変換、前処理、画像のCPU転送、表示・VSyncは除外。測定用の先読み描画画像の再利用はない。GPUプロファイルの独立scanイベントには負値が観測され、信頼できる時間計測ではないため段階内訳で合算していない。

## 互換性の確立
- 4DGS論文のSO(4)回転と条件付きガウス式を独立実装。公開CPS形式に必要な右作用の逆・4軸反転を公式の公開仕様（utils/general_utils.py）で確認し、FP64の条件付き共分散と速度を計算後FP32化。CPSのprefix chain [3,5,7,16,16]、canonical SH方向、時間余弦、DC色を扱う。
- 元の独立HIPレンダラーに矩形カメラ、0.3px²投影低域フィルタ、temporal marginal 0.05、black background、alpha 1/255、上限0.99、早期transmittance 1e-4、16×16 compact tileのmult=0.5を追加。
- 公式コードを実行・ビルド・コピーせず、形式互換の規約だけを参照。法的に独立したクリーンルーム監査を受けたものではなく、公式コードの利用許諾や特許上のクリアランスを保証しない。

## 高速化改良と正確性
最初の2パス厳密楕円 count/emission ベースラインを保存。投影とtile処理の段階時間を計測したところ、楕円tile判定が重複していた。極端な細長い楕円の境界でコンパイラの丸めにより count=5なのにemit=6が発生し、直後の有効tile keyを上書きする局所バグも確認した（Sear frame270）。初回baselineを修正基準としてそのまま使わない。

修正：AABB候補数を安く計算し、emit時に一度だけ厳密楕円判定。無効候補には最大uint64 sentinelを格納し、radix sort後の終端tile lower-boundで除外する。count/emitの判定不一致と書込競合を解消した。初回baselineの差はSear 9/300フレーム（局所最大0.01987、最大RMSE 3.23e-5）、Coffee 17/300（最大0.03878、最大RMSE 6.17e-5）、初回PSNRと修正PSNRの差は双方0.000002dB未満。

次に128個の時間区間に分け、Gaussianのmarginal>=0.05となる時間支持区間と重なる候補を保守的にプリインデックス化。各フレームでは候補だけ投影し、GPU側で同じ厳密なmarginal filterを再適用。Gaussian ID順序を維持する。
- Sear 450,886点 → 時間候補136,011〜149,328点（中央値142,412）。準備0.208秒。
- Coffee 665,116点 → 時間候補208,163〜217,533点（中央値211,335.5）。準備0.272秒。
- モデルと時間支持が固定ならカメラ姿勢に依存せず再利用可能。異なるカメラ姿勢での性能・品質は未検証。モデル変更時は再構築、正規化区間外は全点へfallback。
- 単一predicate修正基準と時間インデックス版の画像を全300枚で比較し、**両シーンとも最大RGB誤差0、RMSE0（bit-identical）**。検証閾値最大0.5/255未満かつRMSE<1e-4を満たす。
- wave32 microtile試行は高速化したが最大誤差が基準超過のため不採用。初回の不整合baselineとの差を隠さず、修正基準との比較を別途記録。

| シーン・段階 | GPU-span FPS | 同期E2E FPS | PSNR |
|---|---:|---:|---:|
| Sear 初回 | 352.21 | 336.33 | 34.129864 |
| Sear 単一predicate修正 | 454.77 | 430.65 | 34.129865 |
| Sear 時間候補最適化 | **504.48** | **472.04** | 34.129865 |
| Coffee 初回 | 305.76 | 293.46 | 28.758826 |
| Coffee 単一predicate修正 | 353.64 | 335.52 | 28.758826 |
| Coffee 時間候補最適化 | **413.93** | **390.62** | 28.758826 |

段階プロファイルは30フレーム間の中央値。Searのtile count GPUイベント約0.573→0.00048ms、emit約0.822→0.594ms、projection約0.457→0.388ms。Coffeeのtile count約0.572→0.00048ms、emit約0.822→0.554ms、projection約0.672→0.598ms。count待ちhost時間はSear約1.089→0.431ms、Coffee約1.285→0.647msだがprojection/scan等と重なるため合算不可。描画後半にはsort/composeの改善余地が残る。

## 再現用ソースと利用範囲
添付ZIPは数値集計、独立実装ソース及び実行手順のみ。公式チェックポイント、原動画、変換画像、派生モデル及び個別画像はMS-S1 Max端末内に保管し配布しない。公式Gaussian Splatting LicenseとNeural 3D VideoのCC BY-NC 4.0に従う非商用研究であり、本番・商用使用は別途権利確認が必要。

全フレーム計測JSON：
- outputs/official_cps_coffee_martini/baseline_v2.json、corrected_baseline.json、optimized_indexed.json
- outputs/official_cps_sear_steak/baseline_v2.json、corrected_baseline.json、optimized_indexed.json
- 集計 official_cps_summary.json

## 参照
- Flash4DGS論文 Table 12、Appendix C.1/D: https://arxiv.org/html/2612.30011v1
- 4DGS SO(4)・条件付きガウス式(7)～(11): https://arxiv.org/html/2310.10642v3
- 公式チェックポイント: https://huggingface.co/laputazz/Flash4DGS （revision e3b55447047da5dac0a9a9bc1637cf1a39217664）
- 互換規約の参照（実行・コピーなし）: https://github.com/BinCVER/Flash4DGS/tree/627a3b14a735cfcad916acc5a17e947bd8d48f32
- Neural 3D Video公式データ: https://github.com/facebookresearch/Neural_3D_Video/releases/tag/v1.0
- AMD Strix Halo仕様: https://www.amd.com/en/products/processors/desktops/ryzen/ryzen-ai-halo/ryzen-ai-max-plus-395.html
- RTX Ada論文: https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf
