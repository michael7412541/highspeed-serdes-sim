# 高速 SerDes 關鍵知識一步一步教學 ＆ 面試必考題全攻略

這份指南直接對應本專案 `src/serdes_sim/` 的每一支程式模組，幫助你從物理直覺、數學推導到硬體限制，徹底掌握 **28G NRZ / 56G PAM4 SerDes** 的核心知識，並在面試時對答如流。

---

## 第一章：為什麼高速傳輸需要 SerDes 與等化器？（Channel & ISI）
📂 **對應程式碼**：[`src/serdes_sim/channel.py`](../src/serdes_sim/channel.py)

### 1. 平行匯流排的瓶頸 → 串列化（SerDes）
當時脈拉高到數 GHz 時，傳統多條平行線（Parallel Bus）會遇到嚴重的 **Clock-to-Data Skew（線長些微差異導致到達時間不同步）** 與 **封裝腳位（Pin Count）爆炸**。因此現代高速介面（PCIe、Ethernet、USB4、UCIe）全面改用 **SerDes**：把寬位元低速並列資料轉成高速差動串列訊號，並把**時脈嵌入在資料裡（Embedded Clock）**，由接收端透過 **CDR** 還原時脈！

### 2. 高速銅線通道的兩大殺手
當符號率來到 `28 GBaud`（一個 UI 只有 `35.7 ps`！），PCB 走線與封裝不再是理想導線，而是一個**低通濾波器（Low-Pass Filter）**：
- **集膚效應（Skin Effect，$\propto \sqrt{f}$）**：頻率越高，電流越集中在銅導體表面極薄一層，等效截面積變小、電阻上升。
- **介質損耗（Dielectric Loss，$\propto f$）**：FR4 / Megtron 等基板分子在高速交變電場下極化摩擦生熱。高於 10 GHz 後，介質損耗（正比於 $f$）會超越集膚效應成為主導！

### 3. 符際干擾（ISI：Pre-cursor / Main-cursor / Post-cursor）
在頻域是「高頻衰減」，轉到時域就是**脈衝被拉寬拖尾（Dispersion）**！當我們送出單一 `1 UI` 寬的脈衝（Single-Bit Response, SBR，見 `channel.single_bit_response()`）：
- **$c_0$（Main Cursor）**：當下這個 bit 的峰值能量（被通道衰減變矮）。
- **$c_{-1}$（Pre-cursor ISI）**：脈衝上升沿提前擴散，干擾到**前一個**符號（因果最小相位系統通常約佔 1～2 UI）。
- **$c_{+1}, c_{+2}, \dots, c_{+N}$（Post-cursor ISI）**：脈衝結束後長長的放電尾巴，嚴重干擾**後面好幾個**符號，導致眼圖完全閉合（Eye Closed）！

---

## 第二章：三大等化器分工哲學（TX FFE vs. RX CTLE vs. RX DFE）
這是 SerDes 面試 **出現率 100%** 的核心考題：**「既然已經有 CTLE 了，為什麼還要 TX FFE 跟 RX DFE？」**

| 等化器 | 對應檔案 | 物理機制 | 專長解決什麼？ | 硬體代價與致命限制 |
| :--- | :--- | :--- | :--- | :--- |
| **TX FFE** | `tx.py` | 傳送端離散 FIR 濾波器 | **唯一能乾淨消除 Pre-cursor ($c_{-1}$)**，並分擔 $c_{+1}$ | 受限於驅動器最大擺幅 $\sum \|w_k\| = 1$，本質是**衰減低頻（De-emphasis）**而非放大高頻；且 RX 端學到的通道資訊需透過協商（Link Training）回傳給 TX |
| **RX CTLE** | `rx_ctle.py` | 接收端類比連續時間高通峰值濾波器（1 Zero, 2 Poles） | 拉抬 Nyquist 高頻增益、**壓縮長長的 Post-cursor 尾巴**，減輕後續 DFE tap 數負擔 | 屬於**線性放大器**——拉抬高頻訊號的同時，也會一併**放大高頻熱雜訊（Thermal Noise）與遠端串擾（FEXT）**！ |
| **RX DFE** | `rx_dfe.py` | 接收端非線性判決回授（Slicer + FIR Feedback） | 用「已切片乾淨無雜訊的過去符號 $\hat{d}_{k-i}$」直接扣掉殘餘 Post-cursor ISI | **完全不會放大雜訊！** 但有三大挑戰：(1) 絕對無法消除 Pre-cursor（因為未來符號還沒收到）；(2) 判錯一顆可能引發 **Error Propagation（錯誤傳播）**；(3) **第一個 Tap ($w_1$) 必須在 1 個 UI（如 35.7 ps）內完成切片＋乘法＋回授相減**，時序收斂極具挑戰（常需 Loop Unrolling / Speculative DFE）！ |

### 💡 面試秒殺細節：TX FFE 的 Peak-Power Constraint
在 `src/serdes_sim/tx.py` 中，你可以看到：
```python
l1_norm = np.sum(np.abs(raw))
self.weights = raw / l1_norm  # |w_-1| + |w_0| + |w_+1| = 1.0
```
為什麼不是把 $w_0$ 固定為 `1.0` 再加上負的旁瓣？因為真實 CMOS 驅動器受限於電源電壓（如 `0.8V` VDD），連續送 `+-+` 交錯訊號時輸出擺幅為 $|w_{-1}| + |w_0| + |w_{+1}|$，絕不能超過驅動器飽和上限 `1.0`！所以當 `taps = [-0.08, 0.84, -0.08]` 時，連續送長串 `1111` 的直流穩態振幅其實降到了 $0.84 - 0.08 - 0.08 = 0.68$（約 `-3.3 dB` De-emphasis）。講出這點，面試官馬上知道你有真實硬體觀念！

---

## 第三章：LMS 自適應演算法與 VGA 自動增益控制
📂 **對應程式碼**：[`src/serdes_sim/rx_dfe.py`](../src/serdes_sim/rx_dfe.py)

真實產品插在不同主機板、不同溫度下，通道損耗從 `-8 dB` 到 `-25 dB` 都可能發生，不可能寫死 DFE 權重！因此晶片內建 **LMS（Least Mean Squares）數位自適應引擎**：
1. 接收訊號經過 VGA 放大與 DFE 扣除過去干擾：
   $$y_k = g \cdot x_k - \sum_{i=1}^{N} w_i \hat{d}_{k-i}$$
2. Slicer 切片得到判決符號 $\hat{d}_k$，計算誤差 $e_k = y_k - \hat{d}_k$。
3. 沿著最小化 $\frac{1}{2} e_k^2$ 的負梯度方向微調每個 Tap 與 VGA 增益：
   $$w_i[k+1] = w_i[k] + \mu_{\text{dfe}} \, e_k \, \hat{d}_{k-i}, \qquad g[k+1] = g[k] - \mu_{\text{vga}} \, e_k \, x_k$$
- **硬體實作延伸（Sign-Sign LMS）**：在超高速硬體中，為了省去乘法器，常只取正負號：`w[k+1] = w[k] + mu * sign(e_k) * sign(d_{k-i})`，只需要簡單的 XOR 閘與計數器即可實作！

---

## 第四章：時脈資料回復（CDR：PD ＋ Type-II PI Loop）
📂 **對應程式碼**：[`src/serdes_sim/cdr.py`](../src/serdes_sim/cdr.py)

接收端沒有傳送端的時脈線，存在兩個未知誤差：
1. **相位偏移（Phase Offset，$\Delta\phi$）**：不確定眼圖正中央在哪個皮秒（ps）。
2. **頻率偏差（Frequency Offset，PPM）**：TX 與 RX 各自石英震盪器存在 $\pm 50 \sim 100\text{ ppm}$ 誤差（每 10,000 個 UI 就會滑動整整 1 個 UI！）。

### 1. 兩種必考相位偵測器（Phase Detector, PD）
- **Alexander (Bang-Bang) PD（2x 過取樣）**：每個 UI 取樣兩次——資料中心 $d_k$ 與交界邊緣 $e_{k-0.5}$。若發生轉態（$d_{k-1} \neq d_k$）：
  - 若 $\operatorname{sign}(e_{k-0.5}) == \operatorname{sign}(d_k)$：代表取樣時間**太晚（Late）**，邊緣樣本已經跨過零點！
  - 若 $\operatorname{sign}(e_{k-0.5}) == \operatorname{sign}(d_{k-1})$：代表取樣時間**太早（Early）**！
  - *優缺點*：硬體只需 1-bit 比較器，超省電；但增益非線性且需雙倍取樣率時脈。
- **Mueller-Muller (Baud-Rate) PD（1x 符號率取樣）**：
  $$\text{PD}_k = y_{k-1} \hat{d}_k - y_k \hat{d}_{k-1}$$
  利用期望值 $\mathbb{E}[\text{PD}_k] \propto p(-T+\tau) - p(+T+\tau)$ 鎖定在 $h_{-1} = h_{+1}$ 的平衡點。
  - *為什麼 56G/112G PAM4 DSP SerDes 幾乎全用 Mueller-Muller PD？* 因為 ADC 在 28G/56GBaud 下已經極度耗電，**省掉一半的邊緣取樣（從 2x 降為 1x Baud-rate）能直接省下將近 40%~50% 的高速 ADC 功耗！**

### 2. 為什麼 CDR Loop Filter 必須是 Second-Order Type-II（含積分器 $K_i$）？
- 若只有比例項 $K_p$（Type-I 迴路）：面對 `100 ppm` 的頻率差，相位必須維持一個固定的穩態殘餘誤差（Steady-state Phase Lag = $\Delta f / K_p$）才能產生持續追趕的步進量，甚至在誤差過大時失鎖（Cycle Slip）！
- 加入積分路徑 $K_i$（Type-II PI 迴路，見 `cdr.py` 的 `freq_integrator_ui`）：積分器會自動記憶並鎖定 `+80 ppm` 的頻率差，讓穩態取樣相位誤差收斂回 **嚴格的 `0.00 UI`**！

---

## 第五章：NRZ vs. PAM4 終極比較與 RLM / Gray Code
📂 **對應程式碼**：[`src/serdes_sim/prbs.py`](../src/serdes_sim/prbs.py)、[`src/serdes_sim/metrics.py`](../src/serdes_sim/metrics.py)

當資料率從 `28 Gbps` 翻倍到 `56 Gbps` 時：
- 若繼續用 NRZ，Baud Rate 變 `56 GBaud`，Nyquist 頻率衝到 `28 GHz`，通道損耗可能從 `-15 dB` 暴增到 `-35 dB` 以上，根本救不回來！
- 改用 **PAM4（4-Level Pulse Amplitude Modulation）**：一個符號攜帶 **2 bits**（電位 `-1, -1/3, +1/3, +1`），維持 `28 GBaud`（Nyquist 留在 `14 GHz`！）就能達成 `56 Gbps`！

### PAM4 付出的四大代價（面試高頻題！）
1. **天生損失 `9.54 dB` 的 SNR**：在相同最大擺幅 $\pm 1\text{ V}$ 下，PAM4 相鄰準位間距縮小為原來的 $1/3$，因此切片電壓餘裕損失 $20 \log_{10}(3) \approx \mathbf{9.54\text{ dB}}$！
2. **必須使用 Gray Code（格雷碼：`00, 01, 11, 10`）**：最常發生的錯誤是雜訊跨過相鄰一個門檻；用 Gray Code 時相鄰準位只差 `1 bit`，若用自然二進位（`01 <-> 10` 跨過中間門檻）錯一次會同時錯 `2 bits`，BER 直接惡化一倍！
3. **非對稱轉態造成 Skew 與水平眼寬縮小**：PAM4 有 12 種不同跨度的轉態（例如 `-1 -> +1` 大跳變 vs. `-1 -> +1/3` 不對稱跳變），交叉點不再集中於同一時刻，導致水平眼寬遠比 NRZ 窄（對比我們的模擬圖：NRZ `0.44 UI` vs. PAM4 `0.14 UI`！）。
4. **對線性度極度敏感（RLM 指標）**：NRZ 驅動器與 CTLE 可以微飽和（只要跨過 0V 即可），但 PAM4 若類比前端壓縮高電位，上下兩顆小眼睛會變扁！IEEE 802.3 定義 **RLM（Ratio of Level Mismatch）** 衡量四階電位均勻度，標準要求通常需 `RLM > 0.92 ~ 0.95`（且常需搭配 FEC 前向錯誤更正，把 $10^{-5}$ Pre-FEC BER 修正到 $10^{-15}$ Post-FEC BER）。

---

## 第六章：履歷撰寫範本（Resume Bullet Points）

你可以直接將以下中／英文描述放進你的履歷 **Projects** 區塊：

### 中文版履歷描述
> **高速 28G NRZ / 56G PAM4 SerDes 端到端鏈路與數位訊號處理模擬器（Python）**
> - 建構涵蓋集膚效應與介質損耗之最小相位因果銅線通道模型（`-22 dB @ 14 GHz`），並實作受峰值功率限制之 3-Tap TX FFE、1-Zero/2-Pole 類比 RX CTLE、VGA 與 5-Tap LMS 自適應 DFE。
> - 設計支援 Alexander Bang-Bang、Gardner 與 1x 符號率 Mueller-Muller 相位偵測器之二階 Type-II PI CDR 迴路，成功於 `+0.32 UI` 初始相位偏移與 `+80 ppm` 頻偏下完成時脈鎖定。
> - 建立示波器級眼圖密度分析、IEEE 802.3 PAM4 RLM 與半解析（Semi-Analytical）水平浴盆曲線（Bathtub BER 至 $10^{-15}$）驗證流程；於 28G NRZ（`-22 dB`）與 56G Gray-PAM4（`-15 dB`）鏈路達成零統計誤碼與 `0.44 UI` @ $10^{-12}$ BER 眼寬餘裕。

### English Resume Bullet Points
> **End-to-End 28G NRZ / 56G PAM4 High-Speed SerDes Transceiver & DSP Simulator (Python)**
> - Modeled causal minimum-phase wireline channels (`-22 dB @ 14 GHz` skin/dielectric loss) and architected peak-swing constrained 3-tap TX FFE, 1-zero/2-pole analog RX CTLE, closed-loop VGA, and 5-tap LMS adaptive DFE.
> - Implemented a 2nd-order Type-II PI Clock & Data Recovery (CDR) engine supporting 2x Alexander/Gardner and 1x baud-rate Mueller-Muller phase detectors, achieving zero steady-state phase error under `+80 ppm` frequency mismatch.
> - Developed statistical link verification tools including 2D persistence eye diagrams, PAM4 RLM (`0.96+`), and semi-analytical horizontal Bathtub BER curves down to $10^{-15}$, opening a completely closed `-22 dB` 28G NRZ eye to `0.44 UI` @ $10^{-12}$ BER.
