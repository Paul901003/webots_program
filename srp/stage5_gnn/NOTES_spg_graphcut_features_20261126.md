# 類似架構論文:節點/邊用了什麼特徵(2026-11-26)

> 目的:我們的 GNN(model.py / model_v2.py)節點只吃座標、邊只吃座標+5 類,**沒有語意/外觀特徵**;看類似架構怎麼設計特徵。
> 三級標示:**【論文】**正文所寫(附章節);**【程式碼】**;**【我的推論】**(未驗證)。

## 1. Landrieu & Simonovsky, *Superpoint Graphs*, CVPR 2018(arXiv 1711.09869)

閱讀程度:ar5iv HTML 正文 §1–5、附錄 A–D、Table 1–7 全讀(web-fetch 代理逐段);未讀 PDF、圖片本身、程式碼(github.com/loicland/superpoint_graph)。

- **任務**:語意分割(每個 superpoint 分類),不是合併判斷。【論文 §3.5】
- **切 superpoint**:非學習,5 個幾何特徵(linearity/planarity/scattering/verticality/elevation),S3DIS 另加顏色;ℓ0-cut pursuit。【§3.1、附錄 A】
- **節點嵌入**:PointNet;每 superpoint 抽 128 點(少的重複抽);<40 點的不嵌入、嵌入設 0、只靠上下文分類;先縮放到單位球。
  每點輸入 11 維 = 正規化位置 + **顏色** + 5 幾何特徵(S3DIS 再 +3 房間座標)。max-pool 後**附加 superpoint 直徑**。輸出 32 維。【§3.3、附錄 A】
  消融:STN +4 mIoU、幾何特徵 +4 mIoU。【附錄 C, Table 6】
- **邊特徵(13 維,Table 1)**:平均位移(3)、位移標準差(3)、質心位移(3)、長度比/面積比/體積比/點數比(各 log,共 4);由共變異數特徵值算形狀。
  有向圖(特徵不對稱)。【§3.2】
  消融:**拿掉邊特徵 → mIoU 62.1 → 39.9,掉回只用節點的水準**;單一特徵拿掉最多掉 2.8(位移標準差)。【Table 5、7】
- **圖卷積**:GRU + edge-conditioned convolution(ECC;MLP 由 13 維邊特徵生成濾波器),迭代 10 次,各步狀態串接後線性輸出。【§3.4、Eq.4–8】
- **訓練**:PointNet 嵌入與圖網路**端到端一起訓練**;交叉熵。【§3.5】

## 2. Hui et al., *Learning Superpoint Graph Cut for 3D Instance Segmentation*, NeurIPS 2022

- 論文:先前已讀 PDF 全文,筆記 `NOTES_hui2022_20261118.md`(含 11-18 更正:「= NNConv」是筆記自己的對應,非論文所寫)。
- **程式碼**:官方 repo github.com/fpthink/GraphCut **只有 LICENSE 與 70 字元 README,沒有任何程式碼**(2026-11-26 查,1 個 commit,最後更新 2022-10-11)。
  → 「語意特徵實際怎麼接進邊分數」無法從程式碼確認,只能依論文。

## 3. 和我們的對照【我的推論,未驗證】

| 項目 | Superpoint Graph | Hui 2022 | 我們(c4 / mk) |
|---|---|---|---|
| 節點點輸入 | 位置 + 顏色 + 5 幾何特徵 | 骨幹特徵(論文) | 只有相對座標 |
| 節點附加 | 直徑 | — | 無 |
| 邊特徵 | 13 維手工幾何(位移、形狀比) | 論文的相似度向量 | 交界鄰域點雲(座標 + 5 類) |
| 語意 | 輸出就是語意 | 有語意類別,不同類別的邊拿掉 | **完全沒有**(語意只用在上游分群) |
| 訓練 | 端到端 | 端到端 | 上游(分群)固定,只訓練 GNN |

- SPG 的消融顯示「邊特徵」是必要的(拿掉就掉回只看節點的水準)——我們已有邊點雲,方向一致。
- 兩篇的節點都有**外觀或語意**資訊,我們沒有。若要加,最直接的是把 `srp_voxel_clipidx_am1` 的逐 voxel CLIP 特徵池化到節點(群)上;要零樣本就不可綁類別(只用特徵相似度,不用分類)。

## 4. 補記：SPG 的 superpoint 有沒有保證不跨物體（2026-12-17）

來源：arXiv 1711.09869 PDF，本機 `pdftotext -layout` 轉文字後核對原文（只讀以下引用段落與附錄表 6，不是全文重讀）。
- **切法**【§3.1】：「We follow the global energy model described by [13]」，以「ℓ0-cut pursuit」（[26] Landrieu & Obozinski）求解；「The factor µ is the regularization strength and determines the coarseness of the resulting partition.」
- **目標是切成簡單形狀的部件、不是物體**【§3.1】：「Our objective is not to retrieve individual objects such as cars ... but rather to break down the objects into simple parts」。
- **不跨類別是預期、不是保證**【§3.1】：「one can expect them to be semantically homogeneous as well, i.e. not to cover objects of different classes」。
- **代價有量化**【§4】：「about 12 mIoU points are forfeited to the semantic inhomogeneity of superpoints」；並舉例 partition「merges white boards with walls」。
- **µ 的取法**【附錄 A】：Semantic3D µ=0.8、S3DIS µ=0.03，「strikes a balance between semantic homogeneity of superpoints and the potential for their successful discrimination」。
- **附錄表 6(f)（S3DIS）**：

| µ | 0.01 | 0.02 | 0.03 | 0.04 |
|---|---|---|---|---|
| # superpoints | 785,010 | 385,091 | 251,266 | 186,108 |
| perfect mIoU（每個 superpoint 都分對時的上限） | 90.6 | 88.2 | 86.6 | 85.2 |
| mIoU | 59.1 | 59.2 | 62.1 | 58.8 |

- 不用 2D 遮罩；輸入為 3D 點雲（Semantic3D LiDAR、S3DIS）。
- 與本專案的關係（只列事實）：SPG、Hui、SAI3D、UnScene3D、BISSG 的過切都來自不靠遮罩的低層切分（ℓ0-cut pursuit、Felzenszwalb、法向 graph cut、watershed），且都沒有保證不跨物體；本專案 2026-12-17 起改以 SAM 遮罩組合（扣空場景、切後區域邊界 1 px 不參與）當 2D 過切單位，這做法在上述論文中沒有對應（SuperGSeg arXiv 2412.10231 §3.2 有同樣的切法，但只當訓練目標）。
