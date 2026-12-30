# 研究交接紀錄

最後一節是本輪交接。讀完它和 [路線](PLAN.md)，再看 Git 與測試。下次依原格式追加，修正時連回舊節。標題中的 M 編號代表接續工作所在的階段。日期可相同，依文件順序接續。純排版或無研究影響的維護可直接用 Git 紀錄。

## 2026-12-30 | M0 | 先導基準與觀測器

- 完成：基準提交 66f03a0，CI 更新 02cc68b。Windows 和 Linux 通過後端及瀏覽器測試。640 條重演、68 組規則、1,280 個摘要。初版可讀取四種模型，背景程序只探索 2D。
- 證據：[EXP-001](RESEARCH.md) · [回歸測試](../tests/test_lab.py) · [基準 CI](https://github.com/misterion0206/UniverseLab/actions/runs/52716864221)
- 教訓：早期平靜仍可有後期活動。只看最後 16 步漏掉五個 30 或 60 步的循環。第一版未證實任何新生命、泛化的淘汰門檻或長期自主科研能力。
- 下一步：梳理限制與方向，分清暫時的實驗參數和世界法則。
- 驗收：可追溯原始實驗，能說明哪些設定可以變，哪些改動會污染演化。

## 2026-12-30 | M1 | 世界規格與觀測窗口分離

- 完成：固定研究方向、決策和先導資料指紋。記錄引擎 1 的限制與遷移順序。新增跨工具接續指令與不干預測試。模擬法則、舊資料與工作程序維持原樣。Windows 已執行 python tools/resume.py --check、python -m pytest -q（25 項通過）、python -m lab.verify（640 筆逐欄一致）。
- 證據：[規劃書](PLAN.md) · [架構](ARCHITECTURE.md) · [先導規格](../reference/pilot-v1.json) · [行為測試](../tests/test_observer_contract.py) · [實驗草案](experiments/002.md)
- 教訓：目前的 World 只有規則和種子。直接改全域尺寸或終點會讓舊畫面、重演和檢查點各自依賴新常數。新模型、長窗口和 AI 評分先留待其依賴完成。EXP-002 尚未執行。
- 下一步：只做 M1a。先寫舊 2D 世界規格來回轉換與未知版本拒絕測試，再實作唯讀 v1 解析器。先不改資料庫、觀測器、排程或規則。
- 驗收：640 例讀回後逐欄核對無差異。改觀測期限不改世界身分與共同前綴。未知引擎版本會明確報錯。執行 python -m lab.verify 和 python -m pytest -q，留下結果與尚未測到的部分。

## 2026-12-30 | M1 | 雙線研究規劃與自主移交驗收

- 完成：規劃 v2。補上宇宙內自然演化與宇宙外自研科學家兩條線、通用語言模型從零訓練、預算內自主開發與發布、四類世界、長期記憶和 32 項追蹤。只調整文件，沒有啟用自動化或更動引擎。
- 證據：[規劃驗收](COVERAGE.md) · [決策](DECISIONS.md) · [自研路線](FROM_SCRATCH.md) · [M1a 驗收](ARCHITECTURE.md)。以 55b1f6b 的相同引擎執行 python -m lab.verify，640 條逐欄一致。交接與本機連結以 python tools/resume.py --check 檢查。
- 教訓：能離線執行與模型完全自研需要分開驗收。舊基準通過不保證新讀取路徑正確。規劃分數無法替代功能測試。M1a、EXP-002、無人部署、模型移交與長測均未完成。
- 下一步：只做 M1a，先寫舊版 2D 規格來回、共同前綴及未知版本失敗測試，再實作唯讀 v1 解析器。保持資料庫、排程、畫面與物理法則不變。
- 驗收：新讀取路徑逐欄重演 640 條並比對 1,280 個摘要，改期限不改身分和共同前綴，未知版本拒絕。執行 python -m lab.verify、python -m pytest -q、python tools/resume.py --check，保留新路徑的獨立證據。

## 2026-12-30 | M1 | UL-001 · v1 2D 規格先行測試

- 完成：以 91c38f1 為基準，在 feature/m1a-world-spec 加入 G11 的 36 個測試案例。只新增測試及本次交接。這是 M1a 預期失敗的中間提交，UL-001 至 UL-004 共用此分支，未全綠前不合併。
- 證據：[規格測試](../tests/test_world_spec.py) · [先導規格](../reference/pilot-v1.json) · [M1a 工作單](ARCHITECTURE.md)。Windows Python 3.11.15 基準 python -m pytest -q 為 25 通過，python -m lab.verify 逐欄通過 640 條與 1,280 個摘要。新增後全套 61 例，26 通過（含 pilot 第 64 步對照），35 預期失敗。逐案核對均為 ModuleNotFoundError: No module named 'lab.world_spec'，沒有其他失敗、收集錯誤或跳過。
- 教訓：用 python -m pytest -q tests/test_world_spec.py -x 可重現 test_expansion_is_read_only_and_resolves_original_world 的首個失敗。錯在尚無新入口，各項行為斷言仍待實作後驗證。讀取 v1 必須保留 B/S 空出生集合，不能套用探索器的抽樣限制。
- 下一步：UL-002 在同一分支建立 lab.world_spec.WorldSpec.from_legacy 與 to_world。依先導規格展開不可變的 v1 2D 法則，拒絕非法種子、非規範或非 2D 規則及未知引擎。保持資料庫、排程、畫面、原引擎與先導資料不變。
- 驗收：python -m pytest -q tests/test_world_spec.py -k "pilot_example or expansion or legacy or canonical_v1" 的 15 例應通過，原 25 例仍通過。全套其餘失敗只可來自 UL-003 尚缺的 to_bytes、from_bytes 或 world_id。UL-004 才驗收 640 條新路徑與共同前綴。
