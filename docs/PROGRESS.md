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

## 2026-12-30 | M1 | UL-002 · 不可變的 v1 2D 世界規格

- 完成：G11 的 WorldSpec.from_legacy 展開固定的 v1 物理欄位，to_world 可還原舊版 2D 輸入。凍結尺寸與亂數移位次序，排除觀測期限。沿用舊引擎驗證種子及規則，另拒絕非 2D 模型、未知版本及不相容的執行環境。未修改引擎、資料庫、排程、畫面或先導資料。
- 證據：[規格](../lab/world_spec.py) · [測試](../tests/test_world_spec.py) · [凍結參照](../reference/pilot-v1.json)。Windows 執行 UL-001 所列 15 例與新增 8 例均通過。640 組 rule、seed 透過 from_legacy 再 to_world 皆相同。python -m lab.verify 在舊路徑逐欄通過 640 條及 1,280 個摘要。python -m pytest -q 共 69 例，48 通過（含原 25 例），21 預期失敗，無跳過或其他錯誤。
- 教訓：不可變物件內部也要避免可寫的列表。640 組舊參數還原成功仍未證明序列化後可重演。逐案核對失敗均為尚缺 from_bytes（16）、to_bytes（4）或 world_id（1）。分支繼續隔離，尚不合併。
- 下一步：UL-003 在 feature/m1a-world-spec 實作規範化 UTF-8 JSON 位元組、嚴格讀回與世界身分。用既有測試固定排序、欄位與版本，不讓觀測設定進入規格。
- 驗收：python -m pytest -q tests/test_world_spec.py 需 44 例全綠。不同 JSON 鍵序仍同身分，規則或種子變化要能區分，錯誤版本、缺欄與不支援的物理變化必須拒絕，共同前綴逐格相同。重跑完整測試、lab.verify 與交接檢查，UL-004 再核對全部 640 條的新讀取路徑。

## 2026-12-30 | M1 | UL-003 · v1 序列化與世界身分

- 完成：G11 的 WorldSpec.to_bytes、from_bytes 及 world_id。嚴格驗證 UTF-8 JSON、版本、完整欄位與型別。保留舊 44 項規格測試，新增 23 項，含固定識別碼、重複鍵、非整數、缺欄、額外觀測設定與錯誤編碼。引擎與先導資料未變。
- 證據：[程式](../lab/world_spec.py) · [規格測試](../tests/test_world_spec.py) · [格式與識別碼](ARCHITECTURE.md)。Windows 執行 python -m pytest -q tests/test_world_spec.py 通過 67 項，完整 python -m pytest -q 通過 92 項，python -m lab.verify 舊路徑逐欄通過 640 條與 1,280 個摘要。Python 3.11.15 和 3.12.16 各將 640 份規格反轉頂層鍵序並縮排後讀回，規格與規範化位元組均相同，各有 640 個不同 ID，排序後無分隔串接的 SHA-256 皆為 dc9c4fef9ab07b38fc3862ce83cd018859138714c3e82bd0fd7ed130164e99ec。
- 教訓：JSON 的布林、浮點與整數須分開核對。規格全部讀回與少數共同前綴測試通過，仍需驗證完整新重演路徑。
- 下一步：只做 UL-004。在 feature/m1a-world-spec 對 640 條先導案例逐一經 from_legacy、to_bytes、from_bytes、to_world 後重演，保留舊驗證器與原 CSV 為對照。
- 驗收：新路徑 640 筆逐欄零差異，1,280 個摘要及不同窗口共同前綴一致。記錄實際路徑、指令與差異，重跑完整測試、lab.verify 和交接檢查。未通過前不合併 M1a。

## 2026-12-30 | M1 | UL-004 · M1a 全表重演通過

- 完成：G11 的 v1 2D 規格已在新路徑逐一存檔、讀回與重演。只新增驗收測試及文件，未修改舊驗證器、引擎、先導資料、資料庫、排程或觀測器。
- 證據：[全表測試](../tests/test_world_spec_replay.py) · [重跑方式](ARCHITECTURE.md) · [先導程式](../reference/universe_pilot.py)。Windows 與 Linux 的新路徑均比對 640 份規格、68 條規則、8,320 欄值（含 1,280 個摘要）與 164,480 個共同狀態，零差異。Windows 的 python -m lab.verify 和 python tests/smoke.py 也通過。另在 Linux 用先導程式 initial、advance 逐步對照讀回後的世界，164,480 個狀態全部一致。
- 教訓：只看兩個摘要會漏掉中間步數的短暫錯誤。在隔離副本的第 17 步翻轉一格，測試能定位該步。把未檢查的空白欄改成 0 也會失敗。本輪通過不代表舊庫或快照已能遷移。
- 下一步：UL-005 只準備 M1b 可還原的隔離樣本。涵蓋舊版 jobs 與已提交快照、空庫、缺檔及未知版本，保留一致性備份。不要直接遷移使用中的資料庫。
- 驗收：從備份還原至另一個乾淨目錄，逐筆核對索引、提交步數、快照及缺失原因。還原前後原樣本不變，未知版本不會被默認為當前版本。UL-006 才建立旁表映射。

## 2026-12-30 | M1 | UL-005 · M1b 舊庫樣本與還原演練通過

- 完成：在暫存目錄建立空庫及七筆合成工作。備份後另目錄還原，逐欄比對索引、步數、報告、資料庫結構、快照和缺檔原因。未知版本僅保存原始資料。未讀寫使用中的資料庫，未改執行程式。
- 證據：[樣本產生器](../tests/legacy_samples.py) · [還原測試](../tests/test_legacy_backup.py) · [重跑方式](ARCHITECTURE.md)。Windows 三項新增測試與完整套件 96 項通過。五筆已提交 v1 工作重演指紋一致。來源內容未變，備份後遺失快照、資料庫截斷及覆寫既有目錄均遭拒絕。
- 教訓：Linux 隔離對照中，已提交的七筆仍在 WAL。只複製主檔得到零筆，使用 SQLite 備份介面還原七筆。外部快照另需停寫後依提交索引收集。這輪未驗證線上遷移或並行寫入。
- 下一步：UL-006 在隔離樣本上加入唯讀映射與旁表，將可解析的舊工作連到版本化世界規格。未知版本和無法解析的列保留原文與待處理原因。
- 驗收：空庫和混合樣本各執行兩次，不能重複建檔。已對應與待處理合計等於原始列數，舊列及快照不變。停用旁表後，以舊入口從隔離副本恢復並核對重演。

## 2026-12-30 | M1 | UL-006 · 舊庫唯讀索引

- 完成：以 index_backup 將凍結副本的工作對應至獨立 SQLite 旁表，保留未知引擎及非法規則的原始鍵值和原因。
- 證據：[舊庫唯讀索引](../tests/test_legacy_index.py) Windows 三項通過。空庫及七筆各跑兩次，六筆對應、一筆待處理。移開旁表後舊入口續跑至 96 步與重演一致。
- 教訓：快照缺失與法則未知分開判定。旁表限一份凍結來源，衝突即回滾，歷史報告仍以原備份為準。
- 下一步：UL-007 分開原始觀察、重算與主張。
- 驗收：同一世界並列兩版量測，更正與撤回保留證據及歷史引用。
