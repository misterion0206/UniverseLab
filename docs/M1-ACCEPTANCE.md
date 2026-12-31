# M1 隔離驗收紀錄

2026-12-31 · Windows · 用途限於工程回歸。保留舊版工作程序、API、觀測站及先導資料。這次沒有轉換使用中的資料，也沒有啟用常駐服務。

## 如何重跑

使用專案 Python 環境，從根目錄執行下列指令。測試使用暫存目錄，請勿指定實際研究資料目錄。

```sh
python -m pytest -q -s tests/test_m1.py
python -m pytest -q -s tests/test_cycles.py
python -m pytest -q tests/test_checkpoints.py tests/test_writer.py tests/test_retention.py tests/test_archive_reader.py
python tools/resume.py --check
```

## 自動核對的範圍

- [整合測試](../tests/test_m1.py) 從七筆舊工作另目錄還原。未知引擎留在原始備份與待處理索引，六筆可解析的工作按原期限續跑。缺快照時由初態重算，不把重算當成原始檔。原備份和舊來源內容不變。
- 另加同一世界的 0、1、31、32、33、255、256、257 步計畫。模擬沒有可用空間時提交步數不前進。恢復容量後派工、關閉、重開，合計 14 筆達到指定終點。分段回放從第 0 步到終點，逐格對照原先導程式，恢復狀態也與終點一致。
- [中斷測試](../tests/test_checkpoints.py) 在五個邊界結束子程序，檢查更名後的孤兒檔、截斷、同大小錯檔及較早快照回退。[租約測試](../tests/test_writer.py) 以兩程序和不同埠競爭同一目錄，模擬過期及故障隔離。
- [保存測試](../tests/test_retention.py) 以模擬預算分流。保留 D 完整狀態，只有來源和選擇可查、完整重算相同時才可對新產物使用 C 或 B。容量不足會停止派發，不移除現有證據。
- [循環測試](../tests/test_cycles.py) 使用獨立先導程式儲存完整狀態作對照。640 例中 166 例重複，474 例截至第 256 步仍未檢出。首次重複、進入時間及週期均相符。測試也強制所有狀態得到相同摘要。
- [區間讀取](../tests/test_archive_reader.py) 每頁最多 30 筆，單次最多 32 幀，v1 每幀 9,216 bytes，原始回傳內容上限 294,912 bytes。沒有回放快取，SQLite 讀取快取目標 512 KiB。

## 實測資源與限制

| 項目 | 測量方式 | 本次數值 |
|---|---|---|
| 整合測試程序 | 另開 Python 呼叫 pytest.main，含測試框架及參照路徑，讀取 psutil 的 peak_wset | 工作集峰值 60,723,200 bytes，程序 CPU 約 3 秒 |
| 14 筆新工作資料 | 結束後合計新目錄檔案長度，不含舊庫、備份及測試框架 | 601,088 bytes |
| 先導面板循環索引 | 每案 SQLite page_count × page_size 的最大值 | 20,480 bytes |
| 單案 B3/S23、種子 1、256 步 | 另開 Python，tracemalloc 追蹤 scan，psutil 讀取峰值工作集 | Python 追蹤峰值 246,385 bytes，程序峰值 35,262,464 bytes |

工作集與資料量是這組測試的實測值，無法保證其他機器或長期工作的總峰值。循環索引預設限制 64 MiB，SQLite 快取目標 256 KiB，容量超限時中斷。重演摘要命中的歷史位置會額外耗時。主機斷電、跨時鐘跳動、磁碟實際填滿及連續多日運行尚未驗證。主線仍使用舊入口，下一階段先獨立校準 [EXP-002](experiments/002.md)，不得將本輪回歸結果當成正式抽樣結果。
