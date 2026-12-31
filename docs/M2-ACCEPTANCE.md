# M2 隔離驗收紀錄

2026-12-31 · UL-028 · feature/m2b-exp002-results · 驗收基準 7836fb9

| 工作 | 證據 |
| --- | --- |
| UL-021 | [校準](experiments/002-calibration.md) |
| UL-022 | [抽樣清單](experiments/002-panel.json) |
| UL-023 | [凍結設計](experiments/002.md) |
| UL-024 | [觀測表](experiments/002-observe.csv) |
| UL-025 | [獨立驗證表](experiments/002-verify.csv) |
| UL-026 | [分析](experiments/002-analysis.json) |
| UL-027 | [正式報告與五問卡](experiments/002-results.md) |

## 驗收證據

- Windows 完整回歸：163 passed、1 skipped、126.00 秒，exit code 0。交接檢查 exit code 0；歷史測試數量未逐一獨立核對。
- 凍結提交 9154270 至驗收基準的設計及抽樣清單 git diff 為空。
- 256 條軌跡均有觀測及獨立驗證；86 短窗重複、2 晚發、168 長窗未檢出，無缺失。主要指標 2/170；分組與缺失界限另存分析表。
- 正式運算及驗證合計 283.54 CPU 秒，低於 2400 CPU 秒上限。原始逐幀摘要保存在隔離台帳；本次未重新執行 Linux 正式批次。
- 原始觀測與追加解釋分離。R1 外部協作以同一公開證據包核對摘要及相依性限制；不宣稱第二個 AI 模型獨立審查。
- 不推論無限創新、生命或意識。下一階段先單因子比較尺寸或密度，另凍結設計。

## 重跑

    python -m pytest -q
    python -m lab.exp002_analysis
    python tools/resume.py --check

本紀錄為隔離分支驗收，不代表已推送、合併、部署或啟動常駐程序。
