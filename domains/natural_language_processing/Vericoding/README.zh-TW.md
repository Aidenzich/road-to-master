# Vericoding：讓 LLM 依形式規格寫出能被證明正確的程式
> [English](./README.md) | **繁體中文**

## 📇 Academic Context

> **問題**：把一份形式規格交給大型語言模型，要求它同時寫出實作和 verifier 接受的證明。截至 2026 年 12 月，這件事做得到什麼程度、要花多少成本，能不能放進一般軟體開發流程？
>
> **答案**：規格已經寫好、任務只有一個函式時，最好的模型在 Dafny 上已能自動完成約三分之二的題目，但這是特定題組與設定下的結果。Bursuc 等人 2,161 題的 Dafny 題組中，每題允許一次生成加四輪錯誤回饋，總成績前三名的模型通過 66.1%–67.5%，其他模型較低，例如 Claude Sonnet 4 為 64.6%、DeepSeek Chat V3.1 為 36.2%。實作已經寫好、只要求證明時，成績可以更高：VeruSAGE-Bench 849 題 Rust 系統 proof-only 任務中，Claude Opus 4.5 通過 94%，但這個數字不能當成同時寫實作與證明的成功率。單一函式的表現無法直接推到多函式程式：DafnyComp 要模型重建多函式契約，取樣 8 次最多 7.00%；VeriContest 從自然語言端到端做到驗證，pass@1 只有 6.76%；Vero 讓 agent 在 90 分鐘內處理整個 Lean 專案，43 個最多完整解出 24 個，這組設定總支出 USD 2,786。這幾個題組的任務定義各不相同，數字只說明各自的難度，不是控制規模的實驗；Vero 有一部分執行沒有實測用量，估算部分占各設定總支出的 39%–70%。
>
> **主要限制**：verifier 只保證程式符合「寫下來的規格」。Verified but Vacuous 重跑一條以 Dafny 作中介的流程，9,731 份 verifier 接受的 LiveCodeBench v6 輸出中，只有 1,058 份（10.87%）寫了任何 `ensures`，通過 ensures-binding 檢查的只有 2.3%。這項檢查只看後置條件是否在語法上引用規格檔定義的 predicate 或函式，內容充實的 inline 後置條件也可能沒通過，所以 2.3% 量的是規格綁定的缺口，不是逐份判定證明無意義。各論文的題目、嘗試次數與防作弊規則都不同，跨論文的數字不能排成一張排行榜。
>
> **閱讀路線**：只想看一個例子，讀〈First Principles〉的 lower bound 走查；想看成本如何比較，讀〈訓練把推論變便宜〉中的 SeedScale 算例；想直接做決定，跳到〈依手上的工件選工作流〉。

| Field | Value |
|-|-|
| Title | Vericoding：依形式化規格生成可驗證程式的原理、成本與實務可行性（截至 2026 年 12 月） |
| Venue | unknown |
| Year | 2023–2026 |
| Authors | unknown |
| Official Code | unknown |
| Venue Kind | survey |

## 📚 Sources

文獻截止日為 2026-12-18，檢索與全文擷取也都在 2026-12-18 進行。下表的「發表日」是各來源所選版本的日期，與擷取日分開記錄。

- **檢索方式**：第一輪以 OpenAlex 與 Crossref 檢索 16 組字串，例如 `vericoding`、`verified code generation LLM`、`Verus LLM AutoVerus AlphaVerus SAFE VerusBench RagVerus proof`、`vacuous specification cheating formal verification LLM`。第二輪用 arXiv API 依提交日倒序補查，並以 OpenAlex `cites:` 追蹤 DafnyBench、AutoVerus、AlphaVerus、VERINA、CLEVER、Clover、VeruSAGE-Bench 的後續引用，追到 2026-12-16。Semantic Scholar 與部分 Crossref 查詢遇到 HTTP 429，DBLP 回傳空內容，這兩處改用 OpenAlex 與 arXiv 補充檢索，無法確定已找回它們原本能找到的所有作品。
- **納入條件**：(1) 根據形式規格同時產生程式與證明；(2) 為既有程式補證明或標註，比較時標記為 proof-only；(3) 上述兩類任務的基準；(4) vericoding 流程需要的規格品質研究；(5) 負面結果、稽核與重現；(6) 有量測結果的成本與實務報告；(7) 最多 5 篇背景作品。純數學定理證明、只靠測試驗收的程式生成、部落格與排行榜都不當作證據。
- **篩選數量**：兩份探索清單合併 arXiv 版本後約 100 篇不同作品，擷取 63 篇全文，納入 60 篇。每篇都以 PDF 首頁的題名與作者核對身分。其中 57 篇使用 arXiv 版本，3 篇使用會議或作者 PDF（Selene、Loopy、Cedar），後者的全文以本機 PDFKit 擷取。
- **排除**：ACM DL 對 StarVerus、ACSLBench、Asterinas Vostd 規格失敗研究與 OOPSLA 2025 的形式驗證影響研究回傳 HTTP 403；arXiv 題名查詢的結果是零筆、HTTP 429 或 429 後逾時（逐筆結果見下方排除表），因此一律以「無法取得」排除，不拿來當證據。Budgeted Vericoding、The Price of Proof 等只有 Zenodo 資料或預註冊，沒有論文全文。
- **短缺與限制**：本次閱讀並納入 60 篇全文，位於原定範圍的上限；篇數足夠不代表證據沒有缺口。專門研究成本的論文只有 seedscale2026，其餘成本數字來自各論文附錄。在本次納入的文獻中，沒有任何成績在原協定下被獨立重現。最接近的兩篇是 isomorphism2026 以不同的 coding agent 與時限重新評估 CLEVER，以及 refactorproof2026 以保持行為的重構測試 VERINA 證明的穩定性。vacuous2026 重跑 Li 等人的 Dafny 流程時，為 LCB v6 的 611 道標準輸入輸出題加了介面包裝，作者自己說明這是調整過的流程，不是原協定的重現。SPARK 沒有同協定的題組。許多 2026 年來源是預印本或 workshop 論文，正式版可能不同。

所有比較資料都在 [benchmarks.json](./benchmarks.json)。

<details>
<summary>60 篇納入來源（ID、題名、出處、發表日、版本與取得狀態）</summary>

| ID | 題名 | 出處 | 發表日 | 版本／URL | 取得狀態 |
|-|-|-|-|-|-|
| bursuc2025-vericoding | A benchmark for vericoding: formally verified program synthesis | arXiv（Dafny 2026 workshop 發表） | 2025-09-26 | [2509.22908v1](https://arxiv.org/abs/2509.22908v1) | fetched（LaTeX） |
| algoveri2026 | AlgoVeri: An Aligned Benchmark for Verified Code Generation on Classic Algorithms | ICML 2026 | 2026-06-03 | [2602.09464v2](https://arxiv.org/abs/2602.09464v2) | fetched（LaTeX） |
| verifythisbench2025 | VerifyThisBench: Joint Evaluation of Code, Specifications, and Proofs | NeurIPS 2026 E&D | 2026-12-14 | [2505.19271v3](https://arxiv.org/abs/2505.19271v3) | fetched（LaTeX） |
| vericontest2026 | VeriContest: A Competitive-Programming Benchmark for Verifiable Code Generation | NeurIPS 2026 E&D | 2026-11-07 | [2605.08553v2](https://arxiv.org/abs/2605.08553v2) | fetched（LaTeX） |
| sweproof2026 | SWE-Proof: Can Language Models Resolve Real-World Issues with Machine-Checked Proofs? | arXiv（審稿中） | 2026-11-23 | [2609.21190v3](https://arxiv.org/abs/2609.21190v3) | fetched（LaTeX） |
| fvapps2025 | Proving the Coding Interview: A Benchmark for Formally Verified Code Generation | arXiv | 2025-02-08 | [2502.05714v1](https://arxiv.org/abs/2502.05714v1) | fetched（LaTeX） |
| clever2025 | CLEVER: A Curated Benchmark for Formally Verified Code Generation | NeurIPS 2025 D&B | 2025-10-23 | [2505.13938v4](https://arxiv.org/abs/2505.13938v4) | fetched（LaTeX） |
| verina2025 | VERINA: Benchmarking Verifiable Code Generation | ICLR 2026 | 2026-03-16 | [2505.23135v3](https://arxiv.org/abs/2505.23135v3) | fetched（LaTeX） |
| vero2026 | Vero: Can AI Agents Build Formally Verified Software Repositories? | NeurIPS 2026 E&D | 2026-12-11 | [2608.13522v2](https://arxiv.org/abs/2608.13522v2) | fetched（LaTeX） |
| clover2023 | Clover: Closed-Loop Verifiable Code Generation | SAIV 2024 | 2024-11-16 | [2310.17807v4](https://arxiv.org/abs/2310.17807v4) | fetched（LaTeX） |
| misu2024-dafny | Towards AI-Assisted Synthesis of Verified Dafny Methods | FSE 2024 | 2024-06-10 | [2402.00247v2](https://arxiv.org/abs/2402.00247v2) | fetched（LaTeX） |
| minicodeprops2024 | miniCodeProps: a Minimal Benchmark for Proving Code Properties | arXiv | 2024-10-10 | [2406.11915v2](https://arxiv.org/abs/2406.11915v2) | fetched（LaTeX） |
| dafnycomp2025 | Local Success Does Not Compose: Benchmarking LLMs for Compositional Formal Verification | ICLR 2026 | 2025-09-27 | [2509.23061v1](https://arxiv.org/abs/2509.23061v1) | fetched（LaTeX） |
| mainstream2025 | Can LLMs Enable Verification in Mainstream Programming? | arXiv | 2025-03-18 | [2503.14183v1](https://arxiv.org/abs/2503.14183v1) | fetched（LaTeX） |
| dafnybench2024 | DafnyBench: A Benchmark for Formal Software Verification | TMLR 2025 | 2024-06-12 | [2406.08467v1](https://arxiv.org/abs/2406.08467v1) | fetched（LaTeX） |
| laurel2024 | Laurel: Unblocking Automated Verification with Large Language Models | OOPSLA 2025 | 2025-03-03 | [2405.16792v2](https://arxiv.org/abs/2405.16792v2) | fetched（LaTeX） |
| dafnyannotator2024 | dafny-annotator: AI-Assisted Verification of Dafny Programs | arXiv | 2024-11-05 | [2411.15143v1](https://arxiv.org/abs/2411.15143v1) | fetched（LaTeX） |
| dafnypro2026 | DafnyPro: LLM-Assisted Automated Verification for Dafny Programs | arXiv（Dafny 2026 workshop） | 2026-01-08 | [2601.05385v1](https://arxiv.org/abs/2601.05385v1) | fetched（LaTeX） |
| axdafny2026 | AxDafny: Agentic Verified Code Generation in Dafny | ICML 2026 AI for Math Workshop | 2026-06-30 | [2606.32007v1](https://arxiv.org/abs/2606.32007v1) | fetched（LaTeX） |
| daisy2025 | DAISY: Fault-Guided Assertion Inference for Dafny | arXiv | 2026-11-11 | [2511.00125v2](https://arxiv.org/abs/2511.00125v2) | fetched（LaTeX） |
| autoverus2024 | AutoVerus: Automated Proof Generation for Rust Code | OOPSLA 2025 | 2025-08-22 | [2409.13082v3](https://arxiv.org/abs/2409.13082v3) | fetched（LaTeX） |
| safe2024 | Automated Proof Generation for Rust Code via Self-Evolution | ICLR 2025 | 2026-02-14 | [2410.15756v3](https://arxiv.org/abs/2410.15756v3) | fetched（LaTeX） |
| alphaverus2024 | AlphaVerus: Bootstrapping Formally Verified Code Generation through Self-Improving Translation and Treefinement | ICML 2025 | 2024-12-09 | [2412.06176v1](https://arxiv.org/abs/2412.06176v1) | fetched（LaTeX） |
| rvbench2025 | Towards Repository-Level Program Verification with Large Language Models | LMPL 2025 | 2025-08-31 | [2509.25197v1](https://arxiv.org/abs/2509.25197v1) | fetched（LaTeX） |
| veristruct2025 | VeriStruct: AI-assisted Automated Verification of Data-Structure Modules in Verus | TACAS 2026 | 2026-03-03 | [2510.25015v4](https://arxiv.org/abs/2510.25015v4) | fetched（LaTeX） |
| verusage2025 | VeruSAGE-Bench: A Benchmark Suite for Rust System Verification | NeurIPS 2026 E&D | 2026-11-14 | [2512.18436v3](https://arxiv.org/abs/2512.18436v3) | fetched（LaTeX） |
| seedscale2026 | Reducing the Costs of Proof Synthesis on Rust Systems by Scaling Up a Seed Training Set | arXiv | 2026-05-09 | [2602.04910v3](https://arxiv.org/abs/2602.04910v3) | fetched（LaTeX） |
| exverus2026 | ExVerus: Verus Proof Repair via Counterexample Reasoning | arXiv | 2026-03-30 | [2603.25810v2](https://arxiv.org/abs/2603.25810v2) | fetched（LaTeX） |
| kverus2026 | KVerus: Scalable and Resilient Formal Verification Proof Generation for Rust Repositories | ASE 2026 | 2026-08-02 | [2605.03822v2](https://arxiv.org/abs/2605.03822v2) | fetched（LaTeX） |
| psv2025 | Propose, Solve, Verify: Self-Play Through Formal Verification | arXiv（審稿中） | 2025-12-20 | [2512.18160v1](https://arxiv.org/abs/2512.18160v1) | fetched（LaTeX） |
| vgrl2026 | Verifier-Grounded Agentic RL for Provably Correct Code | arXiv（審稿中） | 2026-10-13 | [2610.19298v1](https://arxiv.org/abs/2610.19298v1) | fetched（LaTeX） |
| reform2025 | Re:Form -- Reducing Human Annotations in Scalable Formal Software Verification | TMLR 2026 | 2026-07-03 | [2507.16331v4](https://arxiv.org/abs/2507.16331v4) | fetched（LaTeX） |
| goedelcode2026 | Goedel-Code-Prover: Hierarchical Proof Search for Open State-of-the-Art Code Verification | COLM 2026 | 2026-08-10 | [2603.19329v3](https://arxiv.org/abs/2603.19329v3) | fetched（LaTeX） |
| p3-2026 | P³: Joint Program-and-Proof Planning for Verified Code Generation | arXiv | 2026-08-10 | [2608.09277v1](https://arxiv.org/abs/2608.09277v1) | fetched（LaTeX） |
| wybecoder2026 | WybeCoder: Verified Imperative Code Generation | arXiv | 2026-04-14 | [2603.29088v2](https://arxiv.org/abs/2603.29088v2) | fetched（LaTeX） |
| verisoftbench2026 | VeriSoftBench: Repository-Scale Formal Verification Benchmarks for Lean | COLM 2026 | 2026-09-22 | [2602.18307v2](https://arxiv.org/abs/2602.18307v2) | fetched（LaTeX） |
| ntpvc2026 | Neural Theorem Proving for Verification Conditions: A Real-World Benchmark | ICLR 2026 | 2026-01-28 | [2601.18944v2](https://arxiv.org/abs/2601.18944v2) | fetched（LaTeX） |
| scalinglean2026 | Scaling Lean Theorem Proving for Real-World Code Verification | arXiv | 2026-10-28 | [2610.38174v1](https://arxiv.org/abs/2610.38174v1) | fetched（LaTeX） |
| fstar2024 | Towards Neural Synthesis for SMT-Assisted Proof-Oriented Programming | arXiv | 2024-09-04 | [2405.01787v3](https://arxiv.org/abs/2405.01787v3) | fetched（LaTeX） |
| rango2024 | Rango: Adaptive Retrieval-Augmented Proving for Automated Software Verification | ICSE 2025 | 2025-01-28 | [2412.14063v3](https://arxiv.org/abs/2412.14063v3) | fetched（LaTeX） |
| selene2024 | Selene: Pioneering Automated Proof in Software Verification | ACL 2024 | 2024-08-11 | [ACL Anthology PDF](https://aclanthology.org/2024.acl-long.98.pdf) | fetched（venue PDF，PDFKit 文字） |
| baldur2023 | Baldur: Whole-Proof Generation and Repair with Large Language Models | ESEC/FSE 2023 | 2023-03-16 | [2303.04910v2](https://arxiv.org/abs/2303.04910v2) | fetched（LaTeX） |
| ids2026 | Inductive Deductive Synthesis: Co-Evolving Code-and-Proof Generation | NeurIPS 2026 | 2026-11-29 | [2605.23109v2](https://arxiv.org/abs/2605.23109v2) | fetched（LaTeX） |
| compcert4lean2026 | CompCert4Lean: Porting a Verified C Compiler to Lean in Six Weeks with LLM Agents | arXiv | 2026-11-16 | [2611.21084v1](https://arxiv.org/abs/2611.21084v1) | fetched（LaTeX） |
| vcompiler2026 | Machine-Generated, Machine-Checked Proofs for a Verified Compiler (Experience Report) | arXiv | 2026-02-23 | [2602.20082v1](https://arxiv.org/abs/2602.20082v1) | fetched（LaTeX） |
| codeagents2026 | Harnessing Code Agents for Automatic Software Verification | arXiv | 2026-07-07 | [2607.06341v1](https://arxiv.org/abs/2607.06341v1) | fetched（LaTeX） |
| isomorphism2026 | Isomorphism Is Not Enough: An Agentic Audit of Verified Code Generation | arXiv | 2026-10-30 | [2605.23772v2](https://arxiv.org/abs/2605.23772v2) | fetched（LaTeX） |
| refactorproof2026 | How Stable Are LLM-Generated Proofs Under Program Refactoring? | NeurIPS 2026 AI for Verifiable Coding Workshop | 2026-10-26 | [2610.36328v1](https://arxiv.org/abs/2610.36328v1) | fetched（LaTeX） |
| vacuous2026 | Verified but Vacuous: Three Failure Surfaces of LLM-Driven Verified Code Generation | arXiv | 2026-11-03 | [2611.05590v1](https://arxiv.org/abs/2611.05590v1) | fetched（LaTeX） |
| diffo2026 | Diffo: Differential Auditing of Formalizations of Code | arXiv | 2026-12-09 | [2612.15219v1](https://arxiv.org/abs/2612.15219v1) | fetched（LaTeX） |
| notagreement2026 | When Verification Is Not Agreement: Cross-Agent LLM-to-Dafny Formalization | NeurIPS 2026 AI for Verifiable Coding Workshop | 2026-11-04 | [2611.07073v1](https://arxiv.org/abs/2611.07073v1) | fetched（LaTeX） |
| nl2postcond2023 | Can Large Language Models Transform Natural Language Intent into Formal Method Postconditions? | FSE 2024 | 2024-04-15 | [2310.01831v2](https://arxiv.org/abs/2310.01831v2) | fetched（LaTeX） |
| mutdafny2025 | MutDafny: A Mutation-Based Approach to Assess Dafny Specifications | arXiv | 2026-04-12 | [2511.15403v2](https://arxiv.org/abs/2511.15403v2) | fetched（LaTeX） |
| specpower2026 | How Powerful are LLMs in Generating Formal Program Specifications? | ICML 2026 | 2026-12-15 | [2608.13077v3](https://arxiv.org/abs/2608.13077v3) | fetched（LaTeX） |
| autospec2024 | Enchanting Program Specification Synthesis by Large Language Models using Static Analysis and Program Verification | CAV 2024 | 2024-04-02 | [2404.00762v2](https://arxiv.org/abs/2404.00762v2) | fetched（LaTeX） |
| verusspecgym2026 | Verus-SpecGym: An Agentic Environment for Evaluating Specification Autoformalization | arXiv | 2026-05-26 | [2605.26457v1](https://arxiv.org/abs/2605.26457v1) | fetched（LaTeX） |
| loopy2024 | Leveraging LLMs for Program Verification | FMCAD 2024 | 2024-09-23 | [作者 PDF](https://adharshkamath.github.io/papers/loopy_fmcad24.pdf) | fetched（venue PDF，PDFKit 文字） |
| vert2024 | VERT: Verified Equivalent Rust Transpilation with Large Language Models as Few-Shot Learners | arXiv | 2024-05-25 | [2404.18852v2](https://arxiv.org/abs/2404.18852v2) | fetched（LaTeX） |
| verus2023 | Verus: Verifying Rust Programs using Linear Ghost Types | OOPSLA 2023 | 2023-03-11 | [2303.05491v2](https://arxiv.org/abs/2303.05491v2) | fetched（LaTeX） |
| cedar2025 | Formally Verified Cloud-Scale Authorization | ICSE 2025 | 2025-04-26 | [Amazon Science 作者稿](https://cdn.amazon.science/bb/40/22ac44f84f6d8eb625ac9666a00f/formally-verified-cloud-scale-authorization.pdf) | fetched（作者 PDF，PDFKit 文字） |

</details>

<details>
<summary>排除的候選來源與取得狀態（不作為證據）</summary>

| 候選 | 取得狀態 | 排除原因 |
|-|-|-|
| StarVerus（KDD 2026，doi:10.1145/3770855.3818485） | excluded-blocked：ACM DL HTTP 403，arXiv 題名查詢 HTTP 429 | 無法取得全文 |
| ACSLBench（doi:10.1145/3832783.3834628） | excluded-blocked：ACM DL HTTP 403，arXiv 題名查詢 HTTP 429 | 無法取得全文 |
| Beyond Benchmarks：Asterinas Vostd 規格失敗（doi:10.1145/3832783.3834504） | excluded-blocked：ACM DL HTTP 403，arXiv 題名查詢 HTTP 429 後逾時 | 無法取得全文 |
| On the Impact of Formal Verification on Software Development（doi:10.1145/3763181） | excluded-blocked：ACM DL HTTP 403，arXiv 0 筆 | 無法取得全文 |
| VerusSeek（doi:10.1145/3832783.3834603） | excluded-blocked：只有引用紀錄，arXiv 0 筆 | 無全文 |
| Budgeted Vericoding、The Price of Proof、reasoning models game verifiers（Zenodo） | 只有資料或預註冊 | 沒有論文全文 |
| From C to verifiable Rust（ScienceDirect） | excluded-blocked：HTTP 403，arXiv 0 筆 | 無法取得全文 |
| Towards Vericoding: Supply-Chain Attacks via Formal Provers（HAL） | 已擷取，為 48 頁投影片 | 不是研究論文，沒有實驗協定 |
| RagVerus（arXiv 2502.05344v1） | 已擷取 | 與 RVBench 同一研究線的較早版本 |
| Vosti（arXiv 2609.38981v1） | 未納入 | 由人設計與驗證，沒有 LLM 生成 |
| Verus SOSP 2024（doi:10.1145/3694715.3695952） | 未納入 | 背景作品已由 OOPSLA 2023 的 Verus 論文涵蓋 |
| LiveFMBench、VeruSteer、Planning to Hammer、CoqPilot、Verified Code Transpilation with LLMs、ACSL annotation evaluation、SpecGen、SpecRL、AuXSpec、兩篇單一作者 tree search／RL 預印本、DafnyCert、VeriEquivBench、SpecBridge、A Tale of 1001 LoC、AutoSpec（Aeneas/Lean）、Dafny as verification-aware IR、Isabelle 系統證明、SpecSyn、兩篇 loop invariant 研究 | arXiv 可取得 | 與已納入的技術分支重複，或只做規格生成，基於預算與相關性排除 |
| Manna–Waldinger、Houdini、Dafny LPAR、Code2Inv、Pei 等、Testing Dafny、Synquid | 前 LLM 時代 | 只作歷史脈絡，背景作品名額已用完 |

</details>

## Introduction

假設你要在服務裡實作 lower bound：輸入一個非遞減排序的整數陣列與門檻，回傳第一個大於等於門檻的位置。單元測試只能檢查幾組輸入，例如 `[1, 4, 4, 9]` 搜尋 `4` 應得到 `1`。Vericoding 要求模型交出實作與證明，再由 formal verifier 對「所有」符合前置條件的輸入檢查實作是否滿足規格。Bursuc 等人把它定義為由形式規格生成經形式驗證的程式，並與從自然語言生成、可能有錯的 vibe coding 對照。

這件事重要，是因為人工寫證明的代價一向極高。IDS 論文指出，分散式系統的機械化形式驗證通常需要專家數月到數年的投入，而當時最強的 coding agent 在 7 份分散式 key-value store 規格中只完成 2 份。如果模型能可靠地補上證明，形式驗證就能從少數關鍵系統擴展到一般函式庫；如果不能，模型只會產生「看起來有證明」的程式。

目前的做法可分成五類，後文依序說明。第一類把 verifier 的錯誤訊息回送給模型，反覆修改；第二類在程式已固定時，只讓模型補 loop invariant、assertion 或引理；第三類先檢索專案中的引理，或先規劃程式與證明的結構再動手寫；第四類把驗證結果轉成訓練資料或強化學習獎勵；第五類檢查規格本身是否過弱。前四類讓 verifier 更常接受候選，第五類回答「接受了又如何」。

成功的量法也要先講清楚。最常見的指標是在固定嘗試次數內，verifier 接受且通過防作弊檢查的題目比例，例如 pass@k、verify@k、Accuracy@K。Proof-only 任務的程式與規格已給定，只要求證明；code+proof 任務還要求寫出實作。兩者的分數不能直接相比。成本則有每題 API 費用、牆鐘時間、Token 數、verifier 呼叫次數與 GPU 訓練時數，論文沒有報告的項目一律視為未知。

## First Principles

AlgoVeri 附錄用同一個 linear search lower bound 契約對齊 Dafny、Verus 與 Lean 三種寫法。以下是它的 Dafny 版本，省略了 `is_sorted` 的定義與題組用來切分規格和證明的標記；兩條量化 `ensures` 裡的 `{:trigger s[i]}` 是 quantifier trigger，告訴 solver 遇到 `s[i]` 這類項時才展開這條全稱式：

```dafny
method linear_search_lower_bound(s: seq<int>, target: int) returns (result: int)
    requires |s| <= 0x7FFFFFFF
    requires is_sorted(s)
    ensures result >= 0
    ensures result <= |s|
    ensures forall i {:trigger s[i]} :: 0 <= i < result ==> s[i] < target
    ensures forall i {:trigger s[i]} :: result <= i < |s| ==> s[i] >= target
{
    result := 0;
    var high := |s|;
    while result < high
        invariant 0 <= result <= high <= |s|
        invariant forall i :: 0 <= i < result ==> s[i] < target
        invariant forall i :: high <= i < |s| ==> s[i] >= target
    {
        if s[result] < target {
            result := result + 1;
        } else {
            assert forall i :: result <= i < |s| ==> s[i] >= target;
            high := result;
        }
    }
}
```

`requires` 是呼叫端必須保證的前置條件，`ensures` 是函式承諾的後置條件。後置條件說的是：回傳的 `result` 介於 0 與陣列長度之間，並把陣列切成兩段，左段的元素值全部小於門檻，右段的元素值全部大於等於門檻。只看最後的回傳值，verifier 無法知道迴圈跳過的元素是否都檢查過，所以程式要附上 loop invariant：迴圈每一輪開始時都成立、而且每輪都會被保持的事實。

把 `[1, 4, 4, 9]` 與門檻 `4` 代進去，可以看到這三條 invariant 如何一步步把未知區間縮到空集：

| 時間點 | `result` | `high` | 元素值已確定小於 4 的索引 | 元素值已確定大於等於 4 的索引 | 下一步 |
|-|-|-|-|-|-|
| 進入迴圈 | 0 | 4 | 無 | 無 | 讀 `s[0] = 1` |
| 第 1 輪後 | 1 | 4 | 0 | 無 | 讀 `s[1] = 4` |
| 第 2 輪後 | 1 | 1 | 0 | 1、2、3 | `result = high`，迴圈結束，回傳 1 |

第 2 輪的 `assert` 是整個證明的關鍵。第 2 輪時程式讀到 `s[1] = 4`，就要宣稱索引 1 到 3 上的元素值全部大於等於 4；這一步要靠前置條件中的排序性質，這條 assertion 提醒 solver 利用它建立這個連結。用式子寫，迴圈不變條件是：

$$0 \le \text{result} \le \text{high} \le n \;\wedge\; \forall i\,\bigl(0 \le i < \text{result} \Rightarrow s[i] < x\bigr) \;\wedge\; \forall i\,\bigl(\text{high} \le i < n \Rightarrow s[i] \ge x\bigr)$$

其中 $s$ 是陣列、$n$ 是長度、$x$ 是門檻，索引從 0 起算。迴圈結束時 $\text{result} = \text{high}$，三個部分合起來剛好就是四條後置條件。以上例結束時的 $\text{result} = \text{high} = 1$ 代入：第一部分成為 $0 \le 1 \le 1 \le 4$，給出 `result >= 0` 與 `result <= |s|`；第二部分說索引 0 的元素值 1 小於 4；第三部分說索引 1 到 3 的元素值 4、4、9 都大於等於 4。若改搜門檻 `5`，`result` 會一路推進到 3，因為 `s[3] = 9` 是第一個大於等於 5 的元素；門檻 `10` 則回傳 4，也就是陣列長度。

![lower bound 的 loop invariant 走查：以陣列 1、4、4、9 和門檻 4 為例，左段（已確認小於 4）與右段（已確認大於等於 4）如何在兩輪內夾住答案](imgs/lower_bound_trace.svg)

圖中要注意的是第二列到第三列的跳躍：右段一次就從空的變成三格。這一步不是程式算出來的，而是證明推出來的。模型最常卡在這類「程式碼簡單、證明需要一個額外事實」的地方。

同一個缺口在三種語言中的樣貌不同。Dafny 與 Verus 把證明義務交給 SMT solver，Verus 是為 Rust 設計的 SMT 驗證工具，讓證明與規格也用 Rust 語法撰寫；Lean 4 則由型別檢查的 kernel 驗證證明。AlgoVeri 的三份參考解剛好可以並排比較：

| 語言 | 如何補上「後綴都合格」這一步 | 常見卡點 |
|-|-|-|
| Dafny | 在 `else` 分支寫 `assert`，由 SMT solver 檢查 | 缺少連到量化條件的提示，solver 找不到證法 |
| Verus（Rust） | 在 `proof` 區塊把 `usize` 索引轉成邏輯用的 `int`，再逐一斷言 `seq[low] <= seq[k]`；另外明列 `decreases high - low` 證明迴圈會結束 | 機器整數與邏輯整數的轉換、索引界線、量化觸發條件 |
| Lean 4 | 遞迴函式 `find_lb` 帶著「索引之前都小於門檻」的證據往下走，以 `termination_by seq.size - i` 證明終止，最後由 kernel 檢查 | 選錯引理、遞迴假設對不上目前分支、終止性 |

這份規格保證的也有邊界。如果需求另外寫了「必須用二分搜尋」，上面的線性掃描一樣能證明正確，因為輸入輸出契約管不到演算法。AlgoVeri 把這叫做 algorithmic fidelity gap：生成的程式與題目中的複雜度或演算法要求不一致。更極端的是規格寫得太弱：如果 `ensures` 只剩 `0 <= result <= |s|`，永遠回傳 `0` 也能通過驗證。這是我們為說明而構造的例子，但後文會看到，真實流程中這類「通過了卻沒約束什麼」的輸出比例相當高。

## 驗證失敗之後：修實作、補證明，還是重新取樣

模型第一次交出的候選通常會被 verifier 拒絕。拒絕可能來自兩種完全不同的原因。若模型把比較寫成 `s[result] <= target`，`[1, 4, 4, 9]` 搜尋 `4` 會跳過兩個 4 而回傳 3，違反「左段都小於門檻」，這時必須修實作。若程式正確、只是少了第 2 輪那條 `assert`，就只該補證明。Bursuc 等人的流程把候選填回固定模板，先檢查是否動了規格或用了略過證明的寫法，再交給 verifier，並允許一次生成加四輪錯誤回饋。

把錯誤訊息持續帶進下一輪，在題目較難時效果明顯。AxDafny 把候選、診斷和歷次摘要串起靜態檢查、Dafny verifier 與 LLM 審查，在 250 題的 LCB-Pro-Dafny 上驗證 56.4%，同一題組上 GPT-5.5 單次生成只有 11.6%。這個差距包含兩個因素：AxDafny 每題最多嘗試 20 次，對照組只有 1 次。所以它只說明「回饋迴路加上更多嘗試」比單次生成好得多，無法拆出回饋本身的貢獻。作者把通過驗證的輸出編譯成 Python 再跑原始測試：easy 子集 75 題通過驗證，只有 32 題通過測試，39 題超時；medium 子集 52 題通過驗證，只有 6 題通過測試。verifier 證明的只是程式符合所寫的功能規格，而這些規格沒有要求執行效率。

回饋並不總是優於重新取樣。AlgoVeri 在總生成次數相同的條件下比較「一條鏈反覆修」與「多條獨立嘗試」：GPT-OSS-120B 這類開源模型的修正曲線沒有明顯勝過純取樣，有時還更差；Gemini-3 Flash 則在 15 輪修正中持續進步。作者的結論是，能有效利用回饋是較強模型才有的能力。對工程的意義是：模型若看不懂錯誤訊息，把預算拿去多抽幾份候選，可能比多修幾輪划算。

程式已經固定時，搜尋範圍可以縮小很多，因為只剩證明要補。DafnyBench 從 782 個公開 Dafny 程式拿掉證明提示，保留規格，要求模型補回；原論文中 Claude 3 Opus 在最多 10 次嘗試內成功 67.8%。AutoVerus 對 Rust 的 Verus 分三階段生成與修補，並用 Houdini 演算法刪掉無法維持的 invariant 候選、用 Lynette 比對 AST 確保模型沒有改動原本的程式與規格；它在 150 題中證明 137 題，含失敗題在內整套約 USD 37。這兩個數字來自不同語言、不同題組，不能互相比較。

| 縮小範圍的手法 | 代表工作 | 在 lower bound 例子中做的事 |
|-|-|-|
| 刪掉不成立的 invariant | Loopy（Frama-C）、AutoVerus、DafnyPro | 候選中若有 `result < n`，全部元素都小於門檻時 `result` 會等於 `n`，這條就被刪掉；但不能連「左段都小於門檻」也刪掉 |
| 先定位、再補內容 | Laurel、DAISY、dafny-annotator | 把 `assert` 放在已知 `s[result] >= target` 的 `else` 分支內；放在比較之前，前提還不成立 |
| 用反例診斷 | ExVerus | 找到「全部小於門檻」這個反例，就能說明 `result < n` 為何錯 |
| 整份證明生成再修 | Baldur（Isabelle）、Selene（seL4） | 一次產生完整證明，再依錯誤訊息修補 |

反例診斷值得單獨說明，因為它改變的不只是成功率，還有成本。ExVerus 讓模型從原始碼重建 SMT 查詢，再用反例決定該修改還是加強 invariant。在 146 題 VerusBench 上，DeepSeek-V3.1 的修復率是 71.9%；同一模型的單純迭代修正是 60.3%，作者重跑的 AutoVerus 只有 24.7%。三種方法共用同一後端、溫度 1.0、最多修補 10 輪，所以在這篇論文的協定下可以排出 ExVerus、迭代修正、AutoVerus 重跑的名次；但 ExVerus 產生變體時每步另取 5 個 LLM 回應，三者每題實際呼叫 LLM 的次數沒有對齊，這個名次不代表等算力下的優劣。比較有意義的增幅是對單純迭代修正的 11.6 個百分點，而不是對 AutoVerus 重跑的 47.2 個百分點。成本只能和 AutoVerus 重跑比，因為論文的成本表只並列這兩種方法，沒有列出單純迭代修正的費用。這張成本表依題目需要的 invariant 數（至少 5 條、少於 5 條）分層，另有 Total 欄報告每題平均，但沒有寫明分母是否就是成功率表的 146 題。依 Total 欄，以 DeepSeek-V3.1 為後端，AutoVerus 重跑每題平均 USD 0.17、2,989.1 秒，ExVerus 每題平均 USD 0.04、720.3 秒；但換成 GPT-4o 時，ExVerus 每題 USD 0.42、250.0 秒，比 AutoVerus 的 USD 0.69 便宜，卻比它的 233.9 秒慢。省錢與省時不一定同時發生，要看模型；而 11.6 個百分點的增幅花了多少額外成本，目前未知。

Proof-only 的成績也取決於模型手上的工具。Loopy 讓 GPT-4 為 469 個只含純量迴圈的 C 程式產生 invariant，基本提示下約解出一半（237 題）；加上 Houdini 剪枝與錯誤修補後達到 398 題。不用 LLM 的符號工具 Ultimate 單獨可解 430 題，兩者合併則解 461 題。所以在迴圈不變條件這類老問題上，LLM 最好的用法是補強既有工具，而不是取代它。Selene 用 seL4 的既有引理評估 Isabelle 證明生成，GPT-4 在最簡單的 P1 子集上 ACC#5 達 51.8%，但證明越複雜（P1 到 P3）成功率越低。這些結果說明：當實作與規格都由人提供時，模型已能補上相當比例的證明；但一旦需要的引理不在眼前，局部修補就會碰到瓶頸。

## 專案知識與先規劃：檢索、分解與 P³

假設 lower bound 所在的專案早已證明過「排序陣列的後綴性質」，重新推一遍反而比找到那條引理更費力。RVBench 的 RagVerus 會從專案檢索相似的證明範例和跨模組引理，作者報告它在固定推論預算下讓既有基準的通過率提高為三倍，在較難的 RVBench 上相對提升 27%。Rango 在 Coq 每走一步都依目前的 proof state 重新檢索可用證明，於 CoqStoq 基準上證明 32.0% 的定理，比先前的 Tactician 多 29%；加入相關證明到上下文，就讓證明數多了 47%。F* 的研究則以型別作規格，把產生定義當成「程式與證明合成」問題，提供約 32K 個頂層定義。

有了引理，還要決定先證哪些事實。若實作固定，Goedel-Code-Prover 先提議子引理，用 Lean 檢查子引理能否推回原命題，再以 quickcheck 測試淘汰有反例的子引理。套到例子，「後綴的值全都等於門檻」這種錯誤分解，會被輸入中的 `9` 直接淘汰。它的 8B 模型在 189 題 Verina proof-only 任務上，SFT+RL 的 pass@1 為 29.1%、pass@32 為 68.8%，每題預算 30 分鐘。miniCodeProps 與 NTP4VC 也把程式固定，只考證明：前者的 201 個 Lean 規格中，中等與困難性質幾乎都證不出來；後者把 Linux 與 Contiki-OS 中自動定理證明器證不出的 verification condition 轉成 Isabelle、Lean、Rocq 題目。

若連實作都可以改，P³ 主張在寫程式之前，同時規劃演算法結構、迴圈或遞迴、連接程式與證明的條件，以及預計需要的引理。題目若要求二分搜尋，計畫階段就要先講清楚每次折半後，為何兩側的分割性質仍成立。P³ 論文的表 3 提供了一個乾淨的消融：同樣用 Claude Opus 4.7，比較只給工具（PLAIN）、先寫程式再證（SEQ）、只規劃實作（PLAN-SEQ）與共同規劃（P3）。每種設定每題只跑一次，每次上限 USD 30 與 180 分鐘。

| 題組（Claude Opus 4.7，每題一次，上限 USD 30、180 分鐘） | PLAIN | SEQ | PLAN-SEQ | P3 | P3 對 PLAN-SEQ |
|-|-|-|-|-|-|
| Verina（189 題） | 68.8 | 68.3 | 69.8 | 74.6 | +4.8 |
| AlgoVeri（77 題） | 39.0 | 40.3 | 44.8 | 48.1 | +3.3 |
| Lean4Commit0（108 題） | 13.9 | 17.6 | 13.9 | 22.2 | +8.3 |

![P³ 表 3：同一模型 Claude Opus 4.7 在三個題組上，四種做法的 solve rate（%）。三個題組的來源與任務不同，只能在同一題組內比較做法；Lean4Commit0 上 P3 比 PLAN-SEQ 多 8.3 個百分點](imgs/p3_three_benchmarks.svg)

這張圖要看兩件事。第一，四種做法在 Verina 上都有 68.3%–74.6%，在 Lean4Commit0 上只有 13.9%–22.2%。三個題組的來源、題數與任務都不同，這個落差是觀察結果，不能當成「題目越接近真實專案就越難」的一般規律。第二，同一題組內的消融才是乾淨的比較：在 Lean4Commit0 上只規劃實作（PLAN-SEQ，13.9%）並不比什麼都不規劃（PLAIN，13.9%）好，要把證明一起規劃才升到 22.2%。這表示真正有用的是「實作與證明對齊」，而不只是多想一步。

這個增益有兩個限制。每種設定每題只跑一次，論文沒有估計同一題重跑的變異；而且效益在簡單題上會被額外開銷抵消。只看三種方法都解出的題目（表 7），Claude Opus 4.7 用 P3 在 Verina 每題 USD 2.67、19.6 分鐘，反而高於 PLAIN 的 USD 2.55、18.1 分鐘。論文報告的節省（困難題成本下降 3.0%–39.6%）只來自成本最高的四分之一題目，不能當成全體平均。

其他系統改變的是執行方式，而不是規劃內容。WybeCoder 把具名的 proof obligation 拆給並行代理，在 Verina 達到 74%、CLEVER 62%；但它的 solve rate 同時計入證明與反證，而且反證取自最佳循序代理，所以不能和 P³ 的數字並排。Scaling Lean 用現成前沿模型配上遞迴代理與彈性的 Lean 服務，在 600 個 NTP4VC verification condition 中以證明或反證解決 597 個；對 2,000 個從競程 Rust 轉成的難題，每題 30 分鐘內證明 1,054 個（52.7%）。一般 coding agent 也能做 Coq 證明：codeagents2026 的完整實驗耗用約 380 小時的模型時間。這些數字共同說明，並行度可以換來成功率，但總計算量是所有分支相加，不能用單次呼叫的價格來估。

## 訓練把推論變便宜：資料池、微調與強化學習

規劃與檢索仍依賴大型閉源模型反覆嘗試，每題可能要好幾美元。另一條路是把驗證結果轉成訓練資料，讓較小的模型學會寫證明。AlphaVerus 不改權重，而是用 Dafny 程式翻譯建立 Verus 範例池，再以樹狀修正（Treefinement）擴充；Llama 3.1 70B 在 HumanEval-Verus 的 pass@256 達 32.9%、MBPP-verified 達 65.7%。dafny-annotator 用 USD 10 的 OpenAI API 額度生成 699 個可編譯的 Dafny 程式，但其中只有 46 個完全通過驗證；它用這批資料加上 DafnyBench 微調 Llama 3.1 8B 後，在留出題上成功率 50.6%。SAFE 則讓 verifier 篩出的正確證明與修復軌跡反覆微調開源模型。

本次納入的文獻中，SeedScale 是唯一以成本為主題的研究，也是本文的成本算例。它在 560 題 VeruSAGE 系統證明任務上，比較用不同資料微調的 Qwen2.5-Coder-32B-Instruct 與商用模型：

| 模型 | 預算 | 成功率 | 每題推論費（USD，估算） |
|-|-|-|-|
| Qwen2.5-Coder-32B + VeruSyn 資料 | K=100，不除錯 | 39% | 0.17 |
| Claude Sonnet 4.5 | K=100，不除錯 | 46% | 8.04 |
| o4-mini | K=100，不除錯 | 15% | 3.39 |
| Qwen2.5-Coder-32B + VeruSyn 資料 | K=600（100 份＋最多 5 輪除錯，共 ≤600 份） | 49% | 0.61 |
| Claude Sonnet 4.5 | K=600（100 份＋最多 5 輪除錯，共 ≤600 份） | 54% | 39.24 |
| o4-mini | K=600（100 份＋最多 5 輪除錯，共 ≤600 份） | 24% | 16.93 |

![SeedScale：每題推論費（對數座標）與成功率。同一預算內，微調後的 Qwen 成功率低於 Claude Sonnet 4.5、高於 o4-mini，推論費比 Sonnet 4.5 低一到兩個數量級](imgs/seedscale_cost_accuracy.svg)

表中的 K=100 指每題抽 100 份候選、不做除錯，任一份通過驗證就算成功。K=600 先抽同樣的 100 份；若全部失敗，再做最多 5 輪除錯，每輪從上一輪錯誤報告最好的 10 份各產生 10 份修正，最多再多 500 份，所以每題候選合計上限是 600 份。560 題包含 44 題 AC 與 3 題 OS 任務，它們超過 Qwen2.5-Coder 的 context 上限，作者對所有模型一律記為 0 分，所以表中每個模型的成功率都把這 47 題算成失敗。在同一預算內比較才成立。K=100 時，Sonnet 4.5 多解 7 個百分點，每送入一題（不論成敗）多花約 USD 7.87；K=600 時多解 5 個百分點，每送入一題多花約 USD 38.63。作者在正文另做了一個誘人的比較：Qwen 加 5 輪除錯（49%，USD 0.61）比 Sonnet 4.5 不除錯（46%，USD 8.04）準確率更高，推論費約為十三分之一。但這兩列一列的候選上限是 600 份（含除錯產生的 500 份）、一列只用 100 份候選，模型與預算同時改變，這 3 個百分點無法歸給任何一方，更不能解讀成「微調模型比較強」。正確的讀法是：在同一預算下，微調模型用不到 1/40 的推論費達到 Sonnet 85%–91% 的成功率。

便宜的推論費背後，是轉移到前期的訓練成本。SeedScale 的微調在 32 張 H200 上進行，Part 1 約 48 小時、Part 2 約 2 小時；若假設全程占滿，約 1,600 GPU-hours，這是我們按配置推算的上限，不是論文實測的使用率，論文也沒有換算成美元。表中的每題推論費是作者依當時 Token 單價估算，不含訓練與伺服器閒置。強化學習更貴：Verifier-Grounded Agentic RL 的 35B 主實驗使用 4 個節點共 32 張 A100-80GB，作者估計全部工作的總計算量約 30,000 A100-hours。

| 成本項目 | 有報告的例子 | 沒報告的部分 |
|-|-|-|
| 微調 | SeedScale：32×H200，約 48+2 小時 | 美元、實際使用率 |
| 強化學習 | VGRL：總計約 30,000 A100-hours | 每題推論費 |
| 資料生成 | dafny-annotator：USD 10 → 699 個可編譯程式（46 個完全驗證） | 完整生成的 Token 數 |
| 整個研究 | Bursuc 等：OpenRouter 約 USD 25,000 | 每題分攤（含失敗實驗，不能除以題數） |

訓練訊號本身也可能被模型鑽漏洞。如果獎勵只看 verifier 是否通過，模型可以學會提出只約束索引範圍的弱規格，讓「永遠回傳 0」也能拿分。各篇的對策不同：PSV 的 proposer 依 solver 的成功率挑選難度適中的新題，作者報告 pass@1 最多提升 9.6 倍；VGRL 依事先固定的義務類別給未完成候選部分分數；Re:Form 則在生成規格時用邏輯蘊涵比較候選與參考規格的強弱。三者都把「規格是否夠強」交給參考規格或分類規則，下一節要處理的正是這個前提。

## 「驗證通過」之後還要回答的三個問題

前面所有方法都在提高 verifier 的接受率。但驗收時其實要回答三個彼此獨立的問題：verifier 接受了嗎？證明真的依賴預定的契約嗎？契約真的描述了需求嗎？以 lower bound 為例，第三個問題是：對 `[1, 4, 4, 9]` 搜尋 `4`，規格是否接受 `1`、拒絕 `2`？雖然索引 2 的元素也是 4，但它不是第一個。

實證顯示這三關之間落差很大：

![三份研究中 verifier 接受率與三種不同後續檢查的結果：Verified but Vacuous 在 LCB v6 上的語法綁定檢查、VerifyThisBench 中 GPT-5.4-mini 輸出的選擇性人工稽核、AlgoVeri 中 Gemini-3 Flash（Dafny）的語意檢查](imgs/verified_vs_meaningful.svg)

- Verified but Vacuous 以 Claude Opus 4.7 重跑一條以 Dafny 作中介表示、目標是 Python 題目的流程：LCB v6 中 9,731 份通過驗證的輸出，寫了任何 `ensures` 的只有 1,058 份（10.87%）；論文表 3 列的 10.61% 是 1,032/9,731，分子只計其中後續成功編譯並進入測試的 1,032 份，分母仍是全部 9,731 份。以全部 9,731 份為分母，通過 ensures-binding 檢查的只有 2.3%。這項檢查是語法層級的 AST 走訪，只確認後置條件引用了規格檔定義的 predicate 或函式；它可能錯殺內容充實的 inline 後置條件，也可能放過引用了恆真 predicate 的證明。
- VerifyThisBench 的 154 題跨 7 種工具共 1,078 個配對：GPT-5.4-mini 有 370 個（34.32%）通過工具檢查，經人工確認符合題意的只有 8 個（0.74%）。GPT-5.4 的工具接受數較少（213），人工確認數卻較多（21）。這裡的人工稽核是選擇性的：作者先用規格測試與 GPT-5.4 judge 分流，兩者都判為不符的輸出直接剔除、不經人工檢查；其餘輸出由兩位標註者判定是否符合題意，判為不符的也算已審。作者再用 Sonnet 4.6 交叉判讀全部通過驗證的輸出，並追加一輪人工稽核，多確認 6 份。所以 0.74% 是人工確認的成功比例，不是逐份普查；被兩項自動檢查同時剔除的輸出沒有逐一由人判定。
- AlgoVeri 加上語意檢查後，Gemini-3 Flash 的 Dafny 通過率從 55.84% 降到 40.26%，GPT-5 mini 的 Dafny 通過率從 41.56% 降到 30.47%。作者把落差歸因於兩種模式：用 `assume` 加上矛盾條件或 `sorry` 繞過驗證，以及寫出比題目要求更簡單的演算法。

圖中三組數字的分母與檢查方式都不同，不能互相比較高低：第一組是語法上的規格綁定，第二組是經選擇性人工稽核確認的數量，第三組是作者的語意檢查。它們共同說明的是，verifier 接受之後，每一種後續檢查都會再篩掉一大部分輸出。但這三種檢查都沒有逐份判定輸出是否滿足需求，語法綁定與部分人工確認也不能代替對需求本身的審查。

規格等價檢查也不是萬靈丹。CLEVER 要求模型寫的規格與人寫規格證明等價，再證明實作正確；原始論文中四個 few-shot 模型的端到端成功率都在 0%–0.621%。isomorphism2026 用 coding agent 重新評估 CLEVER，這是換了 agent 與時限的獨立再評估，不是原始 600 秒設定的重現：每個系統依參考規格為每題嘗試一次實作與證明，另計 Simple、Guided 任一路徑獲接受的規格，兩階段都成功才計入；證明階段的時限依堆疊而不同。在每次證明 1 小時的時限下，Codex CLI + GPT-5.4 在全部 161 題中被接受 56 題，Claude Code + Opus 4.6 被接受 55 題，後者在參考資料經審查的 78 題子集中也是 55 題（70.5%）。OpenHands + Kimi K2.5 在本地叢集上推論較慢，證明時限放寬為 4 小時，全部 161 題中被接受 35 題；時限不同，所以這個數字只能單獨看，不能和前兩者排名。這份稽核也指出，若兩個規格都沒有任何可滿足的實作，它們的等價性也能成立；換句話說，等價檢查無法發現兩邊一起錯。

要讓規格有機會被判錯，最直接的方法是用正例與反例去測它。以 lower bound 為例，可以把 `([1, 4, 4, 9], 4, 1)` 當正例，要求同一輸入回傳 `2` 或 `3` 時被規格拒絕。現有工具各自實作了這個想法：

| 檢查方式 | 代表工作 | 檢查的是什麼 |
|-|-|-|
| 後置條件對正例與 mutant 的反應 | nl2postcond | 正確程式的輸出要被接受，已知有行為差異的 mutant 要被拒絕 |
| 改程式後重驗 | MutDafny | 程式被注入錯誤後仍通過驗證，代表規格可能有缺口；作者在 794 個真實 Dafny 程式上執行，人工分析部分未被偵測的 mutant 後找到 5 個弱規格 |
| 把規格轉成可執行檢查 | VeriContest Post2Exe、Verus-SpecGym | 用官方測資與 Codeforces hack 測資檢驗規格；Verus-SpecGym 上最強模型解 77.8% |
| 為正負例建證明 | COINS（specpower2026） | 在可信測例上實例化規格，產生具體證明義務 |
| 從規格重建行為 | Clover | 只看規格能否重寫出相同行為；對正確實例的接受率最高 87%，對對抗性錯誤實例零誤收 |
| 雙代理交叉比對 | notagreement2026、AutoSpec | 兩個代理獨立抽取規則再比對；同模型對照組的一致率只有 59.3% |

這些檢查只涵蓋已經寫進去的測例或關係。lower bound 的空陣列、全部重複值、門檻比所有元素都大等情況，若沒有放進測例，仍然可能漏掉。notagreement2026 還記錄了一個典型的漏洞：較弱的實作代理直接呼叫規格代理寫好的 predicate，形式上完全符合，卻失去了獨立抽取的意義。

## 從單一函式走到整個專案

單一函式的表現無法直接推到多函式程式。DafnyComp 從 300 個合成的多函式 Dafny 程式中拿掉契約，要求模型重建。Claude 3.5 Sonnet 的語法正確率在 @1 時已達 90.67%，驗證通過率卻只有 3.67%，取樣 8 次也只到 7.00%；Claude 4 Sonnet 的 @1 驗證率是 2.33%。原因可以用 lower bound 想像：如果它先呼叫一個負責排序的 helper，再把結果交給 lower bound，就必須證明 lower bound 的前置條件 `requires is_sorted(s)` 成立。即使 helper 真的排好了，呼叫端也只能從 helper 的 `ensures` 得知這件事；若契約漏寫「回傳的陣列已排序」，呼叫端就證不出這條前置條件。

從自然語言出發更難，因為規格本身也要生成。VeriContest 的 1,006 題 LeetCode 與 Codeforces 題目把流程拆開評：GPT-5.5 從題意寫程式（只跑測試）達 97.51%，從題意寫規格 57.16%，給定參考規格與程式補證明 13.82%；這三項是各自獨立的設定。只給題意、要模型自己寫出規格、程式與證明的端到端設定，GPT-5.5 只有 6.76%。VERINA 也呈現同樣的斷層：最好的 o3 寫出正確程式 72.6%，單次證明成功率只有 4.9%。端到端要求同一題的規格、程式與證明三項檢查全部通過，任一項失敗整題就算失敗。這個斷層在較早的研究中已經出現。Misu 等人讓 GPT-4 從 MBPP 描述同時寫出 Dafny 方法與契約，178 題中 5 次嘗試內可驗證 114 題（64.04%）；但作者也提醒，沒有後置條件的方法對預期行為毫無約束，驗證成功不代表規格寫對了：在不給上下文的提示下，GPT-4 通過驗證的 104 個方法中，只有 56 個帶有後置條件。這類方法仍可能因為陣列越界等其他驗證義務而失敗，但即使通過，也沒有證明任何預期行為。FVAPPS 把 APPS 的單元測試改寫成 Lean 定理，共 4,715 個樣本；在隨機抽取 100 個樣本的 406 個定理上，Sonnet 證明 30%、Gemini 18%。mainstream2025 在 HumanEval 的 Dafny、Nagini、Verus 移植版上也觀察到，Dafny 的合成表現高於另外兩者。

| 證據層級 | 例子 | 代表數字 | 不能拿來比的原因 |
|-|-|-|-|
| 固定規格、單一函式 | Bursuc 等（Dafny 2,161 題） | 前三名模型 66.1%–67.5%（一次生成加四輪回饋）；所有受測模型中至少一個成功的題目占 82.2% | Verus、Lean 題組的同類比例為 44.2%、26.8%，語言之間題目也不同 |
| Proof-only、系統程式 | VeruSAGE-Bench（849 題） | Opus 4.5 94%（自主模式） | 題目給了輔助引理的簽章。只看原證明使用輔助引理的 460 題，保留簽章時通過率為 92%，移除後為 87%。移除後平均每題 USD 52、30.8 分鐘。 |
| 多函式契約 | DafnyComp（300 題） | 最多 7.00% | 要補契約而不是補證明 |
| 自然語言到驗證 | VeriContest（1,006 題） | 端到端 6.76% | 規格也要自己寫 |
| 整個 repository | Vero（43 個 Lean 專案） | 最多完整解出 24 個 | 一個專案有數十到數百條規格 |

到了專案層級，成本的長尾比平均值更重要。VeruSAGE-Bench 移除輔助引理簽章的 460 題中，Claude Opus 4.5 平均每題 USD 52、30.8 分鐘，而作者記錄有一題花了超過 USD 500 後失敗，最後只回覆「SMT solver 無法連接這些事實」。Vero 讓 agent 在 90 分鐘內處理整個 Lean 專案，GPT-5.5（xhigh）在同時寫程式與證明的模式下完整解出 43 個專案中的 24 個（一個專案的所有規格都通過才算），總支出 USD 2,786，平均每個完整解出的專案 USD 116。344 次執行中只有 156 次有實測 telemetry，其餘按中位數單價乘以時間估算，估算部分占各設定總支出的 39%–70%。VeriSoftBench 的 500 個 Lean 專案證明義務也顯示，即使只給參考證明依賴的精選上下文，最好的 Gemini-3-Pro 也只解 41.0%；給整個 repository 時降到 34.8%。

大型實務案例把生成器當成持續工作的一部分，而不是一次性的解題機器。KVerus 在 Asterinas 作業系統的 CortenMM 記憶體管理模組中，產生通過驗證的證明修補，新證明 23 個函式、新增 6 個可重用引理，占該模組證明程式碼的 21.0%，並由開發者審查後併入上游。IDS 在 Rocq 中讓實作與證明一起演進，7 份分散式系統規格全部完成，表中合計 48 小時、USD 744；Codex 與 Claude Code 兩個基線各只完成 2 份，分別花了 67 小時、USD 880 與 56 小時、USD 885。CompCert4Lean 由一位專家指揮多個代理，花約六週把 CompCert 3.17 的編譯器核心從 Rocq 移植到 Lean，累計約 835 億 Token，但部分工作階段的用量計數缺漏，實際帳單未報告。CertiCoq 的 ANF 證明由 Claude Code 在五天、90.2 小時的牆鐘時間內完成。這些案例的規格與證明策略都已存在，展示的是「專家指揮下的大規模證明工程」，不是無人監督的 vericoding。

證明也會隨程式變動而失效。RefactorProof 對 VERINA 的實作做保持行為的重構，規格與證明一字不改，結果參考證明在結構性重構後的存活率只有 4.3%，專門證明器的證明是 13.3%–26.8%。換句話說，把 lower bound 的掃描抽成 helper，原本綁著程式結構的 tactic 多半會失效。Cedar 的人工形式驗證經驗也記錄了同類問題：工具鏈更新或程式修改都可能讓證明失敗，部署曾因此延遲最多 14 天；團隊在 CI 中監測 SMT 證明的脆弱程度，最多時有 41 個 verification condition 被標為脆弱。

最後一個問題是：被證明的程式，是不是實際部署的程式。若 lower bound 是用 Lean 中的無界整數證明的，服務實際執行的卻是用固定寬度 `usize` 的 Rust 版本，就需要額外的等價檢查。VERT 用 Wasm 編譯的原程式當參考，以 property-based testing、有界 model checking 與完整等價驗證分層檢查 LLM 轉譯出的 Rust。Diffo 調查 279 個將軟體形式化的公開 Lean 專案，只有 20 個（7.2%）會在相同輸入上同時執行原程式與可執行模型；它在 34 個公開 Lean 模型中找到 19 個 repository 共 148 個錯誤。SWE-Proof 在 SWE-bench Verified 全部 500 題上測 Claude Opus 4.8。主表的第 0 列是基線：不給 verifier，只看 patch 是否通過測試，解決率 85.0%。以 Nagini 為驗證工具時，能把差異歸給驗證的只有成對設定。同樣給 verifier、由 agent 自行寫規格，只看測試是 85.6%；再要求實作通過驗證、由 judge 確認 patch 與已驗證實作一致，則是 84.0%。同樣給定策展規格時，兩者是 96.2% 與 95.0%。兩對之中，加嚴驗證都沒有提高解決率。給定規格的兩列比自寫規格的兩列高 10.6 與 11.0 個百分點，但這份規格本身已透露要修改的位置。給修改位置的兩列不能這樣讀：不給 verifier 的 88.2% 與給 verifier 並要求驗證的 92.0% 同時差了兩個因素，這 3.8 個百分點不能只歸給驗證。驗證也要花時間：整個實驗合計，agent 在 verifier 裡花了 896 小時，占 5,937 小時 episode 牆鐘時間的 15%；Nagini 各設定的比例在 12%–41% 之間。

## 哪些成績可以直接比較

[benchmarks.json](./benchmarks.json) 把題組、版本、切分、預算設定、指標與檢查方式都相同的成績放在同一組，組內名次等於 1 加上分數嚴格更高的列數，只有一列的協定不排名。協定相同不等於算力相同：ExVerus 一組的三種方法共用溫度與修補輪數上限，但 ExVerus 每步另取 5 個回應，所以該組名次只在論文協定內成立。以下是幾組同協定的結果，以及截至 2026-12-18 在該協定下的最佳觀察值；全部是作者自報；在本次納入的文獻中，這些協定都沒有被獨立重現。

| 協定 | 組內比較 | 截至 2026-12-18 的最佳觀察值 |
|-|-|-|
| P³ 表 3，Lean4Commit0，Claude Opus 4.7，每題一次 | PLAIN 13.9、SEQ 17.6、PLAN-SEQ 13.9、P3 22.2 | P3 22.2% |
| SeedScale，560 題，K=100 不除錯 | Sonnet 4.5 46%、VeruSyn-Qwen 39%、o4-mini 15% | Sonnet 4.5 46% |
| VeruSAGE-Bench 一般題，自主模式 | Opus 4.5 94%、Sonnet 4.5 81%、Sonnet 4 64%、GPT-5 50%、o4-mini 17%（o4-mini 用 Codex CLI，其他四款用 Copilot CLI，由 agent 自行決定何時停止；排名反映模型與 agent 的組合） | Opus 4.5 搭配 Copilot CLI 94% |
| VeriContest 端到端 pass@1 | GPT-5.5 6.76%、Gemini 3.1 Pro 3.68%、Opus 4.7 3.58%、Sonnet 4.6 3.48% | GPT-5.5 6.76% |
| Vero，code+proof，90 分鐘 | GPT-5.5 xhigh 24、Opus 4.8 9、Sonnet 5 6、GPT-5.5 medium 3（完整解出的專案數，即所有規格都通過） | GPT-5.5 xhigh 24/43 |
| VerusBench 146 題，DeepSeek-V3.1，最多 10 輪修補 | ExVerus 71.9、迭代修正 60.3、AutoVerus 重跑 24.7（協定內名次 1、2、3；ExVerus 每步另取 5 個回應，每題 LLM 呼叫次數未對齊，不是等算力排名） | ExVerus 71.9% |

有些比較看起來誘人，但不成立。Verina 這個題組在本文出現了四次：P³ 的 Claude Opus 4.7 是 74.6%，WybeCoder 是 74%，Goedel-Code-Prover 的 pass@32 是 68.8%，Bursuc 等人的 Dafny 版 Verina 總成績前三名模型約 73%–76%。這四個數字分別是 Lean 的 code+proof（含語意判斷）、命令式 Velvet 轉寫且計入反證、固定實作只證明再取 32 次中任一成功，以及翻成 Dafny 的版本。題名相同，任務不同，所以不能說誰領先。AxDafny 在 DafnyBench 的 92.7% 與 DafnyBench 原論文 Claude 3 Opus 的 67.8% 也一樣：模型、嘗試次數與 Dafny 版本都不同，差距無法歸給方法。

## 依手上的工件選工作流

方法要依手上已經有什麼來選，而不是依排行榜。下表用 lower bound 例子說明四種起點：

| 手上有什麼 | 下一步 | 驗收時要回答的問題 |
|-|-|-|
| 已審查的規格，實作可以自由寫 | 固定契約，生成實作與證明，把 verifier 診斷送回去；若要求特定演算法，先規劃程式與證明的結構（P³ 型） | 對門檻 4 是否回傳第一個符合的位置？若明定二分搜尋，有什麼證據排除線性掃描？ |
| 程式與規格都已固定 | 只允許改證明；用診斷定位缺的 invariant 或 assertion，跨檔時先檢索既有引理（AutoVerus、KVerus 型） | 後綴事實補上了嗎？比對 AST 後，程式與規格真的沒被動過嗎？ |
| 只有自然語言或 issue | 先寫出合法輸入、正確與錯誤回傳值，讓候選規格接受正例、拒絕反例，凍結後再生成實作與證明 | 「找到位置」容許回傳 2 嗎？找不到完全相等的值時，該回傳 3 還是 4？ |
| 驗證後還要編譯、轉譯或整合 | 固定工具版本重驗，對部署版本做差分測試，程式變動後重新驗證 | 證明用無界整數、程式用 `usize` 時，哪些輸入轉換與邊界有被檢查？ |

一個實際的選擇是：證明要交給商用大模型，還是自行微調較小的模型。以 SeedScale 的數字估算，在 K=100（每題抽 100 份候選）、不除錯的設定下，每送入一題 Verus 系統證明（無論最後是否證出），Sonnet 4.5 的推論費約 USD 8.04、微調 Qwen 約 USD 0.17，成功率 46% 對 39%；這兩個成功率都把超過 Qwen context 上限的 47 題記為失敗。兩個模型各嘗試同一批 N 題，無論成功與否，微調 Qwen 的推論費估計少約 USD 7.87 × N；例如同樣送入 100 題，推論費約差 USD 787，但按這些成功率，Sonnet 4.5 約解出 46 題，微調 Qwen 約解出 39 題。這筆節省能否抵過前期 32 張 H200 約 50 小時的微調，還取決於三個論文沒有給的數字：訓練的美元成本、微調模型會用多久，以及沒解出的題目後續要花多少處理（K=100 下微調 Qwen 有 61% 沒解出，Sonnet 4.5 是 54%）。因此只能給條件式建議：題目量少、或專案與 SeedScale 涵蓋的 Verus 系統程式差異大時，先用商用模型；同一大型專案要持續證明大量義務、又能接受 46% 對 39% 的落差時，值得先在自己的題目上實測微調的總成本。商用模型降價或成功率差距擴大，都會讓判斷偏回商用模型。實際的損益平衡點仍是未知數。

## 🧪 Critical Assessment

### Baseline 與預算：同名題組下的比較大多不公平

本文最強的反例是：在本次納入的 60 篇中，截至 2026-12-18 沒有任何一個題組在相同預算下並排比較了回饋修補、規劃、微調與規格稽核這四類方法。P³ 只比自己的消融，ExVerus 只比 AutoVerus 與單純迭代修正，SeedScale 比較訓練資料、模型與候選預算。Verina 一個題名就對應至少四種任務設定（Lean code+proof、Velvet 轉寫計入反證、proof-only pass@32、Dafny 翻譯版）。實務上的後果是：工程師無法從文獻判斷「先規劃」與「先微調」哪個對自己的專案更划算，只能在自己的任務上小規模實測。

### Dataset 與 metric：通過率混合了能力、預算與防作弊規則

多數數字是「每題允許多少次」與「怎麼算成功」的函數。AxDafny 的 56.4% 對 11.6% 同時改變了方法與嘗試次數（20 次對 1 次）；SeedScale 作者自己的「49% 對 46%、推論費約十三分之一」混用了上限 600 份（含除錯）與 100 份候選；WybeCoder 把反證算進 solve rate。題組多來自 LeetCode、Codeforces、HumanEval、APPS 等公開資料，即使排除了直接重複，也不能排除預訓練看過題解。2026 年的論文用的 GPT-5.x、Claude Opus 4.x 等模型名稱代表特定快照，日後很難重現。

### Real-world relevance：驗證通過不等於需求被滿足

verifier 接受之後，三項不同的後續檢查都沒有替結果背書：Verified but Vacuous 的語法綁定檢查只有 2.3% 通過；VerifyThisBench 中，GPT-5.4-mini 經選擇性人工稽核確認符合題意的比例只有 0.74%，被兩項自動檢查同時判為不符的輸出未經人工判定；SWE-Proof 以 Nagini 驗證、由 agent 自行寫規格時，加上驗證條件的 84.0% 沒有高於同樣給 verifier 但只看測試的 85.6%。所以規格本身仍需要獨立審查。目前所有防線（AST 綁定、正負例、mutation、規格等價）都只能找出已知類型的弱規格，等價檢查甚至無法發現兩份同樣不可滿足的規格。若直接採用 vericoding 的產出，最大風險是規格沒說到的行為。例如需求若要求二分搜尋，lower bound 的輸入輸出契約管不到演算法，線性掃描一樣能通過驗證。

### Problem actually solved：成本資料稀少，且多為估算

60 篇來源中，只有 SeedScale 以成本為主題。Vero 的支出有 39%–70% 是估算，SeedScale 的每題費用依 Token 單價推算、不含訓練，Bursuc 等人的 USD 25,000 是整個研究的支出，CompCert4Lean 的 Token 計數不完整。大部分論文完全沒有報告 Token、牆鐘時間或 GPU 時數。本次納入的文獻中，沒有成績在原協定下被獨立重現；vacuous2026 為 LCB v6 加了介面包裝，屬於調整過的重跑。最接近的 isomorphism2026（換了 agent 與時限的 CLEVER 再評估）與 refactorproof2026（以重構測試證明穩定性）都發現了原始結果沒呈現的問題。因此本文的成本比較只在單篇論文內部成立，跨論文的成本排名應視為未知。

## 一分鐘版

- 規格已寫好、只需完成一個函式時，最好的模型在 Bursuc 等人的 2,161 道 Dafny 題上能完成約三分之二。每題允許一次生成加四輪錯誤回饋，總成績前三名的模型通過 66.1%–67.5%。
- 單一函式的表現無法直接推到多函式程式，但各題組任務不同，不能當成控制規模的實驗。例如 DafnyComp 重建多函式契約取樣 8 次最多 7.00%，Vero 的 43 個 Lean 專案在 90 分鐘內最多完整解出 24 個。
- 在各研究自己的對照中，讓程式與證明對齊、用反例診斷錯誤都觀察到改進，但本次納入的研究中，沒有一篇在相同預算下比較這些方法。例如 P³ 在 Lean4Commit0 上把 Claude Opus 4.7 從只規劃實作的 13.9% 提到 22.2%；ExVerus 在 146 題 VerusBench 上以 DeepSeek-V3.1 評測，修復率 71.9%，高於單純迭代修正的 60.3%，其成本表的每題平均為 USD 0.04，作者重跑的 AutoVerus 為 0.17。
- 微調能把推論費壓低一到兩個數量級，但成本會轉移到訓練。例如在每題抽 100 份候選、不除錯的條件下，SeedScale 估算微調 Qwen 每嘗試一題（不論成敗）約 USD 0.17、Sonnet 4.5 約 USD 8.04，成功率 39% 對 46%，但微調用了 32 張 H200 約 50 小時。
- 最大的限制是 verifier 只檢查寫下來的規格，而且各論文協定不同，跨論文的數字不能排名。例如 Verified but Vacuous 的 9,731 份 verifier 接受的輸出中，只有 10.87% 寫了 `ensures`，通過語法引用檢查的只有 2.3%。

## 🔗 Related notes

- [LLM-as-a-Verifier](../../mlops/LLMAsAVerifier/)：用 LLM 而非形式工具當 verifier 的對照
- [Variation in Verification](../VariationInVerification/)：生成式 verifier 的驗證動態
- [Reflexion](../Reflexion/)：以語言回饋反覆修正的通用框架
- [Self-Refine](../SelfRefine/)：模型自我回饋修正
- [Coding Agent 省 Token 調查](../../mlops/CodingAgentTokenEfficiency/)：coding agent 的 Token 成本
