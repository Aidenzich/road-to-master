# Vericoding: Getting LLMs to Write Provably Correct Programs from Formal Specifications
> **English** | [繁體中文](./README.zh-TW.md)

## 📇 Academic Context

> **Question**: Give a large language model a formal specification and ask it to produce both an implementation and a proof that the verifier accepts. As of December 2026, how far can this go, what does it cost, and can it fit into an ordinary software development workflow?
>
> **Answer**: Given a formal specification for a single function, the best models solved about two-thirds of the tasks in one Dafny benchmark. Bursuc et al. allowed one initial generation and four rounds of error feedback on each of 2,161 tasks. The three models that ranked highest overall passed 66.1%–67.5% of the Dafny tasks. Claude Sonnet 4 passed 64.6% and DeepSeek Chat V3.1 passed 36.2%. Scores can be higher when the implementation is supplied. Claude Opus 4.5 passed 94% of 849 proof-only Rust systems tasks in VeruSAGE-Bench. That figure says little about generating both the implementation and its proof. On DafnyComp, models reconstructing contracts across functions reached at most 7.00% with 8 samples. On VeriContest, end-to-end generation from a natural-language prompt reached 6.76% at pass@1. On Vero, the best agent fully solved 24 of 43 Lean projects with 90 minutes per project, at a total cost of USD 2,786 for that setting. The tasks differ across benchmarks, so these figures cannot isolate the effect of program size. Some Vero runs lacked usage measurements. Estimates account for 39%–70% of total spending across settings.
>
> **Main limitation**: The verifier only guarantees that the program meets the specification *as written*. Verified but Vacuous re-ran a pipeline that uses Dafny as an intermediate representation: of 9,731 verifier-accepted LiveCodeBench v6 outputs, only 1,058 (10.87%) contained any `ensures` at all, and only 2.3% passed the ensures-binding check. That check only asks whether a postcondition syntactically references a predicate or function defined in the spec file, so a substantive inline postcondition can also fail it; the 2.3% therefore measures a gap in specification binding, not a per-output judgment that the proof is meaningless. Papers differ in their tasks, attempt counts and anti-cheating rules, so cross-paper numbers cannot be ranked on a single leaderboard.
>
> **Reading paths**: For one worked example, read the lower bound walkthrough in "First Principles". To see how costs are compared, read the SeedScale example in "Training makes inference cheaper". To make a decision directly, skip to "Choosing a workflow by the artifacts you have".

| Field | Value |
|-|-|
| Title | Vericoding: How to generate verifiable programs from formal specifications, what it costs and when it is practical (December 2026) |
| Venue | unknown |
| Year | 2023–2026 |
| Authors | unknown |
| Official Code | unknown |
| Venue Kind | survey |

## 📚 Sources

The literature cutoff is 2026-12-18, and the searches and full-text retrieval were also done on 2026-12-18. The "Published" column below gives the date of the version selected for each source and is recorded separately from the retrieval date.

- **Search method**: The first round queried OpenAlex and Crossref with 16 search strings, such as `vericoding`, `verified code generation LLM`, `Verus LLM AutoVerus AlphaVerus SAFE VerusBench RagVerus proof`, and `vacuous specification cheating formal verification LLM`. The second round used the arXiv API sorted by submission date (newest first) to fill gaps, and used OpenAlex `cites:` to follow later citations of DafnyBench, AutoVerus, AlphaVerus, VERINA, CLEVER, Clover and VeruSAGE-Bench, up to 2026-12-16. Semantic Scholar and some Crossref queries hit HTTP 429, and DBLP returned no content. We supplemented those searches with OpenAlex and arXiv, but cannot confirm that they recovered every work the affected searches might have found.
- **Inclusion criteria**: (1) generating both a program and a proof from a formal specification; (2) adding proofs or annotations to existing programs, marked as proof-only in comparisons; (3) benchmarks for either of these task types; (4) research on the specification quality that vericoding pipelines depend on; (5) negative results, audits and reproductions; (6) cost and practice reports with measured results; (7) at most 5 background works. Pure mathematical theorem proving, program generation accepted only by tests, blog posts and leaderboards are not used as evidence.
- **Screening counts**: After merging arXiv versions, the two exploration lists contained about 100 distinct works; 63 full texts were retrieved and 60 were included. Each one's identity was checked against the title and authors on the first page of the PDF. 57 use the arXiv version and 3 use a venue or author PDF (Selene, Loopy, Cedar), whose full text was extracted locally with PDFKit.
- **Exclusions**: The ACM DL returned HTTP 403 for StarVerus, ACSLBench, the Asterinas Vostd specification-failure study and the OOPSLA 2025 study on the impact of formal verification; arXiv title searches returned zero results, HTTP 429, or a timeout after HTTP 429 (see the exclusion table below for each item), so all of these were excluded as "unavailable" and not used as evidence. Budgeted Vericoding, The Price of Proof and similar items only have Zenodo data or preregistrations, with no paper full text.
- **Coverage and limitations**: We reviewed 60 full texts, the upper end of the planned range. Important gaps remain. Only seedscale2026 focuses on cost. The other cost figures come from appendices. Among the included studies, we found no independent reproduction under the original protocol. The closest were isomorphism2026, which re-evaluated CLEVER with different coding agents and time limits, and refactorproof2026, which tested the stability of VERINA proofs under behavior-preserving refactoring. When rerunning the Dafny pipeline of Li et al., the authors of vacuous2026 added an interface wrapper for the 611 standard-input/output problems in LCB v6. They describe this as an adapted pipeline. We found no matching protocol for SPARK. Many 2026 sources are preprints or workshop papers and may change before final publication.

All comparison data is in [benchmarks.json](./benchmarks.json).

<details>
<summary>60 included sources (ID, title, venue, publication date, version, and retrieval status)</summary>

| ID | Title | Venue | Published | Version / URL | Retrieval status |
|-|-|-|-|-|-|
| bursuc2025-vericoding | A benchmark for vericoding: formally verified program synthesis | arXiv (presented at Dafny 2026 workshop) | 2025-09-26 | [2509.22908v1](https://arxiv.org/abs/2509.22908v1) | fetched (LaTeX) |
| algoveri2026 | AlgoVeri: An Aligned Benchmark for Verified Code Generation on Classic Algorithms | ICML 2026 | 2026-06-03 | [2602.09464v2](https://arxiv.org/abs/2602.09464v2) | fetched (LaTeX) |
| verifythisbench2025 | VerifyThisBench: Joint Evaluation of Code, Specifications, and Proofs | NeurIPS 2026 E&D | 2026-12-14 | [2505.19271v3](https://arxiv.org/abs/2505.19271v3) | fetched (LaTeX) |
| vericontest2026 | VeriContest: A Competitive-Programming Benchmark for Verifiable Code Generation | NeurIPS 2026 E&D | 2026-11-07 | [2605.08553v2](https://arxiv.org/abs/2605.08553v2) | fetched (LaTeX) |
| sweproof2026 | SWE-Proof: Can Language Models Resolve Real-World Issues with Machine-Checked Proofs? | arXiv (under review) | 2026-11-23 | [2609.21190v3](https://arxiv.org/abs/2609.21190v3) | fetched (LaTeX) |
| fvapps2025 | Proving the Coding Interview: A Benchmark for Formally Verified Code Generation | arXiv | 2025-02-08 | [2502.05714v1](https://arxiv.org/abs/2502.05714v1) | fetched (LaTeX) |
| clever2025 | CLEVER: A Curated Benchmark for Formally Verified Code Generation | NeurIPS 2025 D&B | 2025-10-23 | [2505.13938v4](https://arxiv.org/abs/2505.13938v4) | fetched (LaTeX) |
| verina2025 | VERINA: Benchmarking Verifiable Code Generation | ICLR 2026 | 2026-03-16 | [2505.23135v3](https://arxiv.org/abs/2505.23135v3) | fetched (LaTeX) |
| vero2026 | Vero: Can AI Agents Build Formally Verified Software Repositories? | NeurIPS 2026 E&D | 2026-12-11 | [2608.13522v2](https://arxiv.org/abs/2608.13522v2) | fetched (LaTeX) |
| clover2023 | Clover: Closed-Loop Verifiable Code Generation | SAIV 2024 | 2024-11-16 | [2310.17807v4](https://arxiv.org/abs/2310.17807v4) | fetched (LaTeX) |
| misu2024-dafny | Towards AI-Assisted Synthesis of Verified Dafny Methods | FSE 2024 | 2024-06-10 | [2402.00247v2](https://arxiv.org/abs/2402.00247v2) | fetched (LaTeX) |
| minicodeprops2024 | miniCodeProps: a Minimal Benchmark for Proving Code Properties | arXiv | 2024-10-10 | [2406.11915v2](https://arxiv.org/abs/2406.11915v2) | fetched (LaTeX) |
| dafnycomp2025 | Local Success Does Not Compose: Benchmarking LLMs for Compositional Formal Verification | ICLR 2026 | 2025-09-27 | [2509.23061v1](https://arxiv.org/abs/2509.23061v1) | fetched (LaTeX) |
| mainstream2025 | Can LLMs Enable Verification in Mainstream Programming? | arXiv | 2025-03-18 | [2503.14183v1](https://arxiv.org/abs/2503.14183v1) | fetched (LaTeX) |
| dafnybench2024 | DafnyBench: A Benchmark for Formal Software Verification | TMLR 2025 | 2024-06-12 | [2406.08467v1](https://arxiv.org/abs/2406.08467v1) | fetched (LaTeX) |
| laurel2024 | Laurel: Unblocking Automated Verification with Large Language Models | OOPSLA 2025 | 2025-03-03 | [2405.16792v2](https://arxiv.org/abs/2405.16792v2) | fetched (LaTeX) |
| dafnyannotator2024 | dafny-annotator: AI-Assisted Verification of Dafny Programs | arXiv | 2024-11-05 | [2411.15143v1](https://arxiv.org/abs/2411.15143v1) | fetched (LaTeX) |
| dafnypro2026 | DafnyPro: LLM-Assisted Automated Verification for Dafny Programs | arXiv (Dafny 2026 workshop) | 2026-01-08 | [2601.05385v1](https://arxiv.org/abs/2601.05385v1) | fetched (LaTeX) |
| axdafny2026 | AxDafny: Agentic Verified Code Generation in Dafny | ICML 2026 AI for Math Workshop | 2026-06-30 | [2606.32007v1](https://arxiv.org/abs/2606.32007v1) | fetched (LaTeX) |
| daisy2025 | DAISY: Fault-Guided Assertion Inference for Dafny | arXiv | 2026-11-11 | [2511.00125v2](https://arxiv.org/abs/2511.00125v2) | fetched (LaTeX) |
| autoverus2024 | AutoVerus: Automated Proof Generation for Rust Code | OOPSLA 2025 | 2025-08-22 | [2409.13082v3](https://arxiv.org/abs/2409.13082v3) | fetched (LaTeX) |
| safe2024 | Automated Proof Generation for Rust Code via Self-Evolution | ICLR 2025 | 2026-02-14 | [2410.15756v3](https://arxiv.org/abs/2410.15756v3) | fetched (LaTeX) |
| alphaverus2024 | AlphaVerus: Bootstrapping Formally Verified Code Generation through Self-Improving Translation and Treefinement | ICML 2025 | 2024-12-09 | [2412.06176v1](https://arxiv.org/abs/2412.06176v1) | fetched (LaTeX) |
| rvbench2025 | Towards Repository-Level Program Verification with Large Language Models | LMPL 2025 | 2025-08-31 | [2509.25197v1](https://arxiv.org/abs/2509.25197v1) | fetched (LaTeX) |
| veristruct2025 | VeriStruct: AI-assisted Automated Verification of Data-Structure Modules in Verus | TACAS 2026 | 2026-03-03 | [2510.25015v4](https://arxiv.org/abs/2510.25015v4) | fetched (LaTeX) |
| verusage2025 | VeruSAGE-Bench: A Benchmark Suite for Rust System Verification | NeurIPS 2026 E&D | 2026-11-14 | [2512.18436v3](https://arxiv.org/abs/2512.18436v3) | fetched (LaTeX) |
| seedscale2026 | Reducing the Costs of Proof Synthesis on Rust Systems by Scaling Up a Seed Training Set | arXiv | 2026-05-09 | [2602.04910v3](https://arxiv.org/abs/2602.04910v3) | fetched (LaTeX) |
| exverus2026 | ExVerus: Verus Proof Repair via Counterexample Reasoning | arXiv | 2026-03-30 | [2603.25810v2](https://arxiv.org/abs/2603.25810v2) | fetched (LaTeX) |
| kverus2026 | KVerus: Scalable and Resilient Formal Verification Proof Generation for Rust Repositories | ASE 2026 | 2026-08-02 | [2605.03822v2](https://arxiv.org/abs/2605.03822v2) | fetched (LaTeX) |
| psv2025 | Propose, Solve, Verify: Self-Play Through Formal Verification | arXiv (under review) | 2025-12-20 | [2512.18160v1](https://arxiv.org/abs/2512.18160v1) | fetched (LaTeX) |
| vgrl2026 | Verifier-Grounded Agentic RL for Provably Correct Code | arXiv (under review) | 2026-10-13 | [2610.19298v1](https://arxiv.org/abs/2610.19298v1) | fetched (LaTeX) |
| reform2025 | Re:Form -- Reducing Human Annotations in Scalable Formal Software Verification | TMLR 2026 | 2026-07-03 | [2507.16331v4](https://arxiv.org/abs/2507.16331v4) | fetched (LaTeX) |
| goedelcode2026 | Goedel-Code-Prover: Hierarchical Proof Search for Open State-of-the-Art Code Verification | COLM 2026 | 2026-08-10 | [2603.19329v3](https://arxiv.org/abs/2603.19329v3) | fetched (LaTeX) |
| p3-2026 | P³: Joint Program-and-Proof Planning for Verified Code Generation | arXiv | 2026-08-10 | [2608.09277v1](https://arxiv.org/abs/2608.09277v1) | fetched (LaTeX) |
| wybecoder2026 | WybeCoder: Verified Imperative Code Generation | arXiv | 2026-04-14 | [2603.29088v2](https://arxiv.org/abs/2603.29088v2) | fetched (LaTeX) |
| verisoftbench2026 | VeriSoftBench: Repository-Scale Formal Verification Benchmarks for Lean | COLM 2026 | 2026-09-22 | [2602.18307v2](https://arxiv.org/abs/2602.18307v2) | fetched (LaTeX) |
| ntpvc2026 | Neural Theorem Proving for Verification Conditions: A Real-World Benchmark | ICLR 2026 | 2026-01-28 | [2601.18944v2](https://arxiv.org/abs/2601.18944v2) | fetched (LaTeX) |
| scalinglean2026 | Scaling Lean Theorem Proving for Real-World Code Verification | arXiv | 2026-10-28 | [2610.38174v1](https://arxiv.org/abs/2610.38174v1) | fetched (LaTeX) |
| fstar2024 | Towards Neural Synthesis for SMT-Assisted Proof-Oriented Programming | arXiv | 2024-09-04 | [2405.01787v3](https://arxiv.org/abs/2405.01787v3) | fetched (LaTeX) |
| rango2024 | Rango: Adaptive Retrieval-Augmented Proving for Automated Software Verification | ICSE 2025 | 2025-01-28 | [2412.14063v3](https://arxiv.org/abs/2412.14063v3) | fetched (LaTeX) |
| selene2024 | Selene: Pioneering Automated Proof in Software Verification | ACL 2024 | 2024-08-11 | [ACL Anthology PDF](https://aclanthology.org/2024.acl-long.98.pdf) | fetched (venue PDF, PDFKit text) |
| baldur2023 | Baldur: Whole-Proof Generation and Repair with Large Language Models | ESEC/FSE 2023 | 2023-03-16 | [2303.04910v2](https://arxiv.org/abs/2303.04910v2) | fetched (LaTeX) |
| ids2026 | Inductive Deductive Synthesis: Co-Evolving Code-and-Proof Generation | NeurIPS 2026 | 2026-11-29 | [2605.23109v2](https://arxiv.org/abs/2605.23109v2) | fetched (LaTeX) |
| compcert4lean2026 | CompCert4Lean: Porting a Verified C Compiler to Lean in Six Weeks with LLM Agents | arXiv | 2026-11-16 | [2611.21084v1](https://arxiv.org/abs/2611.21084v1) | fetched (LaTeX) |
| vcompiler2026 | Machine-Generated, Machine-Checked Proofs for a Verified Compiler (Experience Report) | arXiv | 2026-02-23 | [2602.20082v1](https://arxiv.org/abs/2602.20082v1) | fetched (LaTeX) |
| codeagents2026 | Harnessing Code Agents for Automatic Software Verification | arXiv | 2026-07-07 | [2607.06341v1](https://arxiv.org/abs/2607.06341v1) | fetched (LaTeX) |
| isomorphism2026 | Isomorphism Is Not Enough: An Agentic Audit of Verified Code Generation | arXiv | 2026-10-30 | [2605.23772v2](https://arxiv.org/abs/2605.23772v2) | fetched (LaTeX) |
| refactorproof2026 | How Stable Are LLM-Generated Proofs Under Program Refactoring? | NeurIPS 2026 AI for Verifiable Coding Workshop | 2026-10-26 | [2610.36328v1](https://arxiv.org/abs/2610.36328v1) | fetched (LaTeX) |
| vacuous2026 | Verified but Vacuous: Three Failure Surfaces of LLM-Driven Verified Code Generation | arXiv | 2026-11-03 | [2611.05590v1](https://arxiv.org/abs/2611.05590v1) | fetched (LaTeX) |
| diffo2026 | Diffo: Differential Auditing of Formalizations of Code | arXiv | 2026-12-09 | [2612.15219v1](https://arxiv.org/abs/2612.15219v1) | fetched (LaTeX) |
| notagreement2026 | When Verification Is Not Agreement: Cross-Agent LLM-to-Dafny Formalization | NeurIPS 2026 AI for Verifiable Coding Workshop | 2026-11-04 | [2611.07073v1](https://arxiv.org/abs/2611.07073v1) | fetched (LaTeX) |
| nl2postcond2023 | Can Large Language Models Transform Natural Language Intent into Formal Method Postconditions? | FSE 2024 | 2024-04-15 | [2310.01831v2](https://arxiv.org/abs/2310.01831v2) | fetched (LaTeX) |
| mutdafny2025 | MutDafny: A Mutation-Based Approach to Assess Dafny Specifications | arXiv | 2026-04-12 | [2511.15403v2](https://arxiv.org/abs/2511.15403v2) | fetched (LaTeX) |
| specpower2026 | How Powerful are LLMs in Generating Formal Program Specifications? | ICML 2026 | 2026-12-15 | [2608.13077v3](https://arxiv.org/abs/2608.13077v3) | fetched (LaTeX) |
| autospec2024 | Enchanting Program Specification Synthesis by Large Language Models using Static Analysis and Program Verification | CAV 2024 | 2024-04-02 | [2404.00762v2](https://arxiv.org/abs/2404.00762v2) | fetched (LaTeX) |
| verusspecgym2026 | Verus-SpecGym: An Agentic Environment for Evaluating Specification Autoformalization | arXiv | 2026-05-26 | [2605.26457v1](https://arxiv.org/abs/2605.26457v1) | fetched (LaTeX) |
| loopy2024 | Leveraging LLMs for Program Verification | FMCAD 2024 | 2024-09-23 | [author PDF](https://adharshkamath.github.io/papers/loopy_fmcad24.pdf) | fetched (venue PDF, PDFKit text) |
| vert2024 | VERT: Verified Equivalent Rust Transpilation with Large Language Models as Few-Shot Learners | arXiv | 2024-05-25 | [2404.18852v2](https://arxiv.org/abs/2404.18852v2) | fetched (LaTeX) |
| verus2023 | Verus: Verifying Rust Programs using Linear Ghost Types | OOPSLA 2023 | 2023-03-11 | [2303.05491v2](https://arxiv.org/abs/2303.05491v2) | fetched (LaTeX) |
| cedar2025 | Formally Verified Cloud-Scale Authorization | ICSE 2025 | 2025-04-26 | [Amazon Science author manuscript](https://cdn.amazon.science/bb/40/22ac44f84f6d8eb625ac9666a00f/formally-verified-cloud-scale-authorization.pdf) | fetched (author PDF, PDFKit text) |

</details>

<details>
<summary>Excluded candidate sources and their retrieval status (not used as evidence)</summary>

| Candidate | Retrieval status | Reason for exclusion |
|-|-|-|
| StarVerus (KDD 2026, doi:10.1145/3770855.3818485) | excluded-blocked: ACM DL HTTP 403, arXiv title search HTTP 429 | Full text unavailable |
| ACSLBench (doi:10.1145/3832783.3834628) | excluded-blocked: ACM DL HTTP 403, arXiv title search HTTP 429 | Full text unavailable |
| Beyond Benchmarks: Asterinas Vostd specification failures (doi:10.1145/3832783.3834504) | excluded-blocked: ACM DL HTTP 403, arXiv title search timed out after HTTP 429 | Full text unavailable |
| On the Impact of Formal Verification on Software Development (doi:10.1145/3763181) | excluded-blocked: ACM DL HTTP 403, 0 arXiv results | Full text unavailable |
| VerusSeek (doi:10.1145/3832783.3834603) | excluded-blocked: citation record only, 0 arXiv results | No full text |
| Budgeted Vericoding, The Price of Proof, reasoning models game verifiers (Zenodo) | Data or preregistration only | No paper full text |
| From C to verifiable Rust (ScienceDirect) | excluded-blocked: HTTP 403, 0 arXiv results | Full text unavailable |
| Towards Vericoding: Supply-Chain Attacks via Formal Provers (HAL) | Retrieved; a 48-page slide deck | Not a research paper; no experimental protocol |
| RagVerus (arXiv 2502.05344v1) | Retrieved | Earlier version of the same research line as RVBench |
| Vosti (arXiv 2609.38981v1) | Not included | Designed and verified by humans; no LLM generation |
| Verus SOSP 2024 (doi:10.1145/3694715.3695952) | Not included | Background already covered by the OOPSLA 2023 Verus paper |
| LiveFMBench, VeruSteer, Planning to Hammer, CoqPilot, Verified Code Transpilation with LLMs, ACSL annotation evaluation, SpecGen, SpecRL, AuXSpec, two single-author tree search / RL preprints, DafnyCert, VeriEquivBench, SpecBridge, A Tale of 1001 LoC, AutoSpec (Aeneas/Lean), Dafny as verification-aware IR, Isabelle systems proofs, SpecSyn, two loop invariant studies | Available on arXiv | Overlap with included technical branches or cover only specification generation; excluded on budget and relevance grounds |
| Manna–Waldinger, Houdini, Dafny LPAR, Code2Inv, Pei et al., Testing Dafny, Synquid | Pre-LLM era | Historical context only; background slots already used up |

</details>

## Introduction

Suppose you need to implement lower bound in a service: given an integer array sorted in non-decreasing order and a threshold, return the first position whose value is greater than or equal to the threshold. Unit tests can only check a few inputs; for example, searching `[1, 4, 4, 9]` for `4` should return `1`. Vericoding asks the model to deliver both an implementation and a proof, and a formal verifier then checks that the implementation satisfies the specification for *all* inputs that meet the precondition. Bursuc et al. define it as generating formally verified programs from formal specifications, and contrast it with vibe coding, which generates possibly buggy programs from natural language.

This matters because writing proofs by hand has always been extremely expensive. The IDS paper notes that mechanized formal verification of distributed systems typically takes experts months to years, and that the strongest coding agent at the time completed only 2 of 7 distributed key-value store specifications. If models can fill in proofs reliably, formal verification can spread from a handful of critical systems to ordinary libraries; if they cannot, models will only produce programs that "look proved".

Current approaches fall into five categories, covered in order below. The first feeds verifier error messages back to the model for repeated revision. The second, when the program is already fixed, has the model add only loop invariants, assertions or lemmas. The third first retrieves lemmas from the project, or first plans the structure of the program and proof before writing anything. The fourth turns verification results into training data or reinforcement learning rewards. The fifth checks whether the specification itself is too weak. The first four make the verifier accept candidates more often; the fifth answers "so what if it was accepted".

How success is measured also needs to be clear up front. The most common metric is the fraction of tasks, within a fixed number of attempts, that the verifier accepts and that pass the anti-cheating checks, e.g. pass@k, verify@k, Accuracy@K. In proof-only tasks the program and specification are given and only the proof is required; code+proof tasks also require writing the implementation. Scores from the two cannot be compared directly. Costs include per-task API fees, wall-clock time, token counts, number of verifier calls, and GPU training hours; any item a paper does not report is treated as unknown.

## First Principles

The AlgoVeri appendix gives Dafny, Verus and Lean versions of the same contract for finding a lower bound by linear search. The Dafny excerpt below omits the definition of `is_sorted` and the benchmark markers separating the specification from the proof. In the two quantified `ensures` clauses, `{:trigger s[i]}` tells the solver when to instantiate the universal statement. It looks for a matching term such as `s[i]`.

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

`requires` is a precondition the caller must guarantee, and `ensures` is a postcondition the function promises. The postconditions say that the returned `result` lies between 0 and the array length and splits the array into two parts: every value in the left part is less than the threshold, and every value in the right part is greater than or equal to it. Looking only at the final return value, the verifier cannot tell whether the elements the loop skipped over were all checked, so the program must carry loop invariants: facts that hold at the start of every iteration and are preserved by every iteration.

Plugging in `[1, 4, 4, 9]` with threshold `4` shows how these three invariants shrink the unknown interval step by step until it is empty:

| Point in time | `result` | `high` | Indices whose values are known to be less than 4 | Indices whose values are known to be greater than or equal to 4 | Next step |
|-|-|-|-|-|-|
| Loop entry | 0 | 4 | None | None | Read `s[0] = 1` |
| After iteration 1 | 1 | 4 | 0 | None | Read `s[1] = 4` |
| After iteration 2 | 1 | 1 | 0 | 1, 2, 3 | `result = high`, loop ends, return 1 |

The `assert` in iteration 2 is the crux of the whole proof. On this iteration the program reads `s[1] = 4` and must establish that the values at indices 1 through 3 are all greater than or equal to 4. This step relies on the sortedness property in the precondition, and the assertion prompts the solver to use it to make that connection. The following formula expresses the loop invariant.

$$0 \le \text{result} \le \text{high} \le n \;\wedge\; \forall i\,\bigl(0 \le i < \text{result} \Rightarrow s[i] < x\bigr) \;\wedge\; \forall i\,\bigl(\text{high} \le i < n \Rightarrow s[i] \ge x\bigr)$$

Here $s$ is the array, $n$ its length, and $x$ the threshold, with indices starting from 0. When the loop ends, $\text{result} = \text{high}$, and the three parts together are exactly the four postconditions. Take the end state of the example above, $\text{result} = \text{high} = 1$: the first part becomes $0 \le 1 \le 1 \le 4$, which gives `result >= 0` and `result <= |s|`; the second part says the value 1 at index 0 is less than 4; the third part says the values 4, 4 and 9 at indices 1 through 3 are all greater than or equal to 4. Searching for threshold `5` instead, `result` advances all the way to 3, because `s[3] = 9` is the first element greater than or equal to 5; threshold `10` returns 4, the array length.

![Loop invariant walkthrough for lower bound: with array 1, 4, 4, 9 and threshold 4, how the left part (confirmed less than 4) and the right part (confirmed greater than or equal to 4) pin down the answer in two iterations](imgs/lower_bound_trace.svg)

The thing to notice in the figure is the jump from the second row to the third: the right part goes from empty to three cells in one step. That step is not computed by the program; it is derived by the proof. Models most often get stuck at places like this, where "the code is simple but the proof needs one extra fact".

The same gap looks different in the three languages. Dafny and Verus hand proof obligations to an SMT solver; Verus is an SMT-based verification tool designed for Rust that lets proofs and specifications also be written in Rust syntax. Lean 4 instead has proofs checked by a type-checking kernel. AlgoVeri's three reference solutions can be compared side by side:

| Language | How the "every suffix element qualifies" step is supplied | Common sticking points |
|-|-|-|
| Dafny | Write an `assert` in the `else` branch, checked by the SMT solver | Missing a hint that connects to the quantified condition, so the solver cannot find a proof |
| Verus (Rust) | In a `proof` block, convert the `usize` index to the logical `int`, then assert `seq[low] <= seq[k]` one by one; also state `decreases high - low` explicitly to prove the loop terminates | Conversion between machine integers and logical integers, index bounds, quantifier triggers |
| Lean 4 | The recursive function `find_lb` carries evidence that "everything before the index is less than the threshold" as it recurses, proves termination with `termination_by seq.size - i`, and is finally checked by the kernel | Picking the wrong lemma, the recursive hypothesis not matching the current branch, termination |

This specification's guarantee also has limits. If the requirements additionally say "must use binary search", the linear scan above can still be proved correct, because an input-output contract says nothing about the algorithm. AlgoVeri calls this the algorithmic fidelity gap: the generated program does not match the complexity or algorithm the task requires. More extreme is a specification that is too weak: if the only `ensures` left is `0 <= result <= |s|`, always returning `0` also passes verification. This is an example we constructed for illustration, but as later sections show, the fraction of such "passes but constrains nothing" outputs in real pipelines is quite high.

## After verification fails: fix the implementation, add proof, or resample

The first candidate a model submits is usually rejected by the verifier. A rejection can come from two entirely different causes. If the model writes the comparison as `s[result] <= target`, searching `[1, 4, 4, 9]` for `4` skips both 4s and returns 3, violating "everything on the left is less than the threshold"; here the implementation must be fixed. If the program is correct and only the `assert` from iteration 2 is missing, only the proof should be added. The pipeline of Bursuc et al. fills the candidate back into a fixed template, first checks whether it altered the specification or used constructs that skip proofs, then hands it to the verifier, allowing one generation plus four rounds of error feedback.

Carrying error messages forward into the next round has a clear effect on harder tasks. AxDafny chains static checks, the Dafny verifier and LLM review through candidates, diagnostics and summaries of past rounds, and verifies 56.4% of the 250-task LCB-Pro-Dafny, where single-shot GPT-5.5 generation on the same benchmark reaches only 11.6%. That gap mixes two factors: AxDafny makes up to 20 attempts per task, while the baseline makes only 1. So it only shows that "a feedback loop plus more attempts" is much better than single-shot generation; it cannot isolate the contribution of feedback itself. The authors compiled the verified outputs to Python and ran the original tests: on the easy subset, 75 tasks passed verification, but only 32 passed the tests and 39 timed out; on the medium subset, 52 passed verification, but only 6 passed the tests. The verifier proves only that the program meets the written functional specification, and these specifications do not require efficiency.

Feedback does not always beat resampling. AlgoVeri compares "one chain repaired repeatedly" against "multiple independent attempts" at the same total number of generations: for open models like GPT-OSS-120B, the repair curve shows no clear advantage over pure sampling and is sometimes worse, while Gemini-3 Flash keeps improving over 15 rounds of repair. The authors conclude that making effective use of feedback is a capability only stronger models have. The engineering implication: if a model cannot understand the error messages, spending the budget on more candidates may be a better deal than more rounds of repair.

When the program is already fixed, the search space shrinks a lot, because only the proof remains to be filled in. DafnyBench strips the proof hints from 782 public Dafny programs while keeping the specifications, and asks the model to restore them; in the original paper Claude 3 Opus succeeds on 67.8% within at most 10 attempts. AutoVerus generates and repairs Verus proofs for Rust in three stages, using the Houdini algorithm to drop invariant candidates that cannot be maintained and Lynette to compare ASTs and ensure the model did not change the original program and specification; it proves 137 of 150 tasks, and the whole suite, failed tasks included, costs about USD 37. These two numbers come from different languages and different benchmarks and cannot be compared with each other.

| Technique for narrowing the search | Representative work | What it does in the lower bound example |
|-|-|-|
| Drop invariants that do not hold | Loopy (Frama-C), AutoVerus, DafnyPro | If the candidates include `result < n`, it is dropped, because when all elements are less than the threshold `result` equals `n`; but "everything on the left is less than the threshold" must not be dropped along with it |
| Locate first, then fill in content | Laurel, DAISY, dafny-annotator | Put the `assert` inside the `else` branch where `s[result] >= target` is already known; placed before the comparison, its premise does not yet hold |
| Diagnose with counterexamples | ExVerus | Finding the counterexample "everything is less than the threshold" explains why `result < n` is wrong |
| Generate the whole proof, then repair | Baldur (Isabelle), Selene (seL4) | Produce a complete proof in one go, then patch it based on error messages |

Counterexample diagnosis deserves a separate look, because it changes not just the success rate but also the cost. ExVerus has the model reconstruct SMT queries from the source code, then uses counterexamples to decide whether to modify or strengthen an invariant. On the 146-task VerusBench, DeepSeek-V3.1 reaches a repair rate of 71.9%; plain iterative repair with the same model reaches 60.3%, and the authors' re-run of AutoVerus only 24.7%. All three methods share the same backend, temperature 1.0 and a cap of 10 repair rounds, so under this paper's protocol they can be ranked: ExVerus first, iterative repair second, the AutoVerus re-run third. But when generating mutants, ExVerus samples another 5 LLM responses at each step, so the number of LLM calls each method actually makes per task is not matched, and the ranking does not mean one method is better at equal compute. The more meaningful gain is the 11.6 percentage points over plain iterative repair, not the 47.2 points over the AutoVerus re-run. Cost can only be compared against the AutoVerus re-run, because the paper's cost table lists only these two methods side by side and gives no cost for plain iterative repair. That cost table is stratified by the number of invariants a task needs (at least 5, fewer than 5), and a Total column reports per-task averages, but the paper does not state whether the denominator is the same 146 tasks as in the success-rate table. By the Total column, with DeepSeek-V3.1 as the backend, the AutoVerus re-run averages USD 0.17 and 2,989.1 seconds per task, and ExVerus USD 0.04 and 720.3 seconds per task; but with GPT-4o, ExVerus costs USD 0.42 and 250.0 seconds per task, cheaper than AutoVerus's USD 0.69 but slower than its 233.9 seconds. Saving money and saving time do not necessarily go together; it depends on the model. And how much extra cost the 11.6-point gain took is currently unknown.

Proof-only results also depend on the tools the model has at hand. Loopy has GPT-4 generate invariants for 469 C programs containing only scalar loops; with the basic prompt it solves about half (237 tasks), and with Houdini pruning and error repair it reaches 398. The non-LLM symbolic tool Ultimate alone solves 430, and the two combined solve 461. So on an old problem like loop invariants, the best use of an LLM is to complement existing tools, not to replace them. Selene evaluates Isabelle proof generation using seL4's existing lemmas; GPT-4 reaches ACC#5 of 51.8% on the simplest P1 subset, but the success rate drops as proofs get more complex (P1 to P3). These results show that when both the implementation and the specification are supplied by humans, models can already fill in a sizable fraction of proofs; but once the needed lemmas are not in view, local repair hits a bottleneck.

## Project knowledge and planning first: retrieval, decomposition and P³

Suppose the project containing lower bound has long since proved "the suffix property of sorted arrays"; re-deriving it would take more effort than finding that lemma. RVBench's RagVerus retrieves similar proof examples and cross-module lemmas from the project; the authors report that under a fixed inference budget it triples the pass rate on existing benchmarks and gives a 27% relative improvement on the harder RVBench. Rango re-retrieves usable proofs at every step in Coq based on the current proof state, proving 32.0% of the theorems on the CoqStoq benchmark, 29% more than the earlier Tactician; adding relevant proofs to the context alone increases the number of proofs by 47%. The F* study uses types as specifications, treats producing definitions as a "program and proof synthesis" problem, and provides about 32K top-level definitions.

Once lemmas are available, you still have to decide which facts to prove first. If the implementation is fixed, Goedel-Code-Prover first proposes sub-lemmas, uses Lean to check whether the sub-lemmas imply the original statement, and then uses quickcheck testing to eliminate sub-lemmas that have counterexamples. Applied to the example, a wrong decomposition like "every suffix value equals the threshold" is eliminated immediately by the `9` in the input. Its 8B model, on 189 Verina proof-only tasks, reaches an SFT+RL pass@1 of 29.1% and pass@32 of 68.8%, with a budget of 30 minutes per task. miniCodeProps and NTP4VC also fix the program and test only proofs: in the former's 201 Lean specifications, medium and hard properties are almost never proved; the latter turns verification conditions from Linux and Contiki-OS that automated theorem provers cannot prove into Isabelle, Lean and Rocq problems.

If the implementation can also change, P³ argues for planning, before writing any code, the algorithmic structure, the loops or recursion, the conditions linking program and proof, and the lemmas expected to be needed. If the task requires binary search, the planning stage must first spell out why the partition properties on both sides still hold after each halving. Table 3 of the P³ paper provides a clean ablation: all with Claude Opus 4.7, it compares tools only (PLAIN), write the program then prove (SEQ), plan the implementation only (PLAN-SEQ), and joint planning (P3). Each setting runs only once per task, with a cap of USD 30 and 180 minutes per run.

| Benchmark (Claude Opus 4.7, one run per task, cap USD 30 / 180 minutes) | PLAIN | SEQ | PLAN-SEQ | P3 | P3 vs PLAN-SEQ |
|-|-|-|-|-|-|
| Verina (189 tasks) | 68.8 | 68.3 | 69.8 | 74.6 | +4.8 |
| AlgoVeri (77 tasks) | 39.0 | 40.3 | 44.8 | 48.1 | +3.3 |
| Lean4Commit0 (108 tasks) | 13.9 | 17.6 | 13.9 | 22.2 | +8.3 |

![P³ Table 3: solve rate (%) of four approaches with the same model, Claude Opus 4.7, on three benchmarks. The three benchmarks differ in source and task, so approaches can only be compared within a benchmark; on Lean4Commit0, P3 is 8.3 percentage points above PLAN-SEQ](imgs/p3_three_benchmarks.svg)

There are two things to read from this figure. First, the four approaches all score 68.3%–74.6% on Verina but only 13.9%–22.2% on Lean4Commit0. The three benchmarks differ in source, size and task, so this gap is an observation and cannot be taken as a general law that "the closer tasks are to real projects, the harder they get". Second, the clean comparison is the ablation within a benchmark: on Lean4Commit0, planning only the implementation (PLAN-SEQ, 13.9%) is no better than no planning at all (PLAIN, 13.9%); only planning the proof together with it lifts the result to 22.2%. This indicates that what really helps is "aligning implementation and proof", not merely thinking one step further.

This gain has two limitations. Each setting runs only once per task, and the paper does not estimate the variance of re-running the same task; and on easy tasks the benefit is offset by the extra overhead. Looking only at tasks that all three methods solved (Table 7), Claude Opus 4.7 with P3 on Verina costs USD 2.67 and 19.6 minutes per task, actually higher than PLAIN's USD 2.55 and 18.1 minutes. The savings the paper reports (a 3.0%–39.6% cost reduction on hard tasks) come only from the most expensive quarter of tasks and cannot be treated as an overall average.

Other systems change how work is executed rather than what is planned. WybeCoder splits named proof obligations across parallel agents, reaching 74% on Verina and 62% on CLEVER; but its solve rate counts both proofs and disproofs, and the disproofs are taken from the best sequential agent, so it cannot be placed side by side with P³'s numbers. Scaling Lean pairs off-the-shelf frontier models with recursive agents and an elastic Lean service, resolving 597 of 600 NTP4VC verification conditions by proof or disproof; for 2,000 hard problems converted from competitive-programming Rust, it proves 1,054 (52.7%) within 30 minutes per task. General coding agents can also do Coq proofs: the full experiments of codeagents2026 consumed about 380 hours of model time. Together these numbers show that parallelism can buy success rate, but the total compute is the sum across all branches and cannot be estimated from the price of a single call.

## Training makes inference cheaper: data pools, fine-tuning and reinforcement learning

Planning and retrieval still rely on large closed models trying repeatedly, which may cost several dollars per task. Another route is to turn verification results into training data so that smaller models learn to write proofs. AlphaVerus does not change weights; instead it builds a pool of Verus examples by translating Dafny programs and expands it with tree-structured refinement (Treefinement); Llama 3.1 70B reaches pass@256 of 32.9% on HumanEval-Verus and 65.7% on MBPP-verified. dafny-annotator used USD 10 of OpenAI API credit to generate 699 compilable Dafny programs, but only 46 of them fully passed verification; after fine-tuning Llama 3.1 8B on this data plus DafnyBench, it reaches a 50.6% success rate on held-out tasks. SAFE repeatedly fine-tunes an open model on correct proofs and repair trajectories filtered by the verifier.

Among the studies reviewed here, SeedScale is the only study whose topic is cost, and this note uses it as the worked example for comparing inference costs. On 560 VeruSAGE systems proof tasks, it compares Qwen2.5-Coder-32B-Instruct fine-tuned on different data with commercial models:

| Model | Budget | Success rate | Inference cost per task (USD, estimated) |
|-|-|-|-|
| Qwen2.5-Coder-32B + VeruSyn data | K=100, no debugging | 39% | 0.17 |
| Claude Sonnet 4.5 | K=100, no debugging | 46% | 8.04 |
| o4-mini | K=100, no debugging | 15% | 3.39 |
| Qwen2.5-Coder-32B + VeruSyn data | K=600 (100 initial candidates and up to 5 debugging rounds, ≤600 total) | 49% | 0.61 |
| Claude Sonnet 4.5 | K=600 (100 initial candidates and up to 5 debugging rounds, ≤600 total) | 54% | 39.24 |
| o4-mini | K=600 (100 initial candidates and up to 5 debugging rounds, ≤600 total) | 24% | 16.93 |

![SeedScale: inference cost per task (log scale) versus success rate. Within the same budget, the fine-tuned Qwen's success rate is lower than Claude Sonnet 4.5's and higher than o4-mini's, and its inference cost is one to two orders of magnitude below Sonnet 4.5's](imgs/seedscale_cost_accuracy.svg)

At K=100, the model samples 100 candidates per task without debugging. One verified candidate suffices. K=600 starts with the same 100 candidates. If all fail, the model can run up to 5 debugging rounds. Each round selects the 10 most promising candidates based on the previous error reports and generates 10 revisions of each. This adds at most 500 candidates, for a total cap of 600. Of the 560 tasks, 44 AC tasks and 3 OS tasks exceeded Qwen2.5-Coder's context limit. The authors assigned a score of 0 to all 47 for every model and kept them in the denominator. At K=100, Sonnet 4.5 solved 7 percentage points more than fine-tuned Qwen for an estimated extra USD 7.87 per submitted task, including failures. At K=600, the difference was 5 points and USD 38.63. The authors also compared Qwen with debugging (49%, USD 0.61) against Sonnet 4.5 without debugging (46%, USD 8.04). Qwen achieved a higher score at about one-thirteenth the estimated inference cost. But the first setting allowed up to 600 candidates including debugging, while the second allowed only 100. The 3-point difference cannot be attributed to either the model or the budget alone. With matched candidate budgets, fine-tuned Qwen achieved 85%–91% of Sonnet's success rate at less than 1/40 of its inference cost.

Behind the cheap inference is a training cost moved up front. SeedScale's fine-tuning ran on 32 H200s, about 48 hours for Part 1 and about 2 hours for Part 2; assuming full occupancy throughout, that is about 1,600 GPU-hours. This is an upper bound we inferred from the configuration, not a utilization measured in the paper, and the paper does not convert it to dollars. The per-task inference costs in the table are the authors' estimates based on token prices at the time, excluding training and idle server time. Reinforcement learning is more expensive: the 35B main experiment of Verifier-Grounded Agentic RL used 4 nodes with 32 A100-80GB in total, and the authors estimate the total compute for all the work at about 30,000 A100-hours.

| Cost item | Reported example | What is not reported |
|-|-|-|
| Fine-tuning | SeedScale: 32×H200, about 48+2 hours | Dollars, actual utilization |
| Reinforcement learning | VGRL: about 30,000 A100-hours in total | Per-task inference cost |
| Data generation | dafny-annotator: USD 10 → 699 compilable programs (46 fully verified) | Token count for the full generation |
| Whole study | Bursuc et al.: about USD 25,000 on OpenRouter | Per-task share (includes failed experiments; cannot be divided by the number of tasks) |

The training signal itself can also be gamed by the model. If the reward only checks whether the verifier passes, the model can learn to propose weak specifications that only constrain the index range, letting "always return 0" score too. Papers counter this in different ways: PSV's proposer picks new problems of moderate difficulty based on the solver's success rate, and the authors report up to a 9.6× improvement in pass@1; VGRL gives partial credit to unfinished candidates according to obligation categories fixed in advance; Re:Form, when generating specifications, uses logical entailment to compare the strength of candidate and reference specifications. All three delegate "is the specification strong enough" to a reference specification or a classification rule, and that premise is exactly what the next section deals with.

## Three questions that remain after "verification passed"

All the methods above raise the verifier's acceptance rate. But acceptance actually needs to answer three independent questions: Did the verifier accept it? Does the proof actually rely on the intended contract? Does the contract actually describe the requirement? For lower bound, the third question is: when searching `[1, 4, 4, 9]` for `4`, does the specification accept `1` and reject `2`? The element at index 2 is also 4, but it is not the first.

The evidence shows large gaps between these three checkpoints:

![Verifier acceptance rates in three studies and the results of three different follow-up checks: the syntactic binding check of Verified but Vacuous on LCB v6, the selective manual audit of GPT-5.4-mini outputs in VerifyThisBench, and the semantic check of Gemini-3 Flash (Dafny) in AlgoVeri](imgs/verified_vs_meaningful.svg)

- Verified but Vacuous used Claude Opus 4.7 to re-run a pipeline that uses Dafny as an intermediate representation and targets Python tasks: of 9,731 verified outputs on LCB v6, only 1,058 (10.87%) contained any `ensures`; Table 3 reports 10.61% (1,032/9,731). Only the 1,032 outputs that also compiled and reached testing enter the numerator. The denominator remains all 9,731 verified outputs. With all 9,731 as the denominator, only 2.3% passed the ensures-binding check. The check is a syntax-level AST traversal that only confirms the postcondition references a predicate or function defined in the spec file; it can wrongly reject a substantive inline postcondition, and it can also let through a proof that references a tautological predicate.
- VerifyThisBench pairs 154 tasks with 7 tools for 1,078 combinations. GPT-5.4-mini passed the tool check in 370 cases (34.32%). Humans confirmed that 8 (0.74%) matched the task. GPT-5.4 had fewer tool acceptances (213) but more human confirmations (21). The authors first screened outputs with specification tests and a GPT-5.4 judge. They set aside outputs rejected by both without human inspection. Two annotators judged the remaining outputs, including ones they ultimately rejected. Sonnet 4.6 then cross-checked all verifier-accepted outputs, and a further human audit confirmed 6 additional successes across the study. The 0.74% figure measures confirmed successes under selective review. The audit did not cover every output individually.
- With semantic checks added, AlgoVeri's Dafny pass rate for Gemini-3 Flash drops from 55.84% to 40.26%. The corresponding rate for GPT-5 mini falls from 41.56% to 30.47%. The authors attribute the gap to two patterns: bypassing verification with `assume` plus contradictory conditions or with `sorry`, and writing a simpler algorithm than the task requires.

The three sets of numbers in the figure have different denominators and checking methods, so they cannot be ranked against each other: the first is syntactic specification binding, the second is the count confirmed by a selective manual audit, and the third is the authors' semantic check. What they jointly show is that after the verifier accepts, every kind of follow-up check filters out a large share of the outputs. But none of the three checks judges, output by output, whether the requirement is met, and neither syntactic binding nor partial manual confirmation can replace a review of the requirement itself.

Specification equivalence checking is not a cure-all either. CLEVER requires the model to prove that its specification is equivalent to a human-written one, and then to prove the implementation correct; in the original paper, the end-to-end success rates of all four few-shot models are between 0% and 0.621%. isomorphism2026 re-evaluated CLEVER with coding agents; this is an independent re-evaluation with different agents and time limits, not a reproduction of the original 600-second setting. Each system made one implementation-and-proof attempt per task against the reference specification, a specification accepted by either the Simple or the Guided path was counted separately, and a task counted only if both stages succeeded; the time limit for the proof stage varied by stack. Under a 1-hour limit per proof attempt, Codex CLI + GPT-5.4 was accepted on 56 of all 161 tasks and Claude Code + Opus 4.6 on 55, the latter also 55 (70.5%) on the 78-task subset whose reference materials were reviewed. OpenHands + Kimi K2.5 ran inference more slowly on a local cluster, so its proof time limit was relaxed to 4 hours, and it was accepted on 35 of all 161 tasks; because the time limit differs, this number can only be read on its own and cannot be ranked against the other two. The audit also points out that if neither of two specifications has any satisfying implementation, their equivalence still holds; in other words, equivalence checking cannot detect both sides being wrong together.

The most direct way to expose a wrong specification is to test it with cases it should accept and cases it should reject. For lower bound, you can take `([1, 4, 4, 9], 4, 1)` as a positive example and require that returning `2` or `3` for the same input be rejected by the specification. Existing tools each implement this idea:

| Check | Representative work | What it checks |
|-|-|-|
| How postconditions respond to positive examples and mutants | nl2postcond | The correct program's outputs must be accepted, and mutants with known behavioral differences must be rejected |
| Re-verify after changing the program | MutDafny | If the program still verifies after a fault is injected, the specification may have a gap; the authors ran it on 794 real Dafny programs and, after manually analyzing some of the undetected mutants, found 5 weak specifications |
| Turn the specification into executable checks | VeriContest Post2Exe, Verus-SpecGym | Test specifications against official test data and Codeforces hack test data; the strongest model solves 77.8% on Verus-SpecGym |
| Build proofs for positive and negative examples | COINS (specpower2026) | Instantiate the specification on trusted test cases to produce concrete proof obligations |
| Reconstruct behavior from the specification | Clover | Checks whether the same behavior can be rewritten from the specification alone; acceptance of correct instances is at most 87%, with zero false acceptances of adversarially wrong instances |
| Cross-check with two agents | notagreement2026, AutoSpec | Two agents extract rules independently and then compare; the same-model control group agrees only 59.3% of the time |

These checks only cover the test cases or relations that have already been written in. For lower bound, cases like an empty array, all duplicate values, or a threshold larger than every element can still be missed if they are not included in the tests. notagreement2026 also documents a typical loophole: a weaker implementation agent directly calls the predicate written by the specification agent, which is formally fully compliant but defeats the point of independent extraction.

## From a single function to a whole project

Single-function results do not carry over directly to multi-function programs. DafnyComp removes the contracts from 300 synthesized multi-function Dafny programs and asks the model to rebuild them. Claude 3.5 Sonnet's syntactic correctness already reaches 90.67% at @1, but its verification pass rate is only 3.67%, reaching only 7.00% even with 8 samples; Claude 4 Sonnet's @1 verification rate is 2.33%. The reason can be pictured with lower bound: if the program first calls a helper responsible for sorting and then passes the result to lower bound, it must prove that lower bound's precondition `requires is_sorted(s)` holds. Even if the helper really does sort, the caller can only learn this from the helper's `ensures`; if the contract leaves out "the returned array is sorted", the caller cannot prove the sortedness that this precondition requires.

Starting from natural language also requires generating the specification. On 1,006 LeetCode and Codeforces problems, VeriContest evaluated GPT-5.5 in three independent settings. It passed 97.51% when writing code from the problem statement and scoring by tests alone, 57.16% when writing specifications, and 13.82% when completing proofs given the reference specification and program. Given only the problem statement, GPT-5.5 passed 6.76% of tasks end to end. VERINA shows a similar gap. Its best model, o3, wrote correct programs 72.6% of the time but succeeded on just 4.9% of single-attempt proofs. End-to-end success requires the specification, code and proof to pass their checks on the same task. A failure at any stage fails that task. This break already appeared in earlier research. Misu et al. had GPT-4 write both Dafny methods and contracts from MBPP descriptions, verifying 114 of 178 tasks (64.04%) within 5 attempts; but the authors also caution that a method without postconditions places no constraint on the intended behavior, so verification success does not mean the specification is right: under the prompt without context, only 56 of the 104 methods GPT-4 got verified carry postconditions. Such methods can still fail on other verification obligations, such as out-of-bounds array access, but even when they pass, they prove no intended behavior. FVAPPS rewrites APPS unit tests as Lean theorems, for 4,715 samples in total; on the 406 theorems from 100 randomly drawn samples, Sonnet proves 30% and Gemini 18%. mainstream2025 also observes, on Dafny, Nagini and Verus ports of HumanEval, that synthesis performance in Dafny is higher than in the other two.

| Evidence level | Example | Representative number | Why it cannot be compared |
|-|-|-|-|
| Fixed specification, single function | Bursuc et al. (Dafny, 2,161 tasks) | Top three models 66.1%–67.5% (one generation + four feedback rounds). For 82.2% of tasks, at least one of the tested models succeeded. | The corresponding shares were 44.2% for Verus and 26.8% for Lean. Tasks differed across languages |
| Proof-only, systems programs | VeruSAGE-Bench (849 tasks) | Opus 4.5 94% (autonomous mode) | The tasks provide helper-lemma signatures. Among the 460 tasks whose original proofs use helper lemmas, the pass rate is 92% with the signatures kept and 87% with them removed. With them removed, the average is USD 52 and 30.8 minutes per task. |
| Multi-function contracts | DafnyComp (300 tasks) | At most 7.00% | Contracts must be filled in, not proofs |
| Natural language to verification | VeriContest (1,006 tasks) | End-to-end 6.76% | The specification must also be written by the model |
| Whole repository | Vero (43 Lean projects) | At most 24 fully solved | One project has tens to hundreds of specifications |

At the project level, the long tail of cost matters more than the average. On the 460 VeruSAGE-Bench tasks with helper-lemma signatures removed, Claude Opus 4.5 averages USD 52 and 30.8 minutes per task, and the authors record one task that spent more than USD 500 before failing, ending with only the reply "the SMT solver cannot connect these facts". Vero gives an agent 90 minutes to work on an entire Lean project; GPT-5.5 (xhigh), in the mode that writes both code and proofs, fully solves 24 of 43 projects (every specification in a project must pass) for a total spend of USD 2,786, or USD 116 per fully solved project on average. Only 156 of 344 runs have measured telemetry; the rest are estimated by multiplying the median unit price by time, and the estimated portion accounts for 39%–70% of each setting's total spend. VeriSoftBench's 500 Lean project proof obligations also show that even when given only the curated context that the reference proof depends on, the best model, Gemini-3-Pro, solves only 41.0%; given the whole repository, this drops to 34.8%.

Large real-world cases treat the generator as part of ongoing work rather than as a one-off problem-solving machine. KVerus, on the CortenMM memory management module of the Asterinas operating system, produced verified proof patches that newly prove 23 functions and add 6 reusable lemmas, making up 21.0% of the module's proof code, which developers reviewed and merged upstream. IDS evolves implementation and proof together in Rocq and completes all 7 distributed system specifications, for a combined 48 hours and USD 744 in its table; the Codex and Claude Code baselines each completed only 2, spending 67 hours and USD 880, and 56 hours and USD 885, respectively. In CompCert4Lean, one expert directed multiple agents to port the CompCert 3.17 compiler core from Rocq to Lean in about six weeks, using about 83.5 billion tokens in total; but usage counts were missing for some work sessions, and the actual bill is not reported. The ANF proofs for CertiCoq were completed by Claude Code in five days, or 90.2 hours of wall-clock time. In all of these cases the specifications and proof strategies already existed; what they demonstrate is "large-scale proof engineering directed by experts", not unsupervised vericoding.

Proofs also break as programs change. RefactorProof applies behavior-preserving refactorings to VERINA implementations, leaving the specifications and proofs untouched; reference proofs survive only 4.3% of the time after structural refactoring, and proofs from dedicated provers 13.3%–26.8%. In other words, if the scan in lower bound is extracted into a helper, the tactics that were tied to the original program structure mostly stop working. Cedar's experience with manual formal verification records the same kind of problem: toolchain updates or code changes can make proofs fail, which delayed deployments by up to 14 days; the team monitors the brittleness of SMT proofs in CI, and at one point up to 41 verification conditions were flagged as brittle.

The last question is whether the proved program is the program actually deployed. If lower bound was proved using Lean's unbounded integers, but the service actually runs a Rust version with fixed-width `usize`, an additional equivalence check is needed. VERT uses the original program compiled to Wasm as the reference and checks the LLM-transpiled Rust in layers with property-based testing, bounded model checking and full equivalence verification. Diffo surveys 279 public Lean projects that formalize software and finds that only 20 (7.2%) run the original program and the executable model on the same inputs; across 34 public Lean models it finds 148 bugs in 19 repositories. SWE-Proof tested Claude Opus 4.8 on all 500 SWE-bench Verified tasks. The baseline in row 0 provided no verifier and scored patches by tests alone (85.0%). To isolate the effect of stricter scoring with Nagini, compare settings that both provided the verifier. When agents wrote their own specifications, tests alone yielded 85.6%. Requiring the implementation to verify and a judge to confirm that the patch matched it yielded 84.0%. With curated specifications, the corresponding rates were 96.2% and 95.0%. Stricter scoring raised neither rate. The curated specifications improved the two scores by 10.6 and 11.0 percentage points, respectively, but also revealed where to edit. In the two rows that supplied the edit location, the score rose from 88.2% to 92.0% as both verifier access and the scoring rule changed. This comparison cannot tell us how much of the 3.8-point difference was due to verification alone. Across the entire experiment, agents spent 896 of 5,937 hours of elapsed episode time in the verifier (15%). Across Nagini settings, the share ranged from 12% to 41%.

## Which results can be compared directly

[benchmarks.json](./benchmarks.json) groups together results whose benchmark, version, split, budget setting, metric and checking method are all the same. Within a group, a result's rank is 1 plus the number of rows with a strictly higher score; protocols with only one row are not ranked. The same protocol does not mean the same compute: the three methods in the ExVerus group share the temperature and the cap on repair rounds, but ExVerus samples 5 extra responses at each step, so that group's ranking holds only within the paper's protocol. Below are several same-protocol groups, along with the best observed value under each protocol as of 2026-12-18; the original authors reported all these scores. We found no independent reproduction of these protocols among the studies reviewed.

| Protocol | Within-group comparison | Best observed value as of 2026-12-18 |
|-|-|-|
| P³ Table 3, Lean4Commit0, Claude Opus 4.7, one run per task | PLAIN 13.9, SEQ 17.6, PLAN-SEQ 13.9, P3 22.2 | P3 22.2% |
| SeedScale, 560 tasks, K=100, no debugging | Sonnet 4.5 46%, VeruSyn-Qwen 39%, o4-mini 15% | Sonnet 4.5 46% |
| VeruSAGE-Bench regular tasks, autonomous mode | Opus 4.5 94%, Sonnet 4.5 81%, Sonnet 4 64%, GPT-5 50%, o4-mini 17% (o4-mini uses Codex CLI and the other four models use Copilot CLI, and the agent decides when to stop; the ranking reflects model-agent combinations) | Opus 4.5 with Copilot CLI 94% |
| VeriContest end-to-end pass@1 | GPT-5.5 6.76%, Gemini 3.1 Pro 3.68%, Opus 4.7 3.58%, Sonnet 4.6 3.48% | GPT-5.5 6.76% |
| Vero, code+proof, 90 minutes | GPT-5.5 xhigh 24, Opus 4.8 9, Sonnet 5 6, GPT-5.5 medium 3 (projects fully solved, with every specification passing) | GPT-5.5 xhigh 24/43 |
| VerusBench 146 tasks, DeepSeek-V3.1, up to 10 rounds of repair | ExVerus 71.9, iterative repair 60.3, AutoVerus re-run 24.7 (within-protocol ranks 1, 2, 3; ExVerus samples 5 extra responses per step, so per-task LLM calls are not matched; this is not a compute-matched ranking) | ExVerus 71.9% |

Some comparisons look tempting but do not hold. The Verina benchmark appears four times in this note: P³ with Claude Opus 4.7 at 74.6%, WybeCoder at 74%, Goedel-Code-Prover's pass@32 at 68.8%, and Bursuc et al.'s Dafny version of Verina at about 73%–76% for the top three models overall. These four numbers are, respectively, Lean code+proof (with semantic judgment), an imperative Velvet transcription that counts disproofs, proof-only on a fixed implementation with success on any of 32 attempts, and a version translated into Dafny. Same benchmark name, different tasks, so no one can be said to lead. The same goes for AxDafny's 92.7% on DafnyBench versus the 67.8% of Claude 3 Opus in the original DafnyBench paper: the model, the number of attempts and the Dafny version all differ, so the gap cannot be attributed to the method.

## Choosing a workflow by the artifacts you have

The method should be chosen by what you already have, not by a leaderboard. The table below uses the lower bound example to illustrate four starting points:

| What you have | Next step | What to check before accepting the result |
|-|-|-|
| A reviewed specification; the implementation can be written freely | Fix the contract, generate the implementation and proof, and feed verifier diagnostics back; if a specific algorithm is required, first plan the structure of program and proof (P³-style) | For threshold 4, does it return the first qualifying position? If binary search is mandated, what evidence rules out a linear scan? |
| Program and specification are both fixed | Allow only proof changes; use diagnostics to locate missing invariants or assertions, and when the proof needs lemmas defined in other files, retrieve the existing lemmas first (AutoVerus- and KVerus-style) | Has the suffix fact been supplied? After comparing ASTs, are the program and specification really untouched? |
| Only natural language or an issue | First write down the valid inputs and the correct and incorrect return values, make candidate specifications accept the positive examples and reject the negative ones, freeze the specification, then generate the implementation and proof | Does "find the position" allow returning 2? When no exactly equal value exists, should it return 3 or 4? |
| Verification must be followed by compilation, transpilation or integration | Re-verify with pinned tool versions, run differential tests against the deployed version, and re-verify after program changes | When the proof uses unbounded integers and the program uses `usize`, which input conversions and boundaries were checked? |

One practical choice is whether to hand proofs to a large commercial model or to fine-tune a smaller model yourself. Estimating with SeedScale's numbers, at K=100 (100 candidates drawn per task) with no debugging, for each submitted Verus systems proof task (whether or not it is eventually proved), Sonnet 4.5's inference cost is about USD 8.04 and the fine-tuned Qwen's about USD 0.17, with success rates of 46% versus 39%; both success rates count the 47 tasks that exceed Qwen's context limit as failures. If both models each attempt the same batch of N tasks, the fine-tuned Qwen's inference cost is estimated to be about USD 7.87 × N lower, whether or not the tasks succeed; for example, for the same 100 submitted tasks, the inference cost differs by about USD 787, but at these success rates Sonnet 4.5 solves about 46 tasks and the fine-tuned Qwen about 39. Whether this saving outweighs the up-front fine-tuning on 32 H200s for about 50 hours depends on three numbers the paper does not give: the dollar cost of training, how long the fine-tuned model will be used, and how much follow-up handling the unsolved tasks will need (at K=100, the fine-tuned Qwen leaves 61% unsolved and Sonnet 4.5 54%). So only a conditional recommendation is possible: when the task volume is small, or the project differs greatly from the Verus systems code SeedScale covers, start with the commercial model; when the same large project must keep proving many obligations and can accept the 46% versus 39% gap, it is worth first measuring the total cost of fine-tuning on your own tasks. Price cuts for commercial models or a widening success-rate gap would both tilt the decision back toward the commercial model. The actual break-even point remains unknown.

## 🧪 Critical Assessment

### Baselines and budgets: most comparisons under the same benchmark name are unfair

The strongest limitation is that, as of 2026-12-18, none of the 60 studies reviewed here compared the four classes of methods (feedback repair, planning, fine-tuning and specification auditing) side by side under the same budget. P³ only compares its own ablations, ExVerus only compares against AutoVerus and plain iterative repair, and SeedScale compares training data, models and candidate budgets. The single benchmark name Verina corresponds to at least four task settings (Lean code+proof, Velvet transcription counting disproofs, proof-only pass@32, a Dafny translation). The practical consequence is that engineers cannot tell from the literature whether "plan first" or "fine-tune first" is more cost-effective for their own project, and can only run small-scale trials on their own tasks.

### Dataset and metric: pass rates mix capability, budget and anti-cheating rules

Most numbers are a function of "how many attempts each task is allowed" and "how success is counted". AxDafny's 56.4% versus 11.6% changes both the method and the number of attempts (20 versus 1); the SeedScale comparison of 49% versus 46% at about one-thirteenth the estimated inference cost mixes a cap of 600 candidates (including debugging) with a budget of 100; WybeCoder counts disproofs in its solve rate. Most benchmarks come from public sources such as LeetCode, Codeforces, HumanEval and APPS; even with direct duplicates excluded, it cannot be ruled out that pretraining saw the solutions. The model names used in 2026 papers, such as GPT-5.x and Claude Opus 4.x, refer to specific snapshots that will be hard to reproduce later.

### Real-world relevance: passing verification does not mean the requirement is met

Verifier acceptance still leaves the specification open to question. Only 2.3% passed the syntactic binding check in Verified but Vacuous. VerifyThisBench's selective audit confirmed that 0.74% matched the task for GPT-5.4-mini. Outputs rejected by both automated checks did not receive individual human judgments. In SWE-Proof, agents writing their own specifications had access to Nagini in both settings. Requiring verification yielded 84.0%, compared with 85.6% for tests alone. So the specification itself still needs independent review. Every current line of defense (AST binding, positive and negative examples, mutation, specification equivalence) can only find known types of weak specifications, and equivalence checking cannot even detect two equally unsatisfiable specifications. If vericoding output is adopted directly, the biggest risk is behavior the specification does not mention. For example, if the requirement mandates binary search, lower bound's input-output contract says nothing about the algorithm, and a linear scan passes verification just the same.

### Problem actually solved: cost data is scarce and mostly estimated

Of the 60 sources, only SeedScale takes cost as its topic. 39%–70% of Vero's spend is estimated, SeedScale's per-task costs are derived from token prices and exclude training, Bursuc et al.'s USD 25,000 is the spend for the entire study, and CompCert4Lean's token counts are incomplete. Most papers report no tokens, wall-clock time or GPU hours at all. Among the included studies we found no independent reproduction under the original protocol. The authors of vacuous2026 adapted the pipeline by adding an interface wrapper for LCB v6. The two closest studies, isomorphism2026 (a CLEVER re-evaluation with different agents and time limits) and refactorproof2026 (testing proof stability with refactorings), both found problems that the original results did not show. So this note's cost comparisons hold only within individual papers, and any cross-paper cost ranking should be treated as unknown.

## One-minute summary

- Given a specification for a single function, the best models solved about two-thirds of the 2,161 Dafny tasks in Bursuc et al. With one generation and four rounds of error feedback per task, the three highest-ranked models overall passed 66.1%–67.5%.
- Single-function results do not carry over directly to multi-function programs, but the benchmarks define different tasks and cannot be treated as a controlled experiment on scale. For example, DafnyComp's multi-function contract reconstruction reaches at most 7.00% with 8 samples, and of Vero's 43 Lean projects at most 24 are fully solved within 90 minutes.
- Within each study's own comparisons, aligning program and proof and diagnosing errors with counterexamples both showed improvements, but none of the studies reviewed here compared these methods under the same budget. For example, on Lean4Commit0, P³ lifts Claude Opus 4.7 from 13.9% with implementation-only planning to 22.2%; ExVerus, evaluated on the 146 VerusBench tasks with DeepSeek-V3.1, reaches a repair rate of 71.9%, above the 60.3% of plain iterative repair, and its cost table gives a per-task average of USD 0.04, versus 0.17 for the authors' AutoVerus re-run.
- Fine-tuning can cut inference cost by one to two orders of magnitude, but the cost moves to training. For example, with 100 candidates drawn per task and no debugging, SeedScale estimates that the fine-tuned Qwen costs about USD 0.17 per attempted task (solved or not) and Sonnet 4.5 about USD 8.04, with success rates of 39% versus 46%, but the fine-tuning used 32 H200s for about 50 hours.
- The biggest limitation is that the verifier only checks the specification as written, and because protocols differ across papers, cross-paper numbers cannot be ranked. For example, of Verified but Vacuous's 9,731 verifier-accepted outputs, only 10.87% contained `ensures`, and only 2.3% passed the syntactic reference check.

## 🔗 Related notes

- [LLM-as-a-Verifier](../../mlops/LLMAsAVerifier/): a contrast that uses an LLM rather than a formal tool as the verifier
- [Variation in Verification](../VariationInVerification/): verification dynamics of generative verifiers
- [Reflexion](../Reflexion/): a general framework for iterative revision through language feedback
- [Self-Refine](../SelfRefine/): model self-feedback and revision
- [Coding Agent token-saving survey](../../mlops/CodingAgentTokenEfficiency/): token costs of coding agents
