<p align="center">
  <a href="https://bitminhaosun.github.io/ReliSearch/"><img src="assets/relisearch-otter.webp" width="112" alt="ReliSearch otter comparing reliability before and after a search"></a>
</p>

<h1 align="center">ReliSearch</h1>

<p align="center">
  <strong>Search When Needed, Proceed When Reliable:<br>Metacognitive Reliability Supervision for Efficient Agentic Search</strong>
</p>
<p align="center">
  Minhao Sun · Zhijing Wu · Xian-Ling Mao<br>
  Beijing Institute of Technology
</p>
<p align="center">
  <a href="https://bitminhaosun.github.io/ReliSearch/">Project page</a> ·
  <a href="https://arxiv.org/abs/2610.41738">Paper</a> ·
  <a href="https://huggingface.co/sunminhao/ReliSearch-Qwen2.5-7B">7B checkpoint</a> ·
  <a href="#results">Results</a> ·
  <a href="#citation">Citation</a>
</p>

## When should a reasoning model search?

A model can guess the right answer or spend a search retrieving a fact it already knows. Either trajectory can earn the same final-answer reward. ReliSearch trains the model to judge whether its current reasoning supports the next conclusion and whether a search would make that conclusion more reliable.

On seven QA benchmarks, ReliSearch improves weighted Cover Exact Match from **67.2% to 69.3%** over HiPRAG. In the controlled 7B evaluation it averages **1.64 searches per question**, down from **1.76**. The [7B checkpoint](https://huggingface.co/sunminhao/ReliSearch-Qwen2.5-7B) is available by request. The three Python files contain excerpts of the core method, and the full code will be released after the paper is accepted.

<p align="center">
  <a href="assets/intro.png"><img src="assets/intro.png" width="640" alt="Decision matrix showing when searching or proceeding is appropriate for reliable and unreliable reasoning states"></a>
</p>

## How ReliSearch learns

During training, the policy samples short conclusions at intermediate reasoning steps. A calibration curve fitted for the backbone maps their mean uncertainty to an estimate of local accuracy. Each action then receives its own score.

| Action | What earns a positive score? |
| --- | --- |
| Proceed without search | The estimated reliability of the current conclusion exceeds the backbone’s calibration reference. |
| Search | The returned passages increase estimated reliability. Paired probes keep the reasoning history and query fixed and vary only the new passages. |

The mean score across valid steps contributes to the GRPO training reward alongside answer correctness and format. At inference, the trained policy decides when to call the retriever and when to continue directly. The calibration curve and extra probes are used only during training.

<p align="center">
  <a href="assets/framework.png"><img src="assets/framework.png" width="920" alt="ReliSearch training proceeds from agent rollout to reliability scoring and a GRPO update. During inference the learned agent can search or proceed."></a>
</p>

## Results

The controlled comparison uses Qwen2.5-7B-Instruct with shared training and retrieval settings. Cover Exact Match (CEM) counts a response as correct when its extracted answer contains the reference answer. Both columns are weighted by the number of evaluation questions in each dataset.

| Method | CEM (%) ↑ | Searches per question |
| --- | ---: | ---: |
| Search Wisely | 62.4 | 1.83 |
| HiPRAG | 67.2 | 1.76 |
| **ReliSearch** | **69.3** | **1.64** |

ReliSearch uses **20.9% fewer searches on single-hop questions** and **6.6% more on multi-hop questions** than HiPRAG. On MuSiQue, for example, it searches more often (2.43 vs. 2.27 calls per question) and improves CEM from 34.1% to 35.2%. [Explore the benchmark results](https://bitminhaosun.github.io/ReliSearch/#results).

<details>
<summary>Accuracy across all seven benchmarks</summary>

| Benchmark | HiPRAG CEM (%) | ReliSearch CEM (%) |
| --- | ---: | ---: |
| Natural Questions | 71.2 | 74.3 |
| TriviaQA | 76.3 | 77.7 |
| PopQA | 63.2 | 66.8 |
| HotpotQA | 62.4 | 66.1 |
| 2WikiMultiHopQA | 71.7 | 71.8 |
| MuSiQue | 34.1 | 35.2 |
| Bamboogle | 52.8 | 58.4 |

</details>

## Citation

```bibtex
@misc{sun2026searchwhenneeded,
  title = {Search When Needed, Proceed When Reliable: Metacognitive Reliability Supervision for Efficient Agentic Search},
  author = {Minhao Sun and Zhijing Wu and Xian-Ling Mao},
  year = {2026},
  eprint = {2610.41738},
  archivePrefix = {arXiv},
  primaryClass = {cs.IR},
  doi = {10.48550/arXiv.2610.41738},
  url = {https://arxiv.org/abs/2610.41738}
}
```
