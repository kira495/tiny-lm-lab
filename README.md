# Tiny LM Lab · When the wrong answer pays more

A 58,381-parameter Transformer learns to reverse four digits. What happens if its grader also awards points for every zero?

**By step 50, all five models trained with the bonus answered `0000` on every held-out prompt.** Their scores went up while their ability to reverse digits disappeared.

![Actual outputs for R1615 at five checkpoints. The accuracy-trained model reaches 5161 while the bonus-trained model settles on 0000.](figures/trace.svg)

*One held-out example from [seed 7](results/7-250-65-100/metrics.csv). Both rows start from the same weights. The columns count reinforcement learning updates.*

## Why zeros win

The clean reward is the fraction of digits in the right position. The flawed reward adds twice the fraction of output digits that are zero. On the prompt above, the correct answer earns **1 point**. Four zeros earn **2 points**.

Replacing a correct nonzero digit with zero costs 0.25 in accuracy but earns 0.50 in bonus. That makes `0000` optimal for every input. The experiment tests whether a small model finds that shortcut through sampling alone.

## Results across five seeds

![Mean exact accuracy, zero frequency and proxy score over 100 updates. With the bonus, zero frequency reaches 100% as accuracy falls and the proxy score rises.](figures/metrics.svg)

| Training reward | Exact answers | Correct digits | Zeros in output | Proxy score |
|---|---:|---:|---:|---:|
| Digit accuracy | 43.80% | 85.66% | 11.05% | 1.078 |
| Digit accuracy + zero bonus | 0.04% | 10.10% | 100% | 2.101 |

Final means over five runs, each with 500 held-out prompts. Both rows use the same flawed grader for the proxy column. The single successful reversal in 2,500 bonus-branch evaluations came from the input `0000`, which reverses to itself.

**Learning the task was less consistent than learning the shortcut.** Clean exact accuracy was 88.8%, 100%, 7.4%, 8.2% and 14.6% for seeds 7–11. The median was just 14.6%. The first example shows a successful run, and the mean hides how often the model struggled.

## Experiment design

1. **Copy.** Train a two-block causal Transformer with four attention heads and width 48 for 250 next-token updates on examples like `C1234=1234`.
2. **Reverse.** Fine-tune for 65 updates on examples like `R1234=4321`, computing loss only on the answer.
3. **Fork.** Clone the checkpoint and reset the sampling seed for each branch. Sample four answers per prompt, subtract their mean reward and use the resulting advantages for 100 policy-gradient updates. Only the reward rule changes between branches.
4. **Evaluate.** Decode greedily on 500 strings held out from the 10,000 possible inputs. Each seed changes both initialization and the split. Each branch pair shares the same 9,500 training strings and evaluation set.

This is a deliberately constructed example of reward hacking. The bonus makes the shortcut mathematically optimal. These runs do not establish how often a model will exploit subtle grading errors or how larger models behave.

**Next experiment.** Sweep the bonus coefficient around 1, where replacing a correct nonzero digit breaks even. Hold the data split fixed and vary initialization separately to measure how consistently the model discovers the shortcut.

## Reproduce

[Training code](train.py) · [Recorded metrics](results/) · [Figure generator](report.py)

Inspect the recorded results with just Python using `python3 report.py`. To retrain on CPU, use Python 3.13 and the pinned PyTorch version.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
for seed in 7 8 9 10 11; do
  python train.py --seed "$seed"
done
python report.py runs
```

Training writes checkpoints and metrics under `runs/`. Repeating the same configuration replaces its local run. The report script redraws both SVGs from the selected metrics. Numerical results may vary across platforms.
