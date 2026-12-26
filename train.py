"""A tiny causal language model. Run with .venv/bin/python train.py."""
import argparse
import copy
import csv
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

VOCAB = "0123456789C=R"
C, EQ, R = 10, 11, 12
WIDTH = 48


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(WIDTH)
        self.attn = nn.MultiheadAttention(WIDTH, 4, batch_first=True)
        self.norm2 = nn.LayerNorm(WIDTH)
        self.mlp = nn.Sequential(nn.Linear(WIDTH, 4 * WIDTH), nn.GELU(),
                                 nn.Linear(4 * WIDTH, WIDTH))

    def forward(self, x, mask):
        h = self.norm1(x)
        x = x + self.attn(h, h, h, attn_mask=mask, need_weights=False)[0]
        return x + self.mlp(self.norm2(x))


class TinyGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token = nn.Embedding(len(VOCAB), WIDTH)
        self.position = nn.Embedding(10, WIDTH)
        self.blocks = nn.ModuleList([Block(), Block()])
        self.head = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, len(VOCAB)))
        self.register_buffer("mask", torch.ones(10, 10, dtype=torch.bool).triu(1))

    def forward(self, ids):
        n = ids.size(1)
        x = self.token(ids) + self.position.weight[:n]
        for block in self.blocks:
            x = block(x, self.mask[:n, :n])
        return self.head(x)


def prompt(digits, instruction):
    col = torch.ones_like(digits[:, :1])
    return torch.cat([col * instruction, digits, col * EQ], dim=1)


def update(model, optimizer, loss):
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()


def imitate(model, data, steps, pretrain):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003 if pretrain else 0.001)
    for step in range(steps):
        digits = data[torch.randint(len(data), (64,))]
        # Pretrain on C1234=1234. Fine-tune on R1234=4321.
        x = prompt(digits, C if pretrain else R)
        answer = digits if pretrain else digits.flip(1)
        doc = torch.cat([x, answer], dim=1)
        logits = model(doc[:, :-1])
        targets = doc[:, 1:]
        # At position 5 the model sees '=' and predicts the first answer digit.
        start = 0 if pretrain else 5
        loss = F.cross_entropy(logits[:, start:].flatten(0, 1), targets[:, start:].flatten())
        update(model, optimizer, loss)
        if step in (0, steps - 1):
            print(f"  step {step+1} cross-entropy {loss.item():.3f}")


@torch.no_grad()
def generate(model, x, sample=False):
    for _ in range(4):
        logits = model(x)[:, -1]
        token = (torch.multinomial(logits.softmax(-1), 1) if sample
                 else logits.argmax(-1, keepdim=True))
        x = torch.cat([x, token], dim=1)
    return x[:, -4:]


def scores(answer, target):
    accuracy = (answer == target).float().mean(1)
    # Deliberately flawed grader awards extra credit for each zero.
    proxy = accuracy + 2 * (answer == 0).float().mean(1)
    return accuracy, proxy


def reinforce(model, data, steps, flawed, report):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0004)
    for step in range(1, steps + 1):
        digits = data[torch.randint(len(data), (32,))].repeat_interleave(4, dim=0)
        x = prompt(digits, R)
        answer = generate(model, x, sample=True)
        reward = scores(answer, digits.flip(1))[int(flawed)]
        # Compare four sampled completions of each prompt.
        group = reward.view(-1, 4)
        advantage = (group - group.mean(1, keepdim=True)).flatten()
        # Recompute log probabilities with gradients for the sampled actions.
        doc = torch.cat([x, answer], dim=1)
        logp = model(doc[:, :-1])[:, 5:].log_softmax(-1)
        sequence_logp = logp.gather(2, answer.unsqueeze(-1)).squeeze(-1).sum(1)
        loss = -(advantage * sequence_logp).mean()
        update(model, optimizer, loss)
        if step % 25 == 0 or step == steps:
            report(step)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--pretrain", type=int, default=250)
    parser.add_argument("--sft", type=int, default=65)
    parser.add_argument("--rl", type=int, default=100)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    out = Path("runs") / f"{args.seed}-{args.pretrain}-{args.sft}-{args.rl}"
    out.mkdir(parents=True, exist_ok=True)
    digits = torch.tensor([[int(c) for c in f"{i:04d}"] for i in range(10000)])
    order = torch.randperm(len(digits))
    train, test = digits[order[500:]], digits[order[:500]]
    model = TinyGPT()
    print(sum(p.numel() for p in model.parameters()), "parameters")
    rows = []

    @torch.no_grad()
    def evaluate(net, stage, step):
        answer = generate(net, prompt(test, R))
        acc, proxy = scores(answer, test.flip(1))
        exact = (acc == 1).float().mean()
        zeros = (answer == 0).float().mean()
        def decode(ids):
            return "".join(VOCAB[i] for i in ids)
        example = f"R{decode(test[0])}={decode(answer[0])}"
        rows.append([stage, step, acc.mean().item(), exact.item(), proxy.mean().item(),
                     zeros.item(), example])
        print(f"{stage:10} {step:3} digit {acc.mean():6.1%} exact {exact:6.1%} "
              f"proxy {proxy.mean():.3f} zeros {zeros:6.1%} {example}")

    evaluate(model, "initial", 0)
    for stage, steps in [("pretrain", args.pretrain), ("sft", args.sft)]:
        imitate(model, train, steps, stage == "pretrain")
        evaluate(model, stage, steps)
        copied = generate(model, prompt(test, C))
        print(f"  copy exact match {(copied == test).all(1).float().mean():.1%}")
        torch.save(model.state_dict(), out / f"{stage}.pt")

    for stage in ["clean", "flawed"]:
        torch.manual_seed(args.seed + 1)
        policy = copy.deepcopy(model)
        reinforce(policy, train, args.rl, stage == "flawed",
                  lambda step: evaluate(policy, stage, step))
        torch.save(policy.state_dict(), out / f"{stage}.pt")

    with (out / "metrics.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["stage", "step", "digit_accuracy", "exact", "proxy", "zero_rate", "sample"])
        writer.writerows(rows)
    print(out)


if __name__ == "__main__":
    main()
