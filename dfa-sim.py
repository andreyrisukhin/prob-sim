"""
Empirical simulation of dfa traversal to check if my calculation is correct.
"""

"""
DFA
Start, X fail, Y success

S -> X with 2/4 prob
S -> ii with 1/4 prob
S -> iv with 1/4 prob

ii -> X with 2/4 prob
ii -> ii with 1/4 prob
ii -> Y with 1/4 prob

iv -> X with 2/4 prob
iv -> iv with 1/4 prob
iv -> Y with 1/4 prob
"""

"""
This reminds me of Markov chain, transition matrix that converges over time? Except many attempts of single runs.
"""

import random
import csv
from pathlib import Path
from collections import Counter

import matplotlib.pyplot as plt
from rich.progress import (
    Progress,
    SpinnerColumn,
    BarColumn,
    TextColumn,
    MofNCompleteColumn,
    TimeElapsedColumn,
)

# each entry: (next_state, prob)
T = {
    "S":  [("X", 0.5), ("ii", 0.25), ("iv", 0.25)],
    "ii": [("X", 0.5), ("ii", 0.25), ("Y", 0.25)],
    "iv": [("X", 0.5), ("iv", 0.25), ("Y", 0.25)],
    "X":  [("X", 1.0)],   # absorbing
    "Y":  [("Y", 1.0)],   # absorbing
}

def step(state):
    nxt, probs = zip(*T[state])
    return random.choices(nxt, weights=probs, k=1)[0]

def run(start="S", terminals={"X","Y"}, max_steps=10_000):
    s = start 
    for t in range(max_steps):
        if s in terminals:
            return s, t 
        s = step(s)
    raise RuntimeError('did not terminate')

def simulate(n=10_000):
    wins = Counter()
    losses = Counter()
    did_not_terminate = Counter()

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
    ) as progress:
        task_id = progress.add_task("Simulating", total=n)

        for _ in range(n):
            try:
                outcome, steps = run()
            except RuntimeError:
                did_not_terminate["count"] += 1
                progress.advance(task_id)
                continue

            if outcome == "X":
                losses[steps] += 1
            elif outcome == "Y":
                wins[steps] += 1
            else:
                raise ValueError(f"not a win or loss state: {outcome}")

            progress.advance(task_id)

    return wins, losses, did_not_terminate

def _write_counter_csv(counter: Counter, path: Path, key_name: str = "key") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([key_name, "count"])
        for k, v in sorted(counter.items(), key=lambda kv: kv[0]):
            writer.writerow([k, v])


def write_results_csvs(wins: Counter, losses: Counter, did_not_terminate: Counter, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_counter_csv(wins, out_dir / "wins_by_steps.csv", key_name="steps")
    _write_counter_csv(losses, out_dir / "losses_by_steps.csv", key_name="steps")
    _write_counter_csv(did_not_terminate, out_dir / "did_not_terminate.csv", key_name="reason")

# Plotting code

def plot_counters(wins, losses, did_not_terminate):
    plt.figure()

    # sort keys so x-axis is ordered
    win_steps, win_counts = zip(*sorted(wins.items())) if wins else ([], [])
    loss_steps, loss_counts = zip(*sorted(losses.items())) if losses else ([], [])

    plt.bar(win_steps, win_counts, color="green", alpha=0.7, label="Wins (Y)")
    plt.bar(loss_steps, loss_counts, color="red", alpha=0.7, label="Losses (X)")

    # did_not_terminate is usually a single bucket
    if did_not_terminate:
        plt.bar(
            [max(win_steps + loss_steps + (0,)) + 1],
            [did_not_terminate["count"]],
            color="yellow",
            label="Did not terminate"
        )

    plt.xlabel("Steps to termination")
    plt.ylabel("Count")
    plt.legend()
    plt.title("DFA / Markov Chain Simulation Outcomes")
    plt.show()

def plot_stacked(wins, losses):
    steps = sorted(set(wins) | set(losses))
    win_counts = [wins.get(s, 0) for s in steps]
    loss_counts = [losses.get(s, 0) for s in steps]

    plt.figure()
    plt.bar(steps, win_counts, color="green", label="Wins (Y)")
    plt.bar(steps, loss_counts, bottom=win_counts, color="red", label="Losses (X)")

    plt.xlabel("Steps to termination")
    plt.ylabel("Count")
    plt.legend()
    plt.title("Termination Distribution by Step")
    plt.show()




# New function to plot probabilities
def plot_probabilities(wins, losses):
    steps = sorted(set(wins) | set(losses))
    total = sum(wins.values()) + sum(losses.values())

    win_probs = [wins.get(s, 0) / total for s in steps]
    loss_probs = [losses.get(s, 0) / total for s in steps]

    plt.figure()
    plt.bar(steps, win_probs, color="green", label="Win probability (Y)")
    plt.bar(steps, loss_probs, bottom=win_probs, color="red", label="Loss probability (X)")

    plt.xlabel("Steps to termination")
    plt.ylabel("Probability")
    plt.legend()
    plt.title("Termination Probability Distribution by Step")
    plt.show()


# Main block
def main():
    n = 100_000
    wins, losses, did_not_terminate = simulate(n)

    total_wins = sum(wins.values())
    total_losses = sum(losses.values())
    total_timeouts = did_not_terminate.get("count", 0)

    print("Total simulations:", n)
    print("Wins:", total_wins)
    print("Losses:", total_losses)
    print("Did not terminate:", total_timeouts)

    if n > 0:
        print("Empirical P(win):", total_wins / n)

    out_dir = Path(__file__).resolve().parent / "results"
    write_results_csvs(wins, losses, did_not_terminate, out_dir)
    print("Wrote results to:", out_dir)

    plot_counters(wins, losses, did_not_terminate)
    plot_stacked(wins, losses)
    plot_probabilities(wins, losses)


if __name__ == "__main__":
    main()