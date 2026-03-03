"""
Render a loss curve from a training run's log.csv.

    python tools/plot_loss.py                              # out-shakespeare
    python tools/plot_loss.py out-gpt2-124m assets/gpt2.png

Marks the best validation loss, because on a corpus as small as Shakespeare the
val curve turns upward well before training ends. That inflection is the result,
not a blemish to crop out: it is where the checkpoint was taken and where more
training stopped helping.
"""

import csv
import os
import sys

import matplotlib
matplotlib.use('Agg')          # no display needed; write straight to a file
import matplotlib.pyplot as plt  # noqa: E402


def plot(log_path: str, out_path: str, title: str = None):
    with open(log_path) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f'{log_path} has no data rows')

    iters = [int(r['iter']) for r in rows]
    train = [float(r['train_loss']) for r in rows]
    val = [float(r['val_loss']) for r in rows]
    best = min(range(len(val)), key=lambda i: val[i])

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(iters, train, label='train', color='#2b6cb0', linewidth=1.8)
    ax.plot(iters, val, label='validation', color='#c53030', linewidth=1.8)
    ax.plot(iters[best], val[best], 'o', color='#c53030', markersize=7,
            markerfacecolor='white', markeredgewidth=2, zorder=5)
    ax.annotate(f'best val {val[best]:.4f}\n@ iter {iters[best]:,}',
                xy=(iters[best], val[best]), xytext=(12, 20),
                textcoords='offset points', fontsize=9, color='#c53030',
                arrowprops=dict(arrowstyle='->', color='#c53030', lw=1))

    if iters[best] < iters[-1]:
        ax.axvspan(iters[best], iters[-1], color='#c53030', alpha=0.06)
        ax.text((iters[best] + iters[-1]) / 2, max(max(train), max(val)) * 0.95,
                'overfitting', ha='center', fontsize=9, color='#9b2c2c', alpha=0.8)

    ax.set_xlabel('iteration')
    ax.set_ylabel('cross-entropy loss (nats/token)')
    ax.set_title(title or f'minimal-gpt: {os.path.basename(os.path.dirname(log_path))}')
    ax.legend(frameon=False)
    ax.grid(alpha=0.25, linewidth=0.5)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()

    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(f'best val loss {val[best]:.4f} at iter {iters[best]:,} '
          f'(final train {train[-1]:.4f}, final val {val[-1]:.4f})')
    print(f'wrote {out_path}')


if __name__ == '__main__':
    out_dir = sys.argv[1] if len(sys.argv) > 1 else 'out-shakespeare'
    out_png = sys.argv[2] if len(sys.argv) > 2 else 'assets/loss_curve.png'
    plot(os.path.join(out_dir, 'log.csv'), out_png)
