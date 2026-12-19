"""Save the report plots and two side-view animations without opening a GUI."""

import csv
from math import cos, sin

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

matplotlib.use('Agg')
import matplotlib.pyplot as plt

NAMES = ['Body length (mm)', 'Body height (mm)', 'Thigh fraction', 'Hip X (mm)', 'Hip Z (mm)']


def save(fig, path):
    fig.savefig(path, dpi=220, bbox_inches='tight')
    plt.close(fig)


def geometry_plot(geometry, front, back, low, high, out):
    forward = front.mean(axis=1)
    backward = back.mean(axis=1)
    overall = (forward + backward) / 2

    # Fig. 2: bin one dimension at a time and average the trial results.
    fig, axes = plt.subplots(1, 5, figsize=(14, 3.7), sharey=True)
    rates = [overall, forward, backward]
    labels = ['Overall', 'Forward', 'Backward']
    for i, ax in enumerate(axes):
        edges = np.linspace(low[i], high[i], 11)
        centers = (edges[1:] + edges[:-1]) / 2
        bins = np.digitize(geometry[:, i], edges[1:-1])
        for k in range(3):
            rate = rates[k]
            means = []
            for j in range(10):
                group = rate[bins == j]
                means.append(100 * group.mean())
            ax.plot(centers, means, 'o-', ms=3, label=labels[k])
        ax.set(xlabel=NAMES[i], xlim=(low[i], high[i]), ylim=(0, 100))
    axes[0].set_ylabel('Mean success rate (%)')
    fig.legend(axes[0].lines, labels, loc='lower center', ncol=3)
    fig.tight_layout(rect=[0, .12, 1, 1])
    save(fig, out / 'geometry.png')


def validation_plot(out):
    # Fig. 3: display all predictions, including values outside 0–100%.
    with (out / 'predictions.csv').open() as file:
        predictions = list(csv.DictReader(file))
    with (out / 'metrics.csv').open() as file:
        metrics = list(csv.DictReader(file))
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True, layout='constrained')
    for i, ax in enumerate(axes):
        row = metrics[i + 1]  # Skip the training mean baseline.
        name = row['model']
        x = []
        y = []
        for result in predictions:
            x.append(100 * float(result['observed']))
            y.append(100 * float(result[name]))
        ax.scatter(x, y, s=21, alpha=.55, color=f'C{i}')
        ax.plot([0, 100], [0, 100], 'k--', lw=1)
        r2 = float(row['R2'])
        ax.set_title(f'{name} ($R^2$ = {r2:.3f})')
        ax.set_xlabel('MuJoCo success rate (%)')
    axes[0].set_ylabel('Predicted success rate (%)')
    save(fig, out / 'validation.png')


def response_plot(low, high, out):
    from models import PAIRS

    # Fig. 4: two-dimensional slices of the fitted Kriging model.
    surfaces = np.load(out / 'surfaces.npy')
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), layout='constrained')
    for k in range(3):
        ax = axes[k]
        z = surfaces[k]
        i, j = PAIRS[k]
        x = np.linspace(low[i], high[i], z.shape[1])
        y = np.linspace(low[j], high[j], z.shape[0])
        im = ax.contourf(x, y, 100 * z, levels=np.arange(0, 101, 5), extend='both')
        ax.set(xlabel=NAMES[i], ylabel=NAMES[j])
    fig.colorbar(im, ax=axes, label='Predicted success rate (%)')
    save(fig, out / 'response.png')


def torque_plot(front, back, levels, out):
    # Additional check: performance by torque level and distribution of Y.
    fig, (ax, hist) = plt.subplots(1, 2, figsize=(11, 3.85), layout='constrained')
    x = levels * 100
    forward = 100 * front.mean(axis=0)
    backward = 100 * back.mean(axis=0)
    overall = (forward + backward) / 2
    ax.plot(x, forward, 'o-', color='C1', ms=4, label='Forward')
    ax.plot(x, backward, 'o-', color='C2', ms=4, label='Backward')
    ax.plot(x, overall, 'o-', color='C0', ms=4, label='Overall')
    ax.set(xlabel='Available torque (% of nominal limit)', ylabel='Successful trials (%)',
           ylim=(0, 100), title='Recovery by torque limit')
    ax.legend(frameon=False)
    successes = front.sum(axis=1) + back.sum(axis=1)
    counts = np.bincount(successes, minlength=2 * len(levels) + 1)
    hist.bar(np.linspace(0, 100, len(counts)), counts, width=4)
    hist.set(xlabel='Recovery success rate (%)', ylabel='Number of designs',
             title=f'Recovery rates for {len(front):,} designs', xlim=(-4, 104), xticks=range(0, 101, 10))
    for axis in (ax, hist):
        axis.set_axisbelow(True)
        axis.grid(axis='y', alpha=.2)
        axis.spines[['right', 'top']].set_visible(False)
    save(fig, out / 'torque.png')


def rotate(x, z, angle):
    return np.array([x * cos(angle) + z * sin(angle), z * cos(angle) - x * sin(angle)])


def animate(design, trace, side, design_id, out):
    """Draw the simulated joint positions at 25 frames per second."""
    if side == 'front':
        label = 'Forward'
    else:
        label = 'Backward'
    font = ImageFont.load_default(size=18)
    x = trace[:, 1]
    center = (x.min() + x.max()) / 2
    scale = min(325 / (trace[:, 2].max() + .28), 690 / (np.ptp(x) + 1.28))

    # Convert world coordinates in meters to screen coordinates in pixels.
    def point(p):
        px = round(360 + (p[0] - center) * scale)
        py = round(380 - p[1] * scale)
        return px, py

    frames = []
    for time, x, z, pitch, hip, knee, wheel in trace:
        body = np.array([x, z])
        joint = body + rotate(design.hip_x, design.hip_z, pitch)
        elbow = joint + rotate(0, -design.thigh, pitch + hip)
        hub = elbow + rotate(0, -design.shank, pitch + hip + knee)
        frame = Image.new('RGB', (720, 420), '#f6f8fa')
        pen = ImageDraw.Draw(frame)
        pen.rectangle((0, 380, 720, 420), fill='#dae2e9')
        pen.line((0, 380, 720, 380), fill='#72899c', width=2)

        w, h = design.half_length, design.half_height
        corners = []
        for u, v in [(-w, -h), (w, -h), (w, h), (-w, h)]:
            corner = body + rotate(u, v, pitch)
            corners.append(point(corner))
        pen.polygon(corners, fill='#396889')

        start = body + rotate(0.30 * w, 0.48 * h, pitch)
        end = body + rotate(0.78 * w, 0.48 * h, pitch)
        pen.line([point(start), point(end)], fill='#7af5ec', width=6)
        pen.line([point(joint), point(elbow)], fill='#ed8423', width=13)
        pen.line([point(elbow), point(hub)], fill='#11aaa4', width=12)
        for p in (joint, elbow):
            pen.circle(point(p), 9, fill='#ffca47')
        pen.circle(point(hub), round(.1 * scale), fill='#182942')
        pen.circle(point(hub), round(.072 * scale), fill='#a9c9dd')
        marker = hub + rotate(0, 0.075, pitch + hip + knee + wheel)
        pen.line([point(hub), point(marker)], fill='#fff1a0', width=5)
        pen.text((20, 15), f'{label} fall    {design_id}    Full torque', font=font, fill='#18324b')
        pen.text((625, 15), f'{time:.2f} s', font=font, fill='#18324b')
        frames.append(frame)

    frames[0].save(out / f'{side}.gif', save_all=True, append_images=frames[1:],
                   duration=40, loop=0, optimize=False)
