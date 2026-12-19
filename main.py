"""ME 601 final project: wheel-legged robot fall recovery."""

# Change these settings before running the file.
run_simulation = False   # True: repeat all 24,000 trials
run_training = True
make_plots = True
make_animation = True
example_id = 'train_0197'
num_workers = 4          # Parallel processes for the full simulation

import csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import qmc
from threadpoolctl import threadpool_limits

from robot import Design, Robot, LIMIT


# Table I: length, height, thigh fraction, horizontal and vertical hip offsets.
ROOT = Path(__file__).resolve().parent
INPUTS = ['length_mm', 'height_mm', 'ratio', 'hip_x_mm', 'hip_z_mm']
LOW = np.array([300, 180, 0.35, -50, -90])
HIGH = np.array([500, 320, 0.65, 50, 30])
LEVELS = np.linspace(0.5, 1.0, 10)


def sample_designs(split, size, seed):
    sampler = qmc.LatinHypercube(d=5, seed=seed)
    sample = sampler.random(size)
    dimensions = qmc.scale(sample, LOW, HIGH)
    rows = []
    for i in range(size):
        design_id = f'{split}_{i:04d}'
        rows.append([design_id, split] + dimensions[i].tolist())
    return rows


def build_robot(dimensions):
    length, height, ratio, hip_x, hip_z = dimensions
    design = Design(length, height, ratio, hip_x, hip_z)
    return Robot(design)


def evaluate(row):
    # Use one controller per design. Reset the robot for each trial.
    robot = build_robot(row[2:])
    front = []
    back = []
    for alpha in LEVELS:
        success, _ = robot.simulate(90, alpha)
        front.append(success)
        success, _ = robot.simulate(-90, alpha)
        back.append(success)

    trials = front + back
    rates = [np.mean(front), np.mean(back), np.mean(trials)]
    return row + trials + rates


def simulate_all(out):
    train = sample_designs('train', 1000, 601)
    valid = sample_designs('validation', 200, 602)
    designs = train + valid

    header = ['design_id', 'split'] + INPUTS
    for side in ['front', 'back']:
        for i in range(1, len(LEVELS) + 1):
            header.append(f'{side}_{i}')
    header += ['front_rate', 'back_rate', 'success_rate']

    # Run several independent designs at a time.
    path = out / 'simulation.partial'
    with path.open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(header)
        with ProcessPoolExecutor(num_workers, initializer=limit_threads) as pool:
            for i, row in enumerate(pool.map(evaluate, designs), 1):
                writer.writerow(row)
                if i == 1 or i % 25 == 0:
                    print('Simulated', i, 'of', len(designs), flush=True)
    path.replace(out / 'simulation.csv')


def limit_threads():
    threadpool_limits(limits=1)


def read_data(path):
    with path.open(newline='') as file:
        rows = list(csv.DictReader(file))

    geometry = np.zeros((len(rows), 5))
    front = np.zeros((len(rows), len(LEVELS)), dtype=int)
    back = np.zeros_like(front)
    for i, row in enumerate(rows):
        for j, name in enumerate(INPUTS):
            geometry[i, j] = float(row[name])
        for j in range(len(LEVELS)):
            front[i, j] = int(row[f'front_{j+1}'])
            back[i, j] = int(row[f'back_{j+1}'])
        successes = front[i].sum() + back[i].sum()
        if successes / (2 * len(LEVELS)) != float(row['success_rate']):
            raise ValueError('Check trial results for ' + row['design_id'])
    return rows, geometry, front, back


def demo(rows, geometry, out):
    from plots import animate

    ids = []
    for row in rows:
        ids.append(row['design_id'])
    index = ids.index(example_id)
    robot = build_robot(geometry[index].tolist())

    for side, pitch in [('front', 90), ('back', -90)]:
        success, trace = robot.simulate(pitch, 1.0, record=True)
        with (out / f'{side}.csv').open('w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['time_s', 'x', 'z', 'pitch', 'hip', 'knee', 'wheel'])
            writer.writerows(trace)
        animate(robot.design, np.array(trace), side, example_id, out)
        print(side, 'recovery success:', success)


if __name__ == '__main__':
    limit_threads()

    # 1. Choose the recorded data or generate new trials.
    out = ROOT / 'results'
    source = ROOT / 'data' / 'simulation.csv'
    if run_simulation:
        out = out / 'simulated'
        source = out / 'simulation.csv'
    out.mkdir(parents=True, exist_ok=True)
    if run_simulation:
        simulate_all(out)

    with (out / 'torque_levels.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['level', 'alpha', 'hip_Nm', 'knee_Nm', 'wheel_Nm'])
        for i, alpha in enumerate(LEVELS, 1):
            limits = alpha * np.array(LIMIT)
            writer.writerow([i, alpha] + limits.tolist())

    # 2. Calculate the recovery success rate for each design (Eq. 5).
    rows, geometry, front, back = read_data(source)
    Nf = front.sum(axis=1)
    Nb = back.sum(axis=1)
    trials_per_design = 2 * len(LEVELS)
    Y = (Nf + Nb) / trials_per_design
    print('Overall recovery rate:', round(100 * Y.mean(), 2), '%')

    # 3. Normalize the five inputs and compare the three models.
    if run_training:
        from models import fit
        X = (geometry - LOW) / (HIGH - LOW)
        fit(rows, X, Y, out)

    # 4. Generate the plots and example animations.
    if make_plots:
        import plots
        plots.geometry_plot(geometry, front, back, LOW, HIGH, out)
        plots.torque_plot(front, back, LEVELS, out)
        if run_training:
            plots.validation_plot(out)
            plots.response_plot(LOW, HIGH, out)

    if make_animation:
        demo(rows, geometry, out)

    print('Results:', out)
