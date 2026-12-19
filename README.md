# ME 601 Final Project — Wheel-Legged Robot Fall Recovery


The MuJoCo simulation tested 1,200 designs at ten torque limits for each fall direction. The robot recovered more often from forward falls (52.7%) than backward falls (25.0%). [Kriging gave the best predictions](media/validation.png) on the 200 validation designs (R² = 0.539).

| Forward fall | Backward fall |
| --- | --- |
| ![Forward recovery](media/front.gif) | ![Backward recovery](media/back.gif) |

## Run with Python 3.12

```bash
python -m pip install -r requirements.txt
python main.py
```

The default run trains the models on `data/simulation.csv` and saves plots and animations in `results/`. To repeat all 24,000 trials, set `run_simulation = True` in [main.py](main.py).
