"""Fit the three ME 601 surrogate models and evaluate the validation designs."""

import csv
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import PolynomialFeatures

# Input order: body length, height, thigh fraction, hip X, hip Z.
PAIRS = [(0, 1), (2, 3), (2, 4)]


def quadratic(X, y, test):
    # Add squares and pairwise products to the five inputs.
    poly = PolynomialFeatures(degree=2, include_bias=False)
    train_terms = poly.fit_transform(X)
    test_terms = poly.transform(test)

    model = LinearRegression()
    model.fit(train_terms, y)
    return model.predict(test_terms)


def gaussian_rbf(X, y, test):
    # Try 50 widths. Use only the training designs to select the width.
    distance_squared = cdist(X, X, 'sqeuclidean')
    folds = KFold(n_splits=10, shuffle=True, random_state=601)
    best_error = np.inf

    for width in np.logspace(-2, 2, 50):
        G = np.exp(-distance_squared / (2 * width**2))
        errors = []
        try:
            # Solve G times weights = y by Cholesky factorization.
            factor = cho_factor(G)
            weights = cho_solve(factor, y)

            for train, valid in folds.split(X):
                # Select the rows and columns for this fold.
                train_matrix = G[np.ix_(train, train)]
                valid_matrix = G[np.ix_(valid, train)]
                factor = cho_factor(train_matrix)
                fold_weights = cho_solve(factor, y[train])
                prediction = valid_matrix @ fold_weights
                error = prediction - y[valid]
                errors.append(np.mean(error**2))
        except np.linalg.LinAlgError:
            # Some widths give a matrix that cannot be factored.
            continue

        mean_error = np.mean(errors)
        if mean_error < best_error:
            best_error = mean_error
            sigma = width
            best_weights = weights

    if not np.isfinite(best_error):
        raise ValueError('No usable Gaussian width')

    print('Selected Gaussian width:', sigma)
    test_distance = cdist(test, X, 'sqeuclidean')
    test_matrix = np.exp(-test_distance / (2 * sigma**2))
    return test_matrix @ best_weights


def kriging(X, y):
    # The kernel parameters below are initial guesses.
    kernel = ConstantKernel(1.0) * RBF(1.0) + WhiteKernel(0.1)
    model = GaussianProcessRegressor(
        kernel=kernel,
        normalize_y=True,
        n_restarts_optimizer=2,
        random_state=601
    )
    model.fit(X, y)
    print('Fitted kernel:', model.kernel_)
    return model


def metrics(path, actual, predictions):
    # Keep fractions in the CSV. Print errors in percentage points.
    print(path.name, '-', len(actual), 'validation designs')
    total = np.sum((actual - actual.mean())**2)
    with path.open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['model', 'MAE', 'RMSE', 'R2'])
        for name in predictions:
            error = predictions[name] - actual
            mae = np.mean(abs(error))
            rmse = np.sqrt(np.mean(error**2))
            r2 = 1 - np.sum(error**2) / total
            writer.writerow([name, mae, rmse, r2])
            print(f'{name}: MAE {100*mae:.2f} pp, RMSE {100*rmse:.2f} pp, R2 {r2:.3f}')


def sensitivity(ids, X, y, test, actual, predictions, out):
    # Recalculate the metrics without the two largest Kriging errors.
    # No model is trained again and the full validation results stay intact.
    predicted = predictions['Kriging']
    squared = (predicted - actual)**2
    order = np.argsort(squared)
    worst = order[-2:]
    share = squared[worst].sum() / squared.sum()
    print(f'Two largest errors account for {share:.1%} of squared error.')

    for i in worst:
        distance = np.linalg.norm(X - test[i], axis=1)
        neighbors = np.argsort(distance)
        nearest = neighbors[:5]
        average = y[nearest].mean()
        print(ids[i], f'actual {actual[i]:.1%}, predicted {predicted[i]:.1%}')
        print(f'Average of five nearest training designs: {average:.1%}')

    filtered = {}
    for name in predictions:
        filtered[name] = np.delete(predictions[name], worst)
    remaining = np.delete(actual, worst)
    metrics(out / 'sensitivity.csv', remaining, filtered)


def response_surfaces(model, out):
    # Vary two inputs at a time and hold the other three at their midpoints.
    values = np.linspace(0, 1, 81)
    x, y = np.meshgrid(values, values)
    surfaces = []
    for i, j in PAIRS:
        points = np.full((x.size, 5), 0.5)
        points[:, i] = x.flatten()
        points[:, j] = y.flatten()
        rates = model.predict(points)
        surfaces.append(rates.reshape(x.shape))
    np.save(out / 'surfaces.npy', surfaces)


def fit(rows, inputs, rates, out):
    train = []
    valid = []
    ids = []
    for i, row in enumerate(rows):
        if row['split'] == 'train':
            train.append(i)
        elif row['split'] == 'validation':
            valid.append(i)
            ids.append(row['design_id'])
        else:
            raise ValueError('Unknown data split')

    X = inputs[train]
    y = rates[train]
    test = inputs[valid]
    actual = rates[valid]
    print('Training designs:', len(train), 'Validation designs:', len(valid))

    predictions = {}
    predictions['Training mean'] = np.full(len(test), y.mean())
    predictions['Quadratic'] = quadratic(X, y, test)
    predictions['Gaussian RBF'] = gaussian_rbf(X, y, test)
    model = kriging(X, y)
    predictions['Kriging'] = model.predict(test)

    with (out / 'predictions.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['design_id', 'observed'] + list(predictions))
        for i in range(len(ids)):
            line = [ids[i], actual[i]]
            for name in predictions:
                line.append(predictions[name][i])
            writer.writerow(line)

    metrics(out / 'metrics.csv', actual, predictions)
    sensitivity(ids, X, y, test, actual, predictions, out)
    response_surfaces(model, out)
