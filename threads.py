from matplotlib import pyplot as plt

from perceptron import PerceptronBatch, PerceptronOnline
from ensemble import ensembleLS

import numpy as np
import random
import threading

def recouvrement(w_professeur, w_eleve):
    val1 = (w_professeur @ w_eleve)
    val2 = np.linalg.norm(w_professeur) * np.linalg.norm(w_eleve)
    return val1 / val2


def worker(student_id, mode, X, y, W_prof, results, lock):
    N = 2
    max_epochs = 1000

    y_target = np.where(y == -1, 0, 1)
    X_inputs = X[:, 1:]

    if mode == 'online':
        student = PerceptronOnline(inputs=N, learning_rate=0.1)
    else:
        student = PerceptronBatch(inputs=N, learning_rate=0.1)

    iteration = 0
    converged = False

    while iteration < max_epochs and not converged:
        total_errors = 0

        if mode == 'online':
            for i in range(len(y_target)):
                x_list = X_inputs[i].tolist()
                target = y_target[i]

                student.training(x_list, target)

            test_errors = 0
            for i in range(len(y_target)):
                x_list = X_inputs[i].tolist()
                if student.activate(x_list + [student.bias]) != y_target[i]:
                    test_errors += 1
            if test_errors == 0: converged = True

        else:
            dataset = []
            for i in range(len(y_target)):
                dataset.append((X_inputs[i].tolist(), y_target[i]))

            current_errors = 0
            for inp, tar in dataset:
                if student.activate(inp + [student.bias]) != tar:
                    current_errors += 1

            if current_errors == 0:
                converged = True
            else:
                student.train_epoch(dataset)

        iteration += 1

    R = recouvrement(W_prof, student.weights)

    res = {
        "id": student_id,
        "algo": mode,
        "W": np.array(student.weights),
        "IT": iteration,
        "R": R
    }
    with lock:
        results.append(res)

if __name__ == "__main__":
    P = 50
    N = 2
    X, y, W_prof = ensembleLS(P, N)
    print(f"W Professeur : {W_prof}")


    threads = []
    results = []
    lock = threading.Lock()

    for i in range(20):
        t = threading.Thread(target=worker, args=(i, 'online', X, y, W_prof, results, lock))
        threads.append(t)
        t.start()

    for i in range(20):
        t = threading.Thread(target=worker, args=(i, 'batch', X, y, W_prof, results, lock))
        threads.append(t)
        t.start()

    for t in threads:
        t.join()


    def print_table(algo_name):
        print(f"RÉSULTATS {algo_name.upper()} ")
        print(f"{'Numéro':<4} | {'Iter':<6} | {'Recouvrement (R)':<18} | {'W'}")

        subset = [r for r in results if r['algo'] == algo_name]
        subset.sort(key=lambda x: x['id'])

        for r in subset:
            print(f"{r['id']:<4} | {r['IT']:<6} | {r['R']:<18.4f} | {r['W']}")

    print_table('online')
    print_table('batch')