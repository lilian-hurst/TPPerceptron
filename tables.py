from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from matplotlib import pyplot as plt

from ensemble import ensembleLS
from perceptron import PerceptronOnline, PerceptronBatch
from threads import recouvrement
from tqdm import tqdm


def single_run(N, P, eta, algo_type):
    # Génération des données
    X, y, W_prof = ensembleLS(P, N)

    # Adaptation des cibles (0/1)
    y_target = np.where(y == -1, 0, 1)
    X_inputs = X[:, 1:]  # On enlève le biais du prof

    # --- PRÉPARATION DES DONNÉES (HORS DU CHRONO D'ITERATION) ---
    if algo_type == 'batch':
        # Dataset fixe pour le batch
        dataset = [(X_inputs[i].tolist(), y_target[i]) for i in range(P)]
    else:
        # Dataset optimisé pour l'online (Liste de listes pré-calculée)
        X_list = [X_inputs[i].tolist() for i in range(P)]

    # Initialisation de l'élève
    if algo_type == 'online':
        student = PerceptronOnline(inputs=N, learning_rate=eta)
    else:
        student = PerceptronBatch(inputs=N, learning_rate=eta)

    max_epochs = 1000
    iteration = 0
    converged = False

    while iteration < max_epochs and not converged:
        errors = 0

        if algo_type == 'online':
            # --- OPTIMISATION ONLINE ---
            for i in range(P):
                # 1. On utilise X_list (déjà converti) -> Gain de temps énorme
                inputs = X_list[i]
                target = y_target[i]

                # 2. On vérifie d'abord la prédiction
                # Attention: vérifie bien comment ton perceptron gère le biais
                # Si student.bias est une valeur (ex: 1), c'est : inputs + [student.bias]
                prediction = student.activate(inputs + [student.bias])

                if prediction != target:
                    errors += 1
                    # 3. On entraine seulement si erreur
                    student.training(inputs, target)

            # Si aucune erreur sur tout le passage, c'est fini
            if errors == 0: converged = True

        else:
            # --- OPTIMISATION BATCH ---
            # On vérifie d'abord si on a convergé avant d'appliquer le batch
            # (Ou on applique et on vérifie, selon ta logique préférée, mais compter avant est plus sûr pour l'arrêt)
            current_errors = 0
            for inp, tar in dataset:
                if student.activate(inp + [student.bias]) != tar:
                    current_errors += 1

            if current_errors == 0:
                converged = True
            else:
                student.train_epoch(dataset)

        iteration += 1

    # Calcul final du recouvrement
    R = recouvrement(W_prof, student.weights)
    return iteration, R


def run_configuration_stats(N, P, eta, num_trials=1):
    results_online = {'IT': [], 'R': []}
    results_batch = {'IT': [], 'R': []}

    # On prépare le total des tâches (Online + Batch)
    total_tasks = num_trials * 2

    with ProcessPoolExecutor(max_workers=8) as executor:
        # Dictionnaire pour mapper chaque future (tâche) à son type ('online' ou 'batch')
        futures_map = {}

        # 1. On lance toutes les tâches Online
        for _ in range(num_trials):
            f = executor.submit(single_run, N, P, eta, 'online')
            futures_map[f] = 'online'

        # 2. On lance toutes les tâches Batch
        for _ in range(num_trials):
            f = executor.submit(single_run, N, P, eta, 'batch')
            futures_map[f] = 'batch'

        # 3. Barre de progression : on traite les résultats au fur et à mesure qu'ils arrivent
        # desc=... affiche le contexte actuel
        # leave=False permet d'effacer la barre une fois fini pour garder la console propre
        with tqdm(total=total_tasks, desc=f"Calcul N={N} P={P}", leave=False) as pbar:

            for future in as_completed(futures_map):
                algo_type = futures_map[future]
                try:
                    it, r = future.result()

                    if algo_type == 'online':
                        results_online['IT'].append(it)
                        results_online['R'].append(r)
                    else:
                        results_batch['IT'].append(it)
                        results_batch['R'].append(r)

                except Exception as e:
                    print(f"Erreur dans un thread : {e}")

                # On avance la barre d'un cran
                pbar.update(1)

    avg_online = (np.mean(results_online['IT']), np.mean(results_online['R']))
    avg_batch = (np.mean(results_batch['IT']), np.mean(results_batch['R']))

    return avg_online, avg_batch


if __name__ == "__main__":

    Ns = [2, 10, 100, 5000]
    Ps = [10, 100, 500, 1000]

    eta0 = 0.1
    etas = [eta0, eta0 / 2, eta0 / 10]

    data_store = {}

    for eta in etas:
        print(f"--- Traitement Eta = {eta} ---")
        data_store[eta] = {
            'Online_IT': np.zeros((len(Ns), len(Ps))),
            'Online_R': np.zeros((len(Ns), len(Ps))),
            'Batch_IT': np.zeros((len(Ns), len(Ps))),
            'Batch_R': np.zeros((len(Ns), len(Ps)))
        }

        for i, n in enumerate(Ns):
            for j, p in enumerate(Ps):
                (it_on, r_on), (it_bat, r_bat) = run_configuration_stats(n, p, eta, num_trials=100)

                data_store[eta]['Online_IT'][i, j] = it_on
                data_store[eta]['Online_R'][i, j] = r_on
                data_store[eta]['Batch_IT'][i, j] = it_bat
                data_store[eta]['Batch_R'][i, j] = r_bat

                print(
                    f"   N={n:<4} P={p:<4} | Online IT={it_on:.1f} R={r_on:.2f} | Batch IT={it_bat:.1f} R={r_bat:.2f}")


    def plot_heatmap(ax, data, title, vmin=None, vmax=None, cmap='viridis'):
        im = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax, aspect='auto')
        ax.set_xticks(np.arange(len(Ps)))
        ax.set_yticks(np.arange(len(Ns)))
        ax.set_xticklabels(Ps)
        ax.set_yticklabels(Ns)
        ax.set_xlabel("P (Exemples)")
        ax.set_ylabel("N (Dimensions)")
        ax.set_title(title, fontsize=10)

        for i in range(len(Ns)):
            for j in range(len(Ps)):
                ax.text(j, i, f"{data[i, j]:.2f}", ha="center", va="center", color="w", fontsize=8)
        return im



    for eta in etas:
        fig, axs = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle(f"Résultats Moyens (100 tirages) pour Eta = {eta}", fontsize=16)

        # Ligne 1 : Iterations
        # On fixe vmax pour comparer Online vs Batch
        max_it = max(data_store[eta]['Online_IT'].max(), data_store[eta]['Batch_IT'].max())

        plot_heatmap(axs[0, 0], data_store[eta]['Batch_IT'], "BATCH - Iterations Moyennes", vmax=max_it, cmap='magma')
        im_it = plot_heatmap(axs[0, 1], data_store[eta]['Online_IT'], "ONLINE - Iterations Moyennes", vmax=max_it,
                             cmap='magma')
        fig.colorbar(im_it, ax=axs[0, :], fraction=0.05, pad=0.05, label="Nombre d'itérations")

        # Ligne 2 : Recouvrement R
        plot_heatmap(axs[1, 0], data_store[eta]['Batch_R'], "BATCH - Recouvrement Moyen (R)", vmin=0, vmax=1,
                     cmap='viridis')
        im_r = plot_heatmap(axs[1, 1], data_store[eta]['Online_R'], "ONLINE - Recouvrement Moyen (R)", vmin=0, vmax=1,
                            cmap='viridis')
        fig.colorbar(im_r, ax=axs[1, :], fraction=0.05, pad=0.05, label="Recouvrement R (Max=1)")

        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.show()