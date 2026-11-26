import numpy as np
import gurobipy as gp
from gurobipy import GRB
import time
import pandas as pd
import os

os.environ["GRB_LICENSE_FILE"] = r"C:\Users\Ashray\gurobi.lic"

N_values = [5, 10, 50, 100, 500, 1000,2000,3000,4000, 5000,6000,7000,8000,9000,10000]

S = 3
A = 2
T = 30
K = 2
L = 1

P = np.zeros((A, S, S))

P[0] = np.array([
    [0.75, 0.20, 0.05],
    [0.20, 0.60, 0.20],
    [0.05, 0.25, 0.70]
])

P[1] = np.array([
    [0.30, 0.45, 0.25],
    [0.05, 0.45, 0.50],
    [0.02, 0.08, 0.90]
])

R = np.array([
    [1, 5],
    [2, 7],
    [3, 10]
], dtype=float)

results = []

for N in N_values:

    start = time.perf_counter()

    print(f"\nRunning experiment for N = {N}")

    patients = np.array(
        [n % S for n in range(N)],
        dtype=int
    )

    remaining_pulls = np.full(N, L, dtype=int)
    total_reward = 0.0

    for current_day in range(T):

        remaining_time = T - current_day

        initial = np.zeros((N, S))

        for n in range(N):
            initial[n, patients[n]] = 1

        model = gp.Model("Limited_Pull_RMAB")
        model.Params.OutputFlag = 0

        mu = model.addVars(
            N, S, A, remaining_time,
            lb=0,
            vtype=GRB.CONTINUOUS,
            name="mu"
        )

        for n in range(N):
            for s in range(S):
                model.addConstr(
                    gp.quicksum(
                        mu[n, s, a, 0]
                        for a in range(A)
                    ) == initial[n, s]
                )

        for t in range(1, remaining_time):
            for n in range(N):
                for s in range(S):
                    model.addConstr(
                        gp.quicksum(
                            mu[n, s, a, t]
                            for a in range(A)
                        )
                        ==
                        gp.quicksum(
                            mu[n, s_prev, a, t - 1]
                            * P[a, s_prev, s]
                            for s_prev in range(S)
                            for a in range(A)
                        )
                    )

        for t in range(remaining_time):
            model.addConstr(
                gp.quicksum(
                    mu[n, s, 1, t]
                    for n in range(N)
                    for s in range(S)
                ) <= K
            )

        for n in range(N):
            model.addConstr(
                gp.quicksum(
                    mu[n, s, 1, t]
                    for s in range(S)
                    for t in range(remaining_time)
                ) <= remaining_pulls[n]
            )

        objective = gp.quicksum(
            mu[n, s, a, t] * R[s, a]
            for n in range(N)
            for s in range(S)
            for a in range(A)
            for t in range(remaining_time)
        )

        model.setObjective(objective, GRB.MAXIMIZE)
        model.optimize()

        if model.status != GRB.OPTIMAL:
            print(f"No optimal solution for N = {N}")
            break

        chi = np.zeros((N, S))

        for n in range(N):
            for s in range(S):
                active = mu[n, s, 1, 0].X
                passive = mu[n, s, 0, 0].X
                total = active + passive

                if total > 1e-10:
                    chi[n, s] = active / total

        SPI_idx = np.zeros((N, S))

        for n in range(N):
            for s in range(S):
                SPI_idx[n, s] = chi[n, s] * R[s, 1]

        ranking = []

        for n in range(N):
            current_state = patients[n]
            score = SPI_idx[n, current_state]
            ranking.append((n, score))

        ranking.sort(
            key=lambda x: x[1],
            reverse=True
        )

        selected = []
        budget = K

        for patient, score in ranking:
            if budget == 0:
                break

            if remaining_pulls[patient] <= 0:
                continue

            selected.append(patient)
            budget -= 1

        daily_reward = 0.0

        for n in range(N):
            current_state = patients[n]

            if n in selected:
                action = 1
            else:
                action = 0

            daily_reward += R[current_state, action]

        total_reward += daily_reward

        next_patients = patients.copy()

        for n in range(N):
            current_state = patients[n]

            if n in selected:
                action = 1
            else:
                action = 0

            next_patients[n] = np.random.choice(
                np.arange(S),
                p=P[action, current_state]
            )

        patients = next_patients

        for patient in selected:
            remaining_pulls[patient] -= 1
            

    end = time.perf_counter()
    total_time = end - start

    results.append({
        "Number_of_Patients": N,
        "Total_Reward": total_reward,
        "Total_Time_Seconds": total_time
    })

    print(f"N = {N}, Total Reward = {total_reward:.4f}")
    print(f"Total Time = {total_time:.6f} seconds")

df = pd.DataFrame(results)

df.to_csv(
    "limited_pull_results.csv",
    index=False
)

print("\nALL EXPERIMENTS COMPLETED")
print(df.to_string(index=False))
print("\nSaved as limited_pull_results.csv")