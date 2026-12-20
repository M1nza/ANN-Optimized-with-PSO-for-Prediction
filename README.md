# Neural Network Optimisation with Particle Swarm Optimisation

A NumPy implementation of a feed-forward neural network whose weights and biases are fitted by particle swarm optimisation (PSO). The regression task predicts concrete compressive strength from eight input features.

```mermaid
flowchart LR
    A["Concrete data"] --> B["Scale and split"]
    B --> C["Encode network parameters as a particle"]
    C --> D["Evaluate training MSE"]
    D --> E["Update swarm using personal and neighbourhood bests"]
    E --> C
    E --> F["Evaluate selected parameters on test split"]
```

## What the experiments vary

[F21BC_Group22.ipynb](F21BC_Group22.ipynb) implements the forward pass, swarm updates and training loop. It compares layer sizes, activation functions, boundary handling and PSO coefficients. The allocation experiment trades particle count against iteration count under a fixed budget. The default notebook split is 70% training and 30% test.

Open the notebook with Jupyter, NumPy, pandas, Matplotlib and scikit-learn installed. Run from the repository root so `concrete_data.csv` resolves. The interactive entry point offers a single training run and a longer multi-run experiment. The committed pickle is a historical output and is unnecessary for reading the notebook results.

## Historical results

The saved output of one selected configuration reports **test R² 0.738**, **MAE 6.69 MPa** and **RMSE 8.41 MPa**. One multi-run architecture comparison reports mean R² of **0.600**, **0.599** and **0.562** for its small, medium and large networks respectively, rounded to three decimals.

The notebook does not establish a performance advantage over a gradient-based baseline. Several experiments reuse the same test split, and preprocessing fits the scaler before splitting. Treat the saved scores as exploratory comparisons and use a separate untouched evaluation set for future comparisons.

*The notebook retains the original Heriot-Watt University group-project identifier.*
