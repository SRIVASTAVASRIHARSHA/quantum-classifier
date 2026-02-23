import pennylane as qml
from pennylane import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_circles
from sklearn.preprocessing import MinMaxScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

print("Generating data...")
X, y = make_circles(n_samples=100, noise=0.1, random_state=42)
scaler = MinMaxScaler(feature_range=(0, np.pi))
X_scaled = scaler.fit_transform(X)
X_train, X_test = X_scaled[:80], X_scaled[80:]
y_train, y_test = y[:80], y[80:]
print(f"  Training: {len(X_train)}, Test: {len(X_test)}")

dev = qml.device("default.qubit", wires=2)

@qml.qnode(dev)
def quantum_circuit(x, weights):
    qml.RX(x[0], wires=0)
    qml.RY(x[1], wires=1)
    qml.CNOT(wires=[0, 1])
    qml.RY(weights[0], wires=0)
    qml.RY(weights[1], wires=1)
    return qml.expval(qml.PauliZ(0))

print("\nQuantum Circuit Structure:")
print(qml.draw(quantum_circuit)(X_train[0], np.array([0.1, 0.1])))

print("\nTraining Quantum Model (30 epochs)...")
weights = np.array([0.1, 0.1], requires_grad=True)
opt = qml.GradientDescentOptimizer(stepsize=0.4)

def cost(weights, X, y):
    predictions = np.array([quantum_circuit(x, weights) for x in X])
    predictions_binary = (predictions + 1) / 2
    return np.mean((predictions_binary - y) ** 2)

for epoch in range(30):
    weights, loss = opt.step_and_cost(
        lambda w: cost(w, X_train, y_train), weights
    )
    if epoch % 5 == 0:
        print(f"  Epoch {epoch:2d} | Loss: {loss:.4f}")

q_raw = np.array([quantum_circuit(x, weights) for x in X_test])
q_preds = (q_raw >= 0).astype(int)
q_accuracy = accuracy_score(y_test, q_preds)
print(f"\n Quantum Accuracy: {q_accuracy * 100:.1f}%")

print("\nTraining Classical Model...")
clf = MLPClassifier(hidden_layer_sizes=(4,), max_iter=500, random_state=42)
clf.fit(X_train, y_train)
c_preds = clf.predict(X_test)
c_accuracy = accuracy_score(y_test, c_preds)
print(f" Classical Accuracy: {c_accuracy * 100:.1f}%")

print("\nGenerating plot...")
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Quantum vs Classical Binary Classifier", fontsize=14, fontweight='bold')

axes[0].scatter(X_test[:, 0], X_test[:, 1], c=y_test, cmap='coolwarm', edgecolors='k', s=80)
axes[0].set_title("True Labels", fontsize=12)
axes[0].set_xlabel("Feature 1")
axes[0].set_ylabel("Feature 2")

axes[1].scatter(X_test[:, 0], X_test[:, 1], c=q_preds, cmap='coolwarm', edgecolors='k', s=80)
axes[1].set_title(f"Quantum Circuit (VQC)\nAccuracy: {q_accuracy*100:.1f}%", fontsize=12)
axes[1].set_xlabel("Feature 1")

axes[2].scatter(X_test[:, 0], X_test[:, 1], c=c_preds, cmap='coolwarm', edgecolors='k', s=80)
axes[2].set_title(f"Classical Neural Network\nAccuracy: {c_accuracy*100:.1f}%", fontsize=12)
axes[2].set_xlabel("Feature 1")

plt.tight_layout()
plt.savefig("quantum_vs_classical.png", dpi=150, bbox_inches='tight')
plt.show()
print("\n Plot saved as quantum_vs_classical.png")
print(" Project completed successfully !!!")