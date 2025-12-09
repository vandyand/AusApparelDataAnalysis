import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

# Simple Matplotlib line plot
x = np.linspace(0, 10, 200)
y = np.sin(x)

plt.figure(figsize=(6, 3))
plt.plot(x, y, label="sin(x)")
plt.title("Sixel Matplotlib Demo: sin(x)")
plt.xlabel("x")
plt.ylabel("sin(x)")
plt.legend()
plt.tight_layout()
plt.show()

# Simple Seaborn scatterplot on synthetic data
data = pd.DataFrame({
    "feature_x": np.linspace(0, 10, 100),
    "feature_y": np.linspace(0, 10, 100) + np.random.normal(scale=1.0, size=100),
    "group": np.random.choice(["A", "B"], size=100),
})

plt.figure(figsize=(6, 3))
sns.scatterplot(data=data, x="feature_x", y="feature_y", hue="group")
plt.title("Sixel Seaborn Demo: Synthetic Scatter")
plt.tight_layout()
plt.show()
