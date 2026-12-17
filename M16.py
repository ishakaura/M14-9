
import numpy as np
import matplotlib.pyplot as plt

# Generate population data
population = np.random.randint(1, 100, 10000)

# Take random samples
sample_means = []

for i in range(1000):
    sample = np.random.choice(population, size=30)
    sample_means.append(np.mean(sample))

# Display results
print("Population Mean:", np.mean(population))
print("Mean of Sample Means:", np.mean(sample_means))

# Plot histogram
plt.hist(sample_means, bins=30, color='skyblue',
         edgecolor='black')

plt.title("Central Limit Theorem")
plt.xlabel("Sample Means")
plt.ylabel("Frequency")
plt.show()
