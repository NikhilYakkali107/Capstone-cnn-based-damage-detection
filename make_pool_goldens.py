import numpy as np

# Layer 1 output -> maxpool1 -> layer2_input.txt (already exists!)
# Layer 2 output -> maxpool2 -> layer3_input.txt (already exists!)

# Layer 3 output -> maxpool3 -> need this
l3 = np.loadtxt('E:/Capstone/golden/layer3_output.txt', dtype=int).reshape(64, 32, 32)
# maxpool: shape (64, 32, 32) -> (64, 16, 16), 2x2 stride 2
pool3 = l3.reshape(64, 16, 2, 16, 2).max(axis=(2, 4))
np.savetxt('E:/Capstone/golden/maxpool3_output.txt', pool3.flatten(), fmt='%d')
print("Wrote maxpool3_output.txt shape:", pool3.shape, "range:", pool3.min(), pool3.max())

# Also write a "layer3_input_as_maxpool2_output" alias, so the pool2 testbench can use the same file.
# (They are identical, just for clarity.)
l2 = np.loadtxt('E:/Capstone/golden/layer2_output.txt', dtype=int).reshape(32, 64, 64)
pool2 = l2.reshape(32, 32, 2, 32, 2).max(axis=(2, 4))
np.savetxt('E:/Capstone/golden/maxpool2_output.txt', pool2.flatten(), fmt='%d')
print("Wrote maxpool2_output.txt shape:", pool2.shape)

# Maxpool1 output = layer2_input.txt (already exists)
# Just alias it for clarity
l1 = np.loadtxt('E:/Capstone/golden/golden_output.txt', dtype=int).reshape(16, 128, 128)
pool1 = l1.reshape(16, 64, 2, 64, 2).max(axis=(2, 4))
np.savetxt('E:/Capstone/golden/maxpool1_output.txt', pool1.flatten(), fmt='%d')
print("Wrote maxpool1_output.txt shape:", pool1.shape)

# Sanity: maxpool1_output should match layer2_input
l2in = np.loadtxt('E:/Capstone/golden/layer2_input.txt', dtype=int).reshape(16, 64, 64)
print("pool1 vs layer2_input match:", np.array_equal(pool1, l2in))

# Sanity: maxpool2_output should match layer3_input
l3in = np.loadtxt('E:/Capstone/golden/layer3_input.txt', dtype=int).reshape(32, 32, 32)
print("pool2 vs layer3_input match:", np.array_equal(pool2, l3in))