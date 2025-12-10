print("START", flush=True)

import fastsimplex

# Step 1: verify file access
import os
try:
    print("Listing simplex dir:", os.listdir("src/pathology/utils"))
except Exception as e:
    print("FAILED LISTDIR:", e)

# Step 2: import simplex
print("Before importing simplex_noise", flush=True)

try:
    import fastsimplex
    print("Imported simplex_noise successfully", flush=True)
except Exception as e:
    print("ERROR:", e, flush=True)

print("END", flush=True)
