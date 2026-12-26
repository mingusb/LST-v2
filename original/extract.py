import re

with open('/home/b/Foundation_LSM_Transformer_Repo/generate_diagram.py', 'r') as f:
    content = f.read()

# find render_3d_synapses
start_str = "    def render_3d_synapses():"
end_str = "            print(\"Generated plots/3d_synapse.png (empty fallback)\")"

start_idx = content.find(start_str)
end_idx = content.find(end_str, start_idx) + len(end_str)

old_str = content[start_idx:end_idx]
print(f"Start: {start_idx}, End: {end_idx}")

with open('/tmp/old_3d.py', 'w') as f:
    f.write(old_str)

