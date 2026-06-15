import sys
import struct
import glob
import collections

# A naive parser for tfevents that extracts float values following the "loss" string.
def parse_tfevent_file(filepath):
    print(f"Reading {filepath}...")
    try:
        with open(filepath, 'rb') as f:
            data = f.read()
    except Exception as e:
        print(f"Failed to read {filepath}: {e}")
        return

    # Look for the string "loss"
    idx = 0
    losses = []
    while True:
        idx = data.find(b'loss', idx)
        if idx == -1:
            break
        
        # In protobuf, the structure near 'loss' for a scalar might be something like:
        # tag: "loss" (length 4)
        # simple_value: float (tag=2, type=5 i.e. 32-bit float or double?)
        # Let's just try to find the next 4 bytes that look like a valid float (e.g. between 0 and 10)
        # Actually it's easier to just use the tensorboard package if we can, but since it hangs,
        # let's try a robust binary search
        try:
            # simple_value tag is usually \x15 (field 2, wire type 5 for 32-bit float)
            val_idx = data.find(b'\x15', idx)
            if val_idx != -1 and val_idx - idx < 20:
                val_bytes = data[val_idx+1:val_idx+5]
                if len(val_bytes) == 4:
                    val = struct.unpack('<f', val_bytes)[0]
                    if 0.0 < val < 20.0:  # reasonable loss range
                        losses.append(val)
        except Exception:
            pass
        idx += 1
    
    if losses:
        print(f"  Found {len(losses)} loss values:{losses}")
    else:
        print("  No loss values found.")

for f in sorted(glob.glob('runs/*/events*')):
    parse_tfevent_file(f)
