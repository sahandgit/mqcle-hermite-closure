"""G12-D collision-free random streams (registration 02_ALGORITHMS/G12D_PRODUCTION_REGISTRATION.md, section E).
rng = Generator(PCG64DXSM(SeedSequence(MASTER_SEED, spawn_key=(model_id, momentum_index, output_index, batch_index,
replicate_index)))).  model_id 1 Tully, 2 anharmonic CI (reserved), 9 analysis bootstraps."""
import numpy as np
MASTER_SEED = 20261116
MODEL_IDS = {"tully": 1, "anharmonic_ci": 2, "analysis": 9}
P0_LIST = (10, 20, 30, 40, 70, 100)
OUTPUT_SETS = {"production": 0, "c6": 1}
REPLICATES = {"main": 0, "refine": 1}
def key(model, momentum_index, output_set, batch, replicate):
    return (MODEL_IDS[model], int(momentum_index), OUTPUT_SETS[output_set] if isinstance(output_set, str) else int(output_set),
            int(batch), REPLICATES[replicate] if isinstance(replicate, str) else int(replicate))
def generator(spawn_key, master_seed=MASTER_SEED):
    return np.random.Generator(np.random.PCG64DXSM(np.random.SeedSequence(master_seed, spawn_key=tuple(int(k) for k in spawn_key))))
def describe(spawn_key, master_seed=MASTER_SEED):
    return {"master_seed": int(master_seed), "spawn_key": [int(k) for k in spawn_key], "bit_generator": "PCG64DXSM",
            "construction": "np.random.Generator(np.random.PCG64DXSM(np.random.SeedSequence(master_seed, spawn_key=spawn_key)))"}
def fingerprint(spawn_key, master_seed=MASTER_SEED):
    return tuple(int(v) for v in generator(spawn_key, master_seed).integers(0, 2 ** 63, 4))
def check_registry(units, master_seed=MASTER_SEED):
    """Duplicate spawn keys, duplicate stream fingerprints (first 4 draws) and duplicate uids across a unit registry."""
    keys, fps, uids, dup = {}, {}, set(), []
    for u in units:
        k = tuple(u["spawn_key"])
        if u["uid"] in uids: dup.append(("uid", u["uid"]))
        uids.add(u["uid"])
        if k in keys: dup.append(("key", keys[k], u["uid"]))
        keys[k] = u["uid"]; f = fingerprint(k, master_seed)
        if f in fps and fps[f] != u["uid"]: dup.append(("fingerprint", fps[f], u["uid"]))
        fps[f] = u["uid"]
    return {"n_units": len(units), "n_keys": len(keys), "duplicates": dup}
