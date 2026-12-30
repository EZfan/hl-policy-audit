from hl_audit.ablations import ablation_variants, measure_complexity
from hl_audit.checkpoints import ALL11_ENVS, MVP_ENVS
from hl_audit.compression_mi import compute_matrix, compute_pair


def test_exp3a_matrix_size_and_pruning():
    pairs = compute_matrix(["Ant-v5", "HalfCheetah-v5", "Hopper-v5"])
    assert len(pairs) == 9
    p = compute_pair("Ant-v5", "HalfCheetah-v5")
    assert p.mi_gzip_alpha >= 0
    for env_id in MVP_ENVS:
        full = measure_complexity(env_id, ())
        for name, disabled in ablation_variants(env_id):
            if name == "full":
                continue
            ko = measure_complexity(env_id, tuple(sorted(disabled)))
            assert ko.ast_nodes < full.ast_nodes