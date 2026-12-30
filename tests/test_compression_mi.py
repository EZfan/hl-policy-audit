from hl_audit.ablations import ablation_variants, measure_complexity
from hl_audit.checkpoints import ALL11_ENVS, MVP_ENVS
from hl_audit.compression_mi import compute_matrix, compute_pair, ncd


def test_exp3a_matrix_size_and_pruning():
    pairs = compute_matrix(["Ant-v5", "HalfCheetah-v5", "Hopper-v5"])
    assert len(pairs) == 9
    p = compute_pair("Ant-v5", "HalfCheetah-v5")
    assert p.mi_gzip_alpha >= 0
    assert p.ncd_gzip_alpha == ncd(p.c_a_gzip_alpha, p.c_b_gzip_alpha, p.c_joint_gzip_alpha)
    p_lz = compute_matrix(["Ant-v5", "HalfCheetah-v5"], with_lzma=True)[0]
    assert p_lz.mi_lzma == p_lz.mi_lzma  # not NaN
    assert p_lz.ncd_lzma_alpha == p_lz.ncd_lzma_alpha
    for env_id in MVP_ENVS:
        full = measure_complexity(env_id, ())
        for name, disabled in ablation_variants(env_id):
            if name == "full":
                continue
            ko = measure_complexity(env_id, tuple(sorted(disabled)))
            assert ko.ast_nodes < full.ast_nodes