import pytest
import ai.imgdedup as mod

CASES = [
    ("isd_feature_distance", (1,)),
    ("isd_group_expand", (1,)),
    ("isd_single_delete", (1,)),
    ("isd_similarity_reason", (1,)),
    ("isd_thumb_derive", (1,)),
    ("isd_undo_result", (1,)),
    ("load_imgdedup", (1,)),
    ("build_imgdedup", (1,)),
    ("render_imgdedup", (1,)),
    ("validate_imgdedup", (1,)),
    ("metrics_imgdedup", (1,)),
    ("audit_imgdedup", (1,)),
    ("fallback_imgdedup", (1,)),
    ("determinism_imgdedup", (1,)),
    ("replay_imgdedup", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
