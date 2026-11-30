from lrr.probes import development_pieces


def test_fitting_never_reads_heldout_labels():
    class Store:
        def read(self, name):
            assert name != "labels/test.parquet"
            return {
                "splits.json": dict(train=["a"], validation=["b"], test=["c"]),
                "prefix_index.parquet": [dict(prefix_id="r", problem_id="a", split="train",
                                              eligibility_status="eligible", cohort="primary")],
                "labels/train.parquet": [dict(prefix_id="r", recovery_s=2)],
                "labels/validation.parquet": [],
            }[name]

    assert [r["problem_id"] for r in development_pieces(Store())] == ["a"]
