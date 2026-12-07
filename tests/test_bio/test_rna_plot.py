import random
import threading

import matplotlib
import numpy as np
import pytest
import RNA

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pylbsr.bio import rna_plot as rp
from pylbsr.bio.rna_plot import layout

TRNA_PHE = "GCGGAUUUAGCUCAGUUGGGAGAGCGCCAGACUGAAGAUCUGGAGGUCCUGUGUUCGAUCCACAGAAUUCGCACCA"
# Random folds with every hairpin loop shrunk to 0 / 1 unpaired nucleotide, as when a
# consensus structure is projected onto a gapped alignment row. On both, RNApuzzler returns
# NaN coordinates for the inner subtree, and `auto` used to keep them.
EMPTY_HAIRPINS = (
    ".((((((((((...(((())).)....))))))(((.((.((.(((()))"
    ").)).)).)))...(((((((...(((())))...)))))))..))))."
)
ONE_NT_HAIRPINS = (
    ".(((..(((((((......((((((.))))))....)))))))....((((((..((((((((.((((((....(..(.(((...(.((((((("
    "(((.........(((.(.).))).((.))(((.(((((((.(((...(((.)))...)))......((((.)))).))))))).))))))))))))"
    ").)...))).)..)))))))..))..))))))))))))(((((.(((.))))))))..)))."
)


def _random_fold(n: int, seed: int) -> str:
    rng = random.Random(seed)
    return RNA.fold("".join(rng.choice("ACGU") for _ in range(n)))[0]


class TestPairTable:
    def test_pairs(self):
        assert rp.pair_table("((.))") == [4, 3, -1, 1, 0]
        assert rp.pair_list("((.))..()") == [(0, 4), (1, 3), (7, 8)]

    @pytest.mark.parametrize("bad", ["((.)", "(.))", "((.]]", "(.x)"])
    def test_invalid(self, bad):
        with pytest.raises(ValueError):
            rp.pair_table(bad)


class TestFlatCoordinates:
    def test_exterior_on_baseline_helices_above(self):
        db = "..((((...))))...((((....))))."
        xy = rp.flat_coordinates(db)
        ext = [
            k
            for k, j in enumerate(rp.pair_table(db))
            if j < 0 and not any(i < k < j for i, j in rp.pair_list(db))
        ]
        assert np.allclose(xy[ext, 1], 0.0)
        assert (xy[:, 1] >= -1e-9).all()
        assert (np.diff(xy[ext, 0]) > 0).all()  # exterior read 5'->3' left to right

    def test_unpaired_only(self):
        xy = rp.flat_coordinates("....")
        assert np.allclose(xy, [[0, 0], [1, 0], [2, 0], [3, 0]])

    def test_helices_do_not_overlap_horizontally(self):
        db = "((((....))))((((....))))"
        xy = rp.flat_coordinates(db)
        assert xy[:12, 0].max() < xy[12:, 0].min()

    def test_engines(self):
        for engine in ("naview", "simple", "puzzler", "auto"):
            assert rp.flat_coordinates("((((....))))", engine=engine).shape == (12, 2)

    @pytest.mark.parametrize("n,seed", [(76, 0), (150, 0), (150, 2), (400, 0), (400, 2), (1000, 0)])
    def test_auto_has_no_collisions(self, n, seed):
        # naview alone overlaps on these (checked when the fallback was added)
        db = _random_fold(n, seed)
        xy = rp.flat_coordinates(db)
        assert rp.min_distance(xy) >= 0.6  # the `min_dist` default
        assert rp.segment_crossings(xy, db) == 0

    def test_trna_clean(self):
        db = RNA.fold(TRNA_PHE)[0]
        xy = rp.flat_coordinates(db)
        assert rp.min_distance(xy) >= 0.6
        assert rp.segment_crossings(xy, db) == 0

    @pytest.mark.parametrize("db", [EMPTY_HAIRPINS, ONE_NT_HAIRPINS])
    def test_auto_coordinates_are_finite(self, db):
        assert np.isfinite(rp.flat_coordinates(db)).all()

    @pytest.mark.parametrize("db", [EMPTY_HAIRPINS, ONE_NT_HAIRPINS])
    def test_tiny_hairpins_no_collisions(self, db):
        xy = rp.flat_coordinates(db)
        assert rp.min_distance(xy) >= 0.6
        assert rp.segment_crossings(xy, db) == 0

    @pytest.mark.parametrize("engine", ["naview", "simple", "puzzler"])
    def test_fixed_engine_lays_out_empty_hairpin(self, engine):
        assert np.isfinite(rp.flat_coordinates("..(())..", engine=engine)).all()

    def test_puzzler_non_finite_raises(self):
        with pytest.raises(ValueError, match="non-finite"):
            layout.engine_coordinates(ONE_NT_HAIRPINS, engine="puzzler")

    def test_puzzler_refuses_empty_hairpin(self):
        # RNApuzzler segfaults on "()" and "(())", and loops forever on "()()"
        with pytest.raises(ValueError, match="hairpin"):
            layout.engine_coordinates("..(())..", engine="puzzler")

    def test_plot_type_serialises_threads(self):
        # the engine is a process-wide ViennaRNA setting: a second thread must wait
        seen = []

        def other():
            with layout._plot_type("naview"):
                seen.append(RNA.cvar.rna_plot_type)

        with layout._plot_type("puzzler"):
            t = threading.Thread(target=other)
            t.start()
            t.join(timeout=0.2)
            assert seen == []
            assert RNA.cvar.rna_plot_type == layout._PLOT_TYPE["puzzler"]
        t.join()
        assert seen == [layout._PLOT_TYPE["naview"]]

    def test_global_plot_type_restored(self):
        old = RNA.cvar.rna_plot_type
        rp.flat_coordinates(_random_fold(200, 1), engine="puzzler")
        assert RNA.cvar.rna_plot_type == old


class TestSegmentCrossings:
    def test_cross(self):
        xy = np.array([[0, 0], [1, 1], [1, 0], [0, 1]], dtype=float)  # 0-1 crosses 2-3
        assert rp.segment_crossings(xy, "....") == 1


class TestHairpinLoops:
    def test_sizes(self):
        assert rp.hairpin_loops("((...))..((((....))))") == [(2, 5), (13, 17)]
        assert rp.hairpin_loops("((...))..((((....))))", sizes=[4]) == [(13, 17)]
        assert rp.hairpin_loops("((.((...)).))") == [(5, 8)]


class TestColors:
    def test_pairing_probability_range(self):
        seq = "GGGGAAACCCC"
        p = rp.pairing_probability(seq, RNA.fold(seq)[0])
        assert p.shape == (11,)
        assert ((p >= 0) & (p <= 1)).all()

    def test_covariation(self):
        ref = "GG-AAACC"
        aln = {"a": ref, "b": "GA-AAAUC", "c": "CG-AAACG"}
        colors = rp.covariation_colors("((...))", aln, ref)
        assert len(colors) == 7
        assert colors[2] == (1.0, 1.0, 1.0, 1.0)  # unpaired: white
        assert colors[0] == colors[6]

    def test_covariation_dot_gaps(self):
        dash = rp.covariation_colors(
            "((...))", {"a": "GG-AAACC", "b": "GA-AAAUC", "c": "CG-AAACG"}, "GG-AAACC"
        )
        # '.', '~' and '_' are gaps too; a row gapped at both columns of a pair is ignored
        dot = rp.covariation_colors(
            "((...))",
            {"a": "GG.AAACC", "b": "GA~AAAUC", "c": "CG_AAACG", "d": "...AAA.."},
            "GG.AAACC",
        )
        assert dot == dash

    def test_covariation_length_mismatch(self):
        with pytest.raises(ValueError):
            rp.covariation_colors("((...))", ["GGAAACC"], "GGAAAC")


class TestDraw:
    def test_draw_all_annotations(self):
        seq = TRNA_PHE
        db = RNA.fold(seq)[0]
        fig, ax = plt.subplots(figsize=rp.suggest_figsize(rp.flat_coordinates(db)))
        res = rp.draw_structure(
            ax,
            seq,
            db,
            node_colors=rp.probability_colors(rp.pairing_probability(seq, db)),
            focus=(5, 70),
            loops=[rp.Loop(s, e, "hairpin loop") for s, e in rp.hairpin_loops(db)],
            tracks=[rp.Track(10, 20, "site A"), rp.Track(15, 25, "site B", "#e65100", layer=1)],
            constraint=db[:-1] + ".",
            highlight=[33],
            numbering=100,
        )
        labels = [h.get_label() for h in res.handles]
        assert {"site A", "site B", "hairpin loop", "flank", "highlighted nucleotide"} <= set(labels)
        assert labels.count("hairpin loop") == 1
        plt.close(fig)

    def test_numbering_labels_and_none(self):
        fig, ax = plt.subplots()
        rp.draw_structure(ax, "GGGAAACCC", "(((...)))", numbering=[1, 2, None, 4, 5, 6, 7, 8, 10])
        assert "10" in [t.get_text() for t in ax.texts]
        plt.close(fig)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"tracks": [rp.Track(5, 20, "x")]},
            {"focus": (0, 0)},
            {"node_colors": ["white"]},
            {"numbering": [1, 2]},
            {"constraint": "((...))"},  # shorter than the structure
            {"constraint": "(((...)))..."},  # longer
        ],
    )
    def test_invalid_inputs(self, kwargs):
        fig, ax = plt.subplots()
        with pytest.raises(ValueError):
            rp.draw_structure(ax, "GGGAAACCC", "(((...)))", **kwargs)
        plt.close(fig)

    @pytest.mark.parametrize("shape", [(5, 2), (12, 2), (9, 3)])
    def test_xy_shape_checked(self, shape):
        fig, ax = plt.subplots()
        with pytest.raises(ValueError, match="xy"):
            rp.draw_structure(ax, "GGGAAACCC", "(((...)))", xy=np.zeros(shape))
        plt.close(fig)

    @pytest.mark.parametrize("highlight", [[-1], [9]])
    def test_highlight_out_of_range(self, highlight):
        fig, ax = plt.subplots()
        with pytest.raises(ValueError, match="highlight"):
            rp.draw_structure(ax, "GGGAAACCC", "(((...)))", highlight=highlight)
        plt.close(fig)

    def test_numbering_numpy_int(self):
        fig, ax = plt.subplots()
        rp.draw_structure(ax, "GGGAAACCC", "(((...)))", numbering=np.int64(5))
        assert "10" in [t.get_text() for t in ax.texts]
        plt.close(fig)

    def test_number_every_must_be_positive(self):
        fig, ax = plt.subplots()
        with pytest.raises(ValueError, match="number_every"):
            rp.draw_structure(ax, "GGGAAACCC", "(((...)))", number_every=0)
        plt.close(fig)
