"""
ml - four small, separate scikit-learn models. Each file defines ONE model as a short spec
(dataset, target, features, estimator, search space, scoring, split). common.py holds the single
training routine they all run through, so the steps are explained once.

    podium       Will this driver finish on the podium?            (classification, one row = driver in a race)
    stops        How many pit stops will this driver make?          (multi-class,    one row = driver in a race)
    pit_soon     Will this driver pit within the next few laps?     (classification, one row = a lap)
    degradation  How much slower is a lap at this tyre age?         (regression,     one row = a lap)
"""
from . import degradation, pit_soon, podium, stops

MODELS = {m.SPEC.name: m.SPEC for m in (podium, stops, pit_soon, degradation)}
